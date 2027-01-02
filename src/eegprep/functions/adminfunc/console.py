"""Interactive EEGPrep console sharing state with the GUI."""

from __future__ import annotations

import argparse
import ast
import asyncio
import importlib
import inspect
import logging
import re
import sys
import threading
import warnings
from collections.abc import Callable, Iterator, Mapping
from functools import partial
from types import CodeType
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

import eegprep
from eegprep.functions.adminfunc.eegh import eegh, eegh_find
from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.miscfunc.matlab_inputs import scalar_index
from eegprep.extension_runtime import ExtensionRuntime
from eegprep.extensions import ExtensionSourceType
from eegprep.functions.adminfunc.eeglab import SAMPLE_RECORDINGS, gui, load_sample_dataset
from eegprep.functions.adminfunc.logs import enable_eegprep_info_logging
from eegprep.functions.adminfunc.pop_editoptions import load_eegprep_options
from eegprep.functions.guifunc.file_dialogs import native_file_dialog_override
from eegprep.functions.guifunc.session import (
    DatasetStateToken,
    EEGPrepSession,
    follow_dataset_selection,
    normalize_dataset_indices,
)
from eegprep.functions.popfunc.pop_eegplot import eegplot_accept_creates_dataset
from eegprep.functions.popfunc.pop_newset import pop_newset
from eegprep.functions.miscfunc.value_parsing import parse_numeric_sequence

try:  # pragma: no cover - optional GUI dependency
    from PySide6 import QtCore
except ImportError:  # pragma: no cover - optional GUI dependency
    QtCore = None


WORKSPACE_NAMES = ("EEG", "ALLEEG", "CURRENTSET", "ALLCOM", "LASTCOM", "STUDY", "CURRENTSTUDY")
POP_RESULT_PREVIEW_LIMIT = 96
ANSI_CLEAR_LINE = "\r\x1b[2K"
# Tab accepts the grey history suggestion; without one (or with the completion
# menu open) Tab keeps IPython's default completion behavior.
TAB_ACCEPTS_SUGGESTION_SHORTCUT = {
    "new_keys": ["tab"],
    "command": "IPython:auto_suggest.accept",
    "create": True,
    "new_filter": "has_suggestion & ~has_completions & focused_insert",
}
_EEG_CORE_FIELDS = ("nbchan", "srate", "pnts", "trials")
_MATLAB_MULTI_ASSIGN_PATTERN = re.compile(r"^\s*\[([A-Za-z_][A-Za-z0-9_]*(?:\s+[A-Za-z_][A-Za-z0-9_]*)+)\]\s*=")
_TUPLE_ASSIGNMENT_TARGET_PATTERN = re.compile(
    r"(^|;\s*)\(([A-Za-z_][A-Za-z0-9_]*(?:,\s*[A-Za-z_][A-Za-z0-9_]*)+)\)\s*="
)
_POP_INTERP_CHANNELS_PATTERN = re.compile(r"(pop_interp\s*\(\s*EEG\s*,\s*)\[([0-9,\s]+)\]")
_ALLEEG_ASSIGNMENT_PATTERN = re.compile(r"^\s*ALLEEG\s*=")
_EEG_FIELD_PATTERN = re.compile(r"\bEEG((?:\.[A-Za-z_]\w*)+)(?![\w.]|\s*\()")
_PYTHON_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_CONSOLE_COMMAND_EXPORTS = {"pop_newset": pop_newset}
_SESSION_LAUNCHERS = {"gui", "eeglab"}
_BROWSER_ACCEPT_POP_FUNCTIONS = {
    "pop_autorej",
    "pop_eegthresh",
    "pop_jointprob",
    "pop_rejcont",
    "pop_rejkurt",
    "pop_rejspec",
    "pop_rejtrend",
}
_PENDING_PROMPT_REDRAW: asyncio.Future[Any] | None = None
_QT_INPUTHOOK_LOOP: Any | None = None


class ConsolePopResult:
    """Compact, unpackable result for EEGPrep console ``pop_*`` calls."""

    def __init__(self, eeg: Any, command: str, *, updated: bool = True) -> None:
        self.eeg = eeg
        self.command = command
        self.updated = updated

    def __iter__(self) -> Iterator[Any]:
        yield self.eeg
        yield self.command

    def __getitem__(self, index: int) -> Any:
        return (self.eeg, self.command)[index]

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        command = self.command or "(no history command)"
        if len(command) > POP_RESULT_PREVIEW_LIMIT:
            command = command[: POP_RESULT_PREVIEW_LIMIT - 3] + "..."
        state = "EEG updated" if self.updated else "no EEG change"
        return f"<EEGPrep pop result: {state}, LASTCOM={command!r}>"


class ConsoleDatasetResult:
    """Compact, unpackable result for dataset-list ``pop_*`` calls."""

    def __init__(self, alleeg: list[dict[str, Any]], eeg: Any, currentset: Any, command: str) -> None:
        self.alleeg = alleeg
        self.eeg = eeg
        self.currentset = currentset
        self.command = command

    def __iter__(self) -> Iterator[Any]:
        yield self.alleeg
        yield self.eeg
        yield self.currentset
        yield self.command

    def __getitem__(self, index: int) -> Any:
        return (self.alleeg, self.eeg, self.currentset, self.command)[index]

    def __len__(self) -> int:
        return 4

    def __repr__(self) -> str:
        command = self.command or "(no history command)"
        if len(command) > POP_RESULT_PREVIEW_LIMIT:
            command = command[: POP_RESULT_PREVIEW_LIMIT - 3] + "..."
        return f"<EEGPrep dataset result: CURRENTSET={self.currentset!r}, LASTCOM={command!r}>"


class ConsoleAllEegResult:
    """Compact, unpackable result for ``pop_*`` calls returning ``(ALLEEG, command)``."""

    def __init__(self, alleeg: list[Any], currentset: Any, command: str) -> None:
        self.alleeg = alleeg
        self.currentset = currentset
        self.command = command

    def __iter__(self) -> Iterator[Any]:
        yield self.alleeg
        yield self.command

    def __getitem__(self, index: int) -> Any:
        return (self.alleeg, self.command)[index]

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        command = self.command or "(no history command)"
        if len(command) > POP_RESULT_PREVIEW_LIMIT:
            command = command[: POP_RESULT_PREVIEW_LIMIT - 3] + "..."
        datasets = sum(1 for dataset in self.alleeg if dataset)
        return f"<EEGPrep dataset list: {datasets} dataset(s), CURRENTSET={self.currentset!r}, LASTCOM={command!r}>"


class ConsoleStudyResult:
    """Compact, unpackable result for STUDY ``pop_*`` calls."""

    def __init__(
        self,
        study: dict[str, Any],
        alleeg: list[dict[str, Any]] | None,
        command: str,
        *,
        includes_alleeg: bool,
    ) -> None:
        self.study = study
        self.alleeg = alleeg
        self.command = command
        self.includes_alleeg = includes_alleeg

    def __iter__(self) -> Iterator[Any]:
        yield self.study
        if self.includes_alleeg:
            yield self.alleeg
        else:
            yield self.command

    def __getitem__(self, index: int) -> Any:
        return tuple(self)[index]

    def __len__(self) -> int:
        return 2

    def __repr__(self) -> str:
        command = self.command or "(no history command)"
        if len(command) > POP_RESULT_PREVIEW_LIMIT:
            command = command[: POP_RESULT_PREVIEW_LIMIT - 3] + "..."
        return f"<EEGPrep STUDY result: CURRENTSTUDY=1, LASTCOM={command!r}>"


class LazyWorkspaceExport:
    """Lazy proxy for public EEGPrep exports in the console namespace."""

    def __init__(
        self,
        name: str,
        value: Any | None = None,
        resolver: Callable[[], Any] | None = None,
    ) -> None:
        self.name = name
        self._value = value
        self._resolver = resolver

    def resolve(self) -> Any:
        if self._value is None:
            self._value = self._resolver() if self._resolver is not None else getattr(eegprep, self.name)
        return self._value

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.resolve()(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.resolve(), name)

    def __repr__(self) -> str:
        return f"<EEGPrep export {self.name}>"


class ConsolePopFunction(LazyWorkspaceExport):
    """Console wrapper that stores ``pop_*`` EEG outputs back into the session."""

    def __init__(
        self,
        name: str,
        bridge: EEGPrepConsoleWorkspace,
        value: Any | None = None,
        resolver: Callable[[], Any] | None = None,
    ) -> None:
        super().__init__(name, value=value, resolver=resolver)
        self.bridge = bridge

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        function = self.resolve()
        # The call refreshes the namespace from the session, which would discard a STUDY or
        # CURRENTSTUDY assigned earlier in the same command, such as "CURRENTSTUDY = 0;" in a
        # Datasets menu history command.
        self.bridge._push_study_assignments()
        # "STUDY = pop_x(...)" binds STUDY to the compact result until the command ends, so a later
        # line of the same command, as in the pop_chanplot history of several plots, passes it back.
        args = tuple(arg.study if isinstance(arg, ConsoleStudyResult) else arg for arg in args)
        kwargs = {key: value.study if isinstance(value, ConsoleStudyResult) else value for key, value in kwargs.items()}
        if inspect.iscoroutinefunction(function):
            # Capture the selection now, not when the coroutine starts, so changes made
            # between the call and its first await also invalidate the result.
            return self._call_async(function, self.bridge.session.dataset_state_token(), args, kwargs)
        call_kwargs = dict(kwargs)
        if self.name in {"pop_importdata", "pop_importevent"}:
            call_kwargs.setdefault("workspace", self.bridge.namespace)
        recorded_commands: set[str] = set()
        if self.name == "pop_eegplot" and "command_callback" not in call_kwargs:
            source_eeg = _first_call_eeg_argument(args, call_kwargs)
            reject = _pop_eegplot_reject_argument(function, args, call_kwargs)
            target_index = list(self.bridge.session.CURRENTSET)

            def accept_eegplot(eeg_out: Any, command: str) -> None:
                if not isinstance(source_eeg, dict) or not isinstance(eeg_out, dict):
                    return
                store_new = eegplot_accept_creates_dataset(source_eeg, eeg_out, reject)
                store_command = "" if command in recorded_commands else command
                recorded_commands.add(command)
                store_index = None if store_new else target_index
                self.bridge._store_eeg(eeg_out, store_command, new=store_new, index=store_index)
                self.bridge.pull_from_session()
                self.bridge._refresh()

            call_kwargs["command_callback"] = accept_eegplot
        elif self.name in _BROWSER_ACCEPT_POP_FUNCTIONS and "command_callback" not in call_kwargs:
            source_eeg = _first_call_eeg_argument(args, call_kwargs)
            target_index = list(self.bridge.session.CURRENTSET)

            def accept_browser_result(eeg_out: Any, command: str) -> None:
                if not isinstance(source_eeg, dict) or not isinstance(eeg_out, dict):
                    return
                store_new = eegplot_accept_creates_dataset(source_eeg, eeg_out, reject=1)
                store_command = "" if command in recorded_commands else command
                recorded_commands.add(command)
                store_index = None if store_new else target_index
                self.bridge._store_eeg(eeg_out, store_command, new=store_new, index=store_index)
                self.bridge.pull_from_session()
                self.bridge._refresh()

            call_kwargs["command_callback"] = accept_browser_result
        if _accepts_return_com(function) and "return_com" not in call_kwargs:
            call_kwargs["return_com"] = True
        with native_file_dialog_override(self.bridge._native_file_dialogs()):
            result = function(*args, **call_kwargs)
        if self.name == "pop_eegplot" or self.name in _BROWSER_ACCEPT_POP_FUNCTIONS:
            _eeg, command = _extract_pop_eeg_and_command(result)
            if command:
                recorded_commands.add(command)
            if self.name == "pop_eegplot" and _eeg is None and command:
                self.bridge.session.add_history(command)
                self.bridge._pop_updated_session = True
                self.bridge.pull_from_session()
                return ConsolePopResult(self.bridge.session.EEG, command, updated=False)
        return self.bridge.accept_pop_result(result, args, kwargs)

    async def _call_async(
        self,
        function: Callable[..., Any],
        target_state: DatasetStateToken,
        args: tuple[Any, ...],
        kwargs: Mapping[str, Any],
    ) -> Any:
        call_kwargs = dict(kwargs)
        if _accepts_return_com(function) and "return_com" not in call_kwargs:
            call_kwargs["return_com"] = True
        with native_file_dialog_override(self.bridge._native_file_dialogs()):
            result = await function(*args, **call_kwargs)
        session = self.bridge.session
        session.require_dataset_state_unchanged(target_state, self.name)
        eeg, _command = _extract_pop_eeg_and_command(result)
        # accept_pop_result stores a result computed from the session's own EEG in its place, so a
        # command recorded in the dataset history while the call ran must not be overwritten. A
        # result computed from another dataset is stored as a new one and keeps its own history.
        if eeg is not None and _first_call_eeg_argument(args, kwargs) is session.EEG:
            session.carry_current_history(eeg)
        return self.bridge.accept_pop_result(result, args, kwargs)

    def __repr__(self) -> str:
        return f"<EEGPrep console pop function {self.name}>"


class ConsoleEEGPrepModule:
    """Console-local proxy that wraps ``eegprep.pop_*`` calls."""

    def __init__(self, bridge: EEGPrepConsoleWorkspace) -> None:
        self._bridge = bridge

    def __getattr__(self, name: str) -> Any:
        if name.startswith("pop_"):
            return self._bridge.pop_wrapper(name)
        if name == "eegh":
            return self._bridge.namespace["eegh"]
        if name in _SESSION_LAUNCHERS:
            return partial(getattr(eegprep, name), session=self._bridge.session)
        return getattr(eegprep, name)

    def __dir__(self) -> list[str]:
        return sorted(set(dir(eegprep)) | set(self._bridge.namespace))

    def __repr__(self) -> str:
        return "<EEGPrep console module proxy>"


class ConsoleEegh:
    """Session-bound ``eegh`` command for the EEGPrep console."""

    def __init__(self, bridge: EEGPrepConsoleWorkspace) -> None:
        self.bridge = bridge

    def __call__(self, command: Any = None, *args: Any) -> Any:
        """Show, search, edit, or replay session history like EEGLAB ``eegh``.

        ``eegh()`` prints the history newest-first, one numbered entry per line.

        ``eegh(n)`` with a positive ``n`` replays history entry ``n`` and returns its
        text. An entry with a top-level ``await``, such as
        ``EEG = await pop_iclabel_async(EEG, 'default');``, cannot run synchronously,
        so ``eegh(n)`` returns an awaitable for it instead: use ``await eegh(n)``.
        """
        if isinstance(command, np.ndarray) and command.size == 0:
            self.bridge.session.clear_last_command()
            self.bridge.pull_from_session()
            return ""
        index = scalar_index(command)
        if index is not None and isinstance(command, np.ndarray):
            command = index
        if command is None:
            # Like eegh.m called without an output: print the history, one entry per line.
            print(eegh(None, self.bridge.session.ALLCOM))
            return None
        if isinstance(command, str) and command.strip().lower() == "find":
            text = "" if not args else str(args[0])
            return eegh_find(self.bridge.session.ALLCOM, text)
        if isinstance(command, (int, float)) and not isinstance(command, bool):
            value = int(command)
            if float(command) != value:
                raise ValueError("eegh numeric command must be an integer")
            session = self.bridge.session
            if value == 0:
                session.clear_history()
                self.bridge.pull_from_session()
                return ""
            if value < 0:
                session.remove_history(abs(value))
                self.bridge.pull_from_session()
                return ""
            history_command = session.history_command_at(value)
            if not history_command:
                return history_command
            try:
                replay = self.bridge.execute_history_command(history_command)
            except SyntaxError as exc:
                raise SyntaxError(
                    f"History entry {value} could not be replayed as Python: {history_command!r} ({exc.msg})"
                ) from exc
            if inspect.isawaitable(replay):
                return self._record_after_replay(replay, history_command)
            # eegh.m:116-117 evals the stack entry, then records that same
            # command once. The replay itself does not append it.
            session.add_history(history_command)
            return history_command
        session = self.bridge.session
        normalized = str(command).strip()
        target = args[0] if args else None
        if _is_eeg_target(target) and normalized and session.ALLCOM and session.ALLCOM[-1] == normalized:
            self.bridge.pull_from_session()
            return target
        if normalized:
            session.add_history(command)
        else:
            session.clear_last_command()
        if _is_eeg_target(target):
            updated = eegh(normalized, target)
            self.bridge.pull_from_session()
            return updated
        self.bridge.pull_from_session()
        return normalized

    async def _record_after_replay(self, replay: Any, history_command: str) -> str:
        await replay
        self.bridge.session.add_history(history_command)
        return history_command

    def __repr__(self) -> str:
        return "<EEGPrep console eegh>"


def _is_eeg_target(target: Any) -> bool:
    if isinstance(target, dict):
        return True
    return isinstance(target, np.ndarray) and bool(target.dtype.names) and target.size > 0


class EEGPrepConsoleWorkspace:
    """Synchronize an IPython namespace with an :class:`EEGPrepSession`."""

    def __init__(
        self,
        session: EEGPrepSession,
        *,
        window: Any | None = None,
        refresh: Callable[[], None] | None = None,
        command_echo: Callable[[str], Any] | None = None,
        exports: Mapping[str, Any] | None = None,
        extension_runtime: ExtensionRuntime | None = None,
    ) -> None:
        self.session = session
        self.window = window
        self.refresh = refresh or getattr(window, "refresh", None)
        self.command_echo = command_echo
        self.extension_runtime = extension_runtime or ExtensionRuntime.empty()
        self.namespace: dict[str, Any] = {"np": np}
        self.session.console_namespace = self.namespace
        self._eegprep_proxy = ConsoleEEGPrepModule(self)
        self._wrapped_pop_exports: dict[str, ConsolePopFunction] = {}
        self._extension_pop_names: set[str] = set()
        self._syncing = False
        self._pop_updated_session = False
        self._pop_needs_source_history = False
        self._replaying_history = False
        self._gui_action_depth = 0
        self._bind_base_namespace()
        self._bind_exports(exports)
        self._bind_extension_exports()
        self.pull_from_session()
        self.session.add_change_listener(self._session_changed)
        self.session.add_command_echo_listener(self._echo_session_command)
        self.session.add_gui_action_listener(self._gui_action_event)

    def close(self) -> None:
        """Detach this workspace from session notifications."""
        if self.session.console_namespace is self.namespace:
            self.session.console_namespace = None
        self.session.remove_change_listener(self._session_changed)
        self.session.remove_command_echo_listener(self._echo_session_command)
        self.session.remove_gui_action_listener(self._gui_action_event)

    def pull_from_session(self) -> None:
        """Mirror session state into the console namespace."""
        self.namespace["eegprep"] = self._eegprep_proxy
        self.namespace.update(self._wrapped_pop_exports)
        self.namespace["EEG"] = self.session.EEG
        self.namespace["ALLEEG"] = self.session.ALLEEG
        self.namespace["CURRENTSET"] = self.session.current_set_value()
        self.namespace["ALLCOM"] = self.session.ALLCOM
        self.namespace["LASTCOM"] = self.session.LASTCOM
        self.namespace["STUDY"] = self.session.STUDY
        self.namespace["CURRENTSTUDY"] = self.session.CURRENTSTUDY

    def _push_study_assignments(self) -> bool:
        """Apply console-assigned ``STUDY`` and ``CURRENTSTUDY`` values to the session, return whether any changed."""
        changes: dict[str, Any] = {}
        study = self.namespace.get("STUDY", self.session.STUDY)
        if study is not self.session.STUDY and not isinstance(study, ConsoleStudyResult):
            changes["study"] = study
        currentstudy = self.namespace.get("CURRENTSTUDY", self.session.CURRENTSTUDY)
        if currentstudy != self.session.CURRENTSTUDY:
            changes["currentstudy"] = currentstudy
        if not changes:
            return False
        # Keep the namespace as it is: other names assigned in the same command are synced later.
        self._syncing = True
        try:
            self.session.apply_workspace_state(**changes)
        finally:
            self._syncing = False
        return True

    def after_execute(self, source: str, *, success: bool = True) -> None:
        """Push console-side workspace edits back into the session."""
        if not success:
            self.pull_from_session()
            return
        self._restore_imported_wrappers(source)
        namespace_eeg = self.namespace.get("EEG")
        if isinstance(namespace_eeg, ConsolePopResult):
            self.namespace["EEG"] = namespace_eeg.eeg
        if self._pop_updated_session:
            self._pop_updated_session = False
            if self._pop_needs_source_history:
                self._pop_needs_source_history = False
                command = source.strip()
                if command and not self._replaying_history:
                    self.session.add_history(command)
            study_changed = self._push_study_assignments()
            self.pull_from_session()
            if study_changed:
                self._refresh()
            return

        targets = _workspace_assignment_targets(source)
        if isinstance(namespace_eeg, ConsolePopResult) and not namespace_eeg.updated:
            # The call left the current EEG as it was (pop_saveset, a cancelled dialog, a deferred
            # browser): storing it would mark it unsaved and record a command that did nothing.
            targets.discard("EEG")
        history_command = "" if self._replaying_history else self._history_command_for_source(source, targets)
        eeg_changed = self._namespace_eeg_changed(targets)
        eeg = self.namespace.get("EEG") if eeg_changed else None
        pending_history = history_command
        changed = False

        if "ALLEEG" in targets or "CURRENTSET" in targets:
            alleeg = self.namespace.get("ALLEEG", [])
            if not isinstance(alleeg, list):
                raise ValueError("ALLEEG must be a list of EEG datasets")
            if "CURRENTSET" in targets:
                current = _normalize_currentset(self.namespace.get("CURRENTSET"))
            else:
                current = follow_dataset_selection(alleeg, self.session.EEG, self.session.CURRENTSET)
            command = "" if eeg_changed else pending_history
            self.session.apply_workspace_state(
                alleeg=alleeg,
                currentset=current,
                command=command,
                append_dataset_history=False,
            )
            if command:
                pending_history = ""
            changed = True

        if eeg_changed:
            if not _is_eeg_selection(eeg):
                raise ValueError("EEG must be an EEG dataset dictionary or a list of EEG dataset dictionaries")
            self._store_eeg(eeg, history_command)
            pending_history = ""
            changed = True
        elif "LASTCOM" in targets and not self._replaying_history:
            command = str(self.namespace.get("LASTCOM") or "").strip()
            if command and command != self.session.LASTCOM:
                self.session.add_history(command)
                pending_history = ""
                changed = True

        if "STUDY" in targets:
            study_kwargs: dict[str, Any] = {
                "study": self.namespace.get("STUDY"),
                "command": pending_history,
            }
            if "CURRENTSTUDY" in targets:
                study_kwargs["currentstudy"] = self.namespace.get("CURRENTSTUDY")
            self.session.apply_workspace_state(**study_kwargs)
            pending_history = ""
            changed = True
        elif "CURRENTSTUDY" in targets:
            self.session.apply_workspace_state(
                currentstudy=self.namespace.get("CURRENTSTUDY"),
                command=pending_history,
            )
            pending_history = ""
            changed = True

        if not self._replaying_history and changed and pending_history and pending_history != self.session.LASTCOM:
            self.session.add_history(pending_history)
        self.pull_from_session()
        if changed:
            self._refresh()

    def accept_pop_result(self, result: Any, args: tuple[Any, ...], kwargs: Mapping[str, Any] | None = None) -> Any:
        """Store a ``pop_*`` result in the current session when appropriate."""
        dataset_state = _extract_pop_dataset_state(result)
        if dataset_state is not None:
            alleeg, eeg, currentset, command = dataset_state
            self.session.apply_workspace_state(
                alleeg=alleeg,
                eeg=eeg,
                currentset=currentset,
                command=command,
                append_dataset_history=False,
            )
            self._pop_updated_session = True
            self.pull_from_session()
            self._refresh()
            return ConsoleDatasetResult(
                self.session.ALLEEG, self.session.EEG, self.session.current_set_value(), command
            )

        alleeg_state = _extract_pop_alleeg_state(result)
        if alleeg_state is not None:
            alleeg, command = alleeg_state
            self.session.apply_workspace_state(
                alleeg=alleeg,
                currentset=follow_dataset_selection(alleeg, self.session.EEG, self.session.CURRENTSET),
                command=command,
                append_dataset_history=False,
            )
            self._pop_updated_session = True
            self.pull_from_session()
            self._refresh()
            return ConsoleAllEegResult(self.session.ALLEEG, self.session.current_set_value(), command)

        study_state = _extract_pop_study_state(result)
        if study_state is not None:
            study, alleeg, command, includes_alleeg = study_state
            # eegh(n) records the replayed stack entry once itself (eegh.m:116-117).
            self.session.set_study(study, alleeg, command="" if self._replaying_history else command)
            self._pop_updated_session = True
            self.pull_from_session()
            self._refresh()
            return ConsoleStudyResult(study, alleeg, command, includes_alleeg=includes_alleeg)

        eeg, command = _extract_pop_eeg_and_command(result)
        if eeg is None:
            if command:
                self.session.add_history(command)
                self._pop_updated_session = True
            elif isinstance(result, tuple) and result and result[0] is None:
                # (None, '') is a cancelled window, so `EEG = pop_loadset()` keeps the current EEG.
                return ConsolePopResult(self.session.EEG, "", updated=False)
            return result
        should_store = bool(command) or eeg is not self.session.EEG
        if not should_store:
            return ConsolePopResult(eeg, command, updated=False)
        input_eeg = _first_call_eeg_argument(args, kwargs or {})
        new_dataset = not self.session.CURRENTSET or input_eeg is not self.session.EEG
        # Importers can write their own command. Repeated operations on an input EEG still count.
        already_recorded = False
        if new_dataset and command and isinstance(eeg, dict) and not _is_eeg_selection(input_eeg):
            history = eeg.get("history")
            if isinstance(history, str):
                last_line = next((line for line in reversed(history.splitlines()) if line.strip()), "")
                already_recorded = last_line == command
        self._store_eeg(eeg, command, new=new_dataset, record_dataset_history=not already_recorded)
        self._pop_updated_session = True
        self._pop_needs_source_history = not bool(command)
        self.pull_from_session()
        self._refresh()
        return ConsolePopResult(self.session.EEG, command, updated=True)

    def _bind_base_namespace(self) -> None:
        self.namespace.update({"eegprep": self._eegprep_proxy, "session": self.session, "window": self.window})
        self.namespace.update(_CONSOLE_COMMAND_EXPORTS)
        self.namespace["linspace"] = linspace
        self.namespace["eegh"] = ConsoleEegh(self)

    def _bind_exports(self, exports: Mapping[str, Any] | None) -> None:
        export_names = exports.keys() if exports is not None else eegprep.__all__
        for name in export_names:
            if name == "__version__":
                self.namespace[name] = eegprep.__version__
            elif name == "eegh":
                continue
            elif name in _SESSION_LAUNCHERS:
                function = getattr(eegprep, name) if exports is None else exports[name]
                self.namespace[name] = partial(function, session=self.session)
            elif name.startswith("pop_"):
                wrapped = ConsolePopFunction(name, self, None if exports is None else exports[name])
                self._wrapped_pop_exports[name] = wrapped
                self.namespace[name] = wrapped
            else:
                self.namespace[name] = LazyWorkspaceExport(name, None if exports is None else exports[name])

    def _bind_extension_exports(self) -> None:
        for name, resolver in self.extension_runtime.pop_function_resolvers().items():
            if name in self._wrapped_pop_exports:
                continue
            wrapped = ConsolePopFunction(name, self, resolver=resolver)
            self._wrapped_pop_exports[name] = wrapped
            self._extension_pop_names.add(name)
            self.namespace[name] = wrapped

    def _follow_window_extensions(self) -> None:
        """Take the plugins of the window once its manager has installed or removed one."""
        runtime = getattr(self.window, "extension_runtime", None)
        if runtime is None or runtime is self.extension_runtime:
            return
        for name in self._extension_pop_names:
            if self.namespace.get(name) is self._wrapped_pop_exports.pop(name):
                del self.namespace[name]
        self._extension_pop_names.clear()
        self.extension_runtime = runtime
        self._bind_extension_exports()

    def pop_wrapper(self, name: str) -> ConsolePopFunction:
        """Return the console-aware wrapper for a public ``pop_*`` function."""
        wrapped = self._wrapped_pop_exports.get(name)
        if wrapped is None:
            pop_function = self.extension_runtime.pop_function(name)
            resolver = pop_function.load if pop_function is not None else None
            wrapped = ConsolePopFunction(name, self, resolver=resolver)
            self._wrapped_pop_exports[name] = wrapped
        return wrapped

    def _session_changed(self, _session: EEGPrepSession) -> None:
        if not self._syncing:
            self.pull_from_session()

    def _namespace_eeg_changed(self, targets: set[str]) -> bool:
        return "EEG" in targets or self.namespace.get("EEG") is not self.session.EEG

    def _history_command_for_source(self, source: str, targets: set[str]) -> str:
        lastcom = str(self.namespace.get("LASTCOM") or "").strip()
        if lastcom and lastcom != self.session.LASTCOM:
            return lastcom
        if targets:
            return source.strip()
        return ""

    def _restore_imported_wrappers(self, source: str) -> None:
        for local_name, export_name in _eegprep_import_aliases(source).items():
            if export_name == "eegprep":
                self.namespace[local_name] = self._eegprep_proxy
            elif export_name.startswith("pop_"):
                self.namespace[local_name] = self.pop_wrapper(export_name)
            elif export_name in _SESSION_LAUNCHERS:
                self.namespace[local_name] = partial(getattr(eegprep, export_name), session=self.session)

    def _store_eeg(
        self,
        eeg: Any,
        command: str,
        *,
        new: bool = False,
        index: int | list[int] | None = None,
        record_dataset_history: bool = True,
    ) -> None:
        self._syncing = True
        try:
            self.session.store_current(
                eeg, new=new, command=command, index=index, record_dataset_history=record_dataset_history
            )
        finally:
            self._syncing = False

    def execute_history_command(self, command: str) -> Any:
        """Execute one command from this session's own history.

        This is the console equivalent of ``evalin('base', ALLCOM{n})``.
        ``command`` must already be an entry in the session history; other
        strings are refused. The call runs that entry and synchronizes
        workspace state without appending ``command``. ``eegh(n)`` records
        the stack entry once after this returns.

        Returns ``command``. A command with a top-level ``await`` is compiled as a
        coroutine, so an awaitable that runs it and resolves to ``command`` is
        returned instead.
        """
        if command not in self.session.ALLCOM:
            raise ValueError("only a command from the session history can be executed")
        source = _console_python_command(command)
        code = compile(source, "<eegprep-history>", "exec", flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT)
        if code.co_flags & inspect.CO_COROUTINE:
            return self._execute_history_coroutine(code, source, command)
        self._replaying_history = True
        try:
            exec(code, self.namespace)
            self.after_execute(source)
        finally:
            self._replaying_history = False
        return command

    async def _execute_history_coroutine(self, code: CodeType, source: str, command: str) -> str:
        await eval(code, self.namespace)
        # The flag covers only the synchronous bookkeeping: held across the await it would
        # also silence history recording for commands that run while the coroutine waits.
        self._replaying_history = True
        try:
            self.after_execute(source)
        finally:
            self._replaying_history = False
        return command

    def _refresh(self) -> None:
        if self.refresh is not None:
            self.refresh()

    def _native_file_dialogs(self) -> bool | None:
        # A pop_* call from the console opens the same file dialogs as the window's menus.
        dispatcher = getattr(self.window, "dispatcher", None)
        return getattr(dispatcher, "native_file_dialogs", None)

    def _echo_session_command(self, command: str) -> None:
        if self.command_echo is not None:
            self.command_echo(command)

    def _gui_action_event(self, event: str, _action: str) -> None:
        if event == "begin":
            self._gui_action_depth += 1
            return
        if event == "end":
            self._gui_action_depth = max(0, self._gui_action_depth - 1)
            if self._gui_action_depth == 0:
                _redraw_prompt()
                self._follow_window_extensions()


def run_console(
    argv: list[str] | None = None,
    *,
    shell_factory: Callable[[dict[str, Any], str], Any] | None = None,
    gui_launcher: Callable[..., Any] = gui,
) -> int:
    """Launch the EEGPrep GUI plus an IPython workspace console."""
    parser = argparse.ArgumentParser(description="Launch the EEGPrep GUI with a synchronized Python console.")
    parser.add_argument(
        "dataset", nargs="?", choices=tuple(SAMPLE_RECORDINGS), help="Load a continuous or epoched sample dataset"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also show EEGLAB's legacy menu items (option_allmenus), not needed for normal use",
    )
    parser.add_argument("--no-plugins", action="store_true", help="Hide plugin-contributed menu items")
    parser.add_argument(
        "--window-menu-bar",
        action="store_true",
        help="Keep menus inside the EEGPrep window instead of using the native macOS menu bar",
    )
    parser.add_argument(
        "--native-file-dialogs",
        action="store_true",
        help="Use platform-native file pickers instead of the stable Qt dialogs used by default in the console",
    )
    args = parser.parse_args(argv)

    load_eegprep_options()
    session = EEGPrepSession()
    if args.dataset:
        load_sample_dataset(session, args.dataset)
    try:
        window = gui_launcher(
            "full" if args.full else None,
            session=session,
            block=False,
            include_plugins=not args.no_plugins,
            native_menu_bar=False if args.window_menu_bar else None,
            native_file_dialogs=args.native_file_dialogs,
        )
    except RuntimeError as exc:
        if "PySide6" in str(exc):
            raise RuntimeError(
                "PySide6 is required for eegprep-console. Install it with "
                "`pip install eegprep[console]` or `uv sync --extra console`."
            ) from exc
        raise

    extension_runtime = getattr(window, "extension_runtime", None)
    if extension_runtime is None:
        extension_runtime = ExtensionRuntime.discover(include_plugins=not args.no_plugins)
    workspace = EEGPrepConsoleWorkspace(session, window=window, extension_runtime=extension_runtime)
    banner = _console_banner(extension_runtime)
    shell = (
        _IPythonShellAdapter(shell_factory(workspace.namespace, banner), workspace)
        if shell_factory is not None
        else _IPythonShellAdapter(_ipython_shell_factory(workspace.namespace, banner), workspace)
    )
    workspace.command_echo = shell.echo_gui_command
    try:
        shell()
    finally:
        workspace.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point for ``eegprep-console``."""
    return run_console(argv)


def _qt_inputhook(context: Any) -> None:
    global _QT_INPUTHOOK_LOOP
    if _QT_INPUTHOOK_LOOP is None:
        _QT_INPUTHOOK_LOOP = QtCore.QEventLoop()
    loop = _QT_INPUTHOOK_LOOP
    notifier = QtCore.QSocketNotifier(context.fileno(), QtCore.QSocketNotifier.Type.Read)

    def stop(*_args: Any) -> None:
        # Switch off at once: IPython leaves the notifier on, which spins inside a nested modal dialog loop.
        notifier.setEnabled(False)
        loop.exit()

    notifier.activated.connect(stop)
    try:
        if not context.input_is_ready():
            loop.exec()
    finally:
        notifier.setEnabled(False)
        notifier.activated.disconnect(stop)


def _ipython_shell_factory(namespace: dict[str, Any], banner: str) -> Any:
    try:
        module = importlib.import_module("IPython.terminal.embed")
        inputhooks = importlib.import_module("IPython.terminal.pt_inputhooks")
    except ImportError as exc:
        raise RuntimeError(
            "IPython is required for eegprep-console. Install it with "
            "`pip install eegprep[console]` or `uv sync --extra console`."
        ) from exc
    if sys.platform != "win32":
        inputhooks.register("qt", _qt_inputhook)
    shell = module.InteractiveShellEmbed(user_ns=namespace, banner1=banner, exit_msg="Leaving EEGPrep console.")
    shell.shortcuts = [TAB_ACCEPTS_SUGGESTION_SHORTCUT]
    shell.enable_tip = False
    return shell


class _IPythonShellAdapter:
    def __init__(self, shell: Any, workspace: EEGPrepConsoleWorkspace) -> None:
        self.shell = shell
        self.workspace = workspace

    def __call__(self) -> None:
        _make_shell_prompt_dynamic(self.shell)
        restore_logging = _install_prompt_safe_logging()
        restore_progress_logging = enable_eegprep_info_logging()
        # qtagg so figures are driven by the Qt loop; a bare enable_gui("qt")
        # leaves the default backend, which the loop can't drive.
        self.shell.enable_matplotlib("qt")
        # Interactive mode off: pop_* functions display via show_figures(), so
        # plot='off' opens no window and does not steal GUI focus.
        plt.ioff()

        def post_run_cell(result: Any) -> None:
            raw_cell = getattr(getattr(result, "info", None), "raw_cell", "")
            success = bool(getattr(result, "success", True))
            _safe_after_execute(self.workspace, raw_cell, success=success, write=sys.stderr.write)

        self.shell.events.register("post_run_cell", post_run_cell)
        try:
            self.shell()
        finally:
            restore_progress_logging()
            restore_logging()

    def echo_gui_command(self, command: str) -> None:
        """Record and display a GUI history command as console input."""
        line_number = int(getattr(self.shell, "execution_count", 1) or 1)
        console_command = _console_python_command(command)
        history_manager = getattr(self.shell, "history_manager", None)
        if history_manager is not None:
            history_manager.store_inputs(line_number, console_command, console_command)
        self.shell.execution_count = line_number + 1
        _terminal_write(_format_ipython_input(console_command, line_number), stream=sys.stderr)


def _console_banner(extension_runtime: ExtensionRuntime) -> str:
    lines = [
        "EEGPrep interactive console",
        "The GUI and these workspace names share one session: EEG, ALLEEG, CURRENTSET, ALLCOM, LASTCOM, STUDY, CURRENTSTUDY.",
    ]
    for record in extension_runtime.records:
        if not record.is_active or record.spec is None:
            continue
        # Mirrors EEGLAB's startup 'eeglab: adding "<plugin>" v<version>' lines.
        if record.source_type == ExtensionSourceType.BUNDLED:
            lines.append(f'eegprep: adding "{record.name}" v{eegprep.__version__} (bundled)')
        else:
            lines.append(f'eegprep: adding "{record.name}" v{record.spec.version}')
    return "\n".join(lines) + "\n"


def _format_ipython_input(command: str, line_number: int) -> str:
    return f"In [{line_number}]: {command.rstrip()}\n"


def _console_python_command(command: str) -> str:
    """Convert EEGLAB-style history text to pasteable Python console input."""
    text = command.strip()
    if text.startswith("%"):
        return "#" + text[1:]
    if text.startswith("#"):
        return text
    if text.endswith(";") and not _ends_with_python_comment(text):
        text = text[:-1].rstrip()
    if _is_figure_statement(text):
        return ""
    matlab = _is_matlab_history(text)
    statements = _split_history_statements(text, matlab)
    if len(statements) > 1:
        comment = _console_python_command(statements.pop()) if statements[-1].startswith(("%", "#")) else ""
        converted = [item for item in (_console_python_command(statement) for statement in statements) if item.strip()]
        return "  ".join(item for item in ("; ".join(converted), comment) if item)
    if matlab or not _is_python_input(text):
        text = _matlab_strings_to_python(text, matlab)
    text = _matlab_multi_assign_to_python(text)
    text = _matlab_cells_to_python_lists(text)
    text = _matlab_vectors_to_python_lists(text)
    text = _matlab_eeg_index_to_alleeg(text)
    text = _matlab_alleeg_field_to_python(text)
    text = _matlab_eeg_field_to_python(text)
    text = _pythonize_known_pop_arguments(text)
    text = _keywordize_console_pop_calls(text)
    return _normalise_python_command(text)


def _is_matlab_history(text: str) -> bool:
    """Tell MATLAB history from Python console input, which ``ALLCOM`` and ``EEG.history`` both hold.

    Text that Python parses is Python: its ``%`` is the modulo operator and a quote after a name
    opens a prefixed string. Anything else is MATLAB, where ``%`` starts a comment and that quote
    is a transpose.
    """
    if "%" not in text and "'" not in text:
        return False
    try:
        with warnings.catch_warnings():
            # A Windows path such as 'C:\\data' is an invalid escape for Python, and only a warning.
            warnings.simplefilter("ignore", SyntaxWarning)
            ast.parse(text)
    except SyntaxError:
        return True
    return False


def _is_python_input(text: str) -> bool:
    """Whether text that Python parses was typed as Python.

    The signs are a keyword argument, a ``['name']`` index, a dictionary with a string key, or
    strings that leave no valid Python once read as MATLAB (an escaped quote, a triple quote).
    EEGLAB history has none, so its strings are read as MATLAB (a backslash is an ordinary
    character, a doubled quote is one quote) and the strings of such a line are left as written.
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return False
        if any(
            (isinstance(node, ast.Call) and node.keywords)
            or (
                isinstance(node, ast.Subscript)
                and isinstance(node.slice, ast.Constant)
                and isinstance(node.slice.value, str)
            )
            or (
                isinstance(node, ast.Dict)
                and any(isinstance(key, ast.Constant) and isinstance(key.value, str) for key in node.keys)
            )
            for node in ast.walk(tree)
        ):
            return True
        try:
            ast.parse(_matlab_strings_to_python(text))
        except SyntaxError:
            return True
    return False


def _ends_with_python_comment(text: str) -> bool:
    """Whether a line of Python ends in a ``#`` comment, which keeps its last semicolon."""
    if "#" not in text or _is_matlab_history(text):
        return False
    return _split_history_statements(text)[-1].startswith("#")


def _is_matlab_transpose(text: str, index: int, last_transpose: int) -> bool:
    """Whether the quote at ``index`` follows a name, a closing bracket, a dot or another transpose."""
    if index == 0:
        return False
    previous = text[index - 1]
    return previous.isalnum() or previous in "_)]}." or last_transpose == index - 1


def _is_figure_statement(statement: str) -> bool:
    compact = statement.replace(" ", "")
    return compact in {"figure", "figure()"}


def _matlab_alleeg_field_to_python(text: str) -> str:
    """Translate ``ALLEEG(2).icaweights`` into ``ALLEEG[1]['icaweights']``."""

    def repl(match: re.Match[str]) -> str:
        return f"ALLEEG[{int(match.group(1)) - 1}]['{match.group(2)}']"

    return re.sub(r"\bALLEEG\((\d+)\)\.([A-Za-z_]\w*)", repl, text)


def _matlab_eeg_field_to_python(text: str) -> str:
    """Translate ``EEG.etc.eeglabvers`` into ``EEG['etc']['eeglabvers']``; method calls such as ``EEG.get(...)`` stay."""

    def repl(match: re.Match[str]) -> str:
        return "EEG" + "".join(f"['{name}']" for name in match.group(1).split(".")[1:])

    return _replace_outside_strings(text, _EEG_FIELD_PATTERN, repl)


def _matlab_eeg_index_to_alleeg(text: str) -> str:
    """Translate ``EEG([2, 1])`` into the console's ``ALLEEG`` list.

    ``pop_envtopo`` also receives those dataset numbers as ``subindices`` so
    the returned history can name the same datasets.
    """
    text = _pop_envtopo_dataset_indices(text)

    def repl(match: re.Match[str]) -> str:
        numbers = [int(float(token)) for token in match.group(1).replace(",", " ").split() if token]
        items = ", ".join(f"ALLEEG[{number - 1}]" for number in numbers)
        return f"[{items}]"

    return re.sub(r"\bEEG\(\[([0-9,\s]+)\]\)", repl, text)


def _pop_envtopo_dataset_indices(text: str) -> str:
    match = re.search(r"pop_envtopo\(\s*EEG\(\[([0-9,\s]+)\]\)", text)
    if match is None:
        return text
    numbers = [int(float(token)) for token in match.group(1).replace(",", " ").split() if token]
    items = ", ".join(f"ALLEEG[{number - 1}]" for number in numbers)
    indices = ", ".join(str(number) for number in numbers)
    replaced = f"{text[: match.start()]}pop_envtopo([{items}]{text[match.end() :]}"
    open_paren = replaced.find("(", match.start())
    close = _delimiter_end(replaced, open_paren, "(", ")")
    if close is None:
        return replaced
    return f"{replaced[:close]}, subindices=[{indices}]{replaced[close:]}"


def _split_history_statements(text: str, matlab: bool = False) -> list[str]:
    statements = []
    start = 0
    depth = 0
    index = 0
    last_transpose = -1
    while index < len(text):
        char = text[index]
        if matlab and char == "'" and _is_matlab_transpose(text, index, last_transpose):
            last_transpose = index
        elif char in {"'", '"'}:
            index = _string_end(text, index, matlab)
            continue
        elif char == "#" and not matlab:
            # Python comment: kept as written, after the statement it follows. A cell of several
            # lines is one statement, since its header does not parse alone.
            if "\n" not in text:
                statement = text[start:index].strip()
                if statement:
                    statements.append(statement)
                start = index
            break
        elif char in "([{":
            depth += 1
        elif char in ")]}":
            depth = max(0, depth - 1)
        elif char == ";" and depth == 0:
            statement = text[start:index].strip()
            if statement:
                statements.append(statement)
            start = index + 1
        elif char == "%" and matlab:
            # MATLAB comment, after a ";" as in eeg_checkset.m:1299 or right after the statement.
            statement = text[start:index].strip()
            if statement:
                statements.append(statement)
            start = index
            break
        index += 1
    statement = text[start:].strip()
    if statement:
        statements.append(statement)
    return statements or [text]


def _matlab_strings_to_python(text: str, matlab: bool = False) -> str:
    output = []
    index = 0
    last_transpose = -1
    while index < len(text):
        char = text[index]
        if char == '"':
            # A double-quoted string is no MATLAB character vector: Python text is kept as it
            # is, a MATLAB string ('"' doubled, no backslash escape) is written as its value.
            end = _string_end(text, index, matlab)
            literal = text[index:end]
            if matlab and len(literal) > 1 and literal.endswith('"'):
                literal = repr(literal[1:-1].replace('""', '"'))
            output.append(literal)
            index = end
            continue
        transpose = matlab and char == "'" and _is_matlab_transpose(text, index, last_transpose)
        if transpose:
            last_transpose = index
        if char != "'" or transpose:
            output.append(char)
            index += 1
            continue
        index += 1
        value = []
        while index < len(text):
            char = text[index]
            if char != "'":
                value.append(char)
                index += 1
                continue
            if index + 1 < len(text) and text[index + 1] == "'":
                value.append("'")
                index += 2
                continue
            index += 1
            break
        output.append(repr("".join(value)))
    return "".join(output)


def _matlab_multi_assign_to_python(text: str) -> str:
    match = _MATLAB_MULTI_ASSIGN_PATTERN.match(text)
    if not match:
        return text
    names = ", ".join(match.group(1).split())
    if names == "ALLEEG, EEG, CURRENTSET" and re.match(
        r"\s*(?:eegprep\.)?pop_(?:newset|copyset)\s*\(", text[match.end() :]
    ):
        names += ", LASTCOM"
    return f"{names} =" + text[match.end() :]


def _matlab_cells_to_python_lists(text: str) -> str:
    return _replace_matlab_delimited_lists(text, "{", "}")


def _matlab_vectors_to_python_lists(text: str) -> str:
    return _replace_matlab_delimited_lists(text, "[", "]")


def _replace_matlab_delimited_lists(text: str, open_char: str, close_char: str) -> str:
    output = []
    index = 0
    while index < len(text):
        char = text[index]
        if char in {"'", '"'}:
            end = _string_end(text, index)
            output.append(text[index:end])
            index = end
            continue
        if char != open_char:
            output.append(char)
            index += 1
            continue
        end = _delimiter_end(text, index, open_char, close_char)
        if end is None:
            output.append(char)
            index += 1
            continue
        original = text[index : end + 1]
        content = text[index + 1 : end]
        output.append(_format_matlab_list_content(content, original))
        index = end + 1
    return "".join(output)


def _format_matlab_list_content(content: str, original: str) -> str:
    content = content.strip()
    if not content:
        return "[]"
    rows = [row.strip() for row in content.split(";")]
    if not all(_is_matlab_list_row(row) for row in rows):
        tokens = _matlab_value_tokens(content)
        if tokens is None:
            return original
        formatted = []
        for token in tokens:
            if token.startswith("["):
                formatted.append(_format_matlab_list_content(token[1:-1], token))
            else:
                formatted.append(_pythonize_matlab_number(token).removeprefix("*"))
        return "[" + ", ".join(formatted) + "]"
    if len(rows) == 1 and (expression := _matlab_colon_range(content)) is not None:
        return expression
    formatted_rows = [_comma_join_matlab_row(row) for row in rows]
    if len(formatted_rows) == 1:
        return f"[{formatted_rows[0]}]"
    return "[" + ", ".join(f"[{row}]" for row in formatted_rows) + "]"


def _delimiter_end(text: str, start: int, open_char: str, close_char: str) -> int | None:
    depth = 0
    index = start
    while index < len(text):
        char = text[index]
        if char in {"'", '"'}:
            index = _string_end(text, index)
            continue
        if char == open_char:
            depth += 1
        elif char == close_char:
            depth -= 1
            if depth == 0:
                return index
        index += 1
    return None


def _string_end(text: str, start: int, matlab: bool = False) -> int:
    """Index after the string that opens at ``start``.

    A MATLAB string has no backslash escape (``'C:\\data\\'`` ends at its second quote) and keeps
    a doubled quote; in any other text a backslash escapes the next character and three quotes
    open a string that ends at the next three.
    """
    quote = text[start]
    if not matlab and text.startswith(quote * 3, start):
        quote *= 3
    index = start + len(quote)
    while index < len(text):
        char = text[index]
        if matlab and char == quote and text[index + 1 : index + 2] == quote:
            index += 2
        elif not matlab and char == "\\":
            index += 2
        elif text.startswith(quote, index):
            return index + len(quote)
        else:
            index += 1
    return len(text)


def _matlab_value_tokens(content: str) -> list[str] | None:
    tokens = []
    index = 0
    length = len(content)
    while index < length:
        while index < length and content[index] in " ,":
            index += 1
        if index >= length:
            break
        char = content[index]
        if char in {"'", '"'}:
            end = _string_end(content, index)
            tokens.append(content[index:end])
            index = end
            continue
        if char in "[({":
            close = {"[": "]", "(": ")", "{": "}"}[char]
            end = _delimiter_end(content, index, char, close)
            if end is None:
                return None
            tokens.append(content[index : end + 1])
            index = end + 1
            continue
        end = index
        while end < length and content[end] not in " ,[{(":
            end += 1
        token = content[index:end]
        if not (_is_python_literal_token(token) or _matlab_colon_range(token) is not None):
            return None
        tokens.append(token)
        index = end
    return tokens or None


def _is_matlab_list_row(row: str) -> bool:
    if not row:
        return True
    return all(
        _is_python_literal_token(token) or _matlab_colon_range(token) is not None
        for token in row.replace(",", " ").split()
    )


def _pythonize_matlab_number(token: str) -> str:
    lowered = token.lower()
    if lowered == "nan":
        return 'float("nan")'
    if lowered in {"inf", "+inf"}:
        return 'float("inf")'
    if lowered == "-inf":
        return 'float("-inf")'
    expression = _matlab_colon_range(token)
    if expression is not None:
        return f"*{expression}"
    return token


def _comma_join_matlab_row(row: str) -> str:
    return ", ".join(_pythonize_matlab_number(token) for token in row.replace(",", " ").split())


def _matlab_colon_range(token: str) -> str | None:
    parts = token.split(":")
    if len(parts) not in (2, 3) or not all(
        re.fullmatch(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?", part) for part in parts
    ):
        return None
    if all(re.fullmatch(r"[+-]?\d+", part) for part in parts):
        values = [int(part) for part in parts]
        start, step, stop = (values[0], 1, values[1]) if len(values) == 2 else values
        if step == 0:
            raise ValueError("Console history: colon range step must be nonzero.")
        end = stop + (1 if step > 0 else -1)
        return f"list(range({start}, {end}, {step}))"
    return repr(parse_numeric_sequence(token))


def _is_python_literal_token(token: str) -> bool:
    if not token:
        return False
    if token in {"True", "False", "None"}:
        return True
    try:
        float(token)
    except ValueError:
        return token.startswith(("'", '"')) and token.endswith(("'", '"'))
    return True


def _replace_outside_strings(text: str, pattern: re.Pattern[str], replacement: Callable[[re.Match[str]], str]) -> str:
    output = []
    cursor = 0
    for start, end in _string_spans(text):
        output.append(pattern.sub(replacement, text[cursor:start]))
        output.append(text[start:end])
        cursor = end
    output.append(pattern.sub(replacement, text[cursor:]))
    return "".join(output)


def _string_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    index = 0
    while index < len(text):
        if text[index] not in {"'", '"'}:
            index += 1
            continue
        start = index
        index = _string_end(text, index)
        spans.append((start, index))
    return spans


def _pythonize_known_pop_arguments(text: str) -> str:
    text = _pythonize_pop_interp_channels(text)
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    converter = _ConsoleCommandArgumentConverter()
    tree = converter.visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) if converter.changed else text


def _pythonize_pop_interp_channels(text: str) -> str:
    def replacement(match: re.Match[str]) -> str:
        channels = [int(token) for token in match.group(2).replace(",", " ").split()]
        return f"{match.group(1)}{channels}"

    return _replace_outside_strings(text, _POP_INTERP_CHANNELS_PATTERN, replacement)


def _keywordize_console_pop_calls(text: str) -> str:
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return text
    converter = _ConsoleCommandKeywordizer()
    tree = converter.visit(tree)
    ast.fix_missing_locations(tree)
    return ast.unparse(tree) if converter.changed else text


def _normalise_python_command(text: str) -> str:
    try:
        return _normalise_tuple_assignment_targets(ast.unparse(ast.parse(text)).strip())
    except SyntaxError:
        return text


def _normalise_tuple_assignment_targets(text: str) -> str:
    return _TUPLE_ASSIGNMENT_TARGET_PATTERN.sub(lambda match: f"{match.group(1)}{match.group(2)} =", text)


def _chanedit_history_info(info: ast.Call) -> ast.Dict:
    # MATLAB wraps each nonnumeric field of a scalar struct in a singleton cell.
    values = []
    for value in info.args[1::2]:
        if isinstance(value, (ast.List, ast.Set)) and len(value.elts) == 1:
            value = value.elts[0]
        if isinstance(value, ast.Call) and _console_call_name(value.func) == "strvcat":
            lines = [arg.value for arg in value.args if isinstance(arg, ast.Constant) and isinstance(arg.value, str)]
            if len(lines) == len(value.args):
                width = max(map(len, lines), default=0)
                value = ast.List(elts=[ast.Constant(line.ljust(width)) for line in lines if line], ctx=ast.Load())
        elif isinstance(value, ast.Call) and _console_call_name(value.func) == "struct":
            # Nested cells still parse as sets. Read their ordered syntax before
            # Python can discard repeated values in a fiducial column.
            fields = value.args[::2]
            columns = [item.elts if isinstance(item, ast.Set) else [item] for item in value.args[1::2]]
            rows = [ast.Dict(keys=fields, values=list(row)) for row in zip(*columns, strict=True)]
            value = ast.List(elts=rows, ctx=ast.Load())
        values.append(value)
    return ast.Dict(keys=info.args[::2], values=values)


class _ConsoleCommandArgumentConverter(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if not isinstance(node.func, ast.Name):
            return node
        if node.func.id == "pop_select":
            self._convert_pop_select(node)
        elif node.func.id == "pop_chanedit" and len(node.args) > 1:
            info = node.args[1]
            if isinstance(info, ast.Call) and _console_call_name(info.func) == "struct":
                node.args[1] = _chanedit_history_info(info)
                self.changed = True
        return node

    def _convert_pop_select(self, node: ast.Call) -> None:
        # pop_select history is name/value pairs after EEG (no positional
        # selection arg). Channel selections are 1-based in EEGLAB history but
        # the Python API is 0-based, so zero-base the numeric channel lists to
        # preserve the selected channels; named selections pass through.
        for index in range(1, len(node.args) - 1, 2):
            key = self._string_constant(node.args[index])
            if key in {"channel", "nochannel", "rmchannel"}:
                node.args[index + 1] = self._zero_base_channel_arg(node.args[index + 1])

    def _zero_base_channel_arg(self, node: ast.AST) -> ast.AST:
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "list"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Call)
            and isinstance(node.args[0].func, ast.Name)
            and node.args[0].func.id == "range"
            and len(node.args[0].args) == 3
        ):
            bounds = node.args[0].args
            self.changed = True
            bounds[:2] = [ast.BinOp(left=bound, op=ast.Sub(), right=ast.Constant(value=1)) for bound in bounds[:2]]
            return node
        if isinstance(node, ast.List):
            if any(isinstance(item, ast.Starred) for item in node.elts):
                node.elts = [
                    ast.Starred(value=self._zero_base_channel_arg(item.value), ctx=ast.Load())
                    if isinstance(item, ast.Starred)
                    else self._zero_base_channel_arg(item)
                    for item in node.elts
                ]
                return node
            values = [_numeric_ast_constant_value(item) for item in node.elts]
            if not all(value is not None for value in values):
                return node
            self.changed = True
            return ast.List(
                elts=[ast.Constant(value=int(float(value)) - 1) for value in values],
                ctx=node.ctx,
            )
        value = _numeric_ast_constant_value(node)
        if value is not None:
            self.changed = True
            return ast.Constant(value=int(float(value)) - 1)
        return node

    @staticmethod
    def _string_constant(node: ast.AST) -> str | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return node.value.lower()
        return None


class _ConsoleCommandKeywordizer(ast.NodeTransformer):
    def __init__(self) -> None:
        self.changed = False

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        function_name = _console_call_name(node.func)
        if function_name is None or not function_name.startswith("pop_"):
            return node
        function = _resolve_eegprep_callable(function_name)
        if function is None:
            return node
        return self._keywordize_call(node, function)

    def _keywordize_call(self, node: ast.Call, function: Callable[..., Any]) -> ast.Call:
        try:
            parameters = list(inspect.signature(function).parameters.values())
        except (TypeError, ValueError):
            return node
        positional_parameters = [
            parameter
            for parameter in parameters
            if parameter.kind in {inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD}
        ]
        accepts_var_keywords = any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in parameters)
        keyword_parameters = {
            parameter.name
            for parameter in parameters
            if parameter.kind in {inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY}
        }
        existing_keywords = {keyword.arg for keyword in node.keywords if keyword.arg is not None}
        kept_args: list[ast.expr] = []
        converted_keywords: list[ast.keyword] = []
        arg_index = 0
        while arg_index < len(node.args) and arg_index < len(positional_parameters):
            arg = node.args[arg_index]
            parameter = positional_parameters[arg_index]
            option_key = _option_pair_key(arg)
            if (
                option_key is not None
                and arg_index + 1 < len(node.args)
                and _can_pass_keyword(option_key, keyword_parameters, accepts_var_keywords)
            ):
                break
            if (
                parameter.kind == inspect.Parameter.POSITIONAL_ONLY
                or parameter.name in existing_keywords
                or _is_workspace_argument(parameter.name, arg)
            ):
                kept_args.append(arg)
            else:
                converted_keywords.append(ast.keyword(arg=parameter.name, value=arg))
            arg_index += 1

        option_keywords, leftover_args = _keywordize_option_pairs(
            node.args[arg_index:],
            accepts_var_keywords=accepts_var_keywords,
            keyword_parameters=keyword_parameters,
            existing_keywords=existing_keywords | {keyword.arg for keyword in converted_keywords},
        )
        if leftover_args and (converted_keywords or option_keywords):
            return node
        if not converted_keywords and not option_keywords:
            return node
        self.changed = True
        node.args = kept_args + leftover_args
        node.keywords = converted_keywords + option_keywords + node.keywords
        return node


def _keywordize_option_pairs(
    args: list[ast.expr],
    *,
    accepts_var_keywords: bool,
    keyword_parameters: set[str],
    existing_keywords: set[str | None],
) -> tuple[list[ast.keyword], list[ast.expr]]:
    keywords: list[ast.keyword] = []
    index = 0
    while index + 1 < len(args):
        key = _option_pair_key(args[index])
        if (
            key is None
            or key in existing_keywords
            or not _can_pass_keyword(key, keyword_parameters, accepts_var_keywords)
        ):
            break
        keywords.append(ast.keyword(arg=key, value=args[index + 1]))
        existing_keywords.add(key)
        index += 2
    return keywords, args[index:]


def _option_pair_key(node: ast.expr) -> str | None:
    if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
        return None
    key = node.value.strip().lower()
    if not _PYTHON_IDENTIFIER_PATTERN.match(key):
        return None
    return key


def _can_pass_keyword(key: str, keyword_parameters: set[str], accepts_var_keywords: bool) -> bool:
    return accepts_var_keywords or key in keyword_parameters


def _is_workspace_argument(parameter_name: str, arg: ast.expr) -> bool:
    return (
        parameter_name.upper() in WORKSPACE_NAMES
        and isinstance(arg, ast.Name)
        and arg.id.upper() == parameter_name.upper()
    )


def _console_call_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "eegprep":
        return node.attr
    return None


def _resolve_eegprep_callable(name: str) -> Callable[..., Any] | None:
    try:
        value = getattr(eegprep, name)
    except AttributeError:
        value = _CONSOLE_COMMAND_EXPORTS.get(name)
        if value is None:
            return None
    return value if callable(value) else None


def _numeric_ast_constant_value(node: ast.AST) -> int | float | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    return None


def _make_shell_prompt_dynamic(shell: Any) -> None:
    if getattr(shell, "_eegprep_dynamic_prompt", False):
        return
    extra_prompt_options = getattr(shell, "_extra_prompt_options", None)
    prompts = getattr(shell, "prompts", None)
    if not callable(extra_prompt_options) or prompts is None:
        return
    try:
        formatted_text = importlib.import_module("prompt_toolkit.formatted_text")
    except ImportError:
        return

    def dynamic_extra_prompt_options(*args: Any, **kwargs: Any) -> dict[str, Any]:
        options = extra_prompt_options(*args, **kwargs)
        options["message"] = lambda: formatted_text.PygmentsTokens(prompts.in_prompt_tokens())
        return options

    shell._extra_prompt_options = dynamic_extra_prompt_options
    shell._eegprep_dynamic_prompt = True


class _PromptSafeStream:
    def __init__(self, stream: Any) -> None:
        self.stream = stream

    def write(self, message: str) -> int:
        if message:
            _terminal_write(message, stream=self.stream)
        return len(message)

    def flush(self) -> None:
        if self.stream is not None:
            self.stream.flush()

    def isatty(self) -> bool:
        return bool(getattr(self.stream, "isatty", lambda: False)())

    def fileno(self) -> int:
        return self.stream.fileno()

    @property
    def encoding(self) -> str | None:
        return getattr(self.stream, "encoding", None)

    @property
    def errors(self) -> str | None:
        return getattr(self.stream, "errors", None)


def _install_prompt_safe_logging() -> Callable[[], None]:
    patched: list[tuple[logging.StreamHandler[Any], Any]] = []
    for logger in _logging_tree():
        for handler in logger.handlers:
            if not isinstance(handler, logging.StreamHandler) or isinstance(handler, logging.FileHandler):
                continue
            original_stream = handler.stream
            if (
                original_stream is None
                or getattr(original_stream, "closed", False)
                or isinstance(original_stream, _PromptSafeStream)
            ):
                continue
            handler.setStream(_PromptSafeStream(original_stream))
            patched.append((handler, original_stream))
    original_emit = logging.StreamHandler.emit

    def emit(handler: logging.StreamHandler[Any], record: logging.LogRecord) -> None:
        if isinstance(handler, logging.FileHandler) or isinstance(handler.stream, _PromptSafeStream):
            original_emit(handler, record)
            return
        try:
            message = handler.format(record)
            _terminal_write(message + handler.terminator, stream=handler.stream)
            handler.flush()
        except RecursionError:
            raise
        except Exception:
            handler.handleError(record)

    logging.StreamHandler.emit = emit
    original_showwarning = warnings.showwarning

    def showwarning(
        message: Warning | str,
        category: type[Warning],
        filename: str,
        lineno: int,
        file: Any | None = None,
        line: str | None = None,
    ) -> None:
        output = file or sys.stderr
        formatted = warnings.formatwarning(message, category, filename, lineno, line)
        _terminal_write(formatted, stream=output)

    warnings.showwarning = showwarning

    def restore() -> None:
        logging.StreamHandler.emit = original_emit
        for handler, original_stream in patched:
            handler.setStream(original_stream)
        warnings.showwarning = original_showwarning

    return restore


def _logging_tree() -> list[logging.Logger]:
    loggers = [logging.getLogger()]
    for logger in logging.root.manager.loggerDict.values():
        if isinstance(logger, logging.Logger):
            loggers.append(logger)
    return loggers


def _terminal_write(message: str, *, stream: Any | None = None) -> None:
    output = _terminal_stream(stream or sys.stdout)
    on_main_thread = threading.current_thread() is threading.main_thread()
    app = _running_prompt_app() if on_main_thread else None
    if app is not None:
        app.renderer.erase()
    _write_terminal_direct(message, output)
    if on_main_thread:
        _redraw_prompt()


def _terminal_stream(stream: Any) -> Any:
    try:
        patch_stdout = importlib.import_module("prompt_toolkit.patch_stdout")
    except ImportError:
        return stream
    if isinstance(stream, patch_stdout.StdoutProxy):
        original = stream.original_stdout
        return stream if original is None else original
    return stream


def _running_prompt_app() -> Any | None:
    try:
        app_module = importlib.import_module("prompt_toolkit.application")
    except ImportError:
        return None
    app = app_module.get_app_or_none()
    if app is not None and app.is_running:
        return app
    return None


def _redraw_prompt() -> None:
    global _PENDING_PROMPT_REDRAW
    if (
        _PENDING_PROMPT_REDRAW is not None
        and not _PENDING_PROMPT_REDRAW.done()
        and not _PENDING_PROMPT_REDRAW.get_loop().is_closed()
    ):
        return
    if _running_prompt_app() is None:
        return
    app_module = importlib.import_module("prompt_toolkit.application")
    future = app_module.run_in_terminal(lambda: None)
    if isinstance(future, asyncio.Future):
        _PENDING_PROMPT_REDRAW = future


def _write_terminal_direct(message: str, output: Any) -> None:
    prefix = ANSI_CLEAR_LINE if _is_tty(output) else "\n"
    output.write(f"{prefix}{message}")
    output.flush()


def _is_tty(stream: Any) -> bool:
    return bool(getattr(stream, "isatty", lambda: False)())


def _safe_after_execute(
    workspace: EEGPrepConsoleWorkspace,
    source: str,
    *,
    success: bool,
    write: Callable[[str], Any],
) -> None:
    try:
        workspace.after_execute(source, success=success)
    except Exception as exc:
        workspace.pull_from_session()
        write(f"EEGPrep workspace sync failed: {exc}\n")


def _accepts_return_com(function: Callable[..., Any]) -> bool:
    try:
        return "return_com" in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def _extract_pop_eeg_and_command(result: Any) -> tuple[Any | None, str]:
    if isinstance(result, tuple):
        command = str(result[1]).strip() if len(result) > 1 and isinstance(result[1], str) else ""
        if _history_only_command(command):
            return None, command
        if result and _is_eeg_selection(result[0]):
            return result[0], command
        return None, command
    if _is_eeg_selection(result):
        return result, ""
    if isinstance(result, str):
        return None, result.strip()
    return None, ""


def _extract_pop_alleeg_state(result: Any) -> tuple[list[Any], str] | None:
    """Recognize an ``(ALLEEG, command)`` result such as ``pop_delset``'s.

    The command names its assignment target, so ``ALLEEG = pop_delset( ALLEEG, [2] );``
    is distinguishable from a ``pop_*`` that returns a list of selected datasets. Without
    this the returned list is either discarded (a deleted slot fails ``_is_eeg_selection``)
    or mistaken for new datasets and appended.
    """
    if not isinstance(result, tuple) or len(result) != 2:
        return None
    alleeg, command = result
    if not isinstance(alleeg, list) or not isinstance(command, str):
        return None
    if not _ALLEEG_ASSIGNMENT_PATTERN.match(command):
        return None
    if not all(isinstance(item, dict) and (not item or _is_eeg_selection(item)) for item in alleeg):
        return None
    return alleeg, command.strip()


def _extract_pop_dataset_state(result: Any) -> tuple[list[dict[str, Any]], Any, Any, str] | None:
    if not isinstance(result, tuple) or len(result) < 4:
        return None
    alleeg, eeg, currentset, command = result[0], result[1], result[2], result[3]
    if not isinstance(alleeg, list) or not _is_eeg_selection(eeg) or not isinstance(command, str):
        return None
    return alleeg, eeg, currentset, command.strip()


def _extract_pop_study_state(
    result: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]] | None, str, bool] | None:
    if not isinstance(result, tuple) or not result:
        return None
    study = result[0]
    if not _is_study_selection(study):
        return None
    if len(result) >= 3 and isinstance(result[1], list) and isinstance(result[2], str):
        return study, result[1], result[2].strip(), True
    if len(result) >= 2 and isinstance(result[1], str):
        return study, None, result[1].strip(), False
    return None


def _first_call_eeg_argument(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> Any | None:
    if args:
        return args[0]
    return kwargs.get("EEG")


def _pop_eegplot_reject_argument(function: Callable[..., Any], args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int:
    bound = inspect.signature(function).bind_partial(*args, **kwargs)
    return int(bound.arguments.get("reject", 1))


def _is_eeg_selection(value: Any) -> bool:
    if isinstance(value, dict):
        return "data" in value and any(key in value for key in _EEG_CORE_FIELDS)
    return isinstance(value, list) and bool(value) and all(_is_eeg_selection(item) for item in value)


def _history_only_command(command: str) -> bool:
    return command.lstrip().startswith("LASTCOM")


def _is_study_selection(value: Any) -> bool:
    return (
        isinstance(value, dict)
        and not _is_eeg_selection(value)
        and any(key in value for key in ("datasetinfo", "design", "cluster", "changrp", "currentdesign"))
    )


def _normalize_currentset(value: Any) -> list[int]:
    try:
        return normalize_dataset_indices(value)
    except ValueError as exc:
        raise ValueError("CURRENTSET must be a 1-based integer or list of integers") from exc


_IN_PLACE_MUTATION_METHODS = frozenset(
    {"append", "clear", "extend", "fill", "insert", "pop", "remove", "reverse", "sort", "update"}
)
_IN_PLACE_SYNC_ROOTS = frozenset({"ALLEEG", "CURRENTSET", "EEG", "STUDY"})


def _workspace_assignment_targets(source: str) -> set[str]:
    """Return workspace roots assigned to or mutated by a known method call.

    Method calls must be rooted directly in a syncable workspace name. Mutations
    through aliases or free functions are intentionally outside this boundary.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return set()
    targets: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            raw_targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for target in raw_targets:
                targets.update(root for root in _target_root_names(target) if root in WORKSPACE_NAMES)
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in _IN_PLACE_MUTATION_METHODS
        ):
            targets.update(_target_root_names(node.func.value) & _IN_PLACE_SYNC_ROOTS)
    return targets


def _eegprep_import_aliases(source: str) -> dict[str, str]:
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return {}
    aliases: dict[str, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "eegprep":
                    aliases[alias.asname or "eegprep"] = "eegprep"
        elif isinstance(node, ast.ImportFrom) and node.module == "eegprep":
            for alias in node.names:
                if alias.name.startswith("pop_") or alias.name in _SESSION_LAUNCHERS:
                    aliases[alias.asname or alias.name] = alias.name
    return aliases


def _target_root_names(node: ast.AST) -> set[str]:
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        roots: set[str] = set()
        for item in node.elts:
            roots.update(_target_root_names(item))
        return roots
    if isinstance(node, ast.Subscript):
        return _target_root_names(node.value)
    if isinstance(node, ast.Attribute):
        return _target_root_names(node.value)
    return set()


if __name__ == "__main__":
    raise SystemExit(main())
