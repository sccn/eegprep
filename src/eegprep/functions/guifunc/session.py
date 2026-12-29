"""State container for the EEGPrep EEGLAB-style GUI."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from contextlib import contextmanager
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator, NamedTuple

import numpy as np

from eegprep.functions.adminfunc.eegh import eegh
from eegprep.functions.adminfunc.eeg_retrieve import eeg_retrieve
from eegprep.functions.adminfunc.eeg_store import eeg_store
from eegprep.functions.adminfunc.pop_delset import pop_delset
from eegprep.functions.adminfunc.storage import (
    MemmapData,
    OffloadedData,
    dataset_with_loaded_data,
    offload_storedisk_datasets,
)
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.studyfunc._study_utils import refresh_study_summaries


_UNSET = object()
# Top-level dataset fields that do not make an asynchronous result stale: the result
# was computed from the same data whether or not a command was recorded in its
# history or the dataset was marked saved in the meantime.
_FRESHNESS_IGNORED_FIELDS = frozenset({"history", "saved"})
_DIGEST_CHUNK_ELEMENTS = 1 << 20
_AWAITED_POP_COMMAND = re.compile(
    r"(?P<assignment>\w+|\[[\w\s,]+\])\s*=\s*await\s+(?P<function>pop_\w+?)_async\s*\((?P<arguments>.*)\)\s*;"
)
_AWAIT_WORD = re.compile(r"\bawait\b")


class DatasetStateToken(NamedTuple):
    """Selection and content digest captured by :meth:`EEGPrepSession.dataset_state_token`."""

    currentset: tuple[int, ...]
    content_digest: bytes


def eeglab_history_command(command: str) -> str:
    """Return the form of ``command`` that MATLAB EEGLAB can replay from a dataset's history.

    ``EEG = await pop_iclabel_async(EEG, 'default');`` becomes
    ``EEG = pop_iclabel(EEG, 'default');``. The awaitable form exists only so that
    ``eegprep-console`` can replay a command from ``ALLCOM``; a dataset's ``history``
    travels with a saved ``.set`` file into MATLAB EEGLAB, which has no ``await`` and
    no ``pop_*_async`` functions. Only a command that is exactly one such statement on one
    line, assigning to a name or a list of names, is rewritten; anything else, including text
    that merely mentions ``await`` and a second statement or ``await`` after the first
    call, comes back unchanged.
    """
    stripped = command.strip()
    match = _AWAITED_POP_COMMAND.fullmatch(stripped)
    if match is None or "\n" in stripped:
        return command
    arguments = _without_string_literals(match["arguments"])
    if arguments is None or ";" in arguments or _AWAIT_WORD.search(arguments) or not _balanced(arguments):
        return command
    return f"{match['assignment']} = {match['function']}({match['arguments']});"


def _without_string_literals(text: str) -> str | None:
    """Return MATLAB ``text`` with its string literals replaced by ``S``, or ``None`` if one is unterminated.

    A ``'`` that follows an operand (a name, a closing bracket or another transpose) is a
    transpose, not the start of a string.
    """
    kept: list[str] = []
    previous = ""
    index = 0
    while index < len(text):
        char = text[index]
        if char in "'\"" and not (char == "'" and previous and (previous.isalnum() or previous in "_)]}'.")):
            end = index + 1
            while end < len(text) and not (text[end] == char and text[end + 1 : end + 2] != char):
                end += 2 if text[end] == char else 1
            if end >= len(text):
                return None
            kept.append("S")
            previous = "S"
            index = end + 1
            continue
        kept.append(char)
        if not char.isspace():
            previous = char
        index += 1
    return "".join(kept)


def _balanced(text: str) -> bool:
    """Return whether every ``)`` in ``text`` closes an earlier ``(`` and every ``(`` is closed."""
    depth = 0
    for char in text:
        depth += (char == "(") - (char == ")")
        if depth < 0:
            return False
    return depth == 0


def has_eeg_data(eeg: Any) -> bool:
    """Return whether an EEG-like object contains non-empty data."""
    if not isinstance(eeg, dict):
        return False
    data = eeg.get("data")
    if data is None:
        return False
    if isinstance(data, np.ndarray):
        return data.size > 0
    if isinstance(data, list):
        return len(data) > 0
    return True


def _datasets_digest(datasets: Iterable[dict[str, Any]]) -> bytes:
    digest = hashlib.blake2b(digest_size=16)
    for dataset in datasets:
        digest.update(b"dataset{")
        for key in sorted(dataset, key=str):
            if key in _FRESHNESS_IGNORED_FIELDS:
                continue
            _update_digest(str(key), digest, set())
            _update_digest(dataset[key], digest, set())
        digest.update(b"}")
    return digest.digest()


def _update_digest(value: Any, digest: hashlib.blake2b, seen: set[int]) -> None:
    if isinstance(value, (dict, list, tuple)):
        if id(value) in seen:
            digest.update(b"<cycle>")
            return
        seen.add(id(value))
        if isinstance(value, dict):
            digest.update(b"dict{")
            for key in sorted(value, key=str):
                _update_digest(str(key), digest, seen)
                _update_digest(value[key], digest, seen)
            digest.update(b"}")
        else:
            digest.update(b"list[")
            for item in value:
                _update_digest(item, digest, seen)
            digest.update(b"]")
        seen.remove(id(value))
        return
    if isinstance(value, MemmapData):
        value = np.asarray(value)
    if isinstance(value, np.ndarray):
        _update_array_digest(value, digest, seen)
        return
    digest.update(type(value).__name__.encode())
    digest.update(repr(value).encode())


def _update_array_digest(array: np.ndarray, digest: hashlib.blake2b, seen: set[int]) -> None:
    digest.update(f"ndarray{array.dtype!r}{array.shape}".encode())
    if array.dtype.hasobject:
        # An object array can hold itself, so it needs the same cycle guard as a container.
        if id(array) in seen:
            digest.update(b"<cycle>")
            return
        seen.add(id(array))
        _update_digest(array.tolist(), digest, seen)
        seen.remove(id(array))
        return
    # Fortran-ordered arrays, the usual layout of EEG data read from disk, are hashed
    # through their C-ordered transpose so neither layout is copied. The layout tag
    # keeps the two traversal orders from colliding.
    transposed = array.flags.f_contiguous and not array.flags.c_contiguous
    digest.update(b"F" if transposed else b"C")
    # Buffered chunks bound memory use for strided views; contiguous data is read in place.
    for chunk in np.nditer(
        array.T if transposed else array,
        flags=("external_loop", "buffered", "zerosize_ok"),
        order="C",
        buffersize=_DIGEST_CHUNK_ELEMENTS,
    ):
        digest.update(np.ascontiguousarray(chunk))


def normalize_dataset_indices(indices: Any, *, allow_empty: bool = True) -> list[int]:
    """Normalize EEGLAB-facing 1-based dataset indices for session state.

    Empty selection is represented by ``None``, ``""``, scalar ``0``, an empty
    iterable, or a single-item iterable containing ``0`` when ``allow_empty`` is
    true. Mixed non-positive entries such as ``[0, 1]`` are invalid.
    """
    if indices is None or (isinstance(indices, str) and indices == ""):
        if allow_empty:
            return []
        raise ValueError("Dataset selection must contain at least one index")
    if isinstance(indices, bool):
        raise ValueError("Dataset indices must be 1-based integers")
    if isinstance(indices, np.ndarray):
        values = [indices.item()] if indices.ndim == 0 else indices.ravel().tolist()
    elif isinstance(indices, (int, np.integer)):
        values = [int(indices)]
    elif isinstance(indices, (float, np.floating)):
        if not float(indices).is_integer():
            raise ValueError("Dataset indices must be integers")
        values = [int(indices)]
    elif isinstance(indices, Iterable) and not isinstance(indices, (str, bytes, dict)):
        values = list(indices)
    else:
        raise ValueError("Dataset selection must be a 1-based integer or iterable of integers")

    normalized: list[int] = []
    seen: set[int] = set()
    for value in values:
        if isinstance(value, bool):
            raise ValueError("Dataset indices must be 1-based integers")
        if isinstance(value, (float, np.floating)) and not float(value).is_integer():
            raise ValueError("Dataset indices must be integers")
        index = int(value)
        if index < 1:
            if allow_empty and len(values) == 1 and index == 0:
                continue
            raise ValueError("EEGLAB dataset indices are 1-based")
        if index in seen:
            raise ValueError("Dataset selection cannot contain duplicate indices")
        seen.add(index)
        normalized.append(index)
    if not normalized and not allow_empty:
        raise ValueError("Dataset selection must contain at least one index")
    return normalized


def nearest_dataset_index(alleeg: list[Any], anchor: int) -> int | None:
    """Return the first dataset number at or above ``anchor`` whose slot is not empty, else the last one below."""
    remaining = [index for index, dataset in enumerate(alleeg, start=1) if dataset]
    if not remaining:
        return None
    above = [index for index in remaining if index >= anchor]
    return above[0] if above else remaining[-1]


def _drop_empty_last_slots(alleeg: list[Any]) -> None:
    """Remove the empty slots at the end of ``alleeg`` in place, as EEGLAB's redraw does (``eeglab.m`` 382-385)."""
    while alleeg and not alleeg[-1]:
        alleeg.pop()


def _study_without_deleted_rows(
    study: dict[str, Any] | None,
    before: list[dict[str, Any]],
    after: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Blank ``STUDY['datasetinfo']`` rows for newly emptied ``ALLEEG`` slots and refresh STUDY summaries."""
    if not isinstance(study, dict) or not study or len(before) != len(after):
        return study
    if not any(bool(old) and not bool(new) for old, new in zip(before, after)):
        return study
    raw_info = study.get("datasetinfo")
    if isinstance(raw_info, np.ndarray):
        raw_info = raw_info.tolist()
    if isinstance(raw_info, dict):
        rows: list[dict[str, Any]] = [raw_info]
    elif isinstance(raw_info, list):
        rows = [item for item in raw_info if isinstance(item, dict)]
    else:
        rows = []
    occupied_before = sum(1 for slot in before if slot)
    if len(rows) != len(before) and len(rows) == occupied_before and all(rows):
        row_iter = iter(rows)
        rows = [next(row_iter) if slot else {} for slot in before]
    if len(rows) != len(before):
        return study
    end = len(after)
    while end and not after[end - 1]:
        end -= 1
    trimmed = [row if slot else {} for row, slot in zip(rows[:end], after[:end])]
    updated = {**study, "datasetinfo": trimmed, "saved": "no"}
    refresh_study_summaries(updated)
    return updated


def _occupied_selection(alleeg: list[Any], selection: list[int]) -> list[int]:
    """Drop selected indices that address a deleted (empty) slot, re-anchoring if none survive.

    EEGLAB's redraw refuses to leave the selection on an emptied slot
    (``eeglab.m`` tests ``isempty(ALLEEG(CURRENTSET(1)).data)``) and falls back to a
    remaining dataset instead of handing the caller an empty EEG.
    """
    occupied = [index for index in selection if alleeg[index - 1]]
    if occupied:
        return occupied
    target = nearest_dataset_index(alleeg, min(selection))
    return [] if target is None else [target]


def follow_dataset_selection(alleeg: list[Any], previous_eeg: Any, selection: list[int]) -> list[int]:
    """Return the dataset selection to use after ``ALLEEG`` was replaced.

    Previously selected datasets are matched by identity first, so a compacted or
    reordered ``ALLEEG`` keeps the same datasets selected instead of the same numbers.
    Otherwise the still-occupied numbers are kept, and failing that the nearest
    remaining dataset is selected.
    """
    previous = previous_eeg if isinstance(previous_eeg, list) else [previous_eeg]
    followed = [index + 1 for index, dataset in enumerate(alleeg) if any(dataset is item for item in previous)]
    if followed:
        return followed
    if not selection:
        return []
    in_range = [index for index in selection if index <= len(alleeg)]
    if in_range:
        return _occupied_selection(alleeg, in_range)
    target = nearest_dataset_index(alleeg, min(selection))
    return [] if target is None else [target]


@dataclass
class EEGPrepSession:
    """EEGLAB-like GUI state without module globals."""

    EEG: dict[str, Any] | list[dict[str, Any]] = field(default_factory=eeg_emptyset)
    ALLEEG: list[dict[str, Any]] = field(default_factory=list)
    CURRENTSET: list[int] = field(default_factory=list)
    ALLCOM: list[str] = field(default_factory=list)
    LASTCOM: str = ""
    STUDY: dict[str, Any] | None = None
    CURRENTSTUDY: int = 0
    PLUGINLIST: list[dict[str, Any]] = field(default_factory=list)
    console_namespace: Mapping[str, Any] | None = field(default=None, init=False, repr=False, compare=False)
    _listeners: list[Callable[["EEGPrepSession"], None]] = field(default_factory=list, init=False, repr=False)
    _command_echo_listeners: list[Callable[[str], None]] = field(default_factory=list, init=False, repr=False)
    _gui_action_listeners: list[Callable[[str, str], None]] = field(default_factory=list, init=False, repr=False)
    _gui_action_stack: list[str] = field(default_factory=list, init=False, repr=False)

    def add_change_listener(self, listener: Callable[["EEGPrepSession"], None]) -> None:
        """Register a callback that runs after session state changes."""
        if listener not in self._listeners:
            self._listeners.append(listener)

    def remove_change_listener(self, listener: Callable[["EEGPrepSession"], None]) -> None:
        """Remove a previously registered session change callback."""
        if listener in self._listeners:
            self._listeners.remove(listener)

    def add_command_echo_listener(self, listener: Callable[[str], None]) -> None:
        """Register a callback for GUI commands to display in the console."""
        if listener not in self._command_echo_listeners:
            self._command_echo_listeners.append(listener)

    def remove_command_echo_listener(self, listener: Callable[[str], None]) -> None:
        """Remove a previously registered command echo callback."""
        if listener in self._command_echo_listeners:
            self._command_echo_listeners.remove(listener)

    def add_gui_action_listener(self, listener: Callable[[str, str], None]) -> None:
        """Register a callback for GUI action start/end notifications."""
        if listener not in self._gui_action_listeners:
            self._gui_action_listeners.append(listener)

    def remove_gui_action_listener(self, listener: Callable[[str, str], None]) -> None:
        """Remove a previously registered GUI action callback."""
        if listener in self._gui_action_listeners:
            self._gui_action_listeners.remove(listener)

    def begin_gui_action(self, action: str) -> None:
        """Notify listeners that a GUI action is about to run."""
        self._gui_action_stack.append(action)
        for listener in list(self._gui_action_listeners):
            listener("begin", action)

    def end_gui_action(self, action: str) -> None:
        """Notify listeners that a GUI action has finished."""
        self._gui_action_stack.pop()
        for listener in list(self._gui_action_listeners):
            listener("end", action)

    def active_gui_action(self) -> str:
        """Return the action responsible for the current GUI operation."""
        return self._gui_action_stack[-1] if self._gui_action_stack else ""

    @contextmanager
    def gui_action(self, action: str) -> Iterator[None]:
        """Wrap a user-triggered GUI action for console/output synchronization."""
        self.begin_gui_action(action)
        try:
            yield
        finally:
            self.end_gui_action(action)

    def echo_command(self, command: str | None) -> None:
        """Display a GUI command without mutating session history."""
        if not command:
            return
        for listener in list(self._command_echo_listeners):
            listener(command)

    def notify_changed(self) -> None:
        """Notify listeners that session-backed state changed."""
        for listener in list(self._listeners):
            listener(self)

    def dataset_state_token(self) -> DatasetStateToken:
        """Capture the selected datasets to check an asynchronous result before committing it.

        The token holds ``CURRENTSET`` and a BLAKE2b digest of the current ``EEG`` and
        the selected ``ALLEEG`` entries, each object hashed once. Capturing it reads
        every selected array once, in chunks and without copying the dataset; an
        awaited call costs two such passes, because
        :meth:`require_dataset_state_unchanged` captures a second token to compare.
        Top-level ``history`` and ``saved`` fields are not hashed, and unselected
        datasets are ignored. Because only content is compared, an edit that is
        reverted before the check leaves the token unchanged.

        Dictionaries, lists, tuples, NumPy arrays and memory-mapped data are hashed by
        content. Any other value, such as a SciPy sparse matrix, is hashed by its
        ``repr``, so an in-place edit that does not change the ``repr`` is not detected;
        keep such objects out of the fields a result depends on, or replace them
        instead of editing them.
        """
        current = self.EEG if isinstance(self.EEG, list) else [self.EEG]
        selected = [self.ALLEEG[index - 1] for index in self.CURRENTSET if 1 <= index <= len(self.ALLEEG)]
        datasets = {id(dataset): dataset for dataset in (*current, *selected)}
        return DatasetStateToken(tuple(self.CURRENTSET), _datasets_digest(datasets.values()))

    def require_dataset_state_unchanged(self, token: DatasetStateToken, function_name: str) -> None:
        """Raise ``RuntimeError`` if the selected datasets changed since ``token`` was captured.

        Args:
            token: Value returned by :meth:`dataset_state_token` before the computation.
            function_name: Name shown in the error, for example ``"pop_iclabel_async"``.
        """
        current = self.dataset_state_token()
        if current == token:
            return
        if current.currentset != token.currentset:
            reason = "the dataset selection changed while it was running"
        else:
            reason = (
                "the selected dataset was modified while it was running, for example by another "
                f"command, a GUI action, or a concurrent {function_name} call"
            )
        raise RuntimeError(
            f"{function_name} result discarded because {reason}. "
            f"Run {function_name} again if the current dataset still needs it."
        )

    def carry_current_history(self, result: Any) -> Any:
        """Copy the current datasets' ``history`` into the result of an asynchronous call.

        ``history`` is not part of the freshness token, so a command recorded while the call
        ran leaves its result valid, but the result holds the history from before the call
        and would overwrite that command when stored. Call this after
        :meth:`require_dataset_state_unchanged` and before storing ``result`` in place of the
        current datasets.

        Args:
            result: A dataset, or a list of datasets as long as the current selection, computed
                from the current selection.

        Returns:
            ``result``, updated in place; a list of another length is returned unchanged.
        """
        current = self.EEG if isinstance(self.EEG, list) else [self.EEG]
        results = result if isinstance(result, list) else [result]
        if len(results) == len(current):
            for computed, existing in zip(results, current):
                if "history" in existing:
                    computed["history"] = existing["history"]
        return result

    def current_eeg(self) -> dict[str, Any] | list[dict[str, Any]]:
        """Return the current EEG selection."""
        return self.EEG

    def current_set_value(self) -> int | list[int]:
        """Return EEGLAB-style CURRENTSET scalar/list value."""
        if not self.CURRENTSET:
            return 0
        if len(self.CURRENTSET) == 1:
            return self.CURRENTSET[0]
        return list(self.CURRENTSET)

    def selected_dataset_indices(self) -> list[int]:
        """Return the selected EEGLAB-facing dataset indices in order."""
        return list(self.CURRENTSET)

    def store_current(
        self,
        eeg: dict[str, Any] | list[dict[str, Any]],
        *,
        new: bool = False,
        command: str = "",
        mark_saved: bool = False,
        index: int | list[int] | None = None,
        record_dataset_history: bool = True,
    ) -> int | list[int]:
        """Store ``eeg`` in ALLEEG and select it."""
        if index is not None:
            if new:
                raise ValueError("new and index cannot both be set")
            normalized_index = normalize_dataset_indices(index, allow_empty=False)
            if isinstance(eeg, list):
                if len(normalized_index) != len(eeg):
                    raise ValueError("Length of EEG list must equal length of index")
                store_index: int | list[int] = normalized_index
            else:
                if len(normalized_index) != 1:
                    raise ValueError("A single EEG dataset must be stored to one index")
                store_index = normalized_index[0]
        elif isinstance(eeg, list):
            if new:
                store_index = [0] * len(eeg)
            elif len(self.CURRENTSET) == len(eeg):
                store_index = list(self.CURRENTSET)
            else:
                store_index = None
        else:
            store_index = 0 if new or not self.CURRENTSET else self.CURRENTSET[0]
        self.ALLEEG, checked, stored_index = eeg_store(self.ALLEEG, eeg, store_index)
        self.EEG = checked
        self.CURRENTSET = normalize_dataset_indices(stored_index, allow_empty=False)
        if record_dataset_history:
            self._append_current_dataset_history(command)
        if mark_saved:
            self.mark_current_saved()
        self.add_history(command, notify=False)
        self.notify_changed()
        return stored_index

    def retrieve(self, indices: int | list[int], *, notify: bool = True) -> dict[str, Any] | list[dict[str, Any]]:
        """Select dataset(s) from ALLEEG using 1-based indices."""
        selection = normalize_dataset_indices(indices, allow_empty=False)
        use_vector = isinstance(indices, (list, tuple)) or (isinstance(indices, np.ndarray) and indices.ndim > 0)
        eeg, self.ALLEEG, current = eeg_retrieve(self.ALLEEG, selection if use_vector else selection[0])
        self.EEG = eeg
        self.CURRENTSET = normalize_dataset_indices(current, allow_empty=False)
        if notify:
            self.notify_changed()
        return eeg

    def apply_workspace_state(
        self,
        *,
        eeg: Any = _UNSET,
        alleeg: Any = _UNSET,
        currentset: Any = _UNSET,
        allcom: Any = _UNSET,
        lastcom: Any = _UNSET,
        study: Any = _UNSET,
        currentstudy: Any = _UNSET,
        command: str = "",
        append_dataset_history: bool = False,
    ) -> None:
        """Apply a GUI/console workspace update as one session transaction."""
        dataset_changed = eeg is not _UNSET or alleeg is not _UNSET or currentset is not _UNSET
        if eeg is None or (eeg.size == 0 if isinstance(eeg, np.ndarray) else isinstance(eeg, (dict, list)) and not eeg):
            # EEG = [] or {} holds no dataset: the current one follows ALLEEG and CURRENTSET,
            # and is eeg_emptyset() when none is selected.
            eeg = _UNSET
        if dataset_changed:
            resolved_alleeg = self.ALLEEG if alleeg is _UNSET else alleeg
            if not isinstance(resolved_alleeg, list):
                raise ValueError("ALLEEG must be a list of EEG datasets")
            updated_study = (
                _study_without_deleted_rows(self.STUDY, self.ALLEEG, resolved_alleeg) if study is _UNSET else self.STUDY
            )
            _drop_empty_last_slots(resolved_alleeg)
            resolved_currentset = (
                list(self.CURRENTSET)
                if currentset is _UNSET
                else normalize_dataset_indices(currentset, allow_empty=True)
            )
            if resolved_currentset and max(resolved_currentset) > len(resolved_alleeg):
                raise ValueError("CURRENTSET contains indices outside ALLEEG")
            if eeg is _UNSET and resolved_currentset:
                resolved_currentset = _occupied_selection(resolved_alleeg, resolved_currentset)
            resolved_eeg = self._resolve_workspace_eeg(eeg, resolved_alleeg, resolved_currentset)
            current = resolved_eeg if isinstance(resolved_eeg, list) else [resolved_eeg]
            if resolved_currentset and len(current) != len(resolved_currentset):
                raise ValueError("EEG selection length must match CURRENTSET")
            self.ALLEEG = resolved_alleeg
            self.EEG = resolved_eeg
            self.CURRENTSET = resolved_currentset
            if study is _UNSET:
                self.STUDY = updated_study
            self._mirror_current_eeg_into_alleeg()
            if append_dataset_history:
                self._append_current_dataset_history(command)
            offload_storedisk_datasets(self.ALLEEG, set(self.CURRENTSET))

        if allcom is not _UNSET:
            if not isinstance(allcom, list):
                raise ValueError("ALLCOM must be a list of command strings")
            self.ALLCOM = [str(item) for item in allcom if str(item).strip()]
            self.LASTCOM = self.ALLCOM[-1].strip() if self.ALLCOM else ""
        if lastcom is not _UNSET:
            last_command = str(lastcom or "").strip()
            if last_command and (not self.ALLCOM or self.ALLCOM[-1].strip() != last_command):
                self.ALLCOM.append(last_command)
            self.LASTCOM = last_command

        if study is not _UNSET:
            self.STUDY = study
            if currentstudy is _UNSET:
                self.CURRENTSTUDY = 1 if study else 0
        if currentstudy is not _UNSET:
            self.CURRENTSTUDY = int(currentstudy or 0)

        self.add_history(command, notify=False)
        self.notify_changed()

    def delete_current(self) -> None:
        """Delete the current dataset selection from memory.

        Deleted slots stay empty so the other datasets keep their numbers, as in
        EEGLAB; the selection moves to the nearest remaining dataset.
        """
        if not self.CURRENTSET:
            return
        self.delete_indices(list(self.CURRENTSET))

    def delete_indices(self, indices: list[int]) -> None:
        """Delete datasets by 1-based index and select the nearest survivor."""
        if not indices:
            return
        deleted_indices = [int(index) for index in indices]
        before = self.ALLEEG
        self.ALLEEG, command = pop_delset(before, deleted_indices)
        self.STUDY = _study_without_deleted_rows(self.STUDY, before, self.ALLEEG)
        _drop_empty_last_slots(self.ALLEEG)
        self.add_history(command, notify=False)
        target = nearest_dataset_index(self.ALLEEG, min(deleted_indices))
        if target is not None:
            self.retrieve(target)
            return
        self.CURRENTSET = []
        self.EEG = eeg_emptyset()
        self.notify_changed()

    def clear_all(self) -> None:
        """Clear all datasets and study state."""
        self.EEG = eeg_emptyset()
        self.ALLEEG = []
        self.CURRENTSET = []
        self.STUDY = None
        self.CURRENTSTUDY = 0
        self.add_history("STUDY = []; CURRENTSTUDY = 0; ALLEEG = []; EEG=[]; CURRENTSET=[];")

    def set_study(
        self,
        study: dict[str, Any] | None,
        alleeg: list[dict[str, Any]] | None = None,
        *,
        command: str = "",
    ) -> None:
        """Set STUDY/CURRENTSTUDY and optionally replace loaded datasets."""
        self.STUDY = study
        self.CURRENTSTUDY = 1 if study else 0
        if alleeg is not None:
            previous_eeg = self.EEG
            previous_selection = list(self.CURRENTSET)
            self.ALLEEG = alleeg
            loaded = [index for index, dataset in enumerate(self.ALLEEG, start=1) if dataset]
            if study:
                # EEGLAB eeglab.m e_load_study: EEG = ALLEEG; CURRENTSET = [1:length(EEG)].
                self.CURRENTSET = loaded
            else:
                self.CURRENTSET = follow_dataset_selection(self.ALLEEG, previous_eeg, previous_selection) or loaded[:1]
            for index in self.CURRENTSET:
                if isinstance(self.ALLEEG[index - 1].get("data"), OffloadedData):
                    self.ALLEEG[index - 1] = dataset_with_loaded_data(self.ALLEEG[index - 1])
            if self.CURRENTSET:
                selected = [self.ALLEEG[index - 1] for index in self.CURRENTSET]
                self.EEG = selected if len(selected) > 1 else selected[0]
            else:
                self.EEG = eeg_emptyset()
            offload_storedisk_datasets(self.ALLEEG, set(self.CURRENTSET))
        self.add_history(command, notify=False)
        self.notify_changed()

    def _resolve_workspace_eeg(
        self,
        eeg: Any,
        alleeg: list[dict[str, Any]],
        currentset: list[int],
    ) -> dict[str, Any] | list[dict[str, Any]]:
        if eeg is not _UNSET:
            return eeg
        if not currentset:
            return eeg_emptyset()
        selected = [alleeg[index - 1] for index in currentset]
        return selected if len(selected) > 1 else selected[0]

    def _mirror_current_eeg_into_alleeg(self) -> None:
        if not self.CURRENTSET:
            return
        current = self.EEG if isinstance(self.EEG, list) else [self.EEG]
        if len(current) != len(self.CURRENTSET):
            raise ValueError("EEG selection length must match CURRENTSET")
        for index, eeg in zip(self.CURRENTSET, current):
            if 1 <= index <= len(self.ALLEEG):
                self.ALLEEG[index - 1] = eeg

    def select_study(self, indices: list[int], *, command: str) -> None:
        """Select the current STUDY set and its datasets in the shared workspace."""
        if not self.STUDY:
            raise ValueError("No current STUDY")
        if indices:
            self.retrieve(indices if len(indices) > 1 else indices[0], notify=False)
        self.CURRENTSTUDY = 1
        self.add_history(command)

    def add_history(self, command: str | None, *, notify: bool = True) -> None:
        """Append an EEGLAB-style command to session history."""
        if isinstance(command, np.ndarray) and command.size == 0:
            if notify:
                self.notify_changed()
            return
        if not isinstance(command, np.ndarray) and not command:
            if notify:
                self.notify_changed()
            return
        self.LASTCOM = eegh(command, self.ALLCOM)
        if notify:
            self.notify_changed()

    def clear_history(self, *, notify: bool = True) -> None:
        """Clear command history and LASTCOM as one session mutation."""
        self.ALLCOM.clear()
        self.LASTCOM = ""
        if notify:
            self.notify_changed()

    def remove_history(self, count: int, *, notify: bool = True) -> None:
        """Remove the most recent ``count`` command-history entries."""
        remove_count = min(max(int(count), 0), len(self.ALLCOM))
        if remove_count:
            del self.ALLCOM[-remove_count:]
        self.LASTCOM = self.ALLCOM[-1].strip() if self.ALLCOM else ""
        if notify:
            self.notify_changed()

    def history_command_at(self, index: int) -> str:
        """Return the 1-based command from most recent history first."""
        if index < 1 or index > len(self.ALLCOM):
            return ""
        return list(reversed(self.ALLCOM))[index - 1]

    def clear_last_command(self, *, notify: bool = True) -> None:
        """Clear LASTCOM without deleting ALLCOM."""
        self.LASTCOM = ""
        if notify:
            self.notify_changed()

    def _append_current_dataset_history(self, command: str | None) -> None:
        if not command:
            return
        command = eeglab_history_command(command)
        current = self.EEG if isinstance(self.EEG, list) else [self.EEG]
        if len(current) > 1:
            eegh(command, current)
            return
        if current and isinstance(current[0], dict):
            eegh(command, current[0])

    def mark_current_saved(self) -> None:
        """Mark the current dataset selection as saved in EEG and ALLEEG."""
        current = self.EEG if isinstance(self.EEG, list) else [self.EEG]
        for index, eeg in zip(self.CURRENTSET, current):
            eeg["saved"] = "yes"
            if 1 <= index <= len(self.ALLEEG):
                self.ALLEEG[index - 1]["saved"] = "yes"
        offload_storedisk_datasets(self.ALLEEG, set(self.CURRENTSET))

    def menu_statuses(self) -> set[str]:
        """Return EEGLAB-style menu status tokens for the current state."""
        if self.CURRENTSTUDY == 1 and self.STUDY:
            return {"study"}
        eeg = self.EEG
        if isinstance(eeg, list) and len(eeg) > 1:
            return {"multiple_datasets"}
        if isinstance(eeg, list):
            eeg = eeg[0] if eeg else eeg_emptyset()
        if not has_eeg_data(eeg):
            return {"startup"}

        statuses = {"epoched_dataset"} if _is_epoched(eeg) else {"continuous_dataset"}
        if _chanloc_absent(eeg):
            statuses.add("chanloc_absent")
        if _ica_absent(eeg):
            statuses.add("ica_absent")
        if _roi_connect(eeg):
            statuses.add("roi_connect")
        return statuses

    def dataset_summaries(self) -> list[tuple[int, str, bool]]:
        """Return ``(index, label, selected)`` tuples for the Datasets menu."""
        summaries = []
        for index, dataset in enumerate(self.ALLEEG, start=1):
            if not isinstance(dataset, dict) or not dataset:
                continue
            setname = dataset.get("setname")
            setname = setname if isinstance(setname, str) and setname else "(no dataset name)"
            summaries.append((index, f"Dataset {index}:{setname}", index in self.CURRENTSET))
        return summaries

    def clone_current(self) -> dict[str, Any] | list[dict[str, Any]]:
        """Return a deep copy of the current EEG selection."""
        return deepcopy(self.EEG)


def _is_epoched(eeg: dict[str, Any]) -> bool:
    return int(eeg.get("trials", 1) or 1) > 1


def _chanloc_absent(eeg: dict[str, Any]) -> bool:
    chanlocs = eeg.get("chanlocs")
    if chanlocs is None:
        return True
    if isinstance(chanlocs, np.ndarray):
        if chanlocs.size == 0:
            return True
        chanlocs = chanlocs.tolist()
    if not chanlocs:
        return True
    first = chanlocs[0] if isinstance(chanlocs, list) else chanlocs
    return not isinstance(first, dict) or "theta" not in first


def _ica_absent(eeg: dict[str, Any]) -> bool:
    weights = eeg.get("icaweights")
    if weights is None:
        return True
    if isinstance(weights, np.ndarray):
        return weights.size == 0
    return not bool(weights)


def _roi_connect(eeg: dict[str, Any]) -> bool:
    roi = eeg.get("roi")
    return isinstance(roi, dict) and bool(roi.get("eeglab_using_roi"))
