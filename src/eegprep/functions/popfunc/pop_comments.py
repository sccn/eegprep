"""Edit EEG dataset comments with EEGLAB ``pop_comments`` semantics."""

from __future__ import annotations

import copy
import textwrap
from typing import Any

import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import format_history_comments


def pop_comments(
    EEG: dict[str, Any] | str | list[str] | tuple[str, ...] | np.ndarray,
    plottitle: str = "",
    newcomments: Any = None,
    concat: bool | int = False,
    *,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
) -> Any:
    """Edit or assign dataset comments.

    Returns the edited EEG dictionary or comment text. With ``return_com``,
    also returns the history command.
    """
    is_eeg = isinstance(EEG, dict)
    original = copy.copy(EEG) if is_eeg else EEG
    old_text = _comments_to_text(EEG.get("comments", "") if is_eeg else EEG)
    if gui is None:
        gui = newcomments is None

    if gui:
        spec = pop_comments_dialog_spec(plottitle, old_text)
        result = inputgui(spec, renderer=renderer)
        if result is None:
            return (original, "") if return_com else original
        new_text = _comments_to_text(result.get("comments", ""))
        if new_text == spec.controls[-1].value:
            new_text = old_text
    else:
        if newcomments is None:
            new_text = old_text
        else:
            new_text = _comments_to_text(newcomments)

    command_text = new_text
    concat_enabled = _truthy_concat(concat)
    if concat_enabled:
        new_text = _join_comments(old_text, new_text)

    command = _history_command(command_text, concat=concat_enabled, is_eeg=is_eeg) if return_com else ""
    if is_eeg:
        output = copy.deepcopy(EEG)
        output["comments"] = new_text
    else:
        output = new_text
    return (output, command) if return_com else output


def pop_comments_dialog_spec(title: str = "", comments: str = "") -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_comments``."""
    # strmultiline(comments, 53) reflows long paragraphs in the editor.
    lines = comments.split("\n")
    if max(map(len, lines)) >= 53:
        lines = [
            row
            for line in lines
            for row in (
                textwrap.wrap(" ".join(line.split()), 53, break_long_words=False, break_on_hyphens=False) or [""]
            )
        ]
    return DialogSpec(
        title="Read/Enter text -- pop_comments()",
        function_name="pop_comments",
        eeglab_source="functions/popfunc/pop_comments.m",
        layout="comments",
        size=(1394, 840),
        geometry=(),
        controls=(ControlSpec("text", title), ControlSpec("textarea", tag="comments", value="\n".join(lines))),
        show_help_button=False,
        ok_label="SAVE",
        cancel_label="CANCEL",
    )


def _comments_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, str):
        return value.rstrip(" \t")
    if isinstance(value, (list, tuple)):
        return "\n".join(_comments_to_text(item) for item in value)
    return str(value).rstrip()


def _join_comments(old_text: str, new_text: str) -> str:
    if not old_text:
        return new_text
    if not new_text:
        return old_text
    return f"{old_text.rstrip()}\n{new_text.lstrip()}".rstrip()


def _truthy_concat(value: bool | int) -> bool:
    if isinstance(value, str):
        raise TypeError("concat must be 0 or 1")
    return bool(value)


def _history_command(newcomments: str, *, concat: bool, is_eeg: bool) -> str:
    target = "EEG" if is_eeg else "comments"
    command = f"{target} = pop_comments({target}, '', {format_history_comments(newcomments)}"
    if concat:
        command += ", 1"
    return command + ");"


__all__ = ["pop_comments", "pop_comments_dialog_spec"]
