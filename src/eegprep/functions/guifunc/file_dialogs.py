"""Shared policy helpers for Qt file dialogs."""

from __future__ import annotations

import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Literal

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS


_NATIVE_FILE_DIALOG_OVERRIDE: ContextVar[bool | None] = ContextVar(
    "eegprep_native_file_dialog_override",
    default=None,
)


@contextmanager
def native_file_dialog_override(value: bool | None) -> Iterator[None]:
    """Apply an explicit file-dialog policy during one GUI dispatch."""
    if value is None:
        yield
        return
    token = _NATIVE_FILE_DIALOG_OVERRIDE.set(bool(value))
    try:
        yield
    finally:
        _NATIVE_FILE_DIALOG_OVERRIDE.reset(token)


def file_dialog_kwargs(
    qt_widgets: Any,
    *,
    native_file_dialogs: bool | None = None,
    directories: bool = False,
    confirm_overwrite: bool = True,
) -> dict[str, Any]:
    """Return Qt file-dialog flags after resolving explicit and global policy.

    An explicit function argument wins, followed by the current GUI dispatch
    override and then ``EEG_OPTIONS["option_native_dialogs"]``.
    ``confirm_overwrite=False`` sets ``DontConfirmOverwrite``.
    """
    if _use_native_file_dialogs(native_file_dialogs):
        kwargs: dict[str, Any] = {}
    else:
        options = _qt_enum_value(qt_widgets.QFileDialog, "Option", "DontUseNativeDialog")
        if directories:
            show_dirs = _qt_enum_value(qt_widgets.QFileDialog, "Option", "ShowDirsOnly")
            if options is None:
                options = show_dirs
            elif show_dirs is not None:
                options = options | show_dirs
        kwargs = {"options": options} if options is not None else {}
    if confirm_overwrite:
        return kwargs
    dont_confirm = _qt_enum_value(qt_widgets.QFileDialog, "Option", "DontConfirmOverwrite")
    if dont_confirm is None:
        return kwargs
    current = kwargs.get("options")
    kwargs["options"] = dont_confirm if current is None else current | dont_confirm
    return kwargs


def choose_input_file(function: str, title: str, name_filter: str, example: str, parent=None) -> str:
    """Prompt for an input file, explaining how to supply a path when Qt is unavailable."""
    try:
        from PySide6 import QtWidgets

        from eegprep.functions.guifunc.questdlg2 import dialog_parent
    except ImportError as exc:
        raise RuntimeError(
            f"{function}: no file name was given and the file chooser needs PySide6. "
            f"Install eegprep[gui], or call {example}."
        ) from exc
    has_display = not sys.platform.startswith("linux") or bool(
        os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
    )
    if QtWidgets.QApplication.instance() is None and not has_display:
        # Without a display, QApplication() stops the whole process instead of raising.
        raise RuntimeError(
            f"{function}: no file name was given and no display is available for the file chooser. Call {example}."
        )
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    # On macOS the native chooser needs a parent window to open as a sheet (#1090).
    parent = dialog_parent(parent) or QtWidgets.QApplication.activeWindow()
    return choose_path(QtWidgets, parent, title, "", name_filter)


def choose_path(
    qt_widgets: Any,
    parent: Any,
    caption: str,
    directory: str = "",
    name_filter: str = "",
    *,
    mode: Literal["open", "save", "directory"] = "open",
    native_file_dialogs: bool | None = None,
    confirm_overwrite: bool = True,
) -> str:
    """Choose a file or directory, returning an empty string on cancel."""
    picker = qt_widgets.QFileDialog
    native = _use_native_file_dialogs(native_file_dialogs)
    if sys.platform == "darwin" and native and parent is not None and qt_widgets.QApplication.platformName() == "cocoa":
        from PySide6.QtCore import Qt

        # Cocoa's application-modal panel can dismiss itself inside IPython's Qt input hook.
        dialog = picker(parent.window(), caption, directory, name_filter)
        dialog.setWindowModality(Qt.WindowModality.WindowModal)
        if mode == "directory":
            dialog.setFileMode(picker.FileMode.Directory)
            dialog.setOption(picker.Option.ShowDirsOnly)
        elif mode == "save":
            dialog.setAcceptMode(picker.AcceptMode.AcceptSave)
            dialog.setOption(picker.Option.DontConfirmOverwrite, not confirm_overwrite)
        else:
            dialog.setFileMode(picker.FileMode.ExistingFile)
        path = dialog.selectedFiles()[0] if dialog.exec() else ""
        dialog.deleteLater()
        return path
    kwargs = file_dialog_kwargs(
        qt_widgets, native_file_dialogs=native, directories=mode == "directory", confirm_overwrite=confirm_overwrite
    )
    if mode == "directory":
        return picker.getExistingDirectory(parent, caption, directory, **kwargs)
    get_name = picker.getSaveFileName if mode == "save" else picker.getOpenFileName
    return get_name(parent, caption, directory, name_filter, **kwargs)[0]


def _use_native_file_dialogs(explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    scoped = _NATIVE_FILE_DIALOG_OVERRIDE.get()
    if scoped is not None:
        return scoped
    return bool(int(EEG_OPTIONS.get("option_native_dialogs", 1)))


def _qt_enum_value(owner: Any, enum_name: str, value_name: str) -> Any | None:
    enum = getattr(owner, enum_name, None)
    value = getattr(enum, value_name, None) if enum is not None else None
    if value is not None:
        return value
    return getattr(owner, value_name, None)
