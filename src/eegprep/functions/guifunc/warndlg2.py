"""EEGLAB ``warndlg2``-style warning dialog."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.questdlg2 import build_questdlg2, questdlg2

try:
    from PySide6 import QtCore
except ImportError:
    QtCore = None


def warndlg2(
    prompt: str,
    title: str = "Warning",
    modal: str | None = None,
    *,
    parent: Any | None = None,
) -> Any:
    """Show a warning and return the dialog only in non-modal mode."""
    mode = "modal" if modal is None else str(modal).lower()
    if mode == "modal":
        questdlg2(prompt, title, "OK", "OK", parent=parent)
        return None
    if mode != "non-modal":
        raise ValueError(f"warndlg2: modal must be 'modal' or 'non-modal', got {modal!r}")
    dialog = build_questdlg2(prompt, title, "OK", "OK", parent=parent)
    if QtCore is not None:
        dialog.setWindowModality(QtCore.Qt.WindowModality.NonModal)
    dialog.show()
    return dialog
