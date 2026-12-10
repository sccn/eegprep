"""EEGLAB ``warndlg2``-style warning dialog."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.questdlg2 import questdlg2


def warndlg2(prompt: str, title: str = "Warning", parent: Any | None = None) -> None:
    """Display a modal warning message."""
    questdlg2(prompt, title, "OK", "OK", parent=parent)
