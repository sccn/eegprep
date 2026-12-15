"""EEGLAB ``errordlg2``-style error dialog."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.questdlg2 import questdlg2


def errordlg2(prompt: str, title: str = "Error", parent: Any | None = None) -> None:
    """Display a modal error message."""
    questdlg2(prompt, title, "OK", "OK", parent=parent)
