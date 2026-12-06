"""Shared EEGPrep Qt style fragments."""

from __future__ import annotations

import sys
from typing import Any


EEGLAB_BACKGROUND = "#a8c2ff"
EEGLAB_TEXT = "#000066"
EEGLAB_DISABLED_TEXT = "#7c86a8"
EEGLAB_CONTROL_BACKGROUND = "#ffffff"
EEGLAB_CONTROL_DISABLED_BACKGROUND = "#dce6ff"
EEGLAB_CONTROL_BORDER = "#7f7f7f"
EEGLAB_BUTTON_BACKGROUND = "#eeeeee"
EEGLAB_SELECTION_BACKGROUND = "#c6d9ff"
EEGLAB_PROGRESS_CHUNK = "#0078d7"
# A checked box on Windows 11 as MATLAB draws it: a white mark on this blue.
EEGLAB_WINDOWS_CHECKED_FILL = "#005fb8"
EEGLAB_WINDOWS_CHECKED_MARK = "#ffffff"
# Font of MATLAB's uicontrols where it is not the font Qt takes by default (dialogs with layout="supergui").
EEGLAB_FONT_FAMILY = {"linux": "Helvetica"}
# Smallest height of one dialog row in pixels, gap included, by platform. EEGLAB's supergui.m gets the
# height of a figure from its number of rows and one row height: the height of a line of text times a
# platform factor (lines 417 to 429). 28 is EEGLAB's own row on Linux (pop_importdata: 450 pixels, 15 rows).
# Use ten percent more space in EEGPrep and grow further if the controls need it.
EEGLAB_ROW_SCALE = 1.1
EEGLAB_ROW_HEIGHT = dict.fromkeys(("linux", "darwin", "win32"), round(28 * EEGLAB_ROW_SCALE))


def eeglab_floating_dialog_stylesheet() -> str:
    """Return styles for child dialogs that must stay legible in dark mode."""
    family = EEGLAB_FONT_FAMILY.get(sys.platform)
    message_box_family = f'font-family: "{family}";' if family else ""
    return f"""
        QFileDialog, QProgressDialog, QMessageBox, QDialog#questdlg2 {{
            background: {EEGLAB_BACKGROUND};
            color: {EEGLAB_TEXT};
        }}
        QFileDialog QLabel,
        QFileDialog QCheckBox,
        QFileDialog QRadioButton,
        QProgressDialog QLabel,
        QMessageBox QLabel,
        QDialog#questdlg2 QLabel {{
            background: transparent;
            color: {EEGLAB_TEXT};
        }}
        QMessageBox QLabel,
        QMessageBox QPushButton,
        QDialog#questdlg2 QLabel,
        QDialog#questdlg2 QPushButton {{
            font-size: 16px;
            font-weight: normal;
            {message_box_family}
        }}
        QFileDialog QLabel:disabled,
        QFileDialog QCheckBox:disabled,
        QFileDialog QRadioButton:disabled,
        QProgressDialog QLabel:disabled {{
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QFileDialog QLineEdit,
        QFileDialog QTextEdit,
        QFileDialog QPlainTextEdit,
        QFileDialog QComboBox,
        QFileDialog QListView,
        QFileDialog QTreeView,
        QFileDialog QTableView,
        QFileDialog QHeaderView::section {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            color: {EEGLAB_TEXT};
            selection-background-color: {EEGLAB_SELECTION_BACKGROUND};
            selection-color: {EEGLAB_TEXT};
        }}
        QFileDialog QLineEdit:disabled,
        QFileDialog QTextEdit:disabled,
        QFileDialog QPlainTextEdit:disabled,
        QFileDialog QComboBox:disabled,
        QFileDialog QListView:disabled,
        QFileDialog QTreeView:disabled,
        QFileDialog QTableView:disabled {{
            background: {EEGLAB_CONTROL_DISABLED_BACKGROUND};
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QFileDialog QPushButton,
        QProgressDialog QPushButton,
        QMessageBox QPushButton,
        QDialog#questdlg2 QPushButton {{
            background: {EEGLAB_BUTTON_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            color: {EEGLAB_TEXT};
            padding: 2px 10px;
        }}
        QDialog#questdlg2 QPushButton {{
            padding: 0;
        }}
        QDialog#questdlg2 QPushButton#questdlg2_default {{
            font-weight: bold;
        }}
        QFileDialog QPushButton:disabled,
        QProgressDialog QPushButton:disabled {{
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QProgressDialog QProgressBar {{
            background: {EEGLAB_CONTROL_DISABLED_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            color: {EEGLAB_TEXT};
            min-height: 12px;
            text-align: center;
        }}
        QProgressDialog QProgressBar::chunk {{
            background: {EEGLAB_PROGRESS_CHUNK};
        }}
        """


def set_window_stylesheet(window: Any, stylesheet: str) -> None:
    """Give a window a Qt style sheet, and polish the window.

    Once a child is styled, Qt keeps the parsed style sheet of the window under the window's address, and only
    drops it on deletion for a window it has polished. A window that was never polished (built but not shown)
    leaves that copy behind, and a window created later at the same address is styled with the old rules.
    """
    window.setStyleSheet(stylesheet)
    window.ensurePolished()


def append_eeglab_floating_dialog_style(widget: Any) -> None:
    """Append floating-dialog styles to a Qt widget without replacing local rules."""
    set_window_stylesheet(widget, widget.styleSheet() + "\n" + eeglab_floating_dialog_stylesheet())
