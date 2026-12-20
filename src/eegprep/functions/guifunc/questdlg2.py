"""EEGLAB ``questdlg2``-style question dialog."""

from __future__ import annotations

import textwrap
from typing import Any

from eegprep.functions.guifunc.supergui import SuperguiControl, button_text, supergui_layout
from eegprep.functions.guifunc.theme import eeglab_floating_dialog_stylesheet, set_window_stylesheet

try:  # pragma: no cover - depends on optional GUI dependency
    from PySide6 import QtCore, QtWidgets
except ImportError:  # pragma: no cover - depends on optional GUI dependency
    QtCore = None
    QtWidgets = None


_MAIN_WINDOW_OBJECT_NAME = "EEGPrep"
# questdlg2.m line 94: supergui(..., 'borders', [0.023 0.02 0.08 0.06], 'spacing', [0 0], ..., 'adjustbuttonwidth', 'on')
_QUESTDLG2_BORDERS = (0.023, 0.02, 0.08, 0.06)
_QUESTDLG2_SPACING = (0.0, 0.0)
_SUPERGUI_MINWIDTH = 10
# EEGPrep addition: wrap long lines so exception messages cannot exceed supergui's ratio < 3 width limit.
_QUESTDLG2_WRAP_COLUMNS = 100
_CLICKED_LABEL_PROPERTY = "eegprepClickedLabel"


def build_questdlg2(prompt: str, title: str, *buttons: str, parent: Any | None = None) -> Any:
    """Build and lay out a ``questdlg2`` dialog without running its modal loop."""
    if len(buttons) < 2:
        raise ValueError("questdlg2 requires button labels and a default")
    labels = buttons[:-1]
    default = buttons[-1]
    if default not in labels:
        raise ValueError(f"questdlg2 default {default!r} is not in button labels {labels!r}")
    if QtCore is None or QtWidgets is None:
        raise RuntimeError(
            "PySide6 is required for EEGPrep question dialogs. Install it with "
            "`pip install -e .[gui]` or `pip install eegprep[gui]`."
        )
    from .qt import _FigureLayout, _text_extent

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog = QtWidgets.QDialog(dialog_parent(parent))
    dialog.setObjectName("questdlg2")
    dialog.setWindowTitle(title)
    dialog.setWindowModality(QtCore.Qt.WindowModality.ApplicationModal)
    dialog.setProperty(_CLICKED_LABEL_PROPERTY, "")
    set_window_stylesheet(dialog, eeglab_floating_dialog_stylesheet())

    trimmed = prompt
    for _ in range(4):
        trimmed = trimmed.removesuffix("\n")
    lines: list[str] = []
    for raw_line in trimmed.split("\n"):
        if len(raw_line) > _QUESTDLG2_WRAP_COLUMNS:
            lines.extend(textwrap.wrap(raw_line, _QUESTDLG2_WRAP_COLUMNS) or [""])
        else:
            lines.append(raw_line)

    widgets: list[Any] = []
    controls: list[SuperguiControl] = []
    for index, line in enumerate(lines):
        message = QtWidgets.QLabel(line, dialog)
        if index == 0:
            message.setObjectName("questdlg2_prompt")
        message.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        message.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
        message.ensurePolished()
        widgets.append(message)
        controls.append(SuperguiControl("text", _text_extent(message)))

    controls.append(SuperguiControl(None))
    for label in labels:
        shown = " ".join(button_text(label).split()).replace("&", "&&")
        button = QtWidgets.QPushButton(shown, dialog)
        is_default = label == default
        if is_default:
            button.setObjectName("questdlg2_default")
        button.setAutoDefault(is_default)
        button.setDefault(is_default)
        button.ensurePolished()
        widgets.append(button)
        controls.append(SuperguiControl("pushbutton", _text_extent(button)))

        def choose(_checked: bool = False, label: str = label) -> None:
            dialog.setProperty(_CLICKED_LABEL_PROPERTY, label)
            dialog.accept()

        button.clicked.connect(choose)

    geometry = [[1.0] for _ in lines] + [[1.0], [1.0] * len(labels)]
    figure = supergui_layout(
        geometry,
        controls,
        borders=_QUESTDLG2_BORDERS,
        spacing=_QUESTDLG2_SPACING,
        minwidth=_SUPERGUI_MINWIDTH,
        adjust_button_width=True,
    )
    layout = _FigureLayout(dialog)
    for widget in widgets:
        layout.addWidget(widget)
    layout.set_figure(figure)
    dialog.resize(layout.sizeHint())
    layout.activate()
    return dialog


def questdlg2(prompt: str, title: str, *buttons: str, parent: Any | None = None) -> str:
    """Ask a question and return the clicked button label.

    The last value in ``buttons`` is the default, matching ``questdlg2.m``.
    Closing the dialog returns an empty string.
    """
    dialog = build_questdlg2(prompt, title, *buttons, parent=parent)
    try:
        dialog.exec()
        return str(dialog.property(_CLICKED_LABEL_PROPERTY) or "")
    finally:
        dialog.deleteLater()


def dialog_parent(parent: Any | None) -> Any | None:
    # Opening a dialog closes an open menu or other popup, and a dialog that belongs to it closes too.
    while parent is not None and parent.windowType() == QtCore.Qt.WindowType.Popup:
        owner = parent.parentWidget()
        parent = None if owner is None else owner.window()
    if parent is not None or QtWidgets is None:
        return parent
    app = QtWidgets.QApplication.instance()
    if not isinstance(app, QtWidgets.QApplication):
        return None
    for widget in app.topLevelWidgets():
        if widget.objectName() == _MAIN_WINDOW_OBJECT_NAME and widget.isVisible():
            return widget
    return None
