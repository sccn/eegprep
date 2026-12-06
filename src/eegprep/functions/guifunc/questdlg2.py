"""EEGLAB ``questdlg2``-style question dialog."""

from __future__ import annotations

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


def questdlg2(prompt: str, title: str, *buttons: str, parent: Any | None = None) -> str:
    """Ask a question and return the clicked button label.

    The last value in ``buttons`` is the default, matching ``questdlg2.m``.
    Closing the dialog returns an empty string.
    """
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
    set_window_stylesheet(dialog, eeglab_floating_dialog_stylesheet())

    trimmed = prompt
    for _ in range(4):
        trimmed = trimmed.removesuffix("\n")
    lines = trimmed.split("\n")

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
    clicked = {"": ""}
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
            clicked[""] = label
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
    try:
        dialog.exec()
    finally:
        dialog.deleteLater()
    return clicked[""]


def dialog_parent(parent: Any | None) -> Any | None:
    if parent is not None or QtWidgets is None:
        return parent
    app = QtWidgets.QApplication.instance()
    if not isinstance(app, QtWidgets.QApplication):
        return None
    for widget in app.topLevelWidgets():
        if widget.objectName() == _MAIN_WINDOW_OBJECT_NAME and widget.isVisible():
            return widget
    return None
