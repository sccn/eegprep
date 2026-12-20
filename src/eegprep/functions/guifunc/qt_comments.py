"""Render the direct MATLAB figure used by pop_comments."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.spec import DialogSpec
from eegprep.functions.guifunc.theme import EEGLAB_BACKGROUND, eeglab_button_state_style, set_window_stylesheet


def build_comments_figure(core: Any, widgets: Any, spec: DialogSpec, values: dict) -> tuple[Any, Any]:
    """Lay out the editor and its buttons in normalized MATLAB axes coordinates."""

    class CommentsFigure(widgets.QDialog):
        def resizeEvent(self, event):
            super().resizeEvent(event)
            w, h = self.width(), self.height()
            # pop_comments.m expresses all rectangles relative to the default axes.
            x, y, aw, ah = 0.13 * w, 0.11 * h, 0.775 * w, 0.815 * h
            for control, left, bottom, width, height in (
                (editor, 0, 0.10, 1.05, 0.85),
                (cancel, 0, -0.05, 0.20, 0.10),
                (save, 0.80, -0.05, 0.20, 0.10),
            ):
                control.setGeometry(
                    round(x + left * aw), round(h - y - (bottom + height) * ah), round(aw * width), round(ah * height)
                )
            height = caption.sizeHint().height()
            caption.setGeometry(round(x), round(h - y - ah - height - 4), round(aw), height)

    dialog = CommentsFigure()
    dialog.setObjectName(spec.function_name)
    dialog.setWindowTitle(spec.title)
    set_window_stylesheet(
        dialog,
        f"QDialog {{ background: #edf5ff; }} QPushButton {{ background: {EEGLAB_BACKGROUND}; color: black; }}"
        "QLabel { color: black; } QTextEdit { background: white; color: black; border: 1px solid #999; }"
        + eeglab_button_state_style(),
    )
    caption = widgets.QLabel(spec.controls[0].string, dialog)
    caption.setTextFormat(core.Qt.TextFormat.PlainText)
    caption.setAlignment(core.Qt.AlignmentFlag.AlignCenter)
    font = caption.font()
    font.setFamily("Helvetica")
    font.setPointSizeF(9.9)
    font.setBold(True)
    caption.setFont(font)
    editor = widgets.QTextEdit(dialog)
    editor.setObjectName("comments")
    editor.setAcceptRichText(False)
    font = editor.font()
    font.setFamily("Courier")
    font.setPointSize(10)
    editor.setFont(font)
    editor.setPlainText(values.get("comments", spec.controls[-1].value))
    cancel = widgets.QPushButton(spec.cancel_label, dialog)
    save = widgets.QPushButton(spec.ok_label, dialog)
    cancel.setObjectName("cancel")
    save.setObjectName("ok")
    cancel.clicked.connect(dialog.reject)
    save.clicked.connect(dialog.accept)
    if spec.size is not None:
        # Sized for the primary screen; the dialog is not on a screen yet (Python 3.13 Qt crash, see #1063).
        available = widgets.QApplication.primaryScreen().availableGeometry().size()
        size = core.QSize(*spec.size)
        if size.width() > available.width() or size.height() > available.height():
            size.scale(available, core.Qt.AspectRatioMode.KeepAspectRatio)
        dialog.resize(size)
    return dialog, editor
