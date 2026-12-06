"""EEGLAB ``listdlg2``-style Qt list dialog."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from eegprep.functions.guifunc.theme import (
    EEGLAB_BACKGROUND,
    EEGLAB_BUTTON_BACKGROUND,
    EEGLAB_CONTROL_BACKGROUND,
    EEGLAB_CONTROL_BORDER,
    EEGLAB_TEXT,
    eeglab_button_state_style,
    set_window_stylesheet,
)

try:  # pragma: no cover - depends on optional GUI dependency
    from PySide6 import QtCore, QtWidgets
except ImportError:  # pragma: no cover - depends on optional GUI dependency
    QtCore = None
    QtWidgets = None


def _require_qt() -> tuple[Any, Any]:
    if QtCore is None or QtWidgets is None:
        raise RuntimeError(
            "PySide6 is required for EEGPrep GUI list dialogs. Install it with "
            "`pip install -e .[gui]` or `pip install eegprep[gui]`."
        )
    return QtCore, QtWidgets


def listdlg2(
    *,
    promptstring: Sequence[str] | str = "",
    liststring: Sequence[str] | str,
    selectionmode: str = "multiple",
    initialvalue: Sequence[int] | None = None,
    listsize: tuple[int, int] | None = None,
    name: str = "",
    okstring: str = "Ok",
    cancelstring: str = "Cancel",
    parent: Any | None = None,
) -> tuple[list[int], int, str]:
    """Open an EEGLAB-like list selector.

    Returns 1-based selected list positions, an OK flag, and the selected
    display strings joined by spaces, matching EEGLAB ``listdlg2``. A scalar
    string is one list item rather than a sequence of characters.
    """
    qt_core, qt_widgets = _require_qt()

    dialog, list_widget, list_items = _create_dialog(
        qt_core,
        qt_widgets,
        promptstring=promptstring,
        liststring=liststring,
        selectionmode=selectionmode,
        initialvalue=initialvalue,
        listsize=listsize,
        name=name,
        okstring=okstring,
        cancelstring=cancelstring,
        parent=parent,
    )

    if dialog.exec() != qt_widgets.QDialog.Accepted:
        return [], 0, ""
    selected = sorted(item.data(qt_core.Qt.UserRole) for item in list_widget.selectedItems())
    selected_strings = [list_items[index - 1] for index in selected]
    return selected, 1, " ".join(selected_strings)


def build_listdlg2_dialog(
    *,
    promptstring: Sequence[str] | str = "",
    liststring: Sequence[str] | str,
    selectionmode: str = "multiple",
    initialvalue: Sequence[int] | None = None,
    listsize: tuple[int, int] | None = None,
    name: str = "",
    okstring: str = "Ok",
    cancelstring: str = "Cancel",
    parent: Any | None = None,
) -> tuple[Any, Any]:
    """Build a listdlg2 dialog without executing it, for visual capture tests."""
    qt_core, qt_widgets = _require_qt()

    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    dialog, _list_widget, _list_items = _create_dialog(
        qt_core,
        qt_widgets,
        promptstring=promptstring,
        liststring=liststring,
        selectionmode=selectionmode,
        initialvalue=initialvalue,
        listsize=listsize,
        name=name,
        okstring=okstring,
        cancelstring=cancelstring,
        parent=parent,
    )
    return app, dialog


def _create_dialog(
    QtCore: Any,
    QtWidgets: Any,
    *,
    promptstring: Sequence[str] | str,
    liststring: Sequence[str] | str,
    selectionmode: str,
    initialvalue: Sequence[int] | None,
    listsize: tuple[int, int] | None,
    name: str,
    okstring: str,
    cancelstring: str,
    parent: Any | None,
) -> tuple[Any, Any, list[str]]:
    list_items = [liststring] if isinstance(liststring, str) else [str(item) for item in liststring]
    prompt_text = promptstring if isinstance(promptstring, str) else "\n".join(str(line) for line in promptstring)
    initial = _normalise_initial(initialvalue, len(list_items), selectionmode)
    dialog = QtWidgets.QDialog(parent)
    dialog.setObjectName("listdlg2")
    dialog.setWindowTitle(name)
    _apply_listdlg_style(dialog)
    cancel = QtWidgets.QPushButton(cancelstring, dialog)
    ok = QtWidgets.QPushButton(okstring, dialog)
    cancel_width = max(62, cancel.sizeHint().width())
    ok_width = max(62, ok.sizeHint().width())
    visible_rows = min(max(len(list_items), 1), 10)
    if listsize is not None:
        width, height = listsize
    else:
        list_width = min(420, 12 * max((len(item) for item in list_items), default=0) + 64)
        button_width = 54 + cancel_width + ok_width
        width = max(176, list_width, button_width)
        height = 115 + visible_rows * 19
    dialog.resize(width, height)

    if prompt_text:
        label = QtWidgets.QLabel(prompt_text, dialog)
        label.setObjectName("prompt")
        label.setAlignment(QtCore.Qt.AlignLeft)
        label.setGeometry(18, 15, width - 36, 40)

    list_widget = QtWidgets.QListWidget(dialog)
    list_widget.setObjectName("listboxvals")
    if selectionmode.lower() != "multiple" or len(list_items) == 1:
        list_widget.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
    else:
        list_widget.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
    for index, item_text in enumerate(list_items, start=1):
        item = QtWidgets.QListWidgetItem(item_text)
        item.setData(QtCore.Qt.UserRole, index)
        list_widget.addItem(item)
        if index in initial:
            item.setSelected(True)
    list_widget.setGeometry(18, 64 if prompt_text else 15, width - 36, visible_rows * 20 + 8)

    cancel.setObjectName("cancel")
    ok.setObjectName("ok")
    cancel.clicked.connect(dialog.reject)
    ok.clicked.connect(dialog.accept)
    button_y = height - 33
    cancel.setGeometry(18, button_y, cancel_width, 18)
    ok.setGeometry(width - 18 - ok_width, button_y, ok_width, 18)
    return dialog, list_widget, list_items


def _normalise_initial(
    initialvalue: Sequence[int] | None,
    list_length: int,
    selectionmode: str,
) -> set[int]:
    if initialvalue is None:
        initial = [] if selectionmode.lower() == "multiple" else [1]
    elif isinstance(initialvalue, (int, float)):
        initial = [int(initialvalue)]
    else:
        initial = [int(value) for value in initialvalue]
    return {value for value in initial if 1 <= value <= list_length}


def _apply_listdlg_style(dialog: Any) -> None:
    set_window_stylesheet(
        dialog,
        f"""
        QDialog {{
            background: {EEGLAB_BACKGROUND};
            color: {EEGLAB_TEXT};
            font-size: 16px;
        }}
        QLabel {{
            color: {EEGLAB_TEXT};
            background: transparent;
            font-size: 16px;
        }}
        QListWidget {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            color: black;
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            font-size: 16px;
        }}
        QPushButton {{
            background: {EEGLAB_BUTTON_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            min-width: 62px;
            min-height: 18px;
            max-height: 18px;
            padding: 0;
            color: {EEGLAB_TEXT};
            font-size: 16px;
        }}
        {eeglab_button_state_style()}
        """,
    )
