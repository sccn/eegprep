"""Optional PySide6 renderer for EEGLAB-like dialog specs."""

from __future__ import annotations

import functools
import math
import re
import sys
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import numpy as np

from eegprep.functions.guifunc.coregister import run_coregister_dialog
from eegprep.functions.guifunc.errordlg2 import errordlg2
from eegprep.functions.guifunc.file_dialogs import choose_path
from eegprep.functions.guifunc.listdlg2 import listdlg2
from eegprep.functions.guifunc.macos import activate_application
from eegprep.functions.guifunc.pophelp import pophelp
from eegprep.functions.guifunc.questdlg2 import questdlg2
from eegprep.functions.guifunc.tf_cycle_calc_dialog import tf_cycle_calc_dialog_spec
from eegprep.functions.guifunc.warndlg2 import warndlg2
from eegprep.functions.guifunc.theme import (
    EEGLAB_BACKGROUND,
    EEGLAB_BUTTON_BACKGROUND,
    EEGLAB_COMBOBOX_PADDING_LEFT,
    EEGLAB_CONTROL_BACKGROUND,
    EEGLAB_CONTROL_BORDER,
    EEGLAB_CONTROL_DISABLED_BACKGROUND,
    EEGLAB_DISABLED_TEXT,
    EEGLAB_FONT_FAMILY,
    EEGLAB_ROW_HEIGHT,
    EEGLAB_ROW_SCALE,
    EEGLAB_TEXT,
    EEGLAB_WINDOWS_CHECKED_FILL,
    EEGLAB_WINDOWS_CHECKED_MARK,
    eeglab_button_state_style,
    eeglab_floating_dialog_stylesheet,
    set_window_stylesheet,
)
from eegprep.functions.popfunc.pop_chansel import pop_chansel
from eegprep.functions.popfunc.pop_eegplot import pop_eegplot
from eegprep.functions.sigprocfunc.eegplot import eegplot
from eegprep.functions.studyfunc._study_utils import format_components_button
from eegprep.functions.studyfunc.pop_addindepvar import (
    apply_addindepvar_combine,
    apply_addindepvar_selectfact,
    apply_addindepvar_vartype,
    read_addindepvar_selection,
)
from eegprep.functions.studyfunc.pop_studydesign import (
    apply_studydesign_add,
    apply_studydesign_delete,
    apply_studydesign_delete_variable,
    apply_studydesign_select,
    apply_studydesign_select_subjects,
    apply_studydesign_set_subjects,
    list_factors_dialog_spec,
    parse_subject_text,
    run_studydesign_edit_variable,
    run_studydesign_new_variable,
    run_studydesign_rename,
    studydesign_factor_lines,
    sync_studydesign_widgets,
)
from eegprep.functions.timefreqfunc.tf_cycle_calc import WIDTH_UNITS, tf_cycle_calc
from eegprep.plugins.firfilt._filtering import FILTER_TYPES, WINDOW_TYPES, design_firma, design_firpm, design_firws
from eegprep.plugins.firfilt._pop_common import numeric_or_none, vector_or_none
from eegprep.plugins.firfilt.kaiserbeta import kaiserbeta
from eegprep.plugins.firfilt.plotfresp import plotfresp
from eegprep.plugins.firfilt.pop_firpmord import pop_firpmord
from eegprep.plugins.firfilt.pop_firwsord import pop_firwsord

from .qt_comments import build_comments_figure
from .spec import CallbackSpec, ControlSpec, DialogSpec
from .supergui import SuperguiControl, button_text, inputgui_layout

try:  # pragma: no cover - depends on optional GUI dependency
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtWidgets import QDialog
except ImportError:  # pragma: no cover - depends on optional GUI dependency
    QtCore = None
    QtGui = None
    QtWidgets = None
    QDialog = None

_VALUE_PROPERTY = "eegprep_value"
_MULTI_SELECT_PROPERTY = "eegprep_multiselect"
_COMPONENT_COUNT_PROPERTY = "eegprep_component_count"


def _require_qt() -> tuple[Any, Any]:
    if QtCore is None or QtWidgets is None:
        raise RuntimeError(
            "PySide6 is required for EEGPrep GUI dialogs. Install it with "
            "`pip install -e .[gui]` or `pip install eegprep[gui]`."
        )
    return QtCore, QtWidgets


@functools.cache
def _windows_checkbox_class() -> Any:
    """Return the check box of Windows dialogs: MATLAB's blue when checked, with a white mark."""
    _core, widgets = _require_qt()

    class WindowsCheckBox(widgets.QCheckBox):
        def initStyleOption(self, option: Any) -> None:
            super().initStyleOption(option)
            # The Windows 11 style fills a checked box with Accent. It takes the colour of the mark from
            # HighlightedText (Qt 6.7 to 6.9), Window (6.10) or ButtonText (from 6.11), and the style sheet
            # sets ButtonText to the navy of the label. The mark gets its colour here, in the option of the
            # box, which the label does not read. A greyed box keeps the colours of the style.
            role = QtGui.QPalette.ColorRole
            state = widgets.QStyle.StateFlag
            # Qt 6.7 to 6.10.0 also fill a greyed checked box with Accent.
            if not option.state & state.State_Enabled:
                return
            option.palette.setColor(role.Accent, QtGui.QColor(EEGLAB_WINDOWS_CHECKED_FILL))
            if option.state & state.State_On:
                for mark_role in (role.HighlightedText, role.Window, role.ButtonText):
                    option.palette.setColor(mark_role, QtGui.QColor(EEGLAB_WINDOWS_CHECKED_MARK))

    return WindowsCheckBox


@functools.cache
def _return_key_filter_class() -> Any:
    """Return the filter that keeps Return in an edit box from pressing the default button of its dialog."""
    core, _widgets = _require_qt()

    class ReturnKeyFilter(core.QObject):
        def eventFilter(self, watched: Any, event: Any) -> bool:  # noqa: N802 - Qt API name
            keys = (core.Qt.Key.Key_Return, core.Qt.Key.Key_Enter)
            if event.type() != core.QEvent.Type.KeyPress or event.key() not in keys:
                return False
            # QLineEdit runs its callback and leaves the key unaccepted, which QDialog reads as a press on Ok
            watched.event(event)
            event.accept()
            return True

    return ReturnKeyFilter


def _qt_isinstance(widget: Any, *names: str) -> bool:
    if widget is None:
        return False
    _core, widgets = _require_qt()
    return isinstance(widget, tuple(getattr(widgets, name) for name in names))


def _is_button(widget: Any) -> bool:
    return _qt_isinstance(widget, "QAbstractButton")


def _is_combo(widget: Any) -> bool:
    return _qt_isinstance(widget, "QComboBox")


def _is_line_edit(widget: Any) -> bool:
    return _qt_isinstance(widget, "QLineEdit", "QAbstractSpinBox")


def _is_text_widget(widget: Any) -> bool:
    return _qt_isinstance(widget, "QLineEdit", "QLabel", "QAbstractButton", "QPlainTextEdit", "QTextEdit")


def _reads_text(widget: Any) -> bool:
    return _qt_isinstance(widget, "QLineEdit", "QLabel", "QAbstractButton")


def _is_qt_object(widget: Any) -> bool:
    if widget is None:
        return False
    core, _widgets = _require_qt()
    return isinstance(widget, core.QObject)


class QtDialogRenderer:
    """Render :class:`DialogSpec` using PySide6 widgets."""

    # Implementations live at module scope; these aliases preserve existing
    # QtDialogRenderer._helper callers.
    _QDialog: Any
    _apply_eeglab_style: Any
    _row_weights: Any
    _row_stretch: Any
    _add_buttons: Any
    _apply_spec_size: Any
    _apply_font_hints: Any
    _apply_widget_size_policy: Any
    _accept_if_valid: Any
    _validation_message: Any
    _validate_pop_reref_dialog: Any
    _validate_pop_interp_dialog: Any
    _callback_channels: Any
    _parse_channel_text: Any
    _parse_numeric_text: Any
    _widget_number: Any
    _widget_vector: Any
    _combo_choice: Any
    _is_int_text: Any
    _widget_checked: Any
    _widget_text: Any
    _plot_tf_cycle_calc: Any
    _estimate_fir_kaiser_beta: Any
    _estimate_firws_order: Any
    _estimate_firpm_order: Any
    _plot_fir_response: Any
    _sync_numeric: Any
    _select_event_types: Any
    _select_event_field: Any
    _mirror_text: Any
    _select_channels: Any
    _dipfit_coregister: Any
    _navigate_event: Any
    _navigate_channel: Any
    _select_file: Any
    _editset_from_dataset: Any
    _edit_event_structure: Any
    _open_eegplot: Any
    _open_rejection_browser: Any
    _set_headplot_setup_mode: Any
    _set_headplot_mesh_choice: Any
    _run_headplot_manual_coreg: Any
    _choice_or_text: Any
    _show_callback_message: Any
    _edit_text: Any
    _select_interp_channels: Any
    _store_interp_selection: Any
    _set_reref_mode: Any
    _set_enabled: Any
    _show_help: Any
    _clear_widgets: Any
    _select_study_components: Any
    _apply_study_component_selection: Any
    _read_widget: Any

    def run(
        self,
        spec: DialogSpec,
        initial_values: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        app, dialog, widgets = self.build_dialog(spec, initial_values=initial_values)
        app.processEvents()
        activate_application(app)
        if dialog.exec() != self._QDialog().Accepted:
            return None
        values = {tag: self._read_widget(widget) for tag, widget in widgets.items()}
        eventnum = widgets.get("eventnum")
        state = getattr(eventnum, _EVENT_STATE_ATTR, None) if eventnum is not None else None
        if isinstance(state, dict):
            values["field_displays"] = state["field_displays"]
            values["structure_ops"] = state["structure_ops"]
        return values

    def build_dialog(
        self,
        spec: DialogSpec,
        initial_values: Mapping[str, Any] | None = None,
        *,
        available_height: int | None = None,
    ) -> tuple[Any, Any, dict[str, Any]]:
        """Build a dialog without executing it, for screenshot capture.

        ``available_height`` is the tallest window the screen can show (by default the screen of the dialog,
        less its title bar). A window whose rows need more scrolls them, so its buttons stay in reach.
        """
        qt_core, qt_widgets = _require_qt()
        if spec.layout == "comments":
            app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
            dialog, editor = build_comments_figure(qt_core, qt_widgets, spec, initial_values or {})
            return app, dialog, {"comments": editor}
        if spec.layout not in ("qt", "supergui"):
            raise ValueError(f"Unknown dialog layout: {spec.layout}")

        app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
        dialog = qt_widgets.QDialog()
        dialog.setObjectName(spec.function_name)
        dialog.setWindowTitle(spec.title)
        self._apply_eeglab_style(dialog, spec)
        if spec.layout == "supergui":
            return app, dialog, self._build_supergui(qt_widgets, dialog, spec, initial_values or {}, available_height)
        layout = qt_widgets.QVBoxLayout(dialog)
        layout.setContentsMargins(*spec.content_margins)
        layout.setSpacing(spec.row_spacing)
        content_layout = layout
        if spec.scrollable:
            content_widget = qt_widgets.QWidget()
            content_layout = qt_widgets.QVBoxLayout(content_widget)
            content_layout.setContentsMargins(0, 0, 0, 0)
            content_layout.setSpacing(spec.row_spacing)
        else:
            content_widget = dialog

        initial_values = initial_values or {}
        widgets: dict[str, Any] = {}
        index = 0
        most_columns = max((len(self._row_weights(row)) for row in spec.geometry), default=1)
        # MATLAB supergui uses 0.02 * 5 / max_columns as horizontal spacing.
        # getcoord subtracts 1.5 times that fraction from each control's width.
        gap_share = 1.5 * 0.02 * 5 / most_columns
        column_spacing = spec.column_spacing
        if column_spacing is None:
            column_spacing = 0 if spec.weighted_columns else 4
        row_height = _row_height(qt_widgets, dialog, spec)
        share_height = _rows_share_height(spec)
        for row_index, row_geometry in enumerate(spec.geometry):
            weights = self._row_weights(row_geometry)
            row_total = sum(weights)
            row_container = qt_widgets.QWidget()
            content_row_height = _content_row_height(spec, row_index, row_height)
            row_layout = qt_widgets.QHBoxLayout(row_container)
            # A strut keeps the normal row height while letting taller controls request more room.
            row_layout.addStrut(content_row_height)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(column_spacing)
            added_visible_widget = False
            for column, weight in enumerate(weights):
                if index >= len(spec.controls):
                    break
                control = spec.controls[index]
                widget = self._build_widget(qt_widgets, control, initial_values)
                if control.tag:
                    widgets[control.tag] = widget
                if spec.weighted_columns:
                    widget.setSizePolicy(qt_widgets.QSizePolicy.Ignored, widget.sizePolicy().verticalPolicy())
                    if column and spec.column_spacing is None:
                        row_layout.addStretch(round(10000 * gap_share))
                    stretch = max(1, round(10000 * (weight / row_total - gap_share)))
                    row_layout.addWidget(widget, stretch)
                    added_visible_widget = added_visible_widget or control.style.lower() != "spacer"
                    index += 1
                    continue
                stretch = max(1, round(float(weight) * 100))
                if control.style.lower() == "spacer":
                    row_layout.addStretch(stretch)
                elif control.style.lower() == "textarea":
                    row_layout.addWidget(widget, stretch)
                    added_visible_widget = True
                else:
                    row_layout.addWidget(widget, stretch, qt_core.Qt.AlignVCenter)
                    added_visible_widget = True
                index += 1
            if added_visible_widget or share_height:
                fixed = spec.geomvert is None and not share_height
                if fixed and not row_layout.expandingDirections() & qt_core.Qt.Vertical:
                    row_container.setSizePolicy(qt_widgets.QSizePolicy.Expanding, qt_widgets.QSizePolicy.Fixed)
                content_layout.addWidget(row_container, self._row_stretch(spec, row_index))
            else:
                # Qt puts the gap between rows on one side only of a blank space, hence the gap added here.
                content_layout.addSpacing(content_row_height + spec.row_spacing)

        if spec.scrollable:
            layout.addWidget(_scroll_area(spec, content_widget), 1)

        for control in spec.controls:
            self._connect_callback(control.callback, widgets)

        self._add_buttons(qt_widgets, layout, spec, dialog, widgets)
        dialog.adjustSize()
        if not self._apply_spec_size(dialog, spec, available_height):
            # The rows are taller than the screen: move them into a scroll area, the buttons stay below it.
            # The widgets are kept, since their callbacks are already connected.
            content_widget = qt_widgets.QWidget()
            content_layout = qt_widgets.QVBoxLayout(content_widget)
            content_layout.setContentsMargins(0, 0, 0, 0)
            content_layout.setSpacing(spec.row_spacing)
            while layout.count() > 1:  # the last item is the row of buttons
                stretch = layout.stretch(0)
                item = layout.takeAt(0)
                if item.widget() is not None:
                    content_layout.addWidget(item.widget(), stretch)
                else:
                    content_layout.addItem(item)
            scroll_area = _scroll_area(spec, content_widget)
            layout.insertWidget(0, scroll_area, 1)
            # A scroll area does not pass the minimum width of its rows on to the window (on Windows the rows of
            # pop_rejmenu were cut by 353 pixels): keep that width, plus the scroll bar, its spacing, the frame and
            # the margins, as a window that does not scroll keeps it. The rows are polished and laid out in their
            # new parent first, since that sets their minimum width.
            scroll_area.ensurePolished()
            content_layout.activate()
            margins = scroll_area.contentsMargins()
            spacing = scroll_area.style().pixelMetric(
                qt_widgets.QStyle.PixelMetric.PM_ScrollView_ScrollBarSpacing, None, scroll_area
            )
            needed = (
                content_widget.minimumSizeHint().width()
                + scroll_area.verticalScrollBar().sizeHint().width()
                + max(0, spacing)
                + 2 * scroll_area.frameWidth()
                + margins.left()
                + margins.right()
            )
            scroll_area.setMinimumWidth(needed)
            layout.activate()  # drops the minimum height the rows gave the window
            self._apply_spec_size(dialog, replace(spec, scrollable=True), available_height)
        return app, dialog, widgets

    def _build_supergui(
        self,
        qt_widgets: Any,
        dialog: Any,
        spec: DialogSpec,
        initial_values: Mapping[str, Any],
        available_height: int | None,
    ) -> dict[str, Any]:
        """Place the controls where EEGLAB's inputgui.m and supergui.m place them; return the tagged widgets."""
        geometry = [self._row_weights(row) for row in spec.geometry]
        geomvert = spec.geomvert
        placed: list[Any] = []
        widgets: dict[str, Any] = {}
        for control in spec.controls:
            if control.style.lower() == "spacer":
                placed.append(None)
                continue
            widget = self._build_widget(qt_widgets, control, initial_values)
            if control.style.lower() == "text":
                # MATLAB draws a text from the top of its box
                widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignLeft | QtCore.Qt.AlignmentFlag.AlignTop)
                widget.matlab_line_step = True
            elif control.style.lower() == "pushbutton":
                # MATLAB draws the label as HTML, which collapses runs of white space inside a line; && keeps
                # Qt from reading & as a shortcut marker
                lines = button_text(control.string).split("\n")
                widget.setText("\n".join(" ".join(line.split()) for line in lines).replace("&", "&&"))
            if control.tag:
                widgets[control.tag] = widget
            placed.append(widget)
        buttons = _dialog_buttons(qt_widgets, spec, dialog, widgets) if spec.addbuttons else None
        # the cells inputgui.m adds: an empty row, then Help, nothing, Cancel and Ok
        placed.extend([None] * spec.skipline)
        if buttons is not None:
            placed.extend([buttons[0], None, buttons[1], buttons[2]])

        for widget in placed:
            if widget is not None:
                widget.setParent(dialog)
                widget.ensurePolished()

        def measured(widget: Any, control: ControlSpec | None = None) -> SuperguiControl:
            if widget is None:
                return SuperguiControl(None)
            if _qt_isinstance(widget, "QGroupBox"):
                # MATLAB positions uipanels without including their title in figure sizing.
                return SuperguiControl("panel")
            if control is not None and control.style == "link2lines":
                return SuperguiControl("link2lines")
            return SuperguiControl(
                control.style if control and control.display_as_text else _supergui_style(widget),
                _text_extent(widget),
                control.fit_width if control else True,
                control.vertshift if control else False,
                control.vertexpand if control else 1.0,
            )

        figure = inputgui_layout(
            geometry,
            [
                measured(widget, control)
                for widget, control in zip(placed[: len(spec.controls)], spec.controls, strict=True)
            ],
            None if buttons is None else (measured(buttons[0]), measured(buttons[1]), measured(buttons[2])),
            geomvert=geomvert,
            geom=spec.geom,
            skipline=spec.skipline,
            borders=spec.borders,
            spacing=spec.spacing,
            minwidth=spec.minwidth,
        )
        if available_height is None:
            title_height = dialog.style().pixelMetric(qt_widgets.QStyle.PixelMetric.PM_TitleBarHeight)
            available_height = qt_widgets.QApplication.primaryScreen().availableGeometry().height() - title_height
        overflow = round(figure.height) > available_height
        content = qt_widgets.QWidget(dialog) if overflow else dialog
        layout = _FigureLayout(content)
        for widget in placed:
            if widget is not None:
                layout.addWidget(widget)
        layout.set_figure(figure)
        for control in spec.controls:
            self._connect_callback(control.callback, widgets)
        size = layout.sizeHint()
        if overflow:
            content.setMinimumHeight(size.height())
            scroll = _scroll_area(spec, content)
            outer = qt_widgets.QVBoxLayout(dialog)
            outer.setContentsMargins(0, 0, 0, 0)
            outer.addWidget(scroll)
            dialog.resize(size.width() + scroll.verticalScrollBar().sizeHint().width(), available_height)
        else:
            dialog.resize(size)
        layout.activate()
        return widgets

    def _build_widget(self, QtWidgets: Any, control: ControlSpec, initial_values: Mapping[str, Any]) -> Any:
        style = control.style.lower()
        value = initial_values.get(control.tag, control.value)
        if style == "text":
            widget = _TextLabel(control.string)
            if control.wrap:
                widget.setWordWrap(True)
        elif style == "edit":
            text = "" if value is None else str(value)
            widget = QtWidgets.QLabel(text) if control.display_as_text else QtWidgets.QLineEdit(text)
            if control.horizontal_alignment == "center":
                widget.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        elif style == "link2lines":
            widget = _LinkedRows()
        elif style == "panel":
            widget = QtWidgets.QGroupBox(control.string)
        elif style == "textarea":
            widget = QtWidgets.QTextEdit()
            widget.setPlainText("" if value is None else str(value))
        elif style == "pushbutton":
            widget = QtWidgets.QPushButton(control.string)
            widget.setAutoDefault(False)
            widget.setDefault(False)
            if value is not None:
                widget.setProperty(_VALUE_PROPERTY, value)
        elif style == "checkbox":
            widget = (_windows_checkbox_class() if sys.platform == "win32" else QtWidgets.QCheckBox)(control.string)
            widget.setChecked(bool(value))
            # The macOS style lays checkboxes out by a larger rect: taller rows, box starts 2 px left.
            widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        elif style in {"radio", "radiobutton"}:
            widget = QtWidgets.QRadioButton(control.string)
            widget.setChecked(bool(value))
            widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)
        elif style == "popupmenu":
            widget = QtWidgets.QComboBox()
            widget.addItems([item.strip() for item in control.string.split("|")])
            try:
                index = int(value) - 1
            except (TypeError, ValueError):
                index = 0
            if 0 <= index < widget.count():
                widget.setCurrentIndex(index)
        elif style == "listbox":
            widget = QtWidgets.QListWidget()
            widget.addItems(list(control.string.split("|")))
            if _is_sequence_value(value):
                widget.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
                widget.setProperty(_MULTI_SELECT_PROPERTY, True)
                selected_rows = [int(item) - 1 for item in value]
                if selected_rows and 0 <= selected_rows[0] < widget.count():
                    widget.setCurrentRow(selected_rows[0])
                for row in selected_rows:
                    if 0 <= row < widget.count():
                        widget.item(row).setSelected(True)
            else:
                try:
                    index = int(value) - 1
                except (TypeError, ValueError):
                    index = 0
                if 0 <= index < widget.count():
                    widget.setCurrentRow(index)
        elif style == "spacer":
            widget = QtWidgets.QWidget()
        else:
            raise ValueError(f"Unsupported GUI control style: {control.style}")

        if control.tag:
            widget.setObjectName(control.tag)
        if control.tooltip:
            widget.setToolTip(control.tooltip)
        self._apply_font_hints(widget, control)
        self._apply_widget_size_policy(QtWidgets, widget, style)
        widget.setEnabled(control.enabled)
        if not control.visible:
            # setVisible(True) would open this widget, which has no parent yet, as a window of its own
            widget.hide()
        return widget

    def _bind_index_navigation(self, widgets: dict[str, Any], params: Mapping[str, Any], index_tag: str) -> None:
        source = widgets.get(params["source"])
        if source is None:
            return

        def navigate(*_args, params=params, index_tag=index_tag):
            _navigate_indexed_form(widgets, params, index_tag=index_tag)

        if _is_button(source):
            source.clicked.connect(navigate)
        if _is_line_edit(source):
            setattr(source, _DISPLAYED_INDEX_ATTR, 1)
            source._eegprep_index_nav = (params, index_tag)
            source.editingFinished.connect(navigate)
            # pop_editeventvals.m:571, pop_chanedit.m:388: Return runs the callback of the box, the window stays open
            source.installEventFilter(_return_key_filter_class()(source))

    def _connect_callback(self, callback: CallbackSpec | None, widgets: dict[str, Any]) -> None:
        if callback is None:
            return
        params = callback.params
        if callback.name == "sync_time_to_samples":
            source = widgets[params["source"]]
            target = widgets[params["target"]]
            multiplier = float(params["srate"])
            source.editingFinished.connect(lambda: self._sync_numeric(source, target, multiplier))
        elif callback.name == "sync_samples_to_time":
            source = widgets[params["source"]]
            target = widgets[params["target"]]
            multiplier = 1.0 / float(params["srate"])
            source.editingFinished.connect(lambda: self._sync_numeric(source, target, multiplier))
        elif callback.name == "select_event_types":
            button = widgets[params["button"]]
            target = widgets[params["target"]]
            button.clicked.connect(lambda: self._select_event_types(button, target, params, widgets))
        elif callback.name == "select_event_field":
            button = widgets[params["button"]]
            target = widgets[params["target"]]
            button.clicked.connect(lambda: self._select_event_field(button, target, params, widgets))
        elif callback.name == "mirror_text":
            source = widgets[params["source"]]
            target = widgets[params["target"]]
            source.editingFinished.connect(lambda: self._mirror_text(source, target))
        elif callback.name == "set_algorithm_options":
            source = widgets.get("icatype")
            target = widgets.get(params["target"])
            choices = tuple(params.get("options", ()))

            def apply_options(index, target=target, choices=choices):
                if target is not None and _is_text_widget(target) and 0 <= int(index) < len(choices):
                    target.setText(str(choices[int(index)]))

            if source is not None and _qt_isinstance(source, "QListWidget"):
                source.currentRowChanged.connect(apply_options)
        elif callback.name == "study_channel_subjects":
            channel_list = widgets[params["source"]]
            subject_list = widgets[params["target"]]
            subjects = params["subjects"]

            def show_subjects(label):
                subject_list.clear()
                subject_list.addItems([subjects[0], *[f"{name} {label}".strip() for name in subjects[1:]]])
                subject_list.setCurrentRow(0)

            def refresh_subjects():
                selected = channel_list.selectedIndexes()
                show_subjects(params["labels"][selected[0].row()] if len(selected) == 1 else "")

            def select_all_channels():
                # pop_chanplot.m lines 399-409 (sel_all_chans)
                channel_list.selectAll()
                show_subjects("All")

            channel_list.itemSelectionChanged.connect(refresh_subjects)
            widgets[params["select_all"]].clicked.connect(select_all_channels)
        elif callback.name == "select_channels":
            button = widgets[params["button"]]
            target = widgets[params["target"]]
            button.clicked.connect(lambda: self._select_channels(button, target, params))
        elif callback.name == "set_reref_mode":
            source = widgets[params["source"]]
            source.toggled.connect(lambda checked: self._set_reref_mode(widgets, params["mode"], checked))
        elif callback.name == "toggle_enabled":
            source = widgets[params["source"]]
            sources = [widgets[tag] for tag in params.get("sources", (params["source"],)) if tag in widgets]
            targets = [widgets[tag] for tag in params["targets"] if tag in widgets]
            readonly_targets = [widgets[tag] for tag in params.get("readonly_targets", ()) if tag in widgets]
            # "invert": targets are enabled while the sources are unchecked.
            invert = bool(params.get("invert", False))
            uncheck = bool(params.get("uncheck_on_disable", False))

            def apply_enabled(
                _checked: bool = False,
                sources=sources,
                targets=targets,
                readonly_targets=readonly_targets,
                uncheck=uncheck,
            ) -> None:
                enabled = any(box.isChecked() for box in sources) != invert
                self._set_enabled(targets, enabled)
                for widget in readonly_targets:
                    if hasattr(widget, "setReadOnly"):
                        widget.setReadOnly(not enabled)
                if not enabled and uncheck:
                    for widget in targets:
                        if _qt_isinstance(widget, "QCheckBox"):
                            widget.setChecked(False)

            source.toggled.connect(apply_enabled)
            apply_enabled()
        elif callback.name == "toggle_checked_text":
            source = widgets[params["source"]]
            target = widgets[params["target"]]
            checked_text = str(params["checked"])
            unchecked_text = str(params["unchecked"])

            def apply_text(checked: bool, target: Any = target) -> None:
                target.setText(checked_text if checked else unchecked_text)

            source.toggled.connect(apply_text)
            apply_text(bool(source.isChecked()))
        elif callback.name == "toggle_index_enabled":
            source = widgets[params["source"]]
            targets = [widgets[tag] for tag in params["targets"] if tag in widgets]
            changed = (
                source.currentRowChanged if isinstance(source, QtWidgets.QListWidget) else source.currentIndexChanged
            )
            selected = source.currentRow() if isinstance(source, QtWidgets.QListWidget) else source.currentIndex()

            def apply_index(index: int, targets: list[Any] = targets, params: Mapping[str, Any] = params) -> None:
                # "enabled_index": one 1-based row, or a tuple of rows.
                rows = params["enabled_index"]
                enabled = index + 1 in (rows if isinstance(rows, tuple) else (int(rows),))
                self._set_enabled(targets, enabled)
                if params.get("uncheck") and not enabled:
                    for target in targets:
                        if isinstance(target, QtWidgets.QCheckBox):
                            target.setChecked(False)

            changed.connect(apply_index)
            apply_index(selected)
        elif callback.name == "dipfit_coregister":
            button = widgets[params.get("button", "coregister")]
            button.clicked.connect(lambda: self._dipfit_coregister(button, widgets, params))
        elif callback.name == "dipfit_nonlinear_action":
            button = widgets[params["button"]]
            button.clicked.connect(
                lambda _checked=False, params=params: _dipfit_nonlinear_action(button, widgets, params)
            )
        elif callback.name == "dipfit_template":
            source = widgets[params["source"]]
            templates = list(params["templates"])

            def apply_template(index: int, templates=templates) -> None:
                template = templates[index] if 0 <= index < len(templates) else {}
                for tag in ("hdmfile", "mrifile", "chanfile", "coord_transform"):
                    widget = widgets.get(tag)
                    if widget is not None and tag in template:
                        widget.setText(str(template[tag]))
                coord = widgets.get("coordformat")
                if coord is not None and "coordformat" in template:
                    coord_index = int(template["coordformat"]) - 1
                    if 0 <= coord_index < coord.count():
                        coord.setCurrentIndex(coord_index)
                no_coreg = widgets.get("no_coreg")
                if no_coreg is not None and "no_coreg" in template:
                    no_coreg.setChecked(bool(template["no_coreg"]))
                browse = bool(template.get("browse", False))
                for tag in ("hdmfile_browse", "mrifile_browse", "chanfile_browse"):
                    button = widgets.get(tag)
                    if button is not None:
                        button.setEnabled(browse)

            source.currentIndexChanged.connect(apply_template)
        elif callback.name == "dipfit_source_model":
            source = widgets[params.get("source", "source_choice")]

            def update_model(index: int, params=params) -> None:
                custom = index == params["custom_index"]
                widgets["sourcemodel"].setText(params["files"][index])
                widgets["sourcemodel"].setEnabled(custom)
                widgets["source_browse"].setEnabled(custom)
                widgets["sourcemodel2mni"].setText(params["transforms"][index])
                widgets["downsample"].setText(params["downsample"][index])
                widgets["downsample"].setEnabled(bool(params["downsample_enabled"][index]))

            source.currentIndexChanged.connect(update_model)
        elif callback.name == "choice_text":
            source = widgets[params["source"]]
            target = widgets[params["target"]]
            texts = [str(item) for item in params["texts"]]
            browse = widgets.get(params["browse"]) if params.get("browse") else None

            def apply_choice(index: int, texts=texts, target=target, browse=browse) -> None:
                text = texts[index] if 0 <= index < len(texts) else ""
                target.setText(text)
                if browse is not None:
                    browse.setEnabled(text == "")

            source.currentIndexChanged.connect(apply_choice)
            if params.get("initialize"):
                apply_choice(source.currentIndex())
        elif callback.name == "select_interp_channels":
            button = widgets[params["button"]]
            target = widgets[params["target"]]
            button.clicked.connect(lambda: self._select_interp_channels(button, target, params))
        elif callback.name == "edit_event_structure":
            button = widgets[params["button"]]
            button.clicked.connect(lambda: self._edit_event_structure(button, widgets, params))
        elif callback.name == "editset_from_dataset":
            button = widgets[params["button"]]
            target = widgets[params["target"]]
            button.clicked.connect(lambda: self._editset_from_dataset(button, target, params))
        elif callback.name == "select_file":
            button = widgets[params["button"]]
            target = widgets[params["target"]]
            button.clicked.connect(lambda: self._select_file(button, target, params, widgets))
        elif callback.name == "headplot_setup_mode":
            source = widgets[params["source"]]
            source.toggled.connect(lambda checked: self._set_headplot_setup_mode(widgets, params, checked))
            if source.isChecked():
                self._set_headplot_setup_mode(widgets, params, True)
        elif callback.name == "headplot_mesh_choice":
            source = widgets.get(params["source"])
            if source is not None:
                source.currentIndexChanged.connect(lambda index: self._set_headplot_mesh_choice(widgets, params, index))
        elif callback.name == "show_message":
            source = widgets.get(params["button"])
            if source is not None:
                source.clicked.connect(lambda: self._show_callback_message(source, params))
        elif callback.name == "edit_text":
            source = widgets.get(params["button"])
            target = widgets.get(params.get("target", params["button"]))
            if source is not None and target is not None:
                source.clicked.connect(lambda: self._edit_text(source, target, params))
        elif callback.name == "open_eegplot":
            source = widgets.get(params["button"])
            if source is not None:
                source.clicked.connect(lambda: self._open_eegplot(source, params))
        elif callback.name == "open_rejection_browser":
            source = widgets.get(params["button"])
            if source is not None:
                source.clicked.connect(lambda: self._open_rejection_browser(source, widgets, params))
        elif callback.name == "submit_dialog":
            source = widgets[params["button"]]
            if _is_line_edit(source):
                flag = widgets[params.get("flag", params["button"])]
                source.installEventFilter(_return_key_filter_class()(source))
                source.returnPressed.connect(
                    lambda flag=flag: (flag.setProperty(_VALUE_PROPERTY, True), flag.window().accept())
                )
                return

            def submit(_checked: bool = False, button: Any = source) -> None:
                if "validate" in params:
                    message = params["validate"]()
                    if message:
                        warndlg2(message, button.window().windowTitle(), parent=button)
                        return
                if "confirm" in params:
                    if (
                        questdlg2(
                            params["confirm"],
                            button.window().windowTitle(),
                            "No",
                            "Yes",
                            "Yes",
                            parent=button,
                        )
                        != "Yes"
                    ):
                        return
                button.setProperty(_VALUE_PROPERTY, True)
                button.window().accept()

            source.clicked.connect(submit)
        elif callback.name == "accept_dialog":
            source = widgets[params["button"]]
            source.clicked.connect(source.window().accept)
        elif callback.name == "run_dialog_action":
            source = widgets[params["button"]]
            if _qt_isinstance(source, "QListWidget"):
                signal = source.currentRowChanged
            elif _is_line_edit(source):
                signal = source.editingFinished
            else:
                signal = source.clicked
            signal.connect(lambda: _run_dialog_action(source, widgets, params))
        elif callback.name == "close_dialog":
            source = widgets[params["button"]]
            dialog = source.window()
            if params["accept"]:
                source.setDefault(True)
                source.clicked.connect(dialog.accept)
            else:
                source.clicked.connect(dialog.reject)
        elif callback.name == "show_help":
            source = widgets[params["button"]]
            source.clicked.connect(lambda: pophelp(params["function"], parent=source))
        elif callback.name == "select_color":
            source = widgets[params["button"]]
            source.clicked.connect(lambda: _select_color(source, params))
        elif callback.name == "set_value":
            source = widgets.get(params["source"])
            target = widgets.get(params["target"])
            if source is not None and target is not None:
                source.clicked.connect(lambda: target.setProperty(_VALUE_PROPERTY, params["value"]))
        elif callback.name == "headplot_manual_coreg":
            source = widgets.get(params["button"])
            if source is not None:
                source.clicked.connect(lambda: self._run_headplot_manual_coreg(source, widgets, params))
        elif callback.name == "tf_cycle_calc":
            source = widgets.get(params["button"])
            if source is not None:
                source.clicked.connect(lambda: self._run_tf_cycle_calc(source, widgets, params))
        elif callback.name == "tf_cycle_calc_plot":
            source = widgets.get(params.get("button", "plot"))
            if source is not None:
                source.clicked.connect(lambda: self._plot_tf_cycle_calc(source, widgets))
        elif callback.name == "fir_kaiser_beta":
            source = widgets.get(params.get("button"))
            if source is not None:
                source.clicked.connect(lambda: self._estimate_fir_kaiser_beta(source, widgets, params))
        elif callback.name == "firws_order":
            source = widgets.get(params.get("button"))
            if source is not None:
                source.clicked.connect(lambda: self._estimate_firws_order(source, widgets, params))
        elif callback.name == "firpm_order":
            source = widgets.get(params.get("button"))
            if source is not None:
                source.clicked.connect(lambda: self._estimate_firpm_order(source, widgets, params))
        elif callback.name == "fir_response_plot":
            source = widgets.get(params.get("button"))
            if source is not None:
                source.clicked.connect(lambda: self._plot_fir_response(source, widgets, params))
        elif callback.name == "navigate_event":
            self._bind_index_navigation(widgets, params, "eventnum_tag")
        elif callback.name == "navigate_channel":
            self._bind_index_navigation(widgets, params, "channel_tag")
        elif callback.name == "studywizard_pages":
            _bind_studywizard_pages(widgets, params)
        elif callback.name == "study_pages":
            _bind_study_pages(widgets, params)
        elif callback.name == "clear_widgets":
            source = widgets.get(params["button"])
            if source is not None:
                source.clicked.connect(lambda: self._clear_widgets(widgets, params))
        elif callback.name == "select_study_components":
            button = widgets.get(params["button"])
            if button is not None:
                button.setProperty(_COMPONENT_COUNT_PROPERTY, int(params.get("count", 0)))
                button.clicked.connect(lambda: self._select_study_components(button, widgets, params))
        elif callback.name == "addindepvar_selectfact":
            source = widgets.get("lbfact0")
            if source is not None:
                source.currentRowChanged.connect(lambda _row: apply_addindepvar_selectfact(widgets, params))
                _bind_addindepvar_accept(widgets, params)
        elif callback.name == "addindepvar_vartype":
            source = widgets.get("vartype")
            if source is not None:
                source.currentIndexChanged.connect(lambda _index: apply_addindepvar_vartype(widgets, params))
        elif callback.name == "addindepvar_combine":
            source = widgets.get("combine1")
            if source is not None:
                source.clicked.connect(lambda: self._combine_addindepvar_values(source, widgets, params))
        elif callback.name == "studydesign_set_subjects":
            source = widgets.get("subjects")
            if source is not None:
                source.editingFinished.connect(lambda: self._studydesign_set_subjects(source, widgets, params))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_select_subjects":
            source = widgets.get("select_subjects")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_pick_subjects(source, widgets, params))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_add_design":
            source = widgets.get("new_design")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_action(source, widgets, params, "add"))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_rename_design":
            source = widgets.get("rename_design")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_action(source, widgets, params, "rename"))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_delete_design":
            source = widgets.get("delete_design")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_action(source, widgets, params, "delete"))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_select_design":
            source = widgets.get("designind")
            if source is not None:
                source.currentRowChanged.connect(
                    lambda row: self._studydesign_action(source, widgets, params, "select")
                )
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_edit_variable":
            source = widgets.get("edit_variable")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_action(source, widgets, params, "edit"))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_delete_variable":
            source = widgets.get("delete_variable")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_action(source, widgets, params, "delete_variable"))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_list_factors":
            source = widgets.get("list_factors")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_action(source, widgets, params, "list"))
                self._bind_studydesign(widgets, params)
        elif callback.name == "studydesign_new_variable":
            source = widgets.get("new_variable")
            if source is not None:
                source.clicked.connect(lambda: self._studydesign_new_variable(source, widgets, params))
                self._bind_studydesign(widgets, params)

    def _run_tf_cycle_calc(self, button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
        fft_widget = widgets.get(str(params.get("fft", "")))
        if self._widget_checked(fft_widget):
            warndlg2(
                "Use constant wavelet width rather than FFT flag for STFT analysis with TF cycle calc.",
                "Warning",
                parent=button,
            )
            return
        freqs_widget = widgets.get(str(params.get("freqs", "")))
        cycles_widget = widgets.get(str(params.get("cycles", "")))
        if freqs_widget is None or cycles_widget is None:
            return
        dialog_result = self.run(tf_cycle_calc_dialog_spec(freqs=self._widget_text(freqs_widget)))
        if dialog_result is None:
            return
        try:
            unit = WIDTH_UNITS[int(dialog_result.get("widthpop", 1)) - 1]
            result = tf_cycle_calc(
                freqs=dialog_result.get("freqedit", ""),
                width=dialog_result.get("widthedit", ""),
                width_unit=unit,
                log_spaced=bool(dialog_result.get("spacingcheck", False)),
            )
        except (IndexError, ValueError) as exc:
            warndlg2(str(exc), "Warning", parent=button)
            return
        if result.cycles.size > 1 and result.cycles[1] <= 1:
            warndlg2(
                "cycles(2) <= 1. This will give incorrect results in pop_newtimef. Use vector of frequencies.",
                "Warning",
                parent=button,
            )
            return
        freqs_widget.setText(_format_numeric_vector(result.widths_table[:, 0]))
        cycles_widget.setText(_format_numeric_vector(result.cycles))

    def _combine_addindepvar_values(self, button: Any, widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
        message = apply_addindepvar_combine(widgets, params)
        if not message:
            return
        warndlg2(message, "Warning", parent=button)

    def _bind_studydesign(self, widgets: Mapping[str, Any], state: dict[str, Any]) -> None:
        if state.get("_bound"):
            return
        state["_bound"] = True
        summary = widgets.get("variable_summary")
        if summary is not None:
            summary.currentRowChanged.connect(lambda row: state.__setitem__("variable_index", int(row) + 1))
        sync_studydesign_widgets(dict(widgets), state)

    def _studydesign_action(self, button: Any, widgets: Mapping[str, Any], params: dict[str, Any], action: str) -> None:
        warning = None
        changed = True
        if action == "add":
            apply_studydesign_add(params)
        elif action == "delete":
            warning = apply_studydesign_delete(params)
        elif action == "rename":
            changed = run_studydesign_rename(params, renderer=self)
        elif action == "select":
            apply_studydesign_select(params, int(widgets["designind"].currentRow()) + 1)
        elif action == "delete_variable":
            changed = apply_studydesign_delete_variable(params)
        elif action == "edit":
            changed = run_studydesign_edit_variable(params, renderer=self)
        elif action == "list":
            design = params["designs"][int(params["design_index"]) - 1]
            self.run(list_factors_dialog_spec(studydesign_factor_lines(design, params["datasetinfo"])))
            return
        else:
            return
        if warning:
            warndlg2(warning, "Warning", parent=button)
            return
        if changed:
            sync_studydesign_widgets(dict(widgets), params)

    def _studydesign_set_subjects(self, edit: Any, widgets: Mapping[str, Any], params: dict[str, Any]) -> None:
        warning = apply_studydesign_set_subjects(params, str(edit.text()))
        if warning:
            edit.blockSignals(True)
            edit.setText("")
            edit.blockSignals(False)
            warndlg2(warning, "Warning", parent=edit)
        sync_studydesign_widgets(dict(widgets), params)

    def _studydesign_pick_subjects(self, button: Any, widgets: Mapping[str, Any], params: dict[str, Any]) -> None:
        from eegprep.functions.popfunc.pop_chansel import pop_chansel

        subjects = list(params["subjects"])
        text = str(widgets["subjects"].text())
        if text.strip():
            chosen = set(parse_subject_text(text))
            selected = [index for index, subject in enumerate(subjects, start=1) if subject in chosen]
        else:
            selected = list(range(1, len(subjects) + 1))
        indices, _text, labels = pop_chansel(
            [{"labels": subject} for subject in subjects],
            select=selected or list(range(1, len(subjects) + 1)),
            parent=button.window(),
        )
        if not indices:
            return
        apply_studydesign_select_subjects(params, list(labels))
        sync_studydesign_widgets(dict(widgets), params)

    def _studydesign_new_variable(self, button: Any, widgets: Mapping[str, Any], params: dict[str, Any]) -> None:
        del button
        warning, variables = run_studydesign_new_variable(params, renderer=self)
        if warning:
            warndlg2(warning, "Warning", parent=widgets.get("new_variable"))
            return
        if not variables:
            return
        sync_studydesign_widgets(dict(widgets), params)


def _QDialog() -> Any:
    if QDialog is None:
        raise RuntimeError(
            "PySide6 is required for EEGPrep GUI dialogs. Install it with "
            "`pip install -e .[gui]` or `pip install eegprep[gui]`."
        )
    return QDialog


def _apply_eeglab_style(dialog: Any, spec: DialogSpec) -> None:
    base_stylesheet = f"""
        QDialog {{
            background: {EEGLAB_BACKGROUND};
            color: {EEGLAB_TEXT};
            font-size: 16px;
        }}
        QGroupBox, QLabel, QCheckBox, QRadioButton, QPushButton, QLineEdit, QTextEdit, QComboBox, QListWidget {{
            font-size: 16px;
        }}
        QGroupBox, QLabel, QCheckBox, QRadioButton {{
            color: {EEGLAB_TEXT};
        }}
        QLabel {{
            background: transparent;
        }}
        QLabel:disabled, QCheckBox:disabled, QRadioButton:disabled {{
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QLineEdit {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            margin-left: 1px;
            padding: 2px 3px;
            color: {EEGLAB_TEXT};
        }}
        QLineEdit:disabled {{
            background: {EEGLAB_CONTROL_DISABLED_BACKGROUND};
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QTextEdit {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            color: {EEGLAB_TEXT};
        }}
        QComboBox {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            padding-left: {EEGLAB_COMBOBOX_PADDING_LEFT}px;
            color: {EEGLAB_TEXT};
        }}
        QComboBox:disabled {{
            background: {EEGLAB_CONTROL_DISABLED_BACKGROUND};
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QListWidget {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            color: {EEGLAB_TEXT};
        }}
        QListWidget:disabled {{
            background: {EEGLAB_CONTROL_DISABLED_BACKGROUND};
            color: {EEGLAB_DISABLED_TEXT};
        }}
        QPushButton {{
            background: {EEGLAB_BUTTON_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
            padding: 0;
            color: {EEGLAB_TEXT};
        }}
        QPushButton:disabled {{
            color: #b0b0b0;
        }}
        {eeglab_button_state_style()}
        QCheckBox, QRadioButton {{
            spacing: 4px;
        }}
        QCheckBox::indicator, QRadioButton::indicator {{
            width: 13px;
            height: 13px;
        }}
        QCheckBox::indicator:unchecked {{
            background: {EEGLAB_CONTROL_BACKGROUND};
            border: 1px solid {EEGLAB_CONTROL_BORDER};
        }}
        """
    # The row layout sizes controls in the stylesheet; supergui gives every control its rectangle.
    row_layout_sizes = """
        QComboBox {
            min-height: 20px;
            max-height: 20px;
        }
        QListWidget {
            min-height: 74px;
            max-height: 74px;
        }
        QPushButton {
            min-height: 20px;
            max-height: 20px;
            padding: 0 10px;
        }
        QPushButton#double_dip_help {
            min-width: 150px;
            max-width: 150px;
        }
        QPushButton#events_button {
            min-width: 130px;
            max-width: 130px;
        }
        QPushButton#scroll {
            min-width: 159px;
            max-width: 159px;
        }
        QPushButton#refbr, QPushButton#exclude_button, QPushButton#refloc_button {
            min-width: 33px;
            max-width: 33px;
            padding: 0;
        }
        QPushButton#interp_nondatchan,
        QPushButton#interp_removedchans,
        QPushButton#interp_datchan,
        QPushButton#interp_selectchan,
        QPushButton#interp_uselist {
            min-width: 434px;
            max-width: 434px;
            padding: 0;
        }
        QDialog#pop_interp QPushButton {
            padding: 0;
        }
        QDialog#pop_interp QLineEdit,
        QDialog#pop_interp QComboBox {
            min-width: 198px;
            max-width: 198px;
        }
        QDialog#pop_reref QLineEdit {
            min-width: 163px;
            max-width: 163px;
        }
        """
    if spec.layout == "supergui":
        family = EEGLAB_FONT_FAMILY.get(sys.platform)
        row_layout_sizes = f'QDialog, QDialog QWidget {{ font-family: "{family}"; }}' if family else ""
    set_window_stylesheet(
        dialog, base_stylesheet + row_layout_sizes + eeglab_floating_dialog_stylesheet() + (spec.extra_stylesheet or "")
    )


def _row_weights(row_geometry: Any) -> list[float]:
    if isinstance(row_geometry, (list, tuple)):
        return [max(0.01, float(value)) for value in row_geometry]
    return [1.0] * max(1, int(row_geometry))


def _scroll_area(spec: DialogSpec, content_widget: Any) -> Any:
    """Return the scroll area that shows the rows of a dialog."""
    qt_core, qt_widgets = _require_qt()
    scroll_area = qt_widgets.QScrollArea()
    scroll_area.setObjectName("content_scroll")
    scroll_area.setWidgetResizable(True)
    scroll_area.setFrameShape(qt_widgets.QFrame.NoFrame)
    if not spec.horizontal_scroll:
        scroll_area.setHorizontalScrollBarPolicy(qt_core.Qt.ScrollBarAlwaysOff)
    scroll_area.setWidget(content_widget)
    # setWidget makes both fill their own grey background: let the dialog's blue show
    scroll_area.viewport().setAutoFillBackground(False)
    content_widget.setAutoFillBackground(False)
    return scroll_area


def _rows_share_height(spec: DialogSpec) -> bool:
    """Whether the rows share the height a specification presets beyond what they need.

    EEGLAB's supergui gives every row the same share of the figure height when no geomvert is given.
    A scroll area or a text area keeps the spare height for itself.
    """
    return (
        spec.geomvert is None
        and spec.size is not None
        and spec.size[1] is not None
        and not spec.scrollable
        and not any(control.style.lower() == "textarea" for control in spec.controls)
    )


def _row_stretch(spec: DialogSpec, row_index: int) -> int:
    if spec.geomvert is None:
        return 100 if _rows_share_height(spec) else 0
    value = spec.geomvert[min(row_index, len(spec.geomvert) - 1)]
    return max(1, round(float(value) * 100))


def _row_height(qt_widgets: Any, dialog: Any, spec: DialogSpec) -> int:
    """Height of a content row including spacing.

    As in EEGLAB's supergui, the platform sets the row height, and a row is never shorter than one line of
    controls: the tallest of an edit box and a popup menu in the dialog's font, plus the gap between rows.
    """
    probes = [qt_widgets.QLineEdit(dialog), qt_widgets.QComboBox(dialog)]
    for probe in probes:
        probe.ensurePolished()
    # Layouts give a widget at least its minimum size hint, which a font whose leading exceeds two
    # pixels makes taller than the size hint for an edit box. Qt's fallback box font does that when
    # the offscreen platform finds no fonts, as on Windows without QT_QPA_FONTDIR. Segoe UI has no leading.
    line = max(probe.sizeHint().expandedTo(probe.minimumSizeHint()).height() for probe in probes)
    for probe in probes:
        probe.setParent(None)
        probe.deleteLater()
    platform_minimum = EEGLAB_ROW_HEIGHT.get(sys.platform, EEGLAB_ROW_HEIGHT["linux"])
    return max(platform_minimum, round(EEGLAB_ROW_SCALE * (line + spec.row_spacing)))


def _content_row_height(spec: DialogSpec, row_index: int, row_height: int) -> int:
    """Height of one content row, excluding the space between rows.

    Each row, blank rows included, takes its geomvert share (1 by default) of the row height, gap included.
    A row with a taller control, such as a list box, keeps the height of that control.
    """
    share = 1.0 if spec.geomvert is None else float(spec.geomvert[min(row_index, len(spec.geomvert) - 1)])
    return max(1, round(share * row_height) - spec.row_spacing)


def _add_buttons(
    QtWidgets: Any,
    layout: Any,
    spec: DialogSpec,
    dialog: Any,
    widgets: dict[str, Any],
) -> None:
    button_container = QtWidgets.QWidget()
    button_container.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
    button_layout = QtWidgets.QHBoxLayout(button_container)
    button_layout.setContentsMargins(0, 18, 0, 0)
    button_layout.setSpacing(16)
    help_button, cancel_button, ok_button = _dialog_buttons(QtWidgets, spec, dialog, widgets)
    if help_button is not None:
        _apply_button_size(help_button, spec.button_size)
        button_layout.addWidget(help_button)
    button_layout.addStretch(1)
    _apply_button_size(cancel_button, spec.button_size)
    _apply_button_size(ok_button, spec.button_size)
    if spec.cancel_first:
        button_layout.insertWidget(0, cancel_button)
        button_layout.addWidget(ok_button)
    else:
        button_layout.addWidget(cancel_button)
        button_layout.addWidget(ok_button)
    layout.addWidget(button_container)


def _dialog_buttons(
    QtWidgets: Any, spec: DialogSpec, dialog: Any, widgets: dict[str, Any]
) -> tuple[Any | None, Any, Any]:
    """Create and connect the Help (when the dialog has help), Cancel and Ok buttons."""
    help_button = None
    if spec.help_text and spec.show_help_button:
        help_button = QtWidgets.QPushButton(spec.help_label, dialog)
        help_button.setObjectName("help")
        help_button.setAutoDefault(False)
        help_button.setDefault(False)
        help_button.clicked.connect(lambda: _show_help(QtWidgets, dialog, spec))
    cancel_button = QtWidgets.QPushButton(spec.cancel_label, dialog)
    ok_button = QtWidgets.QPushButton(spec.ok_label, dialog)
    cancel_button.setObjectName("cancel")
    ok_button.setObjectName("ok")
    cancel_button.setAutoDefault(False)
    cancel_button.setDefault(False)
    ok_button.setAutoDefault(True)
    ok_button.setDefault(True)
    cancel_button.clicked.connect(dialog.reject)
    ok_button.clicked.connect(lambda: _accept_if_valid(dialog, spec, widgets))
    return help_button, cancel_button, ok_button


# MATLAB reports the text of a 12 point control as 20 points high (Extent), whatever the style.
_EXTENT_LINE_HEIGHT = 20 / 12
# Width of MATLAB's Extent for a text of a given advance, fitted on the controls of the ten dialogs of
# tools/gui_geometry (MATLAB R2025b on Linux): 25/24 of the advance plus 4 points.
_EXTENT_WIDTH_SCALE = 25 / 24
_EXTENT_WIDTH_PADDING = 4 / 12


def _supergui_style(widget: Any) -> str:
    """MATLAB uicontrol style of a widget, as supergui.m tests it."""
    if _qt_isinstance(widget, "QLabel"):
        return "text"
    if _qt_isinstance(widget, "QLineEdit"):
        return "edit"
    if _qt_isinstance(widget, "QTextEdit"):
        return "textarea"
    if _qt_isinstance(widget, "QPushButton"):
        return "pushbutton"
    if _qt_isinstance(widget, "QComboBox"):
        return "popupmenu"
    if _qt_isinstance(widget, "QListWidget"):
        return "listbox"
    return "checkbox"


def _font_pixel_size(font: Any) -> float:
    # the size the stylesheet asks for: the size Qt resolves is 0 on a machine without fonts
    return font.pixelSize() if font.pixelSize() > 0 else QtGui.QFontInfo(font).pixelSize()


def _label_lines_height(size: float, lines: int) -> float:
    """Height in pixels that ``lines`` more lines add to a label, for a font of ``size`` pixels.

    At 12 pt Helvetica, MATLAB's extra label lines measure 14, 29 and 43 pt on Linux. The same step on
    every system keeps the height of a dialog from following the font of the system.
    """
    points_per_pixel = 72 / 96
    return round(lines * size * points_per_pixel * 1.2) / points_per_pixel


def _text_extent(widget: Any) -> tuple[float, float]:
    """Width and height in pixels of the text of a control, as MATLAB's ``Extent`` property gives them."""
    if _qt_isinstance(widget, "QComboBox"):
        # MATLAB takes the extent of the first item in popup menus and list boxes.
        lines = [widget.itemText(0)]
    elif _qt_isinstance(widget, "QListWidget"):
        lines = [widget.item(0).text() if widget.count() else ""]
    elif _qt_isinstance(widget, "QTextEdit"):
        lines = widget.toPlainText().split("\n")
    else:
        lines = widget.text().split("\n")
    if _qt_isinstance(widget, "QLabel"):
        # MATLAB's Extent leaves out the last space of a text: measured on the labels of pop_chanevent.m and
        # pop_importerplab.m that end with a space (R2025b on Linux).
        lines = [line[:-1] if line.endswith(" ") else line for line in lines]
    font = widget.font()
    size = _font_pixel_size(font)
    metrics = QtGui.QFontMetricsF(font)
    advance = max(metrics.horizontalAdvance(line) for line in lines)
    extra_lines = len(lines) - 1
    extra_height = extra_lines * metrics.lineSpacing()
    if extra_lines and _qt_isinstance(widget, "QLabel"):
        extra_height = _label_lines_height(size, extra_lines)
    return (
        advance * _EXTENT_WIDTH_SCALE + size * _EXTENT_WIDTH_PADDING,
        size * _EXTENT_LINE_HEIGHT + extra_height,
    )


if QtWidgets is not None:

    class _TextLabel(QtWidgets.QLabel):
        """Text control. With ``matlab_line_step`` its lines are as far apart as ``_text_extent`` counts them.

        Qt spaces the lines of a label by the font of the system: with a font of tall lines (Segoe UI on
        Windows) a label of four lines or more would end below the box the layout gives it.
        """

        matlab_line_step = False

        def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
            lines = self.text().split("\n")
            if not self.matlab_line_step or len(lines) == 1:
                super().paintEvent(event)
                return
            size = _font_pixel_size(self.font())
            box = QtCore.QRectF(self.contentsRect())
            painter = QtGui.QPainter(self)
            for index, line in enumerate(lines):
                painter.drawText(box.translated(0, _label_lines_height(size, index)), self.alignment(), line)
            painter.end()

    class _LinkedRows(QtWidgets.QWidget):
        def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt API name
            painter = QtGui.QPainter(self)
            painter.setPen(QtGui.QPen(self.palette().mid().color(), 2))
            x, y = self.width() // 2, self.height() - 1
            painter.drawLine(0, 1, x, 1)
            painter.drawLine(0, y, x, y)
            painter.drawLine(x, 1, x, y)
            painter.drawLine(x, y // 2, self.width(), y // 2)
            painter.end()

    class _FigureLayout(QtWidgets.QLayout):
        """Keep every control at its share of the window, as MATLAB's normalized units do."""

        def __init__(self, parent: Any) -> None:
            super().__init__(parent)
            self.setContentsMargins(0, 0, 0, 0)
            self._items: list[Any] = []
            self._size = (1.0, 1.0)
            self._rects: list[tuple[float, float, float, float]] = []

        def set_figure(self, figure: Any) -> None:
            """Take the figure size and the rectangle of each widget added, in the order they were added."""
            self._size = (figure.width, figure.height)
            self._rects = [rect for rect in figure.rects if rect is not None]

        def addItem(self, item: Any) -> None:  # noqa: N802 - Qt API name
            self._items.append(item)

        def count(self) -> int:
            return len(self._items)

        def itemAt(self, index: int) -> Any:  # noqa: N802 - Qt API name
            return self._items[index] if 0 <= index < len(self._items) else None

        def takeAt(self, index: int) -> Any:  # noqa: N802 - Qt API name
            return self._items.pop(index) if 0 <= index < len(self._items) else None

        def sizeHint(self) -> Any:  # noqa: N802 - Qt API name
            return QtCore.QSize(round(self._size[0]), round(self._size[1]))

        def minimumSize(self) -> Any:  # noqa: N802 - Qt API name
            return QtCore.QSize(0, 0)

        def setGeometry(self, rect: Any) -> None:  # noqa: N802 - Qt API name
            super().setGeometry(rect)
            scale_x = rect.width() / self._size[0]
            scale_y = rect.height() / self._size[1]
            for item, (x, y, width, height) in zip(self._items, self._rects, strict=True):
                left, top = round(x * scale_x), round(y * scale_y)
                item.widget().setGeometry(
                    rect.x() + left,
                    rect.y() + top,
                    round((x + width) * scale_x) - left,
                    round((y + height) * scale_y) - top,
                )


def _apply_button_size(button: Any, requested: tuple[int, int] | None) -> None:
    if requested is None:
        button.setFixedWidth(80)
        return
    button.ensurePolished()
    hint = button.sizeHint()
    button.setFixedSize(max(requested[0], hint.width()), max(requested[1], hint.height()))


def _apply_spec_size(dialog: Any, spec: DialogSpec, available_height: int | None = None) -> bool:
    """Size the window from its rows; False when they need a scroll area to fit ``available_height``.

    The rows set the height. A height preset by the specification, scaled as the rows are, is only a
    floor, so that no window opens shorter than it did; no window opens taller than the screen shows.
    """
    width = spec.size[0] if spec.size else dialog.width()
    if spec.fit_weighted_labels:
        width = max(width, _width_fitting_weighted_labels(dialog, spec))
    natural_height = dialog.layout().sizeHint().height()
    if spec.scrollable:
        scroll = dialog.findChild(QtWidgets.QScrollArea, "content_scroll")
        natural_height += scroll.widget().sizeHint().height() - scroll.sizeHint().height()
    editors = dialog.findChildren(QtWidgets.QTextEdit)
    if editors:
        dialog.layout().setGeometry(QtCore.QRect(0, 0, width, natural_height))
    for editor in editors:
        editor.parentWidget().layout().activate()
        document = editor.document().clone()
        frame = 2 * editor.frameWidth()
        document.setTextWidth(editor.width() - frame)
        natural_height += max(0, math.ceil(document.size().height()) + frame - editor.sizeHint().height())
    if available_height is None:
        title_height = dialog.style().pixelMetric(QtWidgets.QStyle.PixelMetric.PM_TitleBarHeight)
        available_height = dialog.screen().availableGeometry().height() - title_height
    if natural_height > available_height and not (spec.scrollable or editors):
        return False
    if not editors and spec.size is not None and spec.size[1] is not None:
        natural_height = max(natural_height, round(EEGLAB_ROW_SCALE * spec.size[1]))
    dialog.resize(width, min(natural_height, available_height))
    return True


def _width_fitting_weighted_labels(dialog: Any, spec: DialogSpec) -> int:
    """Return the window width at which no label of a weighted row is cut.

    Weighted columns ignore the size of their content, so a font wider than
    the one the dialog was sized for would cut its labels.
    """
    left, _top, right, _bottom = spec.content_margins
    needed = 0
    layout = dialog.layout()
    for index in range(layout.count()):
        container = layout.itemAt(index).widget()
        row = container.layout() if container is not None else None
        if row is None:
            continue
        total = sum(row.stretch(column) for column in range(row.count()))
        gaps = (row.spacing() + 1) * (row.count() - 1)  # one pixel per column for the rounding of the shares
        for column in range(row.count()):
            widget = row.itemAt(column).widget()
            if row.stretch(column) and _qt_isinstance(widget, "QLabel", "QCheckBox"):
                needed = max(needed, math.ceil(widget.sizeHint().width() * total / row.stretch(column)) + gaps)
    return needed + left + right


def _apply_font_hints(widget: Any, control: ControlSpec) -> None:
    if control.font_weight is None:
        return
    font = widget.font()
    font.setBold(control.font_weight.lower() == "bold")
    widget.setFont(font)


def _apply_widget_size_policy(QtWidgets: Any, widget: Any, style: str) -> None:
    policy = QtWidgets.QSizePolicy
    if style in {"edit", "popupmenu", "listbox"}:
        widget.setSizePolicy(policy.Expanding, policy.Fixed)
        return
    if style == "pushbutton":
        widget.setSizePolicy(policy.Fixed, policy.Fixed)
        return
    if style == "textarea":
        widget.setSizePolicy(policy.Expanding, policy.Expanding)
        return
    if style in {"text", "checkbox", "radio", "radiobutton"}:
        widget.setMinimumWidth(0)
        widget.setSizePolicy(policy.Expanding, policy.Fixed)


def _accept_if_valid(dialog: Any, spec: DialogSpec, widgets: dict[str, Any]) -> None:
    _commit_index_navigation(widgets)
    message = _validation_message(spec, widgets)
    if message:
        warndlg2(message, "Warning", parent=dialog)
        return
    if spec.validate is not None:
        _qt_core, _qt_widgets = _require_qt()
        values = {tag: _read_widget(widget) for tag, widget in widgets.items()}
        try:
            accepted = spec.validate(values)
        except ValueError as exc:
            text = str(exc)
            title = f"{spec.function_name or 'dialog'} warning"
            _qt_core.QTimer.singleShot(0, lambda: warndlg2(text, title, parent=dialog))
            return
        if accepted is False:
            return
    dialog.accept()


def _validation_message(spec: DialogSpec, widgets: dict[str, Any]) -> str | None:
    if spec.function_name == "pop_reref":
        return _validate_pop_reref_dialog(spec, widgets)
    if spec.function_name == "pop_interp":
        return _validate_pop_interp_dialog(spec, widgets)
    if spec.function_name == "pop_resample":
        text = _widget_text(widgets.get("freq")).strip()
        if not text:
            return "New sampling rate is required"
        try:
            value = float(text)
        except ValueError:
            return "New sampling rate must be numeric"
        if value <= 0:
            return "New sampling rate must be positive"
    if spec.function_name == "pop_epoch":
        limits_text = _widget_text(widgets.get("limits")).strip()
        if not limits_text:
            return "Epoch limits are required"
        try:
            limits = _parse_numeric_text(limits_text)
        except ValueError:
            return "Epoch limits must be numeric"
        if len(limits) != 2:
            return "Epoch limits must contain 2 values"
        if limits[0] >= limits[1]:
            return "Epoch start must be lower than epoch end"
        valuelim_text = _widget_text(widgets.get("valuelim")).strip()
        if valuelim_text:
            try:
                valuelim = _parse_numeric_text(valuelim_text)
            except ValueError:
                return "Out-of-bounds EEG limits must be numeric"
            if len(valuelim) not in {1, 2}:
                return "Out-of-bounds EEG limits must contain 1 or 2 values"
    if spec.function_name == "pop_runica" and "dataset" in widgets:
        if not _read_widget(widgets["dataset"]):
            return "Select at least one dataset"
    if spec.function_name == "pop_headplot":
        if _widget_checked(widgets.get("loadcb")):
            if not _widget_text(widgets.get("load")).strip():
                return "Select a spline file to load"
        else:
            if not _widget_text(widgets.get("setup_file")).strip():
                return "Enter an output spline file name"
            transform_text = _widget_text(widgets.get("transform")).strip()
            if not transform_text:
                return "Enter a Talairach transformation matrix"
            try:
                transform = _parse_numeric_text(transform_text)
            except ValueError:
                return "Talairach transformation matrix must contain numeric values"
            if len(transform) not in {6, 9}:
                return "Talairach transformation matrix must contain 6 or 9 values"
    return None


def _validate_pop_reref_dialog(spec: DialogSpec, widgets: dict[str, Any]) -> str | None:
    if _widget_checked(widgets.get("huberef")):
        huber_text = _widget_text(widgets.get("huberval")).strip()
        if huber_text:
            try:
                float(huber_text)
            except ValueError:
                return "pop_reref: Huber threshold must be numeric. Enter a positive number."

    if _widget_checked(widgets.get("rerefstr")) and not _widget_text(widgets.get("reref")).strip():
        return "pop_reref: no reference channel was entered. Enter a channel label or a 1-based channel number."
    for tag, picker in (("reref", "refbr"), ("exclude", "refbr"), ("refloc", "refloc_button")):
        if tag == "reref" and not _widget_checked(widgets.get("rerefstr")):
            continue
        labels = _callback_channels(spec, picker)
        for value in _parse_channel_text(_widget_text(widgets.get(tag))):
            if _is_int_text(value):
                if not 1 <= int(value) <= len(labels):
                    return f"pop_reref: {tag} channel index {value} is outside 1..{len(labels)}. Enter a channel number in that range."
            elif value.lower() not in [label.lower() for label in labels]:
                return f"pop_reref: {tag} channel '{value}' was not found. Enter a listed channel label or a number in 1..{len(labels)}."
    return None


def _validate_pop_interp_dialog(spec: DialogSpec, widgets: dict[str, Any]) -> str | None:
    if "chanlist" in widgets:
        selection = _read_widget(widgets["chanlist"])
        if not isinstance(selection, dict) or not selection.get("chans"):
            return "Select one or more channels to interpolate"
    for control in spec.controls:
        if control.callback is None or control.callback.name != "validate_numeric_range":
            continue
        widget = widgets.get(control.tag or "")
        text = _widget_text(widget).strip()
        if not text:
            continue
        params = control.callback.params
        try:
            values = _parse_numeric_text(text)
        except ValueError:
            return "Time/point range must contain numeric values"
        if len(values) != int(params.get("columns", 2)):
            return "Time/point range must contain 2 columns exactly"
        if min(values) < float(params["lower"]):
            return "Time/point range exceed lower data limits"
        if math.floor(max(values)) > float(params["upper"]):
            return "Time/point range exceed upper data limits"
    return None


def _callback_channels(spec: DialogSpec, tag: str) -> tuple[str, ...]:
    for control in spec.controls:
        if control.tag == tag and control.callback is not None:
            return tuple(str(value) for value in control.callback.params.get("channels", ()))
    return ()


def _parse_channel_text(text: str) -> list[str]:
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    if text.startswith("{") and text.endswith("}"):
        text = text[1:-1]
    tokens = re.findall(r"'([^']*)'|\"([^\"]*)\"|([^,\s]+)", text)
    return [next(part for part in token if part) for token in tokens]


def _parse_numeric_text(text: str) -> list[float]:
    cleaned = text.strip().strip("[]")
    if not cleaned:
        return []
    return [float(value) for value in re.split(r"[\s,]+", cleaned) if value]


def _widget_number(widget: Any) -> float | None:
    try:
        return numeric_or_none(_widget_text(widget))
    except ValueError:
        return None


def _widget_vector(widget: Any) -> list[float] | None:
    try:
        return vector_or_none(_widget_text(widget))
    except ValueError:
        return None


def _combo_choice(widget: Any, values: tuple[str, ...], default: str) -> str:
    if _is_combo(widget):
        index = int(widget.currentIndex())
        if 0 <= index < len(values):
            return values[index]
    return default


def _is_int_text(value: str) -> bool:
    return bool(re.fullmatch(r"[+-]?\d+", value.strip()))


def _widget_checked(widget: Any) -> bool:
    return bool(_is_button(widget) and widget.isChecked())


def _widget_text(widget: Any) -> str:
    if not _reads_text(widget):
        return ""
    return str(widget.text())


def _plot_tf_cycle_calc(button: Any, widgets: dict[str, Any]) -> None:
    width_index = 0
    width_widget = widgets.get("widthpop")
    if width_widget is not None and _is_combo(width_widget):
        width_index = int(width_widget.currentIndex())
    try:
        tf_cycle_calc(
            freqs=_widget_text(widgets.get("freqedit")),
            width=_widget_text(widgets.get("widthedit")),
            width_unit=WIDTH_UNITS[width_index],
            log_spaced=_widget_checked(widgets.get("spacingcheck")),
            plot=True,
        )
    except (IndexError, ValueError) as exc:
        warndlg2(str(exc), "Warning", parent=button)


def _estimate_fir_kaiser_beta(button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
    _qt_core, qt_widgets = _require_qt()
    target = widgets.get(params.get("target", ""))
    if target is None or not _is_text_widget(target):
        return
    dev_widget = widgets.get(params.get("dev", ""))
    default_dev = _widget_number(dev_widget)
    dev, accepted = qt_widgets.QInputDialog.getDouble(
        button,
        "Estimate Kaiser window beta",
        "Max passband deviation/ripple:",
        0.001 if default_dev is None else default_dev,
        1e-12,
        1.0,
        6,
    )
    if not accepted:
        return
    try:
        beta = kaiserbeta(dev)
    except ValueError as exc:
        warndlg2(str(exc), "Warning", parent=button)
        return
    target.setText(f"{beta:g}")
    if dev_widget is not None and _is_text_widget(dev_widget):
        dev_widget.setText(f"{dev:g}")


def _estimate_firws_order(button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
    target = widgets.get(params.get("target", ""))
    if target is None or not _is_text_widget(target):
        return
    srate = _widget_number(widgets.get(params.get("srate", "")))
    if srate is None:
        srate = float(params.get("srate_value", 2))
    wtype = _combo_choice(widgets.get(params.get("wtype", "")), WINDOW_TYPES, "hamming")
    dev_widget = widgets.get(params.get("dev", ""))
    dev = _widget_number(dev_widget)
    df_widget = widgets.get(params.get("df", ""))
    df = _widget_number(df_widget)
    try:
        order, out_dev = pop_firwsord(wtype, srate, df, dev, return_dev=True)
    except (TypeError, ValueError) as exc:
        warndlg2(str(exc), "Warning", parent=button)
        return
    if order is None:
        return
    target.setText(str(int(order)))
    if dev_widget is not None and _is_text_widget(dev_widget) and out_dev is not None:
        dev_widget.setText(f"{float(out_dev):g}")


def _estimate_firpm_order(button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
    fcutoff = _widget_vector(widgets.get(params.get("fcutoff", "")))
    ftrans = _widget_number(widgets.get(params.get("ftrans", "")))
    if not fcutoff or ftrans is None:
        warndlg2(
            "pop_firpm: cutoff frequencies and transition width are missing. "
            "Enter both in Hz, then click Estimate again.",
            "pop_firpm",
            parent=button,
        )
        return
    srate = _widget_number(widgets.get(params.get("srate", "")))
    if srate is None:
        srate = float(params.get("srate_value", 2))
    ftype = _combo_choice(widgets.get(params.get("ftype", "")), FILTER_TYPES, "bandpass")
    try:
        edges, amplitudes = _firpm_order_shape(fcutoff, ftrans, ftype, srate)
        nyquist = float(srate) / 2.0
        if edges and edges[0] == 0.0 and abs(edges[-1] - nyquist) <= 1e-9 * max(1.0, nyquist):
            edges = edges[1:-1]
        order, wtpass, wtstop = pop_firpmord(edges, amplitudes, fs=srate, gui=True)
    except ValueError as exc:
        warndlg2(
            f"pop_firpmord: {exc} Enter numeric passband ripple and "
            "stopband attenuation in dB, and check the cutoff and transition values in Hz.",
            "pop_firpmord",
            parent=button,
        )
        return
    if order is None:
        return
    order = int(math.ceil(float(order) / 2.0) * 2)
    for tag, value in (
        (params.get("forder"), order),
        (params.get("wtpass"), wtpass),
        (params.get("wtstop"), wtstop),
    ):
        widget = widgets.get(tag or "")
        if widget is not None and _is_text_widget(widget):
            widget.setText(f"{float(value):g}")


def _plot_fir_response(button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
    design = str(params.get("design", "firws"))
    srate = _widget_number(widgets.get(params.get("srate", "")))
    if srate is None:
        srate = float(params.get("srate_value", 2))
    try:
        if design == "firpm":
            b = design_firpm(
                srate,
                fcutoff=_widget_vector(widgets.get("fcutoff")),
                ftrans=_widget_number(widgets.get("ftrans")),
                ftype=_combo_choice(widgets.get("ftype"), FILTER_TYPES, "bandpass"),
                forder=int(_widget_number(widgets.get("forder")) or 0),
                wtpass=_widget_number(widgets.get("wtpass")),
                wtstop=_widget_number(widgets.get("wtstop")),
            )
        elif design == "firma":
            b = design_firma(forder=int(_widget_number(widgets.get("forder")) or 0))
        else:
            b = design_firws(
                srate,
                fcutoff=_widget_vector(widgets.get("fcutoff")),
                forder=int(_widget_number(widgets.get("forder")) or 0),
                ftype=_combo_choice(widgets.get("ftype"), FILTER_TYPES, "bandpass"),
                wtype=_combo_choice(widgets.get("wtype"), WINDOW_TYPES, "hamming"),
                warg=_widget_number(widgets.get("warg")),
            )
        plotfresp(b, 1, fs=srate, dir="onepass-zerophase")
    except ValueError as exc:
        warndlg2(str(exc), "Warning", parent=button)


def _sync_numeric(source: Any, target: Any, multiplier: float) -> None:
    text = source.text().strip()
    if not text:
        target.setText("")
        return
    try:
        value = float(text) * multiplier
    except ValueError:
        return
    target.setText(f"{value:g}")


def _select_event_types(button: Any, target: Any, params: Mapping[str, Any], widgets: Mapping[str, Any]) -> None:
    """Pick event types: one at a time (appended), or several in a ``pop_chansel`` list."""
    event_types = [str(value) for value in params.get("event_types", ())]
    if params.get("selectionmode") == "multiple":
        if not event_types:
            errordlg2(str(params.get("no_types_message", "No event types")), "Error", parent=button)
        else:
            # As in EEGLAB, the list opens without a preselection and replaces the typed types.
            _chanlist, selected, _labels = pop_chansel(event_types, parent=button)
            if selected:
                target.setText(selected)
        _remind_if_empty(button, widgets, params)
        return
    if not event_types:
        return
    _qt_core, qt_widgets = _require_qt()
    current = target.text().strip()
    value, accepted = qt_widgets.QInputDialog.getItem(
        button,
        "Select event type",
        "Event type",
        event_types,
        0,
        editable=False,
    )
    if accepted and value:
        target.setText((current + " " + value).strip())


def _select_event_field(button: Any, target: Any, params: Mapping[str, Any], widgets: Mapping[str, Any]) -> None:
    """EEGLAB's event-field list (``listdlg2``, single selection)."""
    fields = [str(value) for value in params.get("fields", ())]
    if not fields:
        errordlg2("No events", "Error", parent=button)
    else:
        positions, accepted, _text = listdlg2(
            promptstring="Select fields", liststring=fields, selectionmode="single", parent=button
        )
        if accepted and positions:
            target.setText(fields[positions[0] - 1])
    _remind_if_empty(button, widgets, params)


def _remind_if_empty(button: Any, widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    other = widgets.get(params.get("reminder_source", ""))
    if other is not None and params.get("reminder") and not other.text().strip():
        warndlg2(str(params["reminder"]), "Warning", parent=button)


def _mirror_text(source: Any, target: Any) -> None:
    """Copy ``source`` into ``target`` when both are filled (EEGLAB's phase and coherence frequencies)."""
    if source.text().strip() and target.text().strip():
        target.setText(source.text())


def _navigate_event(widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    _navigate_indexed_form(widgets, params, index_tag="eventnum_tag")


def _navigate_channel(widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    _navigate_indexed_form(widgets, params, index_tag="channel_tag")


_DISPLAYED_INDEX_ATTR = "_eegprep_displayed_index"
_EVENT_STATE_ATTR = "_eegprep_event_state"


def _event_edit_state(widgets: Mapping[str, Any], params: Mapping[str, Any]) -> dict[str, Any]:
    index_widget = widgets.get(params.get("eventnum_tag", "eventnum"))
    state = getattr(index_widget, _EVENT_STATE_ATTR, None) if index_widget is not None else None
    if isinstance(state, dict):
        return state
    state = {
        "field_displays": [dict(row) for row in params.get("field_displays", [])],
        "structure_ops": [],
    }
    if index_widget is not None:
        setattr(index_widget, _EVENT_STATE_ATTR, state)
    return state


def _commit_index_navigation(widgets: Mapping[str, Any]) -> None:
    for widget in widgets.values():
        stored = getattr(widget, "_eegprep_index_nav", None)
        if stored is None:
            continue
        params, index_tag = stored
        _navigate_indexed_form(widgets, params, index_tag=index_tag)


def _navigate_indexed_form(widgets: Mapping[str, Any], params: Mapping[str, Any], *, index_tag: str) -> None:
    index_widget = widgets.get(params[index_tag])
    displays = (
        _event_edit_state(widgets, params)["field_displays"] if "eventnum_tag" in params else params["field_displays"]
    )
    if index_widget is None or not displays:
        return
    max_index = max(1, len(displays))
    displayed = int(getattr(index_widget, _DISPLAYED_INDEX_ATTR, 1))
    try:
        current = int(float(_widget_text(index_widget) or "1"))
    except (TypeError, ValueError):
        index_widget.setText(str(displayed))
        return
    delta = int(params["delta"])
    # pop_editeventvals.m:153-160, pop_editeventvals.m:571
    target = current if delta == 0 else current + delta
    target = max(1, min(max_index, target))
    if target == displayed:
        if _widget_text(index_widget) != str(target):
            index_widget.setText(str(target))
        return
    _store_displayed_fields(widgets, displays[displayed - 1])
    setattr(index_widget, _DISPLAYED_INDEX_ATTR, target)
    index_widget.setText(str(target))
    display = displays[target - 1]
    for tag, value in display.items():
        field = widgets.get(tag)
        if field is None:
            continue
        _set_widget_display_value(field, value)


def _store_displayed_fields(widgets: Mapping[str, Any], display: Mapping[str, Any]) -> None:
    if not isinstance(display, dict):
        return
    for tag, previous in list(display.items()):
        widget = widgets.get(tag)
        # a display field (a label) holds no edit: reading it back would replace the stored value of the row
        if widget is None or _qt_isinstance(widget, "QLabel"):
            continue
        value = _read_widget(widget)
        if _same_displayed_value(previous, value):
            continue
        display[tag] = value


def _same_displayed_value(previous: Any, value: Any) -> bool:
    if isinstance(previous, bool) or isinstance(value, bool):
        return isinstance(previous, bool) and isinstance(value, bool) and previous == value
    if isinstance(previous, (int, float)) and not isinstance(previous, bool):
        try:
            return float(value) == float(previous)
        except (TypeError, ValueError):
            return False
    return str(previous) == str(value)


def _set_widget_display_value(widget: Any, value: Any) -> None:
    if _qt_isinstance(widget, "QListWidget"):
        widget.setCurrentRow(int(value) - 1)
        return
    if _is_button(widget) and isinstance(value, (bool, np.bool_)):
        widget.setChecked(bool(value))
        return
    if _is_text_widget(widget):
        text = "" if value is None or (isinstance(value, str) and value == "") else str(value)
        widget.setText(text)


def _dipfit_coregister(button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
    """Open the co-registration editor and write the 9-parameter warp back."""
    from eegprep.plugins.dipfit._utils import packaged_dipfit_file

    chanfile = widgets[params["chanfile"]].text().strip()
    if not chanfile:
        warndlg2(
            "pop_dipfit_settings: the template channel file is empty. "
            "Choose a head model, or enter the landmark file before Co-register.",
            "pop_dipfit_settings",
            parent=button,
        )
        return
    current = widgets[params["target"]].text().strip()
    try:
        fitted = run_coregister_dialog(
            params.get("chanlocs"),
            packaged_dipfit_file(chanfile),
            chaninfo=params.get("chaninfo") or None,
            meshfile=packaged_dipfit_file(widgets[params["hdmfile"]].text().strip()),
            transform=current or None,
            helpmsg="on",
            parent=button,
        )
    except (OSError, ValueError, RuntimeError) as exc:
        warndlg2(str(exc), "pop_dipfit_settings", parent=button)
        return
    if not fitted:
        return
    widgets[params["target"]].setText(" ".join(format(float(value), ".4g") for value in fitted))
    no_coreg = widgets.get(params.get("no_coreg", ""))
    if no_coreg is not None and _is_button(no_coreg):
        no_coreg.setChecked(False)


def _dipfit_nonlinear_action(button: Any, widgets: dict[str, Any], params: Mapping[str, Any]) -> None:
    from eegprep.plugins.dipfit.pop_dipfit_nonlinear import apply_nonlinear_dialog_action

    try:
        apply_nonlinear_dialog_action(widgets, dict(params))
    except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
        warndlg2(str(exc), "pop_dipfit_nonlinear", parent=button)


def _select_channels(button: Any, target: Any, params: Mapping[str, Any]) -> None:
    channels = [str(value) for value in params.get("channels", ())]
    if channels:
        chanlist, value, _allchanstr = pop_chansel(
            channels,
            withindex="on",
            select=target.text().strip() if params.get("preselect", True) else None,
            selectionmode=str(params.get("selectionmode", "multiple")),
            parent=button,
        )
        if params.get("return_indices"):
            value = " ".join(str(index) for index in chanlist)
        accepted = bool(value)
    else:
        no_channels_message = str(params.get("no_channels_message", "")).strip()
        if no_channels_message:
            warndlg2(no_channels_message, "Warning", parent=button)
            return
        _qt_core, qt_widgets = _require_qt()
        value, accepted = qt_widgets.QInputDialog.getText(
            button,
            "Select channel",
            "Channel index or label",
        )
    if not accepted or not value:
        return
    target.setText(value.strip())


def _edit_event_structure(button: Any, widgets: dict[str, Any], params: dict[str, Any]) -> None:
    """Insert, append, or delete the event currently shown in pop_editeventvals."""
    state = _event_edit_state(widgets, params)
    displays = state["field_displays"]
    try:
        index = int(float(widgets["eventnum"].text().strip() or "1")) - 1
    except ValueError:
        index = 0
    index = max(0, min(index, max(0, len(displays) - 1)))
    action = str(params.get("action"))
    ops = state["structure_ops"]
    if action == "delete":
        if len(displays) <= 1:
            warndlg2(
                "pop_editeventvals: the last event cannot be deleted. "
                "Keep at least one event, or remove the dataset's events another way.",
                "pop_editeventvals",
                parent=button,
            )
            return
        displays.pop(index)
        ops.append(("delete", index + 1))
        widgets["eventnum"].setText(str(min(index + 1, len(displays))))
    elif action == "insert":
        displays.insert(index, {key: "" for key in displays[index]})
        ops.append(("insert", index + 1))
    else:
        displays.insert(index + 1, {key: "" for key in displays[index]})
        ops.append(("append", index + 1))
        widgets["eventnum"].setText(str(index + 2))
    shown = max(1, min(int(float(widgets["eventnum"].text() or "1")), len(displays)))
    widgets["eventnum"].setText(str(shown))
    setattr(widgets["eventnum"], _DISPLAYED_INDEX_ATTR, shown)
    for tag, value in displays[shown - 1].items():
        widget = widgets.get(tag)
        if widget is not None and _is_text_widget(widget):
            widget.setText("" if value is None else str(value))


def _editset_from_dataset(button: Any, target: Any, params: Mapping[str, Any]) -> None:
    """Write ``ALLEEG(n).field`` for a dataset chosen from the loaded list."""
    datasets = list(params.get("datasets") or [])
    field = str(params.get("field") or "")
    if not datasets:
        warndlg2(
            "pop_editset: no other dataset is loaded. Load a dataset first, or use Browse to pick a file.",
            "pop_editset",
            parent=button,
        )
        return
    _qt_core, qt_widgets = _require_qt()
    labels = [f"{index}: {dataset.get('setname') or 'dataset'}" for index, dataset in enumerate(datasets, start=1)]
    choice, accepted = qt_widgets.QInputDialog.getItem(button, "From other dataset", "Dataset", labels, 0, False)
    if not accepted or not choice:
        return
    index = labels.index(str(choice)) + 1
    target.setText(f"ALLEEG({index}).{field}")


def _select_file(button: Any, target: Any, params: Mapping[str, Any], widgets: Mapping[str, Any]) -> None:
    _qt_core, qt_widgets = _require_qt()

    caption = str(params.get("caption", "Select file"))
    file_filter = str(params.get("filter", "All files (*)"))
    filename = choose_path(qt_widgets, button, caption, name_filter=file_filter, mode=params.get("mode", "open"))
    if not filename:
        return
    if _is_text_widget(target):
        target.setText(filename)
        if params.get("submit"):
            button.setProperty(_VALUE_PROPERTY, True)
            button.window().accept()
        return
    if _is_combo(target):
        target.setEditable(True)
        target.setEditText(filename)
        target.setProperty(_VALUE_PROPERTY, filename)
    transform_target = widgets.get(params.get("transform_target", ""))
    if transform_target is not None and params.get("custom_transform") is not None:
        transform_target.setText(str(params["custom_transform"]))


def _open_eegplot(parent: Any, params: Mapping[str, Any]) -> None:
    eeg = params.get("eeg")
    if not isinstance(eeg, dict):
        return
    try:
        eegplot(
            eeg,
            srate=eeg.get("srate", 256),
            limits=[
                float(eeg.get("xmin", 0.0) or 0.0) * 1000.0,
                float(eeg.get("xmax", 0.0) or 0.0) * 1000.0,
            ],
            events=eeg.get("event", []),
            winlength=5,
            xgrid="off",
            eloc_file=eeg.get("chanlocs", []),
            title=f"Scroll channel activities -- eegplot() -- {eeg.get('setname', '')}".rstrip(),
        )
    except (RuntimeError, ValueError) as exc:
        warndlg2(str(exc), "Warning", parent=parent)


def _run_dialog_action(parent: Any, widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    def update(values: Mapping[str, Any], enabled: Mapping[str, bool] | None = None) -> None:
        for tag, state in (enabled or {}).items():
            widgets[tag].setEnabled(state)
        for tag, value in values.items():
            # A pushbutton holding a value (EEGLAB figure userdata) keeps its label.
            if _is_button(widgets[tag]) and widgets[tag].property(_VALUE_PROPERTY) is not None:
                widgets[tag].setProperty(_VALUE_PROPERTY, value)
                continue
            _set_widget_display_value(widgets[tag], value)
            if tag == params.get("index_tag"):
                setattr(widgets[tag], _DISPLAYED_INDEX_ATTR, int(value))

    try:
        params["action"]({tag: _read_widget(widget) for tag, widget in widgets.items()}, update)
    except ValueError as exc:
        warndlg2(str(exc), params["function"], parent=parent)


def _select_color(parent: Any, params: Mapping[str, Any]) -> None:
    _qt_core, qt_widgets = _require_qt()
    dialog = qt_widgets.QColorDialog(parent)
    color = dialog.currentColor()
    color.setRgbF(*params["eeg"].get("reject", {}).get(params["field"], params["default"]))
    dialog.setCurrentColor(color)
    if dialog.exec() != qt_widgets.QDialog.Accepted:
        return
    color = dialog.currentColor()
    params["eeg"].setdefault("reject", {})[params["field"]] = [color.redF(), color.greenF(), color.blueF()]
    parent.setStyleSheet(f"QPushButton {{ background-color: {color.name()}; }}" + eeglab_button_state_style())


def _open_rejection_browser(parent: Any, widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    eeg = params.get("eeg")
    if not isinstance(eeg, dict):
        return
    try:
        status_widget = widgets.get("rejstatus")
        status = int(_read_widget(status_widget) if status_widget is not None else 1)
        superpose = max(0, min(status - 1, 2))

        def accept(eeg_out: dict[str, Any], _command: str) -> None:
            eeg.clear()
            eeg.update(eeg_out)
            if _command and "commands" in params:
                params["commands"].append(_command)
            for tag in params.get("count_tags", ()):
                widget = widgets.get(tag)
                field = params.get("count_fields", {}).get(tag)
                if widget is not None and field is not None and _is_text_widget(widget):
                    widget.setText(str(int(np.asarray((eeg.get("reject") or {}).get(field, []), dtype=bool).sum())))

        pop_eegplot(
            eeg,
            icacomp=int(params.get("icacomp", 1)),
            superpose=superpose,
            reject=0,
            command_callback=accept,
        )
    except (RuntimeError, ValueError) as exc:
        warndlg2(str(exc), "Warning", parent=parent)


def _set_headplot_setup_mode(widgets: Mapping[str, Any], params: Mapping[str, Any], checked: bool) -> None:
    source = widgets.get(params["source"])
    if not checked:
        if source is not None and _is_qt_object(source):
            source.blockSignals(True)
            source.setChecked(True)
            source.blockSignals(False)
        return
    peer = widgets.get(params["peer"])
    if peer is not None:
        peer.blockSignals(True)
        peer.setChecked(False)
        peer.blockSignals(False)
    load_enabled = params["mode"] == "load"
    _set_enabled(
        [widgets[tag] for tag in params.get("load_targets", ()) if tag in widgets],
        load_enabled,
    )
    _set_enabled(
        [widgets[tag] for tag in params.get("setup_targets", ()) if tag in widgets],
        not load_enabled,
    )


def _set_headplot_mesh_choice(widgets: Mapping[str, Any], params: Mapping[str, Any], index: int) -> None:
    reference_target = widgets.get(params.get("reference_target", ""))
    if reference_target is not None and _is_combo(reference_target) and index < reference_target.count():
        reference_target.setCurrentIndex(index)
    target = widgets.get(params.get("transform_target", ""))
    transforms = tuple(str(value) for value in params.get("transform_choices", ()))
    if target is not None and 0 <= index < len(transforms) and transforms[index]:
        target.setText(transforms[index])


def _run_headplot_manual_coreg(parent: Any, widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    transform_target = widgets.get(params.get("transform_target", ""))
    if transform_target is None or not _is_text_widget(transform_target):
        return
    try:
        # Manual headplot co-registration is the only generic Qt dialog path
        # that needs matplotlib's 3-D stack, so keep it out of normal
        # inputgui imports and startup.
        from eegprep.functions.guifunc.coregister import run_coregister_dialog

        meshfile = _choice_or_text(
            widgets.get(params.get("mesh_source", "")),
            tuple(str(value) for value in params.get("mesh_choices", ())),
        )
        reference = _choice_or_text(
            widgets.get(params.get("reference_source", "")),
            tuple(str(value) for value in params.get("reference_choices", ())),
        )
        transform = run_coregister_dialog(
            params.get("chanlocs", ()),
            reference,
            chaninfo=dict(params.get("chaninfo") or {}),
            meshfile=meshfile,
            transform=_widget_text(transform_target),
            helpmsg="on",
            parent=parent,
            title=str(params.get("title", "Co-registration plot for headplot mesh")),
        )
    except (RuntimeError, OSError, ValueError) as exc:
        warndlg2(str(exc), "Warning", parent=parent)
        return
    if transform is not None:
        transform_target.setText(" ".join(f"{value:.6g}" for value in transform))


def _choice_or_text(widget: Any, choices: tuple[str, ...]) -> str:
    stored_value = widget.property(_VALUE_PROPERTY) if _is_qt_object(widget) else None
    if stored_value is not None:
        return str(stored_value)
    if _is_combo(widget):
        index = int(widget.currentIndex())
        if 0 <= index < len(choices):
            return choices[index]
    if _reads_text(widget):
        return str(widget.text())
    return choices[0] if choices else ""


def _show_callback_message(parent: Any, params: Mapping[str, Any]) -> None:
    warndlg2(str(params.get("message", "")), str(params.get("title", "EEGPrep")), parent=parent)


def _edit_text(parent: Any, target: Any, params: Mapping[str, Any]) -> None:
    _qt_core, qt_widgets = _require_qt()
    stored_value = target.property(_VALUE_PROPERTY)
    current = stored_value if stored_value is not None else params.get("value", "")
    value, accepted = qt_widgets.QInputDialog.getMultiLineText(
        parent,
        str(params.get("title", "Edit text")),
        str(params.get("label", "Text")),
        str(current),
    )
    if accepted:
        if isinstance(target, qt_widgets.QTextEdit):
            target.setPlainText(str(value))
            return
        target.setProperty(_VALUE_PROPERTY, str(value))
        if params.get("label_first_line"):
            target.setText(str(value).split("\n", 1)[0])
            target.setToolTip(str(value))


def _select_interp_channels(button: Any, target: Any, params: Mapping[str, Any]) -> None:
    source = str(params.get("source", "")).lower()
    chanlocs = [dict(chan) for chan in params.get("chanlocs", ())]
    removedchans = [dict(chan) for chan in params.get("removedchans", ())]
    alleeg = [dict(eeg) for eeg in params.get("alleeg", ())]

    if source in {"removedchans", "nondatchan"}:
        labels = [str(chan.get("labels", "")) for chan in removedchans]
        chanlist, chanliststr, _allchanstr = pop_chansel(labels, parent=button)
        if not chanlist:
            return
        selected = [removedchans[index - 1] for index in chanlist]
        chanstr = "EEG.chaninfo.removedchans([" + " ".join(str(index) for index in chanlist) + "])"
        _store_interp_selection(target, selected, chanstr, chanliststr)
        return

    if source == "datchan":
        labels = [str(chan.get("labels", "")) for chan in chanlocs]
        chanlist, chanliststr, _allchanstr = pop_chansel(labels, parent=button)
        if not chanlist:
            return
        selected = [index - 1 for index in chanlist]
        chanstr = "[" + " ".join(str(index) for index in chanlist) + "]"
        _store_interp_selection(target, selected, chanstr, chanliststr)
        return

    _qt_core, qt_widgets = _require_qt()
    dataset_index, accepted = qt_widgets.QInputDialog.getInt(
        button,
        "Choose dataset",
        "Dataset index",
        1,
        1,
        max(1, len(alleeg)),
    )
    if not accepted:
        return
    if dataset_index < 1 or dataset_index > len(alleeg) or not alleeg[dataset_index - 1]:  # {} = deleted slot
        warndlg2("Wrong index", "Warning", parent=button)
        return

    other = alleeg[dataset_index - 1]
    other_chanlocs = [dict(chan) for chan in other.get("chanlocs", ())]
    if source == "selectchan":
        labels = [str(chan.get("labels", "")) for chan in other_chanlocs]
        chanlist, _chanliststr, _allchanstr = pop_chansel(labels, parent=button)
    else:
        chanlist = list(range(1, len(other_chanlocs) + 1))
    if not chanlist:
        return

    current_labels = {str(chan.get("labels", "")).lower() for chan in chanlocs}
    selected_indices = [
        index for index in chanlist if str(other_chanlocs[index - 1].get("labels", "")).lower() not in current_labels
    ]
    if not selected_indices:
        warndlg2("No new channels selected", "Warning", parent=button)
        return

    if len(chanlist) == len(other_chanlocs):
        selected = other_chanlocs
        chanstr = f"ALLEEG({dataset_index}).chanlocs"
    else:
        selected_indices = sorted(selected_indices)
        selected = [other_chanlocs[index - 1] for index in selected_indices]
        chanstr = f"ALLEEG({dataset_index}).chanlocs([" + " ".join(str(index) for index in selected_indices) + "])"
    display = " ".join(str(other_chanlocs[index - 1].get("labels", "")) for index in selected_indices)
    _store_interp_selection(target, selected, chanstr, display)


def _store_interp_selection(target: Any, chans: Any, chanstr: str, display: str) -> None:
    target.setProperty(_VALUE_PROPERTY, {"chans": chans, "chanstr": chanstr})
    target.setText(display.strip())


def _set_reref_mode(widgets: dict[str, Any], mode: str, checked: bool) -> None:
    if not checked:
        if mode == "channels" and "ave" in widgets:
            widgets["ave"].setChecked(True)
        return

    average_mode = mode in {"average", "huber"}
    for tag in ("ave", "huberef", "rerefstr"):
        if tag in widgets:
            widgets[tag].blockSignals(True)
            widgets[tag].setChecked(
                (tag == "ave" and mode == "average")
                or (tag == "huberef" and mode == "huber")
                or (tag == "rerefstr" and mode == "channels")
            )
            widgets[tag].blockSignals(False)

    for tag in ("reref", "refbr", "keepref"):
        if tag in widgets:
            widgets[tag].setEnabled(not average_mode)
    if average_mode and "keepref" in widgets:
        widgets["keepref"].setChecked(False)


def _set_enabled(widgets: list[Any], enabled: bool) -> None:
    for widget in widgets:
        widget.setEnabled(enabled)


def _show_help(_qt_widgets: Any, dialog: Any, spec: DialogSpec) -> None:
    dialog._eegprep_help_dialog = pophelp(spec.help_text or spec.function_name, parent=dialog)


def _clear_widgets(widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    labels = params.get("labels", {})
    values = params.get("values", {})
    for tag in params.get("targets", ()):
        widget = widgets.get(tag)
        if widget is None:
            continue
        if _is_text_widget(widget):
            widget.setText(str(labels.get(tag, "")))
        if _is_qt_object(widget):
            widget.setProperty(_VALUE_PROPERTY, values.get(tag))


def _select_study_components(button: Any, widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    count = int(button.property(_COMPONENT_COUNT_PROPERTY) or 0)
    if count <= 0:
        warndlg2("No components found for this dataset. Run ICA first.", "Warning", parent=button)
        return

    current = button.property(_VALUE_PROPERTY)
    if current is None:
        current = params.get("initial", [])
    selected, ok, _strval = listdlg2(
        promptstring="Select components",
        liststring=[f"IC {index + 1}" for index in range(count)],
        selectionmode="multiple",
        initialvalue=[int(value) for value in current],
        parent=button,
    )
    if not ok:
        return
    _apply_study_component_selection(widgets, params, selected)


def _apply_study_component_selection(
    widgets: Mapping[str, Any], params: Mapping[str, Any], selection: list[int]
) -> None:
    """Store ``selection`` on the clicked row and on every row of the same recording.

    EEGLAB ``pop_study`` applies a component selection to all datasets with the same
    non-empty subject, session, and run, since those share one ICA decomposition.
    """
    rows = params["rows"]
    own = int(params["row"])
    key = _study_recording_key(widgets, rows[own])
    for index, tags in enumerate(rows):
        if index != own and (key is None or _study_recording_key(widgets, tags) != key):
            continue
        target = widgets[tags["components"]]
        target.setProperty(_VALUE_PROPERTY, list(selection))
        target.setText(format_components_button(selection))


def _study_recording_key(widgets: Mapping[str, Any], tags: Mapping[str, str]) -> tuple[str, str, str] | None:
    subject = _widget_text(widgets.get(tags["subject"])).strip().lower()
    if not subject:
        return None
    return (
        subject,
        _study_number_token(_widget_text(widgets.get(tags["session"]))),
        _study_number_token(_widget_text(widgets.get(tags["run"]))),
    )


def _study_number_token(text: str) -> str:
    text = text.strip()
    return str(int(text)) if _is_int_text(text) else text.lower()


def _bind_addindepvar_accept(widgets: Mapping[str, Any], state: Mapping[str, Any]) -> None:
    dialog = widgets["lbfact0"].window()
    if getattr(dialog, "_eegprep_addindepvar_bound", False):
        return
    dialog._eegprep_addindepvar_bound = True

    def capture() -> None:
        label, values, categorical = read_addindepvar_selection(widgets, state)
        widgets["lbfact0"].setProperty(
            _VALUE_PROPERTY,
            {"label": label, "values": values, "categorical": categorical},
        )

    dialog.accepted.connect(capture)


def _bind_studywizard_pages(widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    label = widgets["pages"]
    fields = ("file", "subject", "session", "run", "condition", "group", "task")
    rows = {int(number): dict(row) for number, row in params["rows"].items() if row.get("file")}
    page = 0

    def store():
        for slot in range(1, 11):
            number = 10 * page + slot
            row = {field: widgets[f"{field}{slot}"].text() for field in fields}
            if any(row.values()):
                rows[number] = row
            else:
                rows.pop(number, None)

    def move(step: int):
        nonlocal page
        store()
        page = max(0, page + step)
        for slot in range(1, 11):
            number = 10 * page + slot
            widgets[f"row{slot}"].setText(str(number))
            for field in fields:
                widgets[f"{field}{slot}"].setText(rows.get(number, {}).get(field, ""))
        label.setText(f"Page {page + 1}")
        widgets["prevpage"].setEnabled(page > 0)

    def submit():
        store()
        label.setProperty(
            _VALUE_PROPERTY, {f"{key}{number}": val for number, row in rows.items() for key, val in row.items()}
        )

    widgets["prevpage"].setEnabled(False)
    widgets["prevpage"].clicked.connect(lambda: move(-1))
    widgets["nextpage"].clicked.connect(lambda: move(1))
    label.window().accepted.connect(submit)


def _bind_study_pages(widgets: Mapping[str, Any], params: Mapping[str, Any]) -> None:
    # pop_study.m:541-549, 603-630: the page buttons redraw the ten rows, the figure stays open
    def move(step: int) -> None:
        values = {tag: _read_widget(widget) for tag, widget in widgets.items()}
        for tag, shown in params["turn"](values, step).items():
            widget = widgets[tag]
            widget.setText(shown["string"])
            if "value" in shown:
                widget.setProperty(_VALUE_PROPERTY, shown["value"])
                widget.setProperty(_COMPONENT_COUNT_PROPERTY, shown["count"])

    widgets["prev_page"].clicked.connect(lambda: move(-1))
    widgets["next_page"].clicked.connect(lambda: move(1))


def _read_widget(widget: Any) -> Any:
    stored_value = widget.property(_VALUE_PROPERTY)
    if stored_value is not None:
        return stored_value
    if _is_button(widget):
        return widget.isChecked()
    if (
        _is_qt_object(widget)
        and widget.property(_MULTI_SELECT_PROPERTY)
        and _qt_isinstance(widget, "QAbstractItemView")
    ):
        return sorted({index.row() + 1 for index in widget.selectedIndexes()})
    if _qt_isinstance(widget, "QListWidget"):
        return widget.currentRow() + 1
    if _is_combo(widget):
        return widget.currentIndex() + 1
    if _qt_isinstance(widget, "QPlainTextEdit", "QTextEdit"):
        return widget.toPlainText()
    if _reads_text(widget):
        return widget.text()
    return None


def _is_sequence_value(value: Any) -> bool:
    return isinstance(value, (list, tuple, set))


def _format_numeric_vector(values: Any) -> str:
    return " ".join(f"{float(value):g}" for value in np.asarray(values, dtype=float).ravel())


def _firpm_order_shape(
    fcutoff: list[float],
    ftrans: float,
    ftype: str,
    srate: float,
) -> tuple[list[float], list[float]]:
    cutoff = np.asarray(fcutoff, dtype=float).ravel()
    transition = float(ftrans)
    nyquist = float(srate) / 2.0
    if cutoff.size == 0 or transition <= 0:
        raise ValueError("Cutoff frequencies and transition width are required")
    if ftype in {"highpass", "lowpass"} and cutoff.size == 1:
        low = float(cutoff[0] - transition / 2)
        high = float(cutoff[0] + transition / 2)
        if low < 0:
            raise ValueError("Cutoff frequencies - transition band width / 2 must not be < DC")
        if high > nyquist:
            raise ValueError("Cutoff frequencies + transition band width / 2 must not exceed Nyquist")
        edges = [0.0, low, high, nyquist]
        return edges, [0, 1] if ftype == "highpass" else [1, 0]
    edges = np.sort(np.concatenate([cutoff - transition / 2, cutoff + transition / 2]))
    if np.any(edges < 0):
        raise ValueError("Cutoff frequencies - transition band width / 2 must not be < DC")
    if np.any(edges > nyquist):
        raise ValueError("Cutoff frequencies + transition band width / 2 must not exceed Nyquist")
    desired_by_type = {
        "bandpass": [0, 1, 0],
        "bandstop": [1, 0, 1],
        "highpass": [0, 1],
        "lowpass": [1, 0],
    }
    if ftype not in desired_by_type:
        raise ValueError("Unknown filter type.")
    return edges.tolist(), desired_by_type[ftype]


_QT_RENDERER_STATIC_HELPERS = (
    "_QDialog",
    "_apply_eeglab_style",
    "_row_weights",
    "_row_stretch",
    "_add_buttons",
    "_apply_spec_size",
    "_apply_font_hints",
    "_apply_widget_size_policy",
    "_accept_if_valid",
    "_validation_message",
    "_validate_pop_reref_dialog",
    "_validate_pop_interp_dialog",
    "_callback_channels",
    "_parse_channel_text",
    "_parse_numeric_text",
    "_widget_number",
    "_widget_vector",
    "_combo_choice",
    "_is_int_text",
    "_widget_checked",
    "_widget_text",
    "_plot_tf_cycle_calc",
    "_estimate_fir_kaiser_beta",
    "_estimate_firws_order",
    "_estimate_firpm_order",
    "_plot_fir_response",
    "_sync_numeric",
    "_select_event_types",
    "_select_event_field",
    "_mirror_text",
    "_select_channels",
    "_dipfit_coregister",
    "_navigate_event",
    "_navigate_channel",
    "_select_file",
    "_editset_from_dataset",
    "_edit_event_structure",
    "_open_eegplot",
    "_open_rejection_browser",
    "_set_headplot_setup_mode",
    "_set_headplot_mesh_choice",
    "_run_headplot_manual_coreg",
    "_choice_or_text",
    "_show_callback_message",
    "_edit_text",
    "_select_interp_channels",
    "_store_interp_selection",
    "_set_reref_mode",
    "_set_enabled",
    "_show_help",
    "_clear_widgets",
    "_select_study_components",
    "_apply_study_component_selection",
    "_read_widget",
)
for _helper_name in _QT_RENDERER_STATIC_HELPERS:
    setattr(QtDialogRenderer, _helper_name, staticmethod(globals()[_helper_name]))
del _helper_name
