from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import pytest

from eegprep.functions.guifunc.inputdlg2 import inputdlg2
from eegprep.functions.guifunc.listdlg2 import build_listdlg2_dialog
from eegprep.functions.guifunc.qt import QtDialogRenderer
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.guifunc.theme import (
    EEGLAB_COMBOBOX_PADDING_LEFT,
    EEGLAB_CONTROL_BACKGROUND,
    EEGLAB_CONTROL_DISABLED_BACKGROUND,
    EEGLAB_FOCUS_BORDER,
    EEGLAB_ROW_HEIGHT,
    EEGLAB_ROW_SCALE,
    eeglab_button_state_style,
)
from tests.eeglab_tests import eeglab_test
from tests.eeglab_tests.gui import close_reference_gui

try:
    from PySide6.QtTest import QTest
except ImportError:
    QTest = None


SUPERGUI_WRAPPER = "unittesting_guifunc/supergui/guifunc_supergui_wrapperTest.m"


def _cell_row(*values):
    cells = np.empty((1, len(values)), dtype=object)
    for index, value in enumerate(values):
        cells[0, index] = value
    return cells


def _reference_supergui(eeglab_backend, request, *args, nargout):
    if request.config.getoption("--eeglab-backend") == "matlab":
        # The source requests three outputs, including graphics objects that
        # cannot cross the MAT-file transport. It does not inspect any output.
        eeglab_backend("eegprep_test_gui_call", "supergui", float(nargout), *args, nargout=0)
        window = None
    else:
        # Retain Python's actual dialog only to close the same test-owned
        # window; MATLAB's requested output counts above remain unchanged.
        _, window, _ = eeglab_backend("supergui", *args, nargout=3)
    close_reference_gui(eeglab_backend, request, window=window)


@pytest.mark.gui
@eeglab_test(SUPERGUI_WRAPPER, "test_test_supergui")
def test_reference_supergui(eeglab_backend, request):
    controls = _cell_row(
        _cell_row("style", "radiobutton", "string", "radio"),
        _cell_row("style", "pushbutton", "string", "push"),
    )
    _reference_supergui(eeglab_backend, request, "geomhoriz", _cell_row(1.0, 1.0), "uilist", controls, nargout=0)
    _reference_supergui(
        eeglab_backend,
        request,
        "geom",
        _cell_row(
            _cell_row(1.0, 1.0, np.array([[0.1, 0.1]]), np.array([[0.2, 0.2]])),
            _cell_row(1.0, 1.0, np.array([[0.1, 0.4]]), np.array([[0.4, 0.5]])),
        ),
        "uilist",
        controls,
        "title",
        "MyGUI",
        "userdata",
        np.empty((0, 0)),
        "geomvert",
        np.array([[1.0, 2.0]]),
        "horizontalalignment",
        "left",
        "minwidth",
        10.0,
        "borders",
        np.array([[0.05, 0.04, 0.07, 0.06]]),
        "spacing",
        np.array([[0.02, 0.01]]),
        "inseth",
        0.02,
        "insetv",
        0.02,
        nargout=3,
    )
    _reference_supergui(
        eeglab_backend,
        request,
        "geomhoriz",
        _cell_row(1.0, 1.0),
        "uilist",
        controls,
        "title",
        "MyGUI",
        "userdata",
        np.empty((0, 0)),
        "geomvert",
        np.array([[3.0, 2.0]]),
        "horizontalalignment",
        "center",
        "minwidth",
        10.0,
        "borders",
        np.array([[0.1, 0.08, 0.14, 0.12]]),
        "spacing",
        np.array([[0.02, 0.01]]),
        "inseth",
        0.02,
        "insetv",
        0.02,
        nargout=3,
    )


class RecordingRenderer:
    def __init__(self, result=None):
        self.result = result
        self.calls = []

    def run(self, spec, initial_values=None):
        self.calls.append((spec, initial_values))
        return self.result


def test_pushbutton_fits_its_taller_form_row(qt_dialogs):
    pitches = []
    for gap in (16, 26):
        spec = DialogSpec(
            title="row",
            controls=(ControlSpec("edit", tag="edit"), ControlSpec("pushbutton", "Browse", tag="browse")),
            geometry=((1, 1),),
            row_spacing=gap,
            function_name="row",
            eeglab_source="",
        )
        widgets = qt_dialogs.build(spec)
        qt_dialogs.dialogs[-1].show()
        edit, button = widgets["edit"], widgets["browse"]
        assert button.height() >= 22
        assert abs(edit.geometry().center().y() - button.geometry().center().y()) <= 1
        pitches.append(button.parentWidget().height() + gap)
    assert pitches[1] - pitches[0] == 11


def test_scrolling_rows_keep_their_pitch_and_footer(qt_dialogs):
    qt = qt_dialogs.qt.QtWidgets

    def build(count, scrollable):
        spec = DialogSpec(
            title="rows",
            controls=tuple(ControlSpec("edit", tag=f"row{i}") for i in range(count)),
            geometry=(1,) * count,
            size=(400, 150),
            scrollable=scrollable,
            function_name="rows",
            eeglab_source="",
        )
        widgets = qt_dialogs.build(spec)
        dialog = qt_dialogs.dialogs[-1]
        dialog.show()
        qt.QApplication.processEvents()
        return dialog, widgets

    plain, plain_fields = build(4, False)
    small, fields = build(4, True)
    assert small.height() == plain.height()
    assert (
        fields["row1"].parentWidget().y() - fields["row0"].parentWidget().y()
        == plain_fields["row1"].parentWidget().y() - plain_fields["row0"].parentWidget().y()
    )
    tall, fields = build(100, True)
    assert small.height() < tall.height() <= tall.screen().availableGeometry().height()
    scroll = tall.findChild(qt.QScrollArea)
    bar = scroll.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(bar.maximum())
    last = fields["row99"]
    assert scroll.viewport().rect().contains(last.mapTo(scroll.viewport(), last.rect().bottomRight()))
    ok = tall.findChild(qt.QPushButton, "ok")
    assert tall.rect().contains(ok.mapTo(tall, ok.rect().bottomRight()))


def test_preset_height_is_a_floor_shared_by_the_rows(qt_dialogs):
    """A height preset by a specification never shortens the window, and its rows share what it adds."""

    def build(height):
        spec = DialogSpec(
            title="rows",
            controls=tuple(ControlSpec("edit", tag=f"row{i}") for i in range(3)),
            geometry=(1, 1, 1),
            size=(400, height),
            function_name="rows",
            eeglab_source="",
        )
        fields = qt_dialogs.build(spec, available_height=10**6)
        dialog = qt_dialogs.dialogs[-1]
        dialog.show()
        qt_dialogs.qt.QtWidgets.QApplication.processEvents()
        tops = [fields[f"row{i}"].mapTo(dialog, fields[f"row{i}"].rect().topLeft()).y() for i in range(3)]
        return dialog, tops[1] - tops[0], tops[2] - tops[1]

    natural, pitch, _ = build(None)
    low, low_pitch, _ = build(natural.height() // 2)
    assert low.height() == natural.height()
    assert low_pitch == pitch
    high, first, second = build(400)
    assert high.height() == round(EEGLAB_ROW_SCALE * 400)
    assert first > pitch
    assert abs(first - second) <= 1


@pytest.mark.parametrize(
    ("prompts", "rows", "heights"),
    [
        (["One"], ((1,), (1,)), (1, 1)),
        (["One", "Two"], ((1, 0.6), (1, 0.6)), None),
        (["One", ["Two", "lines"]], ((1,),) * 4, (1, 1, 2, 1)),
    ],
)
def test_inputdlg2_single_and_multiline_prompts_stack_all_fields(prompts, rows, heights):
    renderer = RecordingRenderer(None)
    inputdlg2(prompts, "Values", renderer=renderer)
    spec, _ = renderer.calls[0]
    assert spec.layout == "supergui"
    assert spec.geometry == rows
    assert spec.geomvert == heights
    assert spec.show_help_button
    assert spec.help_text == "inputdlg2"


def test_inputdlg2_returns_answers_in_prompt_order():
    renderer = RecordingRenderer({"answer0": "this", "answer1": "that"})

    answer = inputdlg2(
        ["testcase", "another test"],
        "inputdlg2 testcase",
        1,
        ["this", "that"],
        "i_pass_general",
        renderer=renderer,
    )

    spec, initial_values = renderer.calls[0]
    assert answer == ["this", "that"]
    assert initial_values is None
    assert spec.title == "inputdlg2 testcase"
    assert spec.help_text == "i_pass_general"
    assert [control.value for control in spec.controls if control.style == "edit"] == ["this", "that"]


@pytest.fixture
def qt_widgets():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    app = widgets.QApplication.instance() or widgets.QApplication([])
    yield widgets
    app.processEvents()


def test_listdlg2_defaults_to_multiple_selection(qt_widgets):
    _app, dialog = build_listdlg2_dialog(liststring=["This", "is", "a", "testcase"])
    list_widget = dialog.findChild(qt_widgets.QListWidget, "listboxvals")

    assert list_widget.count() == 4
    assert list_widget.selectionMode() == qt_widgets.QAbstractItemView.ExtendedSelection
    dialog.close()


def test_listdlg2_selects_one_based_initial_values(qt_widgets):
    _app, dialog = build_listdlg2_dialog(
        liststring=["This", "is", "a", "testcase"],
        initialvalue=[1, 3],
    )
    list_widget = dialog.findChild(qt_widgets.QListWidget, "listboxvals")

    assert [index + 1 for index in range(list_widget.count()) if list_widget.item(index).isSelected()] == [1, 3]
    dialog.close()


def _sample_checked_box(style: str = "windows11") -> None:
    from PySide6 import QtCore, QtGui, QtTest, QtWidgets

    if QtWidgets.QApplication.instance() is None:
        _created = QtWidgets.QApplication([])
    QtWidgets.QApplication.setStyle(style)
    spec = DialogSpec(
        title="check",
        controls=(ControlSpec("checkbox", tag="box", value=True),),
        geometry=(1,),
        function_name="check",
        eeglab_source="",
    )
    app, dialog, widgets = QtDialogRenderer().build_dialog(spec)
    box = widgets["box"]
    dialog.show()
    QtTest.QTest.qWaitForWindowExposed(dialog)
    QtTest.QTest.qWait(300)  # the style animates a mark that appears
    app.processEvents()
    option = QtWidgets.QStyleOptionButton()
    option.initFrom(box)
    indicator = box.style().subElementRect(QtWidgets.QStyle.SubElement.SE_CheckBoxIndicator, option, box)
    image = box.grab().toImage()
    ratio = image.devicePixelRatio()
    # Three pixels inside the box, clear of its rounded corners: only the fill and the mark are left.
    inside = indicator.adjusted(3, 3, -3, -3)
    colours = sorted(
        {
            image.pixelColor(round(x * ratio), round(y * ratio)).name()
            for x in range(inside.left(), inside.right() + 1)
            for y in range(inside.top(), inside.bottom() + 1)
        }
    )
    dialog.close()
    families = set(QtGui.QFontDatabase.families())
    print(
        json.dumps(
            {
                "qt": QtCore.qVersion(),
                "platform": QtGui.QGuiApplication.platformName(),
                "style": QtWidgets.QApplication.style().name(),
                "fonts": {name: name in families for name in ("Segoe Fluent Icons", "Segoe MDL2 Assets")},
                "colours": colours,
            }
        )
    )


@pytest.mark.skipif(
    sys.platform != "win32" or os.environ.get("GITHUB_ACTIONS") != "true",
    reason="Windows CI job, whose workflow gives Qt the Segoe UI font",
)
def test_windows_ci_measures_dialogs_with_segoe_ui(qt_dialogs):
    qt_gui = pytest.importorskip("PySide6.QtGui")
    spec = DialogSpec(
        title="font",
        controls=(ControlSpec("text", string="Text"),),
        geometry=(1,),
        function_name="font",
        eeglab_source="",
    )
    qt_dialogs.build(spec)
    assert "Segoe UI" in qt_gui.QFontDatabase.families()
    info = qt_gui.QFontInfo(qt_dialogs.dialogs[-1].font())
    # Without fonts Qt resolves a size of 0 and draws its fallback boxes, which no Windows desktop shows.
    assert (info.family(), info.pixelSize()) == ("Segoe UI", 16)


@pytest.mark.skipif(sys.platform != "win32", reason="Native Windows checkbox")
def test_windows_checked_box_is_the_matlab_blue_with_a_white_mark():
    qt_gui = pytest.importorskip("PySide6.QtGui")
    # QWindows11Style paints the mark from Segoe Fluent Icons or Segoe MDL2 Assets, which the offscreen QPA lacks.
    result = subprocess.run(
        [sys.executable, "-c", "from tests.test_guifunc_primitives import _sample_checked_box; _sample_checked_box()"],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "QT_QPA_PLATFORM": "windows"},
        capture_output=True,
        text=True,
        timeout=60,
    )
    if result.returncode != 0:
        if "Traceback (most recent call last):" not in result.stderr and result.stderr.strip():
            pytest.skip(result.stderr.strip())
        pytest.fail(result.stderr or f"child exited with code {result.returncode}")
    report = json.loads(result.stdout)
    if report["style"].lower() != "windows11":
        pytest.skip(f"The Windows 11 style is not available on this system: {report}")
    colours = [qt_gui.QColor(name) for name in report["colours"]]
    fill = qt_gui.QColor("#005fb8")  # measured on the MATLAB check box, not read from the code under test
    assert fill.name() in report["colours"], f"expected fill {fill.name()} in checkbox sample: {report}"
    # A white mark only lightens the fill; the navy mark of the label would darken it.
    min_green = min(colour.green() for colour in colours)
    assert min_green >= fill.green() - 4, (
        f"pixel darker than fill (min green {min_green} < {fill.green() - 4}): {report}"
    )
    if not any(report["fonts"].values()):
        missing = ", ".join(report["fonts"])
        pytest.skip(f"Windows checkbox icon fonts unavailable ({missing}): {report}")

    def luminance(colour):
        channels = (colour.redF(), colour.greenF(), colour.blueF())
        linear = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in channels]
        return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

    # WCAG 2.1 asks 3 to 1 for a graphic such as a mark; white on this blue gives 6.3 to 1.
    contrast = (max(map(luminance, colours)) + 0.05) / (luminance(fill) + 0.05)
    assert contrast >= 3, f"checkbox mark contrast {contrast:.2f} < 3: {report}"


def test_disabled_list_box_is_greyed(qt_dialogs):
    controls = (ControlSpec("listbox", "one", tag="on"), ControlSpec("listbox", "one", tag="off", enabled=False))
    spec = DialogSpec(title="lists", controls=controls, geometry=((1, 1),), function_name="lists", eeglab_source="")
    widgets = qt_dialogs.build(spec)
    qt_dialogs.dialogs[-1].show()
    below_the_item = [widget.grab().toImage().pixelColor(8, 60).name() for widget in (widgets["on"], widgets["off"])]
    assert below_the_item == [EEGLAB_CONTROL_BACKGROUND, EEGLAB_CONTROL_DISABLED_BACKGROUND]


def test_last_line_of_a_long_label_is_drawn_inside_its_box(qt_dialogs):
    """A label of ten lines ends as far above the bottom of its box as a label of one line does."""
    lines = [f"Line {number} gjpqy" for number in range(1, 11)]
    controls = (ControlSpec("text", lines[0], tag="one"), ControlSpec("text", "\n".join(lines), tag="ten"))
    spec = DialogSpec(
        title="note",
        controls=controls,
        geometry=(1, 1),
        geomvert=(1, 10),
        function_name="note",
        eeglab_source="",
        layout="supergui",
    )
    widgets = qt_dialogs.build(spec)
    qt_dialogs.dialogs[-1].show()

    def space_below_the_text(label):
        box_height = label.height()
        # twice as high, so that a line drawn below the box shows
        label.resize(label.width(), 2 * box_height)
        image = label.grab().toImage()
        background = image.pixelColor(image.width() - 1, image.height() - 1)
        drawn = [
            row
            for row in range(image.height())
            if any(image.pixelColor(column, row) != background for column in range(image.width()))
        ]
        return box_height - (max(drawn) + 1) / image.devicePixelRatio()

    assert space_below_the_text(widgets["ten"]) == pytest.approx(space_below_the_text(widgets["one"]), abs=1)


def _event_dialog(fields, types, *, selectionmode="multiple"):
    """Field and type edits with EEGLAB's list buttons, and two mirrored frequency edits."""
    controls = (
        ControlSpec(
            "pushbutton",
            "Field",
            tag="field_button",
            callback=CallbackSpec(
                "select_event_field",
                params={
                    "button": "field_button",
                    "target": "field",
                    "fields": fields,
                    "reminder_source": "type",
                    "reminder": "pick a type",
                },
            ),
        ),
        ControlSpec(
            "pushbutton",
            "Types",
            tag="type_button",
            callback=CallbackSpec(
                "select_event_types",
                params={
                    "button": "type_button",
                    "target": "type",
                    "event_types": types,
                    "selectionmode": selectionmode,
                    "no_types_message": "No type field",
                    "reminder_source": "field",
                    "reminder": "pick a field",
                },
            ),
        ),
        ControlSpec("edit", tag="field", value=""),
        ControlSpec("edit", tag="type", value=""),
        ControlSpec("edit", tag="phase", callback=CallbackSpec("mirror_text", {"source": "phase", "target": "coher"})),
        ControlSpec("edit", tag="coher", callback=CallbackSpec("mirror_text", {"source": "coher", "target": "phase"})),
    )
    return DialogSpec(
        title="events", controls=controls, geometry=((1, 1), (1, 1), (1, 1)), function_name="events", eeglab_source=""
    )


def test_event_field_list_fills_the_field_and_reminds_about_an_empty_type(qt_dialogs, monkeypatch):
    shown = {}

    def listdlg2(**kwargs):
        shown.update(kwargs)
        return [2], 1, "rt"

    monkeypatch.setattr(qt_dialogs.qt, "listdlg2", listdlg2)
    widgets = qt_dialogs.build(_event_dialog(["latency", "rt"], ["stim"]))
    widgets["field_button"].click()
    assert widgets["field"].text() == "rt"
    assert shown["promptstring"] == "Select fields" and shown["selectionmode"] == "single"
    assert qt_dialogs.messages == [("Warning", "pick a type")]
    qt_dialogs.messages.clear()
    widgets["type"].setText("stim")
    monkeypatch.setattr(qt_dialogs.qt, "listdlg2", lambda **kwargs: ([], 0, ""))
    widgets["field_button"].click()
    assert widgets["field"].text() == "rt" and qt_dialogs.messages == []
    qt_dialogs.build(_event_dialog([], ["stim"]))["field_button"].click()
    assert qt_dialogs.messages == [("Error", "No events"), ("Warning", "pick a type")]


def test_event_type_list_selects_several_types_and_reminds_about_an_empty_field(qt_dialogs):
    widgets = qt_dialogs.build(_event_dialog(["latency"], ["stim", "rt"]))
    qt_dialogs.answers["chansel"] = ([1, 2], 1, "")
    widgets["type"].setText("stim")
    widgets["type_button"].click()
    assert widgets["type"].text() == "stim rt"
    assert qt_dialogs.messages == [("Warning", "pick a field")]
    qt_dialogs.messages.clear()
    qt_dialogs.build(_event_dialog(["latency"], []))["type_button"].click()
    assert qt_dialogs.messages[0] == ("Error", "No type field")


def test_single_event_type_selection_appends_the_chosen_type(qt_dialogs):
    qt_dialogs.answers["item"] = ("rt", True)
    widgets = qt_dialogs.build(_event_dialog(["latency"], ["stim", "rt"], selectionmode="single"))
    widgets["type"].setText("stim")
    widgets["type_button"].click()
    assert widgets["type"].text() == "stim rt" and qt_dialogs.messages == []


def test_mirrored_edits_copy_only_when_both_are_filled(qt_dialogs):
    widgets = qt_dialogs.build(_event_dialog([], []))
    widgets["phase"].setText("10")
    widgets["phase"].editingFinished.emit()
    assert widgets["coher"].text() == ""
    widgets["coher"].setText("12")
    widgets["phase"].editingFinished.emit()
    assert widgets["coher"].text() == "10"
    widgets["coher"].setText("8 12")
    widgets["coher"].editingFinished.emit()
    assert widgets["phase"].text() == "8 12"


def test_checkbox_and_radio_button_keep_an_opaque_palette_for_their_box(qt_dialogs):
    """The Linux style draws the square and the circle with the palette base, so it must not be transparent."""
    controls = (ControlSpec("checkbox", tag="box", value=True), ControlSpec("radio", tag="radio", value=True))
    spec = DialogSpec(title="states", controls=controls, geometry=((1, 1),), function_name="states", eeglab_source="")
    widgets = qt_dialogs.build(spec)
    qt_dialogs.dialogs[-1].show()
    assert widgets["box"].palette().base().color().alpha() == 255
    assert widgets["radio"].palette().base().color().alpha() == 255


def test_window_without_a_height_is_as_high_as_its_rows(qt_dialogs):
    """As in EEGLAB's supergui, every row takes the platform's row height, blank rows included."""
    controls = (
        ControlSpec("text", "name"),
        ControlSpec("edit", tag="first"),
        ControlSpec("spacer"),
        ControlSpec("text", "choice"),
        ControlSpec("checkbox", tag="second"),
        ControlSpec("text", "kind"),
        ControlSpec("popupmenu", "a|b", tag="third"),
    )
    spec = DialogSpec(
        title="rows",
        controls=controls,
        geometry=((1, 1), 1, (1, 1), (1, 1)),
        row_spacing=0,
        function_name="rows",
        eeglab_source="",
    )
    widgets = qt_dialogs.build(spec)
    dialog = qt_dialogs.dialogs[-1]
    dialog.show()
    tops = [
        widgets[tag].parentWidget().mapTo(dialog, widgets[tag].parentWidget().rect().topLeft()).y()
        for tag in ("first", "second", "third")
    ]
    edit = widgets["first"]
    line = edit.sizeHint().expandedTo(edit.minimumSizeHint()).height()
    platform_minimum = EEGLAB_ROW_HEIGHT.get(sys.platform, EEGLAB_ROW_HEIGHT["linux"])
    row = max(platform_minimum, round(EEGLAB_ROW_SCALE * (line + spec.row_spacing)))
    assert [tops[1] - tops[0], tops[2] - tops[1]] == [2 * row, row]  # the checkbox row is as high as the edit row


def _top_edge_color(button) -> str:
    return button.grab().toImage().pixelColor(button.width() // 2, 0).name()


def test_pushbutton_looks_pressed_while_held_down(qt_dialogs):
    spec = DialogSpec(
        title="press",
        controls=(ControlSpec("pushbutton", "Browse", tag="browse"),),
        geometry=((1,),),
        function_name="press",
        eeglab_source="",
    )
    button = qt_dialogs.build(spec)["browse"]
    qt_dialogs.dialogs[-1].show()
    beside_the_text = (4, button.height() // 2)
    resting = button.grab().toImage().pixelColor(*beside_the_text).name()
    button.setDown(True)
    assert button.grab().toImage().pixelColor(*beside_the_text).name() != resting


def test_default_button_has_no_focus_border_when_a_dialog_opens(qt_dialogs):
    spec = DialogSpec(
        title="open",
        controls=(ControlSpec("pushbutton", "Browse", tag="browse"),),
        geometry=((1,),),
        function_name="open",
        eeglab_source="",
    )
    qt_dialogs.build(spec)
    dialog = qt_dialogs.dialogs[-1]
    dialog.show()
    dialog.activateWindow()
    assert QTest is not None
    assert QTest.qWaitForWindowActive(dialog)
    qt_widgets = qt_dialogs.qt.QtWidgets
    ok = dialog.findChild(qt_widgets.QPushButton, "ok")
    cancel = dialog.findChild(qt_widgets.QPushButton, "cancel")
    assert ok.hasFocus()
    assert _top_edge_color(ok) == _top_edge_color(cancel)


def test_pushbutton_shows_a_focus_border_only_after_keyboard_focus(qt_dialogs):
    spec = DialogSpec(
        title="focus",
        controls=(
            ControlSpec("pushbutton", "First", tag="first"),
            ControlSpec("pushbutton", "Colour", tag="colour"),
        ),
        geometry=((1, 1),),
        function_name="focus",
        eeglab_source="",
    )
    widgets = qt_dialogs.build(spec)
    widgets["colour"].setStyleSheet("QPushButton { background-color: #ff9999; }" + eeglab_button_state_style())
    dialog = qt_dialogs.dialogs[-1]
    dialog.show()
    dialog.activateWindow()
    assert QTest is not None
    assert QTest.qWaitForWindowActive(dialog)
    qt_core = qt_dialogs.qt.QtCore
    qt_widgets = qt_dialogs.qt.QtWidgets
    app = qt_widgets.QApplication.instance()
    buttons = dialog.findChildren(qt_widgets.QPushButton)
    reached = set()
    for _ in range(len(buttons)):
        QTest.keyClick(app.focusWidget(), qt_core.Qt.Key.Key_Tab)
        focused = app.focusWidget()
        assert focused in buttons
        reached.add(focused)
        assert _top_edge_color(focused) == EEGLAB_FOCUS_BORDER
        assert [button for button in buttons if _top_edge_color(button) == EEGLAB_FOCUS_BORDER] == [focused]
    assert reached == set(buttons)
    QTest.mouseClick(widgets["first"], qt_core.Qt.MouseButton.LeftButton)
    assert [button for button in buttons if _top_edge_color(button) == EEGLAB_FOCUS_BORDER] == []
    QTest.keyClick(app.focusWidget(), qt_core.Qt.Key.Key_Tab)
    focused = app.focusWidget()
    assert _top_edge_color(focused) == EEGLAB_FOCUS_BORDER
    focused.setDown(True)
    assert _top_edge_color(focused) != EEGLAB_FOCUS_BORDER


def test_colour_button_looks_pressed_after_a_colour_is_picked(qt_dialogs):
    """The button's own style sheet wins over the dialog's, so it must carry the pressed look itself."""
    spec = DialogSpec(
        title="colour",
        controls=(
            ControlSpec(
                "pushbutton",
                tag="butmanual",
                callback=CallbackSpec(
                    "select_color",
                    params={"button": "butmanual", "eeg": {}, "field": "rejmanualcol", "default": [1.0, 0.6, 0.6]},
                ),
            ),
        ),
        geometry=((1,),),
        function_name="colour",
        eeglab_source="",
    )
    button = qt_dialogs.build(spec)["butmanual"]
    qt_dialogs.dialogs[-1].show()
    widgets = qt_dialogs.qt.QtWidgets
    qt_dialogs.qt.QtCore.QTimer.singleShot(0, lambda: widgets.QApplication.activeModalWidget().accept())
    button.click()
    beside_the_text = (4, button.height() // 2)
    picked = button.grab().toImage().pixelColor(*beside_the_text).name()
    assert picked == "#ff9999"
    button.setDown(True)
    assert button.grab().toImage().pixelColor(*beside_the_text).name() != picked


def test_every_pushbutton_style_sheet_has_a_pressed_state():
    """A style sheet that colors QPushButton turns off Qt's native button drawing, pressed look included."""
    package = Path(__file__).resolve().parents[1] / "src" / "eegprep"
    missing = [
        str(path.relative_to(package))
        for path in package.rglob("*.py")
        if path.relative_to(package).parts[0] != "eeglab"
        and re.search(r"QPushButton(#\w+)?\s*\{", text := path.read_text(encoding="utf-8"))
        and "eeglab_button_state_style" not in text
    ]
    assert missing == []


def test_no_widget_gets_a_bare_background_style_sheet():
    """A widget's own ``background: ...;`` without a selector also applies while a button is held down."""
    package = Path(__file__).resolve().parents[1] / "src" / "eegprep"
    bare = [
        f"{path.relative_to(package)}:{number}"
        for path in package.rglob("*.py")
        if path.relative_to(package).parts[0] != "eeglab"
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if re.search(r"setStyleSheet\(\s*f?[\"']\s*background", line)
    ]
    assert bare == []


@pytest.mark.parametrize("layout", ["supergui", "qt"])
def test_popupmenu_leaves_eeglab_left_text_gap(qt_dialogs, monkeypatch, layout):
    spec = DialogSpec(
        title="popup",
        controls=(
            ControlSpec("text", 'Spectral method ("specmode")', tag="label"),
            ControlSpec("popupmenu", "fft|psd", tag="specmode", value=1),
            ControlSpec("text", "Duration (seconds; blank = all)", tag="edit_label"),
            ControlSpec("edit", tag="duration"),
        ),
        geometry=((1, 0.5), (1, 0.5)),
        layout=layout,
        function_name="popup",
        eeglab_source="",
    )
    qt_widgets = qt_dialogs.qt.QtWidgets

    def build_and_measure():
        widgets = qt_dialogs.build(spec)
        dialog = qt_dialogs.dialogs[-1]
        dialog.show()
        qt_widgets.QApplication.processEvents()
        combo = widgets["specmode"]
        option = qt_widgets.QStyleOptionComboBox()
        combo.initStyleOption(option)
        edit_field = combo.style().subControlRect(
            qt_widgets.QStyle.ComplexControl.CC_ComboBox,
            option,
            qt_widgets.QStyle.SubControl.SC_ComboBoxEditField,
            combo,
        )
        rect = (combo.mapTo(dialog, combo.rect().topLeft()), combo.size())
        return edit_field.left(), rect, dialog.size()

    padded_left, padded_rect, padded_size = build_and_measure()
    assert padded_left == 1 + EEGLAB_COMBOBOX_PADDING_LEFT

    monkeypatch.setattr(qt_dialogs.qt, "EEGLAB_COMBOBOX_PADDING_LEFT", 0)
    unpadded_left, unpadded_rect, unpadded_size = build_and_measure()
    assert unpadded_left == 1
    assert padded_rect == unpadded_rect
    assert padded_size == unpadded_size
