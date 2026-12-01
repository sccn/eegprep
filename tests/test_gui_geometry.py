"""Geometry of EEGLAB dialogs: EEGPrep places the same controls where MATLAB places them.

``tools/gui_geometry/cases`` holds the geometry and the uicontrol list that each EEGLAB pop function passes
to ``inputgui`` (recorded by ``matlab/record_geometry.m``). ``tools/gui_geometry/reference`` holds the pixel
position MATLAB R2025b gives every control on Linux (written by ``matlab/draw_geometry.m``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys

import pytest

from eegprep.functions.guifunc.supergui import SuperguiControl, button_text, inputgui_layout
from eegprep.functions.popfunc.pop_export import pop_export
from eegprep.functions.popfunc.pop_importepoch import pop_importepoch
from eegprep.functions.popfunc.pop_importevent import pop_importevent
from eegprep.functions.popfunc.pop_importdata import pop_importdata
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.popfunc.pop_importerplab import pop_importerplab
from eegprep.functions.popfunc.pop_importpres import pop_importpres
from eegprep.functions.popfunc.pop_loadbv import pop_loadbv
from eegprep.functions.popfunc.pop_loadeeg import pop_loadeeg
from eegprep.functions.popfunc.pop_autorej import pop_autorej_dialog_spec
from eegprep.functions.popfunc.pop_chanedit import pop_chanedit_dialog_spec
from eegprep.functions.popfunc.pop_editeventfield import pop_editeventfield_dialog_spec
from eegprep.functions.popfunc.pop_eegfilt import pop_eegfilt
from eegprep.functions.popfunc.pop_eegthresh import pop_eegthresh_dialog_spec
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_plottopo import pop_plottopo_dialog_spec
from eegprep.functions.popfunc.pop_rejspec import pop_rejspec_dialog_spec
from eegprep.functions.popfunc.pop_reref import pop_reref_dialog_spec
from eegprep.functions.popfunc.pop_resample import pop_resample_dialog_spec
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase_dialog_spec
from eegprep.functions.popfunc.pop_select import pop_select_dialog_spec
from eegprep.functions.popfunc.pop_selectevent import pop_selectevent_dialog_spec
from eegprep.plugins.dipfit.pop_dipfit_gridsearch import pop_dipfit_gridsearch_dialog_spec
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew
from eegprep.plugins.firfilt.pop_firma import pop_firma
from eegprep.plugins.firfilt.pop_firpm import pop_firpm
from eegprep.plugins.firfilt.pop_firpmord import pop_firpmord
from eegprep.plugins.firfilt.pop_firwsord import pop_firwsord
from eegprep.plugins.firfilt.pop_kaiserbeta import pop_kaiserbeta
from eegprep.plugins.firfilt.pop_firws import pop_firws_dialog_spec
from eegprep.plugins.ICLabel.pop_iclabel import pop_iclabel_dialog_spec
from tools.gui_geometry.compare_positions import compare_case, matlab_rects
from tools.gui_geometry.draw_geometry import control_positions, dialog_spec

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "tools" / "gui_geometry"
# The dataset matlab/record_geometry.m gave the EEGLAB pop functions.
SAMPLE = ROOT / "sample_data" / "eeglab_data_epochs_ica.set"
# The dialog of each case as the EEGPrep pop function builds it for that dataset.
POP_DIALOGS = {
    "pop_resample": lambda EEG: pop_resample_dialog_spec(EEG["srate"]),
    "pop_rmbase": pop_rmbase_dialog_spec,
    "pop_reref": lambda EEG: pop_reref_dialog_spec("unknown"),
    "pop_autorej": pop_autorej_dialog_spec,
    "pop_eegthresh": lambda EEG: pop_eegthresh_dialog_spec(EEG, 1),
    "pop_rejspec": lambda EEG: pop_rejspec_dialog_spec(EEG, 1),
    "pop_plottopo": pop_plottopo_dialog_spec,
    "pop_firws": pop_firws_dialog_spec,
    "pop_dipfit_gridsearch": pop_dipfit_gridsearch_dialog_spec,
    "pop_iclabel": lambda EEG: pop_iclabel_dialog_spec(),
    "pop_select": pop_select_dialog_spec,
    "pop_editeventfield": pop_editeventfield_dialog_spec,
    "pop_selectevent": pop_selectevent_dialog_spec,
    "pop_chanedit": pop_chanedit_dialog_spec,
}
FILTER_CALLS = {
    "pop_eegfilt": pop_eegfilt,
    "pop_eegfilt.continuous": pop_eegfilt,
    "pop_eegfiltnew": pop_eegfiltnew,
    "pop_eegfiltnew.continuous": pop_eegfiltnew,
    "pop_firma": pop_firma,
    "pop_firma.continuous": pop_firma,
    "pop_firpm": pop_firpm,
    "pop_firpm.continuous": pop_firpm,
    "pop_kaiserbeta": pop_kaiserbeta,
    "pop_firwsord": pop_firwsord,
    "pop_firpmord": lambda renderer: pop_firpmord([0.76, 0.84], [1, 0], renderer=renderer),
}
CASES = sorted(POP_DIALOGS.keys() | FILTER_CALLS.keys())
# uilist entries whose first value EEGPrep shows on purpose although EEGLAB leaves it empty:
# pop_chanedit.m line 347 tests a channel field named 'urchans', which never exists, so urchan starts empty.
SHOWN_VALUES = {"pop_chanedit": {46}}
# Styles whose text supergui.m never reads for the figure width.
_NO_WIDTH_STYLES = {"edit", "pushbutton"}


class _CancelledDialog:
    def run(self, spec, initial_values=None):
        self.spec = spec


def _record(name: str) -> dict:
    return json.loads((GEOMETRY / "cases" / f"{name}.json").read_text())


def _reference(name: str) -> dict:
    return json.loads((GEOMETRY / "reference" / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def sample_eeg():
    return pop_loadset(str(SAMPLE))


FILE_DIALOG_CALLS = {
    "pop_importerplab": lambda eeg, renderer: pop_importerplab(eeg, renderer=renderer),
    "pop_chanevent": lambda eeg, renderer: pop_chanevent(eeg, renderer=renderer),
    "pop_importdata": lambda eeg, renderer: pop_importdata(renderer=renderer),
    "pop_importevent.continuous": lambda eeg, renderer: pop_importevent(eeg, renderer=renderer),
    "pop_importepoch.epoched": lambda eeg, renderer: pop_importepoch(eeg, renderer=renderer),
    "pop_importepoch.continuous": lambda eeg, renderer: pop_importepoch(eeg, renderer=renderer),
    "pop_export": lambda eeg, renderer: pop_export(eeg, renderer=renderer),
}


@pytest.mark.gui
@pytest.mark.skipif(sys.platform != "linux", reason="the reference is MATLAB on Linux")
@pytest.mark.parametrize("name", FILE_DIALOG_CALLS)
def test_public_file_dialog_matches_matlab_height(name, sample_eeg):
    """Open the public File menu form and compare its content height to the native MATLAB capture."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    capture = _CancelledDialog()
    eeg = pop_loadset(str(SAMPLE.with_name("eeglab_data.set"))) if name.endswith(".continuous") else sample_eeg
    FILE_DIALOG_CALLS[name](eeg, capture)
    _, dialog, widgets = QtDialogRenderer().build_dialog(capture.spec)
    try:
        assert dialog.height() == pytest.approx(_reference(name)["figure"]["height"], abs=1)
        if name == "pop_importdata":
            field = widgets["srate"]
            native_edits = [item for item in _reference(name)["controls"] if item["style"] == "edit"]
            assert field.height() == pytest.approx(native_edits[0]["position"][3], abs=1)
            assert field.contentsRect().height() >= field.fontMetrics().boundingRect(field.text()).height()
    finally:
        dialog.close()


@pytest.mark.gui
@pytest.mark.skipif(sys.platform != "linux", reason="the reference is MATLAB on Linux")
@pytest.mark.parametrize("name", ["pop_importpres", "pop_loadbv", "pop_loadeeg"])
def test_public_loader_settings(name, tmp_path, sample_eeg):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    capture = _CancelledDialog()
    if name == "pop_importpres":
        file = tmp_path / "events.log"
        file.write_text("Event Type\tCode\tTime\tDuration\n")
        pop_importpres(sample_eeg, str(file), gui=True, renderer=capture)
    elif name == "pop_loadbv":
        pop_loadbv(tmp_path / "data.vhdr", gui=True, renderer=capture)
    elif name == "pop_loadeeg":
        file = tmp_path / "data.eeg"
        file.touch()
        pop_loadeeg(file, gui=True, renderer=capture)
    _, dialog, widgets = QtDialogRenderer().build_dialog(capture.spec)
    try:
        if name == "pop_loadeeg":
            assert widgets["precision"].text() == "Auto"
        assert dialog.height() == pytest.approx(_reference(name)["figure"]["height"], abs=1)
    finally:
        dialog.close()


@pytest.mark.parametrize("name", CASES)
def test_layout_places_controls_where_matlab_does(name):
    """Given MATLAB's own text extents, the port returns MATLAB's figure size and control positions."""
    record, reference = _record(name), _reference(name)
    measured = iter(reference["controls"])
    controls = []
    for entry in record["uilist"]:
        if not entry:
            controls.append(SuperguiControl(None))
            continue
        control = next(measured)
        controls.append(
            SuperguiControl(
                control["style"], tuple(control["extent"][2:]), len(entry) > 2 and entry[2].lower() == "string"
            )
        )
    buttons = [SuperguiControl("pushbutton", tuple(control["extent"][2:])) for control in measured]
    help_button = buttons.pop(0) if record["helpcom"] else None

    layout = inputgui_layout(
        record["geometry"],
        controls,
        (help_button, *buttons),
        geomvert=record["geomvert"] or None,
        platform="linux",
    )

    # MATLAB rounds some figure heights to a whole pixel, and widens a narrow figure by a little more
    assert layout.height == pytest.approx(reference["figure"]["height"], abs=0.5)
    assert layout.width == pytest.approx(reference["figure"]["width"], abs=1.5)
    placed = [rect for rect in layout.rects if rect is not None]
    hidden_too = {**reference, "controls": [{**control, "visible": "on"} for control in reference["controls"]]}
    expected = [control["rect"] for control in matlab_rects(hidden_too)]
    assert len(placed) == len(expected)
    for rect, matlab in zip(placed, expected, strict=True):
        assert rect == pytest.approx(matlab, abs=1.0)


def _described(control) -> tuple:
    """What a dialog shows of one control and what supergui.m reads from it."""
    style = control.style.lower()
    if style == "spacer":
        return ("spacer",)
    text, value = control.string, control.value
    if style == "edit":
        text, value = "", "" if value is None else str(value)
    elif style == "checkbox":
        value = bool(value)
    elif style == "popupmenu":
        text, value = [item.strip() for item in text.split("|")], int(value or 1)
    else:
        value = None
    fit_width = control.fit_width or style in _NO_WIDTH_STYLES
    return (style, text, value, control.enabled, control.visible, control.font_weight or "normal", fit_width)


@pytest.mark.parametrize(
    ("label", "shown"),
    [
        ("type", "Type"),
        ("latency (ms)", "Latency (ms)"),
        ("xyz -> polar & sph.", "Xyz -> polar & sph."),
        ("OK", "Ok"),
        ("STATS", "STATS"),
        ("Opt. head center", "Opt. head center"),
        ("<<", "<<"),
        ("   Event latency  ", "   Event latency  "),
        ("x", "x"),
    ],
)
def test_button_text_is_uniformized_as_supergui_does(label, shown):
    assert button_text(label) == shown


@pytest.mark.parametrize("name", CASES)
def test_pop_dialog_has_the_geometry_eeglab_passes_to_inputgui(name, sample_eeg):
    recorded = dialog_spec(_record(name))
    if name in FILTER_CALLS:
        capture = _CancelledDialog()
        eeg = pop_loadset(str(SAMPLE.with_name("eeglab_data.set"))) if name.endswith(".continuous") else sample_eeg
        args = () if name in {"pop_kaiserbeta", "pop_firpmord", "pop_firwsord"} else (eeg,)
        FILTER_CALLS[name](*args, renderer=capture)
        spec = capture.spec
    else:
        spec = POP_DIALOGS[name](sample_eeg)

    assert spec.layout == "supergui"
    assert spec.title == recorded.title
    assert [[float(weight) for weight in row] for row in spec.geometry] == [list(row) for row in recorded.geometry]
    assert tuple(spec.geomvert or (1,) * len(spec.geometry)) == tuple(
        recorded.geomvert or (1,) * len(recorded.geometry)
    )
    assert bool(spec.help_text) == bool(recorded.help_text)
    shown = SHOWN_VALUES.get(name, set())
    described = [_described(control) for control in spec.controls]
    expected = [_described(control) for control in recorded.controls]
    assert [row for index, row in enumerate(described) if index not in shown] == [
        row for index, row in enumerate(expected) if index not in shown
    ]
    for index in shown:
        assert described[index][:2] == expected[index][:2]


@pytest.mark.gui
@pytest.mark.skipif(sys.platform != "linux", reason="the MATLAB reference positions were measured on Linux")
@pytest.mark.parametrize("name", CASES)
def test_drawn_dialog_has_matlab_rows_and_aligned_edit_boxes(name):
    """Rows, row heights and the vertical alignment of edit boxes do not depend on the font of the machine."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    reference = _reference(name)
    _app, dialog, _widgets = QtDialogRenderer().build_dialog(dialog_spec(_record(name)))
    try:
        drawn = {
            "name": name,
            "figure": {"width": dialog.width(), "height": dialog.height()},
            "controls": control_positions(dialog),
        }
    finally:
        dialog.close()
        dialog.deleteLater()

    difference = compare_case(reference, drawn)
    assert difference["same_controls"]
    assert abs(difference["height"]) <= 1
    assert difference["top"] <= 1
    # MATLAB serializes some 24-pixel controls as 24.000000000000014.
    assert round(difference["control_height"], 12) <= 1
    # edit boxes that start at the same position in MATLAB start at the same position here
    matlab_edits = [control["rect"][0] for control in matlab_rects(reference) if control["style"] == "edit"]
    drawn_edits = [control["rect"][0] for control in drawn["controls"] if control["style"] == "edit"]
    for first in range(len(matlab_edits)):
        for second in range(first):
            if abs(matlab_edits[first] - matlab_edits[second]) < 0.5:
                assert drawn_edits[first] == drawn_edits[second]
