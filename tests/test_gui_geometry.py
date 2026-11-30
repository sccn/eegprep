"""Geometry of ten EEGLAB dialogs: EEGPrep places the same controls where MATLAB places them.

``tools/gui_geometry/cases`` holds the geometry and the uicontrol list that each EEGLAB pop function passes
to ``inputgui`` (recorded by ``matlab/record_geometry.m``). ``tools/gui_geometry/reference`` holds the pixel
position MATLAB R2025b gives every control on Linux (written by ``matlab/draw_geometry.m``).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys

import pytest

from eegprep.functions.guifunc.supergui import SuperguiControl, button_text, inputgui_layout
from eegprep.functions.popfunc.pop_autorej import pop_autorej
from eegprep.functions.popfunc.pop_eegthresh import pop_eegthresh
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_plottopo import pop_plottopo
from eegprep.functions.popfunc.pop_rejspec import pop_rejspec
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_resample import pop_resample
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase
from eegprep.functions.popfunc.pop_chanedit import pop_chanedit
from eegprep.functions.popfunc.pop_editeventfield import pop_editeventfield
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_selectevent import pop_selectevent
from eegprep.plugins.dipfit.pop_dipfit_gridsearch import pop_dipfit_gridsearch
from eegprep.plugins.firfilt.pop_firws import pop_firws
from eegprep.plugins.ICLabel.pop_iclabel import pop_iclabel
from tools.gui_geometry.compare_positions import compare_case, matlab_rects
from tools.gui_geometry.draw_geometry import control_positions, dialog_spec

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "tools" / "gui_geometry"
SAMPLE_DATA = ROOT / "sample_data"
CASES = sorted(path.stem for path in (GEOMETRY / "reference").glob("*.json"))
# The head model matlab/record_geometry.m gives the dipole fit, which only reads its coordinate format.
_DIPFIT = {"hdmfile": "standard_vol.mat", "coordformat": "MNI"}


def _with(EEG: dict, **fields) -> dict:
    return {**copy.deepcopy(EEG), **fields}


def _referenced(EEG: dict, reference: str) -> dict:
    EEG = copy.deepcopy(EEG)
    for channel in EEG["chanlocs"]:
        channel["ref"] = reference
    return EEG


# Each recorded case as the EEGPrep pop function opens it: the same call on the same data as the EEGLAB
# call of matlab/record_geometry.m. ``epochs`` is the epoched sample with ICA, ``continuous`` the other one.
POP_CALLS = {
    "pop_chanedit": lambda epochs, continuous, renderer: pop_chanedit(epochs, renderer=renderer),
    "pop_editeventfield": lambda epochs, continuous, renderer: pop_editeventfield(epochs, renderer=renderer),
    "pop_select": lambda epochs, continuous, renderer: pop_select(epochs, renderer=renderer),
    "pop_selectevent": lambda epochs, continuous, renderer: pop_selectevent(epochs, renderer=renderer),
    "pop_resample": lambda epochs, continuous, renderer: pop_resample(epochs, renderer=renderer),
    "pop_resample.continuous": lambda epochs, continuous, renderer: pop_resample(continuous, renderer=renderer),
    "pop_rmbase": lambda epochs, continuous, renderer: pop_rmbase(epochs, renderer=renderer),
    "pop_rmbase.continuous": lambda epochs, continuous, renderer: pop_rmbase(continuous, renderer=renderer),
    "pop_rmbase.multiple": lambda epochs, continuous, renderer: pop_rmbase(
        [epochs, copy.deepcopy(epochs)], renderer=renderer
    ),
    "pop_reref": lambda epochs, continuous, renderer: pop_reref(epochs, renderer=renderer),
    "pop_reref.average": lambda epochs, continuous, renderer: pop_reref(
        _referenced(epochs, "average"), renderer=renderer
    ),
    "pop_reref.continuous": lambda epochs, continuous, renderer: pop_reref(continuous, renderer=renderer),
    "pop_autorej": lambda epochs, continuous, renderer: pop_autorej(epochs, renderer=renderer),
    "pop_eegthresh": lambda epochs, continuous, renderer: pop_eegthresh(epochs, 1, renderer=renderer),
    "pop_eegthresh.ica": lambda epochs, continuous, renderer: pop_eegthresh(epochs, 0, renderer=renderer),
    "pop_rejspec": lambda epochs, continuous, renderer: pop_rejspec(epochs, 1, renderer=renderer),
    "pop_rejspec.ica": lambda epochs, continuous, renderer: pop_rejspec(epochs, 0, renderer=renderer),
    "pop_plottopo": lambda epochs, continuous, renderer: pop_plottopo(epochs, renderer=renderer),
    "pop_plottopo.noname": lambda epochs, continuous, renderer: pop_plottopo(
        _with(epochs, setname=""), renderer=renderer
    ),
    "pop_firws": lambda epochs, continuous, renderer: pop_firws(epochs, renderer=renderer),
    "pop_firws.continuous": lambda epochs, continuous, renderer: pop_firws(continuous, renderer=renderer),
    "pop_dipfit_gridsearch": lambda epochs, continuous, renderer: pop_dipfit_gridsearch(
        _with(epochs, dipfit=dict(_DIPFIT)), renderer=renderer
    ),
    "pop_dipfit_gridsearch.ctf": lambda epochs, continuous, renderer: pop_dipfit_gridsearch(
        _with(epochs, dipfit=dict(_DIPFIT, coordformat="CTF")), renderer=renderer
    ),
    "pop_iclabel": lambda epochs, continuous, renderer: pop_iclabel(epochs, renderer=renderer),
}
# Styles whose text supergui.m never reads for the figure width.
_NO_WIDTH_STYLES = {"edit", "pushbutton"}


class _CancelledDialog:
    """Renderer that keeps the dialog a pop function opens, with its initial values, and cancels it."""

    def __init__(self) -> None:
        self.spec = None
        self.initial_values: dict = {}

    def run(self, spec, initial_values=None):
        self.spec, self.initial_values = spec, dict(initial_values or {})


def _record(name: str) -> dict:
    return json.loads((GEOMETRY / "cases" / f"{name}.json").read_text())


def _reference(name: str) -> dict:
    return json.loads((GEOMETRY / "reference" / f"{name}.json").read_text())


@pytest.fixture(scope="module")
def samples():
    return (
        pop_loadset(str(SAMPLE_DATA / "eeglab_data_epochs_ica.set")),
        pop_loadset(str(SAMPLE_DATA / "eeglab_data.set")),
    )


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
        controls.append(SuperguiControl(control["style"], tuple(control["extent"][2:]), entry[2].lower() == "string"))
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


def _described(control, initial_values=()) -> dict:
    """What a dialog shows of one control and what supergui.m reads from it."""
    style = control.style.lower()
    if style == "spacer":
        return {"style": style}
    value = dict(initial_values).get(control.tag, control.value)
    shown = {
        "style": style,
        "enabled": control.enabled,
        "visible": control.visible,
        "bold": (control.font_weight or "normal") == "bold",
        "has_tooltip": bool(control.tooltip),
        "fit_width": control.fit_width or style in _NO_WIDTH_STYLES,
    }
    if style == "edit":
        shown.update(text="" if value is None else str(value), alignment=control.horizontal_alignment)
    elif style == "popupmenu":
        shown.update(items=[item.strip() for item in control.string.split("|")], selected=int(value or 1))
    else:
        shown["label"] = control.string
        if style == "checkbox":
            shown["checked"] = bool(value)
    return shown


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


def test_every_recorded_case_is_compared():
    assert sorted(POP_CALLS) == sorted(path.stem for path in (GEOMETRY / "cases").glob("*.json"))


@pytest.mark.parametrize("name", sorted(POP_CALLS))
def test_pop_function_opens_the_dialog_eeglab_passes_to_inputgui(name, samples):
    """Rows, column shares, labels, default values and hidden controls are those of the EEGLAB function."""
    recorded = dialog_spec(_record(name))
    opened = _CancelledDialog()
    POP_CALLS[name](*samples, opened)
    spec = opened.spec

    assert spec.layout == "supergui"
    assert spec.title == recorded.title
    assert [[float(weight) for weight in row] for row in spec.geometry] == [list(row) for row in recorded.geometry]
    assert set(spec.geomvert or (1,)) == set(recorded.geomvert or (1,)) == {1}
    assert bool(spec.help_text and spec.show_help_button) == bool(recorded.help_text)
    assert (spec.borders, spec.spacing, spec.minwidth, spec.skipline, spec.addbuttons) == (
        recorded.borders,
        recorded.spacing,
        recorded.minwidth,
        recorded.skipline,
        recorded.addbuttons,
    )
    assert (spec.ok_label, spec.cancel_label, spec.help_label) == ("Ok", "Cancel", "Help")
    actual = [_described(control, opened.initial_values) for control in spec.controls]
    expected = [_described(control) for control in recorded.controls]
    if name == "pop_chanedit":
        # MATLAB checks the nonexistent 'urchans' field. EEGPrep shows the original channel index.
        expected[46]["text"] = "1"
    if name == "pop_editeventfield":
        # EEGPrep also shows each field description on hover.
        for index, control in enumerate(spec.controls):
            if control.style == "pushbutton" and control.tooltip:
                assert control.tooltip.splitlines()[0].strip() == control.string.strip()
                expected[index]["has_tooltip"] = True
    assert actual == expected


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
    assert difference["control_height"] <= 1
    # edit boxes that start at the same position in MATLAB start at the same position here
    matlab_edits = [control["rect"][0] for control in matlab_rects(reference) if control["style"] == "edit"]
    drawn_edits = [control["rect"][0] for control in drawn["controls"] if control["style"] == "edit"]
    for first in range(len(matlab_edits)):
        for second in range(first):
            if abs(matlab_edits[first] - matlab_edits[second]) < 0.5:
                assert drawn_edits[first] == drawn_edits[second]
