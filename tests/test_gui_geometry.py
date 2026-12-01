"""Geometry of EEGLAB dialogs: EEGPrep places the same controls where MATLAB places them.

``tools/gui_geometry/cases`` holds the geometry and the uicontrol list that each EEGLAB pop function passes
to ``inputgui`` (recorded by ``matlab/record_geometry.m``). ``tools/gui_geometry/reference`` holds the pixel
position MATLAB R2025b gives every control on Linux (written by ``matlab/draw_geometry.m``).
"""

from __future__ import annotations

from dataclasses import replace
import json
import os
import sys
from pathlib import Path

import pytest

from eegprep.functions.guifunc.supergui import SuperguiControl, button_text, inputgui_layout
from eegprep.functions.popfunc.pop_adjustevents import pop_adjustevents
from eegprep.functions.popfunc.pop_copyset import pop_copyset
from eegprep.functions.popfunc.pop_rmdat import pop_rmdat
from eegprep.functions.popfunc.pop_mergeset import pop_mergeset
from eegprep.functions.popfunc.pop_editset import pop_editset
from eegprep.functions.popfunc.pop_autorej import pop_autorej_dialog_spec
from eegprep.functions.popfunc.pop_chanedit import pop_chanedit_dialog_spec
from eegprep.functions.popfunc.pop_comperp import pop_comperp
from eegprep.functions.popfunc.pop_editeventfield import pop_editeventfield_dialog_spec
from eegprep.functions.popfunc.pop_editeventvals import pop_editeventvals_dialog_spec
from eegprep.functions.popfunc.pop_eegfilt import pop_eegfilt
from eegprep.functions.popfunc.pop_eegthresh import pop_eegthresh_dialog_spec
from eegprep.functions.popfunc.pop_envtopo import pop_envtopo
from eegprep.functions.popfunc.pop_erpimage import pop_erpimage
from eegprep.functions.popfunc.pop_eventstat import pop_eventstat
from eegprep.functions.popfunc.pop_headplot import pop_headplot
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_newcrossf import pop_newcrossf
from eegprep.functions.popfunc.pop_newtimef import pop_newtimef
from eegprep.functions.popfunc.pop_plotdata import pop_plotdata
from eegprep.plugins.ICLabel.pop_viewprops import pop_viewprops_dialog_spec
from eegprep.plugins.ICLabel.pop_prop_extended import pop_prop_extended_dialog_spec
from eegprep.plugins.ICLabel.pop_icflag import pop_icflag_dialog_spec
from eegprep.functions.popfunc.pop_selectcomps import pop_selectcomps_dialog_spec
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.functions.popfunc.pop_interp import pop_interp
from eegprep.functions.popfunc.pop_rejcont import pop_rejcont
from eegprep.functions.popfunc.pop_rejchan import pop_rejchan
from eegprep.functions.popfunc.pop_epoch import pop_epoch
from eegprep.functions.popfunc.pop_rejtrend import pop_rejtrend
from eegprep.functions.popfunc.pop_jointprob import pop_jointprob
from eegprep.functions.popfunc.pop_rejkurt import pop_rejkurt
from eegprep.functions.popfunc.pop_plottopo import pop_plottopo_dialog_spec
from eegprep.functions.popfunc.pop_prop import pop_prop
from eegprep.functions.popfunc.pop_rejspec import pop_rejspec_dialog_spec
from eegprep.functions.popfunc.pop_reref import pop_reref_dialog_spec
from eegprep.functions.popfunc.pop_resample import pop_resample_dialog_spec
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase_dialog_spec
from eegprep.functions.popfunc.pop_runica import pop_runica, pop_runica_dialog_spec
from eegprep.functions.popfunc.pop_select import pop_select_dialog_spec
from eegprep.functions.popfunc.pop_selectevent import pop_selectevent_dialog_spec
from eegprep.functions.popfunc.pop_signalstat import pop_signalstat
from eegprep.functions.popfunc.pop_spectopo import pop_spectopo
from eegprep.functions.popfunc.pop_timtopo import pop_timtopo
from eegprep.functions.popfunc.pop_topoplot import pop_topoplot
from eegprep.plugins.dipfit.pop_dipfit_gridsearch import pop_dipfit_gridsearch_dialog_spec
from eegprep.plugins.dipfit.pop_dipfit_headmodel import pop_dipfit_headmodel_dialog_spec
from eegprep.plugins.dipfit.pop_dipplot import pop_dipplot_dialog_spec
from eegprep.plugins.dipfit.pop_multifit import pop_multifit_dialog_spec
from eegprep.plugins.dipfit.pop_dipfit_loreta import pop_dipfit_loreta_dialog_spec
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew
from eegprep.plugins.firfilt.pop_firma import pop_firma
from eegprep.plugins.firfilt.pop_firpm import pop_firpm
from eegprep.plugins.firfilt.pop_firpmord import pop_firpmord
from eegprep.plugins.firfilt.pop_firws import pop_firws_dialog_spec
from eegprep.plugins.firfilt.pop_firwsord import pop_firwsord
from eegprep.plugins.firfilt.pop_kaiserbeta import pop_kaiserbeta
from eegprep.plugins.ICLabel.pop_iclabel import pop_iclabel_dialog_spec
from eegprep.functions.guifunc.tf_cycle_calc_dialog import tf_cycle_calc_dialog_spec
from tools.gui_geometry.compare_positions import compare_case, matlab_rects
from tools.gui_geometry.draw_geometry import control_positions, dialog_spec

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "tools" / "gui_geometry"
# The dataset matlab/record_geometry.m gave the EEGLAB pop functions.
SAMPLE = ROOT / "sample_data" / "eeglab_data_epochs_ica.set"
# The dialog of each case as the EEGPrep pop function builds it for that dataset.
POP_DIALOGS = {
    "pop_dipfit_headmodel": lambda EEG: pop_dipfit_headmodel_dialog_spec(EEG, "single_subj_T1.nii"),
    "pop_dipplot": lambda EEG: pop_dipplot_dialog_spec(dict(EEG, dipfit={"mrifile": "standard_mri.mat"})),
    "pop_multifit": lambda EEG: pop_multifit_dialog_spec(EEG),
    "pop_dipfit_loreta": lambda EEG: pop_dipfit_loreta_dialog_spec(EEG),
    "pop_viewprops.labeled": lambda EEG: pop_viewprops_dialog_spec(
        dict(EEG, etc={"ic_classification": {"ICLabel": {}}}), 0
    ),
    "pop_viewprops.channel": lambda EEG: pop_viewprops_dialog_spec(EEG, 1),
    "pop_viewprops.epoched": lambda EEG: pop_viewprops_dialog_spec(EEG, 0),
    "pop_prop_extended.labeled": lambda EEG: pop_prop_extended_dialog_spec(
        dict(EEG, etc={"ic_classification": {"ICLabel": {}}}), 0
    ),
    "pop_prop_extended.component": lambda EEG: pop_prop_extended_dialog_spec(EEG, 0),
    "pop_prop_extended.epoched": lambda EEG: pop_prop_extended_dialog_spec(EEG, 1),
    "pop_icflag": lambda EEG: pop_icflag_dialog_spec(),
    "pop_selectcomps": lambda EEG: pop_selectcomps_dialog_spec(EEG),
    "tf_cycle_calc": lambda EEG: tf_cycle_calc_dialog_spec(),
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
    "pop_editeventvals": pop_editeventvals_dialog_spec,
}
PUBLIC_CALLS = {
    "pop_headplot": lambda eeg, renderer: pop_headplot(eeg, 1, renderer=renderer),
    "pop_comperp": lambda eeg, renderer: pop_comperp([eeg, eeg], 1, renderer=renderer),
    "pop_timtopo": lambda eeg, renderer: pop_timtopo(eeg, renderer=renderer),
    "pop_timtopo.continuous": lambda eeg, renderer: pop_timtopo(eeg, renderer=renderer),
    "pop_envtopo": lambda eeg, renderer: pop_envtopo(eeg, renderer=renderer),
    "pop_spectopo": lambda eeg, renderer: pop_spectopo(eeg, 1, renderer=renderer),
    "pop_spectopo.continuous": lambda eeg, renderer: pop_spectopo(eeg, 1, renderer=renderer),
    "pop_erpimage": lambda eeg, renderer: pop_erpimage(eeg, 1, renderer=renderer),
    "pop_newcrossf": lambda eeg, renderer: pop_newcrossf(eeg, 1, renderer=renderer),
    "pop_newcrossf.continuous": lambda eeg, renderer: pop_newcrossf(eeg, 1, renderer=renderer),
    "pop_newtimef": lambda eeg, renderer: pop_newtimef(eeg, 1, renderer=renderer),
    "pop_newtimef.continuous": lambda eeg, renderer: pop_newtimef(eeg, 1, renderer=renderer),
    "pop_plotdata": lambda eeg, renderer: pop_plotdata(eeg, 1, renderer=renderer),
    "pop_plotdata.component": lambda eeg, renderer: pop_plotdata(eeg, 0, renderer=renderer),
    "pop_plotdata.continuous": lambda eeg, renderer: pop_plotdata(eeg, 1, renderer=renderer),
    "pop_prop": lambda eeg, renderer: pop_prop(eeg, 1, renderer=renderer),
    "pop_prop.continuous": lambda eeg, renderer: pop_prop(eeg, 1, renderer=renderer),
    "pop_topoplot": lambda eeg, renderer: pop_topoplot(eeg, 1, renderer=renderer),
    "pop_topoplot.continuous": lambda eeg, renderer: pop_topoplot(eeg, 1, renderer=renderer),
    "pop_eventstat": lambda eeg, renderer: pop_eventstat(eeg, renderer=renderer),
    "pop_eventstat.continuous": lambda eeg, renderer: pop_eventstat(eeg, renderer=renderer),
    "pop_signalstat": lambda eeg, renderer: pop_signalstat(eeg, 1, renderer=renderer),
    "pop_signalstat.continuous": lambda eeg, renderer: pop_signalstat(eeg, 1, renderer=renderer),
    "pop_runica": lambda eeg, renderer: pop_runica(eeg, renderer=renderer, gui=True),
    "pop_runica.continuous": lambda eeg, renderer: pop_runica(eeg, renderer=renderer, gui=True),
    "pop_subcomp": pop_subcomp,
    "pop_interp.continuous": pop_interp,
    "pop_interp": pop_interp,
    "pop_rejcont.continuous": pop_rejcont,
    "pop_rejchan.continuous": pop_rejchan,
    "pop_rejchan": pop_rejchan,
    "pop_epoch.continuous": pop_epoch,
    "pop_epoch": pop_epoch,
    "pop_rejtrend": pop_rejtrend,
    "pop_rejtrend.ica": lambda eeg, renderer: pop_rejtrend(eeg, 0, renderer=renderer),
    "pop_jointprob": pop_jointprob,
    "pop_jointprob.ica": lambda eeg, renderer: pop_jointprob(eeg, 0, renderer=renderer),
    "pop_rejkurt": pop_rejkurt,
    "pop_rejkurt.ica": lambda eeg, renderer: pop_rejkurt(eeg, 0, renderer=renderer),
    "pop_editset": pop_editset,
    "pop_editset.continuous": pop_editset,
    "pop_mergeset.continuous": lambda eeg, renderer: pop_mergeset([eeg, eeg], renderer=renderer),
    "pop_rmdat": pop_rmdat,
    "pop_rmdat.continuous": pop_rmdat,
    "pop_copyset.continuous": lambda eeg, renderer: pop_copyset([eeg], 1, renderer=renderer),
    "pop_adjustevents.continuous": pop_adjustevents,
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
CASES = sorted(POP_DIALOGS.keys() | PUBLIC_CALLS.keys())
# uilist entries whose first value EEGPrep shows on purpose although EEGLAB leaves it empty:
# pop_chanedit.m line 347 tests a channel field named 'urchans', which never exists, so urchan starts empty;
# pop_editeventvals.m fills its four event fields after inputgui returns, with pop_editeventvals('goto', 0).
SHOWN_VALUES = {"pop_chanedit": {46}, "pop_editeventvals": {4, 8, 12, 16}}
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
    elif style == "pushbutton":
        text, value = button_text(text), None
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
    record = _record(name)
    if name == "pop_headplot":
        for control in record["uilist"]:
            if control and control[0:2] == ["style", "edit"] and control[control.index("string") + 1].endswith(".spl"):
                control[control.index("string") + 1] = str(SAMPLE.with_suffix(".spl"))
    recorded = dialog_spec(record)
    if name in PUBLIC_CALLS:
        capture = _CancelledDialog()
        eeg = pop_loadset(str(SAMPLE.with_name("eeglab_data.set"))) if name.endswith(".continuous") else sample_eeg
        args = () if name in {"pop_kaiserbeta", "pop_firpmord", "pop_firwsord"} else (eeg,)
        PUBLIC_CALLS[name](*args, renderer=capture)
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
    if name.split(".")[0] == "pop_runica":
        # EEGPrep ships a different fixed ICA backend set (adds AMICA and Picard, has no
        # acsobiro or "Executable runica" entries); compare only the shared entries.
        available, reference = described[1][1].split("|"), expected[1][1].split("|")
        common = set(available) & set(reference)
        assert [item for item in available if item in common] == [item for item in reference if item in common]
        assert available[0] == reference[0]
        expected[1] = (expected[1][0], described[1][1], *expected[1][2:])
    assert [row for index, row in enumerate(described) if index not in shown] == [
        row for index, row in enumerate(expected) if index not in shown
    ]
    for index in shown:
        assert described[index][:2] == expected[index][:2]


def test_headplot_without_spline_opens_a_notice_then_setup(sample_eeg):
    dialogs = []

    class Cancel:
        def run(self, spec, initial_values=None):
            dialogs.append(spec)

    pop_headplot(sample_eeg, 1, renderer=Cancel())
    assert [spec.function_name for spec in dialogs] == ["headplot_spline_notice", "pop_headplot"]
    assert dialogs[0].controls[-1].string == "Ok"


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
            apart = abs(matlab_edits[first] - matlab_edits[second])
            if apart < 0.5:
                # pop_newtimef.m has edit boxes 0.49 pixel apart: they can round to neighbouring pixels.
                assert abs(drawn_edits[first] - drawn_edits[second]) <= (0 if apart < 1e-6 else 1)


@pytest.mark.gui
def test_runica_width_follows_first_visible_algorithm_only(sample_eeg):
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    spec = pop_runica_dialog_spec(sample_eeg)
    control = next(item for item in spec.controls if item.style == "listbox")
    first, longer = control.string.split("|")[:2]

    def dialog_width(labels, selected=1):
        controls = tuple(
            replace(item, string="|".join(labels), value=selected) if item is control else item
            for item in spec.controls
        )
        _, dialog, _ = QtDialogRenderer().build_dialog(replace(spec, controls=controls), {})
        try:
            return dialog.width()
        finally:
            dialog.close()

    first_width = dialog_width([first])
    longer_width = dialog_width([longer])
    assert first_width < longer_width
    assert dialog_width([first, longer], selected=2) == first_width
    assert dialog_width([longer, first], selected=2) == longer_width
