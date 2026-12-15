"""Geometry of EEGLAB dialogs: EEGPrep places the same controls where MATLAB places them.

``tools/gui_geometry/cases`` holds the geometry and the uicontrol list that each EEGLAB pop function passes
to ``inputgui`` (recorded by ``matlab/record_geometry.m``). ``tools/gui_geometry/reference`` holds the pixel
position MATLAB R2025b gives every control on Linux (written by ``matlab/draw_geometry.m``).
"""

from __future__ import annotations

import copy
from dataclasses import replace
import json
import os
from pathlib import Path
import sys

import pytest

from eegprep.functions.guifunc.supergui import SuperguiControl, button_text, inputgui_layout
from eegprep.functions.guifunc.tf_cycle_calc_dialog import tf_cycle_calc_dialog_spec
from eegprep.functions.popfunc.pop_adjustevents import pop_adjustevents
from eegprep.functions.popfunc.pop_autorej import pop_autorej
from eegprep.functions.popfunc.pop_chanedit import pop_chanedit
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.popfunc.pop_comperp import pop_comperp
from eegprep.functions.popfunc.pop_comments import pop_comments_dialog_spec
from eegprep.functions.popfunc.pop_copyset import pop_copyset
from eegprep.functions.popfunc.pop_editeventfield import pop_editeventfield, pop_editeventfield_dialog_spec
from eegprep.functions.popfunc.pop_editeventvals import pop_editeventvals_dialog_spec
from eegprep.functions.popfunc.pop_editset import pop_editset
from eegprep.functions.popfunc.pop_eegfilt import pop_eegfilt
from eegprep.functions.popfunc.pop_eegplot import pop_eegplot_epoch_options
from eegprep.functions.popfunc.pop_eegthresh import pop_eegthresh
from eegprep.functions.popfunc.pop_envtopo import pop_envtopo
from eegprep.functions.popfunc.pop_epoch import pop_epoch
from eegprep.functions.popfunc.pop_erpimage import pop_erpimage
from eegprep.functions.popfunc.pop_eventstat import pop_eventstat
from eegprep.functions.popfunc.pop_export import pop_export
from eegprep.functions.popfunc.pop_headplot import pop_headplot
from eegprep.functions.popfunc.pop_importdata import pop_importdata
from eegprep.functions.popfunc.pop_importepoch import pop_importepoch
from eegprep.functions.popfunc.pop_importerplab import pop_importerplab
from eegprep.functions.popfunc.pop_importevent import pop_importevent
from eegprep.functions.popfunc.pop_importpres import pop_importpres
from eegprep.functions.popfunc.pop_interp import pop_interp
from eegprep.functions.popfunc.pop_jointprob import pop_jointprob
from eegprep.functions.popfunc.pop_loadbv import pop_loadbv
from eegprep.functions.popfunc.pop_loadeeg import pop_loadeeg
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_mergeset import pop_mergeset
from eegprep.functions.popfunc.pop_newcrossf import pop_newcrossf
from eegprep.functions.popfunc.pop_newtimef import pop_newtimef
from eegprep.functions.popfunc.pop_plotdata import pop_plotdata
from eegprep.functions.popfunc.pop_plottopo import pop_plottopo
from eegprep.functions.popfunc.pop_prop import pop_prop
from eegprep.functions.popfunc.pop_rejchan import pop_rejchan
from eegprep.functions.popfunc.pop_rejcont import pop_rejcont
from eegprep.functions.popfunc.pop_rejkurt import pop_rejkurt
from eegprep.functions.popfunc.pop_rejspec import pop_rejspec
from eegprep.functions.popfunc.pop_rejtrend import pop_rejtrend
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_resample import pop_resample
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase
from eegprep.functions.popfunc.pop_rmdat import pop_rmdat
from eegprep.functions.popfunc.pop_runica import pop_runica, pop_runica_dialog_spec
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_selectcomps import pop_selectcomps_dialog_spec
from eegprep.functions.popfunc.pop_selectevent import pop_selectevent
from eegprep.functions.popfunc.pop_signalstat import pop_signalstat
from eegprep.functions.popfunc.pop_spectopo import pop_spectopo
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.functions.popfunc.pop_timtopo import pop_timtopo
from eegprep.functions.popfunc.pop_topoplot import pop_topoplot
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import pop_clean_rawdata
from eegprep.plugins.dipfit.pop_dipfit_gridsearch import pop_dipfit_gridsearch
from eegprep.plugins.dipfit.pop_dipfit_headmodel import pop_dipfit_headmodel_dialog_spec
from eegprep.plugins.dipfit.pop_dipfit_loreta import pop_dipfit_loreta_dialog_spec
from eegprep.plugins.dipfit.pop_dipplot import pop_dipplot_dialog_spec
from eegprep.plugins.dipfit.pop_multifit import pop_multifit_dialog_spec
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew
from eegprep.plugins.firfilt.pop_firma import pop_firma
from eegprep.plugins.firfilt.pop_firpm import pop_firpm
from eegprep.plugins.firfilt.pop_firpmord import pop_firpmord
from eegprep.plugins.firfilt.pop_firws import pop_firws
from eegprep.plugins.firfilt.pop_firwsord import pop_firwsord
from eegprep.plugins.firfilt.pop_kaiserbeta import pop_kaiserbeta
from eegprep.plugins.ICLabel.pop_icflag import pop_icflag_dialog_spec
from eegprep.plugins.ICLabel.pop_iclabel import pop_iclabel
from eegprep.plugins.ICLabel.pop_prop_extended import pop_prop_extended_dialog_spec
from eegprep.plugins.ICLabel.pop_viewprops import pop_viewprops_dialog_spec
from tools.gui_geometry.compare_positions import compare_case, matlab_rects
from tools.gui_geometry.draw_geometry import control_positions, dialog_spec

ROOT = Path(__file__).resolve().parents[1]
GEOMETRY = ROOT / "tools" / "gui_geometry"
SAMPLE_DATA = ROOT / "sample_data"
SAMPLE = SAMPLE_DATA / "eeglab_data_epochs_ica.set"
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


# The dialog of each case as the EEGPrep dialog-spec helper builds it for the sample dataset.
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
    "pop_editeventvals": pop_editeventvals_dialog_spec,
}
# Each recorded case as the EEGPrep pop function opens it: the same call on the same data as the EEGLAB
# call of matlab/record_geometry.m.
PUBLIC_CALLS = {
    "pop_eegplot": lambda eeg, renderer: pop_eegplot_epoch_options(1, renderer=renderer),
    "pop_clean_rawdata.continuous": lambda eeg, renderer: pop_clean_rawdata(eeg, renderer=renderer),
    "pop_chanedit": pop_chanedit,
    "pop_editeventfield": pop_editeventfield,
    "pop_select": pop_select,
    "pop_selectevent": pop_selectevent,
    "pop_resample": pop_resample,
    "pop_resample.continuous": pop_resample,
    "pop_rmbase": pop_rmbase,
    "pop_rmbase.continuous": pop_rmbase,
    "pop_rmbase.multiple": lambda eeg, renderer: pop_rmbase([eeg, copy.deepcopy(eeg)], renderer=renderer),
    "pop_reref": pop_reref,
    "pop_reref.average": lambda eeg, renderer: pop_reref(_referenced(eeg, "average"), renderer=renderer),
    "pop_reref.continuous": pop_reref,
    "pop_autorej": pop_autorej,
    "pop_eegthresh": lambda eeg, renderer: pop_eegthresh(eeg, 1, renderer=renderer),
    "pop_eegthresh.ica": lambda eeg, renderer: pop_eegthresh(eeg, 0, renderer=renderer),
    "pop_rejspec": lambda eeg, renderer: pop_rejspec(eeg, 1, renderer=renderer),
    "pop_rejspec.ica": lambda eeg, renderer: pop_rejspec(eeg, 0, renderer=renderer),
    "pop_plottopo": pop_plottopo,
    "pop_plottopo.noname": lambda eeg, renderer: pop_plottopo(_with(eeg, setname=""), renderer=renderer),
    "pop_firws": pop_firws,
    "pop_firws.continuous": pop_firws,
    "pop_dipfit_gridsearch": lambda eeg, renderer: pop_dipfit_gridsearch(
        _with(eeg, dipfit=dict(_DIPFIT)), renderer=renderer
    ),
    "pop_dipfit_gridsearch.ctf": lambda eeg, renderer: pop_dipfit_gridsearch(
        _with(eeg, dipfit=dict(_DIPFIT, coordformat="CTF")), renderer=renderer
    ),
    "pop_iclabel": pop_iclabel,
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
    "pop_export": pop_export,
    "pop_importepoch.epoched": pop_importepoch,
    "pop_importepoch.continuous": pop_importepoch,
    "pop_importevent.continuous": pop_importevent,
    "pop_chanevent": pop_chanevent,
    "pop_importerplab": pop_importerplab,
}
# File menu forms whose height is compared with the native MATLAB capture, not their controls.
FILE_DIALOG_CALLS = {
    "pop_importdata": lambda eeg, renderer: pop_importdata(renderer=renderer),
}
# Forms a reader opens after its file is chosen: they need a file on disk to be opened.
LOADER_SETTINGS_CASES = ["pop_importpres", "pop_loadbv", "pop_loadeeg"]
ALL_CASES = sorted(POP_DIALOGS.keys() | PUBLIC_CALLS.keys())
# uilist entries whose first value EEGPrep shows on purpose although EEGLAB leaves it empty:
# pop_editeventvals.m fills its four event fields after inputgui returns, with pop_editeventvals('goto', 0).
SHOWN_VALUES = {"pop_editeventvals": {4, 8, 12, 16}}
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


@pytest.fixture(scope="module")
def sample_eeg(samples):
    return samples[0]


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
@pytest.mark.parametrize("name", LOADER_SETTINGS_CASES)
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
        assert dialog.height() == pytest.approx(_reference(name)["figure"]["height"], abs=1)
        if name == "pop_loadeeg":
            assert widgets["precision"].text() == "Auto"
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
    elif style == "pushbutton":
        shown["label"] = button_text(control.string)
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
        ("STATS\nparams", "STATS\nparams"),
        ("Opt. head center", "Opt. head center"),
        ("<<", "<<"),
        ("   Event latency  ", "   Event latency  "),
        ("x", "x"),
    ],
)
def test_button_text_is_uniformized_as_supergui_does(label, shown):
    assert button_text(label) == shown


def test_every_recorded_case_is_compared():
    assert POP_DIALOGS.keys().isdisjoint(PUBLIC_CALLS.keys())
    recorded = sorted(path.stem for path in (GEOMETRY / "cases").glob("*.json"))
    assert sorted([*ALL_CASES, *FILE_DIALOG_CALLS, *LOADER_SETTINGS_CASES]) == recorded


@pytest.mark.parametrize("name", ALL_CASES)
def test_pop_function_opens_the_dialog_eeglab_passes_to_inputgui(name, samples):
    """Rows, column shares, labels, default values and hidden controls are those of the EEGLAB function."""
    epochs, continuous = samples
    record = _record(name)
    if name == "pop_headplot":
        for control in record["uilist"]:
            if control and control[0:2] == ["style", "edit"] and control[control.index("string") + 1].endswith(".spl"):
                control[control.index("string") + 1] = str(SAMPLE_DATA / "eeglab_data_epochs_ica.spl")
    recorded = dialog_spec(record)
    opened = _CancelledDialog()
    if name in PUBLIC_CALLS:
        eeg = continuous if name.endswith(".continuous") else epochs
        args = () if name in {"pop_kaiserbeta", "pop_firpmord", "pop_firwsord"} else (eeg,)
        PUBLIC_CALLS[name](*args, renderer=opened)
        spec = opened.spec
    else:
        spec = POP_DIALOGS[name](epochs)

    assert spec.layout == "supergui"
    assert spec.title == recorded.title
    assert [[float(weight) for weight in row] for row in spec.geometry] == [list(row) for row in recorded.geometry]
    assert tuple(spec.geomvert or (1,) * len(spec.geometry)) == tuple(
        recorded.geomvert or (1,) * len(recorded.geometry)
    )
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
    if name.split(".")[0] == "pop_runica":
        # EEGPrep ships a different fixed ICA backend set (adds AMICA and Picard, has no
        # acsobiro or "Executable runica" entries); compare only the shared entries.
        available, reference = actual[1]["label"].split("|"), expected[1]["label"].split("|")
        common = set(available) & set(reference)
        assert [item for item in available if item in common] == [item for item in reference if item in common]
        assert available[0] == reference[0]
        expected[1]["label"] = actual[1]["label"]
    if name in {"pop_timtopo", "pop_timtopo.continuous"}:
        # pop_timtopo.m leaves time range and title empty until Ok. EEGPrep shows them on open.
        expected[1]["text"] = "-1000 1992.1875" if name == "pop_timtopo" else "0 238304.6875"
        expected[7]["text"] = f"ERP data and scalp maps of {eeg['setname']}"
    for index in SHOWN_VALUES.get(name, set()):
        expected[index]["text"] = actual[index]["text"]
    if name == "pop_erpimage":
        # pop_erpimage.m passes 'tooltipstring', which EEGPrep ports as ControlSpec.tooltip.
        for index, entry in enumerate(record["uilist"]):
            if any(str(key).lower() == "tooltipstring" for key in entry[::2]):
                expected[index]["has_tooltip"] = True
    if name == "pop_editeventfield":
        # EEGPrep also shows each field description on hover.
        for index, control in enumerate(spec.controls):
            if control.style == "pushbutton" and control.tooltip:
                assert control.tooltip.splitlines()[0].strip() == control.string.strip()
                expected[index]["has_tooltip"] = True
    assert actual == expected


def test_headplot_without_spline_opens_a_notice_then_setup(samples):
    dialogs = []

    class Cancel:
        def run(self, spec, initial_values=None):
            dialogs.append(spec)

    pop_headplot(samples[0], 1, renderer=Cancel())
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
def test_runica_width_follows_first_visible_algorithm_only(samples):
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    spec = pop_runica_dialog_spec(samples[0])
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
    # The two labels only have to give different widths. Which one is wider depends on the font: with the
    # wide fallback font of a machine without fonts, supergui.m leaves the longer label out of the width.
    assert first_width != longer_width
    assert dialog_width([first, longer], selected=2) == first_width
    assert dialog_width([longer, first], selected=2) == longer_width


@pytest.mark.gui
@pytest.mark.skipif(sys.platform != "linux", reason="the MATLAB text extents were measured on Linux")
def test_text_extent_leaves_out_the_last_space_as_matlab_does():
    """MATLAB's Extent of a label that ends with a space is the Extent of the label without that space."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6 import QtWidgets

    from eegprep.functions.guifunc.qt import QtDialogRenderer, _text_extent

    matlab = {
        control["string"]: control["extent"][2]
        for control in _reference("pop_chanevent")["controls"]
        if control["style"] == "text"
    }
    _app, dialog, _widgets = QtDialogRenderer().build_dialog(dialog_spec(_record("pop_chanevent")))
    try:
        labels = [label for label in dialog.findChildren(QtWidgets.QLabel) if label.text().endswith(" ")]
        assert [label.text() for label in labels] == [
            "Delete event channel(s)? ",
            "Delete old events if any? ",
            "All events of same type? ",
        ]
        for label in labels:
            assert _text_extent(label)[0] == pytest.approx(matlab[label.text()], abs=1.5), label.text()
    finally:
        dialog.close()
        dialog.deleteLater()


def test_layout_refuses_controls_whose_texts_have_no_height():
    """A font that measures no text height gives the figure no height: the layout says so instead of dividing by it."""
    controls = [SuperguiControl("text", (60.0, 0.0)), SuperguiControl("edit", (5.0, 0.0))]
    with pytest.raises(ValueError, match=r"supergui_layout: .*text heights 1 \(text\): 0, 2 \(edit\): 0"):
        inputgui_layout([[1, 1]], controls, None, skipline=False)


def _comments_editor(qt_dialogs, spec):
    return qt_dialogs.build(pop_comments_dialog_spec("Dataset notes", "Initial text"))["comments"]


def _small_button_supergui(qt_dialogs, spec):
    return qt_dialogs.build(replace(spec, extra_stylesheet="QDialog QPushButton { font-size: 10px; }"))[
        "description_type"
    ]


@pytest.mark.gui
@pytest.mark.parametrize("deleted_window", [_comments_editor, _small_button_supergui])
def test_dialog_built_after_a_deleted_window_is_styled_by_its_own_style_sheet(qt_dialogs, samples, deleted_window):
    """A new dialog can take the address of a window just deleted; its texts keep the size its style sheet gives."""
    shiboken6 = pytest.importorskip("shiboken6")

    spec = pop_editeventfield_dialog_spec(samples[1])
    qt_dialogs.build(spec)
    height = qt_dialogs.dialogs[-1].height()
    reused = False
    for _ in range(5):
        child = deleted_window(qt_dialogs, spec)
        # Styling a child is what puts the style sheet of its window into Qt's cache.
        child.ensurePolished()
        window = child.window()
        address = shiboken6.getCppPointer(window)[0]
        qt_dialogs.dialogs.remove(window)
        shiboken6.delete(window)
        widgets = qt_dialogs.build(spec)
        reused |= shiboken6.getCppPointer(qt_dialogs.dialogs[-1])[0] == address
        assert widgets["description_type"].font().pixelSize() == 16
        assert qt_dialogs.dialogs[-1].height() == height
    if not reused:
        pytest.skip("no new dialog was allocated at the address of the deleted window")
