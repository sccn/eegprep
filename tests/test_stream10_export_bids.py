"""Regression tests for release-readiness stream 10 (export and BIDS)."""

from __future__ import annotations

import csv
import json
import os
import sys
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyedflib
import pytest

from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace, _console_python_command
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_export import pop_export, pop_export_dialog_spec
from eegprep.functions.popfunc.pop_expevents import pop_expevents
from eegprep.functions.popfunc.pop_expica import pop_expica
from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_writeeeg import pop_writeeeg, pop_writeeeg_dialog_spec
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files
from eegprep.plugins.EEG_BIDS.bids_tools import (
    pop_eventinfo,
    pop_eventinfo_dialog_spec,
    pop_participantinfo,
    pop_participantinfo_dialog_spec,
    pop_taskinfo,
    pop_taskinfo_dialog_spec,
    validate_bids,
)
from eegprep.plugins.EEG_BIDS.pop_exportbids import (
    _electrode_basename,
    pop_exportbids,
    pop_exportbids_dialog_spec,
)
from eegprep.plugins.EEG_BIDS.pop_importbids import pop_importbids, pop_importbids_dialog_spec
from tests.eeglab_tests.backend import skip_without_matlab_plugin
from tests.fixtures import SAMPLE_DATASET_PATH


class _Renderer:
    def __init__(self, values):
        self.values = values

    def run(self, spec, initial_values=None):
        return None if self.values is None else dict(self.values)


def _eeg(*, pnts=8, srate=100.0, trials=1, events=None, data=None):
    eeg = eeg_emptyset()
    if data is None:
        data = np.arange(2 * pnts * trials, dtype=float).reshape(2, pnts, trials)
        if trials == 1:
            data = data[:, :, 0]
    eeg.update(
        {
            "setname": "stream10",
            "subject": "01",
            "nbchan": int(np.asarray(data).shape[0]),
            "pnts": pnts,
            "trials": trials,
            "srate": srate,
            "xmin": 0.0,
            "xmax": (pnts - 1) / srate,
            "data": data,
            "chanlocs": [{"labels": "Fz", "X": 0.1, "Y": 0.2, "Z": 0.3}, {"labels": "Cz"}],
            "event": events or [],
            "ref": "common",
        }
    )
    return eeg


def _participant_ids(root: Path) -> list[str]:
    with (root / "participants.tsv").open(encoding="utf-8", newline="") as stream:
        return [row["participant_id"] for row in csv.DictReader(stream, delimiter="\t")]


def _bids_snapshot(root: Path) -> dict[str, object]:
    snapshot: dict[str, object] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root).as_posix()
        if path.suffix == ".set":
            loaded = pop_loadset(path)
            snapshot[rel] = {
                "data": np.asarray(loaded["data"]).tolist(),
                "subject": loaded.get("subject"),
                "srate": float(loaded.get("srate") or 0),
            }
        elif path.suffix == ".fdt":
            snapshot[rel] = path.stat().st_size
        else:
            snapshot[rel] = path.read_text(encoding="utf-8")
    return snapshot


def _matlab_eeg(**overrides):
    pnts = float(overrides.get("pnts", 200.0))
    srate = float(overrides.get("srate", 100.0))
    data = overrides.get("data", np.zeros((1, int(pnts))))
    eeg = {
        "setname": "stream10",
        "filename": "",
        "filepath": "",
        "subject": "",
        "group": "",
        "condition": "",
        "session": np.empty((0, 0)),
        "comments": "",
        "nbchan": float(np.shape(data)[0]),
        "trials": 1.0,
        "pnts": pnts,
        "srate": srate,
        "xmin": 0.0,
        "xmax": 0.0 if srate == 0.0 else (pnts - 1) / srate,
        "data": data,
        "icaact": np.empty((0, 0)),
        "icawinv": np.empty((0, 0)),
        "icasphere": np.empty((0, 0)),
        "icaweights": np.empty((0, 0)),
        "icachansind": np.empty((1, 0)),
        "chanlocs": np.empty((0,), dtype=[("labels", object)]),
        "urchanlocs": np.empty((0,), dtype=[("labels", object)]),
        "chaninfo": np.array([("",)], dtype=[("filename", object)]),
        "ref": "common",
        "event": np.empty((0,), dtype=[("type", object), ("latency", float), ("urevent", float)]),
        "urevent": np.empty((0,), dtype=[("type", object), ("latency", float)]),
        "eventdescription": np.empty((1, 0), dtype=object),
        "epoch": np.empty((0, 0)),
        "epochdescription": np.empty((1, 0), dtype=object),
        "history": "",
        "saved": "no",
        "etc": np.array([("",)], dtype=[("description", object)]),
    }
    eeg.update(overrides)
    return eeg


def _lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_pop_export_dialog_matches_eeglab_defaults_and_decimal_places(tmp_path):
    spec = pop_export_dialog_spec()
    controls = controls_by_tag(spec)
    labels = [control.string for control in spec.controls]

    assert spec.title == "Export data - pop_export()"
    assert "Number of significant digits to output:" in labels
    assert controls["precision"].value == "4"
    assert controls["transpose"].value is True
    assert controls["timeunit"].value == "1E-3"
    assert controls["time"].value is True

    eeg = _eeg(data=np.array([[1.23456789, -2.5], [0.0, 1.0]]))
    eeg["pnts"] = 2
    dialog_file = tmp_path / "dialog.txt"
    command = pop_export(
        eeg,
        renderer=_Renderer(
            {
                "filename": str(dialog_file),
                "ica": False,
                "erp": False,
                "transpose": True,
                "elec": True,
                "separator": False,
                "time": False,
                "timeunit": "1E-3",
                "precision": "4",
                "expr": "",
            }
        ),
    )
    assert _lines(dialog_file)[0] == "Fz\tCz"
    assert _lines(dialog_file)[1] == "1.2346\t0.0000"
    assert "'precision', 4" in command
    assert "'transpose', 'on'" in command

    direct_eeg = _eeg(data=np.array([[1.23456789, -2.5]]))
    direct_eeg["pnts"] = 2
    direct = tmp_path / "direct.txt"
    pop_export(direct_eeg, direct, "precision", 7, "time", "off", "elec", "off", "transpose", "off")
    assert _lines(direct) == ["1.2345679\t-2.5000000"]

    spaced = tmp_path / "rows.txt"
    pop_export(direct_eeg, spaced, "precision", 7, "transpose", "off", "time", "on", "elec", "on")
    assert _lines(spaced)[0].startswith(" Time\t")


def test_pop_export_rejects_a_blank_file_name_and_a_bad_time_unit(tmp_path):
    eeg = _eeg()
    with pytest.raises(ValueError, match="pop_export: File name required"):
        pop_export(
            eeg,
            renderer=_Renderer({"filename": "", "precision": "7", "timeunit": "1E-3", "elec": True, "time": True}),
        )
    with pytest.raises(ValueError, match="pop_export: time unit 'abc'"):
        pop_export(eeg, tmp_path / "ignored.txt", "timeunit", "abc")


def test_pop_export_ica_header_uses_component_numbers(tmp_path):
    eeg = _eeg(data=np.array([[1.0, 2.0], [3.0, 4.0]]))
    eeg["pnts"] = 2
    eeg["icaweights"] = np.eye(2)
    eeg["icasphere"] = np.eye(2)
    eeg["icaact"] = np.array([[0.25, 0.5], [0.75, 1.25]])
    path = tmp_path / "ica.txt"
    pop_export(eeg, path, "ica", "on", "transpose", "on", "time", "off", "elec", "on", "precision", 1)
    assert _lines(path)[0] == "1\t2"


def test_pop_expica_writes_save_ascii_width(tmp_path):
    eeg = _eeg()
    eeg["icaweights"] = np.array([[1.0, -0.5], [0.25, 2.0]])
    eeg["icasphere"] = np.eye(2)
    eeg["icawinv"] = np.array([[3.0], [4.0]])
    weights = tmp_path / "weights.txt"
    inverse = tmp_path / "inverse.txt"
    pop_expica(eeg, "weights", weights)
    pop_expica(eeg, "inv", inverse)
    text = weights.read_text(encoding="utf-8")
    assert "\t" not in text
    assert text.splitlines()[0] == f"{1.0:16.7e}{-0.5:16.7e}"
    assert inverse.read_text(encoding="utf-8").splitlines() == [f"{3.0:16.7e}", f"{4.0:16.7e}"]
    with pytest.raises(ValueError, match="pop_expica: matrix must be"):
        pop_expica(eeg, "nope", weights)


def test_pop_expevents_matches_eeg_eventtable_columns(tmp_path):
    eeg = _eeg(
        events=[
            {"type": "square", "latency": 11.0, "urevent": 0, "position": 3},
            {"type": "rt", "latency": 20.0, "urevent": 1},
        ]
    )
    path = tmp_path / "events.txt"
    command = pop_expevents(eeg, path)
    rows = list(csv.reader(path.open(encoding="utf-8"), delimiter="\t"))
    assert rows[0] == ["number", "type", "latency", "urevent", "position"]
    assert "duration" not in rows[0]
    assert rows[1][0] == "1.000000"
    assert rows[1][rows[0].index("urevent")] == "1.000000"
    assert rows[2][rows[0].index("position")] == ""
    assert "'samples'" in command

    seconds = tmp_path / "seconds.txt"
    pop_expevents(eeg, seconds, "seconds")
    second_rows = list(csv.reader(seconds.open(encoding="utf-8"), delimiter="\t"))
    latency = float(second_rows[1][second_rows[0].index("latency")])
    assert latency == pytest.approx(11.0 / eeg["srate"])
    with pytest.raises(ValueError, match="pop_expevents: unit must be"):
        pop_expevents(eeg, path, "ms")


def test_pop_writeeeg_keeps_every_sample_and_annotation(tmp_path):
    srate = 200.0
    pnts = 2112
    rng = np.random.default_rng(0)
    data = rng.normal(0, 20, size=(4, pnts))
    events = [
        {"type": f"e{index}", "latency": float(latency), "duration": 0.0}
        for index, latency in enumerate(np.linspace(1, pnts, 17))
    ]
    eeg = _eeg(pnts=pnts, srate=srate, data=data, events=events)
    eeg["chanlocs"] = [{"labels": f"C{index}"} for index in range(4)]
    eeg["nbchan"] = 4
    path = tmp_path / "recording.edf"
    command = pop_writeeeg(eeg, path, "TYPE", "EDF")

    reader = pyedflib.EdfReader(str(path))
    try:
        assert reader.getNSamples()[0] == pnts
        assert reader.file_duration == pytest.approx(pnts / srate)
        onsets, _durations, texts = reader.readAnnotations()
        quantum = (reader.getPhysicalMaximum(0) - reader.getPhysicalMinimum(0)) / (
            reader.getDigitalMaximum(0) - reader.getDigitalMinimum(0)
        )
        restored = reader.readSignal(0)
    finally:
        reader.close()
    assert len(onsets) == 17
    assert list(texts)[0] == "e0"
    assert list(texts)[-1] == "e16"
    assert np.max(np.abs(restored - data[0])) <= quantum
    assert command == f"pop_writeeeg(EEG, '{path.as_posix()}', 'TYPE', 'EDF');"
    assert not command.startswith("LASTCOM")


def test_pop_writeeeg_dialog_selects_filename_then_format(tmp_path, monkeypatch):
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    from importlib import import_module

    module = import_module("eegprep.functions.popfunc.pop_writeeeg")
    written = tmp_path / "epochs.edf"
    answers = iter(("No", "Yes", "Yes", "Yes"))
    filenames = iter(("", str(written), str(written)))
    monkeypatch.setattr(module, "questdlg2", lambda *_: next(answers))
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *args, **kwargs: (next(filenames), ""))

    epoched = _eeg(trials=2, pnts=10)
    assert pop_writeeeg(epoched, renderer=_Renderer(None)) == ""
    assert pop_writeeeg(epoched, renderer=_Renderer(None)) == ""
    assert pop_writeeeg(epoched, renderer=_Renderer(None)) == ""
    assert not written.exists()
    spec = pop_writeeeg_dialog_spec()
    assert spec.help_text == "pop_writeeeg"
    assert [control.style for control in spec.controls] == ["text", "listbox"]
    assert controls_by_tag(spec)["format"].string == "EDF|GDF|BDF"
    assert pop_writeeeg(epoched, renderer=_Renderer({"format": 1})) == (
        f"pop_writeeeg(EEG, '{written.as_posix()}', 'TYPE', 'EDF');"
    )
    reader = pyedflib.EdfReader(str(written))
    try:
        assert reader.getNSamples()[0] == 20
        quantum = (reader.getPhysicalMaximum(0) - reader.getPhysicalMinimum(0)) / (
            reader.getDigitalMaximum(0) - reader.getDigitalMinimum(0)
        )
        restored = reader.readSignal(0)
    finally:
        reader.close()
    # EEGLAB writes EEG.data(:,:), one epoch after the other
    assert np.max(np.abs(restored - epoched["data"][0].ravel(order="F"))) <= quantum


def test_pop_writeeeg_edf_record_duration_at_256_hz(tmp_path):
    srate = 256.0
    pnts = 1000
    data = np.linspace(-50.0, 50.0, pnts, dtype=float).reshape(1, pnts)
    eeg = _eeg(pnts=pnts, srate=srate, data=data)
    eeg["nbchan"] = 1
    eeg["chanlocs"] = [{"labels": "Fz"}]
    path = tmp_path / "fractional.edf"
    pop_writeeeg(eeg, path)
    reader = pyedflib.EdfReader(str(path))
    try:
        record_samples = int(reader.samples_in_datarecord(0))
        duration = float(reader.datarecord_duration)
        assert reader.getNSamples()[0] == pnts
        assert pnts % record_samples == 0
        assert duration == pytest.approx(record_samples / srate)
        assert reader.file_duration == pytest.approx(pnts / srate)
    finally:
        reader.close()
    assert pnts % int(srate) != 0


def test_pop_writeeeg_warns_for_bdf_and_rejects_an_impossible_length(tmp_path, monkeypatch):
    qt = pytest.importorskip("PySide6.QtWidgets")
    qt.QApplication.instance() or qt.QApplication([])
    monkeypatch.setattr(qt.QFileDialog, "getSaveFileName", lambda *a, **kw: (str(tmp_path / "short.bdf"), ""))
    eeg = _eeg(pnts=4, srate=2000.0, data=np.ones((1, 4)))
    eeg["nbchan"] = 1
    eeg["chanlocs"] = [{"labels": "Fz"}]
    with pytest.warns(UserWarning, match="pop_writeeeg: BDF"):
        pop_writeeeg(eeg, renderer=_Renderer({"format": 3}))
    one = _eeg(pnts=1, srate=2000.0, data=np.ones((1, 1)))
    one["nbchan"] = 1
    with pytest.raises(ValueError, match="pop_writeeeg: 1 samples at 2000"):
        pop_writeeeg(one, tmp_path / "nope.edf")


def test_import_dialog_trial_type_per_file(tmp_path):
    recordings = [dict(_eeg(events=[{"type": "original", "latency": 1.0}]), subject=f"{i:02d}") for i in range(1, 5)]
    root = Path(pop_exportbids(recordings, tmp_path / "bids", task="oddball"))
    rows = [("type", "A"), ("trial_type", "B"), ("trial_type\ttype", "C\tother"), ("value", "D")]
    for path, (header, labels) in zip(sorted(root.rglob("*_events.tsv")), rows, strict=True):
        path.write_text(f"onset\tduration\t{header}\n0\t0\t{labels}\n")
    choices = controls_by_tag(pop_importbids_dialog_spec(root))["typefield"].string.split("|")
    _, datasets, command = pop_importbids(
        root,
        gui=True,
        return_com=True,
        renderer=_Renderer({"events": True, "typefield": choices.index("trial_type") + 1}),
    )
    assert [[event["type"] for event in eeg["event"]] for eeg in datasets] == [["A"], ["B"], ["C"], [""]]
    assert "'eventtype', 'trial_type'" in command


def test_bids_import_prefers_the_value_column(tmp_path):
    eeg = _eeg(events=[{"type": "stimulus", "latency": 1.0, "duration": 0.0}, {"type": "response", "latency": 50.0}])
    root = Path(pop_exportbids(eeg, tmp_path / "bids", task="oddball"))
    events_path = next(root.rglob("*_events.tsv"))
    events_path.write_text(
        "onset\tduration\tsample\tvalue\ttrial_type\n"
        "0\t0\t0\tstimulus\toddball\n"
        "0.49\tn/a\t49\tresponse\tstandard\n"
        "0.5\t0\t50\tnan\tnan\n",
        encoding="utf-8",
    )
    _study, datasets = pop_importbids(root)
    imported = datasets[0]
    assert [event["type"] for event in imported["event"][:2]] == ["stimulus", "response"]
    assert imported["event"][2]["type"] == ""
    assert imported["etc"]["event_column"] == "value"

    spec = pop_importbids_dialog_spec(root)
    assert controls_by_tag(spec)["typefield"].string.split("|")[0] == "value"
    assert controls_by_tag(spec)["chanlocs"].value is True
    study, datasets, command = pop_importbids(
        root,
        gui=True,
        return_study=True,
        return_com=True,
        renderer=_Renderer(
            {
                "studyName": "Oddball",
                "chanlocs": True,
                "events": True,
                "typefield": 1,
                "bidstask": False,
                "bidssessions": False,
                "bidsruns": False,
                "bidssubjects": False,
                "folder": str(tmp_path / "derivatives" / "eeglab"),
            }
        ),
    )
    assert study["name"] == "Oddball"
    assert study["datasetinfo"]
    assert len(datasets) == 1
    assert "'eventtype', 'value'" in command
    assert "'bidsevent', 'on'" in command
    assert "derivatives/eeglab" in command.replace("\\", "/")
    controls = controls_by_tag(spec)
    assert controls["bidstaskstr"].style == "popupmenu"
    assert "oddball" in controls["bidstaskstr"].string.split("|")
    assert controls["folder"].value.endswith("derivatives/eeglab")
    copied = tmp_path / "derivatives" / "eeglab" / "sub-01" / "eeg"
    assert any(copied.glob("*.set"))
    assert (root / "dataset_description.json").read_text(encoding="utf-8")
    assert pop_importbids(root, gui=True, renderer=_Renderer(None), return_com=True) == (None, "")


@pytest.mark.parametrize(
    "case, tables, systems, expected_table, expected_system, z",
    [
        ("plain", {"": 60}, [""], "", "", 60),
        ("shared", {"": 60}, [""], "", "", 60),
        ("tagged", {"_recording-head": 60}, ["_recording-head"], "_recording-head", "_recording-head", 60),
        (
            "mixed",
            {"": 60, "_recording-head": 70, "_recording-arm": 90},
            ["", "_recording-head", "_recording-arm"],
            "_recording-head",
            "_recording-head",
            70,
        ),
        ("foreign", {"_recording-arm": 90}, ["_recording-arm"], None, None, 6),
        ("headshared", {"_recording-head": 60}, [""], "_recording-head", "", 60),
        ("competing_json", {"": 60}, ["", "_recording-arm"], "", "", 60),
        ("foreign_json", {"": 60}, ["_recording-arm"], "", None, 60),
        ("other_task", {"": 60, "_task-sleep_recording-head": 90}, [""], "", "", 60),
        ("no_channels", {"": 60}, [""], "", "", 60),
        ("plain_no_channels", {"": 60}, [""], "", "", 60),
        ("plain_foreign", {"_recording-arm": 90}, ["_recording-arm"], "_recording-arm", "_recording-arm", 90),
        ("plain_task", {"_task-sleep": 60}, ["_task-sleep"], "_task-sleep", "_task-sleep", 60),
        ("different_run", {"_run-01": 60}, ["_run-01"], "_run-01", "_run-01", 60),
        ("plain_run", {"_run-01": 60}, ["_run-01"], "_run-01", "_run-01", 60),
        ("plain_task_json", {"": 60}, ["_task-rest"], "", "_task-rest", 60),
        ("run_json", {"": 60}, ["_run-01"], "", "_run-01", 60),
        (
            "plain_space",
            {"_space-A": 60},
            ["_task-rest_space-A", "_space-B"],
            "_space-A",
            "_task-rest_space-A",
            60,
        ),
        (
            "run_space",
            {"_space-A": 60},
            ["_run-01_space-A", "_space-B"],
            "_space-A",
            "_run-01_space-A",
            60,
        ),
        (
            "head_space",
            {"_space-A": 60},
            ["_recording-head_space-A", "_space-B"],
            "_space-A",
            "_recording-head_space-A",
            60,
        ),
        ("plain_wrong_space", {"_space-A": 60}, ["_space-B"], "_space-A", "_space-B", 60),
        ("plain_no_space", {"": 60}, ["_space-B"], "", "_space-B", 60),
        (
            "fallback_head",
            {"_run-01": 60, "_run-01_recording-head": 70},
            [""],
            "_run-01_recording-head",
            "",
            70,
        ),
        ("plain_arm", {"_recording-arm": 90}, ["_recording-head"], "_recording-arm", None, 90),
        ("desc", {"": 60}, [""], "", "", 60),
        ("desc_json", {"_desc-cleaned": 60}, [""], "_desc-cleaned", "", 60),
        ("head_json", {"": 60}, ["_recording-head"], "", "_recording-head", 60),
        ("disabled", {"_recording-head": 70}, ["_recording-head"], None, None, 6),
        ("recording_first", {"_task-rest": 60, "_recording-head": 70}, [""], "_recording-head", "", 70),
        (
            "run",
            {"_recording-head": 60, "_task-rest_run-01_recording-head": 70, "_run-02_recording-head": 90},
            ["", "_run-02_recording-head"],
            "_task-rest_run-01_recording-head",
            "",
            70,
        ),
    ],
)
def test_import_recording_electrodes(tmp_path, case, tables, systems, expected_table, expected_system, z):
    eeg = _eeg(events=[{"type": "from_file", "latency": 6.0, "duration": 0.0}])
    eeg["chanlocs"] = [{"labels": "Fz", "X": 1, "Y": 2, "Z": 3}, {"labels": "Cz", "X": 4, "Y": 5, "Z": 6}]
    root = Path(pop_exportbids(eeg, tmp_path / "bids", task="rest"))
    folder = root / "sub-01" / "eeg"
    if case.startswith("desc"):
        description = root / "dataset_description.json"
        metadata = json.loads(description.read_text(encoding="utf-8"))
        metadata.update(DatasetType="derivative", GeneratedBy=[{"Name": "eegprep"}])
        description.write_text(json.dumps(metadata), encoding="utf-8")
    if not case.startswith("plain"):
        tag = {
            "run": "_run-01_recording-head",
            "different_run": "_run-02",
            "run_json": "_run-01",
            "run_space": "_run-01",
            "fallback_head": "_run-02_recording-head",
        }.get(case, "_recording-head")
        if case.startswith("desc"):
            tag += "_desc-cleaned"
        for path in folder.glob("*_task-rest_*"):
            path.rename(path.with_name(path.name.replace("_task-rest_", f"_task-rest{tag}_")))
    if case.endswith("no_channels"):
        next(folder.glob("*_channels.tsv")).unlink()

    (folder / "sub-01_electrodes.tsv").unlink()
    (folder / "sub-01_coordsystem.json").unlink()
    for tag, height in tables.items():
        (folder / f"sub-01{tag}_electrodes.tsv").write_text(
            f"name\tx\ty\tz\nFz\t10\t20\t30\nCz\t40\t50\t{height}\n", encoding="utf-8"
        )
    for tag in systems:
        wrong_frame = tag == "_space-B" or case == "plain_arm" or (tag == "_recording-arm" and case.endswith("_json"))
        units = "cm" if wrong_frame else "mm"
        (folder / f"sub-01{tag}_coordsystem.json").write_text(
            json.dumps({"EEGCoordinateSystem": "CTF", "EEGCoordinateUnits": units}), encoding="utf-8"
        )

    filename = str(next(folder.glob("*.set")))
    loaded, report = pop_load_frombids(filename, bidschanloc=case != "disabled", return_report=True)
    cz = loaded["chanlocs"][1]
    assert cz["labels"] == "Cz"
    assert (cz["X"], cz["Y"], cz["Z"]) == ((4, 5, 6) if z == 6 else (40, 50, z))
    for key, tag, suffix in (
        ("ElectrodesFrom", expected_table, "electrodes.tsv"),
        ("CoordsystemFrom", expected_system, "coordsystem.json"),
    ):
        if tag is None:
            assert key not in report
        else:
            assert Path(report[key]) == folder.relative_to(root) / f"sub-01{tag}_{suffix}"
    assert not any("Found multiple BIDS" in message for message in report["Warnings"])
    fallbacks = [message for message in report["Warnings"] if "Falling back" in message]
    if case in ("plain_foreign", "plain_task", "different_run", "plain_run", "fallback_head", "plain_arm"):
        assert len(fallbacks) == 1 and Path(report["ElectrodesFrom"]).name in fallbacks[0]
    elif case in ("plain_wrong_space", "plain_no_space"):
        assert report["CoordUnitsWereGuessed"]
        assert len(fallbacks) == 1 and Path(report["CoordsystemFrom"]).name in fallbacks[0]
        assert "space" in fallbacks[0]
    elif case in ("plain_task_json", "run_json", "head_json", "plain_space", "run_space", "head_space"):
        assert len(fallbacks) == 1 and Path(report["CoordsystemFrom"]).name in fallbacks[0]
    else:
        assert not fallbacks


@pytest.mark.parametrize("table_space, json_space", [("", "_space-CapTrak"), ("_space-CapTrak", "")])
def test_import_electrode_axes_from_other_space(tmp_path, table_space, json_space):
    root = Path(pop_exportbids(_eeg(), tmp_path / "bids", task="rest"))
    folder = root / "sub-01" / "eeg"
    table = (folder / "sub-01_electrodes.tsv").rename(folder / f"sub-01{table_space}_electrodes.tsv")
    system = (folder / "sub-01_coordsystem.json").rename(folder / f"sub-01{json_space}_coordsystem.json")
    table.write_text("name\tx\ty\tz\nFz\t0.01\t0.02\t0.03\nCz\t0.04\t0.05\t0.06\n", encoding="utf-8")
    system.write_text('{"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m"}', encoding="utf-8")

    loaded, report = pop_load_frombids(str(next(folder.glob("*.set"))), return_report=True)
    cz = loaded["chanlocs"][1]
    assert (cz["X"], cz["Y"], cz["Z"]) == (50, -40, 60)
    assert report["CoordUnitsWereGuessed"]
    assert Path(report["CoordsystemFrom"]).name == system.name
    assert any("Falling back" in message and system.name in message for message in report["Warnings"])


def test_imported_bids_dataset_can_be_saved(tmp_path):
    root = pop_exportbids(_eeg(), tmp_path / "bids")
    _study, datasets = pop_importbids(root)
    imported = datasets[0]
    chaninfo = imported["chaninfo"]
    assert chaninfo["plotrad"] is not None
    assert chaninfo["shrink"] is not None
    saved = tmp_path / "saved.set"
    pop_saveset(imported, saved)
    loaded = pop_loadset(saved)
    assert loaded["data"].shape == imported["data"].shape


def test_pop_exportbids_writes_required_sidecars_and_value_column(tmp_path):
    eeg = _eeg(events=[{"type": 1.0, "latency": 6.0, "duration": 0.0, "trial_type": "oddball"}])
    root = Path(pop_exportbids(eeg, tmp_path / "bids", task="oddball"))
    prefix = root / "sub-01" / "eeg" / "sub-01_task-oddball"
    assert (root / "README").read_text(encoding="utf-8").startswith("# ")
    sidecar = (prefix.parent / f"{prefix.name}_eeg.json").read_text(encoding="utf-8")
    assert '"TaskName": "oddball"' in sidecar
    assert '"PowerLineFrequency": "n/a"' in sidecar
    electrodes = prefix.parent / "sub-01_electrodes.tsv"
    assert electrodes.exists()
    assert "task-" not in electrodes.name
    assert "desc-" not in electrodes.name
    assert "run-" not in electrodes.name
    coords = json.loads((prefix.parent / "sub-01_coordsystem.json").read_text(encoding="utf-8"))
    assert coords["EEGCoordinateSystem"] == "CTF"
    assert coords["EEGCoordinateUnits"] == "mm"
    rows = list(csv.reader((prefix.parent / f"{prefix.name}_events.tsv").open(encoding="utf-8"), delimiter="\t"))
    assert rows[0][:4] == ["onset", "duration", "sample", "value"]
    assert rows[1][rows[0].index("value")] == "1"
    assert rows[1][rows[0].index("sample")] == "5"
    assert rows[1][rows[0].index("trial_type")] == "oddball"
    assert validate_bids(root)["errors"] == []
    assert not (root / "eegprep_bids_validation.json").exists()

    (root / "README").unlink()
    report = validate_bids(root)
    assert any("validate_bids" in error and "README" in error for error in report["errors"])
    with pytest.raises(ValueError, match="pop_exportbids: BIDS export can only export EEGLAB studies"):
        pop_exportbids(eeg, tmp_path / "needs-study", require_study=True)
    with pytest.raises(ValueError, match="pop_exportbids: task name"):
        pop_exportbids(eeg, tmp_path / "bad-task", task="my task")

    wizard = pop_exportbids_dialog_spec()
    wizard_controls = controls_by_tag(wizard)
    labels = [control.string for control in wizard.controls]
    assert wizard_controls["outputfolder"].value == "BIDS_EXPORT"
    assert wizard_controls["license"].value == "Creative Common 0 (CC0)"
    assert wizard_controls["taskname"].value == "eeg"
    assert "Output folder:" in labels
    assert "Edit task & EEG info" in labels
    assert "Edit participants" in labels
    assert "Edit event info" in labels
    exported, command = pop_exportbids(
        eeg,
        gui=True,
        return_com=True,
        renderer=_Renderer(
            {
                "outputfolder": str(tmp_path / "wizard"),
                "license": "Creative Common 0 (CC0)",
                "changes": "",
                "newids": False,
                "taskname": "oddball",
            }
        ),
    )
    assert command.startswith("LASTCOM = pop_exportbids")
    assert Path(exported, "dataset_description.json").exists()


def test_pop_exportbids_keeps_fractional_sample_values(tmp_path):
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    root = Path(pop_exportbids(eeg, tmp_path / "bids", subject="01", task="test"))
    events_tsv = root / "sub-01" / "eeg" / "sub-01_task-test_events.tsv"
    with events_tsv.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    assert len(rows) == 154
    assert [row["sample"] for row in rows[:3]] == ["128.0087", "217.0087", "266.5481"]
    sidecar = json.loads((root / "task-test_events.json").read_text(encoding="utf-8"))
    assert sidecar["sample"]["Description"] == "0-based sample index of the event onset"


def test_reference_pop_exportbids_sample_column(eeglab_matlab_engine, tmp_path):
    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_writeeventfile", "EEG-BIDS")
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    root = Path(pop_exportbids(eeg, tmp_path / "bids", subject="01", task="test"))
    python_tsv = root / "sub-01" / "eeg" / "sub-01_task-test_events.tsv"

    matlab_stem = tmp_path / "matlab_sub-01_task-test"
    matlab_tsv = tmp_path / "matlab_sub-01_task-test_events.tsv"
    sample_dir_matlab = str(SAMPLE_DATASET_PATH.parent).replace("\\", "/").replace("'", "''")
    stem_matlab = str(matlab_stem).replace("\\", "/").replace("'", "''")
    tsv_matlab = str(matlab_tsv).replace("\\", "/").replace("'", "''")

    # bids_writeeventfile.m:68 declares omitsample's default as {'off'} instead of 'off'.
    eeglab_matlab_engine.eval(
        "clear EEG; "
        f"EEG = pop_loadset('filename', '{SAMPLE_DATASET_PATH.name}', 'filepath', '{sample_dir_matlab}'); "
        f"bids_writeeventfile(EEG, '{stem_matlab}', 'omitsample', 'off'); "
        f"if ~isfile('{tsv_matlab}'), error('bids_writeeventfile did not write events.tsv'); end; "
        "clear EEG;",
        nargout=0,
    )

    with python_tsv.open(encoding="utf-8", newline="") as stream:
        python_samples = [row["sample"] for row in csv.DictReader(stream, delimiter="\t")]
    with matlab_tsv.open(encoding="utf-8", newline="") as stream:
        matlab_samples = [row["sample"] for row in csv.DictReader(stream, delimiter="\t")]

    assert len(python_samples) == 154
    assert python_samples == matlab_samples


def test_pop_exportbids_uses_each_dataset_subject(tmp_path):
    first = _eeg()
    second = _eeg()
    first["subject"] = "S01"
    second["subject"] = "S02"
    root = Path(pop_exportbids([first, second], tmp_path / "bids", task="oddball"))
    assert (root / "sub-S01").is_dir()
    assert (root / "sub-S02").is_dir()
    assert _participant_ids(root) == ["sub-S01", "sub-S02"]

    from_study = [_eeg(), _eeg()]
    from_study[0]["subject"] = ""
    from_study[1]["subject"] = ""
    study = {"datasetinfo": [{"subject": "S01"}, {"subject": "S02"}]}
    study_root = Path(pop_exportbids(from_study, tmp_path / "from-study", study=study))
    assert (study_root / "sub-S01").is_dir()
    assert (study_root / "sub-S02").is_dir()
    assert _participant_ids(study_root) == ["sub-S01", "sub-S02"]


def test_imported_subject_keeps_the_bids_prefix(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[1]["subject"] = "02"
    root = pop_exportbids(datasets, tmp_path / "bids", task="rest")
    output = tmp_path / "derivatives"
    study, imported = pop_importbids(root, outputdir=output)
    expected = ["sub-01", "sub-02"]
    assert _imported_subjects(imported) == expected
    assert _imported_subjects(study["datasetinfo"]) == expected

    reloaded, loaded = pop_loadstudy(study["filename"], filepath=study["filepath"])
    assert _imported_subjects(loaded) == expected
    assert _imported_subjects(reloaded["datasetinfo"]) == expected

    exported = Path(pop_exportbids(imported, tmp_path / "export", study=study))
    for folder in (output, exported):
        assert sorted(path.parent for path in folder.rglob("*.set")) == [folder / name / "eeg" for name in expected]
    assert _participant_ids(exported) == expected


@pytest.mark.parametrize(
    ("recordings", "expected"),
    [
        (
            [("S01", 2, 3, "rest"), ("S02", 2, 3, "rest")],
            ["sub-S01/eeg/sub-S01_task-rest_eeg.set", "sub-S02/eeg/sub-S02_task-rest_eeg.set"],
        ),
        (
            [("S01", 1, 1, "a"), ("S01", 1, 1, "b")],
            ["sub-S01/eeg/sub-S01_task-a_eeg.set", "sub-S01/eeg/sub-S01_task-b_eeg.set"],
        ),
        (
            [("S01", 1, 1, "rest"), ("S01", 2, 1, "rest"), ("S02", 1, 1, "rest")],
            [
                "sub-S01/ses-1/eeg/sub-S01_ses-1_task-rest_eeg.set",
                "sub-S01/ses-2/eeg/sub-S01_ses-2_task-rest_eeg.set",
                "sub-S02/ses-1/eeg/sub-S02_ses-1_task-rest_eeg.set",
            ],
        ),
        (
            [("S1", "", "", "rest"), ("S1", "", "", "rest"), ("S2", "", "", "rest")],
            [
                "sub-S1/ses-1/eeg/sub-S1_ses-1_task-rest_eeg.set",
                "sub-S1/ses-2/eeg/sub-S1_ses-2_task-rest_eeg.set",
                "sub-S2/ses-1/eeg/sub-S2_ses-1_task-rest_eeg.set",
            ],
        ),
        (
            [("S1", 1, 1, "rest"), ("S1", "", "", "rest")],
            [
                "sub-S1/ses-1/eeg/sub-S1_ses-1_task-rest_eeg.set",
                "sub-S1/ses-2/eeg/sub-S1_ses-2_task-rest_eeg.set",
            ],
        ),
    ],
)
def test_export_bids_session_and_run_labels(tmp_path, recordings, expected):
    datasets = []
    for subject, session, run, task in recordings:
        eeg = _eeg()
        eeg.update(subject=subject, session=session, run=run, task=task)
        datasets.append(eeg)

    root = Path(pop_exportbids(datasets, tmp_path / "bids"))
    assert sorted(path.relative_to(root).as_posix() for path in root.rglob("*_eeg.set")) == expected


def test_pop_exportbids_createids_keeps_one_id_per_subject(tmp_path):
    first = _eeg()
    second = _eeg()
    first["subject"] = "S01"
    second["subject"] = "S01"
    first["session"] = 1
    second["session"] = 2
    second["run"] = 3
    root = Path(pop_exportbids([first, second], tmp_path / "bids", createids=True))
    assert [path.name for path in root.iterdir() if path.is_dir() and path.name.startswith("sub-")] == ["sub-001"]
    sessions = sorted(path.name for path in (root / "sub-001").iterdir() if path.name.startswith("ses-"))
    assert sessions == ["ses-1", "ses-2"]
    names = sorted(path.name for path in (root / "sub-001").rglob("*_eeg.set"))
    assert names == ["sub-001_ses-1_task-eeg_run-1_eeg.set", "sub-001_ses-2_task-eeg_run-3_eeg.set"]
    assert _participant_ids(root) == ["sub-001"]


@pytest.mark.parametrize(
    ("sessions", "runs", "expected"),
    [
        (
            (1, 2),
            (1, 2),
            [
                "sub-S01/ses-1/eeg/sub-S01_ses-1_task-eeg_run-1_eeg.set",
                "sub-S01/ses-1/eeg/sub-S01_ses-1_task-eeg_run-2_eeg.set",
                "sub-S01/ses-2/eeg/sub-S01_ses-2_task-eeg_run-1_eeg.set",
                "sub-S01/ses-2/eeg/sub-S01_ses-2_task-eeg_run-2_eeg.set",
            ],
        ),
        (
            ("01", "02"),
            ("01", "02"),
            [
                "sub-S01/ses-01/eeg/sub-S01_ses-01_task-eeg_run-01_eeg.set",
                "sub-S01/ses-01/eeg/sub-S01_ses-01_task-eeg_run-02_eeg.set",
                "sub-S01/ses-02/eeg/sub-S01_ses-02_task-eeg_run-01_eeg.set",
                "sub-S01/ses-02/eeg/sub-S01_ses-02_task-eeg_run-02_eeg.set",
            ],
        ),
    ],
)
def test_pop_exportbids_does_not_pad_numeric_session_and_run(tmp_path, sessions, runs, expected):
    datasets = []
    for session in sessions:
        for run in runs:
            eeg = _eeg()
            eeg["subject"] = "S01"
            eeg["session"] = session
            eeg["run"] = run
            datasets.append(eeg)
    root = Path(pop_exportbids(datasets, tmp_path / "bids"))
    paths = sorted(path.relative_to(root).as_posix() for path in root.rglob("*_eeg.set"))
    assert paths == expected


def test_pop_exportbids_raises_when_a_study_dataset_has_no_subject(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[0]["subject"] = ""
    datasets[1]["subject"] = ""
    study = {"datasetinfo": [{"subject": ""}, {"subject": ""}]}
    with pytest.raises(ValueError, match="pop_exportbids: no subject info found"):
        pop_exportbids(datasets, tmp_path / "bids", study=study)


def test_export_dialog_history_replays_the_same_tree(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[0]["subject"] = "S01"
    datasets[1]["subject"] = "S02"
    folder = tmp_path / "wizard"
    _exported, command = pop_exportbids(
        datasets,
        gui=True,
        return_com=True,
        renderer=_Renderer(
            {
                "outputfolder": str(folder),
                "license": "Creative Common 0 (CC0)",
                "changes": "Initial export",
                "newids": True,
                "taskname": "oddball",
            }
        ),
    )
    assert "ALLEEG" in command
    assert "'task', 'oddball'" in command
    assert "'license', 'CC0'" in command
    assert "'changes', 'Initial export'" in command
    assert "'createids', 'on'" in command
    replay_folder = tmp_path / "replay"
    replay_command = command.replace(folder.as_posix(), replay_folder.as_posix())
    session = EEGPrepSession()
    session.ALLEEG = datasets
    workspace = EEGPrepConsoleWorkspace(session)
    exec(_console_python_command(replay_command), workspace.namespace)  # noqa: S102
    assert _bids_snapshot(folder) == _bids_snapshot(replay_folder)


def test_import_dialog_participant_indices_are_one_based(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[0]["subject"] = "001"
    datasets[1]["subject"] = "002"
    root = Path(pop_exportbids(datasets, tmp_path / "bids", task="oddball"))
    _study, datasets, command = pop_importbids(
        root,
        gui=True,
        return_com=True,
        renderer=_Renderer(
            {
                "chanlocs": True,
                "events": True,
                "typefield": 1,
                "bidstask": False,
                "bidssubjects": True,
                "bidssubjectsstr": "2",
                "folder": str(tmp_path / "derivatives" / "eeglab"),
            }
        ),
    )
    imported = datasets[0]
    assert imported["subject"] == "sub-002"
    assert "'subjects', [2]" in command
    _study, both, both_command = pop_importbids(
        root,
        gui=True,
        return_com=True,
        renderer=_Renderer(
            {
                "chanlocs": True,
                "events": True,
                "typefield": 1,
                "bidstask": False,
                "bidssubjects": True,
                "bidssubjectsstr": "1 2",
                "folder": str(tmp_path / "derivatives" / "eeglab"),
            }
        ),
    )
    assert {eeg["subject"] for eeg in both} == {"sub-001", "sub-002"}
    assert "'subjects', [1 2]" in both_command
    with pytest.raises(ValueError, match="pop_importbids: participant index 'abc'"):
        pop_importbids(
            root,
            gui=True,
            renderer=_Renderer({"bidssubjects": True, "bidssubjectsstr": "abc"}),
        )
    with pytest.raises(ValueError, match="pop_importbids: participant index 3"):
        pop_importbids(
            root,
            gui=True,
            renderer=_Renderer({"bidssubjects": True, "bidssubjectsstr": "3"}),
        )


def test_import_dialog_subject_history_replays_the_same_participants(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[0]["subject"] = "001"
    datasets[1]["subject"] = "002"
    root = Path(pop_exportbids(datasets, tmp_path / "bids", task="oddball"))
    dialog = {
        "chanlocs": True,
        "events": True,
        "typefield": 1,
        "bidstask": False,
        "bidssubjects": True,
        "folder": str(tmp_path / "derivatives" / "eeglab"),
    }
    _study, datasets, command = pop_importbids(
        root,
        gui=True,
        return_com=True,
        renderer=_Renderer({**dialog, "bidssubjectsstr": "2"}),
    )
    assert datasets[0]["subject"] == "sub-002"
    assert _imported_subjects(_replay_history(command)) == ["sub-002"]
    assert pop_importbids(root, subjects=[2])[1][0]["subject"] == "sub-002"

    _study, both, both_command = pop_importbids(
        root,
        gui=True,
        return_com=True,
        renderer=_Renderer({**dialog, "bidssubjectsstr": "1 2"}),
    )
    assert _imported_subjects(both) == ["sub-001", "sub-002"]
    assert _imported_subjects(_replay_history(both_command)) == ["sub-001", "sub-002"]
    assert _imported_subjects(pop_importbids(root, subjects=[1, 2])[1]) == ["sub-001", "sub-002"]
    with pytest.raises(ValueError, match="pop_importbids: participant index 0"):
        pop_importbids(root, subjects=[0])
    with pytest.raises(ValueError, match="pop_importbids: participant index 3"):
        pop_importbids(root, subjects=[3])


def test_unlabelled_bids_round_trip(tmp_path):
    root = tmp_path / "bids"
    folder = root / "sub-02" / "eeg"
    folder.mkdir(parents=True)
    (root / "dataset_description.json").write_text('{"Name": "Rest", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    pop_saveset(_eeg(), folder / "sub-02_task-rest_eeg.set")

    study, alleeg = pop_importbids(root, outputdir=tmp_path / "out")
    for records in (alleeg, study["datasetinfo"]):
        assert [(row["session"], row["run"]) for row in records] == [(1, 1)]

    exported = Path(pop_exportbids(alleeg, tmp_path / "export", study=study))
    assert len(list((exported / "sub-02" / "eeg").glob("*_eeg.set"))) == 1
    for path in exported.rglob("*"):
        assert "ses-" not in path.name and "_run-" not in path.name


def test_import_bids_session_and_run_by_filename(tmp_path, monkeypatch):
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "Sessions", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    expected = {}
    for session, label in [(1, "post"), (2, "pre")]:
        folder = root / "sub-01" / f"ses-{label}" / "eeg"
        folder.mkdir(parents=True)
        for run in (1, 2):
            name = f"sub-01_ses-{label}_task-rest_run-{run}_eeg.set"
            pop_saveset(_eeg(), folder / name)
            expected[name] = (session, run)
    plain = Path("sub-02/eeg/sub-02_task-rest_eeg.set")
    (root / plain).parent.mkdir(parents=True)
    pop_saveset(_eeg(), root / plain)

    output = tmp_path / "out"
    study, alleeg = pop_importbids(root, outputdir=output)
    for records in (alleeg, study["datasetinfo"]):
        pairs = {row["filename"]: (row["session"], row["run"]) for row in records}
        assert pairs == {**expected, plain.name: (1, 1)}
    assert {path.relative_to(output) for path in output.rglob("*.set")} == {
        path.relative_to(root) for path in root.rglob("*.set")
    }
    recording = Path("sub-01/ses-pre/eeg/sub-01_ses-pre_task-rest_run-2_eeg.set")
    saved = pop_loadset(output / recording)
    assert (saved["session"], saved["run"]) == (2, 2)

    _, selected = pop_importbids(root, sessions=["pre"], outputdir=tmp_path / "filtered")
    assert {row["filename"]: row["session"] for row in selected} == {name: 2 for name in expected if "ses-pre" in name}

    monkeypatch.chdir(root / recording.parent)
    single = pop_importbids(recording.name)
    assert (single["session"], single["run"]) == (2, 2)


@pytest.fixture
def filtered_bids_root(tmp_path):
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "Filters", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    (root / "participants.tsv").write_text("participant_id\nsub-03\nsub-01\nsub-02\n", encoding="utf-8")
    for subject, session, task, run, recording in [
        ("01", "pre", "rest", 1, "head"),
        ("02", "mid", "oddball", 2, "aux"),
        ("03", "post", "nback", 3, "neck"),
    ]:
        folder = root / f"sub-{subject}" / f"ses-{session}" / "eeg"
        folder.mkdir(parents=True)
        name = f"sub-{subject}_ses-{session}_task-{task}_run-{run}_recording-{recording}_eeg.set"
        eeg = _eeg()
        eeg["subject"] = subject
        pop_saveset(eeg, folder / name)
    return root


@pytest.mark.parametrize(
    ("key", "values"),
    [
        ("subjects", [1, 2]),
        ("subjects", ["01", "03"]),
        ("sessions", ["pre", "post"]),
        ("sessions", ["ses-pre", "ses-post"]),
        ("runs", [1, 3]),
        ("tasks", ["rest", "nback"]),
        ("bidstask", ["rest", "nback"]),
        ("recordings", ["head", "neck"]),
    ],
)
def test_import_numpy_filters_match_lists(filtered_bids_root, tmp_path, key, values):
    expected = [_PRE, _POST]
    for folder, value in [("list", values), ("array", np.array(values))]:
        output = tmp_path / folder
        pop_importbids(filtered_bids_root, outputdir=output, **{key: value})
        assert sorted(path.name for path in output.rglob("*.set")) == expected


@pytest.mark.parametrize("subjects", [[0], np.array([0]), 0, np.int64(0)])
def test_import_rejects_zero_before_writing(filtered_bids_root, tmp_path, subjects):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match=r"participant index 0 is outside 1\.\.3"):
        pop_importbids(filtered_bids_root, outputdir=output, subjects=subjects)
    assert not output.exists()
    assert not (filtered_bids_root / "derivatives").exists()


@pytest.fixture
def rest_only_bids_root(tmp_path):
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "Rest", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    (root / "participants.tsv").write_text("participant_id\nsub-01\nsub-02\n", encoding="utf-8")
    for subject in ("01", "02"):
        folder = root / f"sub-{subject}" / "eeg"
        folder.mkdir(parents=True)
        eeg = _eeg()
        eeg["subject"] = subject
        pop_saveset(eeg, folder / f"sub-{subject}_task-rest_eeg.set")
    return root


@pytest.mark.parametrize(
    "filters",
    [
        {"runs": ["1"]},
        {"runs": [1]},
        {"subjects": ["01"], "runs": ["1"]},
        {"sessions": ["01"]},
        {"recordings": ["x"]},
    ],
)
def test_import_rejects_missing_entities_before_writing(rest_only_bids_root, tmp_path, filters):
    output = tmp_path / "output"
    with pytest.raises(ValueError, match="no EEG file"):
        pop_importbids(rest_only_bids_root, outputdir=output, **filters)
    assert not output.exists()
    assert not (rest_only_bids_root / "derivatives").exists()


def test_list_missing_entities(rest_only_bids_root):
    root = str(rest_only_bids_root)
    assert len(bids_list_eeg_files(root, runs=["1"])) == 2
    assert bids_list_eeg_files(root, runs=["1"], ignore_missing_entities=False) == []


def test_import_dialog_study_history_replays_two_subjects(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[0]["subject"] = "001"
    datasets[1]["subject"] = "002"
    root = Path(pop_exportbids(datasets, tmp_path / "bids", task="oddball"))
    study, alleeg, command = pop_importbids(
        root,
        gui=True,
        return_study=True,
        return_com=True,
        renderer=_Renderer(
            {
                "studyName": "Two subjects",
                "chanlocs": True,
                "events": True,
                "typefield": 1,
                "bidstask": False,
                "bidssubjects": False,
                "folder": str(tmp_path / "derivatives" / "eeglab"),
            }
        ),
    )
    expected = _study_view(study, alleeg)
    assert expected == {"name": "Two subjects", "count": 2, "subjects": ["sub-001", "sub-002"], "recordings": ["", ""]}
    assert _study_view(*_replay_assignment(command)) == expected


def test_import_dialog_recordings_history_replays_the_same_datasets(tmp_path):
    datasets = [_eeg(), _eeg()]
    datasets[0]["subject"] = "001"
    datasets[1]["subject"] = "002"
    root = Path(pop_exportbids(datasets, tmp_path / "bids", task="oddball"))
    _tag_recording(root / "sub-001", "head")
    _tag_recording(root / "sub-002", "aux")
    study, alleeg, command = pop_importbids(
        root,
        gui=True,
        return_study=True,
        return_com=True,
        renderer=_Renderer(
            {
                "studyName": "Head only",
                "chanlocs": True,
                "events": True,
                "typefield": 1,
                "bidstask": False,
                "bidsrecordings": True,
                "bidsrecordingsstr": "head",
                "bidssubjects": False,
                "folder": str(tmp_path / "derivatives" / "eeglab"),
            }
        ),
    )
    expected = _study_view(study, alleeg)
    assert expected == {"name": "Head only", "count": 1, "subjects": ["sub-001"], "recordings": ["head"]}
    assert "'recordings'" in command
    assert _study_view(*_replay_assignment(command)) == expected


@pytest.mark.parametrize(
    ("value", "expected_task", "expected_subjects"),
    [
        (["rest"], "rest", ["sub-01"]),
        (["rest", "nback"], "rest, nback", ["sub-01", "sub-03"]),
    ],
)
def test_import_tasks_and_bidstask_give_the_same_study(tmp_path, value, expected_task, expected_subjects):
    root = _three_task_bids(tmp_path)
    tasks_study, tasks_alleeg = pop_importbids(root, outputdir=tmp_path / "out_tasks", tasks=value)
    bidstask_study, bidstask_alleeg = pop_importbids(root, outputdir=tmp_path / "out_bidstask", bidstask=value)
    assert _imported_subjects(tasks_alleeg) == expected_subjects
    assert tasks_study["task"] == expected_task
    assert _imported_subjects(bidstask_alleeg) == expected_subjects
    assert bidstask_study["task"] == expected_task


def _three_task_bids(tmp_path: Path) -> Path:
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text('{"Name": "Tasks", "BIDSVersion": "1.8.0"}', encoding="utf-8")
    (root / "participants.tsv").write_text("participant_id\nsub-01\nsub-02\nsub-03\n", encoding="utf-8")
    for subject, task in [("01", "rest"), ("02", "oddball"), ("03", "nback")]:
        folder = root / f"sub-{subject}" / "eeg"
        folder.mkdir(parents=True)
        eeg = _eeg()
        eeg["subject"] = subject
        pop_saveset(eeg, folder / f"sub-{subject}_task-{task}_eeg.set")
    return root


@pytest.mark.parametrize(
    "options",
    [
        {"subjects": [1, 2]},
        {"subjects": ["01", "03"]},
        {"sessions": ["pre", "post"]},
        {"runs": [1, 3]},
        {"recordings": ["head"]},
        {"bidstask": ["rest", "nback"]},
        {"tasks": ["rest"]},
        {"studyName": "Mine"},
    ],
)
def test_import_argument_history_replays_the_same_study(filtered_bids_root, tmp_path, options):
    out = tmp_path / "out"
    study, alleeg, command = pop_importbids(filtered_bids_root, outputdir=out, return_com=True, **options)
    expected_files = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    expected_view = _study_view(study, alleeg)
    expected_task = study["task"]
    if "bidstask" in options or "tasks" in options:
        assert expected_task != ""
    shutil.rmtree(out)
    replayed_study, replayed_alleeg = _replay_assignment(command)
    replayed_files = sorted(path.relative_to(out).as_posix() for path in out.rglob("*") if path.is_file())
    assert replayed_files == expected_files
    assert _study_view(replayed_study, replayed_alleeg) == expected_view
    assert replayed_study["task"] == expected_task


@pytest.mark.parametrize(
    ("key", "label"), [("subjects", "01"), ("sessions", "ses-pre"), ("runs", "01"), ("recordings", "head")]
)
def test_import_history_writes_one_label_as_a_cell(filtered_bids_root, tmp_path, key, label):
    commands = []
    for value in (label, [label]):
        out = tmp_path / "out"
        _study, alleeg, command = pop_importbids(filtered_bids_root, outputdir=out, return_com=True, **{key: value})
        assert _imported_subjects(alleeg) == ["sub-01"]
        shutil.rmtree(out)
        commands.append(command)
    assert f"'{key}', {{'{label}'}}" in commands[0]
    assert commands[0] == commands[1]


@pytest.mark.parametrize(
    ("options", "recorded", "subject"),
    [
        ({"recordings": 0}, "'recordings', {'aux'}", "sub-02"),
        ({"sessions": 0}, "'sessions', {'ses-mid'}", "sub-02"),
        ({"tasks": 0}, "'bidstask', {'nback'}", "sub-03"),
        ({"subjects": ["01", "03"], "recordings": 0}, "'recordings', {'head'}", "sub-01"),
    ],
)
def test_import_history_names_a_label_selected_by_number(filtered_bids_root, tmp_path, options, recorded, subject):
    out = tmp_path / "out"
    study, alleeg, command = pop_importbids(filtered_bids_root, outputdir=out, return_com=True, **options)
    assert _imported_subjects(alleeg) == [subject]
    assert recorded in command
    shutil.rmtree(out)
    replayed_study, replayed = _replay_assignment(command)
    assert _imported_subjects(replayed) == [subject]
    assert replayed_study["task"] == study["task"] == ("nback" if "tasks" in options else "")


_PRE = "sub-01_ses-pre_task-rest_run-1_recording-head_eeg.set"
_MID = "sub-02_ses-mid_task-oddball_run-2_recording-aux_eeg.set"
_POST = "sub-03_ses-post_task-nback_run-3_recording-neck_eeg.set"


@pytest.mark.parametrize(
    ("sessions", "cell", "expected"),
    [
        ("ses-pre", "{'ses-pre'}", [_PRE]),
        (["ses-pre"], "{'ses-pre'}", [_PRE]),
        ("pre", "{'ses-pre'}", [_PRE]),
        (["pre", "post"], "{'ses-pre' 'ses-post'}", [_PRE, _POST]),
        (["ses-pre", "ses-post"], "{'ses-pre' 'ses-post'}", [_PRE, _POST]),
        (0, "{'ses-mid'}", [_MID]),
        ([], None, [_PRE, _MID, _POST]),
    ],
)
def test_import_session_history(filtered_bids_root, tmp_path, sessions, cell, expected):
    original = list(sessions) if isinstance(sessions, list) else sessions
    _, datasets, command = pop_importbids(
        filtered_bids_root, sessions=sessions, outputdir=tmp_path / "out", return_com=True
    )
    assert sessions == original
    assert sorted(eeg["filename"] for eeg in datasets) == expected
    assert all(eeg["history"] == command for eeg in datasets)
    assert command.count("'sessions'") == (0 if cell is None else 1)
    if cell is not None:
        assert f"'sessions', {cell}" in command
    assert sorted(eeg["filename"] for eeg in _replay_assignment(command)[1]) == expected


def test_import_session_history_dialog_overrides_argument(filtered_bids_root):
    _, datasets, command = pop_importbids(
        filtered_bids_root,
        sessions=["post"],
        gui=True,
        renderer=_Renderer({"bidssessions": True, "bidsessionstr": [3]}),
        return_com=True,
    )
    assert [eeg["filename"] for eeg in datasets] == [_PRE]
    assert datasets[0]["history"] == command
    assert command.count("'sessions'") == 1
    assert "'sessions', {'ses-pre'}" in command
    assert [eeg["filename"] for eeg in _replay_assignment(command)[1]] == [_PRE]


@pytest.mark.parametrize(
    ("options", "cell"),
    [
        ({"sessions": ["ses-pre"]}, "{'ses-pre'}"),
        ({"sessions": ["ses-pre", "ses-post"]}, "{'ses-pre' 'ses-post'}"),
        ({"gui": True, "renderer": _Renderer({"bidssessions": True, "bidsessionstr": [3]})}, "{'ses-pre'}"),
    ],
)
def test_import_session_history_matches_matlab(filtered_bids_root, tmp_path, eeglab_matlab_engine, options, cell):
    engine = eeglab_matlab_engine
    skip_without_matlab_plugin(engine, "pop_importbids", "EEG-BIDS")
    _, datasets, command = pop_importbids(filtered_bids_root, outputdir=tmp_path / "python", return_com=True, **options)
    root = format_history_value(filtered_bids_root)
    out = format_history_value(tmp_path / "matlab")
    engine.eval(f"[~, ref] = pop_importbids({root}, 'outputdir', {out}, 'sessions', {cell});", nargout=0)
    expected = sorted(json.loads(engine.eval("jsonencode({ref.filename})", nargout=1)))
    assert sorted(eeg["filename"] for eeg in datasets) == expected
    engine.eval(command, nargout=0)
    assert sorted(json.loads(engine.eval("jsonencode({ALLEEG.filename})", nargout=1))) == expected


def test_import_loader_options_history_replays_file_locations_and_events(tmp_path):
    eeg = _eeg(events=[{"type": "from_file", "latency": 6.0, "duration": 0.0}])
    eeg["chanlocs"] = [
        {"labels": "Fz", "X": 1.0, "Y": 2.0, "Z": 3.0},
        {"labels": "Cz", "X": 4.0, "Y": 5.0, "Z": 6.0},
    ]
    root = Path(pop_exportbids(eeg, tmp_path / "bids", task="rest"))
    (root / "sub-01" / "eeg" / "sub-01_electrodes.tsv").write_text(
        "name\tx\ty\tz\nFz\t10\t20\t30\nCz\t40\t50\t60\n",
        encoding="utf-8",
    )
    (root / "sub-01" / "eeg" / "sub-01_task-rest_events.tsv").write_text(
        "onset\tduration\tsample\tvalue\ttrial_type\n0.01\t0\t1\tfrom_bids\ttrial_bids\n",
        encoding="utf-8",
    )

    def _xyz(dataset):
        return [(float(ch["X"]), float(ch["Y"]), float(ch["Z"])) for ch in dataset["chanlocs"]]

    def _events(dataset):
        return [(str(event["type"]), float(event["latency"])) for event in dataset["event"]]

    out = tmp_path / "out"
    _study, first, command = pop_importbids(
        root,
        outputdir=out,
        bidschanloc=False,
        bidsevent=False,
        return_com=True,
    )
    shutil.rmtree(out)
    _replayed_study, replayed = _replay_assignment(command)
    _bids_study, with_bids = pop_importbids(root, outputdir=tmp_path / "with_bids", bidschanloc=True)
    assert _xyz(replayed[0]) == _xyz(first[0])
    assert _xyz(with_bids[0]) != _xyz(first[0])
    assert _events(replayed[0]) == _events(first[0]) == [("from_file", 6.0)]

    eeg_file = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    merged, merged_command = pop_importbids(
        eeg_file,
        bidsevent="merge",
        eventtype="trial_type",
        bidsmetadata=False,
        infer_locations=False,
        return_com=True,
    )
    replayed_merged = _replay_history(merged_command)
    assert _events(replayed_merged) == _events(merged) == [("trial_bids", 2.0), ("from_file", 6.0)]
    assert ("BIDS" in replayed_merged.get("etc", {})) == ("BIDS" in merged.get("etc", {})) is False


def _tag_recording(subject_dir: Path, recording: str) -> None:
    for path in sorted(subject_dir.rglob("*"), reverse=True):
        if not path.is_file() or "_recording-" in path.name:
            continue
        name = path.name
        if "_run-" in name:
            name = name.replace("_run-", f"_recording-{recording}_run-", 1)
        elif "_eeg." in name:
            name = name.replace("_eeg.", f"_recording-{recording}_eeg.", 1)
        else:
            continue
        path.rename(path.with_name(name))


def _replay_assignment(command: str):
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    exec(_console_python_command(command), workspace.namespace)  # noqa: S102
    return workspace.namespace["STUDY"], workspace.namespace["ALLEEG"]


def _study_view(study, datasets) -> dict[str, object]:
    if not isinstance(datasets, list):
        return {"name": None, "count": None, "subjects": None, "recordings": None}
    subjects = []
    recordings = []
    for eeg in datasets:
        bids = (eeg.get("etc") or {}).get("BIDS") or {}
        subjects.append(str(eeg.get("subject") or ""))
        recordings.append(str(bids.get("recording") or ""))
    return {
        "name": study.get("name") if isinstance(study, dict) else None,
        "count": len(datasets),
        "subjects": subjects,
        "recordings": recordings,
    }


def _replay_history(command: str):
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    exec(_console_python_command(command), workspace.namespace)  # noqa: S102
    if command.lstrip().startswith("[STUDY"):
        alleeg = workspace.namespace["ALLEEG"]
        if isinstance(alleeg, list) and alleeg and isinstance(alleeg[0], dict):
            return alleeg
    replayed = workspace.namespace["EEG"]
    return replayed.eeg if hasattr(replayed, "eeg") else replayed


def _imported_subjects(imported) -> list[str]:
    datasets = imported if isinstance(imported, list) else [imported]
    return [str(eeg["subject"]) for eeg in datasets]


def test_bids_metadata_dialogs_store_structured_fields():
    eeg = _eeg()
    task_labels = [control.string for control in pop_taskinfo_dialog_spec().controls]
    for label in (
        "Dataset name*",
        "Task name (no space)",
        "README",
        "Participant task description",
        "Participant instructions",
        "Authors",
        "References and links",
        "Task-relevant Cognitive Atlas term",
        "Task-relevant CogPO term",
        "Institution",
        "Department",
        "Institution location",
        "Cap manufacturer",
        "Cap model",
        "EEG reference location*",
        "EEG ground electrode location",
        "EEG montage system (10-20, 10-10, custom)",
        "EEG amplifier maker",
        "EEG amplifier model",
        "EEG amplifier serial #",
        "EEG acquisition software version",
        "Hardware filters",
        "Software filters*",
        "Line frequency (Hz)*",
    ):
        assert label in task_labels
    participant_labels = [control.string for control in pop_participantinfo_dialog_spec().controls]
    assert participant_labels[1] == "Subject code"
    event_labels = [control.string for control in pop_eventinfo_dialog_spec().controls]
    for label in ("onset", "duration", "sample", "value"):
        assert label in event_labels

    updated, command = pop_taskinfo(eeg, TaskName="sample-task")
    assert updated["etc"]["bids"]["task"]["TaskName"] == "sample-task"
    assert "pop_taskinfo" in command
    updated, command = pop_taskinfo(
        eeg,
        gui=True,
        renderer=_Renderer({"TaskName": "visual", "EEGReference": "average", "PowerLineFrequency": 3}),
    )
    assert command
    assert updated["etc"]["bids"]["task"]["TaskName"] == "visual"
    assert updated["etc"]["bids"]["task"]["PowerLineFrequency"] == "60"
    with pytest.raises(ValueError, match="pop_participantinfo: No subject ID found"):
        pop_participantinfo(eeg, gui=True, renderer=_Renderer({"participant_id": ""}))
    listed = _eeg()
    listed["subject"] = ["001"]
    captured: dict[str, object] = {}

    class _Capture(_Renderer):
        def run(self, spec, initial_values=None):
            captured["initial"] = dict(initial_values or {})
            return {"participant_id": captured["initial"]["participant_id"]}

    updated, _command = pop_participantinfo(listed, gui=True, renderer=_Capture(None))
    assert captured["initial"]["participant_id"] == "sub-001"
    assert updated["etc"]["bids"]["participant"]["participant_id"] == "sub-001"
    array_subject = _eeg()
    array_subject["subject"] = np.array(["002"])
    pop_participantinfo(array_subject, gui=True, renderer=_Capture(None))
    assert captured["initial"]["participant_id"] == "sub-002"
    updated, _command = pop_eventinfo(eeg, gui=True, renderer=_Renderer({"value": "stimulus code", "onset": ""}))
    assert updated["etc"]["bids"]["event"] == {"value": "stimulus code"}


def test_export_menu_uses_dialogs(monkeypatch):
    session = EEGPrepSession()
    session.store_current(_eeg())
    dispatcher = MenuActionDispatcher(session)

    seen = {}

    def _record(kind):
        def inner(*args, **kwargs):
            seen[kind] = args[1] if len(args) > 1 else kwargs.get("filename")
            return f"{kind}();"

        return inner

    monkeypatch.setattr("eegprep.functions.popfunc.pop_export.pop_export", _record("pop_export"))
    monkeypatch.setattr("eegprep.functions.popfunc.pop_writeeeg.pop_writeeeg", _record("pop_writeeeg"))
    dispatcher.dispatch("pop_export")
    dispatcher.dispatch("pop_writeeeg")
    assert seen == {"pop_export": None, "pop_writeeeg": None}


def test_electrode_basename_strips_task_and_desc():
    assert _electrode_basename("sub-01_ses-01_task-GoNogo_desc-preproc_run-01") == "sub-01_ses-01"
    assert _electrode_basename("sub-01_task-oddball") == "sub-01"


def test_import_dialog_uses_scanned_popup_and_listboxes(tmp_path):
    eeg_dir = tmp_path / "sub-01" / "ses-02" / "eeg"
    eeg_dir.mkdir(parents=True)
    (eeg_dir / "sub-01_ses-02_task-rest_run-2_recording-head_eeg.set").write_bytes(b"")
    controls = controls_by_tag(pop_importbids_dialog_spec(tmp_path))
    assert controls["bidstaskstr"].style == "popupmenu"
    assert controls["bidstaskstr"].string == "rest"
    assert controls["bidstaskstr"].enabled is False
    assert controls["bidsessionstr"].style == "listbox"
    assert controls["bidsessionstr"].string == "ses-02"
    assert controls["bidsrunsstr"].style == "listbox"
    assert controls["bidsrunsstr"].string == "2"
    assert controls["bidsrecordingsstr"].style == "listbox"
    assert controls["bidsrecordingsstr"].string == "head"


def test_study_export_asks_for_a_missing_task_after_the_options(tmp_path):
    titles = []

    class StudyRenderer:
        def run(self, spec, initial_values=None):
            titles.append(spec.title)
            controls = controls_by_tag(spec)
            if len(titles) == 1:
                assert "taskname" not in controls
                assert controls["changes"].style == "textarea"
                return {"outputfolder": str(tmp_path), "license": "CC0"}
            return None

    eeg = _eeg()
    result = pop_exportbids(
        [eeg],
        study={"datasetinfo": [{"subject": "01"}], "task": ""},
        require_study=True,
        gui=True,
        renderer=StudyRenderer(),
        return_com=True,
    )
    assert result == ("", "")
    assert titles == ["Export EEGLAB STUDY to BIDS -- pop_exportbids()", "Missing required information"]
    assert not list(tmp_path.iterdir())


@pytest.mark.gui
@pytest.mark.skipif(sys.platform != "linux", reason="reference geometry measured on Linux")
def test_bids_import_fits_the_session_and_run_filters(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6.QtWidgets")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    eeg_dir = tmp_path / "sub-01" / "ses-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (eeg_dir / "sub-01_ses-01_task-rest_run-1_eeg.set").touch()
    _, dialog, _ = QtDialogRenderer().build_dialog(pop_importbids_dialog_spec(tmp_path))
    try:
        assert dialog.height() == pytest.approx(352.29, abs=1)  # EEGLAB on Linux, session and run rows present.
    finally:
        dialog.close()


def test_validate_bids_uses_the_official_validator_when_it_is_installed(tmp_path, monkeypatch):
    root = Path(pop_exportbids(_eeg(), tmp_path / "bids"))
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/bids-validator" if name == "bids-validator" else None)

    def _run(command, **_kwargs):
        assert command[:2] == ["/usr/bin/bids-validator", "--json"]
        payload = json.dumps({"issues": {"errors": [{"reason": "bad electrodes"}], "warnings": []}})
        return subprocess.CompletedProcess(command, 1, stdout=payload, stderr="")

    monkeypatch.setattr("eegprep.plugins.EEG_BIDS.bids_tools.subprocess.run", _run)
    report = validate_bids(root)
    assert any("bad electrodes" in error for error in report["errors"])
    assert report["note"] is None


def test_validate_bids_says_when_only_the_sidecar_check_ran(tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _name: None)
    report = validate_bids(tmp_path / "missing")
    assert report["note"]
    assert "sidecar check only" in report["note"]
    assert "npm install -g bids-validator" in report["note"]


def test_pop_export_ok_keeps_the_dialog_precision_default(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc import qt as qt_module

    if qt_module.QtCore is None or qt_module.QtWidgets is None:
        pytest.skip("PySide6 Qt libraries unavailable in this environment")
    renderer = qt_module.QtDialogRenderer()
    _app, dialog, widgets = renderer.build_dialog(pop_export_dialog_spec())
    try:
        assert widgets["precision"].text() == "4"
        assert widgets["timeunit"].text() == "1E-3"
        destination = tmp_path / "defaults.txt"
        widgets["filename"].setText(str(destination))
        dialog.findChild(qt_module.QtWidgets.QPushButton, "ok").click()
        assert dialog.result() == qt_module.QtWidgets.QDialog.DialogCode.Accepted
        values = {tag: qt_module.QtDialogRenderer._read_widget(widget) for tag, widget in widgets.items()}
    finally:
        dialog.close()
    eeg = _eeg(data=np.array([[1.23456789, -2.5]]))
    eeg["pnts"] = 2
    eeg["nbchan"] = 1
    command = pop_export(eeg, renderer=_Renderer(values))
    text = destination.read_text(encoding="utf-8")
    assert "1.2346" in text
    assert "1.2345679" not in text
    assert "'precision', 4" in command

    _app, wizard, wizard_widgets = renderer.build_dialog(pop_exportbids_dialog_spec(task="oddball"))
    try:
        assert wizard_widgets["outputfolder"].text() == "BIDS_EXPORT"
        assert wizard_widgets["license"].text() == "Creative Common 0 (CC0)"
        assert wizard_widgets["taskname"].text() == "oddball"
    finally:
        wizard.close()
    _app, importer, import_widgets = renderer.build_dialog(pop_importbids_dialog_spec(tmp_path))
    try:
        assert import_widgets["folder"].text().replace("\\", "/").endswith("derivatives/eeglab")
    finally:
        importer.close()


def test_pop_export_dialog_shows_help():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc import qt as qt_module

    if qt_module.QtCore is None or qt_module.QtWidgets is None:
        pytest.skip("PySide6 Qt libraries unavailable in this environment")
    _app, dialog, _widgets = qt_module.QtDialogRenderer().build_dialog(pop_export_dialog_spec())
    try:
        dialog.show()
        assert dialog.findChild(qt_module.QtWidgets.QPushButton, "help") is not None
    finally:
        dialog.close()


def test_qt_export_dialogs_build(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc import qt as qt_module

    if qt_module.QtCore is None or qt_module.QtWidgets is None:
        pytest.skip("PySide6 Qt libraries unavailable in this environment")
    QtDialogRenderer = qt_module.QtDialogRenderer

    renderer = QtDialogRenderer()
    for spec in (
        pop_export_dialog_spec(),
        pop_writeeeg_dialog_spec(),
        pop_exportbids_dialog_spec(),
        pop_importbids_dialog_spec(tmp_path),
        pop_taskinfo_dialog_spec(),
        pop_participantinfo_dialog_spec(),
        pop_eventinfo_dialog_spec(),
    ):
        _app, dialog, widgets = renderer.build_dialog(spec)
        try:
            assert dialog.windowTitle() == spec.title
            assert widgets
        finally:
            dialog.close()


def test_reference_pop_export_decimal_places(eeglab_backend, eeglab_working_directory):
    data = np.array([[1.23456789, -2.5]], dtype=float)
    eeg = {"data": data, "nbchan": 1, "pnts": 2, "trials": 1, "srate": 100.0, "xmin": 0.0, "xmax": 0.01}
    python_path = eeglab_working_directory / "python_export.txt"
    pop_export(eeg, python_path, "precision", 7, "time", "off", "elec", "off", "transpose", "off")
    matlab_path = eeglab_working_directory / "matlab_export.txt"
    eeglab_backend(
        "pop_export",
        eeg,
        str(matlab_path),
        "precision",
        7,
        "time",
        "off",
        "elec",
        "off",
        "transpose",
        "off",
    )
    assert python_path.read_text(encoding="utf-8") == matlab_path.read_text(encoding="utf-8")


def test_reference_pop_expica_save_ascii(eeglab_backend, eeglab_working_directory):
    eeg = {"icaweights": np.array([[1.0, -0.5], [0.25, 2.0]]), "icasphere": np.eye(2)}
    python_path = eeglab_working_directory / "python_ica.txt"
    pop_expica(eeg, "weights", python_path)
    matlab_path = eeglab_working_directory / "matlab_ica.txt"
    eeglab_backend("pop_expica", eeg, "weights", str(matlab_path))
    assert python_path.read_text(encoding="utf-8") == matlab_path.read_text(encoding="utf-8")


def test_reference_pop_expevents_table(eeglab_backend, eeglab_working_directory):
    eeg = {
        "srate": 100.0,
        "event": [{"type": "square", "latency": 11.0, "urevent": 0}],
    }
    python_path = eeglab_working_directory / "python_events.txt"
    pop_expevents(eeg, python_path)
    matlab_path = eeglab_working_directory / "matlab_events.txt"
    matlab_eeg = _matlab_eeg(
        srate=100.0,
        event=np.array([("square", 11.0, 1.0)], dtype=[("type", object), ("latency", float), ("urevent", float)]),
    )
    eeglab_backend("pop_expevents", matlab_eeg, str(matlab_path), "samples")
    assert python_path.read_text(encoding="utf-8") == matlab_path.read_text(encoding="utf-8")


def test_reference_bids_importeventfile_uses_value(eeglab_backend, tmp_path):
    present = int(np.asarray(eeglab_backend("exist", "bids_importeventfile", "file")).reshape(-1)[0])
    if present == 0:
        pytest.skip("EEG-BIDS bids_importeventfile is not on the MATLAB path")
    events = tmp_path / "events.tsv"
    events.write_text(
        "onset\tduration\ttrial_type\tvalue\n0\t0\toddball\tstimulus\n1\t0\tstandard\tresponse\n",
        encoding="utf-8",
    )
    eeg = _matlab_eeg(srate=100.0, trials=1.0, pnts=200.0, data=np.zeros((1, 200)))
    imported = eeglab_backend("bids_importeventfile", eeg, str(events))
    event = imported["event"]
    if isinstance(event, dict):
        types = list(np.asarray(event["type"]).reshape(-1))
    else:
        types = [item["type"] for item in np.asarray(event).reshape(-1)]
    assert [str(item) for item in types] == ["stimulus", "response"]


@pytest.mark.parametrize("options", [{"subjects": "01"}, {"runs": "1"}, {"recordings": 0}, {"tasks": 0}], ids=str)
def test_reference_import_history_selects_the_same_files(eeglab_matlab_engine, filtered_bids_root, tmp_path, options):
    skip_without_matlab_plugin(eeglab_matlab_engine, "pop_importbids", "EEG-BIDS")
    out = tmp_path / "out"
    _study, alleeg, command = pop_importbids(
        filtered_bids_root, outputdir=out, bidsevent=False, return_com=True, **options
    )
    shutil.rmtree(out)
    eeglab_matlab_engine.eval(command, nargout=0)
    subjects = eeglab_matlab_engine.eval("strjoin({ALLEEG.subject}, ' ')", nargout=1)
    assert str(subjects).split() == _imported_subjects(alleeg)


def _edf_quantum(reader, channel=0):
    digital = reader.getDigitalMaximum(channel) - reader.getDigitalMinimum(channel)
    return (reader.getPhysicalMaximum(channel) - reader.getPhysicalMinimum(channel)) / digital


def test_reference_pop_writeeeg_edf_length(eeglab_backend, eeglab_working_directory):
    present = int(np.asarray(eeglab_backend("exist", "sopen", "file")).reshape(-1)[0])
    if present == 0:
        pytest.skip("Biosig sopen is not on the MATLAB path (pop_writeeeg.m:49)")
    pnts = 2112
    srate = 200.0
    data = np.zeros((1, pnts))
    events = [{"type": f"e{index}", "latency": float(index + 1)} for index in range(17)]
    python_eeg = _eeg(pnts=pnts, srate=srate, data=data, events=events)
    python_path = eeglab_working_directory / "python_recording.edf"
    pop_writeeeg(python_eeg, python_path, "TYPE", "EDF")
    matlab_eeg = _matlab_eeg(
        data=data,
        srate=srate,
        pnts=float(pnts),
        event=np.array(
            [(event["type"], event["latency"]) for event in events],
            dtype=[("type", object), ("latency", float)],
        ),
        chanlocs=np.array([("Fz",)], dtype=[("labels", object)]),
    )
    matlab_path = eeglab_working_directory / "matlab_recording.edf"
    eeglab_backend("pop_writeeeg", matlab_eeg, str(matlab_path), "TYPE", "EDF")
    python_reader = pyedflib.EdfReader(str(python_path))
    matlab_reader = pyedflib.EdfReader(str(matlab_path))
    try:
        assert python_reader.getNSamples()[0] == pnts
        record_samples = int(matlab_reader.samples_in_datarecord(0))
        padded = ((pnts + record_samples - 1) // record_samples) * record_samples
        matlab_signal = matlab_reader.readSignal(0)
        python_signal = python_reader.readSignal(0)
        assert matlab_reader.getNSamples()[0] == len(matlab_signal) == padded
        assert padded > pnts
        quantum = max(_edf_quantum(python_reader), _edf_quantum(matlab_reader))
        assert np.max(np.abs(python_signal - matlab_signal[:pnts])) <= quantum
        assert np.max(np.abs(matlab_signal[pnts:] - matlab_reader.getPhysicalMinimum(0))) <= _edf_quantum(matlab_reader)
    finally:
        python_reader.close()
        matlab_reader.close()
