from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pyedflib
import pytest
import scipy.io

from eegprep import pop_epoch, pop_load_frombids, pop_loadset, pop_saveset
from eegprep.plugins.EEG_BIDS.bids_preproc import _write_events_tsv
from tests.eeglab_tests.backend import skip_without_matlab_plugin
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.plugins.EEG_BIDS.raw import load_raw_eeg_file
from tests.fixtures import SAMPLE_DATASET_PATH

EDF_SRATE = 100
EDF_SECONDS = 10
# annotation onsets in seconds -> expected 1-based latencies 1, 101, 1000 (last sample)
EDF_ANNOTATIONS = [(0.0, "A"), (1.0, "B"), (9.99, "C")]


def _write_edf_bids_dataset(root: Path) -> Path:
    """Write a minimal EDF+ BIDS dataset with annotations and an events.tsv sidecar."""
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "edf", "BIDSVersion": "1.8.0"}))
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    t = np.arange(EDF_SRATE * EDF_SECONDS) / EDF_SRATE
    signals = [50 * np.sin(2 * np.pi * 10 * t), 50 * np.cos(2 * np.pi * 10 * t)]
    writer = pyedflib.EdfWriter(str(edf_path), len(signals), file_type=pyedflib.FILETYPE_EDFPLUS)
    writer.setSignalHeaders(
        [
            {
                "label": f"C{index}",
                "dimension": "uV",
                "sample_frequency": EDF_SRATE,
                "physical_min": -100,
                "physical_max": 100,
                "digital_min": -32768,
                "digital_max": 32767,
                "transducer": "",
                "prefilter": "",
            }
            for index in range(len(signals))
        ]
    )
    writer.writeSamples(signals)
    for onset, text in EDF_ANNOTATIONS:
        writer.writeAnnotation(onset, 0.5, text)
    writer.close()
    (eeg_dir / "sub-01_task-x_eeg.json").write_text(
        json.dumps({"TaskName": "x", "SamplingFrequency": EDF_SRATE, "EEGReference": "Cz", "PowerLineFrequency": 50})
    )
    (eeg_dir / "sub-01_task-x_channels.tsv").write_text("name\ttype\tunits\nC0\tEEG\tuV\nC1\tEEG\tuV\n")
    # A and B duplicate EDF annotations; D exists only in events.tsv
    (eeg_dir / "sub-01_task-x_events.tsv").write_text(
        "onset\tduration\ttrial_type\n0.0\t0.5\tA\n1.0\t0.5\tB\n5.0\t0.5\tD\n"
    )
    return edf_path


@pytest.mark.parametrize("cwd", ["ds/sub-02/eeg", "ds/sub-02", "ds", "."])
def test_pop_load_frombids_relative_path_uses_subject_sidecars(tmp_path: Path, monkeypatch, cwd: str) -> None:
    first = _write_edf_bids_dataset(tmp_path / "ds")
    eeg_dir = tmp_path / "ds/sub-02/eeg"
    eeg_dir.mkdir(parents=True)
    for source in first.parent.iterdir():
        shutil.copyfile(source, eeg_dir / source.name.replace("sub-01", "sub-02"))
    recording = eeg_dir / "sub-02_task-x_eeg.edf"
    sidecar = recording.with_suffix(".json")
    metadata = json.loads(sidecar.read_text())
    metadata["EEGReference"] = "Pz"
    sidecar.write_text(json.dumps(metadata))
    channels = eeg_dir / "sub-02_task-x_channels.tsv"
    channels.write_text(channels.read_text().replace("EEG", "MISC"))
    monkeypatch.chdir(tmp_path / cwd)

    eeg, report = pop_load_frombids(
        os.path.relpath(recording), infer_locations=False, return_report=True, verbose=False
    )
    full, full_report = pop_load_frombids(str(recording), infer_locations=False, return_report=True, verbose=False)

    assert eeg["subject"] == full["subject"] == "sub-02"
    assert eeg["etc"]["BIDS"] == full["etc"]["BIDS"]
    assert eeg["etc"]["BIDS"]["EEGReference"] == "Pz"
    assert [ch["type"] for ch in eeg["chanlocs"]] == [ch["type"] for ch in full["chanlocs"]] == ["MISC", "MISC"]
    assert [(ev["type"], ev["latency"]) for ev in eeg["event"]] == [(ev["type"], ev["latency"]) for ev in full["event"]]
    assert np.array_equal(eeg["data"], full["data"])
    assert Path(report["ChanlocsFrom"]) == channels.relative_to(tmp_path / "ds")
    assert Path(report["EventsFrom"]) == Path("sub-02/eeg/sub-02_task-x_events.tsv")
    for key in ("ChanlocsFrom", "EventsFrom", "Warnings"):
        assert report[key] == full_report[key]


def test_raw_edf_loader_returns_one_based_event_latencies(tmp_path: Path) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    eeg, srate, _report = load_raw_eeg_file(str(edf_path), dtype=np.float64)

    assert srate == EDF_SRATE
    assert eeg["pnts"] == EDF_SRATE * EDF_SECONDS
    assert [event["type"] for event in eeg["event"]] == ["A", "B", "C"]
    assert [int(event["latency"]) for event in eeg["event"]] == [1, 101, 1000]


def test_pop_load_frombids_duration_is_duration_times_srate(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "duration", "BIDSVersion": "1.8.0"}))
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    samples = np.zeros(EDF_SRATE * EDF_SECONDS)
    writer = pyedflib.EdfWriter(str(edf_path), 1, file_type=pyedflib.FILETYPE_EDF)
    writer.setSignalHeaders(
        [
            {
                "label": "Cz",
                "dimension": "uV",
                "sample_frequency": EDF_SRATE,
                "physical_min": -100,
                "physical_max": 100,
                "digital_min": -32768,
                "digital_max": 32767,
                "transducer": "",
                "prefilter": "",
            }
        ]
    )
    writer.writeSamples([samples])
    writer.close()
    (eeg_dir / "sub-01_task-x_eeg.json").write_text(
        json.dumps({"TaskName": "x", "SamplingFrequency": EDF_SRATE, "EEGReference": "Cz", "PowerLineFrequency": 50})
    )
    (eeg_dir / "sub-01_task-x_channels.tsv").write_text("name\ttype\tunits\nCz\tEEG\tuV\n")
    # 0 stays 0, 1.5 samples stays 1.5, n/a stays missing. 0.5 s is an exact 50 samples.
    (eeg_dir / "sub-01_task-x_events.tsv").write_text(
        "onset\tduration\ttrial_type\n0.0\t0\tzero\n0.015\t0.015\tfrac\n1.0\tn/a\tmissing\n2.0\t0.5\thalf\n"
    )

    imported = pop_load_frombids(str(edf_path), verbose=False)
    by_type = {str(event["type"]): event["duration"] for event in imported["event"]}
    expected = EDF_SRATE * np.array([0.0, 0.015, np.nan, 0.5])

    assert list(by_type) == ["zero", "frac", "missing", "half"]
    np.testing.assert_allclose(
        [by_type["zero"], by_type["frac"], by_type["missing"], by_type["half"]],
        expected,
        equal_nan=True,
    )
    np.testing.assert_allclose([event["latency"] for event in imported["event"]], [1, 2.5, 101, 201], rtol=0, atol=1e-9)


def _save_bids_recording(root: Path, eeg: dict, srate: int) -> tuple[Path, Path]:
    eeg["srate"] = srate
    eeg["xmax"] = (eeg["pnts"] - 1) / srate
    eeg["times"] = np.linspace(0, eeg["xmax"] * 1000, eeg["pnts"])

    eeg["urevent"] = []
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "onsets", "BIDSVersion": "1.8.0"}))
    recording = eeg_dir / "sub-01_task-rest_eeg.set"
    events = eeg_dir / "sub-01_task-rest_events.tsv"
    pop_saveset(eeg, str(recording))
    return recording, events


@pytest.fixture(params=[128, 300, 1000, 5000])
def bids_onset_recording(request, tmp_path: Path):
    srate = request.param
    eeg = pop_loadset(SAMPLE_DATASET_PATH)

    # The whole sample error at 300 and 5000 Hz depends on keeping all 30,504 samples.
    rng = np.random.default_rng(srate)
    whole = rng.choice(np.arange(1, eeg["pnts"] + 1), 400, replace=False)
    fractional = rng.uniform(1, eeg["pnts"], 100)
    saved = np.sort(np.concatenate([whole, fractional]))
    eeg["event"] = np.array([{"type": "x", "latency": lat, "duration": 0.0} for lat in saved], dtype=object)

    recording, events = _save_bids_recording(tmp_path, eeg, srate)
    _write_events_tsv(eeg, str(events))

    imported, report = pop_load_frombids(str(recording), verbose=False, return_report=True)
    assert report["NumEventsFromBids"] == len(saved)
    return recording, events, srate, saved, imported


def test_pop_load_frombids_round_trips_onsets(bids_onset_recording) -> None:
    _, events, srate, saved, imported = bids_onset_recording
    loaded = [event["latency"] for event in imported["event"]]
    onsets = np.array([float(row.split("\t")[0]) for row in events.read_text().splitlines()[1:]])
    np.testing.assert_allclose(loaded, saved, rtol=0, atol=1e-9)
    np.testing.assert_array_equal(loaded, onsets * srate + 1)


@pytest.fixture(params=["type", "trial_type", "trial_type\ttype", "Type", "TRIAL_TYPE"])
def bids_label_recording(tmp_path, request):
    recording = _write_edf_bids_dataset(tmp_path)
    events = recording.with_name("sub-01_task-x_events.tsv")
    header = request.param
    rows = "0\t0\tA\tX\n1\t0\tB\tY\n" if "\t" in header else "0\t0\tA\n1\t0\tB\n"
    events.write_text(f"onset\tduration\t{header}\n{rows}")
    eeg, report = pop_load_frombids(str(recording), eventtype="trial_type", infer_locations=False, return_report=True)
    return events, eeg, report


def test_pop_load_frombids_trial_type_labels(bids_label_recording):
    _, eeg, report = bids_label_recording
    for field in ("event", "urevent"):
        assert [event["type"] for event in eeg[field]] == ["A", "B"]
    assert not any("importing as ''" in warning for warning in report["Warnings"])


@pytest.mark.parametrize("extra", ["", "\ttrial_type"])
def test_pop_load_frombids_explicit_type(tmp_path, extra):
    recording = _write_edf_bids_dataset(tmp_path)
    events = recording.with_name("sub-01_task-x_events.tsv")
    row = "X\tA" if extra else "X"
    events.write_text(f"onset\tduration\ttype{extra}\n0\t0\t{row}\n")
    eeg = pop_load_frombids(str(recording), eventtype="type", infer_locations=False)
    for field in ("event", "urevent"):
        assert [event["type"] for event in eeg[field]] == ["X"]


def test_pop_load_frombids_trial_type_matches_matlab(bids_label_recording, eeglab_matlab_engine):
    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")
    events, eeg, _ = bids_label_recording
    tsv = events.as_posix().replace("'", "''")
    eeglab_matlab_engine.eval(
        f"EEG = eeg_emptyset; EEG.srate = {EDF_SRATE}; EEG.trials = 1; EEG.pnts = {EDF_SRATE * EDF_SECONDS}; "
        f"EEG = bids_importeventfile(EEG, '{tsv}', 'eventtype', 'trial_type'); ",
        nargout=0,
    )
    labels = json.loads(eeglab_matlab_engine.eval("jsonencode({EEG.event.type})", nargout=1))
    assert [event["type"] for event in eeg["event"]] == labels


def test_pop_load_frombids_onsets_match_matlab(bids_onset_recording, eeglab_matlab_engine, tmp_path: Path) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")
    recording, events, _, _, imported = bids_onset_recording
    output = tmp_path / "latencies.mat"
    file, tsv, mat = (path.as_posix().replace("'", "''") for path in (recording, events, output))
    eeglab_matlab_engine.eval(
        f"EEG = pop_loadset('{file}'); "
        f"EEG = bids_importeventfile(EEG, '{tsv}', 'eventtype', 'trial_type'); "
        "latencies = double([EEG.event.latency]); "
        "epoched = pop_epoch(EEG, {'x'}, [0 0.01], 'epochinfo', 'yes'); "
        "data = epoched.data; "
        f"save('{mat}', 'latencies', 'data', '-v7'); "
        "clear EEG latencies epoched data;",
        nargout=0,
    )
    reference = scipy.io.loadmat(output)
    loaded = [event["latency"] for event in imported["event"]]
    np.testing.assert_array_equal(loaded, reference["latencies"].ravel())
    epochs, _ = pop_epoch(imported, ["x"], [0, 0.01])
    np.testing.assert_array_equal(epochs["data"], reference["data"])


def test_pop_load_frombids_skips_missing_onset_before_epoching(tmp_path: Path) -> None:
    recording = _write_edf_bids_dataset(tmp_path)
    recording.with_name("sub-01_task-x_events.tsv").write_text(
        "onset\tduration\ttrial_type\tlabel\n0.015\t0.1\tX\tfirst\nn/a\t0.3\tX\tmissing\n1\t0.2\tX\tlast\n"
    )
    eeg, report = pop_load_frombids(str(recording), verbose=False, return_report=True)
    epochs, _ = pop_epoch(eeg, ["X"], [0, 0.03])
    assert epochs["trials"] == 2
    assert report["NumEventsFromBids"] == 2
    assert [(e["type"], e["latency"], e["duration"], e["label"]) for e in eeg["event"]] == [
        ("X", 2.5, 10, "first"),
        ("X", 101, 20, "last"),
    ]
    assert [e["urevent"] for e in eeg["event"]] == [0, 2]
    assert [(e["duration"], e["label"]) for e in eeg["urevent"]] == [(10, "first"), (30, "missing"), (20, "last")]
    np.testing.assert_array_equal([e["latency"] for e in eeg["urevent"]], [2.5, np.nan, 101])
    assert ["removed 1 event" in message for message in report["Warnings"]].count(True) == 1


@pytest.fixture
def bids_embedded_recording(tmp_path: Path):
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    eeg["event"] = np.array([{"type": "emb", "latency": lat} for lat in (10, 2000)], dtype=object)
    recording, events = _save_bids_recording(tmp_path, eeg, 128)
    eeg["urevent"] = np.array([event.copy() for event in eeg["event"]], dtype=object)
    for index, event in enumerate(eeg["event"], start=1):
        event["urevent"] = index
    pop_saveset(eeg, str(recording))
    return recording, events


@pytest.mark.parametrize("mode", ["replace", "merge", "append"])
@pytest.mark.parametrize(
    "rows",
    [
        "onset\tduration\ttrial_type\n",
        "onset\tduration\ttrial_type\tsample\n",
        "onset\tduration\ttrial_type\nn/a\t0.1\tX\nn/a\t0.2\tY\n",
    ],
)
def test_pop_load_frombids_without_usable_onsets(
    bids_embedded_recording, caplog: pytest.LogCaptureFixture, rows: str, mode: str
) -> None:
    recording, events = bids_embedded_recording
    events.write_text(rows)
    with caplog.at_level("ERROR", logger="eegprep.functions.popfunc.pop_load_frombids"):
        loaded, report = pop_load_frombids(str(recording), bidsevent=mode, verbose=False, return_report=True)

    embedded = [("emb", 10), ("emb", 2000)]
    expected = [] if mode == "replace" else embedded
    assert [(e["type"], e["latency"]) for e in loaded["event"]] == expected
    assert [(e["type"], e["latency"]) for e in loaded["urevent"]] == embedded
    assert report["NumEventsFromBids"] == 0
    assert report["NumEventsFromEEGFile"] == len(expected)
    assert not caplog.records
    if mode == "replace":
        assert len(report["Warnings"]) == 1
        assert "removed the 2 events" in report["Warnings"][0]
    else:
        assert not report["Warnings"]


@pytest.mark.parametrize("rows", ["duration\ttrial_type\n0.1\tX\n", ""])
def test_pop_load_frombids_invalid_events_file(
    bids_embedded_recording, caplog: pytest.LogCaptureFixture, rows: str
) -> None:
    recording, events = bids_embedded_recording
    events.write_text(rows)
    with caplog.at_level("ERROR", logger="eegprep.functions.popfunc.pop_load_frombids"):
        loaded = pop_load_frombids(str(recording), verbose=False)

    assert [(e["type"], e["latency"]) for e in loaded["event"]] == [("emb", 10), ("emb", 2000)]
    assert "Failed to load BIDS events file" in caplog.text


def test_pop_load_frombids_header_only_events_match_matlab(
    bids_embedded_recording, eeglab_matlab_engine, tmp_path: Path
) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")
    recording, events = bids_embedded_recording
    events.write_text("onset\tduration\ttrial_type\n")
    loaded = pop_load_frombids(str(recording), verbose=False)
    output = tmp_path / "counts.mat"
    file, tsv, mat = (path.as_posix().replace("'", "''") for path in (recording, events, output))
    eeglab_matlab_engine.eval(
        f"EEG = pop_loadset('{file}'); "
        f"EEG = bids_importeventfile(EEG, '{tsv}', 'eventtype', 'trial_type'); "
        "EEG = eeg_checkset(EEG); "
        "counts = [numel(EEG.event) numel(EEG.urevent)]; "
        f"save('{mat}', 'counts', '-v7'); "
        "clear EEG counts;",
        nargout=0,
    )
    np.testing.assert_array_equal(
        [len(loaded["event"]), len(loaded["urevent"])], scipy.io.loadmat(output)["counts"].ravel()
    )


def test_pop_load_frombids_merge_matches_rounded_onsets_at_512_hz(tmp_path: Path) -> None:
    srate = 512
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    rng = np.random.default_rng(srate)
    latencies = np.sort(rng.choice(np.arange(10, eeg["pnts"] + 1), 200, replace=False))
    kinds = ("A", "B", "C", "D")
    embedded = [(kinds[i % len(kinds)], int(lat)) for i, lat in enumerate(latencies)]
    eeg["event"] = np.array([{"type": kind, "latency": lat} for kind, lat in embedded], dtype=object)
    recording, events = _save_bids_recording(tmp_path, eeg, srate)

    lines = ["onset\tduration\ttrial_type"] + [f"{(lat - 1) / srate:.6f}\t0\t{kind}" for kind, lat in embedded]
    events.write_text("\n".join(lines) + "\n")
    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert report["NumEventsFromBids"] == 0
    assert [(e["type"], int(e["latency"])) for e in merged["event"]] == embedded

    events.write_text("\n".join([*lines, "0.001953\t0\tA"]) + "\n")
    merged_extra, report_extra = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert report_extra["NumEventsFromBids"] == 1
    assert len(merged_extra["event"]) == len(embedded) + 1
    assert (merged_extra["event"][0]["type"], merged_extra["event"][0]["latency"]) == ("A", 0.001953 * srate + 1)


def test_pop_load_frombids_merge_matches_fractional_sample_values(tmp_path: Path) -> None:
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    embedded = [("square", 129.00875), ("rt", 267.548)]
    eeg["event"] = np.array([{"type": kind, "latency": lat} for kind, lat in embedded], dtype=object)
    recording, events = _save_bids_recording(tmp_path, eeg, 128)
    lines = [
        "onset\tduration\tsample\tvalue",
        "1.000068359\t0\t128.0087\tsquare",
        "2.08240625\t0\t266.5481\trt",
    ]
    events.write_text("\n".join(lines) + "\n")

    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert report["EventTimingSource"] == "sample"
    assert report["NumEventsFromBids"] == 0
    assert [(e["type"], e["latency"]) for e in merged["event"]] == embedded

    events.write_text("\n".join([*lines, "3.0\t0\t384.7\trt"]) + "\n")
    merged_extra, report_extra = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert report_extra["NumEventsFromBids"] == 1
    assert [(e["type"], e["latency"]) for e in merged_extra["event"]] == [*embedded, ("rt", 385.7)]


@pytest.mark.parametrize("with_later_event", [False, True])
def test_pop_load_frombids_merge_matches_set_events_with_roundoff(tmp_path: Path, with_later_event: bool) -> None:
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    embedded = [("A", 1), ("B", 15)]
    rows = "onset\tduration\ttrial_type\n0\t0\tA\n0.05\t0\tD\n0.14\t0\tB\n"
    if with_later_event:
        embedded.append(("C", 101))
        rows += "1\t0\tC\n"
    eeg["event"] = np.array([{"type": kind, "latency": lat} for kind, lat in embedded], dtype=object)
    recording, events = _save_bids_recording(tmp_path, eeg, 100)
    events.write_text(rows)

    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert [(e["type"], e["latency"]) for e in merged["event"]] == [("A", 1), ("D", 6), *embedded[1:]]
    assert report["NumEventsFromBids"] == 1


@pytest.mark.parametrize(
    ("embedded", "rows", "expected", "added"),
    [
        pytest.param(
            [("B", 15), ("A", 1)],
            "0\t0\tA\n0.05\t0\tB\n0.14\t0\tB\n",
            [("A", 1), ("B", 6), ("B", 15)],
            1,
            id="not_in_order",
        ),
        pytest.param(
            [("B", 15), ("C", np.nan), ("A", 1)],
            "0\t0\tA\n0.14\t0\tB\n",
            [("B", 15), ("C", np.nan), ("A", 1)],
            0,
            id="missing_latency",
        ),
        pytest.param(
            [("A", 1), ("X", 15), ("B", 15)], "0.14\t0\tB\n", [("A", 1), ("X", 15), ("B", 15)], 0, id="shared_latency"
        ),
        pytest.param(
            [("A", 1), ("B", 15)], "0.13\t0\tB\n0.14\t0\tB\n", [("A", 1), ("B", 14), ("B", 15)], 1, id="next_sample"
        ),
    ],
)
def test_pop_load_frombids_merge_matches_type_and_latency(
    tmp_path: Path, embedded: list[tuple[str, float]], rows: str, expected: list[tuple[str, float]], added: int
) -> None:
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    eeg["event"] = np.array([{"type": kind, "latency": lat} for kind, lat in embedded], dtype=object)
    recording, events = _save_bids_recording(tmp_path, eeg, 100)
    events.write_text("onset\tduration\ttrial_type\n" + rows)

    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)

    assert [(e["type"], e["latency"]) for e in merged["event"]] == [
        (kind, pytest.approx(lat, nan_ok=True)) for kind, lat in expected
    ]
    assert report["NumEventsFromBids"] == added


def test_pop_load_frombids_sample_timing_without_duration(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    (edf_path.parent / "sub-01_task-x_events.tsv").write_text("onset\ttrial_type\tsample\n0.015\tD\t3\n0.065\tE\t9\n")

    imported = pop_load_frombids(str(edf_path), verbose=False)

    assert [(event["type"], int(event["latency"]), event["duration"]) for event in imported["event"]] == [
        ("D", 4, 0.0),
        ("E", 10, 0.0),
    ]


def _write_sample_field_dataset(root: Path, samples: tuple[str, str] | None) -> tuple[Path, Path]:
    edf_path = _write_edf_bids_dataset(root)
    events_path = edf_path.with_name("sub-01_task-x_events.tsv")
    if samples is None:
        events_path.write_text("onset\tduration\ttrial_type\tlabel\n0.015\t0.015\tD\ta\n0.065\t0\tE\tb\n")
    else:
        events_path.write_text(
            "onset\tduration\ttrial_type\tsample\tlabel\n"
            f"0.015\t0.015\tD\t{samples[0]}\ta\n"
            f"0.065\t0\tE\t{samples[1]}\tb\n"
        )
    return edf_path, events_path


@pytest.mark.parametrize(
    ("samples", "expected"),
    [
        (("3", "9"), {"D": 4.0, "E": 10.0}),
        (("3", "n/a"), {"D": 4.0, "E": None}),
        (("3.25", "9"), {"D": 4.25, "E": 10.0}),
        (("n/a", "n/a"), None),
        (None, None),
    ],
)
def test_pop_load_frombids_sample_field(tmp_path: Path, samples, expected) -> None:
    edf_path, _ = _write_sample_field_dataset(tmp_path, samples)
    imported = pop_load_frombids(str(edf_path), verbose=False)

    for field in ("event", "urevent"):
        by_type = {event["type"]: event for event in imported[field]}
        assert by_type.keys() == {"D", "E"}
        if expected is None:
            assert all("sample" not in event for event in imported[field])
            continue
        for event_type, value in expected.items():
            sample = by_type[event_type]["sample"]
            if value is None:
                assert np.size(sample) == 0
            else:
                assert sample == value


@pytest.mark.parametrize("sample_e", ["n/a", "9"])
def test_sample_field_matches_matlab_bids_importeventfile(eeglab_matlab_engine, tmp_path: Path, sample_e: str) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")
    edf_path, events_path = _write_sample_field_dataset(tmp_path, ("3", sample_e))
    imported = pop_load_frombids(str(edf_path), verbose=False)
    mat_path = tmp_path / "samples.mat"
    events = events_path.as_posix().replace("'", "''")
    mat = mat_path.as_posix().replace("'", "''")
    eeglab_matlab_engine.eval(
        "EEG = eeg_emptyset; EEG.srate = 100; EEG.data = zeros(1,1000); EEG = eeg_checkset(EEG); "
        f"EEG = bids_importeventfile(EEG, '{events}', 'eventtype', 'trial_type'); "
        "types = {EEG.event.type}; s = {EEG.event.sample}; s(cellfun(@isempty, s)) = {NaN}; samples = [s{:}]; "
        f"save('{mat}', 'types', 'samples', '-v7');",
        nargout=0,
    )

    saved = scipy.io.loadmat(mat_path, squeeze_me=True)
    types = _saved_strings(saved["types"])
    by_type = {event["type"]: event["sample"] for event in imported["event"]}
    assert by_type.keys() == set(types)
    samples = [by_type[t] if np.size(by_type[t]) else np.nan for t in types]
    np.testing.assert_array_equal(samples, saved["samples"])


def test_pop_load_frombids_merge_deduplicates_raw_and_tsv_events(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)

    merged = pop_load_frombids(str(edf_path), bidsevent="merge", verbose=False)
    assert [(event["type"], int(event["latency"])) for event in merged["event"]] == [
        ("A", 1),
        ("B", 101),
        ("D", 501),
        ("C", 1000),
    ]
    _assert_urevent_links(merged)

    appended = pop_load_frombids(str(edf_path), bidsevent="append", verbose=False)
    assert [(event["type"], int(event["latency"])) for event in appended["event"]] == [
        ("A", 1),
        ("A", 1),
        ("B", 101),
        ("B", 101),
        ("D", 501),
        ("C", 1000),
    ]
    _assert_urevent_links(appended)


# (sample of event E, expected latency of E). D always has sample 3, so latency 4.
MISSING_SAMPLE_CASES = [("n/a", 7.5), ("9", 10.0)]


def _write_sample_events_dataset(root: Path, sample: str) -> Path:
    edf_path = _write_edf_bids_dataset(root)
    edf_path.with_name("sub-01_task-x_events.tsv").write_text(
        f"onset\tduration\ttrial_type\tsample\n0.015\t0.015\tD\t3\n0.065\t0\tE\t{sample}\n"
    )
    return edf_path


def _write_set_sample_bids_dataset(root: Path, srate: int, embedded: list[tuple[str, float]]) -> tuple[Path, Path]:
    from eegprep import pop_loadset, pop_saveset
    from tests.fixtures import SAMPLE_DATASET_PATH

    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    eeg["srate"] = srate
    eeg["xmax"] = (eeg["pnts"] - 1) / srate
    eeg["times"] = np.linspace(0, eeg["xmax"] * 1000, eeg["pnts"])
    eeg["event"] = np.array([{"type": kind, "latency": lat, "duration": 0.0} for kind, lat in embedded], dtype=object)
    eeg["urevent"] = []
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "sample", "BIDSVersion": "1.8.0"}))
    recording = eeg_dir / "sub-01_task-rest_eeg.set"
    pop_saveset(eeg, str(recording))
    return recording, eeg_dir / "sub-01_task-rest_events.tsv"


def _write_300hz_missing_sample_tsv(events_path: Path) -> np.ndarray:
    texts = [repr(k / 300) for k in range(1, 387)]
    rows = ["onset\tduration\ttrial_type\tsample", "0\t0\tstart\t0"]
    rows.extend(f"{text}\t0\tx\tn/a" for text in texts)
    events_path.write_text("\n".join(rows) + "\n")
    return np.array([1.0, *(float(text) * 300 + 1 for text in texts)])


@pytest.mark.parametrize(("sample", "expected"), MISSING_SAMPLE_CASES)
def test_pop_load_frombids_uses_onset_for_a_missing_sample(tmp_path: Path, sample: str, expected: float) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_sample_events_dataset(tmp_path, sample)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        imported = pop_load_frombids(str(edf_path), verbose=False)

    assert [str(event["type"]) for event in imported["event"]] == ["D", "E"]
    np.testing.assert_array_equal([event["latency"] for event in imported["event"]], [4.0, expected])


def test_pop_load_frombids_skips_row_missing_sample_and_onset(tmp_path: Path) -> None:
    from eegprep import pop_epoch, pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    edf_path.with_name("sub-01_task-x_events.tsv").write_text(
        "onset\tduration\ttrial_type\tsample\tlabel\n"
        "0.015\t0.01\tD\t3\tfirst\n"
        "n/a\t0.02\tE\tn/a\tdropped\n"
        "0.07\t0.03\tF\tn/a\tthird\n"
    )
    imported, report = pop_load_frombids(str(edf_path), verbose=False, return_report=True)
    assert report["EventTimingSource"] == "sample"
    assert report["NumEventsFromBids"] == 2
    assert [
        (str(e["type"]), float(e["latency"]), float(e["duration"]), str(e["label"])) for e in imported["event"]
    ] == [
        ("D", 4.0, 1.0, "first"),
        ("F", 8.0, 3.0, "third"),
    ]
    assert [e["urevent"] for e in imported["event"]] == [0, 2]
    assert [(str(e["type"]), float(e["duration"]), str(e["label"])) for e in imported["urevent"]] == [
        ("D", 1.0, "first"),
        ("E", 2.0, "dropped"),
        ("F", 3.0, "third"),
    ]
    np.testing.assert_array_equal([e["latency"] for e in imported["urevent"]], [4, np.nan, 8])
    assert ["removed 1 event" in message for message in report["Warnings"]].count(True) == 1
    epochs, _ = pop_epoch(imported, ["D", "E", "F"], [0, 0.05])
    assert epochs["trials"] == 2

    merged, merge_report = pop_load_frombids(str(edf_path), bidsevent="merge", verbose=False, return_report=True)
    assert merge_report["NumEventsFromBids"] == 2
    assert [(str(e["type"]), float(e["latency"])) for e in merged["event"]] == [
        ("A", 1.0),
        ("D", 4.0),
        ("F", 8.0),
        ("B", 101.0),
        ("C", 1000.0),
    ]


def test_pop_load_frombids_300hz_missing_sample_onsets_are_exact(tmp_path: Path) -> None:
    from eegprep import pop_epoch, pop_load_frombids

    recording, events_path = _write_set_sample_bids_dataset(tmp_path, 300, [])
    expected = _write_300hz_missing_sample_tsv(events_path)
    imported = pop_load_frombids(str(recording), verbose=False)

    np.testing.assert_array_equal([float(event["latency"]) for event in imported["event"]], expected)
    epochs, _ = pop_epoch(imported, ["x"], [0, 0.01])
    assert epochs["trials"] == 386
    for trial in range(386):
        start = int(np.floor(expected[trial + 1])) - 1
        np.testing.assert_array_equal(epochs["data"][:, :, trial], imported["data"][:, start : start + 3])


@pytest.mark.parametrize("with_all_na_sample", [False, True])
def test_pop_load_frombids_onset_only_300hz_latencies_do_not_shift(tmp_path: Path, with_all_na_sample: bool) -> None:
    from eegprep import pop_load_frombids

    recording, events_path = _write_set_sample_bids_dataset(tmp_path, 300, [])
    header = "onset\tduration\ttrial_type\tsample" if with_all_na_sample else "onset\tduration\ttrial_type"
    suffix = "\tn/a" if with_all_na_sample else ""
    rows = [header, *(f"{k / 300!r}\t0\tx{suffix}" for k in range(1, 9))]
    events_path.write_text("\n".join(rows) + "\n")

    imported, report = pop_load_frombids(str(recording), verbose=False, return_report=True)
    assert report["EventTimingSource"] == "onset"
    np.testing.assert_array_equal(
        [float(event["latency"]) for event in imported["event"]],
        np.arange(2.0, 10.0),
    )


@pytest.mark.parametrize("with_later_event", [False, True])
def test_pop_load_frombids_merge_matches_set_events_with_missing_sample(tmp_path: Path, with_later_event: bool) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    embedded: list[tuple[str, float]] = [("A", 1.0), ("B", 15.0)]
    if with_later_event:
        embedded.append(("C", 101.0))
    recording, events_path = _write_set_sample_bids_dataset(tmp_path, 100, embedded)
    events_path.write_text("onset\tduration\ttrial_type\tsample\n0\t0\tA\t0\n0.05\t0\tD\t5\n0.14\t0\tB\tn/a\n")

    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert [(str(e["type"]), float(e["latency"])) for e in merged["event"]] == [("A", 1.0), ("D", 6.0), *embedded[1:]]
    assert report["NumEventsFromBids"] == 1


@pytest.mark.parametrize("stored_history", [False, True])
@pytest.mark.parametrize("sample", ["128.0087", "128"])
def test_pop_load_frombids_merge_matches_rounded_sample_values(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, sample: str, stored_history: bool
) -> None:
    from eegprep import pop_loadset, pop_saveset
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    recording, events_path = _write_set_sample_bids_dataset(tmp_path, 128, [("square", 129.00875)])
    events_path.write_text(f"onset\tduration\ttrial_type\tsample\n1.000068359\t0\tsquare\t{sample}\n")
    history = [("square", 129.00875)]
    if stored_history:
        history.insert(0, ("rejected", 50.0))
        eeg = pop_loadset(str(recording))
        eeg["urevent"] = np.array([{"type": kind, "latency": lat} for kind, lat in history], dtype=object)
        eeg["event"][0]["urevent"] = 1
        pop_saveset(eeg, str(recording))

    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert [(str(e["type"]), float(e["latency"])) for e in merged["event"]] == [("square", 129.00875)]
    assert report["NumEventsFromBids"] == 0

    events_path.write_text(
        f"onset\tduration\ttrial_type\tsample\nn/a\t0\tsquare\tn/a\n1.000068359\t0\tsquare\t{sample}\n"
    )
    caplog.clear()
    merged_after_drop, report_after_drop = pop_load_frombids(
        str(recording), bidsevent="merge", verbose=False, return_report=True
    )
    assert [(str(e["type"]), float(e["latency"])) for e in merged_after_drop["event"]] == [("square", 129.00875)]
    assert report_after_drop["NumEventsFromBids"] == 0
    assert "removed 1 event(s) without a latency" in caplog.text
    pop_saveset(merged_after_drop, str(tmp_path / "merged.set"))
    for eeg in (merged_after_drop, pop_loadset(str(tmp_path / "merged.set"))):
        assert [str(original["type"]) for original in eeg["urevent"]] == [*(kind for kind, _ in history), "square"]
        np.testing.assert_array_equal(
            [float(original["latency"]) for original in eeg["urevent"]], [*(lat for _, lat in history), np.nan]
        )
        assert [int(event["urevent"]) for event in eeg["event"]] == [len(history) - 1]
        assert len({frozenset(original) for original in eeg["urevent"]}) == 1


@pytest.mark.parametrize(
    ("events_tsv", "timing_source"),
    [
        ("onset\tduration\ttrial_type\n1.000068359\t0\tsquare\n", "onset"),
        (
            "onset\tduration\ttrial_type\tsample\n1.000068359\t0\tsquare\t128\n236.3047559\t0\tsquare\tn/a\n",
            "sample",
        ),
    ],
)
def test_pop_load_frombids_merge_matches_rounded_onset_values(
    tmp_path: Path, events_tsv: str, timing_source: str
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    embedded = [("square", 129.00875), ("square", 30248.00875)]
    recording, events_path = _write_set_sample_bids_dataset(tmp_path, 128, embedded)
    events_path.write_text(events_tsv)

    merged, report = pop_load_frombids(str(recording), bidsevent="merge", verbose=False, return_report=True)
    assert report["EventTimingSource"] == timing_source
    assert [(str(e["type"]), float(e["latency"])) for e in merged["event"]] == embedded
    assert report["NumEventsFromBids"] == 0


@pytest.mark.parametrize(("sample", "expected"), MISSING_SAMPLE_CASES)
def test_missing_sample_latencies_match_matlab_bids_importeventfile(
    eeglab_matlab_engine, tmp_path: Path, sample: str, expected: float
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")
    edf_path = _write_sample_events_dataset(tmp_path, sample)
    python_latency = [float(event["latency"]) for event in pop_load_frombids(str(edf_path), verbose=False)["event"]]

    events = str(edf_path.with_name("sub-01_task-x_events.tsv")).replace("\\", "/").replace("'", "''")
    mat_path = tmp_path / "matlab_latencies.mat"
    mat = str(mat_path).replace("\\", "/").replace("'", "''")
    eeglab_matlab_engine.eval(
        "EEG = eeg_emptyset; EEG.srate = 100; EEG.data = zeros(1, 1000); EEG = eeg_checkset(EEG); "
        f"EEG = bids_importeventfile(EEG, '{events}', 'eventtype', 'trial_type'); "
        "latencies = double([EEG.event.latency]); "
        f"save('{mat}', 'latencies', '-v7'); "
        "clear EEG latencies;",
        nargout=0,
    )
    matlab_latency = np.atleast_1d(scipy.io.loadmat(mat_path, squeeze_me=True)["latencies"]).astype(float)

    np.testing.assert_array_equal(matlab_latency, [4.0, expected])
    np.testing.assert_array_equal(python_latency, matlab_latency)


def test_missing_sample_300hz_and_nan_match_matlab_bids_importeventfile(eeglab_matlab_engine, tmp_path: Path) -> None:
    from eegprep import pop_epoch, pop_load_frombids

    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")

    nan_root = tmp_path / "nan_case"
    edf_path = _write_edf_bids_dataset(nan_root)
    nan_tsv = edf_path.with_name("sub-01_task-x_events.tsv")
    nan_tsv.write_text(
        "onset\tduration\ttrial_type\tsample\n0.015\t0.01\tD\t3\nn/a\t0.02\tE\tn/a\n0.07\t0.03\tF\tn/a\n"
    )
    nan_imported = pop_load_frombids(str(edf_path), verbose=False)

    rate_root = tmp_path / "rate_case"
    recording, rate_tsv = _write_set_sample_bids_dataset(rate_root, 300, [])
    _write_300hz_missing_sample_tsv(rate_tsv)
    rate_imported = pop_load_frombids(str(recording), verbose=False)
    py_epochs, _ = pop_epoch(rate_imported, ["x"], [0, 0.01])

    mat_path = tmp_path / "matlab_extra.mat"
    nan_tsv_q, rec_q, rate_tsv_q, mat_q = (
        path.as_posix().replace("'", "''") for path in (nan_tsv, recording, rate_tsv, mat_path)
    )
    eeglab_matlab_engine.eval(
        "EEG = eeg_emptyset; EEG.srate = 100; EEG.data = zeros(1, 1000); EEG = eeg_checkset(EEG); "
        f"EEG = bids_importeventfile(EEG, '{nan_tsv_q}', 'eventtype', 'trial_type'); "
        "nan_lat = double([EEG.event.latency]); "
        "nan_types = cellfun(@char, {EEG.event.type}, 'UniformOutput', false); "
        "nan_links = [EEG.event.urevent]; ur_lat = double([EEG.urevent.latency]); "
        "ur_types = cellfun(@char, {EEG.urevent.type}, 'UniformOutput', false); "
        f"EEG2 = pop_loadset('{rec_q}'); "
        f"EEG2 = bids_importeventfile(EEG2, '{rate_tsv_q}', 'eventtype', 'trial_type'); "
        "rate_lat = double([EEG2.event.latency]); "
        "ep = pop_epoch(EEG2, {'x'}, [0 0.01], 'epochinfo', 'yes'); "
        "ep_data = ep.data; "
        f"save('{mat_q}', 'nan_lat', 'nan_types', 'nan_links', 'ur_lat', 'ur_types', 'rate_lat', 'ep_data', '-v7'); "
        "clear EEG EEG2 ep nan_lat nan_types nan_links ur_lat ur_types rate_lat ep_data;",
        nargout=0,
    )
    saved = scipy.io.loadmat(mat_path, squeeze_me=True, chars_as_strings=True)

    assert [str(e["type"]) for e in nan_imported["event"]] == [str(t) for t in np.atleast_1d(saved["nan_types"])]
    np.testing.assert_array_equal(
        [float(e["latency"]) for e in nan_imported["event"]],
        np.atleast_1d(saved["nan_lat"]).astype(float),
    )
    np.testing.assert_array_equal([e["urevent"] + 1 for e in nan_imported["event"]], saved["nan_links"])
    assert [str(e["type"]) for e in nan_imported["urevent"]] == [str(t) for t in saved["ur_types"]]
    np.testing.assert_array_equal([float(e["latency"]) for e in nan_imported["urevent"]], saved["ur_lat"])
    np.testing.assert_array_equal(
        [float(e["latency"]) for e in rate_imported["event"]],
        np.atleast_1d(saved["rate_lat"]).astype(float),
    )
    np.testing.assert_array_equal(py_epochs["data"], saved["ep_data"])


def test_pop_load_frombids_merge_keeps_events_after_the_last_embedded_event(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    eeg = pop_load_frombids(str(edf_path), bidsevent=False, verbose=False)
    eeg["event"] = np.array(
        [{"type": "A", "latency": 1, "duration": 0}, {"type": "B", "latency": 15, "duration": 0}], dtype=object
    )
    eeg["urevent"] = []
    edf_path.unlink()
    set_path = edf_path.with_suffix(".set")
    pop_saveset(eeg, str(set_path))
    # E lies after the last embedded event B
    (edf_path.parent / "sub-01_task-x_events.tsv").write_text("onset\tduration\ttrial_type\n0.05\t0\tD\n0.5\t0\tE\n")

    merged, report = pop_load_frombids(str(set_path), bidsevent="merge", return_report=True, verbose=False)

    assert [event["type"] for event in merged["event"]] == ["A", "D", "B", "E"]
    assert [event["latency"] for event in merged["event"]] == pytest.approx([1, 6, 15, 51])
    assert report["NumEventsFromBids"] == 2
    assert report["NumEventsFromEEGFile"] == 2


def _assert_urevent_links(eeg: dict) -> None:
    for event in eeg["event"]:
        original = eeg["urevent"][event["urevent"]]
        assert (original["type"], original["latency"]) == (event["type"], event["latency"])


def test_pop_load_frombids_urevent_keeps_file_order(tmp_path: Path) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    (edf_path.parent / "sub-01_task-x_events.tsv").write_text(
        "onset\tduration\ttrial_type\tsample\tlabel\n0.5\t0.01\tD\t50\ta\n0.06\t0.03\tF\t6\tc\n0.2\t0\tG\t20\td\n"
    )

    eeg = pop_load_frombids(str(edf_path), verbose=False)

    assert [(ev["type"], ev["latency"], ev["urevent"]) for ev in eeg["event"]] == [
        ("F", 7, 1),
        ("G", 21, 2),
        ("D", 51, 0),
    ]
    assert [(ev["type"], ev["latency"], ev["duration"], ev["label"]) for ev in eeg["urevent"]] == [
        ("D", 51, 1, "a"),
        ("F", 7, 3, "c"),
        ("G", 21, 0, "d"),
    ]
    assert all("urevent" not in ev for ev in eeg["urevent"])
    _assert_urevent_links(eeg)


def test_pop_load_frombids_equal_latencies_keep_file_order(tmp_path: Path) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    types = [f"T{i:02d}" for i in range(20)]
    (edf_path.parent / "sub-01_task-x_events.tsv").write_text(
        "onset\tduration\ttrial_type\tsample\n" + "".join(f"0.5\t0\t{kind}\t50\n" for kind in types)
    )

    eeg = pop_load_frombids(str(edf_path), verbose=False)

    assert [ev["type"] for ev in eeg["event"]] == types
    assert [ev["urevent"] for ev in eeg["event"]] == list(range(20))


def _write_brainvision_bids(root: Path, *, orientation: str) -> Path:
    """Write a two-channel BrainVision BIDS recording with a dataset reference."""
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "brainvision", "BIDSVersion": "1.8.0"}))
    stem = "sub-01_task-rest_eeg"
    raw = np.array([[1, 2, 3, 4], [10, 20, 30, 40]], dtype=np.int16)
    on_disk = raw.T if orientation == "MULTIPLEXED" else raw
    data_name = f"{stem}.dat"
    on_disk.tofile(eeg_dir / data_name)
    marker_name = f"{stem}.vmrk"
    (eeg_dir / f"{stem}.vhdr").write_text(
        "Brain Vision Data Exchange Header File Version 1.0\n"
        "\n[Common Infos]\n"
        f"DataFile={data_name}\n"
        f"MarkerFile={marker_name}\n"
        "DataFormat=BINARY\n"
        "DataType=TIMEDOMAIN\n"
        f"DataOrientation={orientation}\n"
        "NumberOfChannels=2\n"
        "DataPoints=4\n"
        "SamplingInterval=4000\n"
        "\n[Binary Infos]\n"
        "BinaryFormat=INT_16\n"
        "UseBigEndianOrder=NO\n"
        "\n[Channel Infos]\n"
        "Ch1=Cz,A1,1,µV\n"
        "Ch2=Pz,A2,0.5,µV\n",
        encoding="utf-8",
    )
    (eeg_dir / marker_name).write_text(
        "Brain Vision Data Exchange Marker File, Version 1.0\n"
        "\n[Common Infos]\n"
        f"DataFile={data_name}\n"
        "\n[Marker Infos]\n"
        "Mk1=Stimulus,S  1,2,1,1\n",
        encoding="utf-8",
    )
    (eeg_dir / f"{stem}.json").write_text(
        json.dumps({"TaskName": "rest", "SamplingFrequency": 250, "EEGReference": "linked mastoids"})
    )
    return eeg_dir / f"{stem}.vhdr"


@pytest.mark.parametrize("orientation", ["VECTORIZED", "MULTIPLEXED"])
def test_pop_load_frombids_reads_brainvision_with_pop_loadbv(tmp_path: Path, orientation: str) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    header = _write_brainvision_bids(tmp_path, orientation=orientation)

    eeg, report = pop_load_frombids(
        str(header),
        bidsevent=False,
        infer_locations=False,
        dtype=np.float64,
        return_report=True,
        verbose=False,
    )

    expected = np.array([[1.0, 2.0, 3.0, 4.0], [5.0, 10.0, 15.0, 20.0]])
    np.testing.assert_allclose(eeg["data"], expected)
    assert eeg["data"].shape == (2, 4)
    assert eeg["srate"] == 250
    assert eeg["nbchan"] == 2
    assert eeg["pnts"] == 4
    assert eeg["trials"] == 1
    assert [channel["labels"] for channel in eeg["chanlocs"]] == ["Cz", "Pz"]
    assert [channel["ref"] for channel in eeg["chanlocs"]] == ["A1", "A2"]
    assert [(event["type"], int(event["latency"])) for event in eeg["event"]] == [("S  1", 2)]
    assert eeg["ref"] == "A1"
    assert eeg["etc"]["BIDS"]["EEGReference"] == "linked mastoids"
    assert report["ImporterUsed"] == "pop_loadbv"


@pytest.mark.parametrize(
    ("references", "expected", "dataset_ref"),
    [
        (("C1", "C0"), ["C1", "C0"], "C1"),
        (("Cz", "average"), ["Cz", "average"], "Cz"),
        (("n/a", "C0"), ["", "C0"], "common"),
    ],
)
def test_pop_load_frombids_stores_the_reference_name_of_channels_tsv(
    tmp_path: Path, references: tuple[str, str], expected: list[str], dataset_ref: str
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    (edf_path.parent / "sub-01_task-x_channels.tsv").write_text(
        f"name\ttype\tunits\treference\nC0\tEEG\tuV\t{references[0]}\nC1\tEEG\tuV\t{references[1]}\n"
    )

    eeg = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, verbose=False)

    assert [loc["ref"] for loc in eeg["chanlocs"]] == expected
    assert eeg["ref"] == dataset_ref


def test_pop_load_frombids_keeps_the_header_reference_where_channels_tsv_has_none(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    header = _write_brainvision_bids(tmp_path, orientation="MULTIPLEXED")
    (header.parent / "sub-01_task-rest_channels.tsv").write_text(
        "name\ttype\tunits\treference\nCz\tEEG\tµV\tn/a\nPz\tEEG\tµV\tFz\n", encoding="utf-8"
    )

    eeg = pop_load_frombids(str(header), bidsevent=False, infer_locations=False, verbose=False)

    assert [loc["ref"] for loc in eeg["chanlocs"]] == ["A1", "Fz"]


def _write_lookup_dataset(root: Path, labels: list[str], positions: bool) -> Path:
    edf = _write_edf_bids_dataset(root)
    eeg, *_ = load_raw_eeg_file(str(edf), dtype=np.float32)
    edf.unlink()
    eeg["chanlocs"] = [{"labels": label} for label in labels]
    if positions:
        for channel, sign in zip(eeg["chanlocs"], (1, -1), strict=True):
            channel.update(X=0.0, Y=sign * 60.0, Z=60.0, theta=-sign * 90.0, radius=0.25)
    recording = edf.with_suffix(".set")
    pop_saveset(eeg, str(recording))
    (edf.parent / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{label}\tEEG\tuV\n" for label in labels)
    )
    return recording


@pytest.mark.parametrize("positions", [False, True])
@pytest.mark.parametrize(
    ("labels", "short"), [(["Cz-REF", "Pz"], ["Cz", "Pz"]), (["Fp1-EOG1", "Fp2-REF"], ["Fp1", "Fp2"])]
)
def test_bids_lookup_labels(tmp_path: Path, labels, short, positions) -> None:
    recording = _write_lookup_dataset(tmp_path, labels, positions)
    eeg = pop_load_frombids(str(recording), bidsevent=False)
    assert [ch["labels"] for ch in eeg["chanlocs"]] == (labels if positions else short)
    if not positions and short[0] == "Cz":
        assert [ch["type"] for ch in eeg["chanlocs"]] == ["EEG", "EEG"]
        original, *_ = load_raw_eeg_file(str(recording), dtype=np.float32)
        selected = pop_select(eeg, channel=["Cz"])
        np.testing.assert_array_equal(selected["data"], original["data"][:1])


def test_bids_lookup_labels_after_prefix_removal(tmp_path: Path) -> None:
    recording = _write_lookup_dataset(tmp_path, ["EEG-Fp1-REF", "UnKnOwN-X-Y"], False)
    eeg = pop_load_frombids(str(recording), bidsevent=False)
    assert [ch["labels"] for ch in eeg["chanlocs"]] == ["Fp1", "UnKnOwN"]


@pytest.mark.parametrize("metadata", [{"Manufacturer": "Vendor eGi"}, {"ManufacturersModelName": "Net gEs 400"}])
def test_bids_lookup_labels_egi(tmp_path: Path, metadata) -> None:
    labels = ["Cz-REF", "Pz"]
    recording = _write_lookup_dataset(tmp_path, labels, False)
    sidecar = recording.with_suffix(".json")
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), **metadata}))
    eeg = pop_load_frombids(str(recording), bidsevent=False)
    assert [ch["labels"] for ch in eeg["chanlocs"]] == labels


@pytest.mark.parametrize(("positions", "infer"), [(False, False), (True, True), (True, "standard-10-5-342ch.locs")])
def test_bids_lookup_labels_explicit_options(tmp_path: Path, positions, infer) -> None:
    labels = ["Cz-REF", "Pz"]
    recording = _write_lookup_dataset(tmp_path, labels, positions)
    eeg = pop_load_frombids(str(recording), bidsevent=False, infer_locations=infer)
    assert [ch["labels"] for ch in eeg["chanlocs"]] == labels


@pytest.mark.parametrize("positions", [False, True])
@pytest.mark.parametrize("labels", [["Cz-REF", "Pz"], ["Fp1-EOG1", "Fp2-REF"]])
def test_bids_lookup_labels_match_matlab(eeglab_matlab_engine, tmp_path: Path, labels, positions) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "pop_importbids", "EEG-BIDS")
    skip_without_matlab_plugin(eeglab_matlab_engine, "dipfitdefs", "DIPFIT")
    root = tmp_path / "bids"
    recording = _write_lookup_dataset(root, labels, positions)
    eeg = pop_load_frombids(str(recording), bidsevent=False)
    out = tmp_path / "out"
    out.mkdir()
    mat = tmp_path / "labels.mat"
    bids_path, out_path, mat_path = (path.as_posix().replace("'", "''") for path in (root, out, mat))
    eeglab_matlab_engine.eval(
        f"[~, A] = pop_importbids('{bids_path}', "
        f"'outputdir', '{out_path}', 'bidsevent', 'off', 'bidschanloc', 'on'); "
        "assert(numel(A) == 1); chan_labels = {A(1).chanlocs.labels}; "
        f"save('{mat_path}', 'chan_labels', '-v7'); clear A chan_labels;",
        nargout=0,
    )
    saved = scipy.io.loadmat(mat, squeeze_me=True, chars_as_strings=True)
    assert [ch["labels"] for ch in eeg["chanlocs"]] == _saved_strings(saved["chan_labels"])


def test_montage_inference_uses_packaged_montage_resources() -> None:
    from eegprep.plugins.EEG_BIDS.montage import apply_montage_inference

    numeric_null = np.array([])
    eeg = {
        "chanlocs": [
            {
                "labels": "'Fp1'",
                "X": numeric_null,
                "Y": numeric_null,
                "Z": numeric_null,
                "sph_radius": numeric_null,
                "sph_theta": numeric_null,
                "sph_phi": numeric_null,
                "theta": numeric_null,
                "radius": numeric_null,
            },
            {
                "labels": "Fpz",
                "X": numeric_null,
                "Y": numeric_null,
                "Z": numeric_null,
                "sph_radius": numeric_null,
                "sph_theta": numeric_null,
                "sph_phi": numeric_null,
                "theta": numeric_null,
                "radius": numeric_null,
            },
            {
                "labels": "Fp2",
                "X": numeric_null,
                "Y": numeric_null,
                "Z": numeric_null,
                "sph_radius": numeric_null,
                "sph_theta": numeric_null,
                "sph_phi": numeric_null,
                "theta": numeric_null,
                "radius": numeric_null,
            },
        ],
        "chaninfo": {"nosedir": "+Y"},
        "etc": {},
    }
    report: dict[str, object] = {}
    warnings: list[str] = []
    errors: list[str] = []

    apply_montage_inference(
        eeg,
        "standard-10-5-342ch.locs",
        numeric_null=numeric_null,
        report=report,
        warning=warnings.append,
        error=errors.append,
    )

    assert warnings == []
    assert errors == []
    assert eeg["chaninfo"]["nosedir"] == "+X"
    assert eeg["etc"]["labelscheme"] == "10-20"
    assert report["ChanlocsFrom"] == "standard-10-5-342ch.locs"
    for chanloc in eeg["chanlocs"]:
        assert np.isfinite([chanloc["X"], chanloc["Y"], chanloc["Z"]]).all()


def _signal_headers(
    labels: list[str],
    *,
    srate: int,
    digital_min: int,
    digital_max: int,
) -> list[dict[str, object]]:
    return [
        {
            "label": label,
            "dimension": "uV",
            "sample_frequency": srate,
            "physical_min": -100,
            "physical_max": 100,
            "digital_min": digital_min,
            "digital_max": digital_max,
            "transducer": "",
            "prefilter": "",
        }
        for label in labels
    ]


def _write_edf_family(
    path: Path,
    signals: list[np.ndarray],
    *,
    labels: list[str],
    srate: int,
    file_type: int,
    digital_min: int,
    digital_max: int,
    annotations: list[tuple[float, str]] | None = None,
) -> None:
    writer = pyedflib.EdfWriter(str(path), len(signals), file_type=file_type)
    writer.setSignalHeaders(_signal_headers(labels, srate=srate, digital_min=digital_min, digital_max=digital_max))
    writer.writeSamples(signals)
    for onset, text in annotations or []:
        writer.writeAnnotation(onset, 0.5, text)
    writer.close()


_CHANNEL_TYPES = [
    ("EOG1", "EEG", "EOG"),
    ("VEOG", "VEOG", "EOG"),
    ("ECG1", "MISC", "ECG"),
    ("MEGREF1", "EEG", "MEG"),
    ("Cz", "EOG", "EOG"),
    ("Fz", "n/a", "EEG"),
    ("X1", "EEG", "EEG"),
]
_REFERENCED_LABELS = ["Fp1-EOG1", "Fp2-REF", "Cz", "Pz", "EOG2"]


def _write_channel_type_dataset(root: Path) -> Path:
    path = _write_edf_bids_dataset(root)
    _write_edf_family(
        path,
        [np.arange(EDF_SRATE, dtype=float) for _ in _CHANNEL_TYPES],
        labels=[label for label, _, _ in _CHANNEL_TYPES],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDFPLUS,
        digital_min=-32768,
        digital_max=32767,
    )
    (path.parent / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{label}\t{kind}\tuV\n" for label, kind, _ in _CHANNEL_TYPES)
    )
    return path


def test_channel_types_from_labels_and_channels_tsv(tmp_path: Path) -> None:
    path = _write_channel_type_dataset(tmp_path)
    eeg = pop_load_frombids(str(path), infer_locations=False, bidsevent=False, verbose=False)
    assert [(ch["labels"], ch["type"]) for ch in eeg["chanlocs"]] == [
        (label, expected) for label, _, expected in _CHANNEL_TYPES
    ]


def _write_referenced_dataset(root: Path, positions: bool) -> Path:
    edf_path = _write_edf_bids_dataset(root)
    raw, *_ = load_raw_eeg_file(str(edf_path), dtype=np.float64)
    edf_path.unlink()
    raw["data"] = np.repeat(raw["data"][:1], len(_REFERENCED_LABELS), axis=0)
    raw["nbchan"] = len(_REFERENCED_LABELS)
    raw["chanlocs"] = [{"labels": label} for label in _REFERENCED_LABELS]
    if positions:
        for index, channel in enumerate(raw["chanlocs"]):
            channel.update(X=0.0, Y=10.0 * index, Z=60.0, theta=-10.0 * index, radius=0.1 * index)
    recording = edf_path.with_suffix(".set")
    pop_saveset(raw, str(recording))
    (edf_path.parent / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{label}\tEEG\tuV\n" for label in _REFERENCED_LABELS)
    )
    return recording


@pytest.mark.parametrize(
    ("positions", "metadata", "first_type"),
    [
        (False, {}, "EEG"),
        (True, {}, "EOG"),
        (False, {"Manufacturer": "Magstim EGI"}, "EOG"),
        (False, {"ManufacturersModelName": "Net Amps GES 400"}, "EOG"),
    ],
    ids=["lookup", "positions", "egi_manufacturer", "egi_model"],
)
def test_reference_suffix_gives_no_type_during_lookup(tmp_path: Path, positions, metadata, first_type) -> None:
    recording = _write_referenced_dataset(tmp_path, positions)
    sidecar = recording.with_suffix(".json")
    sidecar.write_text(json.dumps({**json.loads(sidecar.read_text()), **metadata}))
    eeg = pop_load_frombids(str(recording), bidsevent=False, verbose=False)
    assert [ch["type"] for ch in eeg["chanlocs"]] == [first_type, "EEG", "EEG", "EEG", "EOG"]


@pytest.mark.parametrize("positions", [False, True], ids=["lookup", "positions"])
def test_reference_suffix_type_matches_matlab_pop_importbids(eeglab_matlab_engine, tmp_path: Path, positions) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "pop_importbids", "EEG-BIDS")
    skip_without_matlab_plugin(eeglab_matlab_engine, "dipfitdefs", "DIPFIT")
    recording = _write_referenced_dataset(tmp_path / "bids", positions)
    eeg = pop_load_frombids(str(recording), bidsevent=False, verbose=False)
    matlab = _matlab_channel_types(eeglab_matlab_engine, tmp_path)
    assert [ch["type"] for ch in eeg["chanlocs"]] == [kind for _, kind in matlab]


def _matlab_channel_types(engine, tmp_path: Path) -> list[tuple[str, str]]:
    output_dir = tmp_path / "derivatives"
    output_dir.mkdir()
    mat_path = tmp_path / "channels.mat"
    bids, out, mat = (path.as_posix().replace("'", "''") for path in (tmp_path / "bids", output_dir, mat_path))
    engine.eval(
        f"[~, ALLEEG] = pop_importbids('{bids}', 'outputdir', '{out}', 'bidsevent', 'off', 'bidschanloc', 'on'); "
        "assert(numel(ALLEEG) == 1); "
        "labels = {ALLEEG(1).chanlocs.labels}; types = {ALLEEG(1).chanlocs.type}; "
        f"save('{mat}', 'labels', 'types', '-v7'); "
        "clear ALLEEG labels types;",
        nargout=0,
    )
    saved = scipy.io.loadmat(mat_path, squeeze_me=True, chars_as_strings=True)
    return list(zip(_saved_strings(saved["labels"]), _saved_strings(saved["types"]), strict=True))


def test_channel_types_match_matlab_pop_importbids(eeglab_matlab_engine, tmp_path: Path) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "pop_importbids", "EEG-BIDS")
    root = tmp_path / "bids"
    edf_path = _write_channel_type_dataset(root)
    raw, *_ = load_raw_eeg_file(str(edf_path), dtype=np.float64)
    raw["chanlocs"] = [{"labels": ch["labels"]} for ch in raw["chanlocs"]]
    recording = edf_path.with_suffix(".set")
    pop_saveset(raw, str(recording))
    edf_path.unlink()

    matlab = _matlab_channel_types(eeglab_matlab_engine, tmp_path)
    assert matlab == [(label, expected) for label, _, expected in _CHANNEL_TYPES]
    eeg = pop_load_frombids(str(recording), infer_locations=False, bidsevent=False, verbose=False)
    assert [(ch["labels"], ch["type"]) for ch in eeg["chanlocs"]] == matlab


def _biosig_calibrated(path: Path) -> np.ndarray:
    """Digital samples decoded by pyEDFlib, with the BIOSIG calibration, as float32."""
    with pyedflib.EdfReader(str(path)) as reader:
        rows = []
        for index, header in enumerate(reader.getSignalHeaders()):
            cal = (header["physical_max"] - header["physical_min"]) / (header["digital_max"] - header["digital_min"])
            offset = header["physical_min"] - cal * header["digital_min"]
            rows.append(reader.readSignal(index, digital=True) * cal + offset)
    return np.asarray(rows, dtype=np.float32)


def _reject_patient_byte(path: Path) -> None:
    payload = bytearray(path.read_bytes())
    payload[8] = 0x02
    path.write_bytes(payload)


def test_pop_load_frombids_reads_noncompliant_edf_without_biosig(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "edf", "BIDSVersion": "1.8.0"}))
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    samples = np.linspace(-20, 20, EDF_SRATE * 2)
    _write_edf_family(
        edf_path,
        [samples, -samples],
        labels=["C0", "C1"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDFPLUS,
        digital_min=-32768,
        digital_max=32767,
        annotations=[(1.0, "mark")],
    )
    expected = _biosig_calibrated(edf_path)
    _reject_patient_byte(edf_path)
    with pytest.raises(OSError):
        pyedflib.EdfReader(str(edf_path))
    (eeg_dir / "sub-01_task-x_eeg.json").write_text(
        json.dumps({"TaskName": "x", "SamplingFrequency": EDF_SRATE, "EEGReference": "Cz"})
    )

    imported, report = pop_load_frombids(
        str(edf_path),
        bidsevent=False,
        infer_locations=False,
        dtype=np.float64,
        return_report=True,
        verbose=False,
    )

    assert report["ImporterUsed"] == "read_edf_bdf"
    assert imported["nbchan"] == 2
    assert imported["pnts"] == EDF_SRATE * 2
    assert imported["srate"] == EDF_SRATE
    assert [channel["labels"] for channel in imported["chanlocs"]] == ["C0", "C1"]
    np.testing.assert_array_equal(imported["data"], expected.astype(np.float64))
    assert [(event["type"], event["latency"], event["duration"]) for event in imported["event"]] == [
        ("mark", EDF_SRATE + 1, 0.5 * EDF_SRATE)
    ]
    assert imported["ref"] == "common"
    assert imported["etc"]["BIDS"]["EEGReference"] == "Cz"


def test_pop_load_frombids_reads_bdf_without_biosig(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "bdf", "BIDSVersion": "1.8.0"}))
    bdf_path = eeg_dir / "sub-01_task-x_eeg.bdf"
    samples = np.linspace(-5, 5, EDF_SRATE)
    _write_edf_family(
        bdf_path,
        [samples],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_BDFPLUS,
        digital_min=-8_388_608,
        digital_max=8_388_607,
    )
    (eeg_dir / "sub-01_task-x_eeg.json").write_text(
        json.dumps({"TaskName": "x", "SamplingFrequency": EDF_SRATE, "EEGReference": "average"})
    )

    imported, report = pop_load_frombids(
        str(bdf_path),
        bidsevent=False,
        infer_locations=False,
        dtype=np.float64,
        return_report=True,
        verbose=False,
    )

    assert report["ImporterUsed"] == "read_edf_bdf"
    assert imported["data"].shape == (1, EDF_SRATE)
    assert imported["data"].min() < 0 < imported["data"].max()
    np.testing.assert_array_equal(imported["data"], _biosig_calibrated(bdf_path).astype(np.float64))
    assert [channel["labels"] for channel in imported["chanlocs"]] == ["Cz"]


def test_bids_edf_reader_matches_pop_biosig(tmp_path: Path) -> None:
    pytest.importorskip("biosig")
    from eegprep.functions.popfunc.pop_biosig import pop_biosig
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    samples = np.linspace(-20, 20, EDF_SRATE * 2)
    for suffix, file_type, limit in (
        (".edf", pyedflib.FILETYPE_EDFPLUS, 32768),
        (".bdf", pyedflib.FILETYPE_BDFPLUS, 8_388_608),
    ):
        path = tmp_path / f"recording{suffix}"
        _write_edf_family(
            path,
            [samples, -samples],
            labels=["C0", "C1"],
            srate=EDF_SRATE,
            file_type=file_type,
            digital_min=-limit,
            digital_max=limit - 1,
            annotations=[(1.0, "mark")],
        )
        native, importer = read_edf_bdf(path)
        direct = pop_biosig(path)

        assert importer == "read_edf_bdf"
        np.testing.assert_array_equal(native["data"], direct["data"])
        assert [channel["labels"] for channel in native["chanlocs"]] == [
            channel["labels"] for channel in direct["chanlocs"]
        ]
        assert [(event["type"], event["latency"]) for event in native["event"]] == [
            (event["type"], event["latency"]) for event in direct["event"]
        ]


def test_bids_edf_reader_joins_edf_d_records_across_gaps_as_eeglab(tmp_path: Path) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    continuous, _srate, _report = load_raw_eeg_file(str(edf_path), dtype=np.float64)
    payload = bytearray(edf_path.read_bytes())
    assert payload[192:197] == b"EDF+C"
    payload[192:197] = b"EDF+D"
    edf_path.write_bytes(payload)

    gapless, srate, report = load_raw_eeg_file(str(edf_path), dtype=np.float64)

    assert report["ImporterUsed"] == "read_edf_bdf"
    assert srate == EDF_SRATE
    np.testing.assert_array_equal(gapless["data"], continuous["data"])
    assert [(event["type"], event["latency"]) for event in gapless["event"]] == [("A", 1), ("B", 101), ("C", 1000)]

    # The record that starts at 5 s now starts at 7 s, a gap of 2 s. The records are joined as in EEGLAB
    # (edfPlusD.edf of the comparison in issue 865), so the samples do not change.
    assert payload.count(b"+5\x14\x14") == 1
    edf_path.write_bytes(payload.replace(b"+5\x14\x14", b"+7\x14\x14"))

    with_gap, _srate, report = load_raw_eeg_file(str(edf_path), dtype=np.float64)

    assert report["ImporterUsed"] == "read_edf_bdf"
    np.testing.assert_array_equal(with_gap["data"], continuous["data"])
    # The time stamps are no longer in order (..., 4, 7, 6, ...): each event stays in the record that holds its time.
    # A boundary half a sample before sample 501 holds the 2 s missing (200 samples). The next record starts
    # before the end of that one: a boundary too, of unknown length (NaN, as pop_mergeset), never negative.
    assert [event["type"] for event in with_gap["event"]] == ["A", "B", "boundary", "boundary", "C"]
    assert [event["latency"] for event in with_gap["event"]] == pytest.approx([1, 101, 500.5, 600.5, 1000])
    assert [event["duration"] for event in with_gap["event"]] == pytest.approx([50, 50, 200, np.nan, 1], nan_ok=True)


def test_pop_load_frombids_keeps_gap_boundaries_unless_events_tsv_replaces_the_events(tmp_path: Path) -> None:
    from eegprep import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    payload = bytearray(edf_path.read_bytes())
    payload[192:197] = b"EDF+D"
    # Records 5 to 9 start 2 s later: one gap of 200 samples before sample 501.
    for second in (9, 8, 7, 6, 5):
        old, new = b"+%d\x14\x14\x00" % second, (b"+%d\x14\x14\x00" % (second + 2))[:5]
        assert payload.count(old) == 1
        payload = payload.replace(old, new)
    edf_path.write_bytes(payload)

    def boundaries(**options: object) -> list[tuple[float, float]]:
        eeg = pop_load_frombids(str(edf_path), verbose=False, **options)
        return [(event["latency"], event["duration"]) for event in eeg["event"] if event["type"] == "boundary"]

    assert boundaries(bidsevent=False) == [(500.5, 200.0)]
    assert boundaries(bidsevent="merge") == [(500.5, 200.0)]
    assert boundaries(bidsevent="append") == [(500.5, 200.0)]
    # The default replaces the events of the file by those of events.tsv, as pop_importbids does in EEGLAB.
    assert boundaries() == []


@pytest.mark.parametrize(
    ("last_onset", "types", "latencies", "durations"),
    [
        # The boundary of the 2 s gap (200 samples) moves no annotation and changes no duration.
        (b"+9.9900", ["B", "A", "boundary", "C"], [101, 301, 500.5, 800], [400, 50, 200, 50]),
        # In the gap: the first sample of the next record, after the boundary, and no recorded sample to last.
        (b"+5.5000", ["B", "A", "boundary", "C"], [101, 301, 500.5, 501], [400, 50, 200, 0]),
        # After the last record: dropped.
        (b"+99.900", ["B", "A", "boundary"], [101, 301, 500.5], [400, 50, 200]),
    ],
)
def test_bids_edf_reader_sorts_events_and_counts_durations_across_gaps(
    tmp_path: Path, last_onset: bytes, types: list[str], latencies: list[float], durations: list[int]
) -> None:
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    edf_path = _write_edf_bids_dataset(tmp_path)
    payload = bytearray(edf_path.read_bytes())
    payload[192:197] = b"EDF+D"
    # Records 5 to 9 start 2 s later (a gap after 5 s). A two-digit second takes one byte of the padding.
    edits = [(b"+%d\x14\x14\x00" % s, (b"+%d\x14\x14\x00" % (s + 2))[:5]) for s in (9, 8, 7, 6, 5)]
    # A comes after B in time, B lasts 4.5 s so that it ends in the gap, and C moves.
    edits += [(b"+0\x150.5000\x14A", b"+3\x150.5000\x14A"), (b"+1\x150.5", b"+1\x154.5"), (b"+9.9900", last_onset)]
    for old, new in edits:
        assert payload.count(old) == 1
        payload = payload.replace(old, new)
    edf_path.write_bytes(payload)

    events = read_edf_bdf(edf_path)[0]["event"]

    assert [event["type"] for event in events] == types
    assert [event["latency"] for event in events] == pytest.approx(latencies)
    assert [event["duration"] for event in events] == pytest.approx(durations, abs=1e-9)


def test_bids_bdf_reader_counts_the_status_channel_in_the_common_rate(tmp_path: Path) -> None:
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    path = tmp_path / "mixed.bdf"
    writer = pyedflib.EdfWriter(str(path), 2, file_type=pyedflib.FILETYPE_BDF)
    headers = _signal_headers(["Cz", "Status"], srate=EDF_SRATE, digital_min=-8_388_608, digital_max=8_388_607)
    headers[1].update(sample_frequency=EDF_SRATE * 2, physical_min=-8_388_608, physical_max=8_388_607)
    writer.setSignalHeaders(headers)
    status = np.zeros(EDF_SRATE * 4)
    status[1:4], status[101:104], status[300:303] = 1, 2, 3
    writer.writeSamples([np.linspace(-20, 20, EDF_SRATE * 2), status])
    writer.close()

    # BIOSIG's sopen takes the least common multiple over every channel but the annotations, Status included.
    eeg, _reader = read_edf_bdf(path)

    assert eeg["srate"] == EDF_SRATE * 2
    assert eeg["data"].shape == (1, EDF_SRATE * 4)
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == [(1, 2), (2, 102), (3, 301)]

    # A shortened file gives the triggers of its complete records.
    path.write_bytes(path.read_bytes()[:-10])
    eeg, _reader = read_edf_bdf(path)

    assert eeg["data"].shape == (1, EDF_SRATE * 2)
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == [(1, 2), (2, 102)]


def test_bids_edf_reader_reads_the_complete_records_of_a_shortened_file(tmp_path: Path) -> None:
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    path = tmp_path / "recording.edf"
    _write_edf_family(
        path,
        [np.linspace(-20, 20, EDF_SRATE * 2)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )
    payload = bytearray(path.read_bytes())
    payload[236:244] = b"-1      "
    path.write_bytes(payload)
    assert read_edf_bdf(path)[0]["pnts"] == EDF_SRATE * 2
    # EEGLAB reads every record as well when the header announces 0 (test.edf with that header, MATLAB R2025b).
    payload[236:244] = b"0       "
    path.write_bytes(payload)
    assert read_edf_bdf(path)[0]["pnts"] == EDF_SRATE * 2

    # BIOSIG reads the records that are complete; so does this reader, whatever the header announces.
    path.write_bytes(payload[:-10])
    assert read_edf_bdf(path)[0]["pnts"] == EDF_SRATE
    payload[236:244] = b"2       "
    path.write_bytes(payload[:-10])
    assert read_edf_bdf(path)[0]["pnts"] == EDF_SRATE

    # EDF+ allows a record duration of 0 for files that hold annotations only: there is no sampling rate to give.
    payload[244:252] = b"0       "
    path.write_bytes(payload)
    with pytest.raises(ValueError, match="Both must be positive"):
        read_edf_bdf(path)


def test_bids_edf_reader_runs_without_the_biosig_package(tmp_path: Path) -> None:
    path = tmp_path / "recording.bdf"
    _write_edf_family(
        path,
        [np.linspace(-5, 5, EDF_SRATE)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_BDFPLUS,
        digital_min=-8_388_608,
        digital_max=8_388_607,
    )
    # A None entry makes ``import biosig`` raise ImportError in the child interpreter.
    script = (
        "import sys; sys.modules['biosig'] = None\n"
        "from eegprep.plugins.EEG_BIDS.raw import load_raw_eeg_file\n"
        "eeg, *_rest, report = load_raw_eeg_file(sys.argv[1], dtype='float64')\n"
        "print(report['ImporterUsed'], eeg['data'].shape)\n"
    )
    result = subprocess.run([sys.executable, "-c", script, str(path)], capture_output=True, text=True, check=True)
    assert result.stdout.strip().endswith(f"read_edf_bdf (1, {EDF_SRATE})")


def test_bids_edf_reader_repeats_slower_channels_up_to_the_common_rate(tmp_path: Path) -> None:
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    path = tmp_path / "mixed.edf"
    writer = pyedflib.EdfWriter(str(path), 2, file_type=pyedflib.FILETYPE_EDF)
    headers = _signal_headers(["C0", "C1"], srate=EDF_SRATE, digital_min=-32768, digital_max=32767)
    headers[1]["sample_frequency"] = EDF_SRATE // 2
    writer.setSignalHeaders(headers)
    slow = np.linspace(-10, 10, EDF_SRATE // 2)
    writer.writeSamples([np.linspace(-20, 20, EDF_SRATE), slow])
    writer.close()

    # BIOSIG in MATLAB repeats each sample of the slower channel (edfAnnonC.edf, test_uneven_samp.edf
    # and test_reduced.edf of the comparison in issue 865 match it to the last bit).
    eeg, _reader = read_edf_bdf(path)

    assert eeg["srate"] == EDF_SRATE
    assert eeg["data"].shape == (2, EDF_SRATE)
    np.testing.assert_array_equal(eeg["data"][1, 0::2], eeg["data"][1, 1::2])
    np.testing.assert_allclose(eeg["data"][1, 0::2], slow, atol=0.005)


def test_pop_load_frombids_decodes_latin1_and_bom_sidecars(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
    from eegprep.plugins.EEG_BIDS.sidecar import read_bids_table

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "encoding", "BIDSVersion": "1.8.0"}))
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )
    (eeg_dir / "sub-01_task-x_eeg.json").write_bytes(
        b"\xef\xbb\xbf"
        + json.dumps(
            {"TaskName": "x", "SamplingFrequency": EDF_SRATE, "EEGReference": "Cz", "PowerLineFrequency": 50}
        ).encode()
    )
    (eeg_dir / "sub-01_task-x_channels.tsv").write_bytes(b"name\ttype\tunits\nCz\tEOG\t\xb5V\n")
    (eeg_dir / "sub-01_task-x_electrodes.tsv").write_bytes(b"name\tx\ty\tz\tunits\nCz\t1\t2\t3\t\xb5V\n")
    (eeg_dir / "sub-01_task-x_coordsystem.json").write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"EEGCoordinateSystem": "EEGLAB", "EEGCoordinateUnits": "mm"}).encode()
    )
    (eeg_dir / "sub-01_task-x_events.tsv").write_bytes(
        b"\xef\xbb\xbfonset\tduration\ttrial_type\n0\t0\t" + "µ".encode() + b"\n"
    )

    channels = read_bids_table(eeg_dir / "sub-01_task-x_channels.tsv")
    electrodes = read_bids_table(eeg_dir / "sub-01_task-x_electrodes.tsv")
    assert channels["units"].iloc[0] == "µV"
    assert electrodes["units"].iloc[0] == "µV"

    imported, report = pop_load_frombids(
        str(edf_path),
        infer_locations=False,
        dtype=np.float64,
        return_report=True,
        verbose=False,
    )

    assert imported["chanlocs"][0]["type"] == "EOG"
    assert imported["event"][0]["type"] == "µ"
    assert imported["etc"]["BIDS"]["TaskName"] == "x"
    assert imported["etc"]["BIDS"]["EEGReference"] == "Cz"
    assert imported["chanlocs"][0]["X"] == 1
    assert imported["chanlocs"][0]["Y"] == 2
    assert imported["chanlocs"][0]["Z"] == 3
    assert report["ElectrodesFrom"].endswith("sub-01_task-x_electrodes.tsv")


def test_bids_tsv_decoding_differs_from_eeglab(tmp_path: Path) -> None:
    """Latin-1 TSV bytes stay code points, and a UTF-8 BOM is removed.

    MATLAB R2025b ``loadtxt`` with ``DefaultCharacterSet`` UTF-8 maps ``0xB5``
    and ``0x80`` to U+FFFD and leaves a BOM as U+FEFF on the first header. A
    Windows-1252 session maps ``0x80`` to €.
    """
    from eegprep.plugins.EEG_BIDS.sidecar import decode_bids_text, read_bids_table

    micro = decode_bids_text(b"name\tunits\nCz\t\xb5V\n", suffix=".tsv")
    assert micro.splitlines()[1] == "Cz\tµV"
    assert "\ufffd" not in micro

    control = tmp_path / "channels.tsv"
    control.write_bytes(b"name\ttype\nCz\t\x80\n")
    decoded = decode_bids_text(control.read_bytes(), suffix=".tsv")
    assert decoded.splitlines()[1].split("\t")[1] == "\u0080"
    assert "\ufffd" not in decoded
    assert "\u20ac" not in decoded
    assert read_bids_table(control)["type"].iloc[0] == "\u0080"

    bom = tmp_path / "events.tsv"
    bom.write_bytes(b"\xef\xbb\xbfonset\tduration\ttrial_type\n0\t0\tmark\n")
    table = read_bids_table(bom)
    assert list(table.columns) == ["onset", "duration", "trial_type"]
    assert not str(table.columns[0]).startswith("\ufeff")


def test_bids_json_decoding_differs_from_eeglab(tmp_path: Path) -> None:
    """Latin-1 JSON is rejected, and a UTF-8 BOM is accepted.

    MATLAB ``bids_loadfile`` reads the Latin-1 bytes for café as ``caf`` plus
    U+FFFD, and errors when the file starts with a UTF-8 BOM.
    """
    from eegprep.plugins.EEG_BIDS.sidecar import decode_bids_text, read_bids_json

    with pytest.raises(UnicodeDecodeError):
        decode_bids_text(b'{"TaskName": "caf\xe9"}', suffix=".json")

    path = tmp_path / "eeg.json"
    path.write_bytes(b'\xef\xbb\xbf{"TaskName": "x"}')
    assert read_bids_json(path)["TaskName"] == "x"
    assert not decode_bids_text(path.read_bytes(), suffix=".json").startswith("\ufeff")


def test_pop_load_frombids_reads_bom_json_sidecars(tmp_path: Path) -> None:
    import bids

    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"Name": "bom", "BIDSVersion": "1.8.0"}).encode()
    )
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )
    (eeg_dir / "sub-01_task-x_eeg.json").write_bytes(
        b"\xef\xbb\xbf" + json.dumps({"TaskName": "bom-task", "EEGReference": "Cz"}).encode()
    )
    with pytest.raises(OSError):
        bids.BIDSLayout(tmp_path, validate=False)

    imported = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, verbose=False)
    assert imported["etc"]["BIDS"]["TaskName"] == "bom-task"
    assert imported["etc"]["BIDS"]["EEGReference"] == "Cz"


def test_pop_load_frombids_json_inheritance_overrides_lower_directories(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "ses-a" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "inherit", "BIDSVersion": "1.8.0"}))
    (tmp_path / "task-x_eeg.json").write_text(
        json.dumps({"TaskName": "root", "PowerLineFrequency": 50, "EEGReference": "root"})
    )
    (tmp_path / "sub-01" / "sub-01_task-x_eeg.json").write_text(
        json.dumps({"EEGReference": "subject", "PowerLineFrequency": 60})
    )
    (tmp_path / "sub-01" / "ses-a" / "sub-01_ses-a_task-x_eeg.json").write_text(
        json.dumps({"InstitutionName": "session"})
    )
    (eeg_dir / "sub-01_ses-a_task-x_eeg.json").write_text(json.dumps({"TaskName": "leaf"}))
    (eeg_dir / "sub-01_ses-a_task-y_eeg.json").write_text(json.dumps({"TaskName": "nope", "EEGReference": "nope"}))
    edf_path = eeg_dir / "sub-01_ses-a_task-x_eeg.edf"
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )

    imported = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, verbose=False)
    metadata = imported["etc"]["BIDS"]
    assert metadata["TaskName"] == "leaf"
    assert metadata["PowerLineFrequency"] == 60
    assert metadata["EEGReference"] == "subject"
    assert metadata["InstitutionName"] == "session"
    assert metadata["subject"] == "01"
    assert metadata["session"] == "a"
    assert "nope" not in metadata.values()


def test_pop_load_frombids_more_specific_sidecar_overrides_same_directory(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "specific", "BIDSVersion": "1.8.0"}))
    # task-x sorts after sub-01_task-x, so path order would let the general file win.
    (eeg_dir / "sub-01_task-x_eeg.json").write_text(json.dumps({"EEGReference": "specific"}))
    (eeg_dir / "task-x_eeg.json").write_text(json.dumps({"EEGReference": "general", "PowerLineFrequency": 50}))
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )

    metadata = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, verbose=False)["etc"]["BIDS"]
    assert metadata["EEGReference"] == "specific"
    assert metadata["PowerLineFrequency"] == 50


@pytest.mark.parametrize("dataset_type", ["raw", "derivative"])
@pytest.mark.parametrize(
    "labels",
    [
        ("_desc-cleaned", "_desc-final"),
        ("_desc-cleaned#5d37ed2d", "_desc-cleaned#dd6cd8fc"),
        ("", "_desc-final"),
    ],
)
def test_pop_load_frombids_json_sidecar_matches_full_desc_label(
    tmp_path: Path,
    dataset_type: str,
    labels: tuple[str, str],
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
    from eegprep.plugins.EEG_BIDS.bids import layout_for_fpath

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "labels",
                "BIDSVersion": "1.9.0",
                "DatasetType": dataset_type,
                "GeneratedBy": [{"Name": "eegprep"}],
            }
        )
    )
    (tmp_path / "task-rest_eeg.json").write_text(json.dumps({"Manufacturer": "root", "PowerLineFrequency": 50}))

    records = [
        (labels[0], "A", "InstitutionName"),
        (labels[1], "B", "ManufacturersModelName"),
    ]
    paths = []
    for label, manufacturer, unique_key in records:
        edf_path = eeg_dir / f"sub-01_task-rest{label}_eeg.edf"
        _write_edf_family(
            edf_path,
            [np.zeros(EDF_SRATE)],
            labels=["Cz"],
            srate=EDF_SRATE,
            file_type=pyedflib.FILETYPE_EDF,
            digital_min=-32768,
            digital_max=32767,
        )
        (eeg_dir / f"sub-01_task-rest{label}_eeg.json").write_text(
            json.dumps({"Manufacturer": manufacturer, unique_key: label or "shared"})
        )
        paths.append(edf_path)

    for index, ((label, manufacturer, unique_key), edf_path) in enumerate(zip(records, paths, strict=True)):
        other_label, _other_manufacturer, other_key = records[1 - index]
        metadata = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, verbose=False)["etc"][
            "BIDS"
        ]
        assert metadata["Manufacturer"] == manufacturer
        assert metadata["PowerLineFrequency"] == 50
        assert metadata[unique_key] == (label or "shared")
        if other_label:
            assert other_key not in metadata
        else:
            assert metadata[other_key] == "shared"
        assert layout_for_fpath(str(edf_path)).parse_file_entities(str(edf_path)).items() <= metadata.items()


def test_latin1_bids_json_is_rejected(tmp_path: Path) -> None:
    import json as json_module

    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "json", "BIDSVersion": "1.8.0"}))
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE)],
        labels=["Cz"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )
    (eeg_dir / "sub-01_task-x_eeg.json").write_bytes(b'{"TaskName": "caf\xe9"}')
    original_load = json_module.load
    with pytest.raises((UnicodeDecodeError, OSError)):
        pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, verbose=False)
    assert json_module.load is original_load


_DS003194_FILES = (
    "dataset_description.json",
    "participants.tsv",
    "sub-NEPO01/ses-Nepopre/eeg/sub-NEPO01_ses-Nepopre_task-taskprenepo_eeg.edf",
    "sub-NEPO01/ses-Nepopre/eeg/sub-NEPO01_ses-Nepopre_task-taskprenepo_eeg.json",
    "sub-NEPO01/ses-Nepopre/eeg/sub-NEPO01_ses-Nepopre_task-taskprenepo_channels.tsv",
    "sub-NEPO01/ses-Nepopre/eeg/sub-NEPO01_ses-Nepopre_task-taskprenepo_events.tsv",
)


def _ds003194_root() -> Path:
    override = os.environ.get("EEGPREP_OPENNEURO_ROOT")
    if override:
        root = Path(override)
        if (root / "dataset_description.json").is_file():
            return root
        return root / "ds003194"
    return Path(__file__).resolve().parents[1] / "openneuro" / "ds003194"


def _saved_strings(value: object) -> list[str]:
    array = np.asarray(value)
    if array.dtype.kind in "SU":
        return [str(item) for item in array.ravel()]
    strings = []
    for item in np.asarray(value, dtype=object).ravel():
        if isinstance(item, np.ndarray):
            if item.dtype.kind in "SU":
                strings.append("".join(item.astype(str).ravel()))
            elif item.size == 0:
                strings.append("")
            else:
                strings.append(str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            strings.append(item.decode())
        else:
            strings.append(str(item))
    return strings


def _event_token(value: object) -> str:
    if isinstance(value, bytes):
        value = value.decode()
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        value = value.reshape(-1)[0]
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        number = float(value)
        if np.isnan(number):
            return "nan"
        if number.is_integer():
            return str(int(number))
        return str(number)
    return str(value).strip()


@pytest.mark.parametrize(
    ("mode", "embedded", "middle_row", "expected"),
    [
        ("replace", ("0", "z"), "", [(11, "0"), (81, "2")]),
        ("replace", ("0", "z"), "0.3\t0\tn/a\n", [(11, "0"), (31, ""), (81, "2")]),
        ("merge", (0, 9), "", [(11, "0"), (81, "2"), (151, "9")]),
    ],
)
def test_pop_load_frombids_keeps_zero_event_type(tmp_path: Path, mode, embedded, middle_row, expected) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    eeg = pop_load_frombids(str(edf_path), bidsevent=False, verbose=False)
    eeg["event"] = np.array(
        [{"type": code, "latency": sample, "duration": 0} for code, sample in zip(embedded, (11, 151))], dtype=object
    )
    eeg["urevent"] = []
    edf_path.unlink()
    set_path = edf_path.with_suffix(".set")
    pop_saveset(eeg, str(set_path))
    (set_path.parent / "sub-01_task-x_events.tsv").write_text(
        f"onset\tduration\tvalue\n0.1\t0\t0\n{middle_row}0.8\t0\t2\n"
    )

    loaded = pop_load_frombids(str(set_path), bidsevent=mode, verbose=False)

    assert sorted((float(e["latency"]), _event_token(e["type"])) for e in loaded["event"]) == expected


def test_openneuro_edf_import_matches_matlab_pop_importbids(eeglab_matlab_engine, tmp_path: Path) -> None:
    """Compare one OpenNeuro EDF import with MATLAB pop_importbids.

    ``pop_importbids`` writes the dataset with ``pop_saveset``, which stores
    data as single. Those samples match ``float32`` of the Python import.
    """
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    skip_without_matlab_plugin(eeglab_matlab_engine, "pop_importbids", "EEG-BIDS")
    skip_without_matlab_plugin(eeglab_matlab_engine, "sopen", "Biosig")
    root = _ds003194_root()
    missing = [name for name in _DS003194_FILES if not (root / name).is_file()]
    if missing:
        listed = "\n".join(f"https://s3.amazonaws.com/openneuro.org/ds003194/{name}" for name in _DS003194_FILES)
        pytest.fail(
            "ds003194 files are not available under "
            f"{root} (missing {missing}). Fetch them from s3://openneuro.org/ds003194/ "
            "or set EEGPREP_OPENNEURO_ROOT to the dataset root:\n" + listed
        )

    edf_path = root / _DS003194_FILES[2]
    python_eeg = pop_load_frombids(
        str(edf_path),
        eventtype="value",
        bidsevent="replace",
        bidschanloc=True,
        infer_locations=False,
        dtype=np.float64,
        verbose=False,
    )
    assert int(python_eeg["nbchan"]) == 20
    assert int(python_eeg["pnts"]) == 162400
    assert float(python_eeg["srate"]) == 200
    assert len(python_eeg["event"]) == 572

    output_dir = tmp_path / "derivatives"
    output_dir.mkdir()
    mat_path = tmp_path / "matlab_import.mat"
    bids = str(root).replace("\\", "/").replace("'", "''")
    out = str(output_dir).replace("\\", "/").replace("'", "''")
    mat = str(mat_path).replace("\\", "/").replace("'", "''")
    eeglab_matlab_engine.eval(
        "clear ALLEEG STUDY EEG; "
        f"[~, ALLEEG] = pop_importbids('{bids}', "
        f"'outputdir', '{out}', "
        "'subjects', {'sub-NEPO01'}, "
        "'sessions', {'ses-Nepopre'}, "
        "'eventtype', 'value', "
        "'bidsevent', 'on', "
        "'bidschanloc', 'on'); "
        "if numel(ALLEEG) ~= 1, error('expected one dataset, found %d', numel(ALLEEG)); end; "
        "EEG = ALLEEG(1); "
        "subject = char(EEG.subject); "
        "nChan = double(EEG.nbchan); "
        "chan_labels = cell(1, nChan); "
        "for iChan = 1:nChan, chan_labels{iChan} = char(EEG.chanlocs(iChan).labels); end; "
        "n = numel(EEG.event); "
        "event_type = cell(1, n); "
        "event_latency = nan(1, n); "
        "event_duration = nan(1, n); "
        "for iEvent = 1:n, "
        "event_type{iEvent} = char(string(EEG.event(iEvent).type)); "
        "event_latency(iEvent) = double(EEG.event(iEvent).latency); "
        "event_duration(iEvent) = double(EEG.event(iEvent).duration); "
        "end; "
        "nbchan = double(EEG.nbchan); "
        "pnts = double(EEG.pnts); "
        "srate = double(EEG.srate); "
        "data = double(EEG.data); "
        f"save('{mat}', 'subject', 'chan_labels', 'event_type', 'event_latency', 'event_duration', "
        "'nbchan', 'pnts', 'srate', 'data', '-v7'); "
        "clear ALLEEG STUDY EEG subject data chan_labels event_type event_latency event_duration;",
        nargout=0,
    )

    saved = scipy.io.loadmat(mat_path, squeeze_me=True, chars_as_strings=True)
    assert python_eeg["subject"] == saved["subject"]
    assert int(python_eeg["nbchan"]) == int(saved["nbchan"])
    assert int(python_eeg["pnts"]) == int(saved["pnts"])
    assert float(python_eeg["srate"]) == float(saved["srate"])
    python_data = np.asarray(python_eeg["data"])
    matlab_data = np.asarray(saved["data"])
    assert matlab_data.shape == python_data.shape
    assert np.array_equal(matlab_data, python_data.astype(np.float32))

    python_labels = [str(channel["labels"]).strip() for channel in python_eeg["chanlocs"]]
    assert python_labels == [label.strip() for label in _saved_strings(saved["chan_labels"])]

    matlab_types = _saved_strings(saved["event_type"])
    matlab_latency = np.asarray(saved["event_latency"], dtype=float).ravel()
    matlab_duration = np.asarray(saved["event_duration"], dtype=float).ravel()
    assert len(python_eeg["event"]) == len(matlab_types) == matlab_latency.size == matlab_duration.size
    python_latency = np.array([float(event["latency"]) for event in python_eeg["event"]])
    python_duration = np.array([float(event["duration"]) for event in python_eeg["event"]])
    assert [_event_token(event["type"]) for event in python_eeg["event"]] == [
        _event_token(token) for token in matlab_types
    ]
    np.testing.assert_allclose(python_latency, matlab_latency, rtol=0, atol=0)
    np.testing.assert_allclose(python_duration, matlab_duration, rtol=0, atol=0, equal_nan=True)


_COORD_FIELDS = ("theta", "radius", "X", "Y", "Z", "sph_theta", "sph_phi", "sph_radius")


def _empty_coordinate(value: object) -> bool:
    return isinstance(value, np.ndarray) and value.size == 0


@pytest.mark.parametrize("axis", ["X", "Y", "Z"])
def test_chanloc_has_coords_rejects_empty_row(axis: str) -> None:
    from eegprep.plugins.EEG_BIDS.coords import chanloc_has_coords

    coords = {"X": 0, "Y": 32, "Z": 19}
    assert chanloc_has_coords(coords)
    assert not chanloc_has_coords({**coords, axis: np.empty((1, 0))})


@pytest.mark.parametrize("with_electrodes", [False, True])
def test_pop_load_frombids_set_with_empty_positions(tmp_path: Path, with_electrodes: bool) -> None:
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "empty", "BIDSVersion": "1.9.0"}))
    (eeg_dir / "sub-01_task-x_channels.tsv").write_text("name\ttype\tunits\nC0\tEEG\tuV\nC1\tEEG\tuV\n")
    electrodes = eeg_dir / "sub-01_electrodes.tsv"
    if with_electrodes:
        electrodes.write_text("name\tx\ty\tz\nC0\t77\t32\t19\nC1\t77\t-32\t19\n")
        (eeg_dir / "sub-01_coordsystem.json").write_text(
            json.dumps({"EEGCoordinateSystem": "EEGLAB", "EEGCoordinateUnits": "mm"})
        )

    # EEGLAB saves empty positions with different shapes on the first and subsequent channels.
    path = eeg_dir / "sub-01_task-x_eeg.set"
    data = np.arange(2000, dtype=np.float32).reshape(2, 1000)
    chanlocs = np.empty((1, 2), dtype=[(key, object) for key in ("labels", "X", "Y", "Z")])
    for i, label in enumerate(("C0", "C1")):
        empty = np.empty((i, 0))
        chanlocs[0, i] = (label, empty, empty, empty)
    recording = {
        "data": data,
        "srate": 100,
        "nbchan": 2,
        "pnts": 1000,
        "trials": 1,
        "xmin": 0,
        "xmax": 9.99,
        "chanlocs": chanlocs,
    }
    scipy.io.savemat(path, {"EEG": recording})
    raw = pop_loadset(str(path))
    for axis in ("X", "Y", "Z"):
        assert [ch[axis].shape for ch in raw["chanlocs"]] == [(0, 0), (1, 0)]

    eeg, report = pop_load_frombids(str(path), infer_locations=False, bidsevent=False, return_report=True)

    assert [ch["labels"] for ch in eeg["chanlocs"]] == ["C0", "C1"]
    np.testing.assert_array_equal(eeg["data"], data)
    assert report["EEGFileHadLocations"] == 0
    if with_electrodes:
        assert report["NumUpdatedChanlocs"] == 2
        assert Path(report["ElectrodesFrom"]) == electrodes.relative_to(tmp_path)
        xyz = [[ch[axis] for axis in ("X", "Y", "Z")] for ch in eeg["chanlocs"]]
        np.testing.assert_array_equal(xyz, [[77, 32, 19], [77, -32, 19]])
    else:
        assert all(_empty_coordinate(ch[axis]) for ch in eeg["chanlocs"] for axis in ("X", "Y", "Z"))


def test_missing_electrode_coordinates_round_trip_as_empty_arrays(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
    from eegprep.functions.popfunc.pop_loadset import pop_loadset

    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0", "DatasetType": "raw"})
    )
    names = ["Fz", "Cz", "Pz"]
    edf_path = eeg_dir / "sub-01_task-x_eeg.edf"
    _write_edf_family(
        edf_path,
        list(np.random.default_rng(0).standard_normal((len(names), 250)) * 20),
        labels=names,
        srate=250,
        file_type=pyedflib.FILETYPE_EDFPLUS,
        digital_min=-32768,
        digital_max=32767,
    )
    (eeg_dir / "sub-01_task-x_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{name}\tEEG\tuV\n" for name in names)
    )
    (eeg_dir / "sub-01_electrodes.tsv").write_text("name\tx\ty\tz\nFz\t0\t37\t84\nCz\t0\t-34\t105\n")
    (eeg_dir / "sub-01_coordsystem.json").write_text(
        json.dumps({"EEGCoordinateSystem": "MNI305", "EEGCoordinateUnits": "mm"})
    )

    eeg = pop_load_frombids(str(edf_path), bidsevent=False, verbose=False)
    located = eeg["chanlocs"][0]
    missing = eeg["chanlocs"][2]
    assert located["labels"] == "Fz"
    assert missing["labels"] == "Pz"
    assert np.isfinite(float(located["X"]))
    assert all(_empty_coordinate(missing[field]) for field in _COORD_FIELDS)
    assert all(_empty_coordinate(eeg["chaninfo"][key]) for key in ("plotrad", "shrink"))

    out = tmp_path / "out.set"
    pop_saveset(eeg, str(out))
    reloaded = pop_loadset(str(out))
    assert all(_empty_coordinate(reloaded["chanlocs"][2][field]) for field in _COORD_FIELDS)
    np.testing.assert_allclose(float(reloaded["chanlocs"][0]["X"]), float(located["X"]))
    assert all(_empty_coordinate(reloaded["chaninfo"][key]) for key in ("plotrad", "shrink"))


@pytest.mark.parametrize(("with_channels", "with_electrodes"), [(True, True), (True, False)])
def test_pop_load_frombids_matches_channel_names_made_of_digits(
    tmp_path: Path, with_channels: bool, with_electrodes: bool
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    eeg_dir = edf_path.parent
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE), np.zeros(EDF_SRATE)],
        labels=["01", "02"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDFPLUS,
        digital_min=-32768,
        digital_max=32767,
    )
    channels = eeg_dir / "sub-01_task-x_channels.tsv"
    if with_channels:
        channels.write_text("name\ttype\tunits\treference\n01\tEOG\tuV\t02\n02\tEEG\tuV\tn/a\n")
    else:
        channels.unlink()
    if with_electrodes:
        (eeg_dir / "sub-01_task-x_electrodes.tsv").write_text("name\tx\ty\tz\n01\t77\t32\t19\n02\t77\t-32\t19\n")
        (eeg_dir / "sub-01_task-x_coordsystem.json").write_text(
            json.dumps({"EEGCoordinateSystem": "EEGLAB", "EEGCoordinateUnits": "mm"})
        )

    eeg, report = pop_load_frombids(
        str(edf_path), infer_locations=False, bidsevent=False, return_report=True, verbose=False
    )

    locs = eeg["chanlocs"]
    assert [loc["labels"] for loc in locs] == ["01", "02"]
    assert report["Warnings"] == []
    if with_channels:
        assert [loc["type"] for loc in locs] == ["EOG", "EEG"]
        assert locs[0]["ref"] != ""
    if with_electrodes:
        xyz = [[loc[field] for field in ("X", "Y", "Z")] for loc in locs]
        np.testing.assert_allclose(xyz, [[77, 32, 19], [77, -32, 19]])


def _write_coordsystem_bids(
    root: Path, system: str | None, fp1_xyz: tuple[float, float, float], *, description: str | None = None
) -> Path:
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}))
    edf_path = eeg_dir / "sub-01_task-rest_eeg.edf"
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE)],
        labels=["Fp1"],
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDFPLUS,
        digital_min=-32768,
        digital_max=32767,
    )
    (eeg_dir / "sub-01_task-rest_channels.tsv").write_text("name\ttype\tunits\nFp1\tEEG\tuV\n")
    x, y, z = fp1_xyz
    (eeg_dir / "sub-01_task-rest_electrodes.tsv").write_text(f"name\tx\ty\tz\nFp1\t{x}\t{y}\t{z}\n")
    coordsystem = {"EEGCoordinateUnits": "mm"}
    if system is not None:
        coordsystem["EEGCoordinateSystem"] = system
    if description is not None:
        coordsystem["EEGCoordinateSystemDescription"] = description
    (eeg_dir / "sub-01_task-rest_coordsystem.json").write_text(json.dumps(coordsystem))
    return edf_path


@pytest.mark.parametrize(
    ("system", "fp1_xyz"),
    [
        ("EEGLAB", (77, 32, 19)),
        ("EEGLAB-HJ", (77, 32, 19)),
        # Any name with EEGLAB in it, in any case, is ALS, as it was before #692.
        ("eeglab", (77, 32, 19)),
        ("EEGLAB ", (77, 32, 19)),
        ("CTF", (77, 32, 19)),
        ("4DBti", (77, 32, 19)),
        ("KitYokogawa", (77, 32, 19)),
        ("CapTrak", (-32, 77, 19)),
        # Names match without regard to case. The schema spells this template MNI152NLin6Asym
        # from BIDS 1.11.0 and MNI152NLin6ASym before it, which the appendix's table still prints.
        ("MNI152NLin6Asym", (-32, 77, 19)),
        ("MNI152NLin6ASym", (-32, 77, 19)),
        ("captrak", (-32, 77, 19)),
    ],
)
def test_pop_load_frombids_reads_bids_frames_by_orientation(
    tmp_path: Path, system: str, fp1_xyz: tuple[float, float, float]
) -> None:
    """The BIDS coordinate-systems appendix gives CTF, 4DBti and KitYokogawa ALS, like EEGLAB."""
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_coordsystem_bids(tmp_path, system, fp1_xyz)
    eeg = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, dtype=np.float64, verbose=False)

    fp1 = eeg["chanlocs"][0]
    np.testing.assert_allclose([fp1["X"], fp1["Y"], fp1["Z"]], [77, 32, 19])
    np.testing.assert_allclose(fp1["theta"], -np.degrees(np.arctan2(32, 77)))


def test_pop_load_frombids_reads_an_eeglab_description_as_als(tmp_path: Path) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_coordsystem_bids(tmp_path, "Other", (77, 32, 19), description="EEGLAB")
    eeg = pop_load_frombids(str(edf_path), bidsevent=False, infer_locations=False, dtype=np.float64, verbose=False)

    fp1 = eeg["chanlocs"][0]
    np.testing.assert_allclose([fp1["X"], fp1["Y"], fp1["Z"]], [77, 32, 19])


# Other, a name the appendix does not list (even one that spells an orientation) and a
# coordsystem that names no system give no orientation to read, so nothing is assumed.
@pytest.mark.parametrize("system", ["Other", "ALS", "RAS", None])
def test_pop_load_frombids_leaves_unknown_frame_unlocated(tmp_path: Path, system: str | None) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_coordsystem_bids(tmp_path, system, (77, 32, 19))
    eeg, report = pop_load_frombids(
        str(edf_path), bidsevent=False, infer_locations=False, dtype=np.float64, return_report=True, verbose=False
    )

    assert all(_empty_coordinate(eeg["chanlocs"][0][field]) for field in _COORD_FIELDS)
    assert any(repr(system) in warning and "_coordsystem.json" in warning for warning in report["Warnings"]), report[
        "Warnings"
    ]


ELECTRODES_FILE = "sub-01_task-x_electrodes.tsv"


@pytest.mark.parametrize("verbose", [True, False])
@pytest.mark.parametrize("with_channels", [False, True])
def test_pop_load_frombids_reads_electrodes_with_or_without_channels(
    tmp_path: Path, with_channels: bool, verbose: bool
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    eeg_dir = edf_path.parent
    # metres, RAS (no coordsystem.json). ZZ is not a channel of the recording.
    (eeg_dir / ELECTRODES_FILE).write_text(
        "name\tx\ty\tz\nC0\t-0.032\t0.077\t0.019\nC1\t0.032\t0.077\t0.019\nZZ\t0\t0\t0.1\n"
    )
    if not with_channels:
        (eeg_dir / "sub-01_task-x_channels.tsv").unlink()

    eeg, report = pop_load_frombids(str(edf_path), infer_locations=False, return_report=True, verbose=verbose)

    xyz = [[loc[field] for field in ("X", "Y", "Z")] for loc in eeg["chanlocs"]]
    np.testing.assert_allclose(xyz, [[77, 32, 19], [77, -32, 19]])
    assert report["ElectrodesFrom"].endswith(ELECTRODES_FILE)
    assert report["NumUpdatedChanlocs"] == 2
    assert report["NotfoundChanlocs"] == ["ZZ"]
    assert len(report["Warnings"]) == 2
    assert all(ELECTRODES_FILE in warning for warning in report["Warnings"]), report["Warnings"]


@pytest.mark.parametrize("with_channels", [False, True])
def test_pop_load_frombids_names_the_electrodes_file_when_units_are_unknown(
    tmp_path: Path, with_channels: bool
) -> None:
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids

    edf_path = _write_edf_bids_dataset(tmp_path)
    eeg_dir = edf_path.parent
    # 770 is too large for a head in m, cm or mm.
    (eeg_dir / ELECTRODES_FILE).write_text("name\tx\ty\tz\nC0\t-320\t770\t190\nC1\t320\t770\t190\n")
    if not with_channels:
        (eeg_dir / "sub-01_task-x_channels.tsv").unlink()

    eeg, report = pop_load_frombids(str(edf_path), infer_locations=False, return_report=True, verbose=False)

    assert all(_empty_coordinate(loc[field]) for loc in eeg["chanlocs"] for field in _COORD_FIELDS)
    assert len(report["Warnings"]) == 2
    assert all(ELECTRODES_FILE in warning for warning in report["Warnings"]), report["Warnings"]


@pytest.mark.parametrize(("unit", "scale"), [("m", 0.001), ("cm", 0.1), ("mm", 1)])
def test_pop_load_frombids_guesses_the_same_head_in_m_cm_and_mm(tmp_path: Path, unit: str, scale: float) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    x, y, z = 32 * scale, 77 * scale, 19 * scale
    (edf_path.parent / "sub-01_task-x_electrodes.tsv").write_text(
        f"name\tx\ty\tz\nC0\t{-x}\t{y}\t{z}\nC1\t{x}\t{y}\t{z}\n"
    )

    eeg, report = pop_load_frombids(str(edf_path), infer_locations=False, return_report=True, verbose=False)

    xyz = [[loc[field] for field in ("X", "Y", "Z")] for loc in eeg["chanlocs"]]
    np.testing.assert_allclose(xyz, [[77, 32, 19], [77, -32, 19]])
    assert report["OriginalCoordUnits"] == unit
    assert report["CoordUnitsWereGuessed"]


def test_bids_edf_reader_counts_annotations_from_the_first_record(tmp_path: Path) -> None:
    """EDF+ onsets count from the header start time, and sample 1 is at the first record's time stamp."""
    from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

    edf_path = _write_edf_bids_dataset(tmp_path)
    payload = bytearray(edf_path.read_bytes())
    # The first record now starts 1 s after the header start time (same length, so the records stay aligned).
    assert payload.count(b"+0\x14\x14") == 1
    edf_path.write_bytes(payload.replace(b"+0\x14\x14", b"+1\x14\x14"))

    eeg, reader = read_edf_bdf(edf_path)

    assert reader == "read_edf_bdf"
    # A (0 s) falls before the data and is dropped, B (1 s) is sample 1, C (9.99 s) is sample 900.
    assert [(event["type"], round(event["latency"], 6)) for event in eeg["event"]] == [("B", 1), ("C", 900)]
    assert eeg["event"][-1]["duration"] == pytest.approx(50)


ENTITY_LABELS = [f"C{index}" for index in range(1, 5)]


def _write_numbered_recording(root: Path, subject: str, session: str | None, number: int) -> Path:
    """Write recording ``number`` with its only event at ``number`` seconds and only channel ``number`` typed EOG."""
    folder = root / f"sub-{subject}"
    stem = f"sub-{subject}"
    if session is not None:
        folder = folder / f"ses-{session}"
        stem += f"_ses-{session}"
    eeg_dir = folder / "eeg"
    eeg_dir.mkdir(parents=True)
    stem = str(eeg_dir / f"{stem}_task-x")
    edf_path = Path(f"{stem}_eeg.edf")
    _write_edf_family(
        edf_path,
        [np.zeros(EDF_SRATE * EDF_SECONDS)] * len(ENTITY_LABELS),
        labels=ENTITY_LABELS,
        srate=EDF_SRATE,
        file_type=pyedflib.FILETYPE_EDF,
        digital_min=-32768,
        digital_max=32767,
    )
    Path(f"{stem}_events.tsv").write_text(f"onset\tduration\ttrial_type\n{number}\t0\tA\n")
    rows = [f"{label}\t{'EOG' if index == number else 'EEG'}\tuV" for index, label in enumerate(ENTITY_LABELS, 1)]
    Path(f"{stem}_channels.tsv").write_text("name\ttype\tunits\n" + "\n".join(rows) + "\n")
    return edf_path


@pytest.mark.parametrize(
    ("location", "sessions"),
    [
        ("sub-box/mydata", [None]),
        ("sub-pilot", [None]),
        ("ses-01", ["03", "04"]),
    ],
)
def test_pop_load_frombids_reads_entities_below_the_dataset_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, location: str, sessions: list[str | None]
) -> None:
    """A folder named like a BIDS entity above the dataset, or as the dataset, sets no entity."""
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
    from eegprep.plugins.EEG_BIDS.bids import root_for_fpath
    from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files

    root = tmp_path / location
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}))
    neighbour = root.parent / "neighbour"
    neighbour.mkdir()
    (neighbour / "dataset_description.json").write_text(json.dumps({"Name": "n", "BIDSVersion": "1.9.0"}))
    _write_numbered_recording(neighbour, "09", None, 1)
    recordings = [
        (subject, session, number, _write_numbered_recording(root, subject, session, number))
        for number, (subject, session) in enumerate(
            ((subject, session) for subject in ("01", "02") for session in sessions), 1
        )
    ]

    for subject, session, number, edf_path in recordings:
        eeg = pop_load_frombids(str(edf_path), eventtype="trial_type", infer_locations=False, verbose=False)
        assert eeg["event"][0]["latency"] == number * EDF_SRATE + 1
        assert [index for index, chan in enumerate(eeg["chanlocs"], 1) if chan["type"] == "EOG"] == [number]
        assert eeg["subject"] == f"sub-{subject}"
        assert eeg["etc"]["BIDS"]["subject"] == subject
        assert eeg["etc"]["BIDS"].get("session") == session

    assert root_for_fpath(str(root)) == str(root)
    assert sorted(bids_list_eeg_files(str(root))) == sorted(str(path) for *_, path in recordings)
    assert sorted(bids_list_eeg_files(str(root), subjects=["02"])) == sorted(
        str(path) for subject, *_, path in recordings if subject == "02"
    )
    if sessions != [None]:
        assert sorted(bids_list_eeg_files(str(root), sessions=["04"])) == sorted(
            str(path) for _, session, _, path in recordings if session == "04"
        )

    monkeypatch.chdir(root)
    *_, number, edf_path = recordings[-1]
    eeg = pop_load_frombids(
        str(edf_path.relative_to(root)), eventtype="trial_type", infer_locations=False, verbose=False
    )
    assert eeg["event"][0]["latency"] == number * EDF_SRATE + 1
    assert eeg["subject"] == "sub-02"


def test_pop_load_frombids_parses_derivative_entities_and_sidecars(tmp_path: Path) -> None:
    """Derivative datasets parse entities such as desc below root and prefer matching sidecars."""
    from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
    from eegprep.plugins.EEG_BIDS.bids import layout_for_fpath

    root = tmp_path / "desc-outer" / "export"
    root.mkdir(parents=True)
    (root / "dataset_description.json").write_text(
        json.dumps(
            {
                "Name": "export",
                "BIDSVersion": "1.9.0",
                "DatasetType": "derivative",
                "GeneratedBy": [{"Name": "eegprep"}],
            }
        )
    )

    unlabeled = _write_numbered_recording(root, "01", None, 1)
    shared_only = unlabeled.with_name("sub-01_task-x_desc-cleaned_eeg.edf")
    shared_only.write_bytes(unlabeled.read_bytes())

    labeled_seed = _write_numbered_recording(root, "02", None, 2)
    for path in list(labeled_seed.parent.iterdir()):
        path.rename(path.with_name(path.name.replace("_task-x_", "_task-x_desc-cleaned_")))
    both = labeled_seed.with_name("sub-02_task-x_desc-cleaned_eeg.edf")
    shared_seed = _write_numbered_recording(tmp_path / "staging", "02", None, 1)
    for suffix in ("events.tsv", "channels.tsv"):
        (shared_seed.parent / f"sub-02_task-x_{suffix}").rename(both.parent / f"sub-02_task-x_{suffix}")

    layout = layout_for_fpath(str(shared_only))
    assert layout.parse_file_entities(str(shared_only))["desc"] == "cleaned"
    assert "desc" not in layout.parse_file_entities(str(unlabeled))

    eeg_unlabeled = pop_load_frombids(str(unlabeled), eventtype="trial_type", infer_locations=False, verbose=False)
    assert "desc" not in eeg_unlabeled["etc"]["BIDS"]

    eeg_shared = pop_load_frombids(str(shared_only), eventtype="trial_type", infer_locations=False, verbose=False)
    assert eeg_shared["etc"]["BIDS"]["desc"] == "cleaned"
    assert [int(ev["latency"]) for ev in eeg_shared["event"]] == [EDF_SRATE + 1]
    assert [index for index, chan in enumerate(eeg_shared["chanlocs"], 1) if chan["type"] == "EOG"] == [1]

    eeg_both = pop_load_frombids(str(both), eventtype="trial_type", infer_locations=False, verbose=False)
    assert eeg_both["etc"]["BIDS"]["desc"] == "cleaned"
    assert [int(ev["latency"]) for ev in eeg_both["event"]] == [2 * EDF_SRATE + 1]
    assert [index for index, chan in enumerate(eeg_both["chanlocs"], 1) if chan["type"] == "EOG"] == [2]


def _write_sample_set_bids_dataset(root: Path) -> tuple[Path, dict[str, object]]:
    """Save sample_data/eeglab_data.set inside a minimal BIDS directory."""
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(json.dumps({"Name": "sample", "BIDSVersion": "1.9.0"}))
    set_path = eeg_dir / "sub-01_task-x_eeg.set"
    pop_saveset(eeg, str(set_path))
    return set_path, eeg


def test_pop_load_frombids_keeps_fractional_sample_latencies(tmp_path: Path) -> None:
    set_path, _eeg = _write_sample_set_bids_dataset(tmp_path)
    (set_path.parent / "sub-01_task-x_events.tsv").write_text(
        "onset\tduration\tsample\tvalue\n"
        "1.000068359\tn/a\t128.0087\tsquare\n"
        "1.695380859\tn/a\t217.0087\tsquare\n"
        "2.082407314\tn/a\t266.5481\trt\n"
        "2.34375\tn/a\t300\trt\n"
    )

    imported, report = pop_load_frombids(
        str(set_path),
        bidsevent="replace",
        infer_locations=False,
        return_report=True,
        verbose=False,
    )

    assert report["EventTimingSource"] == "sample"
    assert [str(event["type"]) for event in imported["event"]] == ["square", "square", "rt", "rt"]
    latencies = [float(event["latency"]) for event in imported["event"]]
    np.testing.assert_allclose(latencies, [129.0087, 218.0087, 267.5481, 301.0], rtol=0, atol=1e-9)


def test_pop_load_frombids_merge_matches_rounded_fractional_samples(tmp_path: Path) -> None:
    set_path, eeg = _write_sample_set_bids_dataset(tmp_path)
    srate = float(eeg["srate"])
    expected_latencies = [float(event["latency"]) for event in eeg["event"]]
    rows = [
        f"{(latency - 1.0) / srate:.9f}\tn/a\t{latency - 1.0:.4f}\t{event['type']}"
        for event, latency in zip(eeg["event"], expected_latencies, strict=True)
    ]
    (set_path.parent / "sub-01_task-x_events.tsv").write_text(
        "onset\tduration\tsample\tvalue\n" + "\n".join(rows) + "\n"
    )

    merged, report = pop_load_frombids(
        str(set_path),
        bidsevent="merge",
        infer_locations=False,
        return_report=True,
        verbose=False,
    )

    assert report["EventTimingSource"] == "sample"
    assert report["NumEventsFromBids"] == 0
    assert len(merged["event"]) == 154
    np.testing.assert_array_equal([float(event["latency"]) for event in merged["event"]], expected_latencies)


def test_pop_load_frombids_fractional_samples_match_matlab_bids_importeventfile(
    eeglab_matlab_engine, tmp_path: Path
) -> None:
    skip_without_matlab_plugin(eeglab_matlab_engine, "bids_importeventfile", "EEG-BIDS")
    set_path, _eeg = _write_sample_set_bids_dataset(tmp_path)
    events_tsv = set_path.parent / "sub-01_task-x_events.tsv"
    mat_path = tmp_path / "matlab_bids_events.mat"
    eeg_dir_matlab = str(set_path.parent).replace("\\", "/").replace("'", "''")
    stem_matlab = str(set_path.parent / "sub-01_task-x").replace("\\", "/").replace("'", "''")
    tsv_matlab = str(events_tsv).replace("\\", "/").replace("'", "''")
    mat_matlab = str(mat_path).replace("\\", "/").replace("'", "''")

    # bids_writeeventfile.m:68 declares omitsample's default as {'off'} instead of 'off'.
    eeglab_matlab_engine.eval(
        "clear EEG; "
        f"EEG = pop_loadset('filename', '{set_path.name}', 'filepath', '{eeg_dir_matlab}'); "
        f"bids_writeeventfile(EEG, '{stem_matlab}', 'omitsample', 'off'); "
        f"if ~isfile('{tsv_matlab}'), error('bids_writeeventfile did not write events.tsv'); end; "
        f"EEG = bids_importeventfile(EEG, '{tsv_matlab}', 'eventtype', 'value'); "
        "event_latency = double([EEG.event.latency]); "
        f"save('{mat_matlab}', 'event_latency', '-v7'); "
        "clear EEG event_latency;",
        nargout=0,
    )

    assert events_tsv.is_file()
    matlab_latency = np.asarray(scipy.io.loadmat(mat_path, squeeze_me=True)["event_latency"], dtype=float).ravel()
    assert matlab_latency.size == 154
    assert np.any(matlab_latency != np.floor(matlab_latency))

    imported, report = pop_load_frombids(
        str(set_path),
        eventtype="value",
        bidsevent="replace",
        infer_locations=False,
        return_report=True,
        verbose=False,
    )

    assert report["EventTimingSource"] == "sample"
    python_latency = np.array([float(event["latency"]) for event in imported["event"]])
    np.testing.assert_allclose(python_latency, matlab_latency, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("tsv", "eventtype", "expected_type", "expected_trial_type"),
    [
        (
            "onset\tduration\tvalue\ttype\n0\t0\tV1\tS1\n1.5\t0\tV2\tS2\n",
            "foo",
            ["", ""],
            ["S1", "S2"],
        ),
        (
            "onset\tduration\tvalue\ttype\n0\t0\tV1\tS1\n1.5\t0\tV2\tS2\n",
            "trial_type",
            ["S1", "S2"],
            None,
        ),
        (
            "onset\tduration\tvalue\ttype\n0\t0\tV1\tS1\n1.5\t0\tV2\tS2\n",
            "value",
            ["V1", "V2"],
            ["S1", "S2"],
        ),
        (
            "onset\tduration\ttrial_type\ttype\n0\t0\tX\tS1\n1.5\t0\tY\tS2\n",
            "foo",
            ["S1", "S2"],
            ["X", "Y"],
        ),
    ],
)
def test_pop_load_frombids_renames_lone_type_column_before_eventtype_lookup(
    tmp_path: Path,
    tsv: str,
    eventtype: str,
    expected_type: list[str],
    expected_trial_type: list[str] | None,
) -> None:
    edf_path = _write_edf_bids_dataset(tmp_path)
    (edf_path.parent / "sub-01_task-x_events.tsv").write_text(tsv)

    eeg, report = pop_load_frombids(
        str(edf_path),
        eventtype=eventtype,
        infer_locations=False,
        return_report=True,
        verbose=False,
    )

    for key in ("event", "urevent"):
        records = eeg[key]
        assert [ev["type"] for ev in records] == expected_type
        if expected_trial_type is None:
            assert all("trial_type" not in ev for ev in records)
        else:
            assert [ev["trial_type"] for ev in records] == expected_trial_type

    if eventtype == "foo":
        assert any(
            "(foo)" in msg and "so no event label is read from it" in msg and "use only the events" in msg
            for msg in report["Warnings"]
        ), report["Warnings"]
    else:
        assert not any("column coding for the event type" in msg for msg in report["Warnings"])
