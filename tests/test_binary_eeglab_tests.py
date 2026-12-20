"""Behavioral ports of applicable tests from EEGLAB's current binary suite."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pyedflib
import pytest
from pyedflib import highlevel

from eegprep.functions.popfunc._file_io import eeg_from_data, events_to_records
from eegprep.functions.popfunc.eeg_findboundaries import eeg_findboundaries
from eegprep.functions.popfunc.pop_biosig import pop_biosig
from eegprep.functions.popfunc.pop_fileio import _read_recording
from eegprep.functions.sigprocfunc.writegdf import writegdf
from eegprep.functions.popfunc.pop_chancoresp import pop_chancoresp
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.popfunc.pop_importpres import pop_importpres
from eegprep.functions.popfunc.pop_snapread import pop_snapread
from tests.eeglab_tests import assert_matlab_equal, assert_matlab_near, eeglab_test
from tests.eeglab_tests.backend import skip_without_matlab_plugin


BINARY_SUITE = "unittesting_binary"


def _cells(*labels):
    return np.array([labels], dtype=object)


def _write_edf_family(path: Path, data: np.ndarray, srate: int, *, bdf: bool = False) -> None:
    headers = highlevel.make_signal_headers(
        [f"E{index}" for index in range(1, data.shape[0] + 1)],
        sample_frequency=srate,
        physical_min=-200,
        physical_max=200,
    )
    file_type = pyedflib.FILETYPE_BDFPLUS if bdf else pyedflib.FILETYPE_EDFPLUS
    assert highlevel.write_edf(str(path), data, headers, file_type=file_type)


def test_pop_biosig_reads_bdf_blockrange_with_exact_metadata(tmp_path: Path) -> None:
    srate = 8
    data = np.vstack(
        [
            np.linspace(-100, 100, srate * 12),
            np.sin(np.arange(srate * 12) / 4) * 50,
        ]
    )
    filename = tmp_path / "recording.bdf"
    _write_edf_family(filename, data, srate, bdf=True)

    complete = pop_biosig(filename)
    cropped, command = pop_biosig(filename, blockrange=[1, 10], return_com=True)
    positional = pop_biosig(filename, "blockrange", [1, 10])

    assert cropped["data"].shape == (2, 9 * srate)
    assert cropped["nbchan"] == 2
    assert cropped["pnts"] == 9 * srate
    assert cropped["trials"] == 1
    assert cropped["srate"] == srate
    assert cropped["xmin"] == 0
    assert cropped["xmax"] == pytest.approx((9 * srate - 1) / srate)
    assert [loc["labels"] for loc in cropped["chanlocs"]] == ["E1", "E2"]
    np.testing.assert_array_equal(cropped["data"], complete["data"][:, srate : 10 * srate])
    np.testing.assert_array_equal(positional["data"], cropped["data"])
    assert "'blockrange', [1 10]" in command
    assert cropped["history"] == command


def test_short_windows_stay_channel_major_for_edf_bdf_and_gdf(tmp_path: Path) -> None:
    """Keep EDF, BDF, and GDF windows channel-major when they are shorter than the channel count.

    The EDF and GDF fixtures here are Python-only. The cropped window has 8
    samples and the whole short recordings have 4. EEGLAB ``pop_biosig`` cannot
    load them: ``biosig2eeglab.m`` line 198 reads ``EEG.data(end, 1:100)`` only
    for non-BDF files whose header has no events
    (``elseif isempty(dat.EVENT.POS)``) and errors when that recording has
    fewer than 100 samples. Recordings of at least 100 samples are compared
    with EEGLAB in ``test_reference_pop_biosig_short_edf_and_gdf``.
    """
    srate = 8
    nchan = 12
    samples = np.arange(nchan * srate * 3, dtype=float).reshape(nchan, srate * 3)
    samples = samples - samples.mean()
    edf = tmp_path / "wide.edf"
    bdf = tmp_path / "wide.bdf"
    _write_edf_family(edf, samples, srate)
    _write_edf_family(bdf, samples, srate, bdf=True)
    gdf = tmp_path / "wide.gdf"
    writegdf(gdf, samples, srate, labels=[f"E{index}" for index in range(1, nchan + 1)])

    for path in (edf, bdf, gdf):
        full = pop_biosig(path)
        window = pop_biosig(path, blockrange=[0.5, 1.5])
        file_window = _read_recording(path, blockrange=[0.5, 1.5])
        start = int(0.5 * full["srate"])
        stop = int(1.5 * full["srate"])
        assert full["nbchan"] == nchan
        assert window["nbchan"] == nchan
        assert window["pnts"] == stop - start
        assert window["nbchan"] > window["pnts"]
        assert window["srate"] == full["srate"]
        assert window["xmin"] == 0
        assert window["xmax"] == pytest.approx((window["pnts"] - 1) / window["srate"])
        assert [loc["labels"] for loc in window["chanlocs"]] == [loc["labels"] for loc in full["chanlocs"]]
        np.testing.assert_allclose(window["data"], full["data"][:, start:stop])
        np.testing.assert_allclose(file_window["data"], full["data"][:, start:stop])
        assert file_window["data"].shape == (nchan, stop - start)

    short = samples[:, :4]
    short_edf = tmp_path / "short.edf"
    short_gdf = tmp_path / "short.gdf"
    _write_edf_family(short_edf, short, 4)
    writegdf(short_gdf, short, 4, labels=[f"E{index}" for index in range(1, nchan + 1)])
    for path in (short_edf, short_gdf):
        loaded = pop_biosig(path)
        via_dispatcher = _read_recording(path)
        assert loaded["data"].shape == (nchan, 4)
        assert loaded["nbchan"] == nchan
        assert loaded["pnts"] == 4
        assert via_dispatcher["data"].shape == (nchan, 4)
        np.testing.assert_allclose(loaded["data"], via_dispatcher["data"])


def test_pop_snapread_imports_a_recording_shorter_than_its_channel_count(tmp_path: Path) -> None:
    filename = tmp_path / "short.sma"
    values = np.array(
        [
            [0.0, 3.0],
            [1.0, 2.0],
            [3.0, 4.0],
            [5.0, 6.0],
        ],
        dtype="<f4",
    )
    header = b'"NCHAN%"=4\n"NUM.POINTS"=2\n"ACT.FREQ"=100\n"TR"\n2026-06-05\n'
    filename.write_bytes(header + b"\xaa" + values.tobytes(order="F"))

    eeg = pop_snapread(filename)

    assert eeg["nbchan"] == 3
    assert eeg["pnts"] == 2
    assert eeg["srate"] == 100
    np.testing.assert_array_equal(eeg["data"], values[1:])
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == [(1, 2)]


CHANCORRESP_SOURCE = f"{BINARY_SUITE}/pop_chancoresp/binary_pop_chancoresp_wrapperTest.m"


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_autoselect_fiducials")
def test_upstream_chancoresp_fiducials(eeglab_backend):
    left, right = eeglab_backend(
        "pop_chancoresp",
        _cells("Nz", "lpa", "rpa", "x"),
        _cells("nZ", "rpa", "lpa", "x"),
        "gui",
        "off",
        "autoselect",
        "fiducials",
        nargout=2,
    )
    assert_matlab_near(left, np.array([[1.0, 2.0, 3.0]]))
    assert_matlab_near(right, np.array([[1.0, 3.0, 2.0]]))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_autoselect_none")
def test_upstream_chancoresp_none(eeglab_backend):
    left, right = eeglab_backend(
        "pop_chancoresp",
        _cells("a", "b", "c"),
        _cells("a", "x", "b"),
        "gui",
        "off",
        "autoselect",
        "none",
        nargout=2,
    )
    assert_matlab_near(left, np.empty((0, 0)))
    assert_matlab_near(right, np.empty((0, 0)))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_chanlists_not_empty")
def test_upstream_chancoresp_explicit_pairs(eeglab_backend):
    left, right = eeglab_backend(
        "pop_chancoresp",
        _cells("a", "b"),
        _cells("x", "y"),
        "gui",
        "off",
        "chanlist1",
        np.array([[1.0, 2.0]]),
        "chanlist2",
        np.array([[2.0, 1.0]]),
        nargout=2,
    )
    assert_matlab_near(left, np.array([[1.0, 2.0]]))
    assert_matlab_near(right, np.array([[2.0, 1.0]]))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_clear")
def test_upstream_chancoresp_clear(eeglab_backend):
    text1, text2, left, right = eeglab_backend(
        "pop_chancoresp",
        "clear",
        _cells("a", "b", "c"),
        _cells("a", "b", "x"),
        nargout=4,
    )
    np.testing.assert_array_equal(text1, _cells(" 1 -   a", " 2 -   b", " 3 -   c"))
    np.testing.assert_array_equal(text2, _cells(" 1 -   a", " 2 -   b", " 3 -   x"))
    assert_matlab_near(left, np.empty((0, 0)))
    assert_matlab_near(right, np.empty((0, 0)))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_invalid_fiducials")
def test_upstream_chancoresp_invalid_fiducials(eeglab_backend):
    left, right = eeglab_backend(
        "pop_chancoresp",
        _cells("x"),
        _cells("x"),
        "gui",
        "off",
        "autoselect",
        "fiducials",
        nargout=2,
    )
    assert_matlab_near(left, np.empty((0, 0)))
    assert_matlab_near(right, np.empty((0, 0)))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_labels_only")
def test_upstream_chancoresp_labels(eeglab_backend):
    left, right = eeglab_backend(
        "pop_chancoresp",
        _cells("a", "b", "c"),
        _cells("a", "x", "b"),
        "gui",
        "off",
        nargout=2,
    )
    assert_matlab_near(left, np.array([[1.0, 2.0]]))
    assert_matlab_near(right, np.array([[1.0, 3.0]]))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_pair")
def test_upstream_chancoresp_pair(eeglab_backend):
    text1, text2, left, right = eeglab_backend(
        "pop_chancoresp",
        "pair",
        2.0,
        3.0,
        _cells("a", "b", "c"),
        _cells("a", "b", "x"),
        np.empty((0, 0)),
        np.empty((0, 0)),
        "",
        "",
        nargout=4,
    )
    assert text1 == " 2 -   b   ->  3 -   x"
    assert text2 == " 3 -   x   ->  2 -   b"
    assert_matlab_near(left, np.array([[2.0]]))
    assert_matlab_near(right, np.array([[3.0]]))


@eeglab_test(CHANCORRESP_SOURCE, "test_pass_unpair")
def test_upstream_chancoresp_unpair(eeglab_backend):
    text1, text2, left, right = eeglab_backend(
        "pop_chancoresp",
        "unpair",
        2.0,
        3.0,
        _cells("a", "b", "c"),
        _cells("a", "b", "x"),
        np.array([[1.0, 2.0, 3.0]]),
        np.array([[1.0, 3.0, 2.0]]),
        "",
        "",
        nargout=4,
    )
    assert text1 == " 2 -   b"
    assert text2 == " 3 -   x"
    assert_matlab_near(left, np.array([[1.0, 3.0]]))
    assert_matlab_near(right, np.array([[1.0, 2.0]]))


@eeglab_test(CHANCORRESP_SOURCE, "test_test_pop_chancoresp")
def test_upstream_chancoresp_original_39_calls(eeglab_backend, request, eeglab_suite_root):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "pop_loadbv", "bva-io")
    directory = str(eeglab_suite_root / "unittesting_binary/testfiles/BVA")
    locations = [
        eeglab_backend("pop_loadbv", directory, filename)["chanlocs"]
        for filename in (
            "brainvision_genericdataformat_binarymultiplexed_int16.vhdr",
            "EEGLAB_export.vhdr",
            "BVA_withchanlocs.vhdr",
        )
    ]
    pairs = (
        (np.arange(1.0, 17.0)[None, :], np.arange(1.0, 17.0)[None, :]),
        (np.arange(1.0, 17.0)[None, :], np.arange(17.0, 33.0)[None, :]),
        (np.array([[1.0, 2.0, 3.0, 4.0, 5.0]]), np.array([[17.0, 6.0, 1.0, 30.0, 5.0]])),
    )
    for second in locations:
        eeglab_backend("pop_chancoresp", locations[0], second, "gui", "off", nargout=2)
        for mode in ("none", "all", "fiducials"):
            eeglab_backend("pop_chancoresp", locations[0], second, "gui", "off", "autoselect", mode, nargout=2)
        for mode in ("none", "all", "fiducials"):
            for left, right in pairs:
                eeglab_backend(
                    "pop_chancoresp",
                    locations[0],
                    second,
                    "gui",
                    "off",
                    "autoselect",
                    mode,
                    "chanlist1",
                    left,
                    "chanlist2",
                    right,
                    nargout=2,
                )


@eeglab_test(f"{BINARY_SUITE}/pop_chanevent/binary_pop_chanevent_wrapperTest.m", "test_test_pop_chanevent")
def test_upstream_chanevent_original_recording_and_33_calls(eeglab_backend, eeglab_suite_root):
    path = str(eeglab_suite_root / "unittesting_binary/testfiles/EGI/2epoc1flt.raw")
    eeglab_backend("pop_readegi", path)
    header, trials, events, _ = eeglab_backend("readegi", path, nargout=4)
    eeg = eeglab_backend("eeg_emptyset")
    eeg["data"] = np.concatenate((trials, events), axis=0)
    event_channel = float(trials.shape[0] + 1)
    event_code = str(np.asarray(header["eventcode"]).reshape(-1)[0])
    for delevent in ("on", "off"):
        for delchan in ("on", "off"):
            for edgelen, edge, duration in (
                (1.0, "both", "off"),
                (1.0, "leading", "off"),
                (1.0, "trailing", "off"),
                (10.0, "both", "off"),
                (10.0, "leading", "off"),
                (10.0, "trailing", "off"),
                (1.0, "leading", "on"),
                (10.0, "leading", "on"),
            ):
                eeglab_backend(
                    "pop_chanevent",
                    eeg,
                    event_channel,
                    "edge",
                    edge,
                    "edgelen",
                    edgelen,
                    "oper",
                    "",
                    "duration",
                    duration,
                    "delchan",
                    delchan,
                    "delevent",
                    delevent,
                    "nbtype",
                    np.nan,
                    "typename",
                    event_code,
                )
    eeglab_backend("pop_chanevent", eeg, event_channel)


def test_pop_chancoresp_covers_the_upstream_option_matrix() -> None:
    first = ["Nz", "LPA", "RPA", *[f"E{index}" for index in range(4, 33)]]
    same = list(first)
    different = ["Nz", "LPA", "RPA", *[f"X{index}" for index in range(4, 33)]]
    longer = [*first, *[f"E{index}" for index in range(33, 69)]]
    explicit_pairs = [
        (list(range(1, 17)), list(range(1, 17))),
        (list(range(1, 17)), list(range(17, 33))),
        ([1, 2, 3, 4, 5], [17, 6, 1, 30, 5]),
    ]

    for second, all_pairs in [
        (same, (list(range(1, 33)), list(range(1, 33)))),
        (different, ([1, 2, 3], [1, 2, 3])),
        (longer, (list(range(1, 33)), list(range(1, 33)))),
    ]:
        assert pop_chancoresp(first, second, "gui", "off") == all_pairs
        assert pop_chancoresp(first, second, "gui", "off", "autoselect", "none") == ([], [])
        assert pop_chancoresp(first, second, "gui", "off", "autoselect", "all") == all_pairs
        assert pop_chancoresp(first, second, "gui", "off", "autoselect", "fiducials") == (
            [1, 2, 3],
            [1, 2, 3],
        )
        for mode in ["none", "all", "fiducials"]:
            for left, right in explicit_pairs:
                result = pop_chancoresp(
                    first,
                    second,
                    "gui",
                    "off",
                    "autoselect",
                    mode,
                    "chanlist1",
                    left,
                    "chanlist2",
                    right,
                )
                assert result == (left, right)


def test_pop_chanevent_covers_the_upstream_33_case_option_matrix() -> None:
    trigger = np.array([0, 0, 1, 1, 0, 0, 1, 1, 0, 0, 0], dtype=float)
    eeg = eeg_from_data(
        np.vstack([np.arange(trigger.size), trigger]),
        srate=100,
        chanlocs=[{"labels": "Cz"}, {"labels": "TRIG"}],
    )
    edge_cases = [
        ("both", 1, False, [2, 5, 6, 9], None),
        ("leading", 1, False, [2, 6], None),
        ("trailing", 1, False, [5, 9], None),
        ("both", 10, False, [2, 9], None),
        ("leading", 10, False, [2], None),
        ("trailing", 10, False, [9], None),
        ("leading", 1, True, [2, 6], [2, 2]),
        ("leading", 10, True, [2], [6]),
    ]

    for delchan in ["on", "off"]:
        for delevent in ["on", "off"]:
            for edge, edgelen, duration, latencies, durations in edge_cases:
                out = pop_chanevent(
                    eeg,
                    2,
                    "edge",
                    edge,
                    "edgelen",
                    edgelen,
                    "oper",
                    "",
                    "duration",
                    "on" if duration else "off",
                    "delchan",
                    delchan,
                    "delevent",
                    delevent,
                    "nbtype",
                    np.nan,
                    "typename",
                    "TRIG",
                )
                events = [dict(event) for event in out["event"]]
                assert [event["latency"] for event in events] == latencies
                assert [event["type"] for event in events] == ["TRIG"] * len(latencies)
                assert [event["urevent"] for event in events] == list(range(len(events)))
                assert out["nbchan"] == (1 if delchan == "on" else 2)
                if durations is not None:
                    assert [event["duration"] for event in events] == durations

    default = pop_chanevent(eeg, 2)
    assert [event["latency"] for event in default["event"]] == [2, 5, 6, 9]
    assert [event["type"] for event in default["event"]] == ["chan2"] * 4
    assert default["data"].shape == (1, trigger.size)


def test_pop_importpres_covers_the_upstream_five_call_forms(tmp_path: Path) -> None:
    filename = tmp_path / "experiment.LOG"
    filename.write_text(
        "Scenario demo\n"
        "Logfile demo\n"
        "Subject demo\n"
        "Trial demo\n"
        "Timestamp demo\n"
        "Subject\tEvent Type\tCode\tTime\tDuration\n"
        "S01\tPicture\t11\t2\t1\n"
        "S01\tResponse\t12\t3\t2\n",
        encoding="utf-8",
    )
    eeg = eeg_from_data(np.zeros((1, 405)), srate=100)

    default = pop_importpres(eeg, filename)
    labels_only = pop_importpres(eeg, filename, "Event Type", "Time", "None")
    with_duration = pop_importpres(eeg, filename, "Event Type", "Time", "Duration")
    explicit = pop_importpres(
        eeg,
        filename,
        "Event Type",
        "Time",
        "None",
        0,
        "timeunit",
        1,
        "append",
        "no",
        "indices",
        [],
        "align",
        0,
        "optimalign",
        "on",
    )
    skipped = pop_importpres(
        eeg,
        filename,
        "Event Type",
        "Time",
        "None",
        0,
        "skipline",
        5,
        "timeunit",
        1,
        "append",
        "no",
        "indices",
        [],
        "align",
        0,
        "optimalign",
        "on",
    )

    assert [event["type"] for event in default["event"]] == [11, 12]
    assert [event["latency"] for event in default["event"]] == pytest.approx([1.02, 1.03])
    assert [event["type"] for event in labels_only["event"]] == ["Picture", "Response"]
    assert all("duration" not in event for event in labels_only["event"])
    assert [event["duration"] for event in with_duration["event"]] == pytest.approx([0.01, 0.02])
    assert [event["latency"] for event in explicit["event"]] == [201, 301]
    assert [(event["type"], event["latency"]) for event in skipped["event"]] == [
        (event["type"], event["latency"]) for event in explicit["event"]
    ]


def _write_snapmaster(path: Path) -> np.ndarray:
    nframes = 405
    values = np.vstack(
        [
            np.r_[np.zeros(2), np.ones(2) * 3, np.zeros(396), np.ones(2) * 3, np.zeros(3)],
            np.arange(nframes, dtype=float),
            -np.arange(nframes, dtype=float),
        ]
    ).astype("<f4")
    header = b'"NCHAN%"=3\n"NUM.POINTS"=405\n"ACT.FREQ"=100\n"TR"\n2026-06-05\n'
    path.write_bytes(header + b"\xaa" + values.tobytes(order="F"))
    return values[1:]


def test_pop_snapread_applies_each_upstream_gain_and_builds_eeg_metadata(tmp_path: Path) -> None:
    filename = tmp_path / "TEST.SMA"
    expected = _write_snapmaster(filename)

    default = pop_snapread(filename)
    gain_400 = pop_snapread(filename, 400)
    gain_one, command = pop_snapread(filename, 1, return_com=True)

    np.testing.assert_array_equal(default["data"], expected)
    np.testing.assert_array_equal(gain_400["data"], expected * 400)
    np.testing.assert_array_equal(gain_one["data"], expected)
    assert gain_one["nbchan"] == 2
    assert gain_one["pnts"] == 405
    assert gain_one["trials"] == 1
    assert gain_one["srate"] == 100
    assert [event["latency"] for event in gain_one["event"]] == [3, 401]
    assert [event["type"] for event in gain_one["event"]] == [1, 1]
    assert gain_one["history"] == command


@eeglab_test(f"{BINARY_SUITE}/snapread/binary_snapread_wrapperTest.m", "test_test_snapread")
def test_upstream_snapread_original_recording_and_offsets(eeglab_backend, eeglab_suite_root):
    filename = str(eeglab_suite_root / "unittesting_binary/testfiles/SMA/TEST.SMA")
    # The upstream calls request one output. MATLAB removes the event channel
    # only when requesting three or more outputs, so preserve nargout here.
    complete = eeglab_backend("snapread", filename)
    after_400 = eeglab_backend("snapread", filename, 400.0)
    after_one = eeglab_backend("snapread", filename, 1.0)
    np.testing.assert_array_equal(after_400, complete[:, 400:])
    np.testing.assert_array_equal(after_one, complete[:, 1:])


@eeglab_test(f"{BINARY_SUITE}/pop_snapread/binary_pop_snapread_wrapperTest.m", "test_test_pop_snapread")
def test_upstream_pop_snapread_original_recording_and_gains(eeglab_backend, eeglab_suite_root):
    filename = str(eeglab_suite_root / "unittesting_binary/testfiles/SMA/TEST.SMA")
    default = eeglab_backend("pop_snapread", filename)
    gain_400 = eeglab_backend("pop_snapread", filename, 400.0)
    gain_one = eeglab_backend("pop_snapread", filename, 1.0)
    np.testing.assert_array_equal(gain_400["data"], gain_one["data"] * 400)
    np.testing.assert_array_equal(default["data"], gain_one["data"])


@eeglab_test(f"{BINARY_SUITE}/pop_biosig/binary_pop_biosig_wrapperTest.m", "test_test_pop_biosig")
def test_upstream_pop_biosig_original_bdf_blockrange(eeglab_backend, request, eeglab_suite_root):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "sopen", "Biosig")
    filename = eeglab_suite_root / "unittesting_binary/testfiles/BDF/jo1_3.bdf"
    eeglab_backend("pop_biosig", str(filename), "blockrange", np.array([[1.0, 10.0]]))


@eeglab_test(f"{BINARY_SUITE}/pop_biosig/binary_pop_biosig_wrapperTest.m", "test_test_pop_biosig_timerange")
@pytest.mark.gui
def test_upstream_pop_biosig_original_edf_overlap(request, eeglab_backend, eeglab_suite_root):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "sopen", "Biosig")
    filename = str(eeglab_suite_root / "unittesting_binary/testfiles/BDF/5038.edf")
    first = eeglab_backend("pop_biosig", filename, "blockrange", np.array([[0.0, 30.0]]))
    second = eeglab_backend("pop_biosig", filename, "blockrange", np.array([[29.0, 60.0]]))
    np.testing.assert_array_equal(first["data"][0, -256:], second["data"][0, :256])
    chunks = (first["data"][0:1, -256:], second["data"][0:1, :256])
    if request.config.getoption("--eeglab-backend") == "matlab":
        eeglab_backend("figure", nargout=0)
        try:
            eeglab_backend("subplot", 2.0, 1.0, 1.0, nargout=0)
            eeglab_backend("imagesc", chunks[0], nargout=0)
            eeglab_backend("title", "Overlapping of 2 EEG chunks", "FontSize", 14.0, nargout=0)
            eeglab_backend("ylabel", "Chunk 1", nargout=0)
            eeglab_backend("subplot", 2.0, 1.0, 2.0, nargout=0)
            eeglab_backend("imagesc", chunks[1], nargout=0)
            eeglab_backend("ylabel", "Chunk 2", nargout=0)
            eeglab_backend("grid", "on", nargout=0)
        finally:
            eeglab_backend("close", nargout=0)
    else:
        figure, axes = plt.subplots(2, 1)
        try:
            axes[0].imshow(chunks[0], aspect="auto")
            axes[0].set_title("Overlapping of 2 EEG chunks", fontsize=14)
            axes[0].set_ylabel("Chunk 1")
            axes[1].imshow(chunks[1], aspect="auto")
            axes[1].set_ylabel("Chunk 2")
            axes[1].grid(True)
        finally:
            plt.close(figure)


@eeglab_test(f"{BINARY_SUITE}/pop_biosig/binary_pop_biosig_wrapperTest.m", "test_test_pop_biosig_lastchannel")
def test_upstream_pop_biosig_last_channel_rule(eeglab_backend, request, eeglab_suite_root):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "sopen", "Biosig")
    recordings = eeglab_suite_root / "unittesting_binary/testfiles/BDF"

    # a file with fewer than 100 samples is read and keeps its 7 channels
    short = eeglab_backend("pop_biosig", str(eeglab_suite_root / "unittesting_sigprocfunc/openbdf/test_chan_types.bdf"))
    assert np.ravel(short["nbchan"]).item() == 7
    assert np.size(short["event"]) == 0

    # 'EEG O2' holds 48 different values, one in its first 100 samples: the label says it is a signal
    labeled = eeglab_backend("pop_biosig", str(eeglab_suite_root / "eeglab/sample_data/test_data/test.edf"))
    assert np.ravel(labeled["nbchan"]).item() == 16
    assert np.size(labeled["event"]) == 0

    # an EEG signal that starts flat (sleep recording) stays data
    flat = eeglab_backend("pop_biosig", str(recordings / "5038.edf"), "blockrange", np.array([[0.0, 10.0]]))
    assert np.ravel(flat["nbchan"]).item() == 8

    # the BioSemi Status channel is not concerned
    status = eeglab_backend("pop_biosig", str(recordings / "jo1_3.bdf"))
    assert np.ravel(status["nbchan"]).item() == 256
    assert np.size(status["event"]) == 120


def _biosig_event_text(value) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    return str(value)


def _biosig_event_float(value) -> float:
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    return float(value)


def _biosig_boundary_indices(eeglab_backend, request, eeg: dict) -> list[int]:
    if request.config.getoption("--eeglab-backend") == "matlab":
        found = eeglab_backend("eeg_findboundaries", eeg)
        return [int(index) - 1 for index in np.asarray(found, dtype=int).ravel()]
    return list(eeg_findboundaries(EEG=eeg))


def _check_edfplusd_data(eeg: dict, ramp: np.ndarray) -> None:
    assert np.ravel(eeg["trials"]).item() == 1
    assert np.ravel(eeg["srate"]).item() == 50
    first_channel = np.asarray(eeg["data"][0], dtype=np.float64).reshape(1, -1)
    assert_matlab_equal(first_channel, np.asarray(ramp, dtype=np.float64).reshape(1, -1))


def _check_edfplusd_boundaries(eeglab_backend, request, eeg: dict, expected: np.ndarray) -> None:
    events = events_to_records(eeg["event"])
    indices = _biosig_boundary_indices(eeglab_backend, request, eeg)
    if indices:
        found = np.array(
            [[_biosig_event_float(events[i]["latency"]), _biosig_event_float(events[i]["duration"])] for i in indices],
            dtype=float,
        )
    else:
        found = np.zeros((0, 2), dtype=float)
    assert found.shape == expected.shape, f"{found} != {expected}"
    assert bool(np.all(np.abs(found - expected) <= 1e-9)), f"{found} != {expected}"


@eeglab_test(f"{BINARY_SUITE}/pop_biosig/binary_pop_biosig_wrapperTest.m", "test_pass_edfplusd_boundaries")
def test_pass_edfplusd_boundaries(eeglab_backend, request, eeglab_suite_root, tmp_path):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "sopen", "Biosig")
    folder = eeglab_suite_root / "unittesting_binary/pop_biosig"
    filename = folder / "edf_plus_d_gaps.edf"
    expected = np.array([[100.5, 50.0], [200.5, 12.5], [350.5, 100.0]])

    eeg = eeglab_backend("pop_biosig", str(filename))
    _check_edfplusd_data(eeg, np.arange(1, 401, dtype=float))
    _check_edfplusd_boundaries(eeglab_backend, request, eeg, expected)

    bdf = eeglab_backend("pop_biosig", str(folder / "bdf_plus_d_gaps.bdf"))
    _check_edfplusd_data(bdf, np.arange(1, 401, dtype=float))
    _check_edfplusd_boundaries(eeglab_backend, request, bdf, expected)

    subrange = eeglab_backend("pop_biosig", str(filename), "blockrange", np.array([[1.0, 6.0]]))
    _check_edfplusd_data(subrange, np.arange(51, 301, dtype=float))
    _check_edfplusd_boundaries(eeglab_backend, request, subrange, np.array([[50.5, 50.0], [150.5, 12.5]]))

    payload = filename.read_bytes()
    assert payload.count(b"+10.25") == 1
    for suffix, last_start, last_bound in (
        ("short", b"+8.265", np.zeros((0, 2), dtype=float)),
        ("gap", b"+8.270", np.array([[350.5, 1.0]])),
    ):
        rewritten = tmp_path / f"edf_plus_d_{suffix}.edf"
        rewritten.write_bytes(payload.replace(b"+10.25", last_start))
        updated = eeglab_backend("pop_biosig", str(rewritten))
        _check_edfplusd_boundaries(eeglab_backend, request, updated, np.vstack([expected[:2], last_bound]))

    continuous = eeglab_backend("pop_biosig", str(eeglab_suite_root / "unittesting_binary/testfiles/EDF+/S001R01.edf"))
    assert _biosig_boundary_indices(eeglab_backend, request, continuous) == []


def _check_edfplus_events(
    eeglab_backend, request, eeg: dict, types: list[str], latencies: list[float], durations: list[float]
) -> None:
    events = events_to_records(eeg["event"])
    boundaries = set(_biosig_boundary_indices(eeglab_backend, request, eeg))
    kept = [event for index, event in enumerate(events) if index not in boundaries]
    assert len(kept) == len(types), f"{kept!r} != {types!r}"
    if not types:
        return
    assert [_biosig_event_text(event["type"]) for event in kept] == types
    found_lat = np.array([_biosig_event_float(event["latency"]) for event in kept], dtype=float)
    found_dur = np.array([_biosig_event_float(event["duration"]) for event in kept], dtype=float)
    assert bool(np.all(np.abs(found_lat - np.asarray(latencies, dtype=float)) <= 1e-9)), f"{found_lat} != {latencies}"
    assert bool(np.all(np.abs(found_dur - np.asarray(durations, dtype=float)) <= 1e-9)), f"{found_dur} != {durations}"


@eeglab_test(f"{BINARY_SUITE}/pop_biosig/binary_pop_biosig_wrapperTest.m", "test_pass_edfplus_annotations")
def test_pass_edfplus_annotations(eeglab_backend, request, eeglab_suite_root):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "sopen", "Biosig")
    folder = eeglab_suite_root / "unittesting_binary/pop_biosig"
    chinese = chr(20208) + chr(21351)
    utf8_file = str(folder / "test_utf8_annotations.edf")

    eeg = eeglab_backend("pop_biosig", utf8_file)
    _check_edfplus_events(eeglab_backend, request, eeg, ["RECORD START", chinese], [1.0, 401.0], [0.0, 100.0])

    subrange = eeglab_backend("pop_biosig", utf8_file, "blockrange", np.array([[1.0, 5.0]]))
    _check_edfplus_events(eeglab_backend, request, subrange, [chinese], [201.0], [100.0])

    without_annot = eeglab_backend("pop_biosig", utf8_file, "importannot", "off")
    _check_edfplus_events(eeglab_backend, request, without_annot, [], [], [])

    for name in ("edf_plus_d_gaps.edf", "bdf_plus_d_gaps.bdf"):
        gapped = eeglab_backend("pop_biosig", str(folder / name))
        _check_edfplus_events(eeglab_backend, request, gapped, ["stim", "resp"], [126.0, 226.0], [0.0, 10.0])


@eeglab_test(f"{BINARY_SUITE}/pop_importpres/binary_pop_importpres_wrapperTest.m", "test_test_pop_importpres")
def test_upstream_pop_importpres_original_recording_and_log(eeglab_backend, eeglab_suite_root):
    directory = eeglab_suite_root / "unittesting_binary/testfiles/SMA"
    eeg = eeglab_backend("pop_snapread", str(directory / "TEST.SMA"), 400.0)
    log = str(directory / "TEST.LOG")
    eeglab_backend("pop_importpres", eeg, log)
    eeglab_backend("pop_importpres", eeg, log, "Event Type", "Time", "None")
    eeglab_backend("pop_importpres", eeg, log, "Event Type", "Time", "Duration")
    options = ("timeunit", 1.0, "append", "no", "indices", np.empty((0, 0)), "align", 0.0, "optimalign", "on")
    eeglab_backend("pop_importpres", eeg, log, "Event Type", "Time", "None", 0.0, *options)
    eeglab_backend("pop_importpres", eeg, log, "Event Type", "Time", "None", 0.0, "skipline", 5.0, *options)


@pytest.mark.parametrize("seconds", [3, 7])
def test_pop_biosig_settings_show_selected_recording_duration(tmp_path, seconds):
    pytest.importorskip("biosig")
    path = tmp_path / "recording.edf"
    _write_edf_family(path, np.zeros((2, seconds * 8)), 8)

    class Cancel:
        def run(self, spec, initial_values=None):
            assert any(f"(default all [0 {seconds}])" in control.string for control in spec.controls)
            return None

    assert pop_biosig(path, gui=True, renderer=Cancel(), return_com=True) == ({}, "")
