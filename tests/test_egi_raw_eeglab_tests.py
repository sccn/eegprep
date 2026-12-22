"""EGI Simple Binary imports.

The test_upstream_* cases use eeglab_backend on the suite recordings.
Python tests use generated RAW files and check montage handling separately.
See tests/eeglab_tests/__init__.py for the EEGLAB and suite pins.
"""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import pytest

from eegprep import pop_readegi, pop_readsegegi, readegi, readegihdr
from eegprep.functions.sigprocfunc.readegilocs import readegilocs
from tests.eeglab_tests import eeglab_test


BINARY_SUITE = "unittesting_binary"
_SAMPLE_DTYPES = {2: ">i2", 3: ">i2", 4: ">f4", 5: ">f4", 6: ">f8", 7: ">f8"}


def _segmented_values() -> tuple[np.ndarray, np.ndarray]:
    signals = np.array(
        [
            [[1, 11, 21], [2, 12, 22], [3, 13, 23], [4, 14, 24]],
            [[31, 41, 51], [32, 42, 52], [33, 43, 53], [34, 44, 54]],
        ],
        dtype=float,
    )
    events = np.array([[[0, 0, 0], [0, 0, 0], [5, 6, 7], [0, 0, 0]]], dtype=float)
    return signals, events


def _write_egi_raw(
    path: Path,
    version: int,
    signals: np.ndarray,
    *,
    events: np.ndarray | None = None,
    event_codes: tuple[str, ...] = (),
    category_names: tuple[str, ...] = ("Eyes open", "Eyes closed"),
    category_indices: tuple[int, ...] | None = None,
    segment_start_times: tuple[int, ...] | None = None,
    sample_rate: int = 250,
    gain: int = 1,
    bits: int = 12,
    signal_range: int = 4096,
    header_version: int | None = None,
) -> None:
    segmented = version in {3, 5, 7}
    data = np.asarray(signals)
    expected_ndim = 3 if segmented else 2
    if data.ndim != expected_ndim:
        raise ValueError(f"version {version} data must have {expected_ndim} dimensions")
    nchan = data.shape[0]
    sample_shape = data.shape[1:]
    if events is None:
        event_data = np.empty((0, *sample_shape))
    else:
        event_data = np.asarray(events)
    if event_data.shape != (len(event_codes), *sample_shape):
        raise ValueError("event data shape does not match event codes and signal samples")

    encoded_version = header_version or version
    output = bytearray(
        struct.pack(
            ">i6hi5h",
            encoded_version,
            2025,
            2,
            3,
            4,
            5,
            6,
            7,
            sample_rate,
            nchan,
            gain,
            bits,
            signal_range,
        )
    )
    if segmented:
        segments = data.shape[2]
        categories = category_indices or tuple(1 for _ in range(segments))
        start_times = segment_start_times or tuple(index * 100 for index in range(segments))
        output.extend(struct.pack(">h", len(category_names)))
        for name in category_names:
            encoded = name.encode("latin-1")
            output.extend(struct.pack(">B", len(encoded)))
            output.extend(encoded)
        output.extend(struct.pack(">hi", segments, data.shape[1]))
    else:
        output.extend(struct.pack(">i", data.shape[1]))
        categories = ()
        start_times = ()
    output.extend(struct.pack(">h", len(event_codes)))
    for code in event_codes:
        output.extend(code.encode("latin-1")[:4].ljust(4, b" "))

    dtype = _SAMPLE_DTYPES[version]
    if segmented:
        for segment, (category, start_time) in enumerate(zip(categories, start_times)):
            output.extend(struct.pack(">hi", category, start_time))
            block = np.vstack((data[:, :, segment], event_data[:, :, segment]))
            output.extend(block.T.astype(dtype).tobytes())
    else:
        block = np.vstack((data, event_data))
        output.extend(block.T.astype(dtype).tobytes())
    path.write_bytes(output)


def test_segmented_egi_dialog_uses_header_for_frames_and_montage(tmp_path):
    signal = np.ones((129, 4, 2), dtype=float)
    path = tmp_path / "epochs.raw"
    _write_egi_raw(path, 5, signal)

    class Select:
        def run(self, spec, initial_values=None):
            by_tag = {item.tag: item for item in spec.controls if item.tag}
            assert any("1:2" in item.string for item in spec.controls)
            assert by_tag["fileloc"].string.split("|")[0] == "GSN129.sfp"
            return {"datachunks": "2", "fileloc": 1}

    selected, command = pop_readegi(path, gui=True, renderer=Select(), return_com=True)
    direct = pop_readegi(path, [2], fileloc="GSN129.sfp")
    np.testing.assert_array_equal(selected["data"], direct["data"])
    assert selected["chanlocs"][0]["labels"] == "E1"
    assert "GSN129.sfp" in command


def test_continuous_egi_skips_the_segment_dialog(tmp_path):
    path = tmp_path / "continuous.raw"
    _write_egi_raw(path, 4, np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]))
    gui = pop_readegi(path, gui=True)
    direct = pop_readegi(path)
    np.testing.assert_array_equal(gui["data"], direct["data"])


def test_readegi_decodes_selected_segments_samples_events_and_categories(tmp_path: Path) -> None:
    signals, events = _segmented_values()
    filename = tmp_path / "TESTEGI.RAW"
    _write_egi_raw(
        filename,
        3,
        signals,
        events=events,
        event_codes=("stim",),
        category_indices=(1, 2, 2),
        segment_start_times=(100, 200, 300),
    )

    header, trial_data, event_data, categories = readegi(filename, [3, 1])

    assert header["version"] == 3
    assert header["segmented"] is True
    assert header["samp_rate"] == 250
    assert header["nchan"] == 2
    assert header["segments"] == 3
    assert header["segsamps"] == 4
    assert header["eventcode"] == ["stim"]
    assert header["catname"] == ["Eyes open", "Eyes closed"]
    assert header["segment_start_times"].tolist() == [100, 300]
    np.testing.assert_array_equal(trial_data, np.concatenate((signals[:, :, 0], signals[:, :, 2]), axis=1))
    np.testing.assert_array_equal(event_data, np.concatenate((events[:, :, 0], events[:, :, 2]), axis=1))
    np.testing.assert_array_equal(categories, [1, 2])


def test_pop_readegi_builds_an_epoched_dataset_with_events_and_categories(tmp_path: Path) -> None:
    signals, events = _segmented_values()
    filename = tmp_path / "TESTEGI.RAW"
    _write_egi_raw(
        filename,
        3,
        signals,
        events=events,
        event_codes=("stim",),
        category_indices=(1, 2, 2),
    )

    eeg, command = pop_readegi(filename, [1, 3], fileloc="", return_com=True)

    assert eeg["data"].shape == (2, 4, 2)
    np.testing.assert_array_equal(eeg["data"], signals[:, :, [0, 2]])
    assert eeg["nbchan"] == 2
    assert eeg["pnts"] == 4
    assert eeg["trials"] == 2
    assert eeg["srate"] == 250
    assert eeg["xmin"] == 0
    assert eeg["xmax"] == pytest.approx(3 / 250)
    np.testing.assert_allclose(eeg["times"], [0, 4, 8, 12])
    assert [event["type"] for event in eeg["event"]] == ["stim", "stim"]
    assert [event["latency"] for event in eeg["event"]] == [2, 6]
    assert [event["epoch"] for event in eeg["event"]] == [1, 2]
    assert [event["category"] for event in eeg["event"]] == ["Eyes open", "Eyes closed"]
    assert [event["urevent"] for event in eeg["event"]] == [0, 1]
    assert eeg["chaninfo"].get("removedchans", []) == []
    assert eeg["history"] == command
    assert command == f"EEG = pop_readegi('{filename.as_posix()}', [1 3], [], '');"


def test_pop_readsegegi_joins_the_numbered_continuous_series_with_valid_metadata(tmp_path: Path) -> None:
    first_signals = np.array([[1, 2, 3, 4, 5], [11, 12, 13, 14, 15]], dtype=float)
    second_signals = np.array([[6, 7, 8, 9], [16, 17, 18, 19]], dtype=float)
    first_events = np.array([[0, 0, 1, 0, 0]], dtype=float)
    second_events = np.array([[0, 1, 0, 0]], dtype=float)
    first = tmp_path / "TEST_001.RAW"
    second = tmp_path / "TEST_002.RAW"
    _write_egi_raw(first, 2, first_signals, events=first_events, event_codes=("stim",))
    _write_egi_raw(second, 2, second_signals, events=second_events, event_codes=("stim",))

    eeg, command = pop_readsegegi(second, fileloc="", return_com=True)

    np.testing.assert_array_equal(eeg["data"], np.concatenate((first_signals, second_signals), axis=1))
    assert eeg["data"].shape == (2, 9)
    assert eeg["nbchan"] == 2
    assert eeg["pnts"] == 9
    assert eeg["trials"] == 1
    assert eeg["xmax"] == pytest.approx(8 / 250)
    assert [event["type"] for event in eeg["event"]] == ["stim", "stim"]
    assert [event["latency"] for event in eeg["event"]] == [2, 6]
    assert "TEST_001.RAW" in eeg["comments"]
    assert "TEST_002.RAW" in eeg["comments"]
    assert command == f"EEG = pop_readsegegi('{second.as_posix()}');"
    assert eeg["history"] == command


@eeglab_test(f"{BINARY_SUITE}/readegi/binary_readegi_wrapperTest.m", "test_test_readegi")
def test_upstream_readegi_original_30_segments(eeglab_backend, eeglab_suite_root):
    filename = eeglab_suite_root / "unittesting_binary/testfiles/EGI/TESTEGI.RAW"
    header, data, events, categories = eeglab_backend(
        "readegi",
        str(filename),
        np.arange(1, 31, dtype=float)[None, :],
        nargout=4,
    )
    assert data.size > 0
    assert data.shape[0] == np.asarray(header["nchan"]).item()
    # This original recording has segment categories, not event channels.
    assert events.size == 0
    assert categories.size == 30


@eeglab_test(f"{BINARY_SUITE}/pop_readegi/binary_pop_readegi_wrapperTest.m", "test_test_pop_readegi")
def test_upstream_pop_readegi_original_30_segments(eeglab_backend, eeglab_suite_root):
    filename = eeglab_suite_root / "unittesting_binary/testfiles/EGI/TESTEGI.RAW"
    eeg = eeglab_backend("pop_readegi", str(filename), np.arange(1, 31, dtype=float)[None, :])
    assert eeg["data"].size > 0
    assert np.asarray(eeg["trials"]).item() == 30


@eeglab_test(f"{BINARY_SUITE}/pop_readsegegi/binary_pop_readsegegi_wrapperTest.m", "test_test_pop_readsegegi")
def test_upstream_pop_readsegegi_original_series(eeglab_backend, eeglab_suite_root):
    filename = eeglab_suite_root / "unittesting_binary/testfiles/EGI/TEST_001.RAW"
    eeg = eeglab_backend("pop_readsegegi", str(filename))
    assert eeg["data"].size > 0
    assert np.asarray(eeg["srate"]).item() > 0


@pytest.mark.parametrize("version", [2, 4, 6])
def test_readegi_supports_every_continuous_sample_encoding(tmp_path: Path, version: int) -> None:
    values = np.array([[1, -2, 3], [4, 5, -6]], dtype=float)
    if version >= 4:
        values += 0.25
    filename = tmp_path / f"continuous-v{version}.raw"
    _write_egi_raw(filename, version, values, bits=0, signal_range=0)

    header, actual, event_data, categories = readegi(filename)

    assert header["version"] == version
    np.testing.assert_allclose(actual, values, rtol=1e-6)
    assert event_data.shape == (0, 0)
    assert categories.size == 0


def test_readegi_applies_ad_scaling_only_to_eeg_channels(tmp_path: Path) -> None:
    signals = np.array([[2048, -2048]], dtype=float)
    events = np.array([[0, 9]], dtype=float)
    filename = tmp_path / "scaled.raw"
    _write_egi_raw(
        filename,
        2,
        signals,
        events=events,
        event_codes=("stim",),
        bits=12,
        signal_range=1000,
    )

    _header, actual, event_data, _categories = readegi(filename)

    np.testing.assert_array_equal(actual, [[500, -500]])
    np.testing.assert_array_equal(event_data, events)


def test_readegi_forceversion_recovers_a_mislabeled_sample_encoding(tmp_path: Path) -> None:
    signals = np.array([[1.25, -2.5], [3.75, 4.5]])
    filename = tmp_path / "mislabeled.raw"
    _write_egi_raw(filename, 4, signals, header_version=2, bits=0, signal_range=0)

    header, actual, _events, _categories = readegi(filename, forceversion=4)

    assert header["file_version"] == 2
    assert header["version"] == 4
    np.testing.assert_array_equal(actual, signals)


def test_pop_readegi_creates_time_locking_events_when_segment_event_channels_are_absent(tmp_path: Path) -> None:
    signals = np.arange(1, 13, dtype=float).reshape(2, 3, 2)
    filename = tmp_path / "categories.raw"
    _write_egi_raw(filename, 3, signals, category_indices=(2, 1))

    eeg = pop_readegi(filename, fileloc="")

    assert [event["type"] for event in eeg["event"]] == ["TLE", "TLE"]
    assert [event["latency"] for event in eeg["event"]] == [1, 4]
    assert [event["category"] for event in eeg["event"]] == ["Eyes closed", "Eyes open"]


def test_pop_readegi_places_leading_edges_on_the_sample_before_the_new_level(tmp_path: Path) -> None:
    filename = tmp_path / "leading-edge.raw"
    events = np.array([[4, 0, 0, 7, 0]], dtype=float)
    _write_egi_raw(filename, 2, np.ones((2, 5)), events=events, event_codes=("stim",))

    eeg = pop_readegi(filename, fileloc="")

    assert [event["type"] for event in eeg["event"]] == ["stim"]
    assert [event["latency"] for event in eeg["event"]] == [3]


def test_pop_readegi_turns_every_epoc_pause_into_a_boundary(tmp_path: Path) -> None:
    single = tmp_path / "one-pause.raw"
    one_pause = np.zeros((1, 60))
    one_pause[0, 10] = 1
    _write_egi_raw(single, 2, np.ones((2, 60)), events=one_pause, event_codes=("epoc",))

    one = pop_readegi(single, fileloc="")

    assert [(event["type"], event["latency"]) for event in one["event"]] == [("boundary", 10)]
    assert one["data"].shape == (2, 60)
    assert one["trials"] == 1
    assert one["pnts"] == 60

    double = tmp_path / "two-pauses.raw"
    two_pauses = np.zeros((1, 60))
    two_pauses[0, [10, 30]] = 1
    _write_egi_raw(double, 2, np.ones((2, 60)), events=two_pauses, event_codes=("epoc",))

    both = pop_readegi(double, fileloc="")

    assert [(event["type"], event["latency"]) for event in both["event"]] == [("boundary", 10), ("boundary", 30)]
    assert both["data"].shape == (2, 60)
    assert both["trials"] == 1
    assert both["pnts"] == 60


def test_pop_readegi_splits_epoc_and_tim0_when_the_length_divides(tmp_path: Path) -> None:
    signals = np.arange(120, dtype=float).reshape(2, 60)
    events = np.zeros((3, 60))
    events[0, 8] = 1
    events[1, [20, 40]] = 1
    events[2, [5, 25, 45]] = 1
    filename = tmp_path / "epochs.raw"
    _write_egi_raw(filename, 2, signals, events=events, event_codes=("stim", "epoc", "tim0"))

    eeg = pop_readegi(filename, fileloc="")

    assert eeg["data"].shape == (2, 20, 3)
    assert eeg["trials"] == 3
    assert eeg["pnts"] == 20
    np.testing.assert_array_equal(eeg["data"][:, :, 0], signals[:, 0:20])
    np.testing.assert_array_equal(eeg["data"][:, :, 1], signals[:, 20:40])
    np.testing.assert_array_equal(eeg["data"][:, :, 2], signals[:, 40:60])
    assert [(event["type"], event["latency"], event["epoch"]) for event in eeg["event"]] == [
        ("tim0", 5, 1),
        ("stim", 8, 1),
        ("tim0", 25, 2),
        ("tim0", 45, 3),
    ]


def test_pop_readegi_keeps_uneven_epoc_pauses_continuous_when_the_length_divides(tmp_path: Path) -> None:
    signals = np.arange(120, dtype=float).reshape(2, 60)
    events = np.zeros((2, 60))
    events[0, [10, 30]] = 1
    events[1, 5] = 1
    filename = tmp_path / "uneven.raw"
    _write_egi_raw(filename, 2, signals, events=events, event_codes=("epoc", "tim0"))

    eeg = pop_readegi(filename, fileloc="")

    assert eeg["data"].shape == (2, 60)
    assert eeg["trials"] == 1
    assert eeg["pnts"] == 60
    np.testing.assert_array_equal(eeg["data"], signals)
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == [
        ("tim0", 5),
        ("epoc", 10),
        ("epoc", 30),
    ]
    assert all("epoch" not in event for event in eeg["event"])


def test_pop_readegi_keeps_epoc_and_tim0_continuous_when_the_length_does_not_divide(tmp_path: Path) -> None:
    signals = np.arange(122, dtype=float).reshape(2, 61)
    events = np.zeros((2, 61))
    events[0, [20, 40]] = 1
    events[1, [5, 25, 45]] = 1
    filename = tmp_path / "odd.raw"
    _write_egi_raw(filename, 2, signals, events=events, event_codes=("epoc", "tim0"))

    eeg = pop_readegi(filename, fileloc="")

    assert eeg["data"].shape == (2, 61)
    assert eeg["trials"] == 1
    assert eeg["pnts"] == 61
    np.testing.assert_array_equal(eeg["data"], signals)
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == [
        ("tim0", 5),
        ("epoc", 20),
        ("tim0", 25),
        ("epoc", 40),
        ("tim0", 45),
    ]
    assert all("epoch" not in event for event in eeg["event"])


def test_pop_readegi_removes_an_empty_trailing_reference_channel(tmp_path: Path) -> None:
    filename = tmp_path / "reference.raw"
    _write_egi_raw(filename, 2, np.array([[1, 2, 3], [0, 0, 0]], dtype=float))

    eeg = pop_readegi(filename, fileloc="")

    np.testing.assert_array_equal(eeg["data"], [[1, 2, 3]])
    assert eeg["nbchan"] == 1
    assert [location["labels"] for location in eeg["chanlocs"]] == ["E1"]


def test_pop_readegi_keeps_a_trailing_channel_that_becomes_nonzero_late(tmp_path: Path) -> None:
    filename = tmp_path / "late-signal.raw"
    signals = np.vstack((np.arange(12), np.r_[np.zeros(10), 1, 2]))
    _write_egi_raw(filename, 2, signals)

    eeg = pop_readegi(filename, fileloc="")

    np.testing.assert_array_equal(eeg["data"], signals)
    assert eeg["nbchan"] == 2


@pytest.mark.parametrize("channels", [256, 257])
def test_hydrocel_fiducials_are_not_data_channels(channels):
    eeg = readegilocs({"nbchan": channels}, "GSN-HydroCel-257.sfp")
    reloaded = readegilocs({"nbchan": channels}, eeg["chaninfo"]["filename"])
    for current in (eeg, reloaded):
        data = [loc["labels"] for loc in current["chanlocs"]]
        nondata = [loc["labels"] for loc in current["chaninfo"]["nodatchans"]]
        assert data == [f"E{i}" for i in range(1, 257)] + (["Cz"] if channels == 257 else [])
        assert nondata == ["FidNz", "FidT9", "FidT10"] + (["Cz"] if channels == 256 else [])


@pytest.mark.parametrize("version, segments, segsamps", [(2, 0, 0), (3, 3, 4)])
def test_readegihdr_reads_continuous_and_segmented_headers(tmp_path, version, segments, segsamps):
    signals, events = _segmented_values()
    if not segments:
        signals, events = signals[:, :, 0], events[:, :, 0]
    path = tmp_path / "header.raw"
    _write_egi_raw(path, version, signals, events=events, event_codes=("stim",))

    header = readegihdr(path)
    assert header["version"] == version
    assert header["samp_rate"] == 250
    assert header["nchan"] == 2
    assert header["segments"] == segments
    assert header["segsamps"] == segsamps
    assert header["eventcode"] == ["stim"]
    forced = readegihdr(path, forceversion=version + 2)
    assert forced["file_version"] == version
    assert forced["version"] == version + 2
    assert forced["sample_width"] == 4
