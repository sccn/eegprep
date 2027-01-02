from __future__ import annotations

from pathlib import Path

import mne
import numpy as np
import pytest

from eegprep.functions.popfunc.pop_mneio import pop_mneio
from eegprep.functions.popfunc.pop_writeeeg import pop_writeeeg
from eegprep.functions.sigprocfunc.writegdf import writegdf


def _eeg() -> dict:
    samples = 257
    time = np.arange(samples) / 256
    data = np.vstack(
        (
            20 * np.sin(2 * np.pi * 10 * time) + 0.125,
            7 * np.cos(2 * np.pi * 3 * time) - 2.75,
        )
    )
    return {
        "data": data,
        "nbchan": 2,
        "pnts": samples,
        "trials": 1,
        "srate": 256.0,
        "setname": "GDF round trip",
        "subject": "subject-01",
        "chanlocs": [{"labels": "Fz"}, {"labels": "Cz"}],
        "event": [
            {"type": 10, "latency": 1.0, "duration": 4.0},
            {"type": "20", "latency": 64.25, "duration": 2.0, "channel": 2},
        ],
    }


def _write(eeg: dict, output: Path) -> dict[str, int]:
    return writegdf(
        output,
        eeg["data"],
        eeg["srate"],
        labels=[channel["labels"] for channel in eeg["chanlocs"]],
        events=eeg["event"],
        subject=eeg["subject"],
        recording=eeg["setname"],
    )


@pytest.mark.usefixtures("double_precision")
def test_writegdf_roundtrips_samples_rate_labels_and_events_through_mne(tmp_path: Path) -> None:
    eeg = _eeg()
    output = tmp_path / "roundtrip.gdf"

    mapping = _write(eeg, output)
    raw = mne.io.read_raw_gdf(output, preload=True, verbose=False)
    imported = pop_mneio(output)

    assert mapping == {}
    assert output.read_bytes().startswith(b"GDF 1.25")
    assert raw.ch_names == ["Fz", "Cz"]
    assert raw.info["sfreq"] == pytest.approx(eeg["srate"], rel=1e-12)
    np.testing.assert_allclose(raw.get_data(units="uV"), eeg["data"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(imported["data"], eeg["data"], rtol=0, atol=1e-12)
    assert [event["type"] for event in imported["event"]] == ["10", "20"]
    # MNE stores annotation seconds at microsecond resolution, which is below
    # one thousandth of a sample here.
    np.testing.assert_allclose([event["latency"] for event in imported["event"]], [1, 64], rtol=0, atol=1e-3)
    np.testing.assert_allclose([event["duration"] for event in imported["event"]], [4, 2], rtol=0, atol=1e-3)


def test_pop_writeeeg_gdf_history_and_free_text_event_mapping(tmp_path: Path) -> None:
    eeg = _eeg()
    eeg["event"] = [
        {"type": "stimulus", "latency": 20},
        {"type": "stimulus", "latency": 40},
        {"type": "response", "latency": 60},
    ]
    output = tmp_path / "events.gdf"

    with pytest.warns(RuntimeWarning, match="stimulus.*32768.*response.*32769"):
        command = pop_writeeeg(eeg, output, "TYPE", "GDF")
    raw = mne.io.read_raw_gdf(output, preload=False, verbose=False)

    assert list(raw.annotations.description) == ["32768", "32768", "32769"]
    assert list(raw.annotations.onset * eeg["srate"] + 1) == pytest.approx([20, 40, 60], abs=1e-3)
    # MNE reports both stored 0 and stored 1 as one sample. Check the raw durations separately.
    assert list(raw.annotations.duration) == [1 / eeg["srate"]] * 3
    assert command == f"pop_writeeeg(EEG, '{output.as_posix()}', 'TYPE', 'GDF');"


def test_writegdf_preserves_fractional_sampling_rates_without_events(tmp_path: Path) -> None:
    eeg = _eeg()
    eeg["srate"] = 256.0175
    eeg["event"] = []
    output = tmp_path / "fractional-rate.gdf"

    _write(eeg, output)
    raw = mne.io.read_raw_gdf(output, preload=True, verbose=False)

    assert raw.info["sfreq"] == pytest.approx(256.0175, rel=1e-12)
    np.testing.assert_allclose(raw.get_data(units="uV"), eeg["data"], rtol=0, atol=1e-12)


def test_writegdf_supports_sub_hertz_sampling_without_events(tmp_path: Path) -> None:
    eeg = _eeg()
    eeg["srate"] = 0.5
    eeg["event"] = []
    output = tmp_path / "sub-hertz.gdf"

    _write(eeg, output)
    raw = mne.io.read_raw_gdf(output, preload=False, verbose=False)

    assert raw.info["sfreq"] == pytest.approx(0.5, rel=1e-12)


def test_writegdf_avoids_collisions_between_numeric_and_text_event_codes(tmp_path: Path) -> None:
    eeg = _eeg()
    eeg["event"] = [
        {"type": 32768, "latency": 10},
        {"type": "stimulus", "latency": 20},
    ]
    output = tmp_path / "codes.gdf"

    with pytest.warns(RuntimeWarning, match="stimulus.*32769"):
        mapping = _write(eeg, output)
    raw = mne.io.read_raw_gdf(output, preload=False, verbose=False)

    assert mapping == {"stimulus": 32769}
    assert list(raw.annotations.description) == ["32768", "32769"]


def test_writegdf_keeps_integer_endpoints_inside_digital_limits(tmp_path: Path) -> None:
    # BioSig overflow detection turns samples <= DigMin or >= DigMax into NaN.
    data = np.arange(32).reshape(2, 16) - 10
    output = tmp_path / "endpoints.gdf"

    writegdf(output, data, 8, labels=["Fz", "Cz"])
    header = output.read_bytes()[256 : 256 + 2 * 256]
    offset = 2 * (16 + 80 + 8 + 8 + 8)
    digital_min = np.frombuffer(header, "<i8", 2, offset)
    digital_max = np.frombuffer(header, "<i8", 2, offset + 16)

    assert np.all(digital_min < data.min(axis=1))
    assert np.all(digital_max > data.max(axis=1))


@pytest.mark.parametrize(("second", "expected"), [({}, [1, 1]), ({"duration": 0}, [1, 0])])
def test_pop_writeeeg_gdf_defaults_only_missing_durations_to_one_sample(
    tmp_path: Path, second: dict, expected: list[int]
) -> None:
    eeg = _eeg()
    eeg["event"] = [
        {"type": "boundary", "latency": 100.5},
        {"type": "boundary", "latency": 201, **second},
    ]
    output = tmp_path / "missing.gdf"

    pop_writeeeg(eeg, output, "TYPE", "GDF")

    np.testing.assert_array_equal(np.frombuffer(output.read_bytes()[-8:], "<u4"), expected)


def test_pop_writeeeg_gdf_stores_unknown_duration_as_zero(tmp_path: Path) -> None:
    eeg = _eeg()
    eeg["event"] = [
        {"type": "boundary", "latency": 100.5, "duration": np.nan},
        {"type": "boundary", "latency": 201, "duration": 4},
    ]
    output = tmp_path / "boundaries.gdf"

    pop_writeeeg(eeg, output, "TYPE", "GDF")

    np.testing.assert_array_equal(np.frombuffer(output.read_bytes()[-8:], "<u4"), [0, 4])
