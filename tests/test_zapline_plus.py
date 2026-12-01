"""Tests for the Zapline-plus port (line-noise removal by spatial filtering)."""

from __future__ import annotations

import copy

import numpy as np
import pytest
from scipy.signal import welch

from eegprep import (
    clean_data_with_zapline_plus,
    pop_zapline_plus,
    zapline_plus,
    zapline_plus_apply,
)
from tests.fixtures import SAMPLE_DATASET_PATH, create_test_eeg
from eegprep.functions.popfunc.pop_loadset import pop_loadset

SRATE = 250


def _brain_signal(rng: np.random.Generator, n_channels: int, n_samples: int) -> np.ndarray:
    """Return 1/f-like multichannel noise with a 10 Hz rhythm, channel-major."""
    white = rng.standard_normal((n_channels, n_samples))
    spectrum = np.fft.rfft(white, axis=1)
    freqs = np.fft.rfftfreq(n_samples, 1 / SRATE)
    spectrum[:, 1:] /= np.sqrt(freqs[1:])
    spectrum[:, 0] = 0
    brain = np.fft.irfft(spectrum, n=n_samples, axis=1)
    t = np.arange(n_samples) / SRATE
    alpha = np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi, (n_channels, 1)))
    return 5 * brain / brain.std() + 2 * alpha


def _line_noise(rng: np.random.Generator, n_channels: int, n_samples: int, fline: float) -> np.ndarray:
    """Return line noise with one harmonic, a fixed topography and a slow amplitude drift."""
    t = np.arange(n_samples) / SRATE
    envelope = 1 + 0.5 * np.sin(2 * np.pi * t / t[-1])
    source = envelope * (np.sin(2 * np.pi * fline * t) + 0.3 * np.sin(2 * np.pi * 2 * fline * t + 0.4))
    topography = rng.uniform(0.5, 1.5, (n_channels, 1))
    return 20 * topography * source


def _synthetic_eeg(
    fline: float | None = 50.0,
    seconds: int = 120,
    n_channels: int = 16,
    seed: int = 0,
) -> dict:
    rng = np.random.default_rng(seed)
    n_samples = seconds * SRATE
    data = _brain_signal(rng, n_channels, n_samples)
    if fline is not None:
        data = data + _line_noise(rng, n_channels, n_samples, fline)
    eeg = create_test_eeg(n_channels=n_channels, n_samples=n_samples, srate=float(SRATE))
    eeg["data"] = data
    eeg["etc"] = {}
    return eeg


def _band_power(data: np.ndarray, low: float, high: float) -> float:
    freqs, pxx = welch(data, fs=SRATE, nperseg=4 * SRATE, axis=1)
    band = (freqs >= low) & (freqs <= high)
    return float(pxx[:, band].mean())


@pytest.mark.parametrize("fline", [50.0, 60.0])
def test_removes_line_noise_and_harmonic_and_keeps_brain_band(fline):
    eeg = _synthetic_eeg(fline=fline)
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(copy.deepcopy(eeg))

    found = report["config"]["noisefreqs"]
    assert len(found) >= 1
    assert abs(found[0] - fline) < 0.05
    for freq in (fline, 2 * fline):
        before = _band_power(raw, freq - 0.5, freq + 0.5)
        after = _band_power(cleaned["data"], freq - 0.5, freq + 0.5)
        assert 10 * np.log10(before / after) > 20, f"{freq} Hz attenuated by less than 20 dB"
    brain_before = _band_power(raw, 1, 40)
    brain_after = _band_power(cleaned["data"], 1, 40)
    assert abs(brain_after / brain_before - 1) < 0.02
    assert report["analyticsResults"]["NremoveFinal"][0].min() >= 1


def test_line_mode_finds_60_hz():
    eeg = _synthetic_eeg(fline=60.0)

    _, report = zapline_plus(eeg, fline="line")

    assert len(report["config"]["noisefreqs"]) == 1
    assert abs(report["config"]["noisefreqs"][0] - 60) < 0.05


def test_two_runs_are_bitwise_identical():
    eeg = _synthetic_eeg()

    first, first_report = zapline_plus(copy.deepcopy(eeg))
    second, second_report = zapline_plus(copy.deepcopy(eeg))

    np.testing.assert_array_equal(first["data"], second["data"])
    assert first_report["config"]["noisefreqs"] == second_report["config"]["noisefreqs"]
    for a, b in zip(first_report["filters"], second_report["filters"]):
        for chunk_a, chunk_b in zip(a, b):
            np.testing.assert_array_equal(chunk_a["projector"], chunk_b["projector"])


def test_reapplying_report_filters_reproduces_output():
    eeg = _synthetic_eeg(seconds=150)
    rng = np.random.default_rng(3)
    t = np.arange(eeg["pnts"]) / SRATE
    eeg["data"] = eeg["data"] + 8 * rng.uniform(0.5, 1.5, (eeg["nbchan"], 1)) * np.sin(2 * np.pi * 37 * t)
    eeg["data"][3] = 4.0  # a flat channel
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg, fline=[50, 37], chunkLength=40)

    assert len(report["filters"]) == 2
    assert all(len(stage) >= 3 for stage in report["filters"])
    reapplied = zapline_plus_apply(raw, report)
    np.testing.assert_array_equal(reapplied, cleaned["data"])
    np.testing.assert_array_equal(cleaned["data"][3], raw[3])


def test_reapplication_formula_from_report_fields():
    """The documented formula, written out here, reproduces the cleaned data."""
    eeg = _synthetic_eeg(seconds=90)
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg, fline=50)

    data = raw.copy()
    for stage in report["filters"]:
        for chunk in stage:
            if chunk["n_removed"] == 0:
                continue
            x = data[:, chunk["start"] : chunk["stop"]]
            period = chunk["smoothing_period"]
            integer = int(np.floor(period))
            kernel = np.r_[np.ones(integer), period - integer] / period
            offset = x[:, : integer + 1].mean(axis=1, keepdims=True)
            smooth = np.stack([np.convolve(row, kernel)[: x.shape[1]] for row in x - offset]) + offset
            residual = x - smooth
            residual = residual - residual.mean(axis=1, keepdims=True)
            data[:, chunk["start"] : chunk["stop"]] = smooth + residual - chunk["projector"] @ residual
    np.testing.assert_allclose(data, cleaned["data"], rtol=0, atol=1e-9 * np.abs(raw).max())


def test_clean_recording_is_left_unchanged():
    eeg = _synthetic_eeg(fline=None)
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg)

    assert report["config"]["noisefreqs"] == []
    assert report["filters"] == []
    np.testing.assert_array_equal(cleaned["data"], raw)


def test_flat_channel_is_returned_unchanged():
    eeg = _synthetic_eeg()
    eeg["data"][0] = 0.0
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg)

    assert report["flat_channels"] == [0]
    np.testing.assert_array_equal(cleaned["data"][0], raw[0])
    before = _band_power(raw[1:], 49.5, 50.5)
    after = _band_power(cleaned["data"][1:], 49.5, 50.5)
    assert 10 * np.log10(before / after) > 20


def test_short_recording_is_one_chunk():
    eeg = _synthetic_eeg(seconds=20)
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg, fline=50)

    assert report["analyticsResults"]["chunkIndices"][0].tolist() == [0, raw.shape[1]]
    before = _band_power(raw, 49.5, 50.5)
    after = _band_power(cleaned["data"], 49.5, 50.5)
    assert 10 * np.log10(before / after) > 15


def test_recording_shorter_than_eight_seconds_is_rejected():
    eeg = _synthetic_eeg(seconds=6)

    with pytest.raises(ValueError, match="8 s"):
        zapline_plus(eeg, fline=50)


def test_clean_data_entry_point_matches_eeg_wrapper():
    eeg = _synthetic_eeg(seconds=60)

    clean, config, analytics = clean_data_with_zapline_plus(eeg["data"], SRATE, noisefreqs=50)
    cleaned, report = zapline_plus(copy.deepcopy(eeg), fline=50)

    np.testing.assert_array_equal(clean, cleaned["data"])
    assert config["noisefreqs"] == [50.0]
    assert analytics["sigmaFinal"] == report["analyticsResults"]["sigmaFinal"]


def test_sample_data_reapplies_exactly():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    raw = np.asarray(eeg["data"], dtype=np.float64)

    cleaned, report = zapline_plus(eeg, fline=50, chunkLength=60)

    assert cleaned["data"].dtype == np.float64
    assert np.isfinite(cleaned["data"]).all()
    np.testing.assert_array_equal(zapline_plus_apply(raw, report), cleaned["data"])
    assert cleaned["etc"]["zapline"] is report


def test_pop_zapline_plus_history_and_etc():
    eeg = _synthetic_eeg(seconds=60)

    cleaned, com = pop_zapline_plus(eeg, "noisefreqs", "line", "plotResults", 0, return_com=True)

    assert com == "EEG = pop_zapline_plus(EEG, 'noisefreqs', 'line', 'plotResults', 0);"
    assert abs(cleaned["etc"]["zapline"]["config"]["noisefreqs"][0] - 50) < 0.05


def test_epoched_data_is_rejected():
    eeg = create_test_eeg(n_channels=4, n_samples=500, srate=250.0, n_trials=3)

    with pytest.raises(ValueError, match="continuous"):
        zapline_plus(eeg, fline=50)


class _DialogAnswer:
    def __init__(self, values):
        self.values = values

    def run(self, spec, initial_values=None):
        return self.values


def test_pop_zapline_plus_dialog_runs_with_fixed_components():
    eeg = _synthetic_eeg(seconds=60)
    answer = {"freq": "50", "detectorthreshold": "4", "chunks": False, "autodetect": False, "comp": "2", "plot": False}

    cleaned, com = pop_zapline_plus(eeg, gui=True, renderer=_DialogAnswer(answer), return_com=True)

    assert com == (
        "EEG = pop_zapline_plus(EEG, 'noisefreqs', [50], 'coarseFreqDetectPowerDiff', 4, "
        "'chunkLength', 1000000000, 'adaptiveNremove', 0, 'fixedNremove', 2, 'plotResults', 0);"
    )
    analytics = cleaned["etc"]["zapline"]["analyticsResults"]
    assert analytics["chunkIndices"][0].tolist() == [0, eeg["pnts"]]
    assert analytics["NremoveFinal"][0].tolist() == [2]


def test_gui_pop_zapline_plus_dialog_builds(qt_dialogs):
    from eegprep.plugins.zapline_plus.pop_zapline_plus import pop_zapline_plus_dialog_spec

    widgets = qt_dialogs.build(pop_zapline_plus_dialog_spec(), {})

    assert {"freq", "detectorthreshold", "chunks", "autodetect", "comp", "plot"} <= set(widgets)


def test_pop_zapline_plus_rejects_unknown_option():
    eeg = _synthetic_eeg(seconds=30)

    with pytest.raises(ValueError, match="unknown option"):
        pop_zapline_plus(eeg, "noisefreq", 50)
