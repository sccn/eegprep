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
from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import run_zapline_plus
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

    _, report = zapline_plus(eeg, noisefreqs="line")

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

    cleaned, report = zapline_plus(eeg, noisefreqs=[50, 37], chunkLength=40)

    assert len(report["filters"]) == 2
    assert all(len(stage) >= 3 for stage in report["filters"])
    reapplied = zapline_plus_apply(raw, report)
    np.testing.assert_array_equal(reapplied, cleaned["data"])
    np.testing.assert_array_equal(cleaned["data"][3], raw[3])


def test_reapplication_formula_from_report_fields():
    """The documented formula, written out here, reproduces the cleaned data."""
    eeg = _synthetic_eeg(seconds=90)
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg, noisefreqs=50)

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

    cleaned, report = zapline_plus(eeg, noisefreqs=50)

    assert report["analyticsResults"]["chunkIndices"][0].tolist() == [0, raw.shape[1]]
    before = _band_power(raw, 49.5, 50.5)
    after = _band_power(cleaned["data"], 49.5, 50.5)
    assert 10 * np.log10(before / after) > 15


def test_recording_shorter_than_eight_seconds_is_rejected():
    eeg = _synthetic_eeg(seconds=6)

    with pytest.raises(ValueError, match="8 s"):
        zapline_plus(eeg, noisefreqs=50)


def test_clean_data_entry_point_matches_eeg_wrapper():
    eeg = _synthetic_eeg(seconds=60)

    clean, config, analytics = clean_data_with_zapline_plus(eeg["data"], SRATE, noisefreqs=50)
    cleaned, report = zapline_plus(copy.deepcopy(eeg), noisefreqs=50)

    np.testing.assert_array_equal(clean, cleaned["data"])
    assert config["noisefreqs"] == [50.0]
    assert analytics["sigmaFinal"] == report["analyticsResults"]["sigmaFinal"]


def test_report_config_repeats_the_run():
    eeg = _synthetic_eeg(seconds=60)

    first, report = zapline_plus(copy.deepcopy(eeg))
    second, _ = zapline_plus(copy.deepcopy(eeg), **report["config"])

    np.testing.assert_array_equal(second["data"], first["data"])


def test_sample_data_reapplies_exactly():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    raw = np.asarray(eeg["data"], dtype=np.float64)

    cleaned, report = zapline_plus(eeg, noisefreqs=50, chunkLength=60)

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
        zapline_plus(eeg, noisefreqs=50)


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
    # MATLAB cb_auto: the component count is disabled while automatic detection is checked,
    # becomes '3' and editable when unchecked, and empties again when rechecked.
    assert widgets["autodetect"].isChecked()
    assert not widgets["comp"].isEnabled() and not widgets["comptext"].isEnabled()
    widgets["autodetect"].setChecked(False)
    assert widgets["comp"].isEnabled() and widgets["comptext"].isEnabled()
    assert widgets["comp"].text() == "3"
    widgets["autodetect"].setChecked(True)
    assert not widgets["comp"].isEnabled()
    assert widgets["comp"].text() == ""


def test_pop_zapline_plus_rejects_unknown_option():
    eeg = _synthetic_eeg(seconds=30)

    with pytest.raises(ValueError, match="unknown option"):
        pop_zapline_plus(eeg, "noisefreq", 50)


# --- Input validation -------------------------------------------------------


def test_non_finite_data_is_rejected():
    eeg = _synthetic_eeg(seconds=30)
    eeg["data"][2, 100] = np.nan

    with pytest.raises(ValueError, match="finite"):
        zapline_plus(eeg, noisefreqs=50)


@pytest.mark.parametrize("empty", [[], (), np.array([]), ""])
def test_empty_noisefreqs_means_automatic_detection(empty):
    eeg = _synthetic_eeg(seconds=60)

    _, report = zapline_plus(eeg, noisefreqs=empty)

    assert len(report["config"]["noisefreqs"]) == 1
    assert abs(report["config"]["noisefreqs"][0] - 50) < 0.1


@pytest.mark.parametrize(
    "options",
    [
        {"chunkLength": -10},
        {"chunkLength": 2.5},
        {"fixedNremove": 1.5},
        {"fixedNremove": -1},
        {"nkeep": -2},
        {"minfreq": 0},
        {"noiseCompDetectSigma": -3},
        {"adaptiveNremove": 2},
        {"detailedFreqBoundsUpper": [0.1]},
        {"prominenceQuantile": 1.5},
        {"winSizeCompleteSpectrum": 0},
    ],
)
def test_invalid_options_are_rejected(options):
    eeg = _synthetic_eeg(seconds=30)

    with pytest.raises(ValueError):
        zapline_plus(eeg, noisefreqs=50, **options)


def test_given_frequency_above_nyquist_is_rejected():
    with pytest.raises(ValueError, match="Nyquist"):
        zapline_plus(_synthetic_eeg(seconds=30), noisefreqs=130)


def test_search_range_above_nyquist_finds_nothing():
    eeg = _synthetic_eeg(seconds=30)
    raw = eeg["data"].copy()

    cleaned, report = zapline_plus(eeg, minfreq=200, maxfreq=300)

    assert report["config"]["noisefreqs"] == []
    np.testing.assert_array_equal(cleaned["data"], raw)


# --- Re-application from a saved dataset -------------------------------------


@pytest.mark.parametrize(
    "options",
    [
        {"noisefreqs": 50},  # one stage, one chunk
        {"noisefreqs": 50, "chunkLength": 20},  # one stage, several chunks
        {"noisefreqs": [50, 37], "chunkLength": 20},  # two stages
    ],
)
def test_reapply_after_saveset_loadset(tmp_path, options):
    from eegprep import pop_saveset

    eeg = _synthetic_eeg(seconds=60)
    t = np.arange(eeg["pnts"]) / SRATE
    eeg["data"] = eeg["data"] + 8 * np.sin(2 * np.pi * 37 * t)
    raw = eeg["data"].copy()
    cleaned, _ = zapline_plus(eeg, **options)
    path = tmp_path / "zapline.set"

    pop_saveset(cleaned, str(path))
    loaded = pop_loadset(str(path))

    np.testing.assert_array_equal(zapline_plus_apply(raw, loaded["etc"]["zapline"]), cleaned["data"])


def test_apply_rejects_mismatched_data():
    eeg = _synthetic_eeg(seconds=40)
    raw = eeg["data"].copy()
    _, report = zapline_plus(eeg, noisefreqs=50)

    with pytest.raises(ValueError, match="samples"):
        zapline_plus_apply(raw[:, :-10], report)
    with pytest.raises(ValueError, match="channels"):
        zapline_plus_apply(raw[:-1], report)


# --- Hand-derived checks against the MATLAB sources -----------------------------


def test_outlier_count_follows_iterative_outlier_removal():
    from eegprep.plugins.zapline_plus._zapline import outlier_count

    scores = np.array([10.0, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    # mean 1.9, std (N-1) sqrt(72.9 / 9) = 2.846
    # sigma 3: threshold 10.44 is not below max(scores) = 10, so the loop never runs.
    assert outlier_count(scores, 3) == 0
    # sigma 2: threshold 7.59 < 10 flags 10; the rest are all 1, threshold 1 flags none and stops.
    assert outlier_count(scores, 2) == 1
    # Two rounds: 100 is flagged first (threshold 68.0), then 20 (threshold 14.2), then none (threshold 1).
    scores = np.array([100.0, 20, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1])
    assert outlier_count(scores, 2) == 2


def test_find_next_noisefreq_follows_matlab_indexing():
    from eegprep.plugins.zapline_plus.find_next_noisefreq import find_next_noisefreq

    f = np.arange(101.0)
    pxx = np.zeros((101, 1))
    pxx[50] = 10.0
    # winsize = round(101 / 100 * 3) = 3; the outer thirds of a 3-bin window are
    # bins [1] and [2:3], so the center includes the middle bin: 10 / 3. The run
    # starts at the 50 Hz window (10 > 10 / 3 + 4) and ends one window later.
    freq, threshold = find_next_noisefreq(pxx, f, 17, 4, 3, 85, 1.76091259055681)

    assert freq == 50.0
    assert threshold == pytest.approx(10 / 3 + 4)
    assert find_next_noisefreq(pxx, f, 60, 4, 3, 85) == (None, None)
    assert find_next_noisefreq(pxx, f, 200, 4, 3, 300) == (None, None)


def test_findpeaks_applies_prominence_before_distance():
    from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import _matlab_findpeaks

    # Peaks at 1 (10, prominence 10), 4 (9.5, prominence 0.5) and 6 (4, prominence 4).
    # Distance first would let peak 4 remove peak 6 and then drop peak 4 for its prominence.
    x = np.array([0, 10, 9, 9, 9.5, 0, 4, 0], dtype=float)
    assert _matlab_findpeaks(x, 1, 2).tolist() == [1, 6]
    # Taller peaks claim first, and MATLAB's distance test is inclusive: 5 at 1 removes 3 at 3.
    x = np.array([0, 5, 0, 3, 0, 4, 0, 1, 0], dtype=float)
    assert _matlab_findpeaks(x, 2, 2).tolist() == [1, 5]


def test_fixed_chunk_boundaries():
    from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import _chunk_starts_fixed

    # MATLAB, 1-based: 1, 2001, 4001, 6001 (6001 is not < 10000 - 2*20*100), then 10001.
    assert _chunk_starts_fixed(10000, 100, 20) == [0, 2000, 4000, 6000, 10000]


def test_adaptive_chunk_boundaries_from_peaks():
    from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import _chunk_bounds_from_peaks

    # 1-based locs 10, 50, 96 at 100 samples per segment: chunkIndices [1 1000 5000 9600 10001];
    # the first chunk (999 samples) and the last (401) are shorter than 3000 and are merged.
    assert _chunk_bounds_from_peaks(np.array([9, 49, 95]), 100, 10000, 3000) == [0, 4999, 10000]
    assert _chunk_bounds_from_peaks(np.array([39]), 100, 10000, 3000) == [0, 3999, 10000]
    assert _chunk_bounds_from_peaks(np.array([], dtype=int), 100, 2000, 3000) == [0, 2000]


def test_sigma_loop_steps():
    from eegprep.plugins.zapline_plus.clean_data_with_zapline_plus import _next_sigma

    opts = {"minsigma": 2.5, "maxsigma": 5.0, "fixedNremove": 1}
    # Too strong: sigma up by 0.25, minimum count down by one but not below fixedNremove.
    assert _next_sigma(True, False, 3.0, 3, False, opts) == (False, 3.25, 2, True)
    assert _next_sigma(True, True, 3.0, 1, False, opts) == (False, 3.25, 1, True)
    # Too strong at maxsigma falls through to the too-weak test.
    assert _next_sigma(True, False, 5.0, 2, True, opts) == (True, 5.0, 2, True)
    # Too weak: sigma down, minimum count up, unless cleaning was once too strong.
    assert _next_sigma(False, True, 3.0, 1, False, opts) == (False, 2.75, 2, False)
    assert _next_sigma(False, True, 3.0, 1, True, opts) == (True, 3.0, 1, True)
    assert _next_sigma(False, True, 2.5, 3, False, opts) == (True, 2.5, 3, False)


def test_60_hz_fixture_loop_path(caplog):
    eeg = _synthetic_eeg(fline=60.0)

    with caplog.at_level("INFO", logger="eegprep.plugins.zapline_plus.clean_data_with_zapline_plus"):
        _, report = zapline_plus(eeg)

    analytics = report["analyticsResults"]
    assert [m for m in caplog.messages if m.startswith("Cleaning too")] == [
        "Cleaning too weak! Sigma 2.75, minimum removed components 2.",
        "Cleaning too weak! Sigma 2.5, minimum removed components 3.",
    ]
    assert analytics["sigmaFinal"] == [2.5]
    assert len(analytics["chunkIndices"][0]) - 1 == 2
    assert analytics["NremoveFinal"][0].tolist() == [3, 3]
    assert analytics["foundNoise"][0].tolist() == [True, True]


def _bias_covariance_batched(z, fline, nfft):
    """The first implementation: all frames at once (about 12 times the chunk in memory)."""
    from eegprep.plugins.zapline_plus._zapline import matlab_hanning, matlab_round

    half = np.zeros(nfft // 2 + 1)
    for harmonic in range(1, int(np.floor(0.5 / fline)) + 1):
        half[matlab_round(fline * harmonic * nfft + 0.5) - 1] = 1
    mask = np.r_[half, half[1:-1][::-1]]
    hop = nfft // 2
    n_frames = int(np.ceil((z.shape[0] - hop) / hop))
    frames = np.stack([z[min(k * hop, z.shape[0] - nfft) :][:nfft] for k in range(n_frames)])
    spectra = np.fft.fft(frames * matlab_hanning(nfft)[None, :, None], axis=1) * mask[None, :, None]
    biased = np.zeros((z.shape[1], z.shape[1]))
    for spectrum in spectra:
        biased += np.real(spectrum.conj().T @ spectrum)
    return biased


def test_bias_covariance_is_exact_and_bounded_in_memory():
    import tracemalloc

    from eegprep.plugins.zapline_plus._zapline import _bias_covariance

    rng = np.random.default_rng(5)
    peaks = []
    for seconds in (60, 600):
        z = rng.standard_normal((seconds * SRATE, 16))
        tracemalloc.start()
        result = _bias_covariance(z, 50 / SRATE, 1024)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        np.testing.assert_array_equal(result, _bias_covariance_batched(z, 50 / SRATE, 1024))

    # Peak memory is a few frames' spectra, not a multiple of the chunk (12x before).
    assert peaks[1] < 1.2 * peaks[0]
    assert peaks[1] < z.nbytes / 10


def test_apply_rejects_report_with_missing_chunk():
    eeg = _synthetic_eeg(seconds=90)
    raw = eeg["data"].copy()
    _, report = zapline_plus(eeg, noisefreqs=50, chunkLength=20)
    stage = report["filters"][0]
    assert len(stage) >= 3

    gapped = {"filters": [[stage[0], *stage[2:]]]}
    with pytest.raises(ValueError, match="not contiguous"):
        zapline_plus_apply(raw, gapped)
    with pytest.raises(ValueError, match="start at sample 0"):
        zapline_plus_apply(raw, {"filters": [stage[1:]]})


def test_rank2_parity_case_exercises_adaptive_paths(caplog):
    """The strict rank-2 parity case must keep covering several components and both sigma branches."""
    from tools.zapline_plus.parity_cases import case_input

    raw, srate, options = case_input("synthetic_rank2_50_37")
    noisefreqs = options.pop("noisefreqs")

    with caplog.at_level("INFO", logger="eegprep.plugins.zapline_plus.clean_data_with_zapline_plus"):
        _, config, analytics = clean_data_with_zapline_plus(raw, srate, noisefreqs, **options)

    steps = [m for m in caplog.messages if m.startswith("Cleaning too")]
    assert config["noisefreqs"] == [50.0, 37.0]
    assert [stage.tolist() for stage in analytics["NremoveFinal"]] == [[3] * 5, [2] * 5]
    assert any(m.startswith("Cleaning too weak") for m in steps)
    assert any(m.startswith("Cleaning too strong") for m in steps)


# --- Low-rank filter factors -------------------------------------------------------


def _strip(report, keep):
    """A copy of the report whose chunks keep only the named filter fields."""
    dropped = {"unmixing", "mixing", "projector"} - set(keep)
    return {
        "filters": [
            [{k: v for k, v in chunk.items() if k not in dropped} for chunk in stage] for stage in report["filters"]
        ]
    }


def test_factors_replay_bit_identical_and_projector_agrees():
    eeg = _synthetic_eeg(seconds=150)
    t = np.arange(eeg["pnts"]) / SRATE
    eeg["data"] = eeg["data"] + 8 * np.random.default_rng(3).uniform(0.5, 1.5, (eeg["nbchan"], 1)) * np.sin(
        2 * np.pi * 37 * t
    )
    eeg["data"][3] = 4.0
    raw = eeg["data"].copy()
    cleaned, report = zapline_plus(eeg, noisefreqs=[50, 37], chunkLength=40)

    for stage in report["filters"]:
        for chunk in stage:
            k = chunk["unmixing"].shape[0]
            assert chunk["unmixing"].shape == (k, raw.shape[0])
            assert chunk["mixing"].shape == (raw.shape[0], k)
            assert 1 <= k <= chunk["n_removed"]
            np.testing.assert_array_equal(chunk["unmixing"][:, 3], 0)
            np.testing.assert_array_equal(chunk["mixing"][3], 0)
            np.testing.assert_allclose(chunk["mixing"] @ chunk["unmixing"], chunk["projector"], rtol=0, atol=1e-15)

    factors_only = zapline_plus_apply(raw, _strip(report, {"unmixing", "mixing"}))
    projector_only = zapline_plus_apply(raw, _strip(report, {"projector"}))

    np.testing.assert_array_equal(factors_only, cleaned["data"])
    np.testing.assert_allclose(projector_only, cleaned["data"], rtol=0, atol=1e-12 * np.abs(raw).max())


def test_factor_storage_is_small_at_many_channels():
    rng = np.random.default_rng(7)
    n_channels = 128
    eeg = _synthetic_eeg(seconds=60, n_channels=n_channels)
    t = np.arange(eeg["pnts"]) / SRATE
    eeg["data"] = eeg["data"] + 10 * rng.uniform(0.5, 1.5, (n_channels, 1)) * np.sin(
        2 * np.pi * 50 * t + rng.uniform(0, 2 * np.pi, (n_channels, 1))
    )

    _, report = zapline_plus(eeg, noisefreqs=50, chunkLength=30)

    for chunk in report["filters"][0]:
        k = chunk["unmixing"].shape[0]
        factor_bytes = chunk["unmixing"].nbytes + chunk["mixing"].nbytes
        assert factor_bytes == 2 * n_channels * k * 8
        # The adaptive count is capped at 1/5 of the components, so the factors stay
        # below 2/5 of the full nbchan x nbchan matrix and far below it for line noise.
        assert k <= round(n_channels / 5)
        assert factor_bytes <= chunk["projector"].nbytes / 8


def test_apply_rejects_mismatched_factors():
    eeg = _synthetic_eeg(seconds=40)
    raw = eeg["data"].copy()
    _, report = zapline_plus(eeg, noisefreqs=50)
    chunk = report["filters"][0][0]
    broken = _strip(report, {"unmixing", "mixing"})
    broken["filters"][0][0]["mixing"] = np.zeros((raw.shape[0], chunk["unmixing"].shape[0] + 1))

    with pytest.raises(ValueError, match="different numbers of components"):
        zapline_plus_apply(raw, broken)


# --- Extra pass (EEGPrep extension) ------------------------------------------------


def _equal_gain_line(srate: int, seconds: int = 120, n_channels: int = 16) -> np.ndarray:
    """1/f noise plus 60 Hz of equal amplitude on every channel."""
    rng = np.random.default_rng(0)
    n_samples = seconds * srate
    spectrum = np.fft.rfft(rng.standard_normal((n_channels, n_samples)), axis=1)
    freqs = np.fft.rfftfreq(n_samples, 1 / srate)
    spectrum[:, 1:] /= np.sqrt(freqs[1:])
    spectrum[:, 0] = 0
    brain = np.fft.irfft(spectrum, n=n_samples, axis=1)
    t = np.arange(n_samples) / srate
    return 5 * brain / brain.std() + 20 * np.sin(2 * np.pi * 60 * t)[None, :] * np.ones((n_channels, 1))


def test_extra_pass_removes_residual_line_at_fractional_period():
    # 60 Hz at 200 Hz: a period of 3.33 samples, which the boxcar does not cancel exactly.
    raw = _equal_gain_line(200)
    default, _, _ = clean_data_with_zapline_plus(raw, 200, 60)

    clean, config, analytics = clean_data_with_zapline_plus(raw, 200, 60, extra_pass_db=3.0)
    report = {"filters": run_zapline_plus(raw, 200, 60, extra_pass_db=3.0).filters}

    assert config["extra_pass_db"] == 3.0
    assert analytics["stageFrequencies"] == [60.0, 60.0]
    assert analytics["stagePasses"] == [1, 2]
    assert analytics["excessDbBeforeExtraPass"][0] > 3.0
    assert analytics["excessDbFinal"][0] < 3.0
    assert len(analytics["NremoveFinal"]) == 2
    np.testing.assert_array_equal(zapline_plus_apply(raw, report), clean)
    # The first pass is the default (MATLAB) cleaning.
    np.testing.assert_array_equal(zapline_plus_apply(raw, {"filters": report["filters"][:1]}), default)


def test_extra_pass_is_skipped_when_first_pass_suffices():
    eeg = _synthetic_eeg(seconds=90)
    raw = eeg["data"].copy()
    default, _, _ = clean_data_with_zapline_plus(raw, SRATE, 50)

    clean, _, analytics = clean_data_with_zapline_plus(raw, SRATE, 50, extra_pass_db=3.0)

    assert analytics["stagePasses"] == [1]
    assert analytics["excessDbBeforeExtraPass"][0] <= 3.0
    np.testing.assert_array_equal(clean, default)


def test_extra_pass_threshold_must_be_positive():
    with pytest.raises(ValueError, match="extra_pass_db"):
        zapline_plus(_synthetic_eeg(seconds=30), noisefreqs=50, extra_pass_db=-1)


def test_fortran_ordered_filters_replay_bit_identical():
    """loadmat returns Fortran-ordered arrays; replay must still match the fit exactly.

    The layout check fails on every platform if normalization stops converting to C
    order; the bit-identity check alone fails only where BLAS picks a layout-dependent path.
    """
    from eegprep.plugins.zapline_plus.zapline_plus import normalize_filters
    from tools.zapline_plus.parity_cases import case_input

    raw, srate, options = case_input("synthetic_rank2_50_37")  # 3 and 2 components per chunk
    noisefreqs = options.pop("noisefreqs")
    result = run_zapline_plus(raw, srate, noisefreqs, **options)
    fortran = {
        "filters": [
            [
                {
                    key: np.asfortranarray(value) if isinstance(value, np.ndarray) else value
                    for key, value in chunk.items()
                }
                for chunk in stage
            ]
            for stage in result.filters
        ]
    }

    normalized = [chunk for stage in normalize_filters(fortran["filters"]) for chunk in stage]
    assert any(min(chunk["unmixing"].shape) > 1 for chunk in normalized)
    for chunk in normalized:
        assert chunk["unmixing"].flags.c_contiguous and chunk["mixing"].flags.c_contiguous
    np.testing.assert_array_equal(zapline_plus_apply(raw, fortran), result.data)
