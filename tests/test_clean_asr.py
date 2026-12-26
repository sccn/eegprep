"""Tests for clean_asr module.

This module tests the Artifact Subspace Reconstruction (ASR) functionality
including parameter validation, calibration data selection, and various
processing switches.
"""

import hashlib
import math
import unittest
from pathlib import Path

import numpy as np
import pytest

from eegprep.functions.miscfunc.matlab_colon import matlab_colon
from eegprep.functions.miscfunc.misc import round_mat
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.plugins.clean_rawdata.asr_calibrate import ASRCalibrationError, asr_calibrate
from eegprep.plugins.clean_rawdata.private.windows import matlab_window_offsets
from eegprep.plugins.clean_rawdata.asr_process import asr_process
from eegprep.plugins.clean_rawdata.clean_asr import clean_asr
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import pop_clean_rawdata
from tests.fuzz.catalog import freeze_params
from tests.fuzz.harness import EEGSpec, FuzzCase, load_tolerances, materialize_eeg

# Nightly fuzz crop clean_asr|numeric|1e1, seed 20261031.
_NAN_TAIL_SHA256 = "f98111327da99e56c5c9bf58d5ca02364023868af91ce44d4354caa79065e4d6"


class TestCleanASRParameters(unittest.TestCase):
    """Test clean_asr parameter handling and validation."""

    def setUp(self):
        """Set up test fixtures."""
        np.random.seed(42)
        self.n_channels = 4  # Smaller for faster testing
        self.n_samples = 500  # Shorter for faster testing
        self.srate = 250.0

        self.test_eeg = {
            'data': np.random.randn(self.n_channels, self.n_samples) * 0.5,
            'srate': self.srate,
            'nbchan': self.n_channels,
            'pnts': self.n_samples,
            'trials': 1,
            'xmin': 0.0,
            'xmax': (self.n_samples - 1) / self.srate,
            'times': np.arange(self.n_samples) / self.srate,
            'event': [],
        }

    def test_clean_asr_full_riemannian_keeps_shape_and_input(self):
        """useriemannian=True runs Riemannian ASR instead of refusing."""
        original = self.test_eeg['data'].copy()
        cleaned = clean_asr(self.test_eeg, ref_maxbadchannels='off', useriemannian=True)
        np.testing.assert_array_equal(self.test_eeg['data'], original)
        self.assertEqual(cleaned['data'].shape, original.shape)
        self.assertTrue(np.isfinite(cleaned['data']).all())


def test_short_recording_calibration_falls_back_to_the_whole_recording():
    """Three windows cannot be indexed, so ASR calibrates on the whole recording."""
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    data = np.asarray(source["data"][:11, 8:264], dtype=np.float64)
    pnts = int(data.shape[1])
    eeg = {
        "data": data,
        "srate": float(source["srate"]),
        "nbchan": int(data.shape[0]),
        "pnts": pnts,
        "trials": 1,
        "xmin": 0.0,
        "xmax": (pnts - 1) / float(source["srate"]),
        "event": [],
    }
    windowed = clean_asr(eeg, cutoff=5.0, ref_maxbadchannels=0.075, ref_tolerances=(-3.5, 5.5), ref_wndlen=1.0)
    whole = clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off")
    assert windowed["data"].shape == data.shape
    np.testing.assert_allclose(windowed["data"], whole["data"])


def _reference_shorter_than_one_rms_window():
    """Three isolated clean windows. Their surviving samples are under 0.5 s."""
    srate = 128.0
    samples = 1024
    window = int(srate)
    offsets = matlab_window_offsets(samples, float(window), window * 0.34).astype(int)
    quiet = np.zeros(samples, dtype=bool)
    for index in (0, 7, 14):
        quiet[int(offsets[index]) : int(offsets[index]) + window] = True
    rng = np.random.default_rng(0)
    data = rng.standard_normal((4, samples)) * 5.0
    data[:, quiet] = rng.standard_normal((4, int(np.count_nonzero(quiet)))) * 0.5
    return {
        "data": data,
        "srate": srate,
        "nbchan": 4,
        "pnts": samples,
        "trials": 1,
        "xmin": 0.0,
        "xmax": (samples - 1) / srate,
        "event": [],
    }


def test_short_selected_reference_is_not_replaced_by_the_recording():
    """asr_calibrate.m:191 errors when the reference has fewer samples than one 0.5 s window."""
    eeg = _reference_shorter_than_one_rms_window()
    cleaned, _mask = clean_windows(eeg, 0.075, (-3.5, 5.5), 1.0)
    kept = int(cleaned["pnts"])
    needed = int(round_mat(0.5 * float(eeg["srate"])))
    assert 0 < kept < needed
    assert int(eeg["pnts"]) > needed
    with pytest.raises(ASRCalibrationError, match=rf"has {kept} samples.*needs {needed}") as raised:
        clean_asr(eeg, cutoff=5.0, ref_maxbadchannels=0.075, ref_tolerances=(-3.5, 5.5), ref_wndlen=1.0)
    assert "Not enough calibration data" in str(raised.value)
    whole = clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off")
    assert whole["data"].shape == eeg["data"].shape


def test_empty_calibration_names_the_missing_window():
    with pytest.raises(ASRCalibrationError, match=r"has 0 samples.*needs 64"):
        asr_calibrate(np.ones((2, 0)), 128.0)


def test_sixty_four_samples_have_no_calibration_window():
    """S == N yields an empty RMS colon. asr_calibrate.m only guards length 1."""
    eeg = {
        "data": np.ones((4, 64)),
        "srate": 128.0,
        "nbchan": 4,
        "pnts": 64,
        "trials": 1,
        "xmin": 0.0,
        "xmax": 63 / 128,
        "event": [],
    }
    with pytest.raises(ASRCalibrationError, match=r"got 0 from 64 samples with window length 64") as raised:
        clean_asr(eeg, cutoff=10.0, ref_maxbadchannels=0.075, ref_tolerances=(-3.5, 5.5), ref_wndlen=1.0)
    assert "need at least 87 samples" in str(raised.value)


def test_very_short_recording_with_reference_off_raises():
    """24 channels, 62 samples at 64 Hz are three RMS windows and a zero fit width."""
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    sample_index = np.arange(90, 90 + 62 * 2, 2)
    data = np.array(np.asarray(source["data"])[np.ix_(range(24), sample_index)], dtype=np.float64)
    srate = float(source["srate"]) / 2.0
    eeg = {
        "data": data,
        "srate": srate,
        "nbchan": int(data.shape[0]),
        "pnts": int(data.shape[1]),
        "trials": 1,
        "xmin": 0.0,
        "xmax": (data.shape[1] - 1) / srate,
        "event": [],
    }
    with pytest.raises(ASRCalibrationError, match=r"3 RMS windows are too few for the fit width grid"):
        clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off")


_ISSUE_526_SHA256 = "5f90669b03649cfc1fbd82a6cdabd4cda1b3dc43d7adb22db5bbaba07fd19569"


def test_issue_526_two_rms_windows_raise_and_pop_keeps_the_samples():
    """21 channels, 89 samples at 128 Hz are two RMS windows and a zero fit width."""
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    data = np.array(np.asarray(source["data"])[np.ix_(range(10, 31), np.arange(49, 49 + 89))], dtype=np.float64)
    digest = hashlib.sha256(np.ascontiguousarray(data, dtype=np.float64).tobytes()).hexdigest()
    assert digest == _ISSUE_526_SHA256
    srate = float(source["srate"])
    eeg = {
        "data": data,
        "srate": srate,
        "nbchan": int(data.shape[0]),
        "pnts": int(data.shape[1]),
        "trials": 1,
        "xmin": 0.0,
        "xmax": (data.shape[1] - 1) / srate,
        "event": [],
    }
    with pytest.raises(ASRCalibrationError, match=r"2 RMS windows are too few for the fit width grid"):
        clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off")
    popped = pop_clean_rawdata(
        eeg,
        gui=False,
        FlatlineCriterion="off",
        Highpass="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        WindowCriterion="off",
        BurstCriterion=5.0,
        BurstCriterionRefMaxBadChns="off",
        BurstRejection="off",
    )
    np.testing.assert_array_equal(popped["data"], data)
    assert popped["srate"] == srate
    assert popped["data"].shape == (21, 89)


def test_low_sampling_rate_calibration_names_the_spectral_filter():
    eeg = {
        "data": np.ones((1, 256), dtype=np.float64),
        "srate": 32.0,
        "nbchan": 1,
        "pnts": 256,
        "trials": 1,
        "xmin": 0.0,
        "event": [],
    }
    with pytest.raises(ASRCalibrationError, match="32 Hz") as raised:
        clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off")
    message = str(raised.value)
    assert "spectral" in message.lower()
    assert "ff must be non-decreasing" not in message


def _nan_tail_recording():
    """Channels 24-30, samples 158:414, with channel index 1 samples 245-246 set to NaN."""
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    sample_index = np.arange(158, 158 + 256)
    data = np.array(np.asarray(source["data"])[np.ix_(range(24, 31), sample_index)], dtype=np.float64)
    data[1, 245:247] = np.nan
    digest = hashlib.sha256(np.ascontiguousarray(data, dtype=np.float64).tobytes()).hexdigest()
    assert digest == _NAN_TAIL_SHA256
    srate = float(source["srate"])
    return {
        "data": data,
        "srate": srate,
        "nbchan": int(data.shape[0]),
        "pnts": int(data.shape[1]),
        "trials": 1,
        "xmin": 0.0,
        "xmax": (data.shape[1] - 1) / srate,
        "event": [],
    }


def _burst_recording():
    spec = EEGSpec(tuple(range(4)), 0, 3000, 1, -1, 0, 0)
    eeg = materialize_eeg(FuzzCase("clean_asr", spec, ()))
    eeg["data"][:, 1000:1100] *= 40
    return eeg


@pytest.mark.parametrize("mode", [None, "calib", True])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_clean_asr_return_mask_combinations_and_dtypes(mode, dtype):
    eeg = _burst_recording()
    eeg["data"] = eeg["data"].astype(dtype)
    # Multiple chunks let full Riemannian ASR leave part of the recording untouched.
    options = dict(useriemannian=mode, maxmem=1)
    plain = clean_asr(eeg, **options)
    cleaned, state = clean_asr(eeg, return_state=True, **options)
    masked, mask = clean_asr(eeg, return_mask=True, **options)
    both, saved, both_mask = clean_asr(eeg, return_state=True, return_mask=True, **options)

    assert mask.dtype == np.dtype(bool)
    assert mask.shape == (eeg["pnts"],)
    assert 0 < mask.sum() < eeg["pnts"]
    assert "return_mask" not in saved
    assert masked["etc"].keys() == plain["etc"].keys()
    raw = eeg["data"].astype(np.float64)
    reconstructed = clean_asr(dict(eeg, data=raw), state=state)["data"]
    np.testing.assert_array_equal(mask, ~(np.sum(np.abs(raw - reconstructed), axis=0) < 1e-8))

    again, repeated = clean_asr(eeg, state=state, return_mask=True)
    replay, _, replay_mask = clean_asr(eeg, state=saved, return_state=True, return_mask=True)
    for result in (cleaned, masked, both, again, replay):
        np.testing.assert_array_equal(result["data"], plain["data"], strict=True)
    for other in (both_mask, repeated, replay_mask):
        np.testing.assert_array_equal(other, mask)


def test_clean_asr_return_mask_before_float32_rounding():
    eeg = _burst_recording()
    eeg["data"] = (100.0 + eeg["data"] * 1e-6).astype(np.float32)
    cleaned, mask = clean_asr(eeg, return_mask=True)
    raw = eeg["data"].astype(np.float64)
    change = np.sum(np.abs(raw - clean_asr(dict(eeg, data=raw))["data"]), axis=0)
    rounded_away = np.all(cleaned["data"] == eeg["data"], axis=0)
    assert np.any(rounded_away & (change > 1e-8) & (change < 1e-6))
    np.testing.assert_array_equal(mask, change >= 1e-8)


def test_clean_asr_return_mask_threshold_and_nans():
    eeg = _burst_recording()
    eeg["data"] *= 1e-11 / eeg["data"][:, :1000].std()
    cleaned, mask = clean_asr(eeg, return_mask=True)
    change = np.sum(np.abs(eeg["data"] - cleaned["data"]), axis=0)
    assert 0 < change.max() < 1e-8
    assert not mask.any()

    cleaned, mask = clean_asr(_nan_tail_recording(), ref_maxbadchannels="off", return_mask=True)
    assert np.isfinite(cleaned["data"][:, 245:247]).all()
    assert mask[245:247].all()


@pytest.mark.parametrize("as_list", [False, True], ids=["one_dataset", "dataset_list"])
@pytest.mark.parametrize("spelling", ["Euclidean", " euclidean "])
def test_pop_clean_rawdata_history_names_euclidean_as_eeglab_reads_it(spelling, as_list):
    def run(distance):
        eeg = [_burst_recording()] if as_list else _burst_recording()
        output, command = pop_clean_rawdata(eeg, Distance=distance, BurstCriterion=5, return_com=True)
        return (output[0] if as_list else output), command

    expected, expected_command = run("Euclidian")
    cleaned, command = run(spelling)
    assert "'Distance', 'Euclidian'" in command
    assert command == expected_command
    np.testing.assert_array_equal(cleaned["data"], expected["data"], strict=True)


def _reflect_tail(data, srate):
    """clean_asr.m:189 reflection of the original samples, NaNs included."""
    window_len = max(0.5, 1.5 * data.shape[0] / srate)
    n_extrap = int(round_mat(window_len / 2 * srate))
    extrap_indices = np.arange(data.shape[1] - 2, data.shape[1] - n_extrap - 2, -1)
    reflected = 2 * data[:, [-1]] - data[:, extrap_indices]
    return window_len, n_extrap, extrap_indices, reflected


def test_trailing_nans_are_reflected_before_processing_zeros_them():
    """A NaN in the last half-window is reflected as NaN, then processed as 0.

    Calibration must not zero the shared array first. That turned samples
    245-246 into 0 and the lookahead into twice the final sample (133.655).
    """
    eeg = _nan_tail_recording()
    raw = eeg["data"]
    srate = float(eeg["srate"])
    window_len, n_extrap, extrap_indices, reflected = _reflect_tail(raw, srate)
    assert n_extrap == 32
    for sample in (245, 246):
        column = list(extrap_indices).index(sample)
        assert np.isnan(reflected[1, column])

    sig = np.concatenate((raw, reflected), axis=1)
    state = asr_calibrate(raw.copy(), srate, cutoff=5.0)
    step = int(math.floor(srate * window_len / 2))
    processed, _state = asr_process(
        sig,
        srate,
        state,
        window_len=window_len,
        lookahead=window_len / 2,
        step_size=step,
        max_dims=0.66,
        max_mem=64,
    )
    tail = processed[:, raw.shape[1] :]
    for sample in (245, 246):
        column = list(extrap_indices).index(sample)
        assert tail[1, column] == 0.0

    cleaned = clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off")
    np.testing.assert_array_equal(cleaned["data"], processed[:, : raw.shape[1]])
    np.testing.assert_array_equal(eeg["data"], raw)

    zeroed = raw.copy()
    zeroed[~np.isfinite(zeroed)] = 0.0
    zeroed_eeg = dict(eeg)
    zeroed_eeg["data"] = zeroed
    cleaned_zeroed = clean_asr(zeroed_eeg, cutoff=5.0, ref_maxbadchannels="off")
    finite = np.isfinite(raw)
    gap = np.abs(cleaned["data"] - cleaned_zeroed["data"])[finite]
    # Same gap the nightly fuzzer measured against EEGLAB on this crop.
    np.testing.assert_allclose(gap.max(), 11.59255144724768, rtol=0, atol=1e-9)
    window = slice(raw.shape[1] - n_extrap, None)
    signal_scale = np.max(np.abs(cleaned["data"][:, window][finite[:, window]]))
    np.testing.assert_allclose(gap.max() / signal_scale, 0.15200149020594309, rtol=0, atol=1e-9)


@pytest.mark.parametrize(("samples", "windows"), [(89, 2), (124, 3)])
def test_two_or_three_rms_windows_raise(samples, windows):
    """``round(n * width)`` includes 0 for two or three RMS windows."""
    srate = 128.0
    window = int(round_mat(0.5 * srate))
    offsets = matlab_window_offsets(samples, window, window * (1.0 - 0.66))
    assert len(offsets) == windows
    max_width = 0.6 - 0.022
    widths = np.asarray(round_mat(windows * matlab_colon(max_width, -0.01, 0.25 * max_width)))
    assert np.any(widths <= 0)
    signal = np.random.default_rng(samples).standard_normal((4, samples))
    with pytest.raises(ASRCalibrationError, match=rf"{windows} RMS windows are too few for the fit width grid"):
        asr_calibrate(signal, srate, cutoff=5.0)


def test_flat_channel_241_samples_still_runs_asr():
    """The #642 flat-channel crop, shortened to 241 samples, still calibrates.

    Reference selection cannot fit its one-second windows and falls back to
    the whole crop. That crop has nine 0.5 s RMS windows, and every fit width
    rounds to at least 1.
    """
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    channels = list(range(12, 29))
    data = np.array(np.asarray(source["data"])[np.ix_(channels, np.arange(4097, 4097 + 241))], dtype=np.float64)
    data[8, :] = 0.0
    srate = float(source["srate"])
    window = int(round_mat(0.5 * srate))
    assert len(matlab_window_offsets(data.shape[1], window, window * (1.0 - 0.66))) == 9
    eeg = {
        "data": data,
        "srate": srate,
        "nbchan": int(data.shape[0]),
        "pnts": int(data.shape[1]),
        "trials": 1,
        "xmin": 0.0,
        "xmax": (data.shape[1] - 1) / srate,
        "event": [],
    }
    cleaned = clean_asr(eeg, cutoff=3.0, ref_maxbadchannels=0.075, ref_tolerances=(-3.5, 5.5), ref_wndlen=1.0)
    assert cleaned["data"].shape == data.shape
    assert np.max(np.abs(cleaned["data"] - data)) > 1.0


def test_flat_channel_reference_keeps_241_samples():
    """A zero-variance channel is the highest score and uses a high-amplitude slot.

    Channels 12 through 28, starting at sample 4097, 1278 samples, flat
    channel 8. The calibration reference keeps 241 samples (#642).
    """
    case = FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(12, 29)), 4097, 1278, 1, -1, 0, 0, flat_channel=8),
        freeze_params({"entry": "clean_asr", "cutoff": 3.0, "ref_maxbadchannels": 0.075, "window_len": 1.0}),
    )
    eeg = materialize_eeg(case)
    data = np.asarray(eeg["data"], dtype=np.float64)
    assert data.shape == (17, 1278)
    assert np.all(data[8] == 0.0)

    _cleaned, kept, diag = clean_windows(
        eeg,
        0.075,
        (-3.5, 5.5),
        1.0,
        return_diagnostics=True,
    )
    kept = np.asarray(kept, dtype=bool)
    # Inclusive bounds of the three kept stretches on this crop.
    expected_indices = np.concatenate((np.arange(607, 740), np.arange(955, 1001), np.arange(1216, 1278)))
    assert expected_indices.size == 241
    np.testing.assert_array_equal(np.flatnonzero(kept), expected_indices)
    assert np.all(np.isposinf(diag["zscores"][8]))
    assert not np.any(np.isnan(diag["zscores"]))

    produced = np.asarray(clean_asr(eeg, cutoff=3.0, ref_maxbadchannels=0.075, window_len=1.0)["data"])
    reference = np.asarray(clean_asr(eeg, cutoff=3.0, ref_maxbadchannels=data[:, kept], window_len=1.0)["data"])
    tolerance = load_tolerances()["clean_asr"]
    np.testing.assert_allclose(produced, reference, rtol=tolerance.rel, atol=tolerance.abs)
    assert np.all(produced[8] == 0.0)


def test_asr_only_flat_channel_stays_exactly_zero():
    """The repaired flat channel is exactly zero. MATLAB's sqrtm residual is roundoff (#643).

    Index 3925 is channel 6, sample 541, a repaired sample, not the flat channel.
    """
    case = FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(17, 32)), 324, 564, 1, -1, 0, 0, flat_channel=11),
        freeze_params({"entry": "clean_rawdata", "cutoff": 10.0, "ref_maxbadchannels": 0.2, "window_len": 1.0}),
    )
    eeg = materialize_eeg(case)
    cleaned = pop_clean_rawdata(
        eeg,
        gui=False,
        FlatlineCriterion="off",
        Highpass="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        WindowCriterion="off",
        BurstCriterion=10.0,
        BurstCriterionRefMaxBadChns=0.2,
        BurstRejection="off",
    )
    data = np.asarray(cleaned["data"], dtype=np.float64)
    assert data.shape == (15, 564)
    assert np.count_nonzero(data == 0.0) == data.shape[1]
    assert np.all(data[11] == 0.0)
    assert data[6, 541] != 0.0


if __name__ == '__main__':
    unittest.main()
