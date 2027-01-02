"""
Test suite for clean_artifacts.py - All-in-one artifact removal.

This module tests the clean_artifacts function that provides comprehensive
artifact removal including flatline channels, drifts, noisy channels, bursts, and windows.
"""

import hashlib
import logging
import unittest
import sys
from pathlib import Path

import numpy as np
import pytest

# Add src to path for imports
sys.path.insert(0, 'src')
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.popfunc.pop_importdata import pop_importdata
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.plugins.clean_rawdata.asr_calibrate import ASRCalibrationError
from eegprep.plugins.clean_rawdata.clean_artifacts import clean_artifacts
from eegprep.plugins.clean_rawdata.clean_asr import clean_asr
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import pop_clean_rawdata
from eegprep.plugins.clean_rawdata.vis_artifacts import vis_artifacts_diagnostics
from eegprep.utils.testing import DebuggableTestCase

from tests.fixtures import SAMPLE_DATASET_PATH, create_test_eeg as _create_test_eeg
from tests.fuzz.catalog import freeze_params
from tests.fuzz.harness import EEGSpec, FuzzCase, data_sha256, materialize_eeg


def create_test_eeg():
    """Continuous (2D) EEG fixture sized for clean_artifacts (20 s at 500 Hz)."""
    return _create_test_eeg(n_channels=32, n_samples=10000, srate=500.0, n_trials=1)


class TestCleanArtifactsChannelSelection(DebuggableTestCase):
    """Test cases for channel selection."""

    def test_clean_artifacts_channels_include(self):
        """Test channel inclusion."""
        eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
        labels = [loc["labels"] for loc in eeg["chanlocs"]]
        selected = [labels[i] for i in (5, 2, 8)]
        cleaned, hp, burst, _ = clean_artifacts(
            eeg,
            **_artifact_options(Channels=selected, Highpass=(0.25, 0.75), BurstCriterion="off", WindowCriterion="off"),
        )
        assert cleaned["nbchan"] == 32
        assert [loc["labels"] for loc in cleaned["chanlocs"]] == labels
        excluded = [label not in selected for label in labels]
        np.testing.assert_array_equal(cleaned["data"][excluded], eeg["data"][excluded])
        for stage in (hp, burst):
            assert stage["nbchan"] == 3
            assert len(stage["event"]) == 0
            for row, loc in zip(stage["data"], stage["chanlocs"]):
                np.testing.assert_array_equal(cleaned["data"][labels.index(loc["labels"])], row)


@pytest.mark.parametrize(
    "selection",
    [{"Channels": ["1", "2", "3"]}, {"Channels": [1, 2, 3]}, {"Channels_ignore": ["1"]}, {"Channels_ignore": [1]}],
)
def test_channel_selection_requires_labels(selection):
    raw = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    eeg = pop_importdata(data=raw["data"], srate=raw["srate"])

    with pytest.raises(ValueError, match="channel labels"):
        clean_artifacts(
            eeg,
            **selection,
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )


def test_channels_ignore_restores_only_first_match_for_repeated_label(caplog):
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    options = dict(ChannelCriterion="off", LineNoiseCriterion="off", BurstCriterion="off", WindowCriterion="off")
    reference, *_ = clean_artifacts(eeg, **options)
    eeg["chanlocs"][10]["labels"] = eeg["chanlocs"][9]["labels"]

    with caplog.at_level(logging.WARNING):
        cleaned, *_ = clean_artifacts(eeg, Channels_ignore=["EOG1"], **options)

    np.testing.assert_array_equal(cleaned["data"][9], reference["data"][9])
    np.testing.assert_array_equal(cleaned["data"][10], eeg["data"][10])
    assert any("FC6" in record.message and "first" in record.message for record in caplog.records)


@pytest.mark.parametrize("noisy_row", [9, 10])
def test_channels_ignore_removes_all_matches_for_rejected_label(noisy_row):
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    eeg["chanlocs"][10]["labels"] = eeg["chanlocs"][9]["labels"]
    eeg["data"][noisy_row] = np.random.default_rng(1).normal(0, 50, eeg["pnts"])

    cleaned, hp, burst, removed = clean_artifacts(
        eeg, Channels_ignore=["EOG1"], BurstCriterion="off", WindowCriterion="off"
    )

    assert sum(loc["labels"] == "FC6" for loc in burst["chanlocs"]) == 1
    rejected = {loc["labels"] for loc, reject in zip(hp["chanlocs"], removed) if reject}
    assert "FC6" in rejected
    keep = [loc["labels"] not in rejected for loc in eeg["chanlocs"]]
    assert [loc["labels"] for loc in cleaned["chanlocs"]] == [
        loc["labels"] for loc in eeg["chanlocs"] if loc["labels"] not in rejected
    ]
    np.testing.assert_array_equal(cleaned["etc"]["clean_channel_mask"], keep)


def test_channels_ignore_cuts_the_same_samples_and_shifts_original_events():
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    eeg["data"][:, 10000:10600] += np.random.default_rng(2).normal(0, 2000, (32, 600))
    eeg["event"] = [
        {"type": "boundary", "latency": 2000.5, "duration": 100},
        {"type": "mark", "latency": 10300},
        {"type": "mark", "latency": 20000},
    ]
    options = _artifact_options(BurstCriterion="off", WindowCriterionTolerances=(-np.inf, 20))
    reference, *_ = clean_artifacts(eeg, **options)
    cleaned, *_ = clean_artifacts(eeg, Channels_ignore=["EOG1"], **options)
    mask = cleaned["etc"]["clean_sample_mask"]
    assert mask[0] and not mask[10300] and mask[-1]
    assert cleaned["pnts"] == mask.sum() == reference["pnts"]
    np.testing.assert_array_equal(cleaned["data"][1], eeg["data"][1, mask])
    assert cleaned["event"] == reference["event"]


@pytest.mark.parametrize("flat_row", [4, 31])
def test_channels_ignore_removes_digit_label_at_its_original_position(flat_row):
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    for i, loc in enumerate(eeg["chanlocs"]):
        if loc["labels"] != "EOG1":
            loc["labels"] = str(i + 1)
    eeg["data"][flat_row] = 3
    keep = np.arange(eeg["nbchan"]) != flat_row

    cleaned, *_ = clean_artifacts(
        eeg,
        Channels_ignore=["EOG1"],
        **_artifact_options(FlatlineCriterion=5, BurstCriterion="off", WindowCriterion="off"),
    )

    expected = [loc["labels"] for i, loc in enumerate(eeg["chanlocs"]) if keep[i]]
    assert [loc["labels"] for loc in cleaned["chanlocs"]] == expected
    np.testing.assert_array_equal(cleaned["etc"]["clean_channel_mask"], keep)
    np.testing.assert_array_equal(cleaned["data"], eeg["data"][keep])


def test_channels_ignore_removes_flat_and_noisy_channels_by_label():
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    eeg["data"][4] = 3
    eeg["data"][9] = np.random.default_rng(1).normal(0, 50, eeg["pnts"])
    cleaned, hp, burst, removed = clean_artifacts(
        eeg, Channels_ignore=["P3", "EOG1", "T8"], BurstCriterion="off", WindowCriterion="off"
    )
    expected = [loc["labels"] for loc in eeg["chanlocs"] if loc["labels"] not in ("F4", "FC6")]
    assert [loc["labels"] for loc in cleaned["chanlocs"]] == expected
    assert vis_artifacts_diagnostics(cleaned, eeg)["removed_channel_labels"] == ["F4", "FC6"]
    assert hp["nbchan"] == 28
    assert removed.dtype == bool
    assert np.count_nonzero(~removed) == burst["nbchan"] == 27


@pytest.mark.parametrize("option", ["Channels_ignore", "Channels"])
def test_channel_selection_preserves_removals_from_previous_cleaning(option):
    raw = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    raw["data"][4] = 3
    options = {"BurstCriterion": "off", "WindowCriterion": "off"}
    first, *_ = clean_artifacts(raw, **options)
    labels = [loc["labels"] for loc in first["chanlocs"]]
    first["data"][labels.index("FC6")] = np.random.default_rng(1).normal(0, 50, first["pnts"])
    selection = ["P3"] if option == "Channels_ignore" else [label for label in labels if label != "P3"]

    cleaned, *_ = clean_artifacts(first, **options, **{option: selection})

    assert vis_artifacts_diagnostics(cleaned, raw)["removed_channel_labels"] == ["EOG1", "F4", "FC6", "T8"]


def test_channels_ignore_when_burst_rejection_removes_every_sample():
    spec = EEGSpec(tuple(range(32)), 1994, 1024, 1, -1, 0, 0)
    eeg = materialize_eeg(FuzzCase("clean_asr", spec, freeze_params({})))
    cleaned, _, burst, _ = clean_artifacts(
        eeg, Channels_ignore=["Fz"], Highpass="off", BurstCriterion=20, BurstRejection="on"
    )
    assert cleaned["data"].shape == (burst["nbchan"] + 1, 0)
    assert "Fz" in [loc["labels"] for loc in cleaned["chanlocs"]]
    assert not cleaned["etc"]["clean_sample_mask"].any()
    (boundary,) = cleaned["event"]
    assert boundary["type"] == "boundary"
    assert boundary["duration"] == eeg["pnts"]

    def test_digit_label_selection_before_restoration(self):
        eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
        for row, loc in enumerate(eeg["chanlocs"], start=1):
            loc["labels"] = str(row)

        for option in ("Channels", "Channels_ignore"):
            with self.subTest(option=option):
                _, hp, _, _ = clean_artifacts(
                    eeg,
                    **{option: ["5"]},
                    ChannelCriterion="off",
                    LineNoiseCriterion="off",
                    BurstCriterion="off",
                    WindowCriterion="off",
                    Highpass="off",
                    FlatlineCriterion="off",
                )
                rows = [4] if option == "Channels" else [i for i in range(32) if i != 4]
                self.assertEqual([loc["labels"] for loc in hp["chanlocs"]], [str(i + 1) for i in rows])
                np.testing.assert_array_equal(hp["data"], eeg["data"][rows])


class TestCleanArtifactsHpSnapshot(DebuggableTestCase):
    """Regression test for the high-pass snapshot point-in-time contract."""

    def setUp(self):
        np.random.seed(11)
        self.test_eeg = create_test_eeg()

    def test_hp_snapshot_is_point_in_time(self):
        """HP must not carry the sample mask written by the later window stage."""
        EEG, HP, _BUR, _removed = clean_artifacts(
            self.test_eeg,
            Highpass='off',
            ChannelCriterion=0.8,
            LineNoiseCriterion=4.0,
            BurstCriterion='off',
            WindowCriterion=0.25,
        )

        # The window stage populates clean_sample_mask on the final EEG dataset...
        self.assertIn('clean_sample_mask', EEG['etc'])
        # ...but the high-pass snapshot predates that stage, so it must not share
        # the same etc object or carry the later mask.
        self.assertIsNot(HP['etc'], EEG['etc'])
        self.assertNotIn('clean_sample_mask', HP['etc'])


def test_removed_channels_indexes_only_this_channel_cleaning_step():
    """EEGLAB 7620314bc, clean_rawdata 3a1e36a. Positions count from one."""
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    eeg["data"][4] = 3  # F4 is removed before the HP snapshot.

    def check(recording, hp_count, removed_positions, cumulative_positions):
        cleaned, hp, _, removed = clean_artifacts(recording, BurstCriterion="off", WindowCriterion="off")
        assert hp["nbchan"] == hp_count
        assert removed.shape == (hp_count,)
        assert removed.dtype == bool
        np.testing.assert_array_equal(np.flatnonzero(removed) + 1, removed_positions)
        hp_labels = np.array([channel["labels"] for channel in hp["chanlocs"]])
        assert hp_labels[~removed].tolist() == [channel["labels"] for channel in cleaned["chanlocs"]]

        keep = cleaned["etc"]["clean_channel_mask"]
        assert keep.shape == (32,)
        assert keep.dtype == bool
        np.testing.assert_array_equal(np.flatnonzero(~keep) + 1, cumulative_positions)
        assert cleaned["nbchan"] == keep.sum()
        return cleaned

    first = check(eeg, 31, [2, 14], [2, 5, 15])
    check(first, 29, [], [2, 5, 15])
    labels = [channel["labels"] for channel in first["chanlocs"]]
    first["data"][labels.index("FC6")] = np.random.default_rng(1).normal(0, 50, first["pnts"])
    check(first, 29, [8], [2, 5, 10, 15])


def _low_rate_eeg():
    return {
        "data": np.ones((1, 256), dtype=np.float64),
        "srate": 32.0,
        "nbchan": 1,
        "pnts": 256,
        "trials": 1,
        "xmin": 0.0,
        "event": [],
    }


def test_low_rate_burst_calibration_leaves_the_recording_unchanged(caplog):
    eeg = _low_rate_eeg()
    with caplog.at_level(logging.WARNING):
        cleaned, _hp, burst, _removed = clean_artifacts(
            eeg,
            FlatlineCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion=5.0,
            BurstCriterionRefMaxBadChns="off",
            WindowCriterion="off",
        )
    np.testing.assert_array_equal(cleaned["data"], eeg["data"])
    np.testing.assert_array_equal(burst["data"], eeg["data"])
    assert any("32" in record.message and "spectral" in record.message.lower() for record in caplog.records)


def test_short_recording_without_a_spectral_filter_failure_leaves_the_burst_unchanged(caplog):
    eeg = _low_rate_eeg()
    eeg["data"] = np.ones((1, 10), dtype=np.float64)
    eeg["pnts"] = 10
    eeg["srate"] = 128.0
    with caplog.at_level(logging.WARNING):
        cleaned, _hp, burst, _removed = clean_artifacts(
            eeg,
            FlatlineCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion=5.0,
            BurstCriterionRefMaxBadChns="off",
            WindowCriterion="off",
        )
    np.testing.assert_array_equal(cleaned["data"], eeg["data"])
    np.testing.assert_array_equal(burst["data"], eeg["data"])
    assert any(
        "asr_calibrate:" in record.message
        and "Not enough calibration data" in record.message
        and "has 10 samples" in record.message
        and "needs 64" in record.message
        for record in caplog.records
    )


# Input hash from the issue 524 fuzzer repro, seed 20261027.
_ISSUE_524_SHA256 = "f07c280e79686ad9ca9d0e778957731cd6e953eb142f0964f4022c41029bd20e"


def _issue_524_eeg():
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    sample_index = np.arange(4474, 4474 + 44)
    data = np.array(np.asarray(source["data"])[np.ix_(range(11, 27), sample_index)], dtype=np.float64)
    data[12, 13:15] = np.nan
    digest = hashlib.sha256(np.ascontiguousarray(data, dtype=np.float64).tobytes()).hexdigest()
    assert digest == _ISSUE_524_SHA256
    srate = float(source["srate"])
    pnts = int(data.shape[1])
    return {
        "data": data,
        "srate": srate,
        "nbchan": int(data.shape[0]),
        "pnts": pnts,
        "trials": 1,
        "xmin": 0.0,
        "xmax": (pnts - 1) / srate,
        "event": [],
    }


def _issue_524_options():
    return {
        "FlatlineCriterion": "off",
        "Highpass": "off",
        "ChannelCriterion": "off",
        "LineNoiseCriterion": "off",
        "WindowCriterion": "off",
        "BurstCriterion": 20.0,
        "BurstCriterionRefMaxBadChns": 0.2,
        "BurstRejection": "off",
    }


def test_issue_524_short_calibration_keeps_every_sample(caplog):
    eeg = _issue_524_eeg()
    original = np.array(eeg["data"], copy=True)
    with caplog.at_level(logging.WARNING):
        cleaned = pop_clean_rawdata(eeg, gui=False, **_issue_524_options())
    np.testing.assert_allclose(cleaned["data"], original, rtol=0.0, atol=0.0, equal_nan=True)
    np.testing.assert_allclose(eeg["data"], original, rtol=0.0, atol=0.0, equal_nan=True)
    assert cleaned["data"].shape == (16, 44)
    assert cleaned["srate"] == 128.0
    assert any(
        "asr_calibrate:" in record.message and "has 44 samples" in record.message and "needs 64" in record.message
        for record in caplog.records
    )


def test_issue_524_clean_asr_still_names_the_short_calibration():
    eeg = _issue_524_eeg()
    with pytest.raises(ASRCalibrationError, match=r"asr_calibrate:.*has 44 samples.*needs 64"):
        clean_asr(
            eeg,
            cutoff=20.0,
            ref_maxbadchannels=0.2,
            ref_tolerances=(-np.inf, 5.5),
            ref_wndlen=1.0,
        )


@pytest.mark.usefixtures("double_precision")
def test_one_calibration_window_skips_the_burst_and_keeps_samples(caplog):
    rng = np.random.default_rng(524)
    data = rng.standard_normal((4, 71))
    eeg = {
        "data": data,
        "srate": 128.0,
        "nbchan": 4,
        "pnts": 71,
        "trials": 1,
        "xmin": 0.0,
        "event": [],
    }
    with caplog.at_level(logging.WARNING):
        cleaned, _hp, burst, _removed = clean_artifacts(
            eeg,
            FlatlineCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion=20.0,
            BurstCriterionRefMaxBadChns=0.2,
            WindowCriterion="off",
        )
    np.testing.assert_array_equal(cleaned["data"], data)
    np.testing.assert_array_equal(burst["data"], data)
    assert any(
        "asr_calibrate:" in record.message
        and "Fewer than 2 calibration windows" in record.message
        and "got 1" in record.message
        and "at least 87 samples" in record.message
        for record in caplog.records
    )


def _short_riemannian_eeg(samples: int):
    data = np.ones((4, samples), dtype=np.float64)
    return {
        "data": data,
        "srate": 128.0,
        "nbchan": 4,
        "pnts": samples,
        "trials": 1,
        "xmin": 0.0,
        "event": [],
    }


def test_riemannian_short_calibration_warns_and_keeps_samples(caplog):
    eeg = _short_riemannian_eeg(12)
    original = np.array(eeg["data"], copy=True)
    with caplog.at_level(logging.WARNING):
        cleaned = pop_clean_rawdata(
            eeg,
            gui=False,
            FlatlineCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            WindowCriterion="off",
            BurstCriterion=5.0,
            BurstCriterionRefMaxBadChns="off",
            Distance="riemannian",
        )
    np.testing.assert_array_equal(cleaned["data"], original)
    assert any(
        "asr_calibrate_r:" in record.message
        and "Not enough calibration data" in record.message
        and "has 12 samples" in record.message
        and "one 0.1 s RMS window needs 13" in record.message
        and "BurstCriterion='off'" in record.message
        for record in caplog.records
    )


def _assert_one_riemannian_window(eeg):
    with pytest.raises(ASRCalibrationError, match="asr_calibrate_r:") as raised:
        clean_asr(eeg, cutoff=5.0, ref_maxbadchannels="off", useriemannian=True)
    message = str(raised.value)
    assert "Fewer than 2 calibration windows" in message
    assert "got 1" in message
    assert "at least 21 samples" in message
    assert "BurstCriterion='off'" in message


def test_riemannian_constant_recording_raises_before_decomposition():
    _assert_one_riemannian_window(_short_riemannian_eeg(14))


def test_riemannian_one_window_still_raises_from_clean_asr():
    rng = np.random.default_rng(526)
    data = rng.standard_normal((4, 20))
    eeg = {
        "data": data,
        "srate": 128.0,
        "nbchan": 4,
        "pnts": 20,
        "trials": 1,
        "xmin": 0.0,
        "event": [],
    }
    _assert_one_riemannian_window(eeg)


def _three_window_reference_recording():
    """32 channels, samples 2000:3024 of eeglab_data.set.

    ``clean_windows(..., 0.075, [-inf, 5.5], 1)`` keeps 117 samples, which is
    three 0.5 s RMS windows at 128 Hz.
    """
    source = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    data = np.array(np.asarray(source["data"])[:, 2000 : 2000 + 1024], dtype=np.float64)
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
        "chanlocs": source["chanlocs"],
    }


def _artifact_options(**extra):
    options = {
        "FlatlineCriterion": "off",
        "Highpass": "off",
        "ChannelCriterion": "off",
        "LineNoiseCriterion": "off",
        "BurstCriterion": 5.0,
        "BurstCriterionRefMaxBadChns": 0.075,
        "BurstCriterionRefTolerances": (-np.inf, 5.5),
        "WindowCriterion": 0.25,
        "WindowCriterionTolerances": (-np.inf, 7),
    }
    options.update(extra)
    return options


def test_three_window_reference_skips_asr_and_still_removes_windows():
    eeg = _three_window_reference_recording()
    original = np.array(eeg["data"], copy=True)
    cleaned, _hp, burst, _removed = clean_artifacts(eeg, **_artifact_options())
    skipped, _hp_off, _burst_off, _removed_off = clean_artifacts(eeg, **_artifact_options(BurstCriterion="off"))
    np.testing.assert_array_equal(eeg["data"], original)
    np.testing.assert_array_equal(burst["data"], original)
    np.testing.assert_array_equal(cleaned["data"], skipped["data"])
    assert cleaned["pnts"] < original.shape[1]
    assert cleaned["srate"] == eeg["srate"]
    assert "clean_sample_mask" in cleaned["etc"]
    popped = pop_clean_rawdata(eeg, gui=False, **_artifact_options())
    np.testing.assert_array_equal(popped["data"], cleaned["data"])
    assert popped["srate"] == eeg["srate"]


@pytest.mark.usefixtures("double_precision")
def test_skipped_asr_keeps_the_sampling_rate_and_removes_windows():
    """A non-integer rate stays put when the fit width grid cannot be indexed.

    ``clean_artifacts.m`` rounds the sampling rate before ASR and restores it
    only after that call returns. The ``return`` on lines 270-275 leaves the
    rounded rate and does not reach ``clean_windows``.
    """
    rng = np.random.default_rng(651)
    srate = 100.5
    samples = 800
    data = rng.standard_normal((8, samples)) * 0.5
    data[:, 300:420] += 40.0
    reference = rng.standard_normal((8, 100)) * 0.5
    eeg = {
        "data": data,
        "srate": srate,
        "nbchan": 8,
        "pnts": samples,
        "trials": 1,
        "xmin": 0.0,
        "xmax": (samples - 1) / srate,
        "event": [],
    }
    options = _artifact_options(BurstCriterionRefMaxBadChns=reference)
    cleaned, _hp, burst, _removed = clean_artifacts(eeg, **options)
    skipped, *_rest = clean_artifacts(eeg, **_artifact_options(BurstCriterion="off"))
    np.testing.assert_array_equal(burst["data"], data)
    np.testing.assert_array_equal(cleaned["data"], skipped["data"])
    assert cleaned["pnts"] < samples
    assert cleaned["srate"] == srate
    assert int(round(srate)) != srate
    popped = pop_clean_rawdata(eeg, gui=False, **options)
    np.testing.assert_array_equal(popped["data"], cleaned["data"])
    assert popped["srate"] == srate


def test_short_calibration_still_runs_window_removal():
    eeg = _issue_524_eeg()
    with pytest.raises(ValueError, match="Not enough data for even a single window"):
        clean_artifacts(
            eeg,
            FlatlineCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion=20.0,
            BurstCriterionRefMaxBadChns=0.2,
            WindowCriterion=0.25,
        )


# Input hash from the issue 890 fuzzer repro, seed 20261130.
_ISSUE_890_SHA256 = "a274f58cd36c5938ff6b3180de937187c46cf27c6991b65e4b66716d3ebb3470"


@pytest.mark.parametrize("window_criterion", [0.25, "off"])
def test_burst_rejection_that_flags_every_sample_returns_an_empty_dataset(window_criterion, caplog, tmp_path):
    """EEGLAB through clean_rawdata 2.13 keeps 28 x 420 samples with window rejection (#1086).

    This crop differs until EEGLAB_TESTS_EEGLAB_COMMIT includes sccn/clean_rawdata#64.
    """
    spec = EEGSpec(tuple(range(32)), 1994, 1024, 1, -1, 0, 0)
    eeg = materialize_eeg(FuzzCase("clean_asr", spec, freeze_params({})))
    assert data_sha256(np.asarray(eeg["data"])) == _ISSUE_890_SHA256
    options = {
        "FlatlineCriterion": 5.0,
        "Highpass": "off",
        "ChannelCriterion": 0.8,
        "ChannelCriterionMaxBadTime": 0.5,
        "LineNoiseCriterion": 4.0,
        "BurstCriterion": 20.0,
        "BurstRejection": "on",
        "Distance": "euclidian",
        "WindowCriterion": window_criterion,
        "WindowCriterionTolerances": (-np.inf, 7.0),
    }
    with caplog.at_level(logging.WARNING):
        cleaned = pop_clean_rawdata(eeg, gui=False, **options)
    assert cleaned["data"].shape == (28, 0)
    assert cleaned["pnts"] == 0
    assert cleaned["nbchan"] == 28
    assert cleaned["xmin"] == 0
    assert cleaned["xmax"] == -1 / cleaned["srate"]
    assert cleaned["times"].shape == (0,)
    mask = np.asarray(cleaned["etc"]["clean_sample_mask"])
    assert mask.shape == (1024,)
    assert not mask.any()
    (event,) = cleaned["event"]
    assert event["type"] == "boundary"
    assert event["latency"] == 0.5
    assert event["duration"] == 1024
    assert "ASR flagged the whole recording" in caplog.text

    assert eeg_checkset(cleaned)["data"].shape == (28, 0)
    path = tmp_path / "empty.set"
    pop_saveset(cleaned, path)
    loaded = pop_loadset(path)
    assert loaded["data"].shape == (28, 0)
    assert loaded["pnts"] == 0

    windowed, empty_mask = clean_windows(cleaned)
    assert windowed["data"].shape == (28, 0)
    assert empty_mask.shape == (0,)
    np.testing.assert_array_equal(windowed["etc"]["clean_sample_mask"], mask)
    _, _, diagnostics = clean_windows(cleaned, return_diagnostics=True)
    assert diagnostics is None


def _burst_recording():
    spec = EEGSpec(tuple(range(4)), 0, 3000, 1, -1, 0, 0)
    eeg = materialize_eeg(FuzzCase("clean_asr", spec, ()))
    eeg["data"][:, 1000:1100] *= 40
    return eeg


def test_burst_rejection_uses_clean_asr_mask_and_skips_cleanly_on_calibration_error():
    eeg = _burst_recording()
    _, repaired = clean_asr(eeg, ref_tolerances=(-np.inf, 5.5), return_mask=True)
    kept = ~repaired
    edges = np.flatnonzero(np.diff(np.r_[False, kept, False]))
    for start, stop in edges.reshape(-1, 2):
        if stop - 1 - start < 5:
            kept[start:stop] = False
    assert 0 < kept.sum() < (~repaired).sum()
    options = _artifact_options(BurstRejection=True, WindowCriterion="off")
    cleaned, *_ = clean_artifacts(eeg, **options)
    np.testing.assert_array_equal(cleaned["etc"]["clean_sample_mask"], kept)
    np.testing.assert_array_equal(cleaned["data"], eeg["data"][:, kept])

    short = _issue_524_eeg()
    options = _issue_524_options() | {"BurstRejection": "on"}
    skipped = pop_clean_rawdata(short, gui=False, **options)
    np.testing.assert_array_equal(skipped["data"], short["data"])
    np.testing.assert_array_equal(skipped["etc"]["clean_sample_mask"], np.ones(44, dtype=bool))


@pytest.mark.parametrize("value", ["off", "OFF"])
def test_burst_rejection_off_string_repairs_like_false(value):
    eeg = _burst_recording()
    expected, *_ = clean_artifacts(eeg, **_artifact_options(BurstRejection=False, WindowCriterion="off"))
    cleaned, *_ = clean_artifacts(eeg, **_artifact_options(BurstRejection=value, WindowCriterion="off"))
    assert expected["data"].shape == (4, 3000)
    np.testing.assert_array_equal(cleaned["data"], expected["data"])
    assert "clean_sample_mask" not in cleaned.get("etc", {})


def test_unknown_burst_rejection_value_raises():
    eeg = _burst_recording()
    options = _artifact_options(BurstRejection="yes", WindowCriterion="off")
    with pytest.raises(ValueError, match="BurstRejection"):
        clean_artifacts(eeg, **options)
    with pytest.raises(ValueError, match="BurstRejection"):
        pop_clean_rawdata(eeg, gui=False, **options)


def test_burst_rejection_returns_the_burst_stage_dataset_as_bur():
    """EEGLAB 7620314b keeps 30,314 samples in BUR and 29,714 after window removal."""
    eeg = pop_loadset(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set")
    options = _artifact_options(
        FlatlineCriterion=5.0,
        ChannelCriterion=0.8,
        LineNoiseCriterion=4.0,
        Highpass=(0.25, 0.75),
        BurstCriterion=20.0,
        BurstRejection=True,
        Distance="euclidian",
        WindowCriterionTolerances=(-np.inf, 5.0),
    )
    rejected, _, _, _ = clean_artifacts(eeg, **(options | {"WindowCriterion": "off"}))
    cleaned, _, burst, _ = clean_artifacts(eeg, **options)

    assert burst["data"].shape == (30, 30314)
    assert burst["pnts"] == 30314
    np.testing.assert_array_equal(burst["data"], rejected["data"])
    mask = burst["etc"]["clean_sample_mask"]
    assert mask.shape == (30504,)
    assert mask.sum() == 30314
    assert cleaned["pnts"] < burst["pnts"]


@pytest.mark.usefixtures("double_precision")
def test_burst_rejection_keeps_the_samples_from_before_asr():
    """Burst rejection returns the samples from before ASR, not the ASR output.

    ``clean_artifacts.m`` line 296 runs ``pop_select`` on ``EEG``, and the temporary
    ASR result only decides which samples stay: those where the sum over channels of
    ``|EEG - BUR|`` is under 1e-8. At an amplitude near 1e-11 ASR repairs the
    burst by less than that, so every sample is kept, and the two datasets
    differ on the kept samples (#1206).
    """
    rng = np.random.default_rng(1206)
    srate, samples, scale = 100.0, 3000, 1e-11
    data = (rng.standard_normal((8, 8)) @ rng.standard_normal((8, samples))) * scale
    data[:, 1000:1100] += 40.0 * scale * rng.standard_normal((8, 100))
    eeg = {
        "data": data.copy(),
        "srate": srate,
        "nbchan": 8,
        "pnts": samples,
        "trials": 1,
        "xmin": 0.0,
        "xmax": (samples - 1) / srate,
        "event": [],
    }
    options = _artifact_options(BurstRejection="on", WindowCriterion="off")
    cleaned, _hp, burst, _removed = clean_artifacts(eeg, **options)
    repaired = clean_asr(eeg, cutoff=5.0, ref_maxbadchannels=0.075, ref_tolerances=(-np.inf, 5.5))
    change = np.sum(np.abs(data - repaired["data"]), axis=0)
    assert 0 < change.max() < 1e-8
    mask = np.asarray(cleaned["etc"]["clean_sample_mask"])
    assert mask.shape == (samples,)
    assert mask.all()
    np.testing.assert_array_equal(cleaned["data"], data)
    np.testing.assert_array_equal(burst["data"], data)
    np.testing.assert_array_equal(eeg["data"], data)


class TestCleanArtifactsErrorSurfacing(DebuggableTestCase):
    """Errors inside the selection / channel-cleaning paths must surface, not be masked."""

    def setUp(self):
        self.test_eeg = create_test_eeg()

    def test_channels_ignore_preserves_events(self):
        """Restricting channels must not wipe the dataset's events."""
        eeg = create_test_eeg()
        eeg['event'] = [{'type': 'mark', 'latency': 100.0}, {'type': 'mark', 'latency': 5000.0}]
        original_events = list(eeg['event'])

        EEG, _HP, _BUR, _removed = clean_artifacts(
            eeg,
            Channels_ignore=['EEG001'],
            ChannelCriterion='off',
            LineNoiseCriterion='off',
            BurstCriterion='off',
            WindowCriterion='off',
            Highpass='off',
            FlatlineCriterion='off',
        )

        self.assertEqual(len(EEG['event']), len(original_events))


if __name__ == '__main__':
    unittest.main()
