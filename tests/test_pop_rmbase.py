from __future__ import annotations

import copy
import logging
import os
import tempfile
import types
import unittest

import numpy as np
import pytest

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.popfunc.eeg_eegrej import eeg_eegrej
from eegprep.functions.popfunc.eeg_epochtimes import eeg_epochtimes
from eegprep.functions.popfunc.pop_epoch import pop_epoch
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_mergeset import pop_mergeset
from eegprep.functions.popfunc.pop_resample import pop_resample
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase, pop_rmbase_dialog_spec
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.sigprocfunc.rmbase import rmbase
from tests.eeglab_tests import assert_matlab_near, eeglab_test

try:
    from .fixtures import SAMPLE_DATASET_PATH, create_test_eeg, opened_dialog_values
except (ImportError, ValueError):
    from fixtures import SAMPLE_DATASET_PATH, create_test_eeg, opened_dialog_values


@eeglab_test("unittesting_sigprocfunc/rmbase/sigprocfunc_rmbase_wrapperTest.m", "test_test_rmbase")
def test_reference_rmbase(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    output, _mean = eeglab_backend("rmbase", eeg["data"], nargout=2)
    assert_matlab_near([output.shape], [eeg["data"].shape])
    for arguments in ((384.0,), (192.0,), (384.0, np.arange(1.0, 129.0)[None, :])):
        eeglab_backend("rmbase", eeg["data"], *arguments, nargout=2)
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"))
    eeglab_backend("rmbase", eeg["data"], nargout=2)
    eeglab_backend("rmbase", eeg["data"], 30504.0, nargout=2)
    for arguments in ((3813.0,), (3813.0, np.arange(1.0, 1001.0)[None, :])):
        _output, mean = eeglab_backend("rmbase", eeg["data"], *arguments, nargout=2)
        assert_matlab_near([mean.shape], [[32, 8]])


def _legacy_rmbase(
    data: np.ndarray,
    frames: int,
    basevector: list[int] | int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-epoch loop used before rmbase was vectorized; kept as the numerical reference."""
    array = np.asarray(data)
    original_shape = array.shape
    matrix = array.transpose(0, 2, 1).reshape(array.shape[0], -1) if array.ndim == 3 else array
    channels, total_frames = matrix.shape
    epochs = total_frames // frames
    baseline = None if basevector == 0 else np.asarray(basevector, dtype=int) - 1

    output = matrix.astype(np.float64, copy=True) if not np.issubdtype(matrix.dtype, np.floating) else matrix.copy()
    means = np.zeros((channels, epochs), dtype=np.result_type(matrix.dtype, np.float64))
    for epoch in range(epochs):
        start = epoch * frames
        stop = start + frames
        if baseline is None:
            mean = np.nanmean(matrix[:, start:stop], axis=1, keepdims=True, dtype=np.float64)
        else:
            mean = np.nanmean(matrix[:, start + baseline], axis=1, keepdims=True, dtype=np.float64)
        means[:, epoch : epoch + 1] = mean
        output[:, start:stop] = output[:, start:stop] - mean

    if array.ndim == 3:
        output = output.reshape(original_shape[0], original_shape[2], original_shape[1]).transpose(0, 2, 1)
    return output.reshape(original_shape), means


@pytest.mark.parametrize("shape", [(3, 85), (3, 17, 5)])
@pytest.mark.parametrize("basevector", [0, [1, 4, 7, 11]])
def test_rmbase_float32_matches_legacy_rounding(shape: tuple[int, ...], basevector: list[int] | int):
    rng = np.random.default_rng(268)
    data = (rng.standard_normal(shape) * 1_000).astype(np.float32)
    original = data.copy()

    expected, expected_means = _legacy_rmbase(data, frames=17, basevector=basevector)
    actual, actual_means = rmbase(data, frames=17, basevector=basevector, return_mean=True)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_means, expected_means)
    np.testing.assert_array_equal(data, original)
    assert actual.dtype == np.float32
    assert actual_means.dtype == np.float64


@pytest.mark.parametrize("dtype", [np.float64, np.int16])
def test_rmbase_matches_legacy_for_other_dtypes(dtype: type[np.generic]):
    rng = np.random.default_rng(269)
    if np.issubdtype(dtype, np.integer):
        data = rng.integers(-2_000, 2_000, size=(4, 13, 3), dtype=dtype)
    else:
        data = (rng.standard_normal((4, 13, 3)) * 1_000).astype(dtype)

    expected, expected_means = _legacy_rmbase(data, frames=13, basevector=[2, 5, 9])
    actual, actual_means = rmbase(data, frames=13, basevector=[2, 5, 9], return_mean=True)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_means, expected_means)
    assert actual.dtype == (np.dtype(np.float64) if np.issubdtype(dtype, np.integer) else dtype)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("baseline", [{"timerange": [-500, 0]}, {"pointrange": list(range(1, 66))}])
def test_rmbase_542_double_mean_and_inclusive_baseline(dtype, baseline):
    eeg = create_test_eeg(n_channels=3, n_samples=192, srate=128.0, n_trials=2)
    offsets = 8 * np.arange(6).reshape(3, 1, 2)
    data = np.full((3, 192, 2), 65, dtype=dtype)
    data[:, 0, :] = 2**24
    data[:, 64, :] = -(2**24)
    data += offsets
    eeg.update(data=data, xmin=-0.5, xmax=0.9921875, times=(np.arange(192) - 64) * 1000 / 128)
    expected_means = offsets[:, 0, :] + 63
    expected = (data.astype(np.float64) - expected_means[:, None, :]).astype(dtype)

    corrected, means = rmbase(data, frames=192, basevector=list(range(1, 66)), return_mean=True)
    out = pop_rmbase(eeg, chanlist=[1, 3], gui=False, **baseline)

    np.testing.assert_array_equal(means, expected_means)
    np.testing.assert_array_equal(corrected, expected)
    np.testing.assert_array_equal(out["data"][[0, 2]], expected[[0, 2]])
    np.testing.assert_array_equal(out["data"][1], data[1])
    assert means.dtype == np.float64
    assert corrected.dtype == out["data"].dtype == dtype


def test_rmbase_preserves_nan_results_and_warning_behavior():
    data = np.arange(16, dtype=np.float32).reshape(2, 8)
    data[0, :2] = np.nan
    data[1, 4:6] = np.nan

    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        actual, actual_means = rmbase(data, frames=4, basevector=[1, 2], return_mean=True)
    with pytest.warns(RuntimeWarning, match="Mean of empty slice"):
        expected, expected_means = _legacy_rmbase(data, frames=4, basevector=[1, 2])

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_means, expected_means)


def test_pop_rmbase_chanlist_subset_uses_one_based_channels():
    eeg = create_test_eeg(n_channels=5, n_samples=100, srate=100.0, n_trials=2)
    data_before = eeg["data"].copy()

    out = pop_rmbase(eeg, pointrange=range(1, 31), chanlist=[2, 4])

    np.testing.assert_allclose(np.mean(out["data"][[1, 3], 0:30, :], axis=1), 0, atol=1e-10)
    np.testing.assert_allclose(out["data"][[0, 2, 4]], data_before[[0, 2, 4]])


def test_pop_rmbase_continuous_with_boundaries_is_segmentwise():
    eeg = create_test_eeg(n_channels=2, n_samples=200, srate=200.0, n_trials=1)
    eeg["data"] = np.vstack(
        [
            np.r_[np.arange(50) + 10.0, np.arange(100) + 100.0, np.arange(50) - 20.0],
            np.r_[np.arange(50) - 5.0, np.arange(100) + 20.0, np.arange(50) + 70.0],
        ]
    )
    eeg["event"] = [
        {"type": "boundary", "latency": 50.5},
        {"type": "boundary", "latency": 150.5},
    ]

    out = pop_rmbase(eeg, pointrange=range(1, 201))

    for start, stop in [(0, 50), (50, 150), (150, 200)]:
        np.testing.assert_allclose(np.mean(out["data"][:, start:stop], axis=1), 0, atol=1e-10)


def _nan_baseline_recording(*, n_trials=1, first_type=65, events=True):
    eeg = create_test_eeg(n_channels=2, n_samples=256, srate=128.0, n_trials=n_trials)
    channel = np.arange(256, dtype=float)
    channel[:4] = np.nan
    other = np.arange(256, dtype=float) + 10.0
    if n_trials == 1:
        eeg["data"] = np.vstack([channel, other])
    else:
        data = np.zeros((2, 256, n_trials))
        for trial in range(n_trials):
            data[0, :, trial] = channel + trial
            data[1, :, trial] = other + trial
        eeg["data"] = data
    if not events:
        eeg["event"] = []
    elif n_trials == 1:
        eeg["event"] = [
            {"type": first_type, "latency": 10.0},
            {"type": "boundary", "latency": 100.5, "duration": 1.0},
        ]
    return eeg


def test_pop_rmbase_keeps_a_baseline_nan_local():
    numeric = pop_rmbase(_nan_baseline_recording(first_type=65), pointrange=range(1, 31))
    text = pop_rmbase(_nan_baseline_recording(first_type="stim"), pointrange=range(1, 31))
    absent = pop_rmbase(_nan_baseline_recording(events=False), pointrange=range(1, 31))
    epoched = pop_rmbase(_nan_baseline_recording(n_trials=2), pointrange=range(1, 31))

    np.testing.assert_allclose(numeric["data"], text["data"])
    for out in (numeric, text, absent):
        assert np.isnan(out["data"][0, :4]).all()
        assert np.isfinite(out["data"][0, 4:]).all()
    assert np.isnan(epoched["data"][0, :4, :]).all()
    assert np.isfinite(epoched["data"][0, 4:, :]).all()


def test_pop_rmbase_returns_an_empty_dataset_unchanged(caplog):
    epoched = create_test_eeg(n_channels=20, n_samples=600, n_trials=0)
    continuous = create_test_eeg(n_channels=2, n_samples=0)
    with caplog.at_level(logging.WARNING, logger="eegprep.functions.popfunc.pop_rmbase"):
        epoched_out, command = pop_rmbase(epoched, [-1000, 0], return_com=True)
        continuous_out = pop_rmbase(continuous, pointrange=[1, 2])

    assert epoched_out is epoched
    assert epoched_out["data"].shape == (20, 600, 0)
    assert epoched_out["trials"] == 0
    assert command == ""
    assert continuous_out is continuous
    assert continuous_out["data"].shape == (2, 0)
    assert "pop_rmbase" in caplog.text
    assert "empty dataset" in caplog.text
    assert "no events" in caplog.text


@pytest.mark.parametrize(
    ("types", "latency", "points", "discontinuity"),
    [
        ((65, -99), 50.5, range(21, 41), False),
        (("stim", "boundary"), 50.5, range(1, 31), True),
        (("stim", "rt"), 50.5, range(1, 31), False),
        (("stim", "boundary"), 0.5, range(1, 31), True),
    ],
)
def test_pop_rmbase_progress_messages(types, latency, points, discontinuity, monkeypatch, caplog):
    monkeypatch.setitem(EEG_OPTIONS, "option_boundary99", 1)
    before = np.arange(300, dtype=np.float32).reshape(3, 100)
    eeg = {
        "data": before.copy(),
        "nbchan": 3,
        "pnts": 100,
        "trials": 1,
        "srate": 100,
        "times": np.arange(100) * 10,
        "event": [{"type": types[0], "latency": 10}, {"type": types[1], "latency": latency}],
    }
    with caplog.at_level(logging.INFO, logger="eegprep.functions.popfunc.pop_rmbase"):
        out, command = pop_rmbase(eeg, [], points, [1, 3], return_com=True)

    samples = slice(points[0] - 1, points[-1])
    baseline = before[[0, 2], samples]
    np.testing.assert_array_equal(out["data"][[0, 2], samples], baseline - baseline.mean(axis=1, keepdims=True))
    np.testing.assert_array_equal(out["data"][1], before[1])
    np.testing.assert_array_equal(eeg["data"], before)
    assert out["data"].dtype == before.dtype
    assert command == f"EEG = pop_rmbase( EEG, [],[{points[0]}:{points[-1]}] ,[1 3] );"
    if types[1] == "boundary" and latency == 50.5:
        np.testing.assert_array_equal(out["data"][:, 30:], before[:, 30:])

    expected = ["pop_rmbase(): Removing baseline..."]
    if discontinuity:
        expected.append("Pop_rmbase(): finding continuous data discontinuities")
    assert [record.getMessage() for record in caplog.records] == expected


def test_pop_rmbase_names_a_non_dataset():
    with pytest.raises(ValueError, match=r"pop_rmbase: EEG must be a dataset dictionary"):
        pop_rmbase(np.zeros((2, 10)))


@pytest.mark.parametrize("latencies", [(50.5,), (0.5,), (100.5,), (0.5, 100.5), ()])
def test_pop_rmbase_continuous_partial_pointrange(latencies):
    eeg = create_test_eeg(n_channels=2, n_samples=100, srate=100.0, n_trials=1)
    eeg["data"] = np.vstack([np.arange(100, dtype=float), np.arange(100, dtype=float) + 100.0])
    eeg["event"] = [{"type": "boundary", "latency": t} for t in latencies] or [{"type": "stim", "latency": 10}]
    before = eeg["data"].copy()
    expected = before.copy()
    target = slice(20, 40) if latencies else slice(None)
    expected[:, target] -= before[:, 20:40].mean(axis=1, keepdims=True)

    out = pop_rmbase(eeg, pointrange=range(21, 41))

    np.testing.assert_array_equal(out["data"], expected)
    np.testing.assert_array_equal(eeg["data"], before)


@pytest.mark.parametrize("latencies", [(0.5,), (100.5,), (0.5, 100.5)])
def test_pop_rmbase_numeric_edge_boundaries_shift_whole_recording(monkeypatch, latencies):
    monkeypatch.setitem(EEG_OPTIONS, "option_boundary99", 1)
    eeg = create_test_eeg(n_channels=1, n_samples=100, srate=100.0, n_trials=1)
    eeg["data"] = np.arange(100, dtype=float)[np.newaxis, :]
    eeg["event"] = [{"type": -99, "latency": t} for t in latencies]
    before = eeg["data"].copy()

    out = pop_rmbase(eeg, pointrange=range(21, 41))

    np.testing.assert_array_equal(out["data"], before - before[:, 20:40].mean(axis=1, keepdims=True))
    np.testing.assert_array_equal(eeg["data"], before)


def test_pop_rmbase_continuous_boundary_pointrange_can_span_boundary():
    eeg = create_test_eeg(n_channels=1, n_samples=60, srate=100.0, n_trials=1)
    eeg["data"] = np.arange(60, dtype=float)[np.newaxis, :]
    eeg["event"] = [{"type": "boundary", "latency": 30.5}]
    before = eeg["data"].copy()

    out = pop_rmbase(eeg, pointrange=range(21, 41))

    np.testing.assert_allclose(np.mean(out["data"][:, 20:30], axis=1), 0, atol=1e-10)
    np.testing.assert_allclose(np.mean(out["data"][:, 30:40], axis=1), 0, atol=1e-10)
    np.testing.assert_allclose(out["data"][:, :20], before[:, :20])
    np.testing.assert_allclose(out["data"][:, 40:], before[:, 40:])


def test_pop_rmbase_continuous_boundary_segment_without_baseline_is_unchanged():
    eeg = create_test_eeg(n_channels=1, n_samples=90, srate=100.0, n_trials=1)
    eeg["data"] = np.arange(90, dtype=float)[np.newaxis, :]
    eeg["event"] = [
        {"type": "boundary", "latency": 30.5},
        {"type": "boundary", "latency": 60.5},
    ]
    before = eeg["data"].copy()

    out = pop_rmbase(eeg, pointrange=range(1, 21))

    np.testing.assert_allclose(np.mean(out["data"][:, :20], axis=1), 0, atol=1e-10)
    np.testing.assert_allclose(out["data"][:, 20:], before[:, 20:])


def test_pop_rmbase_one_sample_baseline_on_continuous_data_without_text_events():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    expected = eeg["data"] - eeg["data"][:, 32:33]
    no_events = copy.deepcopy(eeg)
    no_events["event"] = []
    no_events["urevent"] = []
    numeric = copy.deepcopy(eeg)
    for event in numeric["event"]:
        event["type"] = 7

    for dataset in (no_events, numeric):
        for arguments in (dict(pointrange=[33]), dict(timerange=[250, 250])):
            out = pop_rmbase(dataset, **arguments)
            np.testing.assert_array_equal(out["data"], expected)
            assert out["data"].dtype == eeg["data"].dtype

    double_no_events = copy.deepcopy(no_events)
    double_no_events["data"] = double_no_events["data"].astype(np.float64)
    double_out = pop_rmbase(double_no_events, pointrange=[33])
    np.testing.assert_array_equal(
        double_out["data"],
        double_no_events["data"] - double_no_events["data"][:, 32:33],
    )
    assert double_out["data"].dtype == np.float64

    subset = pop_rmbase(no_events, pointrange=[33], chanlist=[2, 4])
    np.testing.assert_array_equal(subset["data"][[1, 3]], expected[[1, 3]])
    np.testing.assert_array_equal(subset["data"][[0, 2]], eeg["data"][[0, 2]])


def test_pop_rmbase_clears_icaact_and_preserves_decomposition_fields():
    eeg = create_test_eeg(n_channels=2, n_samples=50, srate=50.0, n_trials=2)
    eeg["icaact"] = np.random.randn(2, 50, 2)
    eeg["icaweights"] = np.eye(2)
    eeg["icasphere"] = np.eye(2)
    eeg["icawinv"] = np.eye(2)
    eeg["icachansind"] = np.arange(2)

    out = pop_rmbase(eeg, pointrange=range(1, 11))

    assert out["icaact"].size == 0
    np.testing.assert_allclose(out["icaweights"], np.eye(2))
    np.testing.assert_allclose(out["icasphere"], np.eye(2))
    np.testing.assert_allclose(out["icawinv"], np.eye(2))
    np.testing.assert_array_equal(out["icachansind"], np.arange(2))


def test_pop_rmbase_return_com_is_replayable_python_console_input():
    eeg = create_test_eeg(n_channels=3, n_samples=40, srate=100.0, n_trials=1)

    _out, command = pop_rmbase(eeg, pointrange=range(1, 6), chanlist=[1, 2], return_com=True)

    assert command == "EEG = pop_rmbase( EEG, [],[1:5] ,[1 2] );"
    converted = _console_python_command(command)
    assert converted == "EEG = pop_rmbase(EEG, timerange=[], pointrange=list(range(1, 6, 1)), chanlist=[1, 2])"


def test_pop_rmbase_dialog_accepts_numpy_chanlocs():
    eeg = create_test_eeg(n_channels=2, n_samples=50, srate=50.0, n_trials=2)
    eeg["chanlocs"] = np.asarray(
        [
            {"labels": "Cz", "type": "EEG"},
            {"labels": "EOG", "type": "EOG"},
        ],
        dtype=object,
    )

    spec = pop_rmbase_dialog_spec(eeg)
    controls = {control.tag: control for control in spec.controls if control.tag}

    assert controls["chantypes_button"].callback.params["channels"] == ["EEG", "EOG"]
    assert controls["channels_button"].callback.params["channels"] == ["Cz", "EOG"]


class _AcceptDefaults:
    def run(self, spec, initial_values=None):
        return opened_dialog_values(spec, initial_values)


def test_pop_rmbase_dialog_default_range_is_accepted_at_1024_hz():
    raw = pop_loadset(str(SAMPLE_DATASET_PATH))
    raw["srate"] = 1024.0
    raw["xmax"] = (raw["pnts"] - 1) / 1024
    raw = eeg_checkset(raw)
    index = [i + 1 for i, e in enumerate(raw["event"]) if e["type"] == "square" and 2000 < e["latency"] < 28000][:2]
    eeg, _ = pop_epoch(raw, ["square"], [-1.2, 0.5], eventindices=index)

    spec = pop_rmbase_dialog_spec(eeg)
    controls = {control.tag: control for control in spec.controls if control.tag}
    assert controls["timerange"].value == "-1200.1953 0"  # num2str(EEG.times(1)), pop_rmbase.m line 84

    out = pop_rmbase(eeg, gui=True, renderer=_AcceptDefaults())
    # times >= -1200.1953 leaves out the first sample (pop_rmbase.m line 163)
    np.testing.assert_array_equal(out["data"], pop_rmbase(eeg, pointrange=list(range(2, 1231)))["data"])


@eeglab_test("unittesting_popfunc/pop_rmbase/popfunc_pop_rmbase_wrapperTest.m", "test_test_pop_rmbase")
def test_reference_pop_rmbase_original_baselines_and_complete_commands(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    data = eeg["data"][0, :, 1]
    commands = []
    for arguments, baseline_stop in (
        ((np.array([[-1000.0, 0.0]]),), 129),
        ((np.empty((0, 0)), np.arange(1.0, 51.0)[None, :]), 50),
        ((np.empty((0, 0)), np.empty((0, 0))), data.size),
        ((np.array([[-1000.0, 0.0]]), np.arange(1.0, 52.0)[None, :]), 129),
    ):
        output, command = eeglab_backend("pop_rmbase", eeg, *arguments, nargout=2)
        # Preserve the source's double mean through subtraction, rounding only
        # the result to the single-precision recording's type.
        mean = np.mean(data[:baseline_stop], dtype=np.float64)
        expected = (data.astype(np.float64) - mean).astype(data.dtype)
        np.testing.assert_array_equal(output["data"][0, :, 1], expected)
        commands.append(command)

    assert tuple(commands) in (
        (
            "EEG = pop_rmbase( EEG, [-1000 0] ,[],[]);",
            "EEG = pop_rmbase( EEG, [],[1:50] ,[]);",
            "EEG = pop_rmbase( EEG, [],[],[]);",
            "EEG = pop_rmbase( EEG, [-1000 0] ,[],[]);",
        ),
        (
            "EEG = pop_rmbase( EEG, [-1000 0] ,[]);",
            "EEG = pop_rmbase( EEG, [],[1:50] );",
            "EEG = pop_rmbase( EEG, [],[]);",
            "EEG = pop_rmbase( EEG, [-1000 0] ,[]);",
        ),
    )


def test_pop_rmbase_current_suite_time_point_and_whole_epoch_baselines():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")

    by_time, time_command = pop_rmbase(eeg, [-1000, 0], return_com=True)
    by_point, point_command = pop_rmbase(eeg, [], range(1, 51), return_com=True)
    whole_epoch, whole_command = pop_rmbase(eeg, [], [], return_com=True)
    time_wins = pop_rmbase(eeg, [-1000, 0], range(1, 52))

    times = np.asarray(eeg["times"])
    baseline = np.flatnonzero((times >= -1000) & (times <= 0))
    data = eeg["data"][0, :, 1]
    expected_time = (data.astype(np.float64) - np.mean(data[baseline], dtype=np.float64)).astype(data.dtype)
    expected_point = (data.astype(np.float64) - np.mean(data[:50], dtype=np.float64)).astype(data.dtype)
    expected_whole = (data.astype(np.float64) - np.mean(data, dtype=np.float64)).astype(data.dtype)
    np.testing.assert_array_equal(by_time["data"][0, :, 1], expected_time)
    np.testing.assert_array_equal(by_point["data"][0, :, 1], expected_point)
    np.testing.assert_array_equal(whole_epoch["data"][0, :, 1], expected_whole)
    np.testing.assert_array_equal(time_wins["data"], by_time["data"])
    assert time_command == "EEG = pop_rmbase( EEG, [-1000 0] ,[]);"
    assert point_command == "EEG = pop_rmbase( EEG, [],[1:50] );"
    assert whole_command == "EEG = pop_rmbase( EEG, [],[]);"


def _recording_at_rate(srate: float) -> dict:
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    if float(eeg["srate"]) == srate:
        return eeg
    relabeled = copy.deepcopy(eeg)
    relabeled["srate"] = float(srate)
    relabeled["xmax"] = (int(relabeled["pnts"]) - 1) / float(srate)
    relabeled["times"] = np.array([])
    return eeg_checkset(relabeled)


@pytest.mark.parametrize("srate", [128.0, 160.0])
@pytest.mark.parametrize("producer", ["pop_epoch", "pop_select", "saved_file"])
@pytest.mark.parametrize("window", [[-200, 0], [100, 300], []])
def test_single_epoch_baseline_matches_first_of_two_across_producers(tmp_path, srate, producer, window):
    raw = _recording_at_rate(srate)
    two, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1, 4])
    if producer == "pop_epoch":
        one, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1])
    elif producer == "pop_select":
        one = pop_select(two, trial=[1])
    else:
        extracted, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1])
        path = tmp_path / "one_epoch.set"
        pop_saveset(extracted, str(path))
        one = pop_loadset(str(path))

    assert one["trials"] == 1
    assert one["xmin"] == 0.0
    assert one["times"][0] == 0.0
    assert one["data"].ndim == 2
    np.testing.assert_array_equal(eeg_epochtimes(one), two["times"])

    ref = pop_rmbase(two, timerange=window)
    actual = pop_rmbase(one, timerange=window)
    np.testing.assert_array_equal(actual["data"], ref["data"][:, :, 0])


def test_single_epoch_post_event_start_and_combined_select_crop():
    raw = pop_loadset(str(SAMPLE_DATASET_PATH))
    two_post, _ = pop_epoch(raw, ["square"], [0.0625, 0.5], eventindices=[1, 4])
    one_post, _ = pop_epoch(raw, ["square"], [0.0625, 0.5], eventindices=[1])
    np.testing.assert_array_equal(
        pop_rmbase(one_post, [100, 300])["data"],
        pop_rmbase(two_post, [100, 300])["data"][:, :, 0],
    )

    two_full, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1, 4])
    two_cropped = pop_select(two_full, time=[-0.125, 0.375])
    one_cropped = pop_select(two_full, time=[-0.125, 0.375], trial=[1])
    np.testing.assert_array_equal(eeg_epochtimes(one_cropped), two_cropped["times"])
    np.testing.assert_array_equal(
        pop_rmbase(one_cropped, [-100, 0])["data"],
        pop_rmbase(two_cropped, [-100, 0])["data"][:, :, 0],
    )


def test_single_epoch_errors_pointrange_and_logged_messages(caplog):
    raw = pop_loadset(str(SAMPLE_DATASET_PATH))
    assert "oneepoch" not in raw.get("etc", {})
    assert eeg_epochtimes(raw).size == 0

    two, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1, 4])
    assert "oneepoch" not in two.get("etc", {})
    np.testing.assert_array_equal(eeg_epochtimes(two), two["times"])

    one, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1])
    for bad_window in ([-300, 0], [100, 600], [1, 5]):
        with pytest.raises(ValueError, match="Bad time range"):
            pop_rmbase(one, bad_window)

    by_points = pop_rmbase(one, pointrange=range(10, 21))
    ref_points = pop_rmbase(two, pointrange=range(10, 21))
    np.testing.assert_array_equal(by_points["data"], ref_points["data"][:, :, 0])

    with caplog.at_level(logging.INFO, logger="eegprep.functions.popfunc.pop_rmbase"):
        pop_rmbase(one, [-200, 0])
    assert "one epoch, baseline -200 to 0 ms relative to the event (points 8 to 33)" in caplog.text

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep.functions.popfunc.pop_rmbase"):
        pop_rmbase(raw, [100, 300])
    assert "continuous data, baseline 100 to 300 ms counted from the first sample (points 14 to 39)" in caplog.text


def test_single_epoch_invalidation_and_survival_cases():
    raw = pop_loadset(str(SAMPLE_DATASET_PATH))
    one, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1])
    pnts = int(one["pnts"])

    # Survives channel removal and is overwritten by a new pop_epoch
    fewer_chans = pop_select(one, nochannel=["FPz"])
    np.testing.assert_array_equal(eeg_epochtimes(fewer_chans), eeg_epochtimes(one))
    re_epoched, _ = pop_epoch(raw, ["square"], [-0.125, 0.5], eventindices=[1])
    assert re_epoched["etc"]["oneepoch"]["xmin"] == -0.125

    # Resample with and without events
    no_events = copy.deepcopy(one)
    no_events["event"] = []
    resampled_back = pop_resample(pop_resample(one, 64), 128)
    resampled_no_events = pop_resample(pop_resample(no_events, 64), 128)

    # Manual crop and return to multiple epochs
    manual_crop = copy.deepcopy(one)
    manual_crop["data"] = manual_crop["data"][:, :64]
    manual_crop = eeg_checkset(manual_crop)

    restacked = copy.deepcopy(one)
    restacked["data"] = np.stack([one["data"], one["data"]], axis=2)
    restacked["trials"] = 2
    restacked = eeg_checkset(restacked)
    assert "oneepoch" not in restacked["etc"]

    added_boundary = copy.deepcopy(one)
    added_boundary["event"] = [{"type": "boundary", "latency": 10.5, "duration": 1.0}]
    assert eeg_epochtimes(added_boundary).size == 0
    added_boundary = eeg_checkset(added_boundary)

    merged = pop_mergeset([one, one], [1, 2], gui=False)
    merged_cut_select = pop_select(merged, point=[1, pnts])
    merged_cut_eegrej = eeg_eegrej(merged, [[pnts + 1, 2 * pnts]])

    invalidated = [
        pop_select(one, point=[1, 64]),
        resampled_back,
        resampled_no_events,
        merged,
        merged_cut_select,
        merged_cut_eegrej,
        eeg_eegrej(one, [[10, 20]]),
        added_boundary,
        manual_crop,
    ]
    for dataset in invalidated:
        assert "oneepoch" not in dataset.get("etc", {})
        assert eeg_epochtimes(dataset).size == 0
        plain = copy.deepcopy(dataset)
        plain["etc"] = {}
        np.testing.assert_array_equal(
            pop_rmbase(dataset, [100, 300])["data"],
            pop_rmbase(plain, [100, 300])["data"],
        )


def test_single_epoch_dialog_spec_and_gui_execution():
    raw = pop_loadset(str(SAMPLE_DATASET_PATH))
    one, _ = pop_epoch(raw, ["square"], [-0.25, 0.5], eventindices=[1])
    post, _ = pop_epoch(raw, ["square"], [0.0625, 0.5], eventindices=[1])

    spec_one = pop_rmbase_dialog_spec(one)
    tags_one = {c.tag: c for c in spec_one.controls if c.tag}
    assert tags_one["timerange"].value == "-250 0"
    assert "pointrange" in tags_one

    spec_post = pop_rmbase_dialog_spec(post)
    tags_post = {c.tag: c for c in spec_post.controls if c.tag}
    assert tags_post["timerange"].value == "[ ]"

    spec_cont = pop_rmbase_dialog_spec(raw)
    assert all(c.tag not in {"timerange", "pointrange"} for c in spec_cont.controls)
    assert any("Removing the mean of each data channel" in c.string for c in spec_cont.controls)

    renderer = types.SimpleNamespace(
        run=lambda _spec, initial_values=None: {"timerange": "", "pointrange": "", "chantypes": "", "channels": ""}
    )
    out_gui, com_gui = pop_rmbase(one, gui=True, renderer=renderer, return_com=True)
    out_whole = pop_rmbase(one, [])
    np.testing.assert_array_equal(out_gui["data"], out_whole["data"])
    assert com_gui == "EEG = pop_rmbase( EEG, [-250 492.1875] ,[]);"


def _two_cue_epochs(eeg):
    eeg = copy.deepcopy(eeg)
    eeg["event"] = [dict(type="cue", latency=t, duration=0.0) for t in (257.0, 769.0)]
    eeg["urevent"] = []
    two, _ = pop_epoch(eeg, ["cue"], [-0.25, 0.5])
    return two


def test_pop_rmbase_one_sample_baseline_across_epochs():
    two = _two_cue_epochs(pop_loadset(str(SAMPLE_DATASET_PATH)))
    one = pop_select(two, trial=[1])
    expected = two["data"] - two["data"][:, 32:33, :]

    for arguments in (dict(timerange=[-3, 3]), dict(pointrange=[33])):
        out = pop_rmbase(two, **arguments)
        np.testing.assert_array_equal(out["data"], expected)
        assert not out["data"][:, 32, :].any()
        np.testing.assert_array_equal(pop_rmbase(one, **arguments)["data"], expected[:, :, 0])


@unittest.skipIf(os.getenv("EEGPREP_SKIP_MATLAB") == "1", "MATLAB not available")
class TestPopRmbaseParity(unittest.TestCase):
    def setUp(self):
        try:
            self.eeglab = get_eeglab("MAT")
        except Exception as exc:
            self.skipTest(f"MATLAB not available: {exc}")
        self.eeg = pop_loadset(SAMPLE_DATASET_PATH)

    def test_parity_chanlist_subset(self):
        pointrange = list(range(1, 31))
        chanlist = [1, 2, 3]

        py_eeg = pop_rmbase(copy.deepcopy(self.eeg), pointrange=pointrange, chanlist=chanlist)
        ml_eeg = self.eeglab.pop_rmbase(copy.deepcopy(self.eeg), [], pointrange, chanlist)

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-6, rtol=1e-6)

    def test_parity_one_sample_baseline_continuous_without_text_events(self):
        no_events = copy.deepcopy(self.eeg)
        no_events["event"] = []
        no_events["urevent"] = []
        numeric = copy.deepcopy(self.eeg)
        for event in numeric["event"]:
            event["type"] = 7

        for dataset in (no_events, numeric):
            for arguments in (([], [33]), ([250, 250],)):
                py_eeg = pop_rmbase(copy.deepcopy(dataset), *arguments)
                ml_eeg = self.eeglab.pop_rmbase(copy.deepcopy(dataset), *arguments)

                self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
                np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-6, rtol=1e-6)

    def test_parity_continuous_boundary_partial_pointrange(self):
        eeg = create_test_eeg(n_channels=2, n_samples=100, srate=100.0, n_trials=1)
        eeg["data"] = np.vstack([np.arange(100, dtype=float), np.arange(100, dtype=float) + 100.0])
        pointrange = list(range(1, 31))

        for latencies in ((50.5,), (0.5,), (100.5,), (0.5, 100.5)):
            with self.subTest(latencies=latencies):
                eeg["event"] = [{"type": "boundary", "latency": t} for t in latencies]
                py_eeg = pop_rmbase(copy.deepcopy(eeg), pointrange=pointrange)
                ml_eeg = self.eeglab.pop_rmbase(copy.deepcopy(eeg), [], pointrange, [])

                self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
                np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-6, rtol=1e-6)

    def test_parity_single_epoch_file_roundtrip_with_matlab(self):
        two, _ = pop_epoch(self.eeg, ["square"], [-0.25, 0.5], eventindices=[1, 4])
        one, _ = pop_epoch(self.eeg, ["square"], [-0.25, 0.5], eventindices=[1])
        ml_two = self.eeglab.pop_rmbase(copy.deepcopy(two), [-200, 0])

        with tempfile.TemporaryDirectory() as tmpdir:
            py_saved = os.path.join(tmpdir, "py_one.set")
            ml_saved = os.path.join(tmpdir, "ml_one.set")
            ml_two_saved = os.path.join(tmpdir, "ml_two.set")
            pop_saveset(one, py_saved, savemode="twofiles")
            ml_loaded = self.eeglab.pop_loadset("filename", "py_one.set", "filepath", tmpdir)
            self.eeglab.pop_saveset(ml_loaded, "filename", "ml_one.set", "filepath", tmpdir, "savemode", "twofiles")
            self.eeglab.pop_saveset(ml_two, "filename", "ml_two.set", "filepath", tmpdir, "savemode", "twofiles")
            py_reloaded = pop_loadset(ml_saved)
            ml_two_reloaded = pop_loadset(ml_two_saved)

        self.assertEqual(int(ml_loaded["trials"]), 1)
        self.assertEqual(float(ml_loaded["xmin"]), 0.0)
        self.assertIn("oneepoch", ml_loaded["etc"])
        np.testing.assert_array_equal(eeg_epochtimes(py_reloaded), two["times"])
        py_rmbase = pop_rmbase(py_reloaded, [-200, 0])
        np.testing.assert_array_equal(py_rmbase["data"], ml_two_reloaded["data"][:, :, 0])
        np.testing.assert_array_equal(py_rmbase["data"], ml_two["data"][:, :, 0].astype(np.float32))

    def test_parity_one_sample_baseline_across_epochs(self):
        two = _two_cue_epochs(self.eeg)

        for arguments in (([-3, 3],), ([], [33])):
            py_eeg = pop_rmbase(copy.deepcopy(two), *arguments)
            ml_eeg = self.eeglab.pop_rmbase(copy.deepcopy(two), *arguments)

            self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
            np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-6, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
