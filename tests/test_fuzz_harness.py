"""Harness tests for differential fuzzing. MATLAB is not required."""

from __future__ import annotations

from datetime import date
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.io

from eegprep.functions.adminfunc.eeglabcompat import MatlabWrapper
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase
from eegprep.functions.popfunc.pop_select import pop_select
from tests.fixtures import create_test_eeg
from eegprep.plugins.clean_rawdata.asr_calibrate import ASRCalibrationError
from eegprep.plugins.clean_rawdata.clean_asr import clean_asr
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import pop_clean_rawdata
from eegprep.plugins.clean_rawdata.private.windows import matlab_window_offsets
from tests.fuzz.harness import (
    EEGSpec,
    FuzzCase,
    Outcome,
    PythonBackend,
    SideResult,
    Tolerance,
    compare_data,
    data_sha256,
    default_sanity,
    dispatch_matlab,
    dispatch_python,
    draw_cases,
    evaluate_case,
    freeze_params,
    judge,
    load_tolerances,
    materialize_eeg,
    nightly_seed,
    run_repro,
    run_session,
    write_repro,
    side_from_call,
    side_from_eeg,
    side_from_error,
    thaw_params,
    tolerance_for,
    _InputObserver,
    _caught_evidence,
    _clean_options,
    _seen_input,
)
from tests.fuzz.issues import (
    FUNCTION_ROWS,
    DASHBOARD_MARKER,
    GithubIssueTracker,
    MemoryIssueTracker,
    OpenIssue,
    SIGNATURE_MARKER,
    publish_findings,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _spec(n_channels: int = 1) -> EEGSpec:
    return EEGSpec(tuple(range(n_channels)), 0, 8, 1, -1, 0, 0)


def _reref_case(n_channels: int = 1, *, sanity: bool = False) -> FuzzCase:
    return FuzzCase(
        "pop_reref",
        _spec(n_channels),
        freeze_params({"ref": (), "keepref": "off", "exclude": ()}),
        sanity=sanity,
    )


def _ones(case: FuzzCase) -> dict:
    n_channels = len(case.spec.channels)
    return {"data": np.ones((n_channels, 8), dtype=float), "srate": 128.0}


class _Backend:
    def __init__(self, fn):
        self.fn = fn

    def run(self, case, eeg):
        try:
            data = np.asarray(self.fn(case, eeg), dtype=float)
            return SideResult(True, data, float(eeg["srate"]), None, None)
        except Exception as exc:
            return side_from_error(exc)


class _CallBackend:
    def __init__(self, fn):
        self.fn = fn

    def run(self, case, eeg):
        try:
            return side_from_call(self.fn(case, eeg))
        except Exception as exc:
            return side_from_error(exc)


def _identity(case, eeg):
    del case
    return np.array(eeg["data"], dtype=float, copy=True)


def _diverge_over_two_channels(case, eeg):
    data = np.array(eeg["data"], dtype=float, copy=True)
    if len(case.spec.channels) > 2:
        data += 5
    return data


def _counts():
    return {name: {"examples": 4, "divergences": 0} for name in FUNCTION_ROWS}


def _finding(function: str, max_abs: float) -> Outcome:
    case = _reref_case()
    case = FuzzCase(function, case.spec, case.params)
    outcome = Outcome(case, True, True, "numeric", max_abs, max_abs, "detail")
    outcome.repro_command = f"uv run python -m tests.fuzz reproduce repros/{outcome.signature}.json"
    outcome.confirmed = True
    return outcome


def test_nightly_seed_is_utc_date():
    assert nightly_seed(date(2026, 10, 12)) == 20261012


def test_tolerance_file_is_marked_human_owned():
    text = (REPO_ROOT / "tests" / "fuzz" / "tolerances.toml").read_text()
    agents = (REPO_ROOT / "AGENTS.md").read_text()
    assert "Tolerances are changed only by reviewed human pull requests." in text
    assert "Agents must not loosen" in text
    assert "tests/fuzz/tolerances.toml" in agents
    assert "Agents must not loosen" in agents


def test_compare_respects_tolerance_shape_and_nan_mask():
    tolerance = Tolerance(1e-6, 1e-6)
    oracle = np.array([[1.0, 2.0]])
    matched = compare_data(oracle + 1e-9, oracle, 128.0, 128.0, tolerance)
    assert matched[0] is False

    diverged, error_class, max_abs, _max_rel, _detail = compare_data(oracle + 1e-2, oracle, 128.0, 128.0, tolerance)
    assert diverged is True
    assert error_class == "numeric"
    assert max_abs == pytest.approx(1e-2)

    diverged, error_class, *_rest = compare_data(np.zeros((1, 3)), np.zeros((1, 4)), 1.0, 1.0, tolerance)
    assert diverged is True
    assert error_class == "shape"

    nan_oracle = np.array([[1.0, np.nan]])
    nan_python = np.array([[1.0, 1.0]])
    diverged, error_class, *_rest = compare_data(nan_python, nan_oracle, 1.0, 1.0, tolerance)
    assert error_class == "nan-mask"

    both = judge(
        side_from_error(ValueError("no")),
        side_from_error(ValueError("no")),
        tolerance,
        _reref_case(),
        "abc",
    )
    assert both.diverged is False
    assert both.both_ok is False

    message = "Filter order too low. Minimum required filter order is 212."
    same_text = judge(
        side_from_error(ValueError(message)),
        side_from_error(RuntimeError(message)),
        tolerance,
        _reref_case(),
        "abc",
    )
    assert same_text.diverged is False
    assert same_text.error_class == "both-error"

    different_text = judge(
        side_from_error(ValueError("ff must be non-decreasing.")),
        side_from_error(RuntimeError("Index in position 1 is invalid.")),
        tolerance,
        _reref_case(),
        "abc",
    )
    assert different_text.diverged is True

    yulewalk = judge(
        SideResult(True, np.ones((1, 4)), 32.0, None, None),
        side_from_error(
            RuntimeError(
                "The yulewalk() function was not found and there is no pre-computed spectral filter "
                "for your sampling rate."
            )
        ),
        tolerance,
        _reref_case(),
        "abc",
    )
    assert yulewalk.diverged is False
    assert yulewalk.error_class == "oracle-infrastructure"

    index_error = judge(
        SideResult(True, np.ones((1, 4)), 32.0, None, None),
        side_from_error(RuntimeError("Index in position 1 is invalid.")),
        tolerance,
        _reref_case(),
        "abc",
    )
    assert index_error.diverged is True


def test_compare_data_scales_relative_error_by_the_oracle_rms():
    """A flat-channel residue is not a relative error of 1 against a normal recording."""
    level = 30.0 * np.sqrt(4.0 / 3.0)
    oracle = np.vstack([np.geomspace(1e-17, 1e-13, 256), np.full((3, 256), level)])
    rms = float(np.sqrt(np.mean(np.square(oracle))))
    assert rms == pytest.approx(30.0)
    python = np.array(oracle, copy=True)
    python[0] = 0.0
    tolerance = Tolerance(0.0, 1e-6)
    diverged, error_class, max_abs, max_rel, _detail = compare_data(python, oracle, 128.0, 128.0, tolerance)
    assert diverged is False
    assert error_class == "match"
    assert max_abs == pytest.approx(1e-13, rel=1e-9, abs=0.0)
    assert max_rel == pytest.approx(max_abs / rms, rel=1e-9, abs=0.0)
    assert max_rel < 1e-6

    signal = np.full((2, 64), 30.0)
    shifted = np.array(signal, copy=True)
    shifted[1, 3] *= 1.0 + 1e-5
    diverged, error_class, max_abs, max_rel, _detail = compare_data(shifted, signal, 128.0, 128.0, tolerance)
    assert diverged is True
    assert error_class == "numeric"
    assert max_abs == pytest.approx(30.0 * 1e-5)
    assert max_rel == pytest.approx(1e-5)

    beside_inf = np.array([[30.0, np.inf]])
    moved = np.array([[30.0 * (1.0 + 1e-5), np.inf]])
    diverged, error_class, *_rest = compare_data(moved, beside_inf, 128.0, 128.0, tolerance)
    assert diverged is True
    assert error_class == "numeric"

    zeros = np.zeros((2, 4))
    diverged, error_class, max_abs, max_rel, _detail = compare_data(zeros, zeros, 1.0, 1.0, tolerance)
    assert diverged is False
    assert error_class == "match"
    assert max_abs == 0.0
    assert max_rel == 0.0
    bumped = np.array(zeros, copy=True)
    bumped[0, 1] = 1e-9
    diverged, error_class, max_abs, max_rel, _detail = compare_data(bumped, zeros, 1.0, 1.0, tolerance)
    assert diverged is True
    assert error_class == "numeric"
    assert max_abs == pytest.approx(1e-9)
    assert max_rel == pytest.approx(max_abs / 1e-300)
    within = compare_data(bumped, zeros, 1.0, 1.0, Tolerance(1e-6, 1e-6))
    assert within[0] is False
    assert within[1] == "match"


def test_numeric_repro_saves_compared_outputs(tmp_path):
    case = _reref_case(2)
    eeg = _ones(case)

    def plus(_case, dataset):
        return np.asarray(dataset["data"]) + 1.0

    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        _Backend(_identity),
        _Backend(plus),
        load_tolerances(),
    )
    assert outcome.diverged is True
    path = write_repro(tmp_path, outcome, 1, eeg)
    payload = json.loads(path.read_text())
    python_out = np.load(tmp_path / payload["python_output"])
    oracle_out = np.load(tmp_path / payload["oracle_output"])
    np.testing.assert_array_equal(np.load(path.with_suffix(".npy")), eeg["data"])
    np.testing.assert_array_equal(python_out, eeg["data"])
    np.testing.assert_array_equal(oracle_out, np.asarray(eeg["data"]) + 1.0)
    assert payload["python_output"] == f"{path.stem}.python.npy"
    assert payload["oracle_output"] == f"{path.stem}.oracle.npy"


def _matrix_reref(data: np.ndarray, ref: int) -> np.ndarray:
    """EEGLAB reref.m's ``refmatrix * data``, which spreads NaNs through explicit zeros."""
    refmatrix = np.eye(data.shape[0])
    refmatrix[:, ref] -= 1.0
    with np.errstate(invalid="ignore"):
        out = refmatrix @ np.asarray(data, dtype=np.float64)
    return np.delete(out, ref, axis=0)


def test_explicit_reref_zero_times_nan_is_not_a_divergence():
    case = FuzzCase(
        "pop_reref",
        EEGSpec(
            channels=tuple(range(11, 28)),
            start=512,
            length=1399,
            decimate=1,
            nan_channel=0,
            nan_start=1396,
            nan_length=3,
        ),
        freeze_params({"ref": (3,), "keepref": "off", "exclude": ()}),
    )
    eeg = materialize_eeg(case)
    python_data = np.asarray(dispatch_python(case, eeg)["data"])
    matrix = _matrix_reref(eeg["data"], 3)
    diverged, error_class, count, *_rest = compare_data(python_data, matrix, 128.0, 128.0, Tolerance(1e-6, 1e-6))
    assert diverged is True
    assert error_class == "nan-mask"
    assert count == 45
    # The .set file stores MATLAB's double refmatrix product as single. That
    # residual is larger than the pop_reref absolute tolerance.
    stored = matrix.astype(np.float32)
    finite = np.isfinite(matrix)
    assert np.max(np.abs(matrix[finite] - stored.astype(np.float64)[finite])) > 1e-6

    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(lambda _case, dataset: _matrix_reref(dataset["data"], 3).astype(np.float32)),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert outcome.error_class == "match"


def test_explicit_reref_numeric_error_still_diverges_when_nans_match():
    case = FuzzCase(
        "pop_reref",
        EEGSpec(channels=(0, 1, 2, 3), start=0, length=8, decimate=1, nan_channel=0, nan_start=1, nan_length=2),
        freeze_params({"ref": (3,), "keepref": "off", "exclude": ()}),
    )
    eeg = materialize_eeg(case)

    def shifted_oracle(_case, dataset):
        out = _matrix_reref(dataset["data"], 3)
        out[0, 0] += 1.0
        return out

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(shifted_oracle), load_tolerances())
    assert outcome.diverged is True


def _kept_reference_matrix(data: np.ndarray, refs: tuple[int, ...]) -> np.ndarray:
    refmatrix = np.eye(data.shape[0])
    refmatrix[:, list(refs)] -= 1.0 / len(refs)
    with np.errstate(invalid="ignore"):
        return refmatrix @ np.asarray(data, dtype=np.float64)


def test_keepref_on_two_reference_nan_spread_is_not_filed():
    """Issue #645 is the same refmatrix NaN spread, with both references kept."""
    case = FuzzCase(
        "pop_reref",
        EEGSpec(
            channels=tuple(range(10, 22)),
            start=20295,
            length=36,
            decimate=2,
            nan_channel=6,
            nan_start=28,
            nan_length=4,
            flat_channel=8,
        ),
        freeze_params({"exclude": (), "keepref": "on", "ref": (0, 5)}),
    )
    eeg = materialize_eeg(case)
    data = np.asarray(eeg["data"], dtype=np.float64)
    assert data.shape == (12, 36)
    assert float(eeg["srate"]) == 64.0
    assert np.all(data[8] == 0.0)
    python_data = np.asarray(dispatch_python(case, eeg)["data"])
    matrix = _kept_reference_matrix(data, (0, 5))
    diverged, error_class, count, rel, _detail = compare_data(python_data, matrix, 64.0, 64.0, Tolerance(1e-6, 1e-6))
    assert diverged is True
    assert error_class == "nan-mask"
    assert count == 44.0
    assert rel == 0.0

    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(lambda _case, dataset: _kept_reference_matrix(dataset["data"], (0, 5))),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert outcome.error_class == "match"

    def shifted(_case, dataset):
        out = _kept_reference_matrix(dataset["data"], (0, 5))
        out = np.array(out, copy=True)
        out[1, 0] += 1.0
        return out

    filed = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(shifted), load_tolerances())
    assert filed.diverged is True


def _asr_case(*, length: int, start: int) -> FuzzCase:
    return FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(11)), start, length, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )


def _asr_all_data(dataset):
    return clean_asr(dataset, cutoff=5.0, ref_maxbadchannels="off")["data"]


def test_clean_asr_short_fit_crash_is_not_a_divergence():
    """Three windows round to width 0, so calibration uses every sample."""
    case = _asr_case(length=256, start=8)
    eeg = materialize_eeg(case)
    windowed = np.asarray(dispatch_python(case, eeg)["data"])
    fallback = np.asarray(_asr_all_data(eeg))
    diverged, error_class, *_rest = compare_data(windowed, fallback, 128.0, 128.0, Tolerance(0.0, 1e-6))
    assert diverged is False
    assert error_class == "match"

    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(lambda _case, dataset: np.asarray(_asr_all_data(dataset), dtype=np.float32)),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert outcome.error_class == "match"


def test_clean_asr_short_recording_numeric_error_still_diverges():
    case = _asr_case(length=256, start=8)
    eeg = materialize_eeg(case)

    def zeros(_case, dataset):
        return np.zeros_like(np.asarray(_asr_all_data(dataset)))

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(zeros), load_tolerances())
    assert outcome.diverged is True


_ISSUE_526_SHA256 = "5f90669b03649cfc1fbd82a6cdabd4cda1b3dc43d7adb22db5bbaba07fd19569"


def _issue_526_case(*, entry: str = "clean_rawdata", length: int = 89, start: int = 49, channels=tuple(range(10, 31))):
    return FuzzCase(
        "clean_asr",
        EEGSpec(channels, start, length, 1, -1, 0, 0),
        freeze_params({"entry": entry, "cutoff": 5.0, "ref_maxbadchannels": "off", "window_len": None}),
    )


def test_two_window_clean_rawdata_returning_the_input_is_not_a_divergence():
    """89 samples at 128 Hz are two RMS windows. Both sides leave that input."""
    case = _issue_526_case()
    eeg = materialize_eeg(case)
    original = np.asarray(eeg["data"], dtype=np.float64)
    assert data_sha256(original) == _ISSUE_526_SHA256
    with pytest.raises(ASRCalibrationError, match="fit width"):
        clean_asr(copy.deepcopy(eeg), cutoff=5.0, ref_maxbadchannels="off")
    popped = np.asarray(dispatch_python(case, eeg)["data"])
    np.testing.assert_array_equal(popped, original)

    def unchanged(_case, dataset):
        return np.array(dataset["data"], dtype=np.float64, copy=True)

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is False
    assert outcome.error_class == "match"


def test_two_window_clean_rawdata_shifted_oracle_still_diverges():
    case = _issue_526_case()
    eeg = materialize_eeg(case)

    def shifted(_case, dataset):
        out = np.array(dataset["data"], dtype=np.float64, copy=True)
        out[0, 0] += 1.0
        return out

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(shifted), load_tolerances())
    assert outcome.diverged is True


def test_two_window_clean_rawdata_wrong_python_result_still_diverges():
    case = _issue_526_case()
    eeg = materialize_eeg(case)

    class _Zeros:
        def run(self, _case, dataset):
            return SideResult(
                True, np.zeros_like(np.asarray(dataset["data"], dtype=float)), float(dataset["srate"]), None, None
            )

    def unchanged(_case, dataset):
        return np.array(dataset["data"], dtype=np.float64, copy=True)

    outcome = evaluate_case(case, lambda _case: eeg, _Zeros(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is True


def test_long_clean_rawdata_returning_the_input_still_diverges():
    case = _issue_526_case(length=1024, start=0, channels=tuple(range(11)))
    eeg = materialize_eeg(case)

    def unchanged(_case, dataset):
        return np.array(dataset["data"], dtype=np.float64, copy=True)

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is True


def test_two_window_direct_clean_asr_returning_the_input_still_diverges():
    case = _issue_526_case(entry="clean_asr")
    eeg = materialize_eeg(case)

    def unchanged(_case, dataset):
        return np.array(dataset["data"], dtype=np.float64, copy=True)

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is True


def test_very_short_reference_off_index_error_is_not_a_divergence():
    case = FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(24)), 90, 62, 2, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": "off", "window_len": None}),
    )
    eeg = materialize_eeg(case)

    def index_error(_case, _dataset):
        raise RuntimeError("Index in position 1 is invalid. Array indices must be positive integers or logical values.")

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(index_error), load_tolerances())
    assert outcome.diverged is False
    assert outcome.error_class == "match"


def test_low_rate_clean_rawdata_returning_the_input_is_not_a_divergence():
    case = FuzzCase(
        "clean_asr",
        EEGSpec((0,), 0, 256, 4, -1, 0, 0),
        freeze_params({"entry": "clean_rawdata", "cutoff": 5.0, "ref_maxbadchannels": "off", "window_len": None}),
    )
    eeg = materialize_eeg(case)
    original = np.asarray(eeg["data"], dtype=np.float64)

    def unchanged(_case, dataset):
        return np.asarray(dataset["data"], dtype=np.float32)

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is False
    assert outcome.error_class == "match"
    assert np.array_equal(np.asarray(dispatch_python(case, eeg)["data"]), original)


def test_long_reference_off_index_error_still_diverges():
    case = FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(11)), 0, 1024, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": "off", "window_len": None}),
    )
    eeg = materialize_eeg(case)

    def index_error(_case, _dataset):
        raise RuntimeError("Index in position 1 is invalid. Array indices must be positive integers or logical values.")

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(index_error), load_tolerances())
    assert outcome.diverged is True


def test_low_rate_clean_rawdata_error_still_diverges():
    case = FuzzCase(
        "clean_asr",
        EEGSpec((0,), 0, 256, 4, -1, 0, 0),
        freeze_params({"entry": "clean_rawdata", "cutoff": 5.0, "ref_maxbadchannels": "off", "window_len": None}),
    )
    eeg = materialize_eeg(case)

    class _Raise:
        def run(self, _case, _eeg):
            return side_from_error(ValueError("ff must be non-decreasing."))

    def unchanged(_case, dataset):
        return np.asarray(dataset["data"], dtype=np.float32)

    outcome = evaluate_case(case, lambda _case: eeg, _Raise(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is True


def test_clean_asr_long_recording_all_data_oracle_still_diverges():
    """1024 samples are 21 windows. The width grid fits, so all-data is not the calibration."""
    case = _asr_case(length=1024, start=0)
    eeg = materialize_eeg(case)
    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(lambda _case, dataset: _asr_all_data(dataset)),
        load_tolerances(),
    )
    assert outcome.diverged is True


def test_materialize_crops_decimates_and_injects_nans():
    case = FuzzCase(
        "pop_reref",
        EEGSpec(channels=(1, 3), start=4, length=5, decimate=2, nan_channel=0, nan_start=1, nan_length=2),
        freeze_params({"ref": (), "keepref": "off", "exclude": ()}),
    )
    eeg = materialize_eeg(case)
    source = np.asarray(pop_loadset(str(REPO_ROOT / "sample_data" / "eeglab_data.set"))["data"])
    expected = np.array(source[np.ix_([1, 3], np.arange(4, 14, 2))], dtype=float)
    expected[0, 1:3] = np.nan
    assert eeg["data"].shape == (2, 5)
    assert eeg["srate"] == 64.0
    assert eeg["nbchan"] == 2
    assert eeg["pnts"] == 5
    assert eeg["event"].size == 0
    np.testing.assert_allclose(eeg["data"], expected, equal_nan=True)
    assert len(data_sha256(eeg["data"])) == 64


def _nightly_case(function: str, spec: dict, params: dict) -> FuzzCase:
    return FuzzCase(
        function,
        EEGSpec(
            channels=tuple(spec["channels"]),
            start=spec["start"],
            length=spec["length"],
            decimate=spec["decimate"],
            nan_channel=spec["nan_channel"],
            nan_start=spec["nan_start"],
            nan_length=spec["nan_length"],
        ),
        freeze_params(params),
    )


def _channels(count: int) -> list[int]:
    return list(range(count))


_REREF_2E5 = _nightly_case(
    "pop_reref",
    {
        "channels": _channels(23),
        "start": 2797,
        "length": 256,
        "decimate": 1,
        "nan_channel": -1,
        "nan_start": 0,
        "nan_length": 0,
    },
    {"exclude": [], "keepref": "off", "ref": []},
)
_REREF_1E5 = _nightly_case(
    "pop_reref",
    {
        "channels": _channels(20),
        "start": 769,
        "length": 256,
        "decimate": 1,
        "nan_channel": -1,
        "nan_start": 0,
        "nan_length": 0,
    },
    {"exclude": [], "keepref": "off", "ref": []},
)
_MINPHASE_NAN = _nightly_case(
    "pop_eegfiltnew",
    {
        "channels": _channels(25),
        "start": 9325,
        "length": 421,
        "decimate": 1,
        "nan_channel": 24,
        "nan_start": 42,
        "nan_length": 4,
    },
    {
        "filtorder": 60,
        "hicutoff": None,
        "locutoff": 7,
        "minphase": True,
        "revfilt": False,
        "usefftfilt": True,
    },
)
_ONE_WINDOW_ASR = _nightly_case(
    "clean_asr",
    {
        "channels": _channels(27),
        "start": 2797,
        "length": 71,
        "decimate": 1,
        "nan_channel": -1,
        "nan_start": 0,
        "nan_length": 0,
    },
    {"cutoff": 5.0, "entry": "clean_asr", "ref_maxbadchannels": 0.2, "window_len": None},
)
_REFERENCE_DATA_ERROR = (
    "No enough reference data, call the function from the command line and "
    "try changing the 'BurstCriterionRefTolerances' parameters"
)


@pytest.mark.parametrize("case", [_REREF_2E5, _REREF_1E5])
def test_average_reref_survey_compares_the_float64_product(case):
    """A float32 crop stays within the float64 survey tolerance.

    The nightly survey compares float64 with EEGLAB. Average reference of
    the same crop stored as float32 used to miss that float64 result by
    about 1e-5. The float64 sum, cast once to float32, stays inside the
    approved pop_reref tolerance.
    """
    eeg = materialize_eeg(case)
    assert eeg["data"].dtype == np.float64
    wide = np.asarray(dispatch_python(case, eeg)["data"], dtype=np.float64)
    narrow_eeg = dispatch_python(case, {**eeg, "data": np.asarray(eeg["data"], dtype=np.float32)})
    assert np.asarray(narrow_eeg["data"]).dtype == np.float32
    narrow = np.asarray(narrow_eeg["data"], dtype=np.float64)
    tolerance = load_tolerances()["pop_reref"]
    diverged, _, _max_abs, _, detail = compare_data(narrow, wide, 128.0, 128.0, tolerance)
    assert diverged is False, detail
    assert compare_data(wide, wide, 128.0, 128.0, tolerance)[0] is False


def test_minphase_fftfilt_nan_stays_in_one_block():
    """Order-60 causal fftfilt uses a 256-point block, so 196 of 421 samples are NaN."""
    eeg = materialize_eeg(_MINPHASE_NAN)
    out = np.asarray(dispatch_python(_MINPHASE_NAN, eeg)["data"])
    bad = ~np.isfinite(out)
    assert int(bad.sum()) == 196
    assert int(bad[24].sum()) == 196
    assert int(bad[:24].sum()) == 0
    assert int(np.flatnonzero(bad[24])[-1]) == 195
    params = thaw_params(_MINPHASE_NAN.params)
    params["usefftfilt"] = False
    time_case = FuzzCase(_MINPHASE_NAN.function, _MINPHASE_NAN.spec, freeze_params(params))
    time = np.asarray(dispatch_python(time_case, eeg)["data"])
    np.testing.assert_allclose(out[0], time[0], atol=1e-8, rtol=1e-8)


def _reference_shorter_than_one_rms_window():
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


def test_short_selected_reference_is_the_same_failure_as_eeglab():
    """Line 191 is both sides failing. It is not an oracle-only asr_calibrate finding."""
    eeg = _reference_shorter_than_one_rms_window()
    case = FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(4)), 0, 1024, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )

    def oracle_error(_case, _dataset):
        raise RuntimeError(_REFERENCE_DATA_ERROR)

    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(oracle_error),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert outcome.error_class == "both-error"
    assert outcome.cause == "both-error"
    assert "Not enough calibration data" in outcome.detail
    assert "needs 64" in outcome.detail
    assert "No enough reference data" in outcome.detail


def test_one_rms_window_is_the_same_failure_as_eeglab():
    eeg = materialize_eeg(_ONE_WINDOW_ASR)

    def oracle_error(_case, _dataset):
        raise RuntimeError(_REFERENCE_DATA_ERROR)

    outcome = evaluate_case(
        _ONE_WINDOW_ASR,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(oracle_error),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert outcome.error_class == "both-error"
    assert "Fewer than 2 calibration windows" in outcome.detail
    assert "got 1" in outcome.detail
    assert "71 samples" in outcome.detail
    assert "window length 64" in outcome.detail
    assert "No enough reference data" in outcome.detail


def _zero_trial_recording():
    return {
        "data": np.ones((20, 600), dtype=np.float64),
        "nbchan": 20,
        "pnts": 600,
        "trials": 1,
        "srate": 200.0,
        "xmin": 0.0,
        "xmax": 599 / 200,
        "event": [{"type": "65", "latency": 10.0}],
    }


def _zero_trial_pipeline():
    epoch = freeze_params({"types": ["65"], "lim": [-1.0, 2.0]})
    select = freeze_params({"trial": [1, 2, 3], "sorttrial": "on"})
    return FuzzCase(
        "pipeline",
        EEGSpec(tuple(range(20)), 0, 600, 1, -1, 0, 0),
        freeze_params({}),
        pipeline=(("pop_epoch", epoch), ("pop_select", select)),
    )


def test_zero_trial_epoch_stops_the_pipeline():
    called = []

    def oracle(case, dataset):
        called.append(case.function)
        return dispatch_python(case, dataset)

    outcome = evaluate_case(
        _zero_trial_pipeline(),
        lambda _case: _zero_trial_recording(),
        PythonBackend(),
        _CallBackend(oracle),
        load_tolerances(),
    )
    assert called == ["pop_epoch"]
    assert outcome.diverged is False
    assert outcome.error_class == "match"
    assert outcome.detail == "pop_epoch: 0 trials"


@pytest.mark.parametrize(
    ("mutate", "error_class", "detail"),
    [
        ("trials", "pop_epoch:meta", "trials 0 != 1"),
        ("pnts", "pop_epoch:meta", "pnts 600 != 10"),
        ("event", "pop_epoch:event-count", "event count 0 != 1"),
        ("shape", "pop_epoch:shape", "shape (20, 600, 0) != (20, 600, 1)"),
    ],
)
def test_zero_trial_epoch_disagreement_stays_on_pop_epoch(mutate, error_class, detail):
    called = []

    def oracle(case, dataset):
        called.append(case.function)
        output = dispatch_python(case, dataset)
        eeg = copy.deepcopy(output[0] if isinstance(output, tuple) else output)
        if mutate == "trials":
            eeg["trials"] = 1
        elif mutate == "pnts":
            eeg["pnts"] = 10
        elif mutate == "event":
            eeg["event"] = [{"type": "65", "latency": 1.0, "epoch": 1}]
        else:
            eeg["data"] = np.zeros((20, 600, 1), dtype=np.float64)
            eeg["trials"] = 1
        return eeg

    outcome = evaluate_case(
        _zero_trial_pipeline(),
        lambda _case: _zero_trial_recording(),
        PythonBackend(),
        _CallBackend(oracle),
        load_tolerances(),
    )
    assert called == ["pop_epoch"]
    assert outcome.diverged is True
    assert outcome.error_class == error_class
    assert detail in outcome.detail


def _scalar_valuelim_eeg():
    eeg = create_test_eeg(n_channels=29, n_samples=200, srate=64.0)
    eeg["data"] = np.full((29, 200), 10.0)
    eeg["event"] = [
        {"type": "rt", "latency": 80.0},
        {"type": "rt", "latency": 140.0},
    ]
    return eeg


def _scalar_valuelim_case(valuelim, *, pipeline=False):
    params = freeze_params({"types": ["rt"], "lim": [-0.5, -0.1], "valuelim": valuelim})
    spec = EEGSpec(tuple(range(29)), 0, 200, 1, -1, 0, 0, srate_hz=64.0)
    if not pipeline:
        return FuzzCase("pop_epoch", spec, params)
    return FuzzCase(
        "pipeline",
        spec,
        freeze_params({}),
        pipeline=(
            ("pop_epoch", params),
            ("pop_select", freeze_params({"trial": [1], "sorttrial": "on"})),
        ),
    )


def _reject_every_epoch(_case, dataset):
    output = dispatch_python(_case, dataset)
    eeg = copy.deepcopy(output[0] if isinstance(output, tuple) else output)
    data = np.asarray(eeg["data"])
    eeg["data"] = np.zeros((data.shape[0], data.shape[1], 0), dtype=np.float64)
    eeg["pnts"] = data.shape[1]
    eeg["trials"] = 0
    return eeg


def test_scalar_valuelim_empty_oracle_is_not_filed():
    case = _scalar_valuelim_case([50.0])
    outcome = evaluate_case(
        case,
        lambda _case: _scalar_valuelim_eeg(),
        PythonBackend(),
        _CallBackend(_reject_every_epoch),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert outcome.error_class == "match"
    assert "symmetric bound" in outcome.detail

    shifted = _scalar_valuelim_case([50.0])

    def different_window(_case, dataset):
        eeg = _reject_every_epoch(_case, dataset)
        eeg["data"] = np.zeros((eeg["data"].shape[0], eeg["pnts"] + 1, 0), dtype=np.float64)
        eeg["pnts"] += 1
        return eeg

    filed = evaluate_case(
        shifted,
        lambda _case: _scalar_valuelim_eeg(),
        PythonBackend(),
        _CallBackend(different_window),
        load_tolerances(),
    )
    assert filed.diverged is True
    assert filed.error_class == "shape"

    interval = evaluate_case(
        _scalar_valuelim_case([-50.0, 50.0]),
        lambda _case: _scalar_valuelim_eeg(),
        PythonBackend(),
        _CallBackend(_reject_every_epoch),
        load_tolerances(),
    )
    assert interval.diverged is True
    assert interval.error_class == "shape"

    def outside_bound(_case, dataset):
        output = dispatch_python(_case, dataset)
        eeg = copy.deepcopy(output[0] if isinstance(output, tuple) else output)
        eeg["data"] = np.full(np.asarray(eeg["data"]).shape, 60.0)
        return eeg

    outlier = evaluate_case(
        _scalar_valuelim_case([50.0]),
        lambda _case: _scalar_valuelim_eeg(),
        _CallBackend(outside_bound),
        _CallBackend(_reject_every_epoch),
        load_tolerances(),
    )
    assert outlier.diverged is True
    assert outlier.error_class == "shape"


def test_pipeline_scalar_valuelim_continues_from_python():
    seen = []

    class _Oracle:
        def run_raw(self, step, dataset):
            if step.function != "pop_epoch":
                seen.append((int(dataset["trials"]), np.asarray(dataset["data"]).shape))
                return dispatch_python(step, dataset)
            return _reject_every_epoch(step, dataset)

    outcome = evaluate_case(
        _scalar_valuelim_case([50.0], pipeline=True),
        lambda _case: _scalar_valuelim_eeg(),
        PythonBackend(),
        _Oracle(),
        load_tolerances(),
    )
    assert outcome.diverged is False
    assert seen[0][0] == 2
    assert seen[0][1][:2] == (29, 26)


def test_duplicate_trial_order_is_not_filed():
    eeg = create_test_eeg(n_channels=1, n_samples=4, srate=100.0, n_trials=5)
    data = np.zeros((1, 4, 5))
    for trial in range(5):
        data[0, :, trial] = trial + 1
    eeg["data"] = data
    case = FuzzCase(
        "pop_select",
        EEGSpec((0,), 0, 5, 1, -1, 0, 0),
        freeze_params({"trial": [5, 4, 3, 2, 1, 5], "sorttrial": "off"}),
    )

    def oracle(_case, dataset):
        return pop_select(dataset, trial=[4, 3, 2, 1, 5], sorttrial="off", gui=False)

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _CallBackend(oracle), load_tolerances())
    assert outcome.diverged is False
    assert "first copy" in outcome.detail


def test_rmbase_numeric_boundary_reports_range_only_shift():
    eeg = create_test_eeg(n_channels=1, n_samples=64, srate=128.0, n_trials=1)
    eeg["data"] = np.arange(64, dtype=float)[None, :]
    eeg["event"] = [{"type": 65, "latency": 10.0}, {"type": -99, "latency": 40.5}]
    params = freeze_params({"timerange": [], "pointrange": list(range(21, 41)), "chanlist": []})
    case = FuzzCase("pop_rmbase", EEGSpec((0,), 0, 64, 1, -1, 0, 0), params)

    def range_only(_case, dataset):
        data = dataset["data"].copy()
        data[:, 20:40] -= 29.5
        return {**dataset, "data": data}

    def full_shift(_case, dataset):
        return {**dataset, "data": dataset["data"] - 29.5}

    outcome = evaluate_case(
        case, lambda _case: eeg, _CallBackend(range_only), _CallBackend(full_shift), load_tolerances()
    )
    assert outcome.diverged
    assert outcome.error_class == "numeric"


def test_rmbase_mean_nan_spread_is_not_filed():
    eeg = create_test_eeg(n_channels=1, n_samples=64, srate=128.0, n_trials=1)
    channel = np.arange(64, dtype=float)
    channel[:4] = np.nan
    eeg["data"] = channel[None, :]
    eeg["event"] = []
    case = FuzzCase(
        "pop_rmbase",
        EEGSpec((0,), 0, 64, 1, -1, 0, 0),
        freeze_params({"timerange": [], "pointrange": list(range(1, 31)), "chanlist": []}),
    )

    def oracle(_case, dataset):
        data = np.array(dataset["data"], dtype=float, copy=True)
        data -= np.mean(data[:, :30], axis=1)[:, None]
        copied = copy.deepcopy(dataset)
        copied["data"] = data
        return copied

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _CallBackend(oracle), load_tolerances())
    assert outcome.diverged is False
    assert "mean()" in outcome.detail


@pytest.mark.parametrize("pipeline", [False, True])
def test_rmbase_matches_matlab_bridge_precision(pipeline):
    eeg = create_test_eeg(n_channels=2, n_samples=64, srate=128.0, n_trials=1)
    eeg["data"] = (50.0 * np.random.default_rng(1283).standard_normal((2, 64))).astype(np.float32)
    eeg["event"] = [{"type": "square", "latency": 20.0}]
    params = freeze_params({"timerange": [], "pointrange": [1, 2, 4, 10], "chanlist": []})
    case = FuzzCase(
        "pipeline" if pipeline else "pop_rmbase",
        EEGSpec((0, 1), 0, 64, 1, -1, 0, 0),
        freeze_params({}) if pipeline else params,
        pipeline=(("pop_rmbase", params),) if pipeline else (),
    )

    def oracle(_case, dataset):
        data = np.array(dataset["data"], dtype=np.float64)
        data -= np.mean(data[:, [0, 1, 3, 9]], axis=1)[:, None]
        return {**dataset, "data": data}

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _CallBackend(oracle), load_tolerances())
    assert outcome.diverged is False
    assert outcome.max_abs == 0.0
    assert eeg["data"].dtype == np.float32


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("gap, accepted", [(7.105427357601002e-15, True), (1e-12, False)])
def test_rmbase_542_roundoff_acceptance(pipeline, gap, accepted):
    eeg = create_test_eeg(n_channels=1, n_samples=4, srate=128, n_trials=2)
    eeg["data"] = 8 * np.arange(8, dtype=np.float64).reshape(1, 4, 2)
    params = freeze_params({"pointrange": [1, 2]})
    case = FuzzCase(
        "pipeline" if pipeline else "pop_rmbase",
        _spec(),
        freeze_params({}) if pipeline else params,
        pipeline=(("pop_rmbase", params),) if pipeline else (),
    )

    def oracle(_case, dataset):
        output = pop_rmbase(dataset, pointrange=[1, 2], gui=False)
        output["data"][0, 0, 0] += gap
        return output

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _CallBackend(oracle), load_tolerances())

    assert outcome.diverged is not accepted
    if accepted:
        assert outcome.error_class == "match"
        assert "platform-specific" in outcome.detail
        assert "#542" in outcome.detail
        assert outcome.max_abs == gap
    else:
        assert outcome.error_class == ("pop_rmbase:numeric" if pipeline else "numeric")


@pytest.mark.parametrize("function", ["pop_rmbase", "pop_select"])
@pytest.mark.parametrize("magnitude", [1e-6, 1.0, 64.0])
@pytest.mark.parametrize("eps_factor", [3.5, 4.0, 4.5])
def test_rmbase_542_bound_and_target(function, magnitude, eps_factor):
    data = np.array([[-magnitude, 0.0, magnitude]])
    shifted = data.copy()
    shifted[0, 1] = eps_factor * np.finfo(np.float64).eps * max(1.0, magnitude)
    python = side_from_eeg({"data": data, "srate": 128.0})
    oracle = side_from_eeg({"data": shifted, "srate": 128.0})
    case = FuzzCase(function, _spec(), freeze_params({}))

    outcome = judge(python, oracle, Tolerance(0.0, 0.0), case, "bound")

    assert outcome.diverged is not (function == "pop_rmbase" and eps_factor <= 4)
    assert compare_data(data, shifted, 128.0, 128.0, Tolerance(0.0, 0.0))[0]


@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize("mismatch", ["shape", "nan-mask", "srate", "events", "meta", "exception"])
def test_rmbase_542_roundoff_keeps_other_mismatches(pipeline, mismatch):
    eeg = create_test_eeg(n_channels=1, n_samples=4, srate=128, n_trials=2)
    eeg["data"] = 8 * np.arange(8, dtype=np.float64).reshape(1, 4, 2)
    eeg["event"] = []
    params = freeze_params({"pointrange": [1, 2]})
    case = FuzzCase(
        "pipeline" if pipeline else "pop_rmbase",
        _spec(),
        freeze_params({}) if pipeline else params,
        pipeline=(("pop_rmbase", params),) if pipeline else (),
    )

    def oracle(_case, dataset):
        output = pop_rmbase(dataset, pointrange=[1, 2], gui=False)
        output["data"][0, 0, 0] += 7.105427357601002e-15
        if mismatch == "shape":
            output["data"] = output["data"][:, :2, :]
        elif mismatch == "nan-mask":
            output["data"][0, 1, 0] = np.nan
        elif mismatch == "srate":
            output["srate"] = 256.0
        elif mismatch == "events":
            output["event"] = [{"type": "stim", "latency": 1.0}]
        elif mismatch == "meta":
            output["nbchan"] = 2
        else:
            raise RuntimeError("baseline failed")
        return output

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _CallBackend(oracle), load_tolerances())

    assert outcome.diverged
    expected = {"exception": "oracle-only:RuntimeError", "events": "event-count"}.get(mismatch, mismatch)
    assert outcome.error_class == (f"pop_rmbase:{expected}" if pipeline else expected)


@pytest.mark.parametrize("nonfinite, accepted", [(np.nan, True), (np.inf, False), (-np.inf, False)])
def test_rmbase_542_matching_nonfinite_values(nonfinite, accepted):
    python = side_from_eeg({"data": np.array([[np.nan, 1.0]]), "srate": 128.0})
    oracle = side_from_eeg({"data": np.array([[nonfinite, np.nextafter(1.0, 2.0)]]), "srate": 128.0})
    case = FuzzCase("pop_rmbase", _spec(), freeze_params({}))

    outcome = judge(python, oracle, Tolerance(0.0, 0.0), case, "nonfinite")

    assert outcome.diverged is not accepted


def test_int64_event_type_matches_float_type():
    base = create_test_eeg(n_channels=1, n_samples=4, srate=100.0, n_trials=1)
    base["event"] = [{"type": np.int64(65), "latency": 1.0}]
    other = copy.deepcopy(base)
    other["event"] = [{"type": 65.0, "latency": 1.0}]

    outcome = judge(
        side_from_eeg(base),
        side_from_eeg(other),
        Tolerance(0.0, 0.0),
        FuzzCase("pop_eegfiltnew", EEGSpec((0,), 0, 4, 1, -1, 0, 0), freeze_params({})),
        "abc",
    )
    assert outcome.diverged is False
    assert outcome.error_class == "match"


def test_epoched_notime_is_the_same_failure_as_eeglab():
    case = FuzzCase("pop_select", EEGSpec((0,), 0, 2, 1, -1, 0, 0), freeze_params({}))
    outcome = judge(
        side_from_error(
            ValueError(
                "pop_select: notime on epoched data must include the epoch start (-1.0) or the epoch end (2.0). "
                "A span in the middle of an epoch cannot be removed; include one of those edges, or remove trials."
            )
        ),
        side_from_error(
            RuntimeError(
                "Wrong notime range. Remember that it is not possible to remove a slice of time for data epochs."
            )
        ),
        Tolerance(0.0, 1e-6),
        case,
        "abc",
    )
    assert outcome.diverged is False
    assert outcome.error_class == "both-error"


@pytest.mark.parametrize(
    "oracle_message, equivalent",
    [
        ("Channel index out of range", True),
        ("EEGLAB eeg_decodechan: channel index out of range", True),
        ("Wrong trial range", False),
        ("Channel labels not found", False),
    ],
)
def test_select_channel_range_failures_match_semantically(oracle_message, equivalent):
    eeg = create_test_eeg(n_channels=26, n_samples=8)
    case = FuzzCase("pop_select", _spec(26), freeze_params({"channel": [1, 1, 32, 2]}))
    python = PythonBackend().run(case, eeg)
    assert not python.ok

    outcome = judge(
        python,
        side_from_error(RuntimeError(oracle_message)),
        tolerance_for("pop_select", load_tolerances()),
        case,
        "abc",
    )

    assert outcome.diverged is not equivalent
    if equivalent:
        assert outcome.error_class == "both-error"


def test_select_channel_range_match_does_not_hide_other_python_errors():
    case = FuzzCase("pop_select", _spec(), freeze_params({}))
    outcome = judge(
        side_from_error(ValueError("pop_select: channel labels not found")),
        side_from_error(RuntimeError("Channel index out of range")),
        tolerance_for("pop_select", load_tolerances()),
        case,
        "abc",
    )
    assert outcome.diverged


def test_eventindices_past_the_end_is_the_same_failure_as_eeglab():
    case = FuzzCase("pop_epoch", EEGSpec((0,), 0, 8, 1, -1, 0, 0), freeze_params({}))
    outcome = judge(
        side_from_error(
            ValueError("pop_epoch: eventindices [1, 2] are outside 1..1. Pass 1-based indices that exist in EEG.event.")
        ),
        side_from_error(RuntimeError("Index exceeds the number of array elements. Index must not exceed 1.")),
        Tolerance(0.0, 1e-6),
        case,
        "abc",
    )
    assert outcome.diverged is False
    assert outcome.error_class == "both-error"


@pytest.mark.parametrize(
    ("params", "indices", "same"),
    [
        ({"types": ["sq.*"], "eventindices": [1000000]}, "[1000000]", True),
        ({"types": [], "eventindices": [1000000]}, "[1000000]", False),
        ({"types": ["sq.*"], "eventindices": [1, 1000000]}, "[1, 1000000]", False),
    ],
)
def test_filtered_eventindices_past_the_end_match_eeglab_empty_epoch_range(params, indices, same):
    case = FuzzCase("pop_epoch", _spec(), freeze_params(params))
    outcome = judge(
        side_from_error(
            ValueError(
                f"pop_epoch: eventindices {indices} are outside 1..10. Pass 1-based indices that exist in EEG.event."
            )
        ),
        side_from_error(RuntimeError("pop_epoch(): empty epoch range (no epochs were found).")),
        Tolerance(0.0, 1e-6),
        case,
        "abc",
    )
    assert outcome.diverged is not same


def test_one_rms_window_message_does_not_hide_a_different_error():
    outcome = judge(
        side_from_error(
            ValueError(
                "ASR calibration failed: Fewer than 2 calibration windows: got 1 from 71 samples with window length 64."
            )
        ),
        side_from_error(RuntimeError("Index in position 1 is invalid.")),
        Tolerance(0.0, 1e-6),
        _ONE_WINDOW_ASR,
        "abc",
    )
    assert outcome.diverged is True


def _zero_window_fit_error():
    from tests.matlab_batch_engine import MatlabExecutionError

    return MatlabExecutionError(
        "Index in position 1 exceeds array bounds.",
        identifier="MATLAB:badsubscript",
        stack=(
            "  asr_calibrate>fit_eeg_distribution (line 388)\n"
            "  asr_calibrate>asr_calibrate (line 206)\n"
            "  clean_asr>clean_asr (line 180)\n"
        ),
    )


def _zero_window_python_error():
    return ASRCalibrationError(
        "asr_calibrate: Fewer than 2 calibration windows: got 0 from 64 samples with window length 64. "
        "Two 0.5 s RMS windows at 128 Hz need at least 87 samples; "
        "use a longer recording or set BurstCriterion='off'."
    )


def test_zero_rms_windows_match_the_fit_subscript():
    case = FuzzCase(
        "clean_asr",
        EEGSpec((0, 1, 2, 3), 0, 64, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 10.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )
    outcome = judge(
        side_from_error(_zero_window_python_error()),
        side_from_error(_zero_window_fit_error()),
        Tolerance(0.0, 1e-6),
        case,
        "abc",
    )
    assert outcome.diverged is False
    assert outcome.error_class == "both-error"
    assert "got 0 from 64 samples" in outcome.detail
    assert "Index in position 1 exceeds array bounds" in outcome.detail


def test_zero_rms_windows_do_not_match_a_bare_index_error():
    case = FuzzCase(
        "clean_asr",
        EEGSpec((0, 1, 2, 3), 0, 64, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 10.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )
    outcome = judge(
        side_from_error(_zero_window_python_error()),
        side_from_error(RuntimeError("Index in position 1 exceeds array bounds.")),
        Tolerance(0.0, 1e-6),
        case,
        "abc",
    )
    assert outcome.diverged is True


_ONE_CHANNEL_256 = {
    "channels": [0],
    "start": 0,
    "length": 256,
    "decimate": 1,
    "nan_channel": -1,
    "nan_start": 0,
    "nan_length": 0,
}
_FILT_SHAPE_20261016 = _nightly_case(
    "pop_eegfiltnew",
    _ONE_CHANNEL_256,
    {
        "filtorder": 40,
        "hicutoff": 5,
        "locutoff": None,
        "minphase": False,
        "revfilt": False,
        "usefftfilt": False,
    },
)
_REREF_SHAPE_20261016 = _nightly_case(
    "pop_reref",
    _ONE_CHANNEL_256,
    {"exclude": [], "keepref": "off", "ref": []},
)
_RESAMPLE_SHAPE_20261016 = _nightly_case("pop_resample", _ONE_CHANNEL_256, {"freq": 64})
_ASR_SHAPE_20261016 = _nightly_case(
    "clean_asr",
    _ONE_CHANNEL_256,
    {"cutoff": 5.0, "entry": "clean_asr", "ref_maxbadchannels": "off", "window_len": None},
)
_SHAPE_INPUT_SHA256 = "c91ef4bd21a589939fe3a8ddf16c39dda3d20e3fa1d63350302abbcc74e20f57"


def _isolate_eeg_options(engine, directory: Path) -> str:
    """Point EEGLAB's option file at ``directory`` via ``EEGOPTION_PATH``."""
    directory.mkdir()
    original_path = engine.path()
    original_icadefs = str(engine.which("icadefs")).replace("'", "''")
    options_path = str(directory).replace("'", "''")
    (directory / "icadefs.m").write_text(
        f"run('{original_icadefs}');\nEEGOPTION_PATH = '{options_path}';\n",
        encoding="utf-8",
    )
    engine.addpath(str(directory), "-begin", nargout=0)
    engine.eval("clear icadefs eeg_options; icadefs;", nargout=0)
    return original_path


def test_replay_20261016_fuzz_mismatches(eeglab_matlab_engine, tmp_path):
    """Replay the 20261016 shape signatures with no eeg_options.m, as CI does.

    Run with --eeglab-backend=matlab. pop_editoptions then writes a fresh options
    file from eeg_optionsbackup.m, which saves data inside the .set.
    """
    home = Path.home() / "eeg_options.m"
    home_bytes = home.read_bytes() if home.is_file() else None
    options_dir = tmp_path / "eeg_options"
    original_path = _isolate_eeg_options(eeglab_matlab_engine, options_dir)
    engine = MatlabWrapper(eeglab_matlab_engine)
    try:
        eeglab_matlab_engine.eval("clear functions; eeglab_options;", nargout=0)
        option_file = Path(str(eeglab_matlab_engine.eval("char(option_file)", nargout=1)).strip()).expanduser()
        print(f"option_file={option_file}")
        assert option_file.resolve().is_relative_to(options_dir.resolve())
        assert not option_file.is_file()
        eeglab_matlab_engine.eval(
            "pop_editoptions('option_savetwofiles', 0); clear functions; clear eeg_options; eeglab_options;",
            nargout=0,
        )
        savetwo = int(eeglab_matlab_engine.eval("option_savetwofiles", nargout=1))
        print(f"option_savetwofiles={savetwo}")
        assert savetwo == 0
        assert int(eeglab_matlab_engine.eval("option_single", nargout=1)) == 1
        tolerances = load_tolerances()
        for name, case in (
            ("pop_eegfiltnew", _FILT_SHAPE_20261016),
            ("pop_reref", _REREF_SHAPE_20261016),
            ("pop_resample", _RESAMPLE_SHAPE_20261016),
            ("clean_asr", _ASR_SHAPE_20261016),
        ):
            eeg = materialize_eeg(case)
            digest = data_sha256(np.asarray(eeg["data"]))
            assert digest == _SHAPE_INPUT_SHA256
            python_eeg = dispatch_python(case, copy.deepcopy(eeg))
            oracle_eeg = dispatch_matlab(engine, case, copy.deepcopy(eeg))
            python = np.asarray(python_eeg["data"], dtype=np.float64)
            oracle = np.asarray(oracle_eeg["data"], dtype=np.float64)
            diverged, error_class, max_abs, max_rel, detail = compare_data(
                python,
                oracle,
                float(python_eeg["srate"]),
                float(oracle_eeg["srate"]),
                tolerance_for(case.function, tolerances),
            )
            print(
                f"{name} diverged={diverged} class={error_class} abs={max_abs} rel={max_rel} "
                f"python_shape={python.shape} oracle_shape={oracle.shape} {detail}"
            )
            assert diverged is False, detail
    finally:
        eeglab_matlab_engine.path(original_path, nargout=0)
        eeglab_matlab_engine.eval("clear icadefs eeg_options; eeglab_options;", nargout=0)
        assert (home.read_bytes() if home.is_file() else None) == home_bytes


_EEGREJ_SHAPE_20261220 = FuzzCase(
    "eeg_eegrej",
    EEGSpec(
        channels=tuple(range(6, 26)),
        start=1003,
        length=1024,
        decimate=2,
        nan_channel=-1,
        nan_start=0,
        nan_length=0,
        source="eeglab_data_with_ica_tmp",
        events="keep+boundary",
    ),
    freeze_params(
        {
            "eegplot": True,
            "regions": [[92.5, 140], [371.25, 198.75], [195.5, 241.5], [207.0, 392.25], [175.25, 7.75], [1, 1024]],
            "stale_trials": True,
        }
    ),
)


def test_replay_20261220_eeg_eegrej_two_file_save(eeglab_matlab_engine, tmp_path):
    """Replay issue #1284 with a two-file save after rejecting all samples."""
    case = _EEGREJ_SHAPE_20261220
    eeg = materialize_eeg(case)
    assert data_sha256(np.asarray(eeg["data"])) == "fc4a70dbd3fbeaacd6cb762a9da27a1076e289c9ca0f7ded444441831dc5a48c"
    home = Path.home() / "eeg_options.m"
    home_bytes = home.read_bytes() if home.is_file() else None
    engine = eeglab_matlab_engine
    options_dir = tmp_path / "eeg_options"
    original_path = _isolate_eeg_options(engine, options_dir)
    try:
        engine.eval("clear functions; eeglab_options;", nargout=0)
        option_file = Path(str(engine.eval("char(option_file)", nargout=1)).strip()).expanduser()
        assert option_file.resolve().is_relative_to(options_dir.resolve())
        engine.eval(
            "pop_editoptions('option_savetwofiles', 1); clear functions; clear eeg_options; eeglab_options;",
            nargout=0,
        )
        assert int(engine.eval("option_savetwofiles", nargout=1)) == 1
        assert int(engine.eval("option_single", nargout=1)) == 1

        oracle = dispatch_matlab(MatlabWrapper(engine), case, copy.deepcopy(eeg))
        python = dispatch_python(case, copy.deepcopy(eeg))
        assert oracle["data"].shape == (20, 0)
        assert oracle["trials"] == 0
        assert oracle["pnts"] == 0
        assert python["data"].shape == (20, 0)
        assert python["trials"] == 1
        outcome = evaluate_case(
            case, lambda _: eeg, _CallBackend(lambda *_: python), _CallBackend(lambda *_: oracle), load_tolerances()
        )
        assert outcome.diverged is False, outcome.detail
        assert "stored trials value was 0" in outcome.detail
    finally:
        engine.path(original_path, nargout=0)
        engine.eval("clear icadefs eeg_options; eeglab_options;", nargout=0)
        assert (home.read_bytes() if home.is_file() else None) == home_bytes


def test_replay_20261015_fuzz_mismatches(eeglab_matlab_engine):
    """Replay the 20261015 filings against EEGLAB. Run with --eeglab-backend=matlab -s."""
    engine = MatlabWrapper(eeglab_matlab_engine)
    _replay_cases(engine, load_tolerances())


def _replay_cases(engine, tolerances):
    for name, case in (
        ("pop_reref 2e-5", _REREF_2E5),
        ("pop_reref 1e-5", _REREF_1E5),
        ("pop_eegfiltnew", _MINPHASE_NAN),
    ):
        eeg = materialize_eeg(case)
        python = np.asarray(dispatch_python(case, copy.deepcopy(eeg))["data"], dtype=np.float64)
        oracle = np.asarray(dispatch_matlab(engine, case, copy.deepcopy(eeg))["data"], dtype=np.float64)
        diverged, error_class, max_abs, max_rel, detail = compare_data(
            python,
            oracle,
            float(eeg["srate"]),
            float(eeg["srate"]),
            tolerance_for(case.function, tolerances),
        )
        python_bad = int(np.count_nonzero(~np.isfinite(python)))
        oracle_bad = int(np.count_nonzero(~np.isfinite(oracle)))
        print(
            f"{name} diverged={diverged} class={error_class} abs={max_abs} rel={max_rel} "
            f"python_nonfinite={python_bad} oracle_nonfinite={oracle_bad} {detail}"
        )
        assert diverged is False, detail

    eeg = materialize_eeg(_ONE_WINDOW_ASR)
    python_message = ""
    oracle_message = ""
    try:
        dispatch_python(_ONE_WINDOW_ASR, copy.deepcopy(eeg))
    except Exception as exc:
        python_message = str(exc).splitlines()[0]
    try:
        dispatch_matlab(engine, _ONE_WINDOW_ASR, copy.deepcopy(eeg))
    except Exception as exc:
        oracle_message = str(exc).splitlines()[0]
    print(f"clean_asr python={python_message}")
    print(f"clean_asr oracle={oracle_message}")
    assert "Fewer than 2 calibration windows" in python_message
    assert "got 1" in python_message
    assert "71 samples" in python_message
    assert "window length 64" in python_message
    assert "No enough reference data" in oracle_message


def test_reref_sanity_signal_matches_across_float32_and_float64():
    case = next(item for item in default_sanity() if item.function == "pop_reref")
    data = np.asarray(materialize_eeg(case)["data"], dtype=np.float64)
    ref64 = data - data.mean(axis=0, keepdims=True)
    narrow = np.asarray(data, dtype=np.float32)
    ref32 = (narrow - narrow.mean(axis=0, keepdims=True)).astype(np.float64)
    assert np.max(np.abs(ref64 - ref32)) <= 1e-6


def test_same_seed_draws_the_same_cases():
    first = draw_cases("pop_reref", seed_value=20261012, examples=4)
    second = draw_cases("pop_reref", seed_value=20261012, examples=4)
    other = draw_cases("pop_reref", seed_value=20261013, examples=4)
    assert first == second
    assert first != other
    assert all(case.function == "pop_reref" for case in first)


def test_shrink_reduces_channel_count_to_the_failure_boundary(tmp_path):
    result = run_session(
        seed_value=7,
        output_dir=tmp_path,
        examples=20,
        shrink_budget=40,
        max_shrinks=2,
        python_backend=_Backend(_identity),
        oracle_backend=_Backend(_diverge_over_two_channels),
        strategies={"pop_reref": lambda draw: _reref_case(draw.integers(1, 8))},
        sanity=[_reref_case(1, sanity=True)],
        materialize=_ones,
    )
    assert result.harness_ok
    assert result.functions["pop_reref"]["divergences"] >= 1
    assert result.divergences
    assert len(result.divergences[0].case.spec.channels) == 3
    repro = json.loads(next((tmp_path / "repros").glob("*.json")).read_text())
    assert repro["seed"] == 7
    assert repro["command"].startswith("uv run python -m tests.fuzz reproduce ")


def test_sanity_failure_does_not_file_divergence_issues(tmp_path):
    tracker = MemoryIssueTracker()

    def explode(case, eeg):
        del case, eeg
        raise RuntimeError("bridge down")

    result = run_session(
        seed_value=20261012,
        output_dir=tmp_path,
        examples=3,
        python_backend=_Backend(_identity),
        oracle_backend=_Backend(explode),
        strategies={"pop_reref": lambda draw: _reref_case(2)},
        sanity=[_reref_case(1, sanity=True)],
        materialize=_ones,
        tracker=tracker,
        run_url="https://github.com/sccn/eegprep/actions/runs/1",
    )
    assert result.harness_ok is False
    assert result.created == []
    assert result.divergences == []
    assert all(not issue.title.startswith("[fuzz]") for issue in tracker.issues)
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["harness_ok"] is False
    assert metrics["seed"] == 20261012
    assert DASHBOARD_MARKER in tracker.issues[-1].body


def test_publish_dedupes_and_caps_new_issues():
    existing = _finding("pop_reref", 0.02)
    tracker = MemoryIssueTracker(
        [OpenIssue(4, "old", SIGNATURE_MARKER.format(signature=existing.signature) + "\n", ["fuzz"])]
    )
    findings = [
        existing,
        _finding("pop_eegfiltnew", 0.2),
        _finding("pop_resample", 2.0),
        _finding("clean_asr", 20.0),
        _finding("pop_reref", 3.0),
    ]
    findings[-1].error_class = "shape"
    functions = _counts()
    for finding in findings:
        functions[finding.report]["divergences"] += 1
    result = publish_findings(
        seed=20261012,
        functions=functions,
        findings=findings,
        tracker=tracker,
        cap=3,
        run_url="https://github.com/sccn/eegprep/actions/runs/9",
        harness_ok=True,
    )
    assert result.commented == [4]
    assert len(result.created) == 3
    assert len(result.unfiled) == 1
    created = [issue for issue in tracker.issues if issue.number in result.created]
    assert all(issue.labels == ["fuzz", "fuzz-unconfirmed"] for issue in created)
    assert all("fuzz-signature:" in issue.body for issue in created)
    assert all("uv run python -m tests.fuzz reproduce" in issue.body for issue in created)
    assert "https://github.com/sccn/eegprep/actions/runs/9#artifacts" in created[0].body
    dashboard = next(issue for issue in tracker.issues if DASHBOARD_MARKER in issue.body)
    assert "pop_reref=" in dashboard.body
    again = publish_findings(
        seed=20261013,
        functions=functions,
        findings=[],
        tracker=tracker,
        cap=3,
        run_url="",
        harness_ok=True,
    )
    assert again.created == []
    body = next(issue for issue in tracker.issues if DASHBOARD_MARKER in issue.body).body
    assert "- 20261012:" in body
    assert "- 20261013:" in body


def test_github_tracker_sends_signature_and_labels():
    calls = []

    def runner(args):
        calls.append(list(args))
        if "list" in args:
            return "[]"
        if "create" in args:
            return "https://github.com/sccn/eegprep/issues/15\n"
        if "view" in args:
            return json.dumps({"id": "NODE"})
        return ""

    tracker = GithubIssueTracker("sccn/eegprep", "https://github.com/sccn/eegprep/actions/runs/3", runner)
    finding = _finding("pop_resample", 0.2)
    publish_findings(
        seed=20261012,
        functions=_counts(),
        findings=[finding],
        tracker=tracker,
        cap=3,
        run_url="https://github.com/sccn/eegprep/actions/runs/3",
        harness_ok=True,
    )
    bodies = []
    for args in calls:
        if "--body-file" in args:
            bodies.append(Path(args[args.index("--body-file") + 1]).read_text())
    assert any(f"fuzz-signature: {finding.signature}" in body for body in bodies)
    create = next(
        args for args in calls if "create" in args and "--title" in args and "[fuzz]" in args[args.index("--title") + 1]
    )
    assert create.count("--label") == 2
    assert "fuzz-unconfirmed" in create


def test_matlab_refloc_sent_to_the_batch_session_has_chanloc_fields():
    case = FuzzCase(
        "pop_reref",
        EEGSpec(tuple(range(32)), 0, 32, 1, -1, 0, 0),
        freeze_params({"ref": (), "keepref": "off", "exclude": (6, 9), "refloc": "oldref"}),
    )
    eeg = materialize_eeg(case)
    captured = {}

    class _Engine:
        def pop_reref(self, *args):
            captured["args"] = args
            return eeg

    dispatch_matlab(_Engine(), case, eeg)
    args = captured["args"]
    refloc = next(args[index + 1] for index, value in enumerate(args) if isinstance(value, str) and value == "refloc")
    template = eeg["chanlocs"][0]
    template = template.item() if isinstance(template, np.ndarray) and template.shape == () else template
    assert set(template) <= set(refloc)
    assert np.isfinite(float(refloc["sph_theta"]))
    assert refloc["labels"] == "oldref"
    assert refloc["type"] == "REF"


def test_reproduce_matched_error_exits_zero_and_a_divergence_exits_one(tmp_path):
    from tests.fuzz.__main__ import main

    shared = {
        "function": "pop_eegfiltnew",
        "params": {
            "filtorder": 101,
            "hicutoff": None,
            "locutoff": 1.0,
            "minphase": False,
            "revfilt": False,
            "usefftfilt": False,
        },
        "spec": {
            "channels": [0, 1],
            "decimate": 1,
            "length": 64,
            "nan_channel": -1,
            "nan_length": 0,
            "nan_start": 0,
            "start": 0,
        },
    }
    repro = tmp_path / "odd-order.json"
    repro.write_text(json.dumps(shared))
    assert main(["reproduce", str(repro), "--oracle", "fake", "--fake-mode", "match"]) == 0

    numeric = tmp_path / "average.json"
    numeric.write_text(
        json.dumps(
            {
                "function": "pop_reref",
                "params": {"exclude": [], "keepref": "off", "ref": []},
                "spec": shared["spec"],
            }
        )
    )
    assert main(["reproduce", str(numeric), "--oracle", "fake", "--fake-mode", "survey-diverge"]) == 1


def test_reproduce_reruns_and_rejects_a_changed_input_hash(tmp_path):
    python = _Backend(_identity)
    oracle = _Backend(_diverge_over_two_channels)
    result = run_session(
        seed_value=3,
        output_dir=tmp_path,
        examples=1,
        shrink_budget=2,
        python_backend=python,
        oracle_backend=oracle,
        strategies={"pop_reref": lambda draw: _reref_case(4)},
        sanity=[_reref_case(1, sanity=True)],
        materialize=_ones,
    )
    assert result.harness_ok
    repro = next((tmp_path / "repros").glob("*.json"))
    outcome = run_repro(repro, python_backend=python, oracle_backend=oracle, materialize=_ones)
    assert outcome.diverged is True
    payload = json.loads(repro.read_text())
    payload["input_sha256"] = "0" * 64
    repro.write_text(json.dumps(payload))
    with pytest.raises(RuntimeError, match="input hash"):
        run_repro(repro, python_backend=python, oracle_backend=oracle, materialize=_ones)


def test_cli_fake_match_on_sample_data_passes(tmp_path):
    from tests.fuzz.__main__ import main

    code = main(
        [
            "run",
            "--oracle",
            "fake",
            "--fake-mode",
            "match",
            "--examples",
            "1",
            "--shrink-budget",
            "1",
            "--output",
            str(tmp_path),
            "--seed",
            "20261012",
        ]
    )
    assert code == 0
    metrics = json.loads((tmp_path / "metrics.json").read_text())
    assert metrics["harness_ok"] is True
    assert metrics["seed"] == 20261012
    assert metrics["functions"]["pop_reref"]["divergences"] == 0
    assert metrics["functions"]["clean_asr"]["examples"] == 1
    assert metrics["functions"]["pop_clean_rawdata"]["examples"] == 1


def test_workflow_schedules_the_matlab_batch_job():
    text = (REPO_ROOT / ".github" / "workflows" / "fuzz-nightly.yml").read_text()
    assert 'cron: "23 10 * * *"' in text
    assert "timeout-minutes: 60" in text
    assert "issues: write" in text
    assert "MLM_LICENSE_TOKEN" in text
    assert "matlab-batch" in text
    assert "eegprep_batch_engine_serve" in text
    assert "fuzz-out/matlab-server.log" in text


def _fit_error():
    from tests.matlab_batch_engine import MatlabExecutionError

    return MatlabExecutionError(
        "Index in position 1 is invalid. Array indices must be positive integers or logical values.",
        identifier="MATLAB:badsubscript",
        stack="  asr_calibrate.m>fit_eeg_distribution (line 395)\n",
    )


class _TransportBackend:
    def __init__(self, seen, fn):
        observer = _InputObserver(None)
        observer.last_input_data = seen
        self._engine = SimpleNamespace(engine=observer)
        self._fn = fn

    def run(self, case, eeg):
        try:
            return side_from_call(self._fn(case, eeg))
        except Exception as exc:
            return side_from_error(exc)


def test_compare_splits_nan_and_infinities():
    tolerance = Tolerance(0.0, 0.0)
    diverged, error_class, _count, _rel, detail = compare_data(
        np.array([[np.nan]]), np.array([[np.inf]]), 1.0, 1.0, tolerance
    )
    assert diverged is True
    assert error_class == "nan-mask"
    assert "NaN" in detail
    diverged, error_class, _count, _rel, detail = compare_data(
        np.array([[np.inf]]), np.array([[-np.inf]]), 1.0, 1.0, tolerance
    )
    assert error_class == "nan-mask"
    assert "+Inf" in detail


def test_transport_mismatch_is_not_a_numeric_divergence():
    case = FuzzCase("clean_channels", EEGSpec((0, 1), 0, 8, 1, -1, 0, 0), freeze_params({}))
    eeg = materialize_eeg(case)
    original = np.asarray(eeg["data"], dtype=np.float64)
    seen = original.astype(np.float32)
    outcome = evaluate_case(
        case,
        lambda _case: eeg,
        _Backend(lambda _case, dataset: np.array(dataset["data"], copy=True)),
        _TransportBackend(seen, lambda _case, dataset: np.array(dataset["data"], copy=True)),
        load_tolerances(),
    )
    assert outcome.diverged is True
    assert outcome.error_class == "transport"
    assert outcome.cause == "transport"


def test_observer_records_the_restored_input_and_the_target_error():
    signal = np.array([[np.float64(1.25), np.nan], [np.inf, -np.inf]])

    class _Inner:
        def __init__(self):
            self.evals = []
            self.last_caught_error = {"identifier": "STALE", "message": "stale", "stack": "", "printed": ""}

        def eval(self, code, nargout=0):
            del nargout
            self.evals.append(code)
            if "eegprep_seen_data = EEG.data" in code:
                path = code.split("save('", 1)[1].split("'", 1)[0]
                scipy.io.savemat(path, {"eegprep_seen_data": signal}, do_compression=False)
                self.last_caught_error = None
                return None
            if "OUT = pop_clean_rawdata" in code:
                self.last_caught_error = {
                    "identifier": "MATLAB:badsubscript",
                    "message": "Index in position 1 is invalid.",
                    "stack": "  asr_calibrate.m>fit_eeg_distribution (line 395)\n",
                    "printed": "",
                }
                return None
            self.last_caught_error = None
            return None

    inner = _Inner()
    observer = _InputObserver(inner)
    observer.eval("args = load('args.mat');", nargout=0)
    observer.eval("EEG = pop_loadset('input.set');", nargout=0)
    observer.eval(
        "eegprep_input = load('input.mat'); EEG.data = eegprep_input.eegprep_input_data; clear eegprep_input",
        nargout=0,
    )
    observer.eval("OUT = pop_clean_rawdata(EEG,args.args);", nargout=0)
    observer.eval("pop_saveset(OUT, 'result.set');", nargout=0)

    restore_at = next(
        index for index, code in enumerate(inner.evals) if "EEG.data = eegprep_input.eegprep_input_data" in code
    )
    capture_at = next(index for index, code in enumerate(inner.evals) if "eegprep_seen_data = EEG.data" in code)
    target_at = next(index for index, code in enumerate(inner.evals) if "OUT = pop_clean_rawdata" in code)
    assert restore_at < capture_at < target_at
    seen = observer.last_input_data
    assert isinstance(seen, np.ndarray)
    assert seen.dtype == np.dtype(np.float64)
    assert np.array_equal(seen, signal, equal_nan=True)
    assert inner.last_caught_error is None
    caught = observer.last_caught_error
    assert isinstance(caught, dict)
    assert caught["identifier"] == "MATLAB:badsubscript"

    backend = SimpleNamespace(_engine=SimpleNamespace(engine=observer))
    assert _seen_input(backend) is observer.last_input_data
    identifier, stack = _caught_evidence(backend)
    assert identifier == "MATLAB:badsubscript"
    assert "fit_eeg_distribution" in stack

    inner.last_caught_error = {"identifier": "STALE", "message": "stale", "stack": "other", "printed": ""}
    wrapper = MatlabWrapper(inner)
    assert _caught_evidence(SimpleNamespace(_engine=wrapper)) == ("", "")
    observer.eval("args = load('next.mat');", nargout=0)
    assert observer.last_input_data is None
    assert observer.last_caught_error is None


def test_identity_signal_uses_values_float32_cannot_store():
    from tests.fuzz.harness import _identity_case

    eeg = materialize_eeg(_identity_case())
    data = np.asarray(eeg["data"])
    flat = data.reshape(-1)
    assert flat[0] != np.float64(np.float32(flat[0]))
    assert flat[1] != flat[2]
    assert np.isnan(flat[3]) and np.isposinf(flat[4]) and np.isneginf(flat[5])
    narrowed = flat.astype(np.float32).astype(np.float64)
    assert flat[1] != narrowed[1]


def test_auto_reference_zero_width_needs_the_fit_stack():
    case = FuzzCase(
        "clean_asr",
        EEGSpec((0, 1), 0, 124, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )
    eeg = materialize_eeg(case)

    def fail(_case, _dataset):
        raise _fit_error()

    matched = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(fail), load_tolerances())
    assert matched.diverged is False
    assert "#582" in matched.detail
    assert matched.oracle_identifier == "MATLAB:badsubscript"
    assert "fit_eeg_distribution" in matched.oracle_stack

    def bare(_case, _dataset):
        raise RuntimeError("Index in position 1 is invalid. Array indices must be positive integers or logical values.")

    unmatched = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(bare), load_tolerances())
    assert unmatched.diverged is True


def test_wrapper_three_window_reference_returning_the_input_is_not_a_divergence():
    case = FuzzCase(
        "clean_asr",
        EEGSpec((0, 1), 0, 124, 1, -1, 0, 0),
        freeze_params({"entry": "clean_rawdata", "cutoff": 5.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )
    eeg = materialize_eeg(case)

    def unchanged(_case, dataset):
        return np.array(dataset["data"], dtype=np.float64, copy=True)

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(unchanged), load_tolerances())
    assert outcome.diverged is False
    assert outcome.error_class == "match"
    np.testing.assert_array_equal(np.asarray(dispatch_python(case, eeg)["data"]), np.asarray(eeg["data"]))


def test_one_channel_sort_defect_is_not_a_divergence(tmp_path):
    # Saved #583 repro: channel 20 of eeglab_data, samples 1338:2196.
    # The channel-axis selection keeps 37 samples, so calibration needs 64.
    case = FuzzCase(
        "clean_asr",
        EEGSpec((20,), 1338, 858, 1, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": 0.075, "window_len": None}),
    )
    eeg = materialize_eeg(case)

    def fail(_case, _dataset):
        raise _fit_error()

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(fail), load_tolerances())
    assert outcome.diverged is False
    assert outcome.error_class == "match"
    assert "#583" in outcome.detail
    assert "37" in outcome.detail and "64" in outcome.detail
    assert outcome.reference_samples == 37
    assert outcome.oracle_identifier == "MATLAB:badsubscript"
    assert "fit_eeg_distribution" in outcome.oracle_stack
    saved = json.loads(write_repro(tmp_path, outcome, 1, eeg).read_text())
    assert saved["oracle_identifier"] == "MATLAB:badsubscript"
    assert "fit_eeg_distribution" in saved["oracle_stack"]
    assert saved["reference_samples"] == 37

    longer = FuzzCase(
        "clean_asr",
        EEGSpec((0,), 0, 1024, 1, -1, 0, 0),
        freeze_params(thaw_params(case.params)),
    )
    longer_eeg = materialize_eeg(longer)
    succeeded = evaluate_case(longer, lambda _case: longer_eeg, PythonBackend(), _Backend(fail), load_tolerances())
    assert succeeded.diverged is False
    assert "#583" in succeeded.detail
    assert succeeded.oracle_identifier == "MATLAB:badsubscript"

    def unrelated(_case, _dataset):
        raise ValueError("unrelated")

    other_error = evaluate_case(case, lambda _case: eeg, _Backend(unrelated), _Backend(fail), load_tolerances())
    assert other_error.diverged is True

    two = FuzzCase(
        "clean_asr",
        EEGSpec((0, 1), 0, 1024, 1, -1, 0, 0),
        freeze_params(thaw_params(case.params)),
    )
    two_eeg = materialize_eeg(two)
    other = evaluate_case(two, lambda _case: two_eeg, PythonBackend(), _Backend(fail), load_tolerances())
    assert other.diverged is True


def _time_sorted_one_channel_ref(eeg: dict, ref: float, zthresholds: tuple[float, float]) -> np.ndarray:
    _cleaned, _mask, diag = clean_windows(copy.deepcopy(eeg), ref, zthresholds, 1.0, return_diagnostics=True)
    swz = np.sort(np.asarray(diag["zscores"], dtype=np.float64), axis=1)
    removed = (np.isfinite(swz[0]) & (swz[0] > zthresholds[1])) | (swz[0] < zthresholds[0])
    sample_mask = np.ones(int(eeg["pnts"]), dtype=bool)
    for window in np.flatnonzero(removed):
        start = int(diag["window_offsets"][window])
        sample_mask[start : start + int(diag["window_length"])] = False
    sample_mask[0] &= sample_mask[1]
    sample_mask[-1] &= sample_mask[-2]
    return np.array(np.asarray(eeg["data"])[:, sample_mask], dtype=np.float64, copy=True)


def test_one_channel_time_sorted_asr_output_is_not_a_divergence():
    """Issue 1198: MATLAB calibrates ASR on windows sorted across time."""
    # MATLAB replay before classification: max absolute error 37.56936, max relative error 3.85036.
    case = FuzzCase(
        "clean_asr",
        EEGSpec((14,), 234, 723, 2, 0, 16, 3),
        freeze_params({"entry": "clean_asr", "cutoff": 10.0, "ref_maxbadchannels": 0.05, "window_len": None}),
    )
    eeg = materialize_eeg(case)
    assert data_sha256(np.asarray(eeg["data"])) == "ca7ffb36191de93d73a19ac71d46b250e4be30235d88b5ced212b9729fedc97c"

    time_sorted_ref = _time_sorted_one_channel_ref(eeg, 0.05, (-3.5, 5.5))
    oracle_data = np.asarray(
        clean_asr(copy.deepcopy(eeg), cutoff=10.0, ref_maxbadchannels=time_sorted_ref)["data"],
        dtype=np.float64,
    )
    python_data = np.asarray(dispatch_python(case, copy.deepcopy(eeg))["data"], dtype=np.float64)
    assert float(np.max(np.abs(python_data - oracle_data))) == pytest.approx(37.56936363709139)

    tolerances = load_tolerances()
    outcome = evaluate_case(
        case, lambda _case: eeg, PythonBackend(), _Backend(lambda _case, _dataset: oracle_data), tolerances
    )
    assert outcome.diverged is False
    assert outcome.error_class == "match"
    assert "#583" in outcome.detail

    def perturbed(_case, _dataset):
        changed = oracle_data.copy()
        changed[0, 300] += 1.0
        return changed

    real_gap = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(perturbed), tolerances)
    assert real_gap.diverged is True
    assert real_gap.error_class == "numeric"

    rawdata_case = FuzzCase(
        "clean_asr",
        case.spec,
        freeze_params({"entry": "clean_rawdata", "cutoff": 10.0, "ref_maxbadchannels": 0.05, "window_len": None}),
    )
    rawdata_ref = _time_sorted_one_channel_ref(eeg, 0.05, (-np.inf, 5.5))
    rawdata_oracle = np.asarray(
        pop_clean_rawdata(
            copy.deepcopy(eeg),
            gui=False,
            FlatlineCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            WindowCriterion="off",
            BurstCriterion=10.0,
            BurstCriterionRefMaxBadChns=rawdata_ref,
            BurstRejection="off",
        )["data"],
        dtype=np.float64,
    )
    rawdata_outcome = evaluate_case(
        rawdata_case,
        lambda _case: eeg,
        PythonBackend(),
        _Backend(lambda _case, _dataset: rawdata_oracle),
        tolerances,
    )
    assert rawdata_outcome.diverged is False
    assert "#583" in rawdata_outcome.detail

    short_py_case = FuzzCase(
        "clean_asr",
        EEGSpec((13,), 15498, 1091, 2, -1, 0, 0),
        freeze_params({"entry": "clean_asr", "cutoff": 20.0, "ref_maxbadchannels": 0.2, "window_len": 0.5}),
    )
    short_py_eeg = materialize_eeg(short_py_case)
    short_py_ref = _time_sorted_one_channel_ref(short_py_eeg, 0.2, (-3.5, 5.5))
    short_py_oracle = np.asarray(
        clean_asr(copy.deepcopy(short_py_eeg), cutoff=20.0, window_len=0.5, ref_maxbadchannels=short_py_ref)["data"],
        dtype=np.float64,
    )
    short_py_outcome = evaluate_case(
        short_py_case,
        lambda _case: short_py_eeg,
        PythonBackend(),
        _Backend(lambda _case, _dataset: short_py_oracle),
        tolerances,
    )
    assert short_py_outcome.diverged is False
    assert "#583" in short_py_outcome.detail
    assert short_py_outcome.reference_samples == 52


def test_batch_response_keeps_a_caught_lasterror(tmp_path):
    import scipy.io

    from tests.matlab_batch_engine import _caught_from_response

    path = tmp_path / "caught.mat"
    scipy.io.savemat(
        path,
        {
            "caught": {
                "identifier": "MATLAB:badsubscript",
                "message": "Index in position 1 is invalid.",
                "stack": "  asr_calibrate.m>fit_eeg_distribution (line 395)\n",
                "printed": "Index in position 1 is invalid.\n",
            }
        },
    )
    caught = _caught_from_response(scipy.io.loadmat(path, squeeze_me=False))
    assert caught is not None
    assert caught["identifier"] == "MATLAB:badsubscript"
    assert "fit_eeg_distribution" in caught["stack"]
    empty = tmp_path / "empty.mat"
    scipy.io.savemat(
        empty,
        {"caught": {"identifier": "", "message": "", "stack": "", "printed": "Detecting flat line...\n"}},
    )
    assert _caught_from_response(scipy.io.loadmat(empty, squeeze_me=False)) is None


def test_repro_keeps_the_oracle_identifier_and_stack(tmp_path):
    case = FuzzCase("clean_asr", EEGSpec((0,), 0, 8, 1, -1, 0, 0), freeze_params({}))
    outcome = Outcome(case, True, False, "oracle-only:MatlabExecutionError", 0.0, 0.0, "index")
    outcome.oracle_identifier = "MATLAB:badsubscript"
    outcome.oracle_stack = "  asr_calibrate.m>fit_eeg_distribution (line 395)\n"
    outcome.input_sha256 = "ab" * 32
    path = write_repro(tmp_path, outcome, 1, {"data": np.zeros((1, 8))})
    saved = json.loads(path.read_text())
    assert saved["oracle_identifier"] == "MATLAB:badsubscript"
    assert "fit_eeg_distribution" in saved["oracle_stack"]
    assert saved["cause"].startswith("oracle:")


def _judged(function: str, python: SideResult, oracle: SideResult, digest: str) -> Outcome:
    case = FuzzCase(function, _spec(1), freeze_params({}))
    return judge(python, oracle, Tolerance(0.0, 0.0), case, digest)


def test_signature_is_stable_for_one_defect_and_distinct_for_two():
    values = (
        np.array([[1.0]], dtype=float),
        np.array([[4.0]], dtype=float),
    )
    zeros = SideResult(True, np.zeros((1, 1)), 128.0, None, None)
    first = _judged("pop_reref", SideResult(True, values[0], 128.0, None, None), zeros, "a" * 64)
    second = _judged("pop_reref", SideResult(True, values[1], 128.0, None, None), zeros, "b" * 64)
    assert first.signature == second.signature == "pop_reref|numeric|data"
    assert "a" * 64 not in first.signature
    assert "1e" not in first.signature

    shape = _judged(
        "pop_reref",
        SideResult(True, np.zeros((1, 2)), 128.0, None, None),
        SideResult(True, np.zeros((1, 3)), 128.0, None, None),
        "c" * 64,
    )
    assert shape.signature == "pop_reref|shape|data"
    assert shape.signature != first.signature

    finite = SideResult(True, np.zeros((1, 1)), 128.0, None, None)
    nan = _judged("pop_reref", SideResult(True, np.array([[np.nan]]), 128.0, None, None), finite, "d" * 64)
    positive = _judged("pop_reref", SideResult(True, np.array([[np.inf]]), 128.0, None, None), finite, "e" * 64)
    assert nan.signature == "pop_reref|nan-mask|NaN"
    assert positive.signature == "pop_reref|nan-mask|+Inf"
    assert nan.signature != positive.signature

    mismatch = _finding("clean_asr", 0.0)
    mismatch.error_class = "exception-mismatch:ASRCalibrationError/MatlabExecutionError"
    other_mismatch = _finding("clean_asr", 0.0)
    other_mismatch.error_class = "exception-mismatch:ValueError/MatlabExecutionError"
    other_mismatch.input_sha256 = "f" * 64
    assert mismatch.signature == "clean_asr|exception-mismatch:ASRCalibrationError/MatlabExecutionError"
    assert mismatch.signature != other_mismatch.signature

    oracle = _finding("clean_asr", 0.0)
    oracle.error_class = "oracle-only:MatlabExecutionError"
    oracle.oracle_identifier = "MATLAB:badsubscript"
    oracle.oracle_stack = "  asr_calibrate.m>fit_eeg_distribution (line 395)\n"
    repeated = _finding("clean_asr", 0.0)
    repeated.error_class = oracle.error_class
    repeated.oracle_identifier = oracle.oracle_identifier
    repeated.oracle_stack = oracle.oracle_stack
    repeated.input_sha256 = "1" * 64
    assert oracle.signature == repeated.signature == "clean_asr|oracle:MATLAB:badsubscript:fit_eeg_distribution"
    other_frame = _finding("clean_asr", 0.0)
    other_frame.error_class = oracle.error_class
    other_frame.oracle_identifier = oracle.oracle_identifier
    other_frame.oracle_stack = "  clean_windows.m (line 115)\n"
    assert other_frame.signature != oracle.signature

    tracker = MemoryIssueTracker()
    result = publish_findings(
        seed=20261110,
        functions=_counts(),
        findings=[first, second],
        tracker=tracker,
        cap=3,
        run_url="",
        harness_ok=True,
    )
    assert result.created == [1]
    assert result.commented == [1]
    comment = tracker.issues[0].comments[0]
    assert second.input_sha256 in comment
    assert first.signature in tracker.issues[0].body


def test_survey_shrinks_one_signature_for_one_defect(tmp_path):
    result = run_session(
        seed_value=11,
        output_dir=tmp_path,
        examples=8,
        shrink_budget=2,
        max_shrinks=4,
        python_backend=_Backend(_identity),
        oracle_backend=_Backend(_diverge_over_two_channels),
        strategies={"pop_reref": lambda draw: draw.choice((_reref_case(3), _reref_case(6)))},
        sanity=[_reref_case(1, sanity=True)],
        materialize=_ones,
    )
    assert result.harness_ok
    assert result.functions["pop_reref"]["divergences"] >= 2
    assert len(result.divergences) == 1
    assert result.divergences[0].signature == "pop_reref|numeric|data"


def _flat_case(channels, start, length, flat_channel, params) -> tuple[FuzzCase, dict]:
    case = FuzzCase(
        "clean_asr",
        EEGSpec(channels, start, length, 1, -1, 0, 0, flat_channel=flat_channel),
        freeze_params(params),
    )
    return case, materialize_eeg(case)


def test_flat_channel_roundoff_is_not_a_divergence():
    case, eeg = _flat_case(
        tuple(range(17, 32)),
        324,
        564,
        11,
        {"entry": "clean_rawdata", "cutoff": 10.0, "ref_maxbadchannels": 0.2, "window_len": 1.0},
    )
    produced = np.asarray(dispatch_python(case, eeg)["data"], dtype=np.float64)
    assert np.all(produced[11] == 0.0)
    residual = produced.copy()
    residual[11, 0] = 5.787370582766016e-12

    def oracle(_case, _dataset):
        return residual

    accepted = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(oracle), load_tolerances())
    assert accepted.diverged is False
    assert accepted.error_class == "match"
    assert "#642" not in accepted.detail

    def also_real(_case, _dataset):
        data = residual.copy()
        data[6, 541] += 1.0
        return data

    rejected = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(also_real), load_tolerances())
    assert rejected.diverged is True

    def large_flat(_case, _dataset):
        data = produced.copy()
        data[11, 0] = 1.0
        return data

    written = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(large_flat), load_tolerances())
    assert written.diverged is True


_GUI_CLEAN = {
    "entry": "clean_rawdata",
    "FlatlineCriterion": 5.0,
    "Highpass": "off",
    "ChannelCriterion": 0.8,
    "LineNoiseCriterion": 4.0,
    "BurstCriterion": 20.0,
    "WindowCriterion": 0.25,
    "BurstRejection": "on",
    "WindowCriterionTolerances": ("-inf", 7.0),
    "ChannelCriterionMaxBadTime": 0.5,
    "Distance": "euclidian",
}


def _gui_clean_case(start: int) -> FuzzCase:
    return FuzzCase(
        "clean_asr",
        EEGSpec(tuple(range(32)), start, 1024, 1, -1, 0, 0),
        freeze_params(_GUI_CLEAN),
    )


def _bsxfun_fit_error():
    from tests.matlab_batch_engine import MatlabExecutionError

    return MatlabExecutionError(
        "Non-singleton dimensions of the two input arrays must match each other.",
        identifier="MATLAB:bsxfun:arrayDimensionsMustMatch",
        stack=(
            "  fit_eeg_distribution>fit_eeg_distribution (line 126)\n"
            "  clean_windows>clean_windows (line 106)\n"
            "  clean_artifacts>clean_artifacts (line 320)\n"
            "  pop_clean_rawdata>pop_clean_rawdata (line 212)\n"
        ),
    )


def test_channel_cleaned_short_calibration_return_is_not_a_divergence():
    """Issue 663: EEGLAB returns the 26 by 1024 channel-cleaned recording.

    The calibration section has 28 samples, so asr_calibrate.m line 190
    errors and clean_artifacts.m lines 270-275 return before window removal.
    EEGPrep still removes windows.
    """
    case = _gui_clean_case(1034)
    eeg = materialize_eeg(case)

    options = dict(_GUI_CLEAN)
    options.pop("entry")
    stopped = pop_clean_rawdata(eeg, gui=False, **{**options, "BurstCriterion": "off", "WindowCriterion": "off"})
    pre = np.asarray(stopped["data"], dtype=np.float64)
    assert pre.shape == (26, 1024)

    def oracle(_case, _dataset):
        return pre

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(oracle), load_tolerances())
    assert outcome.diverged is False
    assert "#663" in outcome.detail
    assert "28 samples" in outcome.detail
    assert "clean_artifacts.m lines 270-275" in outcome.detail

    def original(_case, dataset):
        return np.asarray(dataset["data"], dtype=np.float64)

    missed = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(original), load_tolerances())
    assert missed.diverged is True
    assert missed.error_class == "shape"


def test_whole_recording_rejection_only_accepts_the_unrepaired_oracle():
    case = _gui_clean_case(1994)
    eeg = materialize_eeg(case)
    options = _clean_options(_GUI_CLEAN)
    skipped = pop_clean_rawdata(eeg, gui=False, **{**options, "BurstCriterion": "off"})["data"]
    assert skipped.shape == (28, 420)

    def evaluate(data):
        return evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(lambda *_: data), load_tolerances())

    outcome = evaluate(skipped)
    assert outcome.diverged is False
    assert "sccn/clean_rawdata#64" in outcome.detail
    assert evaluate(skipped[:, :100]).diverged is True


def test_final_window_row_histogram_is_not_a_divergence():
    """Issue 664: five windows after burst rejection crash EEGLAB at the bsxfun.

    fit_eeg_distribution.m line 126 cannot broadcast histc's one-row result.
    clean_windows raises ValueError and names the remedy.
    """
    case = _gui_clean_case(1183)
    eeg = materialize_eeg(case)

    def crash(_case, _dataset):
        raise _bsxfun_fit_error()

    outcome = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(crash), load_tolerances())
    assert outcome.diverged is False
    assert "#664" in outcome.detail
    assert outcome.oracle_identifier == "MATLAB:bsxfun:arrayDimensionsMustMatch"
    python = PythonBackend().run(case, eeg)
    assert not python.ok
    assert "clean_windows: Too few windows (5)" in (python.error_message or "")
    assert "WindowCriterion" in (python.error_message or "")

    def other(_case, _dataset):
        from tests.matlab_batch_engine import MatlabExecutionError

        raise MatlabExecutionError(
            "Index in position 1 is invalid.",
            identifier="MATLAB:badsubscript",
            stack="  fit_eeg_distribution>fit_eeg_distribution (line 115)\n  clean_windows>clean_windows (line 106)\n",
        )

    indexed = evaluate_case(case, lambda _case: eeg, PythonBackend(), _Backend(other), load_tolerances())
    assert indexed.diverged is True

    def wrong_count(_case, _dataset):
        raise ValueError(
            "clean_windows: Too few windows (99) to fit the EEG distribution: "
            "round(n * width) is 1 and must be greater than 1."
        )

    counted = evaluate_case(case, lambda _case: eeg, _Backend(wrong_count), _Backend(crash), load_tolerances())
    assert counted.diverged is True
