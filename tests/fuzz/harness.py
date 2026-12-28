"""Generate EEG cases, run them through EEGPrep and an oracle, and compare.

EEGLAB output is the oracle. Absolute and relative tolerances are loaded from
``tolerances.toml`` and are not adjusted here when a case misses. The data
comparison applies ``rel`` to the RMS of the finite oracle array.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from datetime import date, datetime, timezone
import hashlib
import json
import logging
import math
import os
from pathlib import Path
import re
import tempfile
import tomllib
from typing import Callable

import numpy as np
import scipy.io
from eegprep.functions.adminfunc.eeg_options import rounds_to_single
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab, matlab_held_data
from eegprep.functions.miscfunc.misc import round_mat
from eegprep.functions.popfunc.eeg_boundarytype import _first_type_is_numeric
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_resample import pop_resample
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.plugins.clean_rawdata.asr_calibrate import ASRCalibrationError, spectral_shaping_filter_available
from eegprep.plugins.clean_rawdata.clean_asr import clean_asr
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import pop_clean_rawdata
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew
from tests.eeg_options_snapshot import require_single_precision
from tests.fuzz.catalog import (
    FUNCTION_NAMES,
    FUNCTION_ROWS,
    PIPELINE_COMPARATORS,
    PIPELINE_META_REL,
    TOLERANCE_KEYS,
    comparators_for,
    freeze_params,
    is_legacy_spec,
    thaw_params,
    tolerance_key_for,
)
from tests.fuzz.draw import Draw, mix_seed
from tests.fuzz.issues import publish_findings
from tests.fuzz.targets import python_select
from tests.matlab_batch_engine import complete_reref_arguments, install

_ORIGINAL_FUNCTIONS = (
    "pop_eegfiltnew",
    "pop_reref",
    "pop_resample",
    "clean_asr",
    "pop_clean_rawdata",
)

logger = logging.getLogger(__name__)

REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE_SET = REPO_ROOT / "sample_data" / "eeglab_data.set"
TOLERANCES_PATH = Path(__file__).resolve().parent / "tolerances.toml"
_MIN_LENGTH = 256
_MAX_LENGTH = 1536
_SHORT_MAX = 96
_RMBASE_ROUNDOFF_EPS_FACTOR = 4
_RMBASE_ROUNDOFF_DETAIL = "known difference: platform-specific pop_rmbase baseline-mean summation roundoff (#542)"

Materialize = Callable[["FuzzCase"], dict]


@dataclass(frozen=True)
class Tolerance:
    abs: float
    rel: float
    event_latency_abs: float = 0.0
    meta_rel: float = 0.0


@dataclass(frozen=True)
class EEGSpec:
    channels: tuple[int, ...]
    start: int
    length: int
    decimate: int
    nan_channel: int
    nan_start: int
    nan_length: int
    source: str = "eeglab_data"
    events: str = "none"
    boundaries: tuple = ()
    trials: int = 1
    epoch_pnts: int = 0
    xmin: float = 0.0
    srate_hz: float = 0.0
    drop_xyz: tuple = ()
    artifact: str = ""
    artifact_channel: int = -1
    artifact_start: int = 0
    artifact_length: int = 0
    prior_mask: str = ""
    flat_channel: int = -1


@dataclass(frozen=True)
class FuzzCase:
    function: str
    spec: EEGSpec
    params: tuple
    sanity: bool = False
    pipeline: tuple = ()
    trace: tuple = ()


@dataclass(frozen=True)
class SeedInfo:
    n_channels: int
    n_samples: int
    srate: float


@dataclass(frozen=True)
class SideResult:
    ok: bool
    data: np.ndarray | None
    srate: float | None
    error_type: str | None
    error_message: str | None
    events: tuple = ()
    labels: tuple = ()
    nbchan: int | None = None
    pnts: int | None = None
    trials: int | None = None
    xmin: float | None = None
    xmax: float | None = None
    clean_channel_mask: np.ndarray | None = None
    clean_sample_mask: np.ndarray | None = None
    extra: tuple = ()
    steps: tuple = ()
    halt: str = ""
    error_identifier: str = ""
    error_stack: str = ""


@dataclass
class Outcome:
    case: FuzzCase
    diverged: bool
    both_ok: bool
    error_class: str
    max_abs: float
    max_rel: float
    detail: str
    input_sha256: str = ""
    repro_command: str = ""
    confirmed: bool = False
    oracle_identifier: str = ""
    oracle_stack: str = ""
    reference_samples: int | None = None
    reference_tolerances: str = ""
    oracle_returned_input: bool = False
    python_output: np.ndarray | None = None
    oracle_output: np.ndarray | None = None

    @property
    def report(self) -> str:
        return report_name(self.case)

    @property
    def params(self) -> dict:
        return thaw_params(self.case.params)

    @property
    def cause(self) -> str:
        if self.error_class == "transport":
            return "transport"
        if self.error_class == "oracle-unchanged":
            return "oracle-unchanged"
        if self.error_class.startswith("oracle-only:"):
            identifier = self.oracle_identifier or self.error_class.split(":", 1)[1]
            frame = _top_frame(self.oracle_stack) or "nostack"
            return f"oracle:{identifier}:{frame}"
        if self.error_class == "numeric":
            return "numeric"
        return self.error_class

    @property
    def mechanism(self) -> str:
        if not self.diverged:
            return ""
        return f"{self.report}|{self.cause}"

    @property
    def signature(self) -> str:
        """Defect identity: function, mechanism, and locus.

        The input hash and the error magnitude stay in the issue body and the
        repro. Two inputs that hit one defect share this signature.
        """
        if not self.diverged:
            return ""
        locus = _defect_locus(self.error_class, self.detail)
        if locus:
            return f"{self.mechanism}|{locus}"
        return self.mechanism


@dataclass
class SessionResult:
    seed: int
    harness_ok: bool
    functions: dict[str, dict[str, int]]
    divergences: list[Outcome]
    output_dir: Path
    sanity: list[dict]
    created: list[int]
    commented: list[int]
    unfiled: list[str]


def nightly_seed(when: date | None = None) -> int:
    """Return the UTC date as YYYYMMDD, the deterministic nightly seed."""
    day = when or datetime.now(timezone.utc).date()
    return day.year * 10000 + day.month * 100 + day.day


def _top_frame(stack: str) -> str:
    for line in stack.splitlines():
        text = line.strip()
        if not text:
            continue
        name = text.split(" (line", 1)[0].strip()
        if ">" in name:
            name = name.rsplit(">", 1)[-1]
        return name
    return ""


_EVENT_FIELD_NAMES = ("type", "latency", "duration", "epoch", "urevent")
_META_FIELDS = frozenset({"labels", "nbchan", "pnts", "trials", "xmin", "xmax"})
_MASK_FIELDS = frozenset({"clean_channel_mask", "clean_sample_mask"})
_NONFINITE_ASPECTS = frozenset({"NaN", "+Inf", "-Inf"})
_CLASS_PREFIXES = frozenset({"exception-mismatch", "python-only", "oracle-only"})


def _defect_locus(error_class: str, detail: str) -> str:
    """Stable place a divergence shows up, with no sample index or magnitude.

    A pipeline class is ``step:kind``. Exception and oracle classes already
    carry their locus in the class itself.
    """
    kind = error_class
    if ":" in error_class:
        head, tail = error_class.split(":", 1)
        if head not in _CLASS_PREFIXES:
            kind = tail
            nested, _rest = (kind.split(":", 1) + [""])[:2]
            if nested in _CLASS_PREFIXES:
                return ""
    if kind in {"numeric", "shape"}:
        return "data"
    if kind == "nan-mask":
        aspect = detail.split(" ", 1)[0]
        return aspect if aspect in _NONFINITE_ASPECTS else "nonfinite"
    if kind == "mask":
        field = detail.split(" ", 1)[0]
        return field if field in _MASK_FIELDS else "mask"
    if kind == "meta":
        field = detail.split(" ", 1)[0]
        return field if field in _META_FIELDS else "meta"
    if kind == "extra":
        return "extra"
    if kind == "event-count":
        return "events"
    if kind == "event-latency":
        return "latency"
    if kind == "event-field":
        parts = detail.split()
        if len(parts) >= 3 and parts[0] == "event" and parts[1] == "field" and parts[2] in _EVENT_FIELD_NAMES:
            return parts[2]
        return "event-field"
    if kind == "srate":
        return "srate"
    if kind == "transport":
        return _transport_locus(detail)
    return ""


def _transport_locus(detail: str) -> str:
    if "dtype " in detail:
        return "dtype"
    if "shape " in detail:
        return "shape"
    for aspect in ("NaN", "+Inf", "-Inf"):
        if f"{aspect} placement" in detail:
            return aspect
    if "values differ" in detail:
        return "values"
    return "input"


def report_name(case: FuzzCase) -> str:
    if case.function == "clean_asr" and thaw_params(case.params).get("entry") == "clean_rawdata":
        return "pop_clean_rawdata"
    return case.function


def load_tolerances(path: Path | None = None) -> dict[str, Tolerance]:
    """Load per-function tolerances. Missing functions are an error."""
    source = path or TOLERANCES_PATH
    payload = tomllib.loads(source.read_text())
    tolerances = {}
    for name in TOLERANCE_KEYS:
        row = payload[name]
        tolerances[name] = Tolerance(
            float(row["abs"]),
            float(row["rel"]),
            float(row.get("event_latency_abs", 0.0)),
            float(row.get("meta_rel", 0.0)),
        )
    return tolerances


def tolerance_for(name: str, tolerances: dict[str, Tolerance]) -> Tolerance:
    return tolerances[tolerance_key_for(name)]


def _event_targets():
    from tests.fuzz import targets as event_targets

    return event_targets


def load_seed() -> tuple[SeedInfo, dict]:
    """Load ``sample_data/eeglab_data.set`` once and reuse it for every case."""
    if not hasattr(load_seed, "_cache"):
        eeg = pop_loadset(str(SAMPLE_SET))
        info = SeedInfo(int(eeg["nbchan"]), int(eeg["pnts"]), float(eeg["srate"]))
        load_seed._cache = (info, eeg)  # type: ignore[attr-defined]
    return load_seed._cache  # type: ignore[attr-defined]


def materialize_eeg(case: FuzzCase) -> dict:
    """Crop a tutorial recording into the EEG described by ``case.spec``.

    Specs that only set the original crop fields keep today's continuous
    ``eeglab_data.set`` segment, including cleared events. Any other field
    keeps the cropped events from the named recording.
    """
    if is_legacy_spec(case.spec):
        eeg = _materialize_legacy(case)
    else:
        eeg = _event_targets().materialize_rich(case)
    if case.function == "identity":
        eeg["data"] = _identity_signal(np.asarray(eeg["data"]).shape)
    return eeg


def _materialize_legacy(case: FuzzCase) -> dict:
    """Crop ``sample_data/eeglab_data.set`` into a continuous segment.

    Channel indices are into the sample file, in ascending order. ``decimate``
    keeps every Nth sample and divides the sampling rate by N. A non-negative
    ``nan_channel`` is an index into that crop, not into the original file.
    Events are cleared so both sides see the same continuous segment.
    """
    info, source = load_seed()
    spec = case.spec
    if spec.decimate < 1:
        raise ValueError(f"decimate must be positive, got {spec.decimate}")
    span = spec.length * spec.decimate
    if spec.start < 0 or spec.start + span > info.n_samples:
        raise ValueError(f"crop {spec.start}:{spec.start + span} exceeds {info.n_samples} samples")
    if any(index < 0 or index >= info.n_channels for index in spec.channels):
        raise ValueError(f"channels {spec.channels} outside 0..{info.n_channels - 1}")

    eeg = _copy_eeg(source)
    sample_index = np.arange(spec.start, spec.start + span, spec.decimate)
    data = np.asarray(source["data"])
    # The sample file is float32. Both sides get this float64 copy: the bridge
    # assigns it onto EEG.data after pop_loadset (matlab_restore_input), so
    # the EEGLAB function starts on double data and eeg_checkset.m casts its
    # result to single (option_single).
    cropped = np.array(data[np.ix_(list(spec.channels), sample_index)], dtype=np.float64, copy=True)
    if case.sanity and case.function == "pop_reref":
        # Sanity checks the bridge with values whose mean is exact in float32
        # and float64, rather than with the sample recording.
        cropped = _exact_reref_signal(cropped.shape)
    if spec.flat_channel >= 0:
        cropped[spec.flat_channel, :] = 0.0
    if spec.nan_channel >= 0 and spec.nan_length > 0:
        stop = spec.nan_start + spec.nan_length
        if spec.nan_channel >= cropped.shape[0] or spec.nan_start < 0 or stop > cropped.shape[1]:
            raise ValueError("NaN span is outside the cropped data")
        cropped[spec.nan_channel, spec.nan_start : stop] = np.nan

    srate = info.srate / spec.decimate
    pnts = int(cropped.shape[1])
    chosen = [_copy_channel(source["chanlocs"][index]) for index in spec.channels]
    eeg["data"] = cropped
    eeg["chanlocs"] = np.array(chosen, dtype=object)
    eeg["nbchan"] = int(cropped.shape[0])
    eeg["pnts"] = pnts
    eeg["trials"] = 1
    eeg["srate"] = float(srate)
    eeg["xmin"] = 0.0
    eeg["xmax"] = (pnts - 1) / srate if pnts else 0.0
    eeg["times"] = np.linspace(0.0, eeg["xmax"] * 1000.0, pnts) if pnts else np.array([])
    eeg["event"] = np.array([], dtype=object)
    eeg["urevent"] = np.array([], dtype=object)
    eeg["epoch"] = np.array([])
    eeg["saved"] = "no"
    return eeg


def data_sha256(data: np.ndarray) -> str:
    array = np.ascontiguousarray(data, dtype=np.float64)
    return hashlib.sha256(array.tobytes()).hexdigest()


# EEGLAB clean_windows / fit_eeg_distribution defaults. The fuzzer does not
# override them. Short recordings reach m < 2 in the fit's width loop, and
# fit_eeg_distribution.m:126 then errors in bsxfun. clean_asr.m catches that
# and calibrates on the whole recording.
_FIT_MAX_WIDTH = 0.6 - 0.022
_FIT_MIN_WIDTH = 0.25 * _FIT_MAX_WIDTH
_FIT_WIDTH_STEP = 0.01
_CLEAN_WINDOW_OVERLAP = 0.66
_ASR_REF_WNDLEN = 1.0
# asr_calibrate's RMS window. clean_asr does not forward its processing window_len.
_ASR_CALIB_WINDOW = 0.5


def _matlab_colon(start: float, step: float, stop: float) -> np.ndarray:
    """MATLAB colon ``start:step:stop``, including the endpoint within a few ulps."""
    start = float(start)
    step = float(step)
    stop = float(stop)
    if step == 0.0 or (step > 0.0 and start > stop) or (step < 0.0 and start < stop):
        return np.array([], dtype=float)
    span = (stop - start) / step
    count = math.floor(span)
    tol = 3.0 * float(np.spacing(max(abs(start), abs(stop), abs(step)) * max(count, 1)))
    if span - count > 1.0 - tol / abs(step):
        count += 1
    values = start + step * np.arange(count + 1, dtype=float)
    if step > 0.0:
        return values[values <= stop + tol]
    return values[values >= stop - tol]


def _calibration_window_count(n_samples: int, srate: float) -> int:
    width = _ASR_REF_WNDLEN * srate
    step = width * (1.0 - _CLEAN_WINDOW_OVERLAP)
    stop = n_samples - width
    if width <= 0.0 or step <= 0.0 or stop < 1.0:
        return 0
    return int(_matlab_colon(1.0, step, stop).size)


def _clean_windows_count(n_samples: int, srate: float, window_len: float, window_overlap: float) -> int:
    """Windows in clean_windows.m's ``1:step:(S-N)`` colon."""
    width = float(window_len) * float(srate)
    if _matlab_colon(0.0, 1.0, width - 1.0).size == 0:
        return 0
    step = width * (1.0 - float(window_overlap))
    if step <= 0.0:
        step = 1.0
    stop = float(n_samples) - width
    if stop < 1.0:
        return 0
    return int(_matlab_colon(1.0, step, stop).size)


def _clean_windows_short_fit(case: FuzzCase, eeg: dict) -> bool:
    """True when fit_eeg_distribution.m:112 would index a rounded width of 1 or less."""
    if case.function != "clean_windows":
        return False
    data = np.asarray(eeg["data"])
    if data.ndim != 2:
        return False
    params = thaw_params(case.params)
    count = _clean_windows_count(
        int(data.shape[1]),
        float(eeg["srate"]),
        float(params["window_len"]),
        float(params["window_overlap"]),
    )
    return _fit_eeg_distribution_throws(count)


def _fit_eeg_distribution_throws(n_windows: int) -> bool:
    """True when EEGLAB's fit errors on this many per-channel RMS windows."""
    if n_windows <= 0:
        return False
    widths = _matlab_colon(_FIT_MAX_WIDTH, -_FIT_WIDTH_STEP, _FIT_MIN_WIDTH)
    return any(int(round_mat(n_windows * width)) < 2 for width in widths)


def _asr_rms_window_count(n_samples: int, srate: float) -> int:
    """Windows in asr_calibrate.m's ``1:N*(1-overlap):S-N`` RMS colon."""
    width = float(round_mat(_ASR_CALIB_WINDOW * srate))
    step = width * (1.0 - _CLEAN_WINDOW_OVERLAP)
    stop = n_samples - width
    if width <= 0.0 or step <= 0.0 or stop < 1.0:
        return 0
    return int(_matlab_colon(1.0, step, stop).size)


def _fit_width_reaches_zero(n_windows: int) -> bool:
    """True when asr_calibrate.m's nested fit indexes ``X(m,:)`` with m = 0.

    One window is rejected earlier with a different error. Two or three windows
    include a rounded width of 0; four or more stay at 1 or above.
    """
    if n_windows < 2:
        return False
    widths = _matlab_colon(_FIT_MAX_WIDTH, -_FIT_WIDTH_STEP, _FIT_MIN_WIDTH)
    return any(int(round_mat(n_windows * width)) == 0 for width in widths)


def compare_data(
    python_data: np.ndarray,
    oracle_data: np.ndarray,
    python_srate: float,
    oracle_srate: float,
    tolerance: Tolerance,
) -> tuple[bool, str, float, float, str]:
    """Compare outputs. ``rel`` is applied to ``max(abs(oracle), scale)``.

    ``scale`` is the RMS of the finite oracle array. Scale 0 keeps the absolute
    term and reports ``max_rel`` with the ``1e-300`` floor.
    """
    python = np.asarray(python_data, dtype=np.float64)
    oracle = np.asarray(oracle_data, dtype=np.float64)
    if python.shape != oracle.shape:
        return True, "shape", 0.0, 0.0, f"shape {python.shape} != {oracle.shape}"
    for name, left, right in (
        ("NaN", np.isnan(python), np.isnan(oracle)),
        ("+Inf", np.isposinf(python), np.isposinf(oracle)),
        ("-Inf", np.isneginf(python), np.isneginf(oracle)),
    ):
        if np.any(left != right):
            count = int(np.count_nonzero(left != right))
            return True, "nan-mask", float(count), 0.0, f"{name} mask differs at {count} samples"
    finite = np.isfinite(oracle)
    if not np.any(finite):
        return _srate_or_match(python_srate, oracle_srate, 0.0, 0.0)
    finite_oracle = oracle[finite]
    diff = np.abs(python[finite] - finite_oracle)
    magnitude = np.abs(finite_oracle)
    scale = float(np.sqrt(np.mean(np.square(finite_oracle))))
    if scale == 0.0:
        denom = np.maximum(magnitude, 1e-300)
        limit = tolerance.abs + tolerance.rel * magnitude
    else:
        denom = np.maximum(magnitude, scale)
        limit = tolerance.abs + tolerance.rel * denom
    max_abs = float(np.max(diff))
    max_rel = float(np.max(diff / denom))
    if np.any(diff > limit):
        flat = int(np.argmax(diff))
        return True, "numeric", max_abs, max_rel, f"max abs {max_abs:.3g} at finite index {flat}"
    return _srate_or_match(python_srate, oracle_srate, max_abs, max_rel)


def _same_failure(python: SideResult, oracle: SideResult, case: FuzzCase) -> bool:
    if python.error_type == oracle.error_type:
        return True
    message = (python.error_message or "").strip()
    oracle_message = (oracle.error_message or "").strip()
    if message and message == oracle_message:
        return True
    # asr_calibrate.m uses one "No enough reference data" error both when the
    # calibration is shorter than one RMS window and when fewer than two
    # windows can be formed. EEGPrep names which of those happened.
    return (
        "No enough reference data" in oracle_message
        and ("Fewer than 2 calibration windows" in message or "Not enough calibration data" in message)
        or _same_pop_select_channel_range(message, oracle_message)
        or _same_pop_select_notime(message, oracle_message)
        or _same_pop_epoch_eventindices(message, oracle_message)
        or _same_pop_epoch_filtered_eventindices(message, oracle_message, case)
        or _same_empty_rms_fit(message, oracle)
    )


def _same_empty_rms_fit(message: str, oracle: SideResult) -> bool:
    """asr_calibrate.m guards length(rms)==1 and then indexes X(1,:) in the fit.

    S == N makes ``1:step:(S-N)`` empty, so that guard does not run.
    """
    if "Fewer than 2 calibration windows" not in message or "got 0" not in message:
        return False
    return _fit_failure_stack(oracle)


def _same_pop_select_channel_range(message: str, oracle_message: str) -> bool:
    return all(marker in message.lower() for marker in ("pop_select:", "channel indices", "out of range")) and all(
        marker in oracle_message.lower() for marker in ("channel", "index", "out of range")
    )


def _same_pop_select_notime(message: str, oracle_message: str) -> bool:
    """pop_select.m rejects a notime span that misses both epoch edges."""
    if "pop_select" not in message or "notime" not in message or "epoched" not in message:
        return False
    return "not possible to remove a slice of time" in oracle_message or "Wrong notime range" in oracle_message


def _same_pop_epoch_eventindices(message: str, oracle_message: str) -> bool:
    """pop_epoch.m indexes event latencies with eventindices and errors past the end."""
    if "pop_epoch" not in message or "eventindices" not in message:
        return False
    folded = oracle_message.lower()
    return "index exceeds" in folded or "out of bound" in folded or "index out of" in folded


def _same_pop_epoch_filtered_eventindices(message: str, oracle_message: str, case: FuzzCase) -> bool:
    """pop_epoch.m keeps only the indices of events that match a type (lines 274-283).

    With a type filter and every index past the end, nothing remains and EEGLAB
    reports an empty epoch range. EEGPrep checks the indices first and names
    the valid range.
    """
    bound = re.search(r"pop_epoch: eventindices .* are outside 1\.\.(\d+)\.", message)
    if bound is None or "empty epoch range" not in oracle_message:
        return False
    params = thaw_params(case.params)
    count = int(bound.group(1))
    return bool(params.get("types")) and all(not 1 <= int(index) <= count for index in params["eventindices"])


def _oracle_filter_unavailable(oracle: SideResult) -> bool:
    # asr_calibrate.m reports this for every yulewalk failure, including a
    # missing Signal Processing Toolbox and a rejected breakpoint grid.
    if oracle.ok:
        return False
    return "yulewalk() function was not found" in (oracle.error_message or "")


def judge(
    python: SideResult,
    oracle: SideResult,
    tolerance: Tolerance,
    case: FuzzCase,
    digest: str,
    tolerances: dict[str, Tolerance] | None = None,
) -> Outcome:
    if case.function == "pipeline":
        return _judge_pipeline(python, oracle, tolerances or {}, case, digest)
    return _judge_pair(python, oracle, tolerance, case, digest, comparators_for(case.function))


def _judge_pair(
    python: SideResult,
    oracle: SideResult,
    tolerance: Tolerance,
    case: FuzzCase,
    digest: str,
    comparators: tuple[str, ...],
) -> Outcome:
    if _oracle_filter_unavailable(oracle):
        return _remember_oracle(
            _outcome(case, False, False, "oracle-infrastructure", 0.0, 0.0, oracle.error_message or "", digest),
            oracle,
        )
    if not python.ok and not oracle.ok:
        detail = (
            f"python {python.error_type}: {python.error_message}; oracle {oracle.error_type}: {oracle.error_message}"
        )
        if _same_failure(python, oracle, case):
            return _remember_oracle(_outcome(case, False, False, "both-error", 0.0, 0.0, detail, digest), oracle)
        error_class = f"exception-mismatch:{python.error_type}/{oracle.error_type}"
        return _remember_oracle(_outcome(case, True, False, error_class, 0.0, 0.0, detail, digest), oracle)
    if not python.ok:
        detail = f"python {python.error_type}: {python.error_message}"
        return _remember_oracle(
            _outcome(case, True, False, f"python-only:{python.error_type}", 0.0, 0.0, detail, digest),
            oracle,
        )
    if not oracle.ok:
        detail = f"oracle {oracle.error_type}: {oracle.error_message}"
        return _remember_oracle(
            _outcome(case, True, False, f"oracle-only:{oracle.error_type}", 0.0, 0.0, detail, digest),
            oracle,
        )
    return _compare_success(python, oracle, tolerance, case, digest, comparators)


def _compare_success(
    python: SideResult,
    oracle: SideResult,
    tolerance: Tolerance,
    case: FuzzCase,
    digest: str,
    comparators: tuple[str, ...],
) -> Outcome:
    max_abs = 0.0
    max_rel = 0.0
    known_rmbase_roundoff = False
    selected = set(comparators)

    def finish(diverged: bool, error_class: str, abs_error: float, rel_error: float, text: str) -> Outcome:
        return _attach_outputs(
            _outcome(case, diverged, True, error_class, abs_error, rel_error, text, digest),
            python,
            oracle,
        )

    if "data" in selected:
        diverged, error_class, max_abs, max_rel, detail = compare_data(
            python.data, oracle.data, float(python.srate), float(oracle.srate), tolerance
        )
        known_rmbase_roundoff = _rmbase_roundoff_is_known(case, python, oracle, error_class, max_abs)
        if known_rmbase_roundoff:
            diverged, error_class, max_abs, max_rel, detail = _srate_or_match(
                float(python.srate), float(oracle.srate), max_abs, max_rel
            )
        if diverged:
            return finish(True, error_class, max_abs, max_rel, detail)
    if "events" in selected:
        diverged, error_class, detail = _compare_events(python, oracle, tolerance)
        if diverged:
            return finish(True, error_class, 0.0, 0.0, detail)
    if "mask" in selected:
        diverged, error_class, detail = _compare_masks(python, oracle)
        if diverged:
            return finish(True, error_class, 0.0, 0.0, detail)
    if "meta" in selected:
        diverged, error_class, detail = _compare_meta(python, oracle, tolerance)
        if diverged:
            return finish(True, error_class, 0.0, 0.0, detail)
    if "extra" in selected:
        diverged, error_class, detail = _compare_extra(python, oracle)
        if diverged:
            return finish(True, error_class, 0.0, 0.0, detail)
    detail = _RMBASE_ROUNDOFF_DETAIL if known_rmbase_roundoff else "match"
    return finish(False, "match", max_abs, max_rel, detail)


def _judge_pipeline(
    python: SideResult, oracle: SideResult, tolerances: dict[str, Tolerance], case: FuzzCase, digest: str
) -> Outcome:
    if not python.steps and not oracle.steps:
        return _judge_pair(python, oracle, Tolerance(0.0, 0.0), case, digest, ("data",))
    count = min(len(python.steps), len(oracle.steps))
    last_abs = 0.0
    last_rel = 0.0
    last_detail = "match"
    for index in range(count):
        name, left = python.steps[index]
        _name, right = oracle.steps[index]
        if left.halt == "known-divergence" and right.halt == "known-divergence":
            return _outcome(
                case,
                False,
                True,
                "match",
                last_abs,
                last_rel,
                f"{name}: known divergence: continuous pop_rmbase with a boundary and pointrange starting after sample 1",
                digest,
            )
        params = case.pipeline[index][1] if index < len(case.pipeline) else ()
        step_case = FuzzCase(name, case.spec, params)
        outcome = _judge_pair(
            left, right, _pipeline_tolerance(name, tolerances), step_case, digest, PIPELINE_COMPARATORS
        )
        if outcome.error_class == "both-error":
            return _outcome(case, False, False, f"{name}:both-error", 0.0, 0.0, outcome.detail, digest)
        if outcome.error_class == "oracle-infrastructure":
            return _outcome(case, False, False, f"{name}:oracle-infrastructure", 0.0, 0.0, outcome.detail, digest)
        if outcome.diverged or outcome.error_class != "match":
            return _carry_outputs(
                _outcome(
                    case,
                    outcome.diverged,
                    outcome.both_ok,
                    f"{name}:{outcome.error_class}",
                    outcome.max_abs,
                    outcome.max_rel,
                    outcome.detail,
                    digest,
                ),
                outcome,
            )
        last_abs = outcome.max_abs
        last_rel = outcome.max_rel
        if outcome.detail == _RMBASE_ROUNDOFF_DETAIL:
            last_detail = f"{name}: {outcome.detail}"
    if len(python.steps) != len(oracle.steps):
        return _outcome(
            case,
            True,
            False,
            "step-count",
            0.0,
            0.0,
            f"python steps {len(python.steps)} != oracle steps {len(oracle.steps)}",
            digest,
        )
    return _outcome(case, False, True, "match", last_abs, last_rel, last_detail, digest)


def _pipeline_tolerance(name: str, tolerances: dict[str, Tolerance]) -> Tolerance:
    base = tolerance_for(name, tolerances)
    if base.meta_rel:
        return base
    return Tolerance(base.abs, base.rel, base.event_latency_abs, PIPELINE_META_REL)


class PythonBackend:
    """Run the EEGPrep implementation of a fuzz case."""

    def run(self, case: FuzzCase, eeg: dict) -> SideResult:
        try:
            return side_from_call(dispatch_python(case, eeg))
        except Exception as exc:
            return side_from_error(exc)


class MatlabBackend:
    """Run the matching EEGLAB function through the matlab-batch shim."""

    def __init__(self):
        self._engine = None

    def run(self, case: FuzzCase, eeg: dict) -> SideResult:
        try:
            return side_from_call(dispatch_matlab(self.engine(), case, eeg))
        except Exception as exc:
            return side_from_error(exc)

    def engine(self):
        if self._engine is None:
            self._engine = connect_matlab()
        return self._engine


class FakeOracle:
    """Stand-in oracle for tests and local runs without MATLAB.

    ``match`` repeats the Python result. ``survey-diverge`` does that for
    sanity cases and adds 1 to later successful outputs. ``sanity-fail``
    errors on every case.
    """

    def __init__(self, mode: str, python_backend: PythonBackend):
        self.mode = mode
        self.python_backend = python_backend

    def run(self, case: FuzzCase, eeg: dict) -> SideResult:
        if self.mode == "sanity-fail":
            return side_from_error(RuntimeError("fuzz sanity bridge failed"))
        result = self.python_backend.run(case, eeg)
        if self.mode == "match" or case.sanity or not result.ok or result.data is None:
            return result
        if self.mode == "survey-diverge":
            data = np.array(result.data + 1.0, copy=True)
            steps = result.steps
            if steps:
                name, last = steps[-1]
                if last.data is not None:
                    last = replace(last, data=np.array(last.data + 1.0, copy=True))
                    steps = steps[:-1] + ((name, last),)
            return replace(result, data=data, steps=steps)
        raise ValueError(f"unknown fake mode {self.mode}")


_CALL_START = ("args = load(", "args.args = {};")
_RESTORE_MARK = "EEG.data = eegprep_input.eegprep_input_data"
_TARGET_CALL = re.compile(r"(?:\[OUT\d|OUT) = ")


def load_seen_input(path: str) -> np.ndarray:
    """Load ``EEG.data`` as the class MATLAB holds.

    ``save -v7`` packs an integer-valued double into smaller storage. The
    array class stays double, and that is the dtype the comparison uses.
    """
    saved = scipy.io.loadmat(path, squeeze_me=False, mat_dtype=True)
    return np.array(saved["eegprep_seen_data"], copy=True)


def _capture_seen_input(engine) -> np.ndarray:
    """Save the restored ``EEG.data`` and load the class MATLAB holds."""
    descriptor, name = tempfile.mkstemp(suffix=".seen.mat")
    os.close(descriptor)
    path = Path(name)
    try:
        quoted = str(path).replace("'", "''")
        engine.eval(
            f"eegprep_seen_data = EEG.data; save('{quoted}', 'eegprep_seen_data', '-v7'); clear eegprep_seen_data",
            nargout=0,
        )
        return load_seen_input(str(path))
    finally:
        path.unlink(missing_ok=True)


class _InputObserver:
    """Record the restored input and the target call's caught error.

    The package wrapper restores the double array and then keeps round-tripping
    the result. Those later evals replace ``BatchEngine.last_caught_error``, so
    the harness records the target call here.
    """

    def __init__(self, engine):
        self._engine = engine
        self.last_input_data = None
        self.last_caught_error = None

    def eval(self, statement, nargout=0, **kwargs):
        if statement.startswith(_CALL_START):
            self.last_input_data = None
            self.last_caught_error = None
        result = self._engine.eval(statement, nargout=nargout, **kwargs)
        if _RESTORE_MARK in statement:
            self.last_input_data = _capture_seen_input(self._engine)
        elif _TARGET_CALL.search(statement):
            self.last_caught_error = self._engine.last_caught_error
        return result

    def __getattr__(self, name):
        return getattr(self._engine, name)


def connect_matlab():
    """Attach ``matlab.engine`` to the served matlab-batch directory."""
    batch = os.environ.get("EEGPREP_MATLAB_BATCH_DIR")
    if not batch:
        raise RuntimeError(
            "EEGPREP_MATLAB_BATCH_DIR is not set. Start matlab-batch with tests/matlab/eegprep_batch_engine_serve.m."
        )
    install(batch)
    os.environ.setdefault("EEGPREP_EEGLAB_ROOT", str(REPO_ROOT / "src" / "eegprep" / "eeglab"))
    engine = get_eeglab()
    engine.engine = _InputObserver(engine.engine)
    require_single_precision(engine.engine)
    return engine


def default_strategies() -> dict:
    if not hasattr(default_strategies, "_cache"):
        info, _eeg = load_seed()
        default_strategies._cache = build_strategies(info)  # type: ignore[attr-defined]
    return default_strategies._cache  # type: ignore[attr-defined]


def _identity_case() -> FuzzCase:
    return FuzzCase("identity", EEGSpec((0, 1), 0, 8, 1, -1, 0, 0), freeze_params({}), sanity=True)


def _transport_sanity() -> list[FuzzCase]:
    return [_identity_case()]


def _ensure_transport_sanity(cases: list[FuzzCase]) -> list[FuzzCase]:
    if any(case.function == "identity" for case in cases):
        return cases
    return [*_transport_sanity(), *cases]


def _original_sanity() -> list[FuzzCase]:
    info, _eeg = load_seed()
    spec = EEGSpec(
        channels=tuple(range(info.n_channels)),
        start=0,
        length=min(1024, info.n_samples),
        decimate=1,
        nan_channel=-1,
        nan_start=0,
        nan_length=0,
    )
    return [
        FuzzCase("pop_eegfiltnew", spec, _filter_sanity(), sanity=True),
        FuzzCase("pop_reref", spec, _reref_sanity(), sanity=True),
        FuzzCase("pop_resample", spec, freeze_params({"freq": 96}), sanity=True),
        FuzzCase("clean_asr", spec, _asr_sanity(), sanity=True),
    ]


def default_sanity() -> list[FuzzCase]:
    return [*_original_sanity(), *_event_targets().extra_sanity(EEGSpec, FuzzCase)]


def draw_cases(function: str, *, seed_value: int, examples: int) -> list[FuzzCase]:
    """Draw the nightly case list for one function. The same seed redraws it."""
    strategies = default_strategies()
    if function not in strategies:
        strategies = _with_event_strategies(strategies)
    return _generate_cases(strategies[function], seed_value, examples, function)


def _generate_cases(builder, seed_value: int, examples: int, function: str) -> list[FuzzCase]:
    cases = []
    for index in range(examples):
        draw = Draw(mix_seed(seed_value, function, index))
        cases.append(replace(builder(draw), trace=tuple(draw.trace)))
    return cases


def shrink_case(builder, case: FuzzCase, signature: str, evaluate, budget: int) -> FuzzCase:
    """Move one failing case toward the low end of each recorded draw."""
    counter = {"n": 0}
    best = case

    def attempt(values: list[int]) -> FuzzCase | None:
        draw = Draw(0, forced=tuple(values))
        candidate = replace(builder(draw), trace=tuple(draw.trace))
        outcome = evaluate(candidate, budget=budget, counter=counter)
        if outcome is not None and outcome.diverged and outcome.signature == signature:
            return candidate
        return None

    progressed = True
    while progressed and best.trace and counter["n"] < budget:
        progressed = False
        ranked = sorted(
            range(len(best.trace)),
            key=lambda index: best.trace[index][0] - best.trace[index][1],
            reverse=True,
        )
        for index in ranked:
            if counter["n"] >= budget or index >= len(best.trace):
                break
            value, low, _high = best.trace[index]
            if value <= low:
                continue
            lo = low
            hi = value
            while lo + 1 < hi and counter["n"] < budget:
                mid = (lo + hi) // 2
                trial = [item[0] for item in best.trace]
                if index >= len(trial):
                    break
                trial[index] = mid
                found = attempt(trial)
                if found is not None and found != best:
                    best = found
                    progressed = True
                    break
                lo = mid
            if progressed:
                break
    return best


def run_session(
    *,
    seed_value: int,
    output_dir: Path,
    examples: int = 6,
    shrink_budget: int = 12,
    max_shrinks: int = 4,
    issue_cap: int = 3,
    python_backend=None,
    oracle_backend=None,
    strategies: dict | None = None,
    sanity: list[FuzzCase] | None = None,
    materialize: Materialize | None = None,
    tolerances: dict[str, Tolerance] | None = None,
    tracker=None,
    run_url: str = "",
    summary_path: Path | None = None,
    functions: tuple[str, ...] | None = None,
) -> SessionResult:
    """Run sanity, then a seeded survey, then shrink confirmed divergences."""
    if oracle_backend is None:
        oracle_backend = MatlabBackend()
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("fuzz seed %s", seed_value)
    (output_dir / "seed.txt").write_text(f"{seed_value}\n")

    python_backend = python_backend or PythonBackend()
    injected = strategies is not None
    caller_sanity = sanity
    strategies = dict(strategies or default_strategies())
    materialize = materialize or materialize_eeg
    tolerances = tolerances or load_tolerances()
    cache: dict[FuzzCase, Outcome] = {}

    def evaluate(case: FuzzCase, *, fresh: bool = False, budget: int | None = None, counter: dict | None = None):
        if not fresh and case in cache:
            return cache[case]
        if budget is not None and counter is not None and counter["n"] >= budget:
            return None
        if counter is not None:
            counter["n"] += 1
        outcome = evaluate_case(case, materialize, python_backend, oracle_backend, tolerances)
        cache[case] = outcome
        logger.info(
            "%s sanity=%s diverged=%s class=%s abs=%s rel=%s",
            outcome.report,
            case.sanity,
            outcome.diverged,
            outcome.error_class,
            outcome.max_abs,
            outcome.max_rel,
        )
        return outcome

    counts = {name: {"examples": 0, "divergences": 0} for name in FUNCTION_ROWS}

    def sanity_failure(cases: list[FuzzCase]) -> SessionResult | None:
        rows = []
        for case in cases:
            outcome = evaluate(case)
            if not outcome.both_ok or outcome.diverged:
                rows.append({"function": outcome.report, "error_class": outcome.error_class, "detail": outcome.detail})
        if not rows:
            return None
        for row in rows:
            logger.error("fuzz sanity %s %s: %s", row["function"], row["error_class"], row["detail"])
        logger.error("fuzz sanity failed; not surveying and not filing issues")
        result = SessionResult(seed_value, False, counts, [], output_dir, rows, [], [], [])
        _write_reports(result, summary_path, tracker, run_url, "sanity", issue_cap)
        return result

    def survey_names(names: list[str]) -> tuple[list[Outcome], list[Outcome]]:
        survey: list[Outcome] = []
        for name in names:
            if name not in strategies:
                continue
            found: list[Outcome] = []
            for case in _generate_cases(strategies[name], seed_value, examples, name):
                outcome = evaluate(case)
                if outcome is not None:
                    found.append(outcome)
            survey.extend(found)
        by_signature: dict[str, Outcome] = {}
        for outcome in survey:
            if outcome.diverged and outcome.signature not in by_signature:
                by_signature[outcome.signature] = outcome
        ordered = sorted(by_signature.values(), key=lambda item: item.max_abs, reverse=True)[:max_shrinks]
        confirmed: list[Outcome] = []
        for original in ordered:
            strategy_name = original.report if original.report in strategies else original.case.function
            shrunk = shrink_case(
                strategies[strategy_name],
                original.case,
                original.signature,
                evaluate,
                shrink_budget,
            )
            fresh = evaluate(shrunk, fresh=True)
            if fresh.diverged and fresh.report == original.report and fresh.error_class == original.error_class:
                fresh.confirmed = True
                confirmed.append(fresh)
                logger.info("shrunk %s -> %s", original.signature, fresh.signature)
            else:
                logger.info("unconfirmed %s", original.signature)
        return survey, confirmed

    selected = list(functions) if functions else list(FUNCTION_NAMES)
    if injected:
        selected = [name for name in FUNCTION_NAMES if name in strategies]
        sanity_cases = caller_sanity if caller_sanity is not None else _ensure_transport_sanity(default_sanity())
        failed = sanity_failure(sanity_cases)
        if failed is not None:
            return failed
        survey, confirmed = survey_names(selected)
    else:
        original_names = [name for name in selected if name in _ORIGINAL_FUNCTIONS]
        extra_names = [name for name in selected if name not in _ORIGINAL_FUNCTIONS]
        if caller_sanity is None:
            original_cases = [case for case in _original_sanity() if case.function in original_names]
        else:
            original_cases = [case for case in caller_sanity if case.function in original_names]
        if caller_sanity is None:
            original_cases = _ensure_transport_sanity(original_cases)
        failed = sanity_failure(original_cases)
        if failed is not None:
            return failed
        survey, confirmed = survey_names(original_names)
        if extra_names:
            strategies = _with_event_strategies(strategies)
            if caller_sanity is None:
                extra_cases = [
                    case for case in _event_targets().extra_sanity(EEGSpec, FuzzCase) if case.function in extra_names
                ]
            else:
                extra_cases = [case for case in caller_sanity if case.function in extra_names]
            failed = sanity_failure(extra_cases)
            if failed is not None:
                return failed
            extra_survey, extra_confirmed = survey_names(extra_names)
            survey.extend(extra_survey)
            confirmed.extend(extra_confirmed)

    for outcome in survey:
        row = counts[outcome.report]
        row["examples"] += 1
        if outcome.diverged:
            row["divergences"] += 1
    for outcome in confirmed:
        eeg = materialize(outcome.case)
        write_repro(output_dir / "repros", outcome, seed_value, eeg)
    for outcome in survey:
        if outcome.diverged or not (outcome.oracle_identifier or outcome.oracle_stack):
            continue
        write_repro(output_dir / "repros", outcome, seed_value, materialize(outcome.case))

    result = SessionResult(seed_value, True, counts, confirmed, output_dir, [], [], [], [])
    _write_reports(result, summary_path, tracker, run_url, "tracker" if tracker else "skipped", issue_cap)
    return result


def run_repro(
    path: Path | str, *, python_backend=None, oracle_backend=None, materialize: Materialize | None = None
) -> Outcome:
    """Re-run a saved repro against the oracle and check the saved input hash."""
    payload = json.loads(Path(path).read_text())
    case = case_from_payload(payload)
    if oracle_backend is None:
        oracle_backend = MatlabBackend()
    outcome = evaluate_case(
        case,
        materialize or materialize_eeg,
        python_backend or PythonBackend(),
        oracle_backend,
        load_tolerances(),
    )
    expected = payload.get("input_sha256", "")
    if expected and outcome.input_sha256 != expected:
        raise RuntimeError(f"input hash {outcome.input_sha256} does not match saved {expected}")
    return outcome


def case_from_payload(payload: dict) -> FuzzCase:
    spec = dict(payload["spec"])
    spec["channels"] = tuple(spec["channels"])
    if "drop_xyz" in spec:
        spec["drop_xyz"] = tuple(int(index) for index in spec["drop_xyz"])
    if "boundaries" in spec:
        spec["boundaries"] = tuple(tuple(float(item) for item in bound) for bound in spec["boundaries"])
    pipeline = tuple((name, freeze_params(params)) for name, params in payload.get("pipeline", ()))
    return FuzzCase(
        payload["function"],
        EEGSpec(**spec),
        freeze_params(payload["params"]),
        bool(payload.get("sanity", False)),
        pipeline,
    )


def write_repro(directory: Path, outcome: Outcome, seed_value: int, eeg: dict) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    stem = repro_stem(outcome.signature) or f"known-{outcome.case.function}-{outcome.input_sha256[:16]}"
    json_path = directory / f"{stem}.json"
    outcome.repro_command = _repro_command(json_path)
    payload = {
        "signature": outcome.signature,
        "seed": seed_value,
        "function": outcome.case.function,
        "report": outcome.report,
        "spec": spec_to_json(outcome.case.spec),
        "params": outcome.params,
        "max_abs": outcome.max_abs,
        "max_rel": outcome.max_rel,
        "error_class": outcome.error_class,
        "detail": outcome.detail,
        "input_sha256": outcome.input_sha256,
        "command": outcome.repro_command,
        "cause": outcome.cause,
        "oracle_identifier": outcome.oracle_identifier,
        "oracle_stack": outcome.oracle_stack,
        "reference_samples": outcome.reference_samples,
        "reference_tolerances": outcome.reference_tolerances,
        "oracle_returned_input": outcome.oracle_returned_input,
    }
    if outcome.case.pipeline:
        payload["pipeline"] = [[name, thaw_params(params)] for name, params in outcome.case.pipeline]
    python_name = _save_compared_output(directory, stem, "python", outcome.python_output)
    oracle_name = _save_compared_output(directory, stem, "oracle", outcome.oracle_output)
    if python_name:
        payload["python_output"] = python_name
    if oracle_name:
        payload["oracle_output"] = oracle_name
    json_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    np.save(directory / f"{stem}.npy", np.asarray(eeg["data"]))
    return json_path


def render_summary(result: SessionResult) -> str:
    lines = [
        f"# Fuzz seed {result.seed}",
        "",
        f"Harness: {'ok' if result.harness_ok else 'FAILED sanity'}",
        "",
        "| Function | Examples | Divergences |",
        "| --- | --- | --- |",
    ]
    for name in FUNCTION_ROWS:
        row = result.functions[name]
        lines.append(f"| {name} | {row['examples']} | {row['divergences']} |")
    if result.sanity:
        lines.extend(["", "## Sanity", ""])
        for row in result.sanity:
            lines.append(f"- {row['function']}: {row['error_class']}: {row['detail']}")
    if result.divergences:
        lines.extend(["", "## Confirmed", ""])
        for outcome in result.divergences:
            lines.append(
                f"- `{outcome.signature}` abs={outcome.max_abs} rel={outcome.max_rel} `{outcome.repro_command}`"
            )
    if result.unfiled:
        lines.extend(["", "Unfiled: " + ", ".join(result.unfiled)])
    lines.append("")
    return "\n".join(lines)


def build_strategies(info: SeedInfo) -> dict:
    """Case builders for the original nightly targets.

    Each builder reads only ``Draw``. The first choice is the common call, so
    shrinking walks toward that call.
    """

    def eegfiltnew(draw: Draw):
        user = _user_bias(draw)
        if not user and draw.choice((False, False, False, True)):
            spec = _draw_epoched_spec(draw)
            srate = _event_targets().recording(spec.source).srate
            params = _filter_edges(draw, "lowpass", srate / 2.0)
            params.update({"filtorder": 40, "minphase": False, "usefftfilt": False})
        else:
            spec = _draw_spec(draw, info, user)
            params = _draw_filter(draw, info.srate / spec.decimate, len(spec.channels), user)
        return FuzzCase("pop_eegfiltnew", spec, freeze_params(params))

    def reref(draw: Draw):
        user = _user_bias(draw)
        spec = _draw_spec(draw, info, user)
        return FuzzCase("pop_reref", spec, freeze_params(_draw_reref(draw, len(spec.channels), user)))

    def resample(draw: Draw):
        user = _user_bias(draw)
        if draw.choice((False, False, False, True)):
            spec = _draw_epoched_spec(draw)
            srate = _event_targets().recording(spec.source).srate
        else:
            spec = _draw_spec(draw, info, user)
            srate = info.srate / spec.decimate
        return FuzzCase("pop_resample", spec, freeze_params(_draw_resample(draw, srate, user)))

    def asr(draw: Draw):
        user = _user_bias(draw)
        # 32 Hz makes the default ASR breakpoints non-monotonic. clean_asr raises.
        spec = _draw_spec(draw, info, user, max_decimate=2)
        return FuzzCase("clean_asr", spec, freeze_params(_draw_asr(draw, "clean_asr", user)))

    def rawdata(draw: Draw):
        user = _user_bias(draw)
        # The GUI and bids presets need several 1 s windows. 32 Hz is below the ASR filter.
        spec = _draw_spec(draw, info, user, min_seconds=8.0, max_decimate=2)
        return FuzzCase("clean_asr", spec, freeze_params(_draw_asr(draw, "clean_rawdata", user)))

    return {
        "pop_eegfiltnew": eegfiltnew,
        "pop_reref": reref,
        "pop_resample": resample,
        "clean_asr": asr,
        "pop_clean_rawdata": rawdata,
    }


def _with_event_strategies(strategies: dict) -> dict:
    info, _eeg = load_seed()
    merged = dict(strategies)
    merged.update(_event_targets().extra_strategies(info, EEGSpec, FuzzCase, freeze_params))
    return merged


def _explicit_reref_nan_is_oracle_defect(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """True when the only gap is EEGLAB's ``refmatrix * data`` spreading NaNs."""
    if case.function != "pop_reref" or not python.ok or not oracle.ok or python.data is None or oracle.data is None:
        return False
    params = thaw_params(case.params)
    ref = [int(index) for index in params["ref"]]
    if not ref:
        return False
    data = np.asarray(eeg["data"], dtype=np.float64)
    if data.ndim != 2:
        return False
    exclude = [int(index) for index in params.get("exclude") or ()]
    keepref = str(params.get("keepref") or "off")
    subtraction = _explicit_reref(data, ref, exclude, keepref, matrix=False)
    matrix = _explicit_reref(data, ref, exclude, keepref, matrix=True)
    python_gap, *_rest = compare_data(python.data, subtraction, float(python.srate), float(python.srate), tolerance)
    oracle_gap, *_rest = compare_data(oracle.data, matrix, float(oracle.srate), float(oracle.srate), tolerance)
    return not python_gap and not oracle_gap


def _stale_zero_trials_detail(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> str | None:
    """Name the known gap when a stored ``trials`` of 0 reaches ``eeg_eegrej``.

    ``eeg_checkset.m`` lines 440-449 drop latencies above ``pnts*trials+1``
    before lines 821-826 set ``trials`` from ``size(data,3)``. Lines 792-827
    skip that correction when ``EEG.data`` is empty, so rejecting every
    sample leaves the stored 0. EEGPrep sets ``trials`` from the data shape
    first. A data mismatch is still filed, as is a trials gap while samples
    remain.
    """
    if case.function != "eeg_eegrej" or not python.ok or not oracle.ok:
        return None
    if python.data is None or oracle.data is None or python.srate is None or oracle.srate is None:
        return None
    stored = eeg.get("trials")
    if isinstance(stored, bool) or not isinstance(stored, (int, float, np.integer, np.floating)):
        return None
    if int(stored) != 0:
        return None
    data_gap, *_rest = compare_data(python.data, oracle.data, float(python.srate), float(oracle.srate), tolerance)
    if data_gap:
        return None
    if python.events != oracle.events:
        kept = tuple(event for event in python.events if event[1] <= 1)
        if kept == oracle.events and len(python.events) > len(oracle.events):
            return "known difference: eeg_eegrej keeps events when trials was 0"
        return None
    if python.pnts != 0 or python.trials != 1 or oracle.trials != 0:
        return None
    meta_gap, *_rest = _compare_meta(python, replace(oracle, trials=python.trials), tolerance)
    if meta_gap:
        return None
    return "known difference: eeg_eegrej reports one trial when the stored trials value was 0"


def _scalar_valuelim_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """True when a one-element ``valuelim`` rejected every EEGLAB epoch.

    ``pop_epoch.m`` line 224 passes a scalar through. ``epoch.m`` lines 133-136
    read the upper bound only after the minimum is above the first element.
    EEGPrep keeps epochs whose samples lie strictly inside ± that value, and
    the window's channel and point counts still match.
    """
    if case.function != "pop_epoch" or not python.ok or not oracle.ok:
        return False
    if python.data is None or oracle.data is None or oracle.trials != 0:
        return False
    valuelim = thaw_params(case.params).get("valuelim")
    if not isinstance(valuelim, (list, tuple)) or len(valuelim) != 1:
        return False
    oracle_data = np.asarray(oracle.data)
    if oracle_data.ndim != 3 or oracle_data.shape[2] != 0:
        return False
    plane = _kept_epoch_plane(python.data)
    if plane != (int(oracle_data.shape[0]), int(oracle_data.shape[1])):
        return False
    limit = abs(float(valuelim[0]))
    return bool(np.all(np.abs(np.asarray(python.data)) < limit))


def _kept_epoch_plane(data: np.ndarray) -> tuple[int, int] | None:
    array = np.asarray(data)
    if array.ndim == 2 and array.shape[0] > 0 and array.shape[1] > 0:
        return int(array.shape[0]), int(array.shape[1])
    if array.ndim == 3 and array.shape[0] > 0 and array.shape[1] > 0 and array.shape[2] > 0:
        return int(array.shape[0]), int(array.shape[1])
    return None


def _duplicate_trial_order_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """True when the only gap is unique_bc keeping the last repeated trial."""
    if case.function != "pop_select" or not python.ok or not oracle.ok:
        return False
    if python.data is None or oracle.data is None:
        return False
    params = thaw_params(case.params)
    if str(params.get("sorttrial", "on")).lower() != "off":
        return False
    raw = params.get("trial") or []
    if isinstance(raw, (int, float, np.integer, np.floating)):
        raw = [raw]
    trials = [int(value) for value in raw]
    if len(trials) == len(set(trials)):
        return False
    first = _unique_trial_order(trials, keep_last=False)
    last = _unique_trial_order(trials, keep_last=True)
    if first == last:
        return False

    def selected(order: list[int]) -> SideResult:
        rewritten = dict(params)
        rewritten["trial"] = order
        rewritten["sorttrial"] = "off"
        selected_case = FuzzCase("pop_select", case.spec, freeze_params(rewritten), sanity=case.sanity)
        return side_from_call(python_select(selected_case, copy.deepcopy(eeg)))

    comparators = comparators_for("pop_select")
    first_gap = _judge_pair(python, selected(first), tolerance, case, "dup", comparators)
    last_gap = _judge_pair(oracle, selected(last), tolerance, case, "dup", comparators)
    return not first_gap.diverged and not last_gap.diverged


def _rmbase_roundoff_is_known(
    case: FuzzCase, python: SideResult, oracle: SideResult, error_class: str, max_abs: float
) -> bool:
    """Accept #542 roundoff after the successful-output numeric comparison.

    ``pop_rmbase.m:201-203`` subtracts per-channel means. The #542 MATLAB
    capture differed by less than eps * max(1, output magnitude); four eps
    allows a few rounding steps without adopting a platform's summation order.
    Shape and finite masks have already matched when the class is numeric.
    """
    if case.function != "pop_rmbase" or error_class != "numeric":
        return False
    left = np.asarray(python.data, dtype=np.float64)
    right = np.asarray(oracle.data, dtype=np.float64)
    finite = np.isfinite(left)
    if not np.array_equal(left[~finite], right[~finite], equal_nan=True):
        return False
    magnitude = max(1.0, float(np.max(np.abs(left[finite]))), float(np.max(np.abs(right[finite]))))
    return max_abs <= _RMBASE_ROUNDOFF_EPS_FACTOR * np.finfo(np.float64).eps * magnitude


def _rmbase_mean_branch_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """True when EEGLAB used ``mean()`` and that output matches the oracle.

    ``pop_rmbase.m`` lines 176-198 use ``nan_mean`` and boundary segments only
    when the data are continuous and the first event type is text. Line 202
    uses ``mean()`` otherwise, so a baseline NaN fills the channel.
    """
    if case.function != "pop_rmbase" or not python.ok or not oracle.ok or oracle.data is None or oracle.srate is None:
        return False
    if not _rmbase_mean_can_differ(eeg):
        return False
    expected = _eeglab_rmbase_mean(eeg, thaw_params(case.params))
    if expected is None:
        return False
    gap, *_rest = compare_data(oracle.data, expected, float(oracle.srate), float(oracle.srate), tolerance)
    return not gap


def _rmbase_mean_can_differ(eeg: dict) -> bool:
    trials = eeg.get("trials", 1)
    if isinstance(trials, (int, float, np.integer, np.floating)) and not isinstance(trials, bool) and int(trials) > 1:
        return True
    events = _event_dicts(eeg)
    if not events:
        return True
    return not _first_type_is_numeric(events) and not isinstance(events[0].get("type"), (str, bytes))


def _event_dicts(eeg: dict) -> list[dict]:
    raw = eeg.get("event")
    if raw is None:
        return []
    if isinstance(raw, np.ndarray):
        raw = list(raw.ravel())
    elif not isinstance(raw, (list, tuple)):
        return []
    rows = []
    for event in raw:
        item = event.item() if isinstance(event, np.ndarray) and event.shape == () else event
        if isinstance(item, dict):
            rows.append(item)
    return rows


def _eeglab_rmbase_mean(eeg: dict, params: dict) -> np.ndarray | None:
    data = np.array(np.asarray(eeg["data"]), dtype=np.float64, copy=True)
    if data.ndim not in {2, 3}:
        return None
    pnts = data.shape[1]
    timerange = list(params.get("timerange") or [])
    pointrange = list(params.get("pointrange") or [])
    if timerange:
        times = np.asarray(eeg.get("times"), dtype=float).ravel()
        if times.size != pnts:
            return None
        indices = np.flatnonzero((times >= float(timerange[0])) & (times <= float(timerange[-1])))
    elif pointrange:
        points = np.asarray(pointrange, dtype=int)
        points = points[(points >= 1) & (points <= pnts)]
        indices = np.unique(points - 1)
    else:
        indices = np.arange(pnts)
    if indices.size == 0:
        return None
    chanlist = list(params.get("chanlist") or [])
    channels = [int(channel) - 1 for channel in chanlist] if chanlist else list(range(data.shape[0]))
    if any(channel < 0 or channel >= data.shape[0] for channel in channels):
        return None
    if data.ndim == 2:
        means = np.mean(data[np.ix_(channels, indices)], axis=1)
        data[channels, :] -= means[:, None]
    else:
        means = np.mean(data[channels][:, indices, :], axis=1)
        data[channels, :, :] -= means[:, None, :]
    return data


def _unique_trial_order(trials: list[int], *, keep_last: bool) -> list[int]:
    positions: dict[int, int] = {}
    for index, trial in enumerate(trials):
        if keep_last or trial not in positions:
            positions[trial] = index
    return [trials[index] for index in sorted(positions.values())]


def _asr_short_calibration_is_oracle_defect(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """True when EEGLAB fell back to all-data ASR after fit_eeg_distribution threw."""
    if case.function != "clean_asr" or not python.ok or not oracle.ok or oracle.data is None:
        return False
    params = thaw_params(case.params)
    if "ref_maxbadchannels" not in params or isinstance(params["ref_maxbadchannels"], str):
        return False
    if not _fit_eeg_distribution_throws(_calibration_window_count(int(eeg["pnts"]), float(eeg["srate"]))):
        return False
    fallback_params = dict(params)
    fallback_params["ref_maxbadchannels"] = "off"
    fallback = dispatch_python(FuzzCase(case.function, case.spec, freeze_params(fallback_params)), copy.deepcopy(eeg))
    fallback_gap, *_rest = compare_data(
        fallback["data"], oracle.data, float(eeg["srate"]), float(oracle.srate), tolerance
    )
    return not fallback_gap


def _effective_reference_tolerances(params: dict) -> tuple[float, float]:
    """Tolerances the call actually uses.

    ``pop_clean_rawdata`` leaves ``clean_artifacts``'s ``[-inf, 5.5]``.
    A direct ``clean_asr`` draw passes ``[-3.5, 5.5]``.
    """
    if params.get("entry") == "clean_rawdata":
        return (-np.inf, 5.5)
    return (-3.5, 5.5)


def _selected_reference_length(eeg: dict, params: dict) -> int:
    """Samples passed to calibration.

    A ``clean_windows`` ``ValueError`` uses the whole recording, as
    ``clean_asr.m`` does in its catch. A short selection is not replaced;
    ``asr_calibrate`` errors when it is shorter than one RMS window.
    """
    full = int(eeg["pnts"])
    ref = params["ref_maxbadchannels"]
    if isinstance(ref, str) or ref is None:
        return full
    try:
        cleaned, _mask = clean_windows(
            copy.deepcopy(eeg),
            float(ref),
            _effective_reference_tolerances(params),
            1.0,
        )
    except ValueError:
        return full
    return int(cleaned["pnts"])


def _fit_failure_stack(oracle: SideResult) -> bool:
    """True when the captured stack is the ``X(m,:)`` fit index error."""
    if "fit_eeg_distribution" not in (oracle.error_stack or ""):
        return False
    identifier = oracle.error_identifier or ""
    message = oracle.error_message or ""
    return (
        identifier == "MATLAB:badsubscript"
        or "Index in position 1 is invalid" in message
        or "Index in position 1 exceeds array bounds" in message
    )


def _zero_width_reference(eeg: dict, params: dict) -> bool:
    length = _selected_reference_length(eeg, params)
    return _fit_width_reaches_zero(_asr_rms_window_count(length, float(eeg["srate"])))


def _asr_zero_width_index_is_known(case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult) -> bool:
    """EEGLAB's calibration RMS fit indexes a zero window width and errors.

    Reference selection off uses the whole recording. Automatic selection uses
    the length actually kept. That path also requires the fit stack, so a
    different index error is not swallowed. EEGPrep raises ``ASRCalibrationError``
    for the same grid.
    """
    if case.function != "clean_asr" or python.ok or oracle.ok:
        return False
    if python.error_type != "ASRCalibrationError" or "fit width" not in (python.error_message or ""):
        return False
    if "Index in position 1 is invalid" not in (oracle.error_message or ""):
        return False
    params = thaw_params(case.params)
    if params.get("entry") == "clean_rawdata":
        return False
    if not isinstance(params["ref_maxbadchannels"], str) and not _fit_failure_stack(oracle):
        return False
    return _zero_width_reference(eeg, params)


def _burst_stage_skipped(eeg: dict, params: dict) -> np.ndarray:
    """``pop_clean_rawdata`` with burst repair off and the case's other options."""
    cleaned = _pop_clean_rawdata_variant(eeg, params, BurstCriterion="off")
    return np.asarray(cleaned["data"], dtype=np.float64)


def _pop_clean_rawdata_variant(eeg: dict, params: dict, **overrides):
    options = dict(_clean_options(params))
    options.update(overrides)
    return pop_clean_rawdata(copy.deepcopy(eeg), gui=False, **options)


def _clean_rawdata_params(case: FuzzCase) -> dict | None:
    if case.function != "clean_asr":
        return None
    params = thaw_params(case.params)
    if params.get("entry") != "clean_rawdata":
        return None
    if "BurstCriterion" not in params or "WindowCriterion" not in params:
        return None
    return params


def _euclidean_burst(params: dict):
    """Burst cutoff for the Euclidean ``clean_asr`` call, or ``None`` when that call is skipped."""
    burst = params.get("BurstCriterion")
    if isinstance(burst, str) or burst is None:
        return None
    distance = str(params.get("Distance", "euclidian")).strip().lower()
    if distance not in ("euclidian", "euclidean"):
        return None
    return float(burst)


def _calibration_failure(prepared: dict, params: dict) -> str | None:
    """Message when ``clean_asr`` raises on the recording ``clean_artifacts`` passes it."""
    options = _clean_options(params)
    ref = options.get("BurstCriterionRefMaxBadChns", 0.075)
    tolerances = options.get("BurstCriterionRefTolerances", (-np.inf, 5.5))
    try:
        clean_asr(
            copy.deepcopy(prepared),
            cutoff=float(options["BurstCriterion"]),
            ref_maxbadchannels=ref,
            ref_tolerances=tolerances,
        )
    except ASRCalibrationError as exc:
        return str(exc)
    return None


def _caught_is_calibration(backend) -> bool:
    """True when no caught error was recorded, or the record is an ASR calibration failure."""
    identifier, stack = _caught_evidence(backend)
    if not identifier and not stack:
        return True
    text = f"{identifier}\n{stack}"
    return "reference data" in text or "asr_calibrate" in text or "fit_eeg_distribution" in text or "No enough" in text


def _channel_cleaned_asr_return_detail(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance, backend
) -> str | None:
    """EEGLAB returned the channel-cleaned recording when calibration failed.

    ``clean_artifacts.m`` lines 270-275 ``return`` before window removal.
    Channel cleaning has already run, so the array is not the original input.
    EEGPrep skips the burst and still removes windows.
    """
    params = _clean_rawdata_params(case)
    if params is None or not python.ok or not oracle.ok or python.data is None or oracle.data is None:
        return None
    if _euclidean_burst(params) is None:
        return None
    if not _caught_is_calibration(backend):
        return None
    gap, *_rest = compare_data(python.data, oracle.data, float(python.srate), float(oracle.srate), tolerance)
    if not gap:
        return None
    try:
        prepared = _pop_clean_rawdata_variant(eeg, params, BurstCriterion="off", WindowCriterion="off")
    except Exception:
        return None
    failure = _calibration_failure(prepared, params)
    if failure is None:
        return None
    pre_gap, pre_class, *_rest = compare_data(
        np.asarray(prepared["data"]),
        oracle.data,
        float(prepared["srate"]),
        float(oracle.srate),
        tolerance,
    )
    if pre_gap and pre_class != "srate":
        return None
    if pre_class == "srate" and abs(float(oracle.srate) - round(float(prepared["srate"]))) > 1e-4:
        return None
    try:
        skipped = _burst_stage_skipped(eeg, params)
    except Exception:
        return None
    python_gap, *_rest = compare_data(python.data, skipped, float(python.srate), float(eeg["srate"]), tolerance)
    if python_gap:
        return None
    return (
        "known EEGLAB defect: clean_artifacts.m lines 270-275 return the "
        "channel-cleaned recording before window removal (#663). " + failure
    )


_WINDOW_COUNT_RE = re.compile(r"Too few windows \((\d+)\)")


def _final_window_row_histogram_is_known(case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult) -> bool:
    """The final ``clean_windows`` hit a rounded width of 1.

    ``fit_eeg_distribution.m`` line 126 then errors in ``bsxfun`` because
    ``histc`` of the one-row slice is a row and ``logq(1:end-1,:)`` is empty.
    ``asr_calibrate.m`` line 397 transposes that row; this copy does not.
    """
    params = _clean_rawdata_params(case)
    if params is None or python.ok or oracle.ok:
        return False
    if oracle.error_identifier != "MATLAB:bsxfun:arrayDimensionsMustMatch":
        return False
    stack = oracle.error_stack or ""
    if "fit_eeg_distribution" not in stack or "clean_windows" not in stack:
        return False
    message = python.error_message or ""
    found = _WINDOW_COUNT_RE.search(message)
    if found is None or "clean_windows" not in message:
        return False
    try:
        prepared = _pop_clean_rawdata_variant(eeg, params, WindowCriterion="off")
    except Exception:
        return False
    count = _clean_windows_count(int(prepared["pnts"]), float(prepared["srate"]), 1.0, _CLEAN_WINDOW_OVERLAP)
    return int(found.group(1)) == count and _fit_eeg_distribution_throws(count)


def _pop_clean_rawdata_zero_width_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """EEGLAB returned before restoring srate and before the final window stage.

    The reference length is the section automatic selection kept. EEGPrep skips
    ASR, keeps the sampling rate, and still runs that stage. A case whose
    window stage leaves the samples and the rate unchanged is an ordinary match.
    """
    if case.function != "clean_asr" or not python.ok or not oracle.ok:
        return False
    if python.data is None or oracle.data is None:
        return False
    params = thaw_params(case.params)
    if params.get("entry") != "clean_rawdata" or "ref_maxbadchannels" not in params or "cutoff" not in params:
        return False
    original = np.asarray(eeg["data"], dtype=np.float64)
    _gap, oracle_class, *_rest = compare_data(
        original, oracle.data, float(eeg["srate"]), float(oracle.srate), tolerance
    )
    if oracle_class not in ("match", "srate"):
        return False
    if not _zero_width_reference(eeg, params):
        return False
    skipped = _burst_stage_skipped(eeg, params)
    python_gap, *_rest = compare_data(python.data, skipped, float(python.srate), float(eeg["srate"]), tolerance)
    if python_gap:
        return False
    differs, *_rest = compare_data(python.data, oracle.data, float(python.srate), float(oracle.srate), tolerance)
    return bool(differs)


def _channel_axis_reference_is_short(eeg: dict, params: dict, python: SideResult) -> bool:
    """True when the channel-axis selection is shorter than one RMS window.

    ``sort(wz, 1)`` leaves a one-channel score in time order, so this is the
    reference a correct calibration receives. It then raises at
    ``asr_calibrate.m:191`` instead of reaching the fit.
    """
    message = python.error_message or ""
    if python.ok or "Not enough calibration data" not in message:
        return False
    selected = _selected_reference_length(eeg, params)
    needed = int(round_mat(_ASR_CALIB_WINDOW * float(eeg["srate"])))
    return 0 < selected < needed and f"has {selected} samples" in message


def _one_channel_sort_is_known(case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult) -> bool:
    """``clean_windows.m`` sorts a one-row score matrix across time.

    The channel-axis selection must not itself be a two- or three-window
    reference. That case is the zero-width fit, without this sort. When the
    channel-axis selection is shorter than one RMS window, EEGPrep raises
    that calibration error; MATLAB's sort can still reach the fit first.
    """
    if case.function != "clean_asr" or oracle.ok:
        return False
    data = np.asarray(eeg["data"])
    if data.ndim != 2 or data.shape[0] != 1:
        return False
    params = thaw_params(case.params)
    if params.get("entry") == "clean_rawdata" or isinstance(params["ref_maxbadchannels"], str):
        return False
    if not _fit_failure_stack(oracle):
        return False
    if "Index in position 1 is invalid" not in (oracle.error_message or ""):
        return False
    if _zero_width_reference(eeg, params):
        return False
    full = _asr_rms_window_count(int(eeg["pnts"]), float(eeg["srate"]))
    if _fit_width_reaches_zero(full):
        return False
    return python.ok or _channel_axis_reference_is_short(eeg, params, python)


def _one_channel_time_sorted_reference(eeg: dict, params: dict) -> np.ndarray | None:
    """Reference ``clean_windows.m:115`` selects when ``sort(wz)`` sorts one row across time."""
    data = np.asarray(eeg["data"])
    ref = params.get("ref_maxbadchannels")
    if ref is None or isinstance(ref, str):
        return None
    try:
        _cleaned, _mask, diag = clean_windows(
            copy.deepcopy(eeg),
            float(ref),
            _effective_reference_tolerances(params),
            1.0,
            return_diagnostics=True,
        )
    except ValueError:
        return None
    if int(diag["criteria"]["max_bad_channels"]) != 0:
        return None
    # With one channel the thresholds act on each score independently.
    # Reorder the flags with the scores, leaving the window offsets in time order.
    remove_mask = diag["window_flags"][np.argsort(diag["zscores"][0])]
    if np.array_equal(remove_mask, diag["window_flags"]):
        return None
    sample_mask = np.ones(int(data.shape[1]), dtype=bool)
    offsets = diag["window_offsets"]
    width = int(diag["window_length"])
    for window in np.flatnonzero(remove_mask):
        start = int(offsets[window])
        sample_mask[start : start + width] = False
    if np.any(sample_mask):
        # pop_select drops an isolated first or last sample.
        sample_mask[0] &= sample_mask[1]
        sample_mask[-1] &= sample_mask[-2]
        kept = data[:, sample_mask]
    else:
        kept = data
    if rounds_to_single():
        kept = kept.astype(np.float32)
    return np.array(kept, dtype=np.float64, copy=True)


def _one_channel_time_sorted_asr_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """True when the oracle output matches ASR calibrated on ``clean_windows.m``'s time-sorted row."""
    if case.function != "clean_asr" or not oracle.ok or oracle.data is None or oracle.srate is None:
        return False
    data = np.asarray(eeg["data"])
    if data.ndim != 2 or data.shape[0] != 1:
        return False
    if not python.ok and python.error_type != "ASRCalibrationError":
        return False
    params = thaw_params(case.params)
    if "FlatlineCriterion" in params:
        return False
    if python.ok and python.data is not None and python.srate is not None:
        gap, *_rest = compare_data(python.data, oracle.data, float(python.srate), float(oracle.srate), tolerance)
        if not gap:
            return False
    reference = _one_channel_time_sorted_reference(eeg, params)
    if reference is None:
        return False
    params["ref_maxbadchannels"] = reference
    try:
        if params.get("entry") == "clean_rawdata":
            predicted = pop_clean_rawdata(copy.deepcopy(eeg), gui=False, **_rawdata_options(params))
        else:
            predicted = clean_asr(copy.deepcopy(eeg), **_asr_kwargs(params))
    except ASRCalibrationError:
        return False
    oracle_gap, *_rest = compare_data(
        predicted["data"], oracle.data, float(predicted["srate"]), float(oracle.srate), tolerance
    )
    return not oracle_gap


def _whole_recording_rejection_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """Remove this exception when the EEGLAB pin includes sccn/clean_rawdata#64."""
    params = _clean_rawdata_params(case)
    if params is None or params.get("BurstRejection") != "on" or not python.ok or not oracle.ok:
        return False
    if python.data is None or oracle.data is None or not oracle.data.size:
        return False
    if python.data.shape != (oracle.data.shape[0], 0):
        return False
    try:
        skipped = _burst_stage_skipped(eeg, params)
    except Exception:
        return False
    gap, *_rest = compare_data(skipped, oracle.data, float(python.srate), float(oracle.srate), tolerance)
    return not gap


def _wrapper_returned_unchanged(case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult) -> bool:
    """True when ``pop_clean_rawdata`` gave back the input and EEGPrep did not."""
    if case.function != "clean_asr" or not python.ok or not oracle.ok:
        return False
    if python.data is None or oracle.data is None:
        return False
    if thaw_params(case.params).get("entry") != "clean_rawdata":
        return False
    original = np.asarray(eeg["data"], dtype=np.float64)
    oracle_data = np.asarray(oracle.data, dtype=np.float64)
    python_data = np.asarray(python.data, dtype=np.float64)
    if oracle_data.shape != original.shape or python_data.shape != original.shape:
        return False
    if not np.array_equal(oracle_data, original):
        return False
    return not np.array_equal(python_data, original)


def _low_rate_spectral_filter_is_known(
    case: FuzzCase, eeg: dict, python: SideResult, oracle: SideResult, tolerance: Tolerance
) -> bool:
    """The default ASR breakpoints are not monotonic, so calibration is skipped.

    ``clean_artifacts`` returns the recording unchanged. A direct ``clean_asr``
    error stays with ``judge``, which already ignores EEGLAB's missing-yulewalk
    report. A Python error here is still a divergence.
    """
    if case.function != "clean_asr" or not python.ok or python.data is None:
        return False
    if spectral_shaping_filter_available(float(eeg["srate"])):
        return False
    original = np.asarray(eeg["data"], dtype=np.float64)
    if not np.array_equal(np.asarray(python.data, dtype=np.float64), original):
        return False
    if not oracle.ok:
        return "yulewalk() function was not found" in (oracle.error_message or "")
    if oracle.data is None:
        return False
    gap, *_rest = compare_data(original, oracle.data, float(eeg["srate"]), float(oracle.srate), tolerance)
    return not gap


def _explicit_reref(data: np.ndarray, ref: list[int], exclude: list[int], keepref: str, *, matrix: bool) -> np.ndarray:
    excluded = set(exclude)
    chansin = [index for index in range(data.shape[0]) if index not in excluded]
    position = {channel: index for index, channel in enumerate(chansin)}
    block = data[chansin]
    if matrix:
        refmatrix = np.eye(len(chansin))
        scale = 1.0 / len(ref)
        for index in ref:
            refmatrix[:, position[index]] -= scale
        with np.errstate(invalid="ignore"):
            updated = refmatrix @ block
    else:
        with np.errstate(invalid="ignore"):
            updated = block - data[ref].mean(axis=0)
    out = np.array(data, copy=True)
    out[chansin] = updated
    if keepref.lower() == "off":
        keep = [index for index in range(out.shape[0]) if index not in set(ref)]
        out = out[keep]
    return out


def transport_mismatch(expected, seen) -> str | None:
    """Return why ``seen`` is not the Python input, or ``None`` when it is."""
    expected64 = np.asarray(expected, dtype=np.float64)
    seen64 = np.asarray(seen)
    if seen64.shape != expected64.shape:
        return f"shape {tuple(seen64.shape)} != {tuple(expected64.shape)}"
    if seen64.dtype != np.dtype(np.float64):
        return f"dtype {seen64.dtype}"
    for name, left, right in (
        ("NaN", np.isnan(expected64), np.isnan(seen64)),
        ("+Inf", np.isposinf(expected64), np.isposinf(seen64)),
        ("-Inf", np.isneginf(expected64), np.isneginf(seen64)),
    ):
        if not np.array_equal(left, right):
            return f"{name} placement differs"
    finite = np.isfinite(expected64)
    if not np.array_equal(expected64[finite], seen64[finite]):
        return "values differ"
    return None


def _observed(backend, name: str):
    engine = getattr(backend, "_engine", None)
    observer = getattr(engine, "engine", None)
    if not isinstance(observer, _InputObserver):
        return None
    return getattr(observer, name, None)


def _seen_input(backend):
    return _observed(backend, "last_input_data")


def _transport_problem(backend, eeg: dict) -> str | None:
    seen = _seen_input(backend)
    if seen is None:
        return None
    return transport_mismatch(matlab_held_data(eeg["data"], eeg), seen)


def _remember_oracle(outcome: Outcome, oracle: SideResult) -> Outcome:
    if not oracle.ok or oracle.error_identifier or oracle.error_stack:
        outcome.oracle_identifier = oracle.error_identifier
        outcome.oracle_stack = oracle.error_stack
    return outcome


def _caught_evidence(backend) -> tuple[str, str]:
    """Identifier and stack recorded when MATLAB caught an error and still returned."""
    caught = _observed(backend, "last_caught_error")
    if not isinstance(caught, dict):
        return "", ""
    identifier = str(caught.get("identifier") or "")
    message = str(caught.get("message") or "")
    stack = str(caught.get("stack") or "")
    printed = str(caught.get("printed") or "")
    if printed and printed not in stack:
        stack = f"{stack}\n{printed}".strip()
    if message and message not in stack:
        stack = f"{message}\n{stack}".strip()
    return identifier, stack


def _known_wrapper_zero_width(case: FuzzCase, eeg: dict, backend, digest: str) -> Outcome:
    params = thaw_params(case.params)
    length = _selected_reference_length(eeg, params)
    tolerances = _effective_reference_tolerances(params)
    rendered = f"[{tolerances[0]}, {tolerances[1]}]"
    identifier, stack = _caught_evidence(backend)
    detail = "\n".join(
        [
            "known EEGLAB defect: clean_artifacts returns before restoring srate and before clean_windows (#651)",
            f"selected reference length: {length}",
            f"reference tolerances: {rendered}",
            "oracle returned the input unchanged: true",
            identifier,
            stack,
        ]
    )
    outcome = _outcome(case, False, True, "match", 0.0, 0.0, detail.strip(), digest)
    outcome.oracle_identifier = identifier
    outcome.oracle_stack = stack
    outcome.reference_samples = length
    outcome.reference_tolerances = rendered
    outcome.oracle_returned_input = True
    return outcome


def _transport_from_oracle(oracle: SideResult) -> str | None:
    if oracle.error_identifier == "eegprep:InputTransport":
        return oracle.error_message or "double input does not match EEG.data"
    return None


def evaluate_case(case, materialize, python_backend, oracle_backend, tolerances) -> Outcome:
    if case.sanity:
        try:
            eeg = materialize(case)
        except Exception as exc:
            return _outcome(case, True, False, "materialize", 0.0, 0.0, str(exc), "")
    else:
        eeg = materialize(case)
    digest = data_sha256(np.asarray(eeg["data"]))
    if case.function == "pipeline":
        return _evaluate_pipeline(case, eeg, oracle_backend, tolerances, digest)
    python = python_backend.run(case, copy.deepcopy(eeg))
    oracle = oracle_backend.run(case, copy.deepcopy(eeg))
    transport = _transport_from_oracle(oracle) or _transport_problem(oracle_backend, eeg)
    if (
        case.function == "identity"
        and isinstance(oracle_backend, MatlabBackend)
        and _seen_input(oracle_backend) is None
    ):
        transport = transport or "oracle did not report the input it ran"
    if transport:
        return _remember_oracle(
            _outcome(case, True, False, "transport", 0.0, 0.0, f"oracle input transport: {transport}", digest),
            oracle,
        )
    if case.function == "identity":
        if not python.ok or not oracle.ok or python.data is None or oracle.data is None:
            detail = (
                oracle.error_message
                if not oracle.ok
                else python.error_message or "identity transfer did not return data"
            )
            return _remember_oracle(
                _outcome(case, True, False, "transport", 0.0, 0.0, f"oracle input transport: {detail}", digest),
                oracle,
            )
        diverged, error_class, max_abs, max_rel, detail = compare_data(
            python.data, oracle.data, float(python.srate or 0.0), float(oracle.srate or 0.0), Tolerance(0.0, 0.0)
        )
        return _remember_oracle(
            _outcome(case, diverged, True, error_class, max_abs, max_rel, detail, digest),
            oracle,
        )
    tolerance = tolerance_for(report_name(case), tolerances)
    if _explicit_reref_nan_is_oracle_defect(case, eeg, python, oracle, tolerance):
        # reref.m multiplies by a reference matrix that contains explicit zeros.
        # 0*NaN is NaN, so a NaN outside the reference spreads to every channel.
        # Subtraction, which EEGLAB's own alternate code comments as equivalent,
        # keeps that NaN on its own channel. EEGPrep follows the subtraction.
        return _outcome(case, False, True, "match", 0.0, 0.0, "match", digest)
    if _asr_short_calibration_is_oracle_defect(case, eeg, python, oracle, tolerance):
        # fit_eeg_distribution.m:112 indexes a rounded width of 1 or less.
        # clean_asr.m catches that and calibrates on every sample. EEGPrep raises
        # on the same grid and uses the same all-data calibration.
        return _outcome(case, False, True, "match", 0.0, 0.0, "match", digest)
    if _asr_zero_width_index_is_known(case, eeg, python, oracle):
        # asr_calibrate.m indexes X(m,:) at m = 0 for two or three RMS windows.
        # EEGPrep raises ASRCalibrationError on that grid.
        return _remember_oracle(
            _outcome(
                case,
                False,
                True,
                "match",
                0.0,
                0.0,
                "known EEGLAB defect: asr_calibrate indexes a zero fit width (#582)",
                digest,
            ),
            oracle,
        )
    if _pop_clean_rawdata_zero_width_is_known(case, eeg, python, oracle, tolerance):
        # clean_artifacts.m lines 270-275 return before the sampling-rate restore
        # and before the final clean_windows stage.
        return _known_wrapper_zero_width(case, eeg, oracle_backend, digest)
    early_return = _channel_cleaned_asr_return_detail(case, eeg, python, oracle, tolerance, oracle_backend)
    if early_return:
        # Channel cleaning already changed the recording, then asr_calibrate
        # rejected the calibration section. The same return skips windows.
        outcome = _outcome(case, False, True, "match", 0.0, 0.0, early_return, digest)
        identifier, stack = _caught_evidence(oracle_backend)
        if identifier or stack:
            outcome.oracle_identifier = identifier
            outcome.oracle_stack = stack
        return outcome
    if _low_rate_spectral_filter_is_known(case, eeg, python, oracle, tolerance):
        # Below the rate where the default breakpoints stay monotonic,
        # clean_artifacts.m catches the filter error and returns the recording.
        return _outcome(case, False, True, "match", 0.0, 0.0, "match", digest)
    if _one_channel_sort_is_known(case, eeg, python, oracle) or _one_channel_time_sorted_asr_is_known(
        case, eeg, python, oracle, tolerance
    ):
        selected = None
        detail = "known EEGLAB defect: clean_windows sorts one channel across time (#583)"
        if not python.ok:
            selected = _selected_reference_length(eeg, thaw_params(case.params))
            needed = int(round_mat(_ASR_CALIB_WINDOW * float(eeg["srate"])))
            if selected < needed:
                detail += f"; channel-axis reference has {selected} samples and one RMS window needs {needed}"
            else:
                detail += f"; channel-axis reference has {selected} samples ({python.error_message})"
        outcome = _remember_oracle(
            _outcome(case, False, True, "match", 0.0, 0.0, detail, digest),
            oracle,
        )
        outcome.reference_samples = selected
        return outcome
    if _whole_recording_rejection_is_known(case, eeg, python, oracle, tolerance):
        detail = (
            "known EEGLAB difference: clean_artifacts keeps the unrepaired recording "
            "when ASR flags every sample (sccn/clean_rawdata#64)"
        )
        return _remember_oracle(_outcome(case, False, True, "match", 0.0, 0.0, detail, digest), oracle)
    if _wrapper_returned_unchanged(case, eeg, python, oracle):
        return _remember_oracle(
            _attach_outputs(
                _outcome(
                    case,
                    True,
                    True,
                    "oracle-unchanged",
                    0.0,
                    0.0,
                    "oracle returned the input unchanged after cleaning",
                    digest,
                ),
                python,
                oracle,
            ),
            oracle,
        )
    if not python.ok and not oracle.ok and _clean_windows_short_fit(case, eeg):
        # fit_eeg_distribution.m:112 indexes a rounded width of 1 or less.
        # clean_windows has no all-data fallback, so both sides raise.
        return _outcome(
            case,
            False,
            True,
            "match",
            0.0,
            0.0,
            "both sides reject a recording whose clean_windows fit width rounds to 1 or less",
            digest,
        )
    if not python.ok and not oracle.ok and _final_window_row_histogram_is_known(case, eeg, python, oracle):
        # fit_eeg_distribution.m:126 bsxfun-fails when the final clean_windows
        # width rounds to 1. Burst rejection can leave that few windows.
        return _remember_oracle(
            _outcome(
                case,
                False,
                True,
                "match",
                0.0,
                0.0,
                "known EEGLAB defect: fit_eeg_distribution.m:126 cannot broadcast a one-row histogram (#664)",
                digest,
            ),
            oracle,
        )
    outcome = judge(python, oracle, tolerance, case, digest, tolerances)
    stale_trials = _stale_zero_trials_detail(case, eeg, python, oracle, tolerance) if outcome.diverged else None
    if stale_trials:
        # eeg_checkset.m:440-449 uses the stored trials value before lines
        # 821-826 correct it. Lines 792-827 skip that correction once
        # EEG.data is empty. EEGPrep sets trials from the data shape first.
        return _outcome(
            case,
            False,
            True,
            "match",
            0.0,
            0.0,
            stale_trials,
            digest,
        )
    if outcome.diverged and _scalar_valuelim_is_known(case, eeg, python, oracle, tolerance):
        # epoch.m:133-136 reads the second valuelim element only after the
        # minimum clears the first, so a scalar rejects every epoch.
        return _outcome(
            case,
            False,
            True,
            "match",
            0.0,
            0.0,
            "known difference: a one-element pop_epoch valuelim is a symmetric bound",
            digest,
        )
    if outcome.diverged and _duplicate_trial_order_is_known(case, eeg, python, oracle, tolerance):
        # pop_select.m:282-286 uses unique_bc, which keeps the last copy of a
        # repeated trial. EEGPrep keeps the first.
        return _outcome(
            case,
            False,
            True,
            "match",
            0.0,
            0.0,
            "known difference: pop_select keeps the first copy of a repeated trial",
            digest,
        )
    if outcome.diverged and _rmbase_mean_branch_is_known(case, eeg, python, oracle, tolerance):
        return _outcome(
            case,
            False,
            True,
            "match",
            0.0,
            0.0,
            "known difference: pop_rmbase.m mean() spreads a baseline NaN across the channel",
            digest,
        )
    if outcome.diverged and case.function == "pop_rmbase" and _event_targets().rmbase_boundary_offset(case, eeg):
        # pop_rmbase.m shifts segment indices when the baseline starts after
        # sample 1. EEGPrep removes the mean of the listed samples.
        return _outcome(
            case,
            False,
            True,
            "match",
            0.0,
            0.0,
            "known divergence: continuous pop_rmbase with a boundary and pointrange starting after sample 1",
            digest,
        )
    if outcome.error_class == "mask" and case.function == "clean_channels":
        outcome.detail = f"{outcome.detail}; {_event_targets().clean_channels_margins(eeg, case.params)}"
    return _remember_oracle(outcome, oracle)


def _evaluate_pipeline(case, eeg, oracle_backend, tolerances, digest) -> Outcome:
    """Compare each step on one shared input, then continue from the oracle EEG."""
    current = eeg
    last_abs = 0.0
    last_rel = 0.0
    last_detail = "match"
    for name, frozen in case.pipeline:
        step = FuzzCase(name, case.spec, frozen, sanity=case.sanity)
        python_side, _python_eeg = _invoke(dispatch_python, step, copy.deepcopy(current))
        oracle_side, oracle_eeg = _oracle_invoke(oracle_backend, step, copy.deepcopy(current))
        transport = _transport_from_oracle(oracle_side) or _transport_problem(oracle_backend, current)
        if transport:
            return _remember_oracle(
                _outcome(
                    case,
                    True,
                    False,
                    f"{name}:transport",
                    0.0,
                    0.0,
                    f"oracle input transport: {transport}",
                    digest,
                ),
                oracle_side,
            )
        if not python_side.ok and not oracle_side.ok and _clean_windows_short_fit(step, current):
            return _outcome(
                case,
                False,
                True,
                "match",
                last_abs,
                last_rel,
                f"{name}: both sides reject a recording whose clean_windows fit width rounds to 1 or less",
                digest,
            )
        tolerance = _pipeline_tolerance(name, tolerances)
        outcome = _judge_pair(
            python_side,
            oracle_side,
            tolerance,
            step,
            digest,
            PIPELINE_COMPARATORS,
        )
        if outcome.error_class == "both-error":
            return _outcome(case, False, False, f"{name}:both-error", 0.0, 0.0, outcome.detail, digest)
        if outcome.error_class == "oracle-infrastructure":
            return _outcome(case, False, False, f"{name}:oracle-infrastructure", 0.0, 0.0, outcome.detail, digest)
        known_reref = outcome.diverged and _explicit_reref_nan_is_oracle_defect(
            step, current, python_side, oracle_side, tolerance
        )
        known_trials = (
            _stale_zero_trials_detail(step, current, python_side, oracle_side, tolerance) if outcome.diverged else None
        )
        known_rmbase = (
            outcome.diverged and name == "pop_rmbase" and _event_targets().rmbase_boundary_offset(step, current)
        )
        known_rmbase_mean = outcome.diverged and _rmbase_mean_branch_is_known(
            step, current, python_side, oracle_side, tolerance
        )
        known_trials_order = outcome.diverged and _duplicate_trial_order_is_known(
            step, current, python_side, oracle_side, tolerance
        )
        known_valuelim = outcome.diverged and _scalar_valuelim_is_known(
            step, current, python_side, oracle_side, tolerance
        )
        if (
            not known_reref
            and not known_trials
            and not known_rmbase
            and not known_rmbase_mean
            and not known_trials_order
            and not known_valuelim
            and (outcome.diverged or outcome.error_class != "match")
        ):
            returned = _outcome(
                case,
                outcome.diverged,
                outcome.both_ok,
                f"{name}:{outcome.error_class}",
                outcome.max_abs,
                outcome.max_rel,
                outcome.detail,
                digest,
            )
            returned.oracle_identifier = outcome.oracle_identifier
            returned.oracle_stack = outcome.oracle_stack
            return _remember_oracle(_carry_outputs(returned, outcome), oracle_side)
        # Continue from the Python EEG when MATLAB's output is the known
        # defect: a NaN spread by the reference matrix, events dropped
        # because trials was still 0, trials left at 0 after every sample
        # was removed, a one-element valuelim that rejected every epoch, or
        # mean() filling a channel from one baseline NaN.
        # Later steps then see a real signal.
        if (known_reref or known_trials or known_trials_order or known_rmbase_mean or known_valuelim) and _eeg_dict(
            _python_eeg
        ) is not None:
            nxt = _python_eeg
        else:
            nxt = oracle_eeg if _eeg_dict(oracle_eeg) is not None else _python_eeg
        synced = _eeg_dict(nxt)
        if synced is None:
            return _outcome(case, True, False, f"{name}:resync", 0.0, 0.0, "step output has no EEG dict", digest)
        current = synced
        last_abs = outcome.max_abs
        last_rel = outcome.max_rel
        if known_reref:
            last_detail = f"{name}: known difference: a NaN stays on its channel under explicit re-reference"
        elif known_trials:
            last_detail = f"{name}: {known_trials}"
        elif known_trials_order:
            last_detail = f"{name}: known difference: pop_select keeps the first copy of a repeated trial"
        elif known_valuelim:
            last_detail = f"{name}: known difference: a one-element pop_epoch valuelim is a symmetric bound"
        elif known_rmbase_mean:
            last_detail = f"{name}: known difference: pop_rmbase.m mean() spreads a baseline NaN across the channel"
        elif known_rmbase:
            last_detail = (
                f"{name}: known divergence: continuous pop_rmbase with a boundary "
                "and pointrange starting after sample 1"
            )
        elif outcome.detail == _RMBASE_ROUNDOFF_DETAIL:
            last_detail = f"{name}: {outcome.detail}"
        if _zero_trial_epoch(current):
            stopped = f"{name}: 0 trials"
            detail = stopped if last_detail == "match" else f"{last_detail}; {stopped}"
            return _outcome(case, False, True, "match", last_abs, last_rel, detail, digest)
    return _outcome(case, False, True, "match", last_abs, last_rel, last_detail, digest)


def _invoke(call, step: FuzzCase, eeg: dict):
    try:
        raw = call(step, eeg)
    except Exception as exc:
        return side_from_error(exc), None
    if isinstance(raw, SideResult):
        return raw, None
    return side_from_call(raw), raw


def _oracle_invoke(backend, step: FuzzCase, eeg: dict):
    if isinstance(backend, FakeOracle):
        if backend.mode == "sanity-fail":
            return side_from_error(RuntimeError("fuzz sanity bridge failed")), None
        side, produced = _invoke(dispatch_python, step, eeg)
        if backend.mode == "survey-diverge" and not step.sanity and side.ok and _eeg_dict(produced) is not None:
            produced = _perturb_eeg(produced)
            side = side_from_call(produced)
        return side, produced
    if isinstance(backend, MatlabBackend):
        return _invoke(lambda step_case, data: dispatch_matlab(backend.engine(), step_case, data), step, eeg)
    if hasattr(backend, "run_raw"):
        return _invoke(backend.run_raw, step, eeg)
    return _invoke(backend.run, step, eeg)


def _zero_trial_epoch(eeg: dict) -> bool:
    """True when the dataset has a channel count and no trials."""
    data = np.asarray(eeg.get("data"))
    return data.ndim == 3 and int(data.shape[2]) == 0


def _eeg_dict(raw):
    if isinstance(raw, tuple) and raw and isinstance(raw[0], dict) and "data" in raw[0]:
        return raw[0]
    if isinstance(raw, dict) and "data" in raw:
        return raw
    return None


def _perturb_eeg(raw):
    eeg = _eeg_dict(raw)
    eeg["data"] = np.array(np.asarray(eeg["data"]) + 1.0, copy=True)
    if isinstance(raw, tuple):
        return (eeg, *raw[1:])
    return eeg


def dispatch_python(case: FuzzCase, eeg: dict):
    params = thaw_params(case.params)
    if case.function == "identity":
        return eeg
    if case.function == "pop_eegfiltnew":
        return pop_eegfiltnew(eeg, gui=False, plotfreqz=False, **_filter_kwargs(params))
    if case.function == "pop_reref":
        return pop_reref(eeg, [index + 1 for index in params["ref"]], **_reref_kwargs(params))
    if case.function == "pop_resample":
        return pop_resample(eeg, float(params["freq"]), **_resample_kwargs(params))
    if case.function == "clean_asr":
        if params["entry"] == "clean_rawdata":
            return pop_clean_rawdata(eeg, gui=False, **_clean_options(params))
        return clean_asr(eeg, **_asr_kwargs(params))
    if case.function == "pipeline":
        return run_pipeline(case, eeg, dispatch_python)
    target = _event_targets().PYTHON.get(case.function)
    if target is not None:
        return target(case, eeg)
    raise ValueError(f"unknown fuzz function {case.function}")


def _chaninfo_nones_to_empty(eeg: dict) -> dict:
    """Replace None chaninfo values with [] on a copy.

    ds003194 EDF imports leave plotrad and shrink as None. savemat cannot
    write None, so the MATLAB call never started.
    """
    info = eeg.get("chaninfo")
    if not isinstance(info, dict) or not any(value is None for value in info.values()):
        return eeg
    copied = dict(eeg)
    copied["chaninfo"] = {key: np.array([]) if value is None else value for key, value in info.items()}
    return copied


def dispatch_matlab(engine, case: FuzzCase, eeg: dict):
    eeg = _chaninfo_nones_to_empty(eeg)
    params = thaw_params(case.params)
    if case.function == "identity":
        return engine.eegprep_identity(eeg)
    if case.function == "pop_eegfiltnew":
        args = []
        for key, value in _filter_kwargs(params).items():
            args.extend([key, int(value) if isinstance(value, bool) else value])
        args.extend(["plotfreqz", 0])
        return engine.pop_eegfiltnew(eeg, *args)
    if case.function == "pop_reref":
        ref = np.array([index + 1 for index in params["ref"]], dtype=float) if params["ref"] else np.array([])
        args = [ref]
        kwargs = _reref_kwargs(params)
        kwargs.pop("gui", None)
        for key, value in kwargs.items():
            args.extend([key, value])
        prepared = complete_reref_arguments("pop_reref", [eeg, *args])
        return engine.pop_reref(*prepared)
    if case.function == "pop_resample":
        args = [float(params["freq"])]
        if "fc" in params or "df" in params:
            args.extend([float(params.get("fc", 0.9)), float(params.get("df", 0.2))])
        return engine.pop_resample(eeg, *args)
    if case.function == "clean_asr":
        if params["entry"] == "clean_rawdata":
            args = []
            for key, value in _clean_options(params).items():
                args.extend([key, value])
            return engine.pop_clean_rawdata(eeg, *args)
        return engine.clean_asr(eeg, *_matlab_asr_args(params))
    if case.function == "pipeline":
        return run_pipeline(case, eeg, lambda step, data: dispatch_matlab(engine, step, data))
    target = _event_targets().MATLAB.get(case.function)
    if target is not None:
        return target(engine, case, eeg)
    raise ValueError(f"unknown fuzz function {case.function}")


def run_pipeline(case: FuzzCase, eeg: dict, call) -> SideResult:
    """Run each pipeline step and keep that step's outputs for comparison."""
    current = eeg
    steps: list[tuple[str, SideResult]] = []
    for name, frozen in case.pipeline:
        step_case = FuzzCase(name, case.spec, frozen, sanity=case.sanity)
        try:
            raw = call(step_case, current)
        except Exception as exc:
            side = side_from_error(exc)
            steps.append((name, side))
            return replace(side, steps=tuple(steps))
        side = side_from_call(raw)
        steps.append((name, side))
        if not side.ok:
            return replace(side, steps=tuple(steps))
        current = raw[0] if isinstance(raw, tuple) else raw
        if isinstance(current, dict) and _zero_trial_epoch(current):
            return replace(side, steps=tuple(steps))
    if not steps:
        return side_from_call(current)
    return replace(side_from_call(current), steps=tuple(steps))


_SPEC_JSON_DEFAULTS = (
    ("source", "eeglab_data"),
    ("events", "none"),
    ("boundaries", ()),
    ("trials", 1),
    ("epoch_pnts", 0),
    ("xmin", 0.0),
    ("srate_hz", 0.0),
    ("drop_xyz", ()),
    ("artifact", ""),
    ("artifact_channel", -1),
    ("artifact_start", 0),
    ("artifact_length", 0),
    ("prior_mask", ""),
    ("flat_channel", -1),
)


def spec_to_json(spec: EEGSpec) -> dict:
    payload = {
        "channels": list(spec.channels),
        "start": spec.start,
        "length": spec.length,
        "decimate": spec.decimate,
        "nan_channel": spec.nan_channel,
        "nan_start": spec.nan_start,
        "nan_length": spec.nan_length,
    }
    for key, default in _SPEC_JSON_DEFAULTS:
        value = getattr(spec, key)
        if value == default:
            continue
        if isinstance(value, tuple):
            payload[key] = [list(item) if isinstance(item, tuple) else item for item in value]
        else:
            payload[key] = value
    return payload


def repro_stem(signature: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", signature).strip("-")


def _repro_command(path: Path) -> str:
    try:
        shown = path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown = path
    return f"uv run python -m tests.fuzz reproduce {shown.as_posix()}"


def side_from_call(result) -> SideResult:
    if isinstance(result, SideResult):
        return result
    if isinstance(result, tuple):
        if not result:
            return side_from_error(TypeError("call did not return an EEG dict"))
        return side_from_eeg(result[0], result[1:])
    return side_from_eeg(result)


def side_from_eeg(eeg, extra=()) -> SideResult:
    if not isinstance(eeg, dict) or "data" not in eeg:
        return side_from_error(TypeError("call did not return an EEG dict"))
    data = np.array(np.asarray(eeg["data"]), dtype=np.float64, copy=True)
    srate = eeg.get("srate", float("nan"))
    return SideResult(
        True,
        data,
        float(srate),
        None,
        None,
        _event_view(eeg),
        _labels(eeg),
        _int_field(eeg, "nbchan"),
        _int_field(eeg, "pnts"),
        _int_field(eeg, "trials"),
        _float_field(eeg, "xmin"),
        _float_field(eeg, "xmax"),
        _mask(eeg, "clean_channel_mask"),
        _mask(eeg, "clean_sample_mask"),
        _extra_arrays(extra),
    )


def side_from_error(exc: Exception) -> SideResult:
    text = str(exc)
    lines = text.splitlines()
    message = lines[0] if lines else exc.__class__.__name__
    identifier = str(getattr(exc, "identifier", "") or "")
    stack = str(getattr(exc, "stack", "") or "")
    if not stack and len(lines) > 1:
        stack = "\n".join(lines[1:])
    return SideResult(
        False, None, None, exc.__class__.__name__, message[:300], error_identifier=identifier, error_stack=stack
    )


def _compare_events(python: SideResult, oracle: SideResult, tolerance: Tolerance):
    if len(python.events) != len(oracle.events):
        return True, "event-count", f"event count {len(python.events)} != {len(oracle.events)}"
    for left, right in zip(python.events, oracle.events, strict=True):
        for field in (0, 2, 3, 4):
            if not _same_event_field(left[field], right[field]):
                name = _EVENT_FIELD_NAMES[field]
                return True, "event-field", f"event field {name} {left[field]} != {right[field]}"
        if abs(float(left[1]) - float(right[1])) > tolerance.event_latency_abs:
            return True, "event-latency", f"event field latency {left[1]} != {right[1]}"
    return False, "match", "match"


def _compare_masks(python: SideResult, oracle: SideResult):
    for field in ("clean_channel_mask", "clean_sample_mask"):
        left = getattr(python, field)
        right = getattr(oracle, field)
        if left is None and right is None:
            continue
        if left is None or right is None or left.shape != right.shape or not np.array_equal(left, right):
            return True, "mask", f"{field} differs"
    return False, "match", "match"


def _compare_meta(python: SideResult, oracle: SideResult, tolerance: Tolerance):
    if python.labels != oracle.labels:
        return True, "meta", f"labels {python.labels} != {oracle.labels}"
    for field in ("nbchan", "pnts", "trials"):
        if getattr(python, field) != getattr(oracle, field):
            return True, "meta", f"{field} {getattr(python, field)} != {getattr(oracle, field)}"
    for field in ("xmin", "xmax"):
        left = getattr(python, field)
        right = getattr(oracle, field)
        if left is None or right is None:
            if left != right:
                return True, "meta", f"{field} {left} != {right}"
            continue
        if abs(float(left) - float(right)) > tolerance.meta_rel * abs(float(right)):
            return True, "meta", f"{field} {left} != {right}"
    return False, "match", "match"


def _compare_extra(python: SideResult, oracle: SideResult):
    if len(python.extra) != len(oracle.extra):
        return True, "extra", f"extra count {len(python.extra)} != {len(oracle.extra)}"
    for index, (left, right) in enumerate(zip(python.extra, oracle.extra, strict=True)):
        if left.shape != right.shape or not np.array_equal(left, right):
            return True, "extra", f"extra[{index}] differs"
    return False, "match", "match"


def _same_event_field(left, right) -> bool:
    """True when two event fields match, including NaN with NaN.

    Numeric types compare as numbers, so ``65`` matches ``65.0``. Text stays
    an exact string.
    """
    left_number = _event_number(left)
    right_number = _event_number(right)
    if left_number is not None and right_number is not None:
        return (math.isnan(left_number) and math.isnan(right_number)) or left_number == right_number
    return left == right


def _event_number(value):
    if isinstance(value, (bool, np.bool_)) or isinstance(value, (str, bytes)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)
    return None


def _event_view(eeg: dict) -> tuple:
    return tuple(
        (
            _event_type_view(event.get("type", "")),
            float(_scalar(event.get("latency", np.nan))),
            _optional_float(event, "duration"),
            _optional_int(event, "epoch"),
            _optional_int(event, "urevent"),
        )
        for event in _iter_events(eeg)
    )


def _event_type_view(value):
    number = _event_number(value)
    if number is not None:
        return number
    if isinstance(value, bytes):
        return value.decode()
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def _iter_events(eeg: dict):
    raw = eeg.get("event")
    if raw is None:
        return
    if isinstance(raw, np.ndarray):
        raw = list(raw.ravel())
    for event in raw:
        item = event.item() if isinstance(event, np.ndarray) else event
        if isinstance(item, dict):
            yield item


def _labels(eeg: dict) -> tuple:
    raw = eeg.get("chanlocs")
    if raw is None:
        return ()
    if isinstance(raw, np.ndarray):
        raw = list(raw.ravel())
    labels = []
    for channel in raw:
        item = channel.item() if isinstance(channel, np.ndarray) else channel
        if isinstance(item, dict):
            labels.append(str(item.get("labels", "")))
    return tuple(labels)


def _mask(eeg: dict, key: str):
    etc = eeg.get("etc")
    if not isinstance(etc, dict) or key not in etc:
        return None
    value = etc[key]
    if _missing(value):
        return None
    return np.array(np.asarray(value), dtype=bool, copy=True).reshape(-1)


def _extra_arrays(values) -> tuple:
    arrays = []
    for value in values:
        array = np.asarray(value)
        if array.dtype == bool or array.dtype.kind in "fc":
            array = np.rint(np.real(array)).astype(np.int64)
        else:
            array = np.array(array, dtype=np.int64, copy=True)
        arrays.append(array)
    return tuple(arrays)


def _optional_float(event: dict, key: str):
    if key not in event or _missing(event[key]):
        return None
    return float(_scalar(event[key]))


def _optional_int(event: dict, key: str):
    if key not in event or _missing(event[key]):
        return None
    return int(np.rint(float(_scalar(event[key]))))


def _int_field(eeg: dict, key: str):
    value = eeg.get(key)
    if _missing(value):
        return None
    return int(_scalar(value))


def _float_field(eeg: dict, key: str):
    value = eeg.get(key)
    if _missing(value):
        return None
    return float(_scalar(value))


def _scalar(value):
    if isinstance(value, np.ndarray):
        return value.reshape(-1)[0]
    return value


def _missing(value) -> bool:
    if isinstance(value, np.ndarray):
        return value.size == 0
    return value is None or value == ""


def _outcome(case, diverged, both_ok, error_class, max_abs, max_rel, detail, digest) -> Outcome:
    return Outcome(case, diverged, both_ok, error_class, max_abs, max_rel, detail, digest)


def _attach_outputs(outcome: Outcome, python: SideResult, oracle: SideResult) -> Outcome:
    if python.data is not None:
        outcome.python_output = np.array(python.data, dtype=np.float64, copy=True)
    if oracle.data is not None:
        outcome.oracle_output = np.array(oracle.data, dtype=np.float64, copy=True)
    return outcome


def _carry_outputs(outcome: Outcome, source: Outcome) -> Outcome:
    outcome.python_output = source.python_output
    outcome.oracle_output = source.oracle_output
    return outcome


def _save_compared_output(directory: Path, stem: str, role: str, values: np.ndarray | None) -> str:
    if values is None:
        return ""
    name = f"{stem}.{role}.npy"
    np.save(directory / name, np.asarray(values))
    return name


def _srate_or_match(python_srate: float, oracle_srate: float, max_abs: float, max_rel: float):
    if abs(float(python_srate) - float(oracle_srate)) > 1e-4:
        delta = abs(float(python_srate) - float(oracle_srate))
        return True, "srate", delta, 0.0, f"srate {python_srate} != {oracle_srate}"
    return False, "match", max_abs, max_rel, "match"


def _identity_signal(shape: tuple[int, ...]) -> np.ndarray:
    """Values a float32 ``.fdt`` cannot carry, plus jitter, NaN, and both infinities."""
    data = np.zeros(shape, dtype=np.float64)
    flat = data.reshape(-1)
    flat[0] = np.nextafter(np.float64(1.0), np.float64(2.0))
    if flat.size > 1:
        flat[1] = np.float64(-26.488021850585973)
    if flat.size > 2:
        flat[2] = np.float64(-26.488021850585902)
    if flat.size > 3:
        flat[3] = np.nan
    if flat.size > 4:
        flat[4] = np.inf
    if flat.size > 5:
        flat[5] = -np.inf
    return data


def _exact_reref_signal(shape: tuple[int, int]) -> np.ndarray:
    channels, samples = shape
    column = np.arange(samples, dtype=np.float64) % 7.0
    scale = np.arange(1, channels + 1, dtype=np.float64)[:, None]
    return scale * column


def _copy_eeg(source: dict) -> dict:
    return copy.deepcopy(source)


def _copy_channel(channel):
    return copy.deepcopy(channel.item() if isinstance(channel, np.ndarray) else channel)


_USER_BIAS = (True, True, True, True, True, True, True, False, False, False)
_OLD_REFERENCE = "oldref"
_HIGHPASS_HZ = (1.0, 1.0, 2.0, 0.5)
_LOWPASS_HZ = (30.0, 40.0, 40.0, 45.0)
_BANDPASS_HZ = ((1.0, 40.0), (0.5, 30.0), (1.0, 30.0), (2.0, 45.0))
_NOTCH_HZ = ((49.0, 51.0), (59.0, 61.0))


def _user_bias(draw: Draw) -> bool:
    return bool(draw.choice(_USER_BIAS))


def _crop_length(info: SeedInfo, seconds: float) -> int:
    return min(info.n_samples, _MAX_LENGTH, max(_MIN_LENGTH, int(round(seconds * info.srate))))


def _draw_spec(draw: Draw, info: SeedInfo, user: bool, *, min_seconds: float = 4.0, max_decimate: int = 4) -> EEGSpec:
    if user:
        seconds = tuple(value for value in (4.0, 8.0, 8.0, 12.0) if value >= min_seconds)
        length = _crop_length(info, draw.choice(seconds))
        max_start = info.n_samples - length
        if max_start and draw.choice((False, False, False, True)):
            start = draw.integers(0, min(max_start, max(info.n_samples // 10, 1)))
        else:
            start = 0
        return EEGSpec(tuple(range(info.n_channels)), start, length, 1, -1, 0, 0)
    short = draw.choice((False, False, False, True))
    if short:
        length = draw.integers(32, min(_SHORT_MAX, info.n_samples))
    else:
        length = draw.integers(_MIN_LENGTH, min(_MAX_LENGTH, info.n_samples))
    decimate = draw.choice((1, 1, 2, 4) if max_decimate >= 4 else (1, 1, 2))
    while length * decimate > info.n_samples and decimate > 1:
        decimate //= 2
    span = length * decimate
    max_start = info.n_samples - span
    start = draw.integers(0, max_start) if max_start else 0
    count = draw.integers(1, info.n_channels)
    offset_max = info.n_channels - count
    offset = draw.integers(0, offset_max) if offset_max else 0
    if draw.choice((False, False, False, True)):
        nan_channel = draw.integers(0, count - 1)
        nan_length = draw.integers(1, min(4, length))
        nan_start = draw.integers(0, length - nan_length)
    else:
        nan_channel, nan_start, nan_length = -1, 0, 0
    flat_channel = draw.integers(0, count - 1) if draw.choice((False, False, False, True)) else -1
    return EEGSpec(
        tuple(range(offset, offset + count)),
        start,
        length,
        decimate,
        nan_channel,
        nan_start,
        nan_length,
        flat_channel=flat_channel,
    )


def _draw_epoched_spec(draw: Draw) -> EEGSpec:
    rec = _event_targets().recording("eeglab_data_epochs_ica")
    choices = tuple(count for count in (4, 8, 16, rec.trials) if 1 <= count <= rec.trials)
    count = draw.choice(choices)
    start = 0 if rec.trials == count else draw.integers(0, rec.trials - count)
    return EEGSpec(
        tuple(range(rec.nbchan)),
        start,
        count,
        1,
        -1,
        0,
        0,
        source=rec.name,
        events="keep",
    )


def _filter_edges(draw: Draw, kind: str, nyquist: float) -> dict:
    lowpass = tuple(hz for hz in _LOWPASS_HZ if hz < nyquist * 0.9)
    highpass = tuple(hz for hz in _HIGHPASS_HZ if 0.0 < hz < nyquist)
    bands = tuple(pair for pair in _BANDPASS_HZ if pair[0] < pair[1] < nyquist * 0.9)
    notches = tuple(pair for pair in _NOTCH_HZ if pair[1] < nyquist)
    if kind == "notch" and notches:
        low, high = draw.choice(notches)
        return {"locutoff": low, "hicutoff": high, "revfilt": True}
    if kind == "bandpass" and bands:
        low, high = draw.choice(bands)
        return {"locutoff": low, "hicutoff": high, "revfilt": False}
    if kind == "lowpass" and lowpass:
        return {"locutoff": None, "hicutoff": draw.choice(lowpass), "revfilt": False}
    if highpass:
        return {"locutoff": draw.choice(highpass), "hicutoff": None, "revfilt": False}
    return {"locutoff": None, "hicutoff": max(1.0, round(nyquist * 0.5, 4)), "revfilt": False}


def _invalid_filter(draw: Draw, nyquist: float) -> dict:
    """Calls EEGLAB rejects: a cutoff on Nyquist, an odd order, or an order below the transition."""
    kind = draw.choice(("nyquist", "odd-order", "order-too-low"))
    common = {"minphase": False, "usefftfilt": False, "revfilt": False}
    if kind == "odd-order":
        return {**common, "locutoff": 1.0, "hicutoff": None, "filtorder": 101}
    if kind == "order-too-low" and nyquist > 61.0:
        return {**common, "locutoff": 59.0, "hicutoff": 61.0, "revfilt": True, "filtorder": 40}
    return {**common, "locutoff": None, "hicutoff": float(nyquist), "filtorder": None}


def _draw_filter(draw: Draw, srate: float, n_channels: int, user: bool) -> dict:
    nyquist = srate / 2.0
    if user:
        kind = draw.choice(("highpass", "highpass", "lowpass", "lowpass", "bandpass", "notch"))
        params = _filter_edges(draw, kind, nyquist)
        params.update({"filtorder": None, "minphase": False, "usefftfilt": False})
        return params
    if draw.choice((False, False, False, True)):
        params = _invalid_filter(draw, nyquist)
    else:
        kind = draw.choice(("highpass", "lowpass", "bandpass", "notch"))
        params = _filter_edges(draw, kind, nyquist)
        if kind == "lowpass" and draw.choice((False, True)):
            params["hicutoff"] = round(nyquist * draw.choice((0.5, 0.75, 0.9)), 4)
        params.update(
            {
                "filtorder": draw.choice((None, 40, 80, 100, 200)),
                "minphase": draw.choice((False, False, True)),
                "usefftfilt": draw.choice((False, False, True)),
            }
        )
    if n_channels > 1 and draw.choice((False, False, False, True)):
        count = draw.integers(1, n_channels - 1)
        params["channels"] = list(range(1, count + 1))
    return params


def _reference_location(name: str) -> dict:
    return {
        "labels": name,
        "X": 0.0,
        "Y": 0.0,
        "Z": 1.0,
        "theta": 0.0,
        "radius": 0.0,
        "type": "REF",
        "ref": "common",
    }


def _draw_reref(draw: Draw, n_channels: int, user: bool) -> dict:
    if user:
        mode = draw.choice(("average", "average", "average", "average", "exclude", "refloc", "channel", "channel"))
        if mode == "channel":
            return {
                "ref": (draw.integers(0, n_channels - 1),),
                "keepref": draw.choice(("off", "on")),
                "exclude": (),
            }
        if mode == "exclude" and n_channels > 1:
            return {"ref": (), "keepref": "off", "exclude": (draw.integers(0, n_channels - 1),)}
        if mode == "refloc":
            return {"ref": (), "keepref": "off", "exclude": (), "refloc": _OLD_REFERENCE}
        return {"ref": (), "keepref": "off", "exclude": ()}
    if draw.choice((False, False, True)) and n_channels >= 2:
        first = draw.integers(0, n_channels - 2)
        second = draw.integers(first + 1, n_channels - 1)
        ref = (first, second)
    elif draw.choice((False, True)):
        ref = (draw.integers(0, n_channels - 1),)
    else:
        ref = ()
    excluded = [index for index in range(n_channels) if index not in ref]
    exclude = ()
    if excluded and draw.choice((False, True)):
        count = 1 if len(excluded) == 1 else draw.integers(1, min(3, len(excluded)))
        picked = [excluded[draw.integers(0, len(excluded) - 1)] for _ in range(count)]
        exclude = tuple(sorted(set(picked)))
    params = {"ref": ref, "keepref": "off" if not ref else draw.choice(("off", "on", "on")), "exclude": exclude}
    if not ref and draw.choice((False, False, True)):
        params["refloc"] = _OLD_REFERENCE
    return params


def _resample_frequencies(srate: float, candidates: tuple[float, ...]) -> tuple[float, ...]:
    found = []
    for freq in candidates:
        value = round(float(freq), 4)
        if 1.0 < value <= 512.0 and value not in found:
            found.append(value)
    return tuple(found)


def _draw_resample(draw: Draw, srate: float, user: bool) -> dict:
    if user:
        options = _resample_frequencies(srate, (srate, srate / 2.0, srate * 2.0, 100.0, 250.0, 256.0))
        return {"freq": draw.choice(options)}
    options = _resample_frequencies(
        srate,
        (90.0, 96.0, 120.0, 160.0, 200.0, srate * 1.5, srate - 0.5, 32.0),
    )
    params = {"freq": draw.choice(options)}
    if draw.choice((False, False, True)):
        params["fc"] = draw.choice((0.8, 0.9, 0.95))
        params["df"] = draw.choice((0.1, 0.2, 0.3))
    return params


def _clean_preset(burst: float, rejection: str, highpass) -> dict:
    return {
        "entry": "clean_rawdata",
        "FlatlineCriterion": 5.0,
        "Highpass": highpass,
        "ChannelCriterion": 0.8,
        "LineNoiseCriterion": 4.0,
        "BurstCriterion": burst,
        "WindowCriterion": 0.25,
        "BurstRejection": rejection,
        "WindowCriterionTolerances": ("-inf", 7.0),
        "ChannelCriterionMaxBadTime": 0.5,
        "Distance": "euclidian",
    }


def _draw_asr(draw: Draw, entry: str, user: bool) -> dict:
    if entry == "clean_rawdata" and user:
        preset = draw.choice(("gui", "gui", "bids", "burst"))
        if preset == "gui":
            return _clean_preset(20.0, "on", "off")
        if preset == "bids":
            return _clean_preset(5.0, "off", (0.25, 0.75))
    return {
        "entry": entry,
        "cutoff": draw.choice((5.0, 5.0, 20.0, 3.0) if user else (5.0, 3.0, 10.0, 20.0)),
        "ref_maxbadchannels": draw.choice((0.075, 0.075, "off") if user else (0.075, "off", 0.2, 0.05)),
        "window_len": draw.choice((None, None, None) if user else (None, 0.5, 1.0)),
    }


def _filter_sanity() -> tuple:
    return freeze_params(
        {
            "locutoff": None,
            "hicutoff": 40,
            "filtorder": 100,
            "revfilt": False,
            "minphase": False,
            "usefftfilt": False,
        }
    )


def _reref_sanity() -> tuple:
    return freeze_params({"ref": (), "keepref": "off", "exclude": ()})


def _asr_sanity() -> tuple:
    return freeze_params({"entry": "clean_asr", "cutoff": 5.0, "ref_maxbadchannels": "off", "window_len": None})


def _filter_kwargs(params: dict) -> dict:
    kwargs = {
        "revfilt": bool(params["revfilt"]),
        "minphase": bool(params["minphase"]),
        "usefftfilt": bool(params["usefftfilt"]),
    }
    if params.get("filtorder") is not None:
        kwargs["filtorder"] = int(params["filtorder"])
    if params["locutoff"] is not None:
        kwargs["locutoff"] = params["locutoff"]
    if params["hicutoff"] is not None:
        kwargs["hicutoff"] = params["hicutoff"]
    if params.get("channels"):
        kwargs["channels"] = [int(index) for index in params["channels"]]
    return kwargs


def _reref_kwargs(params: dict) -> dict:
    kwargs = {"gui": False}
    if params["ref"] or params["keepref"] != "off":
        kwargs["keepref"] = params["keepref"]
    if params["exclude"]:
        kwargs["exclude"] = [index + 1 for index in params["exclude"]]
    if params.get("refloc"):
        kwargs["refloc"] = _reference_location(str(params["refloc"]))
    return kwargs


def _resample_kwargs(params: dict) -> dict:
    kwargs = {"gui": False}
    if "fc" in params:
        kwargs["fc"] = float(params["fc"])
    if "df" in params:
        kwargs["df"] = float(params["df"])
    return kwargs


def _clean_options(params: dict) -> dict:
    if "FlatlineCriterion" not in params:
        return _rawdata_options(params)
    return _event_targets()._rawdata_kwargs({key: value for key, value in params.items() if key != "entry"})


def _asr_kwargs(params: dict) -> dict:
    kwargs = {"cutoff": float(params["cutoff"]), "ref_maxbadchannels": params["ref_maxbadchannels"]}
    if params["window_len"] is not None:
        kwargs["window_len"] = float(params["window_len"])
    if not isinstance(params["ref_maxbadchannels"], str):
        kwargs["ref_tolerances"] = (-3.5, 5.5)
        kwargs["ref_wndlen"] = 1.0
    return kwargs


def _matlab_asr_args(params: dict) -> list:
    ref = params["ref_maxbadchannels"]
    numeric_ref = not isinstance(ref, str)
    return [
        float(params["cutoff"]),
        np.array([]) if params["window_len"] is None else float(params["window_len"]),
        np.array([]),
        np.array([]),
        ref if isinstance(ref, str) else float(ref),
        np.array([-3.5, 5.5]) if numeric_ref else np.array([]),
        1.0 if numeric_ref else np.array([]),
    ]


def _rawdata_options(params: dict) -> dict:
    return {
        "FlatlineCriterion": "off",
        "Highpass": "off",
        "ChannelCriterion": "off",
        "LineNoiseCriterion": "off",
        "WindowCriterion": "off",
        "BurstCriterion": float(params["cutoff"]),
        "BurstCriterionRefMaxBadChns": params["ref_maxbadchannels"],
        "BurstRejection": "off",
    }


def _write_reports(
    result: SessionResult,
    summary_path: Path | None,
    tracker,
    run_url: str,
    filing: str,
    issue_cap: int,
) -> None:
    if tracker is not None:
        publish = publish_findings(
            seed=result.seed,
            functions=result.functions,
            findings=result.divergences if result.harness_ok else [],
            tracker=tracker,
            cap=issue_cap,
            run_url=run_url,
            harness_ok=result.harness_ok,
        )
        result.created = publish.created
        result.commented = publish.commented
        result.unfiled = publish.unfiled
    summary = render_summary(result)
    (result.output_dir / "summary.md").write_text(summary)
    if summary_path is not None:
        summary_path.write_text(summary)
    github_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_path is None and github_summary:
        with open(github_summary, "a", encoding="utf-8") as handle:
            handle.write(summary)
    metrics = {
        "seed": result.seed,
        "date": f"{result.seed // 10000:04d}-{result.seed % 10000 // 100:02d}-{result.seed % 100:02d}",
        "harness_ok": result.harness_ok,
        "filing": filing,
        "functions": result.functions,
        "sanity": result.sanity,
        "divergences": [
            {
                "signature": outcome.signature,
                "function": outcome.report,
                "max_abs": outcome.max_abs,
                "max_rel": outcome.max_rel,
                "error_class": outcome.error_class,
                "params": outcome.params,
                "repro": outcome.repro_command,
                "confirmed": outcome.confirmed,
            }
            for outcome in result.divergences
        ],
        "created_issues": result.created,
        "commented_issues": result.commented,
        "unfiled": result.unfiled,
    }
    (result.output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
