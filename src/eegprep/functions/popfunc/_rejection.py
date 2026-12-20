"""Shared EEGLAB-style rejection helpers."""

from __future__ import annotations

import copy
import warnings
from typing import Any

import numpy as np
from scipy import signal, stats

from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.miscfunc.misc import finite_matmul, matlab_mtimes, round_mat
from eegprep.functions.popfunc.plot_utils import component_channel_indices
from eegprep.functions.popfunc._pop_utils import parse_numeric_sequence


def copy_eeg(EEG: dict[str, Any]) -> dict[str, Any]:
    """Return a deep copy suitable for pop-function mutation."""
    return copy.deepcopy(EEG)


def one_based_indices(value: Any, *, limit: int, default_all: bool = False) -> list[int]:
    """Normalize EEGLAB-facing 1-based indices."""
    values = parse_numeric_sequence(value, dtype=int)
    if not values and default_all:
        values = list(range(1, limit + 1))
    if any(item < 1 or item > limit for item in values):
        raise ValueError("Index out of range")
    return values


def component_rejection_flags(
    EEG: dict[str, Any],
    component_total: int,
    *,
    create: bool = False,
) -> np.ndarray:
    """Return ``EEG.reject.gcompreject`` as a component-length boolean vector."""
    count = int(component_total)
    if count < 0:
        raise ValueError("component_total must be non-negative")
    reject = EEG.get("reject")
    raw = [] if not isinstance(reject, dict) else reject.get("gcompreject", [])
    flags = np.asarray(raw, dtype=bool).ravel()
    if flags.size != count:
        flags = np.zeros(count, dtype=bool)
    else:
        flags = np.array(flags, dtype=bool, copy=True)
    if create:
        stored_reject = reject if isinstance(reject, dict) else {}
        stored_reject["gcompreject"] = flags.astype(int)
        EEG["reject"] = stored_reject
    return flags


def set_component_rejection_flag(
    EEG: dict[str, Any],
    component_index: int,
    rejected: bool,
    component_total: int,
) -> np.ndarray:
    """Set one EEGLAB-facing component rejection flag and return all flags."""
    index = int(component_index)
    count = int(component_total)
    if index < 1 or index > count:
        raise ValueError("component index is outside available ICA components")
    flags = component_rejection_flags(EEG, count, create=False).astype(int)
    flags[index - 1] = int(bool(rejected))
    reject = EEG.get("reject")
    if not isinstance(reject, dict):
        reject = {}
    reject["gcompreject"] = flags
    EEG["reject"] = reject
    return flags


def expand_values(values: Any, count: int, default: float = 0.0) -> np.ndarray:
    """Expand scalar/short EEGLAB threshold vectors to ``count`` entries."""
    parsed = parse_numeric_sequence(values, dtype=float)
    if not parsed:
        parsed = [default]
    if len(parsed) < count:
        parsed.extend([parsed[-1]] * (count - len(parsed)))
    return np.asarray(parsed[:count], dtype=float)


def bool_marks(value: Any, trials: int) -> np.ndarray:
    """Normalize trial flags or 1-based trial indices to a boolean vector."""
    values = np.asarray(value if value is not None else [], dtype=float).ravel()
    marks = np.zeros(trials, dtype=bool)
    if values.size == 0:
        return marks
    if values.size == trials and np.all(np.isin(values, [0, 1, False, True])):
        return values.astype(bool)
    indices = values.astype(int)
    if np.any(indices < 1) or np.any(indices > trials):
        raise ValueError("Trial index out of range")
    marks[indices - 1] = True
    return marks


def data_3d(EEG: dict[str, Any]) -> np.ndarray:
    """Return channel data as channels x points x trials."""
    data = np.asarray(EEG.get("data"))
    if data.ndim == 2:
        return data[:, :, np.newaxis]
    if data.ndim == 3:
        return data
    raise ValueError("EEG data must be 2-D or 3-D")


def component_activations(EEG: dict[str, Any]) -> np.ndarray:
    """Return ICA activations as components x points x trials.

    Rejection always recomputes from the weight and sphere matrices (ignoring a
    stored ``EEG['icaact']``) so scoring matches EEGLAB's rejection path.
    """
    weights = np.asarray(EEG.get("icaweights", []), dtype=float)
    sphere = np.asarray(EEG.get("icasphere", []), dtype=float)
    if weights.size == 0 or sphere.size == 0:
        raise ValueError("ICA decomposition is required")
    data = data_3d(EEG)
    channels = component_channel_indices(EEG, data.shape[0])
    flat = data[channels].reshape(channels.size, -1, order="F")
    unmixing = finite_matmul(weights, sphere)
    if unmixing.shape[1] != flat.shape[0]:
        raise ValueError("ICA weights do not match EEG.icachansind channel count")
    # eeg_getica.m: (icaweights*icasphere)*data, single when EEG.data is single.
    acts = matlab_mtimes(unmixing, flat)
    return acts.reshape(weights.shape[0], data.shape[1], data.shape[2], order="F")


def rejection_data(EEG: dict[str, Any], icacomp: int | bool) -> tuple[np.ndarray, int]:
    """Return data to reject on and row count for data/component modes."""
    if int(bool(icacomp)):
        data = data_3d(EEG)
        return data, int(data.shape[0])
    data = component_activations(EEG)
    return data, int(data.shape[0])


def eegthresh_marks(
    data: np.ndarray,
    elecrange: list[int],
    negthresh: Any,
    posthresh: Any,
    timerange: tuple[float, float],
    starttime: Any,
    endtime: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Return EEGLAB-style epoch/channel marks for amplitude thresholding."""
    selected = [item - 1 for item in elecrange]
    count = len(selected)
    neg = expand_values(negthresh, count)
    pos = expand_values(posthresh, count)
    starts = expand_values(starttime, count, timerange[0])
    ends = expand_values(endtime, count, timerange[1])
    trials = data.shape[2]
    row_marks = np.zeros((data.shape[0], trials), dtype=bool)
    reject = np.zeros(trials, dtype=bool)
    for out_index, row_index in enumerate(selected):
        first, last = _time_window(data.shape[1], timerange, starts[out_index], ends[out_index])
        segment = data[row_index, first:last, :]
        marks = (np.min(segment, axis=0) < neg[out_index]) | (np.max(segment, axis=0) > pos[out_index])
        row_marks[row_index, :] = marks
        reject |= marks
    return reject, row_marks


def jointprob_marks(
    data: np.ndarray,
    elecrange: list[int],
    locthresh: Any,
    globthresh: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return local/global joint-probability marks."""
    selected = [item - 1 for item in elecrange]
    # As pop_jointprob.m, the scores cover every row and elecrange only selects
    # the rows that are thresholded (rows are normalized one by one).
    local_scores, _ = jointprob(data, normalize=1)
    _, local_reject = jointprob(data[selected], locthresh, local_scores[selected])
    row_marks = np.zeros((data.shape[0], data.shape[2]), dtype=bool)
    row_marks[selected, :] = local_reject
    # Match EEGLAB pop_jointprob.m: trials become rows, then jointprob()
    # normalizes that 2-D score vector across trial rows.
    global_data = data.transpose(2, 0, 1).reshape(data.shape[2], -1)
    global_scores, global_reject = jointprob(global_data, globthresh, normalize=1)
    reject = local_reject.any(axis=0) | global_reject.ravel()
    return reject, row_marks, local_scores, global_scores.ravel()


def kurtosis_marks(
    data: np.ndarray,
    elecrange: list[int],
    locthresh: Any,
    globthresh: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return local/global kurtosis marks."""
    selected = [item - 1 for item in elecrange]
    # As pop_rejkurt.m, the scores cover every row and elecrange only selects
    # the rows that are thresholded (rows are normalized one by one).
    local_scores, _ = rejkurt(data, normalize=1)
    _, local_reject = rejkurt(data[selected], locthresh, local_scores[selected])
    row_marks = np.zeros((data.shape[0], data.shape[2]), dtype=bool)
    row_marks[selected, :] = local_reject
    # Match EEGLAB pop_rejkurt.m global mode: trials become rows before
    # rejkurt() normalizes that 2-D score vector across trial rows.
    global_data = data.transpose(2, 0, 1).reshape(data.shape[2], -1)
    global_scores, global_reject = rejkurt(global_data, globthresh, normalize=1)
    reject = local_reject.any(axis=0) | global_reject.ravel()
    return reject, row_marks, local_scores, global_scores.ravel()


def trend_marks(
    data: np.ndarray, elecrange: list[int], winsize: int, maxslope: float, min_r: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return linear-trend rejection marks."""
    selected = [item - 1 for item in elecrange]
    winsize = int(winsize)
    if winsize < 2:
        raise ValueError("winsize must be at least 2")
    row_marks = np.zeros((data.shape[0], data.shape[2]), dtype=bool)
    # rejtrend.m leaves every trial unmarked when the window is longer than the epoch.
    starts = range(0, data.shape[1] - winsize + 1, winsize)
    if not starts:
        return row_marks.any(axis=0), row_marks
    x = linspace(1 / winsize, 1, winsize)
    x_centered = x - np.mean(x)
    x_denom = float(np.sum(x_centered**2))
    tolerance = 1000 * winsize * 1.1921e-7
    for row_index in selected:
        windows = np.stack([data[row_index, start : start + winsize, :].T for start in starts], axis=1)
        means = np.mean(windows, axis=2, keepdims=True)
        slopes = np.tensordot(windows - means, x_centered, axes=([2], [0])) / x_denom
        intercepts = means[:, :, 0] - slopes * float(np.mean(x))
        fitted = slopes[:, :, np.newaxis] * x + intercepts[:, :, np.newaxis]
        sst = np.maximum(np.sum((windows - means) ** 2, axis=2), tolerance)
        sse = np.sum((windows - fitted) ** 2, axis=2)
        row_marks[row_index, :] = ((np.abs(slopes) >= maxslope) & (1 - sse / sst > min_r)).any(axis=1)
    return row_marks.any(axis=0), row_marks


def spectrum_marks(
    data: np.ndarray,
    elecrange: list[int],
    srate: float,
    threshold: Any,
    freqlimits: Any,
    method: str = "multitaper",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return spectral threshold rejection marks."""
    selected = [item - 1 for item in elecrange]
    thresholds = np.asarray(_matrix_arg(threshold, columns=2, default=[-30.0, 30.0]), dtype=float)
    freqs_limits = np.asarray(_matrix_arg(freqlimits, columns=2, default=[15.0, 30.0]), dtype=float)
    if thresholds.shape[0] < len(selected):
        thresholds = np.vstack([thresholds, np.tile(thresholds[-1], (len(selected) - thresholds.shape[0], 1))])
    if freqs_limits.shape[0] < len(selected):
        freqs_limits = np.vstack([freqs_limits, np.tile(freqs_limits[-1], (len(selected) - freqs_limits.shape[0], 1))])
    method = str(method).lower()
    data = np.asarray(data, dtype=np.float64)
    if method == "fft":
        power, freqs = _fft_power(data, srate)
    elif method == "multitaper":
        power, freqs = _multitaper_power(data, srate)
    else:
        raise ValueError("method must be 'fft' or 'multitaper'")
    power = power - power.mean(axis=2, keepdims=True)
    row_marks = np.zeros((data.shape[0], data.shape[2]), dtype=bool)
    band_start = float(freqs[0]) if freqs.size else 0.0
    band_end = float(freqs[-1]) if freqs.size else 0.0
    for out_index, row_index in enumerate(selected):
        low, high = freqs_limits[out_index]
        if min(float(high), band_end) < max(float(low), band_start):
            raise ValueError(
                f"pop_rejspec: frequency limits [{float(low):g} {float(high):g}] Hz "
                f"select no spectrum position in [{band_start:g} {band_end:g}] Hz"
            )
        first, last = _time_window(power.shape[1], (band_start, band_end), float(low), min(band_end, float(high)))
        segment = power[row_index, first:last, :]
        if segment.size == 0:
            continue
        row_marks[row_index, :] = (segment.min(axis=0) < thresholds[out_index, 0]) | (
            segment.max(axis=0) > thresholds[out_index, 1]
        )
    return row_marks.any(axis=0), row_marks, power


def _fft_power(data: np.ndarray, srate: float) -> tuple[np.ndarray, np.ndarray]:
    points = int(data.shape[1])
    demeaned = data - data.mean(axis=1, keepdims=True)
    spectra = np.fft.rfft(demeaned, axis=1)[:, 1:, :]
    # pop_rejspec.m line 291: freqs = srate*[1, sizewin]/sizewin/2
    freqs = float(srate) * np.array([1.0, points]) / points / 2
    power = 10 * np.log10(np.maximum(np.abs(spectra) ** 2, np.finfo(float).tiny))
    return power, freqs


def _multitaper_power(data: np.ndarray, srate: float) -> tuple[np.ndarray, np.ndarray]:
    points = int(data.shape[1])
    time_bandwidth = 4.0
    taper_count = max(1, min(int(round(2 * time_bandwidth)) - 1, points))
    nfft = max(256, 1 << (points - 1).bit_length())
    tapers, ratios = signal.windows.dpss(points, time_bandwidth, Kmax=taper_count, sym=True, norm=2, return_ratios=True)
    series = np.moveaxis(data, 1, -1).reshape(-1, points)
    tapered = series[:, np.newaxis, :] * np.asarray(tapers, dtype=float)[np.newaxis, :, :]
    eigenspectra = np.abs(np.fft.fft(tapered, n=nfft, axis=-1)) ** 2
    eigenvalues = np.asarray(ratios, dtype=float)
    if taper_count == 1:
        spectrum = eigenspectra[:, 0, :]
    else:
        variance = np.sum(series**2, axis=1) / points
        spectrum = 0.5 * (eigenspectra[:, 0, :] + eigenspectra[:, 1, :])
        noise = variance[:, np.newaxis] * (1.0 - eigenvalues)[np.newaxis, :]
        tolerance = 0.0005 * variance / nfft
        previous = np.zeros_like(spectrum)
        active = np.ones(spectrum.shape[0], dtype=bool)
        while np.any(active):
            change = np.sum(np.abs(spectrum - previous), axis=1) / nfft
            active &= np.isfinite(change) & (change > tolerance)
            if not np.any(active):
                break
            previous[active] = spectrum[active]
            denominator = eigenvalues[np.newaxis, :, np.newaxis] * spectrum[:, np.newaxis, :] + noise[:, :, np.newaxis]
            weights = spectrum[:, np.newaxis, :] / np.maximum(denominator, np.finfo(float).tiny)
            weighted = (weights**2) * eigenvalues[np.newaxis, :, np.newaxis]
            updated = np.sum(weighted * eigenspectra, axis=1) / np.maximum(
                np.sum(weighted, axis=1), np.finfo(float).tiny
            )
            spectrum[active] = updated[active]
    nfreq = nfft // 2 + 1
    spectrum = spectrum[:, :nfreq]
    power = 10.0 * np.log10(np.maximum(spectrum, np.finfo(float).tiny))
    power = power.reshape(data.shape[0], data.shape[2], nfreq).transpose(0, 2, 1)
    freqs = np.arange(nfreq, dtype=float) * float(srate) / nfft
    return power, freqs


def jointprob(
    signal: np.ndarray, threshold: Any = 0, oldjp: Any = None, normalize: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Port of EEGLAB ``jointprob`` for deterministic rejection scoring."""
    if oldjp is not None and np.asarray(oldjp).size:
        scores = np.asarray(oldjp, dtype=float)
    else:
        signal_ndim = np.asarray(signal).ndim
        arr = _as_rows_points_trials(signal)
        scores = np.zeros((arr.shape[0], arr.shape[2]), dtype=float)
        tiny = np.finfo(float).tiny
        for row in range(arr.shape[0]):
            probabilities = _realproba(arr[row].reshape(-1, order="F"))
            # Vectorize trial loop: reshape probabilities to (trials, points)
            # and sum across points for all trials at once (~40% faster).
            trial_probs = probabilities.reshape(arr.shape[2], arr.shape[1])
            scores[row, :] = -np.sum(np.log(np.maximum(trial_probs, tiny)), axis=1)
        scores = _normalize_scores(scores, int(normalize), signal_ndim=signal_ndim)
    reject = _threshold_scores(scores, threshold)
    return scores, reject


def rejkurt(
    signal: np.ndarray, threshold: Any = 0, oldkurtosis: Any = None, normalize: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Port of EEGLAB ``rejkurt`` for deterministic rejection scoring."""
    if oldkurtosis is not None and np.asarray(oldkurtosis).size:
        scores = np.asarray(oldkurtosis, dtype=float)
    else:
        signal_ndim = np.asarray(signal).ndim
        arr = _as_rows_points_trials(np.asarray(signal, dtype=float))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            scores = stats.kurtosis(arr, axis=1, fisher=False, bias=True)
        scores = np.asarray(scores, dtype=float)
        if scores.ndim == 1:
            scores = scores[:, np.newaxis]
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)
        scores = _normalize_scores(scores, int(normalize), signal_ndim=signal_ndim)
    reject = _threshold_scores(scores, threshold)
    return scores, reject


def update_reject_fields(
    EEG: dict[str, Any],
    *,
    icacomp: int | bool,
    kind: str,
    reject: np.ndarray,
    reject_e: np.ndarray,
) -> None:
    """Store rejection marks in EEGLAB-compatible field names."""
    reject_struct = EEG.setdefault("reject", {})
    prefix = "" if int(bool(icacomp)) else "ica"
    reject_struct[f"{prefix}{kind}"] = np.asarray(reject, dtype=bool)
    reject_struct[f"{prefix}{kind}E"] = np.asarray(reject_e, dtype=bool)


def reject_field_names(icacomp: int | bool, kind: str) -> tuple[str, str]:
    """Return EEGLAB reject field names for a mode/kind."""
    prefix = "" if int(bool(icacomp)) else "ica"
    return f"{prefix}{kind}", f"{prefix}{kind}E"


def history_vector(value: Any) -> str:
    """Return compact MATLAB-style numeric vector text."""
    values = parse_numeric_sequence(value, dtype=float)
    if not values:
        return "[]"
    formatted = [str(int(item)) if float(item).is_integer() else f"{float(item):g}" for item in values]
    return "[" + " ".join(formatted) + "]"


def _time_window(pnts: int, timerange: tuple[float, float], start: float, end: float) -> tuple[int, int]:
    low = max(start, timerange[0])
    high = min(end, timerange[1])
    if high < low:
        raise ValueError("End time must be greater than or equal to start time")
    span = timerange[1] - timerange[0]
    if span == 0:
        return 0, pnts
    first = max(0, int(np.floor((low - timerange[0]) / span * (pnts - 1))))
    last = min(pnts, int(np.floor((high - timerange[0]) / span * (pnts - 1))) + 1)
    return first, max(first + 1, last)


def _as_rows_points_trials(signal: np.ndarray) -> np.ndarray:
    arr = np.asarray(signal)
    if arr.dtype.kind != "f":
        arr = arr.astype(float)
    if arr.ndim == 1:
        arr = arr.reshape(1, arr.size, 1)
    elif arr.ndim == 2:
        if arr.shape[1] == 1:
            arr = arr.T
        arr = arr[:, :, np.newaxis]
    elif arr.ndim != 3:
        raise ValueError("Signal must be 1-D, 2-D, or 3-D")
    return arr


def _realproba(data: np.ndarray, bins: int = 1000) -> np.ndarray:
    # realproba.m bins single data with single arithmetic: keep the data's precision.
    data = np.asarray(data).ravel()
    if data.size == 0:
        return data.astype(float)
    minimum = np.nanmin(data)
    maximum = np.nanmax(data)
    if not np.isfinite(minimum) or not np.isfinite(maximum) or maximum == minimum:
        return np.ones(data.shape, dtype=float)
    indices = np.floor((data - minimum) / (maximum - minimum) * (bins - 1)).astype(int)
    indices = np.clip(indices, 0, bins - 1)
    counts = np.bincount(indices, minlength=bins).astype(float)
    return counts[indices] / data.size


def _trimmed_channel_scores(scores: np.ndarray) -> np.ndarray:
    # rejkurt.m:109-114 and jointprob.m:113-115 trim 10% of a 2-D (one-sweep) score column.
    ordered = np.sort(np.asarray(scores, dtype=float).reshape(-1, order="F"))
    count = ordered.size
    drop = int(round_mat(count * 0.1))
    start = max(drop, 1)
    stop = int(round_mat(count - drop))
    if start > stop:
        return ordered
    return ordered[start - 1 : stop]


def _normalize_scores(scores: np.ndarray, mode: int, *, signal_ndim: int) -> np.ndarray:
    if not mode:
        return scores
    baseline = np.asarray(scores, dtype=float)
    if mode == 2 and signal_ndim == 2:
        baseline = _trimmed_channel_scores(baseline)
    elif mode == 2:
        sorted_scores = np.sort(baseline, axis=1)
        trim = np.maximum(np.asarray(round_mat(sorted_scores.shape[1] * 0.1), dtype=int), 1)
        if sorted_scores.shape[1] > 2 * trim:
            baseline = sorted_scores[:, trim:-trim]
    if signal_ndim == 2:
        mean = np.mean(baseline)
        std = _nonzero_std(baseline, axis=None)
    else:
        mean = baseline.mean(axis=1, keepdims=True)
        std = _nonzero_std(baseline, axis=1)
    return (scores - mean) / std


def _nonzero_std(values: np.ndarray, *, axis: int | None) -> np.ndarray | float:
    count = values.size if axis is None else values.shape[axis]
    std = np.std(values, axis=axis, ddof=1 if count > 1 else 0, keepdims=axis is not None)
    std = np.asarray(std, dtype=float)
    std[~np.isfinite(std) | (std == 0)] = 1.0
    if axis is None:
        return float(std)
    return std


def _threshold_scores(scores: np.ndarray, threshold: Any) -> np.ndarray:
    values = parse_numeric_sequence(threshold, dtype=float)
    if not values or values[0] == 0:
        return np.zeros(scores.shape, dtype=bool)
    if len(values) > 1:
        return (scores < values[0]) | (scores > values[-1])
    return np.abs(scores) > values[0]


def _matrix_arg(value: Any, *, columns: int, default: list[float]) -> list[list[float]]:
    if value is None:
        values = default
    elif isinstance(value, np.ndarray):
        arr = np.asarray(value, dtype=float)
        if arr.ndim == 2 and arr.shape[1] == columns:
            return arr.tolist()
        values = arr.ravel().tolist()
    elif isinstance(value, (list, tuple)) and value and isinstance(value[0], (list, tuple, np.ndarray)):
        return [parse_numeric_sequence(row, dtype=float)[:columns] for row in value]
    else:
        values = parse_numeric_sequence(value, dtype=float)
    if not values:
        values = default
    rows = []
    for index in range(0, len(values), columns):
        row = list(values[index : index + columns])
        if len(row) < columns:
            row.extend(default[len(row) : columns])
        rows.append(row)
    return rows
