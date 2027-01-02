"""EEGLAB-style EEG resampling pop function."""

from copy import deepcopy
import logging
import math
from math import ceil, floor, gcd

import numpy as np
from scipy import signal
from scipy.signal import resample, resample_poly, upfirdn
from scipy.signal.windows import kaiser

from eegprep.functions.adminfunc.eeg_checkset import _is_float_nan, eeg_checkset
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.adminfunc.storage import mapped_output_like
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.miscfunc.event_utils import is_boundary_event as _shared_is_boundary_event
from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.popfunc._file_io import events_to_records
from eegprep.plugins.firfilt.firws import firws
from eegprep.plugins.firfilt.firwsord import firwsord


logger = logging.getLogger(__name__)


def pop_resample(
    EEG,
    freq=None,
    engine=None,
    *,
    gui=None,
    renderer=None,
    return_com=False,
    fc=None,
    df=None,
    feature="pop_resample",
):
    """Resample EEG data to a new sampling rate.

    Parameters
    ----------
    EEG : dict
        EEGLAB EEG structure.
    freq : float
        New sampling rate in Hz.
    engine : str or None
        Engine to use for implementation. Options are:
        - None: Use the default Python implementation
        - 'poly': Use scipy's resample_poly function
        - 'matlab': Use MATLAB engine
        - 'octave': Use Octave engine

    Returns
    -------
    EEG : dict
        EEGLAB EEG structure with resampled data. The default resampler leaves a
        NaN where MATLAB's padded anti-aliasing filter reaches a missing sample,
        including the exact-zero taps that compensate for the filter delay.
    """
    if EEG is None:
        return (None, "") if return_com else None
    if gui is None:
        gui = freq is None
    if gui:
        result = _run_gui(EEG[0] if isinstance(EEG, list) else EEG, renderer=renderer)
        if result is None:
            return (EEG, "") if return_com else EEG
        freq = result["freq"]
    if freq is None:
        raise ValueError("freq argument is required when gui=False")
    freq = float(freq)
    if freq <= 0:
        raise ValueError("New sampling rate must be positive")
    fc = 0.9 if fc is None else fc
    df = 0.2 if df is None else df

    if isinstance(EEG, list):
        output = []
        for index, item in enumerate(EEG, start=1):
            logger.info("Processing group dataset %s of %s.", index, len(EEG))
            output.append(pop_resample(item, freq, engine=engine, gui=False, fc=fc, df=df, feature=feature))
        command = _history_command(freq)
        return (output, command) if return_com else output

    # Check if using MATLAB or Octave implementation
    if engine in ['matlab', 'octave']:
        eeglab = get_eeglab(runtime='MAT' if engine == 'matlab' else 'OCT', feature=feature)
        EEG_new = eeglab.pop_resample(EEG, freq)
        command = _history_command(freq)
        return (EEG_new, command) if return_com else EEG_new

    if engine not in {None, "poly", "scipy"}:
        raise ValueError(
            "Unsupported engine: {engine}. Should be None, 'poly', 'scipy', 'matlab', or 'octave'".format(engine=engine)
        )
    EEG_new = resample_eeg(EEG, freq, method="poly" if engine is None else engine, fc=fc, df=df)
    command = _history_command(freq)
    return (EEG_new, command) if return_com else EEG_new


def pop_resample_dialog_spec(srate) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_resample``."""
    return DialogSpec(
        title="Resample current dataset -- pop_resample()",
        function_name="pop_resample",
        eeglab_source="functions/popfunc/pop_resample.m",
        geometry=((1,), (1,)),
        layout="supergui",
        help_text="pophelp('pop_resample')",
        controls=(
            ControlSpec("text", "New sampling rate"),
            ControlSpec(
                "edit",
                tag="freq",
                value=f"{float(srate):g}",
                callback=CallbackSpec("validate_numeric_range", params={"columns": 1, "lower": 0, "upper": np.inf}),
            ),
        ),
    )


def _run_gui(EEG, renderer=None):
    spec = pop_resample_dialog_spec(EEG.get("srate", 1))
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    text = str(result.get("freq", "")).strip()
    if not text:
        return None
    return {"freq": float(text)}


def _history_command(freq):
    return f"EEG = pop_resample( EEG, {_format_number(freq)});"


def _format_number(value):
    value = float(value)
    if value.is_integer():
        return str(int(value))
    return f"{value:g}"


def resample_eeg(EEG, freq, method='poly', fc=0.9, df=0.2):
    """Port of EEGLAB's pop_resample behavior.

    Parameters
    ----------
    EEG : dict
        EEGLAB EEG structure.
    freq : float
        New sampling rate in Hz.
    method : str
        Resampling method. Options are 'poly' or 'octave'.
    fc : float
        Anti-aliasing filter cutoff frequency.
    df : float
        Transition width of the filter.

    Returns
    -------
    EEG : dict
        EEGLAB EEG structure with resampled data.
    """
    if not 0 <= fc <= 1:
        raise ValueError("Anti-aliasing filter cutoff frequency out of range.")
    if method not in {"poly", "scipy", "octave"}:
        raise ValueError(f"Unsupported method: {method}. Should be 'poly', 'scipy', or 'octave'")

    logger.info("resampling data %.4f Hz", float(freq))
    p, q = _resample_ratio(freq, EEG["srate"])
    if max(p, q) > _LARGE_RATIO_WARNING_THRESHOLD:
        logger.warning(
            "resampling %g Hz to %g Hz needs the ratio %d/%d; the anti-aliasing filter "
            "scales with that denominator, so this will be slow",
            float(EEG["srate"]),
            float(freq),
            p,
            q,
        )
    ratio = p / q
    source_data = EEG["data"]
    data = np.asarray(source_data)
    if data.ndim not in {2, 3}:
        raise ValueError("pop_resample supports continuous or epoched EEG data")
    old_pnts = int(EEG.get("pnts", data.shape[1]))
    data_3d = data[:, :, np.newaxis] if data.ndim == 2 else data
    bounds = _segment_bounds(EEG, old_pnts) if data_3d.shape[2] == 1 else np.asarray([1, old_pnts + 1], dtype=int)
    if len(bounds) > 2:
        logger.info("Data break detected; resampling continuous segments separately.")
    if logger.isEnabledFor(logging.INFO):
        logger.info(" ".join(str(channel) for channel in range(1, data.shape[0] + 1)))
    segments = []
    indices = [1]
    for start, stop in zip(bounds[:-1], bounds[1:]):
        segment = data_3d[:, start - 1 : stop - 1, :]
        resampled = _resample_segment(segment, p, q, method=method, fc=fc, df=df)
        segments.append(resampled)
        indices.append(indices[-1] + resampled.shape[1])
    resampled_data = np.concatenate(segments, axis=1) if segments else data_3d[:, :0, :]

    output = deepcopy(EEG)
    output_data = resampled_data[:, :, 0] if data.ndim == 2 else resampled_data
    output["data"] = mapped_output_like(source_data, output_data)
    output["pnts"] = int(resampled_data.shape[1])
    output["trials"] = int(resampled_data.shape[2])
    output["srate"] = float(freq)
    output["xmin"] = float(output.get("xmin", EEG.get("xmin", 0.0)) or 0.0)
    output["xmax"] = output["xmin"] + ((output["pnts"] - 1) / output["srate"] if output["pnts"] else 0.0)
    output["times"] = (
        linspace(output["xmin"] * 1000, output["xmax"] * 1000, output["pnts"]) if output["pnts"] else np.array([])
    )
    logger.info("resampling event latencies...")
    _resample_event_latencies(output, old_pnts, ratio, np.asarray(bounds), indices, EEG)
    output["icaact"] = np.array([])
    if output.get("setname"):
        output["setname"] = f"{output['setname']} resampled"
    output["saved"] = "no"
    logger.info("resampling finished")
    return output


# The tolerance EEGLAB resamples with: pop_resample.m line 119,
# `[p,q] = rat(freq/EEG.srate, 1e-12)`. A looser 1e-4 is written on the line
# above it and commented "not used right now", so this is a deliberate choice
# upstream rather than an accident, and matching it is what keeps a resampled
# recording identical to the one EEGLAB would have produced.
RATIO_TOLERANCE = 1e-12

# The continued fraction of a double is finite and short, about forty terms at
# worst. The bound is a guard against a pathological float, not a tuning knob.
_MAX_CONTINUED_FRACTION_TERMS = 64

# _resample_poly_segment sets its anti-aliasing filter's transition width to
# df / max(p, q), so the filter length grows with the ratio. An exact ratio for
# a fractional sampling rate can be large: 128 Hz from a 512.03 Hz recording is
# 12800/51203, which builds a filter of about 1.64 million taps and takes some
# seconds per minute of 64-channel data, against milliseconds for a whole-number
# pair of the same magnitude. That cost is EEGLAB's, inherited with its 1e-12
# tolerance, and it is correct rather than a defect. It is worth a line in the
# log so that a resample which appears to hang has a visible reason.
_LARGE_RATIO_WARNING_THRESHOLD = 10_000


def _rational_within(value, tolerance):
    """Approximate `value` by a fraction, within `tolerance`.

    MATLAB's ``rat``, which is what EEGLAB calls here. It matters that the
    result is a RATIO: this used to be ``sympy.nsimplify``, which looks for a
    simple symbolic expression rather than a rational one and is free to return
    an irrational when no simple fraction is close enough. Taking the numerator
    of such an expression and calling ``int()`` on it truncates silently, so a
    2000 Hz recording resampled to 999.9 Hz was resampled by 5/12 rather than
    9999/20000, a 16.7 percent error, and then labeled 999.9 Hz regardless.

    The continued fraction for `value` is expanded one term at a time and the
    search stops at the first convergent inside `tolerance`, which is what
    ``rat`` does and which returns the SMALLEST denominator that will do. That
    matters here beyond tidiness: the denominator sets the anti-aliasing filter
    length in ``_resample_poly_segment``, so a larger one than necessary is
    paid for in filter taps.

    It terminates because the continued fraction of a float is finite: a double
    is itself a ratio of integers, so the expansion is exact within about forty
    terms and the loop bound is never reached in practice.
    """
    numerator, previous_numerator = floor(value), 1
    denominator, previous_denominator = 1, 0
    remainder = value

    for _ in range(_MAX_CONTINUED_FRACTION_TERMS):
        if abs(numerator / denominator - value) <= tolerance:
            return int(numerator), int(denominator)
        fractional_part = remainder - floor(remainder)
        if fractional_part == 0:
            break
        remainder = 1.0 / fractional_part
        term = floor(remainder)
        numerator, previous_numerator = term * numerator + previous_numerator, numerator
        denominator, previous_denominator = (
            term * denominator + previous_denominator,
            denominator,
        )

    return int(numerator), int(denominator)


def _resample_ratio(freq, srate):
    return _rational_within(float(freq) / float(srate), RATIO_TOLERANCE)


def _segment_bounds(EEG, old_pnts):
    bounds = [1]
    for event in events_to_records(EEG.get("event")):
        if not _is_boundary_event(event):
            continue
        try:
            latency = float(event.get("latency"))
        except (TypeError, ValueError):
            continue
        if latency <= 0 or latency > old_pnts:
            continue
        if not latency.is_integer():
            latency = ceil(latency)
        bounds.append(int(latency))
    bounds.append(old_pnts + 1)
    return np.asarray(sorted(set(bounds)), dtype=int)


def _is_boundary_event(event):
    return isinstance(event, dict) and _shared_is_boundary_event(event)


def _resample_segment(segment, p, q, *, method, fc, df):
    if segment.shape[1] < 2:
        return segment.astype(np.float32, copy=True)
    if method == "scipy":
        return resample(segment.astype(np.float64), int(np.ceil(segment.shape[1] * p / q)), axis=1).astype(np.float32)
    if method == "octave":
        flattened = segment.transpose(1, 0, 2).reshape(segment.shape[1], -1)
        resampled, _h = resample_raw(flattened.astype(np.float64), p, q)
        return (
            resampled.reshape(resampled.shape[0], segment.shape[0], segment.shape[2])
            .transpose(1, 0, 2)
            .astype(np.float32)
        )
    return _resample_poly_segment(segment, p, q, fc=fc, df=df)


def _resample_filter_padding(filter_length, p, q, n_in):
    # ResampleParser.m:762-780 pads with delay zeros, using (L-1)/2, so an even
    # length is delayed by a half sample. uniformMatrixCore.m:13-16 applies
    # the padded filter with upfirdn.
    half = (filter_length - 1) / 2
    n_pre_pad = floor(q - half % q)
    padded_half = half + n_pre_pad
    delay = floor(ceil(padded_half) / q)
    n_post_pad = 0
    padded = filter_length + n_pre_pad
    target = ceil(n_in * p / q)
    while ceil(((n_in - 1) * p + padded + n_post_pad) / q) - delay < target:
        n_post_pad += 1
    return n_pre_pad, n_post_pad, delay


def _delay_padded_nan_weight(missing, p, q, filter_length):
    factor = gcd(int(p), int(q))
    up = int(p) // factor
    down = int(q) // factor
    if up == 1 and down == 1:
        return missing.astype(np.float64)
    n_in = missing.shape[1]
    n_pre_pad, n_post_pad, delay = _resample_filter_padding(filter_length, up, down, n_in)
    n_out = ceil(n_in * up / down)
    kernel = np.ones(filter_length + n_pre_pad + n_post_pad)
    filtered = upfirdn(kernel, missing.astype(np.float64), up, down, axis=1)
    return filtered[:, delay : delay + n_out]


def _resample_poly_segment(segment, p, q, *, fc, df):
    nyq = 1 / np.maximum(p, q)
    cutoff = fc * nyq
    transition = df * nyq
    m, _ = firwsord("kaiser", 2, transition, 0.002)
    wnd = kaiser(m + 1, beta=5)
    b, _ = firws(m, cutoff, w=wnd)
    n_pad = int(np.ceil((m / 2) / q) * q)
    pad_width = [(0, 0), (n_pad, n_pad), *[(0, 0) for _ in range(segment.ndim - 2)]]
    padded = np.pad(segment, pad_width, mode="edge").astype(np.float64)
    if np.isnan(padded).any():
        missing = np.isnan(padded)
        values = np.where(missing, 0.0, padded)
        resampled = resample_poly(values, p, q, axis=1, window=b)
        weight = _delay_padded_nan_weight(missing, p, q, b.size)
        resampled = resampled.astype(np.float32)
        resampled[weight > 0] = np.nan
    else:
        resampled = resample_poly(padded, p, q, axis=1, window=b).astype(np.float32)
    n_pad_after = n_pad * p // q
    if n_pad_after == 0:
        return resampled
    return resampled[:, n_pad_after:-n_pad_after, :]


def _resample_event_latencies(output, old_pnts, ratio, bounds, indices, original):
    events = events_to_records(output.get("event"))
    urevents = events_to_records(output.get("urevent"))
    if output["trials"] > 1:
        if any("latency" in event for event in events):
            logger.warning(
                "Resampling of epoched data is not recommended (due to anti-aliasing filtering)! "
                "Note: For epoched datasets recomputing urevent latencies is not supported. "
                "The urevent structure will be cleared."
            )
        _resample_epoched_events(events, old_pnts, output["pnts"], ratio)
        output["urevent"] = _restore_event_container(original.get("urevent"), [])
    else:
        _resample_continuous_events(events, bounds, indices, ratio)
        _resample_continuous_events(urevents, bounds, indices, ratio)
        output["urevent"] = _restore_event_container(original.get("urevent"), urevents)
    output["event"] = _restore_event_container(original.get("event"), events)
    if output["trials"] > 1 and any(_is_float_nan(event.get("epoch")) for event in events):
        # Let eeg_checkset remove the NaN latencies so it also rebuilds trial event indices.
        eeg_checkset(output, "eventconsistency")


def _restore_event_container(original_events, events):
    if isinstance(original_events, np.ndarray):
        return np.asarray(events, dtype=object)
    if isinstance(original_events, dict):
        return events[0] if events else {}
    return events


def _resample_epoched_events(events, old_pnts, new_pnts, ratio):
    for event in events:
        if "latency" not in event:
            continue
        if _is_float_nan(event.get("epoch")):
            event["latency"] = np.nan
            continue
        epoch = int(event.get("epoch", 1) or 1)
        event["latency"] = (float(event["latency"]) - (epoch - 1) * old_pnts - 1) * ratio + (epoch - 1) * new_pnts + 1
        _scale_duration(event, ratio)


def _resample_continuous_events(events, bounds, indices, ratio):
    for event in events:
        if "latency" not in event:
            continue
        latency = float(event["latency"])
        if _is_boundary_event(event) and abs(latency % 1 - 0.5) < 1e-12:
            segment_index = _segment_index(bounds, latency + 0.5)
            event["latency"] = indices[segment_index] - 0.5
        else:
            segment_index = _segment_index(bounds, latency)
            event["latency"] = (latency - bounds[segment_index]) * ratio + indices[segment_index]
        _scale_duration(event, ratio)


def _segment_index(bounds, latency):
    index = int(np.searchsorted(bounds, latency, side="right") - 1)
    return max(0, min(index, len(bounds) - 2))


def _scale_duration(event, ratio):
    if "duration" not in event or event["duration"] in (None, ""):
        return
    event["duration"] = float(event["duration"]) * ratio


def upfirdn_raw(x, h, p, q):
    """Upfirdn implementation for resampling.

    Parameters
    ----------
    x : array_like
        Input signal.
    h : array_like
        Filter coefficients.
    p : int
        Upsampling factor.
    q : int
        Downsampling factor.

    Returns
    -------
    y : ndarray
        Filtered and resampled signal.
    """
    x = np.array(x, copy=True)
    h = np.array(h).flatten()

    # If x is a row vector, convert it to a column vector.
    is_row_vector = False
    if x.ndim == 2 and x.shape[0] == 1 and x.shape[1] > 1:
        x = x.T
        is_row_vector = True

    rx, cx = x.shape
    Lh = h.size
    Ly = math.ceil(((rx - 1) * p + Lh) / q)
    y = np.zeros((Ly, cx))

    for c in range(cx):
        for m in range(Ly):
            n = (m * q) // p
            lm = (m * q) % p
            # k goes from max(0, n - rx + 1) to n (inclusive)
            for k in range(max(0, n - rx + 1), n + 1):
                if k * p + lm < Lh:
                    y[m, c] += h[k * p + lm] * x[n - k, c]

    if is_row_vector:
        y = y.T

    return y


def resample_raw(x, p, q, h=None):
    """Change the sample rate of x by a factor of p/q.

    Parameters
    ----------
    x : array_like
        The data to be resampled.
    p : int
        The upsampling factor.
    q : int
        The downsampling factor.
    h : array_like, optional
        The filter coefficients. If not provided, a Kaiser-windowed sinc filter is used.

    Returns
    -------
    y : ndarray
        The resampled array. If input is a vector, output will be a vector.
    h : ndarray
        The filter coefficients used.
    """
    # Input validation
    if not isinstance(p, (int, np.integer)) or not isinstance(q, (int, np.integer)):
        raise ValueError("p and q must be positive integers")
    if p <= 0 or q <= 0:
        raise ValueError("p and q must be positive integers")

    x = np.asarray(x)
    is_1d = x.ndim == 1

    if is_1d:
        x = x.reshape(-1, 1)
    elif x.ndim == 2 and x.shape[0] == 1:
        x = x.T

    # Simplify decimation and interpolation factors
    great_common_divisor = gcd(p, q)
    if great_common_divisor > 1:
        p = p // great_common_divisor
        q = q // great_common_divisor

    if h is None:
        # Properties of the antialiasing filter
        log10_rejection = -3.0
        stopband_cutoff_f = 1.0 / (2.0 * max(p, q))
        roll_off_width = stopband_cutoff_f / 10.0

        rejection_dB = -20.0 * log10_rejection
        L = ceil((rejection_dB - 8.0) / (28.714 * roll_off_width))

        # Ideal sinc filter
        t = np.arange(-L, L + 1)
        ideal_filter = 2 * p * stopband_cutoff_f * np.sinc(2 * stopband_cutoff_f * t)

        if 21 <= rejection_dB <= 50:
            beta = 0.5842 * (rejection_dB - 21.0) ** 0.4 + 0.07886 * (rejection_dB - 21.0)
        elif rejection_dB > 50:
            beta = 0.1102 * (rejection_dB - 8.7)
        else:
            beta = 0.0

        h = ideal_filter * signal.windows.kaiser(2 * L + 1, beta)

    if not np.isrealobj(h):
        raise ValueError("The filter h should be a real vector")

    h = np.asarray(h)
    if h.ndim != 1:
        raise ValueError("The filter h should be a vector")

    Lx = x.shape[0]
    Lh = len(h)
    L = (Lh - 1) / 2.0
    Ly = ceil(Lx * p / q)

    # Pre and postpad filter response
    nz_pre = floor(q - np.mod(L, q))
    h_padded = np.pad(h, (nz_pre, 0), 'constant')

    offset = floor((L + nz_pre) / q)
    nz_post = 0
    while ceil(((Lx - 1) * p + nz_pre + Lh + nz_post) / q) - offset < Ly:
        nz_post += 1
    h_padded = np.pad(h_padded, (0, nz_post), 'constant')

    # Filtering - fixed upfirdn usage
    y = upfirdn_raw(x, h_padded, p, q)
    y = y[offset : offset + Ly]

    # Restore original dimensionality
    if is_1d:
        y = y.flatten()
    else:
        y = y.reshape(-1, x.shape[1])

    return y, h
