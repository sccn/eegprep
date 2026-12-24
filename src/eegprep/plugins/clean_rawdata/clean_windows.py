"""EEG data window cleaning utilities.

This module provides functions for removing periods with abnormally high-power content
from continuous EEG data.
"""

import logging
from copy import deepcopy
from typing import Any, Dict, Sequence, Tuple, Union

import numpy as np

from ...functions.miscfunc.linspace import linspace
from ...functions.miscfunc.matlab_colon import matlab_colon
from ...functions.miscfunc.misc import round_mat
from ...functions.popfunc.eeg_eegrej import eeg_eegrej
from .private.masks import mask_to_intervals
from .private.stats import fit_eeg_distribution
from .private.windows import matlab_window_offsets

logger = logging.getLogger(__name__)


def _window_rms_mu_sigma(
    rms: np.ndarray,
    *,
    min_clean_fraction: float,
    max_dropout_fraction: float,
    quants: Tuple[float, float],
    step_sizes: Tuple[float, float],
    beta: Union[np.ndarray, Sequence[float]],
) -> tuple[float, float]:
    mu, sig, *_rest = fit_eeg_distribution(
        rms,
        min_clean_fraction=min_clean_fraction,
        max_dropout_fraction=max_dropout_fraction,
        quants=quants,
        step_sizes=step_sizes,
        beta=beta,
    )
    if np.isfinite(mu) and np.isfinite(sig) and sig > 0.0:
        return float(mu), float(sig)
    center = float(np.nanmedian(rms))
    scale = float(np.nanmedian(np.abs(rms - center)) * 1.4826)
    if not np.isfinite(center):
        center = 0.0
    if not np.isfinite(scale) or scale <= 0.0:
        scale = 1.0
    return center, scale


def clean_windows(
    EEG: Dict[str, Any],
    max_bad_channels: Union[int, float] = 0.2,
    zthresholds: Tuple[float, float] = (-3.5, 5),
    window_len: float = 1.0,
    window_overlap: float = 0.66,
    max_dropout_fraction: float = 0.1,
    min_clean_fraction: float = 0.25,
    truncate_quant: Tuple[float, float] = (0.022, 0.6),
    step_sizes: Tuple[float, float] = (0.01, 0.01),
    shape_range: Union[np.ndarray, Sequence[float]] = np.arange(1.7, 3.6, 0.15),
    *,
    return_diagnostics: bool = False,
) -> Tuple[Dict[str, Any], np.ndarray] | Tuple[Dict[str, Any], np.ndarray, Dict[str, Any] | None]:
    """Remove periods with abnormally high-power content from continuous data.

    This function cuts segments from the data which contain high-power artifacts.
    Specifically, only windows are retained which have less than a certain
    fraction of *bad* channels, where a channel is bad in a window if its RMS
    power is above or below some *z*-threshold relative to a robust estimate
    of clean EEG power in that channel. When the generalized-Gaussian fit does
    not return a positive scale, that estimate is the median and MAD of the
    window RMS values, and windows outside the thresholds are still removed.
    A channel whose window RMS values are all equal has scale 0 and is the
    highest score in every window, so it uses a high-amplitude bad-channel
    slot. The fit's width grid is ``round(n * (max_width:-step:min_width))``.
    A rounded width of 1 or less raises ``ValueError`` from ``clean_windows``.
    EEGLAB's ``fit_eeg_distribution.m`` descends that grid. At width 1,
    ``X(1:m,:)`` is a row whenever the dropout grid has more than one
    column, ``histc`` returns a row, and ``logq(1:end-1,:)`` is empty, so
    line 126 raises ``MATLAB:bsxfun:arrayDimensionsMustMatch``. The nested
    copy in ``asr_calibrate.m`` transposes a one-row histogram (line 397)
    and does not hit that ``bsxfun``. Eleven to twenty-two windows still fit.

    Args
    ----
    EEG : dict
        Continuous dataset using the EEGLAB dict schema. The data is
        expected to be high-passed appropriately (>1 Hz recommended).
    max_bad_channels : int | float
        The maximum number **or** fraction of channels that may exceed the
        thresholds inside a time-window for the window to be kept. Values in
        (0,1) are interpreted as a fraction; otherwise as an absolute count.
    zthresholds : tuple(float, float)
        Lower and upper *z*-score limits for RMS power ([low, high]).
    window_len : float
        Window length in seconds. Should be at least half a period of the high-
        pass cut-off that was used. Default is 1 s.
    window_overlap : float
        Fractional overlap between consecutive windows (0-1). Higher overlap
        finds more artefacts but is slower. Default is 0.66 (≈⅔ overlap).
    max_dropout_fraction : float
        Maximum fraction of windows that may have arbitrarily low amplitude
        (e.g. sensor unplugged). Default is 0.1.
    min_clean_fraction : float
        Minimum fraction of windows expected to be clean (essentially
        uncontaminated EEG). Default is 0.25.
    truncate_quant : tuple(float, float)
        Quantile range of the truncated Gaussian to fit (default (0.022,0.6)).
    step_sizes : tuple(float, float)
        Grid-search step sizes in quantiles for lower/upper edge.
    shape_range : sequence(float)
        Range for the *beta* shape parameter in the generalised Gaussian used
        for distribution fitting.
    return_diagnostics : bool
        When true, also return a dict with the window offsets,
        ``window_length`` (the sample count of each window), per-channel RMS
        z-scores, the criteria, and any prior ``clean_sample_mask``. Channel
        indices and sample offsets are 0-based positions in the input.
        ``window_flags`` is true for windows rejected from those z-scores.
        ``zscores`` has shape ``(channels, windows)``.

    The input dataset is deep-copied and is not modified. Samples are
    processed in float64 and the returned dataset stores them in the input
    floating-point dtype. The returned dataset's ``etc['clean_sample_mask']``
    marks samples retained after composing with a prior mask of the same
    kept-sample count. A kept run made of only the first sample or only the
    last sample is removed from the returned dataset as EEGLAB's
    ``pop_select`` does, while ``sample_mask`` and ``etc['clean_sample_mask']``
    still mark that sample as retained, so the mask can count one more kept
    sample than ``pnts`` at each edge. The object passed in remains the
    pre-call recording.

    Returns
    -------
    EEG : dict
        The passed-in structure with bad time periods excised.
    sample_mask : np.ndarray[bool]
        Boolean mask (length == original ``pnts``) indicating which samples are
        retained (``True``) or removed (``False``).
    diagnostics : dict or None
        Included only when ``return_diagnostics`` is true.
        Empty data is returned unchanged with an empty sample mask and
        ``None`` diagnostics.
    """
    #                           Input handling
    # Operate on a deep copy so the caller's dataset is never mutated.
    EEG = deepcopy(EEG)
    input_data = np.asarray(EEG['data'])
    output_dtype = input_data.dtype if np.issubdtype(input_data.dtype, np.floating) else np.dtype(np.float64)
    EEG['data'] = input_data.astype(np.float64, copy=True)
    C, S = EEG['data'].shape
    Fs = EEG['srate']

    if C == 0 or S == 0:
        logger.info('No data left for time window rejection.')
        EEG['data'] = EEG['data'].astype(output_dtype)
        empty_mask = np.ones(0, dtype=bool)
        return (EEG, empty_mask, None) if return_diagnostics else (EEG, empty_mask)

    requested_max_bad_channels = max_bad_channels
    if max_bad_channels is not None and 0 < max_bad_channels < 1:
        max_bad_channels = int(round_mat(C * max_bad_channels))
    else:
        max_bad_channels = int(max_bad_channels)

    shape_range = np.asarray(shape_range)

    # clean_windows.m keeps N = window_len*srate. 0:N-1 is an integer index of
    # length floor(N); the unrounded product is the colon step, the stop, and
    # the RMS divisor.
    N = float(window_len) * float(Fs)
    wnd = matlab_colon(0.0, 1.0, N - 1.0)
    if wnd.size == 0:
        raise ValueError('Window length too small - results in N <= 0.')
    wnd = wnd.astype(int)

    step = N * (1.0 - window_overlap)
    if step <= 0:
        # Avoid infinite loop when overlap >= 1
        step = 1.0
    offsets = matlab_window_offsets(S, N, step)
    if len(offsets) == 0:
        raise ValueError('Not enough data for even a single window.')
    W = len(offsets)
    quants = np.asarray(truncate_quant, dtype=float)
    max_width = float(quants[1] - quants[0])
    min_width = float(min_clean_fraction) * max_width
    width_step = float(np.asarray(step_sizes, dtype=float).reshape(-1)[1])
    # fit_eeg_distribution.m descends this grid. m == 1 makes the histogram a
    # row, and line 126 bsxfun fails. m == 0 indexes X(m,:) at line 115.
    widths = matlab_colon(max_width, -width_step, min_width)
    if widths.size and int(np.min(round_mat(W * widths))) <= 1:
        smallest = int(np.min(round_mat(W * widths)))
        raise ValueError(
            f"clean_windows: Too few windows ({W}) to fit the EEG distribution: "
            f"round(n * width) is {smallest} and must be greater than 1. "
            "Use a longer recording or set WindowCriterion to 'off'."
        )

    logger.info('Determining time window rejection thresholds...')

    wz = np.zeros((C, W), dtype=float)
    for c in reversed(range(C)):
        Xsq = EEG['data'][c, :] ** 2  # power
        # Gather samples for all windows using broadcasting (W, N)
        indices = offsets[:, None] + wnd[None, :]
        rms = np.sqrt(np.sum(Xsq[indices], axis=1) / N)
        if rms.size and np.all(rms == rms.flat[0]):
            wz[c, :] = np.inf
            continue
        mu, sig = _window_rms_mu_sigma(
            rms,
            min_clean_fraction=min_clean_fraction,
            max_dropout_fraction=max_dropout_fraction,
            quants=truncate_quant,
            step_sizes=step_sizes,
            beta=shape_range,
        )
        wz[c, :] = (rms - mu) / sig
    logger.info('done.')

    #                Identify windows to be removed/kept
    swz = np.sort(wz, axis=0)  # sort each column (ascending)

    remove_mask = np.zeros(W, dtype=bool)
    zmin, zmax = zthresholds
    if zmax > 0:
        # upper threshold – check the (max_bad_channels+1)-th largest value
        idx_hi = C - max_bad_channels - 1  # zero-based index
        idx_hi = max(min(idx_hi, C - 1), 0)
        highest = swz[idx_hi, :]
        # +inf is a zero-variance channel. It holds this rank, and the threshold applies to a finite score.
        remove_mask |= np.isfinite(highest) & (highest > zmax)
    if zmin < 0:
        # lower threshold – check the (max_bad_channels+1)-th smallest value
        idx_lo = max_bad_channels
        idx_lo = max(min(idx_lo, C - 1), 0)
        remove_mask |= swz[idx_lo, :] < zmin

    removed_windows = np.where(remove_mask)[0]

    sample_mask = np.ones(S, dtype=bool)
    for w in removed_windows:
        start = offsets[w]
        sample_mask[start : start + wnd.size] = False

    kept_pct = 100.0 * np.mean(sample_mask)
    kept_seconds = np.count_nonzero(sample_mask) / Fs
    logger.info(f'Keeping {kept_pct:.1f}% ({kept_seconds:.0f} seconds) of the data.')

    # clean_windows.m:136 selects with pop_select(signal,'point',retain). pop_select.m:586-606
    # leaves a bound equal to sample 1 or EEG.pnts in place, so a kept run that is only the
    # first or only the last sample is rejected. sample_mask still marks it as kept.
    selected = sample_mask.copy()
    selected[0] &= selected[1]
    selected[-1] &= selected[-2]
    rejected_intervals = mask_to_intervals(selected, value=False)
    if rejected_intervals.size:
        EEG = eeg_eegrej(EEG, rejected_intervals)
    # eeg_eegrej keeps a proportional xmax. eeg_checkset.m:849-854 snaps it
    # only when round(srate*(xmax-xmin)+1) is not pnts, including the empty
    # result xmin - 1/srate. round_mat is MATLAB's half-away-from-zero rule.
    # Python round leaves an even .5 in place.
    pnts = int(EEG['pnts'])
    xmin = float(EEG['xmin'])
    srate = float(EEG['srate'])
    xmax = float(EEG['xmax'])
    if int(round_mat(srate * (xmax - xmin) + 1)) != pnts:
        EEG['xmax'] = (pnts - 1) / srate + xmin
        if np.asarray(EEG.get('times', [])).size != pnts:
            EEG['times'] = linspace(xmin * 1000.0, float(EEG['xmax']) * 1000.0, pnts)
    EEG['data'] = np.asarray(EEG['data'], dtype=output_dtype)

    if 'etc' not in EEG:
        EEG['etc'] = {}

    etc = EEG['etc']
    prior_clean_sample_mask = None
    if return_diagnostics and 'clean_sample_mask' in etc:
        prior_clean_sample_mask = np.asarray(etc['clean_sample_mask'], dtype=bool).copy()
    if 'clean_sample_mask' in etc:
        prev_mask = np.asarray(etc['clean_sample_mask']).astype(bool)
        one_inds = np.where(prev_mask)[0]
        if len(one_inds) == len(sample_mask):
            prev_mask[one_inds] = sample_mask
            etc['clean_sample_mask'] = prev_mask
        else:
            # clean_windows.m warns and leaves the previous mask in place.
            logger.warning('EEG.etc.clean_sample is present. It is overwritten.')
    else:
        etc['clean_sample_mask'] = sample_mask

    if not return_diagnostics:
        return EEG, sample_mask
    stored_mask = np.asarray(etc['clean_sample_mask'], dtype=bool).copy()
    step_size_values = tuple(float(value) for value in np.asarray(step_sizes, dtype=float).reshape(-1))
    return (
        EEG,
        sample_mask,
        {
            'index_base': 0,
            'criteria': {
                'max_bad_channels': int(max_bad_channels),
                'max_bad_channels_argument': requested_max_bad_channels,
                'zthresholds': (float(zthresholds[0]), float(zthresholds[1])),
                'window_len': float(window_len),
                'window_step': float(step),
                'window_overlap': float(window_overlap),
                'max_dropout_fraction': float(max_dropout_fraction),
                'min_clean_fraction': float(min_clean_fraction),
                'truncate_quant': (float(truncate_quant[0]), float(truncate_quant[1])),
                'step_sizes': step_size_values,
                'shape_range': np.asarray(shape_range, dtype=float).copy(),
            },
            'window_offsets': offsets,
            'window_length': int(wnd.size),
            'zscores': wz,
            'window_flags': remove_mask,
            'sample_mask': sample_mask,
            'prior_clean_sample_mask': prior_clean_sample_mask,
            'clean_sample_mask': stored_mask,
        },
    )
