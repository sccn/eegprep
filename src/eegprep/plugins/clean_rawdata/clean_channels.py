"""EEG channel cleaning utilities."""

import logging
from typing import Any, Dict

import numpy as np

from eegprep.plugins.firfilt.design import design_fir

from ...functions.miscfunc.misc import finite_matmul, round_mat
from ...functions.sigprocfunc.electrode_geometry import validate_electrode_positions
from .private.channel_removal import (
    copy_clean_channel_mask,
    remove_channels_without_pop_select,
    update_clean_channel_mask,
)
from .private.ransac import calc_projector
from .private.sigproc import filtfilt_fast
from .private.stats import mad

logger = logging.getLogger(__name__)

# Historical RANSAC seed. The default keeps the previous fixed draw sequence.
DEFAULT_RANSAC_SEED = 5489


def _is_missing_coord(value: Any) -> bool:
    """True when MATLAB ``isempty`` is true: ``[]``, ``''``, an empty array, or None."""
    if value is None or (isinstance(value, str) and value == ''):
        return True
    if isinstance(value, np.ndarray):
        return value.size == 0
    return isinstance(value, (list, tuple)) and len(value) == 0


def _coord_or_nan(value: Any) -> float:
    if _is_missing_coord(value):
        return np.nan
    if isinstance(value, (list, tuple, np.ndarray)):
        arr = np.asarray(value, dtype=float).reshape(-1)
        if arr.size != 1:
            raise ValueError('channel coordinate must be a scalar')
        return float(arr[0])
    return float(value)


def _concat_length(values: list[Any]) -> int:
    """Element count of ``[chanlocs.X]``: empty coordinates contribute nothing."""
    total = 0
    for value in values:
        if _is_missing_coord(value):
            continue
        if isinstance(value, (list, tuple, np.ndarray)):
            total += int(np.asarray(value).size)
        else:
            total += 1
    return total


def clean_channels(
    EEG: Dict[str, Any],
    corr_threshold: float = 0.8,
    noise_threshold: float = 5.0,
    window_len: float = 5,
    max_broken_time: float = 0.4,
    num_samples: int = 50,
    subset_size: float = 0.25,
    *,
    seed: int = DEFAULT_RANSAC_SEED,
    return_diagnostics: bool = False,
) -> Dict[str, Any] | tuple[Dict[str, Any], Dict[str, Any]]:
    """Remove channels with problematic data from a continuous data set.

    This is an automated artifact rejection function which ensures that the data contains no channels
    that record only noise for extended periods of time. If channels with control signals are
    contained in the data these are usually also removed. The criterion is based on correlation: if a
    channel has lower correlation to its robust estimate (based on other channels) than a given threshold
    for a minimum period of time (or percentage of the recording), it will be removed.

    Args:
      EEG: Continuous data set, assumed to be appropriately high-passed
        (e.g. >0.5Hz or with a 0.5Hz - 2.0Hz transition band).
      corr_threshold: Correlation threshold. If a channel is correlated at
        less than this value to its robust estimate (based on other channels),
        it is considered abnormal in the given time window.
      noise_threshold: If a channel has more (high-frequency) noise relative to its signal
        than this value, in standard deviations from the channel population mean,
        it is considered abnormal.
      window_len: Length of the windows (in seconds) for which correlation is computed; ideally
        short enough to reasonably capture periods of global artifacts or intermittent
        sensor dropouts, but not shorter (for statistical reasons).
      max_broken_time: Maximum time (either in seconds or as fraction of the recording)
        during which a channel is allowed to have artifacts. Reasonable range:
        0.1 (very aggressive) to 0.6 very lax).
      num_samples: Number of samples generated for a RANSAC reconstruction. This is the
        number of samples to generate in the random sampling consensus process. The larger
        this value, the more robust but also slower the processing will be.
      subset_size: Subset size as a fraction of the channel count.
        ``round(subset_size * nbchan)`` channels are drawn, including when
        ``subset_size`` is greater than or equal to 1. A count larger than
        the number of channels raises ``ValueError``.
      seed: Seed for the RANSAC subset draws. The default is 5489. Draws use
        ``numpy.random.RandomState`` in the same order as the fixed seed did.
      return_diagnostics: When true, return ``(EEG, diagnostics)`` instead of
        ``EEG``. The dict holds the noise scores, noise z-scores, noise flags,
        RANSAC correlations, correlation flags, window offsets, criteria,
        ``seed``, and any prior ``clean_channel_mask``. Channel indices and
        sample offsets are 0-based positions in the input. Correlations cover
        ``usable_channels`` only. ``usable_locations`` and ``projector`` are
        the arguments and result of ``calc_projector`` for
        ``RandomState(seed)``. ``window_length`` is the sample count of each
        window. ``detected_channels`` is the removal criterion and
        ``removed_channels`` is what this call deleted. More than 75% flagged
        raises ``ValueError``. ``clean_channel_mask`` on the dataset is true
        for original channels that remain. It is left unchanged when nothing
        is removed.

    The input ``data`` array is replaced with float64 for the computation,
    and the returned dataset stores float32 when the input was float32. When
    nothing is removed, the same dataset object is returned and ``etc`` is
    unchanged.
    When channels are removed, the returned dataset is new. The caller's
    channel count and ``etc`` stay as they were, while the caller's samples
    are the float64 array written before that copy. Copy the dataset with
    ``copy.deepcopy`` first when the original recording must be preserved.

    Identical or collinear electrode positions raise ``ValueError``.
    Planar or nearly planar positions, including a ring, warn and channel
    removal still runs. EEGLAB does not reject those layouts.

    Returns
    -------
    EEG : data set with bad channels removed
    diagnostics : dict, only when ``return_diagnostics`` is true
    """
    single_input = np.asarray(EEG['data']).dtype == np.float32
    EEG['data'] = np.asarray(EEG['data'], dtype=np.float64)
    C, S = EEG['data'].shape
    Fs = EEG['srate']
    window_len_seconds = float(window_len)
    max_broken_time_argument = float(max_broken_time)
    subset_size_argument = float(subset_size)
    chanlocs = EEG.get('chanlocs')
    if chanlocs is None or len(chanlocs) == 0:
        raise ValueError('To use this function most of your channels should have X,Y,Z location measurements.')

    subset_size = int(round_mat(C * float(subset_size)))
    # randsample in clean_channels.m indexes the channel pool. A request
    # longer than that pool has no in-range index.
    if subset_size > C:
        raise ValueError(f"subset_size rounds to {subset_size} channels, which is more than the {C} channels available")
    if max_broken_time < 1:
        max_broken_time = S * max_broken_time
    else:
        max_broken_time = round_mat(Fs) * max_broken_time

    window_len = int(window_len * round_mat(Fs))
    wnd = np.arange(int(window_len))
    offsets = np.arange(0, S - window_len, window_len, dtype=int)
    W = len(offsets)

    logger.info('Scanning for bad channels...')

    noisiness = None
    znoise = None
    if Fs > 100:
        B = design_fir(100, 2 * np.array([0, 45, 50, Fs / 2]) / Fs, [1, 1, 0, 0])
        X = np.zeros((S, C))
        for c in range(C):
            X[:, c] = filtfilt_fast(B, 1, EEG['data'][c, :])

        noisiness = mad(EEG['data'].T - X) / mad(X)
        znoise = (noisiness - np.median(noisiness)) / (mad(noisiness) * 1.4826)

        # trim channels based on that
        noise_mask = znoise > noise_threshold
    else:
        X = EEG['data'].T
        noise_mask = np.zeros(C, dtype=bool)  # transpose added in MATLAB comment

    coordinate_values = [[channel.get(coord) for channel in chanlocs] for coord in ('X', 'Y', 'Z')]
    # clean_channels.m: length([chanlocs.X/Y/Z]) > n*0.5, then RANSAC uses complete triples only.
    if any(_concat_length(values) <= len(chanlocs) * 0.5 for values in coordinate_values):
        raise ValueError('To use this function most of your channels should have X,Y,Z location measurements.')
    missing = np.asarray(
        [[_is_missing_coord(value) for value in values] for values in coordinate_values],
        dtype=bool,
    )
    usable_channels = np.flatnonzero(~np.any(missing, axis=0))
    xyz = np.full((3, len(chanlocs)), np.nan)
    for index in usable_channels:
        for axis, values in enumerate(coordinate_values):
            xyz[axis, index] = _coord_or_nan(values[index])

    locs = xyz[:, usable_channels].T
    validate_electrode_positions(locs, operation="clean_channels")
    X = np.asarray(X[:, usable_channels])

    # Replicate MATLAB's default randseed, for exact compatibility.
    stream = np.random.RandomState(seed)
    P = np.asarray(calc_projector(locs, num_samples, subset_size, stream=stream))
    corrs = np.zeros((len(usable_channels), W))

    time_passed_list = np.zeros(W)
    for o in range(W):
        import time

        start_time = time.time()

        XX = X[offsets[o] + wnd, :]
        YY = np.sort(np.reshape(finite_matmul(XX, P).T, (num_samples, -1)), axis=0)
        YY = np.reshape(YY[int(round_mat(num_samples / 2)) - 1, :], (-1, window_len)).T

        for c in range(len(usable_channels)):
            numerator = np.sum(XX[:, c] * YY[:, c])
            denominator = np.sqrt(np.sum(XX[:, c] ** 2)) * np.sqrt(np.sum(YY[:, c] ** 2))
            corrs[c, o] = numerator / denominator

        time_passed_list[o] = time.time() - start_time
        median_time_passed = np.median(time_passed_list[: o + 1])
        if o % 50 == 0:
            logger.info(f'{o + 1:3d}/{W} blocks, {median_time_passed * (W - o - 1) / 60:.1f} minutes remaining.')

    flagged = corrs < corr_threshold

    # mark all channels for removal which have more flagged samples than the maximum number of
    # ignored samples
    removed_channels = np.zeros(C, dtype=bool)
    removed_channels[usable_channels] = np.sum(flagged, axis=1) * window_len > max_broken_time
    removed_channels = removed_channels | noise_mask
    prior_clean_channel_mask = copy_clean_channel_mask(EEG) if return_diagnostics else None

    if np.mean(removed_channels) > 0.75:
        raise ValueError(
            'More than 75% of your channels were removed -- this is probably caused by incorrect channel location measurements (e.g., wrong cap design).'
        )
    elif np.any(removed_channels):
        try:
            from eegprep import pop_select

            EEG = pop_select(EEG, nochannel=list(np.where(removed_channels)[0]))
        except Exception as e:
            if isinstance(e, ImportError):
                logger.error("Apparently you do not have EEGLAB's pop_select() on the path.")
            else:
                logger.error("Could not select channels using EEGLAB's pop_select(); details: %s", str(e))
                logger.debug("Exception traceback:", exc_info=True)

            logger.info(f'Removing {np.sum(removed_channels)} channels and dropping signal meta-data.')
            EEG = remove_channels_without_pop_select(EEG, removed_channels)
        update_clean_channel_mask(EEG, removed_channels)

    if single_input:
        EEG['data'] = np.asarray(EEG['data'], dtype=np.float32)
    if not return_diagnostics:
        return EEG
    return EEG, {
        'seed': seed,
        'index_base': 0,
        'criteria': {
            'corr_threshold': float(corr_threshold),
            'noise_threshold': float(noise_threshold),
            'window_len': window_len_seconds,
            'max_broken_time': max_broken_time_argument,
            'max_broken_time_samples': float(max_broken_time),
            'num_samples': int(num_samples),
            'subset_size': subset_size_argument,
            'subset_count': int(subset_size),
            'noise_criterion_applied': noisiness is not None,
        },
        'usable_channels': usable_channels,
        'usable_locations': locs,
        'projector': P,
        'window_offsets': offsets,
        'window_length': int(window_len),
        'noise_scores': noisiness,
        'noise_zscores': znoise,
        'noise_flags': noise_mask,
        'correlations': corrs,
        'correlation_flags': flagged,
        'flagged_window_counts': np.sum(flagged, axis=1),
        'detected_channels': np.array(removed_channels, dtype=bool, copy=True),
        'removed_channels': np.array(removed_channels, dtype=bool, copy=True),
        'prior_clean_channel_mask': prior_clean_channel_mask,
        'clean_channel_mask': copy_clean_channel_mask(EEG),
    }
