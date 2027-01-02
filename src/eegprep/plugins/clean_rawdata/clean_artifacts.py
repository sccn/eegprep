"""EEG artifact cleaning functions."""

import copy
import functools
import logging
from collections import Counter
from typing import Any, Dict, Optional, Sequence, Tuple, Union

import numpy as np

# Local imports from the eegprep package
from .clean_flatlines import clean_flatlines
from .clean_drifts import clean_drifts
from .clean_channels import clean_channels
from .clean_channels_nolocs import clean_channels_nolocs
from .asr_calibrate import ASRCalibrationError
from .clean_asr import clean_asr
from .clean_windows import clean_windows
from .private.channel_removal import update_clean_channel_mask
from .private.masks import mask_to_intervals
from .private.options import burst_rejection_is_on
from ...functions.adminfunc.eeg_checkset import eeg_checkset
from ...functions.adminfunc.eeg_options import EEG_OPTIONS, apply_option_single, double_precision_inside
from ...functions.miscfunc.misc import round_mat
from ...functions.popfunc.eeg_eegrej import eeg_eegrej
from ...functions.popfunc.eeg_findboundaries import eeg_findboundaries
from ...functions.popfunc.pop_select import pop_select


logger = logging.getLogger(__name__)


def _is_off(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value.lower() == "off"
    return isinstance(value, np.ndarray) and value.size == 0


def _numeric_pair(value: Any, name: str) -> tuple[float, float]:
    if isinstance(value, np.ndarray):
        value = value.reshape(-1).tolist()
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        raise ValueError(f"{name} must be a (low, high) pair or 'off'.")
    return float(value[0]), float(value[1])


_DISTANCE_MODES = {
    'euclidian': None,
    'euclidean': None,
    'riemannian': True,
}

#                               Public API


def _round_after_channel_select(EEG: Dict[str, Any]) -> None:
    # Match pop_select -> eeg_checkset.m:790-793 single rounding before clean_asr.m:139 casts back to double
    # (clean_artifacts.m:215,224, clean_flatlines.m:59, clean_channels.m:149, clean_channels_nolocs.m:125).
    if EEG_OPTIONS["option_single"]:
        EEG["data"] = EEG["data"].astype(np.float32).astype(np.float64)


def _rounded_once_at_the_end(function):
    """Keep stages in double precision except where EEGLAB's pop_select rounds, and round returned datasets."""

    @functools.wraps(function)
    def rounded(*args, **kwargs):
        with double_precision_inside():
            EEG, HP, BUR, removed_channels = function(*args, **kwargs)
        return apply_option_single(EEG), apply_option_single(HP), apply_option_single(BUR), removed_channels

    return rounded


def _restore_channels(original: dict, cleaned: dict, selected_counts: Counter[str]) -> dict:
    cleaned = eeg_checkset(cleaned, "eventconsistency")
    boundaries = [cleaned["event"][i] for i in eeg_findboundaries(EEG=cleaned)]
    if boundaries:
        # Each boundary is on the shortened timeline. Undo earlier cuts to get 1-based inclusive regions.
        durations = np.array([event["duration"] for event in boundaries])
        starts = np.array([event["latency"] for event in boundaries]) + np.r_[0, np.cumsum(durations)[:-1]]
        regions = np.ceil(np.column_stack((starts, starts + durations - 1)))
        original = eeg_eegrej(original, regions)

    if original["pnts"] != cleaned["pnts"]:
        raise ValueError("Issue with adding back removed channels. Remove channels, then remove bad portions of data.")

    # The noisy-channel mask can be indexed after flatline removal. Match labels across both stages.
    labels = [loc["labels"] for loc in original["chanlocs"]]
    cleaned_labels = [loc["labels"] for loc in cleaned["chanlocs"]]
    # EEGLAB removes every match when even one channel with that label is rejected.
    removed = selected_counts - Counter(cleaned_labels)
    # MATLAB intersect uses the first occurrence in each list.
    common, original_rows, cleaned_rows = np.intersect1d(labels, cleaned_labels, return_indices=True)
    counts = Counter(labels)
    for label, dest, src in zip(common, original_rows, cleaned_rows):
        if label in removed:
            continue
        if counts[label] > 1:
            logger.warning("Repeated channel label %s. Only the first occurrence receives cleaned data.", label)
        original["data"][dest] = cleaned["data"][src]

    if removed:
        removed_mask = np.array([label in removed for label in labels])
        original = pop_select(original, rmchannel=np.flatnonzero(removed_mask).tolist())
        update_clean_channel_mask(original, removed_mask)
    if "clean_sample_mask" in cleaned["etc"]:
        original["etc"]["clean_sample_mask"] = cleaned["etc"]["clean_sample_mask"]
    return original


@_rounded_once_at_the_end
def clean_artifacts(
    EEG: Dict[str, Any],
    # Core parameters
    ChannelCriterion: Union[float, str, None] = 0.8,
    LineNoiseCriterion: Union[float, str, None] = 4.0,
    BurstCriterion: Union[float, str, None] = 5.0,
    WindowCriterion: Union[float, str, None] = 0.25,
    Highpass: Union[Tuple[float, float], str, None] = (0.25, 0.75),
    # Detail parameters
    ChannelCriterionMaxBadTime: float = 0.5,
    BurstCriterionRefMaxBadChns: Union[float, str, None] = 0.075,
    BurstCriterionRefTolerances: Union[Tuple[float, float], str, None] = (-np.inf, 5.5),
    BurstRejection: Union[bool, str, None] = False,
    WindowCriterionTolerances: Union[Tuple[float, float], str, None] = (-np.inf, 7),
    FlatlineCriterion: Union[float, str, None] = 5.0,
    NumSamples: int = 50,
    SubsetSize: float = 0.25,
    NoLocsChannelCriterion: float = 0.45,
    NoLocsChannelCriterionExcluded: float = 0.1,
    MaxMem: int = 64,
    Distance: str = 'euclidian',
    # Misc.
    Channels: Optional[Sequence[str]] = None,
    Channels_ignore: Optional[Sequence[str]] = None,
    availableRAM_GB: Optional[float] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any], np.ndarray]:
    """All-in-one artifact removal, port of MATLAB clean_artifacts.

    Removes flatline channels, low-frequency drifts, noisy channels, short-time bursts,
    and irrecoverable windows in sequence. Core parameters can be passed as None or 'off'
    to use defaults or disable stages.

    Parameters
    ----------
    EEG : dict
        Raw continuous EEG dataset dict (must include 'data', 'srate', 'chanlocs', etc.).
    ChannelCriterion : float or 'off'
        Minimum channel correlation threshold for channel cleaning; channels below
        this value are considered bad. Pass 'off' to skip channel criterion. Default 0.8.
    LineNoiseCriterion : float or 'off'
        Z-score threshold for line-noise contamination; channels exceeding this are
        considered bad. 'off' disables line-noise check. Default 4.0.
    BurstCriterion : float or 'off'
        ASR standard-deviation cutoff for high-amplitude bursts; values above this
        relative to calibration data are repaired (or removed if BurstRejection='on').
        'off' skips ASR. Default 5.0. ASR is skipped, with a warning, when the
        default spectral shaping filter cannot be designed, when the calibration
        is shorter than one RMS window, when fewer than two of those windows
        can be formed, or when a fit width rounds to a non-positive value.
        That includes Riemannian calibration, whose default window is 0.1 s.
        The recording at this stage is left unchanged and its sampling rate is
        kept. A requested window-removal stage still runs. EEGLAB
        catches only the Euclidean ``clean_asr`` call (``clean_artifacts.m``
        lines 270-275) and returns before that stage and before the rounded
        sampling rate is restored. The Riemannian call (lines 267-268) is
        outside that ``try``/``catch``. Two or three Euclidean RMS windows
        include a rounded width of 0 (``asr_calibrate.m`` lines 392-395).
    WindowCriterion : float or 'off'
        Fraction (0-1) or count of channels allowed to be bad per window; windows with
        more bad channels are removed. 'off' disables final window removal. Default 0.25.
    Highpass : tuple(float, float) or 'off'
        Transition band [low, high] in Hz for initial high-pass filtering. 'off' skips
        drift removal. Default (0.25, 0.75).
    ChannelCriterionMaxBadTime : float
        Maximum tolerated time (seconds or fraction of recording) a channel may be flagged
        bad before being removed. Default 0.5.
    BurstCriterionRefMaxBadChns : float or 'off'
        Maximum fraction of bad channels tolerated when selecting calibration data for ASR.
        'off' uses all data for calibration. Default 0.075.
    BurstCriterionRefTolerances : tuple(float, float) or 'off'
        Power Z-score tolerances for selecting calibration windows in ASR. 'off' uses
        all data. Default (-inf, 5.5).
    BurstRejection : bool or 'on'/'off' or None
        True or 'on' rejects burst segments. False (default), 'off' or None
        repairs them with ASR. Other values raise ValueError. If no unchanged
        stretch longer than five samples remains, burst rejection logs a warning
        and returns zero samples, one boundary event and an all-false
        ``etc['clean_sample_mask']`` of the original length.
    WindowCriterionTolerances : tuple(float, float) or 'off'
        Power Z-score bounds for final window removal. 'off' disables this stage.
        Default (-inf, 7).
    FlatlineCriterion : float or 'off'
        Maximum flatline duration in seconds; channels exceeding this are removed.
        'off' disables flatline removal. Default 5.0.
    NumSamples : int
        Number of RANSAC samples for channel cleaning. Default 50.
    SubsetSize : float
        RANSAC subset size as a fraction of the channel count. Values of 1 or
        more are still multiplied by the channel count. Default 0.25.
    NoLocsChannelCriterion : float
        Correlation threshold for fallback channel cleaning when no channel locations.
        Default 0.45.
    NoLocsChannelCriterionExcluded : float
        Fraction of channels excluded when assessing correlation in nolocs cleaning.
        Default 0.1.
    MaxMem : int
        Maximum memory in MB for ASR processing. Default 64.
    Distance : str
        ASR geometry, ``'euclidian'`` or ``'riemannian'``. ``'riemannian'`` runs
        Riemannian calibration and Riemannian processing, the same choice as
        ``clean_asr(..., useriemannian=True)``.
    Channels : sequence of str or None
        Clean only these channel labels. Other channels keep their original
        values at the retained samples. Default None.
    Channels_ignore : sequence of str or None
        Skip these channel labels during cleaning. They remain in their
        original order at the retained samples. Default None.
    availableRAM_GB : float or None
        Available system RAM in GB to adjust MaxMem. Default None.

    Returns
    -------
    EEG : dict
        Final cleaned EEG dataset. If burst rejection removes the whole
        recording, a warning is logged and the dataset has zero samples,
        one boundary event and an all-false ``etc['clean_sample_mask']``
        of the original length.
    HP : dict
        EEG dataset after initial high-pass (drift removal). With channel
        selection, HP and BUR contain only channels in the cleaning subset
        and omit the recording's original events.
    BUR : dict
        EEG dataset after the burst stage, before final window removal.
        With BurstRejection off it holds the ASR-repaired data. With
        BurstRejection on it holds the kept samples from before ASR.
        It is the same object as EEG when both channel selection and
        the window stage are off.
    removed_channels : ndarray of bool
        One entry per channel in HP order. True marks channels removed by
        this call's channel cleaning step. The cumulative keep mask in
        ``EEG['etc']['clean_channel_mask']``, when present, also accounts for
        flat channels and removals from earlier calls.
    """
    #                Basic argument sanity / aliases
    if availableRAM_GB is not None and not np.isnan(availableRAM_GB):
        MaxMem = int(round_mat(availableRAM_GB * 1000))

    include = Channels is not None and len(Channels) > 0
    exclude = Channels_ignore is not None and len(Channels_ignore) > 0
    if include and exclude:
        raise ValueError('"Channels" and "Channels_ignore" are mutually exclusive – supply at most one.')

    if (include or exclude) and len(EEG["chanlocs"]) == 0:
        raise ValueError("Channels and Channels_ignore require channel labels. Add them with pop_chanedit.")

    distance = str(Distance).strip().lower()
    if distance not in _DISTANCE_MODES:
        raise ValueError("Distance must be 'euclidian', 'euclidean', or 'riemannian'")

    BurstRejection = burst_rejection_is_on(BurstRejection)
    EEG = copy.deepcopy(EEG)
    # Keep float64 so stages only round to single where EEGLAB's pop_select does before ASR.
    EEG['data'] = np.asarray(EEG['data'], dtype=np.float64)

    # Ensure some obligatory fields exist in the structure (MATLAB code assumes)
    if 'etc' not in EEG:
        EEG['etc'] = {}

    original = None
    if include:
        original = EEG
        EEG = pop_select(EEG, channel=list(Channels))
    elif exclude:
        original = EEG
        EEG = pop_select(EEG, nochannel=list(Channels_ignore))
    if original is not None:
        selected_counts = Counter(loc["labels"] for loc in EEG["chanlocs"])
        # Only boundaries introduced by this run should be replayed on the original recording.
        EEG["event"] = []
        _round_after_channel_select(EEG)

    #                     1) Flat‑line channel removal
    if not _is_off(FlatlineCriterion):
        logger.info('Detecting flat line channels...')
        nbchan_before = EEG['data'].shape[0]
        EEG = clean_flatlines(EEG, max_flatline_duration=float(FlatlineCriterion))
        if EEG['data'].shape[0] < nbchan_before:
            _round_after_channel_select(EEG)

    #                        2) High‑pass filtering
    if not _is_off(Highpass):
        logger.info('Applying high‑pass filter...')
        EEG = clean_drifts(EEG, _numeric_pair(Highpass, "Highpass"))
    # Keep a point-in-time snapshot after HP for optional return. Deep-copy so
    # later stages that mutate EEG['etc'] (channel/sample masks) do not bleed
    # into the returned high-pass dataset.
    HP = copy.deepcopy(EEG)

    #            3) Channel cleaning (noisy / disconnected)
    removed_channels = np.zeros(EEG['nbchan'], dtype=bool)
    if not _is_off(ChannelCriterion) or not _is_off(LineNoiseCriterion):
        nbchan_before = EEG['data'].shape[0]
        chancorr_crit = 0.0 if _is_off(ChannelCriterion) else float(ChannelCriterion)
        line_crit = 100.0 if _is_off(LineNoiseCriterion) else float(LineNoiseCriterion)
        try:
            # Match MATLAB clean_artifacts.m line 254:
            # clean_channels(EEG,chancorr_crit,line_crit,[],channel_crit_maxbad_time, num_samples)
            # MATLAB passes [] for window_len (uses default 5) and doesn't pass subset_size (uses default 0.25)
            # Python: not passing window_len uses default 5, and we pass subset_size explicitly (default 0.25)
            EEG, diagnostics = clean_channels(
                EEG,
                corr_threshold=chancorr_crit,
                noise_threshold=line_crit,
                # window_len not passed - uses default 5 (MATLAB passes [] which also uses default 5)
                max_broken_time=float(ChannelCriterionMaxBadTime),
                num_samples=int(NumSamples),
                subset_size=SubsetSize,  # Default 0.25, matches MATLAB default when not passed
                return_diagnostics=True,
            )
            removed_channels = diagnostics['removed_channels']
            del diagnostics
        except ValueError as e:
            # Only the missing-channel-locations case warrants the no-locs fallback;
            # any other ValueError is a genuine failure and must propagate.
            if 'location' not in str(e).lower():
                raise
            logger.warning(f'clean_channels lacks usable locations ({e}); falling back to clean_channels_nolocs.')
            EEG, removed_channels = clean_channels_nolocs(
                EEG,
                min_corr=float(NoLocsChannelCriterion),
                ignored_quantile=float(NoLocsChannelCriterionExcluded),
                window_len=2.0,
                max_broken_time=float(ChannelCriterionMaxBadTime),
            )
        if EEG['data'].shape[0] < nbchan_before:
            _round_after_channel_select(EEG)

    #                     4) Burst repair via ASR
    if not _is_off(BurstCriterion):
        logger.info('Applying ASR burst repair...')
        asr_options: dict[str, Any] = dict(
            cutoff=float(BurstCriterion),
            ref_maxbadchannels=BurstCriterionRefMaxBadChns,
            ref_tolerances=BurstCriterionRefTolerances,
            useriemannian=_DISTANCE_MODES[distance],
            maxmem=int(MaxMem),
        )
        try:
            if BurstRejection:
                asr_eeg, repaired_mask = clean_asr(EEG, return_mask=True, **asr_options)
            else:
                asr_eeg = clean_asr(EEG, **asr_options)
        except ASRCalibrationError as exc:
            logger.warning("ASR calibration failed and the recording was left unchanged. %s", exc)
            asr_eeg = EEG
            if BurstRejection:
                repaired_mask = np.zeros(EEG['data'].shape[1], dtype=bool)

        if BurstRejection:
            sample_mask = ~repaired_mask
            # Convert retained samples to inclusive zero-based intervals.
            retain_intervals = mask_to_intervals(sample_mask, value=True) - 1

            if retain_intervals.size:
                lengths = retain_intervals[:, 1] - retain_intervals[:, 0]
                small = lengths < 5
                for s, e in retain_intervals[small]:
                    sample_mask[s : e + 1] = False
                retain_intervals = retain_intervals[~small]

            if retain_intervals.size:
                # clean_artifacts.m line 296 runs pop_select on EEG, not on BUR:
                # the kept samples are the ones from before ASR.
                rejected_intervals = mask_to_intervals(sample_mask, value=False)
                if rejected_intervals.size:
                    EEG = eeg_eegrej(EEG, rejected_intervals)
            else:
                logger.warning('ASR flagged the whole recording. The returned dataset has no data.')
                EEG = eeg_eegrej(EEG, np.array([[1, EEG['pnts']]]))

            EEG['etc']['clean_sample_mask'] = sample_mask
        else:
            EEG = asr_eeg

    # clean_artifacts.m lines 313-315: BUR is EEG after the burst stage.
    BUR = EEG

    #                     5) Post‑clean windows stage
    if not _is_off(WindowCriterion) and not _is_off(WindowCriterionTolerances):
        logger.info('Final post‑processing – removing irrecoverable windows...')
        tolerances = WindowCriterionTolerances
        if isinstance(tolerances, np.ndarray):
            tolerances = tuple(float(value) for value in tolerances.reshape(-1))
        EEG, _ = clean_windows(
            EEG,
            max_bad_channels=float(WindowCriterion),
            zthresholds=tolerances,
        )

    logger.info('Use vis_artifacts to compare the cleaned data to the original.')

    if original is not None:
        EEG = _restore_channels(original, EEG, selected_counts)

    return EEG, HP, BUR, removed_channels
