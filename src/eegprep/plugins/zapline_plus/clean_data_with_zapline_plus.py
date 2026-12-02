"""Port of Zapline-plus ``clean_data_with_zapline_plus`` (MIT, Marius Klug).

Zapline-plus (Klug and Kloosterman 2022) wraps ZapLine (de Cheveigne 2020) with
automatic detection of the noise frequencies, adaptive chunking of the
recording, an outlier rule that picks the number of removed components per
chunk, and a loop that relaxes or tightens that rule until the spectrum around
the noise frequency is neither over- nor under-cleaned.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.signal import fftconvolve, find_peaks, firwin, kaiserord
from scipy.spatial.distance import pdist
from threadpoolctl import threadpool_limits

from ._zapline import (
    apply_chunk,
    apply_chunk_factors,
    fit_chunk,
    matlab_quantile,
    matlab_round,
    pwelch,
    smoothing_period,
)
from .find_next_noisefreq import DEFAULT_LOWER_THRESHDIFF, find_next_noisefreq

logger = logging.getLogger(__name__)

RECOMMENDED_MAX_SRATE = 500
SIGMA_STEP = 0.25
# MATLAB `bandpass` defaults used for the chunk segmentation filter.
BANDPASS_STEEPNESS = 0.85
BANDPASS_ATTENUATION_DB = 60.0
# 'line' searches these ranges, as the MATLAB code does (upper edges exclusive).
LINE_SEARCH_RANGES = ((49.0, 50.0), (59.0, 60.0))


@dataclass
class ZaplineResult:
    """Everything one Zapline-plus run produces, channel-major."""

    data: np.ndarray
    config: dict[str, Any]
    analytics: dict[str, Any]
    filters: list[list[dict[str, Any]]]
    flat_channels: list[int] = field(default_factory=list)


def clean_data_with_zapline_plus(
    data: np.ndarray,
    srate: float,
    noisefreqs: str | float | Sequence[float] | None = None,
    **options: Any,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Remove line noise and other narrow-band noise with Zapline-plus.

    Args:
        data: Continuous data, ``(channels, samples)``.
        srate: Sampling rate in Hz.
        noisefreqs: ``None`` to detect the noise frequencies between ``minfreq``
            and ``maxfreq``; ``'line'`` to look for the strongest of 50 or 60 Hz;
            or one or more frequencies in Hz.
        **options: Zapline-plus options with the MATLAB names and defaults; see
            :func:`eegprep.zapline_plus`.

    Returns:
        ``(clean, config, analytics)``: the cleaned data (float64), the options
        used with the frequencies found (pass ``**config`` back to reproduce the
        run), and the per-frequency results with the MATLAB field names.
    """
    result = run_zapline_plus(data, srate, noisefreqs, **options)
    return result.data, result.config, result.analytics


def run_zapline_plus(
    data: np.ndarray,
    srate: float,
    noisefreqs: str | float | Sequence[float] | None = None,
    *,
    fixedNremove: int = 1,
    minfreq: float = 17.0,
    maxfreq: float = 99.0,
    detectionWinsize: float = 6.0,
    coarseFreqDetectPowerDiff: float = 4.0,
    coarseFreqDetectLowerPowerDiff: float = DEFAULT_LOWER_THRESHDIFF,
    searchIndividualNoise: bool = True,
    freqDetectMultFine: float = 2.0,
    maxProportionAboveUpper: float = 0.005,
    maxProportionBelowLower: float = 0.005,
    adaptiveNremove: bool = True,
    noiseCompDetectSigma: float = 3.0,
    adaptiveSigma: bool = True,
    minsigma: float = 2.5,
    maxsigma: float = 5.0,
    chunkLength: float = 0,
    winSizeCompleteSpectrum: float = 300,
    detailedFreqBoundsUpper: Sequence[float] = (-0.05, 0.05),
    detailedFreqBoundsLower: Sequence[float] = (-0.4, 0.1),
    nkeep: int = 0,
    segmentLength: float = 1.0,
    minChunkLength: float = 30.0,
    prominenceQuantile: float = 0.95,
    saveSpectra: bool = False,
    extra_pass_db: float | None = None,
) -> ZaplineResult:
    """Run Zapline-plus and return the cleaned data, analytics and fitted filters.

    See :func:`clean_data_with_zapline_plus` for the arguments. Options are
    validated as the MATLAB ``inputParser`` does. BLAS is limited to one thread
    where ``threadpoolctl`` controls it (OpenBLAS, MKL, BLIS), so results do not
    depend on the thread count there; Apple Accelerate is not controlled.
    """
    opts = {
        "fixedNremove": int(_scalar("fixedNremove", fixedNremove, integer=True, nonnegative=True)),
        "minfreq": _scalar("minfreq", minfreq, positive=True),
        "maxfreq": _scalar("maxfreq", maxfreq, positive=True),
        "detectionWinsize": _scalar("detectionWinsize", detectionWinsize, positive=True),
        "coarseFreqDetectPowerDiff": _scalar("coarseFreqDetectPowerDiff", coarseFreqDetectPowerDiff, positive=True),
        "coarseFreqDetectLowerPowerDiff": _scalar(
            "coarseFreqDetectLowerPowerDiff", coarseFreqDetectLowerPowerDiff, positive=True
        ),
        "searchIndividualNoise": _flag("searchIndividualNoise", searchIndividualNoise),
        "freqDetectMultFine": _scalar("freqDetectMultFine", freqDetectMultFine, positive=True),
        "maxProportionAboveUpper": _scalar("maxProportionAboveUpper", maxProportionAboveUpper, positive=True),
        "maxProportionBelowLower": _scalar("maxProportionBelowLower", maxProportionBelowLower, positive=True),
        "adaptiveNremove": _flag("adaptiveNremove", adaptiveNremove),
        "noiseCompDetectSigma": _scalar("noiseCompDetectSigma", noiseCompDetectSigma, positive=True),
        "adaptiveSigma": _flag("adaptiveSigma", adaptiveSigma),
        "minsigma": _scalar("minsigma", minsigma, positive=True),
        "maxsigma": _scalar("maxsigma", maxsigma, positive=True),
        "chunkLength": _scalar("chunkLength", chunkLength, integer=True, nonnegative=True),
        "winSizeCompleteSpectrum": _scalar(
            "winSizeCompleteSpectrum", winSizeCompleteSpectrum, integer=True, positive=True
        ),
        "detailedFreqBoundsUpper": _bounds("detailedFreqBoundsUpper", detailedFreqBoundsUpper),
        "detailedFreqBoundsLower": _bounds("detailedFreqBoundsLower", detailedFreqBoundsLower),
        "nkeep": int(_scalar("nkeep", nkeep, integer=True, nonnegative=True)),
        "segmentLength": _scalar("segmentLength", segmentLength, positive=True),
        "minChunkLength": _scalar("minChunkLength", minChunkLength, nonnegative=True),
        "prominenceQuantile": _scalar("prominenceQuantile", prominenceQuantile, nonnegative=True),
        "saveSpectra": _flag("saveSpectra", saveSpectra),
        "extra_pass_db": None if extra_pass_db is None else _scalar("extra_pass_db", extra_pass_db, positive=True),
    }
    if opts["prominenceQuantile"] > 1:
        raise ValueError("prominenceQuantile must be between 0 and 1")
    srate = _scalar("srate", srate, positive=True)
    with threadpool_limits(limits=1, user_api="blas"):
        return _run(data, srate, noisefreqs, **opts)


def _scalar(
    name: str, value: Any, *, positive: bool = False, nonnegative: bool = False, integer: bool = False
) -> float:
    """Validate a numeric scalar option as MATLAB's ``validateattributes`` does in Zapline-plus."""
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a numeric scalar, not {value!r}")
    number = float(array.reshape(()))
    if not np.isfinite(number):
        raise ValueError(f"{name} must be finite, not {number}")
    if integer and number != np.floor(number):
        raise ValueError(f"{name} must be an integer, not {number}")
    if positive and number <= 0:
        raise ValueError(f"{name} must be positive, not {number}")
    if nonnegative and number < 0:
        raise ValueError(f"{name} must not be negative, not {number}")
    return number


def _flag(name: str, value: Any) -> bool:
    array = np.asarray(value)
    if array.size != 1 or array.dtype.kind not in "biuf" or float(array.reshape(())) not in (0.0, 1.0):
        raise ValueError(f"{name} must be true/false or 1/0, not {value!r}")
    return bool(array.reshape(()))


def _bounds(name: str, value: Any) -> tuple[float, float]:
    array = np.asarray(value, dtype=np.float64).ravel()
    if array.size != 2 or not np.isfinite(array).all():
        raise ValueError(f"{name} must be two finite frequency offsets in Hz, not {value!r}")
    return float(array[0]), float(array[1])


def apply_stage(data_tm: np.ndarray, stage: list[dict[str, Any]]) -> np.ndarray:
    """Apply one noise frequency's fitted chunk filters to time-major data (copy).

    A chunk with ``mixing`` and ``unmixing`` is applied through the two factors, as
    the fit does; a chunk with only ``projector`` through the full matrix.
    """
    out = data_tm.copy()
    for chunk in stage:
        if chunk["n_removed"] == 0:
            continue
        start, stop = chunk["start"], chunk["stop"]
        segment = np.ascontiguousarray(data_tm[start:stop])
        if chunk.get("unmixing") is not None and chunk.get("mixing") is not None:
            out[start:stop] = apply_chunk_factors(
                segment, chunk["smoothing_period"], chunk["unmixing"].T, chunk["mixing"].T
            )
        else:
            out[start:stop] = apply_chunk(segment, chunk["smoothing_period"], chunk["projector"].T)
    return out


def _bandpass(data_tm: np.ndarray, low: float, high: float, srate: float) -> np.ndarray:
    """Linear-phase FIR band-pass with delay compensation.

    Stands in for MATLAB ``bandpass`` (steepness 0.85, 60 dB stop band), which is
    used only to segment the recording into chunks; the transition widths follow
    MATLAB's steepness rule and a Kaiser window sets the order.
    """
    nyquist = srate / 2
    high = min(high, nyquist * 0.999)
    low = max(low, 1e-3)
    width = min((1 - BANDPASS_STEEPNESS) * low, (1 - BANDPASS_STEEPNESS) * (nyquist - high))
    numtaps, beta = kaiserord(BANDPASS_ATTENUATION_DB, width / nyquist)
    numtaps += 1 - numtaps % 2  # odd length, integer delay
    edges = [max(low - width / 2, 1e-3), min(high + width / 2, nyquist * 0.9999)]
    taps = firwin(numtaps, edges, window=("kaiser", beta), pass_zero=False, fs=srate)
    delay = (numtaps - 1) // 2
    full = fftconvolve(data_tm, taps[:, None], mode="full", axes=0)
    return full[delay : delay + data_tm.shape[0]]


def _matlab_findpeaks(x: np.ndarray, min_prominence: float, min_distance: float) -> np.ndarray:
    """MATLAB ``findpeaks`` locations (0-based) with MinPeakProminence then MinPeakDistance."""
    peaks, props = find_peaks(x, prominence=(None, None))
    peaks = peaks[props["prominences"] >= min_prominence]
    if peaks.size == 0:
        return peaks
    order = np.argsort(-x[peaks], kind="stable")
    by_height = peaks[order]
    deleted = np.zeros(by_height.size, dtype=bool)
    for i, loc in enumerate(by_height):
        if deleted[i]:
            continue
        deleted |= (by_height >= loc - min_distance) & (by_height <= loc + min_distance)
        deleted[i] = False
    return np.sort(by_height[~deleted])


def _chunk_starts_adaptive(
    data_tm: np.ndarray,
    srate: float,
    noisefreq: float,
    detection_winsize: float,
    segment_length: float,
    min_chunk_length: float,
    prominence_quantile: float,
) -> list[int]:
    """Chunk boundaries where the noise band's channel covariance changes most."""
    n_samples = data_tm.shape[0]
    narrow = _bandpass(data_tm, noisefreq - detection_winsize / 2, noisefreq + detection_winsize / 2, srate)
    segment_samples = matlab_round(segment_length * srate)
    n_segments = max(int(np.floor(n_samples / srate / segment_length)), 1)
    covariances = []
    for k in range(n_segments):
        stop = (k + 1) * segment_samples if k != n_segments - 1 else n_samples
        covariances.append(np.cov(narrow[k * segment_samples : stop], rowvar=False))
    distances = np.array(
        [np.sum(pdist(covariances[k] - covariances[k - 1])) / 2 for k in range(1, n_segments)], dtype=np.float64
    )
    locs = np.array([], dtype=int)
    if distances.size >= 3:
        _, props = find_peaks(distances, prominence=(None, None))
        if props["prominences"].size:
            threshold = matlab_quantile(props["prominences"], prominence_quantile)
            locs = _matlab_findpeaks(distances, threshold, min_chunk_length)
    return _chunk_bounds_from_peaks(locs, segment_samples, n_samples, min_chunk_length * srate)


def _chunk_bounds_from_peaks(locs: np.ndarray, segment_samples: int, n_samples: int, min_samples: float) -> list[int]:
    """0-based chunk boundaries from 0-based peak positions in the segment-distance series.

    MATLAB: ``chunkIndices = [1; locs*segmentLength*srate; length(data)+1]`` with
    1-based ``locs``, then the first and the last chunk are merged into their
    neighbor when shorter than ``minChunkLength``.
    """
    bounds = [0] + [int((loc + 1) * segment_samples) - 1 for loc in locs] + [n_samples]
    # MATLAB drops these unconditionally and fails when one chunk is left; keep one chunk.
    if len(bounds) > 2 and bounds[1] - bounds[0] < min_samples:
        del bounds[1]
    if len(bounds) > 2 and bounds[-1] - bounds[-2] < min_samples:
        del bounds[-2]
    return bounds


def _chunk_starts_fixed(n_samples: int, srate: float, chunk_length: float) -> list[int]:
    bounds = [0]
    # MATLAB: while chunkIndices(end) < length(data) - chunkLength*2*srate (1-based).
    while bounds[-1] + 1 < n_samples - chunk_length * 2 * srate:
        bounds.append(bounds[-1] + matlab_round(chunk_length * srate))
    bounds.append(n_samples)
    return bounds


def _center_and_lower(fine: np.ndarray) -> tuple[float, float]:
    """Mean of the outer thirds and the mean of their 5% quantiles (MATLAB indexing)."""
    third = matlab_round(len(fine) / 3)
    left, right = fine[:third], fine[2 * third - 1 :]
    center = float(np.mean(np.r_[left, right]))
    lower = float(np.mean([matlab_quantile(left, 0.05), matlab_quantile(right, 0.05)]))
    return center, lower


def _chunk_noise_peak(
    chunk: np.ndarray,
    srate: float,
    noisefreq: float,
    detection_winsize: float,
    bounds_upper: tuple[float, float],
    mult_fine: float,
) -> tuple[float, bool]:
    """Individual noise peak of a chunk and whether it clears the fine threshold."""
    pxx, f = pwelch(chunk, chunk.shape[0], srate)
    pxx = 10 * np.log10(pxx)
    window = (f > noisefreq - detection_winsize / 2) & (f < noisefreq + detection_winsize / 2)
    detailed = (f > noisefreq + bounds_upper[0]) & (f < noisefreq + bounds_upper[1])
    if not detailed.any():
        # MATLAB fails here (frequency resolution too coarse); treat as no clear peak.
        return noisefreq, False
    center, lower = _center_and_lower(pxx[window].mean(axis=1))
    threshold = center + mult_fine * (center - lower)
    detailed_power = pxx[detailed].mean(axis=1)
    peak_power = detailed_power.max()
    peak = float(f[detailed][np.flatnonzero(detailed_power == peak_power)[0]])
    if peak_power > threshold:
        return peak, True
    return noisefreq, False


def _next_sigma(
    too_strong: bool,
    too_weak: bool,
    sigma: float,
    fixed_nremove: int,
    too_strong_once: bool,
    opts: dict[str, Any],
) -> tuple[bool, float, int, bool]:
    """One step of the adaptive loop: ``(done, sigma, fixed_nremove, too_strong_once)``.

    Too strong raises sigma by 0.25 (up to ``maxsigma``) and lowers the minimum
    component count by one (not below ``fixedNremove``). Too weak, if cleaning
    was never too strong, lowers sigma (down to ``minsigma``) and raises the
    minimum count by one. Otherwise the loop ends.
    """
    if too_strong and sigma < opts["maxsigma"]:
        sigma = min(sigma + SIGMA_STEP, opts["maxsigma"])
        fixed_nremove = max(fixed_nremove - 1, opts["fixedNremove"])
        logger.info("Cleaning too strong! Sigma %g, minimum removed components %d.", sigma, fixed_nremove)
        return False, sigma, fixed_nremove, True
    if too_weak and not too_strong_once and sigma > opts["minsigma"]:
        sigma = max(sigma - SIGMA_STEP, opts["minsigma"])
        fixed_nremove += 1
        logger.info("Cleaning too weak! Sigma %g, minimum removed components %d.", sigma, fixed_nremove)
        return False, sigma, fixed_nremove, too_strong_once
    return True, sigma, fixed_nremove, too_strong_once


def _run(data: np.ndarray, srate: float, noisefreqs: Any, **opts: Any) -> ZaplineResult:
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("Zapline-plus needs continuous data shaped (channels, samples)")
    if not np.isfinite(data).all():
        raise ValueError("Zapline-plus needs finite data; the data contain NaN or Inf")
    if isinstance(noisefreqs, str) and noisefreqs == "":
        noisefreqs = None
    if noisefreqs is not None and not isinstance(noisefreqs, str) and np.asarray(noisefreqs).size == 0:
        noisefreqs = None  # MATLAB: isempty(noisefreqs) means automatic detection
    if srate > RECOMMENDED_MAX_SRATE:
        logger.warning(
            "It is recommended to downsample the data to around 250Hz to 500Hz before applying Zapline-plus! "
            "Current srate is %g. Results may be suboptimal!",
            srate,
        )
    n_channels, n_samples = data.shape
    data_tm = np.ascontiguousarray(data.T)

    win_size = opts["winSizeCompleteSpectrum"]
    if win_size * srate > n_samples / 8:
        win_size = float(np.floor(n_samples / srate / 8))
        logger.warning("Data set is short. Adjusted window size for whole data set spectrum to 1/8 of the length!")
    win_samples = matlab_round(win_size * srate)
    if win_samples < 1 or win_size < 1:
        raise ValueError("Zapline-plus needs at least 8 s of data")
    nkeep = opts["nkeep"] if opts["nkeep"] != 0 else n_channels

    config: dict[str, Any] = {"noisefreqs": noisefreqs, **opts}
    config["winSizeCompleteSpectrum"] = win_size
    config["nkeep"] = nkeep

    flat = np.flatnonzero(np.all(np.diff(data_tm, axis=0) == 0, axis=0))
    if flat.size:
        logger.warning("Flat channels detected (will be ignored and added back in): %s", (flat + 1).tolist())
    active = np.setdiff1d(np.arange(n_channels), flat)

    pxx_raw, f = pwelch(data_tm[:, active], win_samples, srate)
    pxx_raw_log = 10 * np.log10(pxx_raw)
    analytics: dict[str, Any] = {
        name: []
        for name in (
            "sigmaFinal",
            "proportionRemoved",
            "proportionRemovedNoise",
            "proportionRemovedBelowNoise",
            "proportionBelowLower",
            "proportionAboveUpper",
            "ratioNoiseRaw",
            "ratioNoiseClean",
            "noisePowerRawDb",
            "noisePowerCleanDb",
            "NremoveFinal",
            "scores",
            "noisePeaks",
            "foundNoise",
            "chunkIndices",
        )
    }
    if opts["saveSpectra"]:
        analytics["rawSpectrumLog"] = pxx_raw_log
        analytics["frequencies"] = f

    detect_win = opts["detectionWinsize"]
    minfreq, maxfreq = opts["minfreq"], opts["maxfreq"]
    if isinstance(noisefreqs, str):
        if noisefreqs != "line":
            raise ValueError(f"noisefreqs must be 'line', a frequency list or None, not {noisefreqs!r}")
        in_range = np.zeros(f.shape, dtype=bool)
        for low, high in LINE_SEARCH_RANGES:
            in_range |= (f > low) & (f < high)
        if not in_range.any():
            raise ValueError("'line' needs a sampling rate above 120 Hz")
        block = pxx_raw_log[in_range]
        row, _ = np.unravel_index(int(np.argmax(block.ravel(order="F"))), block.shape, order="F")
        candidate = float(f[in_range][row])
        logger.info("'noisefreqs' was set to 'line', found line noise candidate at %g Hz!", candidate)
        noisefreqs = None
        minfreq, maxfreq = candidate - detect_win / 2, candidate + detect_win / 2

    automatic = noisefreqs is None
    if automatic:
        first, _ = find_next_noisefreq(
            pxx_raw_log,
            f,
            minfreq,
            opts["coarseFreqDetectPowerDiff"],
            detect_win,
            maxfreq,
            opts["coarseFreqDetectLowerPowerDiff"],
        )
        freq_list = [] if first is None else [first]
    else:
        freq_list = [float(v) for v in np.atleast_1d(np.asarray(noisefreqs, dtype=np.float64))]
        if any(not 0 < freq < srate / 2 for freq in freq_list):
            raise ValueError(f"noisefreqs must lie between 0 Hz and Nyquist ({srate / 2:g} Hz), not {freq_list}")

    filters: list[list[dict[str, Any]]] = []
    bounds_upper = opts["detailedFreqBoundsUpper"]
    mult_fine = opts["freqDetectMultFine"]
    analytics["stageFrequencies"] = []
    analytics["stagePasses"] = []

    def clean_frequency(noisefreq: float, pass_number: int) -> tuple[np.ndarray, np.ndarray]:
        """Fit and apply one stage at ``noisefreq`` on the current data; return the clean spectrum."""
        nonlocal data_tm
        logger.info("Removing noise at %gHz...", noisefreq)
        if opts["chunkLength"] != 0:
            bounds = _chunk_starts_fixed(n_samples, srate, opts["chunkLength"])
        else:
            bounds = _chunk_starts_adaptive(
                data_tm[:, active],
                srate,
                noisefreq,
                detect_win,
                opts["segmentLength"],
                opts["minChunkLength"],
                opts["prominenceQuantile"],
            )
        n_chunks = len(bounds) - 1
        logger.info("%d chunks will be created.", n_chunks)

        sigma = opts["noiseCompDetectSigma"]
        fixed_nremove = opts["fixedNremove"]
        too_strong_once = False
        while True:
            stage, scores, nremove_final, noise_peaks, found_noise = [], [], [], [], []
            for k in range(n_chunks):
                start, stop = bounds[k], bounds[k + 1]
                chunk = data_tm[start:stop]
                chunk_flat = np.all(np.diff(chunk, axis=0) == 0, axis=0)
                chunk_flat[flat] = True
                keep = np.flatnonzero(~chunk_flat)
                adaptive = opts["adaptiveNremove"]
                if opts["searchIndividualNoise"]:
                    peak, found = _chunk_noise_peak(
                        chunk[:, keep], srate, noisefreq, detect_win, bounds_upper, mult_fine
                    )
                    if not found:
                        adaptive = False
                else:
                    peak, found = noisefreq, False
                fline = peak / srate
                fit = fit_chunk(np.ascontiguousarray(chunk[:, keep]), fline, fixed_nremove, nkeep, adaptive, sigma)
                # Channel-major factors: removed = mixing @ (unmixing @ residual).
                unmixing = np.zeros((fit.to_reference.shape[1], n_channels))
                unmixing[:, keep] = fit.to_reference.T
                mixing = np.zeros((n_channels, fit.weights.shape[0]))
                mixing[keep, :] = fit.weights.T
                stage.append(
                    {
                        "start": int(start),
                        "stop": int(stop),
                        "noise_peak": peak,
                        "smoothing_period": smoothing_period(fline),
                        "n_removed": fit.n_removed,
                        "unmixing": unmixing,
                        "mixing": mixing,
                        "projector": mixing @ unmixing if fit.n_removed else np.zeros((0, 0)),
                    }
                )
                row = np.full(nkeep, np.nan)
                row[: min(nkeep, fit.scores.size)] = fit.scores[:nkeep]
                scores.append(row)
                nremove_final.append(fit.n_removed)
                noise_peaks.append(peak)
                found_noise.append(found)
            clean_tm = apply_stage(data_tm, stage)

            metrics = _evaluate(
                data_tm[:, active], clean_tm[:, active], srate, win_samples, noisefreq, detect_win, opts
            )
            pxx_clean_log = metrics.pop("pxx_clean_log")
            f = metrics.pop("f")
            if not (opts["adaptiveNremove"] and opts["adaptiveSigma"]):
                break
            done, sigma, fixed_nremove, too_strong_once = _next_sigma(
                metrics["too_strong"], metrics["too_weak"], sigma, fixed_nremove, too_strong_once, opts
            )
            if done:
                break

        data_tm = clean_tm
        filters.append(stage)
        analytics["sigmaFinal"].append(sigma)
        for key in (
            "proportionRemoved",
            "proportionRemovedNoise",
            "proportionRemovedBelowNoise",
            "proportionBelowLower",
            "proportionAboveUpper",
            "ratioNoiseRaw",
            "ratioNoiseClean",
            "noisePowerRawDb",
            "noisePowerCleanDb",
        ):
            analytics[key].append(metrics[key])
        analytics["NremoveFinal"].append(np.asarray(nremove_final, dtype=int))
        analytics["scores"].append(np.vstack(scores))
        analytics["noisePeaks"].append(np.asarray(noise_peaks))
        analytics["foundNoise"].append(np.asarray(found_noise, dtype=bool))
        analytics["chunkIndices"].append(np.asarray(bounds, dtype=int))

        analytics["stageFrequencies"].append(noisefreq)
        analytics["stagePasses"].append(pass_number)
        return pxx_clean_log, f

    pxx_clean_log = pxx_raw_log
    i_freq = 0
    while i_freq < len(freq_list):
        noisefreq = freq_list[i_freq]
        pxx_clean_log, f = clean_frequency(noisefreq, 1)
        if automatic:
            nextfreq, _ = find_next_noisefreq(
                pxx_clean_log,
                f,
                noisefreq + bounds_upper[1],
                opts["coarseFreqDetectPowerDiff"],
                detect_win,
                maxfreq,
                opts["coarseFreqDetectLowerPowerDiff"],
            )
            if nextfreq is not None:
                freq_list.append(nextfreq)
        i_freq += 1

    if opts["extra_pass_db"] is not None:
        # EEGPrep extension, not in MATLAB Zapline-plus: a second fit-and-apply pass at each
        # frequency whose remaining excess over its surroundings still exceeds the threshold.
        analytics["excessDbBeforeExtraPass"] = []
        analytics["excessDbFinal"] = []
        for noisefreq in freq_list:
            excess = _noise_excess_db(data_tm[:, active], srate, win_samples, noisefreq, detect_win, bounds_upper)
            analytics["excessDbBeforeExtraPass"].append(excess)
            if excess > opts["extra_pass_db"]:
                logger.info("%.1f dB remain at %gHz; running an extra pass.", excess, noisefreq)
                pxx_clean_log, f = clean_frequency(noisefreq, 2)
        for noisefreq in freq_list:
            analytics["excessDbFinal"].append(
                _noise_excess_db(data_tm[:, active], srate, win_samples, noisefreq, detect_win, bounds_upper)
            )

    if opts["saveSpectra"]:
        analytics["cleanSpectrumLog"] = pxx_clean_log
    config["noisefreqs"] = freq_list
    return ZaplineResult(
        data=np.ascontiguousarray(data_tm.T),
        config=config,
        analytics=analytics,
        filters=filters,
        flat_channels=flat.tolist(),
    )


def _noise_excess_db(
    data_tm: np.ndarray,
    srate: float,
    win_samples: int,
    noisefreq: float,
    detect_win: float,
    bounds_upper: tuple[float, float],
) -> float:
    """Power at ``noisefreq`` over its surroundings, in dB, as ``ratioNoiseClean`` measures it."""
    pxx, f = pwelch(data_tm, win_samples, srate)
    log_power = 10 * np.log10(pxx)
    noise = (f > noisefreq + bounds_upper[0]) & (f < noisefreq + bounds_upper[1])
    surround = ((f > noisefreq - detect_win / 2) & (f < noisefreq - detect_win / 6)) | (
        (f > noisefreq + detect_win / 6) & (f < noisefreq + detect_win / 2)
    )
    if not noise.any() or not surround.any():
        return float("nan")
    return float(log_power[noise].mean(axis=1).mean() - log_power[surround].mean())


def _evaluate(
    raw_tm: np.ndarray,
    clean_tm: np.ndarray,
    srate: float,
    win_samples: int,
    noisefreq: float,
    detect_win: float,
    opts: dict[str, Any],
) -> dict[str, Any]:
    """Spectral metrics of one cleaning pass and the too-weak / too-strong verdict."""
    pxx_raw, f = pwelch(raw_tm, win_samples, srate)
    pxx_clean, _ = pwelch(clean_tm, win_samples, srate)
    raw_log, clean_log = 10 * np.log10(pxx_raw), 10 * np.log10(pxx_clean)
    bounds_upper = opts["detailedFreqBoundsUpper"]
    bounds_lower = opts["detailedFreqBoundsLower"]

    def mean(values: np.ndarray) -> float:
        # MATLAB's mean of an empty selection is NaN; a short recording's coarse spectrum can leave one empty.
        return float(values.mean()) if values.size else np.nan

    def fraction(flags: np.ndarray) -> float:
        return float(flags.sum() / flags.size) if flags.size else np.nan

    def removed(mask: Any) -> float:
        return float(1 - 10 ** ((mean(clean_log[mask]) - mean(raw_log[mask])) / 10))

    below = (f >= max(noisefreq - 11, 0)) & (f <= noisefreq - 1)
    noise = (f > noisefreq + bounds_upper[0]) & (f < noisefreq + bounds_upper[1])
    surround = ((f > noisefreq - detect_win / 2) & (f < noisefreq - detect_win / 6)) | (
        (f > noisefreq + detect_win / 6) & (f < noisefreq + detect_win / 2)
    )
    if not noise.any():
        logger.warning(
            "The spectrum is too coarse to evaluate the cleaning at %g Hz; the adaptive loop stops.", noisefreq
        )
    noise_raw = mean(raw_log[noise].mean(axis=1))
    noise_clean = mean(clean_log[noise].mean(axis=1))

    window = (f > noisefreq - detect_win / 2) & (f < noisefreq + detect_win / 2)
    upper_check = noise
    lower_check = (f > noisefreq + bounds_lower[0]) & (f < noisefreq + bounds_lower[1])
    center, lower = _center_and_lower(clean_log[window].mean(axis=1))
    spread = opts["freqDetectMultFine"] * (center - lower)
    above = fraction(clean_log[upper_check].mean(axis=1) > center + spread)
    below_lower = fraction(clean_log[lower_check].mean(axis=1) < center - spread)
    logger.info(
        "%.2f%% of frequency samples above and %.2f%% below the thresholds around the noise frequency.",
        above * 100,
        below_lower * 100,
    )
    return {
        "pxx_clean_log": clean_log,
        "f": f,
        "proportionRemoved": float(1 - 10 ** ((clean_log.mean() - raw_log.mean()) / 10)),
        "proportionRemovedBelowNoise": removed(below),
        "proportionRemovedNoise": removed(noise),
        "ratioNoiseRaw": float(10 ** ((noise_raw - mean(raw_log[surround])) / 10)),
        "ratioNoiseClean": float(10 ** ((noise_clean - mean(clean_log[surround])) / 10)),
        "noisePowerRawDb": noise_raw,
        "noisePowerCleanDb": noise_clean,
        "proportionAboveUpper": above,
        "proportionBelowLower": below_lower,
        "too_weak": above > opts["maxProportionAboveUpper"],
        "too_strong": below_lower > opts["maxProportionBelowLower"],
    }
