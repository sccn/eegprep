"""Zapline-plus on EEG datasets, and re-application of a fitted report."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from threadpoolctl import threadpool_limits

from .clean_data_with_zapline_plus import apply_stage, run_zapline_plus


def zapline_plus(
    EEG: dict[str, Any],
    fline: str | float | Sequence[float] | None = None,
    **options: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Remove line noise from continuous EEG with Zapline-plus.

    Python port of the Zapline-plus EEGLAB plugin (Klug and Kloosterman 2022),
    built on ZapLine (de Cheveigne 2020). For each noise frequency, the
    recording is cut into chunks; in each chunk, denoising source separation
    finds the spatial components dominated by the noise frequency and its
    harmonics, and the outliers among their scores are projected out of the
    residual that a one-period boxcar leaves at that frequency. The number of
    removed components adapts until the spectrum around the noise frequency is
    neither under- nor over-cleaned.

    Args:
        EEG: Continuous EEG dataset; ``data`` is ``(nbchan, pnts)``.
        fline: Noise frequencies (MATLAB ``noisefreqs``): ``None`` detects them
            between ``minfreq`` and ``maxfreq``; ``'line'`` finds the stronger
            of 50 or 60 Hz; a number or list cleans those frequencies.
        **options: Zapline-plus options, with MATLAB names and defaults:
            ``fixedNremove`` (1), ``minfreq`` (17), ``maxfreq`` (99),
            ``detectionWinsize`` (6 Hz), ``coarseFreqDetectPowerDiff`` (4 dB),
            ``coarseFreqDetectLowerPowerDiff`` (1.76 dB),
            ``searchIndividualNoise`` (True), ``freqDetectMultFine`` (2),
            ``maxProportionAboveUpper`` (0.005), ``maxProportionBelowLower``
            (0.005), ``adaptiveNremove`` (True), ``noiseCompDetectSigma`` (3),
            ``adaptiveSigma`` (True), ``minsigma`` (2.5), ``maxsigma`` (5),
            ``chunkLength`` (0 s: adaptive chunks), ``winSizeCompleteSpectrum``
            (300 s), ``detailedFreqBoundsUpper`` ((-0.05, 0.05) Hz),
            ``detailedFreqBoundsLower`` ((-0.4, 0.1) Hz), ``nkeep`` (0: all
            channels), ``segmentLength`` (1 s), ``minChunkLength`` (30 s),
            ``prominenceQuantile`` (0.95), ``saveSpectra`` (False).

    Returns:
        ``(EEG, report)``. ``EEG['data']`` holds the cleaned float64 data and
        ``EEG['etc']['zapline']`` the report. The report has ``config`` (the
        options used and the frequencies found), ``analyticsResults`` (one entry
        per frequency: chunk boundaries, removed components, DSS scores,
        individual noise peaks, and power at the noise frequency before and
        after, in dB), ``flat_channels`` (0-based, left untouched), and
        ``filters``, which :func:`zapline_plus_apply` re-applies without
        re-fitting.

    The run is deterministic: no random numbers are drawn, all arithmetic is
    float64, and BLAS is limited to one thread during the run.
    """
    data = np.asarray(EEG["data"])
    if data.ndim != 2 or int(EEG.get("trials", 1) or 1) > 1:
        raise ValueError("Zapline-plus works on continuous data only")
    result = run_zapline_plus(data, float(EEG["srate"]), fline, **options)
    report = {
        "srate": float(EEG["srate"]),
        "config": result.config,
        "analyticsResults": result.analytics,
        "flat_channels": result.flat_channels,
        "filters": result.filters,
    }
    EEG["data"] = result.data
    if not isinstance(EEG.get("etc"), dict):
        EEG["etc"] = {}
    EEG["etc"]["zapline"] = report
    return EEG, report


def zapline_plus_apply(data: np.ndarray, report: dict[str, Any]) -> np.ndarray:
    """Re-apply the filters of a Zapline-plus report to ``(channels, samples)`` data.

    ``report['filters']`` has one list per noise frequency, in the order they
    were cleaned, and each list holds one entry per chunk with ``start`` and
    ``stop`` (0-based samples, stop exclusive), ``smoothing_period`` (samples,
    ``srate / noise_peak``), ``n_removed`` and ``projector`` (``nbchan`` by
    ``nbchan``). Each frequency is applied to the output of the previous one.
    For a chunk ``x`` with ``n_removed > 0``::

        s = smooth(x, T)      # causal boxcar: taps [1, ..., 1, T - floor(T)] / T,
                              # applied to x minus the mean of its first
                              # floor(T) + 1 samples, which is then added back
        r = x - s
        r = r - mean(r, over time)
        y = s + r - projector @ r

    A chunk with ``n_removed == 0`` is left unchanged. Flat channels have zero
    rows and columns in ``projector`` and come out unchanged.

    Applied to the data that produced the report, this returns the cleaned data
    exactly.
    """
    data_tm = np.ascontiguousarray(np.asarray(data, dtype=np.float64).T)
    with threadpool_limits(limits=1, user_api="blas"):
        for stage in report["filters"]:
            data_tm = apply_stage(data_tm, stage)
    return np.ascontiguousarray(data_tm.T)
