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
            ``prominenceQuantile`` (0.95), ``saveSpectra`` (False). Options are checked as MATLAB's ``inputParser`` checks them, and some
            degenerate inputs MATLAB accepts are refused: a negative
            ``fixedNremove``, ``minChunkLength`` or ``segmentLength``,
            ``detailedFreqBounds*`` vectors longer than two, and a noise
            frequency at or above Nyquist.

            ``extra_pass_db`` (None) is an EEGPrep extension, not a MATLAB
            Zapline-plus option. When set, after the normal cleaning the
            remaining power at each noise frequency over its surroundings is
            measured as ``ratioNoiseClean`` measures it, in dB; where it
            exceeds ``extra_pass_db``, one more full fit-and-apply stage runs
            at that frequency on the cleaned data (at most one per frequency).
            This removes the line that a fractional line period (for example,
            60 Hz at 200 Hz) leaves behind. The default ``None`` runs the
            MATLAB algorithm unchanged.

    Returns:
        ``(EEG, report)``. ``EEG['data']`` holds the cleaned float64 data and
        ``EEG['etc']['zapline']`` the report. The report has ``config`` (the
        options used and the frequencies found), ``analyticsResults`` (one entry
        per stage: chunk boundaries, removed components, DSS scores, individual
        noise peaks, and power at the noise frequency before and after, in dB;
        ``stageFrequencies`` and ``stagePasses`` give each stage's frequency
        and pass, 1 or 2, and with ``extra_pass_db`` set,
        ``excessDbBeforeExtraPass`` and ``excessDbFinal`` give the excess per
        frequency), ``flat_channels`` (0-based, left untouched), and
        ``filters``, one list of chunk filters per stage in the order applied,
        which :func:`zapline_plus_apply` re-applies without re-fitting.

    The run is deterministic for fixed inputs: no random numbers are drawn,
    all arithmetic is float64, and BLAS is limited to one thread where
    ``threadpoolctl`` controls it (OpenBLAS, MKL, BLIS), so results do not
    depend on the thread count there. Apple Accelerate is not controlled by
    ``threadpoolctl``; to pin it, set ``VECLIB_MAXIMUM_THREADS=1`` in the
    environment before NumPy is first imported (setting it later has no effect).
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

    ``report['filters']`` has one list per stage, in the order applied (one
    stage per noise frequency, plus any extra pass), and each list holds one entry per chunk with ``start`` and
    ``stop`` (0-based samples, stop exclusive), ``smoothing_period`` (samples,
    ``1 / (noise_peak / srate)``), ``n_removed``, and the removal as two
    factors, ``unmixing`` (``k`` by ``nbchan``) and ``mixing`` (``nbchan`` by
    ``k``), with ``k <= n_removed``, plus their product ``projector``
    (``nbchan`` by ``nbchan``; empty 0 by 0 when ``n_removed`` is 0).
    ``unmixing @ r`` is ZapLine's normalized noise reference (the DSS
    components after ``nt_tsr``'s normalization) and ``mixing`` the regression
    weights that map it back to the channels. Each stage is applied to the
    output of the previous one. For a chunk ``x`` with ``n_removed > 0``::

        s = smooth(x, T)      # causal boxcar: taps [1, ..., 1, T - floor(T)] / T,
                              # applied to x minus the mean of its first
                              # floor(T) + 1 samples, which is then added back
        r = x - s
        r = r - mean(r, over time)
        y = s + r - mixing @ (unmixing @ r)      # or: y = s + r - projector @ r

    The fit applies the factors, so re-applying them reproduces its output
    bit for bit; a chunk that has only ``projector`` (for example, a report
    stored before the factors were added, or one trimmed to save space the
    other way) is applied through the full matrix, which agrees to rounding
    error. The factors take ``2 * nbchan * k`` values instead of ``nbchan**2``.

    A chunk with ``n_removed == 0`` is left unchanged. Flat channels have zero
    rows and columns and come out unchanged.

    The report may come from ``EEG['etc']['zapline']`` after ``pop_saveset``
    and ``pop_loadset``, which squeeze and convert its nested lists. Applied to
    the data that produced the report, this returns the cleaned data exactly.

    Raises:
        ValueError: if the data's length or channel count does not match the report.
    """
    data = np.asarray(data, dtype=np.float64)
    if data.ndim != 2:
        raise ValueError("zapline_plus_apply needs continuous data shaped (channels, samples)")
    stages = normalize_filters(report["filters"])
    for number, stage in enumerate(stages, start=1):
        if stage[-1]["stop"] != data.shape[1]:
            raise ValueError(
                f"The report's chunks for stage {number} end at sample {stage[-1]['stop']}, "
                f"but the data have {data.shape[1]} samples"
            )
        for chunk in stage:
            if not chunk["n_removed"]:
                continue
            if chunk["unmixing"] is not None:
                channels = (chunk["unmixing"].shape[1], chunk["mixing"].shape[0])
            else:
                channels = chunk["projector"].shape
            if channels != (data.shape[0], data.shape[0]):
                raise ValueError(
                    f"The report's filters are for {channels[0]} channels, but the data have {data.shape[0]}"
                )
    data_tm = np.ascontiguousarray(data.T)
    with threadpool_limits(limits=1, user_api="blas"):
        for stage in stages:
            data_tm = apply_stage(data_tm, stage)
    return np.ascontiguousarray(data_tm.T)


def normalize_filters(filters: Any) -> list[list[dict[str, Any]]]:
    """Rebuild ``report['filters']`` as a list of stages of chunk dicts with typed fields.

    Saving to a ``.set`` file and loading it back squeezes single-element lists
    and turns nested lists into object arrays, so the stage structure can be
    lost. Each stage's chunks are contiguous and start at sample 0, so the chunk
    sequence is split into stages wherever a chunk starts at 0.
    """
    chunks: list[dict[str, Any]] = []

    def collect(item: Any) -> None:
        if isinstance(item, dict):
            chunks.append(item)
        elif isinstance(item, (list, tuple, np.ndarray)):
            for element in np.asarray(item, dtype=object).ravel() if isinstance(item, np.ndarray) else item:
                collect(element)
        else:
            raise ValueError(f"Unexpected entry in report['filters']: {item!r}")

    collect(filters)
    stages: list[list[dict[str, Any]]] = []
    for chunk in chunks:
        typed: dict[str, Any] = {
            "start": int(chunk["start"]),
            "stop": int(chunk["stop"]),
            "noise_peak": float(chunk["noise_peak"]),
            "smoothing_period": float(chunk["smoothing_period"]),
            "n_removed": int(chunk["n_removed"]),
        }
        typed["unmixing"] = typed["mixing"] = None
        typed["projector"] = np.zeros((0, 0))
        if typed["n_removed"]:
            if chunk.get("unmixing") is not None and chunk.get("mixing") is not None:
                unmixing = np.asarray(chunk["unmixing"], dtype=np.float64)
                mixing = np.asarray(chunk["mixing"], dtype=np.float64)
                # A saved one-component filter comes back squeezed to one dimension, and loadmat
                # returns Fortran-ordered arrays: C order keeps BLAS on the fit's code path, so
                # the replay stays bit-identical on OpenBLAS and MKL.
                typed["unmixing"] = np.ascontiguousarray(unmixing.reshape(1, -1) if unmixing.ndim < 2 else unmixing)
                typed["mixing"] = np.ascontiguousarray(mixing.reshape(-1, 1) if mixing.ndim < 2 else mixing)
                if typed["unmixing"].shape[0] != typed["mixing"].shape[1]:
                    raise ValueError("A chunk's unmixing and mixing factors have different numbers of components")
            elif chunk.get("projector") is not None:
                typed["projector"] = np.ascontiguousarray(
                    np.atleast_2d(np.asarray(chunk["projector"], dtype=np.float64))
                )
            else:
                raise ValueError("A chunk that removes components needs unmixing and mixing, or projector")
        if typed["start"] == 0 or not stages:
            stages.append([])
        stages[-1].append(typed)
    for number, stage in enumerate(stages, start=1):
        if stage[0]["start"] != 0:
            raise ValueError(f"The report's chunks for stage {number} do not start at sample 0")
        for previous, chunk in zip(stage, stage[1:]):
            if chunk["start"] != previous["stop"]:
                raise ValueError(
                    f"The report's chunks for stage {number} are not contiguous: "
                    f"one ends at sample {previous['stop']} and the next starts at {chunk['start']}"
                )
    return stages
