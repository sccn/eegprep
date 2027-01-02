"""EEGLAB-style ``newtimef`` numerical core."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from eegprep.functions.miscfunc.matlab_colon import matlab_colon
from eegprep.functions.miscfunc.misc import round_mat
from eegprep.functions.miscfunc.value_parsing import is_empty_value as _is_empty_value
from eegprep.functions.miscfunc.value_parsing import is_on as _is_on
from eegprep.functions.miscfunc.value_parsing import parse_key_value_args
from eegprep.functions.miscfunc.value_parsing import parse_numeric_sequence
from eegprep.functions.sigprocfunc.topoplot import topoplot
from eegprep.functions.statistics.fdr import fdr
from eegprep.functions.timefreqfunc._bootstrap import (
    bootstrap_indices as shared_bootstrap_indices,
    threshold_vector as _threshold_vector,
    thresholds_by_frequency,
)
from eegprep.functions.timefreqfunc.newtimefbaseln import newtimefbaseln
from eegprep.functions.timefreqfunc.newtimefitc import newtimefitc
from eegprep.functions.timefreqfunc.newtimefpowerunit import newtimefpowerunit
from eegprep.functions.timefreqfunc.newtimeftrialbaseln import newtimeftrialbaseln
from eegprep.functions.timefreqfunc.timefreq import as_channel_epoch_data, timefreq


class TimeFrequencyResult(NamedTuple):
    """Computed event-related spectral perturbation and ITC arrays.

    The first five fields are MATLAB ``[P, R, mbase, timesout, freqs]``.
    ``powbase`` is EEGLAB ``mbase``: dB only with log scale, a baseline, and
    ``trialbase`` off; otherwise absolute power.
    """

    ersp: np.ndarray
    itc: np.ndarray
    powbase: np.ndarray
    times: np.ndarray
    freqs: np.ndarray
    tfdata: np.ndarray
    figure: Any | None = None
    erspboot: np.ndarray | None = None
    itcboot: np.ndarray | None = None
    ersp_pvalues: np.ndarray | None = None
    itc_pvalues: np.ndarray | None = None
    ersp_significant: np.ndarray | None = None
    itc_significant: np.ndarray | None = None
    timewarp_markers: np.ndarray | None = None


# finputcheck defaults in newtimef.m:513-587. None stands in for MATLAB NaN or [].
_DEFAULT_MAXFREQ = 50.0
_NEWTIMEF_DEFAULTS = {
    "winsize": None,
    "pad": None,
    "freqs": None,
    "nfreqs": None,
    "freqscale": "linear",
    "timesout": None,
    "ntimesout": None,
    "padratio": None,
    "maxfreq": _DEFAULT_MAXFREQ,
    "baseline": 0,
    "scale": "log",
    "basenorm": "off",
    "trialbase": "off",
    "powbase": None,
    "alpha": None,
    "marktimes": None,
    "pboot": None,
    "rboot": None,
    "naccu": 200,
    "boottype": "shuffle",
    "condboot": "abs",
    "baseboot": 1,
    "mcorrect": "none",
    "itctype": "phasecoher",
    "type": "phasecoher",
    "plottype": "image",
    "plotersp": "on",
    "plotamp": "on",
    "plotitc": "on",
    "plotphase": "on",
    "plotphasesign": "on",
    "plotphaseonly": "off",
    "pcontour": "off",
    "erspmax": None,
    "itcmax": None,
    "topovec": None,
    "elocs": None,
    "caption": "",
    "title": "",
    "title2": "",
    "detrend": "off",
    "rmerp": "off",
    "timewarp": None,
    "timewarpms": None,
    "timewarpfr": None,
    "timewarpidx": None,
    "timestretchmarks": None,
    "timestretchrefs": None,
    "timestretchplot": None,
    "vert": None,
    "verbose": "on",
    "outputformat": "plot",
    "newfig": "on",
    "commonbase": "on",
    "linewidth": 2,
    "mtaper": None,
    "phsamp": "off",
    "precomputed": None,
    "lowmem": "off",
    "plotmean": "on",
    "plotmode": "",
    "highlightmode": "background",
    "chaninfo": None,
    "erspmarglim": None,
    "itcavglim": None,
    "erplim": None,
    "speclim": None,
    "hzdir": "up",
    "ydir": "up",
    "cycleinc": "linear",
    "colormap": "jet(256)",
}
_PYTHON_NEWTIMEF_OPTIONS = {
    "rng": None,
    "causal": "off",
    "subitc": "off",
    "wletmethod": "dftfilt3",
}
# Residual names finputcheck mode ignore forwards to timefreq (newtimef.m:513, 1188).
_TIMEFREQ_FORWARDED = frozenset({"ffttaper", "wavelet", "timestretch"})


def _newtimef_options(parsed: dict[str, Any]) -> SimpleNamespace:
    selected = {name: parsed.get(name, default) for name, default in _NEWTIMEF_DEFAULTS.items()}
    selected.update({name: parsed.get(name, default) for name, default in _PYTHON_NEWTIMEF_OPTIONS.items()})
    return SimpleNamespace(**selected)


def _timefreq_forwarded(parsed: dict[str, Any], spellings: dict[str, str]) -> dict[str, Any]:
    """Return names newtimef.m leaves in timefreqopts for timefreq.m:171-189."""
    known = set(_NEWTIMEF_DEFAULTS) | set(_PYTHON_NEWTIMEF_OPTIONS)
    forwarded: dict[str, Any] = {}
    for name, value in parsed.items():
        if name in known:
            continue
        if name not in _TIMEFREQ_FORWARDED:
            raise ValueError(f"error: undefined argument '{spellings.get(name, name)}'")
        forwarded[name] = value
    return forwarded


def _lowercase_options(args: tuple[Any, ...], kwargs: dict[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    raw = parse_key_value_args(args, kwargs, lowercase_keys=False, lowercase_kwargs=False)
    options: dict[str, Any] = {}
    spellings: dict[str, str] = {}
    for key, value in raw.items():
        canonical = str(key).lower()
        options[canonical] = value
        spellings[canonical] = str(key)
    return options, spellings


def _effective_timesout(timesout: Any, ntimesout: Any) -> Any:
    """Return the time grid newtimef.m lines 1176-1182 pass to timefreq.

    A ``timesout`` vector wins. Otherwise a non-empty ``ntimesout`` is the
    output count, and a scalar ``timesout`` is that count.
    """
    times_values = _numeric_vector(timesout)
    if times_values.size > 1:
        return timesout
    count = _numeric_vector(ntimesout)
    if count.size:
        return count.reshape(-1)[0]
    return timesout


def _resolve_freqs(freqs: Any, maxfreq: Any, srate: float) -> Any:
    """Apply newtimef.m lines 704-709 to the frequency range.

    The default assignment at line 542 is ``[0, 50]``. ``maxfreq`` above the
    Nyquist rate is reduced to that rate, and any ``maxfreq`` other than 50
    then replaces ``freqs(2)``. The Nyquist cap is not part of the default.
    """
    if freqs is None:
        freqs = [0.0, _DEFAULT_MAXFREQ]
    limit = float(maxfreq)
    nyquist = float(srate) / 2.0
    if limit > nyquist:
        limit = nyquist
    if limit == _DEFAULT_MAXFREQ:
        return freqs
    values = np.asarray(freqs, dtype=float).reshape(-1).copy()
    if values.size == 0:
        return np.array([0.0, limit], dtype=float)
    if values.size == 1:
        return np.array([values[0], limit], dtype=float)
    values[1] = limit
    return values


def newtimef(
    data: Any,
    frames: int,
    tlimits: Any,
    srate: float,
    cycles: Any = 0,
    *args: Any,
    **kwargs: Any,
) -> TimeFrequencyResult:
    """Compute an EEGLAB-like ERSP/ITC time-frequency decomposition.

    Positional name/value pairs and keywords use the ``finputcheck`` names in
    ``newtimef.m`` lines 513-587, including ``chaninfo``, ``ntimesout``,
    ``plotamp``, ``maxfreq``, ``cycleinc``, and ``newfig``. ``finputcheck``
    mode ``ignore`` (line 587) returns every other name as ``timefreqopts``,
    and line 1188 passes that list to ``timefreq``. Names ``timefreq`` accepts
    (``ffttaper``, ``wavelet``, ``timestretch``; ``timefreq.m`` lines 171-189)
    are forwarded. Lines 1186-1188 pass ``'wavelet', g.cycles`` before those
    leftovers, and the last value wins, so a forwarded ``wavelet`` replaces
    ``cycles`` inside ``timefreq``. EEGLAB leaves ``newtimef``'s own
    ``g.cycles`` unchanged, so the FFT scale at lines 1207-1209
    (``2/0.375/winsize`` when ``g.cycles(1)==0``, squared for power; the
    default ``winsize`` is line 453) follows the original ``cycles`` rather
    than the decomposition that ran. A ``wavelet`` of 0 therefore runs an
    unscaled FFT, and ``cycles`` 0 with a wavelet applies that FFT scale to
    the wavelet. EEGPrep scales the decomposition that ran. Any other name,
    including ``overlap``, is an undefined ``timefreq`` argument, reported
    with the caller's spelling.
    ``rng`` is an EEGPrep-only name that seeds the bootstrap.
    Defaults follow that list: ``baseline`` 0, ``scale`` ``"log"``,
    ``basenorm`` and ``trialbase`` ``"off"``, ``naccu`` 200, ``boottype``
    ``"shuffle"``, ``timesout`` 200, ``padratio`` 2, ``verbose`` ``"on"``,
    and an empty ``title``. ``freqs`` defaults to ``[0, 50]`` (line 542).
    ``maxfreq`` above the Nyquist rate is then reduced to that rate, and any
    ``maxfreq`` other than 50 replaces ``freqs(2)`` (lines 704-709). A scalar
    ``freqs`` keeps its first value. A sampling rate below 100 Hz yields
    ``[0, Nyquist]``. That cap is not
    part of the default assignment. ``ntimesout`` is the output time count
    when ``timesout`` is not a vector (lines 1176-1182). ``itctype`` replaces
    ``type`` unless ``itctype`` is ``phasecoher`` (line 591); the
    decomposition uses that ``type``. ``alpha``, ``powbase``, ``pboot``, and
    ``rboot`` default to empty, the Python stand-in for the NaN defaults at
    lines 438, 526, 527, and 528. ``elocs`` stays unset instead of the
    ``chan.locs`` path at line 437. An omitted ``cycles`` pair keeps the
    fifth argument (``DEFAULT_VARWIN`` 0 at line 428). ``plotamp`` ``off``
    forces ``plotersp`` off (line 589). A figure is drawn when ``plotersp``
    or ``plotitc`` is on (line 1426); pass ``plot`` to override that.
    """
    options, spellings = _lowercase_options(args, kwargs)
    if "cycles" in options and not _is_empty_value(options["cycles"]):
        cycles = options.pop("cycles")
    else:
        options.pop("cycles", None)
    plot_supplied = "plot" in options
    plot_request = options.pop("plot", None)
    forwarded = _timefreq_forwarded(options, spellings)
    opt = _newtimef_options(options)
    if not _is_on(opt.plotamp):
        opt.plotersp = "off"
    plot = plot_request if plot_supplied else ("on" if _is_on(opt.plotersp) or _is_on(opt.plotitc) else "off")
    if str(opt.boottype).lower() != "shuffle":
        raise NotImplementedError("newtimef only implements the 'shuffle' boottype")
    if str(opt.outputformat).lower() != "plot":
        raise NotImplementedError("newtimef only implements outputformat='plot'")
    if not _is_on(opt.plotphase):
        opt.plotphasesign = opt.plotphase
    opt.freqs = _resolve_freqs(opt.freqs, opt.maxfreq, srate)
    if str(opt.itctype).lower() != "phasecoher":
        opt.type = opt.itctype
    opt.timesout = _effective_timesout(opt.timesout, opt.ntimesout)
    scale_mode = str(opt.scale).lower()
    normalize_baseline = str(opt.basenorm).lower()
    if normalize_baseline == "on":
        scale_mode = "abs"
    if scale_mode not in {"log", "abs"}:
        raise ValueError("scale must be 'log' or 'abs'")

    timestretch, timewarp_markers = _timewarp_options(
        opt.timewarp, opt.timewarpms, opt.timewarpidx, frames, tlimits, srate
    )
    vertical_markers = timewarp_markers
    if vertical_markers is None:
        vert_values = _numeric_vector(opt.vert)
        vertical_markers = vert_values if vert_values.size else None
        if vertical_markers is not None:
            _validate_vertical_markers(vertical_markers, tlimits)

    decomp = _compute_decomposition(
        data,
        frames,
        tlimits,
        srate,
        cycles,
        winsize=opt.winsize,
        freqs=opt.freqs,
        nfreqs=opt.nfreqs,
        freqscale=opt.freqscale,
        timesout=opt.timesout,
        padratio=opt.padratio,
        itctype=opt.type,
        subitc=opt.subitc,
        detrend=opt.detrend,
        causal=opt.causal,
        wletmethod=opt.wletmethod,
        timestretch=timestretch,
        verbose=opt.verbose,
        forwarded=forwarded,
    )
    tfdata = _normalize_fft_tfdata(decomp.tfdata, decomp.cycles, decomp.winsize)
    power = np.abs(tfdata) ** 2
    corrected_power = newtimeftrialbaseln(
        power,
        decomp.times,
        baseline=opt.baseline,
        basenorm=normalize_baseline,
        trialbase=opt.trialbase,
    )
    powbase_values = opt.powbase
    if powbase_values is not None and scale_mode == "log":
        powbase_array = np.asarray(powbase_values, dtype=float)
        if powbase_array.size and not np.isnan(powbase_array.reshape(-1)[0]):
            powbase_values = 10.0 ** (powbase_array / 10.0)
    corrected_power, baseln, powbase_array = newtimefbaseln(
        corrected_power,
        decomp.times,
        baseline=opt.baseline,
        powbase=powbase_values,
        basenorm=normalize_baseline,
        trialbase=opt.trialbase,
        singletrials="on",
    )
    ersp_power = np.nanmean(corrected_power, axis=2)
    ersp = _power_to_output(ersp_power, scale_mode)
    itc = newtimefitc(tfdata, opt.type)

    alpha_value = _alpha_value(opt.alpha)
    ersp_boot = _boot_array(opt.pboot)
    itc_boot = _boot_array(opt.rboot)
    ersp_pvalues = None
    itc_pvalues = None
    ersp_significant = None
    itc_significant = None
    if alpha_value is not None:
        boot_indices = _bootstrap_indices(decomp.times, opt.baseline, opt.baseboot, baseln)
        if ersp_boot is None:
            ersp_boot, ersp_null = _bootstrap_power(
                corrected_power,
                scale_mode,
                alpha=alpha_value,
                naccu=opt.naccu,
                base_indices=boot_indices,
                rng=opt.rng,
            )
            ersp_pvalues = _baseline_pvalues(ersp, ersp_null)
            ersp_significant = _significance_mask(ersp_pvalues, alpha_value, opt.mcorrect)
        else:
            ersp_significant = _threshold_mask(ersp, ersp_boot)
        if itc_boot is None:
            itc_boot, itc_null = _bootstrap_itc(
                tfdata,
                opt.type,
                alpha=alpha_value,
                naccu=opt.naccu,
                base_indices=boot_indices,
                rng=opt.rng,
            )
            itc_pvalues = _baseline_pvalues(np.abs(itc), itc_null)
            itc_significant = _significance_mask(itc_pvalues, alpha_value, opt.mcorrect)
        else:
            itc_significant = np.abs(itc) >= _threshold_vector(itc_boot, itc.shape)

    # Mirror newtimefbaseln's `disabled` check so powbase units always track ersp: a multi-window
    # (nested-list) baseline flattens cleanly, `[]` stays enabled, and only NaN/None disables.
    base_vec = np.asarray(opt.baseline, dtype=float).reshape(-1)
    baseline_on = not (base_vec.size and np.isnan(base_vec[0]))
    figure = None
    if _is_on(plot):
        unit = newtimefpowerunit({"scale": scale_mode, "baseline": opt.baseline, "basenorm": normalize_baseline})
        ersp_baseval = 1.0 if scale_mode == "abs" and normalize_baseline == "off" else 0.0
        limits = _numeric_vector(tlimits)
        epoch_data = as_channel_epoch_data(data, frames=int(frames))[0]
        erp_full = np.nanmean(epoch_data, axis=1)
        frame_count = int(frames)
        start = float(limits[0])
        stop = float(limits[-1])
        if frame_count <= 1:
            full_times = np.asarray([start] if frame_count == 1 else [], dtype=np.float64)
        else:
            step = (stop - start) / (frame_count - 1)
            full_times = matlab_colon(start, step, stop + 0.000001)
        erp = erp_full[[int(np.argmin(np.abs(full_times - center))) for center in decomp.times]]
        mbase = np.asarray(powbase_array, dtype=float).reshape(-1)
        if baseline_on and str(opt.trialbase).lower() != "on":
            mbase = _power_to_output(mbase, scale_mode)
        drawable = mbase.size == decomp.freqs.size and np.isfinite(mbase).any()
        baseline_spectrum = mbase if baseline_on and drawable else np.zeros(decomp.freqs.size)
        # plottimef scales the axis to mbase even when it draws zeros for a NaN baseline.
        limits_source = mbase if drawable and not np.isnan(mbase).any() else baseline_spectrum
        figure = _plot_time_frequency(
            ersp,
            itc,
            decomp.times,
            decomp.freqs,
            title=str(opt.title),
            plotersp=_is_on(opt.plotersp),
            plotitc=_is_on(opt.plotitc),
            plottype=str(opt.plottype).lower(),
            ersp_significant=ersp_significant,
            itc_significant=itc_significant,
            vertical_markers=vertical_markers,
            erspmax=opt.erspmax,
            baseline_on=baseline_on,
            itcmax=opt.itcmax,
            unit=unit,
            ersp_baseval=ersp_baseval,
            powbase=baseline_spectrum,
            spectrum_limits=_marginal_spectrum_limits(limits_source),
            erp=erp,
            ersp_boot=ersp_boot,
            itc_boot=itc_boot,
            plotphasesign=_is_on(opt.plotphasesign),
            plotphaseonly=_is_on(opt.plotphaseonly),
            pcontour=_is_on(opt.pcontour),
            topovec=opt.topovec,
            elocs=opt.elocs,
            caption=opt.caption,
        )
    powbase_out = np.asarray(powbase_array, dtype=float)
    if (
        scale_mode == "log"
        and str(opt.trialbase).lower() == "off"
        and baseline_on
        and powbase_out.size
        and np.isfinite(powbase_out.reshape(-1)[0])
    ):
        # EEGLAB newtimef.m:1399 returns the baseline power spectrum in dB for log scale (trialbase off).
        powbase_out = 10.0 * np.log10(powbase_out)
    # newtimef.m:1453 returns mbase as a row.
    powbase_out = np.reshape(powbase_out, (1, -1))
    return TimeFrequencyResult(
        ersp,
        itc,
        powbase_out,
        decomp.times,
        decomp.freqs,
        tfdata,
        figure,
        ersp_boot,
        itc_boot,
        ersp_pvalues,
        itc_pvalues,
        ersp_significant,
        itc_significant,
        vertical_markers,
    )


def compute_time_frequency(
    data: Any,
    frames: int,
    tlimits: Any,
    srate: float,
    cycles: Any = 0,
    *,
    winsize: Any = None,
    freqs: Any = None,
    nfreqs: Any = None,
    freqscale: Any = None,
    timesout: Any = None,
    padratio: Any = None,
    overlap: Any = None,
    timewarp: Any = None,
    timewarpms: Any = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(freqs, times_ms, tfdata)`` for one signal."""
    if overlap is not None:
        raise NotImplementedError("compute_time_frequency does not implement the 'overlap' option")
    timestretch, _markers = _timewarp_options(timewarp, timewarpms, None, frames, tlimits, srate)
    decomp = _compute_decomposition(
        data,
        frames,
        tlimits,
        srate,
        cycles,
        winsize=winsize,
        freqs=freqs,
        nfreqs=nfreqs,
        freqscale=freqscale,
        timesout=timesout,
        padratio=padratio,
        timestretch=timestretch,
    )
    return decomp.freqs, decomp.times, decomp.tfdata


def _compute_decomposition(
    data: Any,
    frames: int,
    tlimits: Any,
    srate: float,
    cycles: Any,
    *,
    winsize: Any = None,
    freqs: Any = None,
    nfreqs: Any = None,
    freqscale: Any = None,
    timesout: Any = None,
    padratio: Any = None,
    itctype: str = "phasecoher",
    subitc: str = "off",
    detrend: str = "off",
    causal: str = "off",
    wletmethod: str = "dftfilt3",
    timestretch: Any = None,
    verbose: str = "off",
    forwarded: dict[str, Any] | None = None,
):
    extra = dict(forwarded or {})
    if "wavelet" in extra:
        cycles = extra.pop("wavelet")
    explicit_times, ntimesout = _split_timesout(timesout)
    return timefreq(
        data,
        srate,
        frames=int(frames),
        cycles=cycles,
        wavelet=0,
        winsize=None if winsize is None else int(_first_numeric(winsize, 0)),
        tlimits=tlimits,
        freqs=freqs,
        nfreqs=nfreqs,
        freqscale=str(freqscale or "linear"),
        ffttaper=str(extra.pop("ffttaper", "hanning")),
        timesout=explicit_times,
        ntimesout=ntimesout,
        padratio=int(_first_numeric(padratio, 2)),
        itctype=itctype,
        subitc=subitc,
        detrend=detrend,
        causal=causal,
        timestretch=extra.pop("timestretch", timestretch),
        wletmethod=wletmethod,
        verbose=verbose,
    )


def _timewarp_options(
    timewarp: Any,
    timewarpms: Any,
    timewarpidx: Any,
    frames: int,
    tlimits: Any,
    srate: float,
) -> tuple[tuple[np.ndarray, np.ndarray] | None, np.ndarray | None]:
    if _is_empty_value(timewarp):
        return None, None
    markers_ms = np.asarray(timewarp, dtype=float)
    if markers_ms.ndim == 1:
        markers_ms = markers_ms.reshape(1, -1)
    if markers_ms.ndim != 2:
        raise ValueError("timewarp must be a (trials, epoch_events) matrix in milliseconds")
    if markers_ms.shape[1] == 0:
        return None, None
    limits = _tlimits_vector(tlimits)
    frame_count = int(frames)
    marker_frames = np.asarray(round_mat((markers_ms - limits[0]) / 1000.0 * float(srate)), dtype=int) + 1
    _validate_timewarp_frames(marker_frames, frame_count, "Time warping events")

    reference_ms = _numeric_vector(timewarpms)
    reference_frames = np.asarray([], dtype=float)
    if reference_ms.size:
        if reference_ms.size != markers_ms.shape[1]:
            raise ValueError("timewarpms must have one latency per timewarp event column")
        reference_frames = np.asarray(round_mat((reference_ms - limits[0]) / 1000.0 * float(srate)), dtype=int) + 1
        _validate_timewarp_frames(reference_frames, frame_count, "Time warping reference latencies")
    reference_for_markers = reference_frames if reference_frames.size else np.median(marker_frames, axis=0)
    plot_indices = _timewarp_plot_indices(timewarpidx, markers_ms.shape[1])
    markers = ((reference_for_markers[plot_indices] - 1.0) / float(srate) + limits[0] / 1000.0) * 1000.0
    _validate_vertical_markers(markers, limits)
    return (marker_frames.astype(float), reference_frames.astype(float)), markers


def _validate_timewarp_frames(values: np.ndarray, frames: int, label: str) -> None:
    if np.max(values) > frames - 2 or np.min(values) < 3:
        raise ValueError(f"{label} must be inside the epochs")


def _timewarp_plot_indices(timewarpidx: Any, event_count: int) -> np.ndarray:
    values = _numeric_vector(timewarpidx, dtype=int)
    if values.size == 0:
        return np.arange(event_count, dtype=int)
    if np.any(values < 1) or np.any(values > event_count):
        raise ValueError(f"timewarpidx values must be 1-based and within 1..{event_count}")
    return values.astype(int) - 1


def _tlimits_vector(tlimits: Any) -> np.ndarray:
    limits = _numeric_vector(tlimits)
    if limits.size != 2:
        raise ValueError("tlimits must contain [min max] in milliseconds")
    return limits.astype(float)


def _validate_vertical_markers(markers: np.ndarray, tlimits: Any) -> None:
    limits = _tlimits_vector(tlimits)
    if np.min(markers) < limits[0] or np.max(markers) > limits[1]:
        raise ValueError("vertical line ('vert') latency outside of epoch boundaries")


def _split_timesout(timesout: Any) -> tuple[Any, Any]:
    values = _numeric_vector(timesout)
    if values.size == 0:
        return None, 200
    if values.size == 1:
        return None, int(values[0])
    return values, None


def _normalize_fft_tfdata(tfdata: np.ndarray, cycles: np.ndarray, winsize: int) -> np.ndarray:
    if cycles[0] == 0:
        return 2.0 / 0.375 * tfdata / float(winsize)
    return tfdata


def _power_to_output(power: np.ndarray, scale: str) -> np.ndarray:
    if scale == "log":
        return 10.0 * np.log10(np.maximum(power, np.finfo(float).tiny))
    return power


def _alpha_value(alpha: Any) -> float | None:
    values = _numeric_vector(alpha)
    if values.size == 0 or values[0] == 0 or np.isnan(values[0]):
        return None
    if values[0] <= 0 or values[0] > 0.5:
        raise ValueError("alpha must be in the interval (0, 0.5]")
    return float(values[0])


def _boot_array(value: Any) -> np.ndarray | None:
    if value is None:
        return None
    values = np.asarray(value, dtype=float)
    if values.size == 0 or np.isnan(values.reshape(-1)[0]):
        return None
    return values.squeeze()


def _bootstrap_indices(times: np.ndarray, baseline: Any, baseboot: Any, baseln: np.ndarray) -> np.ndarray:
    return shared_bootstrap_indices(times, baseline=baseline, baseboot=baseboot, baseln=baseln)


def _bootstrap_power(
    power: np.ndarray,
    scale: str,
    *,
    alpha: float,
    naccu: int,
    base_indices: np.ndarray,
    rng: Any,
) -> tuple[np.ndarray, np.ndarray]:
    # EEGLAB permutes each trial's baseline time course independently and then averages
    # power over trials, so every null exemplar is a trial-mean of independently shuffled
    # baseline samples -- not a resample of the fixed trial-mean spectrum, which yields only
    # n_base distinct values and inflates the spread whenever trials share baseline structure
    # (newtimef.m 1282-1286, bootstat 'shuffle' -> shuffleonedim(arg1, 2) then mean(arg1, 3)).
    generator = np.random.default_rng(rng)
    boot_source = power[:, base_indices, :] if base_indices.size else power
    n_base, n_trials = boot_source.shape[1], boot_source.shape[2]
    baseline_null = np.empty((int(naccu), boot_source.shape[0], n_base), dtype=float)
    for index in range(int(naccu)):
        shuffled = np.stack([boot_source[:, generator.permutation(n_base), trial] for trial in range(n_trials)], axis=2)
        baseline_null[index] = _power_to_output(np.nanmean(shuffled, axis=2), scale)
    thresholds = _thresholds_by_frequency(baseline_null, alpha=alpha, both=True)
    return thresholds, baseline_null


def _bootstrap_itc(
    tfdata: np.ndarray,
    itctype: str,
    *,
    alpha: float,
    naccu: int,
    base_indices: np.ndarray,
    rng: Any,
) -> tuple[np.ndarray, np.ndarray]:
    # EEGLAB shuffles each trial's baseline time course, breaking the inter-trial
    # phase alignment, then recomputes ITC -- giving a chance-level null with the
    # right spread (newtimef.m 1336-1347, bootstat 'shuffle').
    generator = np.random.default_rng(rng)
    boot_source = tfdata[:, base_indices, :] if base_indices.size else tfdata
    n_base, n_trials = boot_source.shape[1], boot_source.shape[2]
    baseline_null = np.empty((int(naccu), boot_source.shape[0], n_base), dtype=float)
    for index in range(int(naccu)):
        shuffled = np.stack([boot_source[:, generator.permutation(n_base), trial] for trial in range(n_trials)], axis=2)
        baseline_null[index] = np.abs(newtimefitc(shuffled, itctype))
    thresholds = _thresholds_by_frequency(baseline_null, alpha=alpha, both=False)
    return thresholds, baseline_null


def _thresholds_by_frequency(values: np.ndarray, *, alpha: float, both: bool) -> np.ndarray:
    return thresholds_by_frequency(values, alpha=alpha, bootside="both" if both else "upper")


def _baseline_pvalues(observed: np.ndarray, baseline_null: np.ndarray) -> np.ndarray:
    """Two-sided p-values of each cell against its per-frequency baseline null.

    Mirrors EEGLAB ``compute_pvals`` (newtimef.m 2096): pool one null distribution
    per frequency (drawn from the baseline, shared across all output times), rank the
    observed value within ``null + observed`` (``p = 1 - (mx - 0.5) / len``), and fold
    it to a two-sided p-value with ``2 * min(p, 1 - p)``. EEGLAB uses this two-sided
    tail for both ERSP and ITC, so an unusually *low* coherence in the baseline is
    flagged just like an unusually high one.
    """
    observed_values = np.asarray(observed, dtype=float)
    null = np.moveaxis(np.asarray(baseline_null, dtype=float), 1, 0).reshape(observed_values.shape[0], -1)
    null_sorted = np.sort(null, axis=1)
    length = null_sorted.shape[1] + 1  # EEGLAB appends the observed value to the surrogate set
    pvalues = np.empty_like(observed_values)
    for freq_index in range(observed_values.shape[0]):
        rank = np.searchsorted(null_sorted[freq_index], observed_values[freq_index], side="right") + 1
        p_upper = 1.0 - (rank - 0.5) / length
        pvalues[freq_index] = 2.0 * np.minimum(p_upper, 1.0 - p_upper)
    return pvalues


def _significance_mask(pvalues: np.ndarray, alpha: float, correction: str) -> np.ndarray:
    mode = str(correction).lower()
    if mode == "fdr":
        threshold = float(fdr(pvalues, alpha).threshold)
        if threshold == 0:
            return np.zeros_like(pvalues, dtype=bool)
        return pvalues <= threshold
    return pvalues <= alpha


def _threshold_mask(values: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    threshold_values = np.asarray(thresholds)
    if threshold_values.ndim == 1:
        threshold_values = np.stack([-threshold_values, threshold_values], axis=1)
    if threshold_values.shape[-1] != 2:
        raise ValueError("ERSP bootstrap thresholds must contain lower and upper limits")
    lower = threshold_values[:, 0][:, np.newaxis]
    upper = threshold_values[:, 1][:, np.newaxis]
    return (values <= lower) | (values >= upper)


_BASE_POS = (0.13, 0.11, 0.775, 0.815)  # EEGLAB's default axes rectangle; panels are placed relative to it
_IMAGE_COLORMAP = "turbo"  # EEGPrep house colormap (EEGLAB uses jet); the green/teal midpoint marks the baseline
_MARGIN_SIZE = 0.1  # thickness of the marginal panels below and left of each image (EEGLAB plottimef)


def _axes_rect(nx: float, ny: float, nw: float, nh: float) -> list[float]:
    """Map an EEGLAB ``plottimef`` normalized position into figure coordinates."""
    x0, y0, w0, h0 = _BASE_POS
    return [x0 + nx * w0, y0 + ny * h0, nw * w0, nh * h0]


def _plot_time_frequency(
    ersp: np.ndarray,
    itc: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    *,
    title: str,
    plotersp: bool,
    plotitc: bool,
    plottype: str,
    ersp_significant: np.ndarray | None,
    itc_significant: np.ndarray | None,
    vertical_markers: np.ndarray | None,
    erspmax: Any = None,
    baseline_on: bool = True,
    itcmax: Any = None,
    unit: str = "dB",
    ersp_baseval: float = 0.0,
    powbase: Any = None,
    spectrum_limits: tuple[float, float] | None = None,
    erp: Any = None,
    ersp_boot: Any = None,
    itc_boot: Any = None,
    plotphasesign: bool = True,
    plotphaseonly: bool = False,
    pcontour: bool = False,
    topovec: Any = None,
    elocs: Any = None,
    caption: Any = None,
):
    panels = int(plotersp) + int(plotitc)
    if panels == 0:
        return None
    if plottype == "curve":
        return _plot_curve_figure(
            ersp,
            np.abs(np.asarray(itc)),
            times,
            freqs,
            title=title,
            plotersp=plotersp,
            plotitc=plotitc,
            ersp_significant=ersp_significant,
            itc_significant=itc_significant,
            vertical_markers=vertical_markers,
        )
    if plottype != "image":
        raise ValueError("plottype must be 'image' or 'curve'")

    fig = plt.figure(figsize=(7.2, 6.2))
    if plotersp and plotitc:
        ersp_ordinate, itc_ordinate, height = 0.67, 0.1, 0.33
    else:
        ersp_ordinate = itc_ordinate = 0.1
        height = 0.9
    if plotersp:
        vmin, vmax = _ersp_color_axis(ersp, erspmax, ersp_baseval, baseline_on=baseline_on)
        _draw_image_panel(
            fig,
            ersp,
            times,
            freqs,
            ordinate=ersp_ordinate,
            height=height,
            vmin=vmin,
            vmax=vmax,
            significant=ersp_significant,
            baseval=ersp_baseval,
            colorbar_title=f"ERSP({unit})",
            vertical_markers=vertical_markers,
            pcontour=pcontour,
        )
        extremes = np.stack([np.nanmin(ersp, axis=0), np.nanmax(ersp, axis=0)])
        _draw_time_marginal(
            fig,
            ordinate=ersp_ordinate - _MARGIN_SIZE,
            times=times,
            series=extremes,
            ylabel=unit,
            vertical_markers=vertical_markers,
            value_limits=_marginal_extreme_limits(extremes),
        )
        _draw_freq_marginal(
            fig,
            ordinate=ersp_ordinate,
            height=height,
            freqs=freqs,
            curve=powbase,
            overlays=_spectrum_overlays(powbase, ersp_boot, freqs.size),
            value_label=unit,
            value_limits=spectrum_limits,
            drop_last_tick=True,  # EEGLAB's spectrum panel keeps tick(end-1), not tick(end)
        )
    if plotitc:
        itc_magnitude = np.abs(np.asarray(itc))
        phase_only = plotphaseonly or (itc_magnitude.size > 0 and np.allclose(itc_magnitude, 1.0))
        if phase_only:
            itc_display = np.angle(np.asarray(itc)) / np.pi * 180.0  # phase in degrees
            itc_vmin, itc_vmax, itc_title, itc_clip = -180.0, 180.0, "ITC phase", False
        else:
            # phase-sign colors the coherence magnitude by the sign of its imaginary part
            itc_display = np.sign(np.imag(np.asarray(itc))) * itc_magnitude if plotphasesign else itc_magnitude
            itc_vmin, itc_vmax = _itc_color_axis(itc_magnitude, itcmax)
            itc_title, itc_clip = "ITC", True  # magnitude and phase-sign share a [0, max] colorbar
        _draw_image_panel(
            fig,
            itc_display,
            times,
            freqs,
            ordinate=itc_ordinate,
            height=height,
            vmin=itc_vmin,
            vmax=itc_vmax,
            significant=itc_significant,
            baseval=0.0,
            colorbar_title=itc_title,
            vertical_markers=vertical_markers,
            colorbar_positive_only=itc_clip,
            pcontour=pcontour,
        )
        if erp is not None:
            _draw_time_marginal(
                fig,
                ordinate=itc_ordinate - _MARGIN_SIZE,
                times=times,
                series=np.asarray(erp, dtype=float).reshape(1, -1),
                ylabel="µV",
                vertical_markers=vertical_markers,
                value_limits=_marginal_erp_limits(erp),
                zero_line=True,
            )
        itc_overlays = [np.asarray(itc_boot, dtype=float).reshape(-1)] if itc_boot is not None else []
        mean_itc = np.nanmean(itc_magnitude, axis=1)
        _draw_freq_marginal(
            fig,
            ordinate=itc_ordinate,
            height=height,
            freqs=freqs,
            curve=mean_itc,
            overlays=itc_overlays,
            value_label="ERP",  # EEGLAB labels the marginal-ITC value axis 'ERP'
            value_limits=_marginal_itc_limits(mean_itc, itc_boot),
        )
    if title:
        x0, y0, _w0, h0 = _BASE_POS
        fig.text(x0 - 0.039, y0 + 1.01 * h0, str(title), ha="left", va="bottom", fontsize=10, fontweight="bold")
    if caption:
        fig.text(0.5, 0.985, str(caption), ha="center", va="top", fontsize=11, fontweight="bold")
    if topovec is not None and np.size(np.asarray(topovec)) > 0 and plotersp and plotitc:
        _draw_scalp_inset(fig, topovec, elocs)
    return fig


def _ersp_color_axis(ersp: np.ndarray, erspmax: Any, baseval: float, *, baseline_on: bool) -> tuple[float, float]:
    """EEGLAB ERSP color limits: user ``erspmax`` or an auto scale, or the data range without a baseline."""
    vmin, vmax = _color_limits(erspmax)
    if vmax is None:
        peak = float(np.nanmax(np.abs(ersp))) if np.size(ersp) else 0.0
        if baseval == 1.0:  # abs power as % of baseline: EEGLAB centers the scale on 1
            vmin, vmax = (2.0 - peak, peak) if peak > 1.0 else (peak, 2.0 - peak)
        else:
            vmax = peak / 2.0 if peak else 1.0
            vmin = -vmax
    if not baseline_on and vmin < 0:  # newtimef.m plottimef: also replaces a user erspmax
        return float(np.nanmin(ersp)), float(np.nanmax(ersp))
    return vmin, vmax


def _itc_color_axis(itc: np.ndarray, itcmax: Any) -> tuple[float, float]:
    """EEGLAB ITC color limits: symmetric about zero, capped at 1 when auto."""
    vmin, vmax = _color_limits(itcmax)
    if vmax is not None:
        return vmin, vmax
    peak = min(float(np.nanmax(np.abs(itc))), 1.0) if np.size(itc) else 1.0
    peak = peak or 1.0
    return -peak, peak


def _draw_image_panel(
    fig,
    values: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    *,
    ordinate: float,
    height: float,
    vmin: float,
    vmax: float,
    significant: np.ndarray | None,
    baseval: float,
    colorbar_title: str,
    vertical_markers: np.ndarray | None,
    colorbar_positive_only: bool = False,
    pcontour: bool = False,
):
    axis = fig.add_axes(_axes_rect(0.1, ordinate, 0.8, height))
    # Non-significant cells collapse to the baseline value (the symmetric jet scale
    # renders it green); with pcontour they stay visible and significance is drawn
    # as a contour outline instead (EEGLAB masks to baseval, not NaN).
    array = values if significant is None or pcontour else np.where(significant, values, baseval)
    image = axis.imshow(
        array,
        aspect="auto",
        origin="lower",
        extent=[times[0], times[-1], freqs[0], freqs[-1]],
        interpolation="nearest",
        cmap=_IMAGE_COLORMAP,
        vmin=vmin,
        vmax=vmax,
    )
    if significant is not None and pcontour:
        # EEGLAB draws contour() on the binary mask with MATLAB's auto levels
        # (0.1:0.1:1.0). On a 0/1 mask these ten lines fan out across one time-frequency
        # cell, giving the bold banded outline EEGLAB shows; a single 0.5 level looks thin.
        axis.contour(
            times,
            freqs,
            np.asarray(significant, dtype=float),
            levels=np.arange(1, 11) / 10.0,
            colors="k",
            linewidths=0.25,
        )
    axis.axvline(0.0, color="m", linestyle="--", linewidth=1.0)  # stimulus onset
    if vertical_markers is not None:
        for marker in np.asarray(vertical_markers, dtype=float).ravel():
            axis.axvline(float(marker), color="m", linewidth=1.0)
    axis.set_xlim(times[0], times[-1])  # keep the image span; the time-0 line is clipped if outside
    # EEGLAB strips the image axes; the marginal panels carry the time/frequency labels.
    axis.set_xticks([])
    axis.set_yticks([])
    colorbar_axis = fig.add_axes(_axes_rect(0.95, ordinate, 0.05, height))
    fig.colorbar(image, cax=colorbar_axis)
    if colorbar_positive_only:
        colorbar_axis.set_ylim(0.0, vmax)
    colorbar_axis.set_title(colorbar_title, fontsize=9)
    return axis


def _draw_time_marginal(
    fig,
    *,
    ordinate: float,
    times: np.ndarray,
    series: np.ndarray,
    ylabel: str,
    vertical_markers: np.ndarray | None,
    value_limits: tuple[float, float] | None = None,
    zero_line: bool = False,
):
    """Draw curves below an image sharing its time axis (ERSP min/max, or the ERP)."""
    axis = fig.add_axes(_axes_rect(0.1, ordinate, 0.8, _MARGIN_SIZE))
    for row in np.atleast_2d(np.asarray(series, dtype=float)):
        axis.plot(times, row, linewidth=1.0)
    if zero_line:
        axis.plot([times[0], times[-1]], [0.0, 0.0], color="k", linewidth=0.8)
    axis.axvline(0.0, color="m", linestyle="--", linewidth=1.0)
    if vertical_markers is not None:
        for marker in np.asarray(vertical_markers, dtype=float).ravel():
            axis.axvline(float(marker), color="m", linewidth=1.0)
    axis.set_xlim(times[0], times[-1])
    if value_limits is not None and value_limits[0] < value_limits[1]:
        axis.set_ylim(value_limits)
        _reduce_to_two_ticks(axis, "y")  # EEGLAB shows only the first and last tick
    axis.set_xlabel("Time (ms)")
    axis.set_ylabel(ylabel)
    axis.yaxis.set_label_position("right")
    axis.yaxis.tick_right()
    return axis


def _draw_freq_marginal(
    fig,
    *,
    ordinate: float,
    height: float,
    freqs: np.ndarray,
    curve: Any,
    overlays: list[np.ndarray],
    value_label: str,
    value_limits: tuple[float, float] | None = None,
    drop_last_tick: bool = False,
):
    """Draw a rotated marginal (value vs frequency) to the left of an image."""
    axis = fig.add_axes(_axes_rect(0.0, ordinate, _MARGIN_SIZE, height))
    values = _numeric_vector(curve)
    if values.size == freqs.size and np.isfinite(values).any():
        axis.plot(values, freqs, color="C0", linewidth=1.0)
    for overlay in overlays:
        overlay_values = np.asarray(overlay, dtype=float)
        if overlay_values.size == freqs.size:
            axis.plot(overlay_values, freqs, color="g", linewidth=1.0)
            axis.plot(overlay_values, freqs, color="k", linestyle=":", linewidth=1.0)
    if freqs[0] != freqs[-1]:
        axis.set_ylim(freqs[0], freqs[-1])
    if value_limits is not None and value_limits[0] < value_limits[1]:
        axis.set_xlim(value_limits)
        _reduce_to_two_ticks(axis, "x", drop_last=drop_last_tick)
    axis.set_ylabel("Frequency (Hz)")
    axis.set_xlabel(value_label)
    return axis


def _reduce_to_two_ticks(axis, which: str, *, drop_last: bool = False) -> None:
    """Keep two ticks on a marginal value axis, EEGLAB-style.

    Reproduces the tick values EEGLAB shows by picking candidate ticks with MATLAB's
    1/2/5 steps (not matplotlib's 2.5) and keeping the first and last -- or first and
    second-to-last for the spectrum panel (``drop_last``, EEGLAB's ``tick(end-1)``
    quirk). The spectrum panel is sparser in EEGLAB, so it uses a coarser locator; both
    tick counts were matched against EEGLAB ground truth across the ERSP, spectrum, ERP,
    and marginal-ITC panels.
    """
    setter = axis.set_yticks if which == "y" else axis.set_xticks
    lo, hi = sorted(axis.get_ylim() if which == "y" else axis.get_xlim())
    locator = MaxNLocator(nbins=4 if drop_last else 6, steps=[1, 2, 5, 10])
    ticks = [tick for tick in locator.tick_values(lo, hi) if lo - 1e-9 <= tick <= hi + 1e-9]
    if len(ticks) <= 2:
        if ticks:
            setter(ticks)
        return
    setter([ticks[0], ticks[-2] if drop_last else ticks[-1]])


def _marginal_extreme_limits(extremes: np.ndarray) -> tuple[float, float] | None:
    """EEGLAB ``erspmarglim``: min/max curves padded by ``max|E|/3``."""
    values = np.asarray(extremes, dtype=float)
    if not np.isfinite(values).any():
        return None
    pad = float(np.nanmax(np.abs(values))) / 3.0
    return float(np.nanmin(values[0]) - pad), float(np.nanmax(values[1]) + pad)


def _marginal_spectrum_limits(spectrum: Any) -> tuple[float, float] | None:
    """EEGLAB ``speclim``: baseline spectrum padded by ``max|mbase|/3``."""
    values = _numeric_vector(spectrum)
    if values.size == 0 or not np.isfinite(values).any():
        return None
    pad = float(np.nanmax(np.abs(values))) / 3.0
    return float(np.nanmin(values) - pad), float(np.nanmax(values) + pad)


def _marginal_erp_limits(erp: Any) -> tuple[float, float] | None:
    """EEGLAB ``erplim``: ERP range padded by 10%."""
    values = _numeric_vector(erp)
    if values.size == 0 or not np.isfinite(values).any():
        return None
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    pad = 0.1 * (high - low)
    return low - pad, high + pad


def _marginal_itc_limits(mean_itc: np.ndarray, itc_boot: Any) -> tuple[float, float]:
    """EEGLAB ``itcavglim``: marginal ITC padded; upper bound from the bootstrap when present."""
    values = _numeric_vector(mean_itc)
    if values.size == 0 or not np.isfinite(values).any():
        return -1.0, 1.0
    low = float(np.nanmin(values) - np.nanmax(values) / 3.0)
    if itc_boot is not None:
        boot = _numeric_vector(itc_boot)
        high = float(np.nanmax(boot) + np.nanmax(boot) / 3.0)
    else:
        high = float(np.nanmax(values) + np.nanmax(values) / 3.0)
    if high == 0.0 or not np.isfinite(high) or not np.isfinite(low):
        return -1.0, 1.0
    return low, high


def _spectrum_overlays(spectrum: Any, boot: Any, nfreq: int) -> list[np.ndarray]:
    """Baseline-spectrum significance envelope: ``mbase + [lower, upper]`` thresholds."""
    if spectrum is None or boot is None:
        return []
    values = _numeric_vector(spectrum)
    boot_values = np.asarray(boot, dtype=float)
    if values.size != nfreq or boot_values.ndim != 2 or boot_values.shape[0] != nfreq:
        return []
    return [values + boot_values[:, 0], values + boot_values[:, 1]]


def _draw_scalp_inset(fig, topovec: Any, elocs: Any):
    """Draw the channel/component scalp-map inset at EEGLAB's mid-left position."""
    inset = fig.add_axes(_axes_rect(-0.1, 0.43, 0.2, 0.14))
    values = np.asarray(topovec)
    if values.size == 1:  # a single channel: blank head with its electrode marked (newtimef.m:1908)
        channel = int(values.flat[0])
        topoplot(channel, elocs, axes=inset, style="blank", electrodes="off", emarkersize1chan=10, title="")
    else:  # an ICA component column: interpolated scalp map
        topoplot(values, elocs, axes=inset, electrodes="off")
    inset.set_aspect("equal")


def _plot_curve_figure(
    ersp: np.ndarray,
    itc: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    *,
    title: str,
    plotersp: bool,
    plotitc: bool,
    ersp_significant: np.ndarray | None,
    itc_significant: np.ndarray | None,
    vertical_markers: np.ndarray | None,
):
    panels = int(plotersp) + int(plotitc)
    fig, axes = plt.subplots(panels, 1, figsize=(7.5, 5.0), squeeze=False)
    row = 0
    if plotersp:
        _plot_curve_panel(
            axes[row, 0],
            ersp,
            times,
            freqs,
            title=title,
            significant=ersp_significant,
            vertical_markers=vertical_markers,
        )
        row += 1
    if plotitc:
        _plot_curve_panel(
            axes[row, 0],
            itc,
            times,
            freqs,
            title="" if plotersp else title,
            significant=itc_significant,
            vertical_markers=vertical_markers,
        )
    axes[panels - 1, 0].set_xlabel("Time (ms)")
    fig.tight_layout()
    return fig


def _plot_curve_panel(
    axis,
    values: np.ndarray,
    times: np.ndarray,
    freqs: np.ndarray,
    *,
    title: str,
    significant: np.ndarray | None,
    vertical_markers: np.ndarray | None,
) -> None:
    for freq_index, freq in enumerate(freqs):
        line_values = values[freq_index]
        if significant is not None:
            line_values = np.where(significant[freq_index], line_values, np.nan)
        axis.plot(times, line_values, label=f"{freq:g} Hz")
    if freqs.size <= 12:
        axis.legend(loc="best", fontsize="small")
    if title:
        axis.set_title(title)
    if vertical_markers is not None:
        for marker in np.asarray(vertical_markers, dtype=float).ravel():
            axis.axvline(float(marker), color="m", linewidth=1.0)
    axis.set_ylabel("Frequency (Hz)")


def _numeric_vector(value: Any, *, dtype: Any = float) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=dtype)
    if isinstance(value, str) and value.strip() == "":
        return np.asarray([], dtype=dtype)
    return np.asarray(parse_numeric_sequence(value, dtype=dtype), dtype=dtype).ravel()


def _first_numeric(value: Any, default: float) -> float:
    values = _numeric_vector(value)
    return float(values[0]) if values.size else float(default)


def _color_limits(value: Any) -> tuple[float | None, float | None]:
    """Return symmetric ``(-m, m)`` limits from a scalar ``m``, or a ``[min, max]`` pair as is.

    Empty or zero input returns ``(None, None)`` so the caller keeps auto limits.
    """
    values = _numeric_vector(value)
    if values.size >= 2:
        return float(values[0]), float(values[1])
    if values.size == 0 or values[0] == 0:
        return None, None
    magnitude = abs(float(values[0]))
    return -magnitude, magnitude


__all__ = ["TimeFrequencyResult", "compute_time_frequency", "newtimef"]
