"""Power spectra plotting helper matching EEGLAB ``spectopo`` basics."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.patches import ConnectionPatch
from matplotlib.ticker import MaxNLocator

from eegprep.functions.popfunc._chanutils import chanlocs_as_list, channel_has_coordinates
from eegprep.functions.sigprocfunc.icadefs import icadefs
from eegprep.functions.sigprocfunc.sbplot import DEFAULT_AXES_POSITION, sbplot
from eegprep.functions.sigprocfunc.spectra import compute_spectra
from eegprep.functions.sigprocfunc.topoplot import topoplot

_SPECTOPO_FIGSIZE = (10.3, 6.2)
_AXES_FONTSIZE_L = 12.5
_CBAR_FONTSIZE = 12.0
_COMP_TITLE_FONTSIZE = 16.0
_TICK_LENGTH_FRAC = 0.02

# Lowest frequency plotted on the spectra axis, matching EEGLAB ``spectopo`` LOPLOTHZ.
LOPLOTHZ = 1.0
# Per-channel trace colors, mirroring EEGLAB ``spectopo`` ``allcolors``. Channel
# ``k`` (1-based) uses ``_TRACE_COLORS[k % len]``, as EEGLAB does with ``mod(k, 7) + 1``.
_TRACE_COLORS = [
    (0.0, 0.75, 0.75),
    (1.0, 0.0, 0.0),
    (0.0, 0.5, 0.0),
    (0.0, 0.0, 1.0),
    (0.25, 0.25, 0.25),
    (0.75, 0.75, 0.0),
    (0.75, 0.0, 0.75),
]


def spectopo(
    data: np.ndarray,
    frames: int,
    srate: float,
    *,
    percent: float = 100,
    freqs: Any = None,
    freqrange: Any = None,
    limits: Any = None,
    plotchans: Any = None,
    chanlocs: Any = None,
    topoplot_options: dict[str, Any] | None = None,
    title: str = "",
    plot: str = "on",
    winsize: int | None = None,
    overlap: int = 0,
    nfft: int | None = None,
    freqfac: int = 1,
    mapnorm: Any = None,
    reref: str = "off",
    rmdc: str | bool = "off",
    plotmean: str | bool = "off",
    wintype: str = "hamming",
    blckhn: int = 2,
    boundaries: Any = None,
):
    """Compute and optionally plot channel/component log power spectra.

    This implements the noninteractive EEGLAB ``spectopo`` core used by
    ``pop_spectopo``: data are channel-major, Welch spectra are reported in dB,
    and optional scalp maps are drawn at requested frequencies when channel
    locations are available. ``boundaries`` holds the limits of the continuous
    portions of continuous data, in samples: each portion gets its own spectrum.
    """
    _validate_freqrange(freqrange, float(srate) / 2.0)
    values = np.asarray(data, dtype=float)
    orig_nchans = values.shape[0] if values.ndim >= 2 else 0
    channel_subset = _resolve_plotchans(plotchans, orig_nchans)
    effective_chanlocs = chanlocs
    effective_mapnorm = mapnorm
    if channel_subset is not None:
        values = values[channel_subset]
        locs_list = chanlocs_as_list(chanlocs)
        if locs_list:
            effective_chanlocs = [locs_list[int(idx)] for idx in channel_subset]
        if effective_mapnorm is not None:
            norm_arr = np.asarray(effective_mapnorm, dtype=float).ravel()
            if norm_arr.size == orig_nchans:
                effective_mapnorm = norm_arr[channel_subset]
    reref_mode = str(reref).strip().lower()
    if reref_mode not in {"off", "no", "averef"}:
        raise ValueError(f"spectopo: 'reref' must be 'off', 'no', or 'averef', got {reref!r}")
    if reref_mode == "averef" and values.ndim >= 2 and values.shape[0] > 1:
        values = values - np.nanmean(values, axis=0, keepdims=True)
    if _flag_is_on(rmdc, "rmdc"):
        values = values - np.nanmean(values, axis=1, keepdims=True)
    spectra, frequency_values, specstd = compute_spectra(
        values,
        frames,
        srate,
        percent=percent,
        winsize=winsize,
        overlap=overlap,
        nfft=nfft,
        freqfac=freqfac,
        mapnorm=effective_mapnorm,
        wintype=wintype,
        blckhn=blckhn,
        boundaries=boundaries,
    )
    figure = None
    if str(plot).lower() != "off":
        figure = plot_spectra(
            spectra,
            frequency_values,
            freqs=freqs,
            freqrange=freqrange,
            limits=limits,
            chanlocs=effective_chanlocs,
            topoplot_options=topoplot_options,
            title=title,
            plotmean=plotmean,
            nyquist=float(srate) / 2.0,
        )
    return spectra, frequency_values, None, None, specstd, figure


def plot_spectra(
    spectra: np.ndarray,
    frequency_values: np.ndarray,
    *,
    freqs: Any = None,
    freqrange: Any = None,
    limits: Any = None,
    chanlocs: Any = None,
    topoplot_options: dict[str, Any] | None = None,
    title: str = "",
    plotmean: str | bool = "off",
    nyquist: float | None = None,
):
    """Plot spectra and optional scalp maps, mirroring EEGLAB ``spectopo``.

    Scalp maps sit in a top row above the spectra axis, connected to vertical
    frequency markers by leader lines, with a ``+``/``-`` polarity colorbar on the
    right, as in EEGLAB.
    """
    x_lim, y_lim, c_lim = _parse_limits(limits)
    requested_freqs = np.sort(_numeric_values(freqs))
    scalp_values, scalp_labels = _scalp_maps(spectra, frequency_values, requested_freqs)
    locs = chanlocs_as_list(chanlocs)
    draw_maps = bool(scalp_values) and _locations_usable(locs)

    fig, spec_ax = _spectrum_figure(draw_maps)
    trace_labels = {}
    plot_mean = _flag_is_on(plotmean, "plotmean")
    traces = np.nanmean(spectra, axis=0, keepdims=True) if plot_mean else spectra
    for index, channel_spectrum in enumerate(traces):
        (line,) = spec_ax.plot(
            frequency_values, channel_spectrum, color=_TRACE_COLORS[(index + 1) % len(_TRACE_COLORS)], linewidth=2.0
        )
        trace_labels[line] = "Mean" if plot_mean else f"Channel {index + 1}"
    _enable_trace_identification(fig, trace_labels)

    effective_freqrange = _effective_freqrange(freqrange, x_lim)
    low, high, min_idx, max_idx = frequency_window(
        frequency_values, requested_freqs, effective_freqrange, nyquist=nyquist
    )
    if _numeric_values(effective_freqrange).size < 2:
        if x_lim[0] is not None:
            low = x_lim[0]
            min_idx = int(np.argmin(np.abs(frequency_values - low)))
        if x_lim[1] is not None:
            high = x_lim[1]
            max_idx = int(np.argmin(np.abs(frequency_values - high)))
    spec_ax.set_xlim(low, high)
    y_low, y_high = _resolved_ylim(spectra, min_idx, max_idx, y_lim)
    if np.isfinite(y_low) and np.isfinite(y_high) and y_high > y_low:
        spec_ax.set_ylim(y_low, y_high)

    map_options = _merge_clim_options(topoplot_options, c_lim)
    if draw_maps:
        _draw_maps_row(
            fig,
            spec_ax,
            scalp_values,
            scalp_labels,
            locs,
            requested_freqs,
            frequency_values,
            spectra,
            map_options,
        )

    if title:
        fig.suptitle(title, fontsize=12)
    return fig


def _flag_is_on(value: Any, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "on":
            return True
        if text == "off":
            return False
    raise ValueError(f"spectopo: '{name}' must be 'on', 'off', True, or False, got {value!r}")


def _resolve_plotchans(plotchans: Any, n_chans: int) -> np.ndarray | None:
    vals = _numeric_values(plotchans)
    if vals.size == 0:
        return None
    if not np.all(np.isfinite(vals)) or np.any(vals != np.trunc(vals)):
        raise ValueError(f"spectopo: plotchans must be 1-based integers in 1..{n_chans}, got {plotchans!r}")
    indices = vals.astype(int) - 1
    if np.any(indices < 0) or np.any(indices >= n_chans):
        raise ValueError(
            f"spectopo: plotchans must be 1-based indices in 1..{n_chans}, got {vals.astype(int).tolist()}"
        )
    return indices


def _parse_limits(
    limits: Any,
) -> tuple[tuple[float | None, float | None], tuple[float | None, float | None], tuple[float, float] | None]:
    vals = _numeric_values(limits)
    if vals.size == 0:
        return (None, None), (None, None), None
    if vals.size > 6:
        raise ValueError("spectopo: limits must have at most 6 values [xmin xmax ymin ymax cmin cmax]")

    def _opt(index: int) -> float | None:
        if index >= vals.size or not np.isfinite(vals[index]):
            return None
        return float(vals[index])

    x_lim = (_opt(0), _opt(1))
    y_lim = (_opt(2), _opt(3))
    c_min, c_max = _opt(4), _opt(5)
    if (c_min is None) != (c_max is None):
        raise ValueError("spectopo: limits 5 and 6 must both be finite or both be NaN")
    c_lim = (c_min, c_max) if (c_min is not None and c_max is not None) else None
    return x_lim, y_lim, c_lim


def _effective_freqrange(freqrange: Any, x_lim: tuple[float | None, float | None]) -> Any:
    if _numeric_values(freqrange).size >= 2:
        return freqrange
    if x_lim[0] is not None and x_lim[1] is not None:
        return [x_lim[0], x_lim[1]]
    return freqrange


def _resolved_ylim(
    spectra: np.ndarray, min_idx: int, max_idx: int, y_lim: tuple[float | None, float | None]
) -> tuple[float, float]:
    if y_lim[0] is None and y_lim[1] is None:
        return spectra_ylim(spectra, min_idx, max_idx)
    low_i, high_i = sorted((min_idx, max_idx))
    window = spectra[:, low_i : high_i + 1]
    if window.size == 0:
        return (y_lim[0] if y_lim[0] is not None else np.nan, y_lim[1] if y_lim[1] is not None else np.nan)
    y_low = y_lim[0] if y_lim[0] is not None else float(np.nanmin(window))
    if y_lim[1] is not None:
        return y_low, y_lim[1]
    y_high = float(np.nanmax(window))
    span = y_high - y_low
    return (y_low if y_lim[0] is not None else y_low - span / 7.0), y_high + span / 7.0


def _merge_clim_options(
    topoplot_options: dict[str, Any] | None, c_lim: tuple[float, float] | None
) -> dict[str, Any] | None:
    if c_lim is None:
        return topoplot_options
    merged = dict(topoplot_options or {})
    if not any(str(k).lower() == "maplimits" for k in merged):
        merged["maplimits"] = [c_lim[0], c_lim[1]]
    return merged


def _validate_freqrange(freqrange: Any, nyquist: float) -> None:
    bounds = _numeric_values(freqrange)
    if bounds.size < 2:
        return
    low, high = float(bounds[0]), float(bounds[1])
    if not (np.isfinite(low) and np.isfinite(high) and 0 <= low < high <= float(nyquist) + 1e-6):
        raise ValueError(
            "spectopo: freqrange must be [lo hi] with 0 <= lo < hi <= Nyquist "
            f"({float(nyquist):g} Hz). Put the lower frequency first."
        )


def _locations_usable(chanlocs: Any) -> bool:
    return any(channel_has_coordinates(loc) for loc in chanlocs_as_list(chanlocs))


def frequency_window(
    frequency_values: np.ndarray,
    requested_freqs: np.ndarray,
    freqrange: Any,
    nyquist: float | None = None,
) -> tuple[float, float, int, int]:
    """Return the (low, high) x-limits and their frequency indices, as EEGLAB does."""
    bounds = _numeric_values(freqrange)
    if bounds.size >= 2:
        low, high = float(bounds[0]), float(bounds[1])
        step = float(np.nanmedian(np.diff(frequency_values))) if frequency_values.size > 1 else 0.0
        ceiling = float(nyquist) if nyquist is not None else float(np.nanmax(frequency_values)) + max(step, 0.0)
        _validate_freqrange([low, high], ceiling)
    else:
        low = LOPLOTHZ
        maxfreq = float(np.nanmax(requested_freqs)) if requested_freqs.size else float(np.nanmax(frequency_values))
        high = 5.0 * np.ceil(maxfreq / 5.0) if maxfreq % 5 != 0 else maxfreq * 1.1
    min_idx = int(np.argmin(np.abs(frequency_values - low)))
    max_idx = int(np.argmin(np.abs(frequency_values - high)))
    return low, high, min_idx, max_idx


def spectra_ylim(spectra: np.ndarray, min_idx: int, max_idx: int) -> tuple[float, float]:
    """Data range over the plotted band, expanded by 1/7 each side (EEGLAB convention)."""
    low_i, high_i = sorted((min_idx, max_idx))
    window = spectra[:, low_i : high_i + 1]
    if window.size == 0:
        return np.nan, np.nan
    y_low, y_high = float(np.nanmin(window)), float(np.nanmax(window))
    span = y_high - y_low
    return y_low - span / 7.0, y_high + span / 7.0


def _spectrum_figure(draw_maps):
    fig = plt.figure(figsize=_SPECTOPO_FIGSIZE, facecolor=icadefs().BACKCOLOR)
    if draw_maps:
        spec_ax = sbplot(3, 4, (5, 12), facecolor="white")
    else:
        spec_ax = fig.add_axes(DEFAULT_AXES_POSITION, facecolor="white")

    # MATLAB scales TickLength by the longer side of the axes.
    width, height = spec_ax.get_position().size * fig.get_size_inches()
    tick_length = _TICK_LENGTH_FRAC * max(width, height) * 72
    spec_ax.tick_params(direction="in", length=tick_length, labelsize=_AXES_FONTSIZE_L)
    spec_ax.xaxis.set_major_locator(MaxNLocator(nbins=12, steps=[1, 5, 10]))
    spec_ax.set_xlabel("Frequency (Hz)", fontsize=_AXES_FONTSIZE_L)
    spec_ax.set_ylabel(r"Log Power Spectral Density 10*log$_{10}$($\mu$V$^2$/Hz)", fontsize=_AXES_FONTSIZE_L)
    spec_ax.spines[["top", "right"]].set_visible(False)
    return fig, spec_ax


def _map_cells(count):
    axes = [sbplot(3, count, slot + 1) for slot in range(count)]
    # Save the grid cells before topoplot shrinks the axes to preserve equal aspect.
    return axes, [ax.get_position().bounds for ax in axes]


def _draw_map(ax, values, locs, options, label, fontsize):
    _, _, plotrad, _, _ = topoplot(values, locs, axes=ax, **options)
    if plotrad < 0.55:
        ax.set_xlim(-0.55, 0.55)
        ax.set_ylim(-plotrad, 0.58)
    else:
        ax.set_xlim(-plotrad, plotrad)
        ax.set_ylim(-plotrad, plotrad)
    ax.set_zorder(2)
    ax.set_title(label, fontweight="bold", fontsize=fontsize)


def _connect_map(fig, spec_ax, start, cell, color, linewidth):
    x, y, width, height = cell
    # spectopo.m offsets the endpoint in an overlay spanning the default axes height.
    offset = DEFAULT_AXES_POSITION[3] * min(width, height) / 2.5
    fig.add_artist(
        ConnectionPatch(
            xyA=start,
            coordsA=spec_ax.transData,
            xyB=(x + width / 2, y + height / 2 - offset),
            coordsB=fig.transFigure,
            color=color,
            linewidth=linewidth,
            zorder=1,
        )
    )


def _polarity_colorbar(fig, cell, options):
    x, y, width, height = cell
    cbar_ax = fig.add_axes([x + width + 0.02, y, 0.03, height])
    cmap = plt.get_cmap(options.get("colormap") or "turbo")
    colorbar = fig.colorbar(ScalarMappable(cmap=cmap, norm=Normalize(vmin=-1, vmax=1)), cax=cbar_ax)
    colorbar.set_ticks([-0.8, 0, 0.8])
    colorbar.set_ticklabels(["-", "", "+"])
    colorbar.ax.tick_params(length=0, labelsize=_CBAR_FONTSIZE)


def _draw_maps_row(
    fig: Any,
    spec_ax: Any,
    scalp_values: list[np.ndarray],
    scalp_labels: list[str],
    locs: list,
    requested_freqs: np.ndarray | None,
    frequency_values: np.ndarray,
    spectra: np.ndarray,
    topoplot_options: dict[str, Any] | None,
) -> None:
    """Draw the top row of scalp maps, the polarity colorbar, and the vertical
    frequency markers plus leader lines to each map.

    Each map is scaled independently (``maplimits='absmax'``), so the shared
    colorbar is polarity-only (``+``/``-``), not a common data scale."""
    map_axes, cells = _map_cells(len(scalp_values))
    plot_options = {"electrodes": "off", "maplimits": "absmax", **(topoplot_options or {})}
    for ax, values, label in zip(map_axes, scalp_values, scalp_labels):
        _draw_map(ax, values, locs, plot_options, label, _AXES_FONTSIZE_L)
    _polarity_colorbar(fig, cells[-1], plot_options)

    for cell, freq in zip(cells, requested_freqs):
        freq_index = int(np.argmin(np.abs(frequency_values - freq)))
        column = spectra[:, freq_index]
        y_low, y_high = float(np.nanmin(column)), float(np.nanmax(column))
        spec_ax.plot([freq, freq], [y_low, y_high], color="k", linewidth=2.0, zorder=5)
        _connect_map(fig, spec_ax, (freq, y_high), cell, "k", 0.5)


def _scalp_maps(
    spectra: np.ndarray,
    frequency_values: np.ndarray,
    requested_freqs: np.ndarray,
) -> tuple[list[np.ndarray], list[str]]:
    maps = []
    labels = []
    last = requested_freqs.size - 1
    for index, freq in enumerate(requested_freqs):
        freq_index = int(np.argmin(np.abs(frequency_values - freq)))
        # EEGLAB maps the mean-removed power across channels so the map shows
        # spatial deviation rather than the overall level.
        column = spectra[:, freq_index]
        maps.append(column - np.nanmean(column))
        labels.append(f"{freq:.1f} Hz" if index == last else f"{freq:.1f}")
    return maps, labels


def _numeric_values(value: Any) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=float)
    if isinstance(value, np.ndarray):
        return value.astype(float).ravel()
    if isinstance(value, (list, tuple)):
        return np.asarray(value, dtype=float).ravel()
    if value == "":
        return np.asarray([], dtype=float)
    return np.asarray([value], dtype=float)


# EEGLAB spectopo top-contributing-component trace/leader colors (``colrs``).
_ICA_TRACE_COLORS = ["r", "b", "g", "m", "c"]


def _select_component_maps(comp_spectra, component_numbers, freq_index, nicamaps, icamaps):
    """Return row indices of the components to map: explicit ``icamaps`` or the
    ``nicamaps`` components with the most power at the marker frequency (EEGLAB)."""
    explicit = _numeric_values(icamaps).astype(int)
    if explicit.size:
        lookup = {int(number): row for row, number in enumerate(component_numbers)}
        return np.array([lookup[n] for n in explicit if n in lookup], dtype=int)
    order = np.argsort(comp_spectra[:, freq_index])[::-1]  # highest power first
    count = int(nicamaps) if nicamaps else 5
    return order[: min(count, comp_spectra.shape[0])]


def _closestplot_slots(marker_x, slot_x):
    """Assign maps to slot positions like EEGLAB spectopo's ``closestplot``: taking
    maps in priority order (composite first, then components by descending power),
    each claims the unused slot whose left edge is nearest the marker, so the
    composite sits over it. Returns ``realpos`` where ``realpos[i]`` is the slot
    index for the i-th map."""
    used = [False] * len(slot_x)
    realpos = []
    for _ in slot_x:
        best = min((i for i in range(len(slot_x)) if not used[i]), key=lambda i: abs(slot_x[i] - marker_x))
        used[best] = True
        realpos.append(best)
    return realpos


def _enable_trace_identification(fig, trace_labels):
    """Print each trace's channel/component index when it is clicked, matching EEGLAB
    spectopo's per-trace ``ButtonDownFcn``. Fires only on interactive backends; in
    headless (``Agg``) renders no pick events occur, so this is a harmless no-op."""
    for line in trace_labels:
        line.set_picker(True)
        line.set_pickradius(5)

    def _on_pick(event):
        label = trace_labels.get(event.artist)
        if label is not None:
            print(label)

    fig.canvas.mpl_connect("pick_event", _on_pick)


def plot_component_spectra(
    comp_spectra: np.ndarray,
    frequency_values: np.ndarray,
    *,
    component_numbers: np.ndarray,
    icawinv: np.ndarray,
    chanlocs: Any,
    channel_spectra: np.ndarray,
    channel_chanlocs: Any = None,
    freq: Any,
    freqrange: Any = None,
    limits: Any = None,
    nicamaps: int = 5,
    icamaps: Any = None,
    topoplot_options: dict[str, Any] | None = None,
    title: str = "",
):
    """Plot component power spectra like EEGLAB ``spectopo`` component mode.

    Draws the bold black data RMS-power curve, thin traces for every component,
    colored traces for the top-``nicamaps`` components at ``freq``, a vertical
    marker at ``freq``, and a top row of scalp maps (the composite power-at-freq
    map plus each mapped component's scalp projection), joined to the marker by
    colored leader lines.
    """
    x_lim, y_lim, c_lim = _parse_limits(limits)
    freqs_req = np.sort(_numeric_values(freq))  # EEGLAB sorts g.freq before taking the first
    f0 = float(freqs_req[0]) if freqs_req.size else float(frequency_values[len(frequency_values) // 2])
    fidx = int(np.argmin(np.abs(frequency_values - f0)))
    ncomp = comp_spectra.shape[0]
    component_numbers = np.asarray(component_numbers, dtype=int)
    icawinv = np.asarray(icawinv, dtype=float)

    # Black curve: RMS power across channels (linear), back to dB (EEGLAB eegspecdBtoplot).
    chan_linear = 10.0 ** (np.asarray(channel_spectra, dtype=float) / 10.0)
    data_rms = 10.0 * np.log10(np.sqrt(np.nanmean(chan_linear**2, axis=0)))

    sel = _select_component_maps(comp_spectra, component_numbers, fidx, nicamaps, icamaps)
    comp_locs = chanlocs_as_list(chanlocs)
    composite_locs = chanlocs_as_list(channel_chanlocs) if channel_chanlocs is not None else comp_locs

    draw_maps = _locations_usable(comp_locs)
    fig, spec_ax = _spectrum_figure(draw_maps)
    trace_labels = {}
    selected = {int(row) for row in sel}
    for row in range(ncomp):
        if row in selected:
            continue  # selected components are drawn bold below; EEGLAB plots only the others thin
        (line,) = spec_ax.plot(
            frequency_values, comp_spectra[row], color=_TRACE_COLORS[(row + 1) % len(_TRACE_COLORS)], linewidth=0.75
        )
        trace_labels[line] = f"Component {int(component_numbers[row])}"
    for order, row in enumerate(sel):
        (line,) = spec_ax.plot(
            frequency_values, comp_spectra[row], color=_ICA_TRACE_COLORS[order % 5], linewidth=1.75, zorder=4
        )
        trace_labels[line] = f"Component {int(component_numbers[row])}"
    spec_ax.plot(frequency_values, data_rms, color="k", linewidth=2.5, zorder=6)
    _enable_trace_identification(fig, trace_labels)

    effective_freqrange = _effective_freqrange(freqrange, x_lim)
    low, high, min_idx, max_idx = frequency_window(frequency_values, freqs_req, effective_freqrange)
    if _numeric_values(effective_freqrange).size < 2:
        if x_lim[0] is not None:
            low = x_lim[0]
            min_idx = int(np.argmin(np.abs(frequency_values - low)))
        if x_lim[1] is not None:
            high = x_lim[1]
            max_idx = int(np.argmin(np.abs(frequency_values - high)))
    spec_ax.set_xlim(low, high)
    stacked = np.vstack([comp_spectra, data_rms[None, :]])
    y_low, y_high = _resolved_ylim(stacked, min_idx, max_idx, y_lim)
    if np.isfinite(y_low) and np.isfinite(y_high) and y_high > y_low:
        spec_ax.set_ylim(y_low, y_high)

    marker_lo = float(min(np.nanmin(comp_spectra[:, fidx]), data_rms[fidx]))
    marker_hi = float(max(np.nanmax(comp_spectra[:, fidx]), data_rms[fidx]))
    spec_ax.plot([f0, f0], [marker_lo, marker_hi], color="k", linewidth=2.5, zorder=7)

    # Maps: composite power-at-freq map (mean-removed across channels), then each mapped component.
    composite = np.asarray(channel_spectra, dtype=float)[:, fidx]
    composite = composite - np.nanmean(composite)
    map_specs = [(composite, f"{f0:.1f} Hz", "k", data_rms[fidx], 2.5, composite_locs)]
    for order, row in enumerate(sel):
        number = int(component_numbers[row])
        map_specs.append(
            (
                # EEGLAB spectopo plots the squared projection icawinv(:,n).^2 (power magnitude,
                # always non-negative) for component maps, not the signed scalp map.
                icawinv[:, number - 1] ** 2,
                f"{number}",
                _ICA_TRACE_COLORS[order % 5],
                float(comp_spectra[row, fidx]),
                0.75,
                comp_locs,
            )
        )

    if draw_maps:
        head_axes, cells = _map_cells(len(map_specs))
        spec_pos = spec_ax.get_position()
        marker_x = spec_pos.x0 + spec_pos.width * (f0 - low) / (high - low)
        realpos = _closestplot_slots(marker_x, [cell[0] for cell in cells])
        # EEGLAB raises the composite map above the component projections.
        slot = realpos[0]
        x, y, width, height = cells[slot]
        cells[slot] = (x, y + 0.04, width, height)
        head_axes[slot].set_position(cells[slot])
        map_options = _merge_clim_options(topoplot_options, c_lim)
        plot_options = {"electrodes": "off", "maplimits": "absmax", **(map_options or {})}
        for index, (values, label, colr, yval, lw, map_locs) in enumerate(map_specs):
            slot = realpos[index]
            fontsize = _AXES_FONTSIZE_L if index == 0 else _COMP_TITLE_FONTSIZE
            _draw_map(head_axes[slot], values, map_locs, plot_options, label, fontsize)
            _connect_map(fig, spec_ax, (f0, yval), cells[slot], colr, lw)
        _polarity_colorbar(fig, cells[-1], plot_options)

    if title:
        fig.suptitle(title, fontsize=12)
    return fig


__all__ = ["compute_spectra", "plot_component_spectra", "plot_spectra", "spectopo"]
