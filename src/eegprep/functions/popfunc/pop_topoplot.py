"""EEGLAB-style wrapper for 2-D scalp maps."""

from __future__ import annotations

import math
import re
from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.miscfunc.misc import round_mat
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import is_on as _is_on
from eegprep.functions.popfunc._pop_utils import parse_key_value_args, parse_numeric_sequence
from eegprep.functions.popfunc.plot_utils import component_map_data, show_figures
from eegprep.functions.popfunc.plot_utils import component_maps as ica_component_maps
from eegprep.functions.popfunc.plot_utils import history_command as plot_history_command
from eegprep.functions.sigprocfunc.axcopy import axcopy
from eegprep.functions.sigprocfunc.cbar import cbar
from eegprep.functions.sigprocfunc.icadefs import icadefs
from eegprep.functions.sigprocfunc.topoplot import topoplot

# EEGLAB pop_topoplot.m line 465 resizes the axcopy window to [560 420] pixels (100 dpi).
_ENLARGED_MAP_SIZE = (5.6, 4.2)
# pop_topoplot.m line 229 uses SIZEBOX = 150 pixels per cell at 100 dpi.
_SIZEBOX_INCHES = 1.5
# MATLAB subplot insets take 24% of the horizontal step and 28% of the vertical step.
_MATLAB_SUBPLOT_GRID = {
    "left": 0.13,
    "right": 0.905,
    "bottom": 0.11,
    "top": 0.925,
    "wspace": 0.24 / 0.76,
    "hspace": 0.28 / 0.72,
}


def pop_topoplot(
    EEG: dict[str, Any] | None = None,
    typeplot: int = 1,
    items: Any = None,
    topotitle: str | None = None,
    rowcols: Any = None,
    plotdip: Any = 0,
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    plot: str | bool = "on",
    return_com: bool = False,
    **kwargs: Any,
):
    """Plot EEGLAB-style 2-D scalp maps for ERP latencies or ICA components.

    Args:
        EEG: EEGLAB-style EEG dictionary.
        typeplot: ``1`` for channel ERP latency maps, ``0`` for component maps.
        items: Latencies in ms when ``typeplot=1`` or 1-based component
            indices when ``typeplot=0``. Negative component indices invert map
            polarity and ``NaN`` leaves a blank subplot.
        topotitle: Figure title.
        rowcols: Optional ``[rows, columns]`` layout. Empty uses EEGLAB's
            near-square page geometry.
        plotdip: Accepted for EEGLAB signature compatibility; DIPFIT overlays
            are deferred to the Phase 4 headplot/DIPFIT integration.
        gui: Force or suppress the EEGLAB-like input dialog.
        renderer: Optional dialog renderer for tests.
        plot: ``'off'`` builds and returns the figures without opening a window.
        return_com: Return ``(figures, command)`` when true.
        **kwargs: Additional ``topoplot`` options such as ``electrodes``,
            ``colorbar`` and ``maplimits``.
    """
    if EEG is None:
        return ([], "") if return_com else []

    typeplot = int(typeplot)
    if gui is None:
        gui = items is None
    if typeplot not in {0, 1}:
        raise ValueError("typeplot must be 1 for ERP maps or 0 for component maps")
    _validate_topoplot_inputs(EEG, typeplot)
    if gui:
        result = _run_gui(EEG, typeplot=typeplot, renderer=renderer)
        if result is None:
            return ([], "") if return_com else []
        items = result["items"]
        topotitle = result["topotitle"]
        rowcols = result["rowcols"]
        plotdip = result["plotdip"]
        kwargs = {**kwargs, **result["options"]}
    elif items is None:
        raise ValueError("items must be provided when gui=False")

    option_args = args
    if plotdip is not None and not _is_plotdip_value(plotdip):
        option_args = (plotdip, *args)
        plotdip = 0
    options = parse_key_value_args(option_args, kwargs, lowercase_kwargs=True)
    options = _normalise_topoplot_options(EEG, options)
    channel_matrix = _channel_matrix(EEG)
    items_array = _parse_numeric_sequence(items)
    if items_array.size == 0:
        raise ValueError("Nothing to plot; provide at least one latency or component index")
    rowcols_array = _normalise_rowcols(rowcols, len(items_array))
    topotitle = str(EEG.get("setname") or "") if topotitle is None else str(topotitle)

    if typeplot == 1:
        maps, labels = _erp_maps(EEG, items_array)
        plot_chanlocs = chanlocs_as_list(EEG.get("chanlocs", []))
    elif typeplot == 0:
        if channel_matrix is None:
            maps, labels, plot_chanlocs = _component_maps(EEG, items_array)
        else:
            maps, labels = _component_maps_without_locations(EEG, items_array)
            plot_chanlocs = []
    else:
        raise ValueError("typeplot must be 1 for ERP maps or 0 for component maps")

    # EEGLAB scaling: ERP maps share one symmetric absmax scale; component maps each use their own.
    plot_options = dict(options)
    plot_options.setdefault("maplimits", _default_maplimits(maps) if typeplot == 1 else "absmax")
    figures = _plot_map_pages(
        maps,
        labels,
        plot_chanlocs,
        topotitle=topotitle,
        rowcols=rowcols_array,
        options=plot_options,
        component=typeplot == 0,
        channel_matrix=channel_matrix,
    )
    command = _history_command(typeplot, items_array, topotitle, rowcols_array, int(bool(plotdip)), options)

    # EEGLAB displays the figure whether called from the GUI or the command line.
    show_figures(figures, plot=plot)
    return (figures, command) if return_com else figures


def pop_topoplot_dialog_spec(EEG: dict[str, Any], *, typeplot: int = 1) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_topoplot``."""
    title = (
        "Plot ERP scalp maps in 2-D -- pop_topoplot()"
        if int(typeplot)
        else "Plot component scalp maps in 2-D -- pop_topoplot()"
    )
    if int(typeplot):
        first_label = "Plotting ERP scalp maps at these latencies"
        range_label = (
            f"(range: {int(round_mat(float(EEG.get('xmin', 0)) * 1000))} to "
            f"{int(round_mat(float(EEG.get('xmax', 0)) * 1000))} ms, NaN -> empty):"
        )
        item_value = ""
    else:
        first_label = "Component numbers"
        range_label = "(negate index to invert component polarity; NaN -> empty subplot; Ex: -1 NaN 3)"
        n_components = np.asarray(EEG.get("icaweights", [])).shape[0]
        item_value = f"1:{n_components}" if n_components else ""

    controls = [
        ControlSpec("text", first_label),
        ControlSpec("edit", tag="items", value=item_value),
        ControlSpec("text", range_label),
        ControlSpec("spacer"),
        ControlSpec("text", "Plot title"),
        ControlSpec("edit", tag="topotitle", value=str(EEG.get("setname") or "")),
        ControlSpec("text", "Plot geometry (rows,col.); [] -> near square"),
        ControlSpec("edit", tag="rowcols", value="[]"),
    ]
    if not int(typeplot):
        # The dipole row is text + checkbox + one filler cell (EEGLAB uigeom [1.55 0.2 0.8]);
        # the standalone spacer before the options edit is added by the shared block below.
        controls.extend(
            [
                ControlSpec("text", "Plot associated dipole(s) (if present)"),
                ControlSpec("checkbox", tag="plotdip", value=False),
                ControlSpec("spacer"),
            ]
        )
    controls.extend(
        [
            ControlSpec("spacer"),
            ControlSpec(
                "text",
                f"-> Additional topoplot(){' (and dipole)' if not int(typeplot) else ''} options (see Help)",
            ),
            ControlSpec("edit", tag="options", value=_default_options_text(EEG)),
        ]
    )
    geometry: tuple[Any, ...] = (
        (1.5, 1),
        (1,),
        (1,),
        (1.5, 1),
        (1.5, 1),
        (1.55, 0.2, 0.8),
        (1,),
        (1,),
        (1,),
    )
    if int(typeplot):
        geometry = geometry[:5] + geometry[6:]
    return DialogSpec(
        title=title,
        controls=tuple(controls),
        geometry=geometry,
        function_name="pop_topoplot",
        eeglab_source="functions/popfunc/pop_topoplot.m",
        help_text="pophelp('pop_topoplot')",
        layout="supergui",
    )


def plot_channel_locations(EEG: dict[str, Any], *, mode: str = "labels", return_com: bool = False):
    """Plot channel locations by name or by number, matching EEGLAB menu actions.

    The returned command is valid ``eegprep-console`` Python, matching the
    Python-callable history shape used by ``pop_topoplot``.
    """
    chanlocs = chanlocs_as_list(EEG.get("chanlocs", []))
    if not chanlocs:
        raise ValueError("cannot plot topography without channel location file")
    if mode not in {"labels", "numbers"}:
        raise ValueError("mode must be 'labels' or 'numbers'")
    electrodes = "numpoint" if mode == "numbers" else "labelpoint"
    fig, *_ = topoplot([], chanlocs, style="blank", electrodes=electrodes, title="Channel locations")
    command = f"topoplot([], EEG['chanlocs'], style='blank', electrodes={electrodes!r})"

    # topoplot() owns and displays this standalone figure; no extra show here.
    return (fig, command) if return_com else fig


def _run_gui(EEG: dict[str, Any], *, typeplot: int, renderer: Any | None = None) -> dict[str, Any] | None:
    spec = pop_topoplot_dialog_spec(EEG, typeplot=typeplot)
    result = inputgui(spec, renderer=renderer)
    if not result:
        return None
    options_text = str(result.get("options", "") or "")
    return {
        "items": _parse_items_text(str(result.get("items", "") or "")),
        "topotitle": str(result.get("topotitle", "") or ""),
        "rowcols": _parse_rowcols_text(str(result.get("rowcols", "") or "")),
        "plotdip": bool(result.get("plotdip", False)),
        "options": _parse_options_text(options_text),
    }


def _plot_map_pages(
    maps: list[np.ndarray | None],
    labels: list[str],
    chanlocs: list[dict[str, Any]],
    *,
    topotitle: str,
    rowcols: tuple[int, int],
    options: dict[str, Any],
    component: bool = False,
    channel_matrix: np.ndarray | None = None,
) -> list[Any]:
    single = len(maps) == 1
    rows, cols = (1, 1) if single else rowcols
    figsize = _ENLARGED_MAP_SIZE if single else (cols * _SIZEBOX_INCHES, rows * _SIZEBOX_INCHES)
    per_page = rows * cols
    figures = []
    colorbar = _is_on(options.pop("colorbar", "on"))
    maplimits = options.pop("maplimits", None)
    for page_start in range(0, len(maps), per_page):
        page_maps = maps[page_start : page_start + per_page]
        page_labels = labels[page_start : page_start + per_page]
        fig, axes = plt.subplots(rows, cols, squeeze=False, figsize=figsize, gridspec_kw=_MATLAB_SUBPLOT_GRID)
        fig.set_facecolor(icadefs().BACKCOLOR)
        colorbar_image = None
        redraws = {}
        for ax, values, label in zip(axes.ravel(), page_maps, page_labels):
            if values is None:
                ax.axis("off")
                continue
            draw = partial(
                _draw_map,
                component=component,
                values=values,
                label=label,
                chanlocs=chanlocs,
                channel_matrix=channel_matrix,
                maplimits=maplimits,
                options=options,
            )
            draw(ax)
            redraws[ax] = draw
            if ax.images:
                colorbar_image = ax.images[-1]
        for ax in axes.ravel()[len(page_maps) :]:
            ax.axis("off")
        # EEGLAB prints the figure title at the bottom (textsc at y=0.05), not the top.
        if topotitle:
            fig.text(0.5, 0.05, topotitle, ha="center", va="center", fontweight="bold")
        if colorbar and colorbar_image is not None:
            _add_map_colorbar(
                axes.ravel()[len(page_maps) - 1],
                colorbar_image,
                single=single,
                component=component,
                maplimits=maplimits,
            )
        axcopy(fig, redraws, figsize=_ENLARGED_MAP_SIZE)
        figures.append(fig)
    return figures


def _draw_map(
    ax: Any,
    *,
    component: bool,
    values: np.ndarray,
    label: str,
    chanlocs: list[dict[str, Any]],
    channel_matrix: np.ndarray | None,
    maplimits: Any,
    options: dict[str, Any],
) -> None:
    # pop_topoplot owns the colorbar so it can label component maps by polarity.
    if channel_matrix is None:
        topoplot(values, chanlocs, axes=ax, colorbar=False, maplimits=maplimits, **options)
    else:
        _plot_channel_grid(ax, values, channel_matrix, maplimits=maplimits, options=options)
    ax.set_title(label, fontweight="bold", fontsize=icadefs().AXES_FONTSIZE_L if component else 10)


def _add_map_colorbar(
    anchor: Any,
    image: Any,
    *,
    single: bool,
    component: bool,
    maplimits: Any,
) -> None:
    """Place the color strip beside the final grid cell used on this page."""
    limits = _numeric_maplimits(maplimits) or image.get_clim()
    plt.sca(anchor)
    # cbar reads the axes position. Use the full subplot cell before equal aspect squares the map.
    aspect = anchor.get_aspect()
    anchor.set_aspect("auto")
    bar = cbar("vert", 0, limits, cmap=image.get_cmap())
    anchor.set_aspect(aspect)
    if single:
        x, y, width, height = bar.get_position(original=True).bounds
        bar.set_position([x - 0.05, y + 0.13, 0.7 * width, height - 0.26])
    low, high = limits
    if component and low < 0 < high:
        bar.set_yticks([0.0, -low / (high - low), 1.0], ["-", "0", "+"])
        # Keep the polarity labels inside a full 300 px wide component page.
        bar.tick_params(direction="in", pad=0.5, labelsize=icadefs().AXES_FONTSIZE_L + 2)


def _numeric_maplimits(maplimits: Any) -> tuple[float, float] | None:
    if isinstance(maplimits, str) or maplimits is None:
        return None
    values = np.asarray(maplimits, dtype=float).ravel()
    if values.size < 2 or not np.all(np.isfinite(values[:2])):
        return None
    return float(values[0]), float(values[1])


def _erp_maps(EEG: dict[str, Any], latencies_ms: np.ndarray) -> tuple[list[np.ndarray | None], list[str]]:
    data = np.asarray(EEG.get("data"))
    if data.ndim == 2:
        data = data[:, :, np.newaxis]
    if data.ndim != 3:
        raise ValueError("EEG.data must be a 2-D or 3-D channel-major array")
    positions = _latency_positions(EEG, latencies_ms)
    maps = []
    labels = []
    for latency, position in zip(latencies_ms, positions):
        if np.isnan(latency):
            maps.append(None)
            labels.append("")
            continue
        maps.append(np.nanmean(data[:, position, :], axis=1))
        labels.append(f"{int(round_mat(float(latency)))} ms")
    return maps, labels


def _component_maps(
    EEG: dict[str, Any], components: np.ndarray
) -> tuple[list[np.ndarray | None], list[str], list[dict[str, Any]]]:
    _require_chanlocs(EEG)
    _require_ica(EEG)
    icawinv, chanlocs = component_map_data(EEG)
    maps = []
    labels = []
    for component in components:
        if np.isnan(component):
            maps.append(None)
            labels.append("")
            continue
        index = int(abs(component))
        if index < 1 or index > icawinv.shape[1]:
            raise ValueError(f"component index {index} is outside available ICA components")
        values = icawinv[:, index - 1]
        maps.append(-values if component < 0 else values)
        # EEGLAB titles inverted-polarity maps with the negative component index.
        labels.append(f"IC {int(component)}")
    return maps, labels, chanlocs


def _component_maps_without_locations(
    EEG: dict[str, Any], components: np.ndarray
) -> tuple[list[np.ndarray | None], list[str]]:
    icawinv = ica_component_maps(EEG)
    maps = []
    labels = []
    for component in components:
        if np.isnan(component):
            maps.append(None)
            labels.append("")
            continue
        index = int(abs(component))
        if index < 1 or index > icawinv.shape[1]:
            raise ValueError(f"component index {index} is outside available ICA components")
        values = icawinv[:, index - 1]
        maps.append(-values if component < 0 else values)
        labels.append(f"IC {int(component)}")
    return maps, labels


def _plot_channel_grid(
    ax: Any,
    values: np.ndarray,
    channel_matrix: np.ndarray,
    *,
    maplimits: Any,
    options: dict[str, Any],
) -> None:
    flat_values = np.asarray(values, dtype=float).reshape(-1)
    grid_values = np.full(channel_matrix.shape, np.nan, dtype=float)
    nonzero = channel_matrix != 0
    indices = np.abs(channel_matrix[nonzero]) - 1
    if indices.size and np.max(indices) >= flat_values.size:
        raise ValueError("EEG.chanmatrix references channels unavailable in the plotted map")
    grid_values[nonzero] = flat_values[indices] * np.sign(channel_matrix[nonzero])
    low, high = _grid_maplimits(grid_values, maplimits)
    colormap = plt.get_cmap(options.get("colormap") or "turbo").copy()
    colormap.set_bad("white" if _is_on(options.get("whitebk", "off")) else ax.figure.get_facecolor())
    ax.imshow(
        np.ma.masked_invalid(grid_values),
        cmap=colormap,
        vmin=low,
        vmax=high,
        origin="upper",
        interpolation="nearest",
        aspect="equal",
    )
    ax.set_xticks([])
    ax.set_yticks([])


def _grid_maplimits(values: np.ndarray, maplimits: Any) -> tuple[float, float]:
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return -1.0, 1.0
    numeric = _numeric_maplimits(maplimits)
    if numeric is not None:
        return numeric
    setting = str(maplimits or "absmax").lower()
    if setting == "absmax":
        limit = float(np.max(np.abs(finite)))
        return (-limit, limit) if limit else (-1.0, 1.0)
    if setting in {"maxmin", "minmax"}:
        low, high = float(np.min(finite)), float(np.max(finite))
        return (low, high) if high > low else (low - 1.0, high + 1.0)
    raise ValueError("topoplot maplimits must be 'absmax', 'maxmin', or [min max]")


def _latency_positions(EEG: dict[str, Any], latencies_ms: np.ndarray) -> np.ndarray:
    pnts = int(EEG.get("pnts", 0))
    xmin = float(EEG.get("xmin", 0))
    xmax = float(EEG.get("xmax", xmin))
    if pnts <= 0:
        raise ValueError("EEG.pnts must be positive")
    positions = np.zeros_like(latencies_ms, dtype=int)
    finite = np.isfinite(latencies_ms)
    invalid = ~finite & ~np.isnan(latencies_ms)
    if np.any(invalid):
        raise ValueError("requested latency is outside the epoch time range")
    if xmax == xmin and np.any(finite):
        raise ValueError("requested latency is outside the epoch time range")
    if xmax != xmin and np.any(finite):
        positions[finite] = round_mat(((latencies_ms[finite] / 1000.0) - xmin) / (xmax - xmin) * (pnts - 1)).astype(int)
    valid = np.isnan(latencies_ms) | ((positions >= 0) & (positions < pnts))
    if not np.all(valid):
        raise ValueError("requested latency is outside the epoch time range")
    positions[np.isnan(latencies_ms)] = 0
    return positions


def _normalise_topoplot_options(EEG: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    normalised = {str(key).lower(): value for key, value in options.items()}
    normalised.setdefault("electrodes", "off" if int(EEG.get("nbchan", 0) or 0) > 64 else "on")
    return normalised


def _default_options_text(EEG: dict[str, Any]) -> str:
    return "'electrodes', 'off'" if int(EEG.get("nbchan", 0) or 0) > 64 else "'electrodes', 'on'"


def _default_maplimits(maps: list[np.ndarray | None]) -> list[float]:
    finite_maps = [np.asarray(values).ravel() for values in maps if values is not None]
    if not finite_maps:
        return [-1.0, 1.0]
    finite_values = np.concatenate(finite_maps)
    finite_values = finite_values[np.isfinite(finite_values)]
    if finite_values.size == 0:
        return [-1.0, 1.0]
    limit = float(np.max(np.abs(finite_values)))
    return [-limit, limit] if limit else [-1.0, 1.0]


def _normalise_rowcols(rowcols: Any, count: int) -> tuple[int, int]:
    values = _parse_numeric_sequence(rowcols)
    if values.size == 0 or int(values[0]) == 0:
        cols = int(math.ceil(math.sqrt(count)))
        rows = int(math.ceil(count / cols))
        return rows, cols
    if values.size != 2:
        raise ValueError("rowcols must be [] or [rows, columns]")
    rows, cols = int(values[0]), int(values[1])
    if rows < 1 or cols < 1:
        raise ValueError("rowcols values must be positive")
    return rows, cols


def _parse_items_text(text: str) -> list[float]:
    stripped = re.sub(r"\s*:\s*", ":", text.strip().strip("[]"))
    return parse_numeric_sequence(stripped, dtype=float)


def _parse_rowcols_text(text: str) -> list[float]:
    return _parse_numeric_sequence(text).tolist()


def _parse_numeric_sequence(value: Any) -> np.ndarray:
    return np.asarray(parse_numeric_sequence(value, dtype=float), dtype=float)


_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class _MatlabCell(list):
    """A ``{...}`` value. MATLAB cannot concatenate one into ``[]``."""


def _parse_options_text(text: str) -> dict[str, Any]:
    source = str(text).strip()
    if not source:
        return {}
    values = _OptionCursor(source).read_top()
    if len(values) % 2:
        raise _options_error(source)
    options = {}
    for index in range(0, len(values), 2):
        key = values[index]
        if not isinstance(key, str) or key == "":
            raise _options_error(source)
        options[key.lower()] = values[index + 1]
    return options


def _options_error(text: str) -> ValueError:
    return ValueError(
        "pop_topoplot: additional topoplot() options could not be parsed. "
        f"Got {text!r}. "
        "Write comma-separated pairs such as 'electrodes', 'off', 'plotchans', [1 2 3]."
    )


class _OptionCursor:
    def __init__(self, source: str) -> None:
        self.source = source
        self.text = source
        self.n = len(source)
        self.i = 0

    def read_top(self) -> list[Any]:
        values = self._read_sequence(None, concatenate=False)
        if self.i < self.n:
            raise _options_error(self.source)
        return values

    def _read_sequence(self, closing: str | None, *, concatenate: bool) -> list[Any]:
        rows: list[list[Any]] = [[]]
        need_value = True
        seen = False
        while True:
            self._skip_ws()
            if self.i >= self.n:
                if closing is None and not (need_value and seen):
                    return self._finish(rows)
                raise _options_error(self.source)
            char = self.text[self.i]
            if char == "%":
                raise _options_error(self.source)
            if closing is not None and char == closing:
                if need_value and seen:
                    raise _options_error(self.source)
                self.i += 1
                return self._finish(rows)
            if closing is None and char in "]}":
                raise _options_error(self.source)
            if char == ",":
                if need_value:
                    raise _options_error(self.source)
                self.i += 1
                self._skip_ws()
                at_end = self.i >= self.n or (closing is not None and self.text[self.i] == closing)
                if not at_end:
                    need_value = True
                continue
            if char == ";":
                if closing is None or need_value:
                    raise _options_error(self.source)
                rows.append([])
                self.i += 1
                need_value = True
                continue
            value = self._parse_value()
            self._store(rows[-1], value, concatenate)
            need_value = False
            seen = True

    def _parse_value(self) -> Any:
        self._skip_ws()
        if self.i >= self.n:
            raise _options_error(self.source)
        char = self.text[self.i]
        if char in "'\"":
            return self._parse_string(char)
        if char == "[":
            self.i += 1
            return self._read_sequence("]", concatenate=True)
        if char == "{":
            self.i += 1
            return _MatlabCell(self._read_sequence("}", concatenate=False))
        if char == "%":
            raise _options_error(self.source)
        return self._parse_atom()

    def _parse_string(self, quote: str) -> str:
        self.i += 1
        chars: list[str] = []
        while self.i < self.n:
            char = self.text[self.i]
            if char == quote:
                if self.i + 1 < self.n and self.text[self.i + 1] == quote:
                    chars.append(quote)
                    self.i += 2
                    continue
                self.i += 1
                return "".join(chars)
            chars.append(char)
            self.i += 1
        raise _options_error(self.source)

    def _parse_atom(self) -> Any:
        start = self.i
        while self.i < self.n and self.text[self.i] not in ",;[]{}'\" \t\r\n":
            self.i += 1
        token = self.text[start : self.i]
        if not token:
            raise _options_error(self.source)
        if ":" in token:
            try:
                return parse_numeric_sequence(token, dtype=float)
            except (TypeError, ValueError):
                raise _options_error(self.source) from None
        try:
            return float(token)
        except ValueError:
            pass
        if _IDENTIFIER.fullmatch(token):
            return token
        raise _options_error(self.source)

    def _store(self, row: list[Any], value: Any, concatenate: bool) -> None:
        if isinstance(value, _MatlabCell):
            if concatenate:
                raise _options_error(self.source)
            value = list(value)
        if concatenate and isinstance(value, list):
            if not value:
                return
            if any(isinstance(item, list) for item in value):
                raise _options_error(self.source)
            if all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
                row.extend(value)
                return
        row.append(value)

    def _finish(self, rows: list[list[Any]]) -> list[Any]:
        if len(rows) > 1 and not rows[-1]:
            rows = rows[:-1]
        if not any(rows):
            return []
        if len(rows) == 1:
            return rows[0]
        if all(len(row) == 1 for row in rows):
            return [row[0] for row in rows]
        width = len(rows[0])
        if any(len(row) != width for row in rows):
            raise _options_error(self.source)
        return rows

    def _skip_ws(self) -> None:
        while self.i < self.n and self.text[self.i].isspace():
            self.i += 1


def _require_chanlocs(EEG: dict[str, Any]) -> None:
    if not chanlocs_as_list(EEG.get("chanlocs", [])):
        raise ValueError("cannot plot topography without channel location file")


def _require_ica(EEG: dict[str, Any]) -> None:
    icawinv = EEG.get("icawinv", [])
    if icawinv is None or np.asarray(icawinv).size == 0:
        raise ValueError("no ICA data for this set, first run ICA")


def _validate_topoplot_inputs(EEG: dict[str, Any], typeplot: int) -> None:
    channel_matrix = _channel_matrix(EEG)
    if channel_matrix is None:
        _require_chanlocs(EEG)
    if typeplot == 0:
        _require_ica(EEG)


def _channel_matrix(EEG: dict[str, Any]) -> np.ndarray | None:
    if "chanmatrix" not in EEG:
        return None
    matrix = np.asarray(EEG.get("chanmatrix"), dtype=float)
    if matrix.size == 0:
        raise ValueError("EEG.chanmatrix is empty")
    if matrix.ndim != 2 or not np.all(np.isfinite(matrix)) or not np.all(matrix == np.trunc(matrix)):
        raise ValueError("EEG.chanmatrix must be a finite 2-D matrix of channel indices")
    matrix = matrix.astype(int)
    channel_count = int(EEG.get("nbchan", np.asarray(EEG.get("data")).shape[0]) or 0)
    if np.max(np.abs(matrix), initial=0) > channel_count:
        raise ValueError(f"EEG.chanmatrix indices must be within -{channel_count}..{channel_count}")
    return matrix


def _is_plotdip_value(value: Any) -> bool:
    return value is None or isinstance(value, (bool, int, float, np.integer, np.floating))


def _history_command(
    typeplot: int,
    items: np.ndarray,
    topotitle: str,
    rowcols: tuple[int, int],
    plotdip: int,
    options: dict[str, Any],
) -> str:
    kwargs = {
        "typeplot": int(typeplot),
        "items": items,
        "topotitle": topotitle,
        "rowcols": list(rowcols),
        "plotdip": int(plotdip),
    }
    kwargs.update(options)
    return plot_history_command("pop_topoplot", **kwargs)


__all__ = ["plot_channel_locations", "pop_topoplot", "pop_topoplot_dialog_spec"]
