"""Shared reading, grouping, statistics, and plotting for STUDY measures."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import logging
from typing import Any

from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter
import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args
from eegprep.functions.sigprocfunc.topoplot import topoplot
from eegprep.functions.studyfunc._cluster_utils import cluster_list
from eegprep.functions.studyfunc._study_measure_cells import (
    GroupedMeasure,
    _subject_values,
    group_channel_measures,
    group_component_measures,
)
from eegprep.functions.studyfunc._study_utils import (
    MEASURE_DATA_FIELDS,
    all_channels_requested,
    build_python_call,
    channel_groups_holding,
    range_mask,
)
from eegprep.functions.studyfunc.pop_erspparams import ERSP_DEFAULTS
from eegprep.functions.studyfunc.pop_statparams import COMMON_DEFAULTS
from eegprep.functions.studyfunc.std_readdata import std_readdata
from eegprep.functions.studyfunc.std_stat import StudyStatistics, std_stat


logger = logging.getLogger(__name__)

LINE_MEASURES = {"erp", "spec"}
PARAMETER_SECTIONS = {"erp": "erpparams", "spec": "specparams", "ersp": "erspparams", "itc": "erspparams"}
PARAMETER_OPTIONS = {
    "filter",
    "subtractsubjectmean",
    "timerange",
    "freqrange",
    "topotime",
    "topofreq",
    "averagechan",
    "detachplots",
    "ylim",
    "ersplim",
    "itclim",
    "maskdata",
    "averagemode",
    "subbaseline",
    "plotgroups",
    "plotconditions",
}
STATISTIC_OPTIONS = {
    "effect",
    "groupstats",
    "condstats",
    "singletrials",
    "statistics",
    "threshold",
    "alpha",
    "method",
    "mcorrect",
    "naccu",
}


def default_measure_target(study: dict[str, Any], field: str, channels: Any, clusters: Any, components: Any):
    """Choose channels-vs-parent-cluster default target by cached measure field."""
    if channels is not None or clusters is not None or components is not None:
        return channels, clusters
    if channel_groups_holding(study, field):
        return "channels", clusters
    return channels, 1


def std_measureplot(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    datatype: str,
    *args: Any,
    channels: Any = None,
    clusters: Any = None,
    components: Any = None,
    design: int | None = None,
    noplot: str | bool = "off",
    plotmode: str = "normal",
    return_stats: bool = False,
    return_com: bool = False,
    **kwargs: Any,
) -> tuple[Any, ...]:
    """Read cached measures, arrange design cells, compute statistics, and plot."""
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    channels = options.pop("channels", channels)
    clusters = options.pop("clusters", clusters)
    components = options.pop("components", options.pop("comps", components))
    design = int(options.pop("design", design or STUDY.get("currentdesign") or 1))
    noplot = options.pop("noplot", noplot)
    plotmode = str(options.pop("plotmode", plotmode) or "normal").lower()
    return_stats = bool(options.pop("return_stats", return_stats))
    subject = options.pop("subject", None)
    plotsubjects = options.pop("plotsubjects", "off")
    mode = str(options.pop("mode", "") or "").lower()
    if mode in {"comps", "apart"}:
        plotsubjects = "on"
    elif mode not in {"", "centroid", "together"}:
        raise ValueError("mode must be 'centroid'/'together' or 'comps'/'apart'")
    options.pop("statmode", None)
    plotstderr = options.pop("plotstderr", "off")
    topoplotopt = options.pop("topoplotopt", None)
    caxis = options.pop("caxis", None)

    parameters, statistic_options = _plot_options(STUDY, datatype, options)
    timerange = parameters.get("timerange")
    freqrange = parameters.get("freqrange")
    plotconditions = str(parameters.get("plotconditions") or "apart").lower()
    plotgroups = str(parameters.get("plotgroups") or "apart").lower()
    if plotconditions not in {"apart", "together"} or plotgroups not in {"apart", "together"}:
        raise ValueError("plotconditions and plotgroups must be 'apart' or 'together'")

    channels, clusters = _default_target(STUDY, datatype, channels, clusters, components)
    # std_plottf.m averages components with a plain mean before calling tftopo.
    averagemode = "ave"
    if channels is not None and datatype not in LINE_MEASURES:
        averagemode = str(parameters.get("averagemode") or ERSP_DEFAULTS["averagemode"]).lower()
        if averagemode not in {"rms", "ave"}:
            raise ValueError("averagemode must be 'rms' or 'ave'")

    study, grouped, x_axis, y_axis, target_titles = _read_grouped(
        STUDY,
        ALLEEG,
        datatype,
        channels=channels,
        clusters=clusters,
        components=components,
        design=design,
        subject=subject,
    )
    channel_names = _channel_names(study, channels, MEASURE_DATA_FIELDS[datatype]) if channels is not None else None
    grouped = [_apply_group_ranges(item, datatype, x_axis, y_axis, timerange, freqrange) for item in grouped]
    x_axis = _axis_subset(x_axis, timerange if datatype != "spec" else freqrange)
    if datatype not in LINE_MEASURES:
        y_axis = _axis_subset(y_axis, freqrange)

    topography = _topography_requested(parameters, datatype)
    if topography:
        if channels is None:
            raise ValueError("topotime/topofreq scalp maps require channel measures")
        grouped = [
            _topography_cells(item, datatype, x_axis, y_axis, parameters.get("topotime"), parameters.get("topofreq"))
            for item in grouped
        ]

    stats_config = _statistics_config(study, statistic_options, design=design)
    maskdata = is_on(parameters.get("maskdata", "off"))
    effect = str(stats_config.get("effect") or COMMON_DEFAULTS["effect"]).lower()
    if effect not in {"main", "marginal"}:
        raise ValueError("effect must be 'main' or 'marginal'")
    averaged_tf = datatype in {"ersp", "itc"} and not topography and not is_on(stats_config.get("singletrials"))
    statistics = []
    warned = False
    for item in grouped:
        compare = (len(item.conditions) > 1 and is_on(stats_config.get("condstats"))) or (
            len(item.groups) > 1 and is_on(stats_config.get("groupstats"))
        )
        if averaged_tf and compare and max(cell.shape[-1] for row in item.cells for cell in row) == 1:
            if not warned:
                if len(_subject_values(subject)) == 1:
                    logger.warning("No statistics for single subject/component")
                else:
                    logger.warning("No statistics possible for single subject STUDY")
                warned = True
            result = std_stat(item.cells, stats_config, condstats="off", groupstats="off", return_result=True)
        else:
            result = std_stat(item.cells, stats_config, return_result=True)
        statistics.append(result)
    figure = None
    if not is_on(noplot) and plotmode != "none":
        figure = _plot_grouped_measures(
            grouped,
            datatype,
            x_axis,
            y_axis,
            statistics,
            target_titles,
            ALLEEG,
            topography=topography,
            maskdata=maskdata,
            effect=effect,
            factor_labels=tuple(
                str(variable.get("label") or default)
                for variable, default in zip(_design_variables(study, design), ("condition", "group"))
            ),
            channel_names=channel_names,
            plotconditions=plotconditions,
            plotgroups=plotgroups,
            averagemode=averagemode,
            components=channels is None,
            plotsubjects=is_on(plotsubjects),
            plotstderr=is_on(plotstderr),
            caxis=caxis if caxis is not None else _measure_limits(parameters, datatype),
            topoplotopt=topoplotopt,
            factor_count=len(_design_variables(study, design)),
            subject=subject,
            topotime=parameters.get("topotime"),
        )
    output_data = grouped[-1].output()
    output_statistics = statistics[-1]
    command = _history_command(
        datatype,
        channels=channels,
        clusters=clusters,
        components=components,
        design=design,
        noplot=noplot,
        plotmode=plotmode,
        subject=subject,
        plotsubjects=plotsubjects,
        return_stats=return_stats,
        **parameters,
        **statistic_options,
    )
    return _result(
        datatype,
        study,
        output_data,
        x_axis,
        y_axis,
        output_statistics,
        figure,
        command,
        return_stats=return_stats,
        return_com=return_com,
    )


def _plot_options(
    study: dict[str, Any], datatype: str, options: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    section = PARAMETER_SECTIONS[datatype]
    stored = (study.get("etc") or {}).get(section)
    parameters = deepcopy(stored) if isinstance(stored, dict) else {}
    statistics = {}
    unsupported = []
    for key, value in options.items():
        if key in PARAMETER_OPTIONS:
            parameters[key] = value
        elif key in STATISTIC_OPTIONS:
            statistics[key] = value
        else:
            unsupported.append(key)
    if unsupported:
        raise ValueError(f"Unknown std_{datatype}plot option(s): {', '.join(sorted(unsupported))}")
    return parameters, statistics


def _statistics_config(study: dict[str, Any], overrides: dict[str, Any], *, design: int) -> dict[str, Any]:
    stored = (study.get("etc") or {}).get("statistics")
    config = deepcopy(stored) if isinstance(stored, dict) else {}
    eeglab = config.get("eeglab")
    if not isinstance(eeglab, dict):
        eeglab = {}
    config["eeglab"] = eeglab
    for key, value in overrides.items():
        normalized = {"threshold": "alpha", "statistics": "method"}.get(key, key)
        if normalized in {"effect", "groupstats", "condstats", "singletrials", "mode"}:
            config[normalized] = value
        else:
            eeglab[normalized] = value
    variables = _design_variables(study, design)
    config["paired"] = [str(variable.get("pairing") or "off") for variable in variables[:2]]
    while len(config["paired"]) < 2:
        config["paired"].append("off")
    return config


def _read_grouped(
    study: dict[str, Any],
    alleeg: list[dict[str, Any]] | None,
    datatype: str,
    *,
    channels: Any,
    clusters: Any,
    components: Any,
    design: int,
    subject: Any,
) -> tuple[dict[str, Any], list[GroupedMeasure], np.ndarray, np.ndarray, list[str]]:
    if channels is not None:
        study, raw, x_axis, y_axis = std_readdata(study, alleeg, datatype=datatype, channels=channels)
        names = _channel_names(study, channels, MEASURE_DATA_FIELDS[datatype])
        cache_lookup = {
            str(group.get("name") or "").lower(): group
            for group in study.get("changrp") or []
            if isinstance(group, dict)
        }
        caches = [cache_lookup[name.lower()] for name in names]
        grouped = group_channel_measures(study, raw, datatype, design=design, subject=subject, caches=caches)
        return study, [grouped], x_axis, y_axis, [", ".join(names)]

    cluster_indices = _cluster_indices(study, clusters)
    grouped_targets = []
    target_titles = []
    x_axis = np.asarray([])
    y_axis = np.asarray([])
    for cluster_index in cluster_indices:
        study, raw, current_x, current_y = std_readdata(
            study,
            alleeg,
            datatype=datatype,
            clusters=1 if datatype in {"ersp", "itc"} else cluster_index,
            components=None,
        )
        x_axis = _shared_axis(x_axis, current_x, "measure")
        y_axis = _shared_axis(y_axis, current_y, "frequency")
        grouped_targets.append(
            group_component_measures(
                study,
                raw[0],
                datatype,
                cluster_index=cluster_index,
                components=components,
                design=design,
                subject=subject,
            )
        )
        target_titles.append(str(cluster_list(study)[cluster_index - 1].get("name") or f"Cluster {cluster_index}"))
    return study, grouped_targets, x_axis, y_axis, target_titles


def _shared_axis(existing: np.ndarray, current: np.ndarray, name: str) -> np.ndarray:
    current = np.asarray(current, dtype=float)
    if existing.size == 0:
        return current
    if existing.shape != current.shape or not np.allclose(existing, current):
        raise ValueError(f"selected targets do not share a common {name} axis")
    return existing


def _apply_group_ranges(
    grouped: GroupedMeasure,
    datatype: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    timerange: Any,
    freqrange: Any,
) -> GroupedMeasure:
    x_mask = _axis_mask(x_axis, timerange if datatype != "spec" else freqrange)
    y_mask = _axis_mask(y_axis, freqrange) if datatype not in LINE_MEASURES else None
    cells = []
    for row in grouped.cells:
        selected_row = []
        for values in row:
            array = np.asarray(values)
            if datatype in LINE_MEASURES:
                selected_row.append(array if x_mask is None else array[x_mask, ...])
            else:
                if y_mask is not None:
                    array = array[y_mask, ...]
                if x_mask is not None:
                    array = array[:, x_mask, ...]
                selected_row.append(array)
        cells.append(selected_row)
    return GroupedMeasure(cells, grouped.conditions, grouped.groups, grouped.cases)


def _plot_grouped_measures(
    targets: list[GroupedMeasure],
    datatype: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    statistics: list[StudyStatistics],
    target_titles: list[str],
    alleeg: list[dict[str, Any]] | None,
    **options: Any,
) -> Any:
    if options.pop("topography"):
        return _plot_channel_topographies(targets[0], datatype, statistics[0], alleeg, **options)
    if len(targets) > 1:
        return _plot_multiple_targets(targets, datatype, x_axis, y_axis, statistics, target_titles, **options)
    grouped = targets[0]
    if datatype in LINE_MEASURES:
        return _plot_grouped_lines(grouped, datatype, x_axis, statistics[0], title=target_titles[0], **options)
    return _plot_grouped_images(grouped, datatype, x_axis, y_axis, statistics[0], title=target_titles[0], **options)


def _plot_grouped_lines(
    grouped: GroupedMeasure,
    datatype: str,
    x_axis: np.ndarray,
    statistics: StudyStatistics,
    *,
    title: str,
    plotconditions: str,
    plotgroups: str,
    plotsubjects: bool,
    plotstderr: bool,
    caxis: Any,
    **_options: Any,
) -> Any:
    rows = 1 if plotconditions == "together" else len(grouped.conditions)
    columns = 1 if plotgroups == "together" else len(grouped.groups)
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(5 * columns, 3.5 * rows))
    for condition_index, condition in enumerate(grouped.conditions):
        for group_index, group in enumerate(grouped.groups):
            axis = axes[0 if rows == 1 else condition_index, 0 if columns == 1 else group_index]
            values = grouped.cells[condition_index][group_index]
            _draw_line_cell(
                axis,
                x_axis,
                values,
                f"{condition} / {group}",
                plotsubjects=plotsubjects,
                plotstderr=plotstderr,
            )
            _draw_line_significance(axis, x_axis, statistics, condition_index, group_index)
    for row in axes:
        for axis in row:
            axis.set_xlabel("Time (ms)" if datatype == "erp" else "Frequency (Hz)")
            axis.set_ylabel("uV" if datatype == "erp" else "Power 10*log10(uV^2/Hz)")
            axis.grid(True, alpha=0.25)
            if caxis is not None and np.asarray(caxis).size == 2:
                axis.set_ylim(np.asarray(caxis, dtype=float).ravel())
            if axis.lines:
                axis.legend(fontsize=8)
    fig.suptitle(f"STUDY {datatype.upper()} — {title}")
    _attach_metadata(fig, grouped, statistics)
    fig.tight_layout()
    return fig


def _draw_line_cell(
    axis: Any,
    x_axis: np.ndarray,
    values: np.ndarray,
    label: str,
    *,
    plotsubjects: bool,
    plotstderr: bool,
) -> None:
    array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        array = np.nanmean(array, axis=1)
    if array.ndim != 2:
        raise ValueError("grouped line cells must be samples x cases, with an optional channel axis")
    if array.shape[-1] == 0:
        axis.set_title(f"{label} (no observations)")
        return
    if plotsubjects:
        for case_index in range(array.shape[-1]):
            axis.plot(x_axis, array[:, case_index], color="0.7", linewidth=0.8, alpha=0.8)
    mean = np.nanmean(array, axis=-1)
    axis.plot(x_axis, mean, linewidth=2.0, label=label)
    if plotstderr and array.shape[-1] > 1:
        sem = np.nanstd(array, axis=-1, ddof=1) / np.sqrt(array.shape[-1])
        axis.fill_between(x_axis, mean - sem, mean + sem, alpha=0.2)


def _draw_line_significance(
    axis: Any,
    x_axis: np.ndarray,
    statistics: StudyStatistics,
    condition_index: int,
    group_index: int,
) -> None:
    masks = []
    if group_index < len(statistics.condmask):
        masks.append(statistics.condmask[group_index])
    if condition_index < len(statistics.groupmask):
        masks.append(statistics.groupmask[condition_index])
    if not masks:
        return
    mask = np.logical_or.reduce([np.asarray(value, dtype=bool) for value in masks])
    while mask.ndim > 1:
        mask = np.any(mask, axis=-1)
    if mask.size == x_axis.size and np.any(mask):
        axis.fill_between(x_axis, 0, 1, where=mask, color="gold", alpha=0.14, transform=axis.get_xaxis_transform())


def _cell_edges(centers: np.ndarray) -> np.ndarray:
    if centers.size == 1:
        return centers[0] + np.array([-0.5, 0.5])
    middle = (centers[:-1] + centers[1:]) / 2
    return np.concatenate(([2 * centers[0] - middle[0]], middle, [2 * centers[-1] - middle[-1]]))


def _first_copies(axis_values: Any) -> np.ndarray:
    """Mark the first copy of each axis value.

    A log grid can pick one FFT bin twice (timefreq.m lines 563 to 572), and two
    output times can round to the same sample (lines 657 to 669).
    """
    return np.concatenate(([True], np.diff(np.asarray(axis_values, dtype=float)) != 0))


def _draw_time_frequency_image(
    axis: Any, image: np.ndarray, times: np.ndarray, freqs: np.ndarray, **kwargs: Any
) -> Any:
    """Draw each row at its own frequency, on a log axis when the frequencies are log-spaced."""
    rows, columns = _first_copies(freqs), _first_copies(times)
    times = np.asarray(times, dtype=float)[columns]
    freqs = np.asarray(freqs, dtype=float)[rows]
    image = np.asarray(image)[np.ix_(rows, columns)]
    # std_plottf.m lines 148 to 152 ('freqscale', 'auto'); midind is 1-based there.
    # The test runs on ascending values, so a list written from high to low gets the same scale.
    ascending = np.sort(freqs)
    log_spaced = (
        freqs.size > 2 and ascending[0] > 0 and abs(ascending[freqs.size // 2 - 1] / ascending[-1] - 0.5) >= 0.1
    )
    # tftopo.m line 474 ('logfreq', 'native'): rows are split halfway in log(Hz).
    freq_edges = np.exp(_cell_edges(np.log(freqs))) if log_spaced else _cell_edges(freqs)
    mesh = axis.pcolormesh(_cell_edges(times), freq_edges, image, shading="flat", **kwargs)
    if log_spaced:
        axis.set_yscale("log")
        # tftopo.m lines 477 to 498: ticks at whole frequencies, evenly spread in log(Hz).
        # A range under 5 Hz keeps decimals, so the ticks stay distinct.
        decimals = max(0, int(np.ceil(-np.log10(abs(freqs[-1] - freqs[0]) / 5))))
        ticks = np.unique(np.round(np.geomspace(freqs[0], freqs[-1], 6), decimals))
        axis.set_yticks(ticks[ticks > 0])
        axis.yaxis.set_major_formatter(ScalarFormatter())
        axis.minorticks_off()
    # tftopo.m lines 475 and 501: the axes end at the first and last time and frequency.
    if times.size > 1:
        axis.set_xlim(times[0], times[-1])
    if freqs.size > 1:
        axis.set_ylim(freqs[0], freqs[-1])
    return mesh


def _mask_outline(corners: np.ndarray, mask: np.ndarray) -> list[np.ndarray]:
    """Return the mesh edges where the mask changes between neighboring cells."""
    rows, columns = np.nonzero(mask[1:] != mask[:-1])
    between_rows = [corners[row + 1, [column, column + 1]] for row, column in zip(rows, columns)]
    rows, columns = np.nonzero(mask[:, 1:] != mask[:, :-1])
    between_columns = [corners[[row, row + 1], column + 1] for row, column in zip(rows, columns)]
    return between_rows + between_columns


def _plot_grouped_images(
    grouped: GroupedMeasure,
    datatype: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    statistics: StudyStatistics,
    *,
    title: str,
    caxis: Any,
    plotsubjects: bool,
    averagemode: str,
    components: bool = False,
    maskdata: bool = False,
    effect: str = "marginal",
    **_options: Any,
) -> Any:
    limits = np.asarray(caxis, dtype=float).ravel() if caxis is not None else np.asarray([])
    if maskdata and statistics.pcond and statistics.pgroup:
        logger.warning("Cannot use 'maskdata' option with both condition stat. and group stat. on")
    elif maskdata and statistics.alpha is not None and (statistics.condmask or statistics.groupmask):
        # std_plottf masks every subject before averaging channels or subjects.
        cells = []
        peak = 0.0
        for condition_index, row in enumerate(grouped.cells):
            masked_row = []
            for group_index, cell in enumerate(row):
                (mask,) = _image_masks(statistics, condition_index, group_index, effect)
                masked = np.where(mask[..., None] != 0, cell, 0.0)
                masked_row.append(masked)
                if not limits.size:
                    # std_plottf averages a component cluster before it looks for the largest value.
                    shown = _mean_image(masked, averagemode) if components and not plotsubjects else masked
                    peak = max(peak, np.max(np.abs(shown), where=np.isfinite(shown), initial=0.0))
            cells.append(masked_row)
        grouped = replace(grouped, cells=cells)
        if not limits.size:
            peak = peak or 1.0
            limits = np.array([-peak, peak])

    panels = _image_panels(grouped, plotsubjects=plotsubjects, averagemode=averagemode)
    columns = int(np.ceil(np.sqrt(len(panels))))
    rows = int(np.ceil(len(panels) / columns))
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(5 * columns, 3.8 * rows))
    for axis, panel in zip(axes.flat, panels):
        condition_index, group_index, label, image = panel
        kwargs = {"vmin": limits[0], "vmax": limits[1]} if limits.size == 2 else {}
        mesh = _draw_time_frequency_image(axis, image, x_axis, y_axis, **kwargs)
        masks = [] if maskdata else _image_masks(statistics, condition_index, group_index, effect)
        if masks:
            mask = np.logical_or.reduce(masks)
            while mask.ndim > 2:
                mask = np.any(mask, axis=-1)
            if mask.shape == image.shape and np.any(mask):
                drawn = mask[np.ix_(_first_copies(y_axis), _first_copies(x_axis))]
                outline = _mask_outline(mesh.get_coordinates(), drawn)
                axis.add_collection(LineCollection(outline, colors="white", linewidths=1.0))
        axis.set_title(label)
        axis.set_xlabel("Time (ms)")
        axis.set_ylabel("Frequency (Hz)")
        fig.colorbar(mesh, ax=axis)
    for axis in axes.flat[len(panels) :]:
        axis.set_visible(False)
    fig.suptitle(f"STUDY {datatype.upper()} — {title}")
    _attach_metadata(fig, grouped, statistics)
    fig.tight_layout()
    return fig


def _image_panels(
    grouped: GroupedMeasure, *, plotsubjects: bool, averagemode: str
) -> list[tuple[int, int, str, np.ndarray]]:
    panels = []
    for condition_index, condition in enumerate(grouped.conditions):
        for group_index, group in enumerate(grouped.groups):
            cell = grouped.cells[condition_index][group_index]
            if plotsubjects and cell.shape[-1]:
                for case_index, case in enumerate(grouped.cases[condition_index][group_index]):
                    image = _case_image(cell, case_index, averagemode)
                    panels.append((condition_index, group_index, f"{condition} / {group} — {case}", image))
            else:
                panels.append((condition_index, group_index, f"{condition} / {group}", _mean_image(cell, averagemode)))
    return panels


def _average(array: np.ndarray, axis: int, averagemode: str) -> np.ndarray:
    # tftopo.m avedata preserves the sign of the mean, including zero for exact cancellation.
    mean = np.nanmean(array, axis=axis)
    if averagemode == "ave":
        return mean
    return np.sign(mean) * np.sqrt(np.nanmean(array**2, axis=axis))


def _case_image(values: np.ndarray, case_index: int, averagemode: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)[..., case_index]
    return _average(array, -1, averagemode) if array.ndim == 3 else array


def _mean_image(values: np.ndarray, averagemode: str) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim == 4:
        array = _average(array, 2, averagemode)
    if array.ndim != 3:
        raise ValueError("grouped time-frequency cells must be frequency x time x cases")
    if array.shape[-1] == 0:
        return np.full(array.shape[:2], np.nan)
    return _average(array, -1, averagemode)


def _image_masks(statistics: StudyStatistics, condition_index: int, group_index: int, effect: str) -> list[np.ndarray]:
    main = effect == "main" and len(statistics.intermask) == 3
    masks = []
    if statistics.condmask:
        masks.append(statistics.intermask[0] if main else statistics.condmask[group_index])
    if statistics.groupmask:
        masks.append(statistics.intermask[1] if main else statistics.groupmask[condition_index])
    return masks


def _plot_multiple_targets(
    targets: list[GroupedMeasure],
    datatype: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    statistics: list[StudyStatistics],
    titles: list[str],
    *,
    averagemode: str,
    **options: Any,
) -> Any:
    columns = int(np.ceil(np.sqrt(len(targets))))
    rows = int(np.ceil(len(targets) / columns))
    fig, axes = plt.subplots(rows, columns, squeeze=False, figsize=(5 * columns, 3.8 * rows))
    for index, (grouped, title) in enumerate(zip(targets, titles)):
        axis = axes.flat[index]
        cell_means = []
        for row in grouped.cells:
            for cell in row:
                array = np.asarray(cell, dtype=float)
                if datatype in LINE_MEASURES:
                    while array.ndim > 2:
                        array = np.nanmean(array, axis=1)
                    cell_means.append(np.nanmean(array, axis=-1))
                else:
                    cell_means.append(_mean_image(array, averagemode))
        mean = np.nanmean(np.stack(cell_means), axis=0)
        if datatype in LINE_MEASURES:
            axis.plot(x_axis, mean)
            axis.set_xlabel("Time (ms)" if datatype == "erp" else "Frequency (Hz)")
        else:
            _draw_time_frequency_image(axis, mean, x_axis, y_axis)
        axis.set_title(title)
    for axis in axes.flat[len(targets) :]:
        axis.set_visible(False)
    fig.suptitle(f"STUDY {datatype.upper()} clusters")
    setattr(fig, "eegprep_plot_metadata", {"targets": titles, "statistics": statistics})
    fig.tight_layout()
    return fig


def _plot_channel_topographies(
    grouped: GroupedMeasure,
    datatype: str,
    statistics: StudyStatistics,
    alleeg: list[dict[str, Any]] | None,
    *,
    effect: str,
    factor_labels: tuple[str, ...],
    channel_names: list[str] | None,
    factor_count: int,
    subject: Any,
    topotime: Any,
    caxis: Any,
    topoplotopt: Any,
    **_options: Any,
) -> Any:
    datasets = list(alleeg or [])
    if not datasets:
        raise ValueError("channel topographies require ALLEEG channel locations")
    channel_count = _channel_count(grouped.cells[0][0])
    if channel_names is None or len(channel_names) != channel_count:
        raise ValueError("channel topographies require names for every selected channel")
    available = {
        str(location.get("labels") or "").lower(): location
        for location in chanlocs_as_list(datasets[0].get("chanlocs"))
    }
    missing = [name for name in channel_names if name.lower() not in available]
    if missing:
        raise ValueError(f"channel locations are missing for: {', '.join(missing)}")
    chanlocs = [available[name.lower()] for name in channel_names]
    if len(chanlocs) != channel_count or channel_count < 2:
        raise ValueError("channel topographies require matching channel locations")
    limits = np.asarray(caxis, dtype=float).ravel() if caxis is not None else np.asarray([])
    if limits.size and not (limits.size == 2 and np.isfinite(limits).all() and limits[0] < limits[1]):
        raise ValueError(f"scalp map color limits must be two finite increasing values, got {limits.tolist()}")
    nc, ng = len(grouped.conditions), len(grouped.groups)
    cond_stats, group_stats, _ = statistics.output()
    add_cond = nc > 1 and bool(cond_stats)
    add_group = ng > 1 and bool(group_stats)
    # std_chantopo.m lines 104 to 112: conditions run across columns when nc >= ng, counting levels with data.
    present = np.array([[cell.shape[-1] > 0 for cell in row] for row in grouped.cells])
    conditions_across = present.any(axis=1).sum() >= present.any(axis=0).sum()
    rows, columns = nc + add_cond, ng + add_group
    if conditions_across:
        rows, columns = columns, rows
    fig = plt.figure(figsize=(4 * columns, 3.8 * rows), layout="constrained")
    # Half-cell steps center main effects between two maps without enlarging the head.
    step = 2 if add_cond or add_group else 1
    grid = fig.add_gridspec(step * rows, step * columns)

    def add_map(row, col):
        return fig.add_subplot(grid[row : row + step, col : col + step])

    data_rows, data_columns = (ng, nc) if conditions_across else (nc, ng)
    data_axes = [add_map(step * row, step * col) for row in range(data_rows) for col in range(data_columns)]
    axes = np.asarray(data_axes).reshape(data_rows, data_columns)
    if conditions_across:
        axes = axes.T
    topo_kwargs = _topoplot_options(topoplotopt)
    show_colorbar = is_on(topo_kwargs.pop("colorbar", True))
    images = []
    lower, upper = np.inf, -np.inf
    subjects = _subject_values(subject)
    subject_name = next(iter(subjects)) if len(subjects) == 1 else None
    for condition_index, condition in enumerate(grouped.conditions):
        for group_index, group in enumerate(grouped.groups):
            values = np.nanmean(grouped.cells[condition_index][group_index], axis=(0, -1))
            axis = axes[condition_index, group_index]
            finite = values[np.isfinite(values)]
            if finite.size:
                if not limits.size:
                    lower = min(lower, finite.min())
                    upper = max(upper, finite.max())
                topoplot(values, chanlocs, axes=axis, colorbar=False, **topo_kwargs)
                images.extend(axis.images)
            else:
                axis.axis("off")
            if datatype == "erp":
                levels = (condition, group)[:factor_count]
                axis.set_title(_erp_topography_title(levels, topotime, subject_name))
            else:
                axis.set_title(f"{condition} / {group}")
    stat_axes = []
    stat_images = []
    panels = _topography_stat_panels(grouped, statistics, effect, factor_labels, add_cond, add_group)
    for c, g, raw, title in panels:
        axis = add_map(g, c) if conditions_across else add_map(c, g)
        stat_axes.append(axis)
        values = np.asarray(raw, dtype=float).ravel()
        if statistics.alpha is not None:
            topoplot(values, chanlocs, axes=axis, style="blank")
        else:
            with np.errstate(divide="ignore", invalid="ignore"):
                values = np.maximum(-np.log10(values), 0.0)
            if np.isfinite(values).sum() >= 2:
                topoplot(values, chanlocs, axes=axis, colorbar=False, **topo_kwargs)
                for image in axis.images:
                    image.set_clim(-3, 3)
                    stat_images.append(image)
            else:
                axis.axis("off")
        axis.set_title(title)
    if images:
        # std_chantopo applies channel limits after topoplot, overriding its interpolation range and margin.
        images[0].set_clim(limits if limits.size else (lower, upper))
        for image in images[1:]:
            image.set_norm(images[0].norm)
        if show_colorbar:
            bar = fig.colorbar(images[0], ax=data_axes, shrink=0.7, aspect=30)
            bar.set_ticks(np.linspace(*images[0].get_clim(), 5))
    if show_colorbar and stat_images:
        _add_significance_colorbar(fig, stat_axes, topo_kwargs.get("colormap") or "turbo")
    fig.suptitle(f"STUDY {datatype.upper()} scalp map")
    _attach_metadata(fig, grouped, statistics)
    return fig


def _erp_topography_title(levels: tuple[str, ...], topotime: Any, subject: str | None) -> str:
    times = np.asarray(topotime, dtype=float).ravel()
    endpoints = times[:1] if times[0] == times[-1] else times[:2]
    window = "-".join(_matlab_num2str(value) for value in endpoints)
    prefix = f"{subject} ERP, " if subject else "ERP - "
    return prefix + ", ".join([*reversed(levels), f"{window}ms"])


def _topography_stat_panels(grouped, statistics, effect, factor_labels, add_cond, add_group):
    nc, ng = len(grouped.conditions), len(grouped.groups)
    cond, group, inter = statistics.output()
    first = factor_labels[0] if factor_labels else "condition"
    second = factor_labels[1] if len(factor_labels) > 1 else "group"
    if effect == "main" and nc > 1 and ng > 1 and len(inter) >= 3:
        if add_cond and np.size(inter[0]):
            yield 2 * nc, ng - 1, inter[0], _stat_panel_title(first, statistics)
        if add_group and np.size(inter[1]):
            yield nc - 1, 2 * ng, inter[1], _stat_panel_title(second, statistics)
        if add_cond and add_group and np.size(inter[2]):
            yield 2 * nc, 2 * ng, inter[2], _stat_panel_title("Interaction", statistics)
        return

    if add_cond:
        for g, label in enumerate(grouped.groups):
            name = f"{first}, {label}" if effect == "marginal" and len(factor_labels) > 1 else first
            yield 2 * nc, 2 * g, cond[g], _stat_panel_title(name, statistics)
    if add_group:
        for c, label in enumerate(grouped.conditions):
            name = f"{second}, {label}" if effect == "marginal" and factor_labels else second
            yield 2 * c, 2 * ng, group[c], _stat_panel_title(name, statistics)


def _stat_panel_title(name: str, statistics: StudyStatistics) -> str:
    alpha = statistics.alpha
    label = "p-value"
    if alpha is not None:
        thresholds = (alpha,) if isinstance(alpha, float) else sorted(alpha, reverse=True)
        parts = []
        for t, color in zip(thresholds, ("red", "brown", "black")):
            if abs(round(t * 100) - t * 100) < 1e-12:
                precision = 2
            elif abs(round(t * 1000) - t * 1000) < 1e-12:
                precision = 3
            else:
                precision = max(0, int(-np.round(np.log10(t))) + 1)
            part = f"p<{t:.{precision}f}"
            parts.append(f"{part} {color}" if len(thresholds) > 1 else part)
        label = ";".join(parts[:2])
        if len(parts) == 3:
            label += ";\n" + parts[2]
    title = f"{name} ({label})"
    if statistics.method:
        title += f" {statistics.method}"
    if statistics.mcorrect and statistics.mcorrect != "none":
        title += f" with {statistics.mcorrect}"
    return title


def _add_significance_colorbar(fig, axes, colormap):
    cmap = plt.get_cmap(colormap)
    upper_half = ListedColormap(cmap(np.linspace(0.5, 1.0, 129)))
    scale = ScalarMappable(norm=Normalize(0, 3), cmap=upper_half)
    bar = fig.colorbar(scale, ax=axes, shrink=0.7, aspect=30)
    bar.set_ticks([0, 1, 2, 3], labels=["1", "0.1", "0.01", "0.001"])
    bar.ax.invert_yaxis()


def _channel_count(values: np.ndarray) -> int:
    if values.ndim != 3:
        raise ValueError("scalp-map plotting requires two or more selected channels")
    return int(values.shape[1])


def _topography_cells(
    grouped: GroupedMeasure,
    datatype: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    topotime: Any,
    topofreq: Any,
) -> GroupedMeasure:
    x_mask = _nearest_or_range_mask(x_axis, topofreq if datatype == "spec" else topotime)
    if datatype in LINE_MEASURES:
        cells = [[cell[x_mask].mean(axis=0, keepdims=True) for cell in row] for row in grouped.cells]
    else:
        frequency_mask = _nearest_or_range_mask(y_axis, topofreq)
        # std_erspplot averages frequencies first, then times, retaining each subject.
        cells = [
            [cell[frequency_mask][:, x_mask].mean(axis=0).mean(axis=0, keepdims=True) for cell in row]
            for row in grouped.cells
        ]
    return GroupedMeasure(cells, grouped.conditions, grouped.groups, grouped.cases)


def _nearest_or_range_mask(axis: np.ndarray, bounds: Any) -> np.ndarray:
    values = np.asarray(bounds if bounds is not None else [], dtype=float).ravel()
    if values.size == 0:
        return np.ones(axis.size, dtype=bool)
    first = int(np.argmin(np.abs(axis - values[0])))
    last = first if values.size == 1 else int(np.argmin(np.abs(axis - values[-1])))
    mask = np.zeros(axis.size, dtype=bool)
    mask[first : last + 1] = True
    return mask


def _topoplot_options(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        return {str(key).lower(): item for key, item in value.items()}
    if not isinstance(value, (list, tuple)) or len(value) % 2:
        raise ValueError("topoplotopt must be a dictionary or key/value sequence")
    return {str(value[index]).lower(): value[index + 1] for index in range(0, len(value), 2)}


def _attach_metadata(figure: Any, grouped: GroupedMeasure, statistics: StudyStatistics) -> None:
    setattr(
        figure,
        "eegprep_plot_metadata",
        {
            "conditions": grouped.conditions,
            "groups": grouped.groups,
            "cases": grouped.cases,
            "statistics": statistics,
        },
    )


def _topography_requested(parameters: dict[str, Any], datatype: str) -> bool:
    if datatype == "erp":
        return _has_values(parameters.get("topotime"))
    if datatype == "spec":
        return _has_values(parameters.get("topofreq"))
    return _has_values(parameters.get("topotime")) and _has_values(parameters.get("topofreq"))


def _measure_limits(parameters: dict[str, Any], datatype: str) -> Any:
    limits = parameters.get({"erp": "ylim", "spec": "ylim", "ersp": "ersplim", "itc": "itclim"}[datatype])
    if datatype == "itc" and _has_values(limits):
        # std_erspplot.m lines 185 to 186: [-itclim(end) itclim(end)]
        upper = float(np.asarray(limits, dtype=float).ravel()[-1])
        return [-upper, upper]
    return limits


def _has_values(value: Any) -> bool:
    if value is None:
        return False
    array = np.asarray(value).reshape(-1)
    return bool(array.size and not np.isnan(np.asarray(array, dtype=float)[0]))


def _channel_names(study: dict[str, Any], channels: Any, field: str) -> list[str]:
    if all_channels_requested(channels):
        return [str(group.get("name") or "channel") for group in channel_groups_holding(study, field)]
    if isinstance(channels, str):
        return [channels]
    if isinstance(channels, (list, tuple)) and channels and isinstance(channels[0], str):
        return [str(value) for value in channels]
    groups = [group for group in study.get("changrp") or [] if isinstance(group, dict)]
    indices = np.asarray(channels, dtype=int).ravel()
    return [str(groups[int(index) - 1].get("name") or index) for index in indices]


def _cluster_indices(study: dict[str, Any], clusters: Any) -> list[int]:
    entries = cluster_list(study)
    if isinstance(clusters, str) and clusters.lower() == "all":
        selected = [index for index in range(2, len(entries) + 1) if not _excluded_cluster(entries[index - 1])]
        return selected or [1]
    values = np.asarray(clusters if clusters is not None else [1], dtype=int).ravel()
    if not values.size or np.any(values < 1) or np.any(values > len(entries)):
        raise ValueError(f"clusters must be 1-based and within 1..{len(entries)}")
    return values.astype(int).tolist()


def _excluded_cluster(cluster: dict[str, Any]) -> bool:
    name = str(cluster.get("name") or "").lower()
    return name.startswith("notclust") or name.startswith("parentcluster")


def _design_variables(study: dict[str, Any], design: int) -> list[dict[str, Any]]:
    designs = study.get("design") or []
    if not designs:
        return []
    if design < 1 or design > len(designs):
        raise ValueError(f"design must be 1-based and within 1..{len(designs)}")
    return [value for value in designs[design - 1].get("variable") or [] if isinstance(value, dict)]


def _default_target(
    study: dict[str, Any], datatype: str, channels: Any, clusters: Any, components: Any
) -> tuple[Any, Any]:
    return default_measure_target(study, MEASURE_DATA_FIELDS[datatype], channels, clusters, components)


def _axis_subset(axis: np.ndarray, bounds: Any) -> np.ndarray:
    mask = _axis_mask(axis, bounds)
    return axis if mask is None else axis[mask]


def _axis_mask(axis: np.ndarray, bounds: Any) -> np.ndarray | None:
    mask = range_mask(
        axis,
        bounds,
        name="range options",
        empty_message="range option does not include any measure samples",
    )
    if mask.size == 0 or np.all(mask):
        return None
    return mask


def plot_measure_data(
    data: list[np.ndarray],
    datatype: str,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    *,
    title: str | None = None,
    line_labels: list[str] | None = None,
) -> Any:
    """Plot raw cached arrays (the compact contract used by ``pop_chanplot``)."""
    if datatype in LINE_MEASURES:
        return _plot_lines(data, datatype, x_axis, title=title, line_labels=line_labels)
    return _plot_image(data, datatype, x_axis, y_axis, title=title)


def _plot_lines(
    data: list[np.ndarray],
    datatype: str,
    x_axis: np.ndarray,
    *,
    title: str | None,
    line_labels: list[str] | None,
) -> Any:
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for label, values in _line_series(data, line_labels):
        ax.plot(x_axis, values, label=label)
    ax.set_xlabel("Time (ms)" if datatype == "erp" else "Frequency (Hz)")
    ax.set_ylabel("uV" if datatype == "erp" else "Power 10*log10(uV^2/Hz)")
    ax.set_title(title or f"STUDY {datatype.upper()}")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def _line_series(data: list[np.ndarray], line_labels: list[str] | None) -> list[tuple[str, np.ndarray]]:
    series = []
    labels = iter(line_labels or [])
    for group_index, values in enumerate(data, start=1):
        array = np.asarray(values, dtype=float)
        if array.ndim == 2:
            series.append((next(labels, f"Group {group_index}"), np.nanmean(array, axis=0)))
        elif array.ndim == 3:
            for component_index, component_values in enumerate(np.nanmean(array, axis=0), start=1):
                series.append((next(labels, f"IC {component_index}"), component_values))
        else:
            raise ValueError("line measure data must be 2-D or 3-D")
    return series


def _plot_image(
    data: list[np.ndarray], datatype: str, x_axis: np.ndarray, y_axis: np.ndarray, *, title: str | None
) -> Any:
    images = []
    for values in data:
        array = np.asarray(values, dtype=float)
        if array.ndim == 3:
            images.append(np.nanmean(array, axis=0))
        elif array.ndim == 4:
            images.append(np.nanmean(array, axis=(0, 1)))
        else:
            raise ValueError("time-frequency measure data must be 3-D or 4-D")
    image = np.nanmean(np.stack(images, axis=0), axis=0)
    fig, ax = plt.subplots(figsize=(7, 4.8))
    mesh = _draw_time_frequency_image(ax, image, x_axis, y_axis)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel("Frequency (Hz)")
    ax.set_title(title or f"STUDY {datatype.upper()}")
    fig.colorbar(mesh, ax=ax)
    fig.tight_layout()
    return fig


def _history_command(datatype: str, **kwargs: Any) -> str:
    if datatype in LINE_MEASURES:
        targets = ("STUDY", f"{datatype.upper()}DATA", _line_axis_name(datatype), "FIGURE")
    else:
        targets = ("STUDY", f"{datatype.upper()}DATA", f"{datatype.upper()}TIMES", f"{datatype.upper()}FREQS", "FIGURE")
    if kwargs.pop("return_stats", False):
        targets = (*targets[:-1], "PGROUP", "PCOND", "PINTER", targets[-1])
        kwargs["return_stats"] = True
    return build_python_call(targets, f"std_{datatype}plot", "STUDY", "ALLEEG", **kwargs)


def _line_axis_name(datatype: str) -> str:
    return "ERPTIMES" if datatype == "erp" else "SPECFREQS"


def _result(
    datatype: str,
    study: dict[str, Any],
    data: Any,
    x_axis: np.ndarray,
    y_axis: np.ndarray,
    statistics: StudyStatistics,
    figure: Any,
    command: str,
    *,
    return_stats: bool,
    return_com: bool,
) -> tuple[Any, ...]:
    result = (study, data, x_axis) if datatype in LINE_MEASURES else (study, data, x_axis, y_axis)
    if return_stats:
        pcond, pgroup, pinter = statistics.output()
        result = (*result, pgroup, pcond, pinter)
    result = (*result, figure)
    return (*result, command) if return_com else result


__all__ = ["default_measure_target", "plot_measure_data", "std_measureplot"]
