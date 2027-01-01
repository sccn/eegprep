"""Plot STUDY component-cluster scalp maps."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.sigprocfunc.topoplot import _contour_levels, _draw_head
from eegprep.functions.studyfunc._cluster_utils import cluster_list, sets_array
from eegprep.functions.studyfunc._study_utils import build_python_call, ensure_study
from eegprep.functions.studyfunc.std_readdata import std_readtopo


_HEAD_RADIUS = 0.5
_GRID_EXTENT = (-_HEAD_RADIUS, _HEAD_RADIUS, -_HEAD_RADIUS, _HEAD_RADIUS)
_NUM_CONTOURS = 6
_CONTOUR_COLOR = (0.2, 0.2, 0.2)


def std_topoplot(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    *args: Any,
    clusters: Any = "all",
    components: Any = None,
    mode: str = "together",
    figure: str | bool = "on",
    plotrad: float = 0.5,
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Plot polarity-aligned cluster centroids or their component maps.

    Cluster indices and member positions are 1-based. For one cluster, numeric
    ``components`` (or ``comps``) selects only the maps to draw, in order.
    Signs, stored maps and the centroid always cover the whole cluster.
    As in EEGLAB, plotrad has no effect on the stored grids or display.
    """
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    clusters = options.pop("clusters", clusters)
    components = options.pop("components", options.pop("comps", components))
    mode = str(options.pop("mode", mode) or "together").lower()
    figure = options.pop("figure", figure)
    plotrad = float(options.pop("plotrad", plotrad))
    if "plotsubjects" in options:
        options.pop("plotsubjects")
        mode = "apart"
    if options:
        raise ValueError(f"Unknown std_topoplot option(s): {', '.join(sorted(options))}")
    mode = {"centroid": "together", "comps": "apart"}.get(mode, mode)
    if mode not in {"together", "apart"}:
        raise ValueError("mode must be 'together'/'centroid' or 'apart'/'comps'")

    study = ensure_study(STUDY)
    datasets = list(ALLEEG or [])
    if not datasets:
        raise ValueError("std_topoplot requires ALLEEG channel locations")
    selected = _cluster_indices(study, clusters)
    records = [_cluster_maps(study, datasets, index) for index in selected]
    _cache_cluster_maps(study, records)
    positions = _member_positions(components, len(records[0]["maps"])) if len(records) == 1 else None
    if positions is not None:
        output_figure = _plot_selection(records[0], positions, figure)
    elif mode == "together":
        output_figure = _plot_centroids(records, figure)
    else:
        output_figure = _plot_components(records, figure)
    command = build_python_call(
        ("STUDY", "FIGURE"),
        "std_topoplot",
        "STUDY",
        "ALLEEG",
        clusters=clusters,
        components=components,
        mode=mode,
        figure=figure,
        plotrad=plotrad,
    )
    return (study, output_figure, command) if return_com else (study, output_figure)


def _cluster_maps(study: dict[str, Any], datasets: list[dict[str, Any]], cluster_index: int) -> dict[str, Any]:
    _study, raw, x, y = std_readtopo(study, datasets, clusters=cluster_index)
    maps = np.asarray(raw[0], dtype=float)
    cluster = cluster_list(study)[cluster_index - 1]
    sets = sets_array(cluster.get("sets")).astype(int)
    if maps.ndim == 4:
        maps = maps[~np.isnan(maps).all(axis=(2, 3))]
    if maps.ndim != 3 or maps.shape[0] == 0:
        raise ValueError(f"cluster {cluster_index} contains no cached scalp maps")
    aligned, polarity = _align_polarity(maps)
    comps = np.asarray(cluster.get("comps") or [], dtype=int).ravel()
    labels = []
    for position in range(len(aligned)):
        if cluster_index == 1 or position >= comps.size or sets.size == 0:
            labels.append(f"Map {position + 1}")
            continue
        dataset_id = int(sets[0, position])
        subject = str((study.get("datasetinfo") or [{}])[dataset_id - 1].get("subject") or f"S{dataset_id}")
        labels.append(f"{subject}/IC{int(comps[position])}")
    return {
        "index": cluster_index,
        "name": str(cluster.get("name") or f"Cluster {cluster_index}"),
        "maps": aligned,
        "centroid": aligned.mean(axis=0),
        "topox": x,
        "topoy": y,
        "polarity": polarity,
        "labels": labels,
    }


def _align_polarity(maps: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    # std_readtopoclust samples grid(1:4:end) in MATLAB column order.
    grids = np.stack([grid.ravel(order="F")[::4] for grid in maps])
    grids = grids[:, ~np.isnan(grids).any(axis=0)]
    polarity = np.ones(len(maps), dtype=int)
    for _ in range(3):
        reference = grids.mean(axis=0)
        if reference.size < 2 or np.ptp(reference) == 0:
            break
        for index, grid in enumerate(grids):
            if np.ptp(grid) and np.corrcoef(reference, grid)[0, 1] < 0:
                grid *= -1
                polarity[index] *= -1
    return maps * polarity[:, None, None], polarity


def _cache_cluster_maps(study: dict[str, Any], records: list[dict[str, Any]]) -> None:
    clusters = deepcopy(cluster_list(study))
    for record in records:
        cluster = clusters[record["index"] - 1]
        cluster["topo"] = record["centroid"]
        cluster["topoall"] = record["maps"]
        cluster["topox"] = record["topox"]
        cluster["topoy"] = record["topoy"]
        cluster["topopol"] = record["polarity"].tolist()
    study["cluster"] = clusters
    study["saved"] = "no"


def _plot_centroids(records: list[dict[str, Any]], figure: Any) -> Any:
    rows, columns = _grid(len(records))
    fig = _figure(figure, rows, columns)
    axes = _axes(fig, rows, columns)
    for axis, record in zip(axes.flat, records):
        _draw_grid(axis, record["centroid"])
        axis.set_title(f"{record['name']} ({record['maps'].shape[0]} ICs)")
    _hide_unused(axes, len(records))
    fig.suptitle("Average scalp map for all clusters" if len(records) > 1 else records[0]["name"])
    setattr(fig, "eegprep_plot_metadata", {"mode": "centroid", "clusters": [record["index"] for record in records]})
    fig.tight_layout()
    return fig


def _plot_selection(record: dict[str, Any], positions: np.ndarray, figure: Any) -> Any:
    rows, columns = _grid(len(positions))
    fig = _figure(figure, rows, columns)
    axes = _axes(fig, rows, columns)
    for axis, position in zip(axes.flat, positions):
        _draw_grid(axis, record["maps"][position])
        axis.set_title(f"{record['labels'][position]}, {record['name']}")
    _hide_unused(axes, len(positions))
    setattr(fig, "eegprep_plot_metadata", {"mode": "components", "clusters": [record["index"]]})
    fig.tight_layout()
    return fig


def _plot_components(records: list[dict[str, Any]], figure: Any) -> Any:
    count = sum(record["maps"].shape[0] + 1 for record in records)
    rows, columns = _grid(count)
    fig = _figure(figure, rows, columns)
    axes = _axes(fig, rows, columns)
    position = 0
    for record in records:
        _draw_grid(axes.flat[position], record["centroid"])
        axes.flat[position].set_title(f"{record['name']} mean")
        position += 1
        for values, label in zip(record["maps"], record["labels"]):
            _draw_grid(axes.flat[position], values)
            axes.flat[position].set_title(label)
            position += 1
    _hide_unused(axes, position)
    fig.suptitle("Cluster component scalp maps")
    setattr(
        fig,
        "eegprep_plot_metadata",
        {"mode": "components", "clusters": [record["index"] for record in records]},
    )
    fig.tight_layout()
    return fig


def _draw_grid(axis: Any, grid: np.ndarray) -> None:
    # Like toporeplot, fit the whole interpolated disk inside the standard head.
    xs = linspace(-_HEAD_RADIUS, _HEAD_RADIUS, grid.shape[1])
    ys = linspace(-_HEAD_RADIUS, _HEAD_RADIUS, grid.shape[0])
    grid_x, grid_y = np.meshgrid(xs, ys)
    masked = np.array(grid, dtype=float, copy=True)
    masked[np.sqrt(grid_x**2 + grid_y**2) > _HEAD_RADIUS] = np.nan
    image = axis.imshow(masked, origin="lower", extent=_GRID_EXTENT, cmap="turbo")
    finite = masked[np.isfinite(masked)]
    if finite.size:
        low, high = float(finite.min()), float(finite.max())
        limit = max(abs(low), abs(high))
        image.set_clim(-limit, limit)
        if low < high:
            axis.contour(
                grid_x,
                grid_y,
                masked,
                levels=_contour_levels(low, high, _NUM_CONTOURS),
                colors=[_CONTOUR_COLOR],
                linewidths=0.5,
                linestyles="solid",
                zorder=2,
            )
    theta = linspace(0, 2 * np.pi, 100)
    edge = _HEAD_RADIUS * 0.99
    axis.plot(edge * np.cos(theta), edge * np.sin(theta), color=axis.figure.get_facecolor(), linewidth=2.5, zorder=3)
    _draw_head(axis)
    axis.set(xlim=(-0.6, 0.6), ylim=(-0.6, 0.65), aspect="equal")
    axis.axis("off")


def _cluster_indices(study: dict[str, Any], clusters: Any) -> list[int]:
    entries = cluster_list(study)
    if isinstance(clusters, str):
        if clusters.lower() != "all":
            raise ValueError("clusters must be numeric or 'all'")
        selected = [
            index
            for index, cluster in enumerate(entries[1:], start=2)
            if not str(cluster.get("name") or "").lower().startswith(("notclust", "parentcluster"))
        ]
        return selected or [1]
    values = numeric_vector(clusters, dtype=int)
    if values.size == 0:
        return _cluster_indices(study, "all")
    if np.any(values < 1) or np.any(values > len(entries)):
        raise ValueError(f"clusters must be 1-based and within 1..{len(entries)}")
    return values.astype(int).tolist()


def _member_positions(components: Any, count: int) -> np.ndarray | None:
    if components is None or (isinstance(components, str) and components.lower() == "all"):
        return None
    values = numeric_vector(components, dtype=int)
    if values.size == 0 or np.any(values < 1) or np.any(values > count):
        raise ValueError(f"comps must be 1-based cluster member positions within 1..{count}")
    return values - 1


def _grid(count: int) -> tuple[int, int]:
    columns = int(np.ceil(np.sqrt(count)))
    return int(np.ceil(count / columns)), columns


def _figure(value: Any, rows: int, columns: int) -> Any:
    if value is False or (isinstance(value, str) and value.lower() == "off"):
        fig = plt.gcf()
        fig.clear()
        return fig
    return plt.figure(figsize=(3.6 * columns, 3.4 * rows))


def _axes(fig: Any, rows: int, columns: int) -> np.ndarray:
    return np.asarray(
        [fig.add_subplot(rows, columns, index) for index in range(1, rows * columns + 1)], dtype=object
    ).reshape(rows, columns)


def _hide_unused(axes: np.ndarray, count: int) -> None:
    for axis in axes.flat[count:]:
        axis.set_visible(False)


__all__ = ["std_topoplot"]
