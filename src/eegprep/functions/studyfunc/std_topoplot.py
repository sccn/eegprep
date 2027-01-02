"""Plot STUDY component-cluster scalp maps."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._matlab_fields import normalize_icachansind
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.sigprocfunc.topoplot import topoplot
from eegprep.functions.studyfunc._cluster_utils import cluster_list, sets_array
from eegprep.functions.studyfunc._study_utils import build_python_call, ensure_study
from eegprep.functions.studyfunc.std_readdata import std_readtopo


_POLARITY_RADIUS = 0.55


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
        output_figure = _plot_selection(records[0], positions, datasets, figure, plotrad)
    elif mode == "together":
        output_figure = _plot_centroids(records, datasets, figure, plotrad)
    else:
        output_figure = _plot_components(records, datasets, figure, plotrad)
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
    _study, raw, _channel_axis = std_readtopo(study, datasets, clusters=cluster_index)
    maps = np.asarray(raw[0], dtype=float)
    cluster = cluster_list(study)[cluster_index - 1]
    sets = sets_array(cluster.get("sets")).astype(int)
    if maps.ndim == 3:
        present = ~np.isnan(maps).all(axis=2)
        dataset_indices = np.nonzero(present)[0]
        maps = maps[present]
    else:
        dataset_indices = sets[0] - 1
    if maps.ndim != 2 or maps.shape[0] == 0:
        raise ValueError(f"cluster {cluster_index} contains no cached scalp maps")
    locations = {index: _ica_locations(datasets[index]) for index in np.unique(dataset_indices)}
    aligned, polarity, grids, topox, topoy = _align_polarity(maps, [locations[index] for index in dataset_indices])
    comps = np.asarray(cluster.get("comps") or [], dtype=int).ravel()
    name = str(cluster.get("name") or f"Cluster {cluster_index}")
    title = None if len(aligned) != sets.shape[1] else f"{name} ({np.unique(sets[0]).size} Ss, {comps.size} ICs)"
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
        "name": name,
        "title": title,
        "maps": aligned,
        "centroid": np.nanmean(aligned, axis=0),
        "polarity": polarity,
        "grids": grids,
        "topox": topox,
        "topoy": topoy,
        "labels": labels,
    }


def _ica_locations(dataset: dict[str, Any]) -> list[dict[str, Any]]:
    locations = chanlocs_as_list(dataset.get("chanlocs"))
    indices = normalize_icachansind(dataset.get("icachansind"), nbchan=len(locations))
    return [locations[index] for index in indices] if indices.size else locations


def _align_polarity(
    maps: np.ndarray, locations: list[list[dict[str, Any]]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grids = []
    for values, locs in zip(maps, locations, strict=True):
        _, grid, _, xi, yi = topoplot(values, locs, noplot="on", plotrad=_POLARITY_RADIUS, intrad=_POLARITY_RADIUS)
        grids.append(grid)
    # std_readtopoclust samples grid(1:4:end) in MATLAB column order.
    samples = np.stack([grid.ravel(order="F")[::4] for grid in grids])
    samples = samples[:, ~np.isnan(samples).any(axis=0)]
    polarity = np.ones(len(maps), dtype=int)
    for _ in range(3):
        reference = samples.mean(axis=0)
        if reference.size < 2 or np.ptp(reference) == 0:
            break
        for index, grid in enumerate(samples):
            if np.ptp(grid) and np.corrcoef(reference, grid)[0, 1] < 0:
                grid *= -1
                polarity[index] *= -1
    # Python topoplot returns the coordinate meshes in the opposite order to EEGLAB.
    return maps * polarity[:, None], polarity, np.stack(grids) * polarity[:, None, None], yi[:, :1], xi[:, :1]


def _cache_cluster_maps(study: dict[str, Any], records: list[dict[str, Any]]) -> None:
    clusters = deepcopy(cluster_list(study))
    for record in records:
        cluster = clusters[record["index"] - 1]
        grids = record["grids"]
        # Match std_readtopoclust's division order and propagate missing pixels.
        mean = grids[0] / len(grids)
        for grid in grids[1:]:
            mean += grid / len(grids)
        cluster["topo"] = mean.tolist()
        cluster["topoall"] = grids.tolist()
        cluster["topox"] = record["topox"].tolist()
        cluster["topoy"] = record["topoy"].tolist()
        cluster["topopol"] = record["polarity"].tolist()
    study["cluster"] = clusters
    study["saved"] = "no"


def _plot_centroids(records: list[dict[str, Any]], datasets: list[dict[str, Any]], figure: Any, plotrad: float) -> Any:
    rows, columns = _grid(len(records))
    fig = _figure(figure, rows, columns)
    axes = _axes(fig, rows, columns)
    chanlocs = chanlocs_as_list(datasets[0].get("chanlocs"))
    for axis, record in zip(axes.flat, records):
        _draw_topography(axis, record["centroid"], chanlocs, plotrad)
        axis.set_title(record["title"] or f"{record['name']} ({record['maps'].shape[0]} ICs)")
    _hide_unused(axes, len(records))
    fig.suptitle("Average scalp map for all clusters" if len(records) > 1 else records[0]["name"])
    setattr(fig, "eegprep_plot_metadata", {"mode": "centroid", "clusters": [record["index"] for record in records]})
    fig.tight_layout()
    return fig


def _plot_selection(
    record: dict[str, Any], positions: np.ndarray, datasets: list[dict[str, Any]], figure: Any, plotrad: float
) -> Any:
    rows, columns = _grid(len(positions))
    fig = _figure(figure, rows, columns)
    axes = _axes(fig, rows, columns)
    chanlocs = chanlocs_as_list(datasets[0].get("chanlocs"))
    for axis, position in zip(axes.flat, positions):
        _draw_topography(axis, record["maps"][position], chanlocs, plotrad)
        axis.set_title(f"{record['labels'][position]}, {record['name']}")
    _hide_unused(axes, len(positions))
    setattr(fig, "eegprep_plot_metadata", {"mode": "components", "clusters": [record["index"]]})
    fig.tight_layout()
    return fig


def _plot_components(records: list[dict[str, Any]], datasets: list[dict[str, Any]], figure: Any, plotrad: float) -> Any:
    count = sum(record["maps"].shape[0] + 1 for record in records)
    rows, columns = _grid(count)
    fig = _figure(figure, rows, columns)
    axes = _axes(fig, rows, columns)
    chanlocs = chanlocs_as_list(datasets[0].get("chanlocs"))
    position = 0
    for record in records:
        _draw_topography(axes.flat[position], record["centroid"], chanlocs, plotrad)
        axes.flat[position].set_title(record["title"] or f"{record['name']} mean")
        position += 1
        for values, label in zip(record["maps"], record["labels"]):
            _draw_topography(axes.flat[position], values, chanlocs, plotrad)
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


def _draw_topography(axis: Any, values: np.ndarray, chanlocs: list[dict[str, Any]], plotrad: float) -> None:
    if len(chanlocs) != values.size:
        raise ValueError("component scalp-map length does not match ALLEEG channel locations")
    grid = topoplot(values, chanlocs, axes=axis, colorbar=False, plotrad=plotrad, intrad=plotrad)[1]
    # EEGLAB's toporeplot uses the exact grid peak without topoplot's 5% margin.
    limit = np.nanmax(np.abs(grid))
    axis.images[0].set_clim(-limit, limit)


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
