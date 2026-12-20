"""Cluster STUDY ICA components from a preclustering matrix."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.questdlg2 import questdlg2
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.sigprocfunc.kmeanscluster import kmeanscluster
from eegprep.functions.studyfunc._cluster_kmeans import kmeans_labels
from eegprep.functions.studyfunc._cluster_utils import checked_study_and_datasets, cluster_command
from eegprep.functions.studyfunc.robust_kmeans import robust_kmeans
from eegprep.functions.studyfunc.std_createclust import std_createclust


ALGORITHMS = ("kmeans", "kmeanscluster")


def pop_clust(
    STUDY: dict[str, Any] | None,
    ALLEEG: Any,
    *args: Any,
    algorithm: str = "kmeans",
    clus_num: int = 20,
    outliers: float = float("inf"),
    random_state: int = 0,
    gui: bool = False,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Cluster STUDY component rows in ``STUDY.etc.preclust``.

    ``algorithm="kmeanscluster"`` initializes centroids from the first
    ``clus_num`` rows. ``algorithm="kmeans"`` keeps the lowest-SSE result of
    ten seeded starts. ``Cls k`` is centroid ``k`` of that result. The dialog
    offers the two clustering methods supported by this wrapper.
    """
    study, datasets = checked_study_and_datasets(STUDY, ALLEEG)
    if args:
        if len(args) % 2:
            raise ValueError("pop_clust key/value arguments must be in pairs")
        kwargs.update({str(args[index]).lower(): args[index + 1] for index in range(0, len(args), 2)})
    algorithm = str(kwargs.pop("algorithm", algorithm)).lower()
    clus_num = int(kwargs.pop("clus_num", clus_num))
    outliers = float(kwargs.pop("outliers", outliers))
    random_state = int(kwargs.pop("random_state", random_state))
    gui = bool(kwargs.pop("gui", gui))
    if kwargs:
        raise ValueError(f"Unknown pop_clust option(s): {', '.join(sorted(kwargs))}")
    if gui:
        clusters = study.get("cluster") or []
        level = int(study.get("etc", {}).get("preclust", {}).get("clustlevel", 1))
        if (
            len(clusters) > 2
            and 1 <= level <= len(clusters)
            and (level == 1 or np.size(clusters[level - 1].get("child", [])))
        ):
            if (
                questdlg2("Clustering again will delete the last clustering results", "Warning", "Cancel", "Ok", "Ok")
                != "Ok"
            ):
                return (study, "") if return_com else study
        result = inputgui(pop_clust_dialog_spec(study), renderer=renderer)
        if result is None:
            return (study, "") if return_com else study
        algorithm = _algorithm_from_gui(result.get("algorithm"))
        clus_num = _optional_int(result.get("clus_num"), _default_cluster_count(study))
        outliers = _optional_float(result.get("outliers"), 3.0) if bool(result.get("outliers_on")) else float("inf")

    preclust = study.get("etc", {}).get("preclust")
    preclustdata = preclust.get("preclustdata") if isinstance(preclust, dict) else None
    if not isinstance(preclust, dict) or preclustdata is None or np.size(preclustdata) == 0:
        raise ValueError("No pre-clustering information, pre-cluster first")
    data = np.asarray(preclustdata, dtype=float)
    if data.ndim != 2 or data.shape[0] < 2:
        raise ValueError("Preclustering data must contain at least two components")
    if algorithm not in ALGORITHMS:
        raise NotImplementedError("pop_clust currently supports kmeans and kmeanscluster")
    if clus_num < 2:
        raise ValueError("Number of clusters must be at least 2")
    if clus_num > data.shape[0]:
        raise ValueError("Number of clusters cannot exceed the number of preclustered components")

    algorithm_provenance = ["Kmeans", clus_num]
    if np.isfinite(outliers):
        if outliers <= 0:
            raise ValueError("Outlier threshold must be greater than 0")
        labels, _centers, _sumd, _distances, _outlier_rows = robust_kmeans(
            data,
            clus_num,
            STD=outliers,
            MAXiter=5,
            method=algorithm,
            random_state=random_state,
        )
        algorithm_provenance = ["robust_kmeans", clus_num]
    else:
        if algorithm == "kmeanscluster":
            labels, _centers, _previous, _matrix = kmeanscluster(data, clus_num)
        else:
            labels, _centers = kmeans_labels(data, clus_num, random_state)
    study = std_createclust(
        study,
        datasets,
        clusterind=labels,
        algorithm=algorithm_provenance,
        name="Cls",
    )
    command = cluster_command(
        "pop_clust",
        ("STUDY",),
        "STUDY",
        "ALLEEG",
        algorithm=algorithm,
        clus_num=clus_num,
        outliers=outliers,
        random_state=random_state,
    )
    return (study, command) if return_com else study


def pop_clust_dialog_spec(STUDY: dict[str, Any]) -> DialogSpec:
    """Return the EEGLAB-like clustering algorithm dialog spec."""
    default_clusters = _default_cluster_count(STUDY)
    level = int(STUDY.get("etc", {}).get("preclust", {}).get("clustlevel", 1))
    clusters = STUDY.get("cluster") or []
    level = level if 1 <= level <= len(clusters) else 1
    name = clusters[level - 1].get("name", "ParentCluster") if clusters else "ParentCluster"
    action = "clustering" if level == 1 else "sub-clustering"
    return DialogSpec(
        title="Set clustering algorithm -- pop_clust()",
        controls=(
            ControlSpec("text", f"Performing {action} on cluster '{name}'", font_weight="bold"),
            ControlSpec("spacer"),
            ControlSpec("text", "Clustering algorithm:"),
            ControlSpec("popupmenu", "Kmeans (stat. toolbox)|Kmeanscluster (no toolbox)", tag="algorithm", value=1),
            ControlSpec("text", "Number of clusters to compute:"),
            ControlSpec("edit", tag="clus_num", value=str(default_clusters)),
            ControlSpec("spacer"),
            ControlSpec(
                "checkbox",
                "Separate outliers (enter std.)",
                tag="outliers_on",
                value=0,
                callback=CallbackSpec("toggle_enabled", {"source": "outliers_on", "targets": ("outliers",)}),
            ),
            ControlSpec("edit", tag="outliers", value="3", enabled=False),
            ControlSpec("spacer"),
        ),
        layout="supergui",
        geometry=((1,), (1,), (1, 1), (1, 0.5, 0.5), (1, 0.5, 0.5)),
        function_name="pop_clust",
        eeglab_source="functions/studyfunc/pop_clust.m",
        help_text="pop_clust",
        geomvert=(1, 0.5, 1, 1, 1),
    )


def _algorithm_from_gui(value: Any) -> str:
    try:
        index = int(value) - 1
    except (TypeError, ValueError):
        index = 0
    return ALGORITHMS[index] if 0 <= index < len(ALGORITHMS) else "kmeans"


def _default_cluster_count(study: dict[str, Any]) -> int:
    counts = [np.size(info.get("comps", [])) for info in study.get("datasetinfo", [])]
    count = int(np.ceil(np.mean(counts))) if counts else 0
    return count if count > 2 else 10


def _optional_int(value: Any, default: int) -> int:
    values = numeric_vector(value, dtype=int)
    return int(values[0]) if values.size else int(default)


def _optional_float(value: Any, default: float) -> float:
    values = numeric_vector(value, dtype=float)
    return float(values[0]) if values.size else float(default)


__all__ = ["pop_clust", "pop_clust_dialog_spec"]
