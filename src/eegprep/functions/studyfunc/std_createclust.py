"""Create EEGLAB-style STUDY component clusters."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from eegprep.functions.studyfunc._cluster_utils import (
    checked_study_and_datasets,
    cluster_command,
    cluster_list,
    ensure_parent_cluster,
    next_cluster_number,
    remove_child_clusters,
    rows_for_cluster,
)


def std_createclust(
    STUDY: dict[str, Any] | None,
    ALLEEG: Any,
    *,
    clusterind: Any,
    algorithm: Any = None,
    name: str = "Cls",
    parentcluster: str = "off",
    ignore0: str = "off",
    return_com: bool = False,
) -> Any:
    """Create child clusters from one cluster label per preclustering row."""
    original, datasets = checked_study_and_datasets(STUDY, ALLEEG)
    study = ensure_parent_cluster(original, datasets)
    labels = np.asarray(clusterind, dtype=int).ravel()
    if labels.size == 0:
        raise ValueError("std_createclust requires clusterind labels")
    pre = study.get("etc", {}).get("preclust", {})
    parent_index = 1 if parentcluster == "on" else int(pre.get("clustlevel", 1))
    sets, comps = rows_for_cluster(study, datasets, parent_index)

    preclustdata = np.asarray(pre.get("preclustdata", []), dtype=float)
    if preclustdata.size:
        changed = False
        if parent_index == 1:
            if "sets" in pre and "preclustcomps" in pre:
                prior_sets = np.asarray(pre["sets"])
                prior_comps = [item["comp"] for item in pre["preclustcomps"]]
                # With rmdat off, std_substudy leaves the full score matrix in etc.
                if np.setdiff1d(np.arange(1, len(datasets) + 1), sets).size and prior_sets.shape[1] == len(
                    preclustdata
                ):
                    included = np.isin(prior_sets, sets)
                    keep = included.any(axis=0)
                    prior_sets = np.where(included, prior_sets, np.nan)[:, keep]
                    prior_comps = np.asarray(prior_comps)[keep]
                    preclustdata = preclustdata[keep]
            else:
                stored = cluster_list(original)[0]
                prior_sets, prior_comps = stored["sets"], stored["comps"]
            changed |= not np.array_equal(prior_sets, sets, equal_nan=True)
            changed |= not np.array_equal(prior_comps, comps)
        if changed or preclustdata.shape[0] != comps.size:
            raise ValueError("Cluster membership changed. Run std_preclust again before assigning labels.")
    if labels.size != comps.size:
        raise ValueError("clusterind length must match the selected parent cluster components")
    preclustparams = pre.get("preclustparams", [])
    study = remove_child_clusters(study, parent_index)
    clusters = cluster_list(study)
    parent = clusters[parent_index - 1]
    parent_name = str(parent.get("name") or "ParentCluster")
    next_number = next_cluster_number(clusters, prefix=name)
    next_outlier_number = next_cluster_number(clusters, prefix="outlier")
    labels_to_make = [label for label in sorted(set(labels.tolist())) if label > 0 or ignore0 == "off"]
    parent["child"] = []

    for label in labels_to_make:
        selected = np.flatnonzero(labels == label)
        if selected.size == 0:
            continue
        if label == 0:
            cluster_name = f"outlier {next_outlier_number}"
            next_outlier_number += 1
        else:
            cluster_name = f"{name} {next_number}"
            next_number += 1
        entry: dict[str, Any] = {
            "name": cluster_name,
            "sets": sets[:, selected].tolist(),
            "comps": comps[selected].astype(int).tolist(),
            "parent": [parent_name],
            "child": [],
            "algorithm": algorithm or [],
            "preclust": {
                "preclustparams": deepcopy(preclustparams),
                "preclustdata": preclustdata[selected, :].tolist() if preclustdata.size else [],
            },
        }
        clusters.append(entry)
        parent["child"].append(cluster_name)

    clusters[parent_index - 1] = parent
    study = deepcopy(study)
    study["cluster"] = clusters
    study["saved"] = "no"
    command = cluster_command(
        "std_createclust",
        ("STUDY",),
        "STUDY",
        "ALLEEG",
        clusterind=labels.tolist(),
        algorithm=algorithm,
        name=name,
        parentcluster=parentcluster,
        ignore0=ignore0,
    )
    return (study, command) if return_com else study


__all__ = ["std_createclust"]
