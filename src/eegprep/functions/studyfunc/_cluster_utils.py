"""Shared helpers for EEGLAB-style STUDY component clustering."""

from __future__ import annotations

from copy import deepcopy
import re
from typing import Any

import numpy as np

from eegprep.functions.miscfunc.matlab_inputs import is_matlab_empty
from eegprep.functions.popfunc.plot_utils import component_maps, python_literal
from eegprep.functions.studyfunc._study_utils import dataset_identities, measures_match_datasets, sync_study_datasets
from eegprep.functions.studyfunc.std_findsameica import std_findsameica


def checked_study_and_datasets(
    STUDY: dict[str, Any] | None, ALLEEG: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return a STUDY with datasetinfo synchronized to loaded datasets."""
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    if not datasets:
        raise ValueError("STUDY clustering requires loaded ALLEEG datasets")
    return study, datasets


def ensure_parent_cluster(study: dict[str, Any], datasets: list[dict[str, Any]]) -> dict[str, Any]:
    """Ensure ``STUDY.cluster(1)`` contains all selected ICA components."""
    study = deepcopy(study)
    clusters = cluster_list(study)
    parent = clusters[0] if clusters else normalize_cluster({})
    old_sets = sets_array(parent["sets"])
    if np.any(old_sets > len(study["datasetinfo"])):
        clusters = [parent]
        parent["child"] = []
    info = parent.get("measureinfo") or {}
    sets, comps = parent_component_layout(study, datasets, parent, allcomps=info.get("allcomps", False))
    parent.update(name=parent["name"] or "ParentCluster", sets=sets, comps=comps)
    study["cluster"] = clusters
    return study


def parent_component_layout(
    study: dict[str, Any], datasets: list[dict[str, Any]], parent: dict[str, Any], *, allcomps: bool = False
) -> tuple[list[list[float]], list[int]]:
    """Return one column per selected IC of each subject's shared decomposition."""
    infos = study["datasetinfo"]
    ordered = []
    for index, info in enumerate(infos, 1):
        eeg = dataset_for_study_set(study, datasets, index)
        ordered.append({**eeg, "subject": info.get("subject", eeg.get("subject"))})
    groups, _ = std_findsameica(ordered)
    height = max(map(len, groups), default=1)
    blocks = []
    comps = []
    selections = {}
    for group in groups:
        first = group[0] - 1
        selection = infos[first].get("comps")
        if allcomps or is_matlab_empty(selection):
            count = len(ordered[first].get("icaweights", [])) or len(ordered[first].get("icaact", []))
            if not count:
                raise ValueError(f"Dataset {first + 1} has no ICA components for STUDY clustering")
            selection = range(1, count + 1)
        selected = np.asarray(selection, dtype=int).ravel().tolist()
        selections[tuple(reversed(group))] = selected
        comps.extend(selected)
        # std_createclust.m assigns the first dataset to the last occupied row.
        block = np.full((height, len(selected)), np.nan)
        block[: len(group)] = np.asarray(group[::-1])[:, None]
        blocks.append(block)
    # EEGLAB can store subjects in a different order. Each score row follows its stored column.
    info = parent.get("measureinfo") or {}
    same_datasets = "dataset_ids" not in info or measures_match_datasets(parent, dataset_identities(study))
    if same_datasets and np.size(parent.get("comps", [])):
        stored: dict[tuple[int, ...], list[int]] = {}
        for column, comp in zip(cluster_dataset_columns(parent), parent["comps"], strict=True):
            stored.setdefault(tuple(column), []).append(comp)
        # std_substudy with rmdat off removes dataset references but retains datasetinfo.
        members = {dataset for column in stored for dataset in column}
        remaining = {
            tuple(dataset for dataset in group if dataset in members): selected
            for group, selected in selections.items()
            if members.intersection(group)
        }
        if stored == remaining:
            return parent["sets"], parent["comps"]
    return np.concatenate(blocks, axis=1).tolist(), comps


def cluster_list(study: dict[str, Any]) -> list[dict[str, Any]]:
    """Return normalized STUDY cluster dictionaries."""
    value = study.get("cluster")
    if isinstance(value, dict):
        value = [value]
    if not isinstance(value, list) or not value:
        value = [{"name": "ParentCluster", "sets": [], "comps": [], "child": [], "parent": []}]
    return [normalize_cluster(cluster) for cluster in value if isinstance(cluster, dict)]


def normalize_cluster(cluster: dict[str, Any]) -> dict[str, Any]:
    """Return one cluster with list-shaped EEGLAB fields."""
    output = deepcopy(cluster)
    output.setdefault("name", "")
    output.setdefault("sets", [])
    output.setdefault("comps", [])
    output.setdefault("parent", [])
    output.setdefault("child", [])
    # EEGLAB pads columns with NaN when ICA groups contain different numbers of datasets.
    sets = sets_array(output.get("sets"))
    output["sets"] = sets.astype(int).tolist() if np.isfinite(sets).all() else sets.tolist()
    comps = output.get("comps")
    if isinstance(comps, np.ndarray):
        comps = [] if comps.size == 0 else comps
    elif not comps:
        comps = []
    output["comps"] = [int(item) for item in np.asarray(comps, dtype=int).ravel().tolist()]
    output["parent"] = _string_list(output.get("parent"))
    output["child"] = _string_list(output.get("child"))
    output.setdefault("preclust", {"preclustparams": [], "preclustdata": []})
    return output


def cluster_at(study: dict[str, Any], cluster_index: int) -> dict[str, Any]:
    """Return a normalized 1-based cluster snapshot.

    The returned dictionary is a deepcopy-normalized snapshot; mutating it does
    not update ``study`` until callers assign it back into ``STUDY.cluster``.
    """
    clusters = cluster_list(study)
    if cluster_index < 1 or cluster_index > len(clusters):
        raise ValueError(f"cluster index must be 1-based and within 1..{len(clusters)}")
    return clusters[cluster_index - 1]


def sets_array(value: Any) -> np.ndarray:
    """Return EEGLAB cluster sets as ``rows x components``."""
    if value is None:
        return np.empty((1, 0), dtype=int)
    if isinstance(value, np.ndarray) and value.size == 0:
        return np.empty((1, 0), dtype=int)
    if isinstance(value, (list, tuple)) and len(value) == 0:
        return np.empty((1, 0), dtype=int)
    array = np.asarray(value, dtype=float)
    if array.ndim == 0:
        array = array.reshape(1, 1)
    elif array.ndim == 1:
        array = array.reshape(1, -1)
    return array


def first_cluster_set(sets: np.ndarray, index: int) -> int:
    """Return the first surviving dataset in a column after std_substudy."""
    column = sets[:, index]
    return int(column[np.isfinite(column)][0])


def preclust_components(sets: np.ndarray, comps: np.ndarray) -> list[dict[str, int]]:
    """Identify the dataset and component for each preclustering row."""
    return [{"set": first_cluster_set(sets, index), "comp": int(comp)} for index, comp in enumerate(comps)]


def cluster_dataset_columns(cluster: dict[str, Any]) -> list[list[int]]:
    """List each component's dataset IDs in stored order, omitting NaN padding."""
    sets = sets_array(cluster["sets"])
    if sets.shape[1] != len(cluster["comps"]):
        raise ValueError("STUDY.cluster sets and comps lengths do not match")
    return [column[np.isfinite(column)].astype(int).tolist() for column in sets.T]


def shared_cluster_components(
    study: dict[str, Any],
) -> list[tuple[int, str, int, str, list[tuple[int, int]]]]:
    """Return unrelated STUDY cluster pairs beyond cluster 1 that share ICA components."""
    raw = study.get("cluster")
    if not isinstance(raw, list):
        return []
    clusters = [item for item in raw if isinstance(item, dict)]
    if len(clusters) <= 1:
        return []

    names: list[str] = []
    by_name: dict[str, list[int]] = {}
    members: list[set[tuple[int, int]]] = []
    for idx, cluster in enumerate(clusters):
        raw_name = cluster.get("name")
        name = "" if is_matlab_empty(raw_name) else str(raw_name)
        names.append(name)
        if name:
            by_name.setdefault(name, []).append(idx)

        raw_sets = cluster.get("sets")
        raw_comps = cluster.get("comps")
        if is_matlab_empty(raw_sets) or is_matlab_empty(raw_comps):
            members.append(set())
            continue
        sets = sets_array(raw_sets)
        comps = np.asarray(raw_comps, dtype=float).ravel()
        pairs: set[tuple[int, int]] = set()
        for col in range(min(sets.shape[1], comps.size)):
            comp = comps[col]
            if np.isnan(comp):
                continue
            for dataset in sets[:, col]:
                if not np.isnan(dataset):
                    pairs.add((int(dataset), int(comp)))
        members.append(pairs)

    direct_parents: list[set[int]] = [set() for _ in clusters]
    for idx, cluster in enumerate(clusters):
        for parent_name in _string_list(cluster.get("parent")):
            for parent_idx in by_name.get(parent_name, ()):
                if parent_idx != idx:
                    direct_parents[idx].add(parent_idx)
        for child_name in _string_list(cluster.get("child")):
            for child_idx in by_name.get(child_name, ()):
                if child_idx != idx:
                    direct_parents[child_idx].add(idx)

    ancestors: list[set[int]] = []
    for idx in range(len(clusters)):
        seen: set[int] = set()
        stack = list(direct_parents[idx])
        while stack:
            parent_idx = stack.pop()
            if parent_idx == idx or parent_idx in seen:
                continue
            seen.add(parent_idx)
            stack.extend(direct_parents[parent_idx])
        ancestors.append(seen)

    overlaps: list[tuple[int, str, int, str, list[tuple[int, int]]]] = []
    for idx_i in range(1, len(clusters)):
        for idx_j in range(idx_i + 1, len(clusters)):
            if idx_j in ancestors[idx_i] or idx_i in ancestors[idx_j]:
                continue
            shared = sorted(members[idx_i] & members[idx_j])
            if shared:
                overlaps.append((idx_i + 1, names[idx_i], idx_j + 1, names[idx_j], shared))
    return overlaps


def dataset_for_study_set(study: dict[str, Any], datasets: list[dict[str, Any]], study_set: int) -> dict[str, Any]:
    """Return the ALLEEG dataset for a 1-based STUDY datasetinfo index."""
    infos = study.get("datasetinfo") or []
    if study_set < 1 or study_set > len(infos):
        raise ValueError(f"cluster set index {study_set} is outside STUDY.datasetinfo")
    dataset_index = int(infos[study_set - 1].get("index") or study_set)
    if dataset_index < 1 or dataset_index > len(datasets):
        raise ValueError(f"STUDY.datasetinfo({study_set}).index is outside ALLEEG")
    return datasets[dataset_index - 1]


def rows_for_cluster(
    study: dict[str, Any], datasets: list[dict[str, Any]], cluster_index: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return cluster row sets and component numbers."""
    study = ensure_parent_cluster(study, datasets)
    cluster = cluster_at(study, cluster_index)
    sets = sets_array(cluster.get("sets"))
    comps = np.asarray(cluster.get("comps") or [], dtype=int).ravel()
    if sets.shape[1] != comps.size:
        raise ValueError("STUDY.cluster sets and comps lengths do not match")
    if comps.size == 0:
        raise ValueError("Selected STUDY cluster contains no components")
    return sets, comps


def next_cluster_number(clusters: list[dict[str, Any]], prefix: str | None = None) -> int:
    """Return the next trailing numeric cluster suffix."""
    highest = 0
    prefix_lower = str(prefix).lower() if prefix is not None else None
    for cluster in clusters:
        name = str(cluster.get("name") or "")
        if prefix_lower is not None and not name.lower().startswith(f"{prefix_lower} "):
            continue
        match = re.search(r"(\d+)\s*$", name)
        if match:
            highest = max(highest, int(match.group(1)))
    return highest + 1


def trailing_cluster_number(name: str) -> str:
    """Return a cluster name's trailing number or an empty string."""
    match = re.search(r"(\d+)\s*$", str(name or ""))
    return match.group(1) if match else ""


def cluster_command(function_name: str, targets: tuple[str, ...], *args: str, **kwargs: Any) -> str:
    """Build a pasteable Python STUDY history command."""
    pieces = list(args)
    pieces.extend(f"{key}={python_literal(value)}" for key, value in kwargs.items() if not _empty_history(value))
    return f"{', '.join(targets)} = {function_name}({', '.join(pieces)})"


def remove_child_clusters(study: dict[str, Any], parent_index: int) -> dict[str, Any]:
    """Remove non-outlier child clusters below the selected clustering level."""
    study = deepcopy(study)
    clusters = cluster_list(study)
    parent_name = clusters[parent_index - 1].get("name")
    if parent_index == 1:
        clusters = [clusters[0]]
    else:
        clusters = [
            cluster
            for index, cluster in enumerate(clusters, start=1)
            if index == parent_index
            or parent_name not in _string_list(cluster.get("parent"))
            or str(cluster.get("name") or "").lower().startswith(("notclust", "outlier"))
        ]
    clusters[parent_index - 1]["child"] = []
    study["cluster"] = clusters
    return study


def component_label(study: dict[str, Any], sets: np.ndarray, comps: np.ndarray, row: int) -> str:
    """Return an EEGLAB-like component label for cluster dialogs."""
    study_set = first_cluster_set(sets, row)
    info = (study.get("datasetinfo") or [{}])[study_set - 1]
    subject = str(info.get("subject") or f"S{study_set}")
    return f"{subject}, IC {int(comps[row])}"


def cluster_summary(study: dict[str, Any]) -> list[str]:
    """Return human-readable cluster rows."""
    rows = []
    for index, cluster in enumerate(cluster_list(study), start=1):
        rows.append(f"{index}: {cluster.get('name') or ''} ({len(cluster.get('comps') or [])} ICs)")
    return rows


def _string_list(value: Any) -> list[str]:
    if value is None or (isinstance(value, str) and value == "") or (isinstance(value, np.ndarray) and value.size == 0):
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if str(item)]
    return [str(value)]


def _empty_history(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    if isinstance(value, np.ndarray):
        return value.size == 0
    return isinstance(value, (list, tuple, dict, set)) and len(value) == 0


__all__ = [
    "checked_study_and_datasets",
    "cluster_at",
    "cluster_command",
    "cluster_list",
    "cluster_summary",
    "component_label",
    "component_maps",
    "dataset_for_study_set",
    "ensure_parent_cluster",
    "next_cluster_number",
    "normalize_cluster",
    "remove_child_clusters",
    "rows_for_cluster",
    "sets_array",
    "shared_cluster_components",
    "trailing_cluster_number",
]
