"""Check STUDY metadata consistency."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from eegprep.functions.studyfunc._cluster_utils import sets_array, shared_cluster_components
from eegprep.functions.studyfunc._study_utils import (
    _empty_value,
    count_datasets_without_epochs,
    store_consistency,
    sync_study_datasets,
    trialinfo_rows,
)
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_maketrialinfo import _trialinfo_from_events

logger = logging.getLogger(__name__)


def std_checkset(
    STUDY: dict[str, Any] | None,
    ALLEEG: list[dict[str, Any]] | None,
    *,
    return_com: bool = False,
) -> Any:
    """Normalize a STUDY dict and refresh dataset/design consistency metadata.

    Logs a warning for each design that loses subjects, when datasets are
    removed after clustering, when trial labels are removed, or for each pair
    of unrelated clusters that share an ICA component.
    """
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    _remove_unmatched_trialinfo(study, datasets)
    if not study.get("design") and study.get("datasetinfo"):
        study, _command = std_makedesign(study, datasets, 1, return_com=True)
    elif study.get("design") and not study.get("currentdesign"):
        study["currentdesign"] = 1
    _prune_removed_design_subjects(study)
    _reset_out_of_range_clusters(study)
    study = store_consistency(study, datasets)
    for i, name_i, j, name_j, shared in shared_cluster_components(study):
        dataset, component = shared[0]
        logger.warning(
            "clusters %d (%s) and %d (%s) share %d component(s), for example component %d of dataset %d",
            i,
            name_i,
            j,
            name_j,
            len(shared),
            component,
            dataset,
        )
    command = "STUDY, ALLEEG = std_checkset(STUDY, ALLEEG)" if return_com else ""
    return (study, datasets, command) if return_com else (study, datasets)


def std_checkdatasetinfo(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Return STUDY.datasetinfo consistency checks for loaded datasets."""
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    if "dataset_consistency" not in study["etc"]["eegprep"]:
        study = store_consistency(study, datasets)
    return study["etc"]["eegprep"]["dataset_consistency"]


def _remove_unmatched_trialinfo(study: dict[str, Any], datasets: list[dict[str, Any]]) -> None:
    """Remove all trial labels where std_checkset.m rebuilds them while a dataset lacks epochs."""
    if not count_datasets_without_epochs(datasets):
        return
    infos = study["datasetinfo"]
    label_counts = [len(trialinfo_rows(info.get("trialinfo"))) for info in infos]
    trial_counts = [int(eeg.get("trials", 1) or 1) for eeg in datasets]
    changed = any(labels and labels != trials for labels, trials in zip(label_counts, trial_counts))
    unlabeled = [eeg for eeg, labels in zip(datasets, label_counts) if not labels]
    partial = any(label_counts) and any(
        _empty_value(eeg.get("epoch")) or _trialinfo_from_events(eeg) for eeg in unlabeled
    )
    if study.get("design") and not changed and not partial:
        return
    if any(label_counts):
        logger.warning(
            "Some datasets lack epoch information, so the STUDY trial labels cannot be rebuilt. "
            "Removing all STUDY trial labels, including manual ratings."
        )
    for info in infos:
        info.pop("trialinfo", None)


def _prune_removed_design_subjects(study: dict[str, Any]) -> None:
    subjects = study.get("subject") or []
    if not subjects:
        return
    allowed = {str(subject) for subject in subjects}
    designs = study.get("design")
    if isinstance(designs, dict):
        designs = [designs]
    if not isinstance(designs, list):
        return
    for design in designs:
        if not isinstance(design, dict):
            continue
        cases = design.get("cases")
        if not isinstance(cases, dict):
            continue
        raw_values = cases.get("value")
        if isinstance(raw_values, np.ndarray):
            values = raw_values.tolist()
        elif isinstance(raw_values, (list, tuple)):
            values = list(raw_values)
        else:
            continue
        if any(str(item) not in allowed for item in values):
            logger.warning("Fixing STUDY design to account for removed subjects")
            cases["value"] = [item for item in values if str(item) in allowed]


def _reset_out_of_range_clusters(study: dict[str, Any]) -> None:
    dataset_count = len(study.get("datasetinfo") or [])
    if not dataset_count:
        return
    clusters = study.get("cluster")
    if isinstance(clusters, dict):
        clusters = [clusters]
    if not isinstance(clusters, list) or not clusters or not isinstance(clusters[0], dict):
        return
    parent_sets = sets_array(clusters[0].get("sets"))
    if parent_sets.size and float(np.nanmax(parent_sets)) > dataset_count:
        logger.warning("Some datasets had been removed from the STUDY, clusters have been reinitialized")
        study["cluster"] = [{**clusters[0], "sets": [], "comps": [], "child": []}]


__all__ = ["std_checkdatasetinfo", "std_checkset"]
