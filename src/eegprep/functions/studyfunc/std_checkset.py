"""Check STUDY metadata consistency."""

from __future__ import annotations

import logging
from typing import Any

from eegprep.functions.studyfunc._cluster_utils import shared_cluster_components
from eegprep.functions.studyfunc._study_utils import store_consistency, sync_study_datasets
from eegprep.functions.studyfunc.std_makedesign import std_makedesign

logger = logging.getLogger(__name__)


def std_checkset(
    STUDY: dict[str, Any] | None,
    ALLEEG: list[dict[str, Any]] | None,
    *,
    return_com: bool = False,
) -> Any:
    """Normalize a STUDY dict and refresh dataset/design consistency metadata.

    Resets ``STUDY.cluster`` to an empty parent cluster with a warning when a dataset
    was removed from ``ALLEEG``. Logs a warning for each pair of unrelated clusters
    that share an ICA component.
    """
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    if not study.get("design") and study.get("datasetinfo"):
        study, _command = std_makedesign(study, datasets, 1, return_com=True)
    elif study.get("design") and not study.get("currentdesign"):
        study["currentdesign"] = 1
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


__all__ = ["std_checkdatasetinfo", "std_checkset"]
