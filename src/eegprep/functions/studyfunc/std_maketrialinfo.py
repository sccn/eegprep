"""Create STUDY trialinfo rows from loaded EEG datasets."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from eegprep.functions.studyfunc._study_utils import sync_study_datasets, trialinfo_from_eeg


def std_maketrialinfo(
    STUDY: dict[str, Any] | None,
    ALLEEG: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Populate STUDY and EEG trial information from each time-locking event."""
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    alltrialinfo: list[list[dict[str, Any]]] = []
    for index, eeg in enumerate(datasets):
        rows = trialinfo_from_eeg(eeg)
        alltrialinfo.append(rows)
        if rows:
            eeg["trialinfo"] = deepcopy(rows)
        if rows and index < len(study.get("datasetinfo") or []):
            study["datasetinfo"][index]["trialinfo"] = rows
    return study, alltrialinfo


__all__ = ["std_maketrialinfo"]
