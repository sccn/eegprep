"""Create STUDY trialinfo rows from loaded EEG datasets."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from eegprep.functions.studyfunc._study_utils import _event_rows, sync_study_datasets, trialinfo_from_eeg


def std_maketrialinfo(
    STUDY: dict[str, Any] | None,
    ALLEEG: list[dict[str, Any]] | None,
) -> tuple[dict[str, Any], list[list[dict[str, Any]]]]:
    """Populate STUDY and EEG trial information from each time-locking event.

    If an epoch lacks a matching event, clear that dataset's saved labels
    from both STUDY and EEG, including labels entered by hand.
    """
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    alltrialinfo: list[list[dict[str, Any]]] = []
    for index, eeg in enumerate(datasets):
        rows = trialinfo_from_eeg(eeg)
        alltrialinfo.append(rows)
        info = study["datasetinfo"][index]
        if rows:
            eeg["trialinfo"] = deepcopy(rows)
            info["trialinfo"] = rows
        elif int(eeg.get("trials", 1) or 1) > 1 and _event_rows(eeg.get("event")):
            eeg.pop("trialinfo", None)
            if "trialinfo" in info:
                info["trialinfo"] = []
    return study, alltrialinfo


__all__ = ["std_maketrialinfo"]
