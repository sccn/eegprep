"""Select STUDY datasets and trials by independent-variable values."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.studyfunc._study_utils import (
    _empty_value,
    is_text_factor,
    sync_study_datasets,
    trialinfo_rows,
)
from eegprep.functions.studyfunc.std_indvarmatch import std_indvarmatch


def std_selectdataset(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    indvar: str | None = "",
    indvarvals: Any = None,
    verboseFlag: str = "verbose",
) -> tuple[list[int], list[list[int]]]:
    """Return selected 1-based dataset indices and trial indices.

    Dataset-level variables are matched against ``STUDY.datasetinfo``. If the
    variable is not a dataset field, trial-level values are matched against
    ``STUDY.datasetinfo[*].trialinfo`` and dataset indices with at least one
    matching trial are returned.
    """
    _ = verboseFlag
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    infos = [info for info in study.get("datasetinfo") or [] if isinstance(info, dict)]
    trialselect = _all_trials(infos, datasets)
    if _empty_value(indvar):
        return list(range(1, len(infos) + 1)), trialselect

    label = str(indvar)
    values = _selection_values(indvarvals)
    if _dataset_field_present(infos, label):
        all_values = [info.get(label) for info in infos]
        if is_text_factor(all_values):
            all_values = ["" if _empty_value(item) else item for item in all_values]
        selected: list[int] = []
        for value in values:
            selected.extend(std_indvarmatch(value, all_values))
        return _unique(selected), trialselect

    selected_trials: list[list[int]] = [[] for _info in infos]
    trial_rows = [trialinfo_rows(info.get("trialinfo")) for info in infos]
    matching_rows = {i: rows for i, rows in enumerate(trial_rows) if any(label in row for row in rows)}
    if not matching_rows:
        raise ValueError(f"Unknown STUDY independent variable: {label}")
    text = is_text_factor([row.get(label) for rows in matching_rows.values() for row in rows])
    for index, rows in matching_rows.items():
        entries = [row.get(label) for row in rows]
        if text:
            entries = ["" if _empty_value(item) else item for item in entries]
        selected_trials[index] = _unique([i for value in values for i in std_indvarmatch(value, entries)])
    selected = [index for index, trials in enumerate(selected_trials, start=1) if trials]
    return selected, selected_trials


def _selection_values(value: Any) -> list[Any]:
    if isinstance(value, str) and " - " in value:
        return [part for part in value.split(" - ") if part]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _dataset_field_present(infos: list[dict[str, Any]], label: str) -> bool:
    return any(label in info and not _empty_value(info.get(label)) for info in infos)


def _all_trials(infos: list[dict[str, Any]], datasets: list[dict[str, Any]]) -> list[list[int]]:
    selections: list[list[int]] = []
    for index, info in enumerate(infos):
        rows = trialinfo_rows(info.get("trialinfo"))
        if rows:
            selections.append(list(range(1, len(rows) + 1)))
            continue
        trials = 1
        if index < len(datasets):
            trials = int(datasets[index].get("trials", 1) or 1)
        selections.append(list(range(1, trials + 1)))
    return selections


def _unique(values: list[int]) -> list[int]:
    output: list[int] = []
    for value in values:
        value = int(value)
        if value not in output:
            output.append(value)
    return output


__all__ = ["std_selectdataset"]
