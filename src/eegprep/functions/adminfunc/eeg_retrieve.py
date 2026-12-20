"""Retrieve datasets from an EEGLAB-like ALLEEG list."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.storage import dataset_with_loaded_data, offload_storedisk_datasets, storedisk_enabled
from eegprep.functions.miscfunc.matlab_inputs import as_dataset_list, matlab_ints
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset


def _retrieve_dataset(dataset: dict[str, Any], *, load_string_data: bool) -> dict[str, Any]:
    loaded = dataset_with_loaded_data(dataset)
    if load_string_data and isinstance(loaded.get("data"), str) and loaded["data"]:
        loaded = eeg_checkset(loaded, "loaddata")
    return loaded


def eeg_retrieve(
    ALLEEG: list[dict[str, Any]] | None,
    index: int | list[int] | tuple[int, ...],
) -> tuple[dict[str, Any] | list[dict[str, Any]], list[dict[str, Any]], int | list[int]]:
    """Return dataset(s) from ``ALLEEG`` using EEGLAB-facing 1-based indices.

    Scalar index ``0`` returns an empty EEG dataset and leaves ``ALLEEG``
    unchanged, matching EEGLAB's no-current-dataset state. ``ALLEEG`` may be a
    struct array. A numeric array of indices selects several datasets.
    """
    alleeg = as_dataset_list(ALLEEG)
    index = _normalize_requested_index(index)
    if isinstance(index, (list, tuple)):
        indices = [int(item) for item in index]
        load_string_data = len(indices) <= 1 or not storedisk_enabled()
        datasets = [_retrieve_dataset(_dataset_at(alleeg, item), load_string_data=load_string_data) for item in indices]
        for item, dataset in zip(indices, datasets):
            if _is_occupied(alleeg, item):
                alleeg[item - 1] = deepcopy(dataset)
        offload_storedisk_datasets(alleeg, set(indices))
        return datasets, alleeg, indices
    current = int(index)
    dataset = _retrieve_dataset(_dataset_at(alleeg, current), load_string_data=True)
    if _is_occupied(alleeg, current):
        alleeg[current - 1] = deepcopy(dataset)
    offload_storedisk_datasets(alleeg, {current})
    return dataset, alleeg, current


def _normalize_requested_index(index: Any) -> Any:
    if isinstance(index, np.ndarray):
        ints = matlab_ints(index)
        if ints is None:
            raise TypeError("eeg_retrieve index must be an integer or a vector of integers")
        if index.size == 1:
            return ints[0]
        return ints
    return index


def _is_occupied(alleeg: list[dict[str, Any]], index: int) -> bool:
    """Return whether ``index`` addresses a dataset rather than a deleted (empty) slot.

    Retrieving a deleted slot yields ``eeg_emptyset()``; writing that back would turn the
    empty slot into a real dataset and resurrect it in the Datasets menu.
    """
    return 1 <= index <= len(alleeg) and bool(alleeg[index - 1])


def _dataset_at(alleeg: list[dict[str, Any]], index: int) -> dict[str, Any]:
    if index == 0:
        return eeg_emptyset()
    if index < 0:
        raise ValueError("EEGLAB dataset indices are 1-based")
    try:
        dataset = alleeg[index - 1]
    except IndexError as exc:
        raise IndexError(f"No dataset at EEGLAB index {index}") from exc
    return dataset if dataset else eeg_emptyset()
