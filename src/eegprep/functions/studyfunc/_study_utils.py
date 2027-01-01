"""Shared STUDY metadata helpers."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any
import warnings

import numpy as np

from eegprep.functions.miscfunc.matlab_inputs import cell_items, is_cell, is_matlab_empty
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._file_io import channel_labels, json_safe
from eegprep.functions.popfunc.eeg_point2lat import eeg_point2lat
from eegprep.functions.popfunc.plot_utils import python_literal
from eegprep.functions.popfunc._pop_utils import parse_numeric_sequence, parse_text_tokens


TIME_LOCK_TOLERANCE_S = 0.02
_BOUND_RTOL = 1e-12
EVENT_TRIALINFO_EXCLUDE = {"latency", "urevent", "epoch"}
EPOCH_FILL_EXCLUDE = EVENT_TRIALINFO_EXCLUDE | {"type", "mffkeys", "mffkeysbackup", "begintime"}
DATASETINFO_FIELDS = ("index", "setname", "filename", "filepath", "subject", "condition", "group", "session", "run")
SUMMARY_FIELDS = ("subject", "condition", "group", "session", "run")
RESERVED_VARIABLE_FIELDS = {
    "index",
    "setname",
    "filename",
    "filepath",
    "comps",
    "trialinfo",
}
STUDY_DATA_FIELDS = (
    "data",
    "datatimes",
    "datasortvals",
    "datacontinds",
    "centroid",
    "erpdata",
    "erptimes",
    "erpdatatrials",
    "erptrialinfo",
    "specdata",
    "specfreqs",
    "specdatatrials",
    "spectrialinfo",
    "speclogtrials",
    "erspdata",
    "ersptimes",
    "erspfreqs",
    "erspdatatrials",
    "erspsubjinds",
    "erspbase",
    "erspmean",
    "ersptrialinfo",
    "itcdata",
    "itcangle",
    "itcfreqs",
    "itctimes",
    "itcdatatrials",
    "itctrialinfo",
    "itcsubjinds",
    "erpimdata",
    "erpimevents",
    "erpimtrials",
    "erpimtimes",
    "topodata",
    "topo",
    "topox",
    "topoy",
    "topoall",
    "topopol",
    "topokey",
    "dipoles",
)
MEASURE_DATA_FIELDS = {"erp": "erpdata", "spec": "specdata", "ersp": "erspdata", "itc": "itcdata", "erpim": "erpimdata"}
MEASURE_X_AXIS_FIELDS = {
    "erp": "erptimes",
    "spec": "specfreqs",
    "ersp": "ersptimes",
    "itc": "itctimes",
    "erpim": "erpimtimes",
}
MEASURE_Y_AXIS_FIELDS = {"ersp": "erspfreqs", "itc": "itcfreqs", "erpim": "erpimtrials"}


def all_channels_requested(channels: Any) -> bool:
    """Recognize empty selections and the all channels keyword."""
    return is_matlab_empty(channels) or (isinstance(channels, str) and channels == "channels")


def channel_row_lookups(dataset_labels: list[list[str]]) -> list[dict[str, int]]:
    """Return per-dataset lowercase-label-to-row maps, rejecting duplicate labels."""
    lookups: list[dict[str, int]] = []
    duplicates: dict[str, tuple[str, list[str]]] = {}
    for dataset_num, ds_labels in enumerate(dataset_labels, start=1):
        lookup: dict[str, int] = {}
        seen_duplicates: set[str] = set()
        for row, label in enumerate(ds_labels):
            key = label.lower()
            if key not in lookup:
                lookup[key] = row
            elif key not in seen_duplicates:
                seen_duplicates.add(key)
                _, sets = duplicates.setdefault(key, (ds_labels[lookup[key]], []))
                sets.append(str(dataset_num))
        lookups.append(lookup)
    if duplicates:
        duplicate_items = [
            f"{label} ({'dataset' if len(sets) == 1 else 'datasets'} {', '.join(sets)})"
            for label, sets in duplicates.values()
        ]
        raise ValueError(f"Duplicate channel label(s) in STUDY datasets: {', '.join(duplicate_items)}.")
    return lookups


def channel_groups_holding(study: dict[str, Any], field: str) -> list[dict[str, Any]]:
    """Return groups with this measure in their stored order."""
    return [group for group in study.get("changrp") or [] if isinstance(group, dict) and field in group]


def pac_dataset_identities(group: dict[str, Any]) -> list[str] | None:
    """Return the dataset identities a stored PAC was computed from, or ``None`` when none are recorded."""
    return _pac_info(group).get("dataset_ids")


def pac_request(group: dict[str, Any]) -> str | None:
    """Return the request text a stored PAC was computed with, or ``None`` when none is recorded."""
    return _pac_info(group).get("request")


def _pac_info(group: dict[str, Any]) -> dict[str, Any]:
    measureinfo = group.get("measureinfo")
    pac_info = measureinfo.get("pac") if isinstance(measureinfo, dict) else None
    return pac_info if isinstance(pac_info, dict) else {}


def _alleeg_slots(ALLEEG: Any) -> list[dict[str, Any]]:
    """Return ``ALLEEG`` as a list of slots, keeping deleted (empty ``{}``) slots in place."""
    if ALLEEG is None:
        return []
    if isinstance(ALLEEG, dict):
        return [ALLEEG]
    if not isinstance(ALLEEG, list) or not all(isinstance(item, dict) for item in ALLEEG):
        raise TypeError("ALLEEG must be a list of EEG dataset dictionaries")
    return list(ALLEEG)


def as_alleeg_list(ALLEEG: Any) -> list[dict[str, Any]]:
    """Return ``ALLEEG`` as a list of EEG dictionaries without deleted (empty) slots.

    A STUDY needs contiguous dataset numbers, so deleted slots are compacted away here.
    Use :func:`sync_study_datasets` when ``STUDY.datasetinfo`` must follow the compaction.
    """
    return [slot for slot in _alleeg_slots(ALLEEG) if slot]


def _dataset_path_key(item: Mapping[str, Any]) -> str:
    filename = "" if _empty_value(item.get("filename")) else str(item.get("filename"))
    if not filename:
        return ""
    filepath = "" if _empty_value(item.get("filepath")) else str(item.get("filepath"))
    return str(Path(filepath) / filename)


def _dataset_name_key(item: Mapping[str, Any]) -> str:
    return "" if _empty_value(item.get("setname")) else str(item.get("setname"))


def datasetinfo_rows(existing: list[dict[str, Any]], slots: list[dict[str, Any]]) -> list[int | None]:
    """Return the 0-based ``existing`` row index for each non-empty slot, or ``None`` when new."""
    occupied = [(slot_idx, slot) for slot_idx, slot in enumerate(slots) if slot]
    if not occupied:
        return []
    by_slot = len(existing) == len(slots)
    non_empty_rows = [idx for idx, row in enumerate(existing) if row]
    free = set(non_empty_rows)
    if by_slot and all(
        slot_idx in free
        and _dataset_path_key(existing[slot_idx]) == _dataset_path_key(slot)
        and _dataset_name_key(existing[slot_idx]) == _dataset_name_key(slot)
        for slot_idx, slot in occupied
    ):
        same_rows: list[int | None] = [slot_idx for slot_idx, _slot in occupied]
        return same_rows

    own_rows = [
        slot_idx if by_slot else (non_empty_rows[pos] if pos < len(non_empty_rows) else None)
        for pos, (slot_idx, _slot) in enumerate(occupied)
    ]
    matched: list[int | None] = [None] * len(occupied)
    slot_paths = [_dataset_path_key(slot) for _slot_idx, slot in occupied]
    row_paths = {idx: _dataset_path_key(existing[idx]) for idx in free}
    for path in dict.fromkeys(path for path in slot_paths if path):
        ds_positions = [pos for pos, slot_path in enumerate(slot_paths) if slot_path == path]
        row_indices = sorted(idx for idx in free if row_paths[idx] == path)
        if len(ds_positions) == len(row_indices):
            for pos, row_idx in zip(ds_positions, row_indices):
                matched[pos] = row_idx
                free.remove(row_idx)

    unmatched = [pos for pos, row_idx in enumerate(matched) if row_idx is None]
    slot_names = [_dataset_name_key(slot) for _slot_idx, slot in occupied]
    row_names = {idx: _dataset_name_key(existing[idx]) for idx in free}
    for name in dict.fromkeys(slot_names[pos] for pos in unmatched):
        ds_positions = [pos for pos in unmatched if slot_names[pos] == name]
        row_indices = sorted(idx for idx in free if row_names[idx] == name)
        if not row_indices or len(ds_positions) != len(row_indices):
            continue
        if (any(not slot_paths[pos] for pos in ds_positions) or any(not row_paths[idx] for idx in row_indices)) and all(
            not (slot_paths[pos] and row_paths[row_idx]) for pos, row_idx in zip(ds_positions, row_indices)
        ):
            for pos, row_idx in zip(ds_positions, row_indices):
                matched[pos] = row_idx
                free.remove(row_idx)

    rows_lost = not by_slot and len(non_empty_rows) > len(occupied)
    for pos, (slot_idx, slot) in enumerate(occupied):
        if matched[pos] is not None:
            continue
        if rows_lost:
            name = _dataset_name_key(slot)
            raise ValueError(
                f"Cannot match STUDY.datasetinfo rows to loaded datasets after datasets were removed "
                f"(dataset {slot_idx + 1}, setname {name!r}). Remove datasets with std_rmdat or the menu, "
                f"or rebuild the STUDY with pop_study."
            )
        own = own_rows[pos]
        if own is not None and own in free:
            matched[pos] = own
            free.remove(own)
    return matched


def sync_study_datasets(STUDY: Any, ALLEEG: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Return the STUDY with ``datasetinfo`` synchronized to the loaded datasets.

    Existing ``datasetinfo`` rows are matched to non-empty ``ALLEEG`` slots by slot
    position when unchanged, or by file path and dataset name after a removal, so each
    remaining dataset keeps its own metadata. Raises ``ValueError`` when rows were
    removed and the remaining datasets cannot be matched unambiguously.
    """
    study = ensure_study(STUDY)
    slots = _alleeg_slots(ALLEEG)
    existing = _datasetinfo_list(study.get("datasetinfo"))
    datasets = [slot for slot in slots if slot]
    if datasets or len(existing) == len(slots):
        rows = datasetinfo_rows(existing, slots)
        study["datasetinfo"] = [existing[row] if row is not None else {} for row in rows]
    elif not datasets:
        study["datasetinfo"] = [row for row in existing if row]
    return sync_datasetinfo(study, datasets), datasets


def merged_chanlocs(datasets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return unique channel locations across datasets, preserving first-seen order."""
    merged: list[dict[str, Any]] = []
    seen: set[str] = set()
    for eeg in datasets:
        for loc in chanlocs_as_list(eeg.get("chanlocs")):
            label = str(loc.get("labels") or "")
            key = label.lower() if label else repr(loc)
            if key in seen:
                continue
            seen.add(key)
            merged.append(deepcopy(loc))
    return merged


def ensure_study(STUDY: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return a STUDY dict with EEGLAB-style base fields."""
    study = deepcopy(STUDY) if isinstance(STUDY, dict) else {}
    study.setdefault("name", "")
    study.setdefault("task", "")
    study.setdefault("notes", "")
    study.setdefault("filename", "")
    study.setdefault("filepath", "")
    study.setdefault("datasetinfo", [])
    study.setdefault("subject", [])
    study.setdefault("condition", [])
    study.setdefault("group", [])
    study.setdefault("session", [])
    study.setdefault("run", [])
    study.setdefault("changrp", [])
    study.setdefault("cluster", [{"name": "ParentCluster", "sets": [], "comps": [], "child": []}])
    study.setdefault("design", [])
    study.setdefault("currentdesign", 0)
    study.setdefault("cache", [])
    study.setdefault("history", "STUDY = []")
    study.setdefault("saved", "no")
    etc = study.get("etc")
    if not isinstance(etc, dict):
        etc = {}
    etc.setdefault("version", "")
    etc.setdefault("warnmemory", 1)
    etc.setdefault("eegprep", {})
    study["etc"] = etc
    return study


def sync_datasetinfo(study: dict[str, Any], datasets: list[dict[str, Any]]) -> dict[str, Any]:
    """Keep existing STUDY condition, group, session and run values even when empty during dataset sync."""
    study = ensure_study(study)
    existing = _datasetinfo_list(study.get("datasetinfo"))
    infos: list[dict[str, Any]] = []
    for index, eeg in enumerate(datasets, start=1):
        previous = existing[index - 1] if index <= len(existing) else {}
        info = dataset_info_from_eeg(index, eeg)
        for field in ("subject", "condition", "group", "session", "run", "comps", "trialinfo"):
            if not _empty_value(previous.get(field)):
                info[field] = previous[field]
            elif field in previous and field in ("condition", "group", "session", "run"):
                info[field] = [] if field in ("session", "run") else ""
        for key, value in previous.items():
            if key not in info:
                info[key] = deepcopy(value)
        infos.append(info)
    if not datasets:
        infos = existing
        for index, info in enumerate(infos, start=1):
            info["index"] = index
    study["datasetinfo"] = infos
    refresh_study_summaries(study)
    return study


def dataset_info_from_eeg(index: int, eeg: dict[str, Any]) -> dict[str, Any]:
    """Build one STUDY.datasetinfo entry from an EEG dict."""
    subject = eeg.get("subject")
    info = {
        "index": int(index),
        "setname": str(eeg.get("setname") or ""),
        "filename": str(eeg.get("filename") or ""),
        "filepath": str(eeg.get("filepath") or ""),
        "subject": str(subject) if not _empty_value(subject) else f"S{index}",
        "condition": "" if _empty_value(eeg.get("condition")) else str(eeg.get("condition")),
        "group": "" if _empty_value(eeg.get("group")) else str(eeg.get("group")),
        "session": _normalize_optional_number(eeg.get("session")),
        "run": _normalize_optional_number(eeg.get("run")),
        "comps": _default_components(eeg),
    }
    if not _empty_value(eeg.get("task")):
        info["task"] = eeg.get("task")
    trialinfo = trialinfo_from_eeg(eeg)
    if trialinfo:
        info["trialinfo"] = trialinfo
    return info


def refresh_study_summaries(study: dict[str, Any]) -> None:
    """Refresh STUDY.subject/group/condition/session/run summary fields."""
    infos = _datasetinfo_list(study.get("datasetinfo"))
    for field in SUMMARY_FIELDS:
        study[field] = _unique_eeglab_values(info.get(field) for info in infos)


def check_datasetinfo(study: dict[str, Any], datasets: list[dict[str, Any]]) -> dict[str, Any]:
    """Return deterministic STUDY/dataset consistency details."""
    infos = _datasetinfo_list(study.get("datasetinfo"))
    result: dict[str, Any] = {
        "dataset_count": len(datasets),
        "datasetinfo_count": len(infos),
        "dataset_count_match": len(datasets) == len(infos),
        "filename_mismatches": [],
        "missing_files": [],
        "same_srate": True,
        "same_time_grid": True,
        "same_channel_count": True,
        "same_channel_labels": True,
        "same_epoch_count": True,
        "problems": [],
    }
    if len(datasets) != len(infos):
        result["problems"].append("datasetinfo count does not match ALLEEG")

    srates = [_float_or_none(eeg.get("srate")) for eeg in datasets]
    grids = [
        (
            int(eeg.get("pnts", 0) or 0),
            _float_or_none(eeg.get("srate")),
            _float_or_none(eeg.get("xmin")),
            _float_or_none(eeg.get("xmax")),
        )
        for eeg in datasets
    ]
    channel_counts = [int(eeg.get("nbchan", 0) or 0) for eeg in datasets]
    epoch_counts = [int(eeg.get("trials", 1) or 1) for eeg in datasets]
    labels = [channel_labels(eeg) for eeg in datasets]
    result["sampling_rates"] = _unique_values(srates)
    result["time_grids"] = _unique_values(grids)
    result["channel_counts"] = _unique_values(channel_counts)
    result["epoch_counts"] = _unique_values(epoch_counts)
    result["same_srate"] = len(result["sampling_rates"]) <= 1
    result["same_time_grid"] = len(result["time_grids"]) <= 1
    result["same_channel_count"] = len(result["channel_counts"]) <= 1
    result["same_epoch_count"] = len(result["epoch_counts"]) <= 1
    result["same_channel_labels"] = len({tuple(item) for item in labels}) <= 1
    for key, message in (
        ("same_srate", "datasets do not share one sampling rate"),
        ("same_time_grid", "datasets do not share one time grid"),
        ("same_channel_count", "datasets do not share one channel count"),
        ("same_channel_labels", "datasets do not share one channel-label set"),
        ("same_epoch_count", "datasets do not share one epoch count"),
    ):
        if not result[key]:
            result["problems"].append(message)

    for index, (info, eeg) in enumerate(zip(infos, datasets), start=1):
        expected = (str(eeg.get("filename") or ""), str(eeg.get("filepath") or ""))
        actual = (str(info.get("filename") or ""), str(info.get("filepath") or ""))
        if expected != actual:
            result["filename_mismatches"].append({"index": index, "study": actual, "alleeg": expected})
        path = dataset_path(info)
        if path is not None and not path.exists():
            result["missing_files"].append({"index": index, "path": str(path)})
    if result["filename_mismatches"]:
        result["problems"].append("datasetinfo filename/path does not match ALLEEG")
    if result["missing_files"]:
        result["problems"].append("one or more STUDY dataset files are missing")
    return json_safe(result)


def store_consistency(study: dict[str, Any], datasets: list[dict[str, Any]]) -> dict[str, Any]:
    """Store dataset consistency checks under STUDY.etc.eegprep."""
    study = ensure_study(study)
    study["etc"].setdefault("eegprep", {})["dataset_consistency"] = check_datasetinfo(study, datasets)
    return study


def dataset_path(info: dict[str, Any]) -> Path | None:
    """Return a dataset path from STUDY.datasetinfo when one is available."""
    filename = str(info.get("filename") or "")
    if not filename:
        return None
    path = Path(filename)
    if path.is_absolute():
        return path
    filepath = str(info.get("filepath") or "")
    return Path(filepath) / filename if filepath else path


def dataset_identities(study: dict[str, Any]) -> list[str]:
    """Return one text identity per ``STUDY.datasetinfo`` row, in dataset order."""
    identities = []
    for row in study["datasetinfo"]:
        values = []
        for field in DATASETINFO_FIELDS:
            if field == "index":
                continue
            value = row.get(field)
            values.append("" if _empty_value(value) else str(_normalize_optional_number(value)))
        identities.append(json.dumps(values))
    return identities


def measures_match_datasets(entry: dict[str, Any], dataset_ids: list[str]) -> bool:
    """Return whether a stored measure entry was computed for ``dataset_ids``."""
    info = entry.get("measureinfo")
    return isinstance(info, dict) and info.get("dataset_ids") == dataset_ids


@dataclass(frozen=True)
class AlignedComponentCache:
    """Component measure array and axes aligned to current ``STUDY.datasetinfo``."""

    data: np.ndarray
    dataset_positions: np.ndarray
    comp_positions: np.ndarray
    component_axis: np.ndarray
    pair_sets: list[int]
    pair_comps: list[int]


def _parse_stored_dataset_ids(stored_ids: Any, expected_rows: int | None) -> list[list[str]] | None:
    if not isinstance(stored_ids, list) or not stored_ids:
        return None
    if expected_rows is not None and len(stored_ids) != expected_rows:
        return None
    parsed: list[list[str]] = []
    for item in stored_ids:
        if not isinstance(item, str):
            return None
        try:
            fields = json.loads(item)
        except json.JSONDecodeError:
            return None
        if not isinstance(fields, list) or len(fields) != 8 or not all(isinstance(value, str) for value in fields):
            return None
        parsed.append(fields)
    return parsed


def stored_dataset_positions(
    study: dict[str, Any],
    entry: dict[str, Any],
    label: str,
    *,
    expected_rows: int | None = None,
) -> np.ndarray:
    """Map each current ``STUDY.datasetinfo`` row one-to-one to a stored cache row."""
    info = entry.get("measureinfo")
    stored_ids = info.get("dataset_ids") if isinstance(info, dict) else None
    parsed_stored = _parse_stored_dataset_ids(stored_ids, expected_rows)
    if parsed_stored is None or not isinstance(stored_ids, list):
        raise ValueError(
            f"Stored {label} measures were computed for a different list of datasets. Run std_precomp again."
        )
    current_ids = dataset_identities(study)
    if not current_ids:
        raise ValueError(
            f"Stored {label} measures were computed for a different list of datasets. Run std_precomp again."
        )
    matched = [-1] * len(current_ids)
    used = [False] * len(stored_ids)
    for current_idx, full_id in enumerate(current_ids):
        for stored_idx, stored_id in enumerate(stored_ids):
            if not used[stored_idx] and stored_id == full_id:
                matched[current_idx] = stored_idx
                used[stored_idx] = True
                break

    unmatched_current: dict[tuple[str, ...], list[int]] = {}
    for current_idx, full_id in enumerate(current_ids):
        if matched[current_idx] < 0:
            key = tuple(json.loads(full_id)[3:])
            unmatched_current.setdefault(key, []).append(current_idx)
    if unmatched_current:
        unused_stored: dict[tuple[str, ...], list[int]] = {}
        for stored_idx, fields in enumerate(parsed_stored):
            if not used[stored_idx]:
                unused_stored.setdefault(tuple(fields[3:]), []).append(stored_idx)
        for key, current_indices in unmatched_current.items():
            stored_indices = unused_stored.get(key, [])
            if len(current_indices) == 1 and len(stored_indices) == 1:
                matched[current_indices[0]] = stored_indices[0]
                used[stored_indices[0]] = True

    if any(position < 0 for position in matched):
        raise ValueError(f"Stored {label} measures do not cover all current STUDY datasets. Run std_precomp again.")
    return np.asarray(matched, dtype=int)


def align_component_cache(
    study: dict[str, Any],
    parent: dict[str, Any],
    raw_data: np.ndarray,
    label: str,
) -> AlignedComponentCache:
    """Slice and align a stored parent-cluster component array to ``STUDY.datasetinfo``."""
    values = np.asarray(raw_data, dtype=float)
    if values.ndim < 2:
        raise ValueError(f"Component {label} cache must have dataset and component axes")
    dataset_positions = stored_dataset_positions(study, parent, label, expected_rows=values.shape[0])
    selected = values[dataset_positions, ...]
    old_comp_axis = component_measure_axis(parent, values.shape[1])
    pair_sets: list[int] = []
    pair_comps: list[int] = []
    for dataset_idx in range(selected.shape[0]):
        active = sorted(
            int(old_comp_axis[col])
            for col in range(old_comp_axis.size)
            if not np.isnan(selected[dataset_idx, col]).all()
        )
        for comp in active:
            pair_sets.append(dataset_idx + 1)
            pair_comps.append(comp)
    new_comp_axis = np.asarray(unique_preserving_order(pair_comps), dtype=int)
    old_index_by_comp = {int(comp): idx for idx, comp in enumerate(old_comp_axis.tolist())}
    comp_positions = np.asarray([old_index_by_comp[int(comp)] for comp in new_comp_axis.tolist()], dtype=int)
    aligned_data = selected[:, comp_positions, ...]
    return AlignedComponentCache(
        data=aligned_data,
        dataset_positions=dataset_positions,
        comp_positions=comp_positions,
        component_axis=new_comp_axis,
        pair_sets=pair_sets,
        pair_comps=pair_comps,
    )


def trialinfo_from_eeg(eeg: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract simple trial metadata from an epoched EEG dict."""
    trials = int(eeg.get("trials", 1) or 1)
    if trials <= 1:
        return []
    events = _event_rows(eeg.get("event"))
    if events:
        return _trialinfo_from_events(eeg, events, trials)
    epoch = eeg.get("epoch")
    if epoch is None:
        epoch = []
    if isinstance(epoch, np.ndarray):
        epoch = epoch.tolist()
    if isinstance(epoch, list) and len(epoch) == trials:
        rows = []
        for entry in epoch:
            if not isinstance(entry, dict):
                rows.append({})
                continue
            row = {
                key: deepcopy(value)
                for key, value in entry.items()
                if not str(key).startswith("event") and not _empty_value(value)
            }
            rows.append(row)
        if any(rows):
            return rows
    return []


def _trialinfo_from_events(eeg: dict[str, Any], events: list[dict[str, Any]], trials: int) -> list[dict[str, Any]]:
    epochs = []
    valid_events = []
    for event in events:
        epoch = _event_epoch(event)
        if epoch is not None and epoch <= trials:
            epochs.append(epoch)
            valid_events.append(event)

    latency = [np.ravel(event.get("latency", np.inf))[0] for event in valid_events]
    times = np.abs(eeg_point2lat(latency, epochs, eeg["srate"], [eeg["xmin"], eeg["xmax"]]))
    picked = np.flatnonzero(times == 0)
    # EEGLAB widens the window for the entire dataset, including epochs with an exact match.
    if picked.size < trials:
        picked = np.flatnonzero(times < TIME_LOCK_TOLERANCE_S)
    first: dict[int, dict[str, Any]] = {}
    for index in picked:
        first.setdefault(epochs[index], valid_events[index])
    if len(first) != trials:
        name = eeg.get("setname") or eeg.get("filename") or "Unnamed dataset"
        warnings.warn(
            f"{name}: not the same number of time locking events as trials, trial info ignored",
            stacklevel=2,
        )
        return []
    by_epoch: dict[int, list[dict[str, Any]]] = {}
    for epoch, event in zip(epochs, valid_events, strict=True):
        by_epoch.setdefault(epoch, []).append(event)
    rows = []
    for epoch in range(1, trials + 1):
        event = first[epoch]
        row = {
            key: value
            for key, value in event.items()
            if key not in EVENT_TRIALINFO_EXCLUDE and not _empty_value(value) and not isinstance(value, dict)
        }
        # eeg_uniformepochinfo uses the last nonempty value only where the time-locking event is empty.
        for other in by_epoch[epoch]:
            for key, value in other.items():
                if key in EPOCH_FILL_EXCLUDE or not _empty_value(event.get(key)):
                    continue
                if not _empty_value(value) and not isinstance(value, dict):
                    row[key] = value
        rows.append(deepcopy(row))
    return rows if any(rows) else []


def _event_rows(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, list):
        return []
    return [event for event in value if isinstance(event, dict)]


def _event_epoch(event: dict[str, Any]) -> int | None:
    value = event.get("epoch")
    if _empty_value(value):
        return None
    if isinstance(value, np.ndarray):
        value = value.ravel()[0]
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    if _empty_value(value):
        return None
    epoch = int(value)
    return epoch if epoch >= 1 else None


def available_variables(study: dict[str, Any]) -> list[str]:
    """Return factor names available from datasetinfo and trialinfo."""
    names: list[str] = []
    for info in _datasetinfo_list(study.get("datasetinfo")):
        for key, value in info.items():
            if key not in RESERVED_VARIABLE_FIELDS and not _empty_value(value) and key not in names:
                names.append(key)
        for row in info.get("trialinfo") or []:
            if isinstance(row, dict):
                for key, value in row.items():
                    if not _empty_value(value) and key not in names:
                        names.append(key)
    preferred = [field for field in ("condition", "group", "session", "run", "subject") if field in names]
    return preferred + sorted(name for name in names if name not in preferred)


def variable_values(study: dict[str, Any], label: str) -> list[Any]:
    """Return unique values for one STUDY variable label."""
    values: list[Any] = []
    for info in _datasetinfo_list(study.get("datasetinfo")):
        if label in info and not _empty_value(info.get(label)):
            values.append(info[label])
        for row in info.get("trialinfo") or []:
            if isinstance(row, dict) and label in row and not _empty_value(row.get(label)):
                values.append(row[label])
    return _unique_eeglab_values(values)


def parse_design_values(value: Any) -> list[Any]:
    """Parse user-entered STUDY design values."""
    if value is None:
        return []
    if is_cell(value):
        return [item for item in cell_items(value) if not _empty_value(item)]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [item for item in value if not _empty_value(item)]
    text = str(value).strip()
    if not text or text in {"[]", "{}"}:
        return []
    try:
        return parse_numeric_sequence(text, dtype=int)
    except ValueError:
        return parse_text_tokens(text, parse_ints=True)


def parse_optional_int_text(value: Any) -> Any:
    """Parse optional 1-based session/run metadata from GUI text."""
    if _empty_value(value):
        return []
    values = parse_numeric_sequence(value, dtype=int)
    if len(values) == 1:
        return int(values[0])
    return values


def format_components_button(comps: Any) -> str:
    """Label of the pop_study component button (EEGLAB ``formatbut``): 'All comp.' or 'Comp.: ...'."""
    values = parse_numeric_sequence(comps, dtype=int)
    if not values:
        return "All comp."
    if len(values) > 3:
        return f"Comp.: {values[0]} {values[1]} ..."
    return "Comp.: " + " ".join(str(value) for value in values)


def build_python_call(targets: tuple[str, ...], function_name: str, *args: str, **kwargs: Any) -> str:
    """Build a pasteable Python history command."""
    pieces = list(args)
    pieces.extend(f"{key}={python_literal(value)}" for key, value in kwargs.items() if not _empty_value(value))
    assignment = ", ".join(targets)
    return f"{assignment} = {function_name}({', '.join(pieces)})"


def build_matlab_call(targets: tuple[str, ...], function_name: str, *args: Any, **kwargs: Any) -> str:
    """Build an EEGLAB ``[A B] = func(A, B, 'name', value);`` history command."""
    from eegprep.functions.popfunc._pop_utils import format_history_value

    formatter = kwargs.pop("dict_formatter", None)
    pieces: list[str] = []
    for arg in args:
        if isinstance(arg, MatlabLiteral):
            pieces.append(str(arg))
        elif isinstance(arg, str) and arg in {"STUDY", "ALLEEG", "EEG"}:
            pieces.append(arg)
        else:
            pieces.append(format_history_value(arg, dict_formatter=formatter))
    for key, value in kwargs.items():
        if _empty_value(value):
            continue
        rendered = (
            str(value) if isinstance(value, MatlabLiteral) else format_history_value(value, dict_formatter=formatter)
        )
        pieces.extend([format_history_value(key), rendered])
    return f"[{' '.join(targets)}] = {function_name}({', '.join(pieces)});"


class MatlabLiteral(str):
    """History text that is already an EEGLAB literal."""


def matlab_flat_commands(commands: list[Any]) -> MatlabLiteral:
    """Format a flat STUDY command list as one EEGLAB name/value cell."""
    from eegprep.functions.popfunc._pop_utils import format_history_value

    if commands and all(isinstance(item, dict) for item in commands):
        return MatlabLiteral(matlab_command_cell(commands))
    parts: list[str] = []
    index = 0
    while index < len(commands):
        key = commands[index]
        value = commands[index + 1] if index + 1 < len(commands) else []
        parts.append(format_history_value(str(key)))
        parts.append(format_history_value([] if value is None else value))
        index += 2
    return MatlabLiteral("{" + ", ".join(parts) + "}")


def matlab_command_cell(commands: list[dict[str, Any]]) -> str:
    """Format STUDY edit commands as an EEGLAB cell of name/value cells."""
    from eegprep.functions.popfunc._pop_utils import format_history_value

    groups = []
    for command in commands:
        parts = []
        for key, value in command.items():
            parts.append(format_history_value(str(key)))
            parts.append(format_history_value(value))
        groups.append("{" + ", ".join(parts) + "}")
    return "{" + ", ".join(groups) + "}"


def unique_preserving_order(values: list[int]) -> list[int]:
    """Return integers de-duplicated while keeping first-seen order."""
    output: list[int] = []
    for value in values:
        if value not in output:
            output.append(value)
    return output


def trialinfo_rows(value: Any) -> list[dict[str, Any]]:
    """Normalize STUDY trialinfo into a list of row dictionaries."""
    if isinstance(value, dict) and "trialinfo" in value:
        value = value.get("trialinfo")
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, dict):
        lengths = [len(item) for item in value.values() if isinstance(item, (list, tuple, np.ndarray))]
        if not lengths:
            return [value]
        rows = []
        count = max(lengths)
        for index in range(count):
            row = {}
            for key, column in value.items():
                if isinstance(column, np.ndarray):
                    column = column.tolist()
                if isinstance(column, (list, tuple)):
                    if index < len(column):
                        row[key] = column[index]
                elif not _empty_value(column):
                    row[key] = deepcopy(column)
            rows.append(row)
        return rows
    if not isinstance(value, list):
        return []
    return [row for row in value if isinstance(row, dict)]


def cached_measure_axis(
    group: dict[str, Any], measureinfo_key: str, fallback_key: str, count: int, *, fallback_start: int = 1
) -> np.ndarray:
    """Return cached STUDY measure-axis IDs with EEGLAB-facing fallbacks."""
    raw_measureinfo = group.get("measureinfo")
    measureinfo: dict[str, Any] = raw_measureinfo if isinstance(raw_measureinfo, dict) else {}
    values = _as_int_vector(measureinfo.get(measureinfo_key))
    if values.size == count:
        return values.astype(int)
    values = _as_int_vector(group.get(fallback_key))
    unique_values = np.asarray(unique_preserving_order(values.tolist()), dtype=int)
    if unique_values.size == count:
        return unique_values
    return np.arange(fallback_start, fallback_start + count, dtype=int)


def component_measure_axis(group: dict[str, Any], count: int) -> np.ndarray:
    """Return cached component IDs for a STUDY component-measure axis."""
    return cached_measure_axis(group, "components", "comps", count, fallback_start=1)


def component_dataset_axis(group: dict[str, Any], count: int) -> np.ndarray:
    """Return cached STUDY dataset IDs for a component-measure axis."""
    return cached_measure_axis(group, "datasets", "sets", count, fallback_start=1)


def axis_position(axis: np.ndarray, value: int, label: str, *, context: str = "Component measure cache") -> int:
    """Return the zero-based position of an EEGLAB-facing cached-axis value."""
    matches = np.where(np.asarray(axis) == value)[0]
    if matches.size == 0:
        raise ValueError(f"{context} is missing {label}")
    return int(matches[0])


def within_bounds(axis: np.ndarray, low: float, high: float) -> np.ndarray:
    """Return a mask of the axis samples inside ``[low, high]``.

    A logarithmic frequency grid is ``exp(log(x))``, so its ends land a few floating point
    steps from the requested limits. A bound that close to a sample includes it.
    """
    return (axis >= low - _BOUND_RTOL * abs(low)) & (axis <= high + _BOUND_RTOL * abs(high))


def range_mask(axis: Any, bounds: Any, *, name: str = "range filter", empty_message: str | None = None) -> np.ndarray:
    """Return an inclusive mask for a cached measure axis."""
    axis_values = np.asarray(axis, dtype=float).ravel()
    if axis_values.size == 0:
        return np.asarray([], dtype=bool)
    values = parse_numeric_sequence(bounds, dtype=float)
    if len(values) == 0:
        return np.ones(axis_values.size, dtype=bool)
    if len(values) != 2:
        raise ValueError(f"{name} must contain [min max]")
    mask = within_bounds(axis_values, values[0], values[1])
    if not np.any(mask):
        raise ValueError(empty_message or f"{name} does not include any cached measure samples")
    return mask


def value_matches(value: Any, expected: Any) -> bool:
    """Return whether a trialinfo value matches a categorical factor level."""
    if isinstance(expected, np.ndarray):
        expected = expected.tolist()
    if isinstance(expected, (list, tuple, set)):
        return any(value_matches(value, item) for item in expected)
    return equal_value(value, expected)


def equal_value(left: Any, right: Any) -> bool:
    """Compare MATLAB-loaded scalar/list values without numpy ambiguity."""
    if isinstance(left, np.ndarray):
        left = left.tolist()
    if isinstance(right, np.ndarray):
        right = right.tolist()
    return left == right


def clear_study_data_fields(study: dict[str, Any]) -> dict[str, Any]:
    """Remove precomputed measure arrays from STUDY channel/component groups."""
    study = deepcopy(study)
    for field in ("changrp", "cluster"):
        value = study.get(field)
        if isinstance(value, list):
            for entry in value:
                if isinstance(entry, dict):
                    for data_field in STUDY_DATA_FIELDS:
                        entry.pop(data_field, None)
        elif isinstance(value, dict):
            for data_field in STUDY_DATA_FIELDS:
                value.pop(data_field, None)
    return study


def _datasetinfo_list(value: Any) -> list[dict[str, Any]]:
    if value is None:
        return []
    if isinstance(value, dict):
        return [deepcopy(value)]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if not isinstance(value, list):
        return []
    return [deepcopy(item) for item in value if isinstance(item, dict)]


def _default_components(eeg: dict[str, Any]) -> list[int]:
    weights = eeg.get("icaweights")
    if weights is None:
        return []
    array = np.asarray(weights)
    if array.size == 0 or array.ndim < 2:
        return []
    return list(range(1, int(array.shape[0]) + 1))


def _normalize_optional_number(value: Any) -> Any:
    if _empty_value(value):
        return []
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [_normalize_optional_number(item) for item in value if not _empty_value(item)]
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return int(value) if float(value).is_integer() else float(value)
    return value


def _as_int_vector(value: Any) -> np.ndarray:
    if value is None:
        return np.asarray([], dtype=int)
    array = np.asarray(value, dtype=int)
    if array.size == 0:
        return np.asarray([], dtype=int)
    return array.ravel()


def _unique_values(values: Any) -> list[Any]:
    unique: list[Any] = []
    seen: set[str] = set()
    for value in values:
        if _empty_value(value):
            continue
        key = repr(json_safe(value))
        if key in seen:
            continue
        seen.add(key)
        unique.append(json_safe(value))
    return unique


def _unique_eeglab_values(values: Any) -> list[Any]:
    unique = _unique_values(values)
    try:
        return sorted(unique)
    except TypeError:
        return unique


def _empty_value(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    if isinstance(value, np.ndarray):
        return value.size == 0
    if isinstance(value, (list, tuple, dict, set)):
        return len(value) == 0
    return False


def _float_or_none(value: Any) -> float | None:
    if _empty_value(value):
        return None
    return float(value)
