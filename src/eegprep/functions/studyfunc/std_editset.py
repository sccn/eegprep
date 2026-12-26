"""Edit STUDY set metadata and dataset membership."""

from __future__ import annotations

from copy import deepcopy
import csv
import logging
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.miscfunc.matlab_inputs import cell_items, is_cell, struct_records
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import parse_key_value_args, parse_numeric_sequence
from eegprep.functions.popfunc.eeg_dipselect import _dipole_models, eeg_dipselect
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset, raw_bids_root
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc._study_utils import (
    _alleeg_slots,
    _datasetinfo_list,
    _empty_value,
    _normalize_optional_number,
    build_python_call,
    ensure_study,
    parse_optional_int_text,
)
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_findsameica import std_findsameica
from eegprep.functions.studyfunc.std_precomp import _restore_removed_dataset_measures
from eegprep.plugins.EEG_BIDS.montage import apply_montage_inference
from eegprep.plugins.EEG_BIDS.sidecar import read_bids_text

logger = logging.getLogger(__name__)


def std_editset(
    STUDY: dict[str, Any] | None,
    ALLEEG: list[dict[str, Any]] | None,
    *args: Any,
    name: str | None = None,
    task: str | None = None,
    notes: str | None = None,
    filename: str | Path | None = None,
    filepath: str | Path | None = None,
    commands: Any = None,
    updatedat: str = "on",
    savedat: str = "off",
    resave: str = "off",
    addchannellabels: str = "off",
    rmclust: str = "on",
    inbrain: str = "off",
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Modify STUDY metadata and datasetinfo entries."""
    study, datasets = _initial_study_datasets(STUDY, ALLEEG)
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    name = options.pop("name", name)
    task = options.pop("task", task)
    notes = options.pop("notes", notes)
    filename = options.pop("filename", filename)
    filepath = options.pop("filepath", filepath)
    commands = options.pop("commands", commands)
    updatedat = str(options.pop("updatedat", updatedat) or "on").lower()
    savedat = str(options.pop("savedat", savedat) or "off").lower()
    resave = str(options.pop("resave", resave) or "off").lower()
    addchannellabels = str(options.pop("addchannellabels", addchannellabels) or "off").lower()
    rmclust = str(options.pop("rmclust", rmclust) or "on").lower()
    inbrain = str(options.pop("inbrain", inbrain) or "off").lower()
    if options:
        raise ValueError(f"Unknown std_editset option(s): {', '.join(sorted(options))}")
    for option_name, option_val in (
        ("updatedat", updatedat),
        ("savedat", savedat),
        ("addchannellabels", addchannellabels),
        ("rmclust", rmclust),
        ("inbrain", inbrain),
    ):
        if option_val not in {"on", "off"}:
            raise ValueError(f"{option_name} must be 'on' or 'off'")
    if resave not in {"on", "off", "info"}:
        raise ValueError("resave must be 'on', 'off', or 'info'")

    if name:
        study["name"] = str(name)
    if task:
        study["task"] = str(task)
    if notes:
        study["notes"] = str(notes)

    if datasets:
        empty_locs = [not chanlocs_as_list(eeg.get("chanlocs")) for eeg in datasets]
        if all(empty_locs):
            addchannellabels = "on"
        elif any(empty_locs):
            raise ValueError(
                "Some datasets have channel locations and some other don't\n"
                "the STUDY is not homogeneous and cannot be created."
            )

    flat = _flatten_commands(commands) if not _empty_value(commands) else []
    if inbrain == "on" and not any(str(flat[i]).lower() == "dipselect" for i in range(0, len(flat), 2)):
        flat.extend(["dipselect", 0.15])

    removal_only = flat and all(str(key).lower() == "remove" for key in flat[::2]) and addchannellabels == "off"
    original = study.copy() if removal_only else None
    subject_updated = [False] * len(datasets)
    if flat:
        datasets, subject_updated, stopped = _apply_commands(study, datasets, flat, inbrain=inbrain)
        if stopped:
            command = _history_command(
                study,
                commands=commands,
                updatedat=updatedat,
                savedat=savedat,
                resave=resave,
                addchannellabels=addchannellabels,
                rmclust=rmclust,
                inbrain=inbrain,
            )
            return (study, datasets, command) if return_com else (study, datasets)

    if addchannellabels == "on":
        bids_labels = [_bids_channel_labels(eeg) for eeg in datasets]
        # Labels must match across the STUDY: use channels.tsv only when every dataset has one that fits.
        use_bids = bool(bids_labels) and all(labels is not None for labels in bids_labels)
        for eeg, labels in zip(datasets, bids_labels):
            nbchan = int(eeg.get("nbchan", 0) or 0)
            locs = chanlocs_as_list(eeg.get("chanlocs"))
            while len(locs) < nbchan:
                locs.append({})
            for chan_idx in range(1, nbchan + 1):
                locs[chan_idx - 1]["labels"] = labels[chan_idx - 1] if use_bids and labels else str(chan_idx)
            eeg["chanlocs"] = locs
            if use_bids:
                _infer_bids_coordinates(eeg)
            eeg["saved"] = "no"
        savedat = "on"

    if updatedat == "on":
        _update_alleeg_from_datasetinfo(datasets, study.get("datasetinfo") or [], subject_updated)

    if savedat == "on":
        for idx, eeg in enumerate(datasets):
            source = _dataset_path(eeg)
            if source is None:
                logger.warning("Cannot resave ALLEEG(%d) because the dataset has no filename", idx + 1)
                continue
            bids_root = raw_bids_root(source)
            if bids_root is None:
                datasets[idx] = pop_saveset(eeg, savemode="resave")
            else:
                # Raw BIDS files are never overwritten: save the copy where pop_importbids puts it.
                relative = (source.parent.resolve() / source.name).relative_to(bids_root)
                target = (bids_root / "derivatives" / "eeglab" / relative).with_suffix(".set")
                logger.info("ALLEEG(%d) is a raw BIDS file, saving it to %s instead", idx + 1, target)
                datasets[idx] = pop_saveset(eeg, str(target))
            datasets[idx]["saved"] = "yes"

    if rmclust == "on":
        study["cluster"] = _reset_clusters(datasets)
        study["cache"] = []
    if flat:
        study["changrp"] = []
        study["cluster"] = _reset_clusters(datasets)
    study, datasets = std_checkset(study, datasets)
    if original is not None:
        _restore_removed_dataset_measures(original, study, datasets)
    if filename is not None and str(filename) != "":
        combined = Path(filepath) / filename if filepath is not None and str(filepath) != "" else Path(filename)
        study["filename"] = combined.name
        if str(combined.parent) not in {"", "."}:
            study["filepath"] = str(combined.parent)
        resave = "on"
    elif filepath is not None and str(filepath) != "":
        study["filepath"] = str(filepath)
    if resave == "on":
        study, _, _ = pop_savestudy(study, datasets, savemode="resave")
    command = _history_command(
        study,
        commands=commands,
        updatedat=updatedat,
        savedat=savedat,
        resave=resave,
        addchannellabels=addchannellabels,
        rmclust=rmclust,
        inbrain=inbrain,
    )
    return (study, datasets, command) if return_com else (study, datasets)


def _dataset_path(eeg: dict[str, Any]) -> Path | None:
    filename = str(eeg.get("filename") or "").strip()
    if not filename:
        return None
    return Path(str(eeg.get("filepath") or "")) / filename


def _bids_channel_labels(eeg: dict[str, Any]) -> list[str] | None:
    """Return the ``name`` column of a raw BIDS recording's ``channels.tsv`` when it lists every channel."""
    source = _dataset_path(eeg)
    if source is None or raw_bids_root(source) is None:
        return None
    channels = source.with_name(f"{source.stem.removesuffix('_eeg')}_channels.tsv")
    if not channels.is_file():
        return None
    rows = list(csv.DictReader(read_bids_text(channels).splitlines(), delimiter="\t"))
    names = [str(row.get("name") or "").strip() for row in rows]
    if len(names) != int(eeg.get("nbchan", 0) or 0) or any(name in {"", "n/a"} for name in names):
        return None
    return names


def _infer_bids_coordinates(eeg: dict[str, Any]) -> None:
    """Add standard montage coordinates for labels that match one, as pop_importbids does."""
    if not isinstance(eeg.get("chaninfo"), dict):
        eeg["chaninfo"] = {}
    try:
        apply_montage_inference(
            eeg, True, numeric_null=np.array([]), report={}, warning=logger.warning, error=logger.warning
        )
    except RuntimeError as exc:
        logger.warning("%s Channel labels were added without coordinates.", exc)


def _reset_clusters(datasets: list[Any]) -> list[dict[str, Any]]:
    return [{"name": "ParentCluster", "sets": [], "comps": [], "child": []}] if datasets else []


def _initial_study_datasets(STUDY: Any, ALLEEG: Any) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    study = ensure_study(STUDY if isinstance(STUDY, dict) else None)
    if isinstance(ALLEEG, np.ndarray) and ALLEEG.size == 0:
        slots: list[dict[str, Any]] = []
    elif (records := struct_records(ALLEEG)) is not None:
        slots = records
    else:
        slots = _alleeg_slots(ALLEEG)
    existing = _datasetinfo_list(study.get("datasetinfo"))
    if len(existing) == len(slots) and not all(slots):
        existing = [info for info, slot in zip(existing, slots) if slot]
    datasets = [deepcopy(slot) for slot in slots if slot]
    if existing:
        while len(existing) < len(datasets):
            existing.append(_raw_datasetinfo_from_eeg(datasets[len(existing)]))
        study["datasetinfo"] = existing
    else:
        study["datasetinfo"] = [_raw_datasetinfo_from_eeg(eeg) for eeg in datasets]
    return study, datasets


def _raw_datasetinfo_from_eeg(eeg: dict[str, Any]) -> dict[str, Any]:
    raw_name = str(eeg.get("filename") or "")
    raw_dir = str(eeg.get("filepath") or "")
    if raw_name:
        full = Path(raw_dir) / raw_name if raw_dir else Path(raw_name)
        filepath = "" if str(full.parent) == "." else str(full.parent)
        filename = full.name
    else:
        filepath = raw_dir
        filename = ""
    record: dict[str, Any] = {
        "filepath": filepath,
        "filename": filename,
        "subject": "" if _empty_value(eeg.get("subject")) else str(eeg.get("subject")),
        "session": _normalize_optional_number(eeg.get("session")),
        "run": _normalize_optional_number(eeg.get("run")),
        "condition": "" if _empty_value(eeg.get("condition")) else str(eeg.get("condition")),
        "group": "" if _empty_value(eeg.get("group")) else str(eeg.get("group")),
    }
    if "task" in eeg and eeg.get("task") is not None:
        record["task"] = "" if _empty_value(eeg.get("task")) else str(eeg.get("task"))
    return record


def _apply_commands(
    study: dict[str, Any],
    datasets_in: list[dict[str, Any]],
    flat: list[Any],
    *,
    inbrain: str = "off",
) -> tuple[list[dict[str, Any]], list[bool], bool]:
    current_index = 1
    inbrain_mode = inbrain
    warned_inbrain = False
    datasets: list[dict[str, Any] | None] = list(datasets_in)
    info: list[dict[str, Any] | None] = list(study.get("datasetinfo") or [])
    while len(info) < len(datasets):
        eeg_item = datasets[len(info)]
        info.append(_raw_datasetinfo_from_eeg(eeg_item) if eeg_item is not None else None)
    subject_updated = [False] * len(datasets)
    loaded = [identity for identity in (_recording_identity(eeg) for eeg in datasets if eeg is not None) if identity]
    index = 0
    stopped = False
    standard_fields = {"subject", "comps", "condition", "group", "session", "run", "task"}
    while index < len(flat):
        raw_key = str(flat[index])
        key = raw_key.lower()
        value = flat[index + 1] if index + 1 < len(flat) else None
        if key == "index":
            current_index = _scalar_int(value)
        elif key == "return":
            stopped = True
            break
        elif key == "inbrain":
            inbrain_mode = _scalar_str(value).lower()
            if inbrain_mode not in {"on", "off"}:
                raise ValueError("inbrain must be 'on' or 'off'")
        elif key == "dipselect":
            rv = _scalar_float(value)
            if inbrain_mode == "on" and not warned_inbrain:
                logger.warning(
                    "In-brain dipole selection is not implemented yet; selecting dipoles by residual variance only."
                )
                warned_inbrain = True
            active_slots = [slot for slot, eeg in enumerate(datasets) if eeg is not None]
            active_datasets = [datasets[slot] for slot in active_slots if datasets[slot] is not None]
            groups, _ = std_findsameica(active_datasets)
            for group in groups:
                model_eeg = None
                for member in group:
                    candidate = active_datasets[member - 1]
                    if _dipole_models(candidate):
                        model_eeg = candidate
                selected = eeg_dipselect(model_eeg, rv * 100.0, "rv") if rv != 1.0 and model_eeg is not None else []
                for member in group:
                    slot = active_slots[member - 1]
                    if info[slot] is None:
                        info[slot] = {}
                    info[slot]["comps"] = list(selected)
            study["cluster"] = _reset_clusters(active_datasets)
        elif key == "load":
            identity = _command_identity(value)
            replaced = (
                _recording_identity(datasets[current_index - 1])
                if 1 <= current_index <= len(datasets) and datasets[current_index - 1] is not None
                else ""
            )
            if identity in loaded and identity != replaced:
                raise ValueError(
                    f"Duplicate dataset {value} in STUDY.\n"
                    "Copy and rename the dataset if you absolutely want to use it twice."
                )
            if replaced and replaced in loaded:
                loaded.remove(replaced)
            loaded.append(identity)
            eeg = pop_loadset(_scalar_str(value))
            _place_dataset(datasets, info, current_index, eeg)
            while len(subject_updated) < len(datasets):
                subject_updated.append(False)
            subject_updated[current_index - 1] = False
        elif key == "remove":
            remove_index = _scalar_int(value)
            if remove_index < 1 or remove_index > len(datasets):
                raise ValueError("remove index is outside ALLEEG")
            datasets[remove_index - 1] = None
            info[remove_index - 1] = None
            study["changrp"] = []
        else:
            if current_index < 1 or current_index > len(info) or info[current_index - 1] is None:
                raise ValueError("command index is outside STUDY.datasetinfo")
            target_key = key if key in standard_fields else _clean_custom_key(raw_key)
            info[current_index - 1][target_key] = _metadata_value(target_key, value)
            if target_key == "subject":
                subject_updated[current_index - 1] = True
        index += 2
    kept_datasets = []
    kept_info = []
    kept_subject_updated = []
    for dataset, record, subj_set in zip(datasets, info, subject_updated):
        if dataset is None:
            continue
        kept_datasets.append(dataset)
        kept_info.append(record or {})
        kept_subject_updated.append(subj_set)
    study["datasetinfo"] = kept_info
    return kept_datasets, kept_subject_updated, stopped


def _clean_custom_key(raw: str) -> str:
    cleaned = raw
    for ch in (" ", ",", ".", "-"):
        cleaned = cleaned.replace(ch, "")
    return cleaned


def _text_field(value: Any) -> str:
    return "" if _empty_value(value) else str(value)


def _update_alleeg_from_datasetinfo(
    datasets: list[dict[str, Any]],
    info: list[dict[str, Any]],
    subject_updated: list[bool],
) -> None:
    has_task = any("task" in record for record in info)
    for pos, (eeg, record, subj_set) in enumerate(zip(datasets, info, subject_updated), start=1):
        eeg_subject = _text_field(eeg.get("subject"))
        target_subject = _text_field(record.get("subject"))
        record_idx = record.get("index") or pos
        # std_checkset populates S<index> when EEG.subject is empty; keep ALLEEG untouched unless set explicitly.
        is_generated_subject = not eeg_subject and not subj_set and target_subject in {f"S{record_idx}", f"S{pos}"}
        if not is_generated_subject and eeg_subject.lower() != target_subject.lower():
            eeg["subject"] = target_subject
            eeg["saved"] = "no"
        for field in ("condition", "group"):
            target = _text_field(record.get(field))
            if _text_field(eeg.get(field)).lower() != target.lower():
                eeg[field] = target
                eeg["saved"] = "no"
        for field in ("session", "run"):
            target_num = _normalize_optional_number(record.get(field))
            if _normalize_optional_number(eeg.get(field)) != target_num:
                eeg[field] = target_num
                eeg["saved"] = "no"
        if has_task:
            target_task = _text_field(record.get("task"))
            if "task" not in eeg or _text_field(eeg.get("task")).lower() != target_task.lower():
                eeg["task"] = target_task
                eeg["saved"] = "no"


def _place_dataset(
    datasets: list[dict[str, Any] | None],
    info: list[dict[str, Any] | None],
    index: int,
    eeg: dict[str, Any],
) -> None:
    if index < 1:
        raise ValueError("dataset index must be 1-based")
    while len(datasets) < index:
        datasets.append(None)
        info.append(None)
    eeg["saved"] = "yes"
    datasets[index - 1] = eeg
    record = _raw_datasetinfo_from_eeg(eeg)
    record["index"] = index
    info[index - 1] = record


def _recording_identity(eeg: dict[str, Any]) -> str:
    filename = str(eeg.get("filename") or "").strip()
    if not filename:
        return ""
    return _command_identity(Path(str(eeg.get("filepath") or ".")) / filename)


def _command_identity(value: Any) -> str:
    path = Path(_scalar_str(value)).expanduser()
    if path.exists():
        return str(path.resolve())
    return str(path)


def _scalar_int(value: Any) -> int:
    if isinstance(value, np.ndarray):
        return int(value.ravel()[0])
    return int(value)


def _scalar_float(value: Any) -> float:
    if isinstance(value, np.ndarray):
        return float(value.ravel()[0])
    return float(value)


def _scalar_str(value: Any) -> str:
    if isinstance(value, np.ndarray) and value.size == 1:
        return str(value.reshape(-1)[0])
    return str(value)


def _flatten_commands(commands: Any) -> list[Any]:
    if is_cell(commands):
        commands = cell_items(commands)
    if isinstance(commands, dict):
        flat: list[Any] = []
        for key, value in commands.items():
            flat.extend([key, value])
        return flat
    if isinstance(commands, tuple):
        commands = list(commands)
    if not isinstance(commands, list):
        raise ValueError("commands must be a list, tuple, or dict")
    # Walk key/value positions: a list, tuple, or dict where a key is expected is a
    # nested command group (EEGLAB {{'index', 1, ...}, ...}); anything in a value
    # position is a value, so list values such as comps=[] or [1, 2] stay intact.
    flat = []
    expecting_key = True
    for item in commands:
        if expecting_key and (isinstance(item, (dict, list, tuple)) or is_cell(item)):
            sub = _flatten_commands(item)
            flat.extend(sub)
            if len(sub) >= 2 and str(sub[-2]).lower() == "return":
                return flat
            continue
        if expecting_key and isinstance(item, np.ndarray) and item.size == 1:
            item = item.reshape(-1)[0]
        if expecting_key and isinstance(item, str) and item.lower() == "return":
            flat.extend(["return", None])
            return flat
        flat.append(item)
        expecting_key = not expecting_key
    if not expecting_key:
        raise ValueError("commands must contain key/value pairs")
    return flat


def _metadata_value(key: str, value: Any) -> Any:
    if key in {"session", "run"}:
        return parse_optional_int_text(value)
    if key == "comps":
        if value in (None, ""):
            return []
        return parse_numeric_sequence(value, dtype=int)
    return "" if value is None else value


def _history_command(
    study: dict[str, Any],
    *,
    commands: Any,
    updatedat: str = "on",
    savedat: str = "off",
    resave: str = "off",
    addchannellabels: str = "off",
    rmclust: str = "on",
    inbrain: str = "off",
) -> str:
    kwargs: dict[str, Any] = {
        "name": study.get("name", ""),
        "task": study.get("task", ""),
        "notes": study.get("notes", ""),
        "filename": study.get("filename", ""),
        "filepath": study.get("filepath", ""),
    }
    if not _empty_value(commands):
        kwargs["commands"] = commands
    for key, val, default in (
        ("updatedat", updatedat, "on"),
        ("savedat", savedat, "off"),
        ("resave", resave, "off"),
        ("addchannellabels", addchannellabels, "off"),
        ("rmclust", rmclust, "on"),
        ("inbrain", inbrain, "off"),
    ):
        if val != default:
            kwargs[key] = val
    return build_python_call(("STUDY", "ALLEEG"), "std_editset", "STUDY", "ALLEEG", **kwargs)


__all__ = ["std_editset"]
