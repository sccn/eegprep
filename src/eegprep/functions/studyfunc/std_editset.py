"""Edit STUDY set metadata and dataset membership."""

from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
from typing import Any

from eegprep.functions.popfunc._pop_utils import parse_key_value_args, parse_numeric_sequence
from eegprep.functions.popfunc.eeg_dipselect import _dipole_models, eeg_dipselect
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.studyfunc._study_utils import (
    build_python_call,
    parse_optional_int_text,
    sync_study_datasets,
)
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_findsameica import std_findsameica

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
    inbrain: str = "off",
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Modify STUDY metadata and datasetinfo entries."""
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    datasets = [deepcopy(eeg) for eeg in datasets]
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    name = options.pop("name", name)
    task = options.pop("task", task)
    notes = options.pop("notes", notes)
    filename = options.pop("filename", filename)
    filepath = options.pop("filepath", filepath)
    commands = options.pop("commands", commands)
    updatedat = str(options.pop("updatedat", updatedat) or "on").lower()
    inbrain = str(options.pop("inbrain", inbrain) or "off").lower()
    ignored = {"resave", "savedat", "addchannellabels", "rmclust"}
    unknown = sorted(set(options) - ignored)
    if unknown:
        raise ValueError(f"Unknown std_editset option(s): {', '.join(unknown)}")
    if updatedat not in {"on", "off"}:
        raise ValueError("updatedat must be 'on' or 'off'")
    if inbrain not in {"on", "off"}:
        raise ValueError("inbrain must be 'on' or 'off'")

    if name is not None:
        study["name"] = str(name)
    if task is not None:
        study["task"] = str(task)
    if notes is not None:
        study["notes"] = str(notes)
    if filename is not None:
        study["filename"] = Path(filename).name
        if Path(filename).parent != Path("."):
            study["filepath"] = str(Path(filename).parent)
    if filepath is not None:
        study["filepath"] = str(filepath)

    flat = _flatten_commands(commands) if commands else []
    if inbrain == "on" and not any(str(flat[i]).lower() == "dipselect" for i in range(0, len(flat), 2)):
        flat.extend(["dipselect", 0.15])

    if flat:
        datasets, stopped = _apply_commands(
            study,
            datasets,
            flat,
            inbrain=inbrain,
            update_datasets=updatedat == "on",
        )
        if stopped:
            command = _history_command(study, commands=commands)
            return (study, datasets, command) if return_com else (study, datasets)
    study, datasets = std_checkset(study, datasets)
    command = _history_command(study, commands=commands)
    return (study, datasets, command) if return_com else (study, datasets)


def _apply_commands(
    study: dict[str, Any],
    datasets_in: list[dict[str, Any]],
    flat: list[Any],
    *,
    inbrain: str = "off",
    update_datasets: bool,
) -> tuple[list[dict[str, Any]], bool]:
    current_index = 1
    inbrain_mode = inbrain
    warned_inbrain = False
    datasets: list[dict[str, Any] | None] = list(datasets_in)
    info: list[dict[str, Any] | None] = list(study.get("datasetinfo") or [])
    while len(info) < len(datasets):
        info.append({})
    loaded = [identity for identity in (_recording_identity(eeg) for eeg in datasets if eeg is not None) if identity]
    index = 0
    stopped = False
    while index < len(flat):
        key = str(flat[index]).lower()
        value = flat[index + 1] if index + 1 < len(flat) else None
        if key == "index":
            current_index = int(value)
        elif key == "return":
            stopped = True
            break
        elif key == "inbrain":
            inbrain_mode = str(value).lower()
            if inbrain_mode not in {"on", "off"}:
                raise ValueError("inbrain must be 'on' or 'off'")
        elif key == "dipselect":
            rv = float(value)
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
            study["cluster"] = []
        elif key == "load":
            identity = _command_identity(value)
            if identity in loaded:
                raise ValueError(
                    f"Duplicate dataset {value} in STUDY.\n"
                    "Copy and rename the dataset if you absolutely want to use it twice."
                )
            loaded.append(identity)
            eeg = pop_loadset(str(value))
            _place_dataset(datasets, info, current_index, eeg)
        elif key == "remove":
            remove_index = int(value)
            if remove_index < 1 or remove_index > len(datasets):
                raise ValueError("remove index is outside ALLEEG")
            datasets[remove_index - 1] = None
            info[remove_index - 1] = None
            study["changrp"] = []
        else:
            if current_index < 1 or current_index > len(info) or info[current_index - 1] is None:
                raise ValueError("command index is outside STUDY.datasetinfo")
            normalized = _metadata_value(key, value)
            info[current_index - 1][key] = normalized
            if update_datasets and current_index <= len(datasets) and datasets[current_index - 1] is not None:
                datasets[current_index - 1][key] = normalized
        index += 2
    kept_datasets = []
    kept_info = []
    for dataset, record in zip(datasets, info):
        if dataset is None:
            continue
        kept_datasets.append(dataset)
        kept_info.append(record or {})
    study["datasetinfo"] = kept_info
    return kept_datasets, stopped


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
    datasets[index - 1] = eeg
    info[index - 1] = {}


def _recording_identity(eeg: dict[str, Any]) -> str:
    filename = str(eeg.get("filename") or "").strip()
    if not filename:
        return ""
    return _command_identity(Path(str(eeg.get("filepath") or ".")) / filename)


def _command_identity(value: Any) -> str:
    path = Path(str(value)).expanduser()
    if path.exists():
        return str(path.resolve())
    return str(path)


def _flatten_commands(commands: Any) -> list[Any]:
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
        if expecting_key and isinstance(item, (dict, list, tuple)):
            sub = _flatten_commands(item)
            flat.extend(sub)
            if len(sub) >= 2 and str(sub[-2]).lower() == "return":
                return flat
            continue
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


def _history_command(study: dict[str, Any], *, commands: Any) -> str:
    kwargs: dict[str, Any] = {
        "name": study.get("name", ""),
        "task": study.get("task", ""),
        "notes": study.get("notes", ""),
        "filename": study.get("filename", ""),
        "filepath": study.get("filepath", ""),
    }
    if commands:
        kwargs["commands"] = commands
    return build_python_call(("STUDY", "ALLEEG"), "std_editset", "STUDY", "ALLEEG", **kwargs)


__all__ = ["std_editset"]
