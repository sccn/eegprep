"""BIDS metadata shared by import, the metadata editors and export."""

import csv
from copy import deepcopy
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str
from eegprep.plugins.EEG_BIDS.bids import layout_for_fpath, metadata_for_bids_file
from eegprep.plugins.EEG_BIDS.sidecar import read_bids_json, read_bids_text


def matlab_bids_values(value):
    """Keep JSON field names and string cells intact when writing a MATLAB struct."""
    if isinstance(value, dict):
        return {
            ("x" + k if k.startswith("_") or k[:1].isdigit() else k): matlab_bids_values(v) for k, v in value.items()
        }
    if isinstance(value, list):
        if all(isinstance(item, str) for item in value):
            return np.asarray(value, dtype=object).reshape(-1, 1)
        return [matlab_bids_values(item) for item in value]
    return value


def _read_json(path):
    if not path.is_file():
        return {}
    try:
        return matlab_bids_values(read_bids_json(path))
    except ValueError as exc:
        raise ValueError(f"Cannot read {path}: {exc}") from exc


def _participant_rows(root):
    path = root / "participants.tsv"
    table = list(csv.reader(StringIO(read_bids_text(path)), delimiter="\t")) if path.is_file() else []
    if not table:
        return ["participant_id"], {}
    header, *rows = table
    rows = [row[: len(header)] for row in rows if row]
    id_index = header.index("participant_id")
    for row in rows:
        row.extend([""] * (len(header) - len(row)))
    for index in range(len(header)):
        if index == id_index:
            continue
        numeric = True
        for row in rows:
            if row[index].lower() == "n/a":
                continue
            try:
                row[index] = float(row[index])
            except ValueError:
                numeric = False
        # bids_loadfile.m decides how to interpret n/a using the entire column.
        for row in rows:
            if not numeric:
                row[index] = _matlab_num2str(row[index])
            elif isinstance(row[index], str):
                row[index] = np.nan

    participants = {}
    for row in rows:
        label = row[id_index].removeprefix("sub-")
        if not label:
            continue
        for zeros in range(4):
            candidate = "0" * zeros + label
            if (root / f"sub-{candidate}").is_dir():
                break
        else:
            candidate = label
        row[id_index] = f"sub-{candidate}"
        if candidate == label or candidate not in participants:
            participants[candidate] = row
    return header, participants


def read_bids_root(root: Path):
    """Read the dataset description and participant table once per import."""
    general = _read_json(root / "dataset_description.json")
    for name in ("README", "CHANGES"):
        path = root / name
        general[name] = "\n".join(read_bids_text(path).splitlines()) if path.is_file() else ""
    header, rows = _participant_rows(root)
    return {"gInfo": general, "pInfoDesc": _read_json(root / "participants.json")}, header, rows


def read_bids_info(root: Path, filename: str, subject: str, *, shared=None) -> dict[str, Any]:
    """Build one EEGLAB BIDS structure, independent of edits to other recordings."""
    info, header, rows = shared if shared is not None else read_bids_root(root)
    label = subject.removeprefix("sub-")
    row = rows.get(label)
    if row is None:
        row = [f"sub-{label}" if key == "participant_id" else "" for key in header]
    task = metadata_for_bids_file(layout_for_fpath(filename), filename)
    return {**deepcopy(info), "pInfo": np.array([header, row], dtype=object), "tInfo": matlab_bids_values(task)}


def _unpack(value):
    if isinstance(value, np.ndarray):
        if not value.size:
            return ""
        value = value.ravel().tolist()
    if isinstance(value, list):
        return [_unpack(item) for item in value]
    if isinstance(value, dict):
        return {k: _unpack(v) for k, v in value.items()}
    return value


def bids_edits(eeg: dict[str, Any], name: str) -> dict[str, Any]:
    """Return only explicit metadata edits, without inherited recording values."""
    etc = eeg.get("etc")
    bids = etc.get("bids") if isinstance(etc, dict) else None
    edits = bids.get(name) if isinstance(bids, dict) else None
    return edits if isinstance(edits, dict) else {}


def bids_section(eeg: dict[str, Any], name: str) -> dict[str, Any]:
    """Overlay editor values on the imported fields, including reloaded MATLAB cells."""
    info = eeg.get("BIDS")
    info = info if isinstance(info, dict) else {}
    section = {}
    if name == "general":
        return _unpack(info.get("gInfo", {})) or {}
    if name == "task":
        section.update(_unpack(info.get("tInfo", {})) or {})
        general = _unpack(info.get("gInfo", {})) or {}
        for key in ("Name", "Authors", "README"):
            if key in general:
                value = general[key]
                section[key] = "; ".join(value) if isinstance(value, list) else value
    elif name == "participant" and "pInfo" in info:
        table = np.asarray(info["pInfo"], dtype=object).reshape(2, -1)
        section = {key: _unpack(value) for key, value in zip(*table)}
    elif name == "participant_columns":
        section.update(_unpack(info.get("pInfoDesc", {})) or {})
    for key, value in bids_edits(eeg, name).items():
        if name == "participant_columns" and isinstance(value, dict):
            value = {**section.get(key, {}), **value}
        section[key] = value
    return section
