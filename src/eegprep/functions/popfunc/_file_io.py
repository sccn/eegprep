"""Shared File-menu import/export helpers."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import numpy as np
import scipy.io

from eegprep.extras import import_optional_dependency

if TYPE_CHECKING:
    import mne

from eegprep.functions.adminfunc.eeg_checkchanlocs import eeg_checkchanlocs
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset, strict_mode
from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.functions.popfunc._matlab_fields import matlab_index
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset


TEXT_EXTENSIONS = {".asc", ".csv", ".dat", ".text", ".tsv", ".txt"}
MATLAB_EXTENSIONS = {".mat"}
NUMPY_EXTENSIONS = {".npy", ".npz"}
FLOAT32_FORMATS = {"float32", "float32le", "float32be"}


def ur_indices_to_zero_based(EEG: dict[str, Any]) -> None:
    """Convert MATLAB pointers to zero-based indices before ``eeg_checkset``.

    Shift ``chanlocs.urchan``, ``event.urevent``, ``epoch.event`` and
    ``epoch.eventurevent`` in place. Without events, the epoch links are
    not rebuilt from the event table.
    """
    chanlocs = EEG.get('chanlocs')
    if chanlocs is not None and len(chanlocs) > 0 and 'urchan' in chanlocs[0]:
        for chanloc in chanlocs:
            chanloc['urchan'] = _zero_based_index(chanloc['urchan'])
    events = EEG.get('event')
    if events is not None and len(events) > 0 and 'urevent' in events[0]:
        for event in events:
            if 'urevent' in event and event['urevent'] is not None:
                event['urevent'] = _zero_based_index(event['urevent'])
    epochs = struct_records(EEG.get('epoch'))
    if epochs:
        for epoch in epochs:
            for key in ('event', 'eventurevent'):
                if key in epoch:
                    epoch[key] = _zero_based_links(epoch[key])
        # Without an event table, eeg_checkset never builds the array that
        # pop_saveset writes as a MATLAB struct. A list would become a cell.
        EEG['epoch'] = np.asarray(epochs, dtype=object)


def _zero_based_links(value):
    if isinstance(value, list):
        return [_zero_based_links(item) for item in value]
    if np.asarray(value).dtype.kind not in 'iuf':
        return value
    return _zero_based_index(value)


def _zero_based_index(value):
    index = matlab_index(value)
    if index is None:
        return value - 1
    return index - 1


def infer_dataformat(filename: str | Path | None, dataformat: str | None = None) -> str:
    """Infer an EEGLAB-style import data format from a filename."""
    if dataformat and dataformat != "auto":
        return dataformat.lower()
    suffix = Path(filename or "").suffix.lower()
    if suffix in TEXT_EXTENSIONS:
        return "ascii"
    if suffix in MATLAB_EXTENSIONS:
        return "matlab"
    if suffix in NUMPY_EXTENSIONS:
        return suffix[1:]
    if suffix == ".fdt":
        return "float32le"
    return "ascii"


def load_data_array(
    data: Any,
    *,
    dataformat: str = "auto",
    nbchan: int | None = None,
    variable: str | None = None,
) -> np.ndarray:
    """Load a data array from an EEGLAB-style ``pop_importdata`` source."""
    if isinstance(data, (str, Path)):
        filename = Path(data)
        resolved_format = infer_dataformat(filename, dataformat)
        if resolved_format == "ascii":
            delimiter = "," if filename.suffix.lower() == ".csv" else None
            return np.loadtxt(filename, delimiter=delimiter)
        if resolved_format in {"matlab", "mat"}:
            mat = scipy.io.loadmat(filename, squeeze_me=True, struct_as_record=False)
            if variable:
                return np.asarray(mat[variable])
            keys = [key for key in mat if not key.startswith("__")]
            if not keys:
                raise ValueError(f"No MATLAB variables found in {filename}")
            return np.asarray(mat["data"] if "data" in mat else mat[keys[0]])
        if resolved_format == "npy":
            return np.asarray(np.load(filename, allow_pickle=False))
        if resolved_format == "npz":
            with np.load(filename, allow_pickle=False) as archive:
                key = variable or ("data" if "data" in archive else archive.files[0])
                return np.asarray(archive[key])
        if resolved_format in FLOAT32_FORMATS:
            dtype = ">f4" if resolved_format == "float32be" else "<f4"
            values = np.fromfile(filename, dtype=dtype)
            if nbchan and nbchan > 0:
                if values.size % nbchan:
                    raise ValueError("float32 file length is not divisible by nbchan")
                return values.reshape((values.size // int(nbchan), int(nbchan))).T
            return values[np.newaxis, :]
        raise ValueError(f"Unsupported import data format: {resolved_format}")
    return np.asarray(data)


def eeg_from_data(
    data: Any,
    *,
    srate: float = 1.0,
    setname: str = "",
    nbchan: int | None = None,
    pnts: int | None = None,
    xmin: float = 0.0,
    subject: str = "",
    condition: str = "",
    group: str = "",
    session: int | str | None = None,
    comments: str = "",
    ref: str | list[int] = "common",
    chanlocs: list[dict[str, Any]] | np.ndarray | None = None,
    filename: str = "",
    filepath: str = "",
) -> dict[str, Any]:
    """Build a checked EEGLAB-like EEG dict from channel-major data.

    When ``nbchan`` matches the column count, the array is transposed so rows
    are channels. A row count that differs from ``nbchan`` is kept, including
    an extra non-EEG channel.
    """
    array = np.asarray(data)
    if array.ndim == 1:
        array = array[np.newaxis, :]
    if array.ndim not in {2, 3}:
        raise ValueError("EEG data must be 1-D, 2-D, or 3-D")
    if nbchan and array.ndim == 2 and array.shape[0] != int(nbchan) and array.shape[1] == int(nbchan):
        array = array.T
    if not nbchan and array.ndim == 2 and array.shape[0] > array.shape[1]:
        raise ValueError(
            "Cannot determine channel-major orientation for a 2-D array with more "
            "rows than columns; pass nbchan to specify the number of channels."
        )
    if pnts and array.ndim == 2:
        pnts = int(pnts)
        if pnts > 0 and array.shape[1] % pnts == 0:
            array = array.reshape((array.shape[0], pnts, array.shape[1] // pnts))
    nbchan = int(array.shape[0])
    pnts = int(array.shape[1])
    trials = int(array.shape[2]) if array.ndim == 3 else 1
    srate = float(srate)
    xmax = float(xmin) + ((pnts - 1) / srate if pnts and srate else 0.0)
    eeg = eeg_emptyset()
    eeg.update(
        {
            "setname": setname,
            "filename": filename,
            "filepath": filepath,
            "subject": subject,
            "condition": condition,
            "group": group,
            "session": [] if session is None or session == "" else session,
            "comments": comments,
            "nbchan": nbchan,
            "pnts": pnts,
            "trials": trials,
            "srate": srate,
            "xmin": float(xmin),
            "xmax": xmax,
            "times": linspace(float(xmin) * 1000, xmax * 1000, pnts) if pnts else np.array([]),
            "data": array,
            "chanlocs": _default_chanlocs(nbchan) if chanlocs is None else chanlocs,
            "ref": ref,
            "saved": "no",
        }
    )
    with strict_mode(False):
        return eeg_checkset(eeg)


def read_table_records(
    filename: str | Path,
    *,
    fields: list[str] | tuple[str, ...] | None = None,
    skipline: int = 0,
    delimiter: str | int | None = None,
) -> list[dict[str, Any]]:
    """Read a simple CSV/TSV/whitespace table into record dictionaries."""
    path = Path(filename)
    with path.open(newline="", encoding="utf-8") as stream:
        rows = [row for row in _read_rows(stream, path.suffix.lower(), delimiter) if row]
    rows = rows[int(skipline) :]
    if not rows:
        return []
    field_names = list(fields or [])
    if not field_names:
        first = rows[0]
        if any(not _is_float(value) for value in first):
            field_names = [str(value).strip() for value in first]
            rows = rows[1:]
        else:
            field_names = ["type", "latency", *[f"field{index}" for index in range(3, len(first) + 1)]]
    if any(len(row) != len(field_names) for row in rows):
        raise ValueError("All rows must have the same number of values as field names")
    return [dict(zip(field_names, (_coerce_value(value) for value in row))) for row in rows]


def records_to_events(
    records: list[dict[str, Any]],
    *,
    srate: float,
    timeunit: float | None = None,
) -> list[dict[str, Any]]:
    """Convert table records with a latency field to EEGLAB event dicts."""
    events = []
    for record in records:
        if "latency" not in record:
            raise ValueError("Imported event records must include a latency field")
        event = dict(record)
        event["latency"] = _latency_to_samples(event["latency"], srate=srate, timeunit=timeunit)
        if "duration" in event and timeunit is not None and not (isinstance(timeunit, float) and math.isnan(timeunit)):
            event["duration"] = float(event["duration"]) * float(timeunit) * float(srate)
        if "type" not in event:
            event["type"] = "event"
        events.append(event)
    events.sort(key=lambda item: float(item.get("latency", math.inf)))
    return events


def events_to_records(events: Any) -> list[dict[str, Any]]:
    """Normalize EEG event containers to a list of dictionaries."""
    if events is None:
        return []
    records = struct_records(events)
    if records is not None:
        return [dict(record) for record in records]
    if isinstance(events, np.ndarray):
        events = list(events.ravel(order="F"))
    if isinstance(events, dict):
        return [dict(events)]
    return [dict(event) for event in events]


def _mne_chanloc(channel: dict[str, Any], kind: str) -> dict[str, Any]:
    chanloc = {"labels": channel["ch_name"], "type": kind.upper()}
    x, y, z = channel["loc"][:3]
    if np.all(np.isfinite([x, y, z])) and np.any([x, y, z]):
        # MNE head coordinates are RAS metres; EEGLAB's default nosedir +X is ALS (as in MNE's EEGLAB export).
        chanloc.update(X=float(y), Y=float(-x), Z=float(z))
    return chanloc


def mne_raw_to_eeg(raw: mne.io.BaseRaw, *, setname: str = "", filename: str = "") -> dict[str, Any]:
    """Convert an MNE Raw object to an EEGPrep EEG dict."""
    channel_types = raw.get_channel_types()
    voltage_types = {"eeg", "eog", "ecg", "emg", "seeg", "ecog", "dbs", "bio"}
    data = raw.get_data(units={kind: "uV" for kind in voltage_types.intersection(channel_types)})
    # EEGLAB imports run eeg_checkchanlocs, which strips "EEG " label prefixes (eeg_checkchanlocs.m line 220).
    chanlocs, _chaninfo, _all_locations = eeg_checkchanlocs(
        [_mne_chanloc(channel, kind) for channel, kind in zip(raw.info["chs"], channel_types)]
    )
    eeg = eeg_from_data(
        data,
        srate=float(raw.info["sfreq"]),
        setname=setname,
        nbchan=len(raw.ch_names),
        chanlocs=chanlocs,
        filename=Path(filename).name if filename else "",
        filepath=str(Path(filename).parent) if filename else "",
    )
    annotations = raw.annotations
    if annotations is not None and len(annotations):
        eeg["event"] = [
            {
                "type": str(annotation["description"]).strip() or "boundary",
                # MNE onsets count from first_samp=0, so remove raw.first_time to index the imported data.
                "latency": (float(annotation["onset"]) - raw.first_time) * float(raw.info["sfreq"]) + 1,
                "duration": float(annotation["duration"]) * float(raw.info["sfreq"]),
            }
            for annotation in annotations
        ]
    return eeg


def eeg_to_mne_raw(eeg: dict[str, Any]) -> mne.io.RawArray:
    """Convert a continuous EEGPrep EEG dict to MNE RawArray."""
    mne = import_optional_dependency("mne", feature="eeg_to_mne_raw")
    data = np.asarray(eeg["data"])
    if data.ndim == 3:
        data = data.reshape((data.shape[0], data.shape[1] * data.shape[2]))
    ch_names = channel_labels(eeg)
    info = mne.create_info(ch_names=ch_names, sfreq=float(eeg["srate"]), ch_types="eeg")
    raw = mne.io.RawArray(data / 1_000_000.0, info, verbose=False)
    events = events_to_records(eeg.get("event"))
    if events:
        onset = []
        duration = []
        description = []
        for event in events:
            latency = float(event.get("latency", 1))
            onset.append((latency - 1) / float(eeg["srate"]))
            duration.append(float(event.get("duration", 0) or 0) / float(eeg["srate"]))
            description.append(str(event.get("type", "event")))
        raw.set_annotations(mne.Annotations(onset, duration, description))
    return raw


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write JSON using EEGPrep-safe conversion for NumPy containers."""
    with Path(path).open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(json_safe(payload), stream, indent=2, sort_keys=True)
        stream.write("\n")


def json_safe(value: Any) -> Any:
    """Convert common NumPy/Path containers to JSON-serializable values."""
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value


def _read_rows(stream: Any, suffix: str, delimiter: str | int | None) -> list[list[str]]:
    if delimiter is not None:
        delimiters = chr(delimiter) if isinstance(delimiter, int) else str(delimiter)
        if len(delimiters) == 1:
            return [row for row in csv.reader(stream, delimiter=delimiters)]
        pattern = f"[{re.escape(delimiters)}]+"
        return [re.split(pattern, line.strip()) for line in stream if line.strip()]
    if suffix == ".csv":
        return [row for row in csv.reader(stream)]
    if suffix == ".tsv":
        return [row for row in csv.reader(stream, delimiter="\t")]
    return [line.split() for line in stream if line.strip()]


def _is_float(value: Any) -> bool:
    try:
        float(value)
    except (TypeError, ValueError):
        return False
    return True


def _coerce_value(value: str) -> Any:
    value = value.strip()
    if value == "":
        return ""
    try:
        numeric = float(value)
    except ValueError:
        return value
    return int(numeric) if numeric.is_integer() else numeric


def _latency_to_samples(value: Any, *, srate: float, timeunit: float | None) -> float:
    latency = float(value)
    if timeunit is None or (isinstance(timeunit, float) and math.isnan(timeunit)):
        return latency
    return latency * float(timeunit) * float(srate) + 1


def _default_chanlocs(nbchan: int) -> list[dict[str, Any]]:
    return [{"labels": f"Ch{index}", "type": "EEG"} for index in range(1, int(nbchan) + 1)]


def channel_labels(eeg: dict[str, Any]) -> list[str]:
    """Return channel labels for an EEGLAB-like EEG dict."""
    chanlocs = eeg.get("chanlocs")
    if chanlocs is None:
        chanlocs = []
    if isinstance(chanlocs, np.ndarray):
        chanlocs = chanlocs.tolist()
    labels = []
    for index in range(int(eeg.get("nbchan", 0))):
        if index < len(chanlocs) and isinstance(chanlocs[index], dict):
            labels.append(str(chanlocs[index].get("labels") or f"Ch{index + 1}"))
        else:
            labels.append(f"Ch{index + 1}")
    return labels
