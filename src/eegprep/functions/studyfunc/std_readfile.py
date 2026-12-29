"""Read EEGLAB STUDY measure files, preserving MATLAB trial dimensions."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import groupby
import re
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.io import loadmat, whosmat

from eegprep.functions.adminfunc.eeg_getdatact import eeg_getdatact
from eegprep.functions.miscfunc.value_parsing import is_empty_value
from eegprep.functions.popfunc._file_io import json_safe
from eegprep.functions.popfunc.plot_utils import channel_labels, eeg_times_ms
from eegprep.functions.studyfunc.pop_savestudy import _study_for_mat
from eegprep.functions.studyfunc.std_savedat import std_savedat
from eegprep.functions.popfunc._matlab_fields import convert_matlab
from eegprep.functions.popfunc.pop_loadset_h5 import _read_value


def std_readfile(filename: str | Path, variables: list[str] | None = None) -> dict[str, Any]:
    """Read selected variables from a v6 or v7.3 EEGLAB measure file."""
    if not h5py.is_hdf5(filename):
        raw = loadmat(filename, variable_names=variables, struct_as_record=False, appendmat=False)
        return {
            key: value if value.dtype.kind in "iufc" else convert_matlab(value)
            for key, value in raw.items()
            if not key.startswith("_")
        }
    values = {}
    with h5py.File(filename, "r") as handle:
        for name in handle if variables is None else variables:
            if name.startswith("#") or name not in handle:
                continue
            node = handle[name]
            if (
                isinstance(node, h5py.Dataset)
                and node.attrs.get("MATLAB_class") in (b"single", b"double")
                and "MATLAB_empty" not in node.attrs
            ):
                value = node[()].T
            else:
                value = _read_value(node)
            if isinstance(value, np.ndarray) and value.dtype.names == ("real", "imag"):
                value = value["real"] + 1j * value["imag"]
            values[name] = value
    return values


@dataclass
class Measure[T]:
    """Trial matrices or reduced fields for one dataset, keyed by channel label or 1-based IC."""

    values: dict[str | int, T]
    axes: dict[str, np.ndarray]
    params: dict[str, Any]
    trialinfo: list[dict[str, Any]]
    labels: tuple[str, ...] = ()


_TYPES = {
    "erp": ("ERP",),
    "spec": ("SPECTRUMABS", "SPECTRUMLOG"),
    "timef": ("TIMEF",),
    "erpim": ("ERPIMAGE",),
    "topo": ("TOPO",),
}
_AXES = {"erp": ("times",), "spec": ("freqs",), "timef": ("freqs", "times"), "erpim": ("times",), "topo": ()}
_METADATA = [
    "datatype",
    "datafiles",
    "datafile",
    "datatrials",
    "trialinfo",
    "parameters",
    "labels",
    "times",
    "freqs",
    "events",
    "chanlocsforinterp",
]


def _session(value):
    return "1" if is_empty_value(value) else str(value).removesuffix(".0")


def measure_paths(study, measure, components, *, bids=None):
    """Group dataset positions by subject/session, using the first resolved dataset folder."""
    infos = study.get("datasetinfo", [])
    sessions = [_session(info.get("session")) for info in infos]
    grouped = {}
    for index, info in enumerate(infos):
        identity = (info.get("subject"), sessions[index]) if measure != "topo" else index
        grouped.setdefault(identity, []).append(index)
    paths = []
    for indices in grouped.values():
        info = infos[indices[0]]
        files = [Path(infos[i].get("filepath") or "") / (infos[i].get("filename") or "") for i in indices]
        if len(set(files)) != len(files) or not all(file.is_file() for file in files):
            paths.append((None, indices))
            continue
        if measure == "topo":
            path = files[0].with_suffix(".icatopo")
        else:
            base = str(info["subject"])
            if len(set(sessions)) > 1:
                base += "_ses-" + sessions[indices[0]].zfill(2)
            extension = (".ica" if components else ".dat") + measure
            task = study.get("task")
            if not base or any(char in base + (task or "") for char in ("/", "\\")):
                raise ValueError("Invalid STUDY subject or task in measure filename")
            path = files[0].parent / (base + extension)
            if task and (bids is None or bids):
                task_path = path.with_name(base + "_" + task + extension)
                if bids is None and task_path.is_file() and path.is_file():
                    raise ValueError(f"Ambiguous STUDY task for {path}")
                if bids or task_path.is_file():
                    path = task_path
        paths.append((path, indices))
    # Multiple selections of one recording cannot share a unique trial block or scalp file.
    counts = Counter(path for path, _ in paths)
    return [(path if counts[path] == 1 else None, indices) for path, indices in paths]


def _names(path):
    if h5py.is_hdf5(path):
        with h5py.File(path) as handle:
            return set(handle)
    return {name for name, _, _ in whosmat(path, appendmat=False)}


def _variables(path, meta, montage, components):
    names = _names(path)
    if components:
        pattern = r"comp([1-9]\d*)_grid" if meta["datatype"] == "TOPO" else r"comp([1-9]\d*)"
        return {int(m[1]): key for key in names if (m := re.fullmatch(pattern, key))}
    labels = meta["labels"]
    if len(set(label.lower() for label in labels)) != len(labels):
        raise ValueError(f"Duplicate channel labels in {path}")
    numbers = {int(m[1]) for key in names if (m := re.fullmatch(r"chan([1-9]\d*)", key))}
    # std_ersp and std_erpimage can number a subset by the original montage.
    if numbers == set(range(1, len(labels) + 1)):
        return {label: f"chan{i}" for i, label in enumerate(labels, 1)}
    if (
        len(numbers) != len(labels)
        or any(i > len(montage) for i in numbers)
        or {montage[i - 1] for i in numbers} != set(labels)
    ):
        raise ValueError(f"Ambiguous channel numbers in {path}")
    return {montage[i - 1]: f"chan{i}" for i in sorted(numbers)}


def _text(value):
    return "" if is_empty_value(value) else str(value).removesuffix(".0")


def _blocks(meta, infos, datasets, measure):
    files = [Path(name.replace("\\", "/")) for name in meta["datafiles"]]
    trials = meta["datatrials"]
    rows = meta["trialinfo"]
    if isinstance(rows, dict):
        rows = [rows]
    # index is a STUDY row number, not an offset in datafiles.
    runs = [list(group) for _, group in groupby(rows, key=lambda row: row["index"])]
    if len(runs) != len(files) or len(set(files)) != len(files) or len({run[0]["index"] for run in runs}) != len(runs):
        raise ValueError("Ambiguous datafiles and trialinfo blocks")
    if isinstance(trials, np.ndarray):
        trials = list(trials.ravel(order="F"))
    if len(trials) < len(files) or any(not is_empty_value(x) for x in trials[len(files) :]):
        raise ValueError("Invalid datatrials layout")
    offsets = np.cumsum([0, *(len(run) for run in runs)])
    used = set()
    for info, eeg in zip(infos, datasets, strict=True):
        path = Path(info["filepath"]) / info["filename"]
        matches = [i for i, file in enumerate(files) if file == path]
        if not matches:
            matches = [i for i, file in enumerate(files) if file.name == path.name]
        if (
            not matches
            and len(files) == 1
            and not files[0].exists()
            and runs[0][0].get("setname") == info.get("setname")
        ):
            matches = [0]
        if len(matches) != 1 or matches[0] in used:
            raise ValueError(f"Cannot match {path} to a unique measure file row")
        i = matches[0]
        used.add(i)
        block = runs[i]
        for key in ("subject", "condition", "group", "session", "run"):
            normalize = _session if key == "session" else _text
            if not normalize(info.get(key)) and len({_text(row.get(key)) for row in block}) > 1:
                continue
            if any(normalize(row.get(key)) != normalize(info.get(key)) for row in block):
                raise ValueError(f"Measure {key} differs for {path}")
        selection = np.asarray(trials[i]).ravel()
        count = int(eeg["trials"])
        if selection.size:
            if (
                len(selection) != len(block)
                or not np.all(selection == np.floor(selection))
                or np.any(selection < 1)
                or np.any(selection > count)
                or len(np.unique(selection)) != len(selection)
            ):
                raise ValueError(f"Invalid trial selection for {path}")
        elif len(block) != count and not (measure == "spec" and count == 1):
            raise ValueError(f"Trial count differs for {path}")
        yield i, slice(offsets[i], offsets[i + 1]), block, selection.astype(int) - 1, offsets[-1]


def _deferred(command, key, eeg, meta, params, position, selection):
    # Only the data selector is meaningful. File paths and MATLAB expressions are never evaluated.
    match = re.fullmatch(
        r"squeeze\(eeg_getdatact\(\{[^{}]*\},\s*'(channel|component)',\s*([1-9]\d*),\s*"
        r"(?:'rmcomps',\s*\{[\d\s,:;\[\]]*\},\s*)?"
        r"'trialindices',\s*\{[\d\s,:;\[\]]*\}(?:,\s*'interp',\s*chanlocsforinterp)?\)\);",
        command,
    )
    if not match:
        raise ValueError("Unsupported deferred ERP image")
    kind, number = match[1], int(match[2])
    if kind == "component" and key == number:
        values = eeg_getdatact(eeg, component=[number])
    elif kind == "channel":
        locs = meta.get("chanlocsforinterp")
        if isinstance(locs, dict):
            locs = [locs]
        labels = channel_labels(eeg) if is_empty_value(locs) else [loc["labels"] for loc in locs]
        if number > len(labels) or labels[number - 1] != key:
            raise ValueError("Deferred channel does not match the montage")
        removed = params.get("rmcomps")
        values = eeg_getdatact(
            eeg,
            channel=[number],
            rmcomps=np.atleast_1d(removed[position]) if removed else None,
            interp=None if is_empty_value(locs) else locs,
        )
    else:
        raise ValueError("Deferred component does not match its variable")
    return values[0][:, selection] if selection.size else values[0]


def read_measures(path, infos, datasets, measure, components, requested=None):
    """Validate identities before splitting pooled trials into the current dataset order."""
    meta = std_readfile(path, _METADATA)
    if meta["datatype"] not in _TYPES[measure]:
        raise ValueError(f"Invalid measure datatype in {path}")
    mapping = _variables(path, meta, channel_labels(datasets[0]), components)
    labels = () if components else tuple(mapping)
    if requested is not None:
        if not components:
            lookup = {name.lower(): name for name in mapping}
            requested = [lookup.get(name.lower(), name) for name in requested]
        missing = set(requested) - mapping.keys()
        if missing:
            raise ValueError(f"Missing {measure} rows {missing} in {path}")
        mapping = {key: mapping[key] for key in requested}
    if not mapping:
        raise ValueError(f"No measure rows in {path}")
    if measure == "topo":
        if any(key > np.shape(datasets[0]["icawinv"])[1] for key in mapping):
            raise ValueError(f"Invalid component numbers in {path}")
        if Path(meta["datafile"].replace("\\", "/")).name != infos[0]["filename"]:
            raise ValueError(f"Wrong topography dataset in {path}")
        variables = [f"comp{k}_{part}" for k in mapping for part in ("grid", "x", "y")]
        arrays = std_readfile(path, variables)
        axes = {axis: arrays[f"comp{next(iter(mapping))}_{axis}"].ravel() for axis in ("x", "y")}
        grids = {k: arrays[name] for k, name in mapping.items()}
        if any(grid.shape != (len(axes["x"]), len(axes["y"])) for grid in grids.values()):
            raise ValueError(f"Invalid grid dimensions in {path}")
        return [Measure(grids, axes, {}, [])]
    pairs = meta["parameters"]
    params = dict(zip(pairs[::2], pairs[1::2], strict=True))
    if measure == "spec":
        params["logtrials"] = "on" if meta["datatype"] == "SPECTRUMLOG" else "off"
    axes = {axis: meta[axis].ravel() for axis in _AXES[measure]}
    variables = std_readfile(path, list(mapping.values()))
    result = []
    for eeg, (i, section, rows, selection, total) in zip(
        datasets, _blocks(meta, infos, datasets, measure), strict=True
    ):
        if components:
            if any(key > len(eeg["icaweights"]) for key in mapping):
                raise ValueError(f"Invalid component numbers in {path}")
        elif is_empty_value(params.get("interp")) and is_empty_value(meta.get("chanlocsforinterp")):
            montage = [label.lower() for label in channel_labels(eeg)]
            if any(montage.count(key.lower()) != 1 for key in mapping):
                raise ValueError(f"Measure labels do not match the dataset montage in {path}")
        if measure in ("erp", "erpim") and not np.allclose(axes["times"], eeg_times_ms(eeg)):
            raise ValueError(f"Time axis differs in {path}")
        values = {}
        for key, variable in mapping.items():
            value = variables[variable]
            if measure == "erpim" and isinstance(value, str):
                value = _deferred(value, key, eeg, meta, params, i, selection)
            else:
                shape = (*(len(axis) for axis in axes.values()), total)
                if total == 1 and value.shape == shape[:-1]:
                    value = value[..., None]
                if value.shape != shape:
                    raise ValueError(f"Invalid dimensions for {variable} in {path}")
                value = value[..., section]
            if measure == "timef" and not np.iscomplexobj(value):
                raise ValueError(f"Expected complex trials in {path}")
            if meta["datatype"] == "SPECTRUMLOG":
                value = 10.0 ** (np.asarray(value, dtype=float) / 10.0)
            values[key] = value
        local = dict(params)
        if "rmcomps" in params:
            local["rmcomps"] = np.asarray(params["rmcomps"][i]).ravel().tolist()
        if measure == "erpim" and not is_empty_value(meta.get("events")):
            local["events"] = np.asarray(meta["events"]).ravel()[section]
        local["trialindices"] = selection + 1
        result.append(Measure(values, axes, local, json_safe(rows), labels))
    return result


def save_measures(path, infos, records, measure, components):
    """Store EEGLAB trial variables, preserving the order of datafiles and trialinfo."""
    first = records[0]
    keys = list(first.values)
    if any(record.values.keys() != first.values.keys() for record in records):
        raise ValueError("Pooled measures require the same channels or components in each dataset")
    if measure == "topo":
        info = infos[0]
        payload = {
            "datatype": "TOPO",
            "trialinfo": _study_for_mat({key: info.get(key) for key in ("condition", "group", "session")}),
        }
        for key, grid in first.values.items():
            payload[f"comp{key}_grid"] = grid
            for axis in ("x", "y"):
                payload[f"comp{key}_{axis}"] = first.axes[axis][:, None]
        std_savedat(path, payload)
        return
    params = dict(first.params)
    files = [str(Path(info["filepath"]) / info["filename"]) for info in infos]
    rows = [row for record in records for row in record.trialinfo]
    trials = [list(range(1, len(record.trialinfo) + 1)) if measure == "erpim" else [] for record in records]
    payload = {
        **first.axes,
        "datatype": _TYPES[measure][0],
        "datafiles": _study_for_mat(files),
        "datatrials": _study_for_mat(trials),
        "trialinfo": _study_for_mat(rows),
    }
    if not components:
        payload["labels"] = _study_for_mat(keys)
        # std_readfile.m checks unmarked files against the original channel order.
        payload["chanorder"] = 1.0
    if measure != "timef":
        params = {
            "components" if components else "channels": keys,
            "savetrials": "on",
            "fileout": str(path.with_suffix("")),
            "trialinfo": rows,
            **params,
        }
    if any(not is_empty_value(record.params.get("rmcomps")) for record in records):
        params["rmcomps"] = [record.params.get("rmcomps", []) for record in records]
    if measure == "erpim":
        payload["events"] = np.concatenate([np.asarray(record.params.get("events", [])).ravel() for record in records])
        params.pop("events", None)
    if "baseline" in params:
        # A scalar NaN disables baseline correction. STUDY metadata maps it to [].
        params["baseline"] = np.atleast_2d(params["baseline"])
    payload["parameters"] = _study_for_mat([item for pair in params.items() for item in pair])
    for number, key in enumerate(keys, 1):
        value = np.concatenate([record.values[key] for record in records], axis=-1)
        if measure == "spec" and params["logtrials"] == "on":
            payload["datatype"] = "SPECTRUMLOG"
            value = 10 * np.log10(value)
        payload[f"comp{key}" if components else f"chan{number}"] = value
    if measure == "spec":
        if params["specmode"] == "psd":
            payload["freqs"] = first.axes["freqs"][:, None]
        payload["average_spec"] = np.mean(
            [value for key, value in payload.items() if re.fullmatch(r"(chan|comp)\d+", key)], axis=0, keepdims=True
        )
    std_savedat(path, payload)


def measure_files_present(study, measure, components):
    """Check file availability without reading any trial matrices."""
    bids = study.get("etc", {}).get("eegprep", {}).get("measure_bids")
    extension = "timef" if measure in ("ersp", "itc") else measure
    paths = measure_paths(study, extension, components, bids=bids)
    return any(path and path.is_file() for path, _ in paths)
