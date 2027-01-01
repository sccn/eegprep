"""Write single-dataset PAC files for EEGLAB."""

from pathlib import Path
import struct
from typing import Any

import numpy as np

from eegprep.functions.popfunc.plot_utils import channel_labels, component_activations
from eegprep.functions.studyfunc.std_datasum import std_datasum
from eegprep.functions.studyfunc.std_savedat import std_savedat


def pac_file_path(EEG: dict[str, Any], outputfile: str, kind: str) -> Path | None:
    """Append the PAC extension to an explicit stem or replace the dataset extension."""
    ext = "datpac" if kind == "chan" else "icapac"
    if outputfile:
        return Path(f"{outputfile}.{ext}")
    filename = EEG.get("filename")
    if not filename:
        return None
    return Path(EEG.get("filepath") or "") / Path(filename).with_suffix("." + ext).name


def _cell_row(items: list[Any]) -> np.ndarray:
    row = np.empty((1, len(items)), dtype=object)
    for index, item in enumerate(items):
        row[0, index] = item
    return row


def save_pac_file(path: Path, EEG: dict[str, Any], saved: dict[str, Any], params: dict[str, Any]) -> None:
    """Write full PAC grids and the input metadata EEGLAB checks before reuse."""
    kind = saved["kind"]
    rows = sorted(set(saved["ids1"]) | set(saved["ids2"]))
    source = np.asarray(EEG["data"])
    if kind == "comp":
        stored = EEG.get("icaact")
        if stored is not None and np.asarray(stored).size:
            source = np.asarray(stored)
        else:
            source = component_activations(EEG).astype(source.dtype)

    parameters = [
        "wavelet",
        params["cycles"],
        "padratio",
        params["padratio"],
        "freqs2",
        params["freqphase"],
        "wavelet2",
        params["cyclephase"],
        "freqscale",
        params["freqscale"],
    ]
    for key, value in params["pac_options"].items():
        if key != "newfig":
            parameters.extend([key, np.zeros((0, 0)) if value is None else value])
    parameters.extend(["freqs", params["freqs"]])

    trials = source.shape[2] if source.ndim == 3 else 1
    dims = [source.shape[1], trials, EEG["srate"], EEG["xmin"], EEG["xmax"]]
    payload: dict[str, Any] = {
        "freqs": np.asarray(saved["freqs"], dtype=float),
        "times": np.asarray(saved["times"], dtype=float),
        "datatype": "PAC",
        "parameters": _cell_row(parameters),
        "pacinput": {
            "dims": np.asarray(dims, dtype=float),
            "rows": np.asarray(rows, dtype=float),
            "sums": _cell_row([std_datasum(source[row - 1]) for row in rows]),
        },
    }
    for (i, j), values in saved["pairs"].items():
        payload[f"{kind}{i}_{j}_pac"] = values.astype(np.complex64 if np.iscomplexobj(values) else np.float32)
    if kind == "chan":
        payload["rmcomps"] = np.zeros((0, 0))
        if np.size(EEG.get("chanlocs", [])):
            labels = channel_labels(EEG)
            for side in (1, 2):
                payload[f"chanlabels{side}"] = _cell_row([labels[i - 1] for i in saved[f"ids{side}"]])

    std_savedat(path, payload)
    if kind == "chan":
        with path.open("ab") as stream:
            stream.write(_empty_struct_element(b"interp"))


def _empty_struct_element(name: bytes) -> bytes:
    # MAT level 5 struct([]) has no fields. scipy.io.savemat cannot encode it.
    padded = name + b"\0" * (-len(name) % 8)
    payload = (
        struct.pack("<IIII", 6, 8, 2, 0)  # mxSTRUCT_CLASS
        + struct.pack("<IIii", 5, 8, 0, 0)  # dimensions 0 x 0
        + struct.pack("<II", 1, len(name))
        + padded
        + struct.pack("<Ii", (4 << 16) | 5, 1)  # field name length
        + struct.pack("<II", 1, 0)  # no field names
    )
    return struct.pack("<II", 14, len(payload)) + payload
