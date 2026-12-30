"""Raw EEG file readers used by EEG-BIDS import workflows."""

from __future__ import annotations

import os
from typing import Any

import numpy as np

from eegprep.functions.popfunc.pop_loadbv import pop_loadbv
from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf


def load_raw_eeg_file(
    filename: str,
    *,
    dtype: np.dtype,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Load a supported BIDS raw EEG file into an EEG dictionary."""
    _path, ext = os.path.splitext(filename)
    ext = ext.lower()

    if ext == ".set":
        from eegprep.functions.popfunc.pop_loadset import pop_loadset

        eeg = pop_loadset(filename)
        eeg["data"] = eeg["data"].astype(dtype)
        report = {"ImporterUsed": "pop_loadset"}
        srate = eeg["srate"]
        return eeg, srate, report

    if ext == ".vhdr":
        return _load_brainvision_file(filename, dtype=dtype)

    if ext in {".edf", ".bdf"}:
        return _load_edf_bdf_file(filename, dtype=dtype)

    if ext in [".fdt", ".vmrk", ".eeg"]:
        raise ValueError(
            f"pop_load_frombids should be called with the main data file, but was called on a sidecar file: {filename}."
        )
    raise ValueError(f"Unsupported file format: {ext}. Supported formats are .set, .edf, .bdf, .vhdr.")


def _load_brainvision_file(
    filename: str,
    *,
    dtype: np.dtype,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    eeg = pop_loadbv(filename)
    eeg["data"] = np.asarray(eeg["data"], dtype=dtype)
    srate = float(np.asarray(eeg["srate"]).reshape(-1)[0])
    eeg["chaninfo"].setdefault("nosedir", "+X")
    return eeg, srate, {"ImporterUsed": "pop_loadbv"}


def _load_edf_bdf_file(
    filename: str,
    *,
    dtype: np.dtype,
) -> tuple[dict[str, Any], float, dict[str, Any]]:
    """Read EDF or BDF without BioSig, with the calibration and events of ``pop_biosig``."""
    eeg, importer = read_edf_bdf(filename)
    eeg["data"] = np.asarray(eeg["data"], dtype=dtype)
    srate = float(np.asarray(eeg["srate"]).reshape(-1)[0])
    eeg["chaninfo"].setdefault("nosedir", "+X")
    return eeg, srate, {"ImporterUsed": importer}
