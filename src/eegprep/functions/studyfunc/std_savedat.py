"""Save EEGPrep STUDY measure data sidecars."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from scipy.io import savemat

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.popfunc._file_io import json_safe
from eegprep.functions.popfunc.pop_saveset import _existing_mode
from eegprep.functions.studyfunc.pop_savestudy import _mat5_too_large, _write_mat73_file


def std_savedat(tmpfile: str | Path, structure: Any) -> Path:
    """Save a measure structure as JSON or MATLAB-compatible MAT data."""
    path = Path(tmpfile)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".json":
        path.write_text(json.dumps(json_safe(structure), indent=2, sort_keys=True), encoding="utf-8")
        return path
    payload = _mat_payload(structure)
    if "datafile" not in payload and "datafiles" not in payload:
        payload["datafile"] = str(path.with_suffix(".set"))
    payload["date"] = date.today().strftime("%d-%b-%Y")
    mode = _existing_mode(path)
    with TemporaryDirectory(dir=path.parent) as directory:
        temporary = Path(directory) / path.name
        v73 = _needs_v73(payload)
        if not v73:
            try:
                savemat(temporary, payload, appendmat=False, long_field_names=True, do_compression=False)
            except (OverflowError, ValueError) as exc:
                if not _mat5_too_large(exc):
                    raise
                v73 = True
        if v73:
            _write_mat73_file(temporary, payload)
        if mode is not None:
            temporary.chmod(mode)
        temporary.replace(path)
    return path


def _needs_v73(payload: dict[str, Any]) -> bool:
    return not EEG_OPTIONS["option_saveversion6"] or any(
        isinstance(value, np.ndarray) and value.nbytes >= 2**31 for value in payload.values()
    )


def _mat_payload(structure: Any) -> dict[str, Any]:
    if isinstance(structure, dict):
        return {str(key): _mat_value(value) for key, value in structure.items()}
    return {"data": _mat_value(structure)}


def _mat_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, (list, tuple)):
        try:
            return np.asarray(value)
        except ValueError:
            return np.asarray(value, dtype=object)
    return value


__all__ = ["std_savedat"]
