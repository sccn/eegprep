"""Times in milliseconds relative to the time-locking event."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.functions.miscfunc.misc import round_mat
from eegprep.functions.popfunc.eeg_findboundaries import eeg_findboundaries

_ONEEPOCH_KEYS = ("xmin", "xmax", "pnts", "srate")


def eeg_epochtimes(EEG: dict[str, Any]) -> np.ndarray:
    """Return sample times in ms relative to the time-locking event.

    For multi-epoch datasets, returns ``EEG["times"]``. For a single epoch,
    reconstructs the time axis from ``EEG["etc"]["oneepoch"]`` when valid,
    since ``EEG["times"]`` starts at 0. Returns an empty float array otherwise.
    """
    trials = 1 if EEG.get("trials") is None else int(EEG["trials"])
    if trials > 1:
        return np.asarray(EEG.get("times", []), dtype=float).ravel()
    if trials != 1 or "pnts" not in EEG or "srate" not in EEG:
        return np.empty(0, dtype=float)
    etc = EEG.get("etc")
    record = etc.get("oneepoch") if isinstance(etc, dict) else None
    if not isinstance(record, dict) or not set(_ONEEPOCH_KEYS) <= set(record):
        return np.empty(0, dtype=float)
    if not all(_is_finite_number(record[key]) for key in _ONEEPOCH_KEYS):
        return np.empty(0, dtype=float)
    xmin, xmax, rec_pnts, rec_srate = (float(record[key]) for key in _ONEEPOCH_KEYS)
    pnts = int(EEG["pnts"])
    srate = float(EEG["srate"])
    if rec_pnts != pnts or rec_srate != srate:
        return np.empty(0, dtype=float)
    if int(round_mat((xmax - xmin) * rec_srate)) + 1 != pnts:
        return np.empty(0, dtype=float)
    events = _event_list(EEG.get("event"))
    if events and eeg_findboundaries(EEG=events):
        return np.empty(0, dtype=float)
    return linspace(xmin * 1000, xmax * 1000, pnts)


def _set_oneepoch(EEG: dict[str, Any]) -> None:
    etc = EEG.get("etc")
    EEG["etc"] = dict(etc) if isinstance(etc, dict) else {}
    EEG["etc"]["oneepoch"] = {key: float(EEG[key]) for key in _ONEEPOCH_KEYS}


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return False
    if isinstance(value, (int, float, np.integer, np.floating)):
        return bool(np.isfinite(value))
    return False


def _event_list(events: Any) -> list[Any]:
    if events is None:
        return []
    if isinstance(events, dict):
        return [events]
    if isinstance(events, np.ndarray):
        if events.dtype.names:
            return struct_records(events) or []
        return list(events.ravel())
    if isinstance(events, (list, tuple)):
        return list(events)
    return []
