"""Return the signal unit for a spectrum or ERP axis label."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.popfunc._chanutils import chanlocs_as_list

_MEG_REF_TYPES = frozenset({"refmag", "refgrad"})
_UNKNOWN_UNITS = frozenset({"unknown", "n/a"})


def _as_text(value: Any) -> str | None:
    if isinstance(value, str):
        return str(value)
    if isinstance(value, np.ndarray) and value.dtype.kind in "SU":
        if value.size == 1:
            return str(value.reshape(-1)[0])
        if value.size == 0:
            return ""
    return None


def _is_meg_type(value: Any) -> bool:
    text = _as_text(value)
    if not text:
        return False
    lowered = text.lower()
    return lowered.startswith("meg") or lowered in _MEG_REF_TYPES


def eeg_chanunit(chanlocs: Any) -> str:
    """Return the common MEG signal unit, ``'unit'`` if mixed or unknown, or ``'uV'``."""
    locs = chanlocs_as_list(chanlocs)
    if not locs:
        return "uV"
    meg_flags = [_is_meg_type(loc.get("type")) for loc in locs]
    if not any(meg_flags):
        return "uV"
    if not all(meg_flags):
        return "unit"
    first = _as_text(locs[0].get("unit"))
    if not first or first.lower() in _UNKNOWN_UNITS:
        return "unit"
    if any(_as_text(loc.get("unit")) != first for loc in locs[1:]):
        return "unit"
    return f"({first})" if "/" in first else first


__all__ = ["eeg_chanunit"]
