"""Power-unit labels for EEGLAB-style ``newtimef`` outputs."""

from __future__ import annotations

from typing import Any

import numpy as np


def _raw_power(values: dict[str, Any]) -> bool:
    baseline = values.get("baseline", 0)
    if baseline is None:
        return False
    arr = np.asarray(baseline, dtype=float).ravel()
    return arr.size == 1 and bool(np.isnan(arr[0])) and str(values.get("trialbase", "off")).lower() == "off"


def newtimefpowerunit(params: dict[str, Any] | None = None, signalunit: str = r"\muV") -> str:
    """Return the EEGLAB power label for the signal unit and baseline settings."""
    values = params or {}
    log = str(values.get("scale", "log")).lower() == "log"
    if _raw_power(values):
        power = f"{signalunit}^{{2}}"
        return f"10*log10({power})" if log else power
    if str(values.get("basenorm", "off")).lower() == "on":
        return "10*log(std.)" if log else "std."
    return "dB" if log else "ratio to baseline"


def format_power_unit_label(label: str) -> str:
    """Render the MATLAB power label as plain plot text."""
    return label.replace(r"\mu", "µ").replace("^{2}", "²")


__all__ = ["newtimefpowerunit"]
