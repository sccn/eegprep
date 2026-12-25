"""Option parsing shared by the clean_rawdata functions and the EEGLAB bridge."""

from typing import Any

import numpy as np


def burst_rejection_is_on(value: Any) -> bool:
    """Return whether to reject bursts instead of repairing them with ASR."""
    if value is None:
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str) and value.lower() in ("on", "off"):
        return value.lower() == "on"
    raise ValueError(f"BurstRejection must be 'on', 'off', True, False or None, got {value!r}.")
