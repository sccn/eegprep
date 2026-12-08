"""Example plugin function."""

from copy import deepcopy

import numpy as np


def pop_example_gain(EEG, gain=1.0, *, return_com=False):
    """Multiply ``EEG['data']`` by ``gain``."""
    output = deepcopy(EEG)
    output["data"] = np.asarray(EEG["data"], dtype=float) * float(gain)
    command = f"EEG = pop_example_gain(EEG, {float(gain):g});"
    return (output, command) if return_com else output
