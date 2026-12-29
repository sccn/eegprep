"""EEG options.

This Python version mirrors the MATLAB key names and default values so you can configure
options in Python pipelines or serialize them to JSON/YAML.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, asdict

import numpy as np


@dataclass
class EEGOptions:
    """Configuration options for EEG processing, mirroring MATLAB EEGLAB options."""

    # STUDY and file options
    option_storedisk: int = 0  # keep at most one dataset in memory
    option_savetwofiles: int = 0  # save header and data as two files
    option_saveversion6: int = 1  # write files in Matlab v6.5 format
    option_saveasstruct: int = 1  # save EEG fields as individual variables
    option_parallel: int = 0  # use parallel toolbox when processing multiple datasets

    # Memory options
    option_single: int = 1  # use single precision in memory
    option_memmapdata: int = 0  # use memory-mapped arrays
    option_eegobject: int = 0  # use EEGLAB EEG object instead of struct

    # ICA options
    option_computeica: int = 1  # precompute ICA activations
    option_scaleicarms: int = 1  # scale ICA components to RMS in microvolt

    # Folder options
    option_rememberfolder: int = 1  # remember last dataset folder

    # Toolbox options
    option_donotusetoolboxes: int = 0  # ignore optional MATLAB toolboxes

    # Experimental Features
    option_native_dialogs: int = 1  # 1 to use native OS file dialogs, 0 for Qt dialogs

    # EEGLAB connectivity and support
    option_showadvanced: int = 0  # show advanced options
    option_boundary99: int = 0  # use type "-99" for boundary events (ERPLAB compatibility)
    option_showpendingplugins: int = 0  # show plugins pending approval
    option_allmenus: int = 0  # show all legacy menu items
    option_htmlingraphics: int = 1  # allow HTML in graphics
    option_checkversion: int = 1  # check for new EEGLAB versions at startup
    option_cachesize: int = 500  # STUDY cache size in MB

    def to_dict(self):
        """Convert the options to a dictionary."""
        return asdict(self)


# Default options instance mirroring the MATLAB file
EEG_OPTIONS = EEGOptions()
EEG_OPTIONS = EEG_OPTIONS.to_dict()


_DOUBLE_PRECISION_INSIDE: ContextVar[bool] = ContextVar("double_precision_inside", default=False)


@contextmanager
def double_precision_inside():
    """Suppress automatic ``apply_option_single`` rounding on inner calls of one function.

    ``clean_artifacts`` uses this so ``clean_drifts``, ``clean_asr``, and
    ``clean_windows`` stay in double precision, while rounding to single values
    only after pre-ASR channel selection or removal where EEGLAB's
    ``pop_select`` rounds. Only the calling thread is affected and
    ``EEG_OPTIONS`` is not changed.
    """
    token = _DOUBLE_PRECISION_INSIDE.set(True)
    try:
        yield
    finally:
        _DOUBLE_PRECISION_INSIDE.reset(token)


def rounds_to_single() -> bool:
    """Whether a function rounds the dataset it returns to single precision."""
    return bool(EEG_OPTIONS["option_single"]) and not _DOUBLE_PRECISION_INSIDE.get()


def apply_option_single(EEG):
    """Round ``data`` and ``icaact`` to single precision when ``option_single`` is set.

    A dataset is saved in single precision. After this rounding the dataset in
    memory equals the one a save and reload gives. EEGLAB rounds in
    ``eeg_checkset.m`` lines 790 to 793, and only when ``data`` is double; here
    each of the two fields is rounded on its own. The dataset is changed in
    place and returned.
    """
    if not rounds_to_single():
        return EEG
    for field in ("data", "icaact"):
        value = EEG.get(field)
        if isinstance(value, np.ndarray) and value.dtype == np.float64:
            EEG[field] = value.astype(np.float32)
    return EEG
