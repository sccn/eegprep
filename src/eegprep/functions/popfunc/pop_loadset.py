"""EEGLAB dataset loading utilities."""

import logging
import os
import zlib
from pathlib import Path, PureWindowsPath

import h5py
import numpy as np
import scipy.io
from scipy.io.matlab import MatReadError

from eegprep.functions.adminfunc.storage import memmap_fdt, read_fdt
from eegprep.functions.guifunc.file_dialogs import choose_input_file
from eegprep.functions.popfunc._file_io import ur_indices_to_zero_based
from eegprep.functions.popfunc._matlab_fields import dataset_from_mat, normalize_icachansind
from eegprep.functions.popfunc._pop_utils import (
    format_history_value,
    is_on,
    parse_key_value_args,
    parse_numeric_sequence,
)
from eegprep.functions.popfunc.pop_loadset_h5 import H5_DAMAGE_ERRORS, _read_set_h5

logger = logging.getLogger(__name__)

default_empty = np.array([])
# Text fields that eeg_emptyset.m initializes to ''.
TEXT_FIELDS = ("setname", "subject", "group", "condition", "comments", "history")
# eeg_emptyset.m and pop_saveset place these fields after times. eeglabio omits times.
FIELDS_AFTER_TIMES = ("chanlocs", "event")
# pop_loadset.m line 66: the uigetfile2 title used when pop_loadset is called without arguments.
FILE_CHOOSER_TITLE = "Load dataset(s) -- pop_loadset()"
FILE_CHOOSER_FILTER = "EEGPrep/EEGLAB datasets (*.set *.mat);;All files (*)"


def loadset(file_path):
    """Load EEGLAB dataset from file (alias for pop_loadset)."""
    return pop_loadset(file_path)


def pop_loadset(file_path=None, *args, loadmode=None, memmap=None, return_com=False, **kwargs):
    """Load an EEGLAB dataset, its metadata, or selected channels.

    Rename the ``.set`` and ``.fdt`` together. If the header stores one
    EEG structure, the loader uses the matching ``.fdt`` name. If it stores
    fields separately, the loader tries the recorded name first and uses
    the matching name only if the recorded file is missing.
    Numeric samples in the header take precedence over ``datfile``.

    Parameters
    ----------
    file_path : str, optional
        Path to the EEGLAB .set file. ``pop_loadset(filename, filepath)`` is
        the older two-argument form; ``filepath`` is ignored when ``filename``
        is already absolute. With no file name, a file chooser opens.
    loadmode : {"all", "info"} or int or sequence of int, optional
        Load all data, metadata without sample data, or selected channels.
        Channel numbers are 1-based, as in EEGLAB.
    verbose : {"on", "off"}, optional
        Log the file path at INFO level before loading it (default "on").
    return_com : bool, optional
        Also return the history command that reloads the same file.

    Returns
    -------
    dict or tuple
        EEGLAB dataset dictionary, or ``(EEG, command)`` with ``return_com``.
        If the file chooser is cancelled, ``None`` or ``(None, "")``.

    Raises
    ------
    ValueError
        If the dataset is invalid or a flat MAT v6 or v7 file contains
        ``times`` but lacks ``chanlocs`` or ``event``.
        If ``check`` or ``verbose`` is not ``"on"``, ``"off"``, or a boolean.
    PermissionError
        If another program has a MATLAB v7.3 ``.set`` file open for writing.
    RuntimeError
        If no file name is given and the file chooser cannot open, because
        PySide6 is not installed or no display is available.
    """
    from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset

    if file_path is None and not args and not kwargs:
        file_path = choose_dataset_file()
        if not file_path:
            return (None, "") if return_com else None
    file_path, loadmode, verbose, use_memmap = _load_options(file_path, args, kwargs, loadmode, memmap)
    # pop_loadset.m lines 127-129.
    if verbose is None or is_on(verbose):
        logger.info("pop_loadset(): loading file %s ...", file_path)
    info_only = loadmode == "info"
    channel_selection = loadmode if isinstance(loadmode, list) else []

    loaded_with_h5 = _is_hdf5_file(file_path)
    read_error = (
        f"pop_loadset: {file_path!r} is not a valid MATLAB .set dataset (MAT file). "
        "Re-export the dataset from its source or restore an intact copy."
    )
    if loaded_with_h5:
        try:
            EEG, single_struct = _read_set_h5(file_path)
        except BlockingIOError as exc:
            raise PermissionError(
                f"pop_loadset: {file_path!r} is open in another program. Close it there, then load the file again."
            ) from exc
        except H5_DAMAGE_ERRORS as exc:
            raise ValueError(read_error) from exc
    else:
        try:
            loaded = scipy.io.loadmat(
                file_path,
                struct_as_record=False,
                squeeze_me=False,
                appendmat=False,
                mat_dtype=True,
            )
        # Short 128-byte MAT header: IndexError or TypeError. v7.3 without an HDF5 superblock: NotImplementedError.
        # Damaged compressed MAT data can raise zlib.error during decompression.
        except (OSError, MatReadError, ValueError, IndexError, TypeError, NotImplementedError, zlib.error) as exc:
            raise ValueError(read_error) from exc
        single_struct = "EEG" in loaded
        EEG = dataset_from_mat(loaded)
    if isinstance(EEG, dict) and "comments" in EEG:
        EEG["comments"] = _join_comment_matrix(EEG["comments"])
    if not {'data', 'nbchan', 'pnts', 'srate'}.issubset(EEG):
        raise ValueError(
            f"pop_loadset: {file_path!r} is not a valid EEG .set dataset (required fields are missing). "
            "Re-export the dataset from its source."
        )

    if not loaded_with_h5 and "EEG" not in loaded and "times" in loaded:
        missing = [field for field in FIELDS_AFTER_TIMES if field not in loaded]
        if missing:
            raise ValueError(
                f"pop_loadset: {file_path!r} is incomplete (missing fields: {', '.join(missing)}). "
                "The file was probably cut short while it was saved or copied. "
                "Restore an intact copy or save the dataset again."
            )

    for field in TEXT_FIELDS:
        if field in EEG and _is_empty_data(EEG[field]):
            EEG[field] = ""

    EEG['filepath'] = os.path.dirname(file_path)
    EEG['filename'] = os.path.basename(file_path)

    # delete keys '__header__', '__version__', '__globals__'
    if '__header__' in EEG:
        del EEG['__header__']
    if '__version__' in EEG:
        del EEG['__version__']
    if '__globals__' in EEG:
        del EEG['__globals__']

    # Convert MATLAB-loaded 1-based doubles to EEGPrep's 0-based integer indices.
    if 'icachansind' in EEG:
        EEG['icachansind'] = normalize_icachansind(EEG['icachansind'], matlab_one_based=True)

    path = Path(file_path)
    names_file = single_struct and _follow_renamed_set(EEG, path)
    if info_only:
        info_data = None if names_file else _info_mode_data(EEG, path)
        if info_data is not None:
            EEG["data"] = info_data
    else:
        _load_sidecar_data(EEG, path, use_memmap=use_memmap)

    # 1-based urchan/urevent become 0-based before eeg_checkset copies
    # event.urevent into epoch.eventurevent.
    for key in ('chanlocs', 'event', 'urevent', 'urchanlocs', 'epoch'):
        if isinstance(EEG.get(key), dict):
            EEG[key] = [EEG[key]]

    ur_indices_to_zero_based(EEG)

    # A full load runs eeg_checkset twice in pop_loadset.m:250-256. The first check
    # supplies missing urchanlocs, so the second sees an empty table.
    if loadmode in (None, "all"):
        EEG.setdefault("urchanlocs", [])
    EEG = eeg_checkset(EEG)
    if channel_selection:
        _select_loaded_channels(EEG, channel_selection)
    EEG.pop("changes_not_saved", None)
    EEG["saved"] = "justloaded"

    if not return_com:
        return EEG
    return EEG, _history_command(EEG["filename"], EEG["filepath"], loadmode, verbose, use_memmap)


def choose_dataset_file(parent=None) -> str:
    """Open the dataset file chooser and return the chosen path, or ``""`` on cancel.

    ``parent`` is the window the chooser belongs to. Without it, the chooser
    belongs to the visible EEGPrep main window, or to the active window if
    there is no main window.
    """
    return choose_input_file(
        "pop_loadset", FILE_CHOOSER_TITLE, FILE_CHOOSER_FILTER, "pop_loadset('path/to/file.set')", parent
    )


def _history_command(filename: str, filepath: str, loadmode, verbose, use_memmap: bool) -> str:
    # pop_loadset.m line 304 writes the 'filename' and 'filepath' options it loaded.
    options = ["'filename'", format_history_value(filename), "'filepath'", format_history_value(filepath)]
    if loadmode is not None:
        options += ["'loadmode'", format_history_value(loadmode)]
    if verbose is not None:
        options += ["'verbose'", format_history_value(verbose)]
    if use_memmap:
        options += ["'memmap'", "'on'"]
    return f"EEG = pop_loadset({', '.join(options)});"


def _join_comment_matrix(value):
    """Join a saved comment char matrix back into one newline-separated string."""
    if isinstance(value, np.ndarray) and value.dtype == object and value.size > 1:
        rows = [str(item).rstrip() for item in value.reshape(-1, order="F")]
        return "\n".join(rows)
    if isinstance(value, np.ndarray) and value.dtype.kind in "SU" and value.ndim == 2 and value.shape[0] > 1:
        rows = []
        for row in value:
            character = value.dtype.itemsize == np.dtype("<U1").itemsize or value.dtype in {
                np.dtype("U1"),
                np.dtype("S1"),
            }
            text = "".join(str(item) for item in row) if character else str(row)
            rows.append(text.rstrip("\x00 ").rstrip())
        return "\n".join(rows)
    return value


def _is_hdf5_file(file_path):
    """Return True when the file is HDF5 (MAT v7.3).

    MAT v7.3 files carry a text header in an HDF5 userblock, so the signature is not at
    byte 0; ``h5py.is_hdf5`` checks the userblock offsets HDF5 actually uses.
    """
    return h5py.is_hdf5(os.fspath(file_path))


def _load_options(file_path, args, kwargs, loadmode, memmap):
    known_keys = {"filename", "filepath", "loadmode", "memmap", "check", "verbose", "eeg"}
    if file_path is None:
        options = parse_key_value_args(args, kwargs, lowercase_keys=True, lowercase_kwargs=True)
        filename = options.pop("filename", None)
    elif isinstance(file_path, str) and file_path.lower() in known_keys:
        options = parse_key_value_args((file_path, *args), kwargs, lowercase_keys=True, lowercase_kwargs=True)
        filename = options.pop("filename", None)
    else:
        # pop_loadset.m old calling format: pop_loadset(filename, filepath).
        # An even tail is name/value pairs after the filename.
        filename = file_path
        positional = list(args)
        legacy_filepath = positional.pop(0) if len(positional) % 2 == 1 else None
        options = parse_key_value_args(tuple(positional), kwargs, lowercase_keys=True, lowercase_kwargs=True)
        if legacy_filepath is not None:
            options.setdefault("filepath", legacy_filepath)
    for name in ("check", "verbose"):
        if name in options:
            options[name] = _on_off_option(name, options[name])
    filepath = options.pop("filepath", None)
    loadmode = options.pop("loadmode", loadmode)
    if isinstance(loadmode, str):
        loadmode = loadmode.lower() or None
        if loadmode not in {None, "all", "info"}:
            raise ValueError("loadmode must be 'all', 'info', or 1-based channel indices")
    elif loadmode is not None:
        loadmode = parse_numeric_sequence(loadmode, dtype=int)
        if not loadmode or any(index < 1 for index in loadmode):
            raise ValueError("loadmode channel indices must be positive and 1-based")
    memmap = options.pop("memmap", memmap)
    options.pop("check", None)
    verbose = options.pop("verbose", None)
    if "eeg" in options:
        eeg = options.pop("eeg")
        filename = str(Path(str(eeg.get("filepath") or "")) / str(eeg.get("filename") or ""))
    if options:
        raise ValueError(f"Unsupported pop_loadset option(s): {', '.join(sorted(options))}")
    if filename is None:
        raise ValueError("file_path argument is required")
    path = Path(os.fspath(filename))
    if filepath not in {None, ""} and not path.is_absolute():
        path = Path(os.fspath(filepath)) / path
    use_memmap = memmap is not None and is_on(memmap)
    return str(path), loadmode, verbose, use_memmap


def _on_off_option(name, value) -> str:
    # finputcheck.m compares string choices case-insensitively. Booleans are a Python addition.
    if isinstance(value, bool):
        return "on" if value else "off"
    if not isinstance(value, str) or value.lower() not in {"on", "off"}:
        raise ValueError(f"pop_loadset error: wrong value for argument '{name}': {value!r}. Use 'on' or 'off'.")
    return value.lower()


def _select_loaded_channels(EEG, channel_selection) -> None:
    indices = np.asarray(channel_selection, dtype=int) - 1
    nbchan = int(EEG.get("nbchan", np.asarray(EEG.get("data", [])).shape[0]) or 0)
    if np.any(indices < 0) or np.any(indices >= nbchan):
        raise ValueError("loadmode channel indices exceed the dataset channel count")
    data = np.asarray(EEG.get("data"))
    if data.ndim not in {2, 3}:
        raise ValueError("channel loadmode requires numeric EEG data")
    EEG["datachannel"] = channel_selection[0] if len(channel_selection) == 1 else list(channel_selection)
    EEG["data"] = data[indices]
    EEG["nbchan"] = len(indices)
    chanlocs = EEG.get("chanlocs")
    if chanlocs is not None and len(chanlocs):
        EEG["chanlocs"] = [chanlocs[index] for index in indices]
    EEG["icachansind"] = np.array([], dtype=int)
    for field in ("icaact", "icaweights", "icasphere", "icawinv"):
        EEG[field] = np.array([])


def _follow_renamed_set(EEG, file_path: Path) -> bool:
    """Return whether the EEG structure names a sample file, following any rename."""
    data_name = EEG["data"]
    if not isinstance(data_name, str) or data_name.casefold() in {"", "in set file", "eegdata"}:
        return False
    _sidecar_path(data_name, file_path)
    # pop_loadset.m compares all but the final three characters and keeps the old extension.
    if file_path.name[:-3] != data_name[:-3]:
        logger.warning("Warning: the name of the dataset has changed on disk, updating EEG structure accordingly")
        EEG["data"] = EEG["datfile"] = file_path.name[:-3] + data_name[-3:]
    return True


def _load_sidecar_data(EEG, file_path: Path, *, use_memmap: bool) -> None:
    # pop_loadset.m lines 155-160: numeric data is already in the .set file.
    data_value = EEG.get("data")
    data_name = data_value if isinstance(data_value, str) else ""
    if data_name == "in set file":
        logger.warning("Something is wrong with the data file, trying to use the associated .fdt file")
        data_name = _string_value(EEG.get("datfile"))
    if not data_name or data_name == "in set file":
        return
    sidecar = _sidecar_path(data_name, file_path)
    if not sidecar.is_file():
        fallback = file_path.parent / (file_path.name[:-3] + "fdt")
        if not fallback.is_file():
            raise FileNotFoundError(
                f"pop_loadset: companion sample file {sidecar} is missing. "
                "Put the .fdt beside the .set file and give both the same name."
            )
        sidecar = fallback
    EEG["datfile"] = data_name
    EEG["data"] = memmap_fdt(sidecar, EEG) if use_memmap else read_fdt(sidecar, EEG)


def _info_mode_data(EEG, file_path: Path) -> str | None:
    # pop_loadset.m lines 139-154. None keeps a numeric array loaded from the .set file.
    datfile = _string_value(EEG.get("datfile"))
    if not datfile:
        return "in set file"
    if _sidecar_path(datfile, file_path).is_file():
        return datfile
    data_value = EEG.get("data")
    logger.warning(".fdt file not found, checking if .set contains data")
    if not _is_numeric_data(data_value) and not _is_empty_data(data_value):
        logger.warning(".fdt file not found, but data found in .set EEGLAB file")
        return "in set file"
    if _is_empty_data(data_value) or not _is_numeric_data(data_value):
        logger.warning(".fdt file not found, this EEGLAB file is missing raw data")
    return None


def _sidecar_path(datfile: str, file_path: Path) -> Path:
    if not datfile or datfile in {'.', '..'} or PureWindowsPath(datfile).drive or '/' in datfile or '\\' in datfile:
        raise ValueError(
            f"pop_loadset: sample reference {datfile!r} must be a bare filename in the dataset directory. "
            "Use a companion filename without a drive or directory separators in the header."
        )
    return file_path.parent / datfile


def _is_numeric_data(value) -> bool:
    if isinstance(value, np.ndarray):
        return value.dtype.kind in "iufc"
    return isinstance(value, np.number)


def _is_empty_data(value) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    if isinstance(value, np.ndarray):
        return value.size == 0
    return False


def _string_value(value):
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        if value.size == 1:
            return str(value.reshape(-1)[0])
    return str(value)


# STILL OPEN QUESTION: Better to have empty MATLAB arrays as None for empty numpy arrays (current default).
# The current default is to make it more MALTAB compatible. A lot of MATLAB function start indexing MATLAB
# empty arrays to add values to them. This is not possible with None and would create more conversion and
# bugs. However, None is more pythonic.
