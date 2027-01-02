"""EEG data saving and loading utilities."""

import copy
import errno
import json
import os
import shutil
import stat
import sys
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.storage import (
    MemmapData,
    OffloadedData,
    dataset_datfile_path,
    dataset_set_path,
    memmap_fdt,
    write_fdt,
)
from eegprep.functions.popfunc._mat73 import write_mat73
from eegprep.functions.popfunc._pop_utils import parse_key_value_args


default_empty = np.array([])


def _same_path(left: Path, right: Path) -> bool:
    try:
        return left.resolve() == right.resolve()
    except OSError:
        return left.absolute() == right.absolute()


def _existing_mode(*paths: str | Path) -> int | None:
    """Return the first existing file's access bits, if applicable."""
    if os.name == "nt":  # chmod on Windows only sets the read-only flag.
        return None
    for path in paths:
        try:
            return stat.S_IMODE(os.stat(path).st_mode) & 0o777
        except FileNotFoundError:
            continue
    return None


def _link_target(path: str | Path) -> Path:
    """Return the file a save through this path writes, as MATLAB save does."""
    path = Path(path)
    if not path.is_symlink():
        return path
    try:
        target = Path(os.path.realpath(path, strict=True))
    except FileNotFoundError:
        # Only the final file may be missing. Non-strict resolution drops a missing "old/..".
        while path.is_symlink():
            path = Path(os.path.realpath(path.parent, strict=True)) / path.readlink()
        return Path(os.path.realpath(path.parent, strict=True)) / path.name
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, "the linked file is read-only", str(target))
    return target


def _private_temporary(destination: str | Path) -> str:
    """Create an owner-only temporary file beside the destination."""
    directory, name = os.path.split(os.path.abspath(destination))
    handle, path = tempfile.mkstemp(prefix=f"{name}.", suffix=".tmp", dir=directory)
    os.close(handle)
    return path


def _staging_file(destination: str | Path) -> str:
    """Stage beside the destination, or in the temporary directory if needed."""
    try:
        return _private_temporary(destination)
    except PermissionError:
        if not (os.path.isfile(destination) and os.access(destination, os.W_OK)):
            raise
    handle, path = tempfile.mkstemp(prefix=f"{os.path.basename(destination)}.", suffix=".tmp")
    os.close(handle)
    return path


class _IncompleteOverwrite(ValueError):
    """An error occurred while updating the existing file in place."""


def _install(temporary: str | Path, destination: str | Path) -> None:
    """Rename a finished file into place, or copy it into the existing file."""
    if _same_path(Path(temporary).parent, Path(destination).parent):
        os.replace(temporary, destination)
        return
    try:
        with open(temporary, "rb") as source, open(destination, "r+b") as target:
            shutil.copyfileobj(source, target)
            target.truncate()
    except OSError as exc:
        raise _IncompleteOverwrite(
            f"pop_saveset: could not write {destination}: {exc}. The file may be incomplete. "
            "Save the dataset now under another name."
        ) from exc
    os.remove(temporary)


class _MappedFileInUse(ValueError):
    """The ``.fdt`` sidecar is still mapped by a live array view."""


# MemmapData._array, the local name, and the temporary getrefcount argument.
_MEMMAP_OWNER_REFS = 3


@contextmanager
def _unlocked_sidecar(data: Any, destination: Path) -> Iterator[None]:
    """Release this process's mapping of ``destination`` before that file is replaced."""
    if isinstance(data, MemmapData) and _same_path(data.path, destination):
        _release_mapped_sidecar(data)
    yield


def _release_mapped_sidecar(data: MemmapData) -> None:
    if os.name != "nt":
        data.close()
        return
    if _memmap_has_live_view(data):
        raise _MappedFileInUse(
            f"pop_saveset: cannot replace {data.path} because a plot or the console still "
            "holds a view of this file. Close those plots and console references, or Save as "
            "a new file. The original file was left unchanged."
        )
    data.close_file()


def _memmap_has_live_view(data: MemmapData) -> bool:
    data._memmap()
    array = data._array
    return array is not None and sys.getrefcount(array) > _MEMMAP_OWNER_REFS


def flatten_dict_sub(d, parent_key='', sep='_'):
    """Flatten a nested dictionary.

    Parameters
    ----------
    d : dict
        Dictionary to flatten.
    parent_key : str, optional
        Parent key.
    sep : str, optional
        Separator.

    Returns
    -------
    dict
        Flattened dictionary.
    """
    items = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict_sub(v, new_key, sep=sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def _is_numeric(val):
    """Check if a value is numeric (Python or numpy scalar)."""
    if isinstance(val, (int, float, np.integer, np.floating)):
        return True
    if isinstance(val, str):
        try:
            float(val)
            return True
        except (ValueError, TypeError):
            return False
    return False


def _comments_for_disk(value):
    """Store multi-line comments as a right-padded char matrix, one row per line."""
    text = _string_field(value).replace("\r\n", "\n").replace("\r", "\n")
    if "\n" not in text:
        return text
    lines = text.split("\n")
    width = max((len(line) for line in lines), default=0)
    if width == 0:
        return np.array(lines, dtype="U1")
    return np.array([line.ljust(width) for line in lines], dtype=f"U{width}")


def _string_field(value):
    """Return a scalar MATLAB string field value."""
    if value is None:
        return ''
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ''
        if value.size == 1:
            return str(value.reshape(-1)[0])
    return str(value)


def _matlab_empty_if_missing(EEG, key):
    """Return an EEGLAB empty array for optional fields missing from EEG."""
    value = EEG.get(key, default_empty)
    return default_empty if value is None else value


def _matlab_label(EEG, key):
    value = _matlab_empty_if_missing(EEG, key)
    return default_empty if isinstance(value, str) and value == '' else value


def _matlab_empty_or_copy(EEG, key):
    """Like ``_matlab_empty_if_missing`` but deep-copies struct-array fields.

    Saving applies in-place 1-based offsets and latency coercion to the
    MATLAB-facing structures; copying first keeps the caller's chanlocs/event/
    epoch dicts (0-based urchan/urevent/event indices, untouched latencies)
    intact.  These fields can be Python lists or NumPy object arrays of dicts,
    so both are deep-copied.
    """
    value = _matlab_empty_if_missing(EEG, key)
    if isinstance(value, list) or (isinstance(value, np.ndarray) and value.dtype == object):
        return copy.deepcopy(value)
    return value


def _ur_index_for_disk(value):
    """Shift a 0-based urevent or urchan, leaving None and empty values empty."""
    if value is None or (isinstance(value, (list, tuple, np.ndarray)) and np.size(value) == 0):
        return default_empty
    return value + 1


def _one_based(value):
    """Shift 0-based index value(s) to MATLAB 1-based; accepts a scalar, list, or array."""
    if isinstance(value, (list, np.ndarray)):
        return [v + 1 for v in value]
    return value + 1


def _matlab_double(value):
    """Recursively cast integer values to double, EEGLAB's numeric class.

    MATLAB arithmetic on int64 rounds (``int64(3) * 1000 / 128`` is ``23``), so
    integer-typed fields such as ``event.position`` or ``reject.threshentropy``
    would silently misbehave in EEGLAB.  Booleans stay boolean so savemat writes
    MATLAB logical masks (``etc.clean_sample_mask``).  Recurses into dicts, lists,
    and object arrays (MATLAB cells); float, string, and structured arrays pass
    through. ``None`` becomes an empty array, MATLAB ``[]``.
    """
    if value is None:
        return default_empty
    if isinstance(value, (bool, np.bool_)):
        return value
    if isinstance(value, (int, np.integer)):
        return float(value)
    if isinstance(value, dict):
        return {k: _matlab_double(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_matlab_double(v) for v in value]
    if not isinstance(value, np.ndarray) or value.dtype.names is not None:
        return value
    if value.dtype == object:
        out = np.empty(value.shape, dtype=object)
        for idx in np.ndindex(value.shape):
            out[idx] = _matlab_double(value[idx])
        return out
    if value.dtype.kind in 'iu':
        return value.astype(np.float64)
    return value


def _epoch_has(epoch_record, key: str) -> bool:
    names = getattr(getattr(epoch_record, "dtype", None), "names", None)
    if names is not None:
        return key in names
    return isinstance(epoch_record, dict) and key in epoch_record


def _epoch_items(epoch_record):
    names = getattr(getattr(epoch_record, "dtype", None), "names", None)
    if names is not None:
        return ((name, epoch_record[name]) for name in names)
    return epoch_record.items()


def _epoch_fields_to_matlab(epoch):
    """Type ``epoch`` fields in place the way ``eeg_checkset.m`` builds them.

    ``event`` is a double row vector.  Each ``event<field>`` is a cell array,
    unless no epoch holds more than one event, in which case it is the bare
    value ([] for an epoch without events).
    """
    records = epoch.ravel() if isinstance(epoch, np.ndarray) and epoch.dtype.names else epoch
    maxlen = max((np.size(record["event"]) for record in records if _epoch_has(record, "event")), default=0)
    for ep in records:
        for key, value in list(_epoch_items(ep)):
            if not key.startswith('event'):
                continue
            values = list(value) if isinstance(value, (list, np.ndarray)) else [value]
            if key == 'event':
                ep[key] = np.asarray(values, dtype=np.float64)
            elif maxlen <= 1:
                ep[key] = values[0] if values else default_empty
            else:
                cell = np.empty((1, len(values)), dtype=object)
                for i, v in enumerate(values):
                    cell[0, i] = v
                ep[key] = cell


def _matlab_empty_struct_if_missing(EEG, key):
    """Return an EEGLAB empty array for optional empty struct-like fields."""
    value = _matlab_empty_if_missing(EEG, key)
    if isinstance(value, dict) and not value:
        return default_empty
    return value


def _matlab_empty_cell_if_missing(EEG, key):
    """Return an EEGLAB empty cell ``{}`` for optional cell fields that are missing or empty."""
    value = _matlab_empty_if_missing(EEG, key)
    if np.size(value) == 0:
        return np.empty((0, 0), dtype=object)
    return value


def flatten_dict(data):
    """Flatten dictionary data.

    Parameters
    ----------
    data : list
        List of dictionaries.

    Returns
    -------
    np.recarray
        Flattened data.
    """
    flat_data = [flatten_dict_sub(item) for item in data]
    fields = list(dict.fromkeys(field for item in flat_data for field in item))
    dtypes = []
    has_object = False

    # Determine data types — EEGLAB expects numeric scalar fields as double
    # Check ALL values per field (not just the first) to handle mixed types
    # e.g., event type can be numeric (2) for regular events and 'boundary' for boundary events
    for field in fields:
        all_values = [item.get(field, default_empty) for item in flat_data]
        has_seq = any(isinstance(v, (list, np.ndarray)) for v in all_values)
        if has_seq:
            dtypes.append((field, 'O'))
            has_object = True
        elif all(_is_numeric(v) for v in all_values):
            dtypes.append((field, np.float64))
        else:
            dtypes.append((field, 'U{}'.format(max(len(str(v)) for v in all_values))))

    # If any field requires object dtype, use object for all fields
    # (scipy.io.savemat handles mixed typed/object recarrays poorly)
    if has_object:
        dtype = np.dtype([(f, 'O') for f in fields])
        data_tuples = [tuple(_matlab_double(item.get(field, default_empty)) for field in fields) for item in flat_data]
    else:
        dtype = np.dtype(dtypes)
        data_tuples = []
        for item in flat_data:
            row = []
            for field, (_, dt) in zip(fields, dtypes):
                val = item.get(field, default_empty)
                if dt == np.float64:
                    row.append(float(val))
                else:
                    row.append(val)
            data_tuples.append(tuple(row))

    rec_array = np.array(data_tuples, dtype=dtype).view(np.recarray)
    return rec_array


def saveset(EEG, file_name):
    """Save EEG data to file.

    Parameters
    ----------
    EEG : dict
        EEG data.
    file_name : str
        File name.

    Returns
    -------
    dict
        EEG data.
    """
    return pop_saveset(EEG, file_name)


def pop_saveset_old(EEG, file_path):
    """Save EEG data to file (old version).

    Parameters
    ----------
    EEG : dict
        EEG data.
    file_path : str
        File path.

    Returns
    -------
    dict
        EEG data.
    """

    # add 1 to EEG['icachansind'] to make it 1-based
    if 'icachansind' in EEG and EEG['icachansind'].size > 0:
        EEG['icachansind'] = EEG['icachansind'] + 1

    # search for array of dictionaries and convert them to flatten_dicts
    for key in EEG:
        if isinstance(EEG[key], np.ndarray) and len(EEG[key]) > 0 and isinstance(EEG[key][0], dict):
            EEG[key] = flatten_dict(EEG[key])

    EEG['icaact'] = default_empty
    scipy.io.savemat(file_path, EEG)

    return EEG


def _chanlocs_to_struct_array(chanlocs_list):
    """Convert a list/array of chanloc dicts to a structured numpy array.

    scipy.io.savemat writes an object-array of dicts as a MATLAB *cell* array
    of structs, but EEGLAB expects a *struct* array.  Converting to a structured
    numpy array beforehand makes savemat produce the correct MATLAB type.

    Used for both ``EEG.chanlocs`` and ``EEG.chaninfo.removedchans``.
    """
    if chanlocs_list is None or len(chanlocs_list) == 0:
        return np.array([])

    # Normalise: accept numpy object-arrays of dicts as well as plain lists
    items = list(chanlocs_list)
    if not isinstance(items[0], dict):
        return np.array(chanlocs_list)  # already structured, leave as-is

    matlab_null = np.array([])

    # Chanloc fields with their target dtypes
    field_spec = [
        ('labels', 'U100'),
        ('theta', np.float64),
        ('radius', np.float64),
        ('X', np.float64),
        ('Y', np.float64),
        ('Z', np.float64),
        ('sph_theta', np.float64),
        ('sph_phi', np.float64),
        ('sph_radius', np.float64),
        ('type', 'U10'),
        ('urchan', np.float64),
        ('ref', 'U100'),
        ('unit', 'U20'),
    ]

    d_list = []
    for c in items:
        row = {}
        for fld, _ in field_spec:
            val = c.get(fld, matlab_null)
            if isinstance(val, np.ndarray) and val.size == 0:
                row[fld] = None
            else:
                row[fld] = val
        d_list.append(row)

    # Keep only fields where at least one entry is non-None
    retain = [f for f, _ in field_spec if not all(d[f] is None for d in d_list)]
    if not retain:
        return np.array([])

    # A numeric field that is empty for some channels (e.g. no-location EOG or
    # reference channels) cannot share a homogeneous numeric column, so store it
    # as an object column holding MATLAB empty [] for those channels. EEGLAB
    # records a missing location as [], not 0; writing 0 would place the channel
    # at the head center when the .set is reloaded (here or in EEGLAB).
    resolved = [
        (f, object if np.issubdtype(t, np.number) and any(d[f] is None for d in d_list) else t)
        for f, t in field_spec
        if f in retain
    ]
    dtype = np.dtype(resolved)
    arr = np.array(
        [
            tuple(d[f] if d[f] is not None else (np.array([]) if t is object else '') for f, t in resolved)
            for d in d_list
        ],
        dtype=dtype,
    )
    return arr


def _serialize_chaninfo(chaninfo):
    """Prepare chaninfo dict so savemat produces MATLAB struct arrays.

    The critical sub-field is ``removedchans``: an object-array of dicts that
    savemat would serialize as a cell array of structs.  MATLAB's pop_interp
    expects a struct array, so we convert it here.
    """
    if chaninfo is None or (isinstance(chaninfo, np.ndarray) and chaninfo.size == 0):
        return np.array([])
    if not isinstance(chaninfo, dict):
        return chaninfo

    out = {}
    for k, v in chaninfo.items():
        if k in ('removedchans', 'nodatchans'):
            if isinstance(v, np.ndarray):
                nonempty = v.size > 0
            else:
                nonempty = isinstance(v, list) and len(v) > 0
            if nonempty:
                first = v[0] if isinstance(v, list) else v.flat[0]
                if isinstance(first, dict):
                    out[k] = _chanlocs_to_struct_array(v)
                else:
                    out[k] = v
            else:
                out[k] = np.array([])
        else:
            out[k] = v
    return out


def pop_saveset(EEG, file_name=None, *args, **kwargs):
    """Save EEG data to file.

    The file stores ``icaact`` as ``[]``. The dataset returned in memory keeps
    its activations; ``pop_loadset`` recomputes them. An event ``urevent`` is
    stored one-based only when that event has one. ``None`` and ``[]`` are
    written empty, the same as a missing field. The same rule applies to a
    channel's ``urchan``. With original channel locations, an explicitly
    supplied ``urchan`` field is kept even when every index is empty.

    Parameters
    ----------
    EEG : dict
        EEG data.
    file_name : str, optional
        File name. EEGLAB-style ``filename``/``filepath``/``savemode``/``version``
        keyword arguments are also accepted. Any extension is stored as ``.set``.
        ``savemode="resave"`` requires an existing ``.set`` filename and will
        not replace a raw source file. ``version`` may be ``"6"`` (uncompressed
        MAT5), ``"7"`` (compressed MAT5), or ``"7.3"`` (HDF5); when omitted, it
        follows ``EEG_OPTIONS["option_saveversion6"]`` (``"6"`` when set, ``"7.3"``
        when ``0``).
    """
    file_path, savemode, version = _save_target(EEG, file_name, args, kwargs)
    file_name = os.fspath(file_path)
    save_dir = os.path.dirname(file_name) or '.'
    save_name = os.path.basename(file_name)
    datfile_name = f"{Path(save_name).stem}.fdt"
    save_two_files = _save_two_files(EEG, savemode)
    data_value = EEG.get('data', default_empty)
    if isinstance(data_value, OffloadedData):
        raise RuntimeError("Cannot save offloaded EEG data; retrieve the dataset before saving it.")
    mat_data = datfile_name if save_two_files else np.asarray(data_value)
    eeglab_dict = {
        'setname': _string_field(EEG.get('setname', '')),
        'filename': save_name,
        'filepath': save_dir,
        'subject': _string_field(EEG.get('subject', '')),
        'group': _string_field(EEG.get('group', '')),
        'condition': _string_field(EEG.get('condition', '')),
        'session': _matlab_label(EEG, 'session'),
        'comments': _comments_for_disk(EEG.get('comments', '')),
        'nbchan': float(EEG['nbchan']),
        'trials': float(EEG['trials']),
        'pnts': float(EEG['pnts']),
        'srate': float(EEG['srate']),
        'xmin': float(EEG['xmin']),
        'xmax': float(EEG['xmax']),
        'times': EEG['times'],
        'data': mat_data,
        'datfile': datfile_name if save_two_files else '',
        'icaact': default_empty,
        'icawinv': _matlab_empty_if_missing(EEG, 'icawinv'),
        'icasphere': _matlab_empty_if_missing(EEG, 'icasphere'),
        'icaweights': _matlab_empty_if_missing(EEG, 'icaweights'),
        'icachansind': _matlab_empty_if_missing(EEG, 'icachansind').copy(),
        'chanlocs': _matlab_empty_or_copy(EEG, 'chanlocs'),
        'urchanlocs': _matlab_empty_if_missing(EEG, 'urchanlocs'),
        'chaninfo': _serialize_chaninfo(EEG.get('chaninfo', {})),
        'ref': EEG.get('ref', 'common'),
        'event': _matlab_empty_or_copy(EEG, 'event'),
        'urevent': _matlab_empty_if_missing(EEG, 'urevent'),
        'eventdescription': _matlab_empty_cell_if_missing(EEG, 'eventdescription'),
        'epoch': _matlab_empty_or_copy(EEG, 'epoch'),
        'epochdescription': _matlab_empty_cell_if_missing(EEG, 'epochdescription'),
        'reject': _matlab_empty_if_missing(EEG, 'reject'),
        'stats': _matlab_empty_if_missing(EEG, 'stats'),
        'specdata': _matlab_empty_if_missing(EEG, 'specdata'),
        'specicaact': _matlab_empty_if_missing(EEG, 'specicaact'),
        'splinefile': _string_field(EEG.get('splinefile', '')),
        'icasplinefile': _string_field(EEG.get('icasplinefile', '')),
        'dipfit': _matlab_empty_if_missing(EEG, 'dipfit'),
        'history': EEG.get('history', ''),
        'saved': EEG.get('saved', 'yes'),
        'etc': _matlab_empty_struct_if_missing(EEG, 'etc'),
        'run': _matlab_label(EEG, 'run'),
        'roi': _matlab_empty_struct_if_missing(EEG, 'roi'),
    }

    # add 1 to EEG['icachansind'] to make it 1-based
    if isinstance(eeglab_dict['icachansind'], list):
        eeglab_dict['icachansind'] = np.array(eeglab_dict['icachansind'])
    if 'icachansind' in eeglab_dict and eeglab_dict['icachansind'].size > 0:
        eeglab_dict['icachansind'] = eeglab_dict['icachansind'] + 1

    # urchan is 0-based in memory. A structured chanlocs record compares
    # ``'urchan' in record`` against field values, which raises when a field is itself a struct.
    chanlocs = eeglab_dict['chanlocs']
    has_urchan = False
    if isinstance(chanlocs, np.ndarray) and chanlocs.dtype.names:
        if chanlocs.size and 'urchan' in chanlocs.dtype.names:
            chanlocs = chanlocs.copy()
            eeglab_dict['chanlocs'] = chanlocs
            for record in chanlocs.ravel():
                record['urchan'] = _ur_index_for_disk(record['urchan'])
    else:
        for record in chanlocs:
            if isinstance(record, dict) and 'urchan' in record:
                has_urchan = True
                record['urchan'] = _ur_index_for_disk(record['urchan'])

    # urevent is 0-based in memory. MATLAB event structs share one field set
    # (eeg_checkset.m assigns event(index).urevent). A Python event list does
    # not, and ``'urevent' in record`` on a structured record checks values.
    events = eeglab_dict['event']
    if isinstance(events, np.ndarray) and events.dtype.names:
        if events.size and 'urevent' in events.dtype.names:
            events = np.array(events, copy=True)
            eeglab_dict['event'] = events
            flat = events.ravel()
            for index in range(flat.size):
                flat[index]['urevent'] = _ur_index_for_disk(flat[index]['urevent'])
    else:
        for event in events:
            if isinstance(event, dict) and 'urevent' in event:
                event['urevent'] = _ur_index_for_disk(event['urevent'])

    # epoch.event / epoch.eventurevent index EEG.event / EEG.urevent: 0-based in memory.
    # Structured epoch records name their fields on the dtype, not with ``in``.
    epochs = eeglab_dict['epoch']
    if isinstance(epochs, np.ndarray) and epochs.dtype.names:
        for key in ('event', 'eventurevent'):
            if epochs.size and key in epochs.dtype.names:
                for record in epochs.ravel():
                    record[key] = _one_based(record[key])
    else:
        for ep in epochs:
            for key in ('event', 'eventurevent'):
                if isinstance(ep, dict) and key in ep:
                    ep[key] = _one_based(ep[key])
    _epoch_fields_to_matlab(eeglab_dict['epoch'])

    # Serialize chanlocs through the single canonical chanloc converter so the
    # primary channel struct uses the same schema as chaninfo.removedchans.
    if 'chanlocs' in EEG and len(EEG['chanlocs']) > 0:
        channels = _chanlocs_to_struct_array(chanlocs)
        # EEGLAB keeps an explicitly empty urchan column when the original table exists.
        fields = channels.dtype.names or ()
        if has_urchan and len(eeglab_dict['urchanlocs']) and 'urchan' not in fields:
            empty_indices = np.empty(len(chanlocs), dtype=object)
            empty_indices.fill(default_empty)
            columns = [channels[name] for name in fields]
            channels = np.rec.fromarrays([*columns, empty_indices], names=[*fields, 'urchan'])
        # Mixed empty and populated indices use an object field inside a struct,
        # which the final _matlab_double pass leaves untouched.
        elif 'urchan' in fields and channels['urchan'].dtype == object:
            channels['urchan'] = _matlab_double(channels['urchan'])
        eeglab_dict['chanlocs'] = channels

    # Normalize event latencies to float before saving so MATLAB loads them
    # as double.  Without this, integer stimulus latencies become int64 and
    # MATLAB's [struct.field] concatenation coerces boundary .5 latencies to
    # int64, losing the fractional part.
    if isinstance(eeglab_dict['event'], (list, np.ndarray)):
        for ev in eeglab_dict['event']:
            if isinstance(ev, dict) and 'latency' in ev:
                ev['latency'] = float(ev['latency'])

    if isinstance(eeglab_dict['event'], list):
        eeglab_dict['event'] = np.array(eeglab_dict['event'])

    for key in eeglab_dict:
        if (
            isinstance(eeglab_dict[key], np.ndarray)
            and len(eeglab_dict[key]) > 0
            and isinstance(eeglab_dict[key][0], dict)
        ):
            eeglab_dict[key] = flatten_dict(eeglab_dict[key])

    for key in eeglab_dict:
        eeglab_dict[key] = _matlab_double(eeglab_dict[key])

    fdt_final = Path(save_dir) / datfile_name
    if savemode == "resave" and save_two_files and fdt_final.is_symlink():
        _refuse_raw_bids_resave(fdt_final)
    set_tmp = fdt_tmp = ""
    try:
        if not os.path.isdir(save_dir):
            os.makedirs(save_dir)
        set_target = _link_target(file_name)
        fdt_target = _link_target(fdt_final) if save_two_files else fdt_final
        set_tmp = f"{set_target}.{os.getpid()}.tmp"
        fdt_tmp = f"{fdt_target}.{os.getpid()}.tmp"
        set_mode = _existing_mode(set_target)
        fdt_mode = _existing_mode(fdt_target, set_target) if save_two_files else None
        if set_mode is not None:
            set_tmp = _staging_file(set_target)
        if fdt_mode is not None:
            fdt_tmp = _staging_file(fdt_target)
        if save_two_files:
            write_fdt(data_value, fdt_tmp, EEG)
        if version == '7.3':
            header = dict(eeglab_dict)
            sample_data = None if save_two_files else header.pop('data')
            write_mat73(set_tmp, header, data=sample_data)
        else:
            savemat_kwargs = {'do_compression': True} if version == '7' else {}
            try:
                scipy.io.savemat(set_tmp, eeglab_dict, appendmat=False, **savemat_kwargs)
            except ValueError as exc:
                if '31 characters' not in str(exc):
                    raise
                scipy.io.savemat(set_tmp, eeglab_dict, appendmat=False, long_field_names=True, **savemat_kwargs)
        # Files staged in the system temporary directory keep their private mode.
        if set_mode is not None and _same_path(Path(set_tmp).parent, set_target.parent):
            os.chmod(set_tmp, set_mode)
        if fdt_mode is not None:
            if _same_path(Path(fdt_tmp).parent, fdt_target.parent):
                os.chmod(fdt_tmp, fdt_mode)
            elif isinstance(data_value, np.ndarray) and not data_value.flags.owndata:
                # A NumPy view can still reference the old offsets in the .fdt we are about to truncate.
                EEG['data'] = np.array(data_value, copy=True, order="K")
        if save_two_files:
            with _unlocked_sidecar(data_value, fdt_target):
                _install(fdt_tmp, fdt_target)
        _install(set_tmp, set_target)
    except (_MappedFileInUse, _IncompleteOverwrite):
        for temporary in (set_tmp, fdt_tmp):
            if os.path.exists(temporary):
                os.remove(temporary)
        raise
    except Exception as exc:
        for temporary in (set_tmp, fdt_tmp):
            if os.path.exists(temporary):
                os.remove(temporary)
        detail = _unsupported_field(eeglab_dict)
        problem = f"{detail}: {exc}" if detail else str(exc)
        raise ValueError(
            f"pop_saveset: could not write {file_name}: {problem}. "
            "The original file was left unchanged. Choose a writable .set path with "
            "File > Save current dataset as."
        ) from exc
    if not os.path.isfile(file_name):
        raise ValueError(
            f"pop_saveset did not create {file_name}. Choose a writable .set path with File > Save current dataset as."
        )
    EEG['filename'] = save_name
    EEG['filepath'] = save_dir
    EEG['datfile'] = datfile_name if save_two_files else ''
    EEG['saved'] = 'yes'
    if save_two_files and isinstance(data_value, MemmapData):
        EEG['data'] = memmap_fdt(Path(save_dir) / datfile_name, EEG)
    elif not save_two_files and isinstance(data_value, MemmapData):
        EEG['data'] = np.asarray(data_value).copy()
    return EEG


def _save_target(EEG, file_name, args, kwargs):
    known_keys = {'filename', 'filepath', 'savemode', 'check', 'version'}
    if isinstance(file_name, str) and file_name.lower() in known_keys:
        options = parse_key_value_args((file_name, *args), kwargs, lowercase_keys=True, lowercase_kwargs=True)
    else:
        options = parse_key_value_args(args, kwargs, lowercase_keys=True, lowercase_kwargs=True)
        if file_name is not None:
            options.setdefault('filename', file_name)
    unknown = sorted(set(options) - known_keys)
    if unknown:
        raise ValueError(f"Unsupported pop_saveset option(s): {', '.join(unknown)}")
    savemode = str(options.get('savemode') or '').lower()
    if savemode and savemode not in {'resave', 'onefile', 'twofiles'}:
        raise ValueError("savemode must be 'resave', 'onefile', or 'twofiles'")
    raw_version = options.get('version')
    if raw_version in {None, ''}:
        version = '6' if EEG_OPTIONS['option_saveversion6'] else '7.3'
    else:
        version = str(raw_version)
    if version not in {'6', '7', '7.3'}:
        raise ValueError("version must be '6', '7', or '7.3'")
    filename = options.get('filename')
    filepath = options.get('filepath')
    if savemode == 'resave' and filename in {None, ''}:
        target = dataset_set_path(EEG)
        if target is None or target.suffix.lower() != '.set':
            shown = os.fspath(target) if target is not None else '(none)'
            raise ValueError(
                "pop_saveset cannot resave this dataset because it has no .set filename "
                f"(current filename is {shown}). Save it with File > Save current dataset as "
                "and choose a .set file."
            )
        _refuse_raw_bids_resave(target)
        return target, savemode, version
    if filename in {None, ''}:
        raise ValueError("file_name argument is required")
    path = Path(os.fspath(filename))
    if filepath not in {None, ''} and not path.is_absolute():
        path = Path(os.fspath(filepath)) / path.name
    target = _as_set_path(path)
    if savemode == 'resave':
        _refuse_raw_bids_resave(target)
    return target, savemode, version


def raw_bids_root(path: Path) -> Path | None:
    """Return the BIDS root when ``path`` is a raw file outside ``derivatives/``."""
    # Resolve the folder only: a DataLad/git-annex file is a symlink whose target may lie outside the dataset.
    try:
        resolved = path.parent.resolve() / path.name
    except OSError:
        resolved = path
    for parent in (resolved.parent, *resolved.parent.parents):
        if not (parent / "dataset_description.json").is_file():
            continue
        relative = resolved.relative_to(parent)
        if "derivatives" in parent.parts or "derivatives" in relative.parts:
            return None
        if _dataset_type(parent) == "derivative":
            return None
        return parent
    return None


def _dataset_type(folder: Path) -> str:
    try:
        payload = json.loads((folder / "dataset_description.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return ""
    if not isinstance(payload, dict):
        return ""
    return str(payload.get("DatasetType") or "").strip().lower()


def _refuse_raw_bids_resave(path: Path) -> None:
    root = raw_bids_root(path)
    if root is None and path.is_symlink() and os.access(path, os.W_OK):
        root = raw_bids_root(Path(os.path.realpath(path)))
    if root is None:
        return
    raise ValueError(
        f"pop_saveset: refusing to overwrite raw BIDS file {path}. "
        f"{root} contains dataset_description.json and this path is outside derivatives/. "
        "Use File > Save current dataset as and choose a folder under derivatives/ or another folder."
    )


def _unsupported_field(value, path: str = "EEG") -> str:
    if value is None:
        return f"field {path} holds an unsupported value (None)"
    if isinstance(value, dict):
        for key, item in value.items():
            found = _unsupported_field(item, f"{path}.{key}")
            if found:
                return found
        return ""
    if isinstance(value, list):
        for index, item in enumerate(value, start=1):
            found = _unsupported_field(item, f"{path}({index})")
            if found:
                return found
        return ""
    if isinstance(value, np.ndarray) and value.dtype == object:
        for index in np.ndindex(value.shape):
            found = _unsupported_field(value[index], f"{path}({', '.join(str(item + 1) for item in index)})")
            if found:
                return found
    return ""


def _as_set_path(path: Path) -> Path:
    # pop_saveset.m:126-127
    return path.with_suffix('.set')


def _save_two_files(EEG, savemode):
    if savemode == 'onefile':
        return False
    if savemode == 'twofiles':
        return True
    datfile = dataset_datfile_path(EEG)
    return bool(datfile)


# STILL OPEN QUESTION: Better to have empty MATLAB arrays as None for empty numpy arrays (current default).
# The current default is to make it more MALTAB compatible. A lot of MATLAB function start indexing MATLAB
# empty arrays to add values to them. This is not possible with None and would create more conversion and
# bugs. However, None is more pythonic.
