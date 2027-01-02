"""Field shapes shared by the v7 and v7.3 EEGLAB ``.set`` readers.

MATLAB ``load`` (``pop_loadset.m``) keeps every dimension. ``eeg_checkset.m``
then requires ``size(EEG.data, 1) == EEG.nbchan`` and
``size(EEG.icasphere, 2) == length(EEG.icachansind)``.
"""

from __future__ import annotations

from io import BytesIO

import numpy as np
from scipy.io import loadmat
from scipy.io.matlab import MatlabOpaque, mat_struct

from eegprep.functions.popfunc._mcos import mcos_string_table, resolve_string_stub

MATRIX_FIELDS = frozenset({"data", "icaact", "icaweights", "icasphere", "icawinv", "specdata", "specicaact"})
VECTOR_FIELDS = frozenset({"times", "icachansind"})
SCALAR_FIELDS = frozenset({"nbchan", "pnts", "trials", "srate", "xmin", "xmax"})
STRUCT_ARRAY_FIELDS = frozenset({"chanlocs", "urchanlocs", "event", "urevent", "epoch"})
# Pointers Python uses as list indices. ``epoch`` here is event.epoch; the
# EEG.epoch struct array is not numeric, so it does not take this path.
INDEX_FIELDS = frozenset({"urevent", "urchan", "epoch", "event", "eventurevent"})
LABEL_FIELDS = frozenset({"run", "session"})
# eeg_checkset coerces chanlocs, event, and epoch. These stay arrays.
_ARRAY_FIELDS = frozenset(
    {
        "urchanlocs",
        "urevent",
        "comments",
        "eventdescription",
        "epochdescription",
        "filecontent",
    }
)
_WORKSPACE = "__function_workspace__"
_MAT_META = frozenset({"__header__", "__version__", "__globals__", _WORKSPACE})


def _mcos_payload(value, class_name):
    if isinstance(value, MatlabOpaque):
        # SciPy 1.16 prefixes a name and uses bytes. 1.18 returns three text/data fields.
        *_, system, kind, payload = value[0]
        if system in (b"MCOS", "MCOS") and kind in (class_name, class_name.encode()):
            return payload
    return None


def _mat5_string_table(workspace):
    if workspace is None:
        raise ValueError("Missing MCOS workspace")
    # The embedded MAT5 stream has an abbreviated header. Select the first
    # unnamed variable before a later record with the same name replaces it.
    w = workspace.tobytes()
    stream = b"MATLAB 5.0 MAT-file".ljust(116) + bytes(8) + w[:4] + w[8:]
    data = loadmat(
        BytesIO(stream), struct_as_record=False, squeeze_me=False, mat_dtype=True, variable_names=[_WORKSPACE]
    )
    try:
        wrapper = _mcos_payload(data[_WORKSPACE].item().MCOS, "FileWrapper__")
        if wrapper is None:
            raise ValueError("Invalid MCOS file wrapper")
        cells = wrapper.ravel(order="F")
        return mcos_string_table(cells[0].tobytes(), lambda i: cells[i].ravel(order="F"))
    except (AttributeError, KeyError, IndexError) as exc:
        raise ValueError("Invalid MCOS workspace") from exc


def _struct_fields(value):
    if isinstance(value, np.ndarray) and value.size == 1 and isinstance(value.item(), mat_struct):
        return vars(value.item())
    return {}


def has_string_event_types(loaded: dict) -> bool:
    """Check the first 100 event types before MATLAB strings become plain text."""
    if _WORKSPACE not in loaded:
        return False
    fields = _struct_fields(loaded.get("EEG")) or loaded
    events = fields.get("event")
    if not isinstance(events, np.ndarray):
        return False
    return any(
        _mcos_payload(getattr(event, "type", None), "string") is not None for event in events.ravel(order="F")[:100]
    )


def _prefix_string_labels(raw, channels):
    if isinstance(channels, dict):
        channels = [channels]
    for record, channel in zip(raw.ravel(order="F"), channels):
        if _mcos_payload(getattr(record, "labels", None), "string") is not None and isinstance(channel["labels"], str):
            channel["labels"] = "E" + channel["labels"]


def dataset_from_mat(loaded: dict) -> dict:
    """Return the EEG dictionary stored in a MAT v5/v7 file."""
    table = None

    def lookup(stub, field):
        nonlocal table
        if table is None:
            table = _mat5_string_table(loaded.get(_WORKSPACE))
        return resolve_string_stub(stub, table, field)

    fields = _struct_fields(loaded.get("EEG"))
    if fields:
        dataset = _struct_dict(loaded["EEG"].item(), lookup)
    else:
        fields = loaded
        dataset = {key: convert_matlab(value, key, lookup) for key, value in fields.items() if key not in _MAT_META}

    if table is None:
        return dataset

    # eeg_checkset.m discards non-char dataset names. Only nonempty chanlocs
    # trigger eeg_checkchanlocs.m, which combines data channels and fiducials.
    if _mcos_payload(fields.get("setname"), "string") is not None:
        dataset["setname"] = ""
    channels = dataset.get("chanlocs")
    if isinstance(channels, list) and channels:
        _prefix_string_labels(fields["chanlocs"], channels)
        info = _struct_fields(fields.get("chaninfo"))
        if "nodatchans" in info:
            _prefix_string_labels(info["nodatchans"], dataset["chaninfo"]["nodatchans"])
    return dataset


def convert_matlab(value, field: str | None = None, lookup=None):
    """Unwrap one unsqueezed MATLAB value and apply :func:`apply_field_rules`."""
    return apply_field_rules(field, _unwrap(value, field, lookup))


def matlab_empty(value) -> np.ndarray:
    """Keep the shape and dtype of an empty MATLAB array.

    ``[]`` is 0-by-0. A missing channel list can be 0-by-1, and a selection
    can be 32-by-0. Empty char ``''`` is 0-by-0 even when the MAT reader
    reports shape ``(0,)``. The v7 and v7.3 readers share this through
    :func:`apply_field_rules`.
    """
    array = np.asarray(value)
    if array.dtype.kind in "SU" or array.ndim == 0:
        return np.empty((0, 0), dtype=array.dtype)
    return np.empty(array.shape, dtype=array.dtype)


def normalize_icachansind(value, *, matlab_one_based=False, nbchan=None) -> np.ndarray:
    """Return zero-based channel indices, checking values before any integer cast."""
    indices = np.asarray([] if value is None else value)
    if indices.ndim != 1:
        indices = indices.ravel(order="F")
    if indices.size == 0:
        return indices.astype(int, copy=False)
    first = int(matlab_one_based)
    if indices.dtype.kind not in "iuf" or (
        indices.dtype.kind == "f" and not np.all(np.isfinite(indices) & (indices == np.trunc(indices)))
    ):
        raise ValueError("icachansind must contain finite whole channel indices")
    if np.any(indices < first) or (nbchan is not None and np.any(indices >= nbchan + first)):
        raise ValueError("icachansind contains an out-of-bounds channel index")
    if indices.dtype.kind == "f" and np.any(indices >= 2 ** (np.iinfo(np.intp).bits - 1)):
        raise ValueError("icachansind exceeds the supported integer range")
    if indices.dtype.kind == "f":
        indices = indices.astype(int)
    return indices - 1 if matlab_one_based else indices


def matlab_index(value):
    """Return an integral index as a Python int, or an int vector.

    Non-integral numbers are left unchanged so latencies stay floats. Returns
    ``None`` when ``value`` is not an integral numeric array.
    """
    array = np.asarray(value)
    if array.size == 0 or array.dtype.kind not in "iuf":
        return None
    flat = array.reshape(-1, order="F")
    if not np.all(flat == np.trunc(flat)):
        return None
    if flat.size == 1:
        return int(flat[0])
    return flat.astype(int)


def apply_field_rules(field: str | None, value):
    """Apply the EEGLAB shape for ``field``.

    Matrix fields keep the MATLAB shape, including a 1-by-1 ``icasphere``.
    Scalar fields and other non-matrix numerics drop length-1 axes. Vector
    fields become 1-d. A 1-by-1 ``chanlocs``, ``event``, or ``epoch`` struct
    becomes a one-element list. Empty arrays keep the dimensions stored in
    the file.
    """
    if isinstance(value, np.ndarray) and value.size == 0:
        return matlab_empty(value)
    if field in STRUCT_ARRAY_FIELDS and isinstance(value, dict):
        value = [value]
    if field in _ARRAY_FIELDS and isinstance(value, list):
        return _object_array(value)
    if field in MATRIX_FIELDS and _is_scalar(value):
        return np.asarray(value).reshape(1, 1)
    if isinstance(value, np.ndarray) and value.dtype.kind in "iufcb":
        return normalize_numeric(field, value)
    return value


def normalize_numeric(field: str | None, value):
    """Return ``value`` with the numeric shape ``field`` uses in an EEG dict."""
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if array.dtype.kind not in "iufcb":
        return value
    if array.size == 0:
        return matlab_empty(array)
    if field in MATRIX_FIELDS:
        if array.ndim == 0:
            return array.reshape(1, 1)
        return array
    if field in VECTOR_FIELDS:
        return np.ravel(array, order="F")
    if field in INDEX_FIELDS or field in LABEL_FIELDS:
        index = matlab_index(array)
        if index is not None:
            return index
    if field in SCALAR_FIELDS or array.size == 1:
        return _python_scalar(array)
    # cluster.sets is a rows-by-components matrix. A single component is (n, 1);
    # squeezing that axis turns it into a flat list of dataset indices.
    if field == "sets":
        if array.ndim < 2:
            return array.reshape(-1, 1)
        return array
    squeezed = np.squeeze(array)
    if squeezed.shape == ():
        return _python_scalar(squeezed)
    return squeezed


def _unwrap(value, field, lookup):
    if lookup is not None:
        stub = _mcos_payload(value, "string")
        if stub is not None:
            return lookup(stub.ravel(order="F"), field)
    if isinstance(value, mat_struct):
        return _struct_dict(value, lookup)
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return matlab_empty(value)
        if value.dtype == object:
            return _unwrap_object(value, lookup)
        if value.dtype.kind in "SU":
            return _unwrap_char(value)
        return value
    if isinstance(value, bytes):
        return value.decode("latin-1")
    return value


def _vector_shape(shape: tuple[int, ...]) -> bool:
    return len(shape) <= 1 or (len(shape) == 2 and (shape[0] == 1 or shape[1] == 1))


def _unwrap_object(value: np.ndarray, lookup):
    if not _vector_shape(value.shape):
        grid = np.empty(value.shape, dtype=object)
        flat = value.reshape(-1, order="F")
        for offset, item in enumerate(flat):
            index = np.unravel_index(offset, value.shape, order="F")
            grid[index] = convert_matlab(item, lookup=lookup)
        return grid
    items = value.reshape(-1, order="F")
    if len(items) and all(isinstance(item, mat_struct) for item in items):
        records = [_struct_dict(item, lookup) for item in items]
        if value.shape in {(1, 1), (1,), ()}:
            return records[0]
        return records
    return [convert_matlab(item, lookup=lookup) for item in items]


def _struct_dict(value: mat_struct, lookup) -> dict:
    converted = {}
    for name in getattr(value, "_fieldnames"):
        if name == "tracking":
            converted[name] = "<unsupported>"
        else:
            converted[name] = convert_matlab(getattr(value, name), name, lookup)
    return converted


def _unwrap_char(value: np.ndarray):
    rows = _char_rows(value)
    if len(rows) == 1:
        return rows[0]
    return _object_array(rows)


def _char_rows(value: np.ndarray) -> list[str]:
    if value.dtype.kind == "U" and value.dtype.itemsize > np.dtype("<U1").itemsize:
        return [str(item) for item in value.reshape(-1, order="F")]
    if value.dtype.kind == "S" and value.dtype.itemsize > 1:
        return [item.decode("latin-1").replace("\x00", "") for item in value.reshape(-1, order="F")]
    rows = []
    for row in np.atleast_2d(value):
        if value.dtype.kind == "S":
            rows.append(row.tobytes().decode("latin-1").replace("\x00", ""))
        else:
            rows.append("".join(str(character) for character in row.reshape(-1)))
    return rows


def _python_scalar(array: np.ndarray):
    item = np.asarray(array).reshape(-1)[0]
    kind = np.asarray(array).dtype.kind
    if kind in "iu":
        return int(item)
    if kind == "f":
        return float(item)
    if kind == "c":
        return complex(item)
    if kind == "b":
        return bool(item)
    return item.item() if hasattr(item, "item") else item


def _object_array(items: list) -> np.ndarray:
    array = np.empty(len(items), dtype=object)
    for index, item in enumerate(items):
        array[index] = item
    return array


def _is_scalar(value) -> bool:
    return not isinstance(value, str) and (np.isscalar(value) or isinstance(value, (int, float, complex, np.number)))
