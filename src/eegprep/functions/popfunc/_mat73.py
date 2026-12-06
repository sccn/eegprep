"""Write MATLAB v7.3 (HDF5) dataset files by transcoding the MAT5 header."""

from __future__ import annotations

import io
from collections.abc import Iterator
from itertools import count
from os import PathLike
from typing import Any

import h5py
import numpy as np
import scipy.io

_MAT_META = frozenset({"__header__", "__version__", "__globals__"})
_DATA_BLOCK_PNTS = 65536
_NUMERIC_CLASSES = {
    "float64": "double",
    "float32": "single",
    "int8": "int8",
    "uint8": "uint8",
    "int16": "int16",
    "uint16": "uint16",
    "int32": "int32",
    "uint32": "uint32",
    "int64": "int64",
    "uint64": "uint64",
}


def _mat73_header() -> bytes:
    """128-byte MATLAB v7.3 header: description, subsystem offset, version, endian.

    v7.3 is version ``0x0200``. Little-endian bytes 124-125 are ``00 02``.
    """
    text = b"MATLAB 7.3 MAT-file, Platform: eegprep, Created by EEGPrep"
    return text[:116].ljust(116, b" ") + (0).to_bytes(8, "little") + (0x0200).to_bytes(2, "little") + b"IM"


def write_mat73(
    path: str | PathLike[str],
    variables: dict[str, Any],
    data: np.ndarray | None = None,
) -> None:
    """Write ``variables`` (transcoded via MAT5) and optional ``data`` as MATLAB v7.3."""
    for key, value in variables.items():
        _reject_complex(value, key)
    if data is not None:
        _reject_complex(data, "data")

    buffer = io.BytesIO()
    try:
        scipy.io.savemat(buffer, variables, appendmat=False)
    except ValueError as exc:
        if "31 characters" not in str(exc):
            raise
        buffer.seek(0)
        buffer.truncate()
        scipy.io.savemat(buffer, variables, appendmat=False, long_field_names=True)
    buffer.seek(0)
    loaded = scipy.io.loadmat(
        buffer,
        struct_as_record=True,
        squeeze_me=False,
        chars_as_strings=False,
        mat_dtype=True,
    )

    counter = count(1)
    with h5py.File(path, "w", userblock_size=512) as handle:
        for key, array in loaded.items():
            if key not in _MAT_META:
                _write_array(handle, key, array, handle, counter, key)
        if data is not None:
            _write_data(handle, np.asarray(data))
    with open(path, "r+b") as stream:
        stream.write(_mat73_header())


def _reject_complex(value: Any, label: str) -> None:
    if isinstance(value, (complex, np.complexfloating)):
        raise ValueError(f'{label} has complex values; save with version="6"')
    if isinstance(value, dict):
        for key, item in value.items():
            _reject_complex(item, f"{label}.{key}")
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            _reject_complex(item, label)
        return
    if isinstance(value, np.ndarray):
        if value.dtype.kind == "c":
            raise ValueError(f'{label} has dtype {value.dtype}; save with version="6"')
        if value.dtype.names:
            for field in value.dtype.names:
                for record in value.reshape(-1):
                    _reject_complex(record[field], f"{label}.{field}")
        elif value.dtype == object:
            for item in value.reshape(-1):
                _reject_complex(item, label)


def _matlab_class(array: np.ndarray, label: str) -> str:
    if array.dtype.names is not None:
        return "struct"
    if array.dtype == object:
        return "cell"
    if array.dtype.kind == "U":
        return "char"
    if array.dtype == np.bool_:
        return "logical"
    class_name = _NUMERIC_CLASSES.get(array.dtype.name)
    if class_name is None:
        raise ValueError(f'{label} has unsupported dtype {array.dtype}; save with version="6"')
    return class_name


def _set_matlab_fields(node: h5py.Group | h5py.Dataset, field_names: tuple[str, ...]) -> None:
    vlen_s1 = h5py.vlen_dtype(np.dtype("S1"))
    encoded = np.empty(len(field_names), dtype=vlen_s1)
    for index, name in enumerate(field_names):
        encoded[index] = np.frombuffer(name.encode("ascii"), dtype="S1")
    node.attrs.create("MATLAB_fields", encoded, dtype=vlen_s1)


def _write_ref(root: h5py.File, counter: Iterator[int], array: np.ndarray, label: str) -> h5py.Reference:
    refs = root.require_group("#refs#")
    name = f"r{next(counter)}"
    _write_array(refs, name, array, root, counter, label)
    return refs[name].ref


def _write_array(
    parent: h5py.Group,
    name: str,
    array: np.ndarray,
    root: h5py.File,
    counter: Iterator[int],
    label: str,
) -> None:
    if array.dtype == object and array.shape == (1, 1) and array[0, 0] is None:
        group = parent.create_group(name)
        group.attrs["MATLAB_class"] = np.bytes_("struct")
        return
    if array.size == 0:
        dims = array.shape if array.ndim >= 2 else (0, 0)
        dataset = parent.create_dataset(name, data=np.asarray(dims, dtype=np.uint64))
        dataset.attrs["MATLAB_class"] = np.bytes_(_matlab_class(array, label))
        dataset.attrs["MATLAB_empty"] = np.uint8(1)
        if array.dtype.names:
            _set_matlab_fields(dataset, array.dtype.names)
        return
    if array.dtype.names is not None:
        group = parent.create_group(name)
        group.attrs["MATLAB_class"] = np.bytes_("struct")
        _set_matlab_fields(group, array.dtype.names)
        if array.size == 1:
            record = array.reshape(-1)[0]
            for field in array.dtype.names:
                _write_array(group, field, record[field], root, counter, f"{label}.{field}")
            return
        rows = array.reshape(-1, order="F")
        for field in array.dtype.names:
            refs = np.empty(array.T.shape, dtype=h5py.ref_dtype)
            flat_refs = refs.reshape(-1)
            for index, row in enumerate(rows):
                flat_refs[index] = _write_ref(root, counter, row[field], f"{label}.{field}")
            group.create_dataset(field, data=refs)
        return
    if array.dtype == object:
        refs = np.empty(array.T.shape, dtype=h5py.ref_dtype)
        flat_refs = refs.reshape(-1)
        for index, item in enumerate(array.reshape(-1, order="F")):
            flat_refs[index] = _write_ref(root, counter, item, label)
        dataset = parent.create_dataset(name, data=refs)
        dataset.attrs["MATLAB_class"] = np.bytes_("cell")
        return
    if array.dtype == np.bool_:
        dataset = parent.create_dataset(name, data=array.T.astype(np.uint8))
        dataset.attrs["MATLAB_class"] = np.bytes_("logical")
        dataset.attrs["MATLAB_int_decode"] = np.int32(1)
        return
    if array.dtype.kind == "U":
        if array.ndim == 2:
            rows = [np.frombuffer("".join(row).encode("utf-16-le"), dtype="<u2") for row in array]
            if len({len(row) for row in rows}) > 1:
                raise ValueError(f'{label} has multi-row text with unequal UTF-16 row lengths; save with version="6"')
            codes = np.stack(rows, axis=0).T
        else:
            flat = np.frombuffer("".join(array.reshape(-1)).encode("utf-16-le"), dtype="<u2")
            if flat.size != array.size:
                raise ValueError(
                    f'{label} has supplementary Unicode characters in an N-D char array; save with version="6"'
                )
            codes = flat.reshape(array.shape).T
        dataset = parent.create_dataset(name, data=codes)
        dataset.attrs["MATLAB_class"] = np.bytes_("char")
        dataset.attrs["MATLAB_int_decode"] = np.int32(2)
        return
    class_name = _matlab_class(array, label)
    dataset = parent.create_dataset(name, data=array.T.astype(np.dtype(array.dtype.name), copy=False))
    dataset.attrs["MATLAB_class"] = np.bytes_(class_name)


def _write_data(root: h5py.File, data: np.ndarray) -> None:
    classes = {"float32": "single", "float64": "double"}
    class_name = classes.get(data.dtype.name)
    if class_name is None:
        raise ValueError(f'data has unsupported dtype {data.dtype}; save with version="6"')
    target_dtype = np.dtype(data.dtype.name)
    if data.size == 0:
        dims = data.shape if data.ndim >= 2 else (0, 0)
        dataset = root.create_dataset("data", data=np.asarray(dims, dtype=np.uint64))
        dataset.attrs["MATLAB_class"] = np.bytes_(class_name)
        dataset.attrs["MATLAB_empty"] = np.uint8(1)
        return
    array = np.atleast_2d(data)
    dataset = root.create_dataset("data", shape=array.shape[::-1], dtype=target_dtype)
    dataset.attrs["MATLAB_class"] = np.bytes_(class_name)
    if array.ndim == 2:
        for start in range(0, array.shape[1], _DATA_BLOCK_PNTS):
            stop = min(start + _DATA_BLOCK_PNTS, array.shape[1])
            dataset[start:stop, :] = array[:, start:stop].T
    else:
        for index in range(array.shape[-1]):
            dataset[index, ...] = array[..., index].T
