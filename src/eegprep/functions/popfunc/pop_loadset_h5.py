"""Decode MATLAB v7.3 EEG datasets without retaining HDF5 references."""

import math

import h5py
import numpy as np

from eegprep.functions.popfunc._matlab_fields import apply_field_rules


class MatlabStringError(ValueError):
    """A MATLAB string that cannot be decoded."""


# h5py raises the first three when it cannot read the HDF5 structure.
H5_DAMAGE_ERRORS = (OSError, RuntimeError, KeyError, MatlabStringError)


def pop_loadset_h5(file_name):
    """Load a MATLAB v7.3 EEG dataset, including any companion sample file."""
    from eegprep.functions.popfunc.pop_loadset import pop_loadset

    return pop_loadset(file_name)


def _read_set_h5(file_name):
    with h5py.File(file_name, 'r') as file:
        group = file.get('EEG', file)
        mcos_cache = {}
        # Direct lookup raises KeyError for an unreadable object. items() yields None instead.
        return {key: _read_value(group[key], key, mcos_cache) for key in group if not key.startswith('#')}


def _class_bytes(value) -> bytes:
    """Return a MATLAB class attribute as raw ASCII bytes."""
    if isinstance(value, str):
        return value.encode('ascii')
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return b''
        value = value.reshape(-1)[0]
        if isinstance(value, str):
            return value.encode('ascii')
    return bytes(value)


def _decode_string_payload(words):
    if len(words) < 2 or words[0] != 1:
        raise ValueError('Unsupported MCOS string payload version')
    start = 2 + int(words[1])
    dims = tuple(int(n) for n in words[2:start])
    count = math.prod(dims)
    if not dims or start + count > len(words):
        raise ValueError('Invalid MCOS string dimensions')
    if not count:
        return np.empty(dims, dtype=object)

    # Lengths count UTF-16 code units. A missing string has the largest length and no units.
    data = words[start + count :].astype('<u8', copy=False).tobytes()
    items = []
    pos = 0
    for length in words[start : start + count]:
        if int(length) == (1 << 64) - 1:
            items.append(None)
            continue
        size = 2 * int(length)
        if pos + size > len(data):
            raise ValueError('Truncated MCOS string payload')
        items.append(data[pos : pos + size].decode('utf-16-le'))
        pos += size
    return items[0] if count == 1 else np.asarray(items, dtype=object).reshape(dims, order='F')


def _load_mcos_strings(file):
    if '#subsystem#/MCOS' not in file:
        raise ValueError('Missing MCOS subsystem')
    refs = file['#subsystem#/MCOS'][()].reshape(-1)
    if not refs.size or not refs[0]:
        raise ValueError('Empty MCOS subsystem')
    meta = file[refs[0]][()].tobytes()
    header = np.frombuffer(meta, dtype='<u4')
    if not header.size or header[0] not in (2, 3, 4):
        raise ValueError('Unsupported MCOS metadata version')
    names_start = 32 if header[0] == 2 else 40
    if len(meta) < names_start:
        raise ValueError('Truncated MCOS header')
    classes, properties, objects, end = map(int, header[2:6])
    if not names_start <= classes <= properties <= objects <= end <= len(meta):
        raise ValueError('Invalid MCOS region offsets')
    names = [b''] + meta[names_start:classes].split(b'\0')[: int(header[1])]
    class_table = np.frombuffer(meta[classes:properties], dtype='<u4').reshape(-1, 4)
    string_ids = {
        i for i, (namespace, name, _, _) in enumerate(class_table) if i and not namespace and names[name] == b'string'
    }
    if not string_ids:
        return {}

    # Saved property lists are numbered independently of objects and aligned to 8 bytes.
    region = np.frombuffer(meta[properties:objects], dtype='<u4')
    saved = {}
    pos = 2
    while pos < region.size:
        nprops = int(region[pos])
        stop = pos + 1 + 3 * nprops
        if stop > region.size:
            raise ValueError('Truncated MCOS property list')
        saved[len(saved) + 1] = region[pos + 1 : stop].reshape(-1, 3)
        pos = stop + stop % 2

    table = {}
    records = np.frombuffer(meta[objects:end], dtype='<u4').reshape(-1, 6)
    for oid, record in enumerate(records):
        if record[0] not in string_ids:
            continue
        for _, flag, heap in saved.get(record[3], ()):
            if flag == 1:
                # The first two cells hold metadata and the canonical empty value.
                words = file[refs[int(heap) + 2]][()].reshape(-1)
                table[oid] = _decode_string_payload(words)
                break
    return table


def _read_mcos_string(node, field, mcos_cache):
    stub = node[()].reshape(-1)
    if len(stub) < 4 or stub[0] != 0xDD000000 or not 0 < int(stub[1]) <= len(stub) - 3:
        raise MatlabStringError(f'Invalid MCOS string reference for {field}')
    start = 2 + int(stub[1])
    dims = tuple(int(n) for n in stub[2:start])
    ids = stub[start:-1]
    if len(ids) != math.prod(dims):
        raise MatlabStringError(f'Invalid MCOS string dimensions for {field}')
    try:
        if 'strings' not in mcos_cache:
            mcos_cache['strings'] = _load_mcos_strings(node.file)
        table = mcos_cache['strings']
        items = [table[oid] if oid else '' for oid in ids]
    except (KeyError, IndexError, ValueError) as exc:
        raise MatlabStringError(f'Invalid MCOS string reference for {field}: {exc}') from exc
    if len(items) == 1:
        return items[0]
    result = np.empty(len(items), dtype=object)
    result[:] = items
    return result.reshape(dims, order='F')


def _read_value(node, field=None, mcos_cache=None):
    if mcos_cache is None:
        mcos_cache = {}
    if isinstance(node, h5py.Group):
        children = [(key, node[key]) for key in node]
        if not children:
            return {}
        # MATLAB struct arrays store one object reference per field per element.
        if all(
            isinstance(child, h5py.Dataset) and h5py.check_dtype(ref=child.dtype) and 'MATLAB_class' not in child.attrs
            for _, child in children
        ):
            count = children[0][1].size
            records = [{} for _ in range(count)]
            for key, child in children:
                for record, reference in zip(records, child[()].reshape(-1)):
                    record[key] = _read_value(node.file[reference], key, mcos_cache) if reference else np.empty((0, 0))
            value = records[0] if count == 1 else records
        else:
            value = {key: _read_value(child, key, mcos_cache) for key, child in children}
        return apply_field_rules(field, value)

    matlab_class = _class_bytes(node.attrs.get('MATLAB_class', b''))
    empty = node.attrs.get('MATLAB_empty', False)
    if matlab_class == b'string' and not empty:
        return apply_field_rules(field, _read_mcos_string(node, field, mcos_cache))

    raw = node[()]
    if empty:
        dims = tuple(int(n) for n in np.atleast_1d(raw).reshape(-1))
        if matlab_class == b'char':
            value = ''
        elif matlab_class in (b'cell', b'string'):
            value = np.empty(dims, dtype=object)
        else:
            value = np.empty(dims)
    elif matlab_class == b'char':
        rows = np.atleast_2d(raw.T)
        texts = [np.asarray(row, dtype='<u2').tobytes().decode('utf-16-le') for row in rows]
        value = texts[0] if len(texts) == 1 else np.asarray(texts, dtype=object)
    elif matlab_class == b'logical':
        value = np.asarray(raw, dtype=bool).T
    elif h5py.check_dtype(ref=node.dtype):
        values = [
            _read_value(node.file[ref], mcos_cache=mcos_cache) if ref else np.empty((0, 0)) for ref in raw.reshape(-1)
        ]
        value = np.empty(raw.size, dtype=object)
        value[:] = values
        value = value.reshape(raw.shape).T
        if value.ndim <= 2 and 1 in value.shape:
            value = list(value.reshape(-1))
    else:
        # MATLAB reverses every axis in HDF5, including square and cubic arrays.
        value = np.asarray(raw).T
    return apply_field_rules(field, value)
