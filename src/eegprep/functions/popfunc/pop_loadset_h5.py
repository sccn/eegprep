"""Decode MATLAB v7.3 EEG datasets without retaining HDF5 references."""

import h5py
import numpy as np

from eegprep.functions.popfunc._matlab_fields import apply_field_rules

# h5py raises these when it cannot read the HDF5 structure.
H5_DAMAGE_ERRORS = (OSError, RuntimeError, KeyError)


def pop_loadset_h5(file_name):
    """Load a MATLAB v7.3 EEG dataset, including any companion sample file."""
    from eegprep.functions.popfunc.pop_loadset import pop_loadset

    return pop_loadset(file_name)


def _read_set_h5(file_name):
    with h5py.File(file_name, 'r') as file:
        group = file.get('EEG', file)
        # Direct lookup raises KeyError for an unreadable object. items() yields None instead.
        return {key: _read_value(group[key], key) for key in group if not key.startswith('#')}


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


def _read_value(node, field=None):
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
                    record[key] = _read_value(node.file[reference], key) if reference else np.empty((0, 0))
            value = records[0] if count == 1 else records
        else:
            value = {key: _read_value(child, key) for key, child in children}
        return apply_field_rules(field, value)

    raw = node[()]
    matlab_class = _class_bytes(node.attrs.get('MATLAB_class', b''))
    if node.attrs.get('MATLAB_empty', False):
        dims = tuple(int(n) for n in np.atleast_1d(raw).reshape(-1))
        if matlab_class == b'char':
            value = ''
        elif matlab_class == b'cell':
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
        values = [_read_value(node.file[ref]) if ref else np.empty((0, 0)) for ref in raw.reshape(-1)]
        value = np.empty(raw.size, dtype=object)
        value[:] = values
        value = value.reshape(raw.shape).T
        if value.ndim <= 2 and 1 in value.shape:
            value = list(value.reshape(-1))
    else:
        if raw.dtype.names == ('real', 'imag'):
            # Assign separately so an infinite imaginary part cannot turn the real part into NaN.
            values = np.empty(raw.shape, dtype=np.result_type(raw.dtype['real'], np.complex64))
            values.real, values.imag = raw['real'], raw['imag']
            raw = values
        # MATLAB reverses every axis in HDF5, including square and cubic arrays.
        value = np.asarray(raw).T
    return apply_field_rules(field, value)
