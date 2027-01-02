"""Decode MATLAB string objects from MCOS metadata and saved property cells."""

import math

import numpy as np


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

    # Lengths count UTF-16 code units. Missing strings consume no units.
    data = words[start + count :].astype('<u8', copy=False).tobytes()
    items = []
    pos = 0
    for length in words[start : start + count]:
        size = 0 if int(length) == (1 << 64) - 1 else 2 * int(length)
        if pos + size > len(data):
            raise ValueError('Truncated MCOS string payload')
        items.append(data[pos : pos + size].decode('utf-16-le'))
        pos += size
    return items[0] if count == 1 else np.asarray(items, dtype=object).reshape(dims, order='F')


def mcos_string_table(meta: bytes, cell) -> dict:
    """Map MATLAB object IDs to decoded strings using the file's cell reader."""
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
                words = cell(int(heap) + 2)
                table[oid] = _decode_string_payload(words)
                break
    return table


def resolve_string_stub(stub, table, field):
    """Resolve a MATLAB string reference, preserving column-major array order."""
    if len(stub) < 4 or stub[0] != 0xDD000000 or not 0 < int(stub[1]) <= len(stub) - 3:
        raise ValueError(f'Invalid MCOS string reference for {field}')
    start = 2 + int(stub[1])
    dims = tuple(int(n) for n in stub[2:start])
    ids = stub[start:-1]
    if len(ids) != math.prod(dims):
        raise ValueError(f'Invalid MCOS string dimensions for {field}')
    try:
        items = [table[oid] if oid else '' for oid in ids]
    except (KeyError, IndexError) as exc:
        raise ValueError(f'Invalid MCOS string reference for {field}') from exc
    if len(items) == 1:
        return items[0]
    result = np.empty(len(items), dtype=object)
    result[:] = items
    return result.reshape(dims, order='F')
