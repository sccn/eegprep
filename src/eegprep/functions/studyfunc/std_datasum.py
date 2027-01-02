"""Compute EEGLAB STUDY signal checksums."""

import numpy as np

_BLOCK = 1024


def std_datasum(data: np.ndarray) -> str:
    """Return EEGLAB's byte count and two polynomial checksums for numeric data."""
    values = np.asarray(data)
    if values.size == 0:
        return "0-0-0"
    # MATLAB hashes little-endian bytes in column-major order, padding only the last word.
    raw = values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes(order="F")
    nbytes = len(raw)
    if nbytes % 2:
        raw += b"\0"
    words = np.frombuffer(raw, dtype="<u2")
    return f"{nbytes}-{_polyhash(words, 67108859, 31415926)}-{_polyhash(words, 67108837, 27182818)}"


def _polyhash(words: np.ndarray, modulus: int, base: int) -> int:
    powers = np.ones(_BLOCK, dtype=np.int64)
    for j in range(_BLOCK - 2, -1, -1):
        powers[j] = (int(powers[j + 1]) * base) % modulus
    block_base = (int(powers[0]) * base) % modulus
    pad = (-words.size) % _BLOCK
    blocks = np.concatenate([np.zeros(pad, dtype=np.int64), words]).reshape(-1, _BLOCK) @ powers
    result = 0
    for block in blocks:
        result = (result * block_base + int(block)) % modulus
    return result
