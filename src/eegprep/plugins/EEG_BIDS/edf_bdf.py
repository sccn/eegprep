"""Read EDF, EDF+, BDF and BDF+ recordings with NumPy alone.

EEGLAB reads these files with BIOSIG. This reader decodes the data records
directly and applies the BIOSIG calibration, with no BioSig, MNE or compiled
library. It serves the EEG-BIDS import and ``pop_readedf``. Three cases follow
what BIOSIG does in MATLAB: the records of an EDF+D or BDF+D file are joined
even when time is missing between them, channels stored at different sampling
rates are repeated up to their common rate, and a file shorter than its header
announces is read up to its last complete record.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkchanlocs import eeg_checkchanlocs
from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.popfunc.pop_biosig import _bdf_status, _replace_events


logger = logging.getLogger(__name__)

_SIGNAL_FIELD_WIDTHS = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)
_STATUS_LABEL = "Status"
_BDF_EVENT_MODE = 4
# Largest float32 array built when channels at different rates are repeated up to their common rate.
_MIXED_RATE_BYTES = 2**32


def read_edf_bdf(filename: str | Path) -> tuple[dict[str, Any], str]:
    """Return an EEG dictionary and the name of the reader that produced it.

    Signals are calibrated as in BIOSIG (``digital * Cal + Off`` in double
    precision) and stored as float32. EDF+ and BDF+ annotations become events
    at ``(onset - t0) * srate + 1``, where ``t0`` is the time stamp of the first
    data record (EDF+ counts onsets from the header start time), so an onset at
    ``t0`` is sample 1. Annotations outside the data are dropped. A BioSemi ``Status`` channel is removed and its
    rising edges become events, as with ``pop_biosig`` defaults.

    As BIOSIG does in MATLAB, the records of an EDF+D or BDF+D file are joined
    without a boundary event (a warning gives the number of gaps, and each
    annotation keeps its place inside its own record), channels at different
    sampling rates are repeated up to their least common rate, and a file that
    holds fewer records than announced is read up to the last complete one.
    """
    path = Path(filename)
    with path.open("rb") as stream:
        fixed = stream.read(256)
        bdf = fixed[:8] == b"\xffBIOSEMI"
        if len(fixed) != 256 or not (bdf or fixed[:8].strip() == b"0"):
            raise ValueError(f"{path} is not an EDF or BDF file")
        count = int(fixed[252:256])
        raw = stream.read(256 * count)
        records = np.frombuffer(stream.read(), dtype=np.uint8)
    columns, offset = [], 0
    for width in _SIGNAL_FIELD_WIDTHS:
        columns.append(
            [raw[offset + i * width : offset + (i + 1) * width].decode("latin-1").strip() for i in range(count)]
        )
        offset += width * count
    labels = columns[0]
    phys_min, phys_max, dig_min, dig_max = (np.array(column, dtype=float) for column in columns[3:7])
    per_record = np.array(columns[8], dtype=int)
    kind, sample_bytes = ("BDF", 3) if bdf else ("EDF", 2)
    record_bytes = int(per_record.sum()) * sample_bytes
    announced = int(fixed[236:244])
    # A header written before the recording ended announces -1 records.
    record_count = records.size // record_bytes if record_bytes else 0
    if 0 <= announced < record_count:
        record_count = announced
    elif announced > record_count:
        logger.warning(
            "%s announces %d data records and holds %d complete ones. These are read.", path, announced, record_count
        )
    if not record_count:
        raise ValueError(f"{path} holds no complete data record")
    records = records[: record_count * record_bytes].reshape(record_count, record_bytes)
    starts = np.concatenate(([0], np.cumsum(per_record)[:-1])) * sample_bytes

    annotation_label = f"{kind} Annotations"
    status = labels.index(_STATUS_LABEL) if bdf and _STATUS_LABEL in labels else None
    signals = [i for i, label in enumerate(labels) if label != annotation_label and i != status]
    if not signals:
        raise ValueError(f"{path} has no signal channel")
    # BIOSIG: channels at different rates are repeated up to their least common multiple. It counts
    # the Status channel among them (sopen leaves out the annotation channel only).
    rated = signals if status is None else [*signals, status]
    stride = math.lcm(*(int(per_record[i]) for i in rated))
    if stride > per_record[rated].max() and len(signals) * record_count * stride * 4 > _MIXED_RATE_BYTES:
        raise ValueError(
            f"{path} stores channels at sampling rates whose common rate is {stride} samples per record, "
            "too many to hold in memory. EEGLAB cannot read this file either."
        )
    record_seconds = float(fixed[244:252])
    rate = stride / record_seconds
    points = record_count * stride
    annotation = labels.index(annotation_label) if annotation_label in labels else None
    onsets = (
        [float(bytes(record[starts[annotation] :]).split(b"\x14", 1)[0].split(b"\x15")[0]) for record in records]
        if annotation is not None and record_count
        else [0.0]
    )
    gaps = 0
    if fixed[192:197] in {b"EDF+D", b"BDF+D"}:
        gaps = int(np.sum(np.abs(np.diff(onsets) - record_seconds) > 0.5 / rate))
        if gaps:
            logger.warning(
                "%s has %d gaps between its data records. The records are joined as in EEGLAB, with no boundary event.",
                path,
                gaps,
            )

    data = np.empty((len(signals), points), dtype=np.float32)
    for row, i in enumerate(signals):
        digital = _digital(records[:, starts[i] : starts[i] + per_record[i] * sample_bytes], sample_bytes)
        digital = np.repeat(digital.reshape(record_count, -1), stride // int(per_record[i]), axis=1)
        # BIOSIG sopen: Cal = (PhysMax-PhysMin)/(DigMax-DigMin), Off = PhysMin - Cal*DigMin.
        cal = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
        data[row] = digital.reshape(-1) * cal + (phys_min[i] - cal * dig_min[i])

    events = []
    for i, label in enumerate(labels):
        if label == annotation_label:
            text = records[:, starts[i] : starts[i] + per_record[i] * sample_bytes].tobytes()
            for onset, duration, description in _annotations(text):
                if gaps:
                    # The end goes through the same joining as the onset, so a duration counts recorded samples only.
                    latency = _latency(onset, onsets, stride, rate, record_seconds)
                    span = _latency(onset + duration, onsets, stride, rate, record_seconds) - latency
                else:
                    latency = (onset - onsets[0]) * rate + 1
                    span = duration * rate
                if 1 <= latency < points + 1:
                    events.append(
                        {"type": description, "latency": latency, "duration": min(span, points + 1 - latency)}
                    )
    if status is not None:
        events = [*_bdf_status(path, 0, points, rate, _BDF_EVENT_MODE)[1], *events]
    # Stable sort: triggers come before annotations at the same sample, and ties keep the order of the file.
    events.sort(key=lambda event: event["latency"])

    chanlocs, _, _ = eeg_checkchanlocs([{"labels": labels[i], "type": "EEG"} for i in signals])
    eeg = eeg_from_data(
        data,
        srate=rate,
        setname=f"{kind} file",
        nbchan=len(signals),
        chanlocs=chanlocs,
        filename=path.name,
        filepath=str(path.parent),
        comments=f"Original file: {path}",
    )
    _replace_events(eeg, events)
    return eeg, "read_edf_bdf"


def _latency(onset: float, onsets: list[float], stride: int, rate: float, record_seconds: float) -> float:
    """Return the 1-based sample of an onset in records joined across gaps.

    The onset is counted from the start of the record that holds its time. One
    that falls in a gap goes to the first sample of the next record.
    """
    record = int(np.searchsorted(onsets, onset, side="right")) - 1
    if record < 0:
        return 0.0
    inside = min(onset - onsets[record], record_seconds)
    return record * stride + inside * rate + 1


def _digital(samples: np.ndarray, sample_bytes: int) -> np.ndarray:
    """Decode little-endian 16-bit (EDF) or 24-bit (BDF) two's-complement samples."""
    samples = np.ascontiguousarray(samples)
    if sample_bytes == 2:
        return samples.view("<i2")
    parts = samples.reshape(samples.shape[0], -1, 3).astype(np.int32)
    return ((parts[..., 0] | parts[..., 1] << 8 | parts[..., 2] << 16) ^ 0x800000) - 0x800000


def _annotations(text: bytes) -> list[tuple[float, float, str]]:
    """Return ``(onset s, duration s, text)`` from EDF+ time-stamped annotation lists.

    Each list is ``+onset[\\x15duration]\\x14text\\x14...\\x00``. The list that
    only time-stamps its data record has an empty text and is skipped.
    """
    found = []
    for item in text.split(b"\x00"):
        timing, *descriptions = item.split(b"\x14")
        onset, _, duration = timing.partition(b"\x15")
        for description in descriptions:
            if description:
                found.append((float(onset), float(duration or 0), description.decode("utf-8", errors="replace")))
    return found
