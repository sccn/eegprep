"""Read continuous EDF and BDF recordings for EEG-BIDS without an optional library.

EEGLAB's ``pop_importbids`` reads these files with BIOSIG. The Python BioSig
binding needs a system library on Linux and macOS, so BIDS import decodes the
records directly and applies the BIOSIG calibration. An EDF+D or BDF+D
recording whose records follow each other without a gap is read the same way.
One with gaps is passed to ``pop_mneio``, which joins its records.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkchanlocs import eeg_checkchanlocs
from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.popfunc.pop_biosig import _bdf_status, _replace_events
from eegprep.functions.popfunc.pop_mneio import pop_mneio


logger = logging.getLogger(__name__)

_SIGNAL_FIELD_WIDTHS = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)
_STATUS_LABEL = "Status"
_BDF_EVENT_MODE = 4


def read_edf_bdf(filename: str | Path) -> tuple[dict[str, Any], str]:
    """Return an EEG dictionary and the name of the reader that produced it.

    Signals are calibrated as in BIOSIG (``digital * Cal + Off`` in double
    precision) and stored as float32. EDF+ and BDF+ annotations become events
    at ``(onset - t0) * srate + 1``, where ``t0`` is the time stamp of the first
    data record (EDF+ counts onsets from the header start time), so an onset at
    ``t0`` is sample 1. Annotations outside the data are dropped. A BioSemi ``Status`` channel is removed and its
    rising edges become events, as with ``pop_biosig`` defaults.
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
    record_count = int(fixed[236:244])
    if record_count < 0:
        record_count, partial = divmod(records.size, record_bytes)
    else:
        partial = records.size < record_count * record_bytes
    if partial:
        raise ValueError(f"{path} ends inside a data record")
    records = records[: record_count * record_bytes].reshape(record_count, record_bytes)
    starts = np.concatenate(([0], np.cumsum(per_record)[:-1])) * sample_bytes

    annotation_label = f"{kind} Annotations"
    status = labels.index(_STATUS_LABEL) if bdf and _STATUS_LABEL in labels else None
    signals = [i for i, label in enumerate(labels) if label != annotation_label and i != status]
    if not signals:
        raise ValueError(f"{path} has no signal channel")
    if len({int(per_record[i]) for i in signals}) != 1:
        raise ValueError(
            f"{path} stores channels at different sampling rates. Read it with pop_biosig or pop_mneio, "
            "save it as an EEGLAB .set file, then import that file."
        )
    stride = int(per_record[signals[0]])
    duration = float(fixed[244:252])
    rate = stride / duration
    points = record_count * stride
    annotation = labels.index(annotation_label) if annotation_label in labels else None
    onsets = (
        [float(bytes(record[starts[annotation] :]).split(b"\x14", 1)[0].split(b"\x15")[0]) for record in records]
        if annotation is not None and record_count
        else [0.0]
    )
    if fixed[192:197] in {b"EDF+D", b"BDF+D"}:
        if not np.allclose(np.diff(onsets), duration, rtol=0, atol=0.5 / rate):
            logger.warning(
                "%s has gaps between its data records. pop_mneio joins the records and drops the gaps.", path
            )
            return pop_mneio(path), "pop_mneio"

    data = np.empty((len(signals), points), dtype=np.float32)
    for row, i in enumerate(signals):
        digital = _digital(records[:, starts[i] : starts[i] + stride * sample_bytes], sample_bytes)
        # BIOSIG sopen: Cal = (PhysMax-PhysMin)/(DigMax-DigMin), Off = PhysMin - Cal*DigMin.
        cal = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
        data[row] = digital.reshape(-1) * cal + (phys_min[i] - cal * dig_min[i])

    events = []
    for i, label in enumerate(labels):
        if label == annotation_label:
            text = records[:, starts[i] : starts[i] + per_record[i] * sample_bytes].tobytes()
            for onset, duration, description in _annotations(text):
                latency = (onset - onsets[0]) * rate + 1
                if 1 <= latency < points + 1:
                    span = min(duration * rate, points + 1 - latency)
                    events.append({"type": description, "latency": latency, "duration": span})
    if status is not None:
        _words, triggers = _bdf_status(path, 0, points, rate, _BDF_EVENT_MODE)
        events = sorted([*triggers, *events], key=lambda event: event["latency"])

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
