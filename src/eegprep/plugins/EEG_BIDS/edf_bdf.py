"""Read EDF, EDF+, BDF and BDF+ recordings with NumPy alone.

EEGLAB reads these files with BIOSIG. This reader decodes the data records
directly and applies the BIOSIG calibration, with no BioSig, MNE or compiled
library. It serves the EEG-BIDS import and ``pop_readedf``. Three cases follow
what BIOSIG does in MATLAB: the records of an EDF+D or BDF+D file are joined
even when time is missing between them, channels stored at different sampling
rates are repeated up to their common rate, and a file shorter than its header
announces is read up to its last complete record. Each gap of an EDF+D or
BDF+D file gets a boundary event in EEGLAB's convention (issue 865, answer 1b).
"""

from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from eegprep.functions.adminfunc.eeg_checkchanlocs import eeg_checkchanlocs
from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.popfunc.eeg_boundarytype import eeg_boundarytype
from eegprep.functions.popfunc.pop_biosig import _decode_bdf_status, _replace_events


logger = logging.getLogger(__name__)

_SIGNAL_FIELD_WIDTHS = (16, 80, 8, 8, 8, 8, 8, 80, 8, 32)
_STATUS_LABEL = "Status"
_BDF_EVENT_MODE = 4
# Labels of a trigger channel, as islasteventchan in EEGLAB's biosig2eeglab.m.
_TRIGGER_LABEL = re.compile("status|trig|event|marker|^sti")
# biosig2eeglab.m drops the events of the last channel above this number.
_MAX_CHANNEL_EVENTS = 100000
# Largest float32 array built when channels at different rates are repeated up to their common rate.
_MIXED_RATE_BYTES = 2**32
# Smallest time missing (or repeated) between two records that counts as a gap, in samples: one sample, less
# the rounding of time stamps written as decimal text.
_GAP_SAMPLES = 1 - 1e-6


def _is_last_event_channel(label: str, values: np.ndarray) -> bool:
    """Tell whether the last channel holds triggers and not a signal.

    Port of ``islasteventchan`` in EEGLAB's ``biosig2eeglab.m``, line for line.
    Both conditions are required, so that a channel is not turned into events
    and removed on its values alone: the label names a trigger channel, and the
    channel holds few different values (20 at most in its first 100 samples,
    1000 at most overall). When in doubt the channel stays data.
    """
    label = label.lower()
    if label.startswith("eeg "):
        return False
    if not _TRIGGER_LABEL.search(label):
        return False
    if len(np.unique(values[:100])) > 20:
        return False
    if len(np.unique(values)) > 1000:
        return False
    return True


def _last_channel_events(path: Path, values: np.ndarray) -> list[dict[str, Any]]:
    """Return the events ``biosig2eeglab.m`` builds from a trigger channel.

    The code of a sample is its value modulo 65536. A sample starts an event
    when its code is not 0 and differs from the code of the sample before it.
    As in EEGLAB, the last sample is not read.
    """
    codes = np.mod(values[:-1], 65536)
    previous = np.concatenate(([0.0], codes[:-1]))
    events = []
    for index in np.flatnonzero((codes != 0) & (codes != previous)):
        code = float(codes[index])
        events.append({"type": int(code) if code.is_integer() else code, "latency": int(index) + 1})
    if len(events) > _MAX_CHANNEL_EVENTS:
        logger.warning("%s: more than %d events in the last channel. They are dropped.", path, _MAX_CHANNEL_EVENTS)
        return []
    return events


def _header_lengths(fixed: bytes) -> tuple[int, int, int] | None:
    if len(fixed) != 256 or not (fixed[:8] == b"\xffBIOSEMI" or fixed[:8].strip() == b"0"):
        return None
    count = int(fixed[252:256])
    needed = 256 * (count + 1)
    return int(fixed[184:192].strip(b"\x00 ") or needed), needed, count


def _warn_header_length(path: Path, lengths: tuple[int, int, int]) -> None:
    announced, needed, count = lengths
    if announced != needed:
        logger.warning(
            "%s may be corrupted. Its header gives a length of %d bytes, but its %d channels need %d bytes.",
            path,
            announced,
            count,
            needed,
        )


def _open_edf_bdf(
    path: Path, *, warn: bool = True
) -> tuple[bytes, list[list[str]], np.ndarray, int, np.ndarray, np.ndarray]:
    with path.open("rb") as stream:
        fixed = stream.read(256)
        lengths = _header_lengths(fixed)
        if lengths is None:
            raise ValueError(f"{path} is not an EDF or BDF file")
        header_bytes, _, count = lengths
        bdf = fixed[:8] == b"\xffBIOSEMI"
        raw = stream.read(256 * count)
        stream.seek(header_bytes)
        records = np.frombuffer(stream.read(), dtype=np.uint8)
    columns, offset = [], 0
    for width in _SIGNAL_FIELD_WIDTHS:
        columns.append(
            [raw[offset + i * width : offset + (i + 1) * width].decode("latin-1").strip() for i in range(count)]
        )
        offset += width * count
    per_record = np.array(columns[8], dtype=int)
    sample_bytes = 3 if bdf else 2
    record_bytes = int(per_record.sum()) * sample_bytes
    announced = int(fixed[236:244])
    # A header written before the recording ended announces -1 records. EEGLAB also reads every record when it announces 0.
    record_count = records.size // record_bytes if record_bytes else 0
    if 0 < announced < record_count:
        record_count = announced
    elif warn and announced > record_count:
        logger.warning(
            "%s announces %d data records and holds %d complete ones. These are read.", path, announced, record_count
        )
    if not record_count:
        raise ValueError(f"{path} holds no complete data record")
    records = records[: record_count * record_bytes].reshape(record_count, record_bytes)
    starts = np.concatenate(([0], np.cumsum(per_record)[:-1])) * sample_bytes
    return fixed, columns, per_record, sample_bytes, records, starts


def _record_gaps(
    fixed: bytes,
    labels: list[str],
    per_record: np.ndarray,
    sample_bytes: int,
    records: np.ndarray,
    starts: np.ndarray,
    record_seconds: float,
    stride: int,
    rate: float,
    *,
    first: int = 0,
    points: int | None = None,
) -> tuple[np.ndarray, list[tuple[float, float]]]:
    annotation_label = "BDF Annotations" if sample_bytes == 3 else "EDF Annotations"
    annotation = labels.index(annotation_label) if annotation_label in labels else None
    onsets = np.zeros(1)
    if annotation is not None:
        stamps = records[:, starts[annotation] : starts[annotation] + per_record[annotation] * sample_bytes]
        onsets = _record_onsets(stamps, record_seconds)
    if annotation is None or fixed[192:197] not in {b"EDF+D", b"BDF+D"}:
        return onsets, []
    # Seconds missing between the end of each record and the start of the next one in the file.
    missing = np.diff(onsets) - record_seconds
    breaks = np.flatnonzero(np.abs(missing) * rate > _GAP_SAMPLES)
    limit = records.shape[0] * stride - first if points is None else points
    gaps = []
    for record in breaks:
        # Half a sample before the first sample of the next record. No missing time to give when records overlap.
        latency = float((record + 1) * stride + 0.5 - first)
        if 1 < latency < limit:
            duration = float(missing[record] * rate) if missing[record] > 0 else float("nan")
            gaps.append((latency, duration))
    return onsets, gaps


def _add_gap_boundaries(events: list[dict[str, Any]], gaps: list[tuple[float, float]]) -> None:
    if not gaps:
        return
    # The type eeg_boundarytype gives from the first event in time, as in EEGLAB. It is text when any type is.
    text = any(isinstance(event["type"], str) for event in events)
    boundary = "boundary" if text else eeg_boundarytype(events)
    for latency, duration in gaps:
        events.append({"type": boundary, "latency": latency, "duration": duration})
    if isinstance(boundary, str):
        # As eeg_checkset in EEGLAB: types that mix numbers and text all become text. A text boundary after
        # numeric triggers would not be found, since eeg_findboundaries reads the type of the first event.
        for event in events:
            if not isinstance(event["type"], str):
                event["type"] = str(event["type"])
    events.sort(key=lambda event: event["latency"])


def add_edfplusd_boundaries(
    path: Path, stride: int, rate: float, events: list[dict[str, Any]], *, first: int = 0, points: int | None = None
) -> None:
    """Append EEGLAB gap boundaries from an EDF+D or BDF+D recording."""
    fixed, columns, per_record, sample_bytes, records, starts = _open_edf_bdf(path, warn=False)
    record_seconds = float(fixed[244:252])
    if record_seconds <= 0:
        return
    _onsets, gaps = _record_gaps(
        fixed,
        columns[0],
        per_record,
        sample_bytes,
        records,
        starts,
        record_seconds,
        stride,
        rate,
        first=first,
        points=points,
    )
    _add_gap_boundaries(events, gaps)


class _DecodedRecording(NamedTuple):
    header: dict[str, Any]
    data: np.ndarray
    annotations: list[dict[str, Any]]
    gaps: list[tuple[float, float]]
    last_values: np.ndarray
    status_words: np.ndarray | None


def _decode_edf_bdf(path: Path, dtype: type[np.float32] | type[np.float64]) -> _DecodedRecording:
    fixed, columns, per_record, sample_bytes, records, starts = _open_edf_bdf(path)
    labels = columns[0]
    phys_min, phys_max, dig_min, dig_max = (np.array(column, dtype=float) for column in columns[3:7])
    kind = "BDF" if sample_bytes == 3 else "EDF"
    record_count = records.shape[0]

    annotation_label = f"{kind} Annotations"
    status = labels.index(_STATUS_LABEL) if sample_bytes == 3 and _STATUS_LABEL in labels else None
    signals = [i for i, label in enumerate(labels) if label != annotation_label and i != status]
    if not signals:
        raise ValueError(f"{path} has no signal channel")
    # BIOSIG: channels at different rates are repeated up to their least common multiple. It counts
    # the Status channel among them (sopen leaves out the annotation channel only).
    rated = signals if status is None else [*signals, status]
    record_seconds = float(fixed[244:252])
    if record_seconds <= 0 or per_record[rated].min() <= 0:
        raise ValueError(
            f"read_edf_bdf cannot read {path}: its header gives data records of {record_seconds:g} s and "
            f"a channel with {per_record[rated].min()} samples per record. Both must be positive."
        )
    stride = math.lcm(*(int(per_record[i]) for i in rated))
    if (
        stride > per_record[rated].max()
        and len(signals) * record_count * stride * np.dtype(dtype).itemsize > _MIXED_RATE_BYTES
    ):
        raise ValueError(
            f"read_edf_bdf cannot read {path}: its channels are stored at sampling rates whose common rate is "
            f"{stride} samples per record, too many to hold in memory."
        )
    rate = stride / record_seconds
    points = record_count * stride
    onsets, gap_rows = _record_gaps(
        fixed, labels, per_record, sample_bytes, records, starts, record_seconds, stride, rate, points=points
    )
    # Time stamps in increasing order, with the record of each one, for files whose records are not in order.
    order = np.argsort(onsets, kind="stable")
    ordered = onsets[order]
    gaps = len(gap_rows)
    if gaps:
        logger.warning(
            "%s has %d gaps between its data records. The records are joined as in EEGLAB, "
            "with a boundary event at each gap.",
            path,
            gaps,
        )

    data = np.empty((len(signals), points), dtype=dtype)
    for row, i in enumerate(signals):
        digital = _digital(records[:, starts[i] : starts[i] + per_record[i] * sample_bytes], sample_bytes)
        # BIOSIG sopen: Cal = (PhysMax-PhysMin)/(DigMax-DigMin), Off = PhysMin - Cal*DigMin.
        cal = (phys_max[i] - phys_min[i]) / (dig_max[i] - dig_min[i])
        last_values = digital.reshape(-1) * cal + (phys_min[i] - cal * dig_min[i])
        values = last_values.astype(dtype, copy=False)
        repeat = stride // int(per_record[i])
        data[row] = values if repeat == 1 else np.repeat(values, repeat)

    events = []
    for i, label in enumerate(labels):
        if label != annotation_label:
            continue
        # One record at a time, so that bytes left after the end of a record's lists are not read as a time.
        for text in records[:, starts[i] : starts[i] + per_record[i] * sample_bytes]:
            for onset, duration, description in _annotations(text.tobytes()):
                if gaps:
                    # The end goes through the same joining as the onset, so a duration counts recorded samples only.
                    latency = _latency(onset, ordered, order, stride, rate, record_seconds)
                    span = _latency(onset + duration, ordered, order, stride, rate, record_seconds) - latency
                else:
                    latency = (onset - onsets[0]) * rate + 1
                    span = duration * rate
                if 1 <= latency < points + 1:
                    events.append(
                        {"type": description, "latency": latency, "duration": min(span, points + 1 - latency)}
                    )
    header = {
        "TYPE": kind,
        "Samplingrate": rate,
        "NumberOfSamples": points,
        "SamplesPerRecords": stride,
        "CHANNEL": [{"ChannelNumber": i + 1, "Label": label} for i, label in enumerate(labels)],
        "discontinuous": fixed[192:197] in {b"EDF+D", b"BDF+D"},
    }
    words = None
    if status is not None:
        words = _digital(records[:, starts[status] : starts[status] + per_record[status] * sample_bytes], sample_bytes)
    return _DecodedRecording(header, data, events, gap_rows, last_values, words)


def read_edf_bdf(filename: str | Path, importevent: str = "on") -> tuple[dict[str, Any], str]:
    """Return an EEG dictionary and the name of the reader that produced it.

    Signals are calibrated as in BIOSIG (``digital * Cal + Off`` in double
    precision) and stored as float32. EDF+ and BDF+ annotations become events
    at ``(onset - t0) * srate + 1``, where ``t0`` is the time stamp of the first
    data record (EDF+ counts onsets from the header start time), so an onset at
    ``t0`` is sample 1. Annotations outside the data are dropped. A BioSemi ``Status`` channel is removed and its
    rising edges become events, as with ``pop_biosig`` defaults.

    Without a ``Status`` channel, the last channel becomes events and is
    removed only when its label names a trigger channel and it holds few
    different values (``_is_last_event_channel``, the rule of EEGLAB's
    ``biosig2eeglab.m``); any other last channel stays a data channel.
    ``importevent='off'`` imports no event and keeps the last channel, as in
    ``pop_biosig``; the boundary events of the gaps are kept.

    As BIOSIG does in MATLAB, the records of an EDF+D or BDF+D file are joined
    (a warning gives the number of gaps, and each annotation keeps its place
    inside its own record), channels at different sampling rates are repeated
    up to their least common rate, a file that holds fewer records than
    announced is read up to the last complete one, and the data are read from
    the header length the file gives, with a warning when it is not 256 bytes
    per signal plus 256.

    Each gap of an EDF+D or BDF+D file gets one boundary event, written as
    ``eeg_eegrej`` writes it in EEGLAB: type ``boundary``, latency half a
    sample before the first sample after the gap, duration the missing time in
    samples (not rounded). The start of a record is the time-keeping annotation
    that opens it (EDF+ specification, section 2.2.4). Records are compared in
    file order, the first record has no gap before it, and a difference under
    one sample is not a gap (no sample is missing, the time stamps are decimal
    text, and ``eeg_checkset`` in EEGLAB removes a first boundary shorter than
    one sample). Where a record starts before the end of the one before it,
    the duration is NaN, as ``pop_mergeset`` writes a break of unknown length.
    """
    if importevent not in {"on", "off"}:
        raise ValueError(f"importevent must be 'on' or 'off', not {importevent!r}")
    path = Path(filename)
    with path.open("rb") as stream:
        lengths = _header_lengths(stream.read(256))
    if lengths is not None:
        _warn_header_length(path, lengths)
    header, data, events, gap_rows, last_values, words = _decode_edf_bdf(path, np.float32)
    kind = header["TYPE"]
    rate = header["Samplingrate"]
    labels = [ch["Label"] for ch in header["CHANNEL"] if ch["Label"] != f"{kind} Annotations"]
    if words is not None:
        labels.remove(_STATUS_LABEL)
        step = data.shape[1] // words.size
        triggers = _decode_bdf_status(words.reshape(-1).astype(np.int64) & 0xFFFFFF, _BDF_EVENT_MODE, anchor=0)
        events = [*({"type": trigger, "latency": index * step + 1} for trigger, index in triggers), *events]
    elif importevent == "on":
        last_values = np.repeat(last_values, data.shape[1] // last_values.size)
        if _is_last_event_channel(labels[-1], last_values):
            events = [*_last_channel_events(path, last_values), *events]
            labels.pop()
            data = data[:-1]
    if importevent == "off":
        events = []
    # Stable sort: triggers come before annotations at the same sample, ties keep the order of the file, and a
    # boundary comes last at its latency, as when eeg_insertbound adds it and eeg_checkset sorts the events.
    events.sort(key=lambda event: event["latency"])
    _add_gap_boundaries(events, gap_rows)

    chanlocs, _, _ = eeg_checkchanlocs([{"labels": label, "type": "EEG"} for label in labels])
    eeg = eeg_from_data(
        data,
        srate=rate,
        setname=f"{kind} file",
        nbchan=len(labels),
        chanlocs=chanlocs,
        filename=path.name,
        filepath=str(path.parent),
        comments=f"Original file: {path}",
    )
    _replace_events(eeg, events)
    return eeg, "read_edf_bdf"


def _record_onsets(stamps: np.ndarray, record_seconds: float) -> np.ndarray:
    """Return the time stamp of each data record. A record without one follows the record before it."""
    onsets: list[float] = []
    for record in stamps:
        stamp = record.tobytes().split(b"\x14", 1)[0].split(b"\x15")[0].strip(b"\x00 ")
        onsets.append(float(stamp) if stamp else (onsets[-1] + record_seconds if onsets else 0.0))
    return np.array(onsets)


def _latency(
    onset: float, ordered: np.ndarray, order: np.ndarray, stride: int, rate: float, record_seconds: float
) -> float:
    """Return the 1-based sample of an onset in records joined across gaps.

    The onset is counted from the start of the record that holds its time. One
    that falls after the end of that record, in a gap or after the last record,
    goes to the first sample after it.
    """
    place = int(np.searchsorted(ordered, onset, side="right")) - 1
    if place < 0:
        return 0.0
    record, inside = int(order[place]), onset - ordered[place]
    if inside >= record_seconds:
        return float((record + 1) * stride + 1)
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
