"""Import EDF, BDF, and GDF with the optional BioSig Python binding.

Short EDF and BDF headers use the native reader because libbiosig rejects them.
BioSemi Status words are read separately because BioSig omits that channel
from its signal array. The Python binding reads into memory and has no
mexSLOAD backend. Memory mapping is available after import from a script.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.extras import import_optional_dependency
from eegprep.functions.adminfunc.eeg_checkchanlocs import eeg_checkchanlocs
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import format_history_value, parse_key_value_args, parse_numeric_sequence
from eegprep.functions.popfunc.pop_fileio import _blockrange_values, _inclusive_bounds, _select_imported_data
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.adminfunc.storage import MemmapData
from eegprep.functions.sigprocfunc.openbdf import openbdf
from eegprep.functions.sigprocfunc.readbdf import readbdf


_BIOSIG_SUFFIXES = {".edf", ".bdf", ".gdf"}
_STATUS_LABEL = "Status"
_SUPPORTED_BDF_EVENT_MODES = frozenset({1, 2, 3, 4, 5, 6, 7, 8, 99})
_LOWER_16 = 0xFFFF
_LOWER_8 = 0xFF
_EPOCH_BIT = 0x10000
_FALL_BIT = 0x8000
_EPOCH_START = 0x7FFE
_EPOCH_END = 0xFFFE
_CHANNEL_ARRAY = '\t"CHANNEL"\t: ['
_EVENT_ARRAY = '\t"EVENT"\t: ['
_LABEL_BYTES = 16


def pop_biosig(
    filename: str | Path, *args: Any, return_com: bool = False, gui: bool = False, renderer: Any = None, **kwargs: Any
) -> dict[str, Any] | tuple[dict[str, Any], str]:
    """Import EDF/BDF/GDF files with BioSig, optionally over a time range.

    BioSemi BDF files decode the ``Status`` channel with ``bdfeventmode``
    (default 4: rising edges of the lower 16 bits). ``importevent`` (default
    ``on``) stores those triggers, and ``rmeventchan`` (default ``on``) removes
    ``Status`` from the data. Unsupported values raise ``ValueError``.
    EDF and BDF data start at the declared header length. A mismatch with
    the signal count produces a warning. Without BioSemi Status, importing
    events converts a final marker channel to events and removes it.
    Options may be keywords or positional name/value pairs.
    """
    from eegprep.plugins.EEG_BIDS import edf_bdf

    path = Path(filename)
    if path.suffix.lower() not in _BIOSIG_SUFFIXES:
        raise ValueError("pop_biosig supports EDF, BDF, and GDF files. Choose a reader for the file format.")
    options = parse_key_value_args(args, kwargs, lowercase_keys=True, lowercase_kwargs=True)
    # pop_biosig.m opens the file before its dialog, to show the time span of the recording
    lengths = None
    if path.suffix.lower() in {".edf", ".bdf"} and path.is_file():
        with path.open("rb") as stream:
            lengths = edf_bdf._header_lengths(stream.read(256))
    native = edf_bdf._decode_edf_bdf(path, np.float64) if lengths and lengths[0] < lengths[1] else None
    opened = _read_header(path) if gui and native is None else None
    header = native.header if native is not None else opened[1] if opened else None
    if gui and header is not None:
        duration = int(header["NumberOfSamples"]) / float(header["Samplingrate"])
        result = inputgui(pop_biosig_dialog_spec(header["TYPE"] == "GDF", duration=duration), renderer=renderer)
        if result is None:
            return ({}, '') if return_com else {}
        for key in ('channels', 'ref', 'blockrange'):
            if result[key].strip():
                options[key] = parse_numeric_sequence(result[key], dtype=float if key == 'blockrange' else int)
        options['bdfeventmode'] = int(result['bdfeventmode'])
        for key in ('importevent', 'importannot', 'uncalibrated'):
            options[key] = 'on' if result[key] else 'off'
        options['blockepoch'] = 'off' if result['blockepoch'] else 'on'
    history_options = dict(options)
    reference = parse_numeric_sequence(options.pop('ref', None), dtype=int)
    import_annotations = _on_off('importannot', options.pop('importannot', 'on'))
    memory_mapped = _on_off('memorymapped', options.pop('memorymapped', 'off'))
    event_mode = _bdf_event_mode(options.pop("bdfeventmode", 4))
    remove_event_channel = _on_off("rmeventchan", options.pop("rmeventchan", "on"))
    import_events = _on_off("importevent", options.pop("importevent", "on"))
    uncalibrated = _on_off("uncalibrated", options.pop("uncalibrated", "off"))
    blockepoch = _on_off("blockepoch", options.pop("blockepoch", "off"))
    overflow = _on_off("overflow", options.pop("overflow", "on" if path.suffix.lower() == ".gdf" else "off"))
    blockrange = options.pop("blockrange", None)
    channels = parse_numeric_sequence(options.pop("channels", None), dtype=int)
    samples, trials = options.pop("samples", None), options.pop("trials", None)
    if options:
        raise ValueError(f"Unsupported pop_biosig options: {', '.join(options)}")
    if lengths is not None:
        edf_bdf._warn_header_length(path, lengths)
    if native is None:
        biosig, header = opened or _read_header(path)
    else:
        header = native.header
    kind = header["TYPE"]
    rate = float(header["Samplingrate"])
    points = int(header["NumberOfSamples"])
    if kind == "GDF" and (not overflow or uncalibrated):
        raise ValueError("The BioSig Python binding reads GDF with overflow detection and physical calibration.")
    first, last = 0, points
    if blockrange is not None:
        start, stop = _blockrange_values(blockrange)
        first, last = round(start * rate), min(round(stop * rate), points)
        if first >= last:
            raise ValueError("blockrange contains no samples within the recording")
    if samples is not None and not blockepoch:
        start, stop = _inclusive_bounds(samples, "samples")
        if stop > last - first:
            raise ValueError("samples exceeds the recording or the selected blockrange")
        first, last = first + start - 1, first + stop
        samples = None
    data = native.data[:, first:last] if native is not None else biosig.data(str(path))[first:last].T
    signal_channels = [ch for ch in header["CHANNEL"] if ch["Label"].strip() != f"{kind} Annotations"]
    labels = [ch["Label"].strip() for ch in signal_channels]
    status_index = labels.index(_STATUS_LABEL) if kind == "BDF" and _STATUS_LABEL in labels else None
    data_channels = [ch for index, ch in enumerate(signal_channels) if index != status_index]
    if len(data_channels) != data.shape[0]:
        raise ValueError("BioSig signal channel count differs from its header")
    if uncalibrated:
        limits = _calibration_limits(path, data_channels, len(header["CHANNEL"]))
        data = _digital_samples(data, limits)
    if channels and any(index < 1 or index > len(labels) for index in channels):
        raise ValueError("channels must be 1-based indices into the recording")
    selected = [index - 1 for index in channels] if channels else list(range(len(labels)))
    discontinuous = bool(header.get("discontinuous"))
    events = []
    if import_annotations and native is not None:
        for event in native.annotations:
            latency = event["latency"] - first
            if 1 <= latency < last - first + 1:
                events.append(
                    {**event, "latency": latency, "duration": min(event["duration"], last - first + 1 - latency)}
                )
    elif import_annotations and (kind != "GDF" or import_events):
        for event in header.get("EVENT", []):
            if discontinuous and int(event["TYP"], 16) == _EPOCH_START:
                continue
            index = round(event["POS"] * rate)
            if first <= index < last and (status_index is None or "TimeStamp" in event):
                events.append(
                    {
                        "type": event.get("Description") or int(event["TYP"], 16),
                        "latency": index - first + 1,
                        "duration": min(event.get("DUR", 0) * rate, last - index),
                    }
                )
    if status_index is not None:
        keep_status = not remove_event_channel and status_index in selected
        if import_events or keep_status:
            if native is not None and native.status_words is not None:
                words = native.status_words.ravel().astype(np.int64)
                status, triggers = _status_window(
                    words, first, last, points / words.size, event_mode, 0, int(words[0]) & 0xFFFFFF
                )
            else:
                status, triggers = _bdf_status(path, first, last, rate, event_mode)
            if import_events:
                events = sorted([*triggers, *events], key=lambda event: event["latency"])
            if keep_status:
                data = np.insert(data, status_index, status, axis=0)
        if not keep_status:
            selected = [index - int(index > status_index) for index in selected if index != status_index]
            labels.pop(status_index)
    elif kind in {"EDF", "BDF"} and import_events and edf_bdf._is_trigger_label(labels[-1]):
        values = data[-1]
        if native is None and not uncalibrated:
            # libbiosig can leave a nonzero residual at rest. Reapply sopen's calibration to the stored counts.
            limits = _calibration_limits(path, data_channels[-1:], len(header["CHANNEL"]))[:, 0, 0]
            digital = _digital_samples(values, limits)
            values = edf_bdf._calibrate(digital, *limits)
        values = values.astype(np.float32, copy=False)
        if edf_bdf._has_trigger_values(values):
            triggers = edf_bdf._last_channel_events(path, values)
            events = sorted([*triggers, *events], key=lambda event: event["latency"])
            labels.pop()
            data = data[:-1]
            selected = [index for index in selected if index < len(labels)]
    if discontinuous and not blockepoch:
        if native is None:
            edf_bdf.add_edfplusd_boundaries(
                path, int(header["SamplesPerRecords"]), rate, events, first=first, points=last - first
            )
        else:
            gaps = [(at - first, duration) for at, duration in native.gaps if 1 < at - first < last - first]
            edf_bdf._add_gap_boundaries(events, gaps)
    if not selected:
        raise ValueError("No signal channels remain after removing the marker channel")
    if selected != list(range(data.shape[0])):
        data = data[selected]
    data = data.astype(np.float32, copy=False)
    chanlocs, _, _ = eeg_checkchanlocs([{"labels": labels[i], "type": "EEG"} for i in selected])
    if blockepoch:
        stride = int(header["SamplesPerRecords"])
        if first % stride or last % stride:
            raise ValueError("blockepoch='on' requires a range containing whole data records")
        data = data.reshape(len(selected), -1, stride).transpose(0, 2, 1)
        for event in events:
            event["epoch"] = (event["latency"] - 1) // stride + 1
    eeg = eeg_from_data(
        data,
        srate=rate,
        setname=f"{kind} file",
        nbchan=len(selected),
        chanlocs=chanlocs,
        filename=path.name,
        filepath=str(path.parent),
        comments=f"Original file: {path}",
    )
    _replace_events(eeg, events)
    if blockepoch and events:
        eeg = eeg_checkset(eeg, "eventconsistency")
    eeg = _select_imported_data(eeg, channels=None, samples=samples, trials=trials)
    if reference:
        indices = np.asarray(reference, dtype=int)
        if np.any(indices < 1) or np.any(indices > eeg['nbchan']):
            raise ValueError(
                'pop_biosig: reference indices exceed the loaded channels. Enter 1-based indices in the selected channel list.'
            )
        eeg = pop_reref(eeg, indices, keepref='on' if len(indices) == 1 else 'off', gui=False)
    if memory_mapped:
        eeg['data'] = MemmapData.from_array(eeg['data'])
    arguments = [format_history_value(path)]
    for key, value in history_options.items():
        arguments.extend([format_history_value(key), format_history_value(value)])
    command = f"EEG = pop_biosig({', '.join(arguments)});"
    eeg["history"] = command
    return (eeg, command) if return_com else eeg


def _bdf_event_mode(value: Any) -> int:
    """Return a supported BIOSIG ``bdf2biosig_events`` mode."""
    if isinstance(value, bool):
        raise ValueError("bdfeventmode must be an integer BDF status mode")
    if isinstance(value, (int, np.integer)):
        mode = int(value)
    elif isinstance(value, (float, np.floating)) and float(value).is_integer():
        mode = int(value)
    else:
        raise ValueError("bdfeventmode must be an integer BDF status mode")
    if mode not in _SUPPORTED_BDF_EVENT_MODES:
        supported = ", ".join(str(item) for item in sorted(_SUPPORTED_BDF_EVENT_MODES))
        raise ValueError(f"bdfeventmode {mode} is not supported; supported modes are {supported}")
    return mode


def _on_off(name: str, value: Any) -> bool:
    """Return whether an EEGLAB ``on``/``off`` option is enabled."""
    if not isinstance(value, str) or value.lower() not in {"on", "off"}:
        raise ValueError(f"{name} must be 'on' or 'off'")
    return value.lower() == "on"


def _calibration_limits(path: Path, channels: list[dict], count: int) -> np.ndarray:
    # libbiosig rounds calibration fields to six significant digits in its JSON.
    # EDF and BDF store the four original limits as eight-character fields.
    with path.open("rb") as stream:
        stream.seek(256 + (16 + 80 + 8) * count)
        limits = np.frombuffer(stream.read(32 * count), dtype="S8").astype(float).reshape(4, count)
    return limits[:, [ch["ChannelNumber"] - 1 for ch in channels], None]


def _digital_samples(data: np.ndarray, limits: np.ndarray) -> np.ndarray:
    phys_min, phys_max, dig_min, dig_max = limits
    return np.rint((data - phys_min) * (dig_max - dig_min) / (phys_max - phys_min) + dig_min)


def _bdf_status(
    path: Path, first: int, last: int, rate: float, event_mode: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    opened = openbdf(path)
    head = opened["Head"]
    status_index = head["Label"].index(_STATUS_LABEL)
    record_count = int(head["NRec"])
    samples_per_record = int(head["SPR"][status_index])
    status_rate = float(head["SampleRate"][status_index])
    scale = rate / status_rate
    start_sample = int(np.floor(first / scale))
    stop_sample = int(np.ceil(last / scale))
    first_record, last_record = _status_record_span(start_sample, stop_sample, samples_per_record, record_count)
    decoded, _raw = readbdf(opened, np.arange(first_record, last_record + 1), 3)
    count = (last_record - first_record + 1) * samples_per_record
    status = np.asarray(decoded["Record"][status_index][:count], dtype=np.int64)
    origin = (first_record - 1) * samples_per_record
    anchor = _status_anchor(opened, status_index, status, origin) if event_mode == 7 else 0
    return _status_window(status, first, last, scale, event_mode, origin, anchor)


def _status_window(
    status: np.ndarray, first: int, last: int, scale: float, event_mode: int, origin: int, anchor: int
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    words = status[np.floor(np.arange(first, last) / scale).astype(int) - origin]
    events = []
    for event_type, index in _decode_bdf_status(status & 0xFFFFFF, event_mode, anchor=anchor):
        sample = round((origin + index) * scale)
        if first <= sample < last and (index or not origin):
            events.append({"type": event_type, "latency": sample - first + 1})
    return words, events


def _status_record_span(
    start_sample: int,
    stop_sample: int,
    samples_per_record: int,
    record_count: int,
) -> tuple[int, int]:
    """Return the inclusive 1-based records needed to decode a sample window."""
    first = start_sample // samples_per_record + 1
    if start_sample > 0 and start_sample % samples_per_record == 0:
        first -= 1
    last = (stop_sample - 1) // samples_per_record + 1
    return max(first, 1), min(last, record_count)


def _status_anchor(opened: dict[str, Any], status_index: int, status: np.ndarray, origin: int) -> int:
    """Return the file's first unsigned Status word for mode 7."""
    if origin == 0:
        return int(status.reshape(-1)[0]) & 0xFFFFFF if status.size else 0
    decoded, _raw = readbdf(opened, [1], 3)
    first = np.asarray(decoded["Record"][status_index], dtype=np.int64).reshape(-1)
    return int(first[0]) & 0xFFFFFF


def _decode_bdf_status(words: np.ndarray, mode: int, *, anchor: int) -> list[tuple[int, int]]:
    """Return ``(type, excerpt index)`` pairs for BIOSIG BDF modes 1-8 and 99.

    Modes 3 and 5 keep each trigger code on the edge that produced it. The
    edge index is the first sample of the new level, matching ``diff([0; t])``.
    """
    if words.size == 0:
        return []
    if mode == 1:
        groups = _mode1_groups(words)
    elif mode == 2:
        groups = _rising_groups(words & _LOWER_16)
    elif mode == 3:
        groups = _both_edge_groups(words, _LOWER_16, or_fall_bit=False)
    elif mode == 4:
        groups = _rising_groups(_trigger_values(words, _LOWER_16))
    elif mode == 5:
        groups = _both_edge_groups(words, _LOWER_8, or_fall_bit=False)
    elif mode == 6:
        groups = _rising_groups(_trigger_values(words, _LOWER_8))
    elif mode == 7:
        groups = _bit_groups(words, anchor=anchor, falling=True)
    elif mode == 8:
        groups = _bit_groups(words, anchor=0, falling=False)
    elif mode == 99:
        groups = _both_edge_groups_from_values(words & _LOWER_16, or_fall_bit=True)
    return _sorted_events(groups)


def _mode1_groups(words: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    epoch = words & _EPOCH_BIT
    lower = words & _LOWER_16
    epoch_changes = _changes(epoch)
    label_changes = _changes(lower)
    epoch_rises = np.flatnonzero(epoch_changes > 0)
    label_rises = np.flatnonzero(label_changes > 0)
    epoch_falls = np.flatnonzero(epoch_changes < 0)
    label_falls = np.flatnonzero(label_changes < 0)
    previous = np.r_[np.int64(0), lower[:-1]]
    return [
        (epoch_rises, np.full(epoch_rises.size, _EPOCH_START, dtype=np.int64)),
        (label_rises, lower[label_rises] & _LOWER_8),
        (epoch_falls, np.full(epoch_falls.size, _EPOCH_END, dtype=np.int64)),
        (label_falls, (previous[label_falls] & _LOWER_8) | _FALL_BIT),
    ]


def _trigger_values(words: np.ndarray, mask: int) -> np.ndarray:
    values = (words & mask).copy()
    values[(words & _EPOCH_BIT) != 0] = 0
    return values


def _both_edge_groups(words: np.ndarray, mask: int, *, or_fall_bit: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    return _both_edge_groups_from_values(_trigger_values(words, mask), or_fall_bit=or_fall_bit)


def _both_edge_groups_from_values(values: np.ndarray, *, or_fall_bit: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    """Pair each edge with its code.

    ``or_fall_bit`` combines the previous code with the falling-edge flag by
    bitwise or. Otherwise the flag is added, matching BIOSIG modes 3 and 5.
    """
    changes = _changes(values)
    rises = np.flatnonzero(changes > 0)
    falls = np.flatnonzero(changes < 0)
    previous = np.r_[np.int64(0), values[:-1]]
    fall_types = previous[falls] | _FALL_BIT if or_fall_bit else previous[falls] + _FALL_BIT
    return [(rises, values[rises]), (falls, fall_types)]


def _rising_groups(values: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    rises = np.flatnonzero(_changes(values) > 0)
    return [(rises, values[rises])]


def _bit_groups(words: np.ndarray, *, anchor: int, falling: bool) -> list[tuple[np.ndarray, np.ndarray]]:
    groups = []
    for bit_number in range(1, 17):
        mask = np.int64(1 << (bit_number - 1))
        bit = ((words & mask) != 0).astype(np.int64)
        if falling:
            anchor_bit = int((np.int64(anchor) & mask) != 0)
            bit = (bit != anchor_bit).astype(np.int64)
        changes = _changes(bit)
        rises = np.flatnonzero(changes > 0)
        groups.append((rises, np.full(rises.size, bit_number, dtype=np.int64)))
        if falling:
            falls = np.flatnonzero(changes < 0)
            groups.append((falls, np.full(falls.size, bit_number + _FALL_BIT, dtype=np.int64)))
    return groups


def _changes(values: np.ndarray) -> np.ndarray:
    return np.diff(np.r_[np.int64(0), np.asarray(values, dtype=np.int64)])


def _sorted_events(groups: list[tuple[np.ndarray, np.ndarray]]) -> list[tuple[int, int]]:
    positions = np.concatenate([np.asarray(pos, dtype=np.int64) for pos, _types in groups])
    types = np.concatenate([np.asarray(event_types, dtype=np.int64) for _pos, event_types in groups])
    if positions.size == 0:
        return []
    order = np.argsort(positions, kind="mergesort")
    return [(int(types[index]), int(positions[index])) for index in order]


def _replace_events(eeg: dict[str, Any], events: list[dict[str, Any]]) -> None:
    """Replace dataset events and give each new event a 0-based urevent index."""
    urevents = [dict(event) for event in events]
    linked = []
    for index, event in enumerate(events):
        record = dict(event)
        record["urevent"] = index
        linked.append(record)
    eeg["event"] = linked
    eeg["urevent"] = urevents


def _read_header(path: Path) -> tuple[Any, dict[str, Any]]:
    """Return the BioSig module and the header of a recording."""
    biosig = import_optional_dependency("biosig", feature="pop_biosig")
    return biosig, _parse_header(biosig.jsonheader(path.as_posix(), "utf-8"), path)


def _parse_header(text: str, path: Path) -> dict[str, Any]:
    """Parse libbiosig's JSON header without its CHANNEL array, and read the channel labels from the file.

    libbiosig writes the channel fields into this JSON without escaping them, and its Windows build ends each
    Transducer at the next NUL in memory, which can hold an earlier header. The text before the CHANNEL array
    and the EVENT array after it are written from the recording itself.
    """
    channels = text.index(_CHANNEL_ARRAY)
    events = text.rfind(_EVENT_ARRAY)
    # Each channel ends with its PhysicalUnit, so an EVENT array that comes before the last one was read from memory.
    tail = text[events:] if events > text.rfind('"PhysicalUnit"') else '"CHANNEL"\t: []\n}'
    header = json.loads(text[:channels] + tail, strict=False)
    count = int(header["NumberOfChannels"])
    with path.open("rb") as stream:
        # EDF, BDF and GDF store one 16-byte label per channel after their 256-byte fixed header.
        # GDF writers pad it with NUL bytes, where libbiosig ends the string.
        fixed = stream.read(256)
        fields = [stream.read(_LABEL_BYTES).split(b"\0", 1)[0] for _ in range(count)]
    header["discontinuous"] = header["TYPE"] in {"EDF", "BDF"} and fixed[192:197] in {b"EDF+D", b"BDF+D"}
    header["CHANNEL"] = [
        {"ChannelNumber": index + 1, "Label": field.decode("utf-8", "replace").strip()}
        for index, field in enumerate(fields)
    ]
    return header


def pop_biosig_dialog_spec(gdf: bool = False, *, duration: float | None = None) -> DialogSpec:
    """Return BIOSIG import selections supported by the Python readers."""
    domain = f" [0 {duration:g}]" if duration is not None else ""
    controls = []
    for label, tag, default in [
        ('Channel list (default all):', 'channels', ''),
        (f'Data range (in seconds) to read (default all{domain})', 'blockrange', ''),
        ('Reference chan(s) indices - recommended for BIOSEMI', 'ref', ''),
        ('Event mode import (see bdf2biosig_events function help)', 'bdfeventmode', '4'),
    ]:
        controls.extend([ControlSpec('text', label), ControlSpec('edit', tag=tag, value=default)])
    for label, tag, default in [
        ('Extract event from marker channel', 'importevent', True),
        ('Force continuous data when data is stored in blocks', 'blockepoch', True),
        ('Import uncalibrated data', 'uncalibrated', False),
        ('Import EDF+ annotations', 'importannot', True),
    ]:
        controls.append(
            ControlSpec('checkbox', label, tag=tag, value=default, enabled=not (gdf and tag == 'uncalibrated'))
        )
    return DialogSpec(
        title='Load data using BIOSIG -- pop_biosig()',
        function_name='pop_biosig',
        layout='supergui',
        help_text='pop_biosig',
        eeglab_source='functions/popfunc/pop_biosig.m',
        geometry=(*[[3, 1]] * 4, 1, 1, 1, 1),
        controls=tuple(controls),
        known_differences=('The Python binding reads into memory and does not use mexSLOAD.',),
    )
