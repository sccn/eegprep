"""Import event information into an EEGPrep EEG dataset."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
import logging
import math
from numbers import Real
from os.path import isfile
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import fmin

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset, strict_mode
from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.functions.popfunc._file_io import _coerce_value, events_to_records, read_table_records
from eegprep.functions.popfunc._pop_utils import (
    format_history_value,
    parse_key_value_args,
    parse_text_tokens,
    parse_numeric_sequence,
    resolve_array_expression,
)


logger = logging.getLogger(__name__)


def pop_importevent(
    EEG: dict[str, Any],
    *args: Any,
    return_com: bool = False,
    gui: bool | None = None,
    renderer: Any = None,
    workspace: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any] | tuple[dict[str, Any], str]:
    """Import events from a text table or record array.

    Event latencies are converted to 1-based sample positions. Existing events
    are appended by default, matching EEGLAB; pass ``append='no'`` to replace
    them. ``indices`` contains EEGLAB-facing 1-based event indices to update.
    The GUI looks up array names in ``workspace``.
    """
    event_expression = None
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    if gui is True or (gui is None and not options):
        result = inputgui(
            pop_importevent_dialog_spec(EEG, workspace=workspace), initial_values=options, renderer=renderer
        )
        if result is None:
            return (EEG, "") if return_com else EEG
        options, event_expression = _gui_options(result, workspace)
    event_source = options.get("event", options.get("filename"))
    if event_source is None:
        raise ValueError("pop_importevent requires an event file or event records")
    old_events = events_to_records(EEG.get("event"))
    events = _import_event_records(event_source, old_events, float(EEG.get("srate", 1) or 1), options)

    out = deepcopy(EEG)
    out["event"] = events
    out["saved"] = "no"
    with strict_mode(False):
        out = eeg_checkset(out, "eventconsistency")
    out["event"], out["urevent"] = _rebuild_urevents(events_to_records(out["event"]))
    with strict_mode(False):
        out = eeg_checkset(out)
    command = _history_command(event_source, options, event_expression)
    out["history"] = _append_history(out.get("history", ""), command)
    return (out, command) if return_com else out


def _gui_options(
    result: dict[str, Any], workspace: Mapping[str, Any] | None = None
) -> tuple[dict[str, Any], str | None]:
    options = {key: value for key, value in result.items() if value != ""}
    options['append'] = 'yes' if result['append'] else 'no'
    options['optimalign'] = 'on' if result['optimalign'] else 'off'
    options['indices'] = parse_numeric_sequence(result.get('indices', ''), dtype=int)
    options['skipline'] = int(result['skipline'])
    options['timeunit'] = float(result['timeunit'])
    options['align'] = float(result['align'])
    source = str(result.get('event', '')).strip()
    if not source:
        return options, None
    options['event'], event_expression = _resolve_gui_event(source, workspace)
    return options, event_expression


def _resolve_gui_event(source: str, workspace: Mapping[str, Any] | None) -> tuple[Any, str | None]:
    if isfile(source) or not (
        (workspace is not None and source.isidentifier()) or source.startswith(("[", "(", "{", "np."))
    ):
        return source, None
    try:
        value, expression = resolve_array_expression(source, workspace)
    except KeyError as exc:
        raise ValueError(f"pop_importevent: no file or console variable named {source!r} was found.") from exc
    except (SyntaxError, ValueError, TypeError) as exc:
        raise ValueError(
            "pop_importevent: enter a console array name, an event literal, or a supported NumPy constructor "
            "such as np.array([[1, 0.25], [2, 0.5]])."
        ) from exc
    if isinstance(value, np.ndarray):
        if value.ndim not in (1, 2) or value.dtype.kind == "c":
            raise ValueError("pop_importevent: event array must have one or two dimensions and non-complex values.")
    elif not isinstance(value, (list, tuple, dict, str, Path)):
        raise ValueError("pop_importevent: event input must be an array, a sequence of event rows, or a dict.")
    return value, expression


def _validate_dialog_values(
    EEG: dict[str, Any], values: dict[str, Any], workspace: Mapping[str, Any] | None = None
) -> None:
    options, _ = _gui_options(values, workspace)
    event_source = options.get("event")
    if event_source is None:
        raise ValueError("pop_importevent: select an event file or enter an array")
    try:
        _import_event_records(event_source, EEG.get("event"), float(EEG.get("srate", 1) or 1), options)
    except UnicodeDecodeError as exc:
        raise ValueError(
            f"pop_importevent: {event_source} is not UTF-8 text. Select a text event table or load binary "
            "files (.mat, .npy) into a console variable first."
        ) from exc
    except OSError as exc:
        raise ValueError(f"pop_importevent: cannot read {event_source}: {exc}") from exc


def _import_event_records(
    event_source: Any,
    oldevent: Any,
    srate: float,
    options: dict[str, Any],
) -> list[dict[str, Any]]:
    fields = _fields(options.get("fields"))
    records = _load_records(event_source, fields, options)
    if any(
        key.lower() in {'latency', 'type'} and key != key.lower() and key.lower() not in record
        for record in records
        for key in record
    ):
        raise ValueError(
            "pop_importevent: the reserved fields latency and type must be lowercase. List the fields "
            "in file column order, for example 'latency type position', and skip the header line."
        )
    old_events = events_to_records(oldevent)
    indices = _event_indices(options.get("indices"), len(old_events))
    append = _is_on(options.get("append", "yes")) or bool(indices)
    latency_present = any("latency" in record for record in records)
    if not latency_present and any("latency" in event for event in old_events):
        append = False

    align = _align_value(options)
    if not math.isnan(align):
        _validate_alignment(align, old_events, len(records))
        if append:
            logger.warning("importevent: alignment and append were both requested; applying EEGLAB behavior")

    events, imported_indices = _merge_records(old_events, records, append=append, indices=indices)
    if any('latency' not in event for event in events):
        raise ValueError(
            "pop_importevent: imported events need a lowercase latency field. "
            "Set fields in column order and skipline to the number of header lines."
        )
    _recompute_latencies(
        events,
        imported_indices,
        old_events,
        srate=float(srate),
        timeunit=_timeunit(options),
        align=align,
        optimalign=_is_on(options.get("optimalign", "on")),
        optimoffset=_is_on(options.get("optimoffset", "off")),
        optimmeas=str(options.get("optimmeas", "mean")).lower(),
    )
    return events


def _load_records(event_source: Any, fields: list[str] | None, options: dict[str, Any]) -> list[dict[str, Any]]:
    if isinstance(event_source, (str, bytes, Path)):
        return read_table_records(
            str(event_source),
            fields=fields,
            skipline=int(options.get("skipline", 0) or 0),
            delimiter=options.get("delim"),
        )
    structured = struct_records(event_source)
    if structured is not None:
        return [dict(record) for record in structured]
    coerce_strings = False
    if isinstance(event_source, np.ndarray):
        if event_source.ndim not in (1, 2):
            raise ValueError("pop_importevent: event array must have one or two dimensions.")
        if (
            event_source.dtype == object
            and event_source.size
            and all(isinstance(item, dict) for item in event_source.ravel(order="F"))
        ):
            return [dict(item) for item in event_source.ravel(order="F")]
        coerce_strings = event_source.dtype.kind in {"U", "S"}
        event_source = event_source.tolist()
    if isinstance(event_source, dict):
        return [dict(event_source)]
    rows = list(event_source)
    if not rows:
        return []
    if all(isinstance(record, dict) for record in rows):
        return [dict(record) for record in rows]
    if not fields:
        raise ValueError("pop_importevent requires fields for event arrays")
    records = []
    for row in rows:
        if isinstance(row, dict):
            raise ValueError("pop_importevent: cannot mix event dicts and row sequences.")
        if isinstance(row, (list, tuple, np.ndarray)):
            values = row.tolist() if isinstance(row, np.ndarray) else list(row)
            if any(isinstance(item, (list, tuple, np.ndarray, dict)) for item in values):
                raise ValueError("pop_importevent: event input must have one or two dimensions.")
        else:
            values = [row]
        if coerce_strings:
            values = [_coerce_value(str(item)) if isinstance(item, (str, bytes)) else item for item in values]
        if len(values) != len(fields):
            raise ValueError("All event rows must have the same number of values as fields")
        records.append(dict(zip(fields, values)))
    return records


def _event_indices(value: Any, count: int) -> list[int]:
    if value is None:
        return []
    values = np.asarray(value).ravel().tolist()
    indices = []
    for item in values:
        index = int(item)
        if index < 1 or index > count:
            raise ValueError("event indices must be 1-based and within EEG.event")
        indices.append(index - 1)
    return indices


def _merge_records(
    old_events: list[dict[str, Any]],
    records: list[dict[str, Any]],
    *,
    append: bool,
    indices: list[int],
) -> tuple[list[dict[str, Any]], list[int]]:
    if indices:
        if len(indices) != len(records):
            raise ValueError("The number of event rows must match the number of indices")
        events = deepcopy(old_events)
        for event_index, record in zip(indices, records):
            events[event_index].update(deepcopy(record))
        return events, indices
    if append:
        events = deepcopy(old_events) + deepcopy(records)
        return events, list(range(len(old_events), len(events)))
    if old_events and len(records) == len(old_events):
        events = deepcopy(old_events)
        for event, record in zip(events, records):
            event.update(deepcopy(record))
        return events, list(range(len(events)))
    return deepcopy(records), list(range(len(records)))


def _recompute_latencies(
    events: list[dict[str, Any]],
    indices: list[int],
    old_events: list[dict[str, Any]],
    *,
    srate: float,
    timeunit: float,
    align: float,
    optimalign: bool,
    optimoffset: bool,
    optimmeas: str,
) -> None:
    if not indices or not any("latency" in events[index] for index in indices):
        if any("duration" in events[index] for index in indices):
            raise ValueError("A duration field cannot be defined without a latency field")
        return
    if optimmeas not in {"mean", "median"}:
        raise ValueError("optimmeas must be 'mean' or 'median'")

    numeric_timeunit = not math.isnan(timeunit)
    for initial_index, event_index in enumerate(indices, start=1):
        event = events[event_index]
        if "latency" not in event:
            continue
        latency = float(event["latency"])
        if numeric_timeunit:
            event["init_index"] = initial_index
            event["init_time"] = latency * timeunit
            event["latency"] = latency * srate * timeunit
            if "duration" in event:
                event["duration"] = _scale_duration(event["duration"], srate * timeunit)
        else:
            event["latency"] = latency
            if "duration" in event:
                event["duration"] = _scale_duration(event["duration"], 1.0)

    if not math.isnan(align):
        event_anchor_index = 0 if align >= 0 else int(-align)
        imported_anchor = float(events[event_anchor_index]["latency"])
        old_anchor = float(old_events[int(align) if align >= 0 else 0]["latency"])
        for event_index in indices:
            events[event_index]["latency"] = float(events[event_index]["latency"]) - imported_anchor + old_anchor

    scale = 1.0
    offset = 0.0
    if optimalign and not math.isnan(align):
        scale, offset = _optimal_alignment(events, old_events, align, optimmeas, optimoffset)
    if not 0.99 <= scale <= 1.01:
        scale = 1.0

    if not math.isnan(align) and scale != 1.0:
        event_anchor_index = 0 if align >= 0 else int(-align)
        anchor = float(events[event_anchor_index]["latency"])
        for event_index in indices:
            latency = float(events[event_index]["latency"])
            events[event_index]["latency"] = (latency - anchor) * scale + anchor + offset
    elif numeric_timeunit:
        for event_index in indices:
            latency = float(events[event_index]["latency"])
            events[event_index]["latency"] = round((latency + 1) * 1000 * scale + offset) / 1000


def _optimal_alignment(
    events: list[dict[str, Any]],
    old_events: list[dict[str, Any]],
    align: float,
    measure: str,
    optimize_offset: bool,
) -> tuple[float, float]:
    new_latencies = np.asarray([float(event["latency"]) for event in events], dtype=float)
    old_latencies = np.asarray([float(event["latency"]) for event in old_events], dtype=float)
    new_anchor = new_latencies[0]
    old_anchor = old_latencies[int(align)] if align >= 0 else old_latencies[0]
    new_relative = new_latencies - new_anchor
    old_relative = old_latencies - old_anchor

    def objective(parameters: np.ndarray) -> float:
        scale = float(parameters[0])
        offset = float(parameters[1]) if parameters.size == 2 else 0.0
        differences = np.abs(scale * new_relative[:, np.newaxis] - old_relative[np.newaxis, :] + offset)
        nearest = differences.min(axis=0)
        return float(np.median(nearest) if measure == "median" else np.mean(nearest))

    initial = np.asarray([1.0, 0.0] if optimize_offset else [1.0])
    parameters = fmin(objective, initial, disp=False)
    parameters = fmin(objective, parameters, disp=False)
    return float(parameters[0]), float(parameters[1]) if parameters.size == 2 else 0.0


def _validate_alignment(align: float, old_events: list[dict[str, Any]], imported_count: int) -> None:
    if not old_events:
        raise ValueError("Cannot align imported events without pre-existing events")
    if any("latency" not in event for event in old_events):
        raise ValueError("Pre-existing events must have latency values for alignment")
    if align >= 0 and int(align) >= len(old_events):
        raise ValueError("align refers to a pre-existing event outside EEG.event")
    if align < 0 and int(-align) >= imported_count:
        raise ValueError("negative align refers to an imported event outside the event table")


def _align_value(options: dict[str, Any]) -> float:
    value = options.get("align", math.nan)
    align = float(value)
    if not math.isnan(align) and not align.is_integer():
        raise ValueError("align must be an integer or NaN")
    return align


def _is_on(value: Any) -> bool:
    return str(value).lower() in {"on", "yes", "true", "1"}


def _scale_duration(duration: Any, scale: float) -> Any:
    if isinstance(duration, str) and not duration.strip():
        return duration
    return float(duration) * scale


def _fields(value: Any) -> list[str] | None:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        return [str(item) for item in value.ravel()]
    if value in (None, ""):
        return None
    if isinstance(value, str):
        return [str(item) for item in parse_text_tokens(value)]
    return [str(item) for item in value]


def _timeunit(options: dict[str, Any]) -> float:
    if "timeunit" not in options:
        return 1.0
    value = options["timeunit"]
    if isinstance(value, str) and value.lower() == "nan":
        return float("nan")
    return float(value)


def _rebuild_urevents(
    events: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    normalized_events = []
    urevents = []
    for index, event in enumerate(events):
        urevent = _urevent_record(event)
        event_with_ref = dict(urevent)
        event_with_ref["urevent"] = index
        normalized_events.append(event_with_ref)
        urevents.append(urevent)
    return normalized_events, urevents


def _urevent_record(event: dict[str, Any]) -> dict[str, Any]:
    record = dict(event)
    record.pop("urevent", None)
    return record


def _history_command(event_source: Any, options: dict[str, Any], event_expression: str | None = None) -> str:
    event_value = event_expression if event_expression is not None else format_history_value(event_source)
    pieces = [format_history_value("event"), event_value]
    for key in [
        "fields",
        "append",
        "skipline",
        "timeunit",
        "delim",
        "indices",
        "align",
        "optimalign",
        "optimoffset",
        "optimmeas",
    ]:
        if key in options:
            pieces.extend(
                [format_history_value(key), format_history_value(options[key], number_formatter=_history_number)]
            )
    return f"EEG = pop_importevent(EEG, {', '.join(pieces)});"


def _history_number(value: Any) -> str:
    return "float('nan')" if isinstance(value, Real) and math.isnan(value) else format_history_value(value)


def _append_history(history: str, command: str) -> str:
    return command if not history else f"{history.rstrip()}\n{command}"


# Tooltip of pop_importevent.m (helpfields).
_FIELDS_HELP = (
    "latency field (lowercase) must be present; field 'type' and\n"
    "'duration' are also recognized keywords and it is recommended to define them"
)


def pop_importevent_dialog_spec(EEG, *, workspace: Mapping[str, Any] | None = None) -> DialogSpec:
    """Return the event-file options, with the text and widths of pop_importevent.m."""
    browse = CallbackSpec('select_file', {'button': 'browse', 'target': 'event', 'caption': 'Select a text file'})
    controls = [
        ControlSpec('text', 'Event indices', font_weight='bold'),
        ControlSpec('text', 'Append events?', font_weight='bold'),
        ControlSpec('text', 'Event file or array', horizontal_alignment='right', font_weight='bold'),
        ControlSpec('pushbutton', 'Browse', tag='browse', callback=browse),
        ControlSpec('edit', tag='indices', horizontal_alignment='center'),
        ControlSpec('checkbox', tag='append', value=False),
        ControlSpec('edit', tag='event', horizontal_alignment='left'),
        ControlSpec('spacer'),
        ControlSpec('text', 'Unchecked = overwrite'),
        ControlSpec('spacer'),
        # pop_importevent.m pads this label with 7 spaces
        ControlSpec('text', 'Input field (column) names' + ' ' * 7, font_weight='bold', tooltip=_FIELDS_HELP),
        ControlSpec('edit', tag='fields', value='', horizontal_alignment='center'),
        ControlSpec('text', 'Ex: type latency duration', tooltip=_FIELDS_HELP),
        ControlSpec('text', 'Number of file header lines', horizontal_alignment='left'),
        ControlSpec('edit', tag='skipline', value='0', horizontal_alignment='center'),
        ControlSpec('text', '(latency field required above)', tooltip=_FIELDS_HELP),
        ControlSpec('text', 'Time unit (sec)', horizontal_alignment='left'),
        ControlSpec('edit', tag='timeunit', value='1', horizontal_alignment='center'),
        ControlSpec('text', 'Ex: If ms, 1E-3; if points, NaN'),
        ControlSpec('text', 'Align event latencies to data events', horizontal_alignment='left'),
        ControlSpec(
            'edit', tag='align', value='0' if len(EEG.get('event', [])) else 'NaN', horizontal_alignment='center'
        ),
        ControlSpec('text', 'See Help'),
        ControlSpec('text', 'Auto adjust new events sampling rate', horizontal_alignment='left'),
        ControlSpec('checkbox', tag='optimalign', value=True, fit_width=False),
        ControlSpec('spacer'),
    ]
    return DialogSpec(
        title='Import event info -- pop_importevent()',
        function_name='pop_importevent',
        layout="supergui",
        help_text='pop_importevent',
        eeglab_source='functions/popfunc/pop_importevent.m',
        geometry=([1, 1.1, 1.1, 1], [1, 1, 2], [1, 1, 2], *[[1.2, 1, 1]] * 4, [1.2, 0.2, 1.8]),
        controls=tuple(controls),
        known_differences=('Array input accepts Python workspace names, event literals and NumPy constructors.',),
        validate=lambda values: _validate_dialog_values(EEG, values, workspace),
    )
