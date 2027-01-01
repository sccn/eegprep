"""EEGLAB-style event-value editor."""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.vararg2str import vararg2str
from eegprep.functions.miscfunc.matlab_inputs import cell_items, is_cell
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._event_utils import event_field_names, events_as_list, normalize_one_based_indices
from eegprep.functions.popfunc._pop_utils import format_history_value, is_empty_value as _is_empty
from eegprep.functions.popfunc.eeg_lat2point import eeg_lat2point
from eegprep.functions.popfunc.eeg_point2lat import eeg_point2lat


def pop_editeventvals(
    EEG: dict[str, Any],
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
):
    """Edit individual ``EEG.event`` values.

    This supports EEGLAB's command-line actions: ``changefield``, ``delete``,
    ``insert``/``append``/``add``, and ``sort``. Event indices are 1-based.
    Supply insertion values in event field order, with times in seconds
    or milliseconds when events have an epoch field.
    """
    if not isinstance(EEG, dict):
        raise ValueError("pop_editeventvals: EEG must be a dataset dictionary")
    options = _ordered_options(EEG, args, kwargs)
    if gui is None:
        gui = not options
    if gui:
        result = _run_gui(EEG, renderer=renderer)
        if result is None:
            return (EEG, "") if return_com else EEG
        options = result
    output = _apply_options(EEG, options)
    command = _history_command(options)
    return (output, command) if return_com else output


def pop_editeventvals_dialog_spec(EEG: dict[str, Any]) -> DialogSpec:
    """Return the EEGLAB-like ``pop_editeventvals`` dialog spec."""
    events = events_as_list(EEG.get("event"))
    fields = event_field_names(events)
    current = events[0] if events else {}
    field_tags = {field: f"field_{field}" for field in fields}
    field_displays = [
        {
            **{field_tags[field]: _display_event_value(EEG, event, field) for field in fields},
            "original": _original_text(event, number),
        }
        for number, event in enumerate(events, start=1)
    ]
    structure_ops: list[tuple[str, int]] = []
    nav_enabled = len(events) > 1
    _nav_base = {
        "eventnum_tag": "eventnum",
        "max_index": len(events),
        "field_displays": field_displays,
        "structure_ops": structure_ops,
    }

    def _structure(action: str) -> CallbackSpec:
        return CallbackSpec(
            "edit_event_structure",
            params={**_nav_base, "action": action, "button": f"{action}_button"},
        )

    def _nav(tag: str, delta: int) -> CallbackSpec | None:
        if not nav_enabled:
            return None
        return CallbackSpec(name="navigate_event", params={**_nav_base, "delta": delta, "source": tag})

    eventnum_callback = (
        CallbackSpec(name="navigate_event", params={**_nav_base, "delta": 0, "source": "eventnum"}) if events else None
    )

    controls: list[ControlSpec] = [
        ControlSpec("text", f"Edit event field values (currently {len(events)} events)", font_weight="bold"),
        ControlSpec(
            "pushbutton",
            "Delete event",
            tag="delete_button",
            enabled=bool(events),
            callback=_structure("delete") if events else None,
        ),
    ]
    geometry: list[tuple[float, ...]] = [(2, 0.5)]
    for field in fields:
        label = _display_field_label(EEG, field)
        controls.extend(
            [
                ControlSpec("spacer"),
                ControlSpec(
                    "pushbutton",
                    _field_button_text(EEG, field),
                    tag=f"desc_{field}",
                    callback=CallbackSpec(
                        "show_message",
                        params={
                            "button": f"desc_{field}",
                            "title": field,
                            "message": f"{label}. This is the {field} field.",
                        },
                    ),
                ),
                ControlSpec("edit", tag=field_tags[field], value=_display_event_value(EEG, current, field)),
                ControlSpec("spacer"),
            ]
        )
        geometry.append((1, 1, 1, 1))
    controls.extend(
        [
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("text", "Event Num", font_weight="bold"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec(
                "pushbutton",
                "Insert event",
                tag="insert_button",
                tooltip="Insert event before the current event",
                enabled=bool(events),
                callback=_structure("insert") if events else None,
            ),
            ControlSpec("pushbutton", "<<", tag="back10", enabled=nav_enabled, callback=_nav("back10", -10)),
            ControlSpec("pushbutton", "<", tag="back1", enabled=nav_enabled, callback=_nav("back1", -1)),
            ControlSpec("edit", tag="eventnum", value="1", callback=eventnum_callback),
            ControlSpec("pushbutton", ">", tag="next1", enabled=nav_enabled, callback=_nav("next1", 1)),
            ControlSpec("pushbutton", ">>", tag="next10", enabled=nav_enabled, callback=_nav("next10", 10)),
            ControlSpec(
                "pushbutton",
                "Append event",
                tag="append_button",
                tooltip="Append event after the current event",
                enabled=bool(events),
                callback=_structure("append") if events else None,
            ),
            ControlSpec("spacer"),
            ControlSpec(
                "text",
                field_displays[0]["original"] if events else " ",
                tag="original",
                tooltip="Original index of the event (in EEG.urevent table)",
            ),
            ControlSpec("spacer"),
        ]
    )
    geometry.extend(
        [
            (1,),
            (1.2, 0.6, 0.6, 1, 0.6, 0.6, 1.2),
            (1.2, 0.6, 0.6, 1, 0.6, 0.6, 1.2),
            (2, 1, 2),
        ]
    )
    return DialogSpec(
        title="Edit event values -- pop_editeventvals()",
        function_name="pop_editeventvals",
        eeglab_source="functions/popfunc/pop_editeventvals.m",
        layout="supergui",
        help_text="pophelp('pop_editeventvals')",
        geometry=tuple(geometry),
        controls=tuple(controls),
        known_differences=(
            "Event numbers outside the dataset, including 999, jump to the last event. Field buttons show the field description. Sort is command-line only and keeps other edits.",
            "After Delete, Insert or Append, the 'originally N' line keeps the text each event had when the dialog "
            "opened; EEGLAB works it out again from the event's new position.",
        ),
    )


def _run_gui(EEG: dict[str, Any], *, renderer: Any | None = None) -> list[tuple[str, Any]] | None:
    events = events_as_list(EEG.get("event"))
    if not events:
        raise ValueError("Getevent: cannot deal with empty event structure")
    fields = event_field_names(events)
    spec = pop_editeventvals_dialog_spec(EEG)
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    if "field_displays" in result or "structure_ops" in result:
        displays = result.get("field_displays") or []
        structure_ops = list(result.get("structure_ops") or [])
    else:
        displays = _indexed_field_displays(spec, "navigate_event")
        structure_ops = _structure_operations(spec)
    limit = len(displays) if displays else len(events)
    try:
        event_index = int(float(result.get("eventnum") or 1))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "pop_editeventvals: the event number must be an integer from 1 to "
            f"{limit}. Type an event number in that range and press Enter."
        ) from exc
    if event_index < 1 or event_index > limit:
        raise ValueError(
            f"pop_editeventvals: event number {event_index} is outside 1 to {limit}. "
            "Type an event number in that range and press Enter."
        )
    projected = _events_after_structure(events, structure_ops)
    options: list[tuple[str, Any]] = list(structure_ops)
    for index, event in enumerate(projected, start=1):
        source = result if index == event_index else _display_row(displays, index)
        if source is None:
            continue
        for field in fields:
            value = _parse_gui_value(source.get(f"field_{field}"))
            if value != _display_event_value(EEG, event, field):
                options.append(("changefield", [index, field, value]))
    return options


def _structure_operations(spec: DialogSpec) -> list[tuple[str, int]]:
    for control in spec.controls:
        callback = control.callback
        if callback is not None and callback.name == "edit_event_structure":
            return list(callback.params.get("structure_ops") or [])
    return []


def _short_number(value: Any) -> int | float:
    number = float(value)
    if number.is_integer():
        return int(number)
    return float(format(number, ".5g"))


def _indexed_field_displays(spec: DialogSpec, callback_name: str) -> Any:
    for control in spec.controls:
        callback = control.callback
        if callback is not None and callback.name == callback_name:
            return callback.params.get("field_displays")
    return None


def _display_row(displays: Any, index: int) -> Mapping[str, Any] | None:
    if not displays or index < 1 or index > len(displays):
        return None
    row = displays[index - 1]
    return row if isinstance(row, Mapping) else None


def _events_after_structure(events: list[dict[str, Any]], structure_ops: list[tuple[str, Any]]) -> list[dict[str, Any]]:
    projected = [dict(event) for event in events]
    for key, value in structure_ops:
        action = str(key).lower()
        if action == "delete":
            for event_index in sorted(
                normalize_one_based_indices(value, len(projected), label="event index"), reverse=True
            ):
                projected.pop(event_index)
        elif action in {"insert", "append", "add"}:
            event_index, new_event = _insert_args(projected, value)
            if action == "append":
                event_index += 1
            projected.insert(max(0, min(event_index, len(projected))), new_event)
    return projected


def _apply_options(EEG: dict[str, Any], options: list[tuple[str, Any]]) -> dict[str, Any]:
    output = deepcopy(EEG)
    events = events_as_list(output.get("event"))
    if not events:
        raise ValueError("Getevent: cannot deal with empty event structure")
    for key, value in options:
        action = str(key).lower()
        if action in {"changefield", "assign"}:
            event_index, field, edit_value = _change_args(value)
            _change_field(output, events, event_index, str(field), edit_value)
        elif action == "delete":
            for event_index in sorted(
                normalize_one_based_indices(value, len(events), label="event index"), reverse=True
            ):
                events.pop(event_index)
        elif action in {"insert", "append", "add"}:
            event_index, new_event = _insert_args(events, value)
            if action == "append":
                event_index += 1
            insert_position = max(0, min(event_index, len(events)))
            if isinstance(value, list) and len(value) > 1 and "epoch" in new_event and insert_position < len(events):
                new_event["epoch"] = events[insert_position].get("epoch", "")
            events.insert(insert_position, new_event)
            _allocate_inserted_urevent(output, events, insert_position)
        elif action == "sort":
            events = _sort_events(events, value)
        else:
            raise ValueError(f"Unsupported pop_editeventvals action: {key}")
    output["event"] = events
    output["saved"] = "no"
    return eeg_checkset(output, "eventconsistency")


def _change_field(
    output: dict[str, Any], events: list[dict[str, Any]], event_index: int, field: str, value: Any
) -> None:
    index = normalize_one_based_indices(event_index, len(events), label="event index")[0]
    converted = _internal_event_value(output, events[index], field, value)
    events[index][field] = converted
    urevents = events_as_list(output.get("urevent"))
    urevent = events[index].get("urevent")
    if not _is_empty(urevent):
        urindex = int(urevent)
        if 0 <= urindex < len(urevents):
            # EEGLAB scales duration again when writing the linked record.
            if field == "duration":
                converted = _internal_event_value(output, events[index], field, converted)
            urevents[urindex][field] = converted
            output["urevent"] = urevents


def _internal_event_value(output: dict[str, Any], event: dict[str, Any], field: str, value: Any) -> Any:
    if field == "latency" and not _is_empty(value):
        if "epoch" in event:
            newlat, _ = eeg_lat2point(
                float(value),
                event.get("epoch", 1),
                float(output.get("srate", 1)),
                [float(output.get("xmin", 0)) * 1000, float(output.get("xmax", 0)) * 1000],
                1e-3,
            )
            return float(newlat.item())
        return (float(value) - float(output.get("xmin", 0))) * float(output.get("srate", 1)) + 1
    if field == "duration" and not _is_empty(value):
        seconds = float(value) / 1000 if "epoch" in event else float(value)
        return seconds * float(output.get("srate", 1))
    return value


def _display_event_value(EEG: dict[str, Any], event: dict[str, Any], field: str) -> Any:
    value = event.get(field, "")
    if _is_empty(value):
        return ""
    if field == "latency":
        if "epoch" in event:
            latency_ms = eeg_point2lat(
                float(value),
                event.get("epoch", 1),
                float(EEG.get("srate", 1)),
                [float(EEG.get("xmin", 0)) * 1000, float(EEG.get("xmax", 0)) * 1000],
                1e-3,
            ).item()
            return _short_number(latency_ms)
        return _short_number((float(value) - 1) / float(EEG.get("srate", 1)) + float(EEG.get("xmin", 0)))
    if field == "duration":
        seconds = float(value) / float(EEG.get("srate", 1))
        return _short_number(seconds * 1000 if "epoch" in event else seconds)
    return value


def _field_button_text(EEG: dict[str, Any], field: str) -> str:
    # pop_editeventvals.m lines 524-531; supergui then writes it with a capital first letter
    if field in {"latency", "duration"}:
        return f"{field} (ms)" if int(EEG.get("trials", 1) or 1) > 1 else f"{field} (sec)"
    return field


def _original_text(event: Mapping[str, Any], number: int) -> str:
    # pop_editeventvals.m lines 199-204: the urevent index when it is not the event number;
    # memory keeps urevent 0-based (pop_loadset.py)
    urevent = event.get("urevent")
    if isinstance(urevent, (int, float, np.integer, np.floating)) and np.isfinite(urevent) and urevent + 1 != number:
        return f"originally {int(urevent) + 1}"
    return " "


def _display_field_label(EEG: dict[str, Any], field: str) -> str:
    if field == "latency":
        return "Latency (ms)" if int(EEG.get("trials", 1) or 1) > 1 else "Latency (sec)"
    if field == "duration":
        return "Duration (ms)" if int(EEG.get("trials", 1) or 1) > 1 else "Duration (sec)"
    return field.capitalize()


def _ordered_options(EEG: dict[str, Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[tuple[str, Any]]:
    if len(args) % 2:
        raise ValueError("pop_editeventvals arguments must be key/value pairs")
    options = [(str(args[index]), args[index + 1]) for index in range(0, len(args), 2)]
    options.extend((str(key), value) for key, value in kwargs.items())
    fields = None
    expanded = []
    for key, value in options:
        if key.lower() not in {"append", "insert", "add"}:
            expanded.append((key, value))
            continue
        if is_cell(value):
            value = cell_items(value)
        if not isinstance(value, (list, tuple)) or len(value) < 2:
            expanded.append((key, value))
            continue
        if fields is None:
            fields = event_field_names(EEG.get("event"), include_urevent=True)
        position = int(value[0])
        expanded.append((key, [position] + [np.array([]) for _ in fields[1:]]))
        # Replayed history already has a blank insertion followed by field edits.
        if len(value) == len(fields) and all(_is_empty(item) for item in value[1:]):
            continue
        target = position + (key.lower() == "append")
        for field, item in zip(fields, value[1:]):
            if field != "urevent":
                expanded.append(("changefield", [target, field, item]))
    return expanded


def _change_args(value: Any) -> tuple[int, str, Any]:
    if is_cell(value):
        value = cell_items(value)
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError("changefield requires [event_index, field, value]")
    return int(value[0]), str(value[1]), value[2]


def _insert_args(events: list[dict[str, Any]], value: Any) -> tuple[int, dict[str, Any]]:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return int(value) - 1, _empty_event_like(events)
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("insert/append requires an event index")
    return int(value[0]) - 1, _empty_event_like(events)


def _empty_event_like(events: list[dict[str, Any]]) -> dict[str, Any]:
    fields = event_field_names(events, include_urevent=True)
    return {field: "" for field in fields}


def _sort_events(events: list[dict[str, Any]], value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("sort requires at least a field name")
    field1 = str(value[0])
    dir1 = int(value[1]) if len(value) > 1 and value[1] not in {None, ""} else 0
    field2 = str(value[2]) if len(value) > 2 and value[2] not in {None, ""} else ""
    dir2 = int(value[3]) if len(value) > 3 and value[3] not in {None, ""} else 0
    sorted_events = events
    if field2:
        sorted_events = sorted(sorted_events, key=lambda event: _sort_value(event.get(field2)), reverse=bool(dir2))
    return sorted(sorted_events, key=lambda event: _sort_value(event.get(field1)), reverse=bool(dir1))


def _sort_value(value: Any) -> Any:
    if _is_empty(value):
        return np.inf
    return value


def _allocate_inserted_urevent(output: dict[str, Any], events: list[dict[str, Any]], insert_position: int) -> None:
    if not any("urevent" in event for event in events):
        return
    urevents = events_as_list(output.get("urevent"))
    inserted = events[insert_position]
    inserted["urevent"] = len(urevents)
    urevent = {field: deepcopy(value) for field, value in inserted.items() if field != "urevent"}
    urevents.append(urevent)
    output["urevent"] = urevents


def _parse_gui_value(value: Any) -> Any:
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        numeric = float(text)
    except ValueError:
        return text
    return int(numeric) if numeric.is_integer() else numeric


def _history_command(options: list[tuple[str, Any]]) -> str:
    if not options:
        return ""
    if any(
        key.lower() in {"insert", "append", "add"} and isinstance(value, list) and len(value) > 1
        for key, value in options
    ):
        arguments = vararg2str([item for option in options for item in option])
        return f"EEG = pop_editeventvals(EEG, {arguments});"
    pieces = []
    for key, value in options:
        pieces.append(format_history_value(str(key)))
        pieces.append(format_history_value(value, cell_for_sequence="any_strings"))
    return f"EEG = pop_editeventvals(EEG, {', '.join(pieces)});"


__all__ = ["pop_editeventvals", "pop_editeventvals_dialog_spec"]
