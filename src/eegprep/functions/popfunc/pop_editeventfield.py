"""EEGLAB-style event-field editor."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import re
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec, field_text
from eegprep.functions.popfunc._event_utils import (
    event_description_rows,
    event_field_names,
    events_as_list,
    normalize_event_indices,
    sort_events,
    value_sequence,
)
from eegprep.functions.popfunc._pop_utils import format_history_value, is_empty_value as _is_empty, parse_text_tokens


_RESERVED_OPTIONS = {"delold", "indices", "timeunit", "skipline", "delim", "rename"}


def pop_editeventfield(
    EEG: dict[str, Any],
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
):
    """Add, remove, rename, or update fields in ``EEG.event``.

    User-facing event indices are 1-based, matching EEGLAB. Event latencies
    passed through the ``latency`` field are interpreted as seconds by default
    and converted to EEGLAB sample latencies. Field values may be sequences,
    scalars, or paths to delimited text files; ``skipline`` and ``delim``
    control file parsing.
    """
    if not isinstance(EEG, dict):
        raise ValueError("pop_editeventfield: EEG must be a dataset dictionary")
    options = _ordered_options(args, kwargs)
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


def pop_editeventfield_dialog_spec(EEG: dict[str, Any]) -> DialogSpec:
    """Return the EEGLAB-like ``pop_editeventfield`` dialog spec."""
    fields = _dialog_fields(EEG)
    field_choices = "|".join(["No field selected", *fields])
    all_fields = event_field_names(EEG.get("event"), include_urevent=True)
    descriptions = dict(zip(all_fields, _description_list(EEG.get("eventdescription"), all_fields)))
    controls: list[ControlSpec] = [
        ControlSpec("text", "Event fields", font_weight="bold"),
        ControlSpec("text", "Description", font_weight="bold"),
        ControlSpec("text", f"File/array with {len(events_as_list(EEG.get('event')))} values", font_weight="bold"),
        ControlSpec("spacer"),
        ControlSpec("text", "Type", font_weight="bold"),
        ControlSpec("text", "Delete", font_weight="bold"),
    ]
    geometry: list[tuple[float, ...]] = [(1, 1, 1.2, 0.05, 0.3, 0.42)]
    for field in fields:
        controls.extend(
            [
                ControlSpec("text", _display_field_label(field)),
                # EEGLAB labels the button with the first stored row of the description, padding kept
                _description_button(
                    f"description_{field}",
                    descriptions[field],
                    field,
                    next(iter(event_description_rows(EEG, field)), ""),
                ),
                ControlSpec("edit", tag=f"value_{field}", value="", horizontal_alignment="left"),
                _browse_button(f"browse_{field}", f"value_{field}"),
                ControlSpec("popupmenu", "Char|Num", tag=f"type_{field}", value=_field_type_index(EEG, field)),
                ControlSpec("checkbox", tag=f"delete_{field}", value=False),
            ]
        )
        geometry.append((1, 1, 1, 0.25, 0.6, 0.32))
    controls.extend(
        [
            ControlSpec("edit", tag="newfield_name", value=""),
            _description_button("newfield_description", "", "new field"),
            ControlSpec("edit", tag="newfield_values", value="", horizontal_alignment="left"),
            _browse_button("newfield_browse", "newfield_values"),
            ControlSpec("popupmenu", "Char|Num", tag="newfield_type", value=1),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("text", "Rename field", font_weight="bold"),
            ControlSpec("popupmenu", field_choices, tag="rename_field", value=1),
            ControlSpec("text", "as", font_weight="bold"),
            ControlSpec("edit", tag="rename_as", value=""),
            ControlSpec("spacer"),
        ]
    )
    geometry.extend([(1, 1, 1, 0.25, 0.6, 0.32), (1,), (0.8, 1.4, 0.35, 1.2, 1)])
    return DialogSpec(
        title="Edit event field(s) -- pop_editeventfield()",
        function_name="pop_editeventfield",
        eeglab_source="functions/popfunc/pop_editeventfield.m",
        layout="supergui",
        help_text="pophelp('pop_editeventfield')",
        geometry=tuple(geometry),
        controls=tuple(controls),
    )


def _dialog_fields(EEG: dict[str, Any]) -> list[str]:
    # pop_editeventfield.m lines 130-133 leave urevent and epoch out of the dialog
    return [field for field in event_field_names(EEG.get("event")) if field != "epoch"]


def _description_button(tag: str, description: str, field: str, label: str | None = None) -> ControlSpec:
    return ControlSpec(
        "pushbutton",
        description.split("\n", 1)[0] if label is None else label,
        tag=tag,
        value=description,
        tooltip=description,
        callback=CallbackSpec(
            "edit_text",
            params={
                "button": tag,
                "value": description,
                "title": f"Comments on event field: {field}",
                "label": "Description",
                "label_first_line": True,
            },
        ),
    )


def _browse_button(tag: str, target: str) -> ControlSpec:
    return ControlSpec(
        "pushbutton",
        "...",
        tag=tag,
        callback=CallbackSpec(
            "select_file",
            params={"button": tag, "target": target, "caption": "Select a text file"},
        ),
    )


def _run_gui(EEG: dict[str, Any], *, renderer: Any | None = None) -> list[tuple[str, Any]] | None:
    result = inputgui(pop_editeventfield_dialog_spec(EEG), renderer=renderer)
    if result is None:
        return None
    options: list[tuple[str, Any]] = []
    fields = _dialog_fields(EEG)
    all_fields = event_field_names(EEG.get("event"), include_urevent=True)
    descriptions = dict(zip(all_fields, _description_list(EEG.get("eventdescription"), all_fields)))
    for field in fields:
        if result.get(f"delete_{field}"):
            options.append((field, []))
            continue
        value_text = str(result.get(f"value_{field}") or "").strip()
        if value_text:
            options.append((field, _parse_value_text(value_text)))
        field_type = int(result.get(f"type_{field}") or _field_type_index(EEG, field))
        if field_type != _field_type_index(EEG, field):
            options.append((f"{field}type", "Char" if field_type == 1 else "Num"))
        description = field_text(result.get(f"description_{field}", descriptions[field]))
        if description != descriptions[field]:
            options.append((f"{field}info", description))
    new_field = str(result.get("newfield_name") or "").strip()
    if new_field:
        options.append((new_field, _parse_value_text(result.get("newfield_values"))))
        options.append((f"{new_field}type", "Char" if int(result.get("newfield_type") or 1) == 1 else "Num"))
        description = field_text(result.get("newfield_description"))
        if description:
            options.append((f"{new_field}info", description))
    rename_index = int(result.get("rename_field") or 1)
    rename_as = str(result.get("rename_as") or "").strip()
    if rename_index > 1 and rename_as and rename_index - 2 < len(fields):
        options.append(("rename", f"{fields[rename_index - 2]}->{rename_as}"))
    return options


def _apply_options(EEG: dict[str, Any], options: list[tuple[str, Any]]) -> dict[str, Any]:
    output = deepcopy(EEG)
    events = events_as_list(output.get("event"))
    original_description = output.get("eventdescription")
    eventdescription = _description_list(original_description, event_field_names(events, include_urevent=True))
    description_edited = False
    option_map = {str(key).lower(): value for key, value in options}
    indices_value = option_map.get("indices")
    delold_value = str(option_map.get("delold", "no")).lower()
    if delold_value not in {"yes", "no", "on", "off", "1", "0", "true", "false"}:
        return output
    delold = delold_value in {"yes", "on", "1", "true"}
    replace_events = delold
    timeunit = float(option_map.get("timeunit", 1) or 1)
    skipline = int(option_map.get("skipline", 0) or 0)
    delim = str(option_map.get("delim", "") or "")
    srate = float(output.get("srate", 1) or 1)

    for key, value in options:
        key_text = str(key)
        lower_key = key_text.lower()
        if lower_key in {"indices", "delold", "timeunit", "skipline", "delim"}:
            continue
        if lower_key == "rename":
            _rename_field(events, str(value), eventdescription)
            description_edited = True
            urevents = events_as_list(output.get("urevent"))
            if urevents:
                _rename_field(urevents, str(value), [])
                output["urevent"] = urevents
            continue
        if lower_key.endswith("info") and lower_key != "info":
            # pop_editeventfield.m assigns eventdescription only when the field exists.
            if key_text[:-4] in event_field_names(events, include_urevent=True):
                _set_description(events, eventdescription, key_text[:-4], field_text(value))
                description_edited = True
            continue
        if _is_empty(value):
            _delete_field(events, key_text, eventdescription)
            description_edited = True
            urevents = events_as_list(output.get("urevent"))
            if urevents:
                _delete_field(urevents, key_text, [])
                output["urevent"] = urevents
            continue
        if lower_key.endswith("type") and lower_key != "type":
            _convert_field_type(events, key_text[:-4], str(value))
            continue
        if delold:
            values = _coerce_field_values(value, skipline=skipline, delim=delim)
            events = [{} for _item in values]
            indices = list(range(len(values)))
            eventdescription = [""]
            delold = False
        else:
            indices = normalize_event_indices(indices_value, len(events), allow_empty=True, allow_extend=True)
            if not indices:
                indices = list(range(len(events))) if events else []
            values = _coerce_field_values(value, skipline=skipline, delim=delim)
            if not indices:
                indices = list(range(len(values)))
            while len(events) < max(indices, default=-1) + 1:
                events.append({})
        values = value_sequence(values, len(indices))
        for event_index, item in zip(indices, values):
            events[event_index][key_text] = _field_value(key_text, item, srate=srate, timeunit=timeunit)
            _update_matching_urevent(output, events[event_index], key_text)
        if indices:
            _ensure_description_slot(eventdescription, event_field_names(events, include_urevent=True), key_text)
            description_edited = True

    if replace_events:
        output["urevent"] = []
        for index, event in enumerate(events):
            urevent = deepcopy(event)
            urevent.pop("urevent", None)
            output["urevent"].append(urevent)
            event["urevent"] = index
    output["event"] = sort_events(events)
    if description_edited:
        output["eventdescription"] = eventdescription
    output["saved"] = "no"
    return eeg_checkset(output, "eventconsistency")


def _ordered_options(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[tuple[str, Any]]:
    if len(args) % 2:
        raise ValueError("pop_editeventfield arguments must be key/value pairs")
    options = [(str(args[index]), args[index + 1]) for index in range(0, len(args), 2)]
    options.extend((str(key), value) for key, value in kwargs.items())
    return options


def _history_command(options: list[tuple[str, Any]]) -> str:
    if not options:
        return ""
    pieces = []
    for key, value in options:
        pieces.append(format_history_value(str(key)))
        pieces.append(format_history_value(value, cell_for_sequence="any_strings"))
    return f"EEG = pop_editeventfield( EEG, {', '.join(pieces)});"


def _description_list(value: Any, fields: list[str]) -> list[str]:
    if isinstance(value, dict):
        return [field_text(value.get(field)) for field in fields]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [field_text(value[index]) if index < len(value) else "" for index in range(len(fields))]
    return ["" for _field in fields]


def _rename_field(events: list[dict[str, Any]], rename: str, eventdescription: list[str]) -> None:
    if "->" not in rename:
        return
    old, new = [part.strip() for part in rename.split("->", 1)]
    fields = event_field_names(events, include_urevent=True)
    if old not in fields:
        return
    for event in events:
        if old in event:
            event[new] = event.pop(old)
    try:
        index = fields.index(old)
        while len(eventdescription) <= index:
            eventdescription.append("")
        fields[index] = new
    except ValueError:
        return


def _set_description(
    events: list[dict[str, Any]],
    eventdescription: list[str],
    field: str,
    description: str,
) -> None:
    fields = event_field_names(events, include_urevent=True)
    if field not in fields:
        return
    _ensure_description_slot(eventdescription, fields, field)
    fields = event_field_names(events, include_urevent=True)
    eventdescription[fields.index(field)] = description


def _ensure_description_slot(eventdescription: list[str], fields: list[str], field: str) -> None:
    if field not in fields:
        fields.append(field)
    while len(eventdescription) <= fields.index(field):
        eventdescription.append("")


def _convert_field_type(events: list[dict[str, Any]], field: str, field_type: str) -> None:
    if field in {"latency", "epoch", "urevent"}:
        raise ValueError("This field type cannot be changed")
    to_char = field_type.lower() == "char"
    for event in events:
        if field not in event:
            continue
        event[field] = str(event[field]) if to_char else _to_number(event[field])


def _delete_field(events: list[dict[str, Any]], field: str, eventdescription: list[str]) -> None:
    fields = event_field_names(events, include_urevent=True)
    for event in events:
        event.pop(field, None)
    if field in fields:
        index = fields.index(field)
        if index < len(eventdescription):
            eventdescription.pop(index)


def _coerce_field_values(value: Any, *, skipline: int, delim: str) -> list[Any]:
    if isinstance(value, (str, Path)) and Path(value).is_file():
        lines = Path(value).read_text(encoding="utf-8").splitlines()[skipline:]
        text = "\n".join(lines)
        tokens = re.split(f"[{re.escape(delim)}]+", text) if delim else text.split()
        return [_to_number(token) for token in tokens if token]
    if isinstance(value, np.ndarray):
        return value.ravel().tolist()
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, list):
        return value
    return [value]


def _field_value(field: str, value: Any, *, srate: float, timeunit: float) -> Any:
    if field == "latency":
        return float(value) * timeunit * srate + 1
    if field == "duration":
        return float(value) * srate
    return value


def _update_matching_urevent(output: dict[str, Any], event: dict[str, Any], field: str) -> None:
    urevent_index = event.get("urevent")
    if _is_empty(urevent_index):
        return
    urevents = events_as_list(output.get("urevent"))
    try:
        index = int(urevent_index)
    except (TypeError, ValueError):
        return
    if 0 <= index < len(urevents):
        urevents[index][field] = event.get(field)
        output["urevent"] = urevents


def _parse_value_text(value: Any) -> Any:
    text = str(value or "").strip()
    if not text:
        return ""
    if Path(text).is_file():
        return text
    values = parse_text_tokens(text, parse_ints=False)
    if len(values) > 1:
        return [_to_number(item) for item in values]
    return _to_number(values[0]) if values else text


def _display_field_label(field: str) -> str:
    if field == "latency":
        return "latency(s)"
    if field == "duration":
        return "duration(s)"
    return field


def _field_type_index(EEG: dict[str, Any], field: str) -> int:
    for event in events_as_list(EEG.get("event")):
        value = event.get(field)
        if not _is_empty(value):
            return 1 if isinstance(value, str) else 2
    return 1


def _to_number(value: Any) -> Any:
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value.item() if isinstance(value, np.generic) else value
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    return int(numeric) if numeric.is_integer() else numeric


__all__ = ["pop_editeventfield", "pop_editeventfield_dialog_spec"]
