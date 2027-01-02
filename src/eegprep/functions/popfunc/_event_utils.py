"""Shared event helpers for EEGLAB-style pop functions."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np

from eegprep.functions.miscfunc.event_utils import is_boundary_event as _is_boundary
from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.functions.miscfunc.matlab_num2str import _event_type_is_number, _matlab_num2str
from eegprep.functions.miscfunc.value_parsing import (
    is_empty_value as _is_empty,
    parse_numeric_sequence,
)


def events_as_list(events: Any) -> list[dict[str, Any]]:
    """Return EEG events as a mutable list of dictionaries."""
    if events is None or (isinstance(events, np.ndarray) and events.size == 0):
        return []
    records = struct_records(events)
    if records is not None:
        return [dict(event) for event in records]
    if isinstance(events, np.ndarray):
        events = events.tolist()
    if isinstance(events, dict):
        return [dict(events)]
    return [dict(event) for event in events]


def event_type_labels(types: Iterable[Any], *, sort_text: bool = False) -> tuple[str, ...]:
    """Sort numeric codes like MATLAB unique, keeping each NaN as a separate entry."""
    values = [value for value in types if value is not None and not (isinstance(value, str) and value == "")]
    if all(_event_type_is_number(value) for value in values):
        return tuple(_matlab_num2str(value) for value in np.unique(values, equal_nan=False))
    labels = dict.fromkeys(_matlab_num2str(value) for value in values)
    return tuple(sorted(labels) if sort_text else labels)


def event_field_names(events: Any, *, include_urevent: bool = False) -> list[str]:
    """Return event field names preserving first-seen order."""
    fields: list[str] = []
    for event in events_as_list(events):
        for field in event:
            if field == "urevent" and not include_urevent:
                continue
            if field not in fields:
                fields.append(field)
    return fields


def event_description_rows(EEG: dict[str, Any], field: str) -> list[str]:
    """Rows of the description of one event field as ``EEG.eventdescription`` stores them, padding kept.

    ``EEG.eventdescription`` is aligned with the event field names, ``urevent`` included.
    """
    descriptions = EEG.get("eventdescription")
    if isinstance(descriptions, dict):
        value = descriptions.get(field)
    else:
        if isinstance(descriptions, np.ndarray):
            descriptions = descriptions.tolist()
        fields = event_field_names(EEG.get("event"), include_urevent=True)
        if not isinstance(descriptions, list) or field not in fields or fields.index(field) >= len(descriptions):
            return []
        value = descriptions[fields.index(field)]
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, list):
        return [str(row) for row in value]
    return [] if value is None or value == "" else str(value).split("\n")


def normalize_event_indices(
    indices: Any,
    length: int,
    *,
    allow_empty: bool = False,
    allow_extend: bool = False,
) -> list[int]:
    """Normalize EEGLAB-facing 1-based event indices to Python indices.

    ``allow_extend`` keeps indices past ``length``. ``pop_editeventfield`` uses
    that to append events, which is what ``setfield`` does for a short struct.
    """
    if indices is None or _is_empty(indices):
        if allow_empty:
            return []
        return list(range(length))
    values = _as_flat_list(indices)
    normalized: list[int] = []
    for value in values:
        index = int(value)
        if index < 1 or (index > length and not allow_extend):
            raise ValueError("event indices must be 1-based and within EEG.event")
        normalized.append(index - 1)
    return normalized


def normalize_one_based_indices(indices: Any, length: int, *, label: str) -> list[int]:
    """Normalize a required 1-based index vector to Python indices."""
    values = _as_flat_list(indices)
    if not values:
        raise ValueError(f"{label} must contain at least one index")
    normalized: list[int] = []
    seen: set[int] = set()
    for value in values:
        index = int(value)
        if index < 1 or index > length:
            raise ValueError(f"{label} must be 1-based and within range")
        if index not in seen:
            seen.add(index)
            normalized.append(index - 1)
    return normalized


def value_sequence(value: Any, count: int) -> list[Any]:
    """Return ``count`` values, repeating scalars like EEGLAB's setstruct path."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, tuple):
        value = list(value)
    if isinstance(value, list):
        values = value
    else:
        values = [value]
    if len(values) == 1 and count > 1:
        values = values * count
    if len(values) != count:
        raise ValueError("Wrong size for input array")
    return values


def sort_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Sort events by latency when latency is present."""
    if not events or not any("latency" in event for event in events):
        return events
    return sorted(events, key=lambda event: float(event.get("latency", np.inf)))


def is_boundary_event(event: dict[str, Any]) -> bool:
    """Return true for EEGLAB boundary events."""
    return _is_boundary(event)


def event_value_for_history(value: Any) -> Any:
    """Normalize event values before history formatting."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _as_flat_list(value: Any) -> list[Any]:
    if isinstance(value, np.ndarray):
        return value.ravel().tolist()
    if isinstance(value, (str, bytes)):
        return parse_numeric_sequence(value, dtype=int)
    if isinstance(value, Iterable):
        return list(value)
    return [value]
