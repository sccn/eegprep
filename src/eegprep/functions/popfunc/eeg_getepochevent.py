"""Extract event values on a per-epoch basis."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.popfunc._event_utils import events_as_list
from eegprep.functions.popfunc.eeg_point2lat import eeg_point2lat


_OPTION_NAMES = {"type", "timewin", "fieldname", "trials"}


def eeg_getepochevent(
    EEG: dict[str, Any] | list[dict[str, Any]], *args: Any, **kwargs: Any
) -> tuple[Any, list[list[Any]]]:
    """Return a selected event-field value for each epoch.

    Both EEGLAB's positional form ``(type, timewin, fieldname)`` and its
    key/value form are accepted. Trial selections are 1-based; stored event
    fields such as ``urevent`` are returned in EEGPrep's 0-based form.
    As in EEGLAB, numeric event types match by value (``2``, ``2.0`` and
    ``"2"``) and text types match exactly.
    An empty ``type`` (``None``, ``[]`` or ``""``) selects all events.
    Matches follow the requested type order, then recording order within each
    type. Repeated types repeat their matches. Each epoch returns the first
    matching latency or the last matching value of any other field.
    Events of continuous data, where no event has an ``epoch`` field, belong to epoch 1.

    Raises:
        ValueError: an event has no ``epoch`` while others have one, or its
            epoch is outside 1..trials.
    """
    options = _parse_options(args, kwargs)
    if isinstance(EEG, list):
        return _multiple_datasets(EEG, options)
    event_types = options["type"]
    time_window = np.asarray(options["timewin"], dtype=float)
    field_name = str(options["fieldname"])
    events = events_as_list(EEG.get("event", []))
    trial_count = int(EEG.get("trials", 1))
    has_epochs = any("epoch" in event for event in events)
    epoch_values: list[Any] = [np.nan] * trial_count
    all_epoch_values: list[list[Any]] = [[] for _ in range(trial_count)]

    for number, event in _events_in_request_order(events, event_types):
        if field_name not in event:
            continue
        epoch = _event_epoch(event, number, trial_count) if has_epochs else 1
        latency_ms = float(
            eeg_point2lat(
                [event["latency"]],
                [epoch],
                EEG["srate"],
                [EEG["xmin"] * 1000, EEG["xmax"] * 1000],
                1e-3,
            )[0]
        )
        if latency_ms < time_window[0] or latency_ms > time_window[1]:
            continue
        value = _field_value(event[field_name], field_name, float(EEG["srate"]), latency_ms)
        if value is None:
            continue
        index = epoch - 1
        if field_name != "latency" or not all_epoch_values[index]:
            epoch_values[index] = _numeric_value(value)
        all_epoch_values[index].append(value)

    selected_trials = options["trials"]
    if selected_trials is not None and np.asarray(selected_trials).size:
        indices = (np.asarray(selected_trials, dtype=int).ravel() - 1).tolist()
        if any(index < 0 or index >= trial_count for index in indices):
            raise ValueError("trials must be 1-based and within EEG.trials")
        epoch_values = [epoch_values[index] for index in indices]
        all_epoch_values = [all_epoch_values[index] for index in indices]
    try:
        output_values: Any = np.asarray(epoch_values, dtype=float)
    except (TypeError, ValueError):
        output_values = epoch_values
    return output_values, all_epoch_values


def _multiple_datasets(datasets: list[dict[str, Any]], options: dict[str, Any]) -> tuple[Any, list[list[Any]]]:
    trial_groups = _dataset_trial_groups(options["trials"], len(datasets))
    combined_values: list[Any] = []
    combined_all_values: list[list[Any]] = []
    for dataset, trials in zip(datasets, trial_groups):
        dataset_options = {**options, "trials": trials}
        values, all_values = eeg_getepochevent(dataset, **dataset_options)
        combined_values.extend(np.asarray(values).ravel().tolist())
        combined_all_values.extend(all_values)
    try:
        output_values: Any = np.asarray(combined_values, dtype=float)
    except (TypeError, ValueError):
        output_values = combined_values
    return output_values, combined_all_values


def _dataset_trial_groups(trials: Any, dataset_count: int) -> list[Any]:
    if trials is None or np.asarray(trials, dtype=object).size == 0:
        return [[] for _ in range(dataset_count)]
    if dataset_count == 1:
        return [trials]
    if isinstance(trials, (str, bytes)) or np.isscalar(trials):
        raise ValueError("trials must provide one selection per dataset")
    groups = list(trials)
    if len(groups) != dataset_count:
        raise ValueError("trials must provide one selection per dataset")
    return groups


def _parse_options(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    options: dict[str, Any] = {"type": [], "timewin": [-np.inf, np.inf], "fieldname": "latency", "trials": []}
    legacy_time_window = len(args) > 1 and _is_numeric_pair(args[1])
    if (
        not legacy_time_window
        and args
        and isinstance(args[0], str)
        and args[0].lower() in _OPTION_NAMES
        and len(args) % 2 == 0
    ):
        for key, value in zip(args[::2], args[1::2]):
            options[str(key).lower()] = value
    elif args:
        options["type"] = args[0]
        if len(args) > 1 and np.asarray(args[1]).size:
            options["timewin"] = args[1]
        if len(args) > 2:
            options["fieldname"] = args[2]
        if len(args) > 3:
            raise TypeError("old eeg_getepochevent form accepts at most three options")
    options.update({str(key).lower(): value for key, value in kwargs.items()})
    unknown = set(options) - _OPTION_NAMES
    if unknown:
        raise TypeError(f"unknown eeg_getepochevent options: {sorted(unknown)}")
    options["timewin"] = _as_time_window(options["timewin"])
    return options


def _as_time_window(value: Any) -> list[float]:
    array = np.asarray(value, dtype=float).reshape(-1)
    if array.size == 0:
        return [-np.inf, np.inf]
    if array.size != 2:
        raise ValueError("time window must contain two values")
    return [float(array[0]), float(array[1])]


def _is_numeric_pair(value: Any) -> bool:
    array = np.asarray(value)
    return array.size == 2 and np.issubdtype(array.dtype, np.number)


def _events_in_request_order(events: list[dict[str, Any]], requested: Any) -> list[tuple[int, dict[str, Any]]]:
    numbered = list(enumerate(events, start=1))
    # eeg_getepochevent.m lines 171 and 191 skip the type filter when isempty('') is true.
    if requested is None or (isinstance(requested, str) and not requested):
        return numbered
    if not np.isscalar(requested) and not isinstance(requested, np.ndarray):
        requested = list(requested)
    candidates = np.asarray(requested, dtype=object).ravel()
    if not candidates.size:
        return numbered
    # eeg_getepochevent.m lines 191 to 204 concatenate matches once per requested type.
    return [
        (number, event)
        for candidate in candidates
        for number, event in numbered
        if _same_type(event.get("type"), candidate)
    ]


def _same_type(event_type: Any, candidate: Any) -> bool:
    """EEGLAB matches numeric event types by value (typed text through str2num) and text types exactly."""
    if _is_number(event_type):
        return _number_or_none(candidate) == float(event_type)
    return str(event_type) == event_type_text(candidate)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_))


def _number_or_none(value: Any) -> float | None:
    if _is_number(value):
        return float(value)
    try:
        return float(str(value))
    except ValueError:
        return None


def _event_epoch(event: dict[str, Any], number: int, trial_count: int) -> int:
    if "epoch" not in event:
        raise ValueError(f"event {number} has no 'epoch' field, while other events have one")
    value = event["epoch"]
    if isinstance(value, np.ndarray):
        value = value.ravel()[0] if value.size else None
    elif isinstance(value, (list, tuple)):
        value = value[0] if value else None
    epoch = _number_or_none(value) if value is not None else None
    if epoch is None or not epoch.is_integer() or not 1 <= epoch <= trial_count:
        raise ValueError(f"event {number} has epoch {value!r}, outside 1..{trial_count}")
    return int(epoch)


def _field_value(value: Any, field: str, srate: float, latency_ms: float) -> Any:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.ravel()[0]
    elif isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[0]
    if field == "latency":
        return latency_ms
    if field == "duration":
        return float(value) / srate * 1000
    return value


def _numeric_value(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    output = 0.0
    for position, character in enumerate(value, start=1):
        code = ord(character)
        adjusted = (
            code - 47
            if 48 <= code <= 57
            else code - 64
            if 65 <= code <= 90
            else code - 96
            if 97 <= code <= 122
            else code
        )
        output += adjusted / 36**position
    return output


def event_type_text(value: Any) -> str:
    """An event type as text, integer-valued numbers without a decimal point (2.0 is '2')."""
    if _is_number(value) and float(value).is_integer():
        return str(int(value))
    return str(value)


__all__ = ["eeg_getepochevent", "event_type_text"]
