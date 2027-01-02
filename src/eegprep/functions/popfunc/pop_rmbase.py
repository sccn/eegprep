"""EEGLAB-style baseline removal pop function."""

from __future__ import annotations

from copy import deepcopy
import logging
import re
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str
from eegprep.functions.adminfunc.storage import mapped_output_like
from eegprep.functions.adminfunc.vararg2str import matlab_array2str
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.miscfunc.misc import round_mat
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import parse_text_tokens
from eegprep.functions.popfunc.eeg_epochtimes import eeg_epochtimes
from eegprep.functions.popfunc.eeg_findboundaries import eeg_findboundaries
from eegprep.functions.sigprocfunc.rmbase import rmbase


_UNSET = object()
_RANGE_TOKEN = re.compile(r"^(-?\d+(?:\.\d+)?)(?::(-?\d+(?:\.\d+)?))?(?::(-?\d+(?:\.\d+)?))?$")
logger = logging.getLogger(__name__)
_REMOVING_BASELINE_MESSAGE = "pop_rmbase(): Removing baseline..."
_DISCONTINUITY_MESSAGE = "Pop_rmbase(): finding continuous data discontinuities"
_EMPTY_DATASET_MESSAGE = (
    "pop_rmbase: cannot remove baseline of an empty dataset. "
    "The dataset has no samples or epochs; epoching may have selected no events. "
    "Returning the dataset unchanged."
)
_DATASET_TYPE_MESSAGE = (
    "pop_rmbase: EEG must be a dataset dictionary. Pass the current dataset, for example pop_rmbase(EEG, [-200, 0])."
)


def pop_rmbase(
    EEG: Any = _UNSET,
    timerange: Any = None,
    pointrange: Any = None,
    chanlist: Any = None,
    *,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
):
    """Remove baseline means from an epoched or continuous EEG dataset.

    ``timerange`` uses the units stored in ``EEG["times"]``. For a single epoch
    with a valid ``EEG["etc"]["oneepoch"]`` record, ``timerange`` is relative to
    the time-locking event; otherwise it is counted from the first sample (an
    epoch saved by an older version without that record needs ``pointrange`` or
    a new epoch extraction). ``pointrange`` and numeric ``chanlist`` values use
    EEGLAB-facing 1-based indices. Calling ``pop_rmbase(EEG)`` opens the GUI;
    pass explicit ranges or ``gui=False`` for direct command-line use. An empty
    dataset, including a zero-epoch result, is returned unchanged
    (``pop_rmbase.m`` lines 69-71).
    """
    if EEG is _UNSET or EEG is None:
        raise ValueError("pop_rmbase(): EEG dataset is required")
    if gui is None:
        gui = timerange is None and pointrange is None and chanlist is None

    if isinstance(EEG, list):
        if not EEG:
            return ([], "") if return_com else []
        if gui:
            result = _run_gui(EEG[0], renderer=renderer, multiple=True)
            if result is None:
                return (EEG, "") if return_com else EEG
            timerange = result["timerange"]
            pointrange = result["pointrange"]
            chanlist = None
        outputs = [pop_rmbase(item, timerange, pointrange, chanlist, gui=False) for item in EEG]
        command = _history_command(timerange, pointrange, None, None)
        return (outputs, command) if return_com else outputs

    if not isinstance(EEG, dict):
        raise ValueError(_DATASET_TYPE_MESSAGE)
    if _dataset_is_empty(EEG):
        logger.warning(_EMPTY_DATASET_MESSAGE)
        return (EEG, "") if return_com else EEG

    if gui:
        result = _run_gui(EEG, renderer=renderer, multiple=False)
        if result is None:
            return (EEG, "") if return_com else EEG
        timerange = result["timerange"]
        pointrange = result["pointrange"]
        chanlist = result["chanlist"]

    output, history_pointrange, history_chanlist = _apply_pop_rmbase_one(EEG, timerange, pointrange, chanlist)
    history_timerange = timerange if _has_values(timerange) else []
    command = _history_command(history_timerange, history_pointrange, history_chanlist, int(output["nbchan"]))
    return (output, command) if return_com else output


def pop_rmbase_dialog_spec(EEG: dict[str, Any], *, multiple: bool = False) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_rmbase``."""
    trials = 1 if EEG.get("trials") is None else int(EEG["trials"])
    etimes = eeg_epochtimes(EEG)
    labels = _channel_field_values(EEG, "labels")
    types = _channel_field_values(EEG, "type", unique=True)
    channel_enabled = not multiple
    controls: list[ControlSpec] = []
    geometry: list[tuple[float, ...]] = []
    if trials > 1 or etimes.size > 0:
        controls.extend(
            [
                ControlSpec("text", "Baseline latency range ([min max] in ms) ([ ] = whole epoch):"),
                ControlSpec("edit", tag="timerange", value=_default_baseline_timerange(etimes)),
                ControlSpec("text", "Or remove baseline points vector (ex:1:56):"),
                ControlSpec("edit", tag="pointrange", value=""),
                ControlSpec("text", "Note: press Cancel if you do not want to remove the baseline"),
            ]
        )
        geometry.extend([(3, 1), (3, 1), (1,)])
    else:
        controls.append(ControlSpec("text", "Removing the mean of each data channel (press cancel to skip)"))
        geometry.append((1,))

    controls.extend(
        [
            ControlSpec("text", "Channel type(s)", enabled=channel_enabled),
            ControlSpec("edit", tag="chantypes", value="", enabled=channel_enabled),
            ControlSpec(
                "pushbutton",
                "...",
                tag="chantypes_button",
                enabled=channel_enabled and bool(types),
                callback=CallbackSpec(
                    "select_channels",
                    params={"button": "chantypes_button", "target": "chantypes", "channels": types},
                    matlab_callback="pop_chansel({tmpchanlocs.type}, 'withindex', 'off')",
                ),
            ),
            ControlSpec("text", "OR channel(s) (default all)", enabled=channel_enabled),
            ControlSpec("edit", tag="channels", value="", enabled=channel_enabled),
            ControlSpec(
                "pushbutton",
                "...",
                tag="channels_button",
                enabled=channel_enabled and bool(labels),
                callback=CallbackSpec(
                    "select_channels",
                    params={"button": "channels_button", "target": "channels", "channels": labels},
                    matlab_callback="pop_chansel({tmpchanlocs.labels}, 'withindex', 'on')",
                ),
            ),
        ]
    )
    geometry.extend([(2, 1.5, 0.5), (2, 1.5, 0.5)])
    return DialogSpec(
        title="Baseline removal - pop_rmbase()",
        function_name="pop_rmbase",
        eeglab_source="functions/popfunc/pop_rmbase.m",
        geometry=tuple(geometry),
        layout="supergui",
        help_text="pophelp('pop_rmbase')",
        controls=tuple(controls),
    )


def _run_gui(EEG: dict[str, Any], *, renderer: Any | None = None, multiple: bool = False) -> dict[str, Any] | None:
    spec = pop_rmbase_dialog_spec(EEG, multiple=multiple)
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    trials = 1 if EEG.get("trials") is None else int(EEG["trials"])
    etimes = eeg_epochtimes(EEG)
    timerange: Any = []
    pointrange: Any = []
    if trials > 1 or etimes.size > 0:
        timerange_text = str(result.get("timerange", "")).strip()
        pointrange_text = str(result.get("pointrange", "")).strip()
        if _is_blank_text(timerange_text) and _is_blank_text(pointrange_text):
            times = etimes if etimes.size > 0 else np.asarray(EEG["times"], dtype=float).ravel()
            timerange = [float(times[0]), float(times[-1])]
        else:
            timerange = _parse_numeric_vector(timerange_text)
            pointrange = _parse_numeric_vector(pointrange_text)
    chanlist = None
    if not multiple:
        chantypes = str(result.get("chantypes", "")).strip()
        channels = str(result.get("channels", "")).strip()
        if not _is_blank_text(chantypes):
            chanlist = _resolve_channel_types(EEG, chantypes)
        elif not _is_blank_text(channels):
            chanlist = _resolve_channel_indices(EEG, channels)[1]
    return {"timerange": timerange, "pointrange": pointrange, "chanlist": chanlist}


def _apply_pop_rmbase_one(
    EEG: dict[str, Any],
    timerange: Any,
    pointrange: Any,
    chanlist: Any,
) -> tuple[dict[str, Any], list[int], list[int] | None]:
    _validate_eeg(EEG)
    source_data = EEG["data"]
    output = deepcopy(EEG)
    data = np.array(output["data"], copy=True)
    nbchan = int(output.get("nbchan", data.shape[0]))
    pnts = int(output.get("pnts", data.shape[1]))
    trials = int(output.get("trials", data.shape[2] if data.ndim == 3 else 1))
    if data.ndim == 2 and trials > 1:
        data = data.reshape(nbchan, pnts, trials)
    elif data.ndim == 3 and trials <= 1:
        data = data[:, :, 0]
        trials = 1
    elif data.ndim not in {2, 3}:
        raise ValueError("pop_rmbase(): EEG data must be 2D or 3D")

    is_oneepoch = trials == 1 and eeg_epochtimes(output).size > 0
    baseline_indices, history_pointrange = _baseline_indices(output, timerange, pointrange, pnts)
    channel_indices, history_chanlist = _resolve_channel_indices(output, chanlist)
    logger.info(_REMOVING_BASELINE_MESSAGE)
    if data.ndim == 2 and not is_oneepoch:
        if _first_event_type_is_text(output) and eeg_findboundaries(EEG=_event_list(output)):
            logger.info(_DISCONTINUITY_MESSAGE)
        data = _remove_continuous_baseline(output, data, channel_indices, baseline_indices)
    elif baseline_indices.size == 1:
        # rmbase() reads a single index as its whole-epoch flag (rmbase.m:57).
        # pop_rmbase.m:201-204 takes the mean itself for epochs, so one
        # baseline sample is subtracted from each epoch.
        block = data[channel_indices, ...]
        data[channel_indices, ...] = block - block[:, baseline_indices, ...]
    else:
        data[channel_indices, ...] = rmbase(data[channel_indices, ...], pnts, baseline_indices + 1)

    output["data"] = mapped_output_like(source_data, data)
    output["nbchan"] = nbchan
    output["pnts"] = pnts
    output["trials"] = trials
    output["icaact"] = np.array([])
    output["saved"] = "no"
    return output, history_pointrange, history_chanlist


def _remove_continuous_baseline(
    EEG: dict[str, Any],
    data: np.ndarray,
    channel_indices: list[int],
    baseline_indices: np.ndarray,
) -> np.ndarray:
    has_boundary, boundaries = _continuous_boundary_starts(EEG, data.shape[1])
    # At the edges, pop_rmbase.m ignores boundaries when the first event type is numeric.
    if not has_boundary or (not boundaries and not _first_event_type_is_text(EEG)):
        if baseline_indices.size == 1 and not _first_event_type_is_text(EEG):
            # pop_rmbase.m:176-178 calls rmbase() only when the first event
            # type is text. Lines 201-204 take the mean otherwise, so one
            # baseline sample is subtracted from the whole recording.
            block = data[channel_indices, :]
            data[channel_indices, :] = block - block[:, baseline_indices]
            return data
        data[channel_indices, :] = rmbase(data[channel_indices, :], data.shape[1], baseline_indices + 1)
        return data
    segment_bounds = [0, *boundaries, data.shape[1]]
    for start, stop in zip(segment_bounds[:-1], segment_bounds[1:]):
        if stop <= start:
            continue
        segment_baseline = baseline_indices[(baseline_indices >= start) & (baseline_indices < stop)]
        if segment_baseline.size == 0:
            continue
        # Like pop_rmbase.m (sccn/eeglab#1330), use absolute sample indices
        # even when the requested range starts after the first sample.
        window = np.ix_(channel_indices, segment_baseline)
        data[window] = rmbase(data[window])
    return data


def _baseline_indices(
    EEG: dict[str, Any],
    timerange: Any,
    pointrange: Any,
    pnts: int,
) -> tuple[np.ndarray, list[int]]:
    if _has_values(timerange):
        etimes = eeg_epochtimes(EEG)
        is_epoch = etimes.size > 0
        times = etimes if is_epoch else np.asarray(EEG.get("times"), dtype=float).ravel()
        if times.size == 0:
            raise ValueError('EEG["times"] is required when using timerange')
        values = _parse_numeric_vector(timerange, dtype=float)
        if len(values) != 2:
            raise ValueError("timerange must contain [min max]")
        if values[0] < float(times[0]) or values[-1] > float(times[-1]):
            raise ValueError("pop_rmbase(): Bad time range")
        indices = np.where((times >= values[0]) & (times <= values[-1]))[0]
        trials = 1 if EEG.get("trials") is None else int(EEG["trials"])
        if indices.size == 0:
            if trials == 1 and is_epoch:
                raise ValueError("pop_rmbase(): Bad time range")
            raise ValueError("pop_rmbase(): time range does not contain samples")
        if trials == 1:
            if is_epoch:
                logger.info(
                    "pop_rmbase(): one epoch, baseline %g to %g ms relative to the event (points %d to %d)",
                    values[0],
                    values[1],
                    int(indices[0]) + 1,
                    int(indices[-1]) + 1,
                )
            else:
                logger.info(
                    "pop_rmbase(): continuous data, baseline %g to %g ms counted from the first sample (points %d to %d)",
                    values[0],
                    values[1],
                    int(indices[0]) + 1,
                    int(indices[-1]) + 1,
                )
        return indices.astype(int), []
    if _has_values(pointrange):
        values = _parse_numeric_vector(pointrange, dtype=float)
        indices = _point_indices_from_values(values, pnts)
        return indices, (indices + 1).astype(int).tolist()
    indices = np.arange(pnts, dtype=int)
    return indices, []


def _point_indices_from_values(values: list[float], pnts: int) -> np.ndarray:
    if not values:
        return np.arange(pnts, dtype=int)
    indices = np.asarray(values, dtype=int)
    indices = indices[(indices >= 1) & (indices <= pnts)]
    if indices.size == 0:
        raise ValueError("pointrange does not overlap the data")
    return np.unique(indices - 1)


def _event_list(EEG: dict[str, Any]) -> list[Any]:
    events = EEG.get("event", [])
    if isinstance(events, np.ndarray):
        events = events.tolist()
    return events if isinstance(events, list) else []


def _first_event_type_is_text(EEG: dict[str, Any]) -> bool:
    events = _event_list(EEG)
    if not events or not isinstance(events[0], dict):
        return False
    return isinstance(events[0].get("type"), (str, bytes))


def _continuous_boundary_starts(EEG: dict[str, Any], pnts: int) -> tuple[bool, list[int]]:
    events = _event_list(EEG)
    if not events:
        return False, []
    boundary_indices = list(eeg_findboundaries(EEG=EEG))
    found = set(boundary_indices)
    for index, event in enumerate(events):
        if isinstance(event, np.ndarray) and event.shape == ():
            event = event.item()
        if not isinstance(event, dict) or index in found:
            continue
        event_type = event.get("type")
        if isinstance(event_type, bytes):
            event_type = event_type.decode()
        if isinstance(event_type, str) and event_type.startswith("boundary"):
            boundary_indices.append(index)
    # Keep edge events even though they do not split the recording.
    has_boundary = bool(boundary_indices)
    starts = []
    for event_index in boundary_indices:
        event = events[event_index]
        try:
            latency = float(event.get("latency"))
        except (AttributeError, TypeError, ValueError):
            continue
        start = int(round_mat(latency - 0.5))
        if 0 < start < pnts:
            starts.append(start)
    return has_boundary, sorted(set(starts))


def _resolve_channel_indices(EEG: dict[str, Any], chanlist: Any) -> tuple[list[int], list[int] | None]:
    nbchan = int(EEG.get("nbchan", np.asarray(EEG.get("data")).shape[0]))
    if not _has_values(chanlist):
        return list(range(nbchan)), None
    tokens = _channel_tokens(chanlist)
    numeric = _numeric_channel_tokens(tokens)
    if numeric is not None:
        indices = [index - 1 for index in numeric]
        history = numeric
        if any(index < 0 or index >= nbchan for index in indices):
            raise ValueError("chanlist indices must be 1-based and within EEG.nbchan")
        return list(dict.fromkeys(indices)), list(dict.fromkeys(history))
    labels = _channel_field_values(EEG, "labels")
    lookup = {label.lower(): index for index, label in enumerate(labels)}
    indices = []
    for token in tokens:
        key = str(token).strip().lower()
        if key not in lookup:
            raise ValueError(f"Channel '{token}' not found")
        indices.append(lookup[key])
    indices = list(dict.fromkeys(indices))
    return indices, [index + 1 for index in indices]


def _resolve_channel_types(EEG: dict[str, Any], text: str) -> list[int]:
    requested = {str(token).strip().lower() for token in parse_text_tokens(text) if str(token).strip()}
    chanlocs = _chanlocs(EEG)
    indices = [
        index + 1 for index, chan in enumerate(chanlocs) if str(chan.get("type", "")).strip().lower() in requested
    ]
    if not indices:
        raise ValueError("No channels matched the selected channel type(s)")
    return indices


def _numeric_channel_tokens(tokens: list[Any]) -> list[int] | None:
    values = []
    for token in tokens:
        if isinstance(token, (int, float, np.integer, np.floating)) and float(token).is_integer():
            values.append(int(token))
            continue
        text = str(token).strip()
        if not text.isdigit():
            return None
        values.append(int(text))
    return values


def _channel_tokens(value: Any) -> list[Any]:
    if isinstance(value, str):
        return parse_text_tokens(value, parse_ints=True)
    if isinstance(value, np.ndarray):
        return value.ravel().tolist()
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [value]
    return list(value)


def _parse_numeric_vector(value: Any, *, dtype: type = float) -> list[Any]:
    if not _has_values(value):
        return []
    if isinstance(value, str):
        text = value.strip().strip("[]")
        if not text:
            return []
        values = []
        for token in text.replace(",", " ").split():
            values.extend(_parse_range_token(token))
        return [dtype(item) for item in values]
    if isinstance(value, np.ndarray):
        values = value.ravel().tolist()
    elif isinstance(value, (int, float, np.integer, np.floating)):
        values = [value]
    else:
        values = list(np.asarray(value).ravel())
    return [dtype(item) for item in values]


def _parse_range_token(token: str) -> list[float]:
    match = _RANGE_TOKEN.match(token)
    if match is None or match.group(2) is None:
        return [float(token)]
    first = float(match.group(1))
    if match.group(3) is None:
        step = 1.0 if float(match.group(2)) >= first else -1.0
        last = float(match.group(2))
    else:
        step = float(match.group(2))
        last = float(match.group(3))
    if step == 0:
        raise ValueError("range step cannot be zero")
    values = []
    current = first
    compare = (lambda left, right: left <= right) if step > 0 else (lambda left, right: left >= right)
    while compare(current, last):
        values.append(current)
        current += step
    return values


def _history_command(timerange: Any, pointrange: Any, chanlist: Any, nbchan: int | None) -> str:
    # pop_rmbase.m clears the unused range, then formats both with vararg2str.
    parts = [matlab_array2str(_history_sequence(timerange)), matlab_array2str(_history_sequence(pointrange))]
    if _has_values(chanlist):
        chan_values = _history_sequence(chanlist)
        if nbchan is None or chan_values != list(range(1, nbchan + 1)):
            parts.append(matlab_array2str(chan_values))
    return f"EEG = pop_rmbase( EEG, {','.join(parts)});"


def _history_sequence(value: Any) -> list[Any]:
    if not _has_values(value):
        return []
    if isinstance(value, np.ndarray):
        return value.ravel().tolist()
    if isinstance(value, (int, float, np.integer, np.floating)):
        return [value]
    return list(value)


def _channel_field_values(EEG: dict[str, Any], field: str, *, unique: bool = False) -> list[str]:
    values = [str(chan.get(field, "")) for chan in _chanlocs(EEG)]
    if not unique:
        return values
    deduped = []
    for value in values:
        if value and value not in deduped:
            deduped.append(value)
    return deduped


def _chanlocs(EEG: dict[str, Any]) -> list[dict[str, Any]]:
    return [chan if isinstance(chan, dict) else {} for chan in chanlocs_as_list(EEG.get("chanlocs"))]


def _default_baseline_timerange(times: np.ndarray) -> str:
    if times.size == 0 or times[0] >= 0:
        return "[ ]"
    return f"{_matlab_num2str(float(times[0]))} 0"


def _dataset_is_empty(EEG: dict[str, Any]) -> bool:
    data = EEG.get("data")
    if data is None:
        return True
    return np.asarray(data).size == 0


def _validate_eeg(EEG: dict[str, Any]) -> None:
    if not isinstance(EEG, dict):
        raise ValueError(_DATASET_TYPE_MESSAGE)


def _has_values(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return not _is_blank_text(value)
    if isinstance(value, np.ndarray):
        return value.size > 0
    if isinstance(value, (list, tuple)):
        return len(value) > 0
    return True


def _is_blank_text(text: str) -> bool:
    stripped = text.strip()
    return stripped in {"", "[]", "[ ]"}
