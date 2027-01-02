"""EEG dataset validation and setup utilities."""

import logging
import contextvars
import math
from contextlib import contextmanager

import numpy as np

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS, apply_option_single
from eegprep.functions.adminfunc.storage import MemmapData, OffloadedData
from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.miscfunc.matlab_inputs import (
    as_dataset_list,
    is_matlab_empty,
    restore_dataset_container,
    struct_records,
)
from eegprep.functions.miscfunc.misc import matlab_mtimes, round_mat
from eegprep.functions.miscfunc.pinv import pinv
from eegprep.functions.popfunc._event_utils import event_field_names
from eegprep.functions.popfunc._matlab_fields import apply_field_rules, normalize_icachansind

logger = logging.getLogger(__name__)

__all__ = ['eeg_checkset', '_eventconsistency', 'strict_mode', 'option_scaleicarms']

# Global option to control ICA RMS scaling (default True, like MATLAB)
option_scaleicarms = True

# Context variable for strict mode (default True)
_strict_mode_var = contextvars.ContextVar('strict_mode', default=True)

_REJECT_MARK_FIELDS = (
    'rejjp',
    'rejkurt',
    'rejmanual',
    'rejthresh',
    'rejconst',
    'rejfreq',
    'icarejjp',
    'icarejkurt',
    'icarejmanual',
    'icarejthresh',
    'icarejconst',
    'icarejfreq',
)
_REJECT_COLOR_DEFAULTS = (
    ('rejmanualcol', (1.0, 1.0, 0.783)),
    ('rejthreshcol', (0.8487, 1.0, 0.5008)),
    ('rejconstcol', (0.6940, 1.0, 0.7008)),
    ('rejjpcol', (1.0, 0.6991, 0.7537)),
    ('rejkurtcol', (0.6880, 0.7042, 1.0)),
    ('rejfreqcol', (0.9596, 0.7193, 1.0)),
)
_REJECT_THRESHOLD_DEFAULT = (0.8, 0.8, 0.8)
_REJECT_SCALAR_THRESHOLDS = ('threshentropy', 'threshkurtact', 'threshkurtdist')
_REJECT_SCALAR_THRESHOLD_DEFAULT = 600.0
_STATS_EMPTY_FIELDS = (
    'jp',
    'jpE',
    'icajp',
    'icajpE',
    'kurt',
    'kurtE',
    'icakurt',
    'icakurtE',
    'compenta',
    'compentr',
    'compkurta',
    'compkurtr',
    'compkurtdist',
)


class DummyException(Exception):
    """Exception that should never be raised, used to disable exception handling in strict mode."""

    pass


@contextmanager
def strict_mode(enabled: bool):
    """Context manager to control strict mode for eeg_checkset.

    Args
    ----
    enabled (bool): If True, exceptions will propagate (strict mode).
                   If False, exceptions will be caught and handled gracefully.

    Usage:
        with strict_mode(False):
            EEG = eeg_checkset(EEG)  # Will catch and handle exceptions
    """
    token = _strict_mode_var.set(enabled)
    try:
        yield
    finally:
        _strict_mode_var.reset(token)


def _eventconsistency(EEG):
    """Port of MATLAB eeg_checkset 'eventconsistency' event cleanup.

    Performs, in order:
    1. Remove events with NaN latency
    2. Handle first boundary event edge cases (``eeg_isboundary``)
    3. Remove out-of-bounds events (latency < 0.5 or > pnts*trials+1)
    4. Remove events with invalid epoch numbers
    5. Set empty durations to 0 and convert mixed fields to text
    6. Chain durations of consecutive equal-latency boundary-list entries
    7. Sort events by epoch, then latency
    8. Clamp first-event latency to >= 0.5
    """
    from ..popfunc.eeg_findboundaries import eeg_findboundaries

    events = EEG.get('event')
    if events is None:
        return EEG

    if isinstance(events, np.ndarray):
        records = struct_records(events)
        if records is not None:
            events = [dict(event) for event in records]
        elif events.dtype == object:
            events = list(events.ravel(order="F"))
        else:
            events = list(events)

    _stringify_mixed_event_types(events, limit=None)

    if len(events) == 0:
        return EEG

    events = [event for event in events if not _is_float_nan(event.get('latency'))]
    if not events:
        EEG['event'] = np.asarray(events, dtype=object)
        return EEG

    # eeg_checkset.m: a leading boundary with duration < 1 is removed. Otherwise
    # a leading-boundary latency in (0, 1) is clamped to 0.5 before the bounds check.
    if _is_checkset_boundary(events[0]) and 'duration' in events[0]:
        duration = _real_number(events[0].get('duration'))
        if duration is not None and duration < 1:
            events.pop(0)
        else:
            latency = _real_number(events[0].get('latency'))
            if latency is not None and 0 < latency < 1:
                events[0]['latency'] = 0.5

    if not events:
        EEG['event'] = np.asarray(events, dtype=object)
        return EEG

    # 3. Remove out-of-bounds events (MATLAB lines 452-462)
    pnts = int(EEG.get('pnts', 0))
    trials = int(EEG.get('trials', 1))
    upper_bound = pnts * trials + 1
    total = len(events)
    events = [event for event in events if _latency_in_bounds(event, upper_bound)]
    removed = total - len(events)
    if removed:
        logger.warning(
            "eeg_checkset warning: %d/%d events had out-of-bounds latencies and were removed",
            removed,
            total,
        )
    # EEGLAB checks event.epoch before single-trial cleanup removes the field.
    if trials == 1:
        total = len(events)
        events = [event for event in events if not _epoch_is_text(event.get('epoch'))]
        if len(events) < total:
            logger.info(f"eeg_checkset: {total - len(events)} events with invalid epoch removed")
    if not events:
        EEG['event'] = np.asarray(events, dtype=object)
        return EEG

    # 4. Check epoch numbers before single-trial cleanup removes the field.
    if trials >= 1:
        keep = []
        for event in events:
            epoch = event.get('epoch')
            if epoch is None:
                keep.append(event)
            elif _real_number(epoch) is None:
                if trials == 1:
                    keep.append(event)
            elif 1 <= epoch <= trials:
                keep.append(event)
        if len(keep) < len(events):
            logger.info(f"eeg_checkset: {len(events) - len(keep)} events with invalid epoch removed")
        events = keep
        if not events:
            EEG['event'] = np.asarray(events, dtype=object)
            return EEG

    _fill_missing_durations(events)
    _uniformize_event_fields(events)

    # 6. Chain durations of consecutive equal-latency boundary-list entries (MATLAB lines 521-546)
    boundary_idx = eeg_findboundaries(EEG={'event': events, 'setname': '_'})
    if boundary_idx:
        boundary_lats = [events[index].get('latency', float('nan')) for index in boundary_idx]
        # MATLAB round ties away from zero, so round(latency-0.5) > pnts is floor(latency) > pnts.
        if trials == 1 and boundary_lats:
            last_lat = _real_number(boundary_lats[-1])
            if last_lat is not None and math.floor(last_lat) > pnts:
                events.pop(boundary_idx[-1])
                boundary_idx = boundary_idx[:-1]
                boundary_lats = boundary_lats[:-1]

        has_duration = any('duration' in events[index] for index in boundary_idx)
        to_remove = []
        for index in range(1, len(boundary_lats)):
            if boundary_lats[index] != boundary_lats[index - 1]:
                continue
            later = boundary_idx[index]
            earlier = boundary_idx[index - 1]
            if has_duration:
                events[later]['duration'] = _duration_value(events[later]) + _duration_value(events[earlier])
            to_remove.append(earlier)
        if to_remove:
            logger.info("eeg_checkset: duplicate boundary events removed")
            for index in sorted(to_remove, reverse=True):
                events.pop(index)

    # 7. Sort events by epoch, then latency
    events.sort(key=_event_sort_key)

    # 8. Clamp first event latency to >= 0.5  (MATLAB lines 600-604)
    if events and 'latency' in events[0]:
        latency = _real_number(events[0]['latency'])
        if latency is not None and latency < 0.5:
            events[0]['latency'] = 0.5

    EEG['event'] = np.asarray(events, dtype=object)
    return EEG


def _epochs_without_events(EEG):
    records = struct_records(EEG.get('epoch'))
    if records is None or len(records) != EEG['trials']:
        return np.array([], dtype=object)

    epochs = [{key: value for key, value in record.items() if not key.startswith('event')} for record in records]
    return np.asarray(epochs if any(epochs) else [], dtype=object)


def _check_events(EEG):
    had_events = not _array_is_empty(EEG.get("event"))
    _eventconsistency(EEG)
    if had_events and _array_is_empty(EEG["event"]):
        EEG["eventdescription"] = np.array([], dtype=object)
        if EEG["trials"] > 1:
            EEG["epoch"] = _epochs_without_events(EEG)


def _uniformize_event_fields(events):
    fields = dict.fromkeys(name for event in events for name in event)
    for name in fields:
        if name.lower() in {"mffkeys", "mffkeysbackup"}:
            continue
        text_count = sum(_event_type_is_text(event.get(name)) for event in events)
        if 0 < text_count < len(events):
            logger.info("eeg_checkset note: event field format '%s' made uniform", name)
            for event in events:
                event[name] = _matlab_num2str(event.get(name), name)


def _stringify_mixed_event_types(events, *, limit: int | None) -> bool:
    """Turn a mix of text and numeric event types into text.

    ``eeg_checkset.m`` line 395 inspects every event. Lines 1236-1242
    inspect the first 100. Either way, a mix converts every typed event.
    """
    rows = _event_dict_rows(events)
    typed = [event for event in rows if "type" in event]
    sample = typed if limit is None else typed[:limit]
    if all(_event_type_is_text(event["type"]) for event in sample):
        return False
    if all(_event_type_is_number(event["type"]) for event in sample):
        return False
    logger.warning("eeg_checkset: converting all event types to strings")
    for event in typed:
        event["type"] = _matlab_num2str(event["type"])
    return True


def _event_dict_rows(events):
    if events is None:
        return []
    records = struct_records(events)
    if records is not None:
        return records
    if isinstance(events, np.ndarray):
        events = list(events.ravel())
    elif not isinstance(events, list):
        return []
    rows = []
    for event in events:
        if isinstance(event, np.ndarray) and event.shape == ():
            event = event.item()
        if isinstance(event, dict):
            rows.append(event)
    return rows


def _event_type_is_text(value) -> bool:
    return isinstance(value, (str, bytes)) or (isinstance(value, np.ndarray) and value.dtype.kind == "U")


def _event_type_is_number(value) -> bool:
    return value is None or np.asarray(value).dtype.kind in "iuf"


def _epoch_is_text(epoch) -> bool:
    return isinstance(epoch, (str, bytes)) and len(epoch) > 0


def _num2str_array(array: np.ndarray) -> str | np.ndarray:
    finite = np.abs(array[np.isfinite(array)].astype(float))
    largest = finite.max(initial=0.0)
    # MATLAB reserves at least three digits when the array contains NaN or Inf.
    min_digits = 3 if finite.size < array.size else 1
    rows = np.atleast_2d(array)
    if np.all(finite == np.trunc(finite)):
        width = max(len(str(int(largest))), min_digits) + 2
        lines = ["".join(f"{_matlab_num2str(x):>{width}}" for x in row) for row in rows]
    else:
        digits = max(_num2str_significant_digits(largest), min_digits + 4)
        lines = ["".join(f"{x:{digits + 7}.{digits}g}" for x in row) for row in rows]
        lines = [line.replace("nan", "NaN").replace("inf", "Inf") for line in lines]
    if len(lines) == 1:
        return lines[0].strip()
    # num2str removes only columns of padding shared by every row.
    padding = min(len(line) - len(line.lstrip()) for line in lines)
    return np.array([line[padding:] for line in lines])


def _matlab_num2str(value, field="type") -> str | np.ndarray:
    if isinstance(value, bytes):
        return value.decode("latin-1")
    if _event_type_is_text(value):
        return value
    if value is None:
        return ""
    array = np.asarray(value)
    if array.dtype.kind not in "biuf":
        raise ValueError(f"Event field '{field}': Input to num2str must be numeric")
    if not array.size:
        return ""
    if array.size > 1:
        return _num2str_array(array)
    number = float(array.item())
    if math.isnan(number):
        return "NaN"
    if math.isinf(number):
        return "Inf" if number > 0 else "-Inf"
    magnitude = abs(number)
    if number == math.trunc(number) and math.ulp(magnitude) <= 1:
        return str(int(number))
    return format(number, f".{_num2str_significant_digits(magnitude)}g")


def _num2str_significant_digits(magnitude: float) -> int:
    """``num2str`` precision: ``min(12, max(1, floor(log10(|x|))+1)) + 4``."""
    exponent = math.floor(math.log10(magnitude))
    power = 10.0**exponent
    if power > magnitude:
        exponent -= 1
    elif 10.0 ** (exponent + 1) <= magnitude:
        exponent += 1
    return min(12, max(1, exponent + 1)) + 4


def _is_checkset_boundary(event):
    """Return whether one event matches ``eeg_isboundary`` (exact, case-insensitive)."""
    event_type = event.get('type')
    if isinstance(event_type, bytes):
        event_type = event_type.decode()
    if isinstance(event_type, str):
        return event_type.lower() == 'boundary'
    event_type = _real_number(event_type)
    return bool(EEG_OPTIONS['option_boundary99']) and event_type == -99


def _real_number(value):
    """Return ``value`` as a finite float, or None for a non-numeric value or NaN.

    Booleans are not numeric. NumPy integers and floats are.
    """
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        if math.isnan(number):
            return None
        return number
    return None


def _is_float_nan(value):
    return isinstance(value, (float, np.floating)) and np.isnan(value)


def _latency_in_bounds(event, upper_bound):
    """Return whether latency is absent or inside ``[0.5, upper_bound]``.

    A NaN latency is out of bounds. An event with no latency field is kept.
    """
    if 'latency' not in event:
        return True
    if _is_float_nan(event['latency']):
        return False
    latency = event['latency']
    return latency >= 0.5 and latency <= upper_bound


def _fill_missing_durations(events) -> None:
    """Give every event a numeric duration when any event already has one.

    MATLAB ``eeg_checkset.m`` lines 564-577 at d0963be9. A struct array exposes
    ``duration`` on every event once one event has the field, and ``isempty``
    values are replaced with 0. Events stay untouched when none has the field.
    """
    if not any('duration' in event for event in events):
        return
    for event in events:
        if 'duration' not in event or _duration_empty(event.get('duration')):
            event['duration'] = 0


def _duration_empty(value) -> bool:
    if isinstance(value, np.ndarray):
        return value.size == 0
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return value is None or value == ''


def _duration_value(event):
    """Return the event duration as a float, or 0 when it is missing or not numeric."""
    duration = _real_number(event.get('duration'))
    if duration is None:
        return 0.0
    return duration


def _event_sort_key(event):
    """Return ``(epoch, latency)`` so events sort by epoch, then latency.

    NaN epochs sort last, as in MATLAB ``sort``. Missing or non-numeric fields sort as 0.
    """
    epoch = event.get('epoch')
    epoch = math.inf if _is_float_nan(epoch) else _real_number(epoch)
    latency = _real_number(event.get('latency', 0))
    return (0 if epoch is None else epoch, 0 if latency is None else latency)


def _array_is_empty(value) -> bool:
    return value is None or np.asarray(value).size == 0


def _matlab_length(value) -> int:
    if value is None:
        return 0
    array = np.asarray(value)
    if array.size == 0:
        return 0
    return max(array.shape) if array.ndim else 1


def _fill_reject_stats_defaults(EEG) -> None:
    """Populate missing ``reject`` and ``stats`` fields (``eeg_checkset.m`` lines 1285-1350)."""
    raw_reject = EEG.get('reject')
    reject = {} if not isinstance(raw_reject, dict) and _array_is_empty(raw_reject) else dict(raw_reject)
    raw_stats = EEG.get('stats')
    stats = {} if not isinstance(raw_stats, dict) and _array_is_empty(raw_stats) else dict(raw_stats)

    for name in _REJECT_MARK_FIELDS:
        elec_field = f'{name}E'
        if elec_field not in reject:
            reject[elec_field] = np.array([])
        if name not in reject:
            reject[name] = np.array([])
        elif not _array_is_empty(reject[name]) and _array_is_empty(reject[elec_field]):
            # eeg_checkset.m:1300 checks strcmp(name, 'ica'), which is never true for listf.
            reject[elec_field] = np.zeros((EEG['nbchan'], _matlab_length(reject[name])))

    if 'rejglobal' not in reject:
        reject['rejglobal'] = np.array([])
    if 'rejglobalE' not in reject:
        reject['rejglobalE'] = np.array([])

    for field, rgb in _REJECT_COLOR_DEFAULTS:
        if field not in reject:
            reject[field] = np.array(rgb, dtype=float)
    if 'disprej' not in reject:
        reject['disprej'] = np.array([], dtype=object)

    for field in _STATS_EMPTY_FIELDS:
        if field not in stats:
            stats[field] = np.array([])

    if 'threshold' not in reject:
        reject['threshold'] = np.array(_REJECT_THRESHOLD_DEFAULT, dtype=float)
    for field in _REJECT_SCALAR_THRESHOLDS:
        if field not in reject:
            reject[field] = _REJECT_SCALAR_THRESHOLD_DEFAULT
    if 'gcompreject' not in reject:
        reject['gcompreject'] = np.array([])
    weights = EEG.get('icaweights')
    ncomp = 0 if _array_is_empty(weights) else np.asarray(weights).shape[0]
    if _matlab_length(reject['gcompreject']) != ncomp:
        reject['gcompreject'] = np.zeros(ncomp)

    EEG['reject'] = reject
    EEG['stats'] = stats


def _normalize_optional_fields(EEG):
    for field in ('session', 'run'):
        value = EEG.get(field)
        if isinstance(value, (np.ndarray, list, np.number)):
            array = np.asarray(value)
            if array.size == 0:
                value = None
            elif array.size == 1:
                value = array.item()
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        EEG[field] = '' if value is None else value

    for field in ('urchanlocs', 'urevent'):
        value = EEG.get(field, [])
        if isinstance(value, list):
            value = np.asarray(value, dtype=object) if value else np.array([])
        elif isinstance(value, dict):
            value = np.asarray([value], dtype=object)
        elif isinstance(value, np.ndarray) and value.size and (value.dtype.names or value.ndim != 1):
            records = struct_records(value)
            if records is not None:
                value = np.asarray(records, dtype=object)
        EEG[field] = value

    for field in ('eventdescription', 'epochdescription'):
        value = EEG.get(field, [])
        if isinstance(value, np.ndarray) and value.ndim == 1 and value.dtype.kind == 'U':
            value = value.tolist()
        EEG[field] = apply_field_rules(field, value) if isinstance(value, list) else value

    for field in ('specdata', 'specicaact'):
        value = EEG.get(field, [])
        if isinstance(value, dict) and not value:
            value = []
        if isinstance(value, (list, np.ndarray, int, float, np.number)):
            value = np.atleast_1d(value)
        EEG[field] = value


def _set_ref_from_first_channel(EEG) -> None:
    """Follow the first channel's reference (eeg_checkset.m:1103-1126)."""
    channels = struct_records(EEG['chanlocs'])
    if not channels:
        return
    if isinstance(EEG.get('ref'), str) and EEG['ref'] == 'averef':
        EEG['ref'] = 'average'
    ref = channels[0].get('ref')
    if not (_array_is_empty(ref) or (isinstance(ref, str) and ref == '')):
        EEG['ref'] = ref


def _refresh_icaact(EEG) -> None:
    """Recompute stored activations from the current data array."""
    if (
        'icaweights' not in EEG
        or 'icasphere' not in EEG
        or not hasattr(EEG['icaweights'], 'size')
        or not hasattr(EEG['icasphere'], 'size')
        or EEG['icaweights'].size == 0
        or EEG['icasphere'].size == 0
    ):
        return
    indices = np.asarray(EEG.get('icachansind', []), dtype=int)
    ica_data = EEG['data'][indices, :] if indices.size else EEG['data']

    # eeg_checkset.m:997 compares the channels with the sphere columns. The
    # weights have fewer columns than that after a rank reduction.
    expected_channels = EEG['icasphere'].shape[1]
    actual_channels = ica_data.shape[0]
    if expected_channels != actual_channels:
        logger.warning(
            f"ICA dimension mismatch: icasphere expects {expected_channels} channels "
            f"but ica_data has {actual_channels} channels. Skipping ICA activation computation."
        )
        EEG['icaact'] = np.array([])
        return
    EEG['icaact'] = _ica_activation_matrix(EEG, ica_data)


def _ica_activation_matrix(EEG, ica_data):
    """Return ``(icaweights*icasphere)*data`` in the data class.

    ``eeg_checkset.m:1030`` multiplies column-major, so a single ``data`` array
    uses the single-precision GEMM. ``reshape`` at line 1032 drops a trailing
    singleton when ``trials == 1``.
    """
    flat = np.asarray(ica_data).reshape(ica_data.shape[0], -1, order="F")
    unmixing = matlab_mtimes(np.asarray(EEG["icaweights"]), np.asarray(EEG["icasphere"]))
    product = matlab_mtimes(unmixing, flat)
    components = EEG["icaweights"].shape[0]
    pnts = int(EEG["pnts"])
    trials = int(EEG["trials"])
    if trials == 1:
        return np.reshape(product, (components, pnts), order="F")
    return np.reshape(product, (components, pnts, trials), order="F")


def _empty_coord_transform(stored):
    if stored is None:
        return True
    try:
        return np.asarray(stored, dtype=float).size == 0
    except (TypeError, ValueError):
        return True


def _normalise_empty_dipfit_transform(EEG):
    dipfit = EEG.get("dipfit")
    if not isinstance(dipfit, dict) or not dipfit:
        return
    if "coord_transform" not in dipfit or _empty_coord_transform(dipfit.get("coord_transform")):
        dipfit["coord_transform"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0]


def _match_counts_to_data(EEG):
    """Set ``nbchan``, ``pnts`` and ``trials`` from the size of the data (eeg_checkset.m lines 804-847)."""
    data = EEG.get('data')
    if not isinstance(data, np.ndarray) or data.dtype == object or data.ndim < 2 or data.size == 0:
        return
    if data.shape[0] != EEG['nbchan']:
        logger.warning(
            'eeg_checkset warning: number of rows in data (%d) does not match the number of channels (%d): corrected',
            data.shape[0],
            EEG['nbchan'],
        )
        EEG['nbchan'] = data.shape[0]
    if data.ndim < 3 and EEG['pnts'] > 1:
        columns = data.shape[1]
        if columns % EEG['pnts']:
            logger.warning('eeg_checkset error: binary data file likely truncated, importing anyway...')
            if EEG['trials'] > 1:
                EEG['trials'] = columns // EEG['pnts']
                EEG['data'] = data = data[:, : EEG['trials'] * EEG['pnts']]
            else:
                EEG['pnts'] = columns
        elif columns != EEG['pnts']:
            EEG['data'] = data = data.reshape(EEG['nbchan'], EEG['pnts'], columns // EEG['pnts'], order='F')
    trials = data.shape[2] if data.ndim > 2 else 1
    if trials != EEG['trials']:
        logger.warning(
            'eeg_checkset warning: 3rd dimension size of data (%d) does not match the number of epochs (%d), corrected',
            trials,
            EEG['trials'],
        )
        EEG['trials'] = trials
    if data.shape[1] != EEG['pnts']:
        logger.warning(
            'eeg_checkset warning: number of columns in data (%d) does not match the number of points (%d): corrected',
            data.shape[1],
            EEG['pnts'],
        )
        EEG['pnts'] = data.shape[1]


def eeg_checkset(EEG, *checks):
    """Validate and set up EEG dataset structure.

    Ensures EEG dict has required fields with correct types, computes ICA activations if
    possible, and loads sample data from disk when ``'loaddata'`` is passed in ``checks``.
    """
    # In strict mode (True), we catch DummyException (never raised) so exceptions propagate
    # In non-strict mode (False), we catch Exception and handle gracefully
    exception_type = DummyException if _strict_mode_var.get() else Exception

    if isinstance(EEG, np.ndarray) and getattr(EEG.dtype, "names", None):
        records = as_dataset_list(EEG)
        checked = [eeg_checkset(record, *checks) for record in records]
        return restore_dataset_container(EEG, checked)

    if 'nbchan' in EEG:
        EEG['nbchan'] = int(EEG['nbchan'])
    else:
        EEG['nbchan'] = EEG['data'].shape[0]
    if 'pnts' in EEG:
        EEG['pnts'] = int(EEG['pnts'])
    else:
        EEG['pnts'] = EEG['data'].shape[1]
    if 'trials' in EEG:
        EEG['trials'] = int(EEG['trials'])
    else:
        if not isinstance(EEG.get('data'), str) and EEG['data'].ndim == 3:
            EEG['trials'] = EEG['data'].shape[2]
        else:
            EEG['trials'] = 1

    if 'event' in EEG:
        if isinstance(EEG['event'], dict):
            EEG['event'] = [EEG['event']]
    else:
        EEG['event'] = []
    if isinstance(EEG['event'], list):
        EEG['event'] = np.asarray(EEG['event'], dtype=object)

    if 'chanlocs' in EEG:
        if isinstance(EEG['chanlocs'], dict):
            EEG['chanlocs'] = [EEG['chanlocs']]
    else:
        EEG['chanlocs'] = []
    if isinstance(EEG['chanlocs'], list):
        EEG['chanlocs'] = np.asarray(EEG['chanlocs'], dtype=object)

    _normalise_empty_dipfit_transform(EEG)

    load_data = any(isinstance(check, str) and check.lower() == 'loaddata' for check in checks)
    if isinstance(EEG.get('data'), str) and load_data:
        from eegprep.functions.adminfunc.eeg_getdatact import dataset_data

        EEG['data'] = dataset_data(EEG)
    data_on_disk = isinstance(EEG.get('data'), str)

    # eeg_checkset.m:780, 790-793
    if not data_on_disk:
        apply_option_single(EEG)

    _match_counts_to_data(EEG)
    # eeg_checkchanlocs.m:111 checks for an existing table before eeg_checkset.m:1275 supplies it.
    if 'urchanlocs' in EEG and is_matlab_empty(EEG['urchanlocs']):
        channels = struct_records(EEG['chanlocs'])
        if channels and any('urchan' in chan for chan in channels):
            for index, chan in enumerate(channels):
                if 'urchan' in chan:
                    channels[index] = chan.copy()
                    del channels[index]['urchan']
            EEG['chanlocs'] = np.asarray(channels, dtype=object)
    _normalize_optional_fields(EEG)
    _set_ref_from_first_channel(EEG)
    # eeg_checkset.m:965-977 keeps icachansind once the weights are empty, and
    # pop_reref.m:431-437 leaves it stale. The range matters at eeg_checkset.m:1024.
    nbchan = None if _array_is_empty(EEG.get('icaweights')) else EEG['nbchan']
    try:
        EEG['icachansind'] = normalize_icachansind(EEG.get('icachansind'), nbchan=nbchan)
        if nbchan is not None and not EEG['icachansind'].size:
            EEG['icachansind'] = np.arange(nbchan, dtype=int)
    except exception_type as e:
        logger.error("Error checking ICA channel indices: " + str(e))
        EEG['icachansind'] = np.array([], dtype=int)

    # eeg_checkset.m:1168. A shallow dataset copy may share chaninfo.
    (chaninfo,) = struct_records(EEG.get('chaninfo')) or [{}]
    EEG['chaninfo'] = {**chaninfo, 'icachansind': EEG['icachansind'].copy()}

    # eeg_checkset.m:996, 1013
    if not data_on_disk:
        icaact = EEG.get('icaact')
        icaact_stale = (
            _array_is_empty(icaact)
            or _array_is_empty(EEG.get('icaweights'))
            or not hasattr(EEG.get('data'), 'shape')
            or np.shape(icaact)[:2] != (np.shape(EEG['icaweights'])[0], EEG['data'].shape[1])
        )

        # Scale ICA components to RMS microvolt (matches MATLAB's option_scaleicarms)
        if (
            icaact_stale
            and option_scaleicarms
            and 'icaweights' in EEG
            and 'icasphere' in EEG
            and 'icawinv' in EEG
            and hasattr(EEG['icaweights'], 'size')
            and hasattr(EEG['icasphere'], 'size')
            and hasattr(EEG['icawinv'], 'size')
            and EEG['icaweights'].size > 0
            and EEG['icasphere'].size > 0
            and EEG['icawinv'].size > 0
        ):
            try:
                # Check if pinv(icaweights @ icasphere) ≈ icawinv
                with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                    computed_icawinv = np.linalg.pinv(EEG['icaweights'] @ EEG['icasphere'])
                mean_diff = np.mean(np.abs(computed_icawinv - EEG['icawinv']))

                if mean_diff < 0.0001:
                    logger.info('Scaling components to RMS microvolt')
                    # Compute RMS of each column of icawinv (each component's scalp projection)
                    # scaling shape: (n_components,)
                    scaling = np.sqrt(np.mean(EEG['icawinv'] ** 2, axis=0))

                    if not isinstance(EEG.get('etc'), dict):
                        logger.debug("Replacing non-dict EEG['etc'] during ICA RMS scaling backup")
                        EEG['etc'] = {}
                    EEG['etc']['icaweights_beforerms'] = EEG['icaweights'].copy()
                    EEG['etc']['icasphere_beforerms'] = EEG['icasphere'].copy()

                    # Apply scaling to icaweights (each row scaled by corresponding component's RMS)
                    # icaweights shape: (n_components, n_channels)
                    EEG['icaweights'] = EEG['icaweights'] * scaling[:, np.newaxis]

                    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
                        EEG['icawinv'] = np.linalg.pinv(EEG['icaweights'] @ EEG['icasphere'])
            except exception_type as e:
                logger.error("Error scaling ICA components: " + str(e))

        try:
            _refresh_icaact(EEG)
        except exception_type as e:
            logger.error("Error computing ICA activations: " + str(e))
            EEG['icaact'] = np.array([])

    try:
        weights = EEG.get('icaweights')
        sphere = EEG.get('icasphere')
        if not _array_is_empty(weights) and not _array_is_empty(sphere) and _array_is_empty(EEG.get('icawinv')):
            EEG['icawinv'] = pinv(np.asarray(weights, dtype=float) @ np.asarray(sphere, dtype=float))
    except exception_type as e:
        logger.error("Error computing ICA inverse weights: " + str(e))

    # Handle optional check modes (matches MATLAB's eeg_checkset(EEG, 'mode') API)
    for check in checks:
        if isinstance(check, str) and check.lower() == 'eventconsistency':
            _check_events(EEG)

    if _stringify_mixed_event_types(EEG.get('event'), limit=100):
        _check_events(EEG)

    event = EEG.get('event')
    if isinstance(event, np.ndarray):
        records = struct_records(event)
        if records is not None:
            EEG['event'] = np.asarray([dict(item) for item in records], dtype=object)

    # eeg_checkset.m:892-895 keeps urevent if the optional checks removed every event.
    if (
        not _array_is_empty(EEG['urevent'])
        and not _array_is_empty(EEG['event'])
        and 'urevent' not in event_field_names(EEG['event'], include_urevent=True)
    ):
        logger.warning('Inconsistency between urevent (backup) and event structures, removing urevent structure')
        EEG['urevent'] = np.array([])

    # Build epoch structure from events (for epoched data)
    # This matches MATLAB's eeg_checkset behavior (lines 611-670 in eeg_checkset.m)
    try:
        if EEG.get('trials', 1) > 1 and len(EEG.get('event', [])) > 0:
            if 'epoch' not in EEG:
                EEG['epoch'] = []

            if len(EEG['epoch']) != EEG['trials']:
                # Need to rebuild epoch structure
                EEG['epoch'] = []
            elif len(EEG['epoch']) > 0:
                # (they will be regenerated from current events)
                epoch_list = list(EEG['epoch'])
                for i in range(len(epoch_list)):
                    if isinstance(epoch_list[i], dict):
                        keys_to_remove = [k for k in epoch_list[i].keys() if k.startswith('event')]
                        for k in keys_to_remove:
                            del epoch_list[i][k]
                EEG['epoch'] = np.array(epoch_list, dtype=object)

            tmpevent = EEG['event']
            eventepoch = np.array([e.get('epoch', 1) for e in tmpevent])

            epochevent = []
            for k in range(EEG['trials']):
                epoch_num = k + 1  # 1-based epoch numbering
                event_indices = np.where(eventepoch == epoch_num)[0]
                epochevent.append(list(event_indices))

            if len(EEG['epoch']) == 0:
                EEG['epoch'] = np.array([{} for _ in range(EEG['trials'])], dtype=object)

            # Set event field in each epoch
            for k in range(EEG['trials']):
                EEG['epoch'][k]['event'] = epochevent[k]

            # Copy event information into the epoch array
            # Skip 'epoch' field itself to avoid duplication
            event_fields = []
            if len(tmpevent) > 0:
                event_fields = [f for f in tmpevent[0].keys() if f != 'epoch']

            for fname in event_fields:
                for k in range(EEG['trials']):
                    event_idx_list = epochevent[k]
                    if len(event_idx_list) == 0:
                        # No events in this epoch
                        field_values = []
                    else:
                        field_values = []
                        for idx in event_idx_list:
                            val = tmpevent[idx].get(fname, None)
                            if val is None:
                                val = np.array([])

                            # Special handling for latency: convert to epoch-relative time in ms
                            if fname == 'latency' and val is not None:
                                # Convert from absolute sample to epoch-relative time in ms
                                # Formula from MATLAB: eeg_point2lat(latency, epoch, srate, [xmin xmax]*1000, 1e-3)
                                epoch_start_sample = k * EEG['pnts']
                                rel_sample = val - epoch_start_sample - 1  # -1 because latencies are 1-based
                                rel_time_ms = (rel_sample / EEG['srate']) * 1000 + EEG['xmin'] * 1000
                                val = float(round_mat(rel_time_ms * 1e8)) / 1e8

                            # Special handling for duration: convert to ms
                            elif fname == 'duration' and val is not None:
                                val = val / EEG['srate'] * 1000

                            field_values.append(val)

                    EEG['epoch'][k][f'event{fname}'] = field_values

    except exception_type as e:
        logger.warning(f"Could not build epoch structure: {e}")

    # Single-trial data carries no epoch structure and no event.epoch field
    # (eeg_checkset.m, "check if only one epoch").
    if int(EEG.get('trials', 1) or 1) == 1 and EEG.get('event') is not None:
        records = struct_records(EEG['event'])
        if records is not None:
            EEG['event'] = [dict(event) for event in records]
        elif isinstance(EEG['event'], np.ndarray) and EEG['event'].dtype == object:
            EEG['event'] = list(EEG['event'].ravel(order='F'))
        for ev in EEG['event']:
            if isinstance(ev, dict):
                ev.pop('epoch', None)
        if isinstance(EEG['event'], list):
            EEG['event'] = np.asarray(EEG['event'], dtype=object)
        EEG['epoch'] = np.array([], dtype=object)

    # check if EEG['data'] is 3D
    if not data_on_disk and 'data' in EEG and EEG['data'].ndim == 3:
        if EEG['data'].shape[2] == 1:
            EEG['data'] = np.squeeze(EEG['data'], axis=2)

    # type conversion (only if fields exist)
    if 'xmin' in EEG:
        EEG['xmin'] = float(EEG['xmin'])
    if 'xmax' in EEG:
        EEG['xmax'] = float(EEG['xmax'])
    if 'srate' in EEG:
        EEG['srate'] = float(EEG['srate'])

    if 'xmin' in EEG and int(EEG.get('trials', 1) or 1) == 1 and EEG['xmin'] != 0:
        EEG['xmin'] = 0.0
        logger.info('eeg_checkset: xmin set to 0 for continuous data')

    if all(key in EEG for key in ('srate', 'xmin', 'xmax', 'pnts')):
        if EEG['srate'] == 0:
            EEG['srate'] = 1.0
        # eeg_checkset.m:862. Half away from zero, so an even n+0.5 rounds up.
        expected_pnts = int(round_mat(EEG['srate'] * (EEG['xmax'] - EEG['xmin']) + 1))
        if expected_pnts != EEG['pnts']:
            EEG['xmax'] = (EEG['pnts'] - 1) / EEG['srate'] + EEG['xmin']
            logger.info('eeg_checkset: xmax adjusted to match pnts, xmin, and srate')
        if EEG['pnts'] > 0:
            EEG['times'] = linspace(EEG['xmin'] * 1000, EEG['xmax'] * 1000, EEG['pnts'])

    _fill_reject_stats_defaults(EEG)

    # eeg_checkset.m:1283. MATLAB isempty also covers empty text.
    ref = EEG.get('ref')
    if _array_is_empty(ref) or (isinstance(ref, str) and ref == ''):
        EEG['ref'] = 'common'

    expected_types = {
        'setname': str,
        'filename': str,
        'filepath': str,
        'subject': str,
        'group': str,
        'condition': str,
        'session': (str, int),
        'comments': (str, np.ndarray),
        'nbchan': int,
        'trials': int,
        'pnts': int,
        'srate': (float, int),
        'xmin': float,
        'xmax': float,
        'times': np.ndarray,  # Expecting a float numpy array
        'data': np.ndarray,  # Expecting a float numpy array
        'icaact': np.ndarray,  # Expecting a float numpy array
        'icawinv': np.ndarray,  # Expecting a float numpy array
        'icasphere': np.ndarray,  # Expecting a float numpy array
        'icaweights': np.ndarray,  # Expecting a float numpy array
        'icachansind': np.ndarray,  # Expecting an integer numpy array
        'chanlocs': np.ndarray,  # Expecting numpy array of dictionaries
        'urchanlocs': np.ndarray,  # Expecting numpy array of dictionaries
        'chaninfo': dict,
        'ref': str,
        'event': np.ndarray,  # Expecting numpy array of dictionaries
        'urevent': np.ndarray,  # Expecting numpy array of dictionaries
        'eventdescription': (np.ndarray, dict),
        'epoch': np.ndarray,  # Expecting numpy array of dictionaries
        'epochdescription': np.ndarray,  # Expecting numpy array of strings
        'reject': dict,
        'stats': dict,
        'specdata': np.ndarray,
        'specicaact': np.ndarray,
        'splinefile': str,
        'icasplinefile': str,
        'dipfit': dict,
        'history': str,
        'saved': str,
        'etc': dict,
        'datfile': str,
        'run': (str, int),
        'roi': dict,
    }

    # eeg_emptyset.m:83 sets etc to []. eeg_checkset.m:1298 writes
    # EEG.etc.eeglabvers, so the returned value is a struct. EEGPrep uses {}
    # and leaves eeglabvers unset.
    etc_value = EEG.get('etc')
    if etc_value is None or (isinstance(etc_value, np.ndarray) and etc_value.size == 0):
        EEG['etc'] = {}

    for field, expected_type in expected_types.items():
        if field not in EEG:
            logger.debug(f"Field '{field}' is missing from the EEG dictionary, adding it.")

            # add default values
            if expected_type is str:
                EEG[field] = ''
            elif expected_type is int:
                EEG[field] = np.array([], dtype=int)
            elif expected_type is float:
                EEG[field] = np.array([], dtype=float)
            elif expected_type is dict:
                EEG[field] = {}
            elif expected_type == np.ndarray:
                EEG[field] = np.array([])
            else:
                EEG[field] = np.array([])
            continue

        value = EEG[field]

        # Special cases for numpy arrays with specific content types
        if isinstance(expected_type, type) and expected_type == np.ndarray:
            if field == 'data' and (data_on_disk or isinstance(value, (MemmapData, OffloadedData))):
                continue
            if not isinstance(value, np.ndarray):
                logger.warning(
                    f"Field '{field}' is expected to be a numpy array but is of type {type(value).__name__}."
                )
                continue
            # Further checks for numpy array content types
            if field in ['times', 'data', 'icaact', 'icawinv', 'icasphere', 'icaweights']:
                if not np.issubdtype(value.dtype, np.floating):
                    logger.warning(
                        f"Field '{field}' is expected to be a numpy array of floats but has dtype {value.dtype}."
                    )
            elif field in ('specdata', 'specicaact') and value.dtype.kind not in 'iuf':
                logger.warning(f"Field '{field}' is expected to contain a real numeric spectrum.")
            elif field in ['chanlocs', 'urchanlocs', 'event', 'urevent', 'epoch']:
                if not all(isinstance(item, dict) for item in value):
                    logger.warning(
                        f"Field '{field}' is expected to be a numpy array of dictionaries but contains other types."
                    )
        else:
            # General type check
            if not isinstance(value, expected_type):
                if isinstance(value, np.ndarray) and value.size == 0:
                    continue
                logger.warning(
                    f"Field '{field}' is expected to be of type {expected_type} but is of type {type(value).__name__}."
                )

    return EEG
