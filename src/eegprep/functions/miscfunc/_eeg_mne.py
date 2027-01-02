"""Shared helpers for EEG and MNE conversion."""

from copy import deepcopy
from datetime import date, datetime
import re

import numpy as np
from scipy.linalg import svd

from eegprep.extras import import_optional_dependency

from ..adminfunc.eeg_checkset import eeg_checkset
from ..adminfunc.eeg_options import EEG_OPTIONS
from ..popfunc._chanutils import chanlocs_as_list
from ..popfunc._file_io import _mne_chanloc, annotation_description
from ..popfunc._ica_utils import flatten_ica_data, reshape_ica_activations, scale_ica_to_rms_microvolt
from ..popfunc._matlab_fields import normalize_icachansind
from ..sigprocfunc.convertlocs import convertlocs, _has_coordinate
from .misc import finite_matmul, finite_pinv
from .value_parsing import is_empty_value

_DROP = object()
_RESERVED_EXTRAS = {'onset', 'duration', 'description', 'ch_names', 'hed_string', 'type'}
_EVENT_EXTRA_SKIP = _RESERVED_EXTRAS | {'latency', 'epoch', 'urevent', '_eegprep_sample'}
_TIME_LOCK_SAMPLES = 1e-6
_INTEGER_TYPE = re.compile(r'[+-]?\d+')
_FLOAT_TYPE = re.compile(r'[+-]?(?:\d+\.\d*|\.\d+)(?:[eE][+-]?\d+)?|[+-]?\d+[eE][+-]?\d+')


_VOLTAGE_MNE_TYPES = frozenset({'eeg', 'eog', 'ecg', 'emg', 'seeg', 'ecog', 'dbs', 'bio'})
_TYPE_ALIASES = {
    '': 'eeg',
    'n/a': 'eeg',
    'nan': 'eeg',
    'heog': 'eog',
    'veog': 'eog',
    'ekg': 'ecg',
    'trig': 'stim',
    'trigger': 'stim',
    'status': 'stim',
    'temp': 'temperature',
    'gsr': 'bio',
    'eda': 'bio',
    'nirs': 'fnirs_cw_amplitude',
    'nirscwamplitude': 'fnirs_cw_amplitude',
    'nirscwopticaldensity': 'fnirs_od',
    'nirscwhbo': 'hbo',
    'nirscwhbr': 'hbr',
}
_FIDUCIALS = {
    'nasion': ('nz', 'nasion', 'fidnz', 'nas'),
    'lpa': ('lpa', 'fidlpa', 'fidt9', 'left periauricular point'),
    'rpa': ('rpa', 'fidrpa', 'fidt10', 'right periauricular point'),
}
_DATASET_FIELDS = (
    'group',
    'condition',
    'session',
    'run',
    'comments',
    'ref',
    'history',
    'eventdescription',
    'epochdescription',
)
_INFO_FIELDS = ('meas_date', 'line_freq', 'experimenter', 'proj_name', 'device_info', 'bads')


def _eeg_type_to_mne(raw_type, accepted):
    if is_empty_value(raw_type):
        return 'eeg'
    kind = _subject_text(raw_type).strip().lower()
    return _TYPE_ALIASES.get(kind, kind if kind in accepted else 'misc')


def _scale_channels(data, types, factor):
    scale = [factor if kind in _VOLTAGE_MNE_TYPES else 1.0 for kind in types]
    if all(value == factor for value in scale):
        return np.multiply(data, factor, dtype=np.float64)
    return data * np.reshape(scale, (-1,) + (1,) * (data.ndim - 1))


def _fiducial_name(loc):
    for field in ('labels', 'description'):
        name = _subject_text(loc.get(field)).strip().lower()
        for key, aliases in _FIDUCIALS.items():
            if name in aliases:
                return key
    return None


def _head_point(loc, nose):
    if not _has_coordinate(loc, 'X', 'Y', 'Z'):
        # Auto detection operates on the whole montage, which may mix coordinate systems.
        loc = convertlocs(loc, 'auto')
    if not _has_coordinate(loc, 'X', 'Y', 'Z'):
        return None
    x, y, z = (float(loc[key]) for key in 'XYZ')
    if x == y == z == 0:
        return None
    return np.array({'+Y': (x, y, z), '-X': (y, -x, z), '-Y': (-x, -y, z)}.get(nose, (-y, x, z)))


def _build_mne_info_and_montage(EEG, mne):
    locs = chanlocs_as_list(EEG.get('chanlocs')) or [{} for _ in range(int(EEG['nbchan']))]
    names = [_subject_text(loc.get('labels')) or f'EEG{i:03d}' for i, loc in enumerate(locs)]
    accepted = frozenset(mne.io.get_channel_type_constants(include_defaults=True))
    types = [_eeg_type_to_mne(loc.get('type'), accepted) for loc in locs]
    # The EEG label GSR aliases bio, but native MNE gsr data is conductance.
    etc = EEG['etc'] if isinstance(EEG.get('etc'), dict) else {}
    for name in np.atleast_1d(etc.get('mne_info', {}).get('gsr_channels', [])).tolist():
        if name in names and _subject_text(locs[names.index(name)].get('type')).lower() == 'gsr':
            types[names.index(name)] = 'gsr'
    info = mne.create_info(names, float(EEG['srate']), types)
    chaninfo = EEG['chaninfo'] if isinstance(EEG.get('chaninfo'), dict) else {}
    nose = _subject_text(chaninfo.get('nosedir')).strip().upper()
    points = [_head_point(loc, nose) for loc in locs]
    fids = {}
    labels = {}
    nodata = []
    positioned = []
    for loc in chanlocs_as_list(chaninfo.get('nodatchans')):
        key = _fiducial_name(loc)
        point = _head_point(loc, nose)
        if key:
            labels[key] = _subject_text(loc.get('labels')) or key
            if point is not None:
                fids[key] = point
        else:
            reference = deepcopy(loc)
            nodata.append(reference)
            if point is not None:
                positioned.append((reference, point))

    location_meta = {'fiducial_labels': labels, 'nodatchans': nodata}
    scale_points = [point for point in points if point is not None] or list(fids.values())
    if not scale_points:
        scale_points = [point for _, point in positioned]
    if not scale_points:
        return info, location_meta
    radius = np.mean([np.linalg.norm(point) for point in scale_points])
    scale = 1.0 if radius < 0.25 else 0.1 if radius < 2.5 else 0.01 if radius < 25 else 0.001
    for reference, point in positioned:
        x, y, z = point * scale
        reference.update(convertlocs(dict(X=float(y), Y=float(-x), Z=float(z)), 'cart2all'))

    positions = {
        name: point * scale
        for name, kind, point in zip(info['ch_names'], types, points)
        if point is not None and kind in {'eeg', 'seeg', 'ecog', 'dbs'}
    }
    montage = mne.channels.make_dig_montage(
        ch_pos=positions, coord_frame='head', **{key: point * scale for key, point in fids.items()}
    )
    # MNE requires individual source and detector positions for fNIRS, not channel midpoints.
    if any(kind.startswith('fnirs') or kind in ('hbo', 'hbr') for kind in types):
        with info._unlock():
            info['dig'] = montage.dig
    elif positions or fids:
        info.set_montage(montage, on_missing='ignore')
    for channel, point in zip(info['chs'], points):
        channel['loc'][:3] = np.nan if point is None else point * scale
    return info, location_meta


def _mne_info_to_chanlocs_and_chaninfo(inst, saved_meta):
    mne = import_optional_dependency('mne', feature='eeg_mne2eeg')
    fiff = mne.io.constants.FIFF
    locs = []
    for ch, kind in zip(inst.info['chs'], inst.get_channel_types()):
        loc = {'X': None, 'Y': None, 'Z': None, **_mne_chanloc(ch, kind)}
        name = loc['labels']
        original = saved_meta.get('orig_ch_types', {}).get(name)
        if original and original[1] == kind:
            loc['type'] = original[0]
        loc['ref'] = deepcopy(saved_meta.get('chan_refs', {}).get(name, ''))
        locs.append(loc)
    keys = {fiff.FIFFV_POINT_NASION: 'nasion', fiff.FIFFV_POINT_LPA: 'lpa', fiff.FIFFV_POINT_RPA: 'rpa'}
    fids = []
    for point in inst.info.get('dig') or []:
        if point['kind'] != fiff.FIFFV_POINT_CARDINAL or point['coord_frame'] != fiff.FIFFV_COORD_HEAD:
            continue
        key = keys.get(point['ident'])
        if key is None:
            continue
        labels = saved_meta.get('fiducial_labels')
        if labels is not None and key not in labels:
            continue  # MNE can synthesize cardinal points when applying a montage.
        label = labels[key] if labels is not None else ('Nz' if key == 'nasion' else key.upper())
        x, y, z = point['r']
        fids.append(dict(labels=label, type='FID', X=float(y), Y=float(-x), Z=float(z)))
    nodata = convertlocs(fids, 'cart2all') + deepcopy(saved_meta.get('nodatchans', []))
    return convertlocs(locs, 'cart2all'), {'nosedir': '+X', 'nodatchans': nodata}


def _subject_text(value):
    """Return one subject id, or '' when the value is empty."""
    if value is None:
        return ''
    if isinstance(value, bytes):
        return value.decode('utf-8')
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ''
        if value.size != 1:
            raise ValueError('subject must be a single value')
        value = value.item()
    if isinstance(value, str):
        return value
    return str(value)


def _eeg_subject(EEG):
    """Return ``EEG['subject']`` as text."""
    return _subject_text(EEG.get('subject', ''))


def _mne_subject(inst):
    """Return ``info['subject_info']['his_id']`` as text."""
    subject_info = inst.info.get('subject_info') or {}
    return _subject_text(subject_info.get('his_id', ''))


def _set_mne_subject(inst, subject):
    """Store a subject id on ``info['subject_info']['his_id']``."""
    if not subject:
        return
    subject_info = dict(inst.info['subject_info'] or {})
    subject_info['his_id'] = subject
    inst.info['subject_info'] = subject_info


def _iter_events(events):
    """Return event records as a list of dicts."""
    if events is None:
        return []
    if isinstance(events, dict):
        return [dict(events)]
    if isinstance(events, np.ndarray) and events.dtype.names:
        return [{name: row[name] for name in events.dtype.names} for row in events]
    return [dict(event) for event in events]


def _coerce_extra(value):
    """Return a scalar extra value, or ``_DROP`` when MNE cannot store it."""
    if isinstance(value, (bool, np.bool_)):
        return _DROP
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return _DROP
        return float(value)
    if isinstance(value, str):
        return str(value)
    return _DROP


def _has_urevent_table(urevent):
    """Return whether ``urevent`` contains records."""
    if urevent is None:
        return False
    if isinstance(urevent, np.ndarray):
        return urevent.size > 0
    return len(urevent) > 0


def _drop_dangling_urevent(events, urevent):
    """Drop ``event['urevent']`` when the urevent table is empty."""
    if _has_urevent_table(urevent):
        return events
    for event in events:
        event.pop('urevent', None)
    return events


def _parse_numeric_token(value):
    """Return a number only when ``str(number)`` reproduces the text."""
    text = str(value)
    if _INTEGER_TYPE.fullmatch(text):
        number = int(text)
        if str(number) == text:
            return number
        return None
    if _FLOAT_TYPE.fullmatch(text):
        number = float(text)
        if np.isfinite(number) and str(number) == text:
            return number
    return None


def _restore_numeric_event_types(events):
    """Restore numeric event types when every conversion is lossless."""
    parsed = [_parse_numeric_token(event.get('type', '')) for event in events]
    if events and all(value is not None for value in parsed):
        for event, value in zip(events, parsed):
            event['type'] = value
        return events
    for event in events:
        event['type'] = str(event.get('type', ''))
    return events


def _has_nonzero_duration(duration):
    """Return False for a missing, blank, or zero duration."""
    return duration not in (None, '', 0)


def _consistent_durations(events):
    """Give every event a duration when any duration is nonzero."""
    if not any(_has_nonzero_duration(event.get('duration')) for event in events):
        for event in events:
            event.pop('duration', None)
        return events
    for event in events:
        if not _has_nonzero_duration(event.get('duration')):
            event['duration'] = 0
    return events


def _sample_number(value):
    rounded = round(value)
    return int(rounded) if abs(value - rounded) <= 1e-6 else float(value)


def _event_extras(event):
    return {
        key: scalar
        for key, value in event.items()
        if key not in _EVENT_EXTRA_SKIP and (scalar := _coerce_extra(value)) is not _DROP
    }


def _eeg_continuous_events_to_annotations(EEG, srate, first_samp, mne):
    onsets, durations, descriptions, extras = [], [], [], []
    for event in _iter_events(EEG.get('event')):
        latency = _coerce_extra(event.get('latency'))
        if not isinstance(latency, (int, float)):
            continue
        # Raw.set_annotations adds first_time when orig_time is None.
        onset = (latency - 1.0) / srate
        extra = _event_extras(event)
        if abs(round(onset, 6) * srate - (latency - 1.0)) > 1e-9:
            extra['_eegprep_sample'] = latency - 1.0 + first_samp
        onsets.append(onset)
        durations.append(_annotation_duration_seconds(event, srate))
        descriptions.append(annotation_description(event.get('type', '')))
        extras.append(extra)
    return mne.Annotations(onsets, durations, descriptions, extras=extras)


def _mne_raw_events_to_eeg_events(raw_or_epochs):
    sfreq = raw_or_epochs.info['sfreq']
    first_samp = int(getattr(raw_or_epochs, 'first_samp', 0) or 0)
    events = []
    for ann in raw_or_epochs.annotations:
        extras = dict(ann.get('extras') or {})
        sample = float(ann['onset']) * sfreq
        precise = extras.get('_eegprep_sample')
        # Keep sub-microsecond precision unless the user moved the annotation.
        if precise is not None and abs(sample - precise) <= max(1e-3, 1e-5 * sfreq):
            sample = precise
        event = dict(type=ann['description'], latency=_sample_number(sample - first_samp + 1), **_event_extras(extras))
        if ann['duration']:
            event['duration'] = _duration_samples(ann['duration'], sfreq)
        events.append(event)
    return _consistent_durations(_restore_numeric_event_types(events))


def _duration_samples(duration_seconds, srate):
    """Convert an annotation duration in seconds to samples."""
    return _sample_number(float(duration_seconds) * float(srate))


def _annotation_duration_seconds(event, srate):
    """Convert ``event['duration']`` in samples to seconds."""
    duration = event.get('duration', 0)
    if duration in (None, ''):
        return 0.0
    coerced = _coerce_extra(duration)
    if coerced is _DROP or coerced == 0:
        return 0.0
    return float(coerced) / float(srate)


def _epoch_index_for_event(event, pnts, trials):
    """Return the 0-based epoch index for one event."""
    epoch = event.get('epoch')
    if isinstance(epoch, (int, float, np.integer, np.floating)) and not isinstance(epoch, (bool, np.bool_)):
        index = int(epoch) - 1
        if 0 <= index < trials:
            return index
    latency = event.get('latency')
    if isinstance(latency, (int, float, np.integer, np.floating)) and not isinstance(latency, (bool, np.bool_)):
        index = int((float(latency) - 1.0) // pnts)
        if 0 <= index < trials:
            return index
    return None


def _events_by_epoch(EEG):
    """Group events by epoch.

    Epoched data must include at least one event in every epoch.
    """
    trials = int(EEG.get('trials', 1) or 1)
    pnts = int(EEG['pnts'])
    grouped = [[] for _ in range(trials)]
    for event in _iter_events(EEG.get('event')):
        index = _epoch_index_for_event(event, pnts, trials)
        if index is None:
            continue
        grouped[index].append(event)
    if trials > 1:
        for epoch_index, group in enumerate(grouped):
            if not group:
                raise ValueError(f'epoch {epoch_index + 1} has no events')
    return grouped


def _relative_seconds(event, epoch_index, pnts, srate, xmin):
    """Return seconds from time 0 for one EEGLAB latency."""
    return (float(event['latency']) - epoch_index * pnts - 1.0) / srate + xmin


def _latency_from_onset(onset, epoch_index, pnts, srate, xmin):
    """Return a 1-based EEGLAB latency for an onset in seconds."""
    return (float(onset) - xmin) * srate + 1.0 + epoch_index * pnts


def _in_window(onset, tmin, tmax, sfreq):
    """Return whether onset falls in ``[tmin, tmax + 1/sfreq)``.

    The end is one sample past ``tmax``, matching EEGLAB's half-open epoch
    window so a boundary sample belongs to one epoch.
    """
    return float(tmin) <= float(onset) < float(tmax) + 1.0 / float(sfreq)


def _is_time_lock(onset, sfreq):
    """Return whether an onset is the epoch time-locking sample."""
    return abs(float(onset)) * float(sfreq) < _TIME_LOCK_SAMPLES


def _event_type_name(epochs, code):
    """Return the plain-string event_id name for one event code."""
    for name, value in (epochs.event_id or {}).items():
        if value == code:
            return str(name)
    return str(int(code))


def _mne_epochs_to_eeg_events(epochs):
    """Build EEGLAB events for one MNE Epochs object.

    The time-locking event is placed at time 0. Other annotations are included
    when their onset falls in ``[tmin, tmax + 1/sfreq)``. Annotation durations
    become ``event['duration']`` in samples. When any event has a duration,
    every event has one.
    """
    sfreq = float(epochs.info['sfreq'])
    raw_sfreq = float(epochs._raw_sfreq)
    tmin = float(epochs.tmin)
    tmax = float(epochs.tmax)
    pnts = len(epochs.times)
    tzeros = np.asarray(epochs.events[:, 0], dtype=float) / raw_sfreq
    annotations = epochs.annotations
    rows = []
    if annotations is not None and len(annotations):
        rows = [annotations[index] for index in range(len(annotations))]
    events = []
    for epoch_index, tzero in enumerate(tzeros):
        locking_type = _event_type_name(epochs, int(epochs.events[epoch_index, 2]))
        found_locking = False
        epoch_events = []
        for ann in rows:
            onset = float(ann['onset']) - float(tzero)
            extras = dict(ann.get('extras') or {})
            declared_epoch = extras.get('epoch')
            if declared_epoch is not None and int(declared_epoch) != epochs.selection[epoch_index] + 1:
                continue
            if not _in_window(onset, tmin, tmax, sfreq):
                continue
            description = str(ann['description'])
            if _is_time_lock(onset, sfreq) and description == locking_type:
                found_locking = True
            latency = extras.get('latency')
            if latency is None:
                latency = _latency_from_onset(onset, epoch_index, pnts, sfreq, tmin)
            event = {'type': description, 'latency': latency, 'epoch': epoch_index + 1}
            duration_seconds = float(ann['duration'])
            if duration_seconds:
                event['duration'] = _duration_samples(duration_seconds, sfreq)
            event.update(_event_extras(extras))
            epoch_events.append(event)
        if not found_locking:
            epoch_events.append(
                {
                    'type': locking_type,
                    'latency': _latency_from_onset(0.0, epoch_index, pnts, sfreq, tmin),
                    'epoch': epoch_index + 1,
                }
            )
        epoch_events.sort(key=lambda event: float(event['latency']))
        events.extend(epoch_events)
    return _consistent_durations(_restore_numeric_event_types(events))


def _epoch_events_and_ids(EEG):
    pnts = int(EEG['pnts'])
    srate = float(EEG['srate'])
    xmin = float(EEG.get('xmin', 0.0))
    event_id = {}
    events = []
    for index, group in enumerate(_events_by_epoch(EEG)):
        locking = min(group, key=lambda event: abs(_relative_seconds(event, index, pnts, srate, xmin)))
        code = event_id.setdefault(annotation_description(locking['type']), len(event_id) + 1)
        events.append((index * pnts, 0, code))
    return np.asarray(events, dtype=np.int64), event_id


def _apply_eeg_events_to_mne(epochs, EEG):
    """Attach in-window EEG events to an MNE Epochs object."""
    pnts = int(EEG['pnts'])
    srate = float(EEG['srate'])
    xmin = float(EEG.get('xmin', 0.0))
    xmax = float(EEG.get('xmax', xmin + (pnts - 1) / srate))
    onsets, durations, descriptions, extras = [], [], [], []
    for epoch_index, group in enumerate(_events_by_epoch(EEG)):
        for event in group:
            relative = _relative_seconds(event, epoch_index, pnts, srate, xmin)
            if not _in_window(relative, xmin, xmax, srate):
                continue
            extra = _event_extras(event)
            extra['epoch'] = epoch_index + 1
            onsets.append(epoch_index * pnts / srate + relative)
            durations.append(_annotation_duration_seconds(event, srate))
            descriptions.append(annotation_description(event.get('type', '')))
            extras.append(extra)

    if onsets:
        mne = import_optional_dependency("mne", feature="eeg_eeg2mne")
        epochs.set_annotations(
            mne.Annotations(
                onset=onsets,
                duration=durations,
                description=descriptions,
                extras=extras,
            )
        )


def _rebuild_epoch_structure(EEG):
    """Fill ``EEG['epoch']`` from ``EEG['event']`` using ``eeg_checkset``."""
    trials = int(EEG.get('trials', 1) or 1)
    if trials <= 1:
        return EEG
    events = _drop_dangling_urevent(_iter_events(EEG.get('event')), EEG.get('urevent'))
    checked = eeg_checkset(
        {
            'data': EEG['data'],
            'nbchan': int(EEG['nbchan']),
            'pnts': int(EEG['pnts']),
            'trials': trials,
            'srate': float(EEG['srate']),
            'xmin': float(EEG['xmin']),
            'xmax': float(EEG['xmax']),
            'event': events,
            'epoch': [],
        },
        'eventconsistency',
    )
    EEG['event'] = checked['event']
    EEG['epoch'] = checked['epoch']
    return EEG


def _store_eeg_metadata_on_mne(inst, EEG, location_meta):
    ch_names = inst.ch_names
    info = inst.info
    info['description'] = _subject_text(EEG.get('setname')) or None
    meta = {field: deepcopy(EEG[field]) for field in _DATASET_FIELDS if field in EEG}
    etc = EEG['etc'] if isinstance(EEG.get('etc'), dict) else {}
    meta['etc'] = deepcopy(etc)
    subject_info = dict(etc.get('mne_subject_info', {}))
    subject_info.pop('his_id', None)
    # MAT files can return integer codes as doubles and empty fields as empty arrays.
    for key in ('first_name', 'middle_name', 'last_name'):
        if key in subject_info:
            subject_info[key] = _subject_text(subject_info[key])
    for key in ('id', 'sex', 'hand'):
        if key in subject_info:
            subject_info[key] = int(subject_info[key])
    for key in ('weight', 'height'):
        if key in subject_info:
            subject_info[key] = float(subject_info[key])
    if 'birthday' in subject_info:
        birthday = subject_info['birthday']
        subject_info['birthday'] = None if is_empty_value(birthday) else date.fromisoformat(birthday)
    if subject_info:
        info['subject_info'] = subject_info
    _set_mne_subject(inst, _eeg_subject(EEG))
    measurement = etc.get('mne_info', {})
    for key in _INFO_FIELDS:
        if key not in measurement:
            continue
        if key == 'meas_date':
            inst.set_meas_date(datetime.fromisoformat(measurement[key]))
        elif key == 'bads':
            info[key] = [name for name in np.atleast_1d(measurement[key]).tolist() if name in ch_names]
        else:
            info[key] = deepcopy(measurement[key])
    ref = EEG.get('ref')
    if not is_empty_value(ref) and str(ref) != 'common':
        mne = import_optional_dependency('mne', feature='eeg_eeg2mne')
        with info._unlock():
            info['custom_ref_applied'] = mne.io.constants.FIFF.FIFFV_MNE_CUSTOM_REF_ON

    locs = chanlocs_as_list(EEG.get('chanlocs'))
    meta['orig_ch_types'] = {
        name: (original, kind)
        for name, loc, kind in zip(ch_names, locs, inst.get_channel_types())
        if not is_empty_value(loc.get('type')) and (original := _subject_text(loc.get('type')))
    }
    meta['chan_refs'] = {name: deepcopy(loc['ref']) for name, loc in zip(ch_names, locs) if 'ref' in loc}
    meta.update(location_meta)

    weights = np.asarray(EEG.get('icaweights'))
    sphere = np.asarray(EEG.get('icasphere'))
    if weights.ndim == sphere.ndim == 2 and weights.size and sphere.size:
        indices = normalize_icachansind(EEG.get('icachansind'), nbchan=len(ch_names))
        if not indices.size:
            indices = np.arange(sphere.shape[1])
        winv = np.asarray(EEG.get('icawinv', []))
        if winv.ndim != 2 or not winv.size:
            winv = finite_pinv(finite_matmul(weights, sphere))
        meta['ica'] = dict(
            ch_names=[ch_names[i] for i in indices],
            icaweights=weights.copy(),
            icasphere=sphere.copy(),
            icawinv=winv.copy(),
        )
    info['temp'] = {**(info.get('temp') or {}), 'eegprep': meta}


def _apply_mne_metadata_to_eeg(EEG, inst):
    info = inst.info
    meta = (info.get('temp') or {}).get('eegprep', {})
    EEG.update({key: deepcopy(meta[key]) for key in _DATASET_FIELDS if key in meta})
    EEG['setname'] = str(info.get('description') or '')
    EEG['subject'] = _mne_subject(inst)
    etc = deepcopy(meta.get('etc', {}))
    etc.pop('mne_subject_info', None)
    etc.pop('mne_info', None)
    subject = dict(info.get('subject_info') or {})
    if subject.get('birthday') is not None:
        subject['birthday'] = subject['birthday'].isoformat()
    if subject.keys() - {'his_id'}:
        etc['mne_subject_info'] = deepcopy(subject)
    measurement = {key: deepcopy(info[key]) for key in _INFO_FIELDS if info.get(key)}
    if 'meas_date' in measurement:
        measurement['meas_date'] = measurement['meas_date'].isoformat()
    gsr_channels = [name for name, kind in zip(inst.ch_names, inst.get_channel_types()) if kind == 'gsr']
    if gsr_channels:
        measurement['gsr_channels'] = gsr_channels
    # Use MATLAB cell arrays so shorter names are not padded with spaces.
    for key in ('bads', 'gsr_channels'):
        if key in measurement:
            measurement[key] = np.array(measurement[key], dtype=object)
    if measurement:
        etc['mne_info'] = measurement
    EEG['etc'] = etc
    if 'ref' not in meta:
        mne = import_optional_dependency('mne', feature='eeg_mne2eeg')
        avg_ref = mne.io.constants.FIFF.FIFFV_PROJ_ITEM_EEG_AVREF
        if any(proj['active'] and proj['kind'] == avg_ref for proj in info['projs']):
            EEG['ref'] = 'average'
    EEG['chanlocs'], EEG['chaninfo'] = _mne_info_to_chanlocs_and_chaninfo(inst, meta)


def _eeg_ica_to_mne(EEG, info, mne):
    """Factor the EEGLAB unmixing matrix as in MNE's read_ica_eeglab."""
    saved = info['temp']['eegprep'].get('ica')
    if saved is None:
        return None
    unmixing = finite_matmul(EEG['icaweights'], EEG['icasphere'])
    check = finite_pinv(saved['icawinv'])
    if not np.allclose(unmixing, check, rtol=1e-6):
        unmixing = check
    u, s, v = svd(unmixing, full_matrices=False)
    # MNE forbids requesting a one-component fit, even for an imported solution.
    ica = mne.preprocessing.ICA(method='imported_eeglab', n_components=len(s) if len(s) > 1 else None)
    ica.current_fit = 'eeglab'
    ica.ch_names = saved['ch_names'].copy()
    ica.info = mne.pick_info(info, [info['ch_names'].index(name) for name in ica.ch_names])
    ica.n_pca_components = None
    ica.n_components_ = len(s)
    ica.pre_whitener_ = np.ones((len(ica.ch_names), 1))
    ica.pca_mean_ = np.zeros(len(ica.ch_names))
    ica.unmixing_matrix_ = u * s
    ica.pca_components_ = v
    ica.pca_explained_variance_ = s * s
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        ica._update_mixing_matrix()
    ica._update_ica_names()
    ica.reject_ = None
    return ica


def _mne_ica_to_eeglab_fields(ica, data, n_times, n_epochs, *, channel_scale=None):
    n_components = int(ica.n_components_)
    n_ica_channels = data.shape[0]
    prewhitener = _prewhitener_matrix(ica, n_ica_channels)
    pca_unmixing = finite_matmul(np.asarray(ica.unmixing_matrix_), np.asarray(ica.pca_components_)[:n_components])
    unmixing = finite_matmul(pca_unmixing, prewhitener)
    if channel_scale is not None:
        unmixing *= channel_scale
    sphere = np.eye(n_ica_channels)
    inverse_weights = finite_pinv(unmixing)
    activations_2d = finite_matmul(unmixing, data.reshape(n_ica_channels, -1, order="F"))
    activations = activations_2d.reshape(n_components, n_times, n_epochs, order="F")
    return unmixing, sphere, inverse_weights, activations


def _prewhitener_matrix(ica, n_channels):
    prewhitener = np.asarray(ica.pre_whitener_)
    if ica.noise_cov is not None:
        if prewhitener.shape != (n_channels, n_channels):
            raise ValueError("MNE ICA pre-whitener has incompatible shape")
        return prewhitener
    values = prewhitener.reshape(-1)
    if values.size == 1:
        return np.eye(n_channels) / float(values[0])
    if values.size != n_channels:
        raise ValueError("MNE ICA pre-whitener has incompatible shape")
    return np.diag(1.0 / values)


def _apply_ica_to_eeg(EEG, inst, ica):
    if ica is not None:
        indices = np.array([inst.ch_names.index(name) for name in ica.ch_names])
        EEG['icachansind'] = indices
        # Imported EEGLAB weights already act on microvolts.
        channel_scale = None
        if ica.current_fit != 'eeglab':
            types = inst.get_channel_types()
            channel_scale = [1e-6 if types[i] in _VOLTAGE_MNE_TYPES else 1.0 for i in indices]
        weights, sphere, inverse, activations = _mne_ica_to_eeglab_fields(
            ica, EEG['data'][indices], EEG['pnts'], EEG['trials'], channel_scale=channel_scale
        )
        EEG.update(
            icaweights=weights,
            icasphere=sphere,
            icawinv=inverse,
            icaact=activations.reshape((len(weights), *EEG['data'].shape[1:])),
        )
        if EEG_OPTIONS['option_scaleicarms']:
            scale_ica_to_rms_microvolt(EEG)
        return
    saved = (inst.info.get('temp') or {}).get('eegprep', {}).get('ica')
    if not saved or not set(saved['ch_names']).issubset(inst.ch_names):
        return
    indices = np.array([inst.ch_names.index(name) for name in saved['ch_names']])
    EEG['icachansind'] = indices
    for key in ('icaweights', 'icasphere', 'icawinv'):
        EEG[key] = saved[key].copy()
    unmixing = finite_matmul(EEG['icaweights'], EEG['icasphere'])
    activations = finite_matmul(unmixing, flatten_ica_data(EEG['data'][indices]))
    EEG['icaact'] = reshape_ica_activations(activations, EEG['pnts'], EEG['trials'])
