"""MNE to EEG conversion functions."""

from eegprep.extras import import_optional_dependency

from ..adminfunc.eeg_checkset import eeg_checkset
from ..popfunc.eeg_emptyset import eeg_emptyset
from ._eeg_mne import (
    _consistent_durations,
    _mne_raw_events_to_eeg_events,
    _mne_epochs_to_eeg_events,
    _apply_ica_to_eeg,
    _apply_mne_metadata_to_eeg,
    _scale_channels,
    _rebuild_epoch_structure,
    _restore_numeric_event_types,
)


def _mne_events_to_eeglab_events(raw_or_epochs):
    """Convert MNE annotations or events to EEGLAB event records.

    Durations are stored in samples. When any duration is nonzero, every event
    has ``duration``, with 0 for a zero duration. An integer event type is
    restored only when ``str(int(text))`` reproduces the text, and a float
    only when ``str(float(text))`` does.
    """
    events = []
    if (
        hasattr(raw_or_epochs, 'annotations')
        and raw_or_epochs.annotations is not None
        and len(raw_or_epochs.annotations) > 0
    ):
        return _mne_raw_events_to_eeg_events(raw_or_epochs)
    if hasattr(raw_or_epochs, 'events') and raw_or_epochs.events is not None:
        for ev in raw_or_epochs.events:
            latency = int(ev[0]) + 1  # sample index, 1-based
            event_type = None
            if hasattr(raw_or_epochs, 'event_id'):
                for name, code in raw_or_epochs.event_id.items():
                    if code == ev[2]:
                        event_type = str(name)
                        break
            if event_type is None:
                event_type = str(ev[2])
            events.append({'latency': latency, 'type': event_type})
    return _consistent_durations(_restore_numeric_event_types(events))


def eeg_mne2eeg(raw, *, ica=None, feature="eeg_mne2eeg"):
    """Convert an MNE Raw or Epochs object to an EEG dataset.

    ``info['subject_info']['his_id']`` is copied to ``EEG['subject']``. For
    epochs, the time-locking event is placed at time 0 and other events whose
    onset falls in ``[xmin, xmax + 1/srate)`` are kept. ``eeg_checkset`` builds
    ``EEG['epoch']``. Annotation durations are stored on ``event['duration']``
    in samples (seconds times ``srate``). When any duration is nonzero, every
    event has that field, and a zero duration is 0. Recordings with no
    durations omit the field. An integer type is restored only when
    ``str(int(text))`` reproduces the text, so ``'001'`` stays ``'001'``. A
    float type is restored only when ``str(float(text))`` reproduces the text,
    so ``'2.50'`` stays ``'2.50'``. A non-numeric type keeps every type as text.

    The urevent table and ``event['urevent']`` do not survive. Boolean,
    non-finite, and non-scalar event fields do not survive. Annotation fields
    ``onset``, ``description``, ``ch_names``, and ``hed_string`` cannot be
    stored as extra event fields.

    Parameters
    ----------
    raw : mne.io.BaseRaw | mne.BaseEpochs
        MNE Raw or Epochs object.
    ica : mne.preprocessing.ICA | None
        Fitted decomposition to import in place of any stored EEG decomposition.

    Returns
    -------
    dict
        EEG data structure.
    """
    mne = import_optional_dependency("mne", feature=feature)
    if not isinstance(raw, (mne.io.BaseRaw, mne.BaseEpochs)):
        raise TypeError('Expected an MNE Raw or Epochs object')
    epoched = isinstance(raw, mne.BaseEpochs)
    data = raw.get_data().transpose(1, 2, 0) if epoched else raw.get_data()
    EEG = eeg_emptyset()
    EEG.update(
        saved='no',
        nbchan=len(raw.ch_names),
        pnts=data.shape[1],
        trials=data.shape[2] if epoched else 1,
        srate=float(raw.info['sfreq']),
        xmin=float(raw.times[0]),
        xmax=float(raw.times[-1]),
        data=_scale_channels(data, raw.get_channel_types(), 1e6),
    )
    _apply_mne_metadata_to_eeg(EEG, raw)
    events = _mne_epochs_to_eeg_events(raw) if epoched else _mne_events_to_eeglab_events(raw)
    EEG['event'] = events
    _apply_ica_to_eeg(EEG, raw, ica)
    EEG = eeg_checkset(EEG)
    if epoched:
        return _rebuild_epoch_structure(EEG)
    EEG['event'] = events
    return EEG
