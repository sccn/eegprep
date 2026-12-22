"""EEG to MNE conversion functions."""

import numpy as np

from eegprep.extras import import_optional_dependency

from ..adminfunc.eeg_getdatact import dataset_data
from ._eeg_mne import (
    _apply_eeg_events_to_mne,
    _build_mne_info_and_montage,
    _eeg_continuous_events_to_annotations,
    _eeg_ica_to_mne,
    _epoch_events_and_ids,
    _scale_channels,
    _store_eeg_metadata_on_mne,
)


def eeg_eeg2mne(EEG, *, return_ica=False, feature="eeg_eeg2mne"):
    """Convert an EEG dataset to an MNE Raw or Epochs object.

    Continuous data becomes Raw. Epoched data becomes Epochs. ``EEG['subject']``
    is stored as ``info['subject_info']['his_id']``. Events whose onset falls in
    ``[xmin, xmax + 1/srate)`` are kept with the time-locking event.
    ``event['duration']`` values, in samples, become annotation durations in
    seconds. On the way back, every event includes ``duration`` when any
    duration is nonzero, and a zero duration is 0.

    The urevent table and ``event['urevent']`` do not survive. Boolean,
    non-finite, and non-scalar event fields do not survive. Annotation fields
    ``onset``, ``description``, ``ch_names``, and ``hed_string`` cannot be
    stored as extra event fields. Recordings with no durations omit the field.

    Parameters
    ----------
    EEG : dict
        EEG data structure. Voltage channels are in microvolts.
    return_ica : bool
        Also return an MNE ICA object, or None when no decomposition is present.

    Returns
    -------
    mne.io.BaseRaw | mne.BaseEpochs
        MNE object for the dataset. With return_ica=True, returns a pair
        of this object and the decomposition.

    Raises
    ------
    ValueError
        If an epoch has no events. The message names that epoch, 1-based.
    """
    mne = import_optional_dependency("mne", feature=feature)
    epoched = int(EEG.get('trials', 1) or 1) > 1
    if epoched:
        events, event_id = _epoch_events_and_ids(EEG)
    info, location_meta = _build_mne_info_and_montage(EEG, mne)
    data = dataset_data(EEG)
    if data.ndim == 1:
        data = data[np.newaxis, :]
    scaled = _scale_channels(data, info.get_channel_types(), 1e-6)
    xmin = float(EEG.get('xmin', 0.0) or 0.0)
    if epoched:
        inst = mne.EpochsArray(
            scaled.transpose(2, 0, 1), info, events=events, event_id=event_id, tmin=xmin, baseline=None, verbose=False
        )
        _apply_eeg_events_to_mne(inst, EEG)
    else:
        if scaled.ndim == 3:
            scaled = scaled.squeeze(axis=2)
        srate = info['sfreq']
        first_samp = int(round(xmin * srate))
        inst = mne.io.RawArray(scaled, info, first_samp=first_samp, copy='auto', verbose=False)
        inst.set_annotations(_eeg_continuous_events_to_annotations(EEG, srate, first_samp, mne))
    _store_eeg_metadata_on_mne(inst, EEG, location_meta)
    if return_ica:
        return inst, _eeg_ica_to_mne(EEG, inst.info, mne)
    return inst
