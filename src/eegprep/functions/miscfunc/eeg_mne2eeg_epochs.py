"""MNE epochs to EEGLAB dataset conversion utilities."""

from .eeg_mne2eeg import eeg_mne2eeg


def eeg_mne2eeg_epochs(epochs, ica):
    """Convert MNE epochs and a fitted ICA to an EEG dataset.

    Same as ``eeg_mne2eeg(epochs, ica=ica)``. Data and ``icaact`` are in
    microvolts, channel positions in metres and ``times`` in milliseconds.
    See ``eeg_mne2eeg`` for how events, the subject and metadata are converted.

    Parameters
    ----------
    epochs : mne.BaseEpochs
        MNE epochs object.
    ica : mne.preprocessing.ICA
        Fitted MNE ICA object.

    Returns
    -------
    dict
        EEG dataset dictionary.
    """
    return eeg_mne2eeg(epochs, ica=ica, feature="eeg_mne2eeg_epochs")
