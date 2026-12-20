POP_REJSPEC - Reject epochs by spectral power.

Usage:

    EEG, rejected = pop_rejspec(EEG, icacomp, "elecrange", [1], "threshold", [-30, 30])
    EEG, command = pop_rejspec(EEG, return_com=True)

Set `icacomp=1` for data channels and `icacomp=0` for ICA activations.
Threshold and frequency limits can be supplied as EEGLAB-style vectors.

Marks are stored in `rejfreq`/`rejfreqE` or `icarejfreq`/`icarejfreqE`.

Multitaper power is converted to decibels with `10*log10`, as in the EEGLAB
develop branch since November 2026. Before, EEGLAB used the natural log there, so the same
numeric threshold marked more epochs. On `eeglab_data_epochs_ica.set`,
15–30 Hz at ±35 dB or ±30 dB marks no data epoch and no component epoch in
both programs. FFT spectra use `10*log10` in both.
