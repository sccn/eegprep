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

Frequency limits are converted into spectrum positions using the same linear
`floor` rule as EEGLAB's `eegthresh`, and a frequency band that selects no
position raises `ValueError`. The nominal axis is `[srate / (2 * pnts), srate / 2]`
with the FFT method and `[0, srate / 2]` with the multitaper method. With the FFT
method, because the nominal axis starts at `srate / (2 * pnts)` rather than the
first positive FFT bin `srate / pnts`, the lower limit can include the frequency
position just below it and the upper limit can include the position just above it
(by up to `srate / (2 * pnts)`). Both FFT and multitaper spectra are computed in
double precision regardless of the precision of the input data. Released EEGLAB
versions before sccn/eeglab#1052 compute spectra in the precision of `EEG.data`
(single precision by default), which can differ by about 0.1 dB near zero power.
