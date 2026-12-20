POP_REJCHAN - Reject bad channels by summary statistics.

Usage:

    EEG, indices, measure = pop_rejchan(EEG, "measure", "kurt", "threshold", 5)
    EEG, command = pop_rejchan(EEG, return_com=True)

Scripted calls use EEGLAB's default absolute threshold of `400` when
`threshold` is omitted. The interactive dialog supplies its own normalized
default threshold of `5`.

Supported measures are probability, kurtosis, spectrum, and standard deviation.
The spectrum measure is the spectrum `pop_spectopo` computes (one-second windows,
in dB, one value per Hz), kept from the frequency nearest to the lower limit of
`freqrange` to the one nearest to its upper limit. Frequencies from about 10 Hz
before the point where the mean spectrum falls below -20 dB are dropped as filtered
out. The measure of a channel is its highest value, normalized over the channels
when `norm` is `"on"`. With two thresholds, `[min max]`, a channel is rejected when
its lowest value is below `min` or its highest value is above `max`.
On continuous data with boundary events, EEGLAB computes the spectrum of each
continuous portion on its own. EEGPrep does not do this yet: it computes one
spectrum across the boundaries, so the spectrum measure of such data differs
from EEGLAB's.
The standard deviation measure uses the channels of `elec` only, where EEGLAB uses
every channel of the dataset.
Use `indexonly="on"` to return candidate channel indices without removing them.

Channel indices in commands and dialogs are EEGLAB-facing 1-based indices.
