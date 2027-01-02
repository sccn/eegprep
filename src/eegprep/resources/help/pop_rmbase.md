# pop_rmbase

Remove baseline means from continuous or epoched EEG data.

`pop_rmbase` subtracts the mean of selected baseline samples from each selected
channel. On continuous data with a numeric first event type, the correction
applies to the entire recording, even across a cut. A NaN in the baseline
makes the whole selected channel NaN. With a text first event type and a
boundary event, only the baseline samples in each segment are corrected.
With no events, the mean of multiple baseline samples ignores NaNs.
For epoched data, the selected baseline is removed separately from each epoch.
An empty dataset, including a zero-epoch result from epoching that selected no
events, is returned unchanged and a warning is logged.

With INFO logging enabled, `pop_rmbase` reports when it starts removing the
baseline. It also reports the search for discontinuities if the data are
continuous, the first event type is text, and a boundary event is present.

## Common usage

```python
EEG, com = pop_rmbase(EEG, timerange=[-200, 0], return_com=True)
EEG, com = pop_rmbase(EEG, pointrange=range(1, 51), chanlist=[1, 2], return_com=True)
```

Numeric channel and sample indices are EEGLAB-style 1-based values. Use
`timerange` in the units stored in `EEG["times"]`, which is normally
milliseconds for EEGLAB datasets.
