# POP_PRECOMP - Precompute STUDY measures

`pop_precomp` computes channel or component STUDY measures and stores them in
the STUDY dictionary using EEGLAB-compatible field names.

```python
STUDY, ALLEEG, com = pop_precomp(
    STUDY,
    ALLEEG,
    "channels",
    erp="on",
    spec="on",
    return_com=True,
)
```

Channel measures are stored in `STUDY.changrp`. A later call updates only
the requested measures on the selected channels. Component measures are stored
on the parent `STUDY.cluster[0]` entry until clustering support lands. Cached
fields include `erpdata`, `specdata`, `erspdata`, `itcdata`, and their matching
time/frequency axis fields.

EEGPrep stores measures in the `.study` JSON structure instead of EEGLAB
`.dat*` and `.ica*` sidecar files. This keeps runtime behavior standalone and
replayable from `eegprep-console`.

The selected STUDY design is recorded in measure metadata, but Phase 5b cached
arrays are dataset-level averages and are not split into EEGLAB design cells.

## The dialog

For channel measures, the two "Remove ICA" boxes remove components flagged
in each dataset and components in the selected clusters. Each component is
removed once. Spherical interpolation then fills missing channels using the
remaining signals and electrode locations. This box is checked by default.
The datasets stay unchanged. Check "Overwrite cached measures" after changing these settings
to replace cached measures. EEGPrep detects changes in dataset names, metadata
or order automatically, but you must also check this box if only the data changed in memory.

Checking a measure enables its parameter box, its "..." button and, for the
power spectrum and for ERSPs and ITCs, its "Test" button.

- "..." opens a small dialog for the parameters of that measure and writes the
  text back into the box.
- "Test" plots the measure for the first dataset, over its first 20 trials,
  with the parameters typed in the box: the spectrum of every channel (one line
  each), or the ERSP of the first channel. Nothing is stored.

Values proposed by the dialog:

| Measure | Key | Meaning | Default |
| --- | --- | --- | --- |
| ERPs | `rmbase` | Baseline `[min max]` in ms | none |
| Power spectrum | `specmode` | Spectral method | `'fft'`, or `'psd'` when a dataset has only one trial |
| Power spectrum | `logtrials` | Log power of single trials | `'off'` |
| ERSPs and ITCs | `cycles` | Wavelet cycles and factor (0 is FFT) | `[3 0.8]` |
| ERSPs and ITCs | `nfreqs` | Number of frequencies | `100` |
| ERSPs and ITCs | `ntimesout` | Number of time points | `200` |

For channel and component ERPs, `rmbase` selects the nearest sample
to each limit in milliseconds. Ties go to the earlier sample. Each trial's
baseline mean includes both endpoints. For example, at 128 Hz with a sample
at 0 ms, `[-200, 0]` includes 27 samples from −203.125 through 0 ms.
Use finite limits. An upper limit of Inf or NaN selects the whole epoch
when the lower limit maps past the first sample. If both limits map to
one sample and either limit is infinite, baseline correction raises an error.
Use `recompute="on"` to refresh previously saved ERPs.

ERSP averages use decibels by default. In the ERSP parameters, use
`'scale', 'abs'` for a linear power ratio or `'basenorm', 'on'` for signed
z scores. Use `'trialbase', 'on'` to correct each trial separately, or
`'trialbase', 'full'` to normalize each whole trial before applying the
baseline to the average. With trial correction off, `'baseline', NaN`
keeps raw power on the requested scale. Recompute after changing options
(`recompute="on"` in `std_precomp`).

If you omit ERSP or ITC parameters, `std_precomp` uses `cycles=[3, 0.5]`,
`padratio=1`, 200 time points and logarithmic spacing from 3 Hz to the
Nyquist frequency (half the sampling rate). A lower limit of 0 also becomes
3 Hz when the epoch is longer than the nominal 3 Hz window (1 s for three
cycles). On shorter epochs `newtimef` chooses the lower limit. It also
chooses the frequency count when you omit `nfreqs`.

The 3 Hz wavelet is about 11% longer than its nominal window (1.11 s for
three cycles). On epochs between these two lengths the computation stops with
a "Not enough data points" error, as in EEGLAB. Raise the lower limit, for
example `'freqs', [4 50]`, or use longer epochs.

Times requested with `timesout` must lie at least half a wavelet (about
0.56 s at 3 Hz) from each end of the epoch. When none does, the error gives
the interval that can be computed.

Ok keeps the dialog open and says why when EEGPrep cannot do what is checked:

- no measure is checked
- the datasets have different channels and spherical interpolation is unchecked
- the spectral method is not `'fft'` or `'psd'` (not available yet). "Test"
  refuses it as well.
- the parameter text of a checked measure cannot be read
- ERPs are checked and a dataset has only one trial
- ERSP or ITC is checked and a single epoch cannot be pooled

For component ERSP and ITC, put a single epoch first, followed by multiple
epochs for the same subject and session. Match the sampling rate, epoch
limits, ICA decomposition and selected components. Cluster plots pool
trials within each design cell. Select Recompute for older caches.

The power spectrum of a dataset with only one trial (continuous data) is
computed on 1 s epochs, one every 0.5 s, as in EEGLAB. For such a STUDY the
dialog proposes `'specmode', 'psd'`, the Welch spectrum.

## Differences from EEGLAB

EEGPrep matches interpolated channels by label even when you request a subset.
It counts a component shared by several selected clusters only once.

- The ERP image row is disabled in the window. From the command line, use
  `erpim="on"` to compute one image per dataset. Set the number of lines
  and the smoothing width in trials with `erpimparams`. Both default to 10.
- EEGLAB warns about single-trial datasets when the measure box is clicked.
  EEGPrep checks on Ok, with the other checks above.
- For ERSP and ITC, EEGLAB counts trials across all datasets from the same
  subject and session. EEGPrep requires at least two trials in each dataset.
- EEGLAB says that ERSP plus ITC requires disk space. EEGPrep writes no measure
  file, so it shows no such notice.
- When a continuous dataset leaves a single 1 s epoch, EEGLAB computes its
  spectrum but stops with an index error when it reads it back. EEGPrep reads it.
  When no 1 s epoch is left, both programs stop with an error. The EEGPrep one
  says that the dataset holds no 1 s epoch without a boundary event.
- The dialog does not keep single trials. Use `savetrials="on"` in a scripted
  call to keep them.

See also: POP_CHANPLOT, STD_PRECOMP, STD_READDATA
