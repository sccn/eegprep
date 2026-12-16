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

Channel measures are stored in `STUDY.changrp`. Component measures are stored
on the parent `STUDY.cluster[0]` entry until clustering support lands. Cached
fields include `erpdata`, `specdata`, `erspdata`, `itcdata`, and their matching
time/frequency axis fields.

EEGPrep stores measures in the `.study` JSON structure instead of EEGLAB
`.dat*` and `.ica*` sidecar files. This keeps runtime behavior standalone and
replayable from `eegprep-console`.

The selected STUDY design is recorded in measure metadata, but Phase 5b cached
arrays are dataset-level averages and are not split into EEGLAB design cells.

## The dialog

Checking a measure enables its parameter box, its "..." button and, for the
power spectrum and for ERSPs and ITCs, its "Test" button.

- "..." opens a small dialog for the parameters of that measure and writes the
  text back into the box.
- "Test" plots the measure for the first dataset, over its first 20 trials,
  with the parameters typed in the box: the spectrum of every channel (one line
  each), or the ERSP of the first channel. Nothing is stored.

Parameter keys:

| Measure | Key | Meaning | Default |
| --- | --- | --- | --- |
| ERPs | `rmbase` | Baseline `[min max]` in ms | none |
| Power spectrum | `specmode` | Spectral method | `'fft'`, or `'psd'` when a dataset has only one trial |
| Power spectrum | `logtrials` | Log power of single trials | `'off'` |
| ERSPs and ITCs | `cycles` | Wavelet cycles and factor (0 is FFT) | `[3 0.8]` |
| ERSPs and ITCs | `nfreqs` | Number of frequencies | `100` |
| ERSPs and ITCs | `ntimesout` | Number of time points | `200` |

Ok keeps the dialog open and says why when EEGPrep cannot do what is checked:

- no measure is checked
- one of the two "Remove ICA" boxes is checked (not available yet)
- the datasets do not have the same channels (EEGPrep does not interpolate
  channels while precomputing yet)
- the spectral method is not `'fft'` or `'psd'` (not available yet). "Test"
  refuses it as well.
- the parameter text of a checked measure cannot be read
- ERPs, ERSPs or ITCs are checked and a dataset has only one trial
- the power spectrum is checked with `'fft'` and a dataset has only one trial
  (EEGPrep does not cut continuous data into 1 s epochs yet). For such a
  STUDY the dialog proposes `'specmode', 'psd'`, the Welch spectrum

## Differences from EEGLAB

- The ERP-image row is disabled: EEGPrep has no ERP-image precompute.
- EEGLAB warns about single-trial datasets when the measure box is clicked.
  EEGPrep checks on Ok, with the other checks above.
- EEGLAB says that ERSP plus ITC requires disk space. EEGPrep writes no measure
  file, so it shows no such notice.
- The dialog does not keep single trials. Use `savetrials="on"` in a scripted
  call to keep them.

See also: POP_CHANPLOT, STD_PRECOMP, STD_READDATA
