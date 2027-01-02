# POP_WRITEEEG - Export EEG data to EDF/BDF/GDF

`pop_writeeeg` writes the current dataset to an external EEG file format.

Usage:

```python
com = pop_writeeeg(EEG, "recording.edf")
com = pop_writeeeg(EEG, "recording.bdf", "TYPE", "BDF")
com = pop_writeeeg(EEG, "recording.gdf", "TYPE", "GDF")
```

For epoched data, File > Export first asks whether to concatenate the epochs.
Select a file name, then choose EDF, GDF, or BDF in the format list. The history command is
`pop_writeeeg(EEG, 'file', 'TYPE', 'EDF');` with no `LASTCOM` prefix. EDF and
BDF keep the original sample count and every event annotation. EEGLAB pads the
same recording up to the next whole data record (one second when the recording
is longer than 1000 samples) and fills the extra samples with the digital
minimum. Samples use the
standard 16-bit and 24-bit ranges. GDF uses float64 samples, so signal values
are not quantized;
numeric event types and sample timing are stored in the GDF event table. Since
GDF event types are uint16 codes, free-text labels receive file-local codes and
raise a warning that reports the mapping. GDF stores a missing event duration
as one sample and an explicit zero or NaN as zero, as in EEGLAB.
Use `pop_saveset` for EEGPrep/EEGLAB
`.set` files and `pop_exportbids` for BIDS folder output.

Writing EDF and BDF files needs `pyedflib`, which every install includes except Pyodide
(it has no `pyedflib` build); GDF output does not need it.

See also: POP_SAVESET, POP_EXPORTBIDS
