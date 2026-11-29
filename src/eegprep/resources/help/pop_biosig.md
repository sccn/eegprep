# POP_BIOSIG - Import EDF, BDF, and GDF files through MNE-IO

Choose a BDF or EDF entry under File > Import data > Using EEGPrep functions
and plugins to load EDF, BDF, or GDF recordings with `pop_biosig`. EEGPrep uses MNE-Python in place of the
BIOSIG toolbox. Install the readers with `pip install "eegprep[mne]"`.

EEGPrep reads the selected data with `mne.io.read_raw_edf`,
`mne.io.read_raw_bdf`, or `mne.io.read_raw_gdf` and returns an EEG structure.
`pop_biosig` applies the reference and event options. For BioSemi BDF files,
EEGPrep's own `openbdf` and `readbdf` read the `Status` channel to decode
trigger events.

Usage:

```python
EEG = pop_biosig("recording.edf")
EEG, com = pop_biosig("recording.bdf", return_com=True)
EEG = pop_biosig("recording.edf", blockrange=[30, 60])
EEG = pop_biosig("recording.edf", "blockrange", [30, 60])
```

`blockrange=[start, stop]` loads a half-open time interval in seconds: the
sample at `start` is included and the sample at `stop` is not. The stop time is
clamped to the recording duration. Status decoding reads the BDF records that
overlap that interval.

BioSemi BDF import decodes the `Status` channel with `bdfeventmode`. The
default `4` stores a trigger at each rising edge of the lower 16 bits and
ignores samples whose epoch bit is set. Modes 1, 2, 3, 4, 5, 6, 7, 8, and 99
are accepted; any other value raises `ValueError`. Modes 3 and 5 keep each
trigger code on the edge that produced it. `importevent` defaults to `on` and
replaces file annotations with those triggers; `off` leaves the annotations in
place. Triggers are read from the file's `Status` channel even when
`channels` leaves it out. `rmeventchan` defaults to `on` and removes
`Status`; `off` keeps it.
Values other than `on` and `off` raise `ValueError`.

Use `pop_loadbv` for BrainVision, `pop_mffimport` for EGI MFF, `pop_loadcnt`
for Neuroscan CNT, or `pop_loadset` for EEGLAB `.set` files.

See also: POP_IMPORTDATA, POP_LOADSET

Use `gui=True` for channel/range/event/reference options. References are 1-based indices in the loaded channels after Status removal. `importannot="off"` suppresses annotations independently of marker-event import. `memorymapped="on"` stores the imported samples in a temporary mapping. Install readers with `pip install "eegprep[mne]"`. Python readers expose calibrated continuous data; MATLAB mexSLOAD and overflow/uncalibrated options do not apply.
