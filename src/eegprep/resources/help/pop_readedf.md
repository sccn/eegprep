# Import EDF, EDF+, BDF and BDF+ files

`pop_readedf` reads a European Data Format file (`.edf`, EDF or EDF+) or a BioSemi file (`.bdf`, BDF or BDF+) with EEGPrep's own reader. Nothing has to be installed: BioSig and MNE are not used. The samples are those EEGLAB's `pop_biosig` returns.

- EDF+ and BDF+ annotations become events. An annotation at 0 seconds is at the first sample (latency 1).
- The rising edges of a BioSemi `Status` channel become events, and the channel is removed.
- The records of an EDF+D or BDF+D file are joined as in EEGLAB. Each gap gets a `boundary` event half a sample before the first sample after the gap, whose duration is the missing time in samples (not rounded, and NaN where two records overlap). A difference of less than one sample between two records is not a gap. A warning gives the number of gaps.
- Channels stored at different sampling rates are repeated up to their common rate, as in EEGLAB.
- A file shorter than its header announces is read up to its last complete record.

Use File > Import data > Using EEGPrep functions and plugins > From EDF/EDF+/BDF/BDF+ files (EEGPrep reader). For a GDF file, or for the BioSig options (channel selection, reference, BioSemi trigger modes), use `pop_biosig`.

The File menu records `EEG = pop_readedf('file.edf');`.
