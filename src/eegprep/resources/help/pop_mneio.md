# Import a recording with MNE

Choose **File...** for a raw recording such as an EDF, BDF, BrainVision header, or FIF file. Choose **Folder...** for a recording stored as a directory, such as an EGI MFF or CTF dataset. MNE selects the reader from the name.

EEG, EOG, ECG, EMG, intracranial EEG, and other bioelectric channels are imported in microvolts. Other channel types keep MNE's units. MNE annotations become events, with sample 1 at the start of the recording. BioSemi trigger codes stay in the Status channel. Choose the BDF entry under Using EEGPrep functions and plugins to decode them into events. The import keeps channel labels and types. Electrode coordinates from an MNE montage are currently omitted. The GUI and console share the imported dataset and command history.

From a script, pass the recording path and any format-specific MNE arguments, for example `EEG = pop_mneio("recording.edf", exclude=["ECG"])`. Install the optional readers from the extension manager or with `pip install "eegprep[mne-io]"`.
