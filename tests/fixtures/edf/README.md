# EDF recordings for the last channel rule

Two small public recordings for `tests/test_pop_readedf.py` (issue 1004 of sccn/eeglab, pull request 868 of sccn/eegprep).

- `test_utf8_annotations.edf`: from mne-testing-data (`EDF/test_utf8_annotations.edf`, https://github.com/mne-tools/mne-testing-data, BSD 3-Clause license). Written by the EDF test file generator of Teunis van Beelen: 11 signals at 200 Hz for 10 seconds, the last one a 50 Hz sine wave, and one EDF+ annotation.
- `test_edf_stim_channel.edf`: from MNE-Python (`mne/io/edf/tests/data/test_edf_stim_channel.edf`, https://github.com/mne-tools/mne-python, BSD 3-Clause license). 25 signals at 128 Hz, the last one a digital trigger input labeled `DIG DTRIG` with the values 0 and 100.
