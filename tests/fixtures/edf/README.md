# EDF and BDF recordings for the reader tests

Small public recordings for `tests/test_pop_readedf.py` (issue 1004 of sccn/eeglab, pull request 868 of sccn/eegprep).

- `test_utf8_annotations.edf`: from mne-testing-data (`EDF/test_utf8_annotations.edf`, https://github.com/mne-tools/mne-testing-data, BSD 3-Clause license). Written by the EDF test file generator of Teunis van Beelen: 11 signals at 200 Hz for 10 seconds, the last one a 50 Hz sine wave, and one EDF+ annotation.
- `test_edf_stim_channel.edf`: from MNE-Python (`mne/io/edf/tests/data/test_edf_stim_channel.edf`, https://github.com/mne-tools/mne-python, BSD 3-Clause license). 25 signals at 128 Hz, the last one a digital trigger input labeled `DIG DTRIG` with the values 0 and 100.
- `ds003343_sub-23_run-03_first2records.bdf`: the first 64,608 bytes (the header and two data records) of `sub-23/ses-01/eeg/sub-23_ses-01_task-fps_run-03_eeg.bdf` of OpenNeuro ds003343 version 2.0.1 (https://doi.org/10.18112/openneuro.ds003343.v2.0.1, CC0 license), not changed. 20 signals at 500 Hz. Its header gives a length of 4608 bytes while 20 signals need 5376, and the data start at byte 4608. The header still announces the 366 records of the whole file.
