# POP_IMPORTBIDS - Import BIDS EEG data

`pop_importbids` loads one or more supported EEG files from a BIDS dataset or a
single BIDS EEG file. To import a folder from the GUI, choose **File > Import BIDS folder to STUDY**.

With BIDS metadata enabled, `EEG["subject"]` holds the BIDS folder name,
such as `sub-02`, and `EEG["etc"]["BIDS"]["subject"]` holds the label `02`.

Usage:

```python
EEG = pop_importbids("sub-01/eeg/sub-01_task-rest_eeg.set")
STUDY, ALLEEG = pop_importbids("bids_root")
STUDY, ALLEEG, com = pop_importbids("bids_root", return_com=True)
```

When importing a study, EEGPrep looks for `sub-*` folders directly under
the study root, and for the folders that `participants.tsv` names. Put each
EEG recording directly in the `eeg` folder of its subject or session, such as
`sub-01/eeg` or `sub-01/ses-1/eeg`. EEGPrep ignores copies in folders such as
`old/sub-01` and `sub-01/old` along with their events. Shared EEG JSON files
(`*_eeg.json`) at the study, subject and session levels still apply. For a
folder without the `sub-` prefix, only those inside that folder apply. Keep the
events, channels and electrodes files next to the recording: EEGPrep does not
read them from the levels above and gives no warning.

A single file returns that dataset. A directory returns `(STUDY, ALLEEG)`:
EEGPrep scans for supported EEG files, copies each dataset into
`derivatives/eeglab` (or `outputdir`), and writes a `.study` file there. The
raw BIDS folder is not modified. The File menu import shows the options
dialog first: study name, channel locations, the events column used as the
event type, and optional task, session, run, and subject filters. The event
type popup lists fields from visible `events.tsv` files with `value` first.
The menu lists `trial_type` and `type` in any letter case as one choice,
`trial_type`. Choosing it reads `trial_type` in each file or `type` if
that file has no `trial_type` column.
The menu excludes onset, duration, sample, stim_file and response_time. Without an
event type field, BIDS event import starts unchecked and the popup shows `n/a`. Those task,
session, run, and recording choices are a popup and listboxes filled by
scanning the folder. "Import only the following participant indices" takes
1-based positions in `participants.tsv`, or in the sorted `sub-*` folders
when that file is missing. `2` selects the second participant. A value that
is not a positive whole number, or that is past the end of the list, raises
an error that names `pop_importbids` and shows the valid range. The history
command records the numbers, for example `'subjects', [1 2]`. A folder import
records `[STUDY ALLEEG] = pop_importbids(...)` and does not pass
`return_study`. It includes the selected recordings, task, sessions, and
runs. Options given as arguments are recorded too, except `dtype`,
`numeric_null`, `verbose`, and `return_report`. A session, task, or recording
chosen by number is recorded by name. Running that command again rebuilds the same study. Passing
`subjects=[1, 2]` to `pop_importbids` uses those same 1-based indices, so the
recorded command imports the same participants. For subjects, sessions, runs,
tasks and recordings, a NumPy array selects the same files as a list with
the same values. An index outside the list
raises an error that names `pop_importbids` and the valid range. The event
type defaults to the `value` column. `trial_type` is used when `value` is
absent. `bidstask` accepts one task name or a list of task names. The study
task is that name, or those names joined by a comma and a space. `tasks` is
another name for `bidstask` that selects the same files and sets the same
study task, and `bidstask` is used when both are given.

Use `sessions="ses-pre"` or `sessions="pre"` for one session and a list such
as `sessions=["ses-pre", "ses-post"]` for several. Both direct calls and the
dialog record the folder names in history, for example `'sessions', {'ses-pre'}`,
so EEGLAB can replay the selection.

If a filter matches no file, the import stops with an error before writing
anything, even when no file has the requested entity.

`EEG["session"]` is the position of the session folder among all of the
participant's `ses-*` folders, sorted by name and numbered from 1.
`EEG["run"]` is the run number in the filename. Both values appear in
`STUDY["datasetinfo"]`. The original session label stays in
`EEG["etc"]["BIDS"]["session"]` and in the derivative path
`sub-XX/ses-YY/eeg`. Files without a session folder stay in `sub-XX/eeg`.

For example, with `ses-post` and `ses-pre`, importing only `ses-pre` gives
session 2. EEGLAB numbers the filtered list and gives session 1.

Like EEGLAB, EEGPrep assigns session 1 when there is no session folder
and run 1 when there is no run label. These defaults replace any values
stored in the file. Export omits the session label if every subject has
one session. The same rule applies independently to runs.

EDF and BDF files are decoded by EEGPrep itself, with the calibration and
events of `pop_biosig`, and need no optional library. The records of an EDF+D or BDF+D
file with gaps are joined as in EEGLAB, without marking the gaps, and channels
at different sampling rates are repeated up to their common rate. TSV and JSON sidecars are decoded
as UTF-8, and a leading UTF-8 BOM is ignored. A TSV that is not valid UTF-8 is
decoded as Latin-1, so a `0xB5` units byte stays µ. A dataset imported this way
can be saved with `pop_saveset`.

See also: POP_EXPORTBIDS, POP_LOAD_FROMBIDS
