# POP_EXPORTBIDS - Export EEG datasets to BIDS

`pop_exportbids` writes one or more EEGPrep datasets to a minimal BIDS EEG
folder with EEGLAB `.set` files and sidecar tables.

For imported BIDS data, export uses the first dataset's description and
recording settings and the first recording of each participant for their row.
The imported license takes precedence over `license`. Edits in the task and
participant windows override imported values. Removing a participant column
also removes its description from the export. The original README is kept
without an added title. To write CHANGES, supply `changes`.

Usage:

```python
output_dir = pop_exportbids(EEG, "bids_out")
output_dir, com = pop_exportbids([EEG1, EEG2], "bids_out", return_com=True)
```

The exporter writes `dataset_description.json`, `README`, `participants.tsv`,
`*_eeg.json`, channel tables, electrode tables, `*_coordsystem.json`, event
tables, and EEG dataset files. Event tables have `onset`, `duration`, `sample`,
and `value`. `sample` is `latency - 1` (zero based) and keeps decimals as MATLAB
`num2str` writes them, so latency `129.00875` is written `128.0087`. A numeric
event type is written as `1`, not `1.0`. Electrode and
coordinate-system file names omit `task-` and `desc-`.

`pop_exportbids(EEG, folder)` writes that dataset from memory. The File menu
offers BIDS import only. `pop_exportbids(EEG, gui=True)` opens the
output-folder dialog, and `pop_exportbids(ALLEEG, gui=True, require_study=True,
study=STUDY)` exports every dataset of a loaded study and refuses to run
without one, as EEGLAB's menu does. Each dataset is written under
`EEG.subject`, or `STUDY.datasetinfo` subject when the dataset subject is
empty. A dataset with neither set raises an error that
names `pop_exportbids` and tells you to add the subject. One dataset with no
subject still uses the `subject` argument. `createids=True` (the anonymized-ID
checkbox) assigns `sub-001`, `sub-002`, and so on, one id per subject, and
`participants.tsv` has one row per subject. A task name cannot contain
a space or an underscore.

The export includes the `ses-` folder and label only if at least one
subject has multiple sessions. It includes `run-` only if at least one
subject has multiple runs. Each rule applies to the whole study. For
example, if every subject has only `ses-02` and `run-03`, the export
omits both labels.

A blank session becomes the position of the dataset among those of its
subject, numbered from 1, and a blank run becomes 1. Numeric
values are written without padding (`ses-1`, `run-2`). Text labels such as
`"01"` are kept as they are.

The export wizard opens with `Continue`. It then shows 10 numbered files per page, with a `browse` header and no header over the `Clear` column. Each row has a browse button and a `Clear` button that empties that row.

The dialog records a command that includes the dataset list, task, license,
changes, and createids, so running it in `eegprep-console` repeats the export.
EEGLAB leaves this command empty (`pop_exportbids.m` lines 247-252).

See also: POP_IMPORTBIDS, BIDS_PREPROC

For a STUDY export, the saved task name is used. If the STUDY has no task name, enter it in the next dialog. The CHANGES box accepts multiple lines.
