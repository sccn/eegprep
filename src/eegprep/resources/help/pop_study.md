# POP_STUDY - Create or edit a STUDY

`pop_study` creates a new STUDY or edits an existing STUDY from loaded `ALLEEG`
datasets or `.set` files selected in the dialog.

Usage:

```python
STUDY, ALLEEG, com = pop_study(
    STUDY,
    ALLEEG,
    name="Oddball",
    task="auditory",
    notes="Initial STUDY",
    return_com=True,
)
```

All `std_editset` options (`commands`, `updatedat`, `savedat`, `resave`,
`filename`, `filepath`, `addchannellabels`, `rmclust`, and `inbrain`) are
accepted in script calls.

In the dialog, browsing or entering a `.set` file loads its header and fills
subject, session, run, condition, and group with `All comp.` selected. Every
dataset row with a filename requires a subject code on `Ok`. Use `<` and `>` to
browse ten datasets per page, and `Clear` to remove a row on `Ok`. `Cancel`
discards edits across all pages.

`Select by r.v.` opens the dipole residual-variance pre-selection dialog and
updates component selections across ICA groups via `eeg_dipselect` (in-brain
filtering is not implemented yet and falls back to residual variance with a
warning). Each row's component button opens a component list for datasets with
an ICA decomposition and applies the selection to rows sharing the same
subject, session, and run.

When component clusters exist, `Delete cluster information` must be checked
before editing filenames, sessions, or component selections. If any dataset
lacks channel locations, `pop_study` asks whether to generate numeric channel
labels (`1`, `2`, ...) and resave the datasets. A raw BIDS file outside
`derivatives/` is never overwritten. When every dataset is such a file and its
`channels.tsv` lists every channel, EEGPrep takes the labels from there and adds standard
coordinates when the labels match a known montage, and saves the dataset under
`derivatives/eeglab` at the same relative path. The STUDY then points to that copy.

On the main window, creating or editing a STUDY sets `CURRENTSTUDY` to 1 and
keeps `STUDY`, `ALLEEG`, and the `eegprep-console` workspace synchronized.

See also: STD_EDITSET, EEG_DIPSELECT, POP_STUDYWIZARD, POP_STUDYERP, POP_STUDYDESIGN, POP_SAVESTUDY
