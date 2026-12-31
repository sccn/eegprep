# POP_LOAD_FROMBIDS - Load one EEG file from a BIDS dataset

`pop_load_frombids` loads a supported EEG recording from a BIDS dataset and
applies BIDS metadata, channel, and event information when available.

Usage:

```python
EEG = pop_load_frombids("sub-01/eeg/sub-01_task-rest_eeg.set")
EEG, report = pop_load_frombids(
    "sub-01/eeg/sub-01_task-rest_eeg.set",
    return_report=True,
)
```

Supported data files include EEGLAB `.set`, EDF, BDF, and BrainVision `.vhdr`
files. BrainVision headers, including vectorized binary data, are read with
`pop_loadbv`. Each channel uses the text in the `reference` column of
`channels.tsv` unless the column is absent or the cell is blank or `n/a`,
in which case it keeps the reference from the file. For BrainVision, EDF, and BDF,
the dataset uses the first channel's reference or `common` if that channel
has none. The sidecar `EEGReference` value is stored in
`EEG["etc"]["BIDS"]`. An `_eeg.json` sidecar applies to `EEG["etc"]["BIDS"]`
only when it has the recording's full `desc-` label, hash included, or no
`desc-` label. `bidsevent` can be `"replace"`,
`"merge"`, `"append"`, or disabled.
If the table has no usable rows, `"replace"` warns when it clears stored
events, while `"merge"` and `"append"` add nothing.

`infer_locations` can infer channel
locations from known channel labels or a packaged montage resource.

BIDS electrode positions are converted to EEGLAB's ALS frame
by the orientation the BIDS coordinate-systems appendix gives `EEGCoordinateSystem`.
A frame with no orientation there, such as `Other`, leaves the positions unapplied
and adds a warning to the import report.

On a dataset whose `DatasetType` is `"derivative"`, `pop_load_frombids` stores
derivative BIDS entities such as `desc` in `EEG["etc"]["BIDS"]` and prefers
sidecars with the same `desc` before falling back to shared sidecars.

The selected event column supplies the event type even if `events.tsv`
also has a column named `type`. If the table has no `trial_type` column,
the importer saves the extra `type` values as `trial_type`.

Extra columns in `events.tsv` filled entirely with `n/a` appear as `NaN`
on every imported event in `EEG["event"]` and `EEG["urevent"]`. In an
epoched recording, an `n/a` in the `epoch` column leaves the event
unassigned to any trial.

Use `pop_importbids` or `bids_preproc` when you need to scan or process a whole
BIDS dataset.

See also: POP_IMPORTBIDS, POP_EXPORTBIDS, BIDS_PREPROC
