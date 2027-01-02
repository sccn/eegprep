# POP_LOAD_FROMBIDS - Load one EEG file from a BIDS dataset

`pop_load_frombids` loads a supported EEG recording from a BIDS dataset and
applies BIDS metadata, channel, and event information when available.

With BIDS metadata enabled, `EEG["subject"]` holds the BIDS folder name,
such as `sub-02`, and `EEG["etc"]["BIDS"]["subject"]` holds the label `02`.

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

`eventtype` selects the column in `events.tsv` that supplies event labels.
If you request a column other than `type` and the table lacks `trial_type`,
the importer first renames `type` to `trial_type`. This lets
`eventtype="trial_type"` use those values as labels. If the requested column
is still missing, labels come from `type` when the table contains both
`type` and `trial_type`. Otherwise the labels are empty.

With `bidschanloc=True`, a `recording-head` file uses its own
`electrodes.tsv` if available, then a shared table. The selected table
determines which `coordsystem.json` applies. A head table prefers a head
JSON file, then a shared one. A shared table prefers a shared JSON file.
The importer first looks for a JSON file with the table's `space` label
or with no label if the table has none. If only another space is available,
it warns, uses that file for the axes and infers units from the positions.
The importer prefers a matching recording label, then the most matching
task and run labels.

If no match or shared file exists, the importer can use a file for a
different task or run. It can also use a labeled file when the source
has no recording label. Among fallback files, a matching recording still
takes priority over a shared file. A warning names the file used.
A head recording never takes positions or units from a file labeled
`recording-arm`. A labeled table never takes units from another recording.

If no compatible table exists or `bidschanloc=False`, the recording keeps
its embedded positions. Without a compatible JSON file, the importer warns
and tries to infer units. It keeps the embedded positions if inference fails.

BIDS electrode positions are converted to EEGLAB's ALS frame
by the orientation the BIDS coordinate-systems appendix gives `EEGCoordinateSystem`.
A frame with no orientation there, such as `Other`, leaves the positions unapplied
and adds a warning to the import report.

A recognized type name in a channel label overrides the type in
`channels.tsv`, regardless of case. For example, `EOG1` is imported as
`EOG` even when listed as `EEG`. Selecting only EEG channels excludes it.
When the loader looks up missing positions, it searches the shortened label
described below, so `Fp1-EOG1` stays `EEG`.

On a dataset whose `DatasetType` is `"derivative"`, `pop_load_frombids` stores
derivative BIDS entities such as `desc` in `EEG["etc"]["BIDS"]` and prefers
sidecars with the same `desc` before falling back to shared sidecars.

Use `pop_importbids` or `bids_preproc` when you need to scan or process a whole
BIDS dataset.

When lookup runs because all positions are missing, channel labels lose
the first hyphen and everything after it. Use `Cz` to select `Cz-REF` after
lookup. The suffix stays if positions already exist, `infer_locations=False`,
or the loaded metadata identifies EGI equipment (`Manufacturer` contains
`EGI` or `ManufacturersModelName` contains `GES`, ignoring case).

See also: POP_IMPORTBIDS, POP_EXPORTBIDS, BIDS_PREPROC
