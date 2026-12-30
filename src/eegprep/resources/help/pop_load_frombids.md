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
in which case it keeps the reference from the file. The dataset reference
stays `common`. A BIDS `EEGReference` value is stored in
`EEG["etc"]["BIDS"]`. An `_eeg.json` sidecar applies to `EEG["etc"]["BIDS"]`
only when it has the recording's full `desc-` label, hash included, or no
`desc-` label. `bidsevent` can be `"replace"`,
`"merge"`, `"append"`, or disabled.
If the table has no usable rows, `"replace"` warns when it clears stored
events, while `"merge"` and `"append"` add nothing.

`infer_locations` can infer channel
locations from known channel labels or a packaged montage resource.

With `bidschanloc=True`, a `recording-head` file uses its own
`electrodes.tsv` if available, then a shared table. The selected table
determines which `coordsystem.json` applies. A head table can use a shared
JSON file, but a shared table cannot use a recording specific JSON file.
For both lookups, recording, task and run labels must match the source
or be absent. Among files with the same recording priority, the most
matching task and run labels win.

If no compatible table exists or `bidschanloc=False`, the recording keeps
its embedded positions. Without a compatible JSON file, the importer warns
and tries to infer units. It keeps the embedded positions if inference fails.

BIDS electrode positions are converted to EEGLAB's ALS frame
by the orientation the BIDS coordinate-systems appendix gives `EEGCoordinateSystem`.
A frame with no orientation there, such as `Other`, leaves the positions unapplied
and adds a warning to the import report.

On a dataset whose `DatasetType` is `"derivative"`, `pop_load_frombids` stores
derivative BIDS entities such as `desc` in `EEG["etc"]["BIDS"]` and prefers
sidecars with the same `desc` before falling back to shared sidecars.

Use `pop_importbids` or `bids_preproc` when you need to scan or process a whole
BIDS dataset.

See also: POP_IMPORTBIDS, POP_EXPORTBIDS, BIDS_PREPROC
