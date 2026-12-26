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
`"merge"`, `"append"`, or disabled. `infer_locations` can infer channel
locations from known channel labels or a packaged montage resource.

BIDS electrode positions are converted to EEGLAB's ALS frame
by the orientation the BIDS coordinate-systems appendix gives `EEGCoordinateSystem`.
A frame with no orientation there, such as `Other`, leaves the positions unapplied
and adds a warning to the import report.

For an epoched recording, BIDS event onsets count from the first sample of the
first trial with the trials end to end, and each imported event gets
`epoch = floor(latency / pnts) + 1` unless the table provides an `epoch` column.
As in EEGLAB, the formula assigns the last sample of each trial to the next
trial, so the loader drops an event on the final sample because its trial
number exceeds `trials`.

Use `pop_importbids` or `bids_preproc` when you need to scan or process a whole
BIDS dataset.

See also: POP_IMPORTBIDS, POP_EXPORTBIDS, BIDS_PREPROC
