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
`pop_loadbv`. Channel references from the header stay on each channel, and the
dataset reference stays `common`. A BIDS `EEGReference` value is stored in
`EEG["etc"]["BIDS"]`. `bidsevent` can be `"replace"`,
`"merge"`, `"append"`, or disabled. `infer_locations` can infer channel
locations from known channel labels or a packaged montage resource.

For events and channels, EEGPrep first looks for a TSV with the same
`desc-` label as the recording, including any hash. If none matches, it
uses a shared TSV without a label. A recording without a label uses only
shared TSVs.

Set `bidsevent=False` to keep the recording's events. Epoched recordings
always keep their own events. The report names the events TSV when EEGPrep
skips it for an epoched recording.

BIDS electrode positions are converted to EEGLAB's ALS frame
by the orientation the BIDS coordinate-systems appendix gives `EEGCoordinateSystem`.
A frame with no orientation there, such as `Other`, leaves the positions unapplied
and adds a warning to the import report.

Use `pop_importbids` or `bids_preproc` when you need to scan or process a whole
BIDS dataset.

See also: POP_IMPORTBIDS, POP_EXPORTBIDS, BIDS_PREPROC
