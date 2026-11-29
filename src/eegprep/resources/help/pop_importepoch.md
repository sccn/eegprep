# POP_IMPORTEPOCH - Import epoch metadata

`pop_importepoch` imports one row of metadata per epoch from a text table or a
two-dimensional Python sequence.

Usage:

```python
EEG = pop_importepoch(EEG, "epochs.tsv", ["condition", "rt"])
EEG, com = pop_importepoch(
    EEG,
    rows,
    ["epoch", "response", "rt"],
    "latencyfields", ["rt"],
    "typefield", "response",
    "timeunit", 1e-3,
    return_com=True,
)
```

The number of imported rows must match `EEG["trials"]`; as in EEGLAB, a dataset
with a single trial accepts a one-row table. On such a dataset `EEG["epoch"]` stays
empty and the imported values are kept in the events only; the events of a
continuous recording are replaced, as in EEGLAB. By default, prior events are cleared and a `TLE` event is
created at time zero in every epoch. `typefield` supplies those event types.
Every name in `latencyfields` creates another event per epoch; corresponding
`durationfields` values are optional and use the same `timeunit`. Event
latencies remain 1-based absolute sample positions, while `EEG["epoch"]` also
contains the imported row metadata and derived epoch-relative event fields.

Use `headerlines` to skip leading file rows and `clearevents="off"` to retain
existing epoched events. Existing continuous-style events without an `epoch`
field cannot be retained because they cannot be associated with imported rows.

See also: POP_IMPORTEVENT, POP_EPOCH

Call `pop_importepoch(EEG)` for epoch import options. File input requires column names in `fieldlist`; set `headerlines=1` for a header row. The GUI defaults to seconds (`timeunit=1`); direct calls default to samples (`1 / EEG["srate"]`).
