# POP_LOADSET - Load an EEGLAB dataset

`pop_loadset` loads EEGLAB/EEGPrep `.set` datasets into an EEG dictionary.

Usage:

```python
EEG = pop_loadset()  # choose the file in a window
EEG = pop_loadset("sample.set")
EEG, com = pop_loadset("sample.set", return_com=True)
metadata = pop_loadset("sample.set", loadmode="info")
channel_10 = pop_loadset("sample.set", loadmode=10)
```

By default, `pop_loadset` checks the dataset. Pass `check="off"` with
`loadmode="info"` or a channel selection to keep stored values such as
`xmax` without correction. Stored counts such as `nbchan` can then be floats,
so run `eeg_checkset(EEG)` before processing. A full load always checks the
dataset.

By default, `pop_loadset` logs `pop_loadset(): loading file <path> ...` at INFO
level before reading the file. Pass `verbose="off"` to hide this message.
In a script, use `import logging` and `logging.basicConfig(level=logging.INFO)`
before importing EEGPrep to see it.

Called without a file name, `pop_loadset` opens the file chooser and returns
`None` (or `(None, "")` with `return_com=True`) if it is cancelled. Without a
display it raises an error that asks for the file name. `return_com=True` also
returns the history command that reloads the same file, for example
`EEG = pop_loadset('filename', 'sample.set', 'filepath', '/data');`.

`loadmode="info"` loads the dataset metadata while leaving `EEG["data"]` as
the stored data filename when that sidecar exists, or `"in set file"` when the
samples are stored in the `.set`. Sample data stays on disk until
`eeg_checkset(EEG, "loaddata")`, `eeg_retrieve`, or a function that needs the
samples loads it, and `icaact` and the ICA weights stay as stored until then.
A numeric array already stored in the `.set` is loaded even if `datfile` names
a missing `.fdt`. An integer or sequence loads only those channels using
EEGLAB's 1-based channel numbers and clears the ICA fields, which no longer
describe the selected channel matrix.

A length-1 channel, sample, or trial axis is kept. A one-channel recording
reloads as `(1, pnts)`, and a one-component or one-channel ICA matrix stays
two-dimensional, including a 1-by-1 sphere. A multi-dimensional cell or
struct array keeps its MATLAB shape. Empty arrays keep the dimensions stored
in the file, so `[]` stays 0-by-0. A saved dataset stores `icaact` as `[]`.
Continuous `icaact` reloads as `(ncomp, pnts)` after it is recomputed from
the decomposition and the data. Event and channel indices load as integers,
and integral `run` and `session` labels stay integers.

When a version 6 or 7 `.set` file stores each field separately and includes
`times`, both `chanlocs` and `event` must be present. They can be empty.
If either field is missing, `pop_loadset` reports the file as incomplete.
Restore an intact copy or save the dataset again from its source.

`check` and `verbose` accept `"on"` or `"off"` in any letter case, or a Python
boolean (`True` or `False`). Any other value raises a `ValueError`.

With `memmap=True`, two-file datasets saved with an
`.fdt` sidecar load through a NumPy-compatible memory map. Single-file `.set`
datasets still load into memory.

The main-window "Load existing dataset" action stores the loaded dataset in
the shared `EEGPrepSession`, updates `EEG`, `ALLEEG`, and `CURRENTSET`, and
records the load command in history.

See also: POP_SAVESET, LOADSET
