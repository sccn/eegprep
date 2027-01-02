# POP_SAVESET - Save an EEG dataset

`pop_saveset` saves an EEGPrep/EEGLAB-style EEG dictionary as a `.set` file.

Usage:

```python
pop_saveset(EEG, "cleaned.set")
pop_saveset(EEG, "cleaned.set", savemode="twofiles")
pop_saveset(EEG, "cleaned.set", version="7.3")
```

By default, `pop_saveset` follows `EEG_OPTIONS["option_saveversion6"]`:
`version="6"` (uncompressed MAT5) when `1`, or `version="7.3"` (HDF5) when
`0`. Pass `version="6"`, `version="7"` (compressed MAT5), or `version="7.3"`
to override the preference for a single call. Keep the default `"6"` format
for portable `.set` files when Octave compatibility is needed, as Octave
cannot be assumed to read MATLAB v7.3 files. MATLAB v7.3 files are also larger
and slower to write when a dataset has many events, because HDF5 stores each
event field as a separate object.

`savemode="twofiles"` writes a `.set` header and an EEGLAB-style `.fdt`
float32 sidecar. `EEG_OPTIONS["option_savetwofiles"]` is not read.

With `savemode="resave"`, saving to the original `.set` path keeps the
existing `.fdt` or legacy `.dat` layout, even after processing mapped data.
Saving a two-file dataset to a new `.set` path writes a new `.fdt` file.

Earlier versions misread `.dat` samples.
Recreate affected `.fdt` files from the original `.set` and `.dat` pair.

Resave only writes a dataset that already has a `.set` filename.
A dataset imported from `.vhdr`, `.edf`, or any other raw file has not been
saved yet: pass a `.set` path, or use File > Save current dataset as. Resave
will not replace the original recording. Any other filename is stored as
`.set`, including a name whose extension is not `.set`.

A plain save of a new dataset writes one `.set` file with the data inside.
A dataset loaded from a `.set` and `.fdt` pair keeps its two files.
A missing parent folder is created. If the path still cannot be written,
`pop_saveset` raises an error and leaves the dataset unsaved.

On macOS and Linux, the first save uses the system default permissions.
When you save again, each existing file keeps its permission bits and a new
`.fdt` inherits the permissions of the existing `.set`.
You need read and write access to an existing `.set` file and write access
to any `.fdt` file you replace. These checks apply to regular files and
the targets of symbolic links. If either check fails, `pop_saveset`
raises `ValueError` and leaves both files unchanged.

If either `.set` or `.fdt` is a symbolic link, the save keeps the link and
writes to its target. The dataset keeps the name you gave it. For example,
saving through `s.set` writes `s.fdt` beside the link unless `s.fdt` is
itself a link. Read-only linked files cannot be saved. For a locked DataLad
file, run `datalad unlock` first.

The saved dataset stores `icaact` as `[]`. The dataset kept in memory still
has its activations, and loading the file recomputes them.

The main-window save actions update dataset `filename`, `filepath`, and
`saved` metadata and record the save command in session history. File >
Resave current dataset(s) on a never-saved dataset opens Save as instead of
writing over the source file. Save current dataset as asks before replacing
the `.set` file that will be written. A typed name such as `test.edf` is
stored as `test.set`. Resaving multiple selected datasets requires each
dataset to already have a `.set` filename.

See also: POP_LOADSET
