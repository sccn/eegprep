# POP_SAVESTUDY - Save an EEGPrep STUDY

`pop_savestudy` writes STUDY metadata, dataset references, and designs to a
MATLAB v6 `.study` file that EEGLAB can open. If the study exceeds the v6 size
limit, EEGPrep writes MATLAB v7.3.

You can save an existing `.study` file in a read-only folder if the file itself
is writable. In that case, EEGPrep overwrites the file in place, so interrupting
the final copy can damage it.

## Usage

```python
STUDY, ALLEEG, com = pop_savestudy(STUDY, ALLEEG, filename="demo.study", filepath="/data")
STUDY, ALLEEG, com = pop_savestudy(STUDY, ALLEEG, savemode="resave", resavedatasets="on")
```

The function returns the saved STUDY, the dataset list, and the history command.
The returned STUDY records `filename`, `filepath`, and `saved="yes"`. It keeps
the cached channel and cluster measures that `std_rmalldatafields` removes
from the copy written to disk.

By default, only the study file is written. With `resavedatasets="on"`, EEGPrep
also writes datasets marked `saved="no"` and marks them `"yes"` in the returned
`ALLEEG`. Datasets marked `"yes"` or `"justloaded"` keep their flags.
EEGLAB resaves a dataset marked `"justloaded"`, but EEGPrep skips it because
it has not changed since loading.

If EEGPrep cannot open an existing study file for writing, it raises
`ValueError` and leaves the file unchanged. Use **File > Save current study as**
to save a copy in a writable location.

To write JSON, use `fileformat="json"` or a `.json` filename.
`savemode="resave"` writes MATLAB at the existing study path, including when
the previous file contained JSON.

On macOS and Linux, the first save uses the system default permissions.
Saving again keeps the permission bits of the existing file.

See also: POP_LOADSTUDY, POP_STUDY
