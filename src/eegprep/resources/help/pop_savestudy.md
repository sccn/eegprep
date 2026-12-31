# POP_SAVESTUDY - Save an EEGPrep STUDY

`pop_savestudy` writes STUDY metadata, dataset references, and designs to a
MATLAB v6 `.study` file that EEGLAB can open. If the study exceeds the v6 size
limit, EEGPrep writes MATLAB v7.3.

## Usage

```python
STUDY, ALLEEG, com = pop_savestudy(STUDY, ALLEEG, filename="demo.study", filepath="/data")
STUDY, ALLEEG, com = pop_savestudy(STUDY, ALLEEG, savemode="resave", resavedatasets="on")
```

The function returns the saved STUDY, the dataset list, and the history command.
The returned STUDY records `filename`, `filepath`, and `saved="yes"`. It keeps
the cached channel and cluster measures that `std_rmalldatafields` removes
from the copy written to disk.

If the file name is a symbolic link, EEGPrep writes the linked file and keeps
the link. The returned STUDY and the history command keep the name you gave.
If the linked file is read-only or its folder is missing, EEGPrep stops with an
error and leaves the study file and the link unchanged.

By default, only the study file is written. With `resavedatasets="on"`, EEGPrep
also writes datasets marked `saved="no"` and marks them `"yes"` in the returned
`ALLEEG`. Datasets marked `"yes"` or `"justloaded"` keep their flags.
EEGLAB resaves a dataset marked `"justloaded"`, but EEGPrep skips it because
it has not changed since loading.

To write JSON, use `fileformat="json"` or a `.json` filename.
`savemode="resave"` writes MATLAB at the existing study path, including when
the previous file contained JSON.

On macOS and Linux, the first save uses the system default permissions.
Saving again keeps the permission bits of the existing file.

See also: POP_LOADSTUDY, POP_STUDY
