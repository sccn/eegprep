# POP_EDITOPTIONS - Edit EEGPrep options

`pop_editoptions` updates EEGPrep's EEGLAB-style option registry.

File > Preferences controls disk storage of inactive datasets, the default
MATLAB `.set` file format (`option_saveversion6`: MATLAB v6 when checked,
MATLAB v7.3 HDF5 when unchecked; keep MATLAB v6 checked for portable files
that Octave can read), numerical boundary events, and native file dialogs.

These EEGLAB options have no meaning in Python and are not in the window:

- Two-file saving: EEGPrep saves a new dataset in one file. Use
  `pop_saveset(..., savemode="twofiles")` for a `.fdt` sidecar.
- Saving fields as individual variables (the 2021 format): always on.
- EEG object, HTML in graphics, additional MATLAB toolboxes: MATLAB features.
- Show all menu items from previous EEGLAB versions: set `option_allmenus`
  from a script instead.
- Memory-mapped arrays: not a preference in Python. Use
  `pop_loadset(..., memmap=True)` to map a `.fdt` sidecar.
- Single precision: set `option_single` from a script. With `1` (the default)
  functions return `EEG["data"]` and `EEG["icaact"]` in single precision, so a
  dataset saved and loaded again equals the one in memory. With `0` they stay
  in double precision.
- RMS scaling of ICA activities: always on.
- Show advanced options and plugins pending approval: nothing to show.

Their keys stay in `EEG_OPTIONS` with their defaults, so EEGLAB scripts and
saved option files still load. `pop_saveset` and `pop_loadset` do not read
the two-file or memory-map keys.

The greyed preferences have no effect in EEGPrep: STUDY parallel processing
(off, since EEGPrep would use Python multithreading rather than MATLAB's
parallel toolbox), ICA caching, remembered folders, startup update checks,
and STUDY cache size. Their registry values remain available to scripts but
do not change these workflows. Use explicit function arguments where
available. Use Help > Check for EEGPrep updates to check manually.

GUI changes are saved to `~/.eegprep/options.json` and restored on the next
launch. Cancel leaves current and saved preferences unchanged. MATLAB's
`eeg_options.m` is not modified.

If the options file is a symbolic link, EEGPrep writes to the linked file
and keeps the link. The target folder must exist. If the linked file
already exists, it must be writable.

Programmatic calls accept named options:

```python
com = pop_editoptions(option_allmenus=1)
com = pop_editoptions("option_storedisk", 1)
com = pop_editoptions(option_native_dialogs=0)
com = pop_editoptions(option_allmenus=1, persist=True)
```

Scripted changes are process-local unless `persist=True`. When opening or saving
an existing writable options file, `pop_editoptions` prints
`Using option file in directory <folder>`. When a completed call changes no
option value, it prints `pop_editoptions: Options were not modified`. Native
file-dialog overrides passed to the launcher still take precedence over the
global setting.

See also: EEG_OPTIONS
