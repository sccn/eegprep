# pop_chanedit

Edit channel-location metadata for the current EEG dataset.

Use `pop_chanedit(EEG, "changefield", [index, field, value])` to edit a
single channel using EEGLAB-facing 1-based channel indices. The editor
also supports channel insertion, deletion, channel-location file
load/save, and coordinate conversion between Cartesian, spherical, and
topographic fields. The `shrink` option records EEGLAB's display-only
topographic shrink factor on the first channel-location record.

Use `pop_chanedit(EEG, "lookup", filename)` to preserve the dataset's channel
order while filling coordinates from matching, case-insensitive labels in a
channel-location template. EEGPrep records the template filename and nose
direction in `EEG["chaninfo"]`; labels absent from the template remain in the
dataset without invented coordinates. The names `standard-10-5-cap385.elp`,
`standard_1005.elc`, and `standard_1005.ced` select the bundled DIPFIT BESA
and BEM templates without a path. Both BEM names read `standard_1005.elc` and
give the same coordinates: the file's nose points to +Y, so its coordinates
are turned to put the nose at +X, and `originalnosedir` records `+Y`.

The GUI presents the first channel in an EEGLAB-style channel editor. Type a
channel number and press Enter, or use the arrows, to show another channel.
The number stays inside 1 through the channel count. An edit is kept on the
channel you leave, and Ok records every edit in order.

With no channel locations, the first window offers to import a file.
If a stored fiducial has a theta value, even zero, the editor opens
directly on E1 instead.

Click **...** to choose a file, then **Ok** to load its channels in order.
Clear **Import file instead and erase all channels** to match labels instead.
Leave the field blank or click **Cancel** to open the editor on E1.
Cancel in the editor itself to keep the original dataset.

If you have channel labels but no coordinates, click **Ok** to look up the
labels in the selected template. To use your own file, click **Cancel** and
then **Read locations** in the editor.

**Read locations** imports a file in channel order. Choose the file, then use
**File format** to keep `autodetect` (use the file extension) or select a format.
For example, choose the BESA or EGI `.sfp` entry for an EGI Cartesian file
named `cap.xyz`. History records the choice as `'filetype' 'sfp'` or, for
automatic detection, `'filetype' 'autodetect'`. The list omits EEGLAB's `asc`
and `dat` formats.

In Python, pass an empty list to load locations without a dataset. Use
`locs, chaninfo, urchans = pop_chanedit([], "load", "cap.sfp")`.
In `eegprep-console`, the history command is included automatically, so use
`locs, chaninfo, urchans, command = pop_chanedit([], "load", "cap.sfp")`.
In Python, add `return_com=True` for the same four outputs.

Data channels are in `locs` and fiducials are in `chaninfo["nodatchans"]`.
Only `rplurchanloc` fills `urchans` (`urchanlocs`).

**Look up locs** matches the existing channel labels to a template. The editor
first offers a packaged montage for lookup if the channels have labels but no
usable position. A polar angle (theta), all three coordinates (X, Y and Z) or
both spherical angles are usable. The whole list is checked at once, so one
channel with X but without Y and Z also opens the prompt. Cancel keeps the
stored positions. No EEGLAB installation is needed.

The action buttons also provide 2-D/3-D plots, head-center optimization,
rotation, coordinate conversions, head-radius scaling, channel type/reference
labels, and file export. Transform axes accepts numeric vector assignments,
such as `TMP=X; X=-Y; Y=TMP`; arbitrary MATLAB/Python code and indexed assignments
are not supported. A transform leaves a channel without location as it is, and
a channel that stores no `sph_radius` uses the head radius 85, as in EEGLAB.
Unlike EEGLAB, a channel that has only polar coordinates is transformed too,
and a channel without location does not move the `theta` and `radius` of the
channels after it to the wrong channel.
Set reference changes metadata; use Re-reference to change
the data.

Insert/Append creates a non-data location, useful for a reference electrode.
It is stored in `EEG["chaninfo"]["nodatchans"]`. Deleting a data channel requires
`pop_select`. When the number of data-channel locations differs from the number
of data channels, all the edits of the call are ignored: a warning is logged
and the dataset is returned unchanged, as in EEGLAB. In the window, Ok asks for
confirmation first: Cancel returns to the window with the edits kept, Yes closes
it and ignores them. Cancel in the window itself discards metadata edits. A file
explicitly saved from the editor remains on disk.

Coordinates must be finite numbers or blank. In particular, `theta='abc'` is
rejected with a field-specific error, unlike the audited EEGLAB behavior.
Polar-only files use an 85 mm head radius when no physical radius is supplied.
A template lookup with no matching labels preserves existing coordinates.
