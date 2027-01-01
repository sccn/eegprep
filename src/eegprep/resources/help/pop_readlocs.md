# pop_readlocs

Read an electrode or channel-location file into an EEGPrep `chanlocs` list.

Call `pop_readlocs()` to choose a text file. Check **Predefined format** and
set **Header lines** to the number of rows to skip. The window shows up to
ten rows after the header. Choose **custom** to set each column from its list.
Use **ignore** or **not def** for columns you do not want to import.

Click **Preview** to check the electrode labels on a head map. Click **Import**
to return the locations. Cancelling either window returns an empty list and,
if requested, an empty history command.

Pass a file name to skip both windows or read a binary file.
`pop_readlocs(filename)` calls `readlocs`. It
supports common channel-location text formats such as `.locs`, `.ced`, `.sfp`,
`.xyz`, `.sph`, `.elp`, `.elc`, and tab-separated files, plus packaged montage
resources when they are supplied explicitly.

For an `.elc` file, import stops if a row in `Positions` lacks three numbers
for X, Y and Z or contains `NaN` in those columns. Correct the coordinates
or remove both the position and its matching label and update `NumberPositions`.

For Brainstorm channel files (`.mat`), EEGPrep keeps the original units, uses
the first coil for each MEG channel and appends available NAS, LPA and RPA
fiducials. If a channel has an empty `Loc`, EEGPrep keeps its name and type
with blank coordinates. EEGLAB stops reading the file in this case.

FieldTrip layouts can be text files (`.lay`) or MATLAB files (`.mat` with
`lay` or `layout`). For text files, EEGPrep uses the name starting in column
six so channels can be matched by name. EEGLAB uses column one, which EEGPrep
uses only when the name is missing. Rows named `COMNT` and `SCALE` are kept
as channels.

**Do not use FieldTrip layout coordinates for source localization.** The
three dimensional coordinates are projected from a flat layout onto a sphere
of radius 85. They do not measure sensor positions.

Use `return_com=True` to get the replayable console command together with the
loaded channel locations.

Example:

```python
chanlocs, com = pop_readlocs("standard-10-5-cap385.elp", return_com=True)
EEG["chanlocs"] = chanlocs
```
