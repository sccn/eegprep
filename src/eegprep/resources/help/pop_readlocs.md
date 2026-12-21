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

Use `return_com=True` to get the replayable console command together with the
loaded channel locations.

Example:

```python
chanlocs, com = pop_readlocs("standard-10-5-cap385.elp", return_com=True)
EEG["chanlocs"] = chanlocs
```
