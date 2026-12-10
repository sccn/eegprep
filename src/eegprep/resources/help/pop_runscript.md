# POP_RUNSCRIPT - Run a history script

`pop_runscript` runs a `.py`, `.m`, or `.txt` history script in the supplied
namespace.

Usage:

```python
com = pop_runscript("history.py", namespace)
com = pop_runscript("eegprephist.m", namespace)
```

Python `.py` scripts run as written. MATLAB `.m` and `.txt` history scripts
load EEGPrep functions into the script namespace and translate each command line
with the console history converter before any line executes. If any line in a
`.m` or `.txt` script cannot be translated to valid Python, nothing runs.

In `.m` and `.txt` scripts, `[ALLEEG EEG CURRENTSET ALLCOM] = eeglab;` resets
the workspace variables (`ALLEEG`, `EEG`, `CURRENTSET`, `STUDY`, and
`CURRENTSTUDY`) and fills `ALLCOM` with the recorded command lines of the file.
`eeglab redraw` or `eeglab('redraw')` updates `LASTCOM` when a session start
line is present and refreshes the main window from the script workspace.

When run from `File > History scripts > Run script`, the GUI passes a namespace
seeded from the current session and copies the updated workspace back into the
shared GUI and console session. If the script leaves `ALLEEG` empty and sets
`EEG` to a dataset with data, EEGPrep stores `EEG` as dataset 1 with
`CURRENTSET = 1`.

Syntax errors, unsupported history lines, and runtime failures include the
script filename, line number, failing command as written in the file, and
underlying error message.

See also: POP_SAVEH, EEGH
