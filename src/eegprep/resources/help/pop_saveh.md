# POP_SAVEH - Save command history

`pop_saveh` writes dataset or session history to a script file.

Usage:

```python
com = pop_saveh(ALLCOM, "eegprephist.m", ".")
```

The main-window History scripts menu can save the current dataset history or
the full session command list. Session history files end with a line that
reopens the GUI after running the history script: `eegprep.eeglab()` in a
`.py` file, `eeglab redraw;` in a `.m` file. A `.py` filename writes the
commands translated to Python; any other suffix keeps the recorded MATLAB
commands.
In a `.py` file, a MATLAB comment that follows a command, such as the
`% this tracks ...` text of the `EEG.etc.eeglabvers` line, becomes a Python
`#` comment.

See also: POP_RUNSCRIPT, EEGH
