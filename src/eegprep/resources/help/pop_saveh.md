# POP_SAVEH - Save command history

`pop_saveh` writes dataset or session history to a script file.

Usage:

```python
com = pop_saveh(ALLCOM, "eegprephist.m", ".")
```

The main-window History scripts menu can save the current dataset history or
the full session command list. Session history files end with a line that
shows the datasets of the script in the GUI after running it:
`eegprep.eeglab('redraw', workspace=globals())` in a `.py` file,
`eeglab redraw;` in a `.m` file. A `.py` filename writes the commands
translated to Python; any other suffix keeps the recorded MATLAB commands.
A session `.py` file also sets `ALLCOM` to the recorded commands, so the
replayed session keeps its history.
In a `.py` file, a MATLAB comment that follows a command, such as the
`% this tracks ...` text of the `EEG.etc.eeglabvers` line, becomes a Python
`#` comment. A line that Python can parse is kept as Python, so `x = 7 % 3`
stays a modulo.

See also: POP_RUNSCRIPT, EEGH
