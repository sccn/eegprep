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
replayed session keeps its history. Its last line updates the main window
that is on screen and opens a new one only when there is none.
In a `.py` file, a MATLAB comment that follows a command, such as the
`% this tracks ...` text of the `EEG.etc.eeglabvers` line, becomes a Python
`#` comment. A line that Python can parse is kept as Python, so `x = 7 % 3`
stays a modulo and a double-quoted string keeps its text. A line with a
keyword argument or a `['name']` index was typed as Python, and its strings
and its `#` comment are kept. In any other
line a backslash inside a string is an ordinary character, as in MATLAB, so a
Windows folder such as `'C:\data\'` ends at its closing quote.

See also: POP_RUNSCRIPT, EEGH
