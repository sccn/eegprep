"""Save EEGPrep/EEGLAB-style command history scripts."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.adminfunc.eeg_hist import _history_text
from eegprep.functions.miscfunc.matlab_inputs import cell_items, is_cell
from eegprep.functions.popfunc._pop_utils import format_history_value

SESSION_REDRAW = "eegprep.eeglab('redraw', workspace=globals())"
MATLAB_SESSION_START = "[ALLEEG EEG CURRENTSET ALLCOM] = eeglab;"
MATLAB_SESSION_REDRAW = "eeglab redraw;"
PYTHON_IMPORTS = ["import eegprep", "from eegprep import *"]
PYTHON_EMPTY_WORKSPACE = "ALLEEG, EEG, CURRENTSET, STUDY, CURRENTSTUDY = [], {}, 0, None, 0"


def pop_saveh(
    allcoms: str | list[str] | np.ndarray,
    filename: str | Path = "eegprephist.m",
    filepath: str | Path = ".",
) -> str:
    """Save dataset or session command history to a script file.

    A list or MATLAB cell is session history (``ALLCOM``), written one command
    per line in order and followed by a GUI redraw. A string or character
    array, empty or not, is dataset history (``EEG.history``). A ``.py``
    filename translates each command to Python; other suffixes keep the
    recorded MATLAB syntax and, for a session, EEGLAB's start and redraw lines.
    """
    path = Path(filepath) / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    session_commands = _history_commands(allcoms)
    is_session = session_commands is not None
    is_python = path.suffix.lower() == ".py"
    if not is_session:
        commands = _history_text(allcoms).splitlines()
    elif is_python:
        commands = session_commands
    else:
        commands = [MATLAB_SESSION_START, *session_commands, MATLAB_SESSION_REDRAW]
    comment = "#" if is_python else "%"
    lines = [
        f"{comment} EEGPrep history file generated on {date.today().isoformat()}",
        f"{comment} ------------------------------------------------",
    ]
    if is_python:
        lines += PYTHON_IMPORTS
        if any("np." in command for command in commands):
            lines.append("import numpy as np")
        if is_session:
            # The replayed session keeps its history: ALLCOM holds the commands as they were recorded.
            lines += [PYTHON_EMPTY_WORKSPACE, "ALLCOM = [", *(f"    {command!r}," for command in commands), "]"]
        lines += [_console_python_command(command) for command in commands]
        if is_session:
            # pop_newset left LASTCOM on an earlier command: it is the last one of the session.
            lines += ["LASTCOM = ALLCOM[-1]" if commands else "LASTCOM = ''", SESSION_REDRAW]
    else:
        lines += commands
    path.write_text("".join(f"{line}\n" for line in lines), encoding="utf-8")
    target = "ALLCOM" if is_session else "EEG.history"
    return f"pop_saveh({target}, {format_history_value(path.name)}, {format_history_value(str(path.parent))});"


def _history_commands(allcoms: Any) -> list[str] | None:
    # pop_saveh.m: only a cell array is session history (iscell(allcoms)).
    if is_cell(allcoms):
        return [str(item) for item in cell_items(allcoms)]
    if isinstance(allcoms, list):
        return [str(item) for item in allcoms]
    return None
