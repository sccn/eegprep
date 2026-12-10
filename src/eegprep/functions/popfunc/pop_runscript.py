"""Run EEGPrep history scripts."""

from __future__ import annotations

import ast
import re
from pathlib import Path
from typing import Any

from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.functions.popfunc.pop_saveh import (
    MATLAB_SESSION_REDRAW,
    MATLAB_SESSION_START,
    PYTHON_EMPTY_WORKSPACE,
    PYTHON_IMPORTS,
    SESSION_REDRAW,
)

_START_LHS, _START_RHS = MATLAB_SESSION_START.rstrip(";").split("=", 1)
_START_NAMES = _START_LHS.strip().strip("[]").split()
_SESSION_START_RE = re.compile(
    r"\[\s*"
    + r"(?:\s*,\s*|\s+)".join(re.escape(name) for name in _START_NAMES)
    + r"\s*\]\s*=\s*"
    + re.escape(_START_RHS.strip())
    + r"\s*;?"
)

_REDRAW_FN, _REDRAW_ARG = MATLAB_SESSION_REDRAW.rstrip(";").split()
_SESSION_REDRAW_RE = re.compile(
    re.escape(_REDRAW_FN)
    + r"(?:\s+"
    + re.escape(_REDRAW_ARG)
    + r"|\s*\(\s*['\"]"
    + re.escape(_REDRAW_ARG)
    + r"['\"]\s*\))\s*;?"
)


def pop_runscript(filename: str | Path, namespace: dict[str, Any] | None = None) -> str:
    """Run a ``.py``, ``.m``, or ``.txt`` history script.

    Python files are executed as written. MATLAB and text history is translated
    with the same converter the console uses, including the session start and
    redraw lines written by :func:`~eegprep.pop_saveh`. Syntax, translation, and
    runtime errors report the filename, line number, and failing command.
    """
    path = Path(filename)
    exec_globals = {} if namespace is None else namespace
    suffix = path.suffix.lower()
    if suffix == ".py":
        text = path.read_text(encoding="utf-8")
        _compile_and_exec(text, path, text.splitlines(), exec_globals)
    elif suffix in {".m", ".txt"}:
        _run_history_lines(path, exec_globals)
    else:
        raise ValueError(
            f"pop_runscript: {path.name} is not a .py, .m, or .txt history script. "
            "Save the history as one of those files with File > Save history, then run it again."
        )
    return f"LASTCOM = pop_runscript({format_history_value(path)});"


def _is_comment_or_blank(line: str) -> bool:
    return not line or line.startswith("%") or line.startswith("#")


def _is_session_start(line: str) -> bool:
    return _SESSION_START_RE.fullmatch(line) is not None


def _is_session_redraw(line: str) -> bool:
    return _SESSION_REDRAW_RE.fullmatch(line) is not None


def _run_history_lines(path: Path, namespace: dict[str, Any]) -> None:
    raw_lines = path.read_text(encoding="utf-8").splitlines()
    has_start = any(_is_session_start(raw.strip()) for raw in raw_lines)
    recorded_commands = (
        [
            raw
            for raw in raw_lines
            if not _is_comment_or_blank(stripped := raw.strip())
            and not _is_session_start(stripped)
            and not _is_session_redraw(stripped)
        ]
        if has_start
        else []
    )
    python_lines: list[str] = []
    unsupported: list[tuple[int, str]] = []
    for number, raw in enumerate(raw_lines, start=1):
        line = raw.strip()
        if _is_comment_or_blank(line):
            python_lines.append("")
            continue
        if _is_session_start(line):
            python = f"{PYTHON_EMPTY_WORKSPACE}; ALLCOM = {recorded_commands!r}"
        elif _is_session_redraw(line):
            python = f"LASTCOM = ALLCOM[-1] if ALLCOM else ''; {SESSION_REDRAW}" if has_start else SESSION_REDRAW
        else:
            python = _console_python_command(line)
        if not python.strip():
            python_lines.append("")
            continue
        if "\n" in python or "\r" in python:
            unsupported.append((number, line))
            continue
        try:
            ast.parse(python)
        except SyntaxError:
            unsupported.append((number, line))
            continue
        python_lines.append(python)
    if unsupported:
        shown = ", ".join(f"line {number}: {line}" for number, line in unsupported)
        raise ValueError(
            f"pop_runscript: {path.name} {shown} is not a supported pop_ or eeg_ history command. "
            "Remove that line or rewrite it as a Python call, then run the script again."
        )
    _compile_and_exec("\n".join(python_lines), path, raw_lines, namespace, pre_imports=PYTHON_IMPORTS)


def _compile_and_exec(
    source: str,
    path: Path,
    raw_lines: list[str],
    namespace: dict[str, Any],
    *,
    pre_imports: list[str] | None = None,
) -> None:
    try:
        code = compile(source, str(path), "exec")
    except SyntaxError as exc:
        lineno = exc.lineno or 1
        command = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else (exc.text or "").strip()
        raise ValueError(f"pop_runscript: {path.name} line {lineno}: {command}: {exc.msg}") from exc
    if pre_imports:
        exec("\n".join(pre_imports), namespace)
    try:
        exec(code, namespace)
    except Exception as exc:
        target = str(path)
        lineno = 1
        tb = exc.__traceback__
        while tb is not None:
            if tb.tb_frame.f_code.co_filename == target:
                lineno = tb.tb_lineno
            tb = tb.tb_next
        command = raw_lines[lineno - 1].strip() if 1 <= lineno <= len(raw_lines) else ""
        raise RuntimeError(f"pop_runscript: {path.name} line {lineno}: {command}: {type(exc).__name__}: {exc}") from exc
