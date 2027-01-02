"""Return STUDY trial indices matching trialinfo queries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.miscfunc.matlab_inputs import is_matlab_empty
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.studyfunc._study_utils import equal_value, trialinfo_rows


def std_gettrialsind(
    trialinfo: Any,
    *args: Any,
    return_values: bool = False,
    **kwargs: Any,
) -> Any:
    """Return 1-based trial indices matching all requested trialinfo values.

    ``trialinfo`` may be a list of trial dictionaries or a dictionary with a
    ``trialinfo`` field. MATLAB ``.mat`` filename loading is intentionally not
    part of the standalone runtime; pass loaded trialinfo rows instead.
    """
    if isinstance(trialinfo, (str, Path)):
        raise ValueError("std_gettrialsind expects loaded trialinfo rows, not a MATLAB filename")
    rows = trialinfo_rows(trialinfo)
    queries = parse_key_value_args(args, kwargs, lowercase_kwargs=False)
    if not queries:
        indices = list(range(1, len(rows) + 1))
        return (indices, []) if return_values else indices

    continuous_values: list[list[Any]] = []
    hits = np.ones(len(rows), dtype=bool)
    for label, expected in queries.items():
        field_values = [row.get(label) for row in rows]
        field_hits, values = _field_hits(field_values, expected, label)
        hits &= field_hits
        if values:
            continuous_values.append(values)
    indices = [index for index, keep in enumerate(hits, start=1) if keep]
    if not return_values:
        return indices
    selected_values = [[values[index - 1] for index in indices] for values in continuous_values]
    return indices, selected_values


def _field_hits(values: list[Any], expected: Any, label: str) -> tuple[np.ndarray, list[Any]]:
    # std_maketrialinfo omits blank labels. Explicit "" and [] retain their MATLAB types.
    first = next((value for value in values if value is not None), None)
    text_field = isinstance(first, str)
    if isinstance(expected, str) and (expected == "" or "<" in expected):
        if text_field:
            raise ValueError(f"Type error - excepting string numerical for field {label} in data file")
        numeric = [None if is_matlab_empty(value) else float(value) for value in values]
        if expected == "":
            hits = np.asarray([value is not None for value in numeric], dtype=bool)
        else:
            bounds = _continuous_bounds(expected)
            hits = np.asarray(
                [value is not None and bounds[0] < value < bounds[1] for value in numeric],
                dtype=bool,
            )
        return hits, [np.nan if value is None else value for value in numeric]
    expected_values = _as_values(expected)
    if text_field:
        if any(not isinstance(item, str) for item in expected_values):
            raise ValueError(f"Type error - excepting numerical values for field {label}")
    elif isinstance(expected, str):
        # MATLAB compares a character vector to numeric trials one character at a time.
        expected_values = [ord(char) for char in expected]
    elif any(isinstance(item, str) for item in expected_values):
        raise ValueError(f"Type error - excepting string values for field {label}")

    hits = []
    for value in values:
        if not text_field:
            if is_matlab_empty(value):
                hits.append(False)
                continue
            if isinstance(value, str):
                # EEGLAB concatenates numeric trials into one row with one element per trial.
                if len(value) != 1:
                    raise ValueError("Arrays have incompatible sizes for this operation.")
                value = ord(value)
        hits.append(any(_equal(value, item) for item in expected_values))
    return np.asarray(hits, dtype=bool), []


def _continuous_bounds(text: str) -> tuple[float, float]:
    if text.count("<") != 1 or "=" in text:
        raise ValueError("continuous ranges must use strict 'lower<upper' syntax")
    lower, upper = text.split("<", 1)
    return float(lower), float(upper)


def _as_values(value: Any) -> list[Any]:
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _equal(left: Any, right: Any) -> bool:
    return equal_value(left, right)


__all__ = ["std_gettrialsind"]
