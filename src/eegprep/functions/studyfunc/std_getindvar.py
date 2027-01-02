"""Inspect independent variables available in a STUDY."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.studyfunc._study_utils import (
    RESERVED_VARIABLE_FIELDS,
    _empty_value,
    ensure_study,
    equal_value,
    trialinfo_rows,
)


DATASETINFO_EXCLUDE = RESERVED_VARIABLE_FIELDS | {"ncomps", "subject"}
HASHED_VALUE_TYPES = (str, int, float, np.integer)
MAX_EXACT_FLOAT_INTEGER = 2**53


def std_getindvar(
    STUDY: dict[str, Any],
    mode: str = "both",
    scandesign: bool | int = False,
) -> tuple[list[str], list[list[Any]], list[list[list[Any]]], list[str]]:
    """Return STUDY factor names, values, subject groupings, and pairing flags."""
    study = ensure_study(STUDY)
    mode = str(mode or "both").lower()
    if mode not in {"datinfo", "trialinfo", "both"}:
        raise ValueError("mode must be 'datinfo', 'trialinfo', or 'both'")
    factors: list[str] = []
    factorvals: list[list[Any]] = []
    subjects: list[list[list[Any]]] = []
    paired: list[str] = []
    infos = [info for info in study.get("datasetinfo") or [] if isinstance(info, dict)]
    if mode in {"datinfo", "both"}:
        _append_dataset_factors(infos, factors, factorvals, subjects, paired)
    if mode in {"trialinfo", "both"}:
        _append_trial_factors(infos, factors, factorvals, subjects, paired)
    if scandesign:
        _append_design_values(study, factors, factorvals)
    return factors, factorvals, subjects, paired


def _append_dataset_factors(
    infos: list[dict[str, Any]],
    factors: list[str],
    factorvals: list[list[Any]],
    subjects: list[list[list[Any]]],
    paired: list[str],
) -> None:
    labels = []
    for info in infos:
        for label, value in info.items():
            if label not in DATASETINFO_EXCLUDE and not _empty_value(value) and label not in labels:
                labels.append(label)
    for label in labels:
        values = _unique_values(info.get(label) for info in infos)
        if len(values) <= 1:
            continue
        factors.append(label)
        factorvals.append(values)
        value_subjects = [
            _unique_values(info.get("subject") for info in infos if _equal_value(info.get(label), value))
            for value in values
        ]
        subjects.append(value_subjects)
        paired.append("on" if _paired_subject_sets(value_subjects) else "off")


def _append_trial_factors(
    infos: list[dict[str, Any]],
    factors: list[str],
    factorvals: list[list[Any]],
    subjects: list[list[list[Any]]],
    paired: list[str],
) -> None:
    rows_by_info = [trialinfo_rows(info.get("trialinfo")) for info in infos]
    labels = []
    for rows in rows_by_info:
        for row in rows:
            for label, value in row.items():
                if not _empty_value(value) and label not in labels:
                    labels.append(label)
    for label in labels:
        if label in factors:
            continue
        values, value_subjects = _trial_values_and_subjects(infos, rows_by_info, label)
        if len(values) <= 1:
            continue
        factors.append(label)
        factorvals.append(values)
        subjects.append(value_subjects)
        paired.append("on" if _paired_subject_sets(value_subjects) else "off")


def _trial_values_and_subjects(
    infos: list[dict[str, Any]], rows_by_info: list[list[dict[str, Any]]], label: str
) -> tuple[list[Any], list[list[Any]]]:
    """Return the sorted distinct values of a trial variable and the subjects holding each."""
    values: list[Any] = []
    holders: list[list[int]] = []
    hashed: dict[Any, int] = {}
    has_float = False
    has_large_integer = False
    for info_index, rows in enumerate(rows_by_info):
        for row in rows:
            value = row.get(label)
            if _empty_value(value):
                continue
            if isinstance(value, float):
                has_float = True
            elif isinstance(value, (int, np.integer)) and abs(int(value)) > MAX_EXACT_FLOAT_INTEGER:
                has_large_integer = True
            # NumPy can round large integers during float comparisons, so equal
            # values may hash differently. Mixed precision can also match multiple levels.
            if not isinstance(value, HASHED_VALUE_TYPES) or (has_float and has_large_integer):
                observed = [[r[label] for r in trials if not _empty_value(r.get(label))] for trials in rows_by_info]
                levels = _unique_values(item for items in observed for item in items)
                if len(levels) <= 1:
                    return levels, []
                return levels, [
                    _unique_values(
                        info.get("subject")
                        for info, items in zip(infos, observed, strict=True)
                        if any(equal_value(item, level) for item in items)
                    )
                    for level in levels
                ]
            # NaN equals nothing, itself included, so it is a level without subjects.
            if not equal_value(value, value):
                values.append(value)
                holders.append([])
                continue
            position = hashed.setdefault(value, len(values))
            if position == len(values):
                values.append(value)
                holders.append([])
            if not holders[position] or holders[position][-1] != info_index:
                holders[position].append(info_index)
    try:
        order = sorted(range(len(values)), key=values.__getitem__)
    except TypeError:
        order = list(range(len(values)))
    subjects = [_unique_values(infos[i].get("subject") for i in holders[position]) for position in order]
    return [values[position] for position in order], subjects


def _append_design_values(study: dict[str, Any], factors: list[str], factorvals: list[list[Any]]) -> None:
    designs = study.get("design")
    if _empty_value(designs):
        return
    for design in designs:
        if not isinstance(design, dict):
            continue
        variables = design.get("variable")
        if _empty_value(variables):
            continue
        for variable in variables:
            if not isinstance(variable, dict) or _empty_value(variable.get("label")):
                continue
            vartype = "categorical" if _empty_value(variable.get("vartype")) else str(variable["vartype"])
            if vartype != "categorical":
                continue
            label = str(variable["label"])
            if label not in factors:
                factors.append(label)
                factorvals.append([])
            index = factors.index(label)
            values = variable.get("value")
            if _empty_value(values):
                continue
            for value in values:
                if not any(_equal_value(value, existing) for existing in factorvals[index]):
                    factorvals[index].append(value)


def _unique_values(values: Any) -> list[Any]:
    output: list[Any] = []
    for value in values:
        if _empty_value(value) or any(_equal_value(value, existing) for existing in output):
            continue
        output.append(value)
    try:
        return sorted(output)
    except (TypeError, ValueError):
        # Reloaded trial fields can contain NumPy arrays of different lengths.
        return output


def _same_subjects(value_subjects: list[list[Any]]) -> bool:
    if not value_subjects:
        return True
    first = value_subjects[0]
    return all(subjects == first for subjects in value_subjects)


def _paired_subject_sets(value_subjects: list[list[Any]]) -> bool:
    return bool(value_subjects) and all(value_subjects) and _same_subjects(value_subjects)


def _equal_value(left: Any, right: Any) -> bool:
    return equal_value(left, right)


__all__ = ["std_getindvar"]
