"""Inspect independent variables available in a STUDY."""

from __future__ import annotations

from typing import Any

from eegprep.functions.studyfunc._study_utils import (
    RESERVED_VARIABLE_FIELDS,
    _empty_value,
    ensure_study,
    equal_value,
    trialinfo_rows,
)


DATASETINFO_EXCLUDE = RESERVED_VARIABLE_FIELDS | {"ncomps", "subject"}


def std_getindvar(
    STUDY: dict[str, Any],
    mode: str = "both",
    scandesign: bool | int = False,
) -> tuple[list[str], list[list[Any]], list[list[list[Any]]], list[str]]:
    """Return STUDY factor names, values, subject groupings, and pairing flags.

    Trial factors have empty subject lists. Text trial factors are paired
    and numeric trial factors are unpaired.
    """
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
            _unique_subjects(info.get("subject") for info in infos if _equal_value(info.get(label), value))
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
    labels = []
    for info in infos:
        for row in trialinfo_rows(info.get("trialinfo")):
            for label, value in row.items():
                if not _empty_value(value) and label not in labels:
                    labels.append(label)
    for label in labels:
        values = _unique_values(
            row.get(label) for info in infos for row in trialinfo_rows(info.get("trialinfo")) if label in row
        )
        if len(values) <= 1 or label in factors:
            continue
        factors.append(label)
        factorvals.append(values)
        subjects.append([])
        paired.append("on" if _has_text_values(infos, label) else "off")


def _has_text_values(infos: list[dict[str, Any]], label: str) -> bool:
    # std_getindvar.m lines 133 to 137 check the first value per dataset. Blank fields can be absent here.
    for info in infos:
        for row in trialinfo_rows(info.get("trialinfo")):
            value = row.get(label)
            if _empty_value(value):
                continue
            if isinstance(value, str):
                return True
            break
    return False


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


def _unique_subjects(values: Any) -> list[str]:
    return sorted({"" if _empty_value(value) else str(value) for value in values})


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
