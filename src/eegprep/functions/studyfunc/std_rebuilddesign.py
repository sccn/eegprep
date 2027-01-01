"""Rebuild STUDY design values from current dataset metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np

from eegprep.functions.studyfunc._study_utils import (
    _empty_value,
    build_python_call,
    clear_study_data_fields,
    ensure_study,
    sync_study_datasets,
    trialinfo_rows,
    value_matches,
)
from eegprep.functions.studyfunc.std_addvarlevel import std_addvarlevel
from eegprep.functions.studyfunc.std_getindvar import DATASETINFO_EXCLUDE, std_getindvar


def std_rebuilddesign(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None = None,
    designind: int | None = None,
    *,
    return_com: bool = False,
) -> Any:
    """Keep selected levels still present in the STUDY after metadata changes.

    Keep selected subjects still in the STUDY. Select all if none remain
    or the first subject entry is blank.
    A single selected level is valid if the factor still varies across the
    STUDY. A blank text label counts as variation alongside a named level.
    Remove constant factors and those with no selected levels left.
    The last rebuilt design becomes active and cached measures are cleared.
    """
    study, _ = sync_study_datasets(deepcopy(ensure_study(STUDY)), ALLEEG)
    labels, values, _, _ = std_getindvar(study)
    observed = dict(zip(labels, values, strict=True))
    designs = list(study.get("design") or [])
    indices = range(1, len(designs) + 1) if designind is None else [int(designind)]
    for index in indices:
        if index < 1 or index > len(designs):
            raise ValueError(f"designind must be 1-based and within 1..{len(designs)}")
        design = designs[index - 1]
        cases = design.get("cases")
        selected = cases.get("value") if isinstance(cases, dict) else None
        if isinstance(selected, np.ndarray):
            selected = selected.ravel(order="F").tolist()
        if isinstance(selected, (list, tuple)) and selected and _empty_value(selected[0]):
            selected = []
        subjects = [subject for subject in study["subject"] if value_matches(subject, selected)]
        design["cases"] = {"label": "subject", "value": subjects or list(study["subject"])}
        variables = []
        for variable in design.get("variable", []):
            if not isinstance(variable, dict) or not variable.get("label"):
                continue
            label = variable["label"]
            if label not in observed:
                observed[label] = _partial_text_levels(study["datasetinfo"], label)
            if not observed[label]:
                continue
            stored = variable.get("value")
            # Imported continuous regressors use the data directly, without explicit levels.
            if _empty_value(stored) and str(variable.get("vartype")).lower() == "continuous":
                variables.append(variable)
                continue
            levels = _intersect_levels(stored, observed[label])
            if levels:
                variable["value"] = levels
                variable["levelindex"] = list(range(1, len(levels) + 1))
                variables.append(variable)
        design["variable"] = variables
    study["design"] = designs
    study = std_addvarlevel(study, designind)
    if indices:
        # As in std_rebuilddesign.m, the last rebuilt design becomes the active one.
        study["currentdesign"] = indices[-1]
        study = clear_study_data_fields(study)
        study["cache"] = []
    study["saved"] = "no"
    kwargs = {"designind": designind} if designind is not None else {}
    command = build_python_call(("STUDY",), "std_rebuilddesign", "STUDY", "ALLEEG", **kwargs)
    return (study, command) if return_com else study


def _partial_text_levels(infos: list[dict[str, Any]], label: str) -> list[str]:
    # std_getindvar omits singletons. EEGLAB counts a blank alongside text,
    # but an empty numeric entry adds no level.
    values = [info.get(label) for info in infos] if label not in DATASETINFO_EXCLUDE else []
    if all(_empty_value(value) for value in values):
        values = []
        for info in infos:
            rows = trialinfo_rows(info.get("trialinfo"))
            if any(label in row for row in rows):
                values.extend(row.get(label) for row in rows)
    if not any(_empty_value(value) for value in values):
        return []
    for value in values:
        if isinstance(value, str) and value:
            return [value]
    return []


def _intersect_levels(stored: Any, observed: list[Any]) -> list[Any]:
    if _empty_value(stored):
        return []
    if isinstance(stored, np.ndarray):
        stored = stored.ravel(order="F").tolist()
    if not isinstance(stored, (list, tuple)):
        stored = [stored]

    levels = []
    for level in stored:
        if isinstance(level, (list, tuple, np.ndarray)):
            # EEGLAB's intersect sorts members within a combined level only.
            members = [value for value in observed if value_matches(value, level)]
            if members:
                levels.append(members)
        elif value_matches(level, observed):
            levels.append(level)
    return levels


__all__ = ["std_rebuilddesign"]
