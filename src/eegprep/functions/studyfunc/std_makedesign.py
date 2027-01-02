"""Create or edit STUDY design metadata."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.studyfunc._study_utils import (
    RESERVED_VARIABLE_FIELDS,
    _empty_value,
    available_variables,
    build_python_call,
    parse_design_values,
    store_consistency,
    sync_study_datasets,
    trialinfo_rows,
    variable_values,
)
from eegprep.functions.studyfunc.std_addvarlevel import std_addvarlevel
from eegprep.functions.studyfunc.std_getindvar import std_getindvar
from eegprep.functions.studyfunc.std_selectdesign import std_selectdesign


def std_makedesign(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    designind: int = 1,
    *args: Any,
    name: str | None = None,
    variable1: str | None = None,
    values1: Any = None,
    vartype1: str = "categorical",
    variable2: str | None = None,
    values2: Any = None,
    vartype2: str = "categorical",
    variable3: str | None = None,
    values3: Any = None,
    vartype3: str = "categorical",
    variable4: str | None = None,
    values4: Any = None,
    vartype4: str = "categorical",
    subjselect: Any = None,
    filepath: str = "",
    datselect: Any = None,
    delfiles: str = "off",
    defaultdesign: str = "on",
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Create or replace a 1-based STUDY design.

    When only ``variable1`` is named, a varying ``group`` becomes the second
    factor unless it is already first or ``defaultdesign="forceoff"``.
    Set ``variable2="none"`` or ``variable2=""`` to keep one factor.

    In designs with at least three variables, all categorical, variables
    limited to one value come last in the stored design.

    Design metadata and factor selections are stored. ``delfiles`` controls
    cached measure arrays: ``'on'`` or ``'limited'`` clear them on the design
    change, while ``'off'`` preserves any precomputed ``changrp``/``cluster``
    measures attached to the redefined design.

    A named variable is omitted if its field is empty in every dataset and
    trial. A name found in no dataset or trial raises ``ValueError``.
    """
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    name = options.pop("name", name)
    variable1 = options.pop("variable1", variable1)
    values1 = options.pop("values1", values1)
    vartype1 = options.pop("vartype1", vartype1)
    variable2 = options.pop("variable2", variable2)
    values2 = options.pop("values2", values2)
    vartype2 = options.pop("vartype2", vartype2)
    variable3 = options.pop("variable3", variable3)
    values3 = options.pop("values3", values3)
    vartype3 = options.pop("vartype3", vartype3)
    variable4 = options.pop("variable4", variable4)
    values4 = options.pop("values4", values4)
    vartype4 = options.pop("vartype4", vartype4)
    subjselect = options.pop("subjselect", subjselect)
    filepath = str(options.pop("filepath", filepath) or "")
    datselect = options.pop("datselect", options.pop("dataselect", datselect))
    delfiles = str(options.pop("delfiles", delfiles) or "off")
    defaultdesign = str(options.pop("defaultdesign", defaultdesign) or "on")
    if options:
        raise ValueError(f"Unknown std_makedesign option(s): {', '.join(sorted(options))}")
    if delfiles not in {"on", "off", "limited"}:
        raise ValueError("delfiles must be 'on', 'off', or 'limited'")

    design_index = int(designind)
    if design_index < 1:
        raise ValueError("designind must be a 1-based positive integer")

    variables = _design_variables(
        study,
        (
            (variable1, values1, vartype1),
            (variable2, values2, vartype2),
            (variable3, values3, vartype3),
            (variable4, values4, vartype4),
        ),
        defaultdesign=defaultdesign,
    )
    design = {
        "name": name or f"STUDY.design {design_index}",
        "filepath": filepath,
        "variable": variables,
        "cases": {"label": "subject", "value": _subject_values(study, subjselect)},
        "include": [] if datselect is None else datselect,
    }
    records = struct_records(study.get("design"))
    designs = list(records) if records is not None else []
    while len(designs) < design_index:
        designs.append(_empty_design(len(designs) + 1))
    designs[design_index - 1] = design
    study["design"] = designs
    study = std_addvarlevel(study, design_index)
    current = study["design"][design_index - 1]
    current["variable"] = _single_values_last(current["variable"])
    preserved_changrp = deepcopy(study.get("changrp")) if delfiles == "off" else None
    preserved_cluster = deepcopy(study.get("cluster")) if delfiles == "off" else None
    study = std_selectdesign(study, datasets, design_index)
    if delfiles == "off":
        if preserved_changrp is not None:
            study["changrp"] = preserved_changrp
        if preserved_cluster is not None:
            study["cluster"] = preserved_cluster
    study["cache"] = []
    study["saved"] = "no"
    study = store_consistency(study, datasets)
    command = _history_command(
        design_index,
        design,
        delfiles=delfiles,
        defaultdesign=defaultdesign,
        filepath=filepath,
        datselect=datselect,
    )
    return (study, command) if return_com else study


def _design_variables(
    study: dict[str, Any],
    specs: tuple[tuple[str | None, Any, str], ...],
    *,
    defaultdesign: str,
) -> list[dict[str, Any]]:
    labels = available_variables(study)
    factors, _factor_values, _subjects, paired = std_getindvar(study)
    first = specs[0][0]
    if defaultdesign != "forceoff" and all(label is None for label, _, _ in specs[1:]):
        if first is None:
            specs = _default_specs(study, labels)
        elif not _empty_label(first) and first != "group" and "group" in factors:
            # Avoid duplicating group when it is already first (sccn/eeglab#1323).
            specs = (specs[0], ("group", *specs[1][1:]), *specs[2:])
    paired_by_label = dict(zip(factors, paired, strict=True))
    variables = []
    for label, values, vartype in specs:
        if _empty_label(label):
            continue
        label = str(label)
        if label not in labels and _has_field(study, label):
            continue
        if label not in labels:
            raise ValueError(f"Unknown STUDY design variable: {label}")
        parsed_values = parse_design_values(values)
        if not parsed_values:
            parsed_values = variable_values(study, label)
        vartype_text = _vartype(vartype)
        variable = {
            "label": label,
            "value": parsed_values,
            "vartype": vartype_text,
            "pairing": "off" if vartype_text == "continuous" else paired_by_label.get(label, "on"),
            "levelindex": list(range(1, len(parsed_values) + 1)),
        }
        variables.append(variable)
    return variables


def _single_values_last(variables: list[dict[str, Any]]) -> list[dict[str, Any]]:
    # std_makedesign.m reorders only purely categorical designs with at least three variables.
    if len(variables) <= 2 or any(variable["vartype"] != "categorical" for variable in variables):
        return variables
    return sorted(variables, key=lambda variable: len(variable["value"]) == 1)


def _default_specs(study: dict[str, Any], labels: list[str]) -> tuple[tuple[str | None, Any, str], ...]:
    varying_labels = [label for label in labels if len(variable_values(study, label)) > 1]
    first = "condition" if "condition" in varying_labels else (varying_labels[0] if varying_labels else None)
    second = "group" if "group" in varying_labels and first != "group" else None
    return ((first, None, "categorical"), (second, None, "categorical"), (None, None, ""), (None, None, ""))


def _has_field(study: dict[str, Any], label: str) -> bool:
    return any(
        (label in info and label not in RESERVED_VARIABLE_FIELDS)
        or any(label in row for row in trialinfo_rows(info.get("trialinfo")))
        for info in study["datasetinfo"]
    )


def _subject_values(study: dict[str, Any], subjselect: Any) -> list[Any]:
    if _empty_value(subjselect):
        return list(study.get("subject") or [])
    values = parse_design_values(subjselect)
    unknown = sorted(set(values) - set(study.get("subject") or []))
    if unknown:
        raise ValueError(f"Unknown STUDY subject(s): {', '.join(str(item) for item in unknown)}")
    return values


def _empty_design(index: int) -> dict[str, Any]:
    return {
        "name": f"STUDY.design {index}",
        "filepath": "",
        "variable": [],
        "cases": {"label": "subject", "value": []},
        "include": [],
    }


def _history_command(
    design_index: int,
    design: dict[str, Any],
    *,
    delfiles: str,
    defaultdesign: str,
    filepath: str,
    datselect: Any,
) -> str:
    kwargs: dict[str, Any] = {"name": design["name"], "delfiles": delfiles, "defaultdesign": defaultdesign}
    variables = [variable for variable in design.get("variable") or [] if variable.get("label")]
    # Explicit clears keep replay from restoring omitted default factors.
    if not variables:
        kwargs["variable1"] = "none"
    if len(variables) < 2:
        kwargs["variable2"] = "none"
    for index, variable in enumerate(variables, start=1):
        kwargs[f"variable{index}"] = variable["label"]
        kwargs[f"values{index}"] = variable.get("value", [])
        kwargs[f"vartype{index}"] = variable.get("vartype", "categorical")
    cases = design.get("cases", {}).get("value", [])
    if cases:
        kwargs["subjselect"] = cases
    if filepath:
        kwargs["filepath"] = filepath
    if datselect:
        kwargs["datselect"] = datselect
    return build_python_call(("STUDY",), "std_makedesign", "STUDY", "ALLEEG", str(design_index), **kwargs)


def _empty_label(value: Any) -> bool:
    return value is None or str(value).strip().lower() in {"", "none", "[]"}


def _vartype(value: Any) -> str:
    text = str(value or "categorical").lower()
    if text not in {"categorical", "continuous"}:
        raise ValueError("vartype must be 'categorical' or 'continuous'")
    return text


__all__ = ["std_makedesign"]
