"""Create or edit an EEGPrep STUDY from loaded datasets."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import replace
import logging
from typing import Any

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.questdlg2 import questdlg2
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.guifunc.warndlg2 import warndlg2
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args, parse_numeric_sequence
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.studyfunc._study_utils import (
    MatlabLiteral,
    _alleeg_slots,
    _datasetinfo_list,
    as_alleeg_list,
    build_matlab_call,
    datasetinfo_rows,
    ensure_study,
    format_components_button,
    matlab_flat_commands,
    parse_optional_int_text,
)
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_editset import _raw_datasetinfo_from_eeg, std_editset
from eegprep.functions.studyfunc.std_makedesign import std_makedesign

logger = logging.getLogger(__name__)
_CONFLICT_EVENT_FIELDS = ("condition", "group", "subject", "session", "run")


_MISSING_CHANLOCS_PROMPT = (
    "Some datasets do not have channel labels. Do you wish to generate\n"
    'channel labels automatically for all datasets ("1" for channel 1,\n'
    '"2" for channel 2, ...). Datasets will be overwritten on disk.\n'
    "If you abort, the STUDY will not be created."
)


def pop_study(
    STUDY: dict[str, Any] | None = None,
    ALLEEG: list[dict[str, Any]] | None = None,
    *args: Any,
    name: str | None = None,
    task: str | None = None,
    notes: str | None = None,
    design: str | None = None,
    commands: Any = None,
    rmclust: str | None = None,
    gui: bool | str | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Create or edit a STUDY structure from loaded EEG datasets."""
    datasets = as_alleeg_list(ALLEEG)
    alleeg_was_empty = not datasets
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    gui = options.pop("gui", gui)
    name = options.pop("name", name)
    task = options.pop("task", task)
    notes = options.pop("notes", notes)
    design = options.pop("design", design)
    commands = options.pop("commands", commands)
    rmclust = options.pop("rmclust", rmclust)
    use_gui = is_on(gui) if gui is not None else False
    study = ensure_study(STUDY)

    if not use_gui:
        rmclust_script = ("on" if is_on(rmclust) else "off") if rmclust is not None else "on"
        study, datasets, _edit_command = std_editset(
            STUDY,
            ALLEEG,
            name=name,
            task=task,
            notes=notes,
            commands=commands,
            rmclust=rmclust_script,
            return_com=True,
            **options,
        )
        if not datasets:
            raise ValueError("pop_study requires at least one loaded dataset")
        if design:
            study, _design_command = std_makedesign(study, datasets, 1, name=design, return_com=True)
        extra_hist = {
            key: (str(val).lower() if key in {"savedat", "resave", "addchannellabels", "inbrain"} else val)
            for key, val in options.items()
            if key != "updatedat"
        }
        command = build_matlab_call(
            ("STUDY", "ALLEEG"),
            "std_editset",
            "STUDY",
            "ALLEEG",
            name=name,
            task=task,
            notes=notes,
            commands=matlab_flat_commands(commands) if commands else None,
            updatedat=str(options.get("updatedat", "on")).lower(),
            rmclust=rmclust_script if rmclust is not None else None,
            **extra_hist,
        )
        return (study, datasets, command) if return_com else (study, datasets)

    if options:
        raise ValueError(f"Unknown pop_study option(s): {', '.join(sorted(options))}")

    _warn_event_field_conflicts(datasets)
    result = _edit_dataset_pages(study, datasets, renderer)
    if result is None:
        return (study, datasets, "") if return_com else (study, datasets)

    page_datasets = result.pop("_page_datasets", datasets)
    active_eegs = [
        eeg
        for idx, eeg in enumerate(page_datasets, start=1)
        if eeg is not None
        and not (f"dataset_{idx}_filename" in result and not str(result.get(f"dataset_{idx}_filename") or "").strip())
    ]
    extra_edit_kwargs: dict[str, Any] = {}
    if active_eegs and any(not chanlocs_as_list(eeg.get("chanlocs")) for eeg in active_eegs):
        answer = questdlg2(_MISSING_CHANLOCS_PROMPT, "Dataset format problem", "Yes", "No, abort", "Yes")
        if str(answer).lower() != "yes":
            return (study, datasets, "") if return_com else (study, datasets)
        extra_edit_kwargs["addchannellabels"] = "on"
        extra_edit_kwargs["savedat"] = "on"

    orig_name = str(study.get("name") or "")
    orig_task = str(study.get("task") or "")
    orig_notes = str(study.get("notes") or "")
    gui_name = str(result.get("name", orig_name) or "")
    gui_task = str(result.get("task", orig_task) or "")
    gui_notes = str(result.get("notes", orig_notes) or "")
    changed_name = gui_name if gui_name.lower() != orig_name.lower() else None
    changed_task = gui_task if gui_task.lower() != orig_task.lower() else None
    changed_notes = gui_notes if gui_notes.lower() != orig_notes.lower() else None

    commands = _dataset_row_commands(study, datasets, result)
    rmclust_opt = "on" if (bool(result.get("delete_cluster_info")) or bool(commands)) else "off"

    study, datasets, _edit_command = std_editset(
        STUDY,
        ALLEEG,
        name=changed_name,
        task=changed_task,
        notes=changed_notes,
        commands=commands,
        updatedat="on",
        rmclust=rmclust_opt,
        return_com=True,
        **extra_edit_kwargs,
    )
    if not datasets:
        raise ValueError("pop_study requires at least one loaded dataset")
    if design:
        study, _design_command = std_makedesign(study, datasets, 1, name=design, return_com=True)
    else:
        study, datasets = std_checkset(study, datasets)
    _warn_missing_session_one(study)

    alleeg_arg: Any = MatlabLiteral("[]") if alleeg_was_empty else "ALLEEG"
    command = build_matlab_call(
        ("STUDY", "ALLEEG"),
        "std_editset",
        "STUDY",
        alleeg_arg,
        name=changed_name,
        task=changed_task,
        notes=changed_notes,
        commands=matlab_flat_commands(commands) if commands else None,
        updatedat="on",
        rmclust=rmclust_opt,
        **extra_edit_kwargs,
    )
    command += "\n" + build_matlab_call(("STUDY", "ALLEEG"), "std_checkset", "STUDY", "ALLEEG")
    return (study, datasets, command) if return_com else (study, datasets)


def _warn_event_field_conflicts(datasets: list[dict[str, Any]]) -> None:
    for field in _CONFLICT_EVENT_FIELDS:
        if any(
            isinstance(ev, dict) and field in ev
            for eeg in datasets
            for ev in (eeg.get("event") if isinstance(eeg.get("event"), (list, tuple)) else ())
        ):
            logger.warning(
                'Rename field "%s" in datasets\' event structure as it conflicts with the STUDY field bearing the same name',
                field,
            )


def _warn_missing_session_one(study: dict[str, Any]) -> None:
    sessions: list[int] = []
    for info in study.get("datasetinfo") or []:
        if not isinstance(info, dict):
            continue
        sessions.extend(parse_numeric_sequence(info.get("session"), dtype=int))
    if sessions and 1 not in sessions:
        logger.warning("Sessions are usually numbered starting at 1; Do not use session to store custom information")


def _dialog_datasetinfo(study: dict[str, Any], ALLEEG: Any) -> list[dict[str, Any]]:
    existing = _datasetinfo_list(study.get("datasetinfo"))
    slots = _alleeg_slots(ALLEEG)
    datasets = [slot for slot in slots if slot]
    if any(existing):
        if not datasets and len(existing) != len(slots):
            return existing
        rows = datasetinfo_rows(existing, slots)
        while rows and rows[-1] is None:
            rows.pop()
        return [
            existing[row] if row is not None and existing[row] else dict(_raw_datasetinfo_from_eeg(eeg), comps=[])
            for row, eeg in zip(rows, datasets)
        ]
    return [dict(_raw_datasetinfo_from_eeg(eeg), comps=[]) for eeg in datasets]


def _shown_row_values(row: int, records: list[dict[str, Any]], saved: dict[str, Any]) -> dict[str, str]:
    info = records[row - 1] if row <= len(records) else {}
    return {
        "filename": str(saved.get(f"dataset_{row}_filename", _display_path(info)) or "").strip(),
        "subject": str(saved.get(f"dataset_{row}_subject", info.get("subject") or "") or ""),
        "session": str(saved.get(f"dataset_{row}_session", _display_optional_number(info.get("session"))) or ""),
        "run": str(saved.get(f"dataset_{row}_run", _display_optional_number(info.get("run"))) or ""),
        "condition": str(saved.get(f"dataset_{row}_condition", info.get("condition") or "") or ""),
        "group": str(saved.get(f"dataset_{row}_group", info.get("group") or "") or ""),
    }


def _shift_rows(values: Mapping[str, Any], offset: int) -> dict[str, Any]:
    shifted: dict[str, Any] = {}
    for key, value in values.items():
        if offset and key.startswith("dataset_"):
            parts = key.split("_", 2)
            if len(parts) == 3 and parts[1].isdigit():
                shifted[f"dataset_{int(parts[1]) + offset}_{parts[2]}"] = value
                continue
        shifted[key] = value
    return shifted


def _page_display(spec: DialogSpec, saved: Mapping[str, Any], offset: int) -> dict[str, Any]:
    shown: dict[str, dict[str, Any]] = {}
    for control in spec.controls:
        tag = control.tag
        if not tag:
            continue
        if tag == "page" or (tag.startswith("dataset_") and tag.endswith("_number")):
            shown[tag] = {"string": control.string}
        elif tag.startswith("dataset_") and control.style == "edit":
            value = saved.get(tag, control.value)
            shown[tag] = {"string": "" if value is None else str(value)}
        elif tag.startswith("dataset_") and tag.endswith("_components") and control.callback is not None:
            shown[tag] = {
                "string": control.string,
                "value": saved.get(tag, control.value),
                "count": control.callback.params["count"],
            }
    return _shift_rows(shown, offset)


def _edit_dataset_pages(study, datasets, renderer):
    page = 1
    built_page = 1
    saved: dict[str, Any] = {}
    page_datasets: list[dict[str, Any] | None] = list(datasets)
    records: list[dict[str, Any]] = _dialog_datasetinfo(study, datasets)

    def page_spec(shown_page: int) -> DialogSpec:
        spec = pop_study_dialog_spec(
            study,
            page_datasets,
            page=shown_page,
            _records_override=records,
            _turn_page=turn_page,
        )
        controls = tuple(
            replace(c, string=format_components_button(saved[c.tag]))
            if c.tag in saved
            and c.tag.endswith("_components")
            and (c.string or saved.get(c.tag.replace("_components", "_filename")))
            else c
            for c in spec.controls
        )
        return replace(spec, controls=controls)

    def merge(result: dict[str, Any]) -> tuple[set[int], bool]:
        result.pop("next_page", None)
        result.pop("prev_page", None)
        result.pop("page", None)
        max_row = max(len(records), page * 10, _study_row_count(datasets, result))
        browsed_rows = {row for row in range(1, max_row + 1) if result.pop(f"dataset_{row}_browse", False)}
        previous_rows = {row: _shown_row_values(row, records, saved) for row in range(1, max_row + 1)}
        # A single ICA decomposition can be shared by recordings on different pages.
        for index in range((page - 1) * 10 + 1, min(page * 10, len(records)) + 1):
            tag = f"dataset_{index}_components"
            selected = result.get(tag)
            previous = saved.get(tag, parse_numeric_sequence(records[index - 1].get("comps"), dtype=int))
            if not isinstance(selected, list) or selected == previous:
                continue

            def recording_key(row, result=result):
                return tuple(
                    str(
                        result.get(
                            f"dataset_{row}_{field}",
                            saved.get(f"dataset_{row}_{field}", records[row - 1].get(field) or ""),
                        )
                    )
                    .strip()
                    .casefold()
                    for field in ("subject", "session", "run")
                )

            key = recording_key(index)
            if key[0]:
                for other in range(1, len(records) + 1):
                    if recording_key(other) == key:
                        saved[f"dataset_{other}_components"] = selected
        saved.update(result)
        rows_to_load = [
            row
            for row in range(1, max_row + 1)
            if row in browsed_rows
            or (
                f"dataset_{row}_filename" in result
                and bool(str(result.get(f"dataset_{row}_filename") or "").strip())
                and str(result.get(f"dataset_{row}_filename") or "").strip() != previous_rows[row]["filename"]
            )
        ]
        load_failed = False
        for row in rows_to_load:
            filepath_text = str(saved.get(f"dataset_{row}_filename") or "").strip()
            if not filepath_text:
                continue
            try:
                loaded_eeg = pop_loadset(filepath_text, loadmode="info")
            except (OSError, ValueError) as exc:
                _show_warning("Error", str(exc), renderer)
                saved[f"dataset_{row}_filename"] = previous_rows[row]["filename"]
                load_failed = True
                continue
            while len(page_datasets) < row:
                page_datasets.append(None)
            while len(records) < row:
                records.append({})
            page_datasets[row - 1] = loaded_eeg
            row_info = _raw_datasetinfo_from_eeg(loaded_eeg)
            row_info["comps"] = []
            records[row - 1] = row_info
            loaded_headers = dict(saved.get("_loaded_headers") or {})
            loaded_headers[row] = deepcopy(row_info)
            saved["_loaded_headers"] = loaded_headers
            rv_comps = dict(saved.get("_rv_comps") or {})
            rv_comps.pop(row, None)
            saved["_rv_comps"] = rv_comps
            saved[f"dataset_{row}_filename"] = _display_path(row_info) or filepath_text
            header_strings = {
                "subject": str(row_info.get("subject") or ""),
                "session": _display_optional_number(row_info.get("session")),
                "run": _display_optional_number(row_info.get("run")),
                "condition": str(row_info.get("condition") or ""),
                "group": str(row_info.get("group") or ""),
            }
            for field, header_val in header_strings.items():
                tag = f"dataset_{row}_{field}"
                if row in browsed_rows or str(saved.get(tag) or "") == previous_rows[row][field]:
                    saved[tag] = header_val
            saved[f"dataset_{row}_components"] = []
        return browsed_rows, load_failed

    def turn_page(values: Mapping[str, Any], step: int) -> dict[str, Any]:
        nonlocal page
        result = _shift_rows(values, (page - built_page) * 10)
        result.pop("select_by_rv", None)
        _, load_failed = merge(result)
        if not load_failed:
            page = max(1, page + step)
        return _page_display(page_spec(page), saved, (built_page - page) * 10)

    while True:
        built_page = page
        result = inputgui(page_spec(page), initial_values=saved, renderer=renderer)
        if result is None:
            return None
        result = _shift_rows(result, (page - built_page) * 10)
        select_by_rv = bool(result.pop("select_by_rv", False))
        browsed_rows, load_failed = merge(result)
        if load_failed or browsed_rows:
            continue
        if select_by_rv:
            rv_result = inputgui(pop_study_dipselect_dialog_spec(), renderer=renderer)
            if rv_result is not None:
                rv_value = float(str(rv_result.get("rv") or "15").strip()) / 100.0
                inbrain_opt = "on" if bool(rv_result.get("inbrain", True)) else "off"
                active_rows: list[int] = []
                active_eegs: list[dict[str, Any]] = []
                active_infos: list[dict[str, Any]] = []
                for row_idx, eeg_slot in enumerate(page_datasets, start=1):
                    if eeg_slot is None:
                        continue
                    base_info = records[row_idx - 1] if row_idx <= len(records) else {}
                    fname = str(saved.get(f"dataset_{row_idx}_filename", _display_path(base_info)) or "").strip()
                    if not fname and f"dataset_{row_idx}_filename" in saved:
                        continue
                    eeg_copy = dict(eeg_slot)
                    subj = str(saved.get(f"dataset_{row_idx}_subject", base_info.get("subject") or ""))
                    eeg_copy["subject"] = subj
                    active_rows.append(row_idx)
                    active_eegs.append(eeg_copy)
                    active_infos.append(dict(base_info, subject=subj))
                if active_eegs:
                    preview_study, _ = std_editset(
                        {"datasetinfo": active_infos},
                        active_eegs,
                        commands=["inbrain", inbrain_opt, "dipselect", rv_value, "return"],
                    )
                    rv_comps = dict(saved.get("_rv_comps") or {})
                    for row_idx, out_info in zip(active_rows, preview_study.get("datasetinfo") or []):
                        comps = list(out_info.get("comps") or [])
                        records[row_idx - 1]["comps"] = comps
                        saved[f"dataset_{row_idx}_components"] = comps
                        rv_comps[row_idx] = comps
                    saved["_rv_comps"] = rv_comps
                dip_cmds = list(saved.get("_dipselect_commands") or [])
                dip_cmds.extend(["inbrain", inbrain_opt, "dipselect", rv_value])
                saved["_dipselect_commands"] = dip_cmds
                saved["delete_cluster_info"] = _has_clusters(study)
            continue
        if _has_missing_subject(records, saved):
            _show_warning("Error", "All datasets must have a subject name or code", renderer)
            continue
        saved["_page_datasets"] = page_datasets
        return saved


def _has_missing_subject(records: list[dict[str, Any]], saved: dict[str, Any]) -> bool:
    total = max(len(records), _study_row_count(records, saved))
    for row_idx in range(1, total + 1):
        base_info = records[row_idx - 1] if row_idx <= len(records) else {}
        filename = str(saved.get(f"dataset_{row_idx}_filename", _display_path(base_info)) or "").strip()
        subject = str(saved.get(f"dataset_{row_idx}_subject", base_info.get("subject") or "") or "").strip()
        if filename and not subject:
            return True
    return False


def _show_warning(title: str, message: str, renderer: Any) -> None:
    if renderer is not None and hasattr(renderer, "messages"):
        renderer.messages.append((title, message))
        return
    warndlg2(message, title)


def pop_study_dialog_spec(
    STUDY: dict[str, Any] | None,
    ALLEEG: list[dict[str, Any] | None] | None,
    *,
    page: int = 1,
    _records_override: list[dict[str, Any]] | None = None,
    _turn_page: Any | None = None,
) -> DialogSpec:
    """Return the EEGLAB-like STUDY metadata dialog spec."""
    study = ensure_study(STUDY)
    clean_alleeg = [eeg for eeg in (ALLEEG or []) if eeg] if isinstance(ALLEEG, list) else ALLEEG
    datasets = as_alleeg_list(clean_alleeg)
    slot_datasets: list[dict[str, Any] | None] = list(ALLEEG) if isinstance(ALLEEG, list) else list(datasets)
    title = "Create a new STUDY set -- pop_study()"
    datasetinfo = _records_override if _records_override is not None else _dialog_datasetinfo(study, clean_alleeg)
    has_clusters = _has_clusters(study)
    row_controls_enabled = not has_clusters
    page_rows = range((page - 1) * 10 + 1, page * 10 + 1)
    controls: list[ControlSpec] = [
        ControlSpec(
            "text",
            "Edit STUDY set information - remember to save changes"
            if study.get("datasetinfo")
            else "Create a new STUDY set",
            font_weight="bold",
        ),
        ControlSpec("spacer"),
        ControlSpec("text", "STUDY set name:"),
        ControlSpec("edit", tag="name", value=str(study.get("name") or "")),
        ControlSpec("spacer"),
        ControlSpec("text", "STUDY set task name:"),
        ControlSpec("edit", tag="task", value=str(study.get("task") or "")),
        ControlSpec("spacer"),
        ControlSpec("text", "STUDY set notes:"),
        ControlSpec("edit", tag="notes", value=str(study.get("notes") or "")),
        ControlSpec("spacer"),
        ControlSpec("spacer"),
        ControlSpec("text", "dataset filename"),
        ControlSpec("text", "browse"),
        ControlSpec("text", "subject"),
        ControlSpec("text", "session"),
        ControlSpec("text", "run"),
        ControlSpec("text", "condition"),
        ControlSpec("text", "group"),
        ControlSpec(
            "pushbutton",
            "Select by r.v.",
            tag="select_by_rv",
            callback=CallbackSpec("submit_dialog", params={"button": "select_by_rv"}),
        ),
        ControlSpec("spacer"),
    ]
    # A component selection is applied to every row with the same subject, session,
    # and run (one ICA decomposition), as in EEGLAB; the renderer needs all row tags.
    component_rows = [
        {
            "components": f"dataset_{row}_components",
            "subject": f"dataset_{row}_subject",
            "session": f"dataset_{row}_session",
            "run": f"dataset_{row}_run",
        }
        for row in page_rows
    ]
    for index in page_rows:
        info = datasetinfo[index - 1] if index <= len(datasetinfo) else {}
        component_values = parse_numeric_sequence(info.get("comps"), dtype=int)
        browse_tag = f"dataset_{index}_browse"
        filename_tag = f"dataset_{index}_filename"
        components_tag = f"dataset_{index}_components"
        controls.extend(
            (
                ControlSpec("text", str(index), tag=f"dataset_{index}_number"),
                ControlSpec(
                    "edit",
                    tag=filename_tag,
                    value=_display_path(info),
                    callback=CallbackSpec("submit_dialog", params={"button": filename_tag, "flag": browse_tag}),
                ),
                ControlSpec(
                    "pushbutton",
                    "...",
                    tag=browse_tag,
                    enabled=row_controls_enabled,
                    callback=CallbackSpec(
                        "select_file",
                        {
                            "button": browse_tag,
                            "target": filename_tag,
                            "mode": "open",
                            "caption": "Choose dataset to add to STUDY -- pop_study()",
                            "filter": "EEGLAB datasets (*.set *.SET)",
                            "submit": True,
                        },
                        matlab_callback="uigetfile2('*.set;*.SET')",
                    ),
                ),
                ControlSpec(
                    "edit",
                    tag=f"dataset_{index}_subject",
                    value=str(info.get("subject") or ""),
                ),
                ControlSpec(
                    "edit",
                    tag=f"dataset_{index}_session",
                    value=_display_optional_number(info.get("session")),
                    enabled=row_controls_enabled,
                ),
                ControlSpec(
                    "edit",
                    tag=f"dataset_{index}_run",
                    value=_display_optional_number(info.get("run")),
                ),
                ControlSpec(
                    "edit",
                    tag=f"dataset_{index}_condition",
                    value=str(info.get("condition") or ""),
                ),
                ControlSpec(
                    "edit",
                    tag=f"dataset_{index}_group",
                    value=str(info.get("group") or ""),
                ),
                ControlSpec(
                    "pushbutton",
                    format_components_button(component_values) if info else "",
                    tag=components_tag,
                    value=component_values,
                    enabled=row_controls_enabled,
                    callback=CallbackSpec(
                        "select_study_components",
                        {
                            "button": components_tag,
                            "count": _dataset_component_count(slot_datasets, index),
                            "initial": component_values,
                            "row": index - page_rows.start,
                            "rows": component_rows,
                        },
                    ),
                ),
                ControlSpec(
                    "pushbutton",
                    "Clear",
                    tag=f"dataset_{index}_clear",
                    callback=CallbackSpec(
                        "clear_widgets",
                        {
                            "button": f"dataset_{index}_clear",
                            "targets": [
                                filename_tag,
                                f"dataset_{index}_subject",
                                f"dataset_{index}_session",
                                f"dataset_{index}_run",
                                f"dataset_{index}_condition",
                                f"dataset_{index}_group",
                                components_tag,
                            ],
                            "labels": {components_tag: "All comp."},
                            "values": {components_tag: []},
                        },
                    ),
                ),
            )
        )
    delclust_callback = (
        CallbackSpec(
            "toggle_enabled",
            {
                "source": "delete_cluster_info",
                "targets": [
                    tag
                    for row in page_rows
                    for tag in (f"dataset_{row}_browse", f"dataset_{row}_session", f"dataset_{row}_components")
                ],
                "readonly_targets": [f"dataset_{row}_filename" for row in page_rows],
            },
        )
        if has_clusters
        else CallbackSpec(
            "run_dialog_action",
            {
                "button": "delete_cluster_info",
                "function": "Warning",
                "action": _reject_delclust_when_no_clusters,
            },
        )
    )
    controls.extend(
        (
            ControlSpec(
                "text",
                "Important note: Removed datasets will not be saved before being deleted from EEGPrep memory",
            ),
            ControlSpec("spacer"),
            ControlSpec("pushbutton", "<", tag="prev_page"),
            ControlSpec(
                "text",
                f" Page {page}",
                tag="page",
                callback=CallbackSpec("study_pages", {"turn": _turn_page}) if _turn_page is not None else None,
            ),
            ControlSpec("pushbutton", ">", tag="next_page"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec(
                "checkbox",
                "",
                tag="delete_cluster_info",
                value=False,
                fit_width=False,
                callback=delclust_callback,
            ),
            ControlSpec(
                "text",
                "Delete cluster information (to allow loading new datasets, set new components for clustering, etc.)",
            ),
        )
    )
    wide_components = any(
        len(format_components_button(parse_numeric_sequence(info.get("comps"), dtype=int))) > 15 for info in datasetinfo
    )
    filename, components = (0.75, 0.9) if wide_components else (1.05, 0.6)
    header_geometry = (0.2, filename, 0.35, 0.4, 0.35, 0.25, 0.6, 0.4, components, 0.3)
    geometry = [(1,), (0.2, 1, 3.5), (0.2, 1, 3.5), (0.2, 1, 3.5), (1,), header_geometry]
    geometry.extend(header_geometry for _index in page_rows)
    geometry.extend(((1,), (1, 0.2, 0.3, 0.2, 1), (1,), (0.14, 3)))
    return DialogSpec(
        title=title,
        controls=tuple(controls),
        geometry=tuple(geometry),
        function_name="pop_study",
        eeglab_source="functions/studyfunc/pop_study.m",
        help_text="pop_study",
        layout="supergui",
        known_differences=(
            "The component button column is wider and the filename column narrower than EEGLAB's, "
            "so three-digit component labels are not cut.",
            "In-brain dipole selection is not implemented yet; dipole selection uses residual variance only.",
        ),
    )


def pop_study_dipselect_dialog_spec() -> DialogSpec:
    """Return EEGLAB's component residual-variance pre-selection dialog spec."""
    return DialogSpec(
        title="pop_study():  Pre-select components",
        controls=(
            ControlSpec(
                "text",
                "Enter maximum residual (topo map - dipole proj.) var. (in %)\n"
                "NOTE: This will delete any existing component clusters!",
            ),
            ControlSpec("edit", tag="rv", value="15"),
            ControlSpec(
                "checkbox",
                "Keep only in-brain dipoles (requires Fieldtrip extension).",
                tag="inbrain",
                value=True,
            ),
        ),
        geometry=((1,), (1,), (1,)),
        geomvert=(2, 1, 1),
        function_name="pop_study",
        eeglab_source="functions/studyfunc/pop_study.m",
        help_text="pop_study",
        layout="supergui",
    )


def _dataset_row_commands(study: dict[str, Any], datasets: list[dict[str, Any]], result: dict[str, Any]) -> list[Any]:
    commands: list[Any] = []
    dipselect_commands = list(result.get("_dipselect_commands") or [])
    post_dipselect_comps: list[Any] = []
    removed = []
    initial_records = _dialog_datasetinfo(study, datasets)
    loaded_headers: dict[int, dict[str, Any]] = result.get("_loaded_headers") or {}
    rv_comps: dict[int, list[int]] = result.get("_rv_comps") or {}
    row_count = _study_row_count(initial_records, result)
    for index in range(1, row_count + 1):
        prefix = f"dataset_{index}_"
        has_existing = index <= len(initial_records)
        existing_path = _display_path(initial_records[index - 1]) if has_existing else ""
        filename = (
            str(result.get(f"{prefix}filename") or "").strip() if f"{prefix}filename" in result else existing_path
        )
        if has_existing and existing_path and f"{prefix}filename" in result and not filename:
            removed.append(index)
            continue
        has_new_file = bool(filename) and filename != existing_path
        if not has_existing and not has_new_file:
            continue
        base = (
            (loaded_headers.get(index) or {}) if has_new_file else (initial_records[index - 1] if has_existing else {})
        )
        row_cmds: list[Any] = []
        if has_new_file:
            row_cmds.extend(["load", filename])
        for field in ("subject", "condition", "group"):
            if f"{prefix}{field}" in result:
                val = str(result.get(f"{prefix}{field}") or "")
                if val != str(base.get(field) or ""):
                    row_cmds.extend([field, val])
        for field in ("session", "run"):
            if f"{prefix}{field}" in result:
                val_num = parse_optional_int_text(result.get(f"{prefix}{field}"))
                if val_num != parse_optional_int_text(base.get(field)):
                    row_cmds.extend([field, val_num])
        components = result.get(f"{prefix}components")
        if dipselect_commands and (has_new_file or index in loaded_headers) and index not in rv_comps:
            shown_comps = (
                components if isinstance(components, list) else parse_numeric_sequence(base.get("comps"), dtype=int)
            )
            post_dipselect_comps.extend(["index", index, "comps", shown_comps])
        elif isinstance(components, list):
            base_comps = rv_comps[index] if index in rv_comps else parse_numeric_sequence(base.get("comps"), dtype=int)
            if components != base_comps:
                if dipselect_commands:
                    post_dipselect_comps.extend(["index", index, "comps", components])
                else:
                    row_cmds.extend(["comps", components])
        if row_cmds:
            commands.extend(["index", index, *row_cmds])
    commands.extend(dipselect_commands)
    commands.extend(post_dipselect_comps)
    for index in removed:
        commands.extend(["remove", index])
    return commands


def _study_row_count(datasets: list[dict[str, Any]], result: dict[str, Any]) -> int:
    row_indices = [len(datasets)]
    for key in result:
        if not key.startswith("dataset_"):
            continue
        parts = key.split("_", 2)
        if len(parts) == 3 and parts[1].isdigit():
            row_indices.append(int(parts[1]))
    return max(row_indices)


def _display_path(info: dict[str, Any]) -> str:
    filename = str(info.get("filename") or "")
    filepath = str(info.get("filepath") or "")
    return f"{filepath}/{filename}" if filepath and filename else filename


def _display_optional_number(value: Any) -> str:
    if value in (None, "", []):
        return ""
    if isinstance(value, list):
        return " ".join(str(item) for item in value)
    return str(value)


def _has_clusters(study: dict[str, Any]) -> bool:
    clusters = study.get("cluster") or []
    return any(
        isinstance(cluster, dict) and not str(cluster.get("name") or "").lower().startswith("parentcluster")
        for cluster in clusters
    )


def _reject_delclust_when_no_clusters(_values: Any, update: Any) -> None:
    update({"delete_cluster_info": False})
    raise ValueError("No cluster present")


def _dataset_component_count(datasets: list[dict[str, Any] | None], index: int) -> int:
    if index > len(datasets) or datasets[index - 1] is None:
        return 0
    eeg = datasets[index - 1]
    assert eeg is not None
    weights = eeg.get("icaweights")
    if weights is not None and hasattr(weights, "shape"):
        return int(weights.shape[0])
    return 0


__all__ = ["pop_study", "pop_study_dialog_spec"]
