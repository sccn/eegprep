"""Create or edit an EEGPrep STUDY from loaded datasets."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args, parse_numeric_sequence
from eegprep.functions.studyfunc._study_utils import (
    as_alleeg_list,
    build_matlab_call,
    ensure_study,
    format_components_button,
    matlab_flat_commands,
    parse_optional_int_text,
)
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_editset import std_editset
from eegprep.functions.studyfunc.std_makedesign import std_makedesign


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
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    gui = options.pop("gui", gui)
    name = options.pop("name", name)
    task = options.pop("task", task)
    notes = options.pop("notes", notes)
    design = options.pop("design", design)
    commands = options.pop("commands", commands)
    rmclust = options.pop("rmclust", rmclust)
    if options:
        raise ValueError(f"Unknown pop_study option(s): {', '.join(sorted(options))}")
    use_gui = is_on(gui) if gui is not None else False
    study = ensure_study(STUDY)
    remove_clusters = is_on(rmclust) if rmclust is not None else False

    if use_gui:
        result = inputgui(pop_study_dialog_spec(study, datasets), renderer=renderer)
        if result is None:
            return (study, datasets, "") if return_com else (study, datasets)
        name = result.get("name", study.get("name", ""))
        task = result.get("task", study.get("task", ""))
        notes = result.get("notes", study.get("notes", ""))
        remove_clusters = bool(result.get("delete_cluster_info"))
        commands = _dataset_row_commands(datasets, result)
    if not datasets:
        raise ValueError("pop_study requires at least one loaded dataset")
    study, datasets, _edit_command = std_editset(
        study,
        ALLEEG,
        name=name if name is not None else study.get("name", "EEGPrep study"),
        task=task if task is not None else study.get("task", ""),
        notes=notes if notes is not None else study.get("notes", ""),
        commands=commands,
        return_com=True,
    )
    if remove_clusters:
        study["cluster"] = []
    if not study.get("name"):
        study["name"] = "EEGPrep study"
    if design:
        study, _design_command = std_makedesign(study, datasets, 1, name=design, return_com=True)
    else:
        study, datasets = std_checkset(study, datasets)
    command = build_matlab_call(
        ("STUDY", "ALLEEG"),
        "std_editset",
        "STUDY",
        "ALLEEG",
        name=study.get("name", ""),
        task=study.get("task", "") or None,
        notes=study.get("notes", "") or None,
        commands=matlab_flat_commands(commands) if commands else None,
        updatedat="on",
        rmclust="on" if remove_clusters else None,
    )
    return (study, datasets, command) if return_com else (study, datasets)


def pop_study_dialog_spec(STUDY: dict[str, Any] | None, ALLEEG: list[dict[str, Any]] | None) -> DialogSpec:
    """Return the EEGLAB-like STUDY metadata dialog spec."""
    study = ensure_study(STUDY)
    checked, datasets = std_checkset(study, ALLEEG)
    title = (
        "Create a new STUDY set -- pop_study()"
        if not STUDY or not STUDY.get("datasetinfo")
        else "Edit STUDY set information - pop_study()"
    )
    datasetinfo = checked.get("datasetinfo") or []
    visible_rows = max(10, len(datasetinfo))
    coming_soon = CallbackSpec(
        "show_message",
        {
            "title": "STUDY dataset editor",
            "message": (
                "This EEGLAB subdialog is not available yet in EEGPrep. "
                "Edit dataset metadata in this table or use pop_studywizard for dataset import."
            ),
        },
    )
    controls: list[ControlSpec] = [
        ControlSpec("text", "Create a new STUDY set", font_weight="bold"),
        ControlSpec("spacer"),
        ControlSpec("text", "STUDY set name:"),
        ControlSpec("edit", tag="name", value=str(checked.get("name") or "")),
        ControlSpec("spacer"),
        ControlSpec("text", "STUDY set task name:"),
        ControlSpec("edit", tag="task", value=str(checked.get("task") or "")),
        ControlSpec("spacer"),
        ControlSpec("text", "STUDY set notes:"),
        ControlSpec("edit", tag="notes", value=str(checked.get("notes") or "")),
        ControlSpec("spacer"),
        ControlSpec("spacer"),
        ControlSpec("text", "dataset filename", font_weight="bold"),
        ControlSpec("text", "browse", font_weight="bold"),
        ControlSpec("text", "subject", font_weight="bold"),
        ControlSpec("text", "session", font_weight="bold"),
        ControlSpec("text", "run", font_weight="bold"),
        ControlSpec("text", "condition", font_weight="bold"),
        ControlSpec("text", "group", font_weight="bold"),
        ControlSpec(
            "pushbutton",
            "Select by r.v.",
            tag="select_by_rv",
            callback=_button_callback(coming_soon, "select_by_rv"),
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
        for row in range(1, visible_rows + 1)
    ]
    for index in range(1, visible_rows + 1):
        info = datasetinfo[index - 1] if index <= len(datasetinfo) else {}
        component_values = parse_numeric_sequence(info.get("comps"), dtype=int)
        browse_tag = f"dataset_{index}_browse"
        filename_tag = f"dataset_{index}_filename"
        components_tag = f"dataset_{index}_components"
        controls.extend(
            (
                ControlSpec("text", str(index)),
                ControlSpec(
                    "edit",
                    tag=filename_tag,
                    value=_display_path(info),
                ),
                ControlSpec(
                    "pushbutton",
                    "...",
                    tag=browse_tag,
                    callback=CallbackSpec(
                        "select_file",
                        {
                            "button": browse_tag,
                            "target": filename_tag,
                            "mode": "open",
                            "caption": "Choose dataset to add to STUDY -- pop_study()",
                            "filter": "EEGLAB datasets (*.set *.SET)",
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
                    format_components_button(component_values),
                    tag=components_tag,
                    value=component_values,
                    callback=CallbackSpec(
                        "select_study_components",
                        {
                            "button": components_tag,
                            "count": _dataset_component_count(datasets, index),
                            "initial": component_values,
                            "row": index - 1,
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
    controls.extend(
        (
            ControlSpec(
                "text",
                "Important note: Removed datasets will not be saved before being deleted from EEGPrep memory",
            ),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "", tag="delete_cluster_info", value=False),
            ControlSpec(
                "text",
                "Delete cluster information (to allow loading new datasets, set new components for clustering, etc.)",
            ),
        )
    )
    # The component button gets 0.9, not EEGLAB's 0.6, so "Comp.: 100 101 102" fits; the 0.3 comes from
    # the filename column (0.75, not 1.05), so the other columns keep EEGLAB's widths.
    header_geometry = (0.2, 0.75, 0.35, 0.4, 0.35, 0.25, 0.6, 0.4, 0.9, 0.3)
    geometry = [(1,), (0.2, 1, 3.5), (0.2, 1, 3.5), (0.2, 1, 3.5), (1,), header_geometry]
    geometry.extend(header_geometry for _index in range(visible_rows))
    geometry.extend(((1,), (1,), (0.14, 3)))
    return DialogSpec(
        title=title,
        controls=tuple(controls),
        geometry=tuple(geometry),
        function_name="pop_study",
        eeglab_source="functions/studyfunc/pop_study.m",
        help_text="pop_study",
        size=(1080, 834),
        scrollable=visible_rows > 10,
        content_margins=(26, 20, 26, 16),
        row_spacing=8,
        button_size=(54, 20),
        extra_stylesheet="""
            QDialog#pop_study QLabel,
            QDialog#pop_study QCheckBox,
            QDialog#pop_study QPushButton,
            QDialog#pop_study QLineEdit {
                font-size: 15px;
            }
            QDialog#pop_study QLineEdit {
                min-height: 28px;
                max-height: 28px;
                padding: 0 2px;
            }
            QDialog#pop_study QPushButton {
                min-height: 27px;
                max-height: 27px;
                padding: 0 4px;
            }
        """,
        # EEGLAB sizes buttons by geometry, not label, so every row keeps its columns.
        weighted_columns=True,
        known_differences=(
            "EEGPrep Phase 5a edits loaded dataset metadata; dataset browsing is provided by pop_studywizard.",
            "All dataset rows are listed in one scrollable table instead of EEGLAB's pages of ten.",
            "The component button column is wider and the filename column narrower than EEGLAB's, "
            "so three-digit component labels are not cut.",
            "Clear resets the row's metadata to defaults; EEGLAB's CLear removes the dataset from the STUDY and ALLEEG.",
        ),
    )


def _dataset_row_commands(datasets: list[dict[str, Any]], result: dict[str, Any]) -> list[Any]:
    commands: list[Any] = []
    row_count = _study_row_count(datasets, result)
    for index in range(1, row_count + 1):
        prefix = f"dataset_{index}_"
        filename = str(result.get(f"{prefix}filename") or "").strip()
        existing_path = _display_path(datasets[index - 1]) if index <= len(datasets) else ""
        has_existing = index <= len(datasets)
        has_new_file = bool(filename) and filename != existing_path
        if not has_existing and not has_new_file:
            continue
        commands.extend(["index", index])
        if has_new_file:
            commands.extend(["load", filename])
        if f"{prefix}subject" in result:
            commands.extend(["subject", str(result.get(f"{prefix}subject") or "")])
        if f"{prefix}condition" in result:
            commands.extend(["condition", str(result.get(f"{prefix}condition") or "")])
        if f"{prefix}group" in result:
            commands.extend(["group", str(result.get(f"{prefix}group") or "")])
        if f"{prefix}session" in result:
            commands.extend(["session", parse_optional_int_text(result.get(f"{prefix}session"))])
        if f"{prefix}run" in result:
            commands.extend(["run", parse_optional_int_text(result.get(f"{prefix}run"))])
        components = result.get(f"{prefix}components")
        if isinstance(components, list):
            commands.extend(["comps", components])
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


def _button_callback(template: CallbackSpec, button: str) -> CallbackSpec:
    params = dict(template.params)
    params["button"] = button
    return CallbackSpec(template.name, params, template.matlab_callback)


def _dataset_component_count(datasets: list[dict[str, Any]], index: int) -> int:
    if index > len(datasets):
        return 0
    eeg = datasets[index - 1]
    weights = eeg.get("icaweights")
    if weights is not None and hasattr(weights, "shape"):
        return int(weights.shape[0])
    return 0


__all__ = ["pop_study", "pop_study_dialog_spec"]
