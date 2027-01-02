"""BIDS metadata editors and a file-level dataset check."""

from __future__ import annotations

import csv
import json
import math
import re
import shutil
import subprocess
from importlib.resources import files
from io import StringIO
from pathlib import Path
from typing import Any

from eegprep.functions.guifunc.file_dialogs import choose_path
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.macos import activate_application
from eegprep.functions.guifunc.theme import EEGLAB_BACKGROUND, EEGLAB_TEXT
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.guifunc.warndlg2 import warndlg2
from eegprep.functions.popfunc._pop_utils import format_history_value, parse_key_value_args
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.plugins.EEG_BIDS.bids_info import bids_edits, bids_section
from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files
from eegprep.plugins.EEG_BIDS.pop_exportbids import EVENT_SIDECAR_DEFAULTS, _dataset_info, pop_exportbids
from eegprep.plugins.EEG_BIDS.sidecar import read_bids_text

_README_TEMPLATE = files("eegprep").joinpath("resources", "bids_template_README.md").read_text(encoding="utf-8")

_TASK_FIELDS = (
    ("Name", "* Dataset name"),
    ("TaskName", "* Task name (no space)"),
    ("README", "README"),
    ("TaskDescription", "Participant task description"),
    ("Instructions", "Participant instructions"),
    ("Authors", "Authors"),
    ("ReferencesAndLinks", "References and links"),
    ("CogAtlasID", "Task-relevant Cognitive Atlas term"),
    ("CogPOID", "Task-relevant CogPO term"),
    ("InstitutionName", "Institution"),
    ("InstitutionalDepartmentName", "Department"),
    ("InstitutionAddress", "Institution location"),
    ("CapManufacturer", "Cap manufacturer"),
    ("CapManufacturersModelName", "Cap model"),
    ("EEGReference", "EEG reference location"),
    ("EEGGround", "EEG ground electrode location"),
    ("EEGPlacementScheme", "EEG montage system (10-20, 10-10, custom)"),
    ("Manufacturer", "EEG amplifier maker"),
    ("ManufacturersModelName", "EEG amplifier model"),
    ("DeviceSerialNumber", "EEG amplifier serial #"),
    ("SoftwareVersions", "EEG acquisition software version"),
    ("HardwareFilters", "Hardware filters"),
    ("SoftwareFilters", "Software filters"),
)
_PARTICIPANT_FIELDS = (
    ("participant_id", "Subject code"),
    ("Gender", "Gender"),
    ("Age", "Age"),
    ("Group", "Group"),
    ("HeadCircumference", "Head circumference"),
    ("SubjectArtefactDescription", "Subject artefact description"),
)
_EVENT_FIELDS = (
    ("onset", "onset"),
    ("duration", "duration"),
    ("sample", "sample"),
    ("value", "value"),
    ("trial_type", "trial_type"),
    ("stim_file", "stim_file"),
    ("response_time", "response_time"),
)


def bids_exporter(
    EEG: dict[str, Any] | list[dict[str, Any]] | None = None,
    output_dir: str | Path | None = None,
    *,
    entries: list[dict[str, Any]] | None = None,
    gui: bool = False,
    renderer: Any = None,
) -> tuple[str, str]:
    """Export datasets, or raw files chosen from the welcome page and file grid.

    With no loaded dataset, ``gui=True`` opens the welcome page and then a
    file grid. Cancel returns empty strings and writes nothing.
    """
    if entries is not None or (EEG is None and (gui or renderer is not None)):
        return _export_wizard(output_dir, entries, renderer)
    if EEG is None:
        raise ValueError(
            "bids_exporter: no datasets were given. Call bids_exporter(gui=True) and choose the raw files to export."
        )
    return pop_exportbids(EEG, output_dir, return_com=True)


def pop_taskinfo(
    target: dict[str, Any],
    *,
    gui: bool = False,
    renderer: Any = None,
    datasets: list[dict[str, Any]] | None = None,
    **metadata: Any,
) -> tuple[dict[str, Any], str]:
    """Attach BIDS task metadata to an EEG or STUDY dict.

    ``gui=True`` opens the field dialog from ``pop_taskinfo.m``. Keyword
    arguments still update ``etc.bids.task`` without a dialog.
    """
    if gui or renderer is not None:
        initial = _task_initial(datasets[0]) if datasets else {}
        initial.update(_task_initial(target))
        collected = _dialog_metadata(pop_taskinfo_dialog_spec(), renderer, initial)
        if collected is None:
            return target, ""
        cleared = initial.keys() - collected.keys()
        for dataset in [target, *(datasets or [])]:
            info = dataset.get("BIDS")
            if not isinstance(info, dict):
                continue
            edits = bids_edits(dataset, "task")
            for section in (info.get("gInfo"), info.get("tInfo"), edits):
                if isinstance(section, dict):
                    for key in cleared:
                        section.pop(key, None)
        metadata = {**metadata, **collected}
    updated, command = _update_bids_metadata(target, "task", metadata, "pop_taskinfo")
    _fan_out(datasets, "task", metadata)
    return updated, command


def pop_participantinfo(
    target: dict[str, Any],
    study: dict[str, Any] | str | None = None,
    *args: Any,
    gui: bool = False,
    renderer: Any = None,
    datasets: list[dict[str, Any]] | None = None,
    rows: list[dict[str, Any]] | None = None,
    column_info: dict[str, dict[str, str]] | None = None,
    **metadata: Any,
) -> tuple[dict[str, Any], str]:
    """Attach BIDS participant metadata to an EEG or STUDY dict.

    EEGLAB's second argument is ``STUDY``. Pass that dict positionally when
    replaying a history line. ``rows`` is one dict per dataset
    (participant_id, Gender, Age, Group, and the other participants.tsv
    columns). ``column_info`` is the column Description/Units table written
    to participants.json.
    """
    if isinstance(study, str):
        args = (study, *args)
    options = parse_key_value_args(args, metadata)
    rows = options.pop("rows", rows)
    column_info = options.pop("column_info", column_info)
    metadata = options
    if rows is not None or (gui and renderer is None):
        if rows is None:
            source = target if "datasetinfo" in target else study if isinstance(study, dict) else None
            edited, dialog_columns = _participant_table(datasets or [target], source)
            if edited is None:
                return target, ""
            column_info = dialog_columns
        else:
            edited = rows
        _store_participant_rows(datasets or [target], edited, column_info)
        return target, _participant_history()
    if gui or renderer is not None:
        collected = _dialog_metadata(pop_participantinfo_dialog_spec(), renderer, _participant_initial(target))
        if collected is None:
            return target, ""
        if not str(collected.get("participant_id") or "").strip():
            raise ValueError(
                "pop_participantinfo: No subject ID found. Fill in Subject code (participant_id), then press Ok."
            )
        metadata = {**metadata, **collected}
    updated, command = _update_bids_metadata(target, "participant", metadata, "pop_participantinfo")
    _fan_out(datasets, "participant", metadata)
    return updated, command


def pop_eventinfo(
    target: dict[str, Any],
    *,
    gui: bool = False,
    renderer: Any = None,
    datasets: list[dict[str, Any]] | None = None,
    event_fields: list[dict[str, Any]] | None = None,
    **metadata: Any,
) -> tuple[dict[str, Any], str]:
    """Attach BIDS event metadata to an EEG or STUDY dict.

    ``event_fields`` is the event table: each row has ``bids_field`` plus
    EEGLAB Field, Levels, LongName, Description, Units, UnitPrefix, and TermURL. Export combines
    the unit and prefix in ``*_events.json``.
    """
    stored = bids_section(target, "event")
    if not stored and datasets:
        stored = next(
            (
                section
                for dataset in datasets
                if isinstance(dataset, dict) and (section := bids_section(dataset, "event"))
            ),
            {},
        )
    if event_fields is not None or (gui and renderer is None):
        edited = event_fields if event_fields is not None else _event_table(stored)
        if edited is None:
            return target, ""
        metadata = {**metadata, **_event_field_map(edited)}
        if event_fields is None:
            for dataset in (target, *(datasets or [])):
                if not isinstance(dataset, dict):
                    continue
                etc = dataset.get("etc")
                bids = etc.get("bids") if isinstance(etc, dict) else None
                section = bids.get("event") if isinstance(bids, dict) else None
                if isinstance(section, dict):
                    for name in set(section) - set(metadata):
                        del section[name]
    elif gui or renderer is not None:
        collected = _dialog_metadata(pop_eventinfo_dialog_spec(), renderer, stored)
        if collected is None:
            return target, ""
        metadata = {**metadata, **collected}
    updated, command = _update_bids_metadata(target, "event", metadata, "pop_eventinfo")
    _fan_out(datasets, "event", metadata)
    return updated, command


def pop_taskinfo_dialog_spec() -> DialogSpec:
    """Return the task and EEG acquisition fields from ``pop_taskinfo.m``."""
    fields = dict(_TASK_FIELDS)
    fields.update(
        Name="Dataset name*",
        TaskName="Task name (no space)",
        EEGReference="EEG reference location*",
        SoftwareFilters="Software filters*",
        PowerLineFrequency="Line frequency (Hz)*",
    )
    experiment = (
        "Name",
        "TaskName",
        "README",
        "TaskDescription",
        "Instructions",
        "Authors",
        "ReferencesAndLinks",
        "CogAtlasID",
        "CogPOID",
        "InstitutionName",
        "InstitutionalDepartmentName",
        "InstitutionAddress",
    )
    acquisition = (
        "CapManufacturer",
        "CapManufacturersModelName",
        "EEGReference",
        "EEGGround",
        "EEGPlacementScheme",
        "Manufacturer",
        "ManufacturersModelName",
        "DeviceSerialNumber",
        "SoftwareVersions",
        "HardwareFilters",
        "SoftwareFilters",
        "PowerLineFrequency",
    )
    controls = [
        ControlSpec("text", "BIDS task information", font_weight="bold"),
        ControlSpec("text", "BIDS EEG acquisition information", font_weight="bold"),
    ]
    geometry = [(1, 1)]
    heights = [1]
    for left, right in zip(experiment, acquisition, strict=True):
        multiline = left in ("README", "TaskDescription", "Instructions")
        controls.extend(
            (
                ControlSpec("text", fields[left], wrap=True, fit_width=left not in ("CogAtlasID", "CogPOID")),
                ControlSpec("textarea" if multiline else "edit", tag=left, horizontal_alignment="left"),
                ControlSpec(
                    "text",
                    fields[right],
                    wrap=True,
                    fit_width=right not in ("EEGPlacementScheme", "SoftwareVersions", "EEGGround"),
                ),
            )
        )
        if right == "PowerLineFrequency":
            controls.append(ControlSpec("popupmenu", "Select|50|60", tag=right, value=1))
        else:
            controls.append(ControlSpec("edit", tag=right, horizontal_alignment="left"))
        geometry.append((1.6, 2.2, 1.8, 2.2))
        heights.append(4 if multiline else 1.7)
    controls.extend(
        (
            ControlSpec("text", "For several tasks, script using bids_export"),
            ControlSpec(
                "pushbutton",
                "Show README template",
                tag="template",
                callback=CallbackSpec(
                    "edit_text",
                    {
                        "button": "template",
                        "target": "README",
                        "title": "Dataset README",
                        "label": "Edit the template, then press Ok to use it as the README.",
                        "value": _README_TEMPLATE,
                    },
                ),
            ),
            ControlSpec("text", "* Required field"),
        )
    )
    geometry.append((2, 1, 2))
    heights.append(1)
    return DialogSpec(
        title="BIDS task information -- pop_taskinfo()",
        function_name="pop_taskinfo",
        help_text="pop_taskinfo",
        eeglab_source="plugins/EEG-BIDS/pop_taskinfo.m",
        layout="supergui",
        geometry=tuple(geometry),
        geomvert=tuple(heights),
        controls=tuple(controls),
        scrollable=True,
    )


def pop_participantinfo_dialog_spec() -> DialogSpec:
    """Return the participant columns from ``pop_participantinfo.m`` line 160."""
    controls = [ControlSpec("text", "Participant information", font_weight="bold")]
    for tag, label in _PARTICIPANT_FIELDS:
        controls.extend((ControlSpec("text", label), ControlSpec("edit", tag=tag)))
    return DialogSpec(
        title="Edit BIDS participant info - pop_participantinfo",
        function_name="pop_participantinfo",
        eeglab_source="plugins/EEG-BIDS/pop_participantinfo.m",
        geometry=tuple([1] + [[1, 2]] * len(_PARTICIPANT_FIELDS)),
        controls=tuple(controls),
    )


def pop_eventinfo_dialog_spec() -> DialogSpec:
    """Return the event fields from ``pop_eventinfo.m`` line 59."""
    controls = [ControlSpec("text", "BIDS information for EEG.event fields", font_weight="bold")]
    for tag, label in _EVENT_FIELDS:
        controls.extend((ControlSpec("text", label), ControlSpec("edit", tag=tag)))
    return DialogSpec(
        title="Edit BIDS event info - pop_eventinfo",
        function_name="pop_eventinfo",
        eeglab_source="plugins/EEG-BIDS/pop_eventinfo.m",
        geometry=tuple([1] + [[1, 2]] * len(_EVENT_FIELDS)),
        controls=tuple(controls),
    )


_VALIDATOR_NOTE = (
    "validate_bids: this was a sidecar check only. The official bids-validator was not found on PATH. "
    "Install it with `npm install -g bids-validator` or `deno install -A jsr:@bids/validator`, "
    "then run validate_bids again."
)


def validate_bids(root: str | Path) -> dict[str, list[str] | str | None]:
    """Check BIDS sidecars, then the official bids-validator when it is installed.

    ``pop_validatebids.m`` runs the bids-validator plugin. This function runs
    ``bids-validator`` or ``npx --no-install bids-validator`` when that command
    is on PATH, and ``deno run -A jsr:@bids/validator`` when ``deno`` is on PATH.
    It does not write a report file into the dataset. ``note`` tells the GUI
    when only the sidecar check ran.
    """
    path = Path(root)
    errors: list[str] = []
    warnings: list[str] = []
    if not path.exists():
        errors.append(
            f"validate_bids: BIDS path does not exist: {path}. Pass the folder that contains dataset_description.json."
        )
        return {"errors": errors, "warnings": warnings, "note": _VALIDATOR_NOTE}
    if not (path / "dataset_description.json").exists():
        errors.append(
            f"validate_bids: dataset_description.json is missing from {path}. "
            "Export the folder with pop_exportbids, which writes that file."
        )
    if not (path / "README").exists():
        errors.append(
            f"validate_bids: README is missing from {path}. "
            "Export the folder with pop_exportbids, which writes README, *_eeg.json, and *_electrodes.tsv."
        )
    try:
        files = bids_list_eeg_files(str(path))
    except Exception as exc:
        errors.append(f"validate_bids: could not list EEG files in {path}. {exc}")
        files = []
    if not files:
        errors.append(
            f"validate_bids: no supported EEG files were found in {path}. "
            "Export a .set, .edf, .bdf, or BrainVision file with pop_exportbids."
        )
    eeg_json = list(path.rglob("*_eeg.json"))
    electrodes = list(path.rglob("*_electrodes.tsv"))
    if files and not eeg_json:
        errors.append(
            f"validate_bids: no *_eeg.json sidecar in {path}. "
            "Re-export with pop_exportbids so each recording has an eeg.json file."
        )
    if files and not electrodes:
        errors.append(
            f"validate_bids: no *_electrodes.tsv file in {path}. "
            "Re-export with pop_exportbids so each recording has an electrodes.tsv file."
        )
    _check_coordsystem_names(path, errors)
    coordsystems = list(path.rglob("*_coordsystem.json")) + list(path.glob("coordsystem.json"))
    if electrodes and not coordsystems:
        errors.append(
            f"validate_bids: electrodes.tsv is present in {path} but no *_coordsystem.json was found. "
            "Re-export with pop_exportbids, which writes the coordinate-system sidecar beside electrodes.tsv."
        )
    note = _run_official_validator(path, errors, warnings)
    return {"errors": errors, "warnings": warnings, "note": note}


def _check_coordsystem_names(path: Path, errors: list[str]) -> None:
    """Flag coordinate-system names that BIDS rejects, even without bids-validator."""
    forbidden = ("_run-", "_task-", "_desc-", "_rec-")
    for file in path.rglob("*coordsystem.json"):
        if any(token in file.name for token in forbidden):
            errors.append(
                f"validate_bids: {file.name} uses a BIDS entity that coordsystem.json does not allow. "
                "Remove run-, task-, desc-, and rec- from that filename, then validate again."
            )


_PARTICIPANT_COLUMNS = (
    "participant_id",
    "Gender",
    "Age",
    "Group",
    "HeadCircumference",
    "SubjectArtefactDescription",
)
_EVENT_COLUMNS = ("bids_field", "eeglab_field", "Levels", "LongName", "Description", "Units", "UnitPrefix", "TermURL")
_WIZARD_PAGE_ROWS = 10
_WIZARD_FIELDS = ("file", "subject", "session", "run", "condition", "group", "task")
_WIZARD_ROW = (0.2, 1.05, 0.35, 0.4, 0.35, 0.25, 0.6, 0.4, 0.6, 0.3)
_WIZARD_HEADERS = (
    "",
    "Raw dataset filename",
    "browse",
    "subject",
    "session",
    "run",
    "condition",
    "group",
    "task",
    "",
)


def _export_wizard(
    output_dir: str | Path | None,
    entries: list[dict[str, Any]] | None,
    renderer: Any,
) -> tuple[str, str]:
    if entries is None:
        welcome = inputgui(bids_exporter_welcome_spec(), renderer=renderer)
        if welcome is None:
            return "", ""
        if renderer is not None and hasattr(renderer, "run"):
            grid = inputgui(bids_exporter_grid_spec(), renderer=renderer)
            if grid is None:
                return "", ""
            output_dir = str(grid.get("output") or output_dir or "").strip()
            entries = _entries_from_grid(grid)
        else:
            collected = _qt_export_grid()
            if collected is None:
                return "", ""
            output_dir, entries = collected
    if not entries:
        raise ValueError(
            "bids_exporter: no files were entered. Fill at least one raw-file row on the export grid, then press Ok."
        )
    if not output_dir:
        raise ValueError(
            "bids_exporter: an output folder is required. Enter the output folder on the export grid, then press Ok."
        )
    datasets = []
    for entry in entries:
        dataset = _load_recording(str(entry["file"]))
        if entry.get("subject"):
            dataset["subject"] = entry["subject"]
        for key in ("session", "run", "condition", "group", "task"):
            if entry.get(key):
                dataset[key] = entry[key]
        datasets.append(dataset)
    task = str(entries[0].get("task") or "eeg")
    return pop_exportbids(datasets, output_dir, task=task, return_com=True)


def bids_exporter_welcome_spec() -> DialogSpec:
    """Return the BIDS exporter welcome page from ``bids_exporter.m``."""
    return DialogSpec(
        title="BIDS export wizard -- bids_exporter()",
        function_name="bids_exporter",
        eeglab_source="plugins/EEG-BIDS/bids_exporter.m",
        geometry=((1,), (1,)),
        geomvert=(1, 3),
        ok_label="Continue",
        button_size=(110, 20),
        controls=(
            ControlSpec("text", "Welcome to the EEG-BIDS exporter tool!", font_weight="bold"),
            ControlSpec(
                "text",
                "This tool allows you to select binary EEG files\n"
                "and format them to a BIDS dataset. For more information\n"
                "see the online help at https://eegbids.org",
            ),
        ),
    )


def bids_exporter_grid_spec(row_count: int | None = None) -> DialogSpec:
    """Return one page of the raw-file grid from ``pop_studywizard.m``.

    The interactive wizard shows ``_WIZARD_PAGE_ROWS`` rows and pages with
    ``<`` and ``>`` for any number of datasets. ``row_count`` selects how many
    rows this spec lists when a caller builds the page itself.
    """
    count = _WIZARD_PAGE_ROWS if row_count is None else int(row_count)
    if count < 1:
        raise ValueError(
            "bids_exporter: the file grid needs at least one row. "
            "Pass row_count as a positive whole number, then open the wizard again."
        )
    controls: list[ControlSpec] = [
        ControlSpec("text", "Output folder"),
        ControlSpec("edit", tag="output"),
        ControlSpec("text", "Select datasets", font_weight="bold"),
    ]
    geometry: list[tuple[float, ...] | tuple[int, ...]] = [(1, 3), (1,)]
    controls.extend(ControlSpec("text", header) for header in _WIZARD_HEADERS)
    geometry.append(_WIZARD_ROW)
    for index in range(1, count + 1):
        controls.extend(
            [
                ControlSpec("text", str(index)),
                ControlSpec("edit", tag=f"file{index}"),
                ControlSpec(
                    "pushbutton",
                    "...",
                    tag=f"browse{index}",
                    callback=CallbackSpec(
                        "select_file",
                        {
                            "button": f"browse{index}",
                            "target": f"file{index}",
                            "caption": "Choose dataset to add -- pop_studywizard()",
                        },
                    ),
                ),
                ControlSpec("edit", tag=f"subject{index}"),
                ControlSpec("edit", tag=f"session{index}"),
                ControlSpec("edit", tag=f"run{index}"),
                ControlSpec("edit", tag=f"condition{index}"),
                ControlSpec("edit", tag=f"group{index}"),
                ControlSpec("edit", tag=f"task{index}"),
                ControlSpec(
                    "pushbutton",
                    "Clear",
                    tag=f"clear{index}",
                    callback=CallbackSpec(
                        "clear_widgets",
                        {
                            "button": f"clear{index}",
                            "targets": [f"{field}{index}" for field in _WIZARD_FIELDS],
                        },
                    ),
                ),
            ]
        )
        geometry.append(_WIZARD_ROW)
    controls.extend(
        [
            ControlSpec("pushbutton", "<", tag="prev_page"),
            ControlSpec("text", "Page 1", tag="page"),
            ControlSpec("pushbutton", ">", tag="next_page"),
        ]
    )
    geometry.append((1, 0.3, 1))
    return DialogSpec(
        title="BIDS export wizard -- bids_exporter()",
        function_name="bids_exporter",
        eeglab_source="functions/studyfunc/pop_studywizard.m",
        geometry=tuple(geometry),
        controls=tuple(controls),
        scrollable=False,
    )


def _entries_from_grid(grid: dict[str, Any]) -> list[dict[str, str]]:
    entries = []
    for index in _wizard_row_indexes(grid):
        filename = str(grid.get(f"file{index}") or "").strip()
        if not filename:
            continue
        entries.append(
            {
                "file": filename,
                "subject": str(grid.get(f"subject{index}") or "").strip(),
                "session": str(grid.get(f"session{index}") or "").strip(),
                "run": str(grid.get(f"run{index}") or "").strip(),
                "condition": str(grid.get(f"condition{index}") or "").strip(),
                "group": str(grid.get(f"group{index}") or "").strip(),
                "task": str(grid.get(f"task{index}") or "").strip(),
            }
        )
    return entries


class _ExportGrid:
    def __init__(
        self,
        dialog: Any,
        state: dict[str, Any],
        edits: list[dict[str, Any]],
        output: Any,
        page_label: Any,
        save_page: Any,
        shift: Any,
    ) -> None:
        self.dialog = dialog
        self.state = state
        self.edits = edits
        self.output = output
        self.page_label = page_label
        self.save_page = save_page
        self.shift = shift

    def exec(self) -> int:
        from PySide6.QtWidgets import QApplication

        activate_application(QApplication.instance())
        return int(self.dialog.exec())

    def show(self) -> None:
        self.dialog.show()

    def close(self) -> None:
        self.dialog.close()

    def findChildren(self, kind: Any) -> list[Any]:
        return list(self.dialog.findChildren(kind))


def _qt_export_grid() -> tuple[str, list[dict[str, str]]] | None:
    """Show the paged export grid and return the output folder plus filled rows."""
    from PySide6.QtWidgets import QDialog

    grid = _export_grid_dialog()
    if grid.exec() != int(QDialog.DialogCode.Accepted):
        return None
    grid.save_page()
    entries = [dict(row) for row in grid.state["rows"] if str(row.get("file") or "").strip()]
    return str(grid.output.text()).strip(), entries


def _export_grid_dialog() -> _ExportGrid:
    """Build the 10-row ``pop_studywizard`` page without showing it."""
    try:
        from PySide6 import QtWidgets
        from PySide6.QtWidgets import (
            QDialog,
            QGridLayout,
            QHBoxLayout,
            QLabel,
            QLineEdit,
            QPushButton,
            QVBoxLayout,
        )
    except ImportError as exc:
        raise ImportError(
            "bids_exporter: the export grid needs PySide6. "
            "Install it with `pip install eegprep[gui]`, then open the wizard again."
        ) from exc

    dialog = QDialog()
    dialog.setWindowTitle("BIDS export wizard -- bids_exporter()")
    state: dict[str, Any] = {
        "page": 0,
        "rows": [{field: "" for field in _WIZARD_FIELDS} for _ in range(_WIZARD_PAGE_ROWS)],
    }
    edits: list[dict[str, Any]] = []
    row_numbers: list[Any] = []
    grid = QGridLayout()
    for column, header in enumerate(_WIZARD_HEADERS):
        label = QLabel(header)
        label.setObjectName(f"header-{column}")
        grid.addWidget(label, 0, column)
    for column, weight in enumerate(_WIZARD_ROW):
        grid.setColumnStretch(column, max(1, round(weight * 100)))
    for row in range(1, _WIZARD_PAGE_ROWS + 1):
        widgets: dict[str, Any] = {}
        number = QLabel(str(row))
        number.setObjectName(f"row{row}")
        row_numbers.append(number)
        grid.addWidget(number, row, 0)
        file_edit = QLineEdit()
        file_edit.setObjectName(f"file{row}")
        widgets["file"] = file_edit
        grid.addWidget(file_edit, row, 1)
        browse = QPushButton("...")
        browse.setObjectName(f"browse{row}")

        def choose(_checked: bool = False, edit: Any = file_edit) -> None:
            name = choose_path(QtWidgets, dialog, "Choose dataset to add -- pop_studywizard()")
            if name:
                edit.setText(name)

        browse.clicked.connect(choose)
        grid.addWidget(browse, row, 2)
        for column, field in enumerate(_WIZARD_FIELDS[1:], start=3):
            edit = QLineEdit()
            edit.setObjectName(f"{field}{row}")
            widgets[field] = edit
            grid.addWidget(edit, row, column)
        clear = QPushButton("Clear")
        clear.setObjectName(f"clear{row}")

        def wipe(_checked: bool = False, row_widgets: dict[str, Any] = widgets) -> None:
            for edit in row_widgets.values():
                edit.setText("")

        clear.clicked.connect(wipe)
        grid.addWidget(clear, row, len(_WIZARD_FIELDS) + 2)
        edits.append(widgets)

    page_label = QLabel("Page 1")
    page_label.setObjectName("page")
    previous = QPushButton("<")
    previous.setObjectName("prev_page")
    following = QPushButton(">")
    following.setObjectName("next_page")
    output = QLineEdit()
    output.setObjectName("output")

    def blank() -> dict[str, str]:
        return {field: "" for field in _WIZARD_FIELDS}

    def ensure(page: int) -> None:
        needed = (page + 1) * _WIZARD_PAGE_ROWS
        while len(state["rows"]) < needed:
            state["rows"].append(blank())

    def save_page() -> None:
        start = state["page"] * _WIZARD_PAGE_ROWS
        ensure(state["page"])
        for offset, widgets in enumerate(edits):
            for field, widget in widgets.items():
                state["rows"][start + offset][field] = widget.text().strip()

    def load_page() -> None:
        ensure(state["page"])
        start = state["page"] * _WIZARD_PAGE_ROWS
        for offset, widgets in enumerate(edits):
            for field, widget in widgets.items():
                widget.setText(state["rows"][start + offset][field])
            row_numbers[offset].setText(str(start + offset + 1))
        page_label.setText(f"Page {state['page'] + 1}")

    def shift(delta: int) -> None:
        save_page()
        state["page"] = max(0, state["page"] + delta)
        load_page()

    previous.clicked.connect(lambda: shift(-1))
    following.clicked.connect(lambda: shift(1))
    help_button = QPushButton("Help")
    help_button.setObjectName("help")
    cancel_button = QPushButton("Cancel")
    cancel_button.setObjectName("cancel")
    ok_button = QPushButton("Ok")
    ok_button.setObjectName("ok")
    help_button.clicked.connect(lambda: _show_export_help(dialog))
    cancel_button.clicked.connect(dialog.reject)
    ok_button.clicked.connect(dialog.accept)
    buttons = QHBoxLayout()
    buttons.addWidget(help_button)
    buttons.addStretch(1)
    buttons.addWidget(cancel_button)
    buttons.addWidget(ok_button)
    pages = QHBoxLayout()
    pages.addWidget(previous)
    pages.addWidget(page_label)
    pages.addWidget(following)
    layout = QVBoxLayout(dialog)
    output_row = QHBoxLayout()
    output_row.addWidget(QLabel("Output folder"))
    output_row.addWidget(output)
    layout.addLayout(output_row)
    layout.addLayout(grid)
    layout.addLayout(pages)
    layout.addLayout(buttons)
    dialog.adjustSize()
    return _ExportGrid(dialog, state, edits, output, page_label, save_page, shift)


def _show_export_help(parent: Any) -> None:
    from eegprep.functions.guifunc.pophelp import pophelp

    pophelp("pop_exportbids", parent=parent)


def _wizard_row_indexes(grid: dict[str, Any]) -> list[int]:
    indexes = [int(key[4:]) for key in grid if key.startswith("file") and key[4:].isdigit()]
    return sorted(indexes)


def _participant_history() -> str:
    """Return the history line EEGLAB records for this dialog.

    EEGLAB's ``pop_participantinfo`` is interactive-only. EEGPrep applies
    ``rows`` in Python, and the recorded command stays the line EEGLAB writes.
    Replaying ``'rows'`` would open the table and never apply it.
    """
    return "[EEG, STUDY, command] = pop_participantinfo(EEG, STUDY);"


def _participant_table(
    datasets: list[dict[str, Any]], study: dict[str, Any] | None = None
) -> tuple[list[dict[str, str]] | None, dict[str, dict[str, str]]]:
    QDialog, QDialogButtonBox, _, Item, QVBoxLayout = _qt_widgets("pop_participantinfo")
    from PySide6 import QtWidgets
    from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QInputDialog, QLabel, QPushButton

    imported = bool(datasets and isinstance(datasets[0].get("BIDS"), dict))
    names = ["participant_id"] if imported else list(_PARTICIPANT_COLUMNS)
    descriptions = {}
    rows = []
    subjects = {}
    assignments = []
    # pop_participantinfo.m:82-85 reads EEG.subject, then STUDY.datasetinfo.subject.
    for dataset, info in zip(datasets, _dataset_info(study, len(datasets))):
        row = bids_section(dataset, "participant")
        for key, value in row.items():
            if isinstance(value, float):
                if math.isnan(value):
                    row[key] = ""
                elif value.is_integer():
                    row[key] = str(int(value))
        row["participant_id"] = str(
            row.get("participant_id") or _subject_text(dataset.get("subject")) or _subject_text(info.get("subject"))
        )
        for key in row:
            if key not in names:
                names.append(key)
        descriptions.update(bids_section(dataset, "participant_columns"))
        subject = _subject_text(row["participant_id"])
        position = subjects.get(subject) if subject else None
        if position is None:
            position = len(rows)
            rows.append({key: str(value) for key, value in row.items()})
            subjects[subject] = position
        else:
            for key, value in row.items():
                if str(value).strip() and not rows[position].get(key):
                    rows[position][key] = str(value)
        assignments.append(position)
    for key in descriptions:
        if key not in names:
            names.append(key)
    if imported:
        # pop_participantinfo.m sorts the display, while pInfo follows the original dataset order.
        def subject_key(index):
            return [int(part) if part.isdigit() else part for part in re.split(r"(\d+)", rows[index]["participant_id"])]

        order = sorted(range(len(rows)), key=subject_key)
        positions = {old: new for new, old in enumerate(order)}
        rows = [rows[index] for index in order]
        assignments = [positions[index] for index in assignments]
        for key in _PARTICIPANT_COLUMNS:
            if key not in names:
                names.append(key)
    defaults = {
        "Gender": "Participant gender",
        "Age": "Participant age",
        "Group": "Participant group",
        "HeadCircumference": "Head circumference",
        "SubjectArtefactDescription": "Subject artefact description",
    }
    keys = ("Field", "Description", "Levels", "Units")
    details = []
    for key in names:
        item = descriptions.get(key, {})
        details.append(
            {
                "Field": key,
                "Description": str(item.get("Description", defaults.get(key, ""))),
                "Units": str(item.get("Units", "")),
                "Levels": _levels_text(item.get("Levels")),
            }
        )
    dialog = QDialog()
    dialog.setWindowTitle("Edit BIDS participant info - pop_participantinfo")
    _style_metadata_dialog(dialog)
    participants = _fill_table(dialog, "bids-table", tuple(names), rows)
    columns = _fill_table(dialog, "bids-column-table", keys, details)
    participants.verticalHeader().hide()
    columns.verticalHeader().hide()
    columns.setColumnHidden(0, True)
    columns.verticalHeader().show()
    columns.setVerticalHeaderLabels(names)
    participants.setCurrentCell(0, 0)

    def add_column(name):
        name = name.strip()
        if not name or name in names:
            return
        index = len(names)
        names.append(name)
        participants.insertColumn(index)
        participants.setHorizontalHeaderItem(index, Item(name))
        columns.insertRow(index)
        columns.setItem(index, 0, Item(name))
        columns.setVerticalHeaderItem(index, Item(name))

    def edit_column():
        name, ok = QInputDialog.getText(dialog, "Participant column", "Column name")
        if ok and name.strip():
            add_column(name)
            columns.setCurrentCell(names.index(name.strip()), 1)
            cell = columns.currentItem()
            if cell is None:
                cell = Item("")
                columns.setItem(columns.currentRow(), 1, cell)
            columns.editItem(cell)

    def remove_column():
        index = participants.currentColumn()
        if index < 0 or names[index] in _PARTICIPANT_COLUMNS:
            return
        names.pop(index)
        participants.removeColumn(index)
        columns.removeRow(index)

    def import_columns():
        path = choose_path(QtWidgets, dialog, "Import participant columns", "", "Participant tables (*.tsv *.csv)")
        if not path:
            return
        try:
            reader = csv.DictReader(
                StringIO(read_bids_text(path)),
                delimiter="," if path.lower().endswith(".csv") else "\t",
                skipinitialspace=True,
            )
            headers = [field.strip() for field in (reader.fieldnames or []) if field and field.strip()]
            if "participant_id" not in headers:
                raise ValueError("The table needs a participant_id column.")
            records = [
                {
                    key.strip(): (value.strip() if isinstance(value, str) else "")
                    for key, value in row.items()
                    if key and key.strip()
                }
                for row in reader
            ]
            matched = {_subject_text(participants.item(i, 0).text()): i for i in range(participants.rowCount())}
            matched.pop("", None)
            if not any(_subject_text(row.get("participant_id")) in matched for row in records):
                raise ValueError("No participant_id matches a displayed subject.")
            for key in headers:
                add_column(key)
            for row in records:
                subject_id = _subject_text(row.get("participant_id"))
                if subject_id in matched:
                    for key, value in row.items():
                        if key != "participant_id" and key in names and value:
                            participants.setItem(matched[subject_id], names.index(key), Item(value))
        except (OSError, UnicodeError, ValueError) as exc:
            warndlg2(str(exc), "Import participant columns", parent=dialog)

    tools = QHBoxLayout()
    for label, action in (
        ("Import column(s)", import_columns),
        ("Add/Edit column", edit_column),
        ("Remove column", remove_column),
    ):
        button = QPushButton(label)
        button.clicked.connect(action)
        tools.addWidget(button)
    grid = QGridLayout()
    for col, title in enumerate(("Participant information", "BIDS metadata for participant fields")):
        heading = QLabel(title)
        font = heading.font()
        font.setBold(True)
        heading.setFont(font)
        grid.addWidget(heading, 0, col)
    grid.addWidget(participants, 1, 0, 2, 1)
    grid.addWidget(columns, 1, 1)
    grid.addLayout(tools, 3, 0)
    grid.setRowStretch(1, 1)
    grid.setRowStretch(2, 1)
    grid.setColumnStretch(0, 2)
    grid.setColumnStretch(1, 3)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, dialog)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    layout = QVBoxLayout(dialog)
    layout.addLayout(grid)
    layout.addWidget(buttons)
    dialog.resize(
        participants.horizontalHeader().length()
        + columns.horizontalHeader().length()
        + columns.verticalHeader().width(),
        2 * (columns.verticalHeader().length() + columns.horizontalHeader().height()) + 4 * buttons.sizeHint().height(),
    )
    from PySide6.QtWidgets import QApplication

    activate_application(QApplication.instance())
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None, {}
    edited = _read_table(participants, tuple(names))
    metadata = {}
    for item in _read_table(columns, keys):
        field = item.pop("Field", "")
        if field and item:
            if item.get("Levels"):
                item["Levels"] = _levels_value(item["Levels"])
            metadata[field] = item
    return [edited[index] for index in assignments], metadata


def _style_metadata_dialog(dialog: Any) -> None:
    dialog.setObjectName("bidsMetadata")
    dialog.setStyleSheet(
        f"QDialog#bidsMetadata {{ background-color: {EEGLAB_BACKGROUND}; }} "
        f"QDialog#bidsMetadata QLabel {{ color: {EEGLAB_TEXT}; }}"
    )


def _event_table(stored: dict[str, Any]) -> list[dict[str, str]] | None:
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QTableWidgetItem

    QDialog, QDialogButtonBox, _, _, QVBoxLayout = _qt_widgets("pop_eventinfo")
    dialog = QDialog()
    dialog.setWindowTitle("Edit BIDS event info - pop_eventinfo")
    _style_metadata_dialog(dialog)
    rows = _event_rows(stored)
    table = _fill_table(dialog, "bids-table", _EVENT_COLUMNS, rows)
    table.setHorizontalHeaderLabels(
        ["BIDS Field", "EEGLAB Field", "Levels", "LongName", "Description", "Unit Name", "Unit Prefix", "TermURL"]
    )
    table.verticalHeader().hide()
    core = {name for name, _ in _EVENT_FIELDS}
    for i, row in enumerate(rows):
        if row["bids_field"] in core:
            item = table.item(i, 0)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
    add = QPushButton("Add BIDS field")
    remove = QPushButton("Remove BIDS field")
    remove.setObjectName("remove-bids-field")
    remove.setEnabled(False)

    def add_field():
        row = table.rowCount()
        table.insertRow(row)
        item = QTableWidgetItem("")
        table.setItem(row, 0, item)
        table.setCurrentItem(item)
        table.editItem(item)

    def select_field():
        item = table.item(table.currentRow(), 0)
        remove.setEnabled(item is not None and item.text() not in core)

    add.clicked.connect(add_field)
    remove.clicked.connect(lambda: table.removeRow(table.currentRow()))
    table.itemSelectionChanged.connect(select_field)
    buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
    buttons.accepted.connect(dialog.accept)
    buttons.rejected.connect(dialog.reject)
    tools = QHBoxLayout()
    tools.addStretch()
    tools.addWidget(add)
    tools.addWidget(remove)
    heading = QLabel("BIDS information for EEG.event fields")
    heading.setAlignment(Qt.AlignmentFlag.AlignCenter)
    font = heading.font()
    font.setBold(True)
    heading.setFont(font)
    layout = QVBoxLayout(dialog)
    layout.addWidget(heading)
    layout.addWidget(table, 3)
    layout.addLayout(tools)
    layout.addStretch(2)
    layout.addWidget(buttons)
    height = table.verticalHeader().length() + table.horizontalHeader().height()
    dialog.resize(table.horizontalHeader().length() + 24, 2 * height + buttons.sizeHint().height())
    from PySide6.QtWidgets import QApplication

    activate_application(QApplication.instance())
    if dialog.exec() != QDialog.DialogCode.Accepted:
        return None
    result = _read_table(table, _EVENT_COLUMNS)
    initial = {
        row["bids_field"]: {key: text for key, text in row.items() if text}
        for row in rows
        if row["bids_field"] in EVENT_SIDECAR_DEFAULTS
    }
    return [row for row in result if row.get("bids_field") in stored or row != initial.get(row.get("bids_field"))]


def _event_rows(stored: dict[str, Any]) -> list[dict[str, str]]:
    rows = []
    known = {field for field, _label in _EVENT_FIELDS}
    fields = list(_EVENT_FIELDS) + [
        (name, name) for name in stored if name not in known and stored[name] not in (None, "")
    ]
    mappings = {"onset": "", "duration": "duration", "sample": "latency", "value": "type"}
    for bids_field, _ in fields:
        defaults = EVENT_SIDECAR_DEFAULTS.get(bids_field, {})
        default_field = mappings.get(bids_field, bids_field if bids_field in known else "")
        current = stored.get(bids_field)
        if not isinstance(current, dict):
            current = {
                "Description": defaults.get("Description", "") if current is None else str(current),
                "eeglab_field": default_field,
                "Units": defaults.get("Units", ""),
            }
        rows.append(
            {
                "bids_field": bids_field,
                "eeglab_field": str(current.get("eeglab_field") or ""),
                "Levels": _levels_text(current.get("Levels")),
                "LongName": str(current.get("LongName") or ""),
                "Description": str(current.get("Description") or ""),
                "Units": str(current.get("Units") or ""),
                "UnitPrefix": str(current.get("UnitPrefix") or ""),
                "TermURL": str(current.get("TermURL") or ""),
            }
        )
    return rows


def _levels_text(value: Any) -> str:
    if isinstance(value, dict):
        return ", ".join(f"{key}={item}" for key, item in value.items())
    return "" if value in (None, "") else str(value)


def _levels_value(text: str) -> str | dict[str, str]:
    if "=" not in text:
        return text
    levels = {}
    for part in text.split(","):
        if "=" not in part:
            continue
        key, item = part.split("=", 1)
        key, item = key.strip(), item.strip()
        if key:
            levels[key] = item
    return levels or text


def _load_recording(path: str) -> dict[str, Any]:
    suffix = Path(path).suffix.lower()
    if suffix in {".edf", ".bdf"}:
        from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf

        loaded = read_edf_bdf(path)[0]
    elif suffix == ".gdf":
        from eegprep.functions.popfunc.pop_biosig import pop_biosig

        loaded = pop_biosig(path)
    elif suffix == ".vhdr":
        from eegprep.functions.popfunc.pop_loadbv import pop_loadbv

        loaded = pop_loadbv(path)
    elif suffix == ".set":
        loaded = pop_loadset(path)
    else:
        from eegprep.functions.popfunc.pop_fileio import _read_recording

        loaded = _read_recording(path)
    if isinstance(loaded, tuple):
        loaded = loaded[0]
    if not isinstance(loaded, dict):
        raise ValueError(
            f"bids_exporter: {path} did not load as an EEG dataset. "
            "Use a .set, .edf, .bdf, .gdf, or BrainVision .vhdr file, then export again."
        )
    return loaded


def _fill_table(parent: Any, name: str, columns: tuple[str, ...], rows: list[dict[str, str]]) -> Any:
    _dialog, _buttons, QTableWidget, QTableWidgetItem, _layout = _qt_widgets("pop_participantinfo")
    table = QTableWidget(len(rows), len(columns), parent)
    table.setObjectName(name)
    table.setHorizontalHeaderLabels(list(columns))
    for row_index, row in enumerate(rows):
        for column_index, key in enumerate(columns):
            table.setItem(row_index, column_index, QTableWidgetItem(row.get(key, "")))
    return table


def _qt_widgets(function: str) -> tuple[Any, Any, Any, Any, Any]:
    try:
        from PySide6.QtWidgets import QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem, QVBoxLayout
    except ImportError as exc:
        raise ImportError(
            f"{function}: the table dialog needs PySide6. "
            "Install it with `pip install eegprep[gui]`, then open the dialog again."
        ) from exc
    return QDialog, QDialogButtonBox, QTableWidget, QTableWidgetItem, QVBoxLayout


def _read_table(table: Any, columns: tuple[str, ...]) -> list[dict[str, str]]:
    collected = []
    for row_index in range(table.rowCount()):
        item: dict[str, str] = {}
        for column_index, key in enumerate(columns):
            cell = table.item(row_index, column_index)
            text = cell.text().strip() if cell is not None else ""
            if text:
                item[key] = text
        collected.append(item)
    return collected


def _store_participant_rows(
    datasets: list[dict[str, Any]],
    rows: list[dict[str, Any]],
    column_info: dict[str, dict[str, str]] | None,
) -> None:
    if len(rows) != len(datasets):
        raise ValueError(
            "pop_participantinfo: the participant table has "
            f"{len(rows)} rows for {len(datasets)} datasets. "
            "Enter one row per dataset, then press Ok."
        )
    for dataset, row in zip(datasets, rows):
        if not str(row.get("participant_id") or "").strip():
            raise ValueError(
                "pop_participantinfo: No subject ID found. Fill in Subject code (participant_id), then press Ok."
            )
        etc = dataset.setdefault("etc", {})
        bids = etc.setdefault("bids", {})
        info = dataset.get("BIDS")
        if isinstance(info, dict):
            info.pop("pInfo", None)
            if column_info is not None:
                info.pop("pInfoDesc", None)
        bids["participant"] = {key: value for key, value in row.items() if str(value).strip()}
        if column_info is not None:
            bids["participant_columns"] = column_info
        dataset["saved"] = "no"


def _event_field_map(rows: list[dict[str, Any]]) -> dict[str, Any]:
    mapped = {}
    for row in rows:
        name = str(row.get("bids_field") or "").strip()
        if not name:
            continue
        if row.get("UnitPrefix") and not row.get("Units"):
            raise ValueError(f"pop_eventinfo: enter a unit name for the unit prefix of event field {name!r}")
        mapped[name] = {
            key: _levels_value(str(row[key])) if key == "Levels" else row[key]
            for key in ("eeglab_field", "Levels", "LongName", "Description", "Units", "UnitPrefix", "TermURL")
            if row.get(key)
        }
    return mapped


def _fan_out(datasets: list[dict[str, Any]] | None, section: str, metadata: dict[str, Any]) -> None:
    for dataset in datasets or []:
        if not isinstance(dataset, dict):
            continue
        etc = dataset.get("etc")
        if not isinstance(etc, dict):
            etc = dataset["etc"] = {}
        bids = etc.get("bids")
        if not isinstance(bids, dict):
            bids = etc["bids"] = {}
        current = bids.get(section)
        if not isinstance(current, dict):
            current = bids[section] = {}
        current.update(metadata)
        dataset["saved"] = "no"


def _validator_command() -> list[str] | None:
    validator = shutil.which("bids-validator")
    if validator:
        return [validator]
    npx = shutil.which("npx")
    if npx:
        return [npx, "--no-install", "bids-validator"]
    deno = shutil.which("deno")
    if deno:
        return [deno, "run", "-A", "jsr:@bids/validator"]
    return None


def _run_official_validator(path: Path, errors: list[str], warnings: list[str]) -> str | None:
    command = _validator_command()
    if command is None:
        return _VALIDATOR_NOTE
    try:
        completed = subprocess.run(
            [*command, "--json", str(path)],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired):
        return _VALIDATOR_NOTE
    stdout = completed.stdout or ""
    stderr = completed.stderr or ""
    if _validator_unavailable(completed.returncode, stdout, stderr):
        return _VALIDATOR_NOTE
    payload = _validator_payload(stdout)
    if payload is None:
        if completed.returncode != 0:
            detail = (stderr or stdout).strip().splitlines()
            message = detail[0] if detail else f"exit {completed.returncode}"
            errors.append(f"validate_bids: bids-validator failed. {message}")
        return None
    issues = payload.get("issues", payload)
    if not isinstance(issues, dict):
        return None
    for issue in issues.get("errors") or []:
        errors.append(f"validate_bids: {_issue_text(issue)}")
    for issue in issues.get("warnings") or []:
        warnings.append(f"validate_bids: {_issue_text(issue)}")
    return None


def _validator_unavailable(code: int, stdout: str, stderr: str) -> bool:
    if stdout.strip().startswith("{"):
        return False
    text = f"{stdout}\n{stderr}".lower()
    missing = (
        "not found",
        "not recognized",
        "npm err",
        "could not determine executable",
        "cannot find module",
        "err_module_not_found",
        "error: could not find",
    )
    return code != 0 and any(marker in text for marker in missing)


def _validator_payload(stdout: str) -> dict[str, Any] | None:
    start = stdout.find("{")
    if start < 0:
        return None
    try:
        payload = json.loads(stdout[start:])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def _issue_text(issue: Any) -> str:
    if isinstance(issue, str):
        return issue
    if isinstance(issue, dict):
        reason = issue.get("reason") or issue.get("key") or issue.get("code") or "bids-validator issue"
        return str(reason)
    return str(issue)


def _dialog_metadata(spec: DialogSpec, renderer: Any, initial: dict[str, Any]) -> dict[str, Any] | None:
    result = inputgui(spec, initial_values=initial or None, renderer=renderer)
    if result is None:
        return None
    metadata: dict[str, Any] = {}
    for key, value in result.items():
        if key == "PowerLineFrequency":
            choice = int(value or 1)
            if choice == 2:
                metadata[key] = "50"
            elif choice == 3:
                metadata[key] = "60"
            continue
        text = str(value or "").strip()
        if text:
            metadata[key] = text
    return metadata


def _task_initial(target: dict[str, Any]) -> dict[str, Any]:
    task = bids_section(target, "task")
    stored = {key: task[key] for key, _ in _TASK_FIELDS if key in task and not isinstance(task[key], dict)}
    frequency = str(task.get("PowerLineFrequency") or "")
    if frequency in ("50", "50.0"):
        stored["PowerLineFrequency"] = 2
    elif frequency in ("60", "60.0"):
        stored["PowerLineFrequency"] = 3
    else:
        stored.pop("PowerLineFrequency", None)
    return stored


def _participant_initial(target: dict[str, Any]) -> dict[str, Any]:
    stored = bids_section(target, "participant")
    if not stored.get("participant_id"):
        subject = _subject_text(target.get("subject"))
        if subject:
            stored["participant_id"] = subject
    return stored


def _subject_text(subject: Any) -> str:
    for _ in range(5):
        if isinstance(subject, str) or subject is None:
            break
        shape = getattr(subject, "shape", None)
        if shape == ():
            subject = subject.item()
            break
        if isinstance(subject, (list, tuple)) or shape is not None:
            if len(subject) == 0:
                return ""
            subject = subject[0]
            continue
        break
    text = "" if subject is None else str(subject).strip()
    if not text:
        return ""
    return text if text.startswith("sub-") else f"sub-{text}"


def _update_bids_metadata(
    target: dict[str, Any],
    section: str,
    metadata: dict[str, Any],
    command_name: str,
) -> tuple[dict[str, Any], str]:
    etc = target.setdefault("etc", {})
    bids = etc.setdefault("bids", {})
    bids.setdefault(section, {}).update(metadata)
    if command_name == "pop_participantinfo":
        return target, "[EEG, STUDY, command] = pop_participantinfo(EEG, STUDY);"
    target_name = "STUDY" if "datasetinfo" in target else "EEG"
    pieces = [target_name]
    for key, value in metadata.items():
        pieces.extend([format_history_value(key), format_history_value(value)])
    return target, f"LASTCOM = {command_name}({', '.join(pieces)});"
