"""Export EEGPrep datasets to a BIDS EEG folder."""

from __future__ import annotations

import csv
from collections import Counter, defaultdict
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.macos import activate_application
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._file_io import channel_labels, events_to_records, write_json
from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.plugins.EEG_BIDS.bids_info import bids_edits, bids_section, matlab_bids_name


EVENT_SIDECAR_DEFAULTS = {
    "onset": {"Description": "Event onset", "Units": "s"},
    "duration": {"Description": "Event duration", "Units": "s"},
    "sample": {"Description": "0-based sample index of the event onset"},
    "value": {"Description": "Event value"},
}
_SI_PREFIX_SYMBOLS = {
    "deci": "d",
    "centi": "c",
    "milli": "m",
    "micro": "u",
    "nano": "n",
    "pico": "p",
    "femto": "f",
    "atto": "a",
    "zepto": "z",
    "yocto": "y",
    "deca": "da",
    "deka": "da",
    "hecto": "h",
    "kilo": "k",
    "mega": "M",
    "giga": "G",
    "tera": "T",
    "peta": "P",
    "exa": "E",
    "zetta": "Z",
    "yotta": "Y",
}
_SI_UNIT_SYMBOLS = {
    "ampere": "A",
    "amperes": "A",
    "becquerel": "Bq",
    "candela": "cd",
    "coulomb": "C",
    "degree Celsius": "oC",
    "farad": "F",
    "gram": "g",
    "gray": "Gy",
    "henry": "H",
    "hertz": "Hz",
    "joule": "J",
    "katal": "kat",
    "kelvin": "K",
    "kilogram": "kg",
    "lumen": "lm",
    "lux": "lx",
    "meter": "m",
    "metre": "m",
    "mole": "mol",
    "newton": "N",
    "ohm": "Ohm",
    "pascal": "Pa",
    "radian": "rad",
    "second": "s",
    "seconds": "s",
    "siemens": "S",
    "sievert": "Sv",
    "steradian": "sr",
    "tesla": "T",
    "volt": "V",
    "volts": "V",
    "watt": "W",
    "weber": "Wb",
}
_SI_PREFIX_SYMBOL_SET = set(_SI_PREFIX_SYMBOLS.values())
_SI_UNIT_SYMBOL_SET = set(_SI_UNIT_SYMBOLS.values())


def pop_exportbids(
    EEG: dict[str, Any] | list[dict[str, Any]],
    output_dir: str | Path | None = None,
    *,
    subject: str = "01",
    task: str = "eeg",
    license: str = "CC0",  # noqa: A002
    changes: str = "",
    createids: bool | str = False,
    return_com: bool = False,
    gui: bool = False,
    renderer: Any = None,
    require_study: bool = False,
    study: dict[str, Any] | None = None,
) -> str | tuple[str, str]:
    """Export EEG dataset(s) as BIDS EEGLAB files and sidecars.

    Pass ``require_study=True`` to reject an export without a loaded study, as
    EEGLAB's menu does (``pop_exportbids.m`` line 33) because it copies files
    that were already saved (line 204). A direct ``pop_exportbids(EEG, folder)``
    call still writes the dataset from memory so the command-line export keeps
    working.

    Each dataset is filed under ``EEG['subject']``, or the matching
    ``STUDY.datasetinfo`` subject when that field is empty. A single dataset
    with neither set uses ``subject``. ``createids`` replaces the unique
    subjects with ``sub-001``, ``sub-002``, and so on. A blank session becomes
    the position of the dataset among those of its subject, and a blank run
    becomes 1. Session labels appear only if at least one subject has multiple
    sessions. The same rule applies independently to runs.
    """
    datasets = [item for item in (EEG if isinstance(EEG, list) else [EEG]) if isinstance(item, dict)]
    if require_study and not study:
        raise ValueError(
            "pop_exportbids: BIDS export can only export EEGLAB studies. "
            "Create a study with File > Create study, then export again."
        )
    license_name = str(license)
    changes_text = str(changes)
    createids_flag = _createids_flag(createids)
    if gui or (output_dir is None and renderer is not None):
        selected = _export_dialog(
            datasets, renderer, task=task, study_task=str(study.get("task") or "") if study else None
        )
        if selected is None:
            return ("", "") if return_com else ""
        output_dir, task, license_name, changes_text, createids_flag = selected
    if output_dir is None:
        raise ValueError(
            "pop_exportbids: an output folder is required. "
            "Call pop_exportbids(EEG, output_dir) or open the export dialog with gui=True."
        )
    _check_task_name(task)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    task_info = _task_info(datasets, task, study)
    if (gui or renderer is not None) and str(task_info.get("PowerLineFrequency") or "n/a") == "n/a":
        chosen = _power_line_prompt(renderer)
        if chosen is None:
            return ("", "") if return_com else ""
        task_info["PowerLineFrequency"] = chosen
        for dataset in datasets:
            etc = dataset.setdefault("etc", {})
            bids = etc.setdefault("bids", {})
            stored = bids.setdefault("task", {})
            stored["PowerLineFrequency"] = chosen
    general = bids_section(datasets[0], "general") if datasets else {}
    _write_description(root / "dataset_description.json", task_info, license_name, general)
    _write_readme(root / "README", task_info, general)
    if changes_text:
        (root / "CHANGES").write_text(changes_text.rstrip() + "\n", encoding="utf-8", newline="\n")
    labels, used_subject = _subject_labels(datasets, study, subject=subject)
    exported_labels = _write_recordings(
        root,
        datasets,
        labels,
        study=study,
        task=task,
        createids=createids_flag,
        task_info=task_info,
    )
    _write_participants(root / "participants.tsv", datasets, exported_labels)
    command = _history_command(
        root,
        datasets,
        task=task,
        license_name=license_name,
        changes=changes_text,
        createids=createids_flag,
        subject=used_subject,
    )
    return (str(root), command) if return_com else str(root)


def pop_exportbids_dialog_spec(*, task: str | None = "eeg") -> DialogSpec:
    """Return the study export wizard from ``pop_exportbids.m`` lines 48-83."""
    browse = CallbackSpec(
        "select_file",
        {
            "button": "browse",
            "target": "outputfolder",
            "mode": "directory",
            "caption": "Pick a BIDS output folder",
        },
    )
    return DialogSpec(
        title="Export EEGLAB STUDY to BIDS -- pop_exportbids()",
        function_name="pop_exportbids",
        eeglab_source="plugins/EEG-BIDS/pop_exportbids.m",
        layout="supergui",
        help_text="pop_exportbids",
        geometry=((1,), (1,), (0.3, 0.56, 0.14), (0.3, 0.7), (1,), (1,), (1, 1, 1), (1,))
        + (((0.6, 0.4),) if task is not None else ()),
        geomvert=(1, 0.2, 1, 1, 1, 3, 1, 1) + ((1,) if task is not None else ()),
        controls=(
            ControlSpec("text", "Export EEGLAB study to BIDS", font_weight="bold"),
            ControlSpec("spacer"),
            ControlSpec("text", "Output folder:"),
            ControlSpec("edit", tag="outputfolder", value="BIDS_EXPORT"),
            ControlSpec("pushbutton", "...", tag="browse", callback=browse),
            ControlSpec("text", "Licence for distributing:"),
            ControlSpec("edit", tag="license", value="Creative Common 0 (CC0)"),
            ControlSpec("text", "CHANGES compared to previous releases:"),
            ControlSpec("textarea", tag="changes"),
            ControlSpec("pushbutton", "Edit task & EEG info", tag="task"),
            ControlSpec("pushbutton", "Edit participants", tag="participants"),
            ControlSpec("pushbutton", "Edit event info", tag="events"),
            ControlSpec(
                "checkbox",
                "Do not use participants IDs and create anonymized participants IDs instead",
                tag="newids",
                value=False,
            ),
        )
        + (
            (ControlSpec("text", "Task name (no space or underscore)"), ControlSpec("edit", tag="taskname", value=task))
            if task is not None
            else ()
        ),
        known_differences=(
            "The dialog records a replayable pop_exportbids command with the dataset list, task, "
            "license, changes, and createids. pop_exportbids.m lines 247-252 leave that command empty.",
        ),
    )


def _export_dialog(
    datasets: list[dict[str, Any]],
    renderer: Any,
    *,
    task: str,
    study_task: str | None,
) -> tuple[Path, str, str, str, bool] | None:
    spec = pop_exportbids_dialog_spec(task=task if study_task is None else None)
    if renderer is None:
        result = _run_qt_export_dialog(spec, datasets)
    else:
        result = inputgui(spec, renderer=renderer)
    if not result:
        return None
    folder = str(result.get("outputfolder") or "").strip()
    if not folder:
        raise ValueError(
            "pop_exportbids: an output folder is required. Choose a folder in the export dialog, then press Ok."
        )
    task_name = (str(result.get("taskname") or task) if study_task is None else study_task).strip()
    if study_task is not None and not task_name:
        answer = inputgui(
            DialogSpec(
                title="Missing required information",
                function_name="pop_exportbids",
                eeglab_source="plugins/EEG-BIDS/pop_exportbids.m",
                layout="supergui",
                geometry=((1, 0.4),),
                controls=(
                    ControlSpec("text", "Task name (no space, dash, underscore, or special chars)"),
                    ControlSpec("edit", tag="taskname"),
                ),
            ),
            renderer=renderer,
        )
        if not answer:
            return None
        task_name = str(answer.get("taskname") or "").strip()
    if not task_name:
        raise ValueError("pop_exportbids: a task name is required. Enter a task name with no spaces or underscores.")
    _check_task_name(task_name)
    license_name = str(result.get("license") or "CC0")
    if "CC0" in license_name:
        license_name = "CC0"
    return Path(folder), task_name, license_name, str(result.get("changes") or ""), bool(result.get("newids"))


def _run_qt_export_dialog(spec: DialogSpec, datasets: list[dict[str, Any]]) -> dict[str, Any] | None:
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.plugins.EEG_BIDS.bids_tools import pop_eventinfo, pop_participantinfo, pop_taskinfo

    _app, dialog, widgets = inputgui(spec, mode="plot")

    def _edit(editor) -> None:
        if editor is pop_eventinfo:
            editor(datasets[0], gui=True)
        else:
            editor(datasets[0], gui=True, datasets=datasets)

    for tag, editor in (
        ("task", pop_taskinfo),
        ("participants", pop_participantinfo),
        ("events", pop_eventinfo),
    ):
        button = widgets.get(tag)
        if button is not None and hasattr(button, "clicked"):
            button.clicked.connect(lambda _checked=False, editor=editor: _edit(editor))
    activate_application(_app)
    if dialog.exec() != QtDialogRenderer._QDialog().Accepted:
        return None
    return {tag: QtDialogRenderer._read_widget(widget) for tag, widget in widgets.items()}


def _check_task_name(task: str) -> None:
    if any(character in task for character in (" ", "_")):
        raise ValueError(
            f"pop_exportbids: task name {task!r} contains a space or underscore. "
            "Rename the task so it can be a BIDS task- entity, then export again."
        )


def _task_info(datasets: list[dict[str, Any]], task: str, study: dict[str, Any] | None = None) -> dict[str, Any]:
    info = bids_section(datasets[0], "task") if datasets else {}
    if study:
        info.update(bids_edits(study, "task"))
    for dataset in datasets:
        info.update(bids_edits(dataset, "task"))
    info["TaskName"] = task
    info.setdefault("EEGReference", _reference(datasets[0]) if datasets else "Unknown")
    info.setdefault("PowerLineFrequency", "n/a")
    info.setdefault("SoftwareFilters", "n/a")
    return info


def _reference(eeg: dict[str, Any]) -> str:
    ref = eeg.get("ref")
    if isinstance(ref, str) and ref.strip():
        return ref
    return "Unknown"


def _write_description(path: Path, task_info: dict[str, Any], license_name: str, general: dict[str, Any]) -> None:
    payload: dict[str, Any] = {
        "Name": str(task_info.get("Name") or "EEGPrep export"),
        "BIDSVersion": "1.9.0",
        "DatasetType": "raw",
        "License": license_name,
    }
    for key in (
        "License",
        "BIDSVersion",
        "HEDVersion",
        "DatasetType",
        "Acknowledgements",
        "HowToAcknowledge",
        "ReferencesAndLinks",
        "Funding",
        "SourceDatasets",
        "GeneratedBy",
        "DatasetDOI",
    ):
        if key in general:
            value = general[key]
            if key in ("GeneratedBy", "SourceDatasets") and not isinstance(value, list):
                value = [value]
            payload[key] = value
    if task_info.get("Authors"):
        payload["Authors"] = [item.strip() for item in str(task_info["Authors"]).split(";") if item.strip()]
    write_json(path, payload)


def _write_readme(path: Path, task_info: dict[str, Any], general: dict[str, Any]) -> None:
    if general.get("README") and task_info.get("README") == general["README"]:
        path.write_text(general["README"], encoding="utf-8", newline="\n")
        return
    name = str(task_info.get("Name") or "EEGPrep export")
    intro = str(task_info.get("README") or "EEG dataset exported by EEGPrep.").strip()
    path.write_text(f"# {name}\n\n{intro}\n", encoding="utf-8", newline="\n")


def _createids_flag(value: bool | str) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "on":
            return True
        if text == "off":
            return False
        raise ValueError(
            f"pop_exportbids: createids {value!r} is not 'on' or 'off'. "
            "Pass createids='on' to anonymize subject IDs, or createids='off' to keep them."
        )
    return bool(value)


def _bids_label(value: Any) -> str:
    from eegprep.plugins.EEG_BIDS.bids_tools import _subject_text

    text = _subject_text(value)
    if text.lower().startswith("sub-"):
        text = text[4:]
    return text.strip()


def _entity_label(value: Any) -> str:
    # bids_export.m:567-568 formats session and run with num2str (no zero padding).
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(float(value)):
            return ""
        if float(value).is_integer():
            value = int(value)
    text = _bids_label(value)
    lowered = text.lower()
    for prefix in ("ses-", "run-"):
        if lowered.startswith(prefix):
            text = text[len(prefix) :]
            break
    return text


def _dataset_info(study: dict[str, Any] | None, count: int) -> list[dict[str, Any]]:
    raw = (study or {}).get("datasetinfo") or []
    if isinstance(raw, dict):
        raw = [raw]
    infos: list[dict[str, Any]] = []
    for index in range(count):
        item = raw[index] if index < len(raw) and isinstance(raw[index], dict) else {}
        infos.append(item)
    return infos


def _subject_labels(
    datasets: list[dict[str, Any]],
    study: dict[str, Any] | None,
    *,
    subject: str,
) -> tuple[list[str], str | None]:
    # pop_exportbids.m:167-172 reads EEG.subject, then STUDY.datasetinfo.subject.
    allow_argument = study is None and len(datasets) == 1
    infos = _dataset_info(study, len(datasets))
    labels: list[str] = []
    used_argument = False
    for index, (eeg, info) in enumerate(zip(datasets, infos), start=1):
        label = _bids_label(eeg.get("subject")) or _bids_label(info.get("subject"))
        if not label and allow_argument:
            label = _bids_label(subject)
            used_argument = bool(label)
        if not label:
            raise ValueError(
                f"pop_exportbids: no subject info found for dataset {index} in either EEG or "
                "STUDY.datasetinfo. Add a subject with Study > Edit STUDY info, or set "
                "EEG['subject'], then export again."
            )
        labels.append(label)
    return labels, subject if used_argument else None


def _history_command(
    root: Path,
    datasets: list[dict[str, Any]],
    *,
    task: str,
    license_name: str,
    changes: str,
    createids: bool,
    subject: str | None,
) -> str:
    parts = ["EEG" if len(datasets) == 1 else "ALLEEG", format_history_value(root)]
    if subject is not None:
        parts.extend([format_history_value("subject"), format_history_value(subject)])
    parts.extend(
        [
            format_history_value("task"),
            format_history_value(task),
            format_history_value("license"),
            format_history_value(license_name),
            format_history_value("changes"),
            format_history_value(changes),
            format_history_value("createids"),
            "'on'" if createids else "'off'",
        ]
    )
    return f"LASTCOM = pop_exportbids({', '.join(parts)});"


def _exported_subject_ids(labels: list[str], *, createids: bool) -> list[str]:
    # bids_export.m:605-608 numbers unique subjects, so one subject's sessions share an id.
    unique: list[str] = []
    for label in labels:
        if label not in unique:
            unique.append(label)
    if not createids:
        return list(labels)
    aliases = {label: f"{index:03d}" for index, label in enumerate(unique, start=1)}
    return [aliases[label] for label in labels]


def _write_recordings(
    root: Path,
    datasets: list[dict[str, Any]],
    labels: list[str],
    *,
    study: dict[str, Any] | None,
    task: str,
    createids: bool,
    task_info: dict[str, Any],
) -> list[str]:
    exported = _exported_subject_ids(labels, createids=createids)
    infos = _dataset_info(study, len(datasets))
    position: Counter[str] = Counter()
    entities = []
    sessions_by_subject: dict[str, set[str]] = defaultdict(set)
    runs_by_subject: dict[str, set[str]] = defaultdict(set)
    for eeg, info, subject_label in zip(datasets, infos, exported):
        # pop_exportbids.m:213-222: a blank session is the file's position within its subject, a blank run is 1.
        position[subject_label] += 1
        session = (
            _entity_label(eeg.get("session"))
            or _entity_label(info.get("session"))
            or _entity_label(position[subject_label])
        )
        run = _entity_label(eeg.get("run")) or _entity_label(info.get("run")) or _entity_label(1)
        entities.append((session, run))
        sessions_by_subject[subject_label].add(session)
        runs_by_subject[subject_label].add(run)

    # bids_export.m:759-773 decides each label for the whole export from per-subject counts.
    mult_session = any(len(values) > 1 for values in sessions_by_subject.values())
    mult_run = any(len(values) > 1 for values in runs_by_subject.values())
    for eeg, info, subject_label, (session, run) in zip(datasets, infos, exported, entities):
        eeg_dir = root / f"sub-{subject_label}"
        if mult_session:
            eeg_dir = eeg_dir / f"ses-{session}"
        eeg_dir = eeg_dir / "eeg"
        eeg_dir.mkdir(parents=True, exist_ok=True)
        file_task = str(eeg.get("task") or info.get("task") or task).strip() or task
        _check_task_name(file_task)
        prefix = f"sub-{subject_label}"
        if mult_session:
            prefix += f"_ses-{session}"
        prefix += f"_task-{file_task}"
        if mult_run:
            prefix += f"_run-{run}"
        target = eeg_dir / f"{prefix}_eeg.set"
        if target.exists():
            raise ValueError(
                f"pop_exportbids: {prefix}_eeg.set already exists. Set a distinct EEG['session'] "
                "or EEG['run'] on each dataset, then export again."
            )
        recording = deepcopy(eeg)
        if createids and isinstance(recording.get("BIDS"), dict):
            participant_id = f"sub-{subject_label}"
            if "pInfo" in recording["BIDS"]:
                table = np.asarray(recording["BIDS"]["pInfo"], dtype=object).reshape(2, -1)
                table[1, table[0] == "participant_id"] = participant_id
                recording["BIDS"]["pInfo"] = table
            edits = bids_edits(recording, "participant")
            if "participant_id" in edits:
                edits["participant_id"] = participant_id
        pop_saveset(recording, str(target))
        _write_channels(eeg_dir / f"{prefix}_channels.tsv", eeg)
        _write_events(eeg_dir / f"{prefix}_events.tsv", eeg)
        # bids_export.m writes one task events sidecar at the dataset root.
        _write_events_json(root / f"task-{file_task}_events.json", eeg)
        file_info = dict(task_info)
        file_info["TaskName"] = file_task
        _write_eeg_json(eeg_dir / f"{prefix}_eeg.json", eeg, file_info)
        electrode_stem = _electrode_basename(prefix)
        _write_electrodes(eeg_dir / f"{electrode_stem}_electrodes.tsv", eeg)
        _write_coordsystem(eeg_dir / f"{electrode_stem}_coordsystem.json", eeg)
    return exported


def _write_participants(path: Path, datasets: list[dict[str, Any]], subjects: list[str]) -> None:
    imported = bool(datasets and isinstance(datasets[0].get("BIDS"), dict) and datasets[0]["BIDS"])
    extra_fields = (
        list(bids_section(datasets[0], "participant"))
        if imported
        else ["Gender", "Age", "Group", "HeadCircumference", "SubjectArtefactDescription"]
    )
    rows = []
    seen: set[str] = set()
    for dataset, subject_label in zip(datasets, subjects):
        if subject_label in seen:
            continue
        seen.add(subject_label)
        participant = bids_section(dataset, "participant")
        row = {"participant_id": f"sub-{subject_label}"}
        for field, value in participant.items():
            if field == "participant_id" or value in ("", None):
                continue
            if field not in extra_fields:
                extra_fields.append(field)
            if imported and isinstance(value, float):
                if np.isnan(value):
                    value = "n/a"
                elif np.isinf(value):
                    value = _matlab_num2str(value)
                else:
                    value = str(int(value)) if value.is_integer() else f"{value:.10f}"
            row[field] = value
        rows.append(row)
    fields = ["participant_id"]
    for field in extra_fields:
        if field != "participant_id" and any(field in row for row in rows):
            fields.append(field)
    with path.open("w", newline="", encoding="utf-8") as stream:
        if imported:
            # bids_export.m writes literal quotes and tabs without CSV escaping.
            stream.write("\t".join(fields) + "\n")
            for row in rows:
                stream.write("\t".join(str(row.get(field, "n/a")) for field in fields) + "\n")
        else:
            writer = csv.DictWriter(stream, fieldnames=fields, delimiter="\t", restval="n/a", lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    _write_participants_json(path.with_suffix(".json"), fields, datasets, imported=imported)


def _write_channels(path: Path, eeg: dict[str, Any]) -> None:
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["name", "type", "units"])
        channels = _channel_records(eeg)
        for index, label in enumerate(channel_labels(eeg)):
            channel = channels[index] if index < len(channels) and isinstance(channels[index], dict) else label
            writer.writerow([label, _channel_type(channel), "uV"])


def _write_events(path: Path, eeg: dict[str, Any]) -> None:
    events = events_to_records(eeg.get("event"))
    include_trial_type = any("trial_type" in event for event in events)
    fields = ["onset", "duration", "sample", "value"]
    if include_trial_type:
        fields.append("trial_type")
    srate = float(eeg.get("srate") or 1.0)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(fields)
        for event in events:
            latency = float(event.get("latency", 1) or 1)
            onset = (latency - 1) / srate
            row = [
                _bids_number(onset),
                _duration_cell(event, srate),
                _sample_cell(event),
                _value_cell(event),
            ]
            if include_trial_type:
                row.append(_text_cell(event.get("trial_type")))
            writer.writerow(row)


def _write_eeg_json(path: Path, eeg: dict[str, Any], task_info: dict[str, Any]) -> None:
    trials = int(eeg.get("trials") or 1)
    pnts = int(eeg.get("pnts") or np.asarray(eeg.get("data")).shape[-1])
    srate = float(eeg.get("srate") or 1.0)
    duration = pnts / srate
    payload: dict[str, Any] = {
        "TaskName": task_info["TaskName"],
        "SamplingFrequency": srate,
        "EEGReference": task_info.get("EEGReference") or "Unknown",
        "PowerLineFrequency": _power_line_number(task_info.get("PowerLineFrequency", "n/a")),
        "SoftwareFilters": task_info.get("SoftwareFilters", "n/a"),
        "EEGChannelCount": _type_count(eeg, "EEG"),
        "EOGChannelCount": _type_count(eeg, "EOG"),
        "ECGChannelCount": _type_count(eeg, "ECG"),
        "EMGChannelCount": _type_count(eeg, "EMG"),
        "RecordingType": "continuous" if trials == 1 else "epoched",
        "RecordingDuration": duration if trials == 1 else duration * trials,
    }
    if isinstance(eeg.get("BIDS"), dict):
        for kind in ("EEG", "EOG", "ECG", "EMG", "Trigger", "Misc"):
            key = f"{kind}ChannelCount"
            count = payload[key] if key in payload else _type_count(eeg, kind.upper())
            if count or key in task_info:
                payload[key] = count or task_info[key]
        notes = bids_section(eeg, "task").get("SubjectArtefactDescription") or task_info.get(
            "SubjectArtefactDescription"
        )
        if notes:
            payload["SubjectArtefactDescription"] = notes
        if task_info.get("HeadCircumference") not in (None, ""):
            payload["HeadCircumference"] = task_info["HeadCircumference"]
    if trials != 1:
        payload["EpochLength"] = duration
    for key in (
        "TaskDescription",
        "Instructions",
        "CogAtlasID",
        "CogPOID",
        "InstitutionName",
        "InstitutionAddress",
        "InstitutionalDepartmentName",
        "DeviceSerialNumber",
        "EEGGround",
        "EEGPlacementScheme",
        "Manufacturer",
        "ManufacturersModelName",
        "CapManufacturer",
        "CapManufacturersModelName",
        "HardwareFilters",
        "SoftwareVersions",
    ):
        if task_info.get(key) not in (None, ""):
            payload[key] = task_info[key]
    write_json(path, payload)


def _electrode_basename(stem: str) -> str:
    name = stem
    for token in ("task-", "desc-", "run-"):
        name = _drop_filename_entity(name, token)
    return name


def _channel_records(eeg: dict[str, Any]) -> list[Any]:
    channels = eeg.get("chanlocs")
    if isinstance(channels, np.ndarray):
        channels = channels.reshape(-1).tolist()
    if isinstance(channels, (list, tuple)):
        return list(channels)
    return []


def _channel_text(value: Any) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        value = value.reshape(-1)[0]
    if value is None:
        return ""
    return str(value).strip()


def _channel_type(channel: Any) -> str:
    if isinstance(channel, dict):
        declared = _channel_text(channel.get("type"))
        if declared:
            return declared
        label = _channel_text(channel.get("labels"))
    else:
        label = channel
    text = str(label).upper()
    if "EOG" in text:
        return "EOG"
    if "ECG" in text or "EKG" in text:
        return "ECG"
    if "EMG" in text:
        return "EMG"
    return "EEG"


def _type_count(eeg: dict[str, Any], kind: str) -> int:
    channels = _channel_records(eeg)
    labels = channel_labels(eeg)
    count = 0
    for index, label in enumerate(labels):
        channel = channels[index] if index < len(channels) and isinstance(channels[index], dict) else label
        if _channel_type(channel) == kind:
            count += 1
    return count


def _power_line_prompt(renderer: Any) -> int | None:
    spec = DialogSpec(
        title="Power line frequency -- pop_exportbids()",
        function_name="pop_exportbids",
        eeglab_source="plugins/EEG-BIDS/pop_exportbids.m",
        geometry=((1,), (1,)),
        controls=(
            ControlSpec("text", "Power line frequency (Hz)"),
            ControlSpec("popupmenu", "50|60", tag="PowerLineFrequency", value=1),
        ),
    )
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    return 60 if int(result.get("PowerLineFrequency") or 1) == 2 else 50


def _power_line_number(value: Any) -> Any:
    """Store a power-line frequency as a number when one was given.

    EEGLAB writes ``50`` or ``60``. ``n/a`` stays when no EEG or option value
    was set and the export is not asking the user.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float, np.integer, np.floating)):
        number = float(value)
        return int(number) if number.is_integer() else number
    text = str(value).strip()
    if text.lower() in {"", "n/a", "nan"}:
        return "n/a"
    try:
        number = float(text)
    except ValueError:
        return text
    return int(number) if number.is_integer() else number


def _write_participants_json(path: Path, fields: list[str], datasets: list[dict[str, Any]], *, imported: bool) -> None:
    descriptions = {
        "participant_id": {"Description": "Unique participant identifier"},
        "Gender": {"Description": "Participant gender"},
        "Age": {"Description": "Participant age", "Units": "years"},
        "Group": {"Description": "Participant group"},
        "HeadCircumference": {"Description": "Head circumference", "Units": "cm"},
        "SubjectArtefactDescription": {"Description": "Subject artefact description"},
    }
    overrides = bids_section(datasets[0], "participant_columns") if imported else {}
    for dataset in datasets:
        for key, value in bids_edits(dataset, "participant_columns").items():
            if imported and isinstance(value, dict):
                value = {**overrides.get(key, {}), **value}
            overrides[key] = value
    payload = {}
    if imported:
        allowed = ("LongName", "Levels", "Description", "Units", "TermURL")
        for field in fields:
            name = matlab_bids_name(field)
            if name in overrides and name not in fields:
                raise ValueError(
                    f"pop_exportbids: {path.name} field {name!r} has no corresponding column in participants.tsv. "
                    f"Rename {field!r} to {name!r} in the participant table."
                )
            entry = overrides.get(field, {})
            filtered = {key: entry[key] for key in allowed if entry.get(key)}
            if filtered:
                payload[field] = filtered
        if payload:
            write_json(path, payload)
        return
    for field in fields:
        if field == "participant_id":
            continue
        entry = dict(descriptions.get(field, {"Description": field}))
        extra = overrides.get(field)
        if isinstance(extra, dict):
            entry.update({key: value for key, value in extra.items() if value not in ("", None)})
        payload[field] = entry
    write_json(path, payload)


def _write_events_json(path: Path, eeg: dict[str, Any]) -> None:
    etc = eeg.get("etc")
    event_info = {}
    if isinstance(etc, dict) and isinstance(etc.get("bids"), dict) and isinstance(etc["bids"].get("event"), dict):
        event_info = dict(etc["bids"]["event"])
    payload = dict(EVENT_SIDECAR_DEFAULTS)
    for key, value in event_info.items():
        if isinstance(value, dict):
            entry = {
                name: value[name]
                for name in ("Description", "LongName", "Levels", "Units", "TermURL", "eeglab_field")
                if value.get(name) not in (None, "")
            }
            prefix = value.get("UnitPrefix")
            if prefix and "Units" not in entry:
                raise ValueError(f"pop_exportbids: enter a unit name for the unit prefix of event field {key!r}")
            if "Units" in entry:
                entry["Units"] = _format_bids_unit(str(entry["Units"]), prefix)
            if "eeglab_field" in entry:
                entry["EEGLABField"] = entry.pop("eeglab_field")
            payload[key] = entry or {"Description": key}
        else:
            payload[key] = {"Description": str(value)}
    write_json(path, payload)


def _format_bids_unit(unit: str, prefix: Any) -> str:
    prefix_text = str(prefix or "").strip()
    unit_symbol = _SI_UNIT_SYMBOLS.get(unit)
    if unit_symbol is None and unit in _SI_UNIT_SYMBOL_SET:
        unit_symbol = unit
    if not prefix_text:
        return unit_symbol or unit
    prefix_symbol = _SI_PREFIX_SYMBOLS.get(prefix_text)
    if prefix_symbol is None and prefix_text in _SI_PREFIX_SYMBOL_SET:
        prefix_symbol = prefix_text
    if unit_symbol is not None and prefix_symbol is not None:
        return prefix_symbol + unit_symbol
    return prefix_text + unit


def _drop_filename_entity(name: str, token: str) -> str:
    start = name.find(token)
    if start < 0:
        return name
    end = name.find("_", start)
    if end < 0:
        end = len(name)
    cut = start - 1 if start > 0 and name[start - 1] == "_" else start
    return name[:cut] + name[end:]


def _write_coordsystem(path: Path, eeg: dict[str, Any]) -> None:
    # bids_writeelectrodefile.m:272-316 writes one coordsystem.json beside electrodes.tsv.
    chaninfo = eeg.get("chaninfo")
    bids = chaninfo.get("BIDS") if isinstance(chaninfo, dict) else None
    if not isinstance(bids, dict):
        bids = {}
    systems = bids.get("coordsystems")
    if isinstance(systems, list) and systems:
        base = path.name.removesuffix("_coordsystem.json")
        for system in systems:
            if not isinstance(system, dict):
                continue
            payload = {key: value for key, value in system.items() if str(key).lower() != "space"}
            space = str(system.get("space") or "")
            target = path.with_name(f"{base}_space-{space}_coordsystem.json") if space else path
            write_json(target, payload)
        return
    etc = eeg.get("etc")
    datatype = str(etc.get("datatype") or "") if isinstance(etc, dict) else ""
    if datatype.lower() == "emg":
        payload = {
            "EMGCoordinateUnits": bids.get("EMGCoordinateUnits", "mm"),
            "EMGCoordinateSystem": bids.get("EMGCoordinateSystem", "Other"),
            "EMGCoordinateSystemDescription": bids.get("EMGCoordinateSystemDescription", "Electrode locations in mm"),
        }
    else:
        payload = {
            "EEGCoordinateUnits": bids.get("EEGCoordinateUnits", "mm"),
            "EEGCoordinateSystem": bids.get("EEGCoordinateSystem", "CTF"),
            "EEGCoordinateSystemDescription": bids.get("EEGCoordinateSystemDescription", "EEGLAB"),
        }
    write_json(path, payload)


def _write_electrodes(path: Path, eeg: dict[str, Any]) -> None:
    chanlocs = eeg.get("chanlocs")
    if isinstance(chanlocs, np.ndarray):
        chanlocs = [] if chanlocs.size == 0 else chanlocs.tolist()
    elif not chanlocs:
        chanlocs = []
    labels = channel_labels(eeg)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(["name", "x", "y", "z"])
        for index, label in enumerate(labels):
            loc = chanlocs[index] if index < len(chanlocs) and isinstance(chanlocs[index], dict) else {}
            writer.writerow([label, _coord(loc, "X", "x"), _coord(loc, "Y", "y"), _coord(loc, "Z", "z")])


def _duration_cell(event: dict[str, Any], srate: float) -> str:
    if "duration" not in event or event["duration"] in ("", None):
        return "n/a"
    value = event["duration"]
    if isinstance(value, str):
        return "n/a" if value.strip().lower() in {"", "nan", "n/a"} else value
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return _bids_number(number / srate)


def _sample_cell(event: dict[str, Any]) -> str:
    # bids_writeeventfile.m:196 stores num2str(latency-1).
    latency = event.get("latency")
    try:
        number = float(latency)
    except (TypeError, ValueError):
        return "n/a"
    if not np.isfinite(number):
        return "n/a"
    return _matlab_num2str(number - 1)


def _value_cell(event: dict[str, Any]) -> str:
    source = event["value"] if "value" in event and event["value"] not in ("", None) else event.get("type", "")
    return _text_cell(source)


def _text_cell(value: Any) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, (int, np.integer)):
        return str(int(value))
    if isinstance(value, (float, np.floating)):
        if not np.isfinite(value):
            return "n/a"
        if float(value).is_integer():
            return str(int(value))
        return f"{float(value):.10g}"
    text = str(value).strip()
    if text.lower() == "nan":
        return "n/a"
    return text


def _bids_number(value: float) -> str:
    if not np.isfinite(value):
        return "n/a"
    return f"{float(value):.10g}"


def _coord(loc: dict[str, Any], *keys: str) -> str:
    for key in keys:
        if key not in loc or _coordinate_missing(loc[key]):
            continue
        try:
            number = float(loc[key])
        except (TypeError, ValueError):
            continue
        if np.isfinite(number):
            return f"{number:2.6f}"
    return "n/a"


def _coordinate_missing(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, str):
        return value == ""
    return np.size(value) == 0
