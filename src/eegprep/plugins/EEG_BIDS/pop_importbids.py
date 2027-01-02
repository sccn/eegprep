"""Import EEG data from a BIDS folder or BIDS EEG file."""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.extras import import_optional_dependency
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc._study_utils import ensure_study
from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files
from eegprep.plugins.EEG_BIDS.sidecar import decode_bids_text, read_bids_table

_LABEL_COLUMNS = {"type", "trial_type"}
_TIMING_COLUMNS = {"onset", "duration", "sample", "stim_file", "response_time"}
_FILTER_KEYS = {"subjects", "sessions", "runs", "tasks", "bidstask", "recordings"}
_DIALOG_KEYS = {
    "gui",
    "renderer",
    "return_study",
    "studyname",
    "outputdir",
    *_FILTER_KEYS,
}


def pop_importbids(
    path: str | Path,
    *,
    return_com: bool = False,
    gui: bool = False,
    renderer: Any = None,
    return_study: bool | str = False,
    **kwargs: Any,
) -> Any:
    """Load one or more EEG files from a BIDS dataset.

    EDF and BDF files are decoded without an optional library, with the
    calibration and events of ``pop_biosig``. TSV sidecars are decoded
    as UTF-8, then as Latin-1 when the bytes are not UTF-8. JSON sidecars
    stay UTF-8, and a leading UTF-8 BOM is removed.

    ``gui=True`` shows the options dialog from ``pop_importbids.m`` lines
    104-164. ``subjects=[1, 2]`` selects 1-based rows of ``participants.tsv``
    (or sorted ``sub-*`` folders when that file is missing), the same indices
    the dialog records. A folder import copies every dataset into
    ``derivatives/eeglab`` (or ``outputdir``) and writes a ``.study`` file
    there, next to the data. A read-only location such as a DataLad or
    OpenNeuro mount cannot store those files; copy the dataset to a writable
    folder and import that copy. The raw BIDS folder is not modified. History is
    ``[STUDY, ALLEEG] = pop_importbids(...)`` without a ``return_study`` option.

    ``sessions="ses-pre"`` and ``sessions="pre"`` select the same folder, and
    lists accept either form. History records the folder names, for example
    ``'sessions', {'ses-pre'}``.
    """
    return_study = _on_off(return_study, "return_study")
    source = Path(path)
    kwargs = {key: _filter_value(value) if key.lower() in _FILTER_KEYS else value for key, value in kwargs.items()}
    dialog_options: dict[str, Any] = {}
    if gui and source.is_dir():
        selected = _import_dialog(source, renderer)
        if selected is None:
            if return_study and return_com:
                return None, None, ""
            if return_com:
                return None, ""
            return None
        dialog_options = selected
    loader_options = _loader_options(kwargs, dialog_options)
    list_filters = _list_filters(kwargs, dialog_options)
    study_name = dialog_options.get("studyName") or _folded(kwargs, "studyName")
    output_dir = dialog_options.get("outputdir") or _folded(kwargs, "outputdir")
    history_options: dict[str, Any] = dict(loader_options)
    for key in ("subjects", "sessions", "runs", "recordings"):
        if key in list_filters:
            history_options[key] = list_filters[key]
    if "tasks" in list_filters:
        history_options["bidstask"] = list_filters["tasks"]
    if study_name:
        history_options["studyName"] = str(study_name)
    if output_dir:
        history_options["outputdir"] = output_dir
    study_name = str(study_name or source.name)
    folder_subjects: dict[str, str] = {}
    if source.is_dir():
        participant_ids = _participant_ids(source)
        unprefixed = _unprefixed_participants(source, participant_ids)
        query = list_filters.copy()
        selected: set[str] = set()
        if "subjects" in query:
            labels, indexed = _resolve_subject_query(source, query["subjects"], participant_ids)
            if unprefixed and indexed:
                selected = set(labels)
                del query["subjects"]
            else:
                query["subjects"] = labels
        import_optional_dependency("bids", feature="pop_importbids")
        files = bids_list_eeg_files(str(source), **query, ignore_missing_entities=False)
        if unprefixed:
            root = os.path.abspath(source)
            for filename in files:
                folder = Path(filename).relative_to(root).parts[0]
                if folder not in unprefixed and not folder.startswith("sub-"):
                    continue
                if selected and _participant_label(folder) not in selected:
                    continue
                folder_subjects[filename] = folder
            files = list(folder_subjects)
    else:
        files = [str(source)]
    if not files and list_filters:
        raise ValueError(
            f"pop_importbids: no EEG file in {source} matches the {', '.join(sorted(list_filters))} filter."
        )
    if not files:
        raise ValueError(
            f"pop_importbids: no supported EEG files found in {source}. "
            "Point it at a BIDS folder that contains .set, .edf, .bdf, or .vhdr files."
        )
    for key, token in (("sessions", "ses-"), ("recordings", "recording-"), ("tasks", "task-")):
        if any(isinstance(item, int) for item in list_filters.get(key, ())):
            # pop_importbids.m accepts only names here, so record those of the selected files.
            labels = sorted({_entity_value(Path(file).name, token) for file in files} - {""})
            list_filters[key] = history_options["bidstask" if key == "tasks" else key] = labels
    if "sessions" in list_filters:
        # EEGLAB intersects session folder names (pop_importbids.m line 311).
        history_options["sessions"] = [f"ses-{label}" for label in list_filters["sessions"]]
    eegs = [pop_load_frombids(filename, **loader_options) for filename in files]
    for filename, eeg in zip(files, eegs, strict=True):
        if filename in folder_subjects and not folder_subjects[filename].startswith("sub-"):
            eeg["subject"] = folder_subjects[filename]
        _set_session_and_run(eeg, Path(filename).absolute())
    if source.is_dir():
        eegs = _save_derivatives(eegs, source, output_dir)
    command = _history_command(source, history_options, return_study=return_study or source.is_dir())
    if source.is_dir() or return_study:
        task_name = _study_task_name(list_filters.get("tasks"))
        study = ensure_study({"name": study_name, "task": task_name})
        study, datasets = std_checkset(study, eegs)
        for dataset in datasets:
            dataset["history"] = command
        if source.is_dir():
            root = Path(output_dir) if output_dir else source / "derivatives" / "eeglab"
            study_path = root / f"{_study_filename(study_name)}.study"
            study, _datasets, _command = _write_import_output(
                root, lambda: pop_savestudy(study, datasets, filename=study_path)
            )
        if return_com:
            return study, datasets, command
        return study, datasets
    result: dict[str, Any] | list[dict[str, Any]] = eegs[0] if len(eegs) == 1 else eegs
    if isinstance(result, list):
        for eeg in result:
            eeg["history"] = command
    else:
        result["history"] = command
    return (result, command) if return_com else result


def pop_importbids_dialog_spec(path: str | Path, type_fields: tuple[str, ...] | None = None) -> DialogSpec:
    """Return the import options dialog from ``pop_importbids.m`` lines 104-143."""
    folder = Path(path)
    fields = _event_columns(folder) if type_fields is None else type_fields
    tasks, sessions, runs, recordings = _scan_bids_entities(folder)
    browse = CallbackSpec(
        "select_file",
        {
            "button": "browse",
            "target": "folder",
            "mode": "directory",
            "caption": "Study output folder",
        },
    )
    controls: list[ControlSpec] = [
        ControlSpec("text", "Enter study name (default is BIDS folder name)"),
        ControlSpec("edit", tag="studyName"),
        ControlSpec("spacer"),
        ControlSpec(
            "checkbox",
            "Use BIDS electrode.tsv files (when present) for channel locations; off: look up locations using channel labels",
            tag="chanlocs",
            value=True,
        ),
        ControlSpec(
            "checkbox",
            "Use BIDS event.tsv files for events and use the following BIDS field for event type",
            tag="events",
            value=bool(fields),
            callback=CallbackSpec("toggle_enabled", {"source": "events", "targets": ("typefield",)}),
        ),
        ControlSpec("popupmenu", "|".join(fields) or "n/a", tag="typefield", value=1, enabled=bool(fields)),
        *_choice_row(
            "Import only the following BIDS tasks",
            "bidstask",
            "bidstaskstr",
            tasks or ["n/a"],
            "popupmenu",
        ),
    ]
    geometry: list[list[float] | list[int]] = [[2, 1.5], [1], [1], [1, 0.35], [0.6, 0.35, 0.5]]
    geomvert: list[float] = [1, 0.5, 1, 1, 1]
    for label, check_tag, value_tag, choices in (
        ("Import only the following sessions", "bidssessions", "bidsessionstr", sessions),
        ("Import only the following runs", "bidsruns", "bidsrunsstr", runs),
        ("Import only the following recordings (multi-device)", "bidsrecordings", "bidsrecordingsstr", recordings),
    ):
        if not choices:
            continue
        controls.extend(_choice_row(label, check_tag, value_tag, choices, "listbox"))
        geometry.append([0.6, 0.35, 0.5])
        geomvert.append(1.5)
    controls.extend(
        [
            ControlSpec(
                "checkbox",
                "Import only the following participant indices",
                tag="bidssubjects",
                value=False,
                callback=CallbackSpec("toggle_enabled", {"source": "bidssubjects", "targets": ("bidssubjectsstr",)}),
            ),
            ControlSpec("edit", tag="bidssubjectsstr", enabled=False),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("text", "Study output folder"),
            ControlSpec(
                "edit",
                tag="folder",
                value=(folder / "derivatives" / "eeglab").as_posix(),
                horizontal_alignment="left",
            ),
            ControlSpec("pushbutton", "...", tag="browse", callback=browse),
        ]
    )
    geometry.extend([[0.6, 0.35, 0.5], [1], [1, 2, 0.5]])
    geomvert.extend([1, 0.5, 1])
    return DialogSpec(
        title="Import BIDS data -- pop_importbids()",
        function_name="pop_importbids",
        eeglab_source="plugins/EEG-BIDS/pop_importbids.m",
        geometry=tuple(geometry),
        geomvert=tuple(geomvert),
        controls=tuple(controls),
        help_text="pop_importbids",
        layout="supergui",
        known_differences=(
            "Imported datasets are saved under derivatives/eeglab (or the chosen output folder). "
            "The raw BIDS folder is left unchanged.",
        ),
    )


def _import_dialog(source: Path, renderer: Any) -> dict[str, Any] | None:
    fields = _event_columns(source)
    tasks, sessions, runs, recordings = _scan_bids_entities(source)
    result = inputgui(pop_importbids_dialog_spec(source, fields), renderer=renderer)
    if not result:
        return None
    options: dict[str, Any] = {}
    study_name = str(result.get("studyName") or "").strip()
    if study_name:
        options["studyName"] = study_name
    options["bidschanloc"] = bool(result.get("chanlocs", True))
    options["bidsevent"] = bool(result.get("events", True))
    choice = int(result.get("typefield") or 1)
    if 1 <= choice <= len(fields) and fields[choice - 1] != "n/a":
        options["eventtype"] = fields[choice - 1]
    if result.get("bidstask"):
        chosen = _menu_selection(result.get("bidstaskstr"), tasks or ["n/a"])
        if chosen:
            options["bidstask"] = chosen[0]
    if result.get("bidssessions"):
        chosen = _menu_selection(result.get("bidsessionstr"), sessions)
        if chosen:
            options["sessions"] = chosen
    if result.get("bidsruns"):
        chosen = _menu_selection(result.get("bidsrunsstr"), runs)
        if chosen:
            options["runs"] = chosen
    if result.get("bidsrecordings"):
        chosen = _menu_selection(result.get("bidsrecordingsstr"), recordings)
        if chosen:
            options["recordings"] = chosen
    if result.get("bidssubjects"):
        text = str(result.get("bidssubjectsstr") or "").strip()
        if text:
            options["subjects"] = _participant_indices(text)
    folder = str(result.get("folder") or "").strip()
    if folder:
        options["outputdir"] = folder
    return options


def _choice_row(
    label: str,
    check_tag: str,
    value_tag: str,
    choices: list[str],
    style: str,
) -> list[ControlSpec]:
    return [
        ControlSpec(
            "checkbox",
            label,
            tag=check_tag,
            value=False,
            callback=CallbackSpec("toggle_enabled", {"source": check_tag, "targets": (value_tag,)}),
        ),
        ControlSpec(
            style,
            "|".join(choices),
            tag=value_tag,
            value=[] if style == "listbox" else 1,
            enabled=False,
        ),
        ControlSpec("spacer"),
    ]


def _scan_bids_entities(root: Path) -> tuple[list[str], list[str], list[str], list[str]]:
    # pop_importbids.m:85 calls bids_getinfofromfolder, which reads task/run/recording
    # from file names and session names from ses- directories.
    tasks: list[str] = []
    sessions: list[str] = []
    runs: list[str] = []
    recordings: list[str] = []
    if not root.is_dir():
        return tasks, sessions, runs, recordings
    for path in root.rglob("*"):
        if path.is_dir():
            if path.name.startswith("ses-") and len(path.name) > 4:
                _append_unique(sessions, path.name)
            continue
        name = path.name
        lowered = name.lower()
        if "_task-" in name and ("eeg" in lowered or "meg" in lowered):
            _append_unique(tasks, _entity_value(name, "task-"))
        if "_run-" in name and any(token in lowered for token in ("eeg", "meg", "emg")):
            _append_unique(runs, _entity_value(name, "run-"))
        if "_recording-" in name and any(token in lowered for token in ("eeg", "meg", "emg", "ieeg")):
            _append_unique(recordings, _entity_value(name, "recording-"))
    return sorted(tasks), sorted(sessions), sorted(runs), sorted(recordings)


def _entity_value(name: str, token: str) -> str:
    start = name.find(token)
    if start < 0:
        return ""
    rest = name[start + len(token) :]
    end = len(rest)
    for marker in ("_", "."):
        found = rest.find(marker)
        if found >= 0:
            end = min(end, found)
    return rest[:end]


def _append_unique(values: list[str], item: str) -> None:
    if item and item not in values:
        values.append(item)


def _menu_selection(value: Any, choices: list[str]) -> list[str]:
    if value in (None, "", []):
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return _names_at([int(text)], choices)
        return [item for item in _split_list(text) if item != "n/a"]
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(item, str) and not item.strip().isdigit() for item in value):
            return [str(item) for item in value if str(item) != "n/a"]
        return _names_at([int(item) for item in value], choices)
    return _names_at([int(value)], choices)


def _names_at(indices: list[int], choices: list[str]) -> list[str]:
    names = []
    for index in indices:
        if 1 <= index <= len(choices) and choices[index - 1] != "n/a":
            names.append(choices[index - 1])
    return names


def _entity_id(name: str) -> str:
    for prefix in ("sub-", "ses-", "task-", "run-", "recording-"):
        if name.startswith(prefix):
            return name[len(prefix) :]
    return name


def _event_columns(source: Path) -> tuple[str, ...]:
    """Return event type choices from the headers of visible events.tsv files.

    Unquote header names and exclude empty names and timing columns. List
    ``value`` first when present, followed by the other names in sorted order.
    List all spellings of ``type`` and ``trial_type`` once as ``trial_type``.
    Return an empty tuple when no event type columns remain.
    """
    found: set[str] = set()
    for events in source.rglob("*events.tsv"):
        if any(part.startswith(".") for part in events.relative_to(source).parts):
            continue
        try:
            with events.open("rb") as stream:
                header = decode_bids_text(stream.readline(), suffix=".tsv")
        except OSError:
            continue
        columns = next(csv.reader([header], delimiter="\t"))
        found.update("trial_type" if column.lower() in _LABEL_COLUMNS else column for column in columns)
    fields = sorted(found - _TIMING_COLUMNS - {""})
    if "value" in fields:
        fields.remove("value")
        fields.insert(0, "value")
    return tuple(fields)


def _loader_options(kwargs: dict[str, Any], dialog: dict[str, Any]) -> dict[str, Any]:
    options = {key: value for key, value in kwargs.items() if key.lower() not in _DIALOG_KEYS}
    if options.get("bidsevent") == "on":
        options["bidsevent"] = "replace"
    elif options.get("bidsevent") == "off":
        options["bidsevent"] = False
    if options.get("bidschanloc") == "on":
        options["bidschanloc"] = True
    elif options.get("bidschanloc") == "off":
        options["bidschanloc"] = False
    if "bidschanloc" in dialog:
        options["bidschanloc"] = dialog["bidschanloc"]
    if "bidsevent" in dialog:
        options["bidsevent"] = "replace" if dialog["bidsevent"] else False
    if dialog.get("eventtype"):
        options["eventtype"] = dialog["eventtype"]
    return options


def _filter_value(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        value = value.tolist()
    # A bare 0 is an index, not an empty filter.
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    return value


def _list_filters(kwargs: dict[str, Any], dialog: dict[str, Any]) -> dict[str, Any]:
    filters: dict[str, Any] = {}
    subjects = dialog.get("subjects", _folded(kwargs, "subjects"))
    sessions = dialog.get("sessions", _folded(kwargs, "sessions"))
    runs = dialog.get("runs", _folded(kwargs, "runs"))
    recordings = dialog.get("recordings", _folded(kwargs, "recordings"))
    tasks = dialog.get("bidstask", _folded(kwargs, "bidstask", _folded(kwargs, "tasks")))
    if subjects:
        filters["subjects"] = subjects
    if sessions:
        sessions = [sessions] if isinstance(sessions, str) else sessions
        filters["sessions"] = [item.removeprefix("ses-") if isinstance(item, str) else item for item in sessions]
    if runs:
        filters["runs"] = runs
    if recordings:
        filters["recordings"] = recordings
    if tasks:
        filters["tasks"] = tasks
    return filters


def _study_task_name(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return ", ".join(str(item) for item in value)
    return str(value or "")


def _participant_indices(text: str) -> list[int]:
    tokens = text.replace(",", " ").split()
    indices: list[int] = []
    for token in tokens:
        if not token.isdigit() or int(token) < 1:
            raise ValueError(
                f"pop_importbids: participant index {token!r} is not a positive whole number. "
                "Enter 1-based indices into the participant list, such as 2 or 1 2, then import again."
            )
        indices.append(int(token))
    return indices


def _participant_ids(source: Path) -> list[str]:
    table = source / "participants.tsv"
    if table.is_file():
        rows = read_bids_table(table, text_columns=("participant_id",))
        if "participant_id" in rows.columns:
            return [value.strip() for value in rows["participant_id"] if _participant_label(value)]
    return []


def _unprefixed_participants(source: Path, participant_ids: list[str]) -> set[str]:
    return {name for name in participant_ids if not name.startswith("sub-") and (source / name).is_dir()}


def _indexed_participants(source: Path, participant_ids: list[str]) -> list[str]:
    if participant_ids:
        return [_participant_label(value) for value in participant_ids]
    return sorted(path.name[4:] for path in source.iterdir() if path.is_dir() and path.name.startswith("sub-"))


def _participant_label(value: Any) -> str:
    if value is None or value != value:
        return ""
    text = str(value).strip()
    if text.lower() in {"", "nan", "n/a"}:
        return ""
    if text.lower().startswith("sub-"):
        text = text[4:]
    return text


def _resolve_subject_query(source: Path, subjects: Any, participant_ids: list[str]) -> tuple[list[str], bool]:
    values = [subjects] if _is_subject_index(subjects) or isinstance(subjects, str) else list(subjects)
    if values and all(_is_subject_index(item) for item in values):
        indices = [int(item) for item in values]
        labels = _indexed_participants(source, participant_ids)
        _check_participant_indices(indices, labels)
        # pop_importbids.m:281 adds 1 because participants.tsv row 1 is the header.
        return [labels[index - 1] for index in indices], True
    if any(_is_subject_index(item) for item in values):
        raise ValueError(
            "pop_importbids: subjects mixes participant indices and labels. "
            "Pass 1-based indices such as [1, 2], or labels such as ['001', '002']."
        )
    labels = [_participant_label(item) for item in values]
    return [label for label in labels if label], False


def _is_subject_index(value: Any) -> bool:
    if isinstance(value, bool) or isinstance(value, str):
        return False
    try:
        value.__index__()
    except (AttributeError, TypeError, ValueError):
        return False
    return True


def _check_participant_indices(indices: list[int], labels: list[str]) -> None:
    if not labels:
        raise ValueError(
            "pop_importbids: this BIDS folder has no participants to index. "
            "Add participants.tsv or sub-* folders, then import again."
        )
    for index in indices:
        if index < 1 or index > len(labels):
            shown = ", ".join(labels)
            raise ValueError(
                f"pop_importbids: participant index {index} is outside 1..{len(labels)}. "
                f"Enter an index into the participant list ({shown}), then import again."
            )


def _split_list(value: Any) -> list[str]:
    text = str(value or "").replace(",", " ")
    return [item for item in text.split() if item]


def _history_command(source: Path, options: dict[str, Any], *, return_study: bool) -> str:
    parts = [format_history_value(source)]
    if options.get("eventtype"):
        parts.extend([format_history_value("eventtype"), format_history_value(options["eventtype"])])
    if "bidsevent" in options:
        bidsevent = options["bidsevent"]
        if bidsevent in ("merge", "append"):
            bidsevent_value = format_history_value(bidsevent)
        else:
            bidsevent_value = "'on'" if bidsevent else "'off'"
        parts.extend([format_history_value("bidsevent"), bidsevent_value])
    if "bidschanloc" in options:
        parts.extend([format_history_value("bidschanloc"), "'on'" if options["bidschanloc"] else "'off'"])
    if options.get("studyName"):
        parts.extend([format_history_value("studyName"), format_history_value(options["studyName"])])
    if options.get("outputdir"):
        parts.extend([format_history_value("outputdir"), format_history_value(Path(options["outputdir"]))])
    for key in ("bidsmetadata", "infer_locations"):
        if options.get(key) is not None:
            parts.extend([format_history_value(key), format_history_value(options[key])])
    for key in ("bidstask", "sessions", "runs", "recordings", "subjects"):
        value = options.get(key)
        if value:
            if isinstance(value, str) and key != "bidstask":
                value = [value]  # pop_importbids.m accepts these labels only in a cell array
            parts.extend([format_history_value(key), format_history_value(value)])
    call = f"pop_importbids({', '.join(parts)})"
    if return_study:
        return f"[STUDY ALLEEG] = {call};"
    return f"EEG = {call};"


def _on_off(value: Any, name: str) -> bool:
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "on":
            return True
        if text == "off":
            return False
        raise ValueError(
            f"pop_importbids: {name} {value!r} is not 'on' or 'off'. "
            f"Pass {name}=True to replay a study import, or {name}=False to return datasets only."
        )
    return bool(value)


def _session_folder(eeg_folder: Path) -> Path | None:
    return eeg_folder.parent if eeg_folder.parent.name.startswith("ses-") else None


def _set_session_and_run(eeg: dict[str, Any], path: Path) -> None:
    folder = _session_folder(path.parent)
    if folder is not None:
        # pop_importbids.m:736 uses iFold. Count all sessions so filtering keeps the same positions.
        sessions = sorted(item.name for item in folder.parent.glob("ses-*") if item.is_dir())
        eeg["session"] = sessions.index(folder.name) + 1
    else:
        eeg["session"] = 1
    # pop_importbids.m:534 starts each file at run 1, even if the dataset stores a run.
    run = re.search(r"_run-(\d+)", path.name)
    eeg["run"] = int(run.group(1)) if run else 1


def _save_derivatives(eegs: list[dict[str, Any]], source: Path, output_dir: Any) -> list[dict[str, Any]]:
    """Copy imported datasets into ``derivatives/eeglab`` and point filename there."""
    root = Path(output_dir) if output_dir else source / "derivatives" / "eeglab"
    saved = []
    for eeg in eegs:
        subject = _field_text(eeg.get("subject"), "01")
        eeg_folder = Path(eeg.get("filepath") or "")
        session = _session_folder(eeg_folder)
        participant = (session or eeg_folder).parent.name
        folder = root / (participant if participant == subject else f"sub-{_entity_id(subject)}")
        if session is not None:
            folder = folder / session.name
        folder = folder / "eeg"
        _write_import_output(root, lambda folder=folder, eeg=eeg: _write_derivative_dataset(folder, eeg))
        saved.append(eeg)
    return saved


def _write_derivative_dataset(folder: Path, eeg: dict[str, Any]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    stem = Path(_field_text(eeg.get("filename"), "eeg.set")).stem or "eeg"
    pop_saveset(eeg, str(folder / f"{stem}.set"))


def _write_import_output(destination: Path, action: Any) -> Any:
    try:
        return action()
    except OSError as exc:
        raise OSError(_import_write_error(destination)) from exc
    except ValueError as exc:
        if not isinstance(exc.__cause__, OSError):
            raise
        raise OSError(_import_write_error(destination)) from exc


def _import_write_error(destination: Path) -> str:
    return (
        f"pop_importbids: could not write {destination}. "
        "A read-only location such as a DataLad or OpenNeuro mount cannot store "
        "the derivative files next to the data. Copy the BIDS dataset to a writable folder, "
        "then import that copy."
    )


def _field_text(value: Any, default: str) -> str:
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return default
        value = value.reshape(-1, order="F")[0]
    if value is None:
        return default
    text = str(value).strip()
    return text or default


def _study_filename(name: str) -> str:
    cleaned = "".join(character if character.isalnum() or character in "-_" else "_" for character in name.strip())
    return cleaned or "eeglab"


def _folded(mapping: dict[str, Any], name: str, default: Any = None) -> Any:
    for key, value in mapping.items():
        if str(key).lower() == name.lower():
            return value
    return default
