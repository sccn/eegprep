"""Edit and persist EEGPrep workflow preferences.

The Preferences window leaves out these options of EEGLAB's ``pop_editoptions``
because they have no meaning in Python:

- ``option_savetwofiles``: EEGPrep saves a new dataset in one file;
  ``pop_saveset(..., savemode="twofiles")`` still writes a ``.fdt`` sidecar.
- ``option_saveasstruct``: dataset fields are always saved as individual
  variables (the EEGLAB 2021 format), with no switch to undo it.
- ``option_memmapdata``: memory-mapped arrays are not a preference in Python;
  ``pop_loadset(..., memmap=True)`` maps a ``.fdt`` sidecar.
- ``option_single``: not shown; scripts set it with
  ``pop_editoptions(option_single=0)``. When it is set (the default), dataset
  functions return ``data`` and ``icaact`` in single precision.
- ``option_eegobject``: the EEG object is a MATLAB class; EEG is a dict here.
- ``option_scaleicarms``: ICA activities are always scaled to RMS microvolt.
- ``option_showadvanced``: no advanced options are left to reveal.
- ``option_showpendingplugins``: extensions are Python packages, with no list
  of plugins pending approval.
- ``option_htmlingraphics``: it controls HTML in MATLAB graphics.
- ``option_donotusetoolboxes``: it switches off MATLAB toolboxes.
- ``option_allmenus``: EEGPrep has no previous versions whose menus to restore;
  scripts can still set the key.

``option_saveversion6`` controls the default ``.set`` format in ``pop_saveset``
(MATLAB v6 when checked, MATLAB v7.3 HDF5 when unchecked). ``option_parallel``
is shown greyed: EEGPrep would use Python multithreading, not MATLAB's parallel
toolbox, and does not yet. The options left out keep their key and default in
``EEG_OPTIONS`` so EEGLAB scripts and saved option files still load;
``pop_saveset`` and ``pop_loadset`` do not read ``option_savetwofiles`` or
``option_memmapdata``.
"""

from __future__ import annotations

import errno
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.miscfunc.value_parsing import parse_key_value_args
from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.functions.popfunc.pop_saveset import _existing_mode


_OPTION_LABELS = {
    "option_storedisk": "Keep at most one dataset in memory (save other datasets to disk)",
    "option_saveversion6": "Write files in MATLAB v6.5 format",
    "option_parallel": "Use multithreading when processing multiple datasets (beta)",
    "option_computeica": "Precompute ICA activations (requires more RAM)",
    "option_rememberfolder": "Remember the previous dataset folder when browsing",
    "option_boundary99": "Use type -99 for boundary events with numerical event types",
    "option_checkversion": "Check for new versions at startup",
    "option_cachesize": "STUDY cache size in MB",
    "option_native_dialogs": "Use native OS file dialogs",
}
_SUPPORTED_OPTIONS = {
    "option_storedisk",
    "option_saveversion6",
    "option_boundary99",
    "option_native_dialogs",
}
_OPTION_SECTIONS = {
    "option_storedisk": "STUDY and file options",
    "option_computeica": "ICA options",
    "option_rememberfolder": "Folder options",
    "option_boundary99": "EEGPrep connectivity and support",
    "option_native_dialogs": "EEGPrep interface",
}


def eegprep_options_path() -> Path:
    """Return the standalone EEGPrep preference file."""
    return Path.home() / ".eegprep" / "options.json"


def _resolve_options_target(path: Path) -> Path:
    if not path.is_symlink():
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    try:
        target = path.resolve(strict=True)
    except FileNotFoundError:
        # Only the final file may be missing. Non-strict resolution can erase a missing folder before "..".
        while path.is_symlink():
            path = path.parent / path.readlink()
        return path.parent.resolve(strict=True) / path.name

    # Atomic replacement checks the directory's permissions, not the linked file's.
    if not os.access(target, os.W_OK):
        raise PermissionError(errno.EACCES, "The linked options file is not writable", str(target))
    return target


def pop_editoptions(
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    persist: bool = False,
    options_path: str | Path | None = None,
    **updates: Any,
) -> str:
    """Edit options and return a replayable command.

    With no arguments, open Preferences. Name/value pairs or keywords update
    ``EEG_OPTIONS``; an initial dictionary selects a separate target instead.
    GUI changes persist in ``~/.eegprep/options.json``. Use ``persist=True`` to
    save scripted changes too, or ``options_path`` to select a different file.
    """
    target = EEG_OPTIONS
    pair_args = args
    if args and isinstance(args[0], dict):
        target = args[0]
        pair_args = args[1:]
    options = parse_key_value_args(pair_args, updates, lowercase_keys=False, lowercase_kwargs=False)
    if gui is None:
        gui = not args and not updates
    path = Path(options_path) if options_path is not None else eegprep_options_path()
    # As fopen(filename, 'r+') in pop_editoptions.m: no message for a missing or read-only file.
    if (gui or persist) and os.access(path, os.R_OK | os.W_OK):
        print(f"Using option file in directory {path.parent}")
    if gui:
        result = inputgui(pop_editoptions_dialog_spec(target, path), renderer=renderer)
        if result is None:
            return ""
        options.update({key: value for key, value in result.items() if key in target})
        persist = True
    validated = _validate_options(target, options)
    if persist:
        path = _resolve_options_target(path)
        mode = _existing_mode(path)
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            temporary = Path(stream.name)
            try:
                json.dump(dict(target, **validated), stream, indent=2)
                stream.write("\n")
                stream.close()
                if mode is not None:
                    temporary.chmod(mode)
                temporary.replace(path)
            finally:
                temporary.unlink(missing_ok=True)
    changed = {key: int(value) for key, value in validated.items() if int(target.get(key, value)) != int(value)}
    target.update(validated)
    if not changed:
        print("pop_editoptions: Options were not modified")
    arguments = ", ".join(
        f"{format_history_value(key)}, {value}" for key, value in changed.items() if key != "option_native_dialogs"
    )
    return f"pop_editoptions({arguments});" if arguments else ""


def load_eegprep_options(options_path: str | Path | None = None) -> None:
    """Load saved preferences into the process's shared option dictionary."""
    path = Path(options_path) if options_path is not None else eegprep_options_path()
    if not path.exists():
        return
    try:
        options = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(options, dict):
            raise ValueError("expected a JSON object of option names and values")
        validated = _validate_options(EEG_OPTIONS, options)
    except (ValueError, KeyError) as exc:
        raise ValueError(f"pop_editoptions: invalid option file {path}: {exc}. Correct or remove this file.") from exc
    EEG_OPTIONS.update(validated)


def pop_editoptions_dialog_spec(options: dict[str, Any], path: Path | None = None) -> DialogSpec:
    """Return the memory-options dialog with the options that have a meaning in Python."""
    option_file = str(path or eegprep_options_path())
    controls = [
        ControlSpec("text", f"Option file: {option_file}", tooltip=option_file),
        ControlSpec("text", "The greyed options have no effect in EEGPrep; see Help for details."),
        ControlSpec("spacer"),
    ]
    geometry: list[tuple[float, ...]] = [(1,), (1,), (1,)]
    for key, label in _OPTION_LABELS.items():
        if key in _OPTION_SECTIONS:
            controls.append(ControlSpec("text", _OPTION_SECTIONS[key], font_weight="bold"))
            geometry.append((1,))
        enabled = key in _SUPPORTED_OPTIONS
        tooltip = None if enabled else "This preference has no effect in EEGPrep."
        controls.extend(
            [
                ControlSpec("text", label, enabled=enabled),
                ControlSpec(
                    "edit" if key == "option_cachesize" else "checkbox",
                    tag=key,
                    value=str(options[key]) if key == "option_cachesize" else bool(options[key]),
                    enabled=enabled,
                    tooltip=tooltip,
                ),
            ]
        )
        geometry.append((6, 1))
    return DialogSpec(
        title="Memory options - pop_editoptions()",
        function_name="pop_editoptions",
        eeglab_source="functions/adminfunc/pop_editoptions.m",
        help_text="pophelp('pop_editoptions')",
        controls=tuple(controls),
        geometry=tuple(geometry),
        layout="supergui",
    )


def _validate_options(target: dict[str, Any], options: dict[str, Any]) -> dict[str, int]:
    validated = {}
    for key, value in options.items():
        if key not in target:
            raise KeyError(f"pop_editoptions: unknown option {key!r}. Use a name from EEG_OPTIONS.")
        try:
            numeric = float(value)
            if not numeric.is_integer() or (numeric < 0 if key == "option_cachesize" else numeric not in (0, 1)):
                raise ValueError
        except (TypeError, ValueError) as exc:
            expected = "a nonnegative whole number of MB" if key == "option_cachesize" else "0 or 1"
            raise ValueError(f"pop_editoptions: {key} must be {expected}; enter a valid value.") from exc
        validated[key] = int(numeric)
    return validated
