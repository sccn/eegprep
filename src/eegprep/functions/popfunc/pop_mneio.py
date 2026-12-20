"""Import a continuous recording using MNE-Python's file readers."""

from pathlib import Path
from typing import Any

from eegprep.extras import import_optional_dependency
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._file_io import mne_raw_to_eeg
from eegprep.functions.popfunc._pop_utils import format_history_value, parse_key_value_args


def pop_mneio(
    filename: str | Path | None = None,
    *args: Any,
    return_com: bool = False,
    gui: bool = False,
    renderer: Any = None,
    **kwargs: Any,
) -> dict[str, Any] | tuple[dict[str, Any], str]:
    """Read a file or recording folder with ``mne.io.read_raw``.

    With no filename, the dialog accepts a file or a folder. Pass reader
    options as keywords or name/value pairs. Set ``return_com=True`` for
    the dataset and its replayable command.
    """
    if gui or filename is None:
        result = inputgui(pop_mneio_dialog_spec(), renderer=renderer, initial_values={"filename": str(filename or "")})
        if result is None:
            return ({}, "") if return_com else {}
        filename = result["filename"].strip()
        if not filename:
            raise ValueError("Choose a recording file or folder.")
    path = Path(filename)
    mne = import_optional_dependency("mne", feature="pop_mneio")
    options = parse_key_value_args(args, kwargs, lowercase_keys=False)
    with mne.io.read_raw(path, **{"verbose": False, **options}) as raw:
        eeg = mne_raw_to_eeg(raw, setname=path.stem, filename=str(path))
    arguments = [format_history_value(path)]
    for name, value in options.items():
        arguments.extend((format_history_value(name), format_history_value(value)))
    command = f"EEG = pop_mneio({', '.join(arguments)});"
    eeg["history"] = command
    return (eeg, command) if return_com else eeg


def pop_mneio_dialog_spec() -> DialogSpec:
    """Choose a recording for MNE's format-specific reader."""
    return DialogSpec(
        title="Import a recording using MNE -- pop_mneio()",
        function_name="pop_mneio",
        eeglab_source="",
        help_text="pop_mneio",
        geometry=((1,), (4, 1, 1)),
        controls=(
            ControlSpec("text", "Recording file or folder"),
            ControlSpec("edit", tag="filename"),
            ControlSpec(
                "pushbutton",
                "File...",
                tag="file",
                callback=CallbackSpec(
                    "select_file",
                    {
                        "button": "file",
                        "target": "filename",
                        "caption": "Select an MNE recording file",
                        "filter": "All files (*);;Common recordings (*.fif *.fif.gz *.edf *.bdf *.gdf *.vhdr *.set *.cnt *.raw *.snirf)",
                    },
                ),
            ),
            ControlSpec(
                "pushbutton",
                "Folder...",
                tag="folder",
                callback=CallbackSpec(
                    "select_file",
                    {
                        "button": "folder",
                        "target": "filename",
                        "caption": "Select an MNE recording folder",
                        "mode": "directory",
                    },
                ),
            ),
        ),
    )
