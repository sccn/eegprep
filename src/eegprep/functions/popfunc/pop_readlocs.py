"""EEGLAB-style wrapper for reading channel-location files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eegprep.functions.guifunc.errordlg2 import errordlg2
from eegprep.functions.guifunc.file_dialogs import choose_input_file
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import format_history_value, parse_key_value_args
from eegprep.functions.sigprocfunc.readlocs import (
    CHANNEL_FORMATS,
    LIST_COLUMN_FORMATS,
    _looks_like_mat_file,
    _read_text_rows,
    _resolve_filetype,
    readlocs,
)
from eegprep.functions.sigprocfunc.topoplot import topoplot


_TITLE = "Importing electrode location file -- pop_readlocs()"
_FORMATS = ("besa", "xyz", "sfp", "loc", "sph", "chanedit", "tsv", "txt", "custom")
_COLUMNS = (*LIST_COLUMN_FORMATS, "not def")
_PREVIEW_LINES = 10


def pop_readlocs(
    filename: str | Path | None = None,
    *args: Any,
    return_com: bool = False,
    **kwargs: Any,
) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], str]:
    """Read channel locations, prompting for a text file and format when called without arguments."""
    interactive = filename in (None, "")
    if interactive:
        if args or kwargs:
            raise ValueError("pop_readlocs: options require a file name")
        filename = choose_input_file("pop_readlocs", _TITLE, "All files (*)", "pop_readlocs('path/to/file.locs')")
        if not filename:
            return ([], "") if return_com else []
        path = Path(filename)
        rows = _preview_rows(path)
        values = inputgui(_import_spec(path, rows))
        if values is None:
            return ([], "") if return_com else []
        kwargs = _read_options(values, len(rows[-1]))

    locs = readlocs(filename, *args, **kwargs)
    if not return_com:
        return locs
    options = parse_key_value_args(args, kwargs, lowercase_keys=True, lowercase_kwargs=True)
    return locs, _history_command(filename, options, interactive=interactive)


def _preview_rows(path: Path) -> list[list[str]]:
    message = f"Cannot preview {path} as a text table. Call pop_readlocs(filename) directly."
    if path.suffix.lower() == ".mat" or _looks_like_mat_file(path):
        raise ValueError(message)
    try:
        rows = _read_text_rows(path, 0)
    except UnicodeDecodeError as exc:
        raise ValueError(message) from exc
    if not rows:
        raise ValueError(message)
    return [[cell for cell in row if cell] for row in rows]


def _read_options(values, count):
    filetype = _FORMATS[values["format"] - 1]
    header = values["headlines"].strip()
    if not header.isdecimal():
        raise ValueError("Header lines must be a nonnegative integer.")
    options = {"filetype": filetype, "skiplines": int(header)}
    if filetype == "custom":
        fields = [_COLUMNS[values[f"col{i}"] - 1] for i in range(1, count + 1)]
        options["format"] = ["ignore" if field == "not def" else field for field in fields]
    return options


def _import_spec(path: Path, rows: list[list[str]]) -> DialogSpec:
    count = len(rows[-1])
    columns = range(1, count + 1)
    detected = _resolve_filetype(path, {})
    selected = detected if detected in _FORMATS else "custom"

    def preview_text(header):
        return {
            f"text{i}": "\n".join(row[i - 1] if i <= len(row) else "" for row in rows[header : header + _PREVIEW_LINES])
            for i in columns
        }

    def format_values(name) -> dict[str, Any]:
        info = CHANNEL_FORMATS.get(name, {})
        header = info.get("skipline", 0)
        values: dict[str, Any] = {"headlines": str(header), **preview_text(header)}
        if name != "custom":
            fields = info["format"]
            for i in columns:
                field = fields[i - 1] if i <= len(fields) else "not def"
                values[f"col{i}"] = _COLUMNS.index(field) + 1
        return values

    def change_format(values, update):
        name = _FORMATS[values["format"] - 1]
        update(format_values(name), {f"col{i}": name == "custom" for i in columns})

    def change_header(values, update):
        header = values["headlines"].strip()
        if header.isdecimal():
            update(preview_text(int(header)))

    def preview(values, _update):
        try:
            locs = readlocs(path, **_read_options(values, count))
            topoplot([], locs, style="blank", electrodes="labelpoint")
        except Exception as exc:
            errordlg2(f"Error while importing locations:\n{exc}", "Error")

    def action(tag, handler):
        return CallbackSpec("run_dialog_action", {"button": tag, "action": handler, "function": "pop_readlocs"})

    initial = format_values(selected)
    padding = "\n" * max(0, _PREVIEW_LINES + int(initial["headlines"]) - len(rows))
    controls = (
        ControlSpec("text", "Predefined format"),
        ControlSpec("text", "Header lines"),
        ControlSpec(
            "edit",
            tag="headlines",
            value=initial["headlines"],
            fit_width=False,
            callback=action("headlines", change_header),
        ),
        ControlSpec(
            "listbox",
            "|".join(_FORMATS),
            tag="format",
            value=_FORMATS.index(selected) + 1,
            fit_width=False,
            callback=action("format", change_format),
        ),
        ControlSpec("pushbutton", "preview", tag="preview", callback=action("preview", preview)),
        *(ControlSpec("text", f"column {i}") for i in columns),
        *(
            ControlSpec(
                "listbox",
                "|".join(_COLUMNS),
                tag=f"col{i}",
                value=initial.get(f"col{i}", 1),
                enabled=selected == "custom",
                fit_width=False,
            )
            for i in columns
        ),
        # supergui anchors text at the bottom. Leave room for ten lines below the lists
        # even when the initial header hides rows that a later edit can reveal.
        *(ControlSpec("text", initial[f"text{i}"] + padding, tag=f"text{i}", vertexpand=1.3) for i in columns),
        ControlSpec("spacer"),
        ControlSpec(
            "pushbutton",
            "Cancel",
            tag="cancel",
            callback=CallbackSpec("close_dialog", {"button": "cancel", "accept": False}),
        ),
        ControlSpec(
            "pushbutton",
            "Help",
            tag="help",
            callback=CallbackSpec("show_help", {"button": "help", "function": "pop_readlocs"}),
        ),
        ControlSpec(
            "pushbutton",
            "Import",
            tag="Import",
            callback=CallbackSpec("close_dialog", {"button": "Import", "accept": True}),
        ),
    )
    row = (1,) * count
    return DialogSpec(
        title=_TITLE,
        controls=controls,
        function_name="pop_readlocs",
        eeglab_source="functions/popfunc/pop_readlocs.m",
        layout="supergui",
        geometry=((1, 1, 1), (1, 2), row, row, row, (1,), (1, 1, 1)),
        geomvert=(1, 2, 1, 3, 7, 1, 1),
        addbuttons=False,
        skipline=False,
        minwidth=10,
    )


def _history_command(filename: str | Path, options: dict[str, Any], *, interactive: bool = False) -> str:
    pieces = [repr(Path(filename).as_posix()) if interactive else format_history_value(Path(filename))]
    for key, value in options.items():
        pieces.append(format_history_value(key))
        pieces.append(repr(value) if interactive else format_history_value(value, cell_for_sequence="any_strings"))
    return f"EEG['chanlocs'] = pop_readlocs({', '.join(pieces)});"


__all__ = ["pop_readlocs"]
