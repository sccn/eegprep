"""EEGLAB-style channel-location editor."""

from __future__ import annotations

import ast
import logging
from collections.abc import Mapping
from dataclasses import replace
from functools import partial
from importlib.resources import files
from copy import deepcopy
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str, eeg_checkset
from eegprep.functions.adminfunc.eeg_checkchanlocs import _NO_DATA_TYPES, eeg_checkchanlocs
from eegprep.functions.adminfunc.vararg2str import vararg2str
from eegprep.functions.guifunc.file_dialogs import choose_path
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.pophelp import pophelp
from eegprep.functions.guifunc.questdlg2 import questdlg2
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import format_history_value, parse_numeric_sequence
from eegprep.functions.popfunc.pop_chancenter import pop_chancenter
from eegprep.functions.popfunc.plot_utils import show_figures
from eegprep.functions.sigprocfunc.forcelocs import forcelocs
from eegprep.functions.sigprocfunc.topoplot import topoplot
from eegprep.functions.sigprocfunc.convertlocs import _DEFAULT_HEAD_RADIUS, convertlocs
from eegprep.functions.miscfunc.matlab_inputs import cell_items, is_cell
from eegprep.functions.sigprocfunc.readlocs import READ_FORMAT_TYPESTRINGS, readlocs
from eegprep.functions.sigprocfunc.writelocs import writelocs

logger = logging.getLogger(__name__)

_CHANNEL_FIELDS = ("labels", "theta", "radius", "X", "Y", "Z", "sph_theta", "sph_phi", "sph_radius", "type", "ref")
_LOCATION_FIELDS = ("theta", "radius", "X", "Y", "Z", "sph_theta", "sph_phi", "sph_radius")
# pop_chanedit.m 'lookup' maps these names to DIPFIT template_models(1|2).chanfile.
_DIPFIT_LOOKUP_ALIASES = {
    "standard-10-5-cap385.elp": "resources/dipfit/standard_BESA/standard-10-5-cap385.elp",
    "standard_1005.elc": "resources/dipfit/standard_BEM/elec/standard_1005.elc",
    "standard_1005.ced": "resources/dipfit/standard_BEM/elec/standard_1005.elc",
}
_MAX_POWER_EXPONENT = 12
_MAX_EXACT_INTEGER = 2**53


def pop_chanedit(
    chans: dict[str, Any] | list[dict[str, Any]],
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
):
    """Edit EEG channel location metadata.

    Channel indices start at 1. Passing a dataset (or a list of datasets)
    returns the updated dataset (or list), and ``(output, command)`` with
    ``return_com=True``. Passing a list of locations returns
    ``(chanlocs, chaninfo, urchanlocs)``, and
    ``(chanlocs, chaninfo, urchanlocs, command)`` with ``return_com=True``.
    Without options, empty locations prompt for a file unless a stored fiducial
    has a theta value.
    """
    # The opening prompt contributes one cell (or []) before any editor commands.
    initial = None
    if args and isinstance(args[0], (list, tuple)):
        first = args[0]
        if not first or (len(first) == 2 and first[0] in ("load", "lookup")):
            initial = list(first)
            args = args[1:]
    if len(args) % 2:
        raise ValueError("pop_chanedit: options must be name/value pairs. Supply a value after each option name.")
    options = [(str(key).lower(), value) for key, value in zip(args[::2], args[1::2])]
    options.extend((key.lower(), value) for key, value in kwargs.items())
    is_eeg = _is_eeg_dataset(chans)
    is_eeg_list = _is_eeg_dataset_list(chans)
    if gui is None:
        gui = not initial and not options
    if gui:
        eeg = chans[0] if is_eeg_list else chans
        result = _run_gui(eeg if is_eeg or is_eeg_list else {"chanlocs": eeg}, renderer=renderer)
        if result is None:
            if is_eeg or is_eeg_list:
                return (chans, "") if return_com else chans
            return (chans, {}, [], "") if return_com else (chans, {}, [])
        initial, edits = result
        options.extend(edits)
    command = _history_command(options, initial)
    if initial:
        options.insert(0, (initial[0], initial[1]))
    placeholder = initial is not None
    if is_eeg_list:
        outputs = [_apply_chanedit(dataset, options, is_eeg=True, placeholder=placeholder)[0] for dataset in chans]
        return (outputs, command) if return_com else outputs
    output, chaninfo, urchans = _apply_chanedit(chans, options, is_eeg=is_eeg, placeholder=placeholder)
    if is_eeg:
        return (output, command) if return_com else output
    return (output, chaninfo, urchans, command) if return_com else (output, chaninfo, urchans)


def pop_chanedit_dialog_spec(EEG: dict[str, Any], *, renderer: Any | None = None) -> DialogSpec:
    """Return the EEGLAB-like ``pop_chanedit`` dialog spec."""
    chanlocs = deepcopy(chanlocs_as_list(EEG.get("chanlocs")))
    chanlocs.extend(
        {**loc, "datachan": 0} for loc in deepcopy(chanlocs_as_list(EEG.get("chaninfo", {}).get("nodatchans", [])))
    )
    current = chanlocs[0] if chanlocs else {}
    field_rows = [
        ('Channel label ("label")', "labels", "Opt. head center"),
        ('Polar angle ("theta")', "theta", "Rotate axis"),
        ('Polar radius ("radius")', "radius", "Transform axes"),
        ('Cartesian X ("X")', "X", ""),
        ('Cartesian Y ("Y")', "Y", "xyz -> polar & sph."),
        ('Cartesian Z ("Z")', "Z", "sph. -> polar & xyz"),
        ('Spherical horiz. angle ("sph_theta")', "sph_theta", "polar -> sph. & xyz"),
        ('Spherical azimuth angle ("sph_phi")', "sph_phi", ""),
        ('Spherical radius ("sph_radius")', "sph_radius", "Set head radius"),
        ("Channel type", "type", "Set channel types"),
        ("Reference", "ref", "Set reference"),
        ("Index in backup 'urchanlocs' structure", "urchan", ""),
        ("Channel in data array (set=yes)", "datachan", ""),
    ]
    field_displays = [_channel_field_displays(chan, field_rows) for chan in chanlocs]
    state = {
        "chanlocs": chanlocs,
        "chaninfo": deepcopy(EEG.get("chaninfo", {})),
        "urchans": chanlocs_as_list(EEG.get("urchanlocs")),
        "commands": [],
        "displays": field_displays,
        "field_rows": field_rows,
        "navigation": [],
        "windows": [],
    }
    state["chaninfo"].pop("nodatchans", None)
    nav_base = {
        "channel_tag": "channel",
        "max_index": len(chanlocs),
        "field_displays": field_displays,
    }

    def _nav(tag: str, delta: int) -> CallbackSpec | None:
        params = {**nav_base, "delta": delta, "source": tag, "state": state}
        state["navigation"].append(params)
        return CallbackSpec("navigate_channel", params=params)

    channel_callback = _nav("channel", 0)

    controls: list[ControlSpec] = [ControlSpec('text', 'Channel information ("field_name"):', font_weight="bold")]
    geometry: list[tuple[float, ...]] = [(1,)]
    for label, field, button_label in field_rows:
        value = current.get(field, "")
        if field == "urchan" and "urchans" not in current:
            value = ""
        elif field == "datachan":
            value = _is_data_location(current)
        else:
            value = _display_channel_value(current, field)
        controls.extend(
            [
                ControlSpec("text", label),
                _channel_value_control(field, value),
                ControlSpec("spacer"),
                _channel_side_button(button_label),
            ]
        )
        geometry.append((2, 0.35, 0.5, 1) if field == "datachan" else (1.5, 1, 0.2, 1))
    controls.extend(
        [
            ControlSpec("spacer"),
            ControlSpec("pushbutton", "Delete chan", tag="delete_button"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("text", f"Channel number (of {len(chanlocs)})", tag="chaneditscantitle", font_weight="bold"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("pushbutton", "Insert chan", tag="insert_button"),
            ControlSpec("pushbutton", "<<", tag="back10", callback=_nav("back10", -10)),
            ControlSpec("pushbutton", "<", tag="back1", callback=_nav("back1", -1)),
            ControlSpec("edit", tag="channel", value="1", callback=channel_callback),
            ControlSpec("pushbutton", ">", tag="next1", callback=_nav("next1", 1)),
            ControlSpec("pushbutton", ">>", tag="next10", callback=_nav("next10", 10)),
            ControlSpec("pushbutton", "Append chan", tag="append_button"),
            ControlSpec("spacer"),
            ControlSpec("pushbutton", "Plot 2-D", tag="plot2d"),
            ControlSpec("text", "Plot radius (0.2-1, []=auto)"),
            ControlSpec("edit", tag="plotrad", value=_display_value(EEG.get("chaninfo", {}).get("plotrad", ""))),
            ControlSpec(
                "popupmenu",
                "Nose along +X|Nose along -X|Nose along +Y|Nose along -Y",
                tag="nosedir",
                value=_nosedir_index(EEG.get("chaninfo", {}).get("nosedir", "+X")),
            ),
            ControlSpec("pushbutton", "Plot 3-D (xyz)", tag="plot3d"),
            ControlSpec("spacer"),
            ControlSpec("pushbutton", "Read locations", tag="load"),
            ControlSpec("pushbutton", "Read locs help", tag="readhelp"),
            ControlSpec("pushbutton", "Look up locs", tag="lookup"),
            ControlSpec("pushbutton", "Save (as .ced)", tag="save"),
            ControlSpec("pushbutton", "Save (other types)", tag="saveothers"),
            ControlSpec("checkbox", "Overwrite Original Channels", tag="rplurchan", value=False),
        ]
    )
    geometry.extend(
        [
            (1,),
            (1.15, 0.5, 0.6, 1.9, 0.4, 0.4, 1.15),
            (1.15, 0.7, 0.7, 1, 0.7, 0.7, 1.15),
            (1,),
            (0.9, 1.3, 0.6, 1.1, 0.9),
            (1,),
            (1, 1, 1, 1, 1),
            (1,),
        ]
    )
    controls = [
        replace(
            control,
            callback=CallbackSpec(
                "run_dialog_action",
                params={
                    "button": control.tag,
                    "function": "pop_chanedit",
                    "state": state,
                    "index_tag": "channel",
                    "action": partial(_run_chanedit_action, control.tag, state, renderer=renderer),
                },
            ),
        )
        if control.style == "pushbutton" and control.callback is None
        else control
        for control in controls
    ]
    return DialogSpec(
        title="Edit channel info -- pop_chanedit()",
        function_name="pop_chanedit",
        eeglab_source="functions/popfunc/pop_chanedit.m",
        layout="supergui",
        help_text="pophelp('pop_chanedit')",
        geometry=tuple(geometry),
        controls=tuple(controls),
        validate=partial(_confirm_location_count, state, _data_channel_count(EEG) if "data" in EEG else 0),
    )


def _data_channel_count(eeg: Mapping[str, Any]) -> int:
    # data kept on disk are a file name (pop_loadset loadmode="info"): pop_chanedit.m line 236 reads EEG.nbchan
    shape = getattr(eeg["data"], "shape", ())
    return int(shape[0]) if shape else int(eeg.get("nbchan") or 0)


def _confirm_location_count(state: dict, nchansori: int, values: Mapping[str, Any]) -> bool:
    """Ask before Ok closes a window whose edits will be ignored; False keeps it open."""
    edited = {**state, "commands": []}
    _store_form_edits(edited, values)
    if not nchansori:
        return True
    count = sum(_is_data_location(loc) for loc in edited["chanlocs"])
    if count == nchansori:
        return True
    # pop_chanedit.m lines 485-497 ('return') and popask, lines 1140-1146
    question = (
        f"The number of data channels ({count}) not including fiducials does not\n"
        f"correspond to the initial number of channels ({nchansori}), so for consistency purposes\n"
        "new channel information will be ignored if this function was called from EEGLAB\n"
        'If you have added a reference channel manually, check the "Data channel" checkbox is off'
    )
    return questdlg2(question, "Confirmation", "Cancel", "Yes", "Yes") == "Yes"


def _run_gui(
    EEG: dict[str, Any], *, renderer: Any | None = None
) -> tuple[list[Any] | None, list[tuple[str, Any]]] | None:
    empty = not chanlocs_as_list(EEG.get("chanlocs"))
    if empty:
        EEG = {**EEG, "chanlocs": [{"labels": "E1"}]}
    initial = [] if empty else None
    spec = pop_chanedit_dialog_spec(EEG, renderer=renderer)
    state = next(control.callback.params["state"] for control in spec.controls if control.callback is not None)
    locs = state["chanlocs"]
    if all(_is_blank(loc.get("theta")) for loc in locs) and (
        empty or (any(loc.get("labels") for loc in locs) and all(_is_blank(loc.get("X")) for loc in locs))
    ):
        commands = _prompt_chanedit_action("lookup", renderer, locs, import_file=empty)
        if commands:
            _apply_editor_commands(state, commands)
            spec = pop_chanedit_dialog_spec(
                {**EEG, "chanlocs": state["chanlocs"], "chaninfo": state["chaninfo"]}, renderer=renderer
            )
            state = next(control.callback.params["state"] for control in spec.controls if control.callback is not None)
            if empty:
                initial = list(commands[0])
            else:
                state["commands"].extend(commands)
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    _store_form_edits(state, result)
    if (initial or state["commands"]) and result.get("rplurchan"):
        state["commands"].append(("rplurchanloc", 1))
    return initial, state["commands"]


def _store_form_edits(state: dict, values: Mapping[str, Any]) -> int:
    locs = state["chanlocs"]
    try:
        number = float(values.get("channel") or 1)
        channel = int(number)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(
            "pop_chanedit: channel number must be an integer. Enter a channel number and press Enter."
        ) from exc
    if number != channel or (locs and not 1 <= channel <= len(locs)):
        raise ValueError(
            f"pop_chanedit: channel number {channel} is outside 1 to {len(locs)}. Enter a number in that range."
        )
    commands = []
    for index, current in enumerate(locs, start=1):
        source = values if index == channel else state["displays"][index - 1]
        for field in _CHANNEL_FIELDS:
            if field == "ref":
                continue
            text = str(source.get(f"field_{field}") or "").strip()
            if text != _display_channel_value(current, field).strip():
                value = _validated_field_value(field, _parse_field_value(text))
                commands.append(("changefield", [index, field, value]))
        datachan = bool(source.get("field_datachan"))
        if datachan != _is_data_location(current):
            commands.append(("changefield", [index, "datachan", int(datachan)]))
    plotrad = str(values.get("plotrad") or "").strip()
    if plotrad != _display_value(state["chaninfo"].get("plotrad", "")):
        radius = [] if plotrad in {"", "[]"} else _validated_field_value("radius", plotrad)
        if not _is_blank(radius) and not 0.2 <= radius <= 1:
            raise ValueError(
                "pop_chanedit: plot radius must be in 0.2..1. Enter a radius in that range or [] for automatic."
            )
        commands.append(("plotrad", radius))
    direction = ["+X", "-X", "+Y", "-Y"][int(values.get("nosedir", 1)) - 1]
    if direction != state["chaninfo"].get("nosedir", "+X"):
        commands.append(("nosedir", direction))
    _apply_editor_commands(state, commands)
    return channel


def _apply_editor_commands(state: dict, commands: list[tuple[str, Any]]) -> None:
    locs, info, urchans = _edit_locations(
        deepcopy(state["chanlocs"]),
        deepcopy(state["chaninfo"]),
        deepcopy(state["urchans"]),
        commands,
    )
    state.update(chanlocs=locs, chaninfo=info, urchans=urchans)
    state["commands"].extend(commands)


def _run_chanedit_action(tag, state, values, update, *, renderer=None):
    channel = _store_form_edits(state, values)
    commands = []
    conversions = {
        "button_xyz_->_polar_&_sph.": "cart2all",
        "button_sph._->_polar_&_xyz": "sph2all",
        "button_polar_->_sph._&_xyz": "topo2all",
    }
    if tag in conversions:
        commands = [("convert", conversions[tag])]
    elif tag in {"delete_button", "insert_button", "append_button"}:
        operation = tag.removesuffix("_button")
        commands = [(operation, channel if operation == "delete" else [channel])]
    elif tag in {"plot2d", "plot3d"}:
        _plot_locations(state["chanlocs"], tag, state["chaninfo"])
    elif tag == "readhelp":
        state["windows"].append(pophelp("pop_readlocs"))
    else:
        commands = _prompt_chanedit_action(tag, renderer, state["chanlocs"])
    try:
        _apply_editor_commands(state, commands)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"pop_chanedit: {exc} Check the channel locations and the values entered for this action."
        ) from exc
    locs = state["chanlocs"]
    state["displays"][:] = [_channel_field_displays(loc, state["field_rows"]) for loc in locs]
    for params in state["navigation"]:
        params["max_index"] = len(locs)
    channel = min(channel, len(locs)) if locs else 1
    display = _channel_field_displays(locs[channel - 1] if locs else {}, state["field_rows"])
    update(
        {
            **display,
            "channel": str(channel),
            "chaneditscantitle": f"Channel number (of {len(locs)})",
            "plotrad": _display_value(state["chaninfo"].get("plotrad", "")),
        }
    )


def _lookup_templates() -> list[tuple[str, str]]:
    from importlib.resources import files

    root = files("eegprep")
    templates = [
        (
            "use BESA file for 4-shell dipfit spherical model",
            str(root.joinpath("resources/dipfit/standard_BESA/standard-10-5-cap385.elp")),
        ),
        (
            "use MNI coordinate file for BEM dipfit model",
            str(root.joinpath("resources/dipfit/standard_BEM/elec/standard_1005.elc")),
        ),
        (
            "use BESA file and look up EOG channels",
            str(root.joinpath("resources/montages/Standard-10-5-Cap385_witheog.elp")),
        ),
    ]
    montage_dir = root.joinpath("resources/montages")
    for path in sorted(montage_dir.iterdir(), key=lambda item: item.name.lower()):
        if (
            path.name.lower().endswith((".locs", ".elp", ".sfp", ".elc"))
            and path.name != "Standard-10-5-Cap385_witheog.elp"
        ):
            templates.append((f"EEGLAB {path.name}", str(path)))
    return templates


def _read_format_dialog_spec() -> DialogSpec:
    return DialogSpec(
        title="Channel locations: load -- pop_chanedit()",
        function_name="chanedit_load",
        eeglab_source="functions/popfunc/pop_chanedit.m",
        layout="supergui",
        geometry=((1, 1, 1), (1,)),
        geomvert=(1, 8),
        controls=(
            ControlSpec("text", "File format:"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec(
                "listbox", "|".join(("autodetect", *READ_FORMAT_TYPESTRINGS.values())), tag="filetype", value=1
            ),
        ),
        help_text="pophelp('pop_readlocs')",
        known_differences=(
            "The list omits unsupported asc and dat formats.",
            "EEGPrep keeps the load dialog title. EEGLAB leaves it blank.",
            "Help opens pop_readlocs instead of readlocs.",
        ),
    )


def _prompt_read_locations(renderer):
    try:
        from PySide6 import QtWidgets
    except ImportError as exc:
        raise RuntimeError("The file chooser requires PySide6. Install eegprep[gui].") from exc

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    filename = choose_path(
        QtWidgets, QtWidgets.QApplication.activeWindow(), "Load a channel location file", "", "All files (*)"
    )
    if not filename:
        return []
    result = inputgui(_read_format_dialog_spec(), renderer=renderer)
    if result is None:
        return []
    types = ("autodetect", *READ_FORMAT_TYPESTRINGS)
    return [("load", [filename, "filetype", types[int(result["filetype"]) - 1]])]


def _prompt_chanedit_action(tag, renderer, chanlocs, *, import_file=False):
    if tag == "load":
        return _prompt_read_locations(renderer)
    file_actions = {"lookup", "save", "saveothers"}
    if tag == "lookup":
        templates = _lookup_templates()
        descriptions = "|".join(description for description, _path in templates)
        paths = [path for _description, path in templates]
        if import_file:
            message = (
                'There are no channel locations. To load a location file, click "..."\n'
                "and select a file, then click OK. To open the editor without a file,\n"
                "leave the field blank and click OK, or click Cancel."
            )
        elif all(_is_blank(loc.get("theta")) for loc in chanlocs):
            message = (
                "Only channel labels are present currently, but some of these labels have known\n"
                "positions. Do you want to look up coordinates for these channels using the electrode\n"
                "file below? If you have a channel location file for this dataset, press cancel, then\n"
                'use button "Read location" in the following gui. If you do not know, just press OK.'
            )
        else:
            message = (
                "Some channel labels may have known locations.\n"
                "Do you want to look up coordinates for these channels using the electrode\n"
                "file below? If you do not know, press OK."
            )
        controls = [
            ControlSpec("text", message),
            ControlSpec(
                "popupmenu",
                descriptions,
                tag="template",
                value=2,
                callback=CallbackSpec(
                    "choice_text", params={"source": "template", "target": "filename", "texts": paths}
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("edit", tag="filename", value="" if import_file else paths[1]),
            ControlSpec(
                "pushbutton",
                "...",
                tag="browse",
                callback=CallbackSpec(
                    "select_file",
                    params={
                        "button": "browse",
                        "target": "filename",
                        "mode": "open",
                        "filter": "Channel locations (*.loc *.locs *.ced *.elp *.elc *.sfp *.xyz *.sph);;All files (*)",
                    },
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "Import file instead and erase all channels", tag="import_file", value=import_file),
            ControlSpec("spacer"),
        ]
        result = inputgui(
            DialogSpec(
                title="Look up channel locations?",
                layout="supergui",
                function_name="chanedit_lookup",
                eeglab_source="functions/popfunc/pop_chanedit.m",
                controls=tuple(controls),
                geometry=((1,), (1, 0.3), (1, 0.3), (1,), (1,), (1,)),
                geomvert=(3, 1, 1, 1, 1, 1),
                help_text="pophelp('pop_chanedit')",
            ),
            renderer=renderer,
        )
        if result is None:
            return []
        filename = str(result.get("filename", "")).strip()
        return [("load" if result.get("import_file") else "lookup", filename)] if filename else []
    if tag in file_actions:
        default = (
            str(files("eegprep").joinpath("resources/montages/standard-10-5-342ch.locs")) if tag == "lookup" else ""
        )
        rows = [("Location file", "filename", default)]
        if tag == "saveothers":
            rows.append(("File type (loc, sph, sfp, xyz, besa, chanedit)", "filetype", "loc"))
    else:
        rows = {
            "button_opt._head_center": [("Head center [X Y Z] ([] = optimize)", "center", "[]")],
            "button_rotate_axis": [
                ("X/Y value", "value", "0"),
                ("Axis (X or Y)", "axis", "X"),
                ("Channel labels (space separated)", "labels", ""),
            ],
            "button_transform_axes": [("Enter transform (e.g. TMP=X; X=-Y; Y=TMP)", "transform", "")],
            "button_set_head_radius": [("New head radius (location units)", "radius", "85")],
            "button_set_channel_types": [("Channel indices", "indices", ""), ("Type (e.g. EEG)", "text", "")],
            "button_set_reference": [("Channel indices", "indices", ""), ("Reference (e.g. Cz)", "text", "")],
        }[tag]
    controls = []
    geometry = []
    for label, field, default in rows:
        controls.extend([ControlSpec("text", label), ControlSpec("edit", tag=field, value=default)])
        geometry.append((1.6, 1))
    if tag in file_actions:
        controls.append(
            ControlSpec(
                "pushbutton",
                "Browse",
                tag="browse",
                callback=CallbackSpec(
                    "select_file",
                    params={
                        "button": "browse",
                        "target": "filename",
                        "mode": "save" if tag.startswith("save") else "open",
                        "filter": "Channel locations (*.loc *.locs *.ced *.elp *.elc *.sfp *.xyz *.sph);;All files (*)",
                    },
                ),
            )
        )
        geometry.append((1,))
    result = inputgui(
        DialogSpec(
            title=f"Channel locations: {tag.removeprefix('button_').replace('_', ' ')} -- pop_chanedit()",
            function_name=f"chanedit_{tag}",
            eeglab_source="functions/popfunc/pop_chanedit.m",
            controls=tuple(controls),
            geometry=tuple(geometry),
            help_text="pophelp('pop_chanedit')",
        ),
        renderer=renderer,
    )
    if result is None:
        return []
    if tag in file_actions:
        filename = str(result.get("filename", "")).strip()
        if not filename:
            return []
        if tag == "saveothers":
            filetype = str(result["filetype"]).strip().lower()
            if filetype not in {"loc", "sph", "sfp", "xyz", "besa", "chanedit"}:
                raise ValueError(
                    "pop_chanedit: unsupported output file type. Choose loc, sph, sfp, xyz, besa or chanedit."
                )
            return [(tag, [filename, "filetype", filetype])]
        return [(tag, filename)]
    if tag == "button_opt._head_center":
        center = parse_numeric_sequence(result["center"], dtype=float)
        if len(center) not in {0, 3}:
            raise ValueError("pop_chanedit: head center needs three numbers. Enter [X Y Z] or [] to optimize.")
        return [("convert", ["chancenter", center])]
    if tag == "button_rotate_axis":
        return [
            (
                "forcelocs",
                [
                    _validated_field_value("X", result["value"]),
                    str(result["axis"]).lower(),
                    *str(result["labels"]).split(),
                ],
            )
        ]
    if tag == "button_transform_axes":
        return [("transform", result["transform"])]
    if tag == "button_set_head_radius":
        return [("headrad", _validated_field_value("sph_radius", result["radius"]))]
    indices = parse_numeric_sequence(result["indices"], dtype=float)
    key = "settype" if tag == "button_set_channel_types" else "setref"
    return [(key, [indices, result["text"]])]


def _plot_locations(locs, kind, info):
    located = [loc for loc in locs if all(not _is_blank(loc.get(axis)) for axis in "XYZ")]
    if not located:
        raise ValueError(
            "pop_chanedit: no Cartesian channel locations are available. Read, look up or convert locations first."
        )
    if kind == "plot2d":
        figure, axes = plt.subplots()
        topoplot([], located, electrodes="labelpoint", axes=axes)
        radius = info.get("plotrad")
        if not _is_blank(radius):
            axes.set_xlim(-float(radius) * 1.2, float(radius) * 1.2)
            axes.set_ylim(-float(radius) * 1.2, float(radius) * 1.3)
    else:
        figure = plt.figure()
        axes = figure.add_subplot(projection="3d")
        xyz = np.array([[loc[axis] for axis in "XYZ"] for loc in located])
        axes.scatter(*xyz.T)
        for loc, (x, y, z) in zip(located, xyz):
            axes.text(x, y, z, str(loc.get("labels", "")))
        axes.set(xlabel="X", ylabel="Y", zlabel="Z", title="Channel locations")
        axes.set_box_aspect((1, 1, 1))
    show_figures(figure)


def _transform_locations(locs, expression):
    try:
        tree = ast.parse(expression.strip(), mode="exec")
        allowed = (
            ast.Module,
            ast.Assign,
            ast.Name,
            ast.Load,
            ast.Store,
            ast.Constant,
            ast.BinOp,
            ast.UnaryOp,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Pow,
            ast.USub,
            ast.UAdd,
        )
        for node in ast.walk(tree):
            if not isinstance(node, allowed):
                raise ValueError("unsupported expression")
            if isinstance(node, ast.Constant):
                if type(node.value) not in (int, float):
                    raise ValueError("constants must be numeric")
                if isinstance(node.value, int) and abs(node.value) > _MAX_EXACT_INTEGER:
                    raise ValueError("integer constant exceeds the exact float range")
                node.value = float(node.value)
                if not np.isfinite(node.value):
                    raise ValueError("constants must be finite")
            if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                exponent = ast.literal_eval(node.right)
                if type(exponent) not in (int, float) or abs(exponent) > _MAX_POWER_EXPONENT:
                    raise ValueError(f"power exponents must be numeric constants within +/-{_MAX_POWER_EXPONENT}")
        coordinates = {
            field: np.array([np.nan if _is_blank(loc.get(field)) else loc[field] for loc in locs], dtype=float)
            for field in _LOCATION_FIELDS
        }
        # pop_chanedit.m 'transform' (sccn/eeglab c5dfac635): a channel that stores no sph_radius uses the
        # default head radius. EEGLAB skips a channel that has no X or no theta at this step (readlocs.m
        # lines 700-702) and then writes theta and radius of the channels after it one row off (lines
        # 624-633). Here every channel that has a coordinate is transformed, in its own row.
        located = ~np.all([np.isnan(values) for values in coordinates.values()], axis=0)
        coordinates["sph_radius"][located & np.isnan(coordinates["sph_radius"])] = _DEFAULT_HEAD_RADIUS
        exec(compile(tree, "<channel transform>", "exec"), {"__builtins__": {}}, coordinates)
        assigned = [target.id for statement in tree.body for target in statement.targets]
        changed = [field for field in assigned if field in _LOCATION_FIELDS]
        if not changed:
            raise ValueError("no coordinate field was assigned")
        for field in changed:
            values = np.broadcast_to(coordinates[field], (len(locs),))
            for loc, value, has_location in zip(locs, values, located):
                if has_location and not (np.isnan(value) and _is_blank(loc.get(field))):
                    loc[field] = _validated_field_value(field, value)
        # pop_chanedit.m lines 635-642: the conversions follow the text of the transform.
        modes = ["cart2all"] if any(axis in expression for axis in "XYZ") else []
        if "sph_theta" in expression:
            modes.append("sph2all")
        elif "theta" in expression:
            modes.append("topo2all")
        if "sph_phi" in expression:
            modes.append("sph2all")
        if "sph_radius" in expression:
            modes.append("sph2all")
        elif "radius" in expression:
            modes.append("topo2all")
        for mode in modes:
            locs = convertlocs(locs, mode)
        return locs
    except (SyntaxError, ValueError, TypeError, NameError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(
            "pop_chanedit: invalid coordinate transform. Use numeric assignments such as X=-Y or TMP=X; X=-Y; Y=TMP."
        ) from exc


def _channel_value_control(field: str, value: Any) -> ControlSpec:
    if field == "datachan":
        return ControlSpec("checkbox", tag="field_datachan", value=bool(value), fit_width=False)
    return ControlSpec(
        "edit", tag=f"field_{field}", value=_display_value(value), display_as_text=field in {"ref", "urchan"}
    )


def _channel_field_displays(chan: dict[str, Any], field_rows: list[tuple[str, str, str]]) -> dict[str, Any]:
    values: dict[str, Any] = {}
    for _label, field, _button_label in field_rows:
        if field == "datachan":
            values["field_datachan"] = _is_data_location(chan)
        else:
            values[f"field_{field}"] = _display_channel_value(chan, field)
    return values


def _display_channel_value(chan: dict[str, Any], field: str) -> str:
    if field == "urchan":
        # urchan is 0-based in memory (pop_loadset.py) and 1-based in EEGLAB's window
        urchan = chan.get("urchan", "")
        return _display_value(urchan + 1 if isinstance(urchan, (int, float, np.integer, np.floating)) else urchan)
    if field not in {"theta", "radius", "sph_theta", "sph_phi", "sph_radius"} or _is_blank(chan.get(field)):
        return _display_value(chan.get(field, ""))
    converted = dict(chan)
    if all(not _is_blank(converted.get(item)) for item in ("X", "Y", "Z")):
        _cart_to_all(converted)
    return _display_value(converted.get(field, chan.get(field, "")))


def _channel_side_button(label: str) -> ControlSpec:
    if not label:
        return ControlSpec("spacer")
    return ControlSpec("pushbutton", label, tag=f"button_{label.lower().replace(' ', '_')}")


def _nosedir_index(value: Any) -> int:
    choices = ["+X", "-X", "+Y", "-Y"]
    try:
        return choices.index(str(value)) + 1
    except ValueError:
        return 1


def _is_data_location(loc: dict[str, Any]) -> bool:
    if "datachan" in loc:
        return bool(loc["datachan"])
    return str(loc.get("type", "")).strip().lower() not in _NO_DATA_TYPES


def _apply_chanedit(
    chans: dict[str, Any] | list[dict[str, Any]],
    options: list[tuple[str, Any]],
    *,
    is_eeg: bool,
    placeholder: bool,
) -> tuple[Any, dict[str, Any], list[dict[str, Any]]]:
    eeg = deepcopy(chans) if is_eeg and isinstance(chans, dict) else None
    chanlocs = deepcopy(chanlocs_as_list(eeg.get("chanlocs") if eeg is not None else chans))
    if placeholder and not chanlocs:
        chanlocs = [{"labels": "E1"}]
    chaninfo = deepcopy(eeg.get("chaninfo", {})) if eeg is not None else {}
    urchans = chanlocs_as_list(eeg.get("urchanlocs")) if eeg is not None else []

    chanlocs.extend({**loc, "datachan": 0} for loc in chanlocs_as_list(chaninfo.pop("nodatchans", [])))
    chanlocs, chaninfo, urchans = _edit_locations(chanlocs, chaninfo, urchans, options, location_list=eeg is None)
    if eeg is None:
        # EEGLAB rotates datasets only. A list keeps its requested nose direction.
        nosedir = chaninfo.pop("nosedir", "+X")
        data_locs, chaninfo, _ = eeg_checkchanlocs(chanlocs, chaninfo)
        chaninfo["nosedir"] = nosedir
        return data_locs, chaninfo, urchans
    data_locs = [loc for loc in chanlocs if _is_data_location(loc)]
    chaninfo["nodatchans"] = [loc for loc in chanlocs if not _is_data_location(loc)]
    if "data" in eeg and len(data_locs) != _data_channel_count(eeg):
        # pop_chanedit.m lines 1110-1111: the edits are ignored and the dataset is returned as it came
        logger.warning("Channel structure size not consistent with the data so changes will be ignored")
        logger.warning("Use the function pop_select(EEG, 'nochannel', [x]); if you wish the remove data channels")
        return chans, eeg.get("chaninfo", {}), chanlocs_as_list(eeg.get("urchanlocs"))
    chanlocs = data_locs
    eeg["chanlocs"] = chanlocs
    eeg["urchanlocs"] = urchans
    eeg["chaninfo"] = chaninfo
    eeg["nbchan"] = len(chanlocs)
    eeg["saved"] = "no"
    return eeg_checkset(eeg), chaninfo, urchans


def _mark_data_channels(chanlocs):
    # pop_chanedit.m establishes membership before type edits, including after a load.
    for loc in chanlocs:
        loc.setdefault("datachan", _is_data_location(loc))


def _edit_locations(chanlocs, chaninfo, urchans, options, *, location_list=False):
    if location_list:
        _mark_data_channels(chanlocs)
    for key, value in options:
        if key == "changefield":
            for item in _as_command_list(value):
                _change_field(chanlocs, item)
        elif key in {"insert", "append"}:
            index, new_chan = _new_channel_args(value)
            new_chan.setdefault("datachan", False)
            chanlocs.insert(index - (0 if key == "append" else 1), new_chan)
        elif key == "delete":
            for index in sorted(_indices(value, len(chanlocs)), reverse=True):
                chanlocs.pop(index)
        elif key == "changechan":
            _change_channel(chanlocs, value)
        elif key == "convert":
            _convert_locations(chanlocs, value)
        elif key == "load":
            chanlocs = _read_chanloc_file(value)
            if location_list:
                _mark_data_channels(chanlocs)
        elif key == "lookup":
            value = _resolve_lookup_alias(value)
            chanlocs, nose = _lookup_chanlocs(chanlocs, value)
            chaninfo["filename"] = str(_channel_location_path(value))
            chaninfo.update(nose)
        elif key == "save":
            _write_chanloc_file(value, chanlocs)
        elif key == "saveothers":
            writelocs(chanlocs, value[0], *value[1:])
        elif key == "headrad":
            radius = _validated_field_value("sph_radius", value)
            if not radius or radius < 0:
                raise ValueError(
                    "pop_chanedit: head radius must be positive. Enter the radius in the location file's units."
                )
            chanlocs = convertlocs(chanlocs, "cart2all")
            radii = [float(chan["sph_radius"]) for chan in chanlocs if not _is_blank(chan.get("sph_radius"))]
            if not radii or np.mean(radii) <= 0:
                raise ValueError(
                    "pop_chanedit: no nonzero channel radius exists. Read or look up channel locations first."
                )
            for chan in chanlocs:
                if not _is_blank(chan.get("sph_radius")):
                    chan["sph_radius"] *= radius / np.mean(radii)
            chanlocs = convertlocs(chanlocs, "sph2all")
        elif key == "forcelocs":
            chanlocs = forcelocs(chanlocs, value)
        elif key == "transform":
            chanlocs = _transform_locations(chanlocs, str(value))
        elif key == "shrink":
            if chanlocs:
                chanlocs[0]["shrink"] = float(value)
        elif key == "settype":
            indices, chan_type = _index_value_args(value, len(chanlocs))
            for index in indices:
                chanlocs[index]["type"] = chan_type
        elif key == "setref":
            indices, ref = _index_value_args(value, len(chanlocs))
            for index in indices:
                chanlocs[index]["ref"] = ref
        elif key in {"plotrad", "nosedir"}:
            chaninfo[key] = value
        elif key == "rplurchanloc":
            if value is True or value == 1 or value == "on":
                urchans = _backup_data_locations(chanlocs, chaninfo)
        else:
            raise ValueError(f"Unsupported pop_chanedit option: {key}")

    return chanlocs, chaninfo, urchans


def _backup_data_locations(chanlocs, chaninfo):
    # eeg_checkchanlocs.m rotates datasets only, not lists of locations.
    info = {key: value for key, value in chaninfo.items() if key != "nosedir"}
    # eeg_checkchanlocs.m chooses one conversion for the entire montage.
    if any(
        (not _is_blank(loc.get("X")) and (_is_blank(loc.get("theta")) or _is_blank(loc.get("sph_theta"))))
        or (not _is_blank(loc.get("sph_theta")) and _is_blank(loc.get("theta")))
        for loc in chanlocs
    ):
        chanlocs = convertlocs(chanlocs, "auto")
    has_urchan = any("urchan" in loc for loc in chanlocs)
    backup, _, _ = eeg_checkchanlocs(chanlocs, info)
    for loc in backup:
        if not has_urchan:
            del loc["urchan"]
        elif loc["urchan"] is None:
            loc["urchan"] = np.array([])
        # pop_saveset would write missing coordinates as the text "None".
        loc.update({field: np.array([]) for field in _LOCATION_FIELDS if loc[field] is None})
    return backup


def _change_field(chanlocs: list[dict[str, Any]], item: Any) -> None:
    if not isinstance(item, (list, tuple)) or len(item) != 3:
        raise ValueError("changefield requires [channel, field, value]")
    index = _single_index(item[0], len(chanlocs))
    field = str(item[1])
    value = _validated_field_value(field, item[2])
    if field == "urchan" and isinstance(value, (int, float, np.integer, np.floating)):
        # the command carries EEGLAB's 1-based index; memory keeps it 0-based (pop_loadset.py)
        value -= 1
    chanlocs[index][field] = value


def _change_channel(chanlocs: list[dict[str, Any]], value: Any) -> None:
    if not isinstance(value, (list, tuple)) or len(value) < 2:
        raise ValueError("changechan requires [channel, label, ...]")
    index = _single_index(value[0], len(chanlocs))
    for field, item in zip(_CHANNEL_FIELDS, value[1:]):
        chanlocs[index][field] = _validated_field_value(field, item)


def _validated_field_value(field: str, value: Any) -> Any:
    if field not in _LOCATION_FIELDS:
        return value
    if _is_blank(value) or (isinstance(value, str) and value.strip() == "[]"):
        return ""
    try:
        number = float(value)
    except (ValueError, TypeError):
        number = np.nan
    if not np.isfinite(number):
        raise ValueError(f"pop_chanedit: {field} must be numeric and finite. Enter a number or leave the field blank.")
    return number


def _new_channel_args(value: Any) -> tuple[int, dict[str, Any]]:
    if isinstance(value, dict):
        index = int(value.get("index", 1))
        chan = {key: item for key, item in value.items() if key != "index"}
        return index, chan
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("insert/append requires an index")
    index = int(value[0])
    if len(value) == 2 and isinstance(value[1], dict):
        return index, dict(value[1])
    chan: dict[str, Any] = {}
    rest = list(value[1:])
    if rest and isinstance(rest[0], str) and len(rest) % 2 == 0:
        for field, item in zip(rest[0::2], rest[1::2]):
            chan[str(field)] = item
    else:
        for field, item in zip(_CHANNEL_FIELDS, rest):
            chan[field] = item
    return index, chan


def _convert_locations(chanlocs: list[dict[str, Any]], value: Any) -> None:
    mode = _convert_mode(value)
    if mode == "chancenter":
        center = value[1] if isinstance(value, (list, tuple)) and len(value) > 1 else None
        chanlocs[:] = pop_chancenter(chanlocs, center)
    else:
        chanlocs[:] = convertlocs(chanlocs, mode)


def _cart_to_all(chan: dict[str, Any]) -> None:
    x = float(chan.get("X", 0) or 0)
    y = float(chan.get("Y", 0) or 0)
    z = float(chan.get("Z", 0) or 0)
    hypot_xy = float(np.hypot(x, y))
    sph_theta = np.degrees(np.arctan2(y, x))
    sph_phi = np.degrees(np.arctan2(z, hypot_xy))
    sph_radius = float(np.sqrt(x * x + y * y + z * z))
    chan.update(
        {
            "sph_theta": _wrap_degrees(sph_theta),
            "sph_phi": sph_phi,
            "sph_radius": sph_radius,
            "theta": _wrap_degrees(-sph_theta),
            "radius": 0.5 - sph_phi / 180.0,
        }
    )


def _read_chanloc_file(value: Any) -> list[dict[str, Any]]:
    if is_cell(value):
        value = cell_items(value)
    if isinstance(value, np.ndarray) and value.dtype.kind in "SU" and value.size == 1:
        value = str(value.reshape(-1)[0])
    if isinstance(value, (list, tuple)):
        path = value[0]
        if isinstance(path, np.ndarray) and path.dtype.kind in "SU" and path.size == 1:
            path = str(path.reshape(-1)[0])
        return readlocs(Path(str(path)), *value[1:])
    return readlocs(Path(str(value)))


def _lookup_chanlocs(chanlocs: list[dict[str, Any]], value: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    template = _read_chanloc_file(value)
    lookup_name = str(_channel_location_path(value)).lower()
    nose = {"nosedir": "+X"}
    # pop_chanedit.m lookup (sccn/eeglab#1033): DIPFIT standard_10xx .elc templates have nose +Y and turn to +X.
    if "standard_10" in lookup_name and lookup_name.endswith(".elc"):
        _, info, template = eeg_checkchanlocs(template, {"nosedir": "+Y"})
        nose = {key: info[key] for key in ("nosedir", "originalnosedir") if key in info}
    by_label: dict[str, dict[str, Any]] = {}
    for channel in template:
        label = str(channel.get("labels") or "")
        if label.strip():
            by_label.setdefault(label.casefold(), channel)
    if not any(str(channel.get("labels") or "").casefold() in by_label for channel in chanlocs):
        return deepcopy(chanlocs), nose
    looked_up: list[dict[str, Any]] = []
    for index, channel in enumerate(chanlocs):
        label = str(channel.get("labels") or "")
        output = {
            "labels": label,
            "datachan": _is_data_location(channel),
            "type": channel.get("type", ""),
            # memory keeps urchan 0-based (pop_loadset.py); pop_saveset writes it 1-based
            "urchan": index,
            "ref": "",
        }
        match = by_label.get(label.casefold())
        if match is not None:
            output.update({field: match[field] for field in _LOCATION_FIELDS if field in match})
            if _is_blank(output["type"]) and not _is_blank(match.get("type")):
                output["type"] = match["type"]
        looked_up.append(output)
    return looked_up, nose


def _resolve_lookup_alias(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    template = _DIPFIT_LOOKUP_ALIASES.get(value.lower())
    return str(files("eegprep").joinpath(template)) if template else value


def _channel_location_path(value: Any) -> Path:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    return Path(value)


def _write_chanloc_file(value: Any, chanlocs: list[dict[str, Any]]) -> None:
    writelocs(chanlocs, value, "filetype", "chanedit", "header", "on")


def _indices(value: Any, length: int) -> list[int]:
    if isinstance(value, np.ndarray):
        value = value.ravel().tolist()
    values = value if isinstance(value, (list, tuple)) else [value]
    return [_single_index(item, length) for item in values]


def _single_index(value: Any, length: int) -> int:
    number = float(value)
    if not np.isfinite(number) or not number.is_integer() or not 1 <= number <= length:
        raise ValueError(
            f"pop_chanedit: channel index {value} is outside 1..{length}. Enter a whole channel number in that range."
        )
    index = int(number)
    return index - 1


def _index_value_args(value: Any, length: int) -> tuple[list[int], Any]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ValueError("expected [indices, value]")
    return _indices(value[0], length), value[1]


def _as_command_list(value: Any) -> list[Any]:
    if isinstance(value, list) and value and all(isinstance(item, (list, tuple)) for item in value):
        return value
    return [value]


def _convert_mode(value: Any) -> str:
    if isinstance(value, (list, tuple)) and value:
        value = value[0]
    return str(value).lower().replace("->", "2").replace("xyz", "cart").replace("polar", "topo")


def _parse_field_value(value: str) -> Any:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return value
    return int(numeric) if numeric.is_integer() else numeric


def _display_value(value: Any) -> str:
    if _is_blank(value):
        return ""
    if isinstance(value, (int, float, np.integer, np.floating)):
        return _matlab_num2str(float(value))
    return str(value)


def _is_blank(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, str)) and len(value) == 0:
        return True
    return isinstance(value, np.ndarray) and value.size == 0


def _is_eeg_dataset(value: Any) -> bool:
    return isinstance(value, dict) and "chanlocs" in value


def _is_eeg_dataset_list(value: Any) -> bool:
    return isinstance(value, list) and bool(value) and all(_is_eeg_dataset(item) for item in value)


def _wrap_degrees(value: float) -> float:
    wrapped = (float(value) + 180.0) % 360.0 - 180.0
    if np.isclose(wrapped, -180.0) and value > 0:
        return 180.0
    return wrapped


def _history_command(options: list[tuple[str, Any]], initial: list[Any] | None) -> str:
    pieces = []
    if initial is not None:
        pieces.append(vararg2str([initial or np.array([])]))
    for key, value in options:
        if key == "changefield":
            for item in _as_command_list(value):
                pieces.extend(["'changefield'", "{" + " ".join(format_history_value(part) for part in item) + "}"])
            continue
        pieces.append(format_history_value(key))
        pieces.append(format_history_value(value, cell_for_sequence="any_strings"))
    if not pieces:
        return ""
    assignment = "EEG=" if initial is not None else "EEG = "
    return f"{assignment}pop_chanedit(EEG, {', '.join(pieces)});"


__all__ = ["pop_chanedit", "pop_chanedit_dialog_spec"]
