"""Store EEGLAB-style DIPFIT head-model settings on an EEG dataset."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.plugins.dipfit._utils import (
    STANDARD_TEMPLATES,
    align_channels_to_template,
    apply_template,
    channel_template_filename,
    coordinate_channel_indices,
    copy_eeg,
    dipfit_history,
    lookupchantemplate,
    one_based_indices,
    resolved_coord_transform,
    template_by_name,
    template_form_state,
    _format_coord_transform,
)


def pop_dipfit_settings(
    EEG: dict[str, Any] | None = None,
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
):
    """Configure DIPFIT settings without requiring an EEGLAB runtime.

    EEGPrep stores the same key DIPFIT fields that EEGLAB records on
    ``EEG.dipfit``. ``standardBEM`` loads the packaged MNI boundary-element
    model at fit time. Creating a new BEM system matrix from an MRI remains
    unavailable.
    """
    if EEG is None:
        return (None, "") if return_com else None
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    if gui is None:
        gui = not options
    if gui:
        dialog_eeg = EEG[0] if isinstance(EEG, list) and EEG else EEG
        gui_options = _run_gui(dialog_eeg, renderer=renderer)
        if gui_options is None:
            return (EEG, "") if return_com else EEG
        options.update(gui_options)
    if isinstance(EEG, list):
        out = [_apply_settings(dataset, options) for dataset in EEG]
    else:
        out = _apply_settings(EEG, options)
    command = _history_command(options)
    return (out, command) if return_com else out


def pop_dipfit_settings_dialog_spec(EEG: dict[str, Any]) -> DialogSpec:
    """Return the EEGLAB-like settings dialog spec."""
    raw_dipfit = EEG.get("dipfit")
    dipfit: dict[str, Any] = raw_dipfit if isinstance(raw_dipfit, dict) else {}
    selected_model = _template_index(dipfit)
    template = STANDARD_TEMPLATES[selected_model - 1]
    hdmfile = str(dipfit.get("hdmfile") or template["hdmfile"])
    mrifile = str(dipfit.get("mrifile") or template["mrifile"])
    chanfile = str(dipfit.get("chanfile") or template["chanfile"])
    coordformat = str(dipfit.get("coordformat") or template["coordformat"] or "MNI")
    coord_index = {"spherical": 1, "mni": 2}.get(coordformat.lower(), 4)
    stored_transform = dipfit.get("coord_transform")
    template_states = [
        _dialog_template_state(EEG, item, warp=index == selected_model)
        for index, item in enumerate(STANDARD_TEMPLATES, start=1)
    ]
    if dipfit.get("hdmfile") or (stored_transform is not None and numeric_vector(stored_transform).size):
        coreg_text = _format_coord_transform(
            numeric_vector(stored_transform if stored_transform is not None else [], dtype=float)
        )
        no_coreg = False
    else:
        coreg_text = template_states[selected_model - 1]["coord_transform"]
        no_coreg = bool(template_states[selected_model - 1]["no_coreg"])
    browse_enabled = selected_model == len(STANDARD_TEMPLATES)
    labels = [str(channel.get("labels", "")) for channel in chanlocs_as_list(EEG.get("chanlocs"))]
    return DialogSpec(
        title="Dipole fit settings - pop_dipfit_settings()",
        function_name="pop_dipfit_settings",
        eeglab_source="plugins/dipfit/pop_dipfit_settings.m",
        help_text="pophelp('pop_dipfit_settings')",
        layout="supergui",
        geometry=(
            (1, 2),
            (0.2, 1, 1.3, 0.5, 0.5),
            (0.2, 1, 1.3, 0.9, 0.1),
            (0.2, 1, 1.3, 0.5, 0.5),
            (0.2, 1, 1.3, 0.5, 0.5),
            (1,),
            (1, 1, 0.5, 0.5),
            (1, 1, 0.5, 0.5),
        ),
        controls=(
            ControlSpec("text", "Select a head model", font_weight="bold"),
            ControlSpec(
                "popupmenu",
                "|".join(template["name"] for template in STANDARD_TEMPLATES),
                tag="model",
                value=selected_model,
                callback=CallbackSpec(
                    "dipfit_template",
                    params={"source": "model", "templates": template_states},
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("text", "Output coordinates"),
            ControlSpec(
                "popupmenu",
                "spherical (head radius 85 mm)|MNI|Neuromag (MEG only)|Custom",
                tag="coordformat",
                value=coord_index,
            ),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("text", "Head model file"),
            ControlSpec("edit", tag="hdmfile", value=hdmfile),
            ControlSpec(
                "pushbutton",
                "Browse",
                tag="hdmfile_browse",
                enabled=browse_enabled,
                callback=CallbackSpec("select_file", params={"button": "hdmfile_browse", "target": "hdmfile"}),
            ),
            ControlSpec(
                "pushbutton",
                "Help",
                tag="hdmfile_help",
                callback=CallbackSpec(
                    "show_help", params={"button": "hdmfile_help", "function": "pop_dipfit_settings"}
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("text", "Associated MRI file for plotting"),
            ControlSpec("edit", tag="mrifile", value=mrifile),
            ControlSpec(
                "pushbutton",
                "Browse",
                tag="mrifile_browse",
                enabled=browse_enabled,
                callback=CallbackSpec("select_file", params={"button": "mrifile_browse", "target": "mrifile"}),
            ),
            ControlSpec(
                "pushbutton",
                "Help",
                tag="mrifile_help",
                callback=CallbackSpec(
                    "show_help", params={"button": "mrifile_help", "function": "pop_dipfit_settings"}
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("text", "Associated coord. landmarks if any"),
            ControlSpec("edit", tag="chanfile", value=chanfile),
            ControlSpec(
                "pushbutton",
                "Browse",
                tag="chanfile_browse",
                enabled=browse_enabled,
                callback=CallbackSpec("select_file", params={"button": "chanfile_browse", "target": "chanfile"}),
            ),
            ControlSpec(
                "pushbutton",
                "Help",
                tag="chanfile_help",
                callback=CallbackSpec(
                    "show_help", params={"button": "chanfile_help", "function": "pop_dipfit_settings"}
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("text", "Matrix to align chan. locs. with head model"),
            ControlSpec("edit", tag="coord_transform", value=coreg_text),
            ControlSpec(
                "pushbutton",
                "Co-register",
                tag="coregister",
                font_weight="bold",
                callback=CallbackSpec(
                    "dipfit_coregister",
                    params={
                        "target": "coord_transform",
                        "chanfile": "chanfile",
                        "hdmfile": "hdmfile",
                        "no_coreg": "no_coreg",
                        "chanlocs": chanlocs_as_list(EEG.get("chanlocs")),
                        "chaninfo": EEG.get("chaninfo") if isinstance(EEG.get("chaninfo"), dict) else {},
                    },
                ),
            ),
            ControlSpec("checkbox", "No Co-Reg.", tag="no_coreg", value=no_coreg),
            ControlSpec("text", "Channels to omit from dipole fitting"),
            ControlSpec("edit", tag="chanomit", value=""),
            ControlSpec(
                "pushbutton",
                "...",
                tag="chanomit_button",
                callback=CallbackSpec(
                    "select_channels",
                    params={
                        "button": "chanomit_button",
                        "target": "chanomit",
                        "channels": labels,
                        "return_indices": True,
                    },
                ),
            ),
            ControlSpec("spacer"),
        ),
        known_differences=(
            "EEGPrep keeps the MNI boundary-element model selected when a channel file name contains standard-10-5-cap385, and fills that file's cap385-to-MNI transform. standardBESA fits use the four-shell BESA leadfield.",
            "Changing the head-model menu fills the file fields for the selected template. Browse is enabled for a custom head model. When no channel-file keyword matches, EEGPrep fills the montage warp instead of leaving the matrix blank. Head-model creation from an MRI is not implemented.",
        ),
        validate=_reject_missing_coregistration,
    )


def _run_gui(EEG: dict[str, Any], renderer: Any | None = None) -> dict[str, Any] | None:
    result = inputgui(pop_dipfit_settings_dialog_spec(EEG), renderer=renderer)
    if result is None:
        return None
    model_index = int(result.get("model", 2) or 2)
    template = STANDARD_TEMPLATES[model_index - 1]
    state = template_form_state(template)
    coord_formats = ("Spherical", "MNI", "Neuromag", "")
    try:
        coord_index = int(result.get("coordformat", state["coordformat"]) or state["coordformat"]) - 1
    except (TypeError, ValueError):
        coord_index = int(state["coordformat"]) - 1
    options: dict[str, Any] = {
        "model": template["shortname"],
        "hdmfile": str(result.get("hdmfile") or "").strip() or state["hdmfile"],
        "mrifile": str(result.get("mrifile") or "").strip() or state["mrifile"],
        "chanfile": str(result.get("chanfile") or "").strip() or state["chanfile"],
        "coordformat": coord_formats[coord_index] if 0 <= coord_index < len(coord_formats) else "",
    }
    if result.get("no_coreg", state["no_coreg"]):
        options["coord_transform"] = []
    else:
        transform = str(result.get("coord_transform") or "").strip() or state["coord_transform"]
        if not str(transform).strip():
            raise ValueError(
                "pop_dipfit_settings: INCORRECT SETTINGS. You must co-register your channel locations "
                "with the head model (press Co-register and use Warp montage). "
                "To bypass co-registration, check No Co-Reg."
            )
        options["coord_transform"] = transform
    if str(result.get("chanomit", "")).strip():
        options["chanomit"] = result["chanomit"]
    return options


def _apply_settings(EEG: dict[str, Any], options: dict[str, Any]) -> dict[str, Any]:
    out = copy_eeg(EEG)
    existing = out.get("dipfit")
    dipfit = dict(existing) if isinstance(existing, dict) else {}
    if "model" in options and str(options["model"]).strip():
        template = template_by_name(options["model"])
        apply_template(dipfit, template)
        if "coord_transform" not in options:
            found, transform = lookupchantemplate(channel_template_filename(out), template)
            if found:
                dipfit["coord_transform"] = list(transform)
            else:
                try:
                    _matched, warped = resolved_coord_transform(out, template)
                except (OSError, ValueError) as exc:
                    raise ValueError(
                        "pop_dipfit_settings: co-registration failed, so no transform was stored. "
                        f"{exc}. Pass a 9-value coord_transform, or coord_transform=[] to skip co-registration."
                    ) from exc
                if not warped:
                    raise ValueError(
                        "pop_dipfit_settings: no channel file is set, so the electrodes were not co-registered. "
                        "Pass a 9-value coord_transform, or coord_transform=[] to skip co-registration."
                    )
                dipfit["coord_transform"] = warped
    for key in ("hdmfile", "mrifile", "chanfile", "coordformat"):
        value = options.get(key)
        if value not in (None, ""):
            dipfit[key] = value
    if "coord_transform" in options:
        dipfit["coord_transform"] = _coerce_coord_transform(out, dipfit, options["coord_transform"])
    usable = coordinate_channel_indices(out)
    nbchan = int(out.get("nbchan", len(usable)) or len(usable))
    if "chanomit" in options and str(options.get("chanomit", "")).strip():
        omit = set(one_based_indices(options["chanomit"], limit=nbchan))
        chansel = [index for index in range(1, nbchan + 1) if index not in omit]
    elif "chansel" in options:
        chansel = one_based_indices(options["chansel"], limit=nbchan, default_all=True)
    else:
        chansel = list(range(1, nbchan + 1))
    if "electrodes" in options:
        chansel = one_based_indices(options["electrodes"], limit=nbchan, default_all=True)
    dipfit["chansel"] = [index for index in chansel if index in usable]
    if not dipfit["chansel"]:
        raise ValueError("No channel locations with coordinates remain for DIPFIT")
    out["dipfit"] = dipfit
    return out


def _numeric_list(value: Any) -> list[float]:
    if value is None or str(value).strip() == "":
        return []
    return numeric_vector(value, dtype=float).tolist()


def _index_list(value: Any) -> list[int]:
    if value is None or str(value).strip() == "":
        return []
    return numeric_vector(value, dtype=int).tolist()


def _template_index(dipfit: dict[str, Any]) -> int:
    hdmfile = str(dipfit.get("hdmfile") or "").replace("\\", "/").lower()
    model = str(dipfit.get("model") or "").strip().lower()
    for index, template in enumerate(STANDARD_TEMPLATES, start=1):
        if template["shortname"] and model == template["shortname"].lower():
            return index
        template_file = template["hdmfile"].replace("\\", "/").lower()
        if template_file and hdmfile == template_file:
            return index
    if hdmfile:
        return len(STANDARD_TEMPLATES)
    return 2


def _dialog_template_state(EEG: dict[str, Any], template: dict[str, Any], *, warp: bool) -> dict[str, Any]:
    state = template_form_state(template)
    found, transform = lookupchantemplate(channel_template_filename(EEG), template)
    if found:
        state["coord_transform"] = _format_coord_transform(transform)
        state["no_coreg"] = not bool(transform)
        return state
    state["no_coreg"] = False
    if not warp:
        state["coord_transform"] = ""
        return state
    try:
        transform = align_channels_to_template(EEG, str(template.get("chanfile") or ""))
    except (OSError, ValueError):
        transform = []
    state["coord_transform"] = _format_coord_transform(transform)
    return state


def _reject_missing_coregistration(values: dict[str, Any]) -> None:
    if values.get("no_coreg"):
        return
    if str(values.get("coord_transform") or "").strip():
        return
    raise ValueError(
        "pop_dipfit_settings: INCORRECT SETTINGS. You must co-register your channel locations "
        "with the head model (press Co-register and use Warp montage). "
        "To bypass co-registration, check No Co-Reg."
    )


def _coerce_coord_transform(EEG: dict[str, Any], dipfit: dict[str, Any], value: Any) -> list[float]:
    if isinstance(value, str) and value.strip().lower() in {"warpfiducials", "alignfiducials"}:
        method = "globalrescale" if value.strip().lower() == "alignfiducials" else "traditional"
        return align_channels_to_template(
            EEG,
            str(dipfit.get("chanfile") or ""),
            fiducials_only=True,
            warpmethod=method,
        )
    return _numeric_list(value)


def _history_command(options: dict[str, Any]) -> str:
    ordered: dict[str, Any] = {}
    for key in (
        "model",
        "hdmfile",
        "mrifile",
        "chanfile",
        "coordformat",
        "coord_transform",
        "chanomit",
        "chansel",
        "electrodes",
    ):
        if key in options:
            ordered[key] = (
                _numeric_list(options[key])
                if key == "coord_transform"
                else _index_list(options[key])
                if key in {"chanomit", "chansel", "electrodes"}
                else options[key]
            )
    return dipfit_history("pop_dipfit_settings", **ordered)


__all__ = ["pop_dipfit_settings", "pop_dipfit_settings_dialog_spec"]
