"""GUI wrapper for STUDY measure precompute."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args
from eegprep.functions.popfunc.plot_utils import parse_plot_options_text, python_literal
from eegprep.functions.studyfunc._study_utils import build_python_call, ensure_study
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_precomp import std_precomp


def pop_precomp(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    chanorcomp: Any = "channels",
    *args: Any,
    gui: bool | str | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Precompute STUDY channel or component measures."""
    study, datasets = std_checkset(ensure_study(STUDY), ALLEEG)
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    gui = options.pop("gui", gui)
    use_gui = is_on(gui) if gui is not None else False
    if use_gui:
        result = inputgui(pop_precomp_dialog_spec(study, datasets, chanorcomp), renderer=renderer)
        if result is None:
            return (study, datasets, "") if return_com else (study, datasets)
        options.update(_options_from_gui(result))
    study, datasets, _std_command = std_precomp(study, datasets, chanorcomp, return_com=True, **options)
    command = _history_command(chanorcomp, options)
    return (study, datasets, command) if return_com else (study, datasets)


def pop_precomp_dialog_spec(
    STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None, chanorcomp: Any = "channels"
) -> DialogSpec:
    """Return the EEGLAB-like STUDY measure precompute dialog spec."""
    study = ensure_study(STUDY)
    title_name = str(study.get("name") or "")
    is_components = isinstance(chanorcomp, str) and chanorcomp.lower() == "components"
    measure_kind = "component" if is_components else "channel"
    extra_measure_controls = (
        (
            ControlSpec("checkbox", "", tag="component_rv_on", value=True),
            ControlSpec(
                "text",
                "Compute ERP/spectrum/ERSP only for components selected by RV (set) or for all components (unset)",
            ),
        )
        if is_components
        else (
            ControlSpec("checkbox", "", tag="interpolate_on", value=True),
            ControlSpec(
                "text",
                "Spherical interpolation of missing channels (performed after optional ICA removal below)",
            ),
            ControlSpec("checkbox", "", tag="rmica1_on", value=False),
            ControlSpec("text", "Remove ICA artifactual components pre-tagged in each dataset"),
            ControlSpec("checkbox", "", tag="rmica2_on", value=False),
            ControlSpec("text", "Remove artifactual ICA cluster or clusters (hold shift key)\n "),
            ControlSpec(
                "listbox",
                "|".join(str(c.get("name", "")) for c in study.get("cluster", [])),
                tag="rmica2_val",
                value=[1],
            ),
        )
    )
    controls = (
        ControlSpec("text", f"Pre-compute {measure_kind} measures for STUDY '{title_name}'", font_weight="bold"),
        ControlSpec("spacer"),
        *extra_measure_controls,
        ControlSpec("spacer"),
        ControlSpec("text", "List of measures to precompute", font_weight="bold"),
        ControlSpec("spacer"),
        ControlSpec("text", "Measure parameters", font_weight="bold"),
        *(ControlSpec("spacer") for _ in range(4)),
        ControlSpec(
            "checkbox",
            "",
            tag="erp_on",
            value=False,
            callback=CallbackSpec("toggle_enabled", {"source": "erp_on", "targets": ["erp_params"]}),
        ),
        ControlSpec("text", "ERPs"),
        ControlSpec("spacer"),
        ControlSpec("edit", tag="erp_params", enabled=False, value=""),
        ControlSpec("pushbutton", "...", tag="erp_button", enabled=False),
        ControlSpec("spacer"),
        ControlSpec(
            "checkbox",
            "",
            tag="spectra_on",
            value=False,
            callback=CallbackSpec("toggle_enabled", {"source": "spectra_on", "targets": ["spec_params"]}),
        ),
        ControlSpec("text", "Power spectrum"),
        ControlSpec("spacer"),
        ControlSpec("edit", tag="spec_params", enabled=False, value="'specmode', 'fft', 'logtrials', 'off'"),
        ControlSpec("pushbutton", "...", tag="spec_button", enabled=False),
        ControlSpec("pushbutton", "Test", tag="spec_test", enabled=False),
        ControlSpec("checkbox", "", tag="erpimage_on", value=False, enabled=False),
        ControlSpec("text", "ERP-image", enabled=False),
        ControlSpec("spacer"),
        ControlSpec("edit", tag="erpimage_params", value="'nlines', 10,'smoothing', 10", enabled=False),
        ControlSpec("pushbutton", "...", tag="erpimage_button", enabled=False),
        ControlSpec("spacer"),
        ControlSpec(
            "checkbox",
            "",
            tag="ersp_on",
            value=False,
            callback=CallbackSpec(
                "toggle_enabled",
                {"source": "ersp_on", "sources": ("ersp_on", "itc_on"), "targets": ["ersp_params"]},
            ),
        ),
        ControlSpec("text", "ERSPs"),
        ControlSpec("spacer"),
        ControlSpec(
            "edit",
            tag="ersp_params",
            vertshift=True,
            enabled=False,
            value="'cycles', [3 0.8], 'nfreqs', 100, 'ntimesout', 200",
        ),
        ControlSpec("pushbutton", "...", tag="ersp_button", vertshift=True, enabled=False),
        ControlSpec("pushbutton", "Test", tag="ersp_test", vertshift=True, enabled=False),
        ControlSpec(
            "checkbox",
            "",
            tag="itc_on",
            value=False,
            callback=CallbackSpec(
                "toggle_enabled",
                {"source": "itc_on", "sources": ("ersp_on", "itc_on"), "targets": ["ersp_params"]},
            ),
        ),
        ControlSpec("text", "ITCs"),
        ControlSpec("link2lines"),
        ControlSpec("spacer"),
        ControlSpec("spacer"),
        ControlSpec("spacer"),
        *(
            (ControlSpec("checkbox", "", tag="scalp_on", value=False), ControlSpec("text", "Scalp maps"))
            if is_components
            else ()
        ),
        ControlSpec("spacer"),
        ControlSpec("checkbox", "Overwrite cached measures", tag="recomp_on", value=True),
        ControlSpec("spacer"),
    )
    intro_geometry = ((0.35, 6),) if is_components else ((0.35, 6), (0.35, 6), (0.35, 4, 2))
    intro_geomvert = (1,) if is_components else (1, 1, 2)
    measure_row = (0.4, 1.3, 0.1, 2.4, 0.65, 0.65)
    shared_row = (0.4, 0.9, 0.5, 2.4, 0.65, 0.65)
    return DialogSpec(
        title="Select and compute component measures for later clustering -- pop_precomp()",
        controls=controls,
        geometry=(
            (1,),
            (1,),
            *intro_geometry,
            (1,),
            (2.8, 0.5, 2.4, 0.4, 0.4, 0.65, 0.65),
            measure_row,
            measure_row,
            measure_row,
            shared_row,
            shared_row,
            *(((0.35, 6),) if is_components else ()),
            (1,),
            (1, 0.1),
        ),
        function_name="pop_precomp",
        eeglab_source="functions/studyfunc/pop_precomp.m",
        help_text="pophelp('pop_precomp')",
        layout="supergui",
        geomvert=(1, 0.5, *intro_geomvert, 0.5, 1, 1, 1, 1, 1, 1, 1, *((1,) if is_components else ()), 1),
        known_differences=(
            "EEGPrep stores STUDY measures in the STUDY dictionary instead of EEGLAB .dat/.ica sidecar files.",
            "The selected design is recorded in measure metadata; Phase 5b cached arrays are dataset-level averages and "
            "are not split into EEGLAB design cells.",
        ),
    )


def _options_from_gui(result: dict[str, Any]) -> dict[str, Any]:
    erp_on = is_on(result.get("erp_on"))
    spec_on = is_on(result.get("spectra_on"))
    ersp_on = is_on(result.get("ersp_on"))
    itc_on = is_on(result.get("itc_on"))
    options: dict[str, Any] = {
        "erp": "on" if erp_on else "off",
        "spec": "on" if spec_on else "off",
        "ersp": "on" if ersp_on else "off",
        "itc": "on" if itc_on else "off",
        "scalp": "on" if is_on(result.get("scalp_on")) else "off",
        "allcomps": "off" if is_on(result.get("component_rv_on", True)) else "on",
        "recompute": "on" if is_on(result.get("recomp_on")) else "off",
    }
    if spec_on and (spec_params := _params_from_text(result.get("spec_params"))):
        options["specparams"] = spec_params
    if (ersp_on or itc_on) and (ersp_params := _params_from_text(result.get("ersp_params"))):
        options["erspparams"] = ersp_params
    if erp_on and (erp_params := _params_from_text(result.get("erp_params"))):
        options["erpparams"] = erp_params
    return options


def _params_from_text(text: Any) -> dict[str, Any]:
    return parse_plot_options_text(text)


def _history_command(chanorcomp: Any, options: dict[str, Any]) -> str:
    kwargs = {key: value for key, value in options.items() if value not in (None, [], "")}
    return build_python_call(
        ("STUDY", "ALLEEG"),
        "pop_precomp",
        "STUDY",
        "ALLEEG",
        python_literal(chanorcomp),
        **kwargs,
    )


__all__ = ["pop_precomp", "pop_precomp_dialog_spec"]
