"""GUI wrapper for STUDY measure precompute."""

from __future__ import annotations

from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eegprep.functions.adminfunc.vararg2str import vararg2str
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args
from eegprep.functions.popfunc.plot_utils import (
    channel_labels,
    eeg_epoch_data,
    numeric_vector,
    parse_plot_options_text,
    python_literal,
    show_figures,
)
from eegprep.functions.sigprocfunc.icadefs import icadefs
from eegprep.functions.studyfunc._std_measureplot import ersp_preview, plot_measure_data
from eegprep.functions.studyfunc._study_utils import build_python_call, ensure_study, sync_study_datasets
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_precomp import (
    _channel_time_frequency,
    _single_trial_spectra,
    _trial_average_db,
    _validate_ersp_trials,
    std_precomp,
)

# pop_precomp.m editerp, editspec and editersp: the name of each parameter dialog and its rows
# (key, label, default value or popup choices).
_PARAMETER_CHOICES: dict[str, tuple[str, tuple[tuple[str, str, Any], ...]]] = {
    "erp_params": ("ERP", (("rmbase", "Baseline (min max)", []),)),
    "spec_params": (
        "spectral decomposition",
        (
            ("specmode", "Spectral method", ("fft", "psd", "pburg", "pmtm", "ft_freqanalysis")),
            ("logtrials", "Trial log power for 'fft' and 'psd'", ("off", "on")),
            (
                "ft_output",
                "Output for ft_freqanalysis",
                (
                    "pow",
                    "fractal",
                    "fooof",
                    "fooof_aperiodic",
                    "fooof_peaks",
                    "fooof_aperiodic-pow",
                    "fooof_aperiodic/pow",
                ),
            ),
        ),
    ),
    "ersp_params": (
        "ERSP/ITC",
        (
            ("cycles", "Wavelet cycles & factor (0 is FFT)", [3, 0.8]),
            ("nfreqs", "Number of frequencies", 100),
            ("ntimesout", "Number of time points", 200),
        ),
    ),
}
# pop_precomp.m 562 to 572: the rows of the spectral method popup each spectrum option applies to.
_SPECMODE_ROWS = {"logtrials": (1, 2), "ft_output": (5,)}
_TEST_TRIALS = 20
_SPECTRUM_TEST_NOTE = (
    "This is a test plot performed on\n"
    "the first 20 trials of the first\n"
    "dataset (1 line per channel).\n"
    "Frequency range may be adjusted\n"
    "after computation"
)
_HEADING_LENGTH = 80
_SYNTAX_ERROR = "Error while calling function, check syntax"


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
        result = inputgui(pop_precomp_dialog_spec(study, datasets, chanorcomp, renderer=renderer), renderer=renderer)
        if result is None:
            return (study, datasets, "") if return_com else (study, datasets)
        options.update(_options_from_gui(result))
    study, datasets, _std_command = std_precomp(study, datasets, chanorcomp, return_com=True, **options)
    command = _history_command(chanorcomp, options)
    return (study, datasets, command) if return_com else (study, datasets)


def pop_precomp_dialog_spec(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    chanorcomp: Any = "channels",
    *,
    renderer: Any | None = None,
) -> DialogSpec:
    """Return the EEGLAB-like STUDY measure precompute dialog spec.

    ``renderer`` shows the parameter dialogs that the "..." buttons open.
    """
    study, datasets = sync_study_datasets(STUDY, ALLEEG)
    is_components = isinstance(chanorcomp, str) and chanorcomp.lower() == "components"
    measure_kind = "component" if is_components else "channel"
    heading = f"Pre-compute {measure_kind} measures for STUDY '{study.get('name') or ''}'"
    if len(heading) > _HEADING_LENGTH:
        # pop_precomp.m 89 and 99: the channel heading keeps a closing quote, the component heading does not.
        heading = heading[:_HEADING_LENGTH] + ("..." if is_components else "...'")

    def action(button: str, function: Any, *args: Any) -> CallbackSpec:
        return CallbackSpec(
            "run_dialog_action",
            {"button": button, "function": "pop_precomp", "action": partial(function, *args)},
        )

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
    # sccn/eeglab#1023: propose 'psd' when any dataset is continuous (any([ALLEEG.trials] == 1)).
    specmode = "psd" if any(int(eeg.get("trials", 1) or 1) == 1 for eeg in datasets) else "fft"
    ersp_targets = ("ersp_params", "ersp_button", "ersp_test")
    controls = (
        ControlSpec("text", heading, font_weight="bold"),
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
            callback=CallbackSpec("toggle_enabled", {"source": "erp_on", "targets": ["erp_params", "erp_button"]}),
        ),
        ControlSpec("text", "ERPs"),
        ControlSpec("spacer"),
        ControlSpec("edit", tag="erp_params", enabled=False, value=""),
        ControlSpec(
            "pushbutton",
            "...",
            tag="erp_button",
            enabled=False,
            callback=action("erp_button", _edit_parameters, "erp_params", renderer),
        ),
        ControlSpec("spacer"),
        ControlSpec(
            "checkbox",
            "",
            tag="spectra_on",
            value=False,
            callback=CallbackSpec(
                "toggle_enabled", {"source": "spectra_on", "targets": ["spec_params", "spec_button", "spec_test"]}
            ),
        ),
        ControlSpec("text", "Power spectrum"),
        ControlSpec("spacer"),
        ControlSpec("edit", tag="spec_params", enabled=False, value=f"'specmode', '{specmode}', 'logtrials', 'off'"),
        ControlSpec(
            "pushbutton",
            "...",
            tag="spec_button",
            enabled=False,
            callback=action("spec_button", _edit_parameters, "spec_params", renderer),
        ),
        ControlSpec(
            "pushbutton",
            "Test",
            tag="spec_test",
            enabled=False,
            callback=action("spec_test", _test_spectrum, datasets),
        ),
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
                {"source": "ersp_on", "sources": ("ersp_on", "itc_on"), "targets": list(ersp_targets)},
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
        ControlSpec(
            "pushbutton",
            "...",
            tag="ersp_button",
            vertshift=True,
            enabled=False,
            callback=action("ersp_button", _edit_parameters, "ersp_params", renderer),
        ),
        ControlSpec(
            "pushbutton",
            "Test",
            tag="ersp_test",
            vertshift=True,
            enabled=False,
            callback=action("ersp_test", _test_ersp, datasets),
        ),
        ControlSpec(
            "checkbox",
            "",
            tag="itc_on",
            value=False,
            callback=CallbackSpec(
                "toggle_enabled",
                {"source": "itc_on", "sources": ("ersp_on", "itc_on"), "targets": list(ersp_targets)},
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
        validate=partial(_validate_precomp, study, datasets, is_components),
        known_differences=(
            "EEGPrep stores STUDY measures in the STUDY dictionary instead of EEGLAB .dat/.ica sidecar files.",
            "The selected design is recorded in measure metadata; Phase 5b cached arrays are dataset-level averages and "
            "are not split into EEGLAB design cells.",
            "The ERP-image row is disabled: EEGPrep has no ERP-image precompute.",
            "Ok refuses what EEGPrep cannot precompute ("
            "spectral methods other than 'fft' and 'psd', single-trial datasets). EEGLAB warns about single-trial "
            "datasets when the measure box is clicked.",
            "No notice that ERSP plus ITC requires disk space: EEGPrep writes no measure file.",
            "The dialog does not keep single trials (EEGLAB always sends 'savetrials', 'on').",
            "The heading of a parameter dialog is not red when the text cannot be parsed.",
        ),
    )


def _edit_parameters(edit_tag: str, renderer: Any, values: dict[str, Any], update: Any) -> None:
    """Open the parameter dialog of one measure and write its text back (pop_precomp.m cb_choices)."""
    name, choices = _PARAMETER_CHOICES[edit_tag]
    try:
        current = parse_plot_options_text(values.get(edit_tag))
        for key, _label, default in choices:
            if not isinstance(default, tuple):
                _matlab_number(current.get(key, default))
        heading = f"Select parameters for {name}"
    except ValueError:
        current = {}
        heading = "Textbox params ignored (can't parse)"
    controls = [ControlSpec("text", heading, tag="editstr", font_weight="bold")]
    geometry: list[tuple[float, ...]] = [(1,)]
    shown: dict[str, Any] = {}
    for key, label, default in choices:
        controls.append(ControlSpec("text", f'{label} ("{key}")'))
        if isinstance(default, tuple):
            shown[key] = default.index(current[key]) + 1 if current.get(key) in default else 1
            rows = _SPECMODE_ROWS.get(key)
            callback = (
                CallbackSpec("toggle_index_enabled", {"source": "specmode", "enabled_index": rows, "targets": (key,)})
                if rows
                else None
            )
            controls.append(ControlSpec("popupmenu", "|".join(default), tag=key, value=shown[key], callback=callback))
            geometry.append((1, 0.5))
        else:
            number = _matlab_number(current.get(key, default))
            # MATLAB shows an empty value as an empty box.
            shown[key] = vararg2str([number]) if np.size(number) else ""
            controls.append(ControlSpec("edit", tag=key, value=shown[key]))
            geometry.append((1, 0.35))
    result = inputgui(
        DialogSpec(
            title=heading,
            controls=tuple(controls),
            geometry=tuple(geometry),
            function_name="pop_precomp",
            eeglab_source="functions/studyfunc/pop_precomp.m",
            help_text="pophelp('pop_precomp')",
            layout="supergui",
        ),
        renderer=renderer,
    )
    if result is None:
        return
    pairs: list[Any] = []
    for key, _label, default in choices:
        value = result.get(key, shown[key])
        pairs += [key, default[int(value) - 1] if isinstance(default, tuple) else _matlab_number(value)]
    update({edit_tag: vararg2str(pairs)})


def _matlab_number(value: Any) -> Any:
    """Return a scalar or a NumPy vector, which ``vararg2str`` writes as MATLAB does (``100``, ``[3 0.8]``)."""
    numbers = numeric_vector(value)
    return numbers[0].item() if numbers.size == 1 else numbers


def _first_trials(eeg: dict[str, Any]) -> dict[str, Any]:
    data = eeg_epoch_data(eeg)
    count = min(_TEST_TRIALS, data.shape[2])
    return {**eeg, "data": data[:, :, :count], "trials": count}


def _test_spectrum(datasets: list[dict[str, Any]], values: dict[str, Any], _update: Any) -> Any:
    """Plot the spectrum of every channel of the first dataset, one line each (pop_precomp.m testspec)."""
    eeg = _first_trials(datasets[0])
    params = _spectrum_params(values.get("spec_params"))
    power, freqs = _single_trial_spectra(eeg["data"], eeg, params)
    figure, axis = plt.subplots()
    axis.plot(freqs, _trial_average_db(power, params).T)
    axis.set_xlabel("Frequencies (Hz)")
    axis.set_ylabel("Power")
    axis.set_xlim(freqs[0], freqs[-1])
    low, high = axis.get_ylim()
    axis.text(float(eeg["srate"]) / 4, (low + high) / 2 + (high - low) / 3, _SPECTRUM_TEST_NOTE, va="center")
    figure.set_facecolor(icadefs().BACKCOLOR)
    show_figures(figure)
    return figure


def _spectrum_params(text: Any) -> dict[str, Any]:
    """Parse the spectrum options and refuse those ``std_precomp`` does not read."""
    params = parse_plot_options_text(text)
    specmode = str(params.get("specmode", "fft")).lower()
    if specmode not in ("fft", "psd"):
        raise ValueError(f"The spectral method '{specmode}' is not available yet in EEGPrep. Use 'fft' or 'psd'.")
    return params


def _test_ersp(datasets: list[dict[str, Any]], values: dict[str, Any], _update: Any) -> Any:
    """Plot the ERSP of the first channel of the first dataset (pop_precomp.m testersp)."""
    if int(datasets[0].get("trials", 1) or 1) == 1:
        raise ValueError("Cannot calculate ERSP/ITC on continuous data")
    eeg = _first_trials(datasets[0])
    try:
        params = parse_plot_options_text(values.get("ersp_params"))
    except (ValueError, TypeError, IndexError) as exc:
        raise ValueError(_SYNTAX_ERROR) from exc
    try:
        measures = _channel_time_frequency([eeg], [0], params, savetrials=False)
    except (TypeError, IndexError) as exc:
        raise ValueError(_SYNTAX_ERROR) from exc
    figure = plot_measure_data(
        [ersp_preview(np.asarray(measures["erspdata"]), np.asarray(measures["times"]), params)],
        "ersp",
        np.asarray(measures["times"]),
        np.asarray(measures["freqs"]),
        title=f"ERSP of {channel_labels(eeg)[0]}, first {eeg['trials']} trials of the first dataset",
    )
    show_figures(figure)
    return figure


def _validate_precomp(
    study: dict[str, Any], datasets: list[dict[str, Any]], is_components: bool, values: dict[str, Any]
) -> None:
    """Refuse on Ok what EEGPrep cannot precompute, so that no checked box is ignored without a word."""
    erp, spec, ersp, itc = (is_on(values.get(tag)) for tag in ("erp_on", "spectra_on", "ersp_on", "itc_on"))
    if not (erp or spec or ersp or itc or is_on(values.get("scalp_on"))):
        raise ValueError("No measure selected: aborting.")
    if not is_components and datasets and not is_on(values.get("interpolate_on")):
        first_channels = {label.lower() for label in channel_labels(datasets[0])}
        if any({label.lower() for label in channel_labels(eeg)} != first_channels for eeg in datasets[1:]):
            raise ValueError("The datasets do not all have the same channels. Check the spherical interpolation box.")
    if erp:
        parse_plot_options_text(values.get("erp_params"))
    if spec:
        _spectrum_params(values.get("spec_params"))
    if ersp or itc:
        parse_plot_options_text(values.get("ersp_params"))
    if any(int(eeg.get("trials", 1) or 1) == 1 for eeg in datasets):
        if erp:
            raise ValueError("Some datasets have only one trial, cannot compute ERPs")
        if ersp or itc:
            try:
                _validate_ersp_trials(
                    study,
                    datasets,
                    is_components=is_components,
                    allcomps=not is_on(values.get("component_rv_on", True)),
                )
            except ValueError as error:
                raise ValueError(f"Some datasets have only one trial, cannot compute ERSP/ITC. {error}") from error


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
    if is_on(result.get("interpolate_on")):
        options["interp"] = "on"
    if is_on(result.get("rmica1_on")):
        options["rmicacomps"] = "on"
    if is_on(result.get("rmica2_on")):
        options["rmclust"] = numeric_vector(result["rmica2_val"], dtype=int).tolist()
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
