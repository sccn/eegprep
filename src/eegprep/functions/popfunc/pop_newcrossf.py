"""EEGLAB-style wrapper for channel/component cross-coherence plots."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.popfunc.plot_utils import (
    component_activations,
    dialog_msec,
    eeg_epoch_data,
    history_command,
    numeric_vector,
    parse_plot_options_text,
    pointrange,
    requested_tlimits,
    show_figures,
)
from eegprep.functions.timefreqfunc.newcrossf import newcrossf


def pop_newcrossf(
    EEG: dict[str, Any] | None = None,
    typeproc: int = 1,
    num1: Any = None,
    num2: Any = None,
    tlimits: Any = None,
    cycles: Any = None,
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    plot: str | bool = "on",
    return_com: bool = False,
    **kwargs: Any,
):
    """Plot event-related channel/component cross-coherence.

    Pass ``plot='off'`` to build and return the figure without opening a window.
    """
    if EEG is None:
        return (None, "") if return_com else None
    typeproc = int(typeproc)
    if gui is None:
        gui = num1 is None or num2 is None
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    if gui:
        result = _run_gui(EEG, typeproc=typeproc, renderer=renderer)
        if result is None:
            return (None, "") if return_com else None
        num1 = result["num1"]
        num2 = result["num2"]
        tlimits = result["tlimits"]
        cycles = result["cycles"]
        options.update(result["options"])
    if num1 is None:
        num1 = 1
    if num2 is None:
        num2 = 2
    if tlimits is None:
        tlimits = [float(EEG.get("xmin", 0)) * 1000.0, float(EEG.get("xmax", 0)) * 1000.0]
    if cycles is None:
        cycles = [3, 0.5]
    signal1, signal2, tlimits_ms = _selected_signals(EEG, typeproc, num1, num2, tlimits)
    result = newcrossf(
        signal1, signal2, signal1.shape[0], tlimits_ms, float(EEG.get("srate", 1) or 1), cycles, **options
    )
    command = history_command(
        "pop_newcrossf", typeproc, _first_index(num1), _first_index(num2), tlimits, cycles, **options
    )
    show_figures(result.figure, plot=plot)
    return (result, command) if return_com else result


def pop_newcrossf_dialog_spec(EEG: dict[str, Any], *, typeproc: int = 1) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_newcrossf``."""
    is_channel = bool(int(typeproc))
    unit = "channel" if is_channel else "component"
    controls = [
        ControlSpec("text", f"First {unit} number", font_weight="bold"),
        ControlSpec("edit", tag="num1", value="1"),
        ControlSpec("spacer"),
        ControlSpec("text", f"Second {unit} number", font_weight="bold"),
        ControlSpec("edit", tag="num2", value="2"),
        ControlSpec("spacer"),
        ControlSpec("text", "Epoch time range [min max] (msec)", font_weight="bold", tooltip="Sub epoch time limits"),
        ControlSpec(
            "edit",
            tag="tlimits",
            value=f"{dialog_msec(EEG.get('xmin', 0))} {dialog_msec(EEG.get('xmax', 0))}",
        ),
        ControlSpec("spacer"),
        ControlSpec(
            "text",
            "Wavelet cycles (0->FFT, see >> help timef)",
            font_weight="bold",
            tooltip="If 0 -> Use FFTs (with constant window length) {0 = FFT}\nIf >0 -> Number of cycles in each analysis wavelet\nIf [wavecycles factor] -> wavelet cycles increase with\nfrequency  beginning at wavecyles (0<factor<1; factor=1\n-> no increase, standard wavelets; factor=0 -> fixed epoch\nlength, as in FFT.  Else, 'mtaper' -> multitaper decomp.",
        ),
        ControlSpec("edit", tag="cycles", value="3 0.5"),
        ControlSpec("spacer"),
        ControlSpec("text", "[set]->log. scale for frequencies (match STUDY)", font_weight="bold"),
        ControlSpec("checkbox", tag="logscale", value=False, fit_width=False),
        ControlSpec("spacer"),
        ControlSpec(
            "text",
            "[set]->Linear coher / [unset]->Phase coher",
            font_weight="bold",
            tooltip="Compute linear inter-trial coherence (coher)\nOR Amplitude-normalized inter-trial phase coherence (phasecoher)",
        ),
        ControlSpec("checkbox", tag="coher", value=False, fit_width=False),
        ControlSpec("spacer"),
        ControlSpec(
            "text",
            "Bootstrap significance level (Ex: 0.01 -> 1%)",
            font_weight="bold",
            tooltip="If non-0, compute two-tailed bootstrap significance prob.\nlevel. Show non-signif. output values in green       {0}",
        ),
        ControlSpec("edit", tag="alpha", value=""),
        ControlSpec("spacer"),
        ControlSpec(
            "text",
            "Optional timef() arguments (see Help)",
            font_weight="bold",
            tooltip="See newcrossf() help via the Help button on the right...",
        ),
        ControlSpec("edit", tag="options", value="'padratio', 1"),
        ControlSpec(
            "pushbutton",
            "Help",
            tag="options_help",
            callback=CallbackSpec("show_help", params={"button": "options_help", "function": "newcrossf"}),
        ),
        ControlSpec("spacer"),
        ControlSpec(
            "checkbox",
            "Plot coherence amplitude",
            tag="plotamp",
            value=True,
            fit_width=False,
            tooltip="Plot coherence ampltitude image in the upper panel",
        ),
        ControlSpec(
            "checkbox",
            "Plot coherence phase",
            tag="plotphase",
            value=True,
            fit_width=False,
            tooltip="Plot coherence phase image in the lower panel",
        ),
    ]
    return DialogSpec(
        title=(
            "Plot channel cross-coherence -- pop_newcrossf()"
            if is_channel
            else "Plot component cross-coherence -- pop_newcrossf()"
        ),
        controls=tuple(controls),
        geometry=((1, 0.5, 0.5),) * 4 + ((0.92, 0.15, 0.73),) * 2 + ((1, 0.5, 0.5), (1, 0.8, 0.2), (1,), (1, 1)),
        function_name="pop_newcrossf",
        eeglab_source="functions/popfunc/pop_newcrossf.m",
        help_text="pophelp('pop_newcrossf')",
        layout="supergui",
    )


def _run_gui(EEG: dict[str, Any], *, typeproc: int, renderer: Any | None = None) -> dict[str, Any] | None:
    result = inputgui(pop_newcrossf_dialog_spec(EEG, typeproc=typeproc), renderer=renderer)
    if result is None:
        return None
    options = parse_plot_options_text(result.get("options", ""))
    options["type"] = "coher" if bool(result.get("coher", False)) else "phasecoher"
    if bool(result.get("logscale", False)):
        options["freqscale"] = "log"
    alpha = numeric_vector(result.get("alpha", []))
    if alpha.size:
        options["alpha"] = float(alpha[0])
    if not bool(result.get("plotamp", True)):
        options["plotamp"] = "off"
    if not bool(result.get("plotphase", True)):
        options["plotphase"] = "off"
    return {
        "num1": _first_index(result.get("num1", 1)),
        "num2": _first_index(result.get("num2", 2)),
        "tlimits": numeric_vector(result.get("tlimits", [])).tolist(),
        "cycles": numeric_vector(result.get("cycles", "3 0.5")).tolist(),
        "options": options,
    }


def _selected_signals(
    EEG: dict[str, Any], typeproc: int, num1: Any, num2: Any, tlimits: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    window = pointrange(EEG, tlimits, "pop_newcrossf")
    requested = requested_tlimits(EEG, tlimits)
    first = int(_first_index(num1)) - 1
    second = int(_first_index(num2)) - 1
    if typeproc == 1:
        data = eeg_epoch_data(EEG)
        nchan = data.shape[0]
        if first < 0 or second < 0 or first >= nchan or second >= nchan:
            raise ValueError(
                f"pop_newcrossf: channel numbers must be from 1 to {nchan}. Channel 1 is the first channel."
            )
        return data[first, window, :], data[second, window, :], requested
    acts = component_activations(EEG)
    ncomp = acts.shape[0]
    if first < 0 or second < 0 or first >= ncomp or second >= ncomp:
        raise ValueError(
            f"pop_newcrossf: component numbers must be from 1 to {ncomp}. Component 1 is the first component."
        )
    return acts[first, window, :], acts[second, window, :], requested


def _first_index(value: Any) -> int:
    values = numeric_vector(value, dtype=int)
    if values.size != 1:
        raise ValueError("pop_newcrossf requires exactly one channel/component number")
    return int(values[0])


__all__ = ["pop_newcrossf", "pop_newcrossf_dialog_spec"]
