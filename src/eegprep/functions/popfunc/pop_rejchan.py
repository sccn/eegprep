"""Reject bad channels using EEGLAB-style summary measures."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.vararg2str import _matlab_history_value
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.popfunc._rejection import copy_eeg, jointprob, one_based_indices, parse_numeric_sequence, rejkurt
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_spectopo import continuous_portion_limits
from eegprep.functions.sigprocfunc.spectopo import spectopo


def pop_rejchan(
    EEG: dict[str, Any],
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs: Any,
):
    """Reject channels by probability, kurtosis, spectrum, or standard deviation."""
    if EEG is None:
        return (None, "") if return_com else (None, [], [])
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    if gui is None:
        gui = not options
    if gui:
        gui_options = _run_gui(EEG, renderer=renderer)
        if gui_options is None:
            return (EEG, "") if return_com else (EEG, [], [])
        options.update(gui_options)
    out, indices, measure, command = _apply_one(EEG, options)
    if return_com:
        return _RejchanCommand(out, command, indices, measure)
    return out, indices, measure


class _RejchanCommand(tuple):
    """``(EEG, command)`` with the indices and measure from that same call."""

    def __new__(cls, dataset: Any, command: str, indices: list[int], measure: np.ndarray):
        value = tuple.__new__(cls, (dataset, command))
        value.indices = indices
        value.measure = measure
        return value


def pop_rejchan_dialog_spec(EEG: dict[str, Any]) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_rejchan``."""
    return DialogSpec(
        title="Reject channel -- pop_rejchan()",
        function_name="pop_rejchan",
        eeglab_source="functions/popfunc/pop_rejchan.m",
        help_text="pophelp('pop_rejchan')",
        layout="supergui",
        geometry=((2, 1.3), (2, 1.3), (2, 0.4, 0.9), (2, 1.3), (2, 1.3)),
        controls=(
            ControlSpec("text", "Electrode (number(s); Ex: 2 4 5)"),
            ControlSpec("edit", tag="elec", value=f"1:{int(EEG.get('nbchan', 0) or 0)}"),
            ControlSpec("text", "Measure to use"),
            ControlSpec(
                "popupmenu",
                "Probability|Kurtosis|Spectrum",
                tag="measure",
                value=2,
                callback=CallbackSpec(
                    "toggle_index_enabled",
                    {"source": "measure", "targets": ["freq_label", "freqrange"], "enabled_index": 3},
                ),
            ),
            ControlSpec("text", "Normalize measure (check=on)"),
            ControlSpec(
                "checkbox",
                tag="norm",
                value=True,
                callback=CallbackSpec(
                    "toggle_checked_text",
                    {
                        "source": "norm",
                        "target": "normlab",
                        "checked": "Z-score threshold [max] or [min max]",
                        "unchecked": "Absolute threshold [max] or [min max]",
                    },
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("text", "Z-score threshold [max] or [min max]", tag="normlab"),
            ControlSpec("edit", tag="threshold", value="5"),
            ControlSpec("text", "Spectrum freq. range", tag="freq_label", enabled=False),
            ControlSpec(
                "edit",
                tag="freqrange",
                value=_num2str_row([1.0, float(EEG.get("srate", 1)) / 2]),
                enabled=False,
            ),
        ),
    )


def _num2str_row(values: list[float]) -> str:
    # MATLAB num2str of a positive row vector: %{d+2}d for integers, %{d+7}.{d}g otherwise
    largest = max(values)
    if all(value == int(value) for value in values):
        text = "".join(f"{int(value):{len(str(int(largest))) + 2}d}" for value in values)
    else:
        digits = max(math.floor(math.log10(largest)) + 5, 5)
        text = "".join(f"{value:{digits + 7}.{digits}g}" for value in values)
    return text.strip()


def _run_gui(EEG: dict[str, Any], renderer: Any | None) -> dict[str, Any] | None:
    result = inputgui(pop_rejchan_dialog_spec(EEG), renderer=renderer)
    if result is None:
        return None
    measures = ("prob", "kurt", "spec")
    value = result.get("measure", 2)
    measure = measures[int(value) - 1] if isinstance(value, int) else str(value).lower()
    options = {
        "elec": result.get("elec", ""),
        "measure": measure,
        "norm": "on" if result.get("norm", False) else "off",
        "threshold": result.get("threshold", "5"),
    }
    if measure == "spec":
        options["freqrange"] = result.get("freqrange", "")
    return options


def _apply_one(EEG: dict[str, Any], options: dict[str, Any]) -> tuple[dict[str, Any], list[int], np.ndarray, str]:
    out = copy_eeg(EEG)
    data = np.asarray(out.get("data"), dtype=float)
    if data.ndim == 3:
        flat = data.reshape(data.shape[0], -1, order="F")
    elif data.ndim == 2:
        flat = data
    else:
        raise ValueError("EEG data must be 2-D or 3-D")
    elec = one_based_indices(options.get("elec"), limit=int(out.get("nbchan", flat.shape[0])), default_all=True)
    selected = [item - 1 for item in elec]
    threshold = parse_numeric_sequence(options.get("threshold", 400), dtype=float)
    measure_name = str(options.get("measure", "kurt")).lower()
    norm = str(options.get("norm", "off")).lower() == "on"
    measure, rejected_mask = _channel_measure(flat[selected], selected, measure_name, threshold, norm, out, options)
    rejected = [elec[index] for index, flag in enumerate(rejected_mask) if flag]
    if rejected and str(options.get("indexonly", "off")).lower() != "on":
        out = pop_select(out, "nochannel", [index - 1 for index in rejected], gui=False)
    command = _history_command(options)
    return out, rejected, measure, command


def _channel_measure(
    flat: np.ndarray,
    selected: list[int],
    measure_name: str,
    threshold: list[float],
    norm: bool,
    EEG: dict[str, Any],
    options: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    if measure_name == "prob":
        scores, rejected = jointprob(flat, threshold, options.get("precomp", []), 2 if norm else 0)
        return scores.ravel(), rejected.ravel()
    if measure_name == "kurt":
        scores, rejected = rejkurt(flat, threshold, options.get("precomp", []), 2 if norm else 0)
        return scores.ravel(), rejected.ravel()
    if measure_name == "std":
        # EEGLAB takes the std of every channel whatever 'elec' says (pop_rejchan.m:155); EEGPrep keeps 'elec'.
        measure = flat.std(axis=1, ddof=1)
        return measure, _threshold_measure(measure, threshold)
    if measure_name == "spec":
        return _spectrum_measure(EEG, selected, threshold, norm, options)
    raise ValueError(
        "pop_rejchan: measure must be 'prob', 'kurt', 'spec', or 'std'. "
        "The dialog offers Probability, Kurtosis, and Spectrum; pass measure='std' to reject by standard deviation."
    )


def _spectrum_measure(
    EEG: dict[str, Any],
    selected: list[int],
    threshold: list[float],
    norm: bool,
    options: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray]:
    # pop_rejchan.m:162-209
    precomp = options.get("precomp", [])
    if np.size(precomp):
        spectrum = np.asarray(precomp, dtype=float)
    else:
        # The spectrum of pop_spectopo(EEG, 1, [], 'EEG', 'plot', 'off'), on every channel and epoch.
        data = np.asarray(EEG["data"], dtype=float)
        srate = float(EEG["srate"])
        spectra, freqs, *_ = spectopo(data, data.shape[1], srate, plot="off", boundaries=continuous_portion_limits(EEG))
        spectrum = spectra[selected]
        freqrange = parse_numeric_sequence(options.get("freqrange", [1, srate / 2]), dtype=float)
        if freqrange:
            if len(freqrange) < 2:
                raise ValueError("pop_rejchan: 'freqrange' must be [min max]")
            first = int(np.argmin(np.abs(freqs - freqrange[0])))
            last = int(np.argmin(np.abs(freqs - freqrange[1])))
            spectrum = spectrum[:, first : last + 1]
    # A mean below -20 dB is taken as filtered out, from its first frequency minus ten bins.
    filtered = np.flatnonzero(spectrum.mean(axis=0) < -20)
    if filtered.size and filtered[0] >= 11:
        spectrum = spectrum[:, : filtered[0] - 9]
    if norm:
        # A frequency with the same value on every channel gives 0/0, which MATLAB max and min skip.
        with np.errstate(invalid="ignore"):
            spectrum = (spectrum - spectrum.mean(axis=0)) / spectrum.std(axis=0, ddof=1)
    highest = np.nanmax(spectrum, axis=1)
    if len(threshold) > 1:
        return highest, (np.nanmin(spectrum, axis=1) < threshold[0]) | (highest > threshold[-1])
    return highest, _threshold_measure(highest, threshold)


def _threshold_measure(measure: np.ndarray, threshold: list[float]) -> np.ndarray:
    if not threshold:
        threshold = [400.0]
    if len(threshold) > 1:
        return (measure < threshold[0]) | (measure > threshold[-1])
    return measure > threshold[0]


def _history_command(options: dict[str, Any]) -> str:
    # pop_rejchan.m:246
    parts = []
    for key in ("elec", "threshold", "norm", "measure", "freqrange", "indexonly"):
        if key in options:
            parts.append(f"'{key}',{_matlab_history_value(options[key])}")
    return "EEG = pop_rejchan(EEG, " + ",".join(parts) + ");"
