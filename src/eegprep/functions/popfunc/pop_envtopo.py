"""EEGLAB-style wrapper for component ERP envelopes."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.guifunc.inputdlg2 import inputdlg2_geometry
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._pop_utils import is_empty_value, parse_key_value_args
from eegprep.functions.popfunc.plot_utils import (
    component_channel_indices,
    component_maps,
    data_time_slice,
    dialog_time_range,
    eeg_times_ms,
    history_command,
    numeric_vector,
    parse_plot_options_text,
    show_figures,
)
from eegprep.functions.sigprocfunc.envtopo import envtopo


def pop_envtopo(
    EEG: dict[str, Any] | list[dict[str, Any]] | None = None,
    timerange: Any = None,
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    plot: str | bool = "on",
    return_com: bool = False,
    **kwargs: Any,
):
    """Plot largest component ERP envelopes and component maps.

    Pass ``plot='off'`` to build and return the figure without opening a window.
    ``subindices`` records that ``ALLEEG`` pair in history. When more than two
    datasets are passed, it also selects the pair.
    """
    if EEG is None:
        return (None, "") if return_com else None
    datasets = list(EEG) if isinstance(EEG, list) else [EEG]
    explicit_subindices = kwargs.pop("subindices", None)
    if gui is None:
        gui = timerange is None and explicit_subindices is None and not args and not kwargs
    subindices: tuple[int, int] | None = None
    if gui:
        compare_gui = len(datasets) > 1
        if len(datasets) == 1 and (
            is_empty_value(datasets[0].get("icaweights")) or is_empty_value(datasets[0].get("icasphere"))
        ):
            raise ValueError(
                "pop_envtopo: no ICA decomposition. Run ICA first "
                "(Tools > Decompose data by ICA, or pop_runica(EEG)) before plotting component envelopes"
            )
        result = _run_gui(datasets if compare_gui else datasets[0], renderer=renderer, compare=compare_gui)
        if result is None:
            return (None, "") if return_com else None
        timerange = result["timerange"]
        kwargs.update(result["options"])
        if compare_gui:
            subindices = result["subindices"]
            datasets = [datasets[subindices[0] - 1], datasets[subindices[1] - 1]]
    elif explicit_subindices is not None and len(datasets) > 1:
        if len(datasets) > 2:
            subindices = _parse_subindices(explicit_subindices, len(datasets))
            datasets = [datasets[subindices[0] - 1], datasets[subindices[1] - 1]]
        else:
            subindices = _index_pair(explicit_subindices)
    if len(datasets) > 2:
        raise ValueError("pop_envtopo: Cannot process more than two datasets")
    compare = len(datasets) > 1
    if compare:
        dataset = datasets[0]
        other = datasets[1]
    else:
        dataset = datasets[0]
        other = None
    command_kwargs = parse_key_value_args(args, kwargs, lowercase_kwargs=False) if args else dict(kwargs)
    all_options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    prepared = _component_mean(dataset, timerange)
    if other is not None:
        other_prepared = _component_mean(other, timerange)
        if not np.array_equal(prepared["weights"], other_prepared["weights"]):
            raise ValueError("pop_envtopo: The ICA decomposition must be the same for the two datasets")
        if prepared["mean"].shape != other_prepared["mean"].shape:
            raise ValueError("pop_envtopo: the two datasets must have the same channels and time points")
        data_mean = prepared["mean"] - other_prepared["mean"]
    else:
        data_mean = prepared["mean"]
    times = prepared["times"]
    label_times = times if times.size else eeg_times_ms(dataset)
    text_options = parse_plot_options_text(all_options.pop("options", ""))
    envtopo_options, topoplot_options = _split_envtopo_options(text_options, all_options)
    compnums = envtopo_options.pop("compnums", None)
    if compnums is None:  # GUI supplies "components"; the console uses "compnums"
        compnums = envtopo_options.pop("components", None)
    else:
        envtopo_options.pop("components", None)
    title = envtopo_options.pop("title", None)
    if title is None or str(title).strip() == "":
        title = _envtopo_title(dataset)
    env_timerange = envtopo_options.pop("timerange", None)
    if env_timerange is None or numeric_vector(env_timerange).size != 2:
        env_timerange = [float(label_times[0]), float(label_times[-1])]
    result = envtopo(
        data_mean,
        prepared["weights"],
        chanlocs=prepared["chanlocs"],
        icawinv=prepared["maps"],
        timerange=env_timerange,
        limits=envtopo_options.pop("limits", None),
        limcontrib=envtopo_options.pop("limcontrib", None),
        compnums=compnums,
        compsplot=_first_int(envtopo_options.pop("compsplot", None), default=7),
        subcomps=envtopo_options.pop("subcomps", 0),
        sortvar=str(envtopo_options.pop("sortvar", "mp")),
        pvaf=str(envtopo_options.pop("pvaf", "") or ""),
        envmode=str(envtopo_options.pop("envmode", "avg")),
        sumenv=str(envtopo_options.pop("sumenv", "fill")),
        vert=envtopo_options.pop("vert", None),
        voffsets=envtopo_options.pop("voffsets", None),
        dispmaps=envtopo_options.pop("dispmaps", "on"),
        actscale=envtopo_options.pop("actscale", "off"),
        fillcolor=envtopo_options.pop("fillcolor", None),
        limcontribweight=float(envtopo_options.pop("limcontribweight", 1.2)),
        vertweight=float(envtopo_options.pop("vertweight", 2.0)),
        plotchans=envtopo_options.pop("plotchans", None),
        title=str(title),
        topoplot_options=topoplot_options,
    )
    history_range = timerange
    if history_range is None or history_range == []:
        history_range = [float(label_times[0]), float(label_times[-1])] if label_times.size else []
    eeg_name = "EEG" if subindices is None else f"EEG([{subindices[0]} {subindices[1]}])"
    command = history_command("pop_envtopo", history_range, eeg_name=eeg_name, **command_kwargs)
    show_figures(result.figure, plot=plot)
    return (result.figure, command) if return_com else result.figure


def pop_envtopo_dialog_spec(EEG: dict[str, Any] | list[dict[str, Any]], *, compare: bool = False) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_envtopo``."""
    dataset = EEG[-1] if isinstance(EEG, list) else EEG
    controls: list[ControlSpec] = []
    if compare:
        controls.extend(
            [
                ControlSpec("text", "Dataset indices to subtract (Ex: '1 2'-> 1-2)"),
                ControlSpec("edit", tag="subindices", value="2 1"),
            ]
        )
    controls.extend(
        [
            ControlSpec("text", "Enter time range (in ms) to plot:"),
            ControlSpec(
                "edit",
                tag="timerange",
                value=dialog_time_range(dataset),
            ),
            ControlSpec("text", "Enter time range (in ms) to rank component contributions:"),
            ControlSpec(
                "edit",
                tag="limcontrib",
                value=dialog_time_range(dataset),
            ),
            ControlSpec("text", "Number of largest contributing components to plot (7):"),
            ControlSpec("edit", tag="compsplot", value="7"),
            ControlSpec("text", "Else plot these component numbers only (Ex: 2:4,7):"),
            ControlSpec("edit", tag="components", value=""),
            ControlSpec("text", "Component numbers to remove from data before plotting:"),
            ControlSpec("edit", tag="subcomps", value=""),
            ControlSpec("text", "Plot title:"),
            ControlSpec("edit", tag="title", value=_envtopo_title(dataset)),
            ControlSpec("text", "Optional topoplot() and envtopo() arguments:"),
            ControlSpec("edit", tag="options", value="'electrodes','off'"),
        ]
    )
    geometry, geomvert = inputdlg2_geometry([control.string for control in controls if control.style == "text"])
    return DialogSpec(
        title="Plot component and ERP envelopes -- pop_envtopo()",
        controls=tuple(controls),
        geometry=geometry,
        geomvert=geomvert,
        function_name="pop_envtopo",
        eeglab_source="functions/popfunc/pop_envtopo.m",
        help_text="pophelp('pop_envtopo')",
        layout="supergui",
    )


def _run_gui(
    EEG: dict[str, Any] | list[dict[str, Any]], *, renderer: Any | None = None, compare: bool = False
) -> dict[str, Any] | None:
    result = inputgui(pop_envtopo_dialog_spec(EEG, compare=compare), renderer=renderer)
    if result is None:
        return None
    parsed: dict[str, Any] = {
        "timerange": numeric_vector(result.get("timerange", [])).tolist(),
        "options": {
            "components": numeric_vector(result.get("components", []), dtype=int).tolist(),
            "limcontrib": numeric_vector(result.get("limcontrib", [])).tolist(),
            "compsplot": numeric_vector(result.get("compsplot", []), dtype=int).tolist(),
            # Blank field -> 0 ("remove none"), matching EEGLAB; [] would mean "remove all but compnums".
            "subcomps": numeric_vector(result.get("subcomps", []), dtype=int).tolist() or 0,
            "title": str(result.get("title", "") or ""),
            "options": str(result.get("options", "") or ""),
        },
    }
    if compare:
        count = len(EEG) if isinstance(EEG, list) else 1
        parsed["subindices"] = _parse_subindices(result.get("subindices", ""), count)
    return parsed


def _envtopo_title(EEG: dict[str, Any]) -> str:
    name = str(EEG.get("setname") or "").strip()
    if name:
        return f"Largest ERP components of {name}"
    return "Largest ERP components"


def _index_pair(value: Any) -> tuple[int, int]:
    indices = numeric_vector(value, dtype=int)
    if indices.size < 2 or np.any(indices < 1):
        raise ValueError("pop_envtopo: enter two dataset indices to subtract, for example 2 1")
    return int(indices[0]), int(indices[1])


def _parse_subindices(value: Any, count: int) -> tuple[int, int]:
    first, second = _index_pair(value)
    if first > count or second > count:
        raise ValueError(f"pop_envtopo: dataset indices must be within 1..{count}")
    return first, second


def _component_mean(EEG: dict[str, Any], timerange: Any) -> dict[str, Any]:
    data, times = data_time_slice(EEG, timerange)
    icaweights = np.asarray(EEG.get("icaweights", []), dtype=float)
    icasphere = np.asarray(EEG.get("icasphere", []), dtype=float)
    if icaweights.size == 0 or icasphere.size == 0:
        raise ValueError("pop_envtopo requires ICA weights")
    icachansind = component_channel_indices(EEG, data.shape[0])
    data = data[icachansind, :, :]
    weights = finite_matmul(icaweights, icasphere)
    if weights.shape[1] != data.shape[0]:
        raise ValueError("ICA weights do not match EEG.icachansind channel count")
    maps = component_maps(EEG)
    return {
        "mean": np.nanmean(data, axis=2),
        "times": times,
        "weights": weights,
        "maps": maps,
        "chanlocs": _component_chanlocs(EEG, maps, icachansind),
    }


def _component_chanlocs(EEG: dict[str, Any], maps: np.ndarray, icachansind: np.ndarray) -> Any:
    chanlocs = chanlocs_as_list(EEG.get("chanlocs", []))
    if maps.shape[0] == len(chanlocs):
        return chanlocs
    if maps.shape[0] == icachansind.size and chanlocs and np.max(icachansind) < len(chanlocs):
        return [chanlocs[index] for index in icachansind]
    raise ValueError("EEG.icawinv must have one row per channel location or ICA channel")


# EEGLAB envtopo.m options (lines 200-228) not yet implemented in EEGPrep;
# reject them here instead of leaking them into topoplot().
_UNIMPLEMENTED_ENVTOPO_OPTIONS = frozenset(
    {
        "axisoff",
        "chanlocs",
        "colorfile",
        "colors",
        "figure",
        "fillcomp",
        "icaact",
        "icawinv",
        "plotproj",
        "topoarg",
    }
)
_ENVTOPO_OPTIONS = frozenset(
    {
        "actscale",
        "compnums",
        "components",
        "compsplot",
        "dispmaps",
        "envmode",
        "fillcolor",
        "limcontrib",
        "limcontribweight",
        "limits",
        "plotchans",
        "pvaf",
        "sortvar",
        "subcomps",
        "sumenv",
        "timerange",
        "title",
        "vert",
        "vertweight",
        "voffsets",
    }
)


def _split_envtopo_options(
    text_options: dict[str, Any], direct_options: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    merged = {**text_options, **direct_options}
    for key in merged:
        if key in _UNIMPLEMENTED_ENVTOPO_OPTIONS:
            raise ValueError(f"pop_envtopo: '{key}' is an EEGLAB envtopo option that EEGPrep does not implement yet.")
    env_opts = {key: value for key, value in merged.items() if key in _ENVTOPO_OPTIONS}
    topo_opts = {key: value for key, value in merged.items() if key not in _ENVTOPO_OPTIONS and key != "verbose"}
    return env_opts, topo_opts


def _first_int(value: Any, *, default: int) -> int:
    vector = numeric_vector(value, dtype=int)
    if vector.size == 0:
        return default
    return int(vector[0])


__all__ = ["pop_envtopo", "pop_envtopo_dialog_spec"]
