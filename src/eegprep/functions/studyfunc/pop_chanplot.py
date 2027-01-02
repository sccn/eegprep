"""Plot STUDY channel and component measures."""

from __future__ import annotations

from copy import deepcopy
from functools import partial
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.miscfunc.matlab_inputs import is_matlab_empty
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc.eeg_chanunit import eeg_chanunit
from eegprep.functions.popfunc.plot_utils import (
    as_eeg_list,
    channel_labels,
    eeg_epoch_data,
    eeg_times_ms,
    numeric_vector,
    python_literal,
    show_figures,
)
from eegprep.functions.studyfunc._std_measureplot import (
    LINE_MEASURES,
    _line_ylabel,
    _study_signal_unit,
    plot_measure_data,
)
from eegprep.functions.studyfunc._study_utils import (
    MEASURE_DATA_FIELDS,
    align_component_cache,
    all_channels_requested,
    channel_groups_holding,
)
from eegprep.functions.studyfunc.std_readdata import component_measure_axis, component_measure_selection, std_readdata


MEASURE_OPTIONS = ("erp", "spec", "ersp", "itc")


def pop_chanplot(
    STUDY: dict[str, Any] | None = None,
    ALLEEG: Any = None,
    *,
    channels: Any = None,
    components: Any = None,
    measure: str = "erp",
    mode: str = "channels",
    gui: bool = False,
    renderer: Any | None = None,
    plot: str | bool = "on",
    return_com: bool = False,
):
    """Plot precomputed STUDY channel or component measures.

    Pass ``plot='off'`` to build and return the figure without opening a window.
    """
    if STUDY is None:
        raise ValueError("pop_chanplot requires a STUDY structure")
    datasets = as_eeg_list(ALLEEG)
    if not datasets:
        raise ValueError("pop_chanplot requires ALLEEG datasets")
    if gui:
        plots: list[tuple[dict[str, Any], str, Any]] = []
        answer = inputgui(pop_chanplot_dialog_spec(STUDY, datasets, plots=plots, plot=plot), renderer=renderer)
        if answer is None or not plots:
            return (STUDY, "", None) if return_com else STUDY
        last_selection, _, fig = plots[-1]
        command = "\n".join(entry[1] for entry in plots)
    else:
        last_selection, command, fig = _plot_measure(
            STUDY,
            datasets,
            channels=channels,
            components=components,
            measure=measure,
            mode=mode,
            plot=plot,
        )
    study = deepcopy(STUDY)
    etc = study.get("etc") if isinstance(study.get("etc"), dict) else {}
    study["etc"] = {**etc, "last_chanplot": last_selection}
    return (study, command, fig) if return_com else study


def _plot_measure(
    study: dict[str, Any],
    datasets: list[dict[str, Any]],
    *,
    channels: Any,
    components: Any,
    measure: str,
    mode: str,
    plot: str | bool,
) -> tuple[dict[str, Any], str, Any]:
    measure = _measure_name(measure)
    mode = _mode_name(mode)
    if mode == "channels":
        fig, selected = _plot_channel_measure(study, datasets, channels, measure)
        last_selection = {"measure": measure, "mode": mode, "channels": selected}
    else:
        fig, selected = _plot_component_measure(study, datasets, components, measure)
        last_selection = {"measure": measure, "mode": mode, "components": selected}
    command = _history_command(channels=channels, components=components, measure=measure, mode=mode)
    show_figures(fig, plot=plot)
    return last_selection, command, fig


def pop_chanplot_dialog_spec(
    STUDY: dict[str, Any],
    ALLEEG: Any,
    *,
    plots: list[tuple[dict[str, Any], str, Any]] | None = None,
    plot: str | bool = "on",
) -> DialogSpec:
    """Return the STUDY measure plotting dialog spec."""
    datasets = as_eeg_list(ALLEEG)
    recorded = [] if plots is None else plots
    labels = channel_labels(datasets[0]) if datasets else []
    design_names = _design_names(STUDY)
    group_names = [str(group["name"]) for group in STUDY.get("changrp", []) if group.get("name")]
    channel_options = [f"All {label}" for label in group_names or labels]
    subjects = _subject_options(STUDY)
    subject_options = (
        [subjects[0], *(f"{subject} {(group_names or labels)[0]}" for subject in subjects[1:])]
        if channel_options
        else subjects
    )
    available = {
        measure: _has_cached_channels(STUDY, measure) or _has_cached_components(STUDY, measure)
        for measure in MEASURE_OPTIONS
    }

    def plot_selected(measure: str, values: dict[str, Any], _update: Any) -> None:
        rows = numeric_vector(values.get("chan_list", []), dtype=int).tolist()
        mode = (
            "components"
            if not _has_cached_channels(STUDY, measure) and _has_cached_components(STUDY, measure)
            else "channels"
        )
        recorded.append(
            _plot_measure(STUDY, datasets, channels=rows, components=[], measure=measure, mode=mode, plot=plot)
        )

    def _plot_button(label: str, measure: str, tag: str, *, enabled: bool = True) -> ControlSpec:
        return ControlSpec(
            "pushbutton",
            label,
            tag=tag,
            enabled=enabled,
            callback=CallbackSpec(
                "run_dialog_action",
                {"button": tag, "function": "pop_chanplot", "action": partial(plot_selected, measure)},
            ),
        )

    return DialogSpec(
        title="View and edit current channels -- pop_chanplot()",
        controls=(
            ControlSpec("text", "Select design:", font_weight="bold"),
            ControlSpec(
                "popupmenu",
                "|".join(design_names),
                tag="design",
                value=int(STUDY.get("currentdesign") or 1),
                font_weight="bold",
            ),
            ControlSpec("spacer"),
            ControlSpec("text", "Select channel to plot", font_weight="bold"),
            ControlSpec("pushbutton", "Sel. all", tag="select_all_channels"),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec("text", "Select subject(s) to plot", font_weight="bold"),
            ControlSpec(
                "listbox",
                "|".join(channel_options),
                tag="chan_list",
                value=[1],
                callback=CallbackSpec(
                    "study_channel_subjects",
                    {
                        "source": "chan_list",
                        "target": "chan_onechan",
                        "select_all": "select_all_channels",
                        "subjects": subjects,
                        "labels": group_names or labels,
                    },
                ),
            ),
            ControlSpec("pushbutton", "STATS\nparams", tag="stats"),
            ControlSpec("listbox", "|".join(subject_options), tag="chan_onechan", value=[1]),
            _plot_button("Plot ERPs", "erp", "plot_chan_erp", enabled=available["erp"]),
            _params_button("erp_params", enabled=available["erp"]),
            _plot_button("Plot ERP(s)", "erp", "plot_onechan_erp", enabled=available["erp"]),
            _plot_button("Plot spectra", "spec", "plot_chan_spectra", enabled=available["spec"]),
            _params_button("spec_params", enabled=available["spec"]),
            _plot_button("Plot spectra", "spec", "plot_onechan_spectra", enabled=available["spec"]),
            _plot_button("Plot ERPimage", "erpimage", "plot_chan_erpimage", enabled=False),
            _params_button("erpimage_params", enabled=False),
            _plot_button("Plot ERPimage(s)", "erpimage", "plot_onechan_erpimage", enabled=False),
            _plot_button("Plot ERSPs", "ersp", "plot_chan_ersp", enabled=available["ersp"]),
            # pop_chanplot.m line 228: this button covers the ERSP row and the ITC row
            ControlSpec("pushbutton", "Params", tag="ersp_params", enabled=available["ersp"], vertexpand=2.15),
            _plot_button("Plot ERSP(s)", "ersp", "plot_onechan_ersp", enabled=available["ersp"]),
            _plot_button("Plot ITCs", "itc", "plot_chan_itc", enabled=available["itc"]),
            ControlSpec("spacer"),
            _plot_button("Plot ITC(s)", "itc", "plot_onechan_itc", enabled=available["itc"]),
        ),
        geometry=(
            (0.8, 3),
            (1,),
            (0.6, 0.35, 0.1, 0.1, 0.9),
            (0.9, 0.35, 0.9),
            (0.9, 0.35, 0.9),
            (0.9, 0.35, 0.9),
            (0.9, 0.35, 0.9),
            (0.9, 0.35, 0.9),
            (0.9, 0.35, 0.9),
        ),
        function_name="pop_chanplot",
        eeglab_source="functions/studyfunc/pop_chanplot.m",
        help_text="pophelp('pop_chanplot')",
        layout="supergui",
        geomvert=(1, 0.5, 1, 5, 1, 1, 1, 1, 1),
        known_differences=(
            "The right column plot buttons draw the same average across subjects as the left column buttons and ignore "
            "the subject selection.",
            "The design menu and the Params and STATS buttons do not change plots yet.",
        ),
    )


def _plot_channel_measure(
    study: dict[str, Any], datasets: list[dict[str, Any]], channels: Any, measure: str
) -> tuple[Any, list[int]]:
    groups = channel_groups_holding(study, MEASURE_DATA_FIELDS[measure])
    if groups:
        if all_channels_requested(channels):
            channels = "channels"
        else:
            groups = _cached_channel_groups(study, channels)
        _study, data, x_axis, y_axis = std_readdata(study, datasets, datatype=measure, channels=channels)
        labels = [str(group.get("name") or "channel") for group in groups]
        unit = (
            _study_signal_unit(_study, datasets, tuple(range(1, len(_study["datasetinfo"]) + 1)), labels)
            if measure in LINE_MEASURES
            else "uV"
        )
        fig = plot_measure_data(
            data,
            measure,
            x_axis,
            y_axis,
            title=str(study.get("name") or "STUDY channel measures"),
            line_labels=labels,
            unit=unit,
        )
        dataset_labels = channel_labels(datasets[0]) if datasets else []
        return fig, [_group_channel_index(group, index, dataset_labels) for index, group in enumerate(groups, start=1)]
    if measure != "erp":
        raise ValueError(f"{measure.upper()} channel measures have not been precomputed")
    fig, selected = _plot_loaded_erp(study, datasets, channels)
    return fig, selected


def _plot_component_measure(
    study: dict[str, Any], datasets: list[dict[str, Any]], components: Any, measure: str
) -> tuple[Any, list[int]]:
    parent = (study.get("cluster") or [{}])[0]
    field = MEASURE_DATA_FIELDS[measure]
    aligned = None
    if field in parent:
        raw_data = np.asarray(parent[field], dtype=float)
        aligned = align_component_cache(study, parent, raw_data, measure.upper())
        component_axis = aligned.component_axis
    else:
        component_axis = component_measure_axis(parent, 0)
    positions = component_measure_selection(components, component_axis)
    selected = component_axis[positions].astype(int).tolist()
    _study, data, x_axis, y_axis = std_readdata(study, datatype=measure, clusters=1, components=components)
    unit = "uV"
    if measure in LINE_MEASURES and aligned is not None:
        selected_data = aligned.data[:, positions, ...]
        active_sets = tuple(idx + 1 for idx in range(selected_data.shape[0]) if not np.isnan(selected_data[idx]).all())
        unit = _study_signal_unit(_study, datasets, active_sets)
    fig = plot_measure_data(
        data,
        measure,
        x_axis,
        y_axis,
        title=str(study.get("name") or f"STUDY component {measure.upper()}"),
        line_labels=[f"IC {index}" for index in selected],
        unit=unit,
    )
    return fig, selected


def _params_button(tag: str, *, enabled: bool = True) -> ControlSpec:
    return ControlSpec("pushbutton", "Params", tag=tag, enabled=enabled)


def _design_names(study: dict[str, Any]) -> list[str]:
    designs = study.get("design") or []
    if isinstance(designs, dict):
        designs = [designs]
    return [str(design.get("name") or f"STUDY.design {index}") for index, design in enumerate(designs, start=1)] or [
        "STUDY.design 1"
    ]


def _subject_options(study: dict[str, Any]) -> list[str]:
    # pop_chanplot.m lines 379 and 405 list the cases of the current design
    designs = study.get("design") or []
    if isinstance(designs, dict):
        designs = [designs]
    current = int(study.get("currentdesign") or 1)
    design = designs[current - 1] if 1 <= current <= len(designs) else {}
    cases = design.get("cases")
    values = cases.get("value") if isinstance(cases, dict) else None
    if is_matlab_empty(values):
        values = study.get("subject")
    subjects = [] if is_matlab_empty(values) else [str(value) for value in values if str(value)]
    return ["All subjects", *subjects] if subjects else ["All subjects"]


def _plot_loaded_erp(study: dict[str, Any], datasets: list[dict[str, Any]], channels: Any) -> tuple[Any, list[int]]:
    _validate_time_grid(datasets)
    selected = _selected_channels(channels, int(datasets[0].get("nbchan", 0) or 0))
    times = eeg_times_ms(datasets[0])
    fig, ax = plt.subplots(figsize=(8, 4.5))
    labels = channel_labels(datasets[0])
    for channel in selected:
        erps = []
        for eeg in datasets:
            if int(eeg.get("trials", 1) or 1) <= 1:
                raise ValueError("pop_chanplot ERP measure plotting requires epoched datasets")
            erps.append(np.nanmean(eeg_epoch_data(eeg)[channel, :, :], axis=1))
        ax.plot(times, np.nanmean(np.stack(erps, axis=0), axis=0), label=labels[channel])
    sensors = [
        locs[int(channel)] if int(channel) < len(locs) else {}
        for eeg in datasets
        for locs in (chanlocs_as_list(eeg.get("chanlocs")),)
        for channel in selected
    ]
    ax.axhline(0, color="0.7", linewidth=0.6)
    ax.set_xlabel("Time (ms)")
    ax.set_ylabel(_line_ylabel("erp", eeg_chanunit(sensors)))
    ax.set_title(str(study.get("name") or "STUDY channel ERP"))
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    return fig, (selected + 1).tolist()


def _has_cached_channels(study: dict[str, Any], measure: str) -> bool:
    return bool(channel_groups_holding(study, MEASURE_DATA_FIELDS[measure]))


def _has_cached_components(study: dict[str, Any], measure: str) -> bool:
    clusters = study.get("cluster") or []
    parent = clusters[0] if clusters and isinstance(clusters[0], dict) else {}
    return MEASURE_DATA_FIELDS[measure] in parent


def _cached_channel_groups(study: dict[str, Any], channels: Any) -> list[dict[str, Any]]:
    groups = [group for group in study.get("changrp") or [] if isinstance(group, dict)]
    if not groups:
        raise ValueError("No channel measures are stored in STUDY.changrp")
    if isinstance(channels, str):
        try:
            vector = numeric_vector(channels, dtype=int)
        except ValueError:
            return _cached_channel_groups_by_name(groups, [channels])
    elif isinstance(channels, (list, tuple)) and all(isinstance(item, str) for item in channels):
        return _cached_channel_groups_by_name(groups, channels)
    else:
        vector = numeric_vector(channels, dtype=int)
    if vector.size == 0:
        return groups
    if np.any(vector < 1) or np.any(vector > len(groups)):
        raise ValueError(f"channels must be 1-based and within 1..{len(groups)}")
    return [groups[int(index) - 1] for index in vector]


def _cached_channel_groups_by_name(groups: list[dict[str, Any]], channels: list[str]) -> list[dict[str, Any]]:
    lookup = {str(group.get("name") or "").lower(): group for group in groups}
    missing = [label for label in channels if label.lower() not in lookup]
    if missing:
        raise ValueError(f"Unknown precomputed channel group(s): {', '.join(missing)}")
    return [lookup[label.lower()] for label in channels]


def _first_group_index(value: Any) -> int | None:
    if value is None or isinstance(value, (str, bytes, dict, bool)):
        return None
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.ravel().tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_group_index(item)
            if found is not None:
                return found
        return None
    if isinstance(value, (int, float, np.integer, np.floating)) and np.isfinite(value):
        return int(value)
    return None


def _first_group_label(value: Any) -> str:
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        value = value.ravel().tolist()
    if isinstance(value, (list, tuple)):
        for item in value:
            found = _first_group_label(item)
            if found:
                return found
    return ""


def _group_channel_index(group: dict[str, Any], fallback: int, labels: list[str] | tuple[str, ...] = ()) -> int:
    index = _first_group_index(group.get("inds"))
    if index is not None:
        return index
    if labels:
        lookup = {label.lower(): pos for pos, label in enumerate(labels, start=1)}
        for candidate in (_first_group_label(group.get("name")), _first_group_label(group.get("channels"))):
            if candidate and candidate.lower() in lookup:
                return lookup[candidate.lower()]
    return fallback


def _selected_channels(values: Any, count: int) -> np.ndarray:
    vector = numeric_vector(values, dtype=int)
    if vector.size == 0:
        return np.arange(count)
    if np.any(vector < 1) or np.any(vector > count):
        raise ValueError(f"channels must be 1-based and within 1..{count}")
    return vector - 1


def _validate_time_grid(datasets: list[dict[str, Any]]) -> None:
    reference = (
        int(datasets[0].get("pnts", 0) or 0),
        float(datasets[0].get("srate", 0) or 0),
        float(datasets[0].get("xmin", 0) or 0),
        float(datasets[0].get("xmax", 0) or 0),
    )
    for index, eeg in enumerate(datasets[1:], start=2):
        candidate = (
            int(eeg.get("pnts", 0) or 0),
            float(eeg.get("srate", 0) or 0),
            float(eeg.get("xmin", 0) or 0),
            float(eeg.get("xmax", 0) or 0),
        )
        if candidate != reference:
            raise ValueError(f"Dataset {index} does not share the same time grid")


def _measure_name(value: Any) -> str:
    text = str(value or "erp").lower()
    aliases = {"spectrum": "spec", "spectra": "spec"}
    text = aliases.get(text, text)
    if text not in MEASURE_OPTIONS:
        raise ValueError("measure must be 'erp', 'spec', 'ersp', or 'itc'")
    return text


def _mode_name(value: Any) -> str:
    text = str(value or "channels").lower()
    if text not in {"channels", "components"}:
        raise ValueError("mode must be 'channels' or 'components'")
    return text


def _history_command(*, channels: Any, components: Any, measure: str, mode: str) -> str:
    pieces = ["STUDY", "ALLEEG"]
    kwargs = {
        "channels": channels,
        "components": components,
        "measure": measure,
        "mode": mode,
    }
    rendered = [python_literal(piece) if piece not in {"STUDY", "ALLEEG"} else piece for piece in pieces]
    rendered.extend(f"{key}={python_literal(value)}" for key, value in kwargs.items() if not _is_empty_arg(value))
    return f"STUDY = pop_chanplot({', '.join(rendered)})"


def _is_empty_arg(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, np.ndarray):
        return value.size == 0
    if isinstance(value, (list, tuple)):
        return len(value) == 0
    return False


__all__ = ["pop_chanplot", "pop_chanplot_dialog_spec"]
