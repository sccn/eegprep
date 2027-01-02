"""Edit and plot STUDY component clusters."""

from __future__ import annotations

from typing import Any

from eegprep.functions.guifunc.inputdlg2 import inputdlg2
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.miscfunc.matlab_inputs import is_matlab_empty
from eegprep.functions.popfunc.plot_utils import numeric_vector, show_figures
from eegprep.functions.studyfunc._cluster_utils import (
    checked_study_and_datasets,
    cluster_at,
    cluster_command,
    cluster_list,
    first_cluster_set,
    sets_array,
    trailing_cluster_number,
)
from eegprep.functions.studyfunc.std_clustplot import std_clustplot
from eegprep.functions.studyfunc.std_dipplot import std_dipplot
from eegprep.functions.studyfunc.std_mergeclust import std_mergeclust
from eegprep.functions.studyfunc.std_movecomp import std_movecomp
from eegprep.functions.studyfunc.std_moveoutlier import std_moveoutlier
from eegprep.functions.studyfunc.std_rejectoutliers import std_rejectoutliers
from eegprep.functions.studyfunc.std_renameclust import std_renameclust
from eegprep.plugins.dipfit._utils import localized_components


ACTIONS = (
    "plot",
    "rename",
    "merge",
    "moveoutlier",
    "movecomp",
    "rejectoutliers",
    "create",
    "dipoles",
    "componentdipoles",
    "dipparams",
)
DIP_MODES = ("apart", "together", "multicolor", "centroid")


def pop_clustedit(
    STUDY: dict[str, Any] | None,
    ALLEEG: Any,
    clusters: Any = None,
    *,
    action: str = "plot",
    cluster: int | None = None,
    name: str = "",
    to_cluster: int | None = None,
    comps: Any = None,
    threshold: float = 3.0,
    dipmode: str | None = None,
    gui: bool = False,
    renderer: Any | None = None,
    return_com: bool = False,
) -> Any:
    """Run cluster edit and plotting actions on ``STUDY.cluster``."""
    study, datasets = checked_study_and_datasets(STUDY, ALLEEG)
    all_centroids = False
    if gui:
        result = inputgui(pop_clustedit_dialog_spec(study, datasets), renderer=renderer)
        if result is None:
            return (study, "", None) if return_com else study
        action = _action_from_gui(result.get("action"))
        explicit_cluster = _optional_int(result.get("cluster"))
        list_cluster = _cluster_from_list_selection(study, result.get("clus_list"))
        component_cluster, component_positions = _components_from_list_selection(study, result.get("clust_comp"))
        cluster = explicit_cluster
        if cluster is None and action in {"moveoutlier", "movecomp", "componentdipoles"}:
            cluster = component_cluster
        if cluster is None:
            cluster = list_cluster
        to_cluster = _optional_int(result.get("to_cluster"))
        comps = numeric_vector(result.get("comps", []), dtype=int).tolist() or component_positions
        explicit_clusters = numeric_vector(result.get("clusters", []), dtype=int).tolist()
        clus_list_values = numeric_vector(result.get("clus_list"), dtype=int)
        all_centroids = not explicit_clusters and (clus_list_values.size == 0 or bool((clus_list_values == 1).any()))
        clusters = explicit_clusters or _clusters_from_list_selection(study, result.get("clus_list"))
        name = str(result.get("name") or name)
        threshold = _optional_float(result.get("threshold"), threshold)
        cancelled = (study, "", None) if return_com else study
        if action in {"create", "rename"} and not name:
            if action == "rename" and (
                cluster is None
                or cluster == 1
                or cluster_list(study)[cluster - 1]["name"].lower().startswith(("outlier", "notclust"))
            ):
                return cancelled
            reply = inputdlg2(
                "Cluster name", "Rename cluster" if action == "rename" else "Create new cluster", renderer=renderer
            )
            if not reply:
                return cancelled
            name = reply[0].strip() or "Cls"
        elif action == "movecomp" and to_cluster is None:
            targets = cluster_list(study)
            if cluster is None or cluster == 1 or not comps or targets[cluster - 1]["child"]:
                return cancelled
            options = [
                n
                for n in range(2, len(targets) + 1)
                if n != cluster
                and not targets[n - 1]["child"]
                and not targets[n - 1]["name"].lower().startswith(("parentcluster", "outlier", "notclust"))
            ]
            if not options:
                return cancelled
            target = inputgui(
                DialogSpec(
                    title="Reassign selected components",
                    function_name="pop_clustedit",
                    eeglab_source="functions/studyfunc/pop_clustedit.m",
                    layout="supergui",
                    geometry=((1,),),
                    controls=(
                        ControlSpec(
                            "listbox", "|".join(targets[n - 1]["name"] for n in options), tag="destination", value=1
                        ),
                    ),
                ),
                renderer=renderer,
            )
            if target is None:
                return cancelled
            to_cluster = options[int(target["destination"]) - 1]
        elif action == "dipparams":
            stored_mode = str(((study.get("etc") or {}).get("dipparams") or {}).get("mode") or "").strip().lower()
            mode_value = DIP_MODES.index(stored_mode) + 1 if stored_mode in DIP_MODES else 1
            selected = inputgui(
                DialogSpec(
                    title="Dipole plot parameters",
                    function_name="pop_clustedit",
                    eeglab_source="functions/studyfunc/pop_clustedit.m",
                    layout="supergui",
                    geometry=((1, 2),),
                    controls=(
                        ControlSpec("text", "Display mode"),
                        ControlSpec("popupmenu", "|".join(DIP_MODES), tag="mode", value=mode_value),
                    ),
                ),
                renderer=renderer,
            )
            if selected is None:
                return cancelled
            dipmode = DIP_MODES[int(selected["mode"]) - 1]

    figure = None
    command_kwargs = {"action": action}
    if action == "plot":
        study, _plot_command, figure = std_clustplot(study, datasets, clusters=clusters, return_com=True)
        command_kwargs["clusters"] = clusters
    elif action == "create":
        values = cluster_list(study)
        number = 1 + max((int(trailing_cluster_number(c["name"]) or 0) for c in values), default=0)
        parent = values[int(study.get("etc", {}).get("preclust", {}).get("clustlevel", 1)) - 1]
        child_name = f"{name or 'Cls'} {number}"
        parent["child"].append(child_name)
        values.append(
            {
                "name": child_name,
                "parent": [parent["name"]],
                "child": [],
                "sets": [],
                "comps": [],
                "algorithm": [],
                "preclust": {"preclustdata": []},
            }
        )
        study["cluster"] = values
        study["saved"] = "no"
        command_kwargs["name"] = name
    elif action == "dipparams":
        mode = str(dipmode or "").strip().lower()
        if mode not in DIP_MODES:
            raise ValueError(f"dipparams requires dipmode in {', '.join(DIP_MODES)}")
        study.setdefault("etc", {}).setdefault("dipparams", {})["mode"] = mode
        command_kwargs["dipmode"] = mode
    elif action == "dipoles":
        if all_centroids or clusters is None or (isinstance(clusters, str) and clusters.lower() == "all"):
            selected_clusters = _dipole_all_clusters(study)
            if not selected_clusters:
                raise ValueError("No STUDY clusters are available to plot")
        else:
            selected_clusters = clusters
        study, _, figures = std_dipplot(
            study,
            datasets,
            clusters=selected_clusters,
            mode=study.get("etc", {}).get("dipparams", {}).get("mode"),
        )
        show_figures(figures)
        figure = figures[0] if figures else None
        command_kwargs["clusters"] = selected_clusters
    elif action == "componentdipoles":
        if cluster is None:
            raise ValueError("componentdipoles requires a cluster index")
        if is_matlab_empty(cluster_at(study, int(cluster)).get("dipole")):
            study, _, _ = std_dipplot(study, datasets, clusters=[cluster], plot=False)
        _, _, figures = std_dipplot(
            study,
            datasets,
            clusters=[cluster],
            comps=comps,
            mode="comps",
        )
        show_figures(figures)
        figure = figures[0] if figures else None
        command_kwargs.update({"cluster": cluster, "comps": comps})
    elif action == "rename":
        if cluster is None:
            raise ValueError("rename requires a cluster index")
        study = std_renameclust(study, datasets, cluster, name)
        command_kwargs.update({"cluster": cluster, "name": name})
    elif action == "merge":
        merge_indices = clusters if clusters else []
        study = std_mergeclust(study, datasets, merge_indices, name or "Cls")
        command_kwargs.update({"clusters": merge_indices, "name": name or "Cls"})
    elif action == "moveoutlier":
        if cluster is None:
            raise ValueError("moveoutlier requires a cluster index")
        study = std_moveoutlier(study, datasets, cluster, comps or [])
        command_kwargs.update({"cluster": cluster, "comps": comps or []})
    elif action == "movecomp":
        if cluster is None or to_cluster is None:
            raise ValueError("movecomp requires source and target clusters")
        study = std_movecomp(study, datasets, cluster, to_cluster, comps or [])
        command_kwargs.update({"cluster": cluster, "to_cluster": to_cluster, "comps": comps or []})
    elif action == "rejectoutliers":
        study = std_rejectoutliers(study, datasets, clusters or "all", threshold)
        command_kwargs.update({"clusters": clusters or "all", "threshold": threshold})
    else:
        raise ValueError(f"Unknown pop_clustedit action: {action}")

    command = cluster_command("pop_clustedit", ("STUDY",), "STUDY", "ALLEEG", **command_kwargs)
    return (study, command, figure) if return_com else study


def pop_clustedit_dialog_spec(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None = None) -> DialogSpec:
    """Return the EEGLAB-like cluster editing dialog spec."""
    design_names = _design_names(STUDY)
    current_design = int(STUDY.get("currentdesign") or 1)
    show_options = _cluster_list_options(STUDY)
    component_options = _component_list_options(STUDY)
    has_dipoles = any(localized_components(eeg) for eeg in ALLEEG or [])
    controls = [
        ControlSpec("text", "Select design:", font_weight="bold"),
        ControlSpec("popupmenu", "|".join(design_names), tag="design", value=current_design, font_weight="bold"),
        ControlSpec("spacer"),
        ControlSpec("text", "Select cluster to plot", font_weight="bold"),
        ControlSpec("spacer"),
        ControlSpec("text", "Select component to plot        ", font_weight="bold"),
        ControlSpec("listbox", "|".join(show_options), tag="clus_list", value=[1]),
        _clustedit_button("STATS", "plot", "stats"),
        ControlSpec("listbox", "|".join(component_options), tag="clust_comp", value=[1]),
        _clustedit_button("Plot scalp maps", "plot", "plot_clus_maps", enabled=False),
        ControlSpec("spacer"),
        _clustedit_button("Plot scalp map(s)", "plot", "plot_comp_maps", enabled=False),
        _clustedit_button("Plot dipoles", "dipoles", "plot_clus_dip", enabled=has_dipoles),
        _clustedit_button("Params", "dipparams", "dip_params", enabled=has_dipoles),
        _clustedit_button("Plot dipole(s)", "componentdipoles", "plot_comp_dip", enabled=has_dipoles),
        _clustedit_button("Plot ERPs", "plot", "plot_clus_erp", enabled=False),
        _clustedit_button("Params", "plot", "erp_params", enabled=False),
        _clustedit_button("Plot ERP(s)", "plot", "plot_comp_erp", enabled=False),
        _clustedit_button("Plot spectra", "plot", "plot_clus_spectra", enabled=False),
        _clustedit_button("Params", "plot", "spec_params", enabled=False),
        _clustedit_button("Plot spectra", "plot", "plot_comp_spectra", enabled=False),
        _clustedit_button("Plot ERPimage", "plot", "plot_clus_erpimage", enabled=False),
        _clustedit_button("Params", "plot", "erpimage_params", enabled=False),
        _clustedit_button("Plot ERPimage(s)", "plot", "plot_comp_erpimage", enabled=False),
        _clustedit_button("Plot ERSPs", "plot", "plot_clus_ersp", enabled=False),
        ControlSpec("pushbutton", "Params", tag="ersp_params", enabled=False, vertexpand=2.1),
        _clustedit_button("Plot ERSP(s)", "plot", "plot_comp_ersp", enabled=False),
        _clustedit_button("Plot ITCs", "plot", "plot_clus_itc", enabled=False),
        ControlSpec("spacer"),
        _clustedit_button("Plot ITC(s)", "plot", "plot_comp_itc", enabled=False),
        ControlSpec("text", tag="action", visible=False),
        _clustedit_button("Create new cluster", "create", "create_cluster"),
        ControlSpec("spacer"),
        _clustedit_button("Reassign selected component(s)", "movecomp", "move_comp"),
        _clustedit_button("Rename selected cluster", "rename", "rename_cluster"),
        ControlSpec("spacer"),
        _clustedit_button("Remove selected outlier comps.", "moveoutlier", "move_outlier"),
    ]
    return DialogSpec(
        title="View and edit current component clusters -- pop_clustedit()",
        controls=tuple(controls),
        geometry=(
            (0.8, 3),
            (1,),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1, 0.35, 1),
            (1,),
            (1, 0.35, 1),
            (1, 0.35, 1),
        ),
        function_name="pop_clustedit",
        eeglab_source="functions/studyfunc/pop_clustedit.m",
        help_text="pop_clustedit",
        layout="supergui",
        geomvert=(1, 0.5, 1, 3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1),
    )


def _action_from_gui(value: Any) -> str:
    if isinstance(value, str) and value in ACTIONS:
        return value
    try:
        index = int(value) - 1
    except (TypeError, ValueError):
        index = 0
    return ACTIONS[index] if 0 <= index < len(ACTIONS) else "plot"


def _optional_int(value: Any) -> int | None:
    values = numeric_vector(value, dtype=int)
    return int(values[0]) if values.size else None


def _optional_float(value: Any, default: float) -> float:
    values = numeric_vector(value, dtype=float)
    return float(values[0]) if values.size else float(default)


def _clustedit_button(label: str, action: str, tag: str, *, enabled: bool = True) -> ControlSpec:
    return ControlSpec(
        "pushbutton",
        label,
        tag=tag,
        enabled=enabled,
        callback=CallbackSpec("set_value", {"source": tag, "target": "action", "value": action}),
    )


def _design_names(study: dict[str, Any]) -> list[str]:
    designs = study.get("design") or []
    if isinstance(designs, dict):
        designs = [designs]
    names = [str(design.get("name") or f"STUDY.design {index}") for index, design in enumerate(designs, start=1)]
    return names or ["STUDY.design 1"]


def _cluster_list_options(study: dict[str, Any]) -> list[str]:
    options = ["All cluster centroids"]
    for cluster in cluster_list(study):
        name = str(cluster.get("name") or "Cluster")
        count = len(cluster.get("comps") or [])
        indent = "   " if cluster.get("parent") else ""
        options.append(f"{indent}{name} ({count} ICs)")
    return options


def _component_list_options(study: dict[str, Any]) -> list[str]:
    options = []
    clusters = cluster_list(study)
    datasetinfo = study.get("datasetinfo") or []
    for cluster in clusters[1:] or clusters:
        name = str(cluster.get("name") or "Cluster")
        sets = sets_array(cluster.get("sets"))
        comps = list(cluster.get("comps") or [])
        for row, comp in enumerate(comps, start=1):
            study_set = first_cluster_set(sets, row - 1) if sets.size and row - 1 < sets.shape[1] else 1
            subject = _subject_label(datasetinfo, study_set)
            options.append(f"'{name}' comp. {row} ({subject} IC{int(comp)})")
    return options or ["No components"]


def _subject_label(datasetinfo: Any, study_set: int) -> str:
    if (
        isinstance(datasetinfo, list)
        and 1 <= study_set <= len(datasetinfo)
        and isinstance(datasetinfo[study_set - 1], dict)
    ):
        return str(datasetinfo[study_set - 1].get("subject") or f"S{study_set:02d}")
    return f"S{study_set:02d}"


def _dipole_all_clusters(study: dict[str, Any]) -> list[int]:
    return [
        index
        for index, entry in enumerate(cluster_list(study)[1:], start=2)
        if entry["comps"] and not entry["name"].lower().startswith(("parentcluster", "outlier", "notclust"))
    ]


def _clusters_from_list_selection(study: dict[str, Any], selection: Any) -> list[int]:
    indices = numeric_vector(selection, dtype=int)
    if indices.size == 0:
        return []
    clusters = list(range(1, len(cluster_list(study)) + 1))
    if bool((indices == 1).any()):
        return clusters
    return [clusters[index - 2] for index in indices.tolist() if 2 <= index <= len(clusters) + 1]


def _cluster_from_list_selection(study: dict[str, Any], selection: Any) -> int | None:
    clusters = _clusters_from_list_selection(study, selection)
    return clusters[0] if clusters else None


def _components_from_list_selection(study: dict[str, Any], selection: Any) -> tuple[int | None, list[int]]:
    rows = numeric_vector(selection, dtype=int)
    if rows.size == 0:
        return None, []
    row_map = _component_row_map(study)
    selected_clusters = []
    positions = []
    for row in rows.tolist():
        if 1 <= int(row) <= len(row_map):
            cluster_index, component_position = row_map[int(row) - 1]
            if cluster_index not in selected_clusters:
                selected_clusters.append(cluster_index)
            positions.append(component_position)
    if not positions:
        return None, []
    if len(selected_clusters) > 1:
        raise ValueError("Selected components must belong to one source cluster")
    return selected_clusters[0], positions


def _component_row_map(study: dict[str, Any]) -> list[tuple[int, int]]:
    clusters = cluster_list(study)
    if not clusters:
        return []
    source = clusters[1:] or clusters
    start_index = 2 if clusters[1:] else 1
    rows: list[tuple[int, int]] = []
    for cluster_index, cluster in enumerate(source, start=start_index):
        for component_position, _component in enumerate(cluster.get("comps") or [], start=1):
            rows.append((cluster_index, component_position))
    return rows


__all__ = ["pop_clustedit", "pop_clustedit_dialog_spec"]
