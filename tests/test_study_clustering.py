from __future__ import annotations

import ast
from copy import deepcopy
import logging
from pathlib import Path

import numpy as np
import pytest
from matplotlib import pyplot as plt

from eegprep.functions.guifunc.spec import controls_by_tag
from tests.fixtures import shared_ica_study
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.functions.studyfunc.std_preclust import std_preclust
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.miscfunc.kmeans_st import kmeans_st
from eegprep.functions.sigprocfunc.kmeanscluster import kmeanscluster
from eegprep.functions.studyfunc._cluster_utils import ensure_parent_cluster, shared_cluster_components
from eegprep.functions.studyfunc import pop_clustedit as clustedit_module
from eegprep.functions.studyfunc.pop_clust import pop_clust, pop_clust_dialog_spec
from eegprep.functions.studyfunc.pop_clustedit import pop_clustedit, pop_clustedit_dialog_spec
from eegprep.functions.studyfunc.pop_preclust import pop_preclust
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.optimal_kmeans import optimal_kmeans
from eegprep.functions.studyfunc.robust_kmeans import robust_kmeans
from eegprep.functions.studyfunc.std_apcluster import std_apcluster
from eegprep.functions.studyfunc.std_centroid import std_centroid
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_createclust import std_createclust
from eegprep.functions.studyfunc.std_findoutlierclust import std_findoutlierclust
from eegprep.functions.studyfunc.std_mergeclust import std_mergeclust
from eegprep.functions.studyfunc.std_movecomp import std_movecomp
from eegprep.functions.studyfunc.std_moveoutlier import std_moveoutlier
from eegprep.functions.studyfunc.std_precomp import std_precomp
from eegprep.functions.studyfunc.std_rejectoutliers import std_rejectoutliers
from eegprep.functions.studyfunc.std_substudy import std_substudy
from eegprep.functions.studyfunc.std_topoplot import std_topoplot
from tests.eeglab_tests.backend import call_matlab


_INITIAL_CENTROID_OBSERVATIONS = np.array(
    [
        [0.0, 10.0],
        [0.0, 0.0],
        [0.2, 10.1],
        [-0.1, 9.7],
        [0.3, 0.2],
        [-0.2, 0.4],
    ]
)
_SAMPLE_EPOCHS = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"


def _check_shared_parent(study, sets, comps):
    parent = study["cluster"][0]
    np.testing.assert_array_equal(parent["sets"], sets)
    np.testing.assert_array_equal(parent["comps"], comps)


def _check_shared_preclust(sets, comps):
    fresh, datasets = shared_ica_study(_SAMPLE_EPOCHS)
    study, alleeg = std_precomp(fresh, datasets, "components", scalp="on", erp="on", recompute="on")
    _check_shared_parent(study, sets, comps)
    options = ["scalp", "npca", 5, "weight", 1, "abso", 1]
    for source, data in ((study, alleeg), (fresh, datasets)):
        for _ in range(2):
            source, data = std_preclust(source, data, 1, options)
            _check_shared_parent(source, sets, comps)
            pre = source["etc"]["preclust"]
            assert len(pre["preclustcomps"]) == 32
            scores = np.asarray(pre["preclustdata"])
            assert scores.shape == (32, 5)
            assert np.isfinite(scores).all()


def test_shared_ica_parent():
    _check_shared_preclust(np.tile([[2], [1]], (1, 32)), np.arange(1, 33))


def test_matlab_shared_ica_parent(eeglab_matlab_engine):
    sets, comps, scores = call_matlab(eeglab_matlab_engine, "eegprep_test_std_preclust_shared_ica", nargout=3)
    np.testing.assert_array_equal(sets, np.tile([[2], [1]], (1, 32)))
    np.testing.assert_array_equal(comps.ravel(), np.arange(1, 33))
    assert scores.shape == (32, 5)
    assert np.isfinite(scores).all()
    _check_shared_preclust(sets, comps.ravel())


class _Renderer:
    def __init__(self, result):
        self.result = result

    def run(self, spec, initial_values=None):
        self.spec = spec
        return self.result


def _ica_eeg(setname: str, offset: float = 0.0) -> dict:
    data = np.arange(40, dtype=float).reshape(4, 10) + offset
    return {
        "setname": setname,
        "subject": setname.upper(),
        "data": data,
        "nbchan": 4,
        "pnts": 10,
        "trials": 1,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": 0.09,
        "chanlocs": [{"labels": label} for label in ("Fz", "Cz", "Pz", "Oz")],
        "icaweights": np.eye(3, 4),
        "icasphere": np.eye(4),
        "icawinv": np.array(
            [
                [1.0 + offset, 0.1, 0.2],
                [0.2, 1.2 + offset, 0.3],
                [0.1, 0.4, 1.4 + offset],
                [0.0, 0.2, 0.5],
            ]
        ),
        "icachansind": [0, 1, 2, 3],
        "event": [],
        "urevent": [],
        "epoch": [],
    }


def _study_with_ica() -> tuple[dict, list[dict]]:
    return pop_study(None, [_ica_eeg("s1"), _ica_eeg("s2", 4.0)], name="Cluster study")


def _preclustered_study() -> tuple[dict, list[dict]]:
    study, alleeg = _study_with_ica()
    return pop_preclust(
        study,
        alleeg,
        preproc=[{"measure": "scalp", "npca": 2, "norm": 1, "weight": 1}],
    )


def test_ensure_parent_cluster_flattens_a_matlab_component_row():
    dataset = _ica_eeg("s1")
    study = {"datasetinfo": [{"index": 1, "comps": np.array([[1.0, 3.0]])}], "cluster": []}
    parent = ensure_parent_cluster(study, [dataset])["cluster"][0]
    assert parent["comps"] == [1, 3]
    assert parent["sets"] == [[1, 1]]

    empty = {"datasetinfo": [{"index": 1, "comps": np.empty((1, 0))}], "cluster": []}
    rebuilt = ensure_parent_cluster(empty, [dataset])["cluster"][0]
    assert rebuilt["comps"] == [1, 2, 3]


def test_deterministic_clustering_helpers_return_stable_shapes():
    data = np.asarray([[0.0, 0.0], [0.1, 0.0], [5.0, 5.0], [5.1, 5.0], [20.0, 20.0]])

    optimal_labels, optimal_centers, optimal_sumd, optimal_distances = optimal_kmeans(data[:4], [2, 3], random_state=7)
    robust_labels, robust_centers, robust_sumd, robust_distances, outliers = robust_kmeans(
        data,
        2,
        STD=1.1,
        MAXiter=3,
        random_state=7,
    )
    ap_labels, ap_centers, ap_sumd = std_apcluster(data[:4], maxits=50, convits=5, dampfact=0.7)
    centroids = std_centroid(data[:4], optimal_labels)
    outlier_rows = std_findoutlierclust(data, [1, 1, 1, 1, 1], threshold=1.0)

    # The two tight pairs must each share a label and the pairs must differ,
    # so a regression that swaps or misindexes cluster assignments is caught.
    assert set(optimal_labels.tolist()) == {1, 2}
    assert optimal_labels[0] == optimal_labels[1]
    assert optimal_labels[2] == optimal_labels[3]
    assert optimal_labels[0] != optimal_labels[2]
    assert optimal_centers.shape == (2, 2)
    assert optimal_sumd.shape == (2,)
    assert optimal_distances.shape == (4, 2)

    # The far row [20, 20] (row index 4) must land alone in its own cluster,
    # distinct from the four tight rows.
    assert robust_labels.shape == (5,)
    assert robust_labels[4] not in set(robust_labels[:4].tolist())
    assert int(np.sum(robust_labels == robust_labels[4])) == 1
    assert robust_centers.shape[1] == 2
    assert robust_sumd.ndim == 1
    assert robust_distances.shape[0] == 5
    assert outliers.size >= 1
    assert ap_labels.shape == (4,)
    assert ap_centers.shape[1] == 2
    assert ap_sumd.ndim == 1
    assert centroids.shape == (2, 2)
    # std_findoutlierclust must flag the far row (1-based index 5) as the outlier.
    assert outlier_rows.tolist() == [5]


def test_pop_clust_outlier_threshold_uses_mean_distance_guard():
    study, alleeg = _preclustered_study()
    study["etc"]["preclust"]["preclustdata"] = [[0.0], [0.1], [0.2], [10.0], [10.1], [10.2]]

    clustered = pop_clust(study, alleeg, clus_num=2, outliers=2, random_state=11)

    assert not any(str(cluster["name"]).startswith("outlier") for cluster in clustered["cluster"])


def test_pop_clust_finite_outliers_uses_robust_kmeans_provenance_and_labels():
    study, alleeg = _preclustered_study()
    data = np.asarray([[0.0, 0.0], [0.1, 0.0], [0.2, 0.0], [5.0, 5.0], [5.1, 5.0], [20.0, 20.0]])
    study["etc"]["preclust"]["preclustdata"] = data.tolist()
    expected_labels, _centers, _sumd, _distances, expected_outliers = robust_kmeans(
        data,
        2,
        STD=2.5,
        MAXiter=5,
        method="kmeans",
        random_state=7,
    )

    clustered, command = pop_clust(study, alleeg, clus_num=2, outliers=2.5, random_state=7, return_com=True)

    outlier_clusters = [
        cluster for cluster in clustered["cluster"] if str(cluster.get("name") or "").startswith("outlier")
    ]
    assert len(outlier_clusters) == 1
    np.testing.assert_allclose(outlier_clusters[0]["preclust"]["preclustdata"], data[expected_outliers - 1])
    assert all(cluster.get("algorithm") == ["robust_kmeans", 2] for cluster in clustered["cluster"][1:])
    assert "outliers=2.5" in command
    ast.parse(command)

    rows_by_cluster = []
    for cluster in clustered["cluster"][1:]:
        rows_by_cluster.extend(np.asarray(cluster["preclust"]["preclustdata"], dtype=float).tolist())
    np.testing.assert_allclose(sorted(rows_by_cluster), sorted(data[expected_labels >= 0].tolist()))


def test_std_createclust_numbers_outliers_separately_from_clusters():
    study, alleeg = _preclustered_study()

    clustered = std_createclust(study, alleeg, clusterind=[0, 1, 1, 2, 2, 2])

    assert [cluster["name"] for cluster in clustered["cluster"][1:]] == ["outlier 1", "Cls 1", "Cls 2"]


def test_cluster_edit_rename_merge_moveoutlier_and_plot():
    study, alleeg = _preclustered_study()
    study = pop_clust(study, alleeg, clus_num=2, random_state=11)

    renamed, command, _figure = pop_clustedit(
        study,
        alleeg,
        action="rename",
        cluster=2,
        name="Alpha",
        return_com=True,
    )
    assert renamed["cluster"][1]["name"].startswith("Alpha")
    assert "action='rename'" in command

    merged = std_mergeclust(renamed, alleeg, [2, 3], "Merged")
    assert merged["cluster"][-1]["name"].startswith("Merged")
    assert set(merged["cluster"][-1]["parent"]) == {renamed["cluster"][1]["name"], renamed["cluster"][2]["name"]}

    moved = std_moveoutlier(renamed, alleeg, 2, [1])
    assert moved["cluster"][1]["comps"] != renamed["cluster"][1]["comps"]
    assert moved["cluster"][-1]["name"].startswith("Outliers")
    assert np.asarray(moved["cluster"][-1]["preclust"]["preclustdata"]).shape[0] == 1

    plotted, _command, figure = pop_clustedit(renamed, alleeg, action="plot", clusters=[2, 3], return_com=True)
    assert plotted["cluster"][1]["name"].startswith("Alpha")
    assert figure is not None
    plt.close(figure)


def test_cluster_gui_all_selection_expands_to_all_clusters():
    study, alleeg = _preclustered_study()
    study = pop_clust(study, alleeg, clus_num=2, random_state=11)
    renderer = _Renderer({"action": "plot", "clus_list": [1, 3]})

    _plotted, command, figure = pop_clustedit(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert "clusters=[1, 2, 3]" in command
    plt.close(figure)


def test_moveoutlier_reuses_outlier_cluster_after_source_rename():
    study, alleeg = _preclustered_study()
    study = pop_clust(study, alleeg, clus_num=2, random_state=11)
    source = 2 if len(study["cluster"][1]["comps"]) > 1 else 3

    moved = std_moveoutlier(study, alleeg, source, [1])
    renamed, _command, _figure = pop_clustedit(
        moved,
        alleeg,
        action="rename",
        cluster=source,
        name="Alpha",
        return_com=True,
    )
    moved_again = std_moveoutlier(renamed, alleeg, source, [1])

    outliers = [cluster for cluster in moved_again["cluster"] if str(cluster["name"]).startswith("Outliers")]
    assert len(outliers) == 1
    assert "Alpha" in outliers[0]["name"]


def test_movecomp_does_not_rewrite_destination_parent():
    study, alleeg = _preclustered_study()
    study = pop_clust(study, alleeg, clus_num=2, random_state=11)
    study["cluster"].append(
        {
            "name": "Manual 99",
            "sets": [],
            "comps": [],
            "parent": [],
            "child": [],
            "preclust": {"preclustparams": [], "preclustdata": []},
        }
    )

    moved = std_movecomp(study, alleeg, 2, 4, [1])

    assert moved["cluster"][3]["parent"] == []


def test_std_rejectoutliers_uses_euclidean_distance_threshold():
    study, alleeg = _study_with_ica()
    study["cluster"] = [
        {
            "name": "ParentCluster",
            "sets": [[1, 1, 1]],
            "comps": [1, 2, 3],
            "parent": [],
            "child": ["Cls 1"],
            "preclust": {"preclustparams": [], "preclustdata": []},
        },
        {
            "name": "Cls 1",
            "sets": [[1, 1, 1]],
            "comps": [1, 2, 3],
            "parent": ["ParentCluster"],
            "child": [],
            "preclust": {
                "preclustparams": [{"measure": "fixture"}],
                "preclustdata": [[0.0], [1.0], [4.0]],
            },
        },
    ]

    rejected = std_rejectoutliers(study, alleeg, clusters=[2], th=2.7)

    assert rejected["cluster"][1]["comps"] == [1, 2]
    assert rejected["cluster"][-1]["comps"] == [3]


def test_pop_preclust_clust_and_clustedit_history_replays():
    study, alleeg = _study_with_ica()
    study, alleeg, preclust_command = pop_preclust(
        study,
        alleeg,
        preproc=[{"measure": "scalp", "npca": 2}],
        return_com=True,
    )
    namespace = {
        "STUDY": study,
        "ALLEEG": alleeg,
        "pop_preclust": pop_preclust,
        "pop_clust": pop_clust,
        "pop_clustedit": pop_clustedit,
    }

    exec(preclust_command, namespace)
    assert namespace["STUDY"]["etc"]["preclust"]["clustlevel"] == 1

    clustered, _command = pop_clust(namespace["STUDY"], namespace["ALLEEG"], clus_num=2, return_com=True)
    namespace["STUDY"] = clustered
    _renamed, rename_command, _figure = pop_clustedit(
        clustered,
        namespace["ALLEEG"],
        action="rename",
        cluster=2,
        name="Replay",
        return_com=True,
    )
    exec(rename_command, namespace)
    assert namespace["STUDY"]["cluster"][1]["name"].startswith("Replay")


@pytest.mark.gui
def test_clustering_again_can_be_cancelled_before_editing_options(qt_dialogs):
    study, alleeg = _preclustered_study()
    clustered = pop_clust(study, alleeg, clus_num=2)
    seen = []
    app = qt_dialogs.qt.QtWidgets.QApplication.instance() or qt_dialogs.qt.QtWidgets.QApplication([])

    def cancel():
        dialog = app.activeModalWidget()
        if dialog is not None:
            seen.append(dialog.windowTitle())
            dialog.reject()

    timer = qt_dialogs.qt.QtCore.QTimer()
    timer.timeout.connect(cancel)
    timer.start(20)
    try:
        result, command = pop_clust(clustered, alleeg, gui=True, return_com=True)
    finally:
        timer.stop()
    assert seen == ["Warning"]
    assert result["cluster"] == clustered["cluster"]
    assert command == ""


@pytest.mark.gui
def test_cluster_dialog_uses_selected_dataset_components(qt_dialogs):
    study = {
        "etc": {"preclust": {"clustlevel": 1, "preclustdata": np.ones((21, 4))}},
        "cluster": [{"name": "N400 parent"}],
        "datasetinfo": [{"comps": np.arange(6)}, {"comps": np.arange(9)}],
    }
    fields = qt_dialogs.build(pop_clust_dialog_spec(study))
    assert fields["clus_num"].text() == "8"
    assert not fields["outliers"].isEnabled()
    fields["outliers_on"].click()
    assert fields["outliers"].isEnabled()


def test_cluster_gui_submit_paths_accept_blank_optional_numeric_fields():
    study, alleeg = _study_with_ica()
    preclust_renderer = _Renderer(
        {"cluster_ind": "", "scalp_on": 1, "scalp_PCA": "2", "scalp_weight": "", "scalp_absolute": 1}
    )
    study, alleeg, preclust_command = pop_preclust(
        study,
        alleeg,
        gui=True,
        renderer=preclust_renderer,
        return_com=True,
    )
    clust_renderer = _Renderer({"algorithm": 1, "clus_num": "", "outliers_on": 1, "outliers": ""})

    clustered, clust_command = pop_clust(study, alleeg, gui=True, renderer=clust_renderer, return_com=True)

    assert preclust_command.startswith("STUDY, ALLEEG = pop_preclust(")
    assert clust_command.startswith("STUDY = pop_clust(")
    assert len(clustered["cluster"]) >= 3


def test_clustedit_gui_maps_component_list_rows_to_cluster_local_positions():
    study, alleeg = _preclustered_study()
    study = pop_clust(study, alleeg, clus_num=2, random_state=11)
    source_cluster = 3
    global_component_row = len(study["cluster"][1]["comps"]) + 1
    source_before = list(study["cluster"][source_cluster - 1]["comps"])
    renderer = _Renderer({"action": "moveoutlier", "clus_list": 1, "clust_comp": [global_component_row]})

    moved, command, _figure = pop_clustedit(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert "action='moveoutlier'" in command
    assert f"cluster={source_cluster}" in command
    assert moved["cluster"][source_cluster - 1]["comps"] == source_before[1:]
    assert moved["cluster"][-1]["comps"] == [source_before[0]]


def test_pop_clust_kmeanscluster_uses_first_rows_as_centroids():
    study, alleeg, data = _sample_preclust_matrix(3)
    labels, _centers, previous, _matrix = kmeanscluster(data, 4)
    expected = std_createclust(
        study,
        alleeg,
        clusterind=labels,
        algorithm=["Kmeans", 4],
        name="Cls",
    )

    clustered = pop_clust(study, alleeg, algorithm="kmeanscluster", clus_num=4)
    repeated = pop_clust(study, alleeg, algorithm="kmeanscluster", clus_num=4, random_state=1)
    seeded = pop_clust(study, alleeg, algorithm="kmeans", clus_num=4, random_state=0)
    seeded_again = pop_clust(study, alleeg, algorithm="kmeans", clus_num=4, random_state=0)

    assert np.array_equal(previous, labels)
    assert _cls_comps(clustered) == _cls_comps(expected)
    assert _cls_comps(repeated) == _cls_comps(expected)
    assert _cls_comps(seeded) == _cls_comps(seeded_again)
    assert _cls_comps(seeded) != _cls_comps(clustered)


def test_pop_clust_kmeanscluster_outliers_keep_one_dimensional_labels():
    study, alleeg, _data = _sample_preclust_matrix(3)

    clustered = pop_clust(study, alleeg, algorithm="kmeanscluster", clus_num=4, outliers=3)

    assert clustered["cluster"]
    assert _cls_comps(clustered)


def test_kmeans_st_restarts_are_seeded_and_the_first_pass_is_not():
    _study, _alleeg, data = _sample_preclust_matrix(3)

    centers, labels, sse = kmeans_st(data, 4, random_state=0)
    other_centers, other_labels, other_sse = kmeans_st(data, 4, random_state=7)
    restarted_centers, restarted_labels, restarted_sse = kmeans_st(data, 4, 2, random_state=0)
    repeated_centers, repeated_labels, repeated_sse = kmeans_st(data, 4, 2, random_state=0)

    np.testing.assert_array_equal(labels, other_labels)
    np.testing.assert_array_equal(centers, other_centers)
    assert sse == other_sse
    np.testing.assert_array_equal(restarted_labels, repeated_labels)
    np.testing.assert_array_equal(restarted_centers, repeated_centers)
    assert restarted_sse == repeated_sse
    assert restarted_sse <= sse
    assert restarted_centers.shape == (4, data.shape[1])
    assert set(restarted_labels.tolist()) <= set(range(4))
    assert set(labels.tolist()) <= set(range(4))


def test_matlab_kmeans_numbering_matches_fixed_initial_centroids(eeglab_matlab_engine):
    found = eeglab_matlab_engine.which("kmeans")
    found_text = found if isinstance(found, str) else ""
    if "toolbox/stats" not in found_text.replace("\\", "/").lower():
        pytest.skip(f"Statistics Toolbox kmeans is not on the path ({found_text})")

    data = _INITIAL_CENTROID_OBSERVATIONS
    labels, centers, previous, _observations = kmeanscluster(data, 2)
    np.testing.assert_array_equal(previous, labels)
    matlab_labels, matlab_centers, _matlab_previous, _matlab_data = call_matlab(
        eeglab_matlab_engine,
        "kmeanscluster",
        data,
        2.0,
        nargout=4,
    )
    stats_labels, stats_centers = call_matlab(
        eeglab_matlab_engine,
        "kmeans",
        data,
        2.0,
        "Start",
        data[:2].copy(),
        "EmptyAction",
        "error",
        "OnlinePhase",
        "off",
        "MaxIter",
        300.0,
        "Display",
        "off",
        nargout=2,
    )

    np.testing.assert_array_equal(np.asarray(matlab_labels).ravel(), labels)
    np.testing.assert_allclose(np.asarray(matlab_centers, dtype=float), centers, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(np.asarray(stats_labels).ravel(), labels)
    np.testing.assert_allclose(np.asarray(stats_centers, dtype=float), centers, rtol=0, atol=1e-12)


@pytest.mark.parametrize("npca", [3, 10])
def test_matlab_kmeans_st_first_pass_matches_sample_membership(eeglab_matlab_engine, npca):
    _study, _alleeg, data = _sample_preclust_matrix(npca)
    centers, labels, sse = kmeans_st(data, 4)
    matlab_centers, matlab_labels, matlab_sse = call_matlab(
        eeglab_matlab_engine,
        "kmeans_st",
        data,
        4.0,
        nargout=3,
    )

    np.testing.assert_array_equal(np.asarray(matlab_labels).ravel(), labels + 1)
    np.testing.assert_allclose(np.asarray(matlab_centers, dtype=float), centers, rtol=0, atol=1e-12)
    np.testing.assert_allclose(np.asarray(matlab_sse, dtype=float).reshape(-1), [sse], rtol=0, atol=1e-12)


@pytest.mark.parametrize("npca", [3, 10])
def test_matlab_pop_clust_kmeanscluster_matches_sample_membership(eeglab_matlab_engine, npca):
    study, alleeg, data = _sample_preclust_matrix(npca)
    clustered = pop_clust(study, alleeg, algorithm="kmeanscluster", clus_num=4)
    component_numbers = np.asarray(study["cluster"][0]["comps"], dtype=float).reshape(1, -1)
    matlab_labels = call_matlab(
        eeglab_matlab_engine,
        "eegprep_test_pop_clust_kmeanscluster",
        data,
        component_numbers,
        4.0,
    )

    np.testing.assert_array_equal(
        np.asarray(matlab_labels).ravel(),
        _labels_from_clusters(clustered, component_numbers.ravel().astype(int)),
    )


def _sample_preclust_matrix(npca: int) -> tuple[dict, list, np.ndarray]:
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    study, alleeg = pop_study(None, [eeg], name="Sample study")
    study, alleeg = pop_preclust(
        study,
        alleeg,
        preproc=[{"measure": "scalp", "npca": npca, "norm": 1, "weight": 1, "abso": 1}],
    )
    return study, alleeg, np.asarray(study["etc"]["preclust"]["preclustdata"], dtype=float)


def _cls_comps(study: dict) -> dict[str, list]:
    return {
        str(cluster["name"]): list(cluster["comps"])
        for cluster in study["cluster"]
        if str(cluster.get("name") or "").lower().startswith("cls ")
    }


def _labels_from_clusters(study: dict, component_numbers: np.ndarray) -> np.ndarray:
    labels = np.zeros(component_numbers.size, dtype=int)
    for cluster in study["cluster"]:
        name = str(cluster.get("name") or "")
        if not name.lower().startswith("cls "):
            continue
        label = int(name.rsplit(" ", 1)[-1])
        rows = np.flatnonzero(np.isin(component_numbers, np.asarray(cluster["comps"], dtype=int)))
        labels[rows] = label
    return labels


def test_preclustering_dipoles_scale_by_sample_radius_deviation_once():
    study, datasets = _study_with_ica()
    positions = np.array([[1, 0, 0], [0, 4, 0], [0, 0, 6], [3, 4, 0], [2, 0, 0], [0, 0, 3]])
    for dataset, coordinates in zip(datasets, positions.reshape(2, 3, 3), strict=True):
        dataset["dipfit"] = {"model": [{"posxyz": p.tolist()} for p in coordinates]}
    result, _ = pop_preclust(study, datasets, preproc=[{"measure": "dipoles", "weight": 2, "norm": 1}])
    expected = 2 * positions / np.std(np.linalg.norm(positions, axis=1), ddof=1)
    np.testing.assert_allclose(result["etc"]["preclust"]["preclustdata"], expected)


def test_cluster_editor_creates_an_empty_child_without_reassigning_components():
    study, datasets = _preclustered_study()
    parent = study["cluster"][0]
    result, command, _ = pop_clustedit(study, datasets, action="create", name="Manual", return_com=True)
    child = result["cluster"][-1]
    assert child["name"] in result["cluster"][0]["child"]
    assert child["parent"] == [parent["name"]]
    assert child["comps"] == [] and child["sets"] == []
    assert result["cluster"][0]["comps"] == parent["comps"]
    assert "action='create'" in command


def test_clustedit_gui_reassign_offers_only_non_outlier_leaf_clusters():
    study, datasets = _preclustered_study()
    study = pop_clust(study, datasets, clus_num=2, random_state=11)
    study["cluster"][2]["child"] = ["Leaf 1"]
    for name, parent in (
        ("Outliers Cls 1", "Cls 1"),
        ("Notclust 1", "ParentCluster"),
        ("Leaf 1", "Cls 2"),
        ("Manual 2", "ParentCluster"),
    ):
        study["cluster"].append(
            {
                "name": name,
                "sets": [],
                "comps": [],
                "parent": [parent],
                "child": [],
                "preclust": {"preclustparams": [], "preclustdata": []},
            }
        )

    offered = []

    class Scripted:
        def run(self, spec, initial_values=None):
            if spec.title == "Reassign selected components":
                offered.extend(spec.controls[0].string.split("|"))
                return {"destination": 2}
            return {"action": "movecomp", "clust_comp": [1]}

    moved, command, _ = pop_clustedit(study, datasets, gui=True, renderer=Scripted(), return_com=True)
    assert offered == ["Leaf 1", "Manual 2"]
    assert len(moved["cluster"][6]["comps"]) == 1
    assert "to_cluster=7" in command


def test_clustedit_dipparams_without_dipmode_raises_listing_modes():
    study, datasets = _preclustered_study()
    with pytest.raises(ValueError, match="apart.*together.*multicolor.*centroid"):
        pop_clustedit(study, datasets, action="dipparams")


def _dipole_clustered_study() -> tuple[dict, list[dict]]:
    study, datasets = _preclustered_study()
    for dataset_idx, eeg in enumerate(datasets):
        eeg["dipfit"] = {
            "coordformat": "MNI",
            "model": [
                {
                    "posxyz": [10.0 * comp, 5.0 * (dataset_idx + 1), -2.0 * comp],
                    "momxyz": [1.0, 0.0, 0.0],
                    "rv": 0.04,
                }
                for comp in range(1, 4)
            ],
        }
    study = std_createclust(study, datasets, clusterind=[0, 1, 1, 2, 2, 2])
    return study, datasets


def test_clustedit_dipole_actions_filter_all_centroids_and_record_minimal_history():
    study, datasets = _dipole_clustered_study()
    study["cluster"].append(
        {
            "name": "Notclust 1",
            "sets": [[1]],
            "comps": [1],
            "parent": ["ParentCluster"],
            "child": [],
            "preclust": {"preclustdata": []},
        }
    )
    study, _create_cmd, _ = pop_clustedit(study, datasets, action="create", name="Manual", return_com=True)

    plotted, dip_cmd, dip_fig = pop_clustedit(
        study,
        datasets,
        gui=True,
        renderer=_Renderer({"action": "dipoles", "clus_list": [1]}),
        return_com=True,
    )
    try:
        plotted_names = [cluster["name"] for cluster in plotted["cluster"] if "dipole" in cluster]
        assert plotted_names == ["Cls 1", "Cls 2"]
        assert [ax.get_title() for ax in dip_fig.axes] == ["Cls 1", "Cls 2"]
        assert dip_cmd == "STUDY = pop_clustedit(STUDY, ALLEEG, action='dipoles', clusters=[3, 4])"
    finally:
        plt.close(dip_fig)

    with pytest.raises(ValueError, match="componentdipoles requires a cluster index"):
        pop_clustedit(plotted, datasets, action="componentdipoles")

    plotted["etc"]["dipparams"] = {"mode": "centroid"}
    comp_study, comp_cmd, comp_fig = pop_clustedit(
        plotted,
        datasets,
        action="componentdipoles",
        cluster=3,
        comps=[1],
        return_com=True,
    )
    try:
        assert comp_fig is not None
        assert comp_fig.axes[0].get_legend_handles_labels()[1] == ["Cls 1: S1 IC2 (RV 4.0%)"]
        np.testing.assert_array_equal(
            comp_study["cluster"][2]["dipole"]["posxyz"],
            plotted["cluster"][2]["dipole"]["posxyz"],
        )
        assert comp_cmd == "STUDY = pop_clustedit(STUDY, ALLEEG, action='componentdipoles', cluster=3, comps=[1])"
    finally:
        plt.close(comp_fig)


def test_clustedit_dipole_actions_display_all_figures(monkeypatch):
    study, datasets = _dipole_clustered_study()
    study.setdefault("etc", {})["dipparams"] = {"mode": "apart"}
    shown = []
    monkeypatch.setattr(clustedit_module, "show_figures", lambda figures, **_kwargs: shown.append(list(figures)))

    dip_study, _cmd, first_fig = pop_clustedit(study, datasets, action="dipoles", clusters=[3, 4], return_com=True)
    comp_study, _cmd2, comp_fig = pop_clustedit(
        study, datasets, action="componentdipoles", cluster=3, comps=[1], return_com=True
    )
    try:
        assert len(shown) == 2
        assert len(shown[0]) == 2
        assert shown[0][0] is first_fig
        assert shown[1] == [comp_fig]
        np.testing.assert_allclose(
            comp_study["cluster"][2]["dipole"]["posxyz"],
            dip_study["cluster"][2]["dipole"]["posxyz"],
        )
    finally:
        for group in shown:
            for fig in group:
                plt.close(fig)


def test_clustedit_singular_outlier_and_movecomp_guards():
    study, datasets = _preclustered_study()
    study = std_createclust(study, datasets, clusterind=[0, 1, 1, 2, 2, 2])
    assert [c["name"] for c in study["cluster"]] == ["ParentCluster", "outlier 1", "Cls 1", "Cls 2"]

    offered = []

    class ReassignRenderer:
        def run(self, spec, initial_values=None):
            if spec.title == "Reassign selected components":
                offered.extend(spec.controls[0].string.split("|"))
                return None
            return {"action": "movecomp", "clust_comp": [2]}

    pop_clustedit(study, datasets, gui=True, renderer=ReassignRenderer(), return_com=True)
    assert offered == ["Cls 2"]

    opened = []

    class GuardRenderer:
        def __init__(self, first_payload):
            self.first_payload = first_payload

        def run(self, spec, initial_values=None):
            if spec.title != "View and edit current component clusters -- pop_clustedit()":
                opened.append(spec.title)
                return {"answer0": "Renamed", "destination": 1}
            return self.first_payload

    unchanged, rename_cmd, rename_fig = pop_clustedit(
        study,
        datasets,
        gui=True,
        renderer=GuardRenderer({"action": "rename", "clus_list": [3]}),
        return_com=True,
    )
    assert opened == []
    assert rename_cmd == ""
    assert rename_fig is None
    assert unchanged["cluster"][1]["name"] == "outlier 1"

    study_with_child = std_createclust(_preclustered_study()[0], datasets, clusterind=[0, 1, 1, 2, 2, 2])
    study_with_child["cluster"][2]["child"] = ["Sub 1"]
    for payload in (
        {"action": "movecomp", "clust_comp": [2]},
        {"action": "movecomp", "clus_list": [2], "comps": [1]},
        {"action": "movecomp", "clus_list": [4], "clust_comp": []},
    ):
        res_study, res_cmd, res_fig = pop_clustedit(
            study_with_child,
            datasets,
            gui=True,
            renderer=GuardRenderer(payload),
            return_com=True,
        )
        assert opened == []
        assert res_cmd == ""
        assert res_fig is None
        assert res_study["cluster"] == study_with_child["cluster"]


def test_clustedit_dipparams_preserves_mode_and_has_dipoles_uses_localized_components():
    study, datasets = _dipole_clustered_study()
    study.setdefault("etc", {})["dipparams"] = {"mode": "multicolor"}
    seen_values = []

    class ParamsRenderer:
        def run(self, spec, initial_values=None):
            if spec.title == "Dipole plot parameters":
                seen_values.append(controls_by_tag(spec)["mode"].value)
                return {"mode": 4}
            return {"action": "dipparams"}

    updated, cmd, _ = pop_clustedit(study, datasets, gui=True, renderer=ParamsRenderer(), return_com=True)
    assert seen_values == [3]
    assert updated["etc"]["dipparams"]["mode"] == "centroid"
    assert cmd == "STUDY = pop_clustedit(STUDY, ALLEEG, action='dipparams', dipmode='centroid')"

    for invalid_dipfit in (
        {"model": None},
        {"model": "standardBEM"},
        {"model": [{"posxyz": []}]},
    ):
        eeg = _ica_eeg("s1")
        eeg["dipfit"] = invalid_dipfit
        controls = controls_by_tag(pop_clustedit_dialog_spec(study, [eeg]))
        assert not controls["plot_clus_dip"].enabled
        assert not controls["dip_params"].enabled
        assert not controls["plot_comp_dip"].enabled

    single_struct_eeg = _ica_eeg("s1")
    single_struct_eeg["dipfit"] = {"model": {"posxyz": [1.0, 2.0, 3.0]}}
    enabled_controls = controls_by_tag(pop_clustedit_dialog_spec(study, [single_struct_eeg]))
    assert enabled_controls["plot_clus_dip"].enabled
    assert enabled_controls["dip_params"].enabled
    assert enabled_controls["plot_comp_dip"].enabled


def _base_clustered_study() -> tuple[dict, list[dict]]:
    study, alleeg = _preclustered_study()
    return std_createclust(study, alleeg, clusterind=[0, 1, 1, 2, 2, 2]), alleeg


def _subclustered_study(clean: dict, alleeg: list[dict]) -> dict:
    sub = deepcopy(clean)
    sub["etc"]["preclust"]["clustlevel"] = 4
    sub["etc"]["preclust"]["preclustdata"] = deepcopy(sub["cluster"][3]["preclust"]["preclustdata"])
    return std_createclust(sub, alleeg, clusterind=[0, 1, 2], name="Sub")


def _append_cluster_column(study: dict, *, from_cluster: int, to_cluster: int, col: int = 0) -> dict:
    updated = deepcopy(study)
    source = updated["cluster"][from_cluster - 1]
    target = updated["cluster"][to_cluster - 1]
    for target_row, source_row in zip(target["sets"], source["sets"], strict=True):
        target_row.append(source_row[col])
    target["comps"].append(source["comps"][col])
    return updated


def _check_cluster_warnings(study: dict, alleeg: list[dict], caplog: pytest.LogCaptureFixture) -> list[str]:
    before = deepcopy(study)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        checked, _datasets = std_checkset(study, alleeg)
    np.testing.assert_equal(study, before)
    np.testing.assert_equal(checked["cluster"], before["cluster"])
    return [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING]


@pytest.mark.parametrize("kind", ["clean", "merged", "subclustered", "two_levels"])
def test_std_checkset_does_not_warn_on_valid_cluster_hierarchies(kind, caplog):
    clean, alleeg = _base_clustered_study()
    if kind == "clean":
        study = clean
    elif kind == "merged":
        study = std_mergeclust(clean, alleeg, [3, 4], "Merged")
    elif kind == "subclustered":
        study = _subclustered_study(clean, alleeg)
    else:
        study = std_mergeclust(_subclustered_study(clean, alleeg), alleeg, [6, 7], "Merged")

    assert _check_cluster_warnings(study, alleeg, caplog) == []


def test_std_checkset_warns_when_unrelated_clusters_share_a_component(caplog):
    clean, alleeg = _base_clustered_study()
    duplicated = _append_cluster_column(clean, from_cluster=3, to_cluster=4)

    assert _check_cluster_warnings(duplicated, alleeg, caplog) == [
        "clusters 3 (Cls 1) and 4 (Cls 2) share 1 component(s), for example component 2 of dataset 1"
    ]


def test_std_checkset_warns_when_sibling_or_merged_source_clusters_share_a_component(caplog):
    clean, alleeg = _base_clustered_study()
    sub_siblings = _append_cluster_column(_subclustered_study(clean, alleeg), from_cluster=6, to_cluster=7)
    assert _check_cluster_warnings(sub_siblings, alleeg, caplog) == [
        "clusters 6 (Sub 1) and 7 (Sub 2) share 1 component(s), for example component 2 of dataset 2"
    ]

    merged = std_mergeclust(clean, alleeg, [3, 4], "Merged")
    merge_sources = _append_cluster_column(merged, from_cluster=3, to_cluster=4)
    assert _check_cluster_warnings(merge_sources, alleeg, caplog) == [
        "clusters 3 (Cls 1) and 4 (Cls 2) share 1 component(s), for example component 2 of dataset 1"
    ]


def test_std_checkset_warns_when_outlier_cluster_shares_a_component(caplog):
    clean, alleeg = _base_clustered_study()
    outlier_shared = _append_cluster_column(clean, from_cluster=2, to_cluster=3)

    assert _check_cluster_warnings(outlier_shared, alleeg, caplog) == [
        "clusters 2 (outlier 1) and 3 (Cls 1) share 1 component(s), for example component 1 of dataset 1"
    ]


def test_shared_cluster_components_handles_missing_fields_numpy_arrays_and_nans():
    assert shared_cluster_components({}) == []
    assert shared_cluster_components({"cluster": []}) == []
    assert shared_cluster_components({"cluster": {"name": "ParentCluster", "sets": [[1]], "comps": [1]}}) == []
    assert shared_cluster_components({"cluster": [{"name": "ParentCluster", "sets": [[1]], "comps": [1]}]}) == []

    nan_only = {
        "cluster": [
            {"name": "ParentCluster"},
            {"name": "Cls 1", "sets": np.array([[1.0, 2.0], [np.nan, 3.0]]), "comps": np.array([4, 5])},
            {"name": "Cls 2", "sets": np.array([[2.0, np.nan], [np.nan, 4.0]]), "comps": np.array([4, 5])},
        ]
    }
    assert shared_cluster_components(nan_only) == []

    two_row_shared = {
        "cluster": [
            {"name": "ParentCluster"},
            {"name": "Cls 1", "sets": np.array([[2.0, 4.0], [1.0, np.nan]]), "comps": np.array([3, 5])},
            {"name": "Cls 2", "sets": np.array([[2.0], [1.0]]), "comps": np.array([3])},
        ]
    }
    assert shared_cluster_components(two_row_shared) == [(2, "Cls 1", 3, "Cls 2", [(1, 3), (2, 3)])]


@pytest.mark.parametrize(
    ("mode", "components", "count"), [("together", None, 1), ("apart", None, 5), ("together", [4, 1], 2)]
)
def test_std_topoplot_color_limits_are_symmetric(mode, components, count):
    study, alleeg = pop_study(None, [pop_loadset(str(_SAMPLE_EPOCHS))], name="Sample study")
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps="on")
    study["cluster"].append({"name": "Cls 2", "comps": [1, 2, 3, 4], "sets": [[1] * 4]})
    _, figure = std_topoplot(study, alleeg, clusters=2, components=components, mode=mode)
    try:
        images = [image for axis in figure.axes for image in axis.images]
        assert len(images) == count
        for image in images:
            limit = np.nanmax(np.abs(image.get_array().compressed()))
            assert image.get_clim() == (-limit, limit)
    finally:
        plt.close(figure)


@pytest.mark.parametrize(("sets", "count"), [([[1, 2]], 2), ([[1, 1], [2, 2]], 1)])
def test_std_topoplot_counts_dataset_indices_in_first_row(sets, count):
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    datasets = [dict(eeg, subject="S1", condition=condition) for condition in ("A", "B")]
    study, alleeg = pop_study(None, datasets, name="Sample study")
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps="on")
    study["cluster"].append({"name": "Cls 2", "sets": sets, "comps": [1, 2]})
    _, figure = std_topoplot(study, alleeg, clusters=2)
    title = figure.axes[0].get_title()
    plt.close(figure)
    assert title == f"Cls 2 ({count} Ss, 2 ICs)"


def test_std_topoplot_draws_maps_of_a_loaded_dataset():
    study, alleeg = pop_study(None, [pop_loadset(str(_SAMPLE_EPOCHS))], name="Sample study")
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps="on")
    winv = np.asarray(alleeg[0]["icawinv"])
    result, figure = std_topoplot(study, alleeg, clusters=1, components=[1])
    plt.close(figure)
    parent = result["cluster"][0]
    assert len(parent["topoall"]) == 32
    np.testing.assert_allclose(parent["topo"], np.mean(parent["topoall"], axis=0))
    assert [axis.get_title() for axis in figure.axes] == ["Map 1, ParentCluster"]

    child = {"name": "Cls 2", "sets": [[1] * 8], "comps": list(range(1, 9))}
    sample = {**study, "cluster": [study["cluster"][0], child]}
    together, figure = std_topoplot(sample, alleeg, clusters=2, mode="together")
    title = figure.axes[0].get_title()
    plt.close(figure)
    apart, figure = std_topoplot(sample, alleeg, clusters=2, mode="apart")
    titles = [axis.get_title() for axis in figure.axes]
    plt.close(figure)
    np.testing.assert_array_equal(together["cluster"][1]["topo"], apart["cluster"][1]["topo"])
    assert title == "Cls 2 (1 Ss, 8 ICs)"
    assert titles == [title, *(f"S1/IC{comp}" for comp in range(1, 9))]

    study, alleeg = pop_preclust(study, alleeg, preproc=[{"measure": "scalp", "npca": 3, "norm": 1, "weight": 1}])
    study = pop_clust(study, alleeg, clus_num=2, random_state=11)
    comps = study["cluster"][1]["comps"]
    result, figure = std_topoplot(study, alleeg, clusters=2, mode="apart")
    cluster = result["cluster"][1]
    maps = np.asarray(cluster["topoall"]) * np.asarray(cluster["topopol"])[:, None]
    np.testing.assert_allclose(maps, winv[:, np.asarray(comps) - 1].T)
    titles = [axis.get_title() for axis in figure.axes if axis.get_visible()]
    assert titles == [f"{cluster['name']} (1 Ss, {len(comps)} ICs)", *(f"S1/IC{comp}" for comp in comps)]
    plt.close(figure)


def test_shared_ica_selection_and_padding():
    study, datasets = shared_ica_study(_SAMPLE_EPOCHS)
    study["datasetinfo"][1]["subject"] = "S02"
    assert len(ensure_parent_cluster(study, datasets)["cluster"][0]["comps"]) == 64
    study["datasetinfo"].append(dict(study["datasetinfo"][1], index=3, comps=[4]))
    study["datasetinfo"][0]["comps"] = [3, 1]
    study["datasetinfo"][1].update(subject="S01", comps=[2])
    result = ensure_parent_cluster(study, [*datasets, datasets[0]])
    _check_shared_parent(result, [[2, 2, 3], [1, 1, np.nan]], [3, 1, 4])
    datasets[1]["icaweights"] = -datasets[1]["icaweights"]
    study["datasetinfo"].pop()
    for info in study["datasetinfo"]:
        info["comps"] = []
    assert len(ensure_parent_cluster(study, datasets)["cluster"][0]["comps"]) == 64


@pytest.mark.parametrize("precompute", [False, True])
def test_shared_ica_stored_parent_order(precompute):
    study, datasets = shared_ica_study(_SAMPLE_EPOCHS)
    datasets[0]["subject"] = study["datasetinfo"][0]["subject"] = "S02"
    for info in study["datasetinfo"]:
        info["comps"] = [1, 2, 3, 4]
    study, datasets = std_preclust(study, datasets, 1, ["scalp", "npca", 2])
    # EEGLAB orders subjects by name and stores the row identities only in the parent.
    parent = study["cluster"][0]
    parent["sets"] = [[2] * 4 + [1] * 4]
    pre = study["etc"]["preclust"]
    scores = pre["preclustdata"][4:] + pre["preclustdata"][:4]
    study["etc"]["preclust"] = {"clustlevel": 1, "preclustdata": scores}
    if precompute:
        study, datasets = std_precomp(study, datasets, "components", scalp="on")
    labels = [1] * 4 + [2] * 4
    result = std_createclust(study, datasets, clusterind=labels)
    for index, dataset in enumerate((2, 1)):
        child = result["cluster"][index + 1]
        assert child["sets"] == [[dataset] * 4]
        np.testing.assert_array_equal(child["preclust"]["preclustdata"], scores[4 * index : 4 * index + 4])

    study["datasetinfo"][0]["comps"] = [1, 2, 3, 5]
    if precompute:
        study, datasets = std_precomp(study, datasets, "components", scalp="on")
    with pytest.raises(ValueError, match="Run std_preclust again"):
        std_createclust(study, datasets, clusterind=labels)


def test_shared_ica_merge_after_removal():
    _, pair = shared_ica_study(_SAMPLE_EPOCHS)
    second = deepcopy(pair)
    for eeg in second:
        eeg["subject"] = "S02"
    study, datasets = pop_study(None, pair + second, name="Two subjects")
    for info in study["datasetinfo"]:
        info["comps"] = [1, 2, 3, 4]
    study, datasets = std_preclust(study, datasets, 1, ["scalp", "npca", 2])
    study["etc"]["preclust"]["preclustparams"] = np.empty((0, 0))
    study = std_createclust(study, datasets, clusterind=[1] * 4 + [2] * 4)
    subset, remaining = std_substudy(study, datasets, dataset=[1, 2, 3])
    # EEGLAB std_substudy leaves NaN in the removed dataset's row, even above a survivor.
    merged = std_mergeclust(subset, remaining, [2, 3], "Merged")["cluster"][-1]
    np.testing.assert_array_equal(merged["sets"], [[2] * 4 + [np.nan] * 4, [1] * 4 + [3] * 4])
    assert merged["comps"] == [1, 2, 3, 4] * 2
    moved = std_movecomp(subset, remaining, 3, 2, [1])["cluster"][1]
    np.testing.assert_array_equal(moved["sets"], [[2] * 4 + [np.nan], [1] * 4 + [3]])
    np.testing.assert_array_equal(moved["preclust"]["preclustdata"], study["etc"]["preclust"]["preclustdata"][:5])
    preclustered, _ = std_preclust(subset, remaining, 3, ["scalp", "npca", 2])
    assert [row["set"] for row in preclustered["etc"]["preclust"]["preclustcomps"]] == [3] * 4
    assert "S02 IC1" in clustedit_module._component_list_options(subset)[4]


def test_shared_ica_cluster_edits(tmp_path):
    study, datasets = shared_ica_study(_SAMPLE_EPOCHS)
    study, datasets = std_preclust(study, datasets, 1, ["scalp", "npca", 5])
    scores = np.asarray(study["etc"]["preclust"]["preclustdata"])
    for _ in range(2):
        study = std_createclust(study, datasets, clusterind=[1, 2] * 16)
        child = study["cluster"][1]
        np.testing.assert_array_equal(child["sets"], np.tile([[2], [1]], (1, 16)))
        np.testing.assert_array_equal(child["preclust"]["preclustdata"], scores[::2])
    merged = std_mergeclust(study, datasets, [2, 3], "Merged")["cluster"][-1]
    np.testing.assert_array_equal(merged["sets"], study["cluster"][0]["sets"])
    np.testing.assert_array_equal(merged["preclust"]["preclustdata"], scores)
    moved = std_moveoutlier(study, datasets, 2, [1])["cluster"][-1]
    assert moved["sets"] == [[2], [1]]
    np.testing.assert_array_equal(moved["preclust"]["preclustdata"], scores[:1])
    pop_savestudy(study, datasets, filename="shared.study", filepath=tmp_path)
    loaded, _ = pop_loadstudy("shared.study", filepath=tmp_path, load_datasets=False)
    _check_shared_parent(loaded, np.tile([[2], [1]], (1, 32)), np.arange(1, 33))
    study["datasetinfo"][0]["comps"] = list(range(32, 0, -1))
    with pytest.raises(ValueError, match="std_preclust"):
        std_createclust(study, datasets, clusterind=[1, 2] * 16)


# EEGLAB 7620314b, std_readtopoclust on fresh clusters of ICs 1 through 8 and 1 through 32.
@pytest.mark.parametrize(
    "polarity",
    [
        [1] * 8,
        [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, -1, 1, -1, 1, -1, 1, 1, -1, -1, 1, -1, -1, -1, 1, 1, -1, 1, 1, 1],
    ],
)
@pytest.mark.parametrize("padded", [False, True])
def test_std_topoplot_matches_eeglab_cluster_polarity(polarity, padded):
    study, alleeg = pop_study(None, [pop_loadset(str(_SAMPLE_EPOCHS))], name="Sample study")
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps="on")
    count = len(polarity)
    sets = [[np.nan] * count, [1] * count] if padded else [[1] * count]
    study["cluster"].append({"name": "Sample", "comps": list(range(1, count + 1)), "sets": sets})

    result, figure = std_topoplot(study, alleeg, clusters=2)
    plt.close(figure)

    cluster = result["cluster"][1]
    assert cluster["topopol"] == polarity
    signed = np.asarray(alleeg[0]["icawinv"])[:, :count].T * np.asarray(polarity)[:, None]
    np.testing.assert_array_equal(cluster["topoall"], signed)
    np.testing.assert_allclose(cluster["topo"], signed.mean(axis=0))


def test_std_topoplot_selection_keeps_cluster_polarity():
    study, alleeg = pop_study(None, [pop_loadset(str(_SAMPLE_EPOCHS))], name="Sample study")
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps="on")
    study["cluster"].append({"name": "Cls 2", "comps": list(range(1, 33)), "sets": [[1] * 32]})

    whole, overview = std_topoplot(study, alleeg, clusters=2, mode="apart")
    plt.close(overview)
    cluster = whole["cluster"][1]
    assert cluster["topopol"][13] == -1
    assert len(cluster["topoall"]) == len(cluster["topopol"]) == 32

    for members, options in [([14], {}), ([14, 1], {"mode": "apart"})]:
        result, figure = std_topoplot(study, alleeg, clusters=2, components=members, **options)
        plt.close(figure)
        for field in ("topo", "topoall", "topopol"):
            np.testing.assert_array_equal(result["cluster"][1][field], cluster[field])
        axes = [axis for axis in figure.axes if axis.get_visible()]
        assert [axis.get_title() for axis in axes] == [f"S1/IC{member}, Cls 2" for member in members]
        assert figure.eegprep_plot_metadata == {"mode": "components", "clusters": [2]}
        for axis, member in zip(axes, members, strict=True):
            np.testing.assert_array_equal(axis.images[0].get_array(), overview.axes[member].images[0].get_array())

    with pytest.raises(ValueError, match="1-based cluster member positions"):
        std_topoplot(study, alleeg, clusters=2, components=[])


def _excluded_recording():
    _, pair = shared_ica_study(_SAMPLE_EPOCHS)
    datasets = [dict(pair[0], subject=f"S0{i}", filename=f"s{i}.set", setname=f"s{i}") for i in range(1, 4)]
    study, datasets = pop_study(None, datasets, name="Subset")
    for info in study["datasetinfo"]:
        info["comps"] = [1, 2]
    study, datasets = std_preclust(study, datasets, 1, ["scalp", "npca", 2])
    return std_substudy(study, datasets, dataset=[1, 2], rmdat="off")


@pytest.mark.parametrize("precompute", [False, True])
def test_shared_ica_excluded_preclust(precompute):
    study, datasets = _excluded_recording()
    if precompute:
        study, datasets = std_precomp(study, datasets, "components", scalp="on")
    _check_shared_parent(study, [[1, 1, 2, 2]], [1, 2, 1, 2])
    with pytest.raises(ValueError, match=r"Dataset\(s\) 3 have no ICA components in the parent cluster"):
        std_preclust(study, datasets, 1, ["scalp", "npca", 2])


def test_shared_ica_excluded_createclust():
    study, datasets = _excluded_recording()
    result = std_createclust(study, datasets, clusterind=[1, 1, 2, 2])
    _check_shared_parent(result, [[1, 1, 2, 2]], [1, 2, 1, 2])
    assert [child["sets"] for child in result["cluster"][1:]] == [[[1, 1]], [[2, 2]]]


def test_matlab_shared_ica_excluded(eeglab_matlab_engine):
    sets, comps, children = call_matlab(eeglab_matlab_engine, "eegprep_test_std_substudy_excluded", nargout=3)
    study, datasets = _excluded_recording()
    result = std_createclust(study, datasets, clusterind=[1, 1, 2, 2])
    _check_shared_parent(result, sets, comps.ravel())
    np.testing.assert_array_equal(np.vstack([child["sets"] for child in result["cluster"][1:]]), children)
