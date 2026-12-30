from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from eegprep import (
    eeg_lat2point,
    pop_limo,
    pop_select,
    std_checkconsist,
    std_checkdesign,
    std_checkset,
    std_combtrialinfo,
    std_editset,
    std_findsameica,
    std_getindvar,
    std_gettrialsind,
    std_indvarmatch,
    std_makedesign,
    std_maketrialinfo,
    std_precomp,
    std_rmalldatafields,
    std_rmdat,
    std_selectdataset,
    std_selsubject,
    std_substudy,
)
from eegprep.functions.studyfunc.pop_precomp import pop_precomp
from eegprep.functions.studyfunc.pop_study import pop_study
from tests.fixtures import create_test_eeg, create_test_eeg_with_ica


def _long_tail_study():
    first = create_test_eeg(n_channels=3, n_samples=24, n_trials=3, srate=128)
    first.update({"setname": "s01_target", "subject": "S01", "condition": "target", "group": "control"})
    first["event"] = [
        {"type": "rare", "latency": 1, "epoch": 1, "rt": 320.0},
        {"type": "standard", "latency": 25, "epoch": 2, "rt": 410.0},
        {"type": "rare", "latency": 49, "epoch": 3, "rt": 370.0},
    ]
    second = create_test_eeg(n_channels=3, n_samples=24, n_trials=3, srate=128)
    second.update({"setname": "s02_standard", "subject": "S02", "condition": "standard", "group": "control"})
    second["event"] = [
        {"type": "standard", "latency": 1, "epoch": 1, "rt": 390.0},
        {"type": "standard", "latency": 25, "epoch": 2, "rt": 430.0},
        {"type": "rare", "latency": 49, "epoch": 3, "rt": 350.0},
    ]
    third = create_test_eeg(n_channels=3, n_samples=24, n_trials=2, srate=128)
    third.update({"setname": "s03_target", "subject": "S03", "condition": "target", "group": "patient"})
    third["event"] = [
        {"type": "rare", "latency": 1, "epoch": 1, "rt": 300.0},
        {"type": "rare", "latency": 25, "epoch": 2, "rt": 360.0},
    ]
    return pop_study(None, [first, second, third], name="Long tail")


def test_independent_variable_selection_and_trialinfo_queries_are_1_based():
    study, alleeg = _long_tail_study()
    study, alltrialinfo = std_maketrialinfo(study, alleeg)

    factors, factorvals, subjects, paired = std_getindvar(study)
    condition_index = factors.index("condition")
    trial_type_index = factors.index("type")
    selected_datasets, selected_trials = std_selectdataset(study, alleeg, "condition", ["target"])
    direct_datasets, direct_trials = std_selectdataset({}, alleeg, "condition", "target")
    rare_datasets, rare_trials = std_selectdataset(study, alleeg, "type", "rare")
    rt_trials, rt_values = std_gettrialsind(alltrialinfo[0], "rt", "300<380", return_values=True)
    combined = std_combtrialinfo(study["datasetinfo"], "S01")

    assert factors[:2] == ["condition", "group"]
    assert factorvals[condition_index] == ["standard", "target"]
    assert subjects[condition_index] == [["S02"], ["S01", "S03"]]
    assert paired[condition_index] == "off"
    assert factorvals[trial_type_index] == ["rare", "standard"]
    assert subjects[trial_type_index] == [["S01", "S02", "S03"], ["S01", "S02"]]
    assert paired[trial_type_index] == "off"
    assert selected_datasets == [1, 3]
    assert direct_datasets == [1, 3]
    assert selected_trials == [[1, 2, 3], [1, 2, 3], [1, 2]]
    assert direct_trials == [[1, 2, 3], [1, 2, 3], [1, 2]]
    assert rare_datasets == [1, 2, 3]
    assert rare_trials == [[1, 3], [3], [1, 2]]
    assert rt_trials == [1, 3]
    assert rt_values == [[320.0, 370.0]]
    assert [eeg["trialinfo"] for eeg in alleeg] == alltrialinfo
    assert [row["condition"] for row in combined] == ["target", "target", "target"]
    assert [row["type"] for row in combined] == ["rare", "standard", "rare"]


@pytest.fixture
def trial_datasets(epochs):
    base = pop_select(epochs, channel=["Fz", "Cz", "Pz"])
    base.update(subject="s01", session=1, epoch=[], urevent=[])
    n = base["trials"]
    latencies, _ = eeg_lat2point(np.zeros(n), range(1, n + 1), base["srate"], [base["xmin"], base["xmax"]])
    base["event"] = [
        {"type": "tle", "latency": latency, "epoch": num, "num": num} for num, latency in enumerate(latencies, start=1)
    ]
    c1 = pop_select(base, trial=list(range(1, 21)))
    c2 = pop_select(base, trial=list(range(21, 41)))
    c1["condition"] = "c1"
    c2["condition"] = "c2"
    return c1, c2


@pytest.mark.parametrize("target, group", [(["Cz"], "changrp"), ("components", "cluster")])
@pytest.mark.parametrize("labels", ["missing", "stale", "ratings"])
def test_precomp_uses_study_labels_when_epochs_are_missing(trial_datasets, target, group, labels):
    c1, c2 = trial_datasets
    if labels != "ratings":
        c2 = pop_select(c2, trial=list(range(6, 21)))
    c2.update(event=[], urevent=[], epoch=[])
    if labels == "stale":
        c1["trialinfo"] = [{"eventnum": [num]} for num in range(1, 21)]
    study, datasets = std_editset(None, [c1, c2], name="p")[:2]
    expected = [[{}] * 20, [{}] * 15]
    if labels == "ratings":
        expected = [[{"rating": num} for num in range(start, start + 20)] for start in (1, 21)]
        for info, rows in zip(study["datasetinfo"], expected, strict=True):
            info["trialinfo"] = deepcopy(rows)

    original = [deepcopy(eeg.get("trialinfo")) for eeg in datasets]
    study, returned = std_precomp(
        study,
        datasets,
        target,
        erp="on",
        spec="on",
        ersp="on",
        itc="on",
        savetrials="on",
        recompute="on",
        erspparams={"cycles": 0, "nfreqs": 4, "timesout": 5, "baseline": np.nan},
    )[:2]
    for measure in ("erp", "spec", "ersp", "itc"):
        assert study[group][0][measure + "trialinfo"] == expected
    assert [eeg.get("trialinfo") for eeg in returned] == original


def test_precomp_uses_remaining_epochs_after_rejection(trial_datasets):
    study, datasets = std_editset(None, list(trial_datasets), name="p")[:2]
    datasets[1] = pop_select(datasets[1], trial=list(range(6, 21)))
    study, datasets = std_checkset(study, datasets)[:2]
    study = std_precomp(study, datasets, ["Cz"], erp="on", savetrials="on", recompute="on")[0]
    rows = study["changrp"][0]["erptrialinfo"][1]
    assert [row["eventnum"] for row in rows] == [[num] for num in range(26, 41)]


@pytest.mark.parametrize("trim, keep_events", [(True, False), (True, True), (False, False)])
def test_missing_epochs_allow_only_complete_saved_trialinfo(trial_datasets, trim, keep_events):
    c1, c2 = trial_datasets
    original, datasets = std_editset(None, deepcopy([c1, c2]), name="p")[:2]
    original, saved = std_maketrialinfo(original, datasets)
    assert [row["num"] for block in saved for row in block] == list(range(1, 41))

    if trim:
        c2 = pop_select(c2, trial=list(range(6, 21)))
    if keep_events:
        c2["epoch"] = np.array([])
    else:
        c2.update(event=[], urevent=[], epoch=[])

    fresh, edited = std_editset(None, [c1, c2], name="p")[:2]
    _assert_no_trialinfo(fresh)
    for study in (fresh, original):
        rebuilt, rows = std_maketrialinfo(study, edited)
        _assert_no_trialinfo(rebuilt)
        assert rows == [[], []]
        assert all("trialinfo" not in eeg for eeg in edited)

        checked, _ = std_checkset(study, edited)
        repeated, _ = std_checkset(checked, edited)
        for result in (checked, repeated):
            if study is original and not trim:
                assert [info["trialinfo"] for info in result["datasetinfo"]] == saved
            else:
                _assert_no_trialinfo(result)


@pytest.mark.parametrize("columnar", [False, True])
@pytest.mark.parametrize("missing_all", [False, True])
def test_manual_trial_ratings_survive_checks_and_design_until_rebuilt(trial_datasets, columnar, missing_all, caplog):
    for eeg in trial_datasets if missing_all else trial_datasets[1:]:
        eeg.update(event=[], urevent=[], epoch=[])
    study, datasets = std_editset(None, list(trial_datasets), name="p")[:2]
    ratings = ["low", "high"] * 10
    labels = {"rating": ratings} if columnar else [{"rating": value} for value in ratings]
    for info in study["datasetinfo"]:
        info["trialinfo"] = deepcopy(labels)

    checked, _ = std_checkset(study, datasets)
    assert [info["trialinfo"] for info in checked["datasetinfo"]] == [labels, labels]
    designed = std_makedesign(checked, datasets, 1, variable1="rating")
    assert set(designed["design"][0]["variable"][0]["value"]) == {"low", "high"}
    assert [info["trialinfo"] for info in designed["datasetinfo"]] == [labels, labels]
    fitted, datasets, results = pop_limo(designed, datasets)
    assert [info["trialinfo"] for info in fitted["datasetinfo"]] == [labels, labels]
    assert len(results["models"]) == 2
    for model in results["models"]:
        high = model["parameter_names"].index("rating=high")
        np.testing.assert_array_equal(model["design"][:, high], [0, 1] * 10)
    assert "trial labels" not in caplog.text

    rebuilt, rows = std_maketrialinfo(fitted, datasets)
    _assert_no_trialinfo(rebuilt)
    assert rows == [[], []]


def test_missing_epochs_do_not_fill_partial_saved_labels_from_other_epochs(trial_datasets):
    c1, c2 = trial_datasets
    study, _ = std_maketrialinfo(None, deepcopy([c1, c2]))
    del study["datasetinfo"][0]["trialinfo"]
    c2.update(event=[], urevent=[], epoch=[])
    checked, _ = std_checkset(study, [c1, c2])
    _assert_no_trialinfo(checked)


@pytest.mark.parametrize("trimmed", [True, False])
def test_only_std_checkset_removes_unmatched_labels_and_warns(trial_datasets, trimmed, caplog):
    c1, c2 = trial_datasets
    study, datasets = std_maketrialinfo(None, deepcopy([c1, c2]))[0], [c1, c2]
    if trimmed:
        datasets[1] = pop_select(c2, trial=list(range(1, 16)))
    else:
        study["datasetinfo"][1].pop("trialinfo")
    for eeg in datasets:
        eeg.update(event=[], urevent=[], epoch=[])

    designed = std_makedesign(study, datasets, 1, variable1="num")
    assert [variable["label"] for variable in designed["design"][0]["variable"]] == ["num"]
    assert [len(info.get("trialinfo", [])) for info in designed["datasetinfo"]] == [20, 20 if trimmed else 0]
    assert "trial labels" not in caplog.text

    checked, _ = std_checkset(designed, datasets)
    _assert_no_trialinfo(checked)
    assert caplog.text.count("Removing all STUDY trial labels") == 1
    std_checkset(checked, datasets)
    assert caplog.text.count("Removing all STUDY trial labels") == 1


def _assert_no_trialinfo(study):
    assert [info["condition"] for info in study["datasetinfo"]] == ["c1", "c2"]
    assert all("trialinfo" not in info for info in study["datasetinfo"])
    assert std_getindvar(study)[0] == ["condition"]


def test_deleted_slot_does_not_suppress_trialinfo(trial_datasets):
    c1, c2 = trial_datasets
    trimmed = pop_select(c2, trial=list(range(6, 21)))
    study, rows = std_maketrialinfo(None, [c1, {}, trimmed])
    assert [[row["num"] for row in block] for block in rows] == [list(range(1, 21)), list(range(26, 41))]
    unloaded, _ = std_checkset(study, [])
    assert [info["trialinfo"] for info in unloaded["datasetinfo"]] == rows


def test_columnar_trialinfo_rows_are_shared_by_study_helpers():
    datasetinfo = [
        {
            "subject": "S01",
            "condition": "target",
            "trialinfo": {"type": ["rare", "standard"], "rt": [320.0, 410.0]},
        },
        {
            "subject": "S02",
            "condition": "standard",
            "trialinfo": {"type": ["rare"], "rt": [350.0]},
        },
    ]
    study = {"datasetinfo": deepcopy(datasetinfo)}

    combined = std_combtrialinfo(datasetinfo, [1, 2])
    selected, trials = std_selectdataset(study, None, "type", "rare")
    factors, factorvals, subjects, paired = std_getindvar(study, mode="trialinfo")
    rt_trials, rt_values = std_gettrialsind(
        {"trialinfo": datasetinfo[0]["trialinfo"]}, "rt", "300<400", return_values=True
    )

    assert [row["condition"] for row in combined] == ["target", "target", "standard"]
    assert [row["type"] for row in combined] == ["rare", "standard", "rare"]
    assert selected == [1, 2]
    assert trials == [[1], [1]]
    assert set(factors) == {"rt", "type"}
    assert factorvals[factors.index("type")] == ["rare", "standard"]
    assert subjects[factors.index("type")] == [["S01", "S02"], ["S01"]]
    assert paired[factors.index("type")] == "off"
    assert rt_trials == [1]
    assert rt_values == [[320.0]]


def test_indvarmatch_and_gettrialsind_validate_standalone_inputs():
    assert std_indvarmatch("target", ["standard", "target", "target"]) == [2, 3]
    assert std_indvarmatch([2, 3], [1, 2, 3]) == [2, 3]
    assert std_indvarmatch([2, 3], [1, 2, 3, [2, 3]]) == [4]
    assert std_indvarmatch(["S01", "S03"], ["S01", "S02", "S03"]) == [1, 3]
    selected, trials = std_selectdataset(
        {
            "datasetinfo": [
                {"trialinfo": [{"type": "rare"}, {"rt": 320.0}, {"type": "rare"}]},
            ]
        },
        None,
        "type",
        "rare",
    )

    assert selected == [1]
    assert trials == [[1, 3]]

    with pytest.raises(ValueError, match="not a MATLAB filename"):
        std_gettrialsind("external_trialinfo.mat", "type", "rare")


def test_study_design_consistency_and_subject_selection_helpers():
    study, alleeg = _long_tail_study()
    study, _alltrialinfo = std_maketrialinfo(study, alleeg)
    study["session"] = [1, 2]
    study["datasetinfo"][0]["session"] = 1
    study["datasetinfo"][1]["session"] = 1
    study["datasetinfo"][2]["session"] = 2
    study["design"][0]["variable"].append({"label": "rt", "value": [], "vartype": "continuous"})

    cells = [np.arange(12, dtype=float).reshape(3, 4), np.arange(12, 24, dtype=float).reshape(3, 4)]
    selected = std_selsubject(cells, "S02", [np.array([1, 2, 3]), np.array([3, 2, 1])], ["S01", "S02", "S03"])

    assert std_checkconsist(study, "uniform", "condition") == 0
    assert std_checkconsist(study, uniform="group") == 0
    assert std_checkconsist(study, uniform="session") == 0
    assert std_checkdesign(study, 1) == 0
    np.testing.assert_array_equal(selected[0], cells[0][:, [1]])
    np.testing.assert_array_equal(selected[1], cells[1][:, [1]])
    with pytest.raises(ValueError, match="Cannot select subject"):
        std_selsubject(cells, "S99", [np.array([1, 2, 3]), np.array([3, 2, 1])], ["S01", "S02", "S03"])


def test_same_ica_groups_are_subject_scoped():
    first = create_test_eeg_with_ica(n_channels=4, n_samples=32, n_components=2)
    first.update({"subject": "S01"})
    second = deepcopy(first)
    second.update({"subject": "S01"})
    third = deepcopy(first)
    third.update({"subject": "S02"})

    clusters, indices = std_findsameica([first, second, third])

    assert clusters == [[1, 2], [3]]
    assert indices == [1, 1, 2]


def test_substudy_and_rmdat_remap_dataset_membership_and_clear_caches():
    study, alleeg = _long_tail_study()
    study, alleeg = pop_precomp(study, alleeg, "channels", erp="on")
    assert "erpdata" in study["changrp"][0]

    subset, subset_alleeg, command = std_substudy(study, alleeg, subject=["S01", "S03"], return_com=True)
    direct_subset, direct_subset_alleeg = std_substudy({}, alleeg, subject="S02")
    kept, kept_alleeg, removed = std_rmdat(study, alleeg, keepvarvalues=("condition", "target"))
    direct_kept, _direct_alleeg, direct_removed = std_rmdat({}, alleeg, keepvarvalues=("group", "control"))
    unchanged, unchanged_alleeg, unchanged_removed = std_rmdat(study, alleeg, trialrange=[1, 3])

    assert [info["subject"] for info in subset["datasetinfo"]] == ["S01", "S03"]
    assert [eeg["subject"] for eeg in subset_alleeg] == ["S01", "S03"]
    assert [info["subject"] for info in direct_subset["datasetinfo"]] == ["S02"]
    assert [eeg["subject"] for eeg in direct_subset_alleeg] == ["S02"]
    assert subset["changrp"] and "erpdata" not in subset["changrp"][0]
    assert "std_substudy" in command
    assert removed == [2]
    assert direct_removed == [3]
    assert [info["condition"] for info in kept["datasetinfo"]] == ["target", "target"]
    assert [info["group"] for info in direct_kept["datasetinfo"]] == ["control", "control"]
    assert [eeg["condition"] for eeg in kept_alleeg] == ["target", "target"]
    assert [info["subject"] for info in unchanged["datasetinfo"]] == ["S01", "S02", "S03"]
    assert [eeg["subject"] for eeg in unchanged_alleeg] == ["S01", "S02", "S03"]
    assert "erpdata" in unchanged["changrp"][0]
    assert unchanged_removed == []


def test_rmdat_can_remove_by_event_counts_and_rmalldatafields_targets():
    study, alleeg = _long_tail_study()
    study, alleeg = pop_precomp(study, alleeg, "channels", erp="on")
    topokey = [[1], ["abc"], ["1,2"], ["def"]]
    study["cluster"][0]["erpdata"] = [[[1.0]]]
    study["cluster"][0]["topo"] = 1
    study["cluster"][0]["topokey"] = topokey

    event_filtered, _alleeg, removed, command = std_rmdat(
        study,
        alleeg,
        checkeventtype="standard",
        numeventrange=[1, 1],
        return_com=True,
    )
    channels_only = std_rmalldatafields(study, "chan")
    data_only = std_rmalldatafields(study, "data")
    clusters_only = std_rmalldatafields(study, "clust")
    both = std_rmalldatafields(study, "both")

    assert removed == [2, 3]
    assert [info["subject"] for info in event_filtered["datasetinfo"]] == ["S01"]
    assert command.startswith("STUDY, ALLEEG, RMDATS = std_rmdat(")
    assert "erpdata" not in channels_only["changrp"][0]
    assert "erpdata" in channels_only["cluster"][0]
    assert "erpdata" not in data_only["changrp"][0]
    assert data_only["cluster"][0]["topo"] == 1
    assert data_only["cluster"][0]["topokey"] == topokey
    assert "erpdata" in clusters_only["changrp"][0]
    assert "erpdata" not in clusters_only["cluster"][0]
    assert "topo" not in clusters_only["cluster"][0]
    assert "topokey" not in clusters_only["cluster"][0]
    assert "erpdata" not in both["changrp"][0]
    assert "topo" not in both["cluster"][0]
    assert "topokey" not in both["cluster"][0]
    assert study["cluster"][0]["topo"] == 1
    assert study["cluster"][0]["topokey"] == topokey
