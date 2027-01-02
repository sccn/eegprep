from __future__ import annotations

import logging
from copy import deepcopy

import numpy as np
import pytest

from eegprep import (
    std_checkconsist,
    std_checkdesign,
    std_combtrialinfo,
    std_findsameica,
    std_getindvar,
    std_gettrialsind,
    std_indvarmatch,
    std_maketrialinfo,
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


@pytest.mark.parametrize(
    ("options", "notice_count", "expected_cases"),
    [
        ({"dataset": [2, 3]}, 1, ["S02", "S03"]),
        ({"subject": ["S02", "S03"]}, 1, ["S02", "S03"]),
        ({"dataset": [2, 3], "rmdat": "off"}, 0, ["S01", "S02", "S03"]),
    ],
)
def test_substudy_warns_when_design_subjects_are_removed(options, notice_count, expected_cases, caplog):
    study, alleeg = _long_tail_study()
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        subset, _ = std_substudy(study, alleeg, **options)

    assert caplog.messages.count("Fixing STUDY design to account for removed subjects") == notice_count
    assert subset["design"][0]["cases"]["value"] == expected_cases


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


def test_std_getindvar_distinct_reaction_times_avoid_pairwise_comparisons():
    class CountingFloat(float):
        __hash__ = float.__hash__
        comparisons = 0

        def __eq__(self, other):
            CountingFloat.comparisons += 1
            return float.__eq__(self, other)

    study = {
        "datasetinfo": [
            {"subject": f"S{i}", "trialinfo": [{"rt": CountingFloat(100 * i + j)} for j in range(100)]}
            for i in range(4)
        ]
    }
    study["datasetinfo"][0]["trialinfo"].extend([{"rt": []}, {"rt": np.array([])}])
    CountingFloat.comparisons = 0
    factors, values, subjects, paired = std_getindvar(study, mode="trialinfo")
    assert CountingFloat.comparisons < 4000
    assert factors == ["rt"]
    assert values == [list(range(400))]
    assert subjects == [[[f"S{i}"] for i in range(4) for _ in range(100)]]
    assert paired == ["off"]


def test_std_getindvar_mixed_numeric_levels_and_repeated_nan():
    study = {
        "datasetinfo": [
            {"subject": "S02", "trialinfo": [{"rt": x} for x in (1, np.float64(0.5), 2.0)]},
            {"subject": "S01", "trialinfo": [{"rt": x} for x in (1.0, True, np.int64(2))]},
            {"subject": "S01", "trialinfo": {"rt": np.array([1.0, 3.0])}},
        ]
    }
    factors, values, subjects, paired = std_getindvar(study, mode="trialinfo")
    assert factors == ["rt"]
    assert values == [[0.5, 1, 2.0, 3.0]]
    assert type(values[0][1]) is int
    assert type(values[0][2]) is float
    assert subjects == [[["S02"], ["S01", "S02"], ["S01", "S02"], ["S01"]]]
    assert paired == ["off"]

    nan = float("nan")
    study = {"datasetinfo": [{"subject": "S1", "trialinfo": [{"rt": nan}, {"rt": nan}, {"rt": 1.0}]}]}
    factors, values, subjects, paired = std_getindvar(study, mode="trialinfo")
    assert factors == ["rt"]
    assert len(values[0]) == 3
    assert np.isnan(values[0][:2]).all()
    assert values[0][2] == 1.0
    assert subjects == [[[], [], ["S1"]]]
    assert paired == ["off"]

    # A Python float can match two NumPy levels that differ from each other.
    study = {
        "datasetinfo": [
            {"subject": f"S{i}", "trialinfo": [{"rt": value}]}
            for i, value in enumerate((np.float32(0.1), np.float64(0.1), 0.1))
        ]
    }
    _, _, subjects, paired = std_getindvar(study, mode="trialinfo")
    assert subjects == [[["S1", "S2"], ["S0", "S2"]]]
    assert paired == ["off"]


@pytest.mark.parametrize("integer", [2, 2**53 + 1])
def test_std_getindvar_skips_empty_values_with_numpy_integers(integer):
    rows = [{"rt": value} for value in (1.0, [], np.int64(integer), 0.5)]
    study = {"datasetinfo": [{"subject": "S1", "trialinfo": rows}]}
    assert std_getindvar(study, mode="trialinfo") == (["rt"], [[0.5, 1.0, integer]], [[["S1"], ["S1"], ["S1"]]], ["on"])


@pytest.mark.parametrize("stamps", [(np.int64(1700000000000000001), 1.7e18), (np.float64(1.7e18), 1700000000000000001)])
def test_std_getindvar_equal_timestamps_do_not_form_two_levels(stamps):
    rows = [{"stamp": stamp} for stamp in stamps]
    study = {"datasetinfo": [{"subject": "S1", "trialinfo": rows}]}
    assert std_getindvar(study, mode="trialinfo") == ([], [], [], [])
