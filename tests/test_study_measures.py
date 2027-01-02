from __future__ import annotations

import ast
from copy import deepcopy
import logging
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tracemalloc

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import h5py
import numpy as np
import pytest
from scipy.io import loadmat

import eegprep
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.eeg_getdatact import eeg_getdatact
from eegprep.functions.adminfunc.pop_delset import pop_delset
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc.plot_utils import parse_plot_options_text
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.studyfunc._std_measureplot import (
    _nearest_or_range_mask,
    _plot_grouped_images,
    _topography_values,
    plot_measure_data,
)
from eegprep.functions.studyfunc._study_measure_cells import GroupedMeasure
from eegprep.functions.studyfunc.pop_chanplot import pop_chanplot, pop_chanplot_dialog_spec
from eegprep.functions.studyfunc.pop_clust import pop_clust
from eegprep.functions.studyfunc.pop_erspparams import pop_erspparams
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.functions.studyfunc.pop_preclust import pop_preclust
from eegprep.functions.studyfunc.pop_precomp import pop_precomp, pop_precomp_dialog_spec
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.std_checkfiles import std_checkfiles
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_createclust import std_createclust
from eegprep.functions.studyfunc.std_erpplot import std_erpplot
from eegprep.functions.studyfunc.std_erspplot import std_erspplot
from eegprep.functions.studyfunc.std_interp import std_interp
from eegprep.functions.studyfunc.std_itcplot import std_itcplot
from eegprep.functions.studyfunc.std_limodesign import std_limodesign
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_maketrialinfo import std_maketrialinfo
from eegprep.functions.studyfunc.std_pac import std_pac
from eegprep.functions.studyfunc.std_precomp import std_precomp
from eegprep.functions.studyfunc.std_specplot import std_specplot
from eegprep.functions.studyfunc.std_stat import StudyStatistics
from eegprep.functions.studyfunc.std_preclust import _slice_measure_axes, std_preclust
from eegprep.functions.studyfunc.std_readdata import (
    std_readdata,
    std_readerp,
    std_readtopo,
)
from eegprep.functions.studyfunc.std_readfile import std_readfile
from eegprep.functions.studyfunc.std_rmalldatafields import std_rmalldatafields
from eegprep.functions.studyfunc.std_savedat import std_savedat, _needs_v73
from eegprep.functions.studyfunc.std_topoplot import _cluster_maps, std_topoplot
from eegprep.functions.studyfunc.std_uniformsetinds import std_uniformsetinds
from tests.eeglab_tests.backend import call_matlab
from tests.fixtures import create_test_eeg, create_test_eeg_with_ica

_SAMPLE_EPOCHS = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"
_SAMPLE_CONTINUOUS = _SAMPLE_EPOCHS.with_name("eeglab_data.set")


def _memory_sample(path):
    eeg = pop_loadset(str(path))
    eeg.update(filename="", filepath="")
    return eeg


class _Renderer:
    def __init__(self, result):
        self.result = result
        self.spec = None

    def run(self, spec, initial_values=None):
        self.spec = spec
        return self.result


def _chanplot_button_renderer(*buttons: str, values: dict | None = None, cancel: bool = False):
    class _ButtonRenderer:
        def __init__(self):
            self.spec = None

        def run(self, spec, initial_values=None):
            self.spec = spec
            current = {control.tag: control.value for control in spec.controls if control.tag}
            if initial_values:
                current.update(initial_values)
            if values:
                current.update(values)
            controls = controls_by_tag(spec)
            for tag in buttons:
                callback = controls[tag].callback
                assert callback is not None
                callback.params["action"](current, lambda _values: None)
            return None if cancel else current

    return _ButtonRenderer()


def _study_pair():
    first = create_test_eeg(n_channels=3, n_samples=64, n_trials=4, srate=128)
    first.update({"setname": "one", "subject": "S01", "condition": "target"})
    second = deepcopy(first)
    second.update({"setname": "two", "subject": "S02", "condition": "standard"})
    second["data"] = second["data"] * 2.0
    return pop_study(None, [first, second], name="Measure study")


def test_std_precomp_recompute_off_preserves_cached_channel_measures():
    study, alleeg = _study_pair()

    study, alleeg = std_precomp(study, alleeg, [1], erp="on", spec="on")
    original_erp = deepcopy(study["changrp"][0]["erpdata"])
    # Overwrite the cached value with a sentinel the recompute path would never produce.
    sentinel = (np.asarray(original_erp) + 1000.0).tolist()
    study["changrp"][0]["erpdata"] = sentinel

    # recompute='off' must keep the cached measure rather than recomputing it.
    study, alleeg = std_precomp(study, alleeg, [1], erp="on", spec="on", recompute="off")
    np.testing.assert_allclose(np.asarray(study["changrp"][0]["erpdata"]), np.asarray(sentinel))

    study, alleeg = std_precomp(study, alleeg, [1], erp="on", spec="on", recompute="on")
    np.testing.assert_allclose(np.asarray(study["changrp"][0]["erpdata"]), np.asarray(original_erp))


_SMALL_GRID = {"freqs": [8.0, 30.0], "nfreqs": 4.0, "timesout": 5.0, "cycles": 0.0}


@pytest.fixture(scope="module")
def study_subjects():
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    subjects = []
    for index in range(3):
        start = 20 * index + 1
        subject = pop_select(eeg, trial=list(range(start, start + 20)), point=[100, 164])
        subject.update(setname=f"Set {index + 1}", subject=f"S{index + 1}", session=1, run=index + 1)
        subjects.append(subject)
    return subjects


@pytest.mark.parametrize("measure", ["erp", "spec", "ersp", "itc", "erpim"])
@pytest.mark.parametrize(
    ("target", "field", "change"),
    [
        ([1], "changrp", "removed"),
        ([1], "changrp", "replaced"),
        ([1], "changrp", "reordered"),
        ("components", "cluster", "replaced"),
        ("components", "cluster", "reordered"),
    ],
)
def test_std_precomp_removed_or_replaced_dataset(study_subjects, measure, target, field, change):
    options = {measure: "on", "erspparams": _SMALL_GRID, "allcomps": "on"}
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_precomp(study, alleeg, target, **options)
    if change == "removed":
        alleeg, _ = pop_delset(alleeg, 1)
        study, alleeg = std_checkset(study, alleeg)
    elif change == "reordered":
        alleeg = [alleeg[1], alleeg[0]]
    else:
        alleeg = [alleeg[0], study_subjects[2]]

    result, _ = std_precomp(study, alleeg, target, **options)
    fresh, datasets = pop_study(None, alleeg, name="Fresh")
    expected, _ = std_precomp(fresh, datasets, target, recompute="on", **options)
    data = f"{measure}data"
    assert len(result[field][0][data]) == len(alleeg)
    np.testing.assert_array_equal(result[field][0][data], expected[field][0][data])


@pytest.mark.parametrize(("target", "field"), [([1], "changrp"), ("components", "cluster")])
def test_std_precomp_drops_stale_measures(study_subjects, target, field):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    initial = [1, 2] if field == "changrp" else target
    study, alleeg = std_precomp(study, alleeg, initial, erp="on", spec="on", allcomps="on")
    alleeg = [alleeg[0], study_subjects[2]]
    study, alleeg = std_precomp(study, alleeg, target, erp="on", allcomps="on")
    assert len(study[field]) == 1
    assert "specdata" not in study[field][0]
    assert study[field][0]["measureinfo"]["computed"] == ["erp"]

    result, _ = std_precomp(study, alleeg, target, spec="on", allcomps="on")
    fresh, datasets = pop_study(None, alleeg, name="Fresh")
    expected, _ = std_precomp(fresh, datasets, target, spec="on", allcomps="on", recompute="on")
    np.testing.assert_array_equal(result[field][0]["specdata"], expected[field][0]["specdata"])


@pytest.fixture
def position_study(tmp_path):
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    eeg.update(subject="S01", filename="s01.set", filepath=str(tmp_path))
    pop_saveset(eeg, str(tmp_path / "s01.set"))
    study, alleeg = pop_study(None, [eeg], name="demo")
    study, _ = eegprep.std_maketrialinfo(study, alleeg)
    return study, alleeg


@pytest.mark.parametrize(
    ("filename", "levels", "counts"),
    [
        ("demo.study", [1, 2], [40, 40]),
        ("demo.study", [1], [40]),
        ("demo.study", [0], [0]),
        ("demo.study", [[1, 2], 3], [80, 0]),
        ("demo.json", [1, 2], [40, 40]),
    ],
)
def test_loadstudy_numeric_position_cells(position_study, tmp_path, filename, levels, counts):
    study, alleeg = position_study
    study = std_makedesign(study, alleeg, 1, variable1="position", values1=levels)
    study, alleeg = std_precomp(study, alleeg, ["Cz"], erp="on", savetrials="on")
    _, before, times, _ = std_erpplot(study, alleeg, channels=["Cz"], noplot="on")
    pop_savestudy(study, alleeg, filename=filename, filepath=tmp_path)

    loaded, datasets = pop_loadstudy(filename, filepath=tmp_path)
    recomputed, alleeg = std_precomp(loaded, datasets, ["Cz"], erp="on", savetrials="on")
    _, after, loaded_times, _ = std_erpplot(recomputed, alleeg, channels=["Cz"], noplot="on")

    assert datasets[0]["trialinfo"][0] is not loaded["datasetinfo"][0]["trialinfo"][0]
    values = loaded["design"][0]["variable"][0]["value"]
    assert values == levels
    assert str(values) == str(levels)
    assert len(before) == len(after) == len(levels)
    np.testing.assert_array_equal(loaded_times, times)
    positions = [row["position"] for row in recomputed["changrp"][0]["erptrialinfo"][0]]
    assert positions == [row["position"] for row in study["datasetinfo"][0]["trialinfo"]]
    for level, count, original, restored in zip(levels, counts, before, after, strict=True):
        assert np.count_nonzero(np.isin(positions, level)) == count
        assert restored.shape == original.shape == (384, int(count > 0))
        np.testing.assert_array_equal(restored, original)


def test_loadstudy_ignores_mismatched_trialinfo(position_study, tmp_path):
    study, alleeg = position_study
    study["datasetinfo"][0]["trialinfo"].pop()
    pop_savestudy(study, alleeg, filename="demo.study", filepath=tmp_path)

    loaded, datasets = pop_loadstudy(tmp_path / "demo.study")
    assert len(loaded["datasetinfo"][0]["trialinfo"]) == 79
    assert not datasets[0].get("trialinfo")


def test_loadstudy_numeric_and_text_levels_without_datasets(position_study, tmp_path):
    study, alleeg = position_study
    study = std_makedesign(
        study, alleeg, 1, variable1="position", values1=[2.5, 0.5], variable2="type", values2=["square"]
    )
    pop_savestudy(study, alleeg, filename="demo.study", filepath=tmp_path)

    loaded, _ = pop_loadstudy(tmp_path / "demo.study", load_datasets=False)
    first, second = loaded["design"][0]["variable"]
    assert first["value"] == [2.5, 0.5]
    assert second["value"] == ["square"]


@pytest.mark.parametrize("filename", ["cache.study", "cache.json"])
@pytest.mark.parametrize(("target", "field"), [([1], "changrp"), ("components", "cluster")])
def test_std_precomp_reuses_saved_dataset_identities(study_subjects, tmp_path, filename, target, field):
    datasets = deepcopy(study_subjects[:2])
    for eeg in datasets:
        eeg.update(filename=f"{eeg['subject']}.set", filepath=str(tmp_path))
        pop_saveset(eeg, str(tmp_path / eeg["filename"]))
    study, alleeg = pop_study(None, datasets, name="Saved")
    study, alleeg = std_precomp(study, alleeg, target, erp="on", allcomps="on")
    sentinel = (np.asarray(study[field][0]["erpdata"]) + 1000).tolist()
    study[field][0]["erpdata"] = sentinel
    saved, _, _ = pop_savestudy(study, alleeg, filename=filename, filepath=tmp_path)
    loaded, alleeg = pop_loadstudy(filename, filepath=tmp_path)
    # pop_savestudy writes metadata only. Pair it with the arrays retained in memory.
    entry = loaded[field][0]
    assert "erpdata" not in entry
    assert entry["measureinfo"]["dataset_ids"] == saved[field][0]["measureinfo"]["dataset_ids"]
    entry["erpdata"] = saved[field][0]["erpdata"]
    entry["erptimes"] = saved[field][0]["erptimes"]
    result, _ = std_precomp(loaded, alleeg, target, erp="on", allcomps="on")
    np.testing.assert_array_equal(result[field][0]["erpdata"], sentinel)


def test_std_precomp_discards_stale_measures_without_dataset_ids():
    study, alleeg = _study_pair()
    study, alleeg = std_precomp(study, alleeg, [1], erp="on", spec="on")
    group = study["changrp"][0]
    group["measureinfo"].pop("dataset_ids", None)
    group["erpdata"] = (np.asarray(group["erpdata"]) + 1000).tolist()

    result, _ = std_precomp(study, alleeg, [1], erp="on")
    fresh, datasets = pop_study(None, alleeg, name="Fresh")
    expected, _ = std_precomp(fresh, datasets, [1], erp="on", recompute="on")
    np.testing.assert_array_equal(result["changrp"][0]["erpdata"], expected["changrp"][0]["erpdata"])
    assert "specdata" not in result["changrp"][0]


_READER_MEASURES = ("erp", "spec", "ersp", "itc", "erpim")
_PRECLUST_CACHED_MEASURES = ("erp", "spec", "ersp", "itc")


def _rotate_distinct_ica(eeg: dict, shift: int, angle: float, trial_offset: int) -> dict:
    updated = deepcopy(eeg)
    weights = np.asarray(updated["icaweights"], dtype=float)
    winv = np.asarray(updated["icawinv"], dtype=float)
    count = weights.shape[0]
    perm = np.roll(np.arange(count), shift)
    weights = weights[perm, :].copy()
    winv = winv[:, perm].copy()
    if angle != 0.0 and count >= 2:
        cos_a, sin_a = float(np.cos(angle)), float(np.sin(angle))
        rot = np.array([[cos_a, -sin_a], [sin_a, cos_a]], dtype=float)
        for start in range(0, count - 1, 2):
            weights[start : start + 2, :] = rot @ weights[start : start + 2, :]
            winv[:, start : start + 2] = winv[:, start : start + 2] @ rot.T
    updated["icaweights"] = weights
    updated["icawinv"] = winv
    updated["icaact"] = []
    updated["chanlocs"] = list(updated["chanlocs"])
    trials = int(updated.get("trials", 1) or 1)
    raw_epochs = updated.get("epoch")
    epochs = raw_epochs.tolist() if isinstance(raw_epochs, np.ndarray) else list(raw_epochs or [])
    trial_rows = []
    new_epochs = []
    for idx in range(trials):
        cond = "target" if (idx + trial_offset) % 2 == 0 else "standard"
        base_epoch = epochs[idx] if idx < len(epochs) and isinstance(epochs[idx], dict) else {}
        new_epochs.append({**base_epoch, "trial_cond": cond})
        trial_rows.append({"trial_cond": cond})
    updated["epoch"] = new_epochs
    updated["trialinfo"] = trial_rows
    return updated


def _precompute_all_reader_measures(datasets: list[dict], *, allcomps: str = "on") -> tuple[dict, list[dict]]:
    study, alleeg = pop_study(None, deepcopy(datasets), name="Reader parity")
    common = {
        "erp": "on",
        "spec": "on",
        "ersp": "on",
        "itc": "on",
        "erpim": "on",
        "savetrials": "on",
        "erspparams": _SMALL_GRID,
    }
    study, alleeg = std_precomp(study, alleeg, [1], **common)
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps=allcomps, **common)
    return study, alleeg


@pytest.fixture(scope="module")
def distinct_ica_subjects(study_subjects):
    configs = [(0, 0.0, 0), (5, 0.45, 1), (11, 0.95, 0)]
    datasets = []
    for idx, (eeg, (shift, angle, offset)) in enumerate(zip(study_subjects, configs, strict=True), start=1):
        ds = _rotate_distinct_ica(eeg, shift, angle, offset)
        ds.update(filename=f"S{idx}.set", filepath="/study_dir")
        datasets.append(ds)
    return datasets


@pytest.fixture(scope="module")
def precomputed_reader_pair(distinct_ica_subjects):
    return _precompute_all_reader_measures(distinct_ica_subjects[:2])


@pytest.fixture(scope="module")
def fresh_s2_reader_study(distinct_ica_subjects):
    return _precompute_all_reader_measures([distinct_ica_subjects[1]])


@pytest.fixture(scope="module")
def fresh_reordered_reader_study(distinct_ica_subjects):
    return _precompute_all_reader_measures([distinct_ica_subjects[1], distinct_ica_subjects[0]])


def test_readers_after_remove_channels(precomputed_reader_pair, fresh_s2_reader_study):
    study, alleeg = deepcopy(precomputed_reader_pair)
    fresh, fresh_alleeg = fresh_s2_reader_study
    alleeg, _ = pop_delset(alleeg, 1)
    study, alleeg = std_checkset(study, alleeg)
    assert study["design"][0]["cases"]["value"] == ["S2"]

    for measure in _READER_MEASURES:
        _, actual, x_act, y_act = (
            std_readerp(study, alleeg, channels=[1])
            if measure == "erp"
            else std_readdata(study, alleeg, datatype=measure, channels=[1])
        )
        _, expected, x_exp, y_exp = std_readdata(fresh, fresh_alleeg, datatype=measure, channels=[1])
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(x_act, x_exp)
        np.testing.assert_array_equal(y_act, y_exp)

    _, plot_cells, *_ = std_erpplot(study, alleeg, channels=[1], noplot="on")
    _, fresh_cells, *_ = std_erpplot(fresh, fresh_alleeg, channels=[1], noplot="on")
    np.testing.assert_array_equal(plot_cells[0], fresh_cells[0])

    trial_study = std_makedesign(
        deepcopy(study), alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    trial_fresh = std_makedesign(
        deepcopy(fresh), fresh_alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    _, trial_cells, *_ = std_erpplot(trial_study, alleeg, channels=[1], noplot="on")
    _, fresh_trial_cells, *_ = std_erpplot(trial_fresh, fresh_alleeg, channels=[1], noplot="on")
    for actual_cell, expected_cell in zip(trial_cells, fresh_trial_cells, strict=True):
        np.testing.assert_array_equal(actual_cell, expected_cell)

    spec = pop_chanplot_dialog_spec(study, alleeg, plot="off")
    subject_box = controls_by_tag(spec)["chan_onechan"]
    assert "S1" not in subject_box.string
    assert "S2" in subject_box.string

    _, _, fig = pop_chanplot(study, alleeg, channels=[1], measure="erp", mode="channels", plot="off", return_com=True)
    _, _, fresh_fig = pop_chanplot(
        fresh, fresh_alleeg, channels=[1], measure="erp", mode="channels", plot="off", return_com=True
    )
    try:
        np.testing.assert_array_equal(fig.axes[0].lines[0].get_ydata(), fresh_fig.axes[0].lines[0].get_ydata())
    finally:
        plt.close(fig)
        plt.close(fresh_fig)


def test_readers_after_remove_components(precomputed_reader_pair, fresh_s2_reader_study, caplog):
    study, alleeg = deepcopy(precomputed_reader_pair)
    fresh, fresh_alleeg = fresh_s2_reader_study
    study, alleeg = std_preclust(study, alleeg, 1, {"measure": "erp", "npca": 3})
    study, _ = pop_clust(study, alleeg, clus_num=2, return_com=True)
    assert len(study["cluster"]) == 3

    alleeg, _ = pop_delset(alleeg, 1)
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        study, alleeg = std_checkset(study, alleeg)
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == [
        "Fixing STUDY design to account for removed subjects",
        "Some datasets had been removed from the STUDY, clusters have been reinitialized",
    ]
    assert len(study["cluster"]) == 1
    assert study["cluster"][0]["child"] == []

    caplog.clear()
    with caplog.at_level(logging.WARNING):
        study, alleeg = std_checkset(study, alleeg)
    assert [record.getMessage() for record in caplog.records if record.levelno == logging.WARNING] == []

    for measure in _READER_MEASURES:
        _, actual, _, _ = (
            std_readerp(study, alleeg, clusters=1)
            if measure == "erp"
            else std_readdata(study, alleeg, datatype=measure, clusters=1)
        )
        _, expected, _, _ = std_readdata(fresh, fresh_alleeg, datatype=measure, clusters=1)
        np.testing.assert_array_equal(actual[0], expected[0])

    _, topo, chan_axis = std_readtopo(study, alleeg, clusters=1)
    _, fresh_topo, fresh_chan_axis = std_readtopo(fresh, fresh_alleeg, clusters=1)
    np.testing.assert_array_equal(topo[0], fresh_topo[0])
    np.testing.assert_array_equal(chan_axis, fresh_chan_axis)

    _, comp_cells, *_ = std_erpplot(study, alleeg, clusters=1, noplot="on")
    _, fresh_comp_cells, *_ = std_erpplot(fresh, fresh_alleeg, clusters=1, noplot="on")
    np.testing.assert_array_equal(comp_cells[0], fresh_comp_cells[0])

    trial_study = std_makedesign(
        deepcopy(study), alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    trial_fresh = std_makedesign(
        deepcopy(fresh), fresh_alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    _, trial_cells, *_ = std_erpplot(trial_study, alleeg, clusters=1, noplot="on")
    _, fresh_trial_cells, *_ = std_erpplot(trial_fresh, fresh_alleeg, clusters=1, noplot="on")
    for actual_cell, expected_cell in zip(trial_cells, fresh_trial_cells, strict=True):
        np.testing.assert_array_equal(actual_cell, expected_cell)

    topo_study, topo_fig = std_topoplot(deepcopy(study), alleeg, clusters=1, figure="off")
    fresh_topo_study, fresh_topo_fig = std_topoplot(deepcopy(fresh), fresh_alleeg, clusters=1, figure="off")
    try:
        np.testing.assert_array_equal(topo_study["cluster"][0]["topoall"], fresh_topo_study["cluster"][0]["topoall"])
        np.testing.assert_array_equal(topo_study["cluster"][0]["topo"], fresh_topo_study["cluster"][0]["topo"])
    finally:
        plt.close(topo_fig)
        plt.close(fresh_topo_fig)

    _, _, fig = pop_chanplot(
        study, alleeg, components=[1, 2], measure="erp", mode="components", plot="off", return_com=True
    )
    _, _, fresh_fig = pop_chanplot(
        fresh, fresh_alleeg, components=[1, 2], measure="erp", mode="components", plot="off", return_com=True
    )
    try:
        for line, fresh_line in zip(fig.axes[0].lines, fresh_fig.axes[0].lines, strict=True):
            np.testing.assert_array_equal(line.get_ydata(), fresh_line.get_ydata())
    finally:
        plt.close(fig)
        plt.close(fresh_fig)


def test_readers_after_remove_nonuniform_component_subset(distinct_ica_subjects):
    study, alleeg = pop_study(None, deepcopy(distinct_ica_subjects[:2]), name="Subset")
    study["datasetinfo"][0]["comps"] = [1, 4]
    study["datasetinfo"][1]["comps"] = [2, 3]
    study, alleeg = std_precomp(study, alleeg, "components", erp="on", scalp="on", allcomps="off")

    alleeg, _ = pop_delset(alleeg, 1)
    study, alleeg = std_checkset(study, alleeg)

    fresh, fresh_alleeg = pop_study(None, deepcopy(alleeg), name="FreshSubset")
    fresh["datasetinfo"][0]["comps"] = [2, 3]
    fresh, fresh_alleeg = std_precomp(fresh, fresh_alleeg, "components", erp="on", scalp="on", allcomps="off")

    _, actual_erp, _, _ = std_readerp(study, alleeg, clusters=1)
    _, expected_erp, _, _ = std_readerp(fresh, fresh_alleeg, clusters=1)
    np.testing.assert_array_equal(actual_erp[0], expected_erp[0])

    _, actual_topo, _ = std_readtopo(study, alleeg, clusters=1)
    _, expected_topo, _ = std_readtopo(fresh, fresh_alleeg, clusters=1)
    np.testing.assert_array_equal(actual_topo[0], expected_topo[0])

    with pytest.raises(ValueError, match="available component IDs: 2, 3"):
        std_readerp(study, alleeg, clusters=1, components=[1])
    with pytest.raises(ValueError, match="available component IDs: 2, 3"):
        pop_chanplot(study, alleeg, components=[1], measure="erp", mode="components", plot="off")

    plotted, _, fig = pop_chanplot(study, alleeg, measure="erp", mode="components", plot="off", return_com=True)
    plt.close(fig)
    assert plotted["etc"]["last_chanplot"]["components"] == [2, 3]


def test_std_preclust_after_remove_cached_and_scalp(
    precomputed_reader_pair, fresh_s2_reader_study, distinct_ica_subjects
):
    study, alleeg = deepcopy(precomputed_reader_pair)
    fresh, fresh_alleeg = fresh_s2_reader_study
    alleeg, _ = pop_delset(alleeg, 1)
    study, alleeg = std_checkset(study, alleeg)

    for measure in (*_PRECLUST_CACHED_MEASURES, "scalp"):
        clustered, _ = std_preclust(study, alleeg, 1, {"measure": measure, "npca": 3})
        clustered_twice, _ = std_preclust(clustered, alleeg, 1, {"measure": measure, "npca": 3})
        expected, _ = std_preclust(deepcopy(fresh), fresh_alleeg, 1, {"measure": measure, "npca": 3})
        np.testing.assert_array_equal(
            clustered["etc"]["preclust"]["preclustdata"],
            expected["etc"]["preclust"]["preclustdata"],
        )
        np.testing.assert_array_equal(
            clustered_twice["etc"]["preclust"]["preclustdata"],
            expected["etc"]["preclust"]["preclustdata"],
        )

    scalp_only, scalp_alleeg = pop_study(None, deepcopy(distinct_ica_subjects[:2]), name="ScalpOnly")
    scalp_only, scalp_alleeg = std_preclust(scalp_only, scalp_alleeg, 1, {"measure": "scalp", "npca": 3})
    scalp_alleeg, _ = pop_delset(scalp_alleeg, 1)
    direct_clustered, _ = std_preclust(deepcopy(scalp_only), deepcopy(scalp_alleeg), 1, {"measure": "scalp", "npca": 3})
    checked_study, checked_alleeg = std_checkset(scalp_only, scalp_alleeg)
    checked_clustered, _ = std_preclust(checked_study, checked_alleeg, 1, {"measure": "scalp", "npca": 3})
    expected_scalp, _ = std_preclust(deepcopy(fresh), fresh_alleeg, 1, {"measure": "scalp", "npca": 3})
    np.testing.assert_array_equal(
        direct_clustered["etc"]["preclust"]["preclustdata"],
        expected_scalp["etc"]["preclust"]["preclustdata"],
    )
    np.testing.assert_array_equal(
        checked_clustered["etc"]["preclust"]["preclustdata"],
        expected_scalp["etc"]["preclust"]["preclustdata"],
    )


@pytest.mark.parametrize("rebuild_design", [True, False])
def test_readers_refuse_replaced_new_subject_with_or_without_makedesign(
    precomputed_reader_pair, distinct_ica_subjects, rebuild_design
):
    study, alleeg = deepcopy(precomputed_reader_pair)
    alleeg = [alleeg[0], deepcopy(distinct_ica_subjects[2])]
    study["datasetinfo"][1]["subject"] = "S3"
    study, alleeg = std_checkset(study, alleeg)
    if rebuild_design:
        study = std_makedesign(study, alleeg, 1, delfiles="off")

    for measure in _READER_MEASURES:
        with pytest.raises(ValueError, match="std_precomp"):
            std_readdata(study, alleeg, datatype=measure, channels=[1])
        with pytest.raises(ValueError, match="std_precomp"):
            std_readdata(study, alleeg, datatype=measure, clusters=1)
    with pytest.raises(ValueError, match="std_precomp"):
        std_readtopo(study, alleeg, clusters=1)
    with pytest.raises(ValueError, match="std_precomp"):
        std_erpplot(study, alleeg, channels=[1], noplot="on")
    with pytest.raises(ValueError, match="std_precomp"):
        std_erpplot(study, alleeg, clusters=1, noplot="on")
    with pytest.raises(ValueError, match="std_precomp"):
        pop_chanplot(study, alleeg, channels=[1], measure="erp", mode="channels", plot="off")
    with pytest.raises(ValueError, match="std_precomp"):
        pop_chanplot(study, alleeg, components=[1], measure="erp", mode="components", plot="off")
    for measure in _PRECLUST_CACHED_MEASURES:
        with pytest.raises(ValueError, match="std_precomp"):
            std_preclust(study, alleeg, 1, {"measure": measure, "npca": 3})

    scalp_clustered, _ = std_preclust(study, alleeg, 1, {"measure": "scalp", "npca": 3})
    fresh_s1_s3, fresh_alleeg = pop_study(None, deepcopy(alleeg), name="FreshS1S3")
    fresh_scalp, _ = std_preclust(fresh_s1_s3, fresh_alleeg, 1, {"measure": "scalp", "npca": 3})
    np.testing.assert_array_equal(
        scalp_clustered["etc"]["preclust"]["preclustdata"],
        fresh_scalp["etc"]["preclust"]["preclustdata"],
    )


def test_pop_chanplot_refuses_components_missing_from_measures_of_other_datasets(distinct_ica_subjects):
    study, alleeg = pop_study(None, deepcopy(distinct_ica_subjects[:2]), name="Original")
    for row in study["datasetinfo"]:
        row["comps"] = [1, 2, 3]
    study, alleeg = std_precomp(study, alleeg, "components", erp="on")
    alleeg = [alleeg[0], deepcopy(distinct_ica_subjects[2])]
    study["datasetinfo"][1]["subject"] = "S3"
    study, alleeg = std_checkset(study, alleeg)
    with pytest.raises(ValueError, match="std_precomp"):
        pop_chanplot(study, alleeg, components=[5], measure="erp", mode="components", plot="off")


@pytest.mark.parametrize("mode", ["s2_v2_file", "keep_datasetinfo_subject"])
def test_readers_keep_old_rows_when_file_replaced_under_same_subject(
    precomputed_reader_pair, distinct_ica_subjects, mode
):
    original_study, _ = precomputed_reader_pair
    study, alleeg = deepcopy(precomputed_reader_pair)
    replacement = deepcopy(distinct_ica_subjects[2])
    if mode == "s2_v2_file":
        replacement.update(setname="Set 2 v2", filename="S2_v2.set", subject="S2", session=1, run=2)
    alleeg = [alleeg[0], replacement]
    study, alleeg = std_checkset(study, alleeg)
    assert study["datasetinfo"][1]["subject"] == "S2"

    for measure in _READER_MEASURES:
        _, ch_data, _, _ = std_readdata(study, alleeg, datatype=measure, channels=[1])
        _, orig_ch, _, _ = std_readdata(original_study, datatype=measure, channels=[1])
        np.testing.assert_array_equal(ch_data[0], orig_ch[0])

        _, comp_data, _, _ = std_readdata(study, alleeg, datatype=measure, clusters=1)
        _, orig_comp, _, _ = std_readdata(original_study, datatype=measure, clusters=1)
        np.testing.assert_array_equal(comp_data[0], orig_comp[0])

    _, topo, _ = std_readtopo(study, alleeg, clusters=1)
    _, orig_topo, _ = std_readtopo(original_study, clusters=1)
    np.testing.assert_array_equal(topo[0], orig_topo[0])

    for measure in _PRECLUST_CACHED_MEASURES:
        clustered, _ = std_preclust(study, alleeg, 1, {"measure": measure, "npca": 3})
        orig_clustered, _ = std_preclust(
            deepcopy(original_study), deepcopy(precomputed_reader_pair[1]), 1, {"measure": measure, "npca": 3}
        )
        np.testing.assert_array_equal(
            clustered["etc"]["preclust"]["preclustdata"],
            orig_clustered["etc"]["preclust"]["preclustdata"],
        )

    scalp_clustered, _ = std_preclust(study, alleeg, 1, {"measure": "scalp", "npca": 3})
    orig_scalp, _ = std_preclust(
        deepcopy(original_study), deepcopy(precomputed_reader_pair[1]), 1, {"measure": "scalp", "npca": 3}
    )
    fresh, fresh_alleeg = pop_study(None, deepcopy(alleeg), name="FreshReplacedSameSubject")
    fresh["datasetinfo"][1]["subject"] = "S2"
    fresh["datasetinfo"][1]["run"] = 2
    fresh, fresh_alleeg = std_checkset(fresh, fresh_alleeg)
    fresh_scalp, _ = std_preclust(fresh, fresh_alleeg, 1, {"measure": "scalp", "npca": 3})
    np.testing.assert_array_equal(
        scalp_clustered["etc"]["preclust"]["preclustdata"],
        fresh_scalp["etc"]["preclust"]["preclustdata"],
    )
    assert not np.array_equal(
        scalp_clustered["etc"]["preclust"]["preclustdata"],
        orig_scalp["etc"]["preclust"]["preclustdata"],
    )

    recomputed, _ = std_precomp(study, alleeg, [1], erp="on", recompute="off")
    fresh_erp, _ = std_precomp(fresh, fresh_alleeg, [1], erp="on", recompute="on")
    _, new_ch_erp, _, _ = std_readerp(recomputed, alleeg, channels=[1])
    _, exp_ch_erp, _, _ = std_readerp(fresh_erp, fresh_alleeg, channels=[1])
    np.testing.assert_array_equal(new_ch_erp[0], exp_ch_erp[0])
    assert not np.array_equal(new_ch_erp[0], std_readerp(original_study, channels=[1])[1][0])


@pytest.mark.parametrize("rename_kind", ["setname", "filename"])
def test_readers_accept_renamed_setname_or_filename(precomputed_reader_pair, rename_kind):
    original_study, original_alleeg = precomputed_reader_pair
    study, alleeg = deepcopy(precomputed_reader_pair)
    if rename_kind == "setname":
        alleeg[0]["setname"] = "Set 1 Renamed"
    else:
        alleeg[0]["filename"] = "S1_renamed.set"
    study, alleeg = std_checkset(study, alleeg)

    for measure in _READER_MEASURES:
        _, ch_data, _, _ = std_readdata(study, alleeg, datatype=measure, channels=[1])
        _, orig_ch, _, _ = std_readdata(original_study, original_alleeg, datatype=measure, channels=[1])
        np.testing.assert_array_equal(ch_data[0], orig_ch[0])

        _, comp_data, _, _ = std_readdata(study, alleeg, datatype=measure, clusters=1)
        _, orig_comp, _, _ = std_readdata(original_study, original_alleeg, datatype=measure, clusters=1)
        np.testing.assert_array_equal(comp_data[0], orig_comp[0])

    _, topo, _ = std_readtopo(study, alleeg, clusters=1)
    _, orig_topo, _ = std_readtopo(original_study, original_alleeg, clusters=1)
    np.testing.assert_array_equal(topo[0], orig_topo[0])

    _, ch_cells, *_ = std_erpplot(study, alleeg, channels=[1], noplot="on")
    _, orig_ch_cells, *_ = std_erpplot(original_study, original_alleeg, channels=[1], noplot="on")
    np.testing.assert_array_equal(ch_cells[0], orig_ch_cells[0])

    _, comp_cells, *_ = std_erpplot(study, alleeg, clusters=1, noplot="on")
    _, orig_comp_cells, *_ = std_erpplot(original_study, original_alleeg, clusters=1, noplot="on")
    np.testing.assert_array_equal(comp_cells[0], orig_comp_cells[0])

    topo_study, topo_fig = std_topoplot(deepcopy(study), alleeg, clusters=1, figure="off")
    orig_topo_study, orig_topo_fig = std_topoplot(deepcopy(original_study), original_alleeg, clusters=1, figure="off")
    try:
        np.testing.assert_array_equal(topo_study["cluster"][0]["topoall"], orig_topo_study["cluster"][0]["topoall"])
    finally:
        plt.close(topo_fig)
        plt.close(orig_topo_fig)

    for mode, kwargs in (("channels", {"channels": [1]}), ("components", {"components": [1, 2]})):
        _, _, fig = pop_chanplot(study, alleeg, measure="erp", mode=mode, plot="off", return_com=True, **kwargs)
        _, _, orig_fig = pop_chanplot(
            original_study, original_alleeg, measure="erp", mode=mode, plot="off", return_com=True, **kwargs
        )
        try:
            for line, orig_line in zip(fig.axes[0].lines, orig_fig.axes[0].lines, strict=True):
                np.testing.assert_array_equal(line.get_ydata(), orig_line.get_ydata())
        finally:
            plt.close(fig)
            plt.close(orig_fig)

    for measure in (*_PRECLUST_CACHED_MEASURES, "scalp"):
        clustered, _ = std_preclust(study, alleeg, 1, {"measure": measure, "npca": 3})
        orig_clustered, _ = std_preclust(
            deepcopy(original_study), deepcopy(original_alleeg), 1, {"measure": measure, "npca": 3}
        )
        np.testing.assert_array_equal(
            clustered["etc"]["preclust"]["preclustdata"],
            orig_clustered["etc"]["preclust"]["preclustdata"],
        )


def test_readers_refuse_renamed_subject(precomputed_reader_pair):
    study, alleeg = deepcopy(precomputed_reader_pair)
    alleeg[0]["subject"] = "S1_renamed"
    study["datasetinfo"][0]["subject"] = "S1_renamed"
    study, alleeg = std_checkset(study, alleeg)

    for measure in _READER_MEASURES:
        with pytest.raises(ValueError, match="std_precomp"):
            std_readdata(study, alleeg, datatype=measure, channels=[1])
        with pytest.raises(ValueError, match="std_precomp"):
            std_readdata(study, alleeg, datatype=measure, clusters=1)
    with pytest.raises(ValueError, match="std_precomp"):
        std_readtopo(study, alleeg, clusters=1)
    with pytest.raises(ValueError, match="std_precomp"):
        std_erpplot(study, alleeg, channels=[1], noplot="on")
    with pytest.raises(ValueError, match="std_precomp"):
        pop_chanplot(study, alleeg, channels=[1], measure="erp", mode="channels", plot="off")
    for measure in _PRECLUST_CACHED_MEASURES:
        with pytest.raises(ValueError, match="std_precomp"):
            std_preclust(study, alleeg, 1, {"measure": measure, "npca": 3})


def test_std_topoplot_preserves_component_maps(distinct_ica_subjects):
    study, alleeg = pop_study(None, deepcopy(distinct_ica_subjects[:2]), name="Scalp maps")
    study["datasetinfo"][0]["comps"] = [1, 4]
    study["datasetinfo"][1]["comps"] = [2, 3]
    study, alleeg = std_precomp(study, alleeg, "components", scalp="on", allcomps="off")
    study["datasetinfo"].reverse()
    study, alleeg = std_checkset(study, alleeg[::-1])
    study = std_createclust(study, alleeg, clusterind=[1, 2, 1, 2])

    original = {}
    for index in (1, 2):
        _, maps, channels = std_readtopo(study, alleeg, clusters=index)
        original[index] = maps[0].copy(), channels.copy()
    np.testing.assert_array_equal(original[2][0], [alleeg[0]["icawinv"][:, 1], alleeg[1]["icawinv"][:, 0]])

    plots = []
    for _ in range(2):
        study, fig = std_topoplot(study, alleeg, clusters=1, figure="off")
        try:
            parent = study["cluster"][0]
            plots.append(tuple(np.array(parent[field]) for field in ("topo", "topoall", "topopol")))
        finally:
            plt.close(fig)

    for index, (expected, axis) in original.items():
        _, maps, channels = std_readtopo(study, alleeg, clusters=index)
        np.testing.assert_array_equal(maps[0], expected)
        np.testing.assert_array_equal(channels, axis)
    for first, second in zip(*plots, strict=True):
        np.testing.assert_array_equal(first, second)
    mean, aligned, polarity = plots[1]
    np.testing.assert_array_equal(mean, aligned.mean(axis=0))
    raw = original[1][0]
    flat = raw.reshape(-1, raw.shape[-1])
    np.testing.assert_array_equal(aligned * polarity[:, None], flat[~np.isnan(flat).all(axis=1)])

    _, report = std_checkfiles(study, alleeg, return_report=True)
    assert report["measure_cache"]["checked"] == [
        {"group": "cluster", "index": 1, "field": "topodata", "shape": list(raw.shape)}
    ]
    cleared = std_rmalldatafields(study, "components")
    assert {"topodata", "topo", "topoall", "topopol"}.isdisjoint(cleared["cluster"][0])


def test_readers_after_reorder_datasets(precomputed_reader_pair, fresh_reordered_reader_study, distinct_ica_subjects):
    original_study, _ = precomputed_reader_pair
    study, alleeg = deepcopy(precomputed_reader_pair)
    fresh, fresh_alleeg = fresh_reordered_reader_study

    alleeg = [alleeg[1], alleeg[0]]
    study["datasetinfo"] = [study["datasetinfo"][1], study["datasetinfo"][0]]
    study, alleeg = std_checkset(study, alleeg)

    for measure in _READER_MEASURES:
        _, ch_data, _, _ = std_readdata(study, alleeg, datatype=measure, channels=[1])
        _, exp_ch, _, _ = std_readdata(fresh, fresh_alleeg, datatype=measure, channels=[1])
        np.testing.assert_array_equal(ch_data[0], exp_ch[0])
        assert not np.array_equal(ch_data[0], std_readdata(original_study, datatype=measure, channels=[1])[1][0])

        _, comp_data, _, _ = std_readdata(study, alleeg, datatype=measure, clusters=1)
        _, exp_comp, _, _ = std_readdata(fresh, fresh_alleeg, datatype=measure, clusters=1)
        np.testing.assert_array_equal(comp_data[0], exp_comp[0])

    _, topo, _ = std_readtopo(study, alleeg, clusters=1)
    _, exp_topo, _ = std_readtopo(fresh, fresh_alleeg, clusters=1)
    np.testing.assert_array_equal(topo[0], exp_topo[0])

    _, ch_cells, *_ = std_erpplot(study, alleeg, channels=[1], noplot="on")
    _, exp_ch_cells, *_ = std_erpplot(fresh, fresh_alleeg, channels=[1], noplot="on")
    np.testing.assert_array_equal(ch_cells[0], exp_ch_cells[0])

    _, comp_cells, *_ = std_erpplot(study, alleeg, clusters=1, noplot="on")
    _, exp_comp_cells, *_ = std_erpplot(fresh, fresh_alleeg, clusters=1, noplot="on")
    np.testing.assert_array_equal(comp_cells[0], exp_comp_cells[0])

    trial_study = std_makedesign(
        deepcopy(study), alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    trial_fresh = std_makedesign(
        deepcopy(fresh), fresh_alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    for target_kwargs in ({"channels": [1]}, {"clusters": 1}):
        _, actual_cells, *_ = std_erpplot(trial_study, alleeg, noplot="on", **target_kwargs)
        _, expected_cells, *_ = std_erpplot(trial_fresh, fresh_alleeg, noplot="on", **target_kwargs)
        for actual_cell, expected_cell in zip(actual_cells, expected_cells, strict=True):
            np.testing.assert_array_equal(actual_cell, expected_cell)

    topo_study, topo_fig = std_topoplot(deepcopy(study), alleeg, clusters=1, figure="off")
    fresh_topo_study, fresh_topo_fig = std_topoplot(deepcopy(fresh), fresh_alleeg, clusters=1, figure="off")
    try:
        np.testing.assert_array_equal(topo_study["cluster"][0]["topoall"], fresh_topo_study["cluster"][0]["topoall"])
        np.testing.assert_array_equal(topo_study["cluster"][0]["topo"], fresh_topo_study["cluster"][0]["topo"])
    finally:
        plt.close(topo_fig)
        plt.close(fresh_topo_fig)

    for mode, kwargs in (("channels", {"channels": [1]}), ("components", {"components": [1, 2]})):
        _, _, fig = pop_chanplot(study, alleeg, measure="erp", mode=mode, plot="off", return_com=True, **kwargs)
        _, _, fresh_fig = pop_chanplot(
            fresh, fresh_alleeg, measure="erp", mode=mode, plot="off", return_com=True, **kwargs
        )
        try:
            for line, fresh_line in zip(fig.axes[0].lines, fresh_fig.axes[0].lines, strict=True):
                np.testing.assert_array_equal(line.get_ydata(), fresh_line.get_ydata())
        finally:
            plt.close(fig)
            plt.close(fresh_fig)

    for measure in (*_PRECLUST_CACHED_MEASURES, "scalp"):
        clustered, _ = std_preclust(study, alleeg, 1, {"measure": measure, "npca": 3})
        expected, _ = std_preclust(deepcopy(fresh), fresh_alleeg, 1, {"measure": measure, "npca": 3})
        np.testing.assert_array_equal(
            clustered["etc"]["preclust"]["preclustdata"],
            expected["etc"]["preclust"]["preclustdata"],
        )

    pre_reord, _ = std_preclust(deepcopy(study), deepcopy(alleeg), 1, {"measure": "erp", "npca": 3})
    clust_reord, _ = pop_clust(pre_reord, alleeg, clus_num=2, return_com=True)
    renamed_clust = deepcopy(clust_reord)
    renamed_alleeg = deepcopy(alleeg)
    renamed_alleeg[0]["filename"] = "S2_after_clust.set"
    renamed_clust, renamed_alleeg = std_checkset(renamed_clust, renamed_alleeg)
    np.testing.assert_array_equal(
        std_readerp(renamed_clust, renamed_alleeg, clusters=2)[1][0],
        std_readerp(clust_reord, alleeg, clusters=2)[1][0],
    )
    np.testing.assert_array_equal(
        std_readtopo(renamed_clust, renamed_alleeg, clusters=2)[1][0],
        std_readtopo(clust_reord, alleeg, clusters=2)[1][0],
    )
    trial_clust = std_makedesign(
        deepcopy(renamed_clust),
        renamed_alleeg,
        1,
        variable1="trial_cond",
        values1=["standard", "target"],
        delfiles="off",
    )
    base_trial_clust = std_makedesign(
        deepcopy(clust_reord), alleeg, 1, variable1="trial_cond", values1=["standard", "target"], delfiles="off"
    )
    for actual_cell, expected_cell in zip(
        std_erpplot(trial_clust, renamed_alleeg, clusters=2, noplot="on")[1],
        std_erpplot(base_trial_clust, alleeg, clusters=2, noplot="on")[1],
        strict=True,
    ):
        np.testing.assert_array_equal(actual_cell, expected_cell)

    subset, subset_alleeg = pop_study(None, deepcopy(distinct_ica_subjects[:2]), name="SubsetReorder")
    subset["datasetinfo"][0]["comps"] = [1, 4]
    subset["datasetinfo"][1]["comps"] = [2, 3]
    subset, subset_alleeg = std_precomp(subset, subset_alleeg, "components", erp="on", allcomps="off")
    subset_alleeg = [subset_alleeg[1], subset_alleeg[0]]
    subset["datasetinfo"] = [subset["datasetinfo"][1], subset["datasetinfo"][0]]
    subset, subset_alleeg = std_checkset(subset, subset_alleeg)

    fresh_sub, fresh_sub_alleeg = pop_study(None, deepcopy(subset_alleeg), name="FreshSubsetReorder")
    fresh_sub["datasetinfo"][0]["comps"] = [2, 3]
    fresh_sub["datasetinfo"][1]["comps"] = [1, 4]
    fresh_sub, fresh_sub_alleeg = std_precomp(fresh_sub, fresh_sub_alleeg, "components", erp="on", allcomps="off")
    np.testing.assert_array_equal(
        std_readerp(subset, subset_alleeg, clusters=1)[1][0],
        std_readerp(fresh_sub, fresh_sub_alleeg, clusters=1)[1][0],
    )


def test_readers_multi_dataset_per_subject_and_ambiguous_duplicates(distinct_ica_subjects):
    s1_ses1 = deepcopy(distinct_ica_subjects[0])
    s1_ses2 = deepcopy(distinct_ica_subjects[2])
    s1_ses2.update(setname="S1 Session 2", filename="S1_ses2.set", subject="S1", session=2, run=1)
    s2_ses1 = deepcopy(distinct_ica_subjects[1])
    study, alleeg = pop_study(None, [s1_ses1, s1_ses2, s2_ses1], name="MultiSession")
    study, alleeg = std_precomp(study, alleeg, [1], erp="on")
    study, alleeg = std_precomp(study, alleeg, "components", erp="on", allcomps="on")

    rem_study, rem_alleeg = deepcopy(study), deepcopy(alleeg)
    rem_alleeg, _ = pop_delset(rem_alleeg, 1)
    rem_study, rem_alleeg = std_checkset(rem_study, rem_alleeg)
    fresh_rem, fresh_rem_alleeg = pop_study(None, deepcopy(rem_alleeg), name="FreshRem")
    fresh_rem, fresh_rem_alleeg = std_precomp(fresh_rem, fresh_rem_alleeg, [1], erp="on")
    fresh_rem, fresh_rem_alleeg = std_precomp(fresh_rem, fresh_rem_alleeg, "components", erp="on", allcomps="on")
    np.testing.assert_array_equal(
        std_readerp(rem_study, rem_alleeg, channels=[1])[1][0],
        std_readerp(fresh_rem, fresh_rem_alleeg, channels=[1])[1][0],
    )
    np.testing.assert_array_equal(
        std_readerp(rem_study, rem_alleeg, clusters=1)[1][0],
        std_readerp(fresh_rem, fresh_rem_alleeg, clusters=1)[1][0],
    )

    reord_study, reord_alleeg = deepcopy(study), deepcopy(alleeg)
    reord_alleeg[0]["filename"] = "S1_ses1_moved.set"
    reord_alleeg[1]["filename"] = "S1_ses2_moved.set"
    reord_alleeg = [reord_alleeg[1], reord_alleeg[2], reord_alleeg[0]]
    reord_study["datasetinfo"] = [
        reord_study["datasetinfo"][1],
        reord_study["datasetinfo"][2],
        reord_study["datasetinfo"][0],
    ]
    reord_study, reord_alleeg = std_checkset(reord_study, reord_alleeg)
    fresh_reord, fresh_reord_alleeg = pop_study(None, deepcopy(reord_alleeg), name="FreshReord")
    fresh_reord, fresh_reord_alleeg = std_precomp(fresh_reord, fresh_reord_alleeg, [1], erp="on")
    fresh_reord, fresh_reord_alleeg = std_precomp(
        fresh_reord, fresh_reord_alleeg, "components", erp="on", allcomps="on"
    )
    np.testing.assert_array_equal(
        std_readerp(reord_study, reord_alleeg, channels=[1])[1][0],
        std_readerp(fresh_reord, fresh_reord_alleeg, channels=[1])[1][0],
    )
    np.testing.assert_array_equal(
        std_preclust(reord_study, reord_alleeg, 1, {"measure": "erp", "npca": 3})[0]["etc"]["preclust"]["preclustdata"],
        std_preclust(fresh_reord, fresh_reord_alleeg, 1, {"measure": "erp", "npca": 3})[0]["etc"]["preclust"][
            "preclustdata"
        ],
    )

    dup_a = deepcopy(distinct_ica_subjects[0])
    dup_b = deepcopy(distinct_ica_subjects[2])
    dup_b.update(setname="S1 Dup", filename="S1_b.set", subject="S1", session=1, run=1)
    dup_study, dup_alleeg = pop_study(None, [dup_a, dup_b], name="DuplicateKeys")
    dup_study, dup_alleeg = std_precomp(dup_study, dup_alleeg, [1], erp="on")
    dup_alleeg[0]["filename"] = "S1_x.set"
    dup_alleeg[1]["filename"] = "S1_y.set"
    dup_study, dup_alleeg = std_checkset(dup_study, dup_alleeg)
    with pytest.raises(ValueError, match="std_precomp"):
        std_readerp(dup_study, dup_alleeg, channels=[1])


@pytest.mark.parametrize("filename", ["reader_cache.study", "reader_cache.json"])
def test_readers_after_savestudy_resavedatasets_and_loadstudy(distinct_ica_subjects, tmp_path, filename):
    root = tmp_path / "derivatives"
    save_dir = root / "saved"
    moved_dir = root / "moved"
    save_dir.mkdir(parents=True)
    moved_dir.mkdir(parents=True)

    datasets = deepcopy(distinct_ica_subjects[:2])
    for eeg in datasets:
        eeg.update(filepath="", saved="no")
    study, alleeg = pop_study(None, datasets, name="SaveLoad")
    study, alleeg = std_precomp(study, alleeg, [1], erp="on")
    expected_erp = deepcopy(std_readerp(study, alleeg, channels=[1])[1][0])

    saved, saved_alleeg, _ = pop_savestudy(study, alleeg, filename=filename, filepath=save_dir, resavedatasets="on")
    saved, saved_alleeg = std_checkset(saved, saved_alleeg)
    np.testing.assert_array_equal(std_readerp(saved, saved_alleeg, channels=[1])[1][0], expected_erp)

    loaded, loaded_alleeg = pop_loadstudy(filename, filepath=save_dir)
    with pytest.raises(ValueError, match="have not been precomputed"):
        std_readerp(loaded, loaded_alleeg, channels=[1])

    for item in save_dir.iterdir():
        (moved_dir / item.name).write_bytes(item.read_bytes())
    moved_loaded, moved_alleeg = pop_loadstudy(filename, filepath=moved_dir)
    moved_loaded["changrp"][0]["erpdata"] = saved["changrp"][0]["erpdata"]
    moved_loaded["changrp"][0]["erptimes"] = saved["changrp"][0]["erptimes"]
    np.testing.assert_array_equal(std_readerp(moved_loaded, moved_alleeg, channels=[1])[1][0], expected_erp)


def test_std_readdata_refuses_measures_without_dataset_ids():
    study, alleeg = _study_pair()
    study, alleeg = std_precomp(study, alleeg, [1], erp="on")
    del study["changrp"][0]["measureinfo"]["dataset_ids"]
    with pytest.raises(ValueError, match="std_precomp"):
        std_readerp(study, alleeg, channels=[1])


def test_std_precomp_keeps_other_channel_measures():
    study, alleeg = _study_pair()
    first, alleeg = std_precomp(study, alleeg, [1, 2], erp="on", spec="on")
    before = deepcopy(first["changrp"])
    second, _ = std_precomp(first, alleeg, [1], ersp="on", itc="on", erspparams=_SMALL_GRID)
    assert [group["name"] for group in second["changrp"]] == ["Ch1", "Ch2"]
    ch1, ch2 = second["changrp"]
    assert ch2 == before[1]
    assert "erspdata" not in ch2 and "itcdata" not in ch2
    for field in ("erpdata", "erptimes", "specdata", "specfreqs"):
        np.testing.assert_array_equal(ch1[field], before[0][field])
    assert ch1["measureinfo"]["computed"] == ["erp", "spec", "ersp", "itc"]

    combined, _ = std_precomp(study, alleeg, [1], erp="on", spec="on", ersp="on", itc="on", erspparams=_SMALL_GRID)
    for field in ("erpdata", "specdata", "erspdata", "itcdata"):
        np.testing.assert_array_equal(ch1[field], combined["changrp"][0][field])


def test_std_precomp_spectrum_keeps_both_erps():
    study, alleeg = _study_pair()
    first, alleeg = std_precomp(study, alleeg, [1, 2], erp="on")
    second, _ = std_precomp(first, alleeg, [1, 2], spec="on")
    for old, new in zip(first["changrp"], second["changrp"], strict=True):
        np.testing.assert_array_equal(new["erpdata"], old["erpdata"])


def test_std_precomp_removes_only_recomputed_trials():
    study, alleeg = _study_pair()
    first, alleeg = std_precomp(
        study, alleeg, [1], erp="on", ersp="on", itc="on", savetrials="on", erspparams=_SMALL_GRID
    )
    second, _ = std_precomp(first, alleeg, [1], ersp="on", recompute="on", erspparams={**_SMALL_GRID, "timesout": 7})
    group = second["changrp"][0]
    assert group.keys().isdisjoint({"erspdatatrials", "erspsubjinds", "ersptrialinfo"})
    for field in ("erpdatatrials", "itcdatatrials"):
        np.testing.assert_array_equal(group[field], first["changrp"][0][field])
    assert set(group["measureinfo"]["trial_cache"]) == {"erpdatatrials", "itcdatatrials"}


def test_std_precomp_keeps_stored_channel_positions():
    study, alleeg = _study_pair()
    study["changrp"] = [{"name": label} for label in ("Ch1", "Ch2", "Ch3")]
    study, alleeg = std_precomp(study, alleeg, [2], erp="on")
    assert [group["name"] for group in study["changrp"]] == ["Ch2"]
    study, alleeg = std_precomp(study, alleeg, [1], erp="on")
    assert [group["name"] for group in study["changrp"]] == ["Ch2", "Ch1"]
    study, alleeg = std_precomp(study, alleeg, [2], spec="on")
    assert [group["name"] for group in study["changrp"]] == ["Ch2", "Ch1"]
    _, data, _, _ = std_readdata(study, alleeg, channels=[1], datatype="spec")
    np.testing.assert_array_equal(data[0], study["changrp"][0]["specdata"])


def test_std_precomp_keeps_pac():
    study, alleeg = _study_pair()
    first, alleeg = std_pac(
        study,
        alleeg,
        channels1=[1],
        channels2=[1],
        freqs=[20, 40],
        freqphase=[10],
        nfreqs=4,
        timesout=[230, 240, 250, 260],
    )
    second, _ = std_precomp(first, alleeg, [1], erp="on")
    group = second["changrp"][0]
    np.testing.assert_array_equal(group["pacdata"], first["changrp"][0]["pacdata"])
    assert group["measureinfo"]["computed"] == ["pac", "erp"]


def test_channel_reads_and_plots_use_channels_holding_measure():
    study, alleeg = _study_pair()
    study, alleeg = std_precomp(study, alleeg, [1, 2], erp="on", spec="on")
    study, alleeg = std_precomp(study, alleeg, [1], ersp="on", itc="on", erspparams=_SMALL_GRID)
    _, data, _, _ = std_readdata(study, alleeg, datatype="ersp", channels="channels")
    _, named, _, _ = std_readdata(study, alleeg, datatype="ersp", channels=["Ch1"])
    assert len(data) == 1
    np.testing.assert_array_equal(data[0], named[0])
    with pytest.raises(ValueError, match="ERSP measures have not been precomputed.*Ch2"):
        std_readdata(study, alleeg, datatype="ersp", channels=["Ch2"])
    assert len(std_readdata(study, alleeg, datatype="erp", channels="channels")[1]) == 2
    *_, figure = std_erspplot(study, alleeg)
    plt.close(figure)

    study, alleeg = std_precomp(study, alleeg, [3], spec="on")
    plotted, _, figure = pop_chanplot(study, alleeg, measure="erp", plot="off", return_com=True)
    plt.close(figure)
    assert plotted["etc"]["last_chanplot"]["channels"] == [1, 2]


def test_channel_reads_reject_mixed_axes():
    study, alleeg = _study_pair()
    study, alleeg = std_precomp(study, alleeg, [1, 2], ersp="on", erspparams=_SMALL_GRID)
    study, alleeg = std_precomp(
        study, alleeg, [1], ersp="on", recompute="on", erspparams={**_SMALL_GRID, "timesout": 7}
    )
    with pytest.raises(ValueError, match="Ch1.*Ch2"):
        std_readdata(study, alleeg, datatype="ersp", channels="channels")
    for label, count in (("Ch1", 7), ("Ch2", 5)):
        _, data, times, _ = std_readdata(study, alleeg, datatype="ersp", channels=label)
        assert data[0].shape[-1] == times.size == count


_ERSP_GRID = {"cycles": 0, "nfreqs": 8, "freqs": [5, 20], "timesout": 20}
_ERSP_OPTIONS = (
    {},
    {"trialbase": "on"},
    {"basenorm": "on"},
    {"scale": "abs"},
    {"baseline": [-500, 0]},
    {"baseline": np.nan},
    {"trialbase": "full"},
    {"basenorm": "on", "baseline": np.nan},
)


def _ersp_study(recordings):
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    datasets = []
    for index, trials in enumerate((range(1, 18), range(18, 38))[:recordings], start=1):
        part = pop_select(eeg, trial=list(trials))
        part.update(subject="S01", session=1, condition=f"c{index}")
        datasets.append(part)
    study, alleeg = pop_study(None, datasets, name="ERSP options")
    if recordings == 1:
        study = std_makedesign(study, alleeg, 1, variable1="")
    else:
        study = std_makedesign(study, alleeg, 1, variable1="condition", values1=[["c1", "c2"]])
    return study, alleeg


@pytest.mark.parametrize("target", ["Cz", "components"])
@pytest.mark.parametrize("options", _ERSP_OPTIONS)
def test_ersp_options(double_precision, target, options):
    study, alleeg = _ersp_study(1)
    study["datasetinfo"][0]["comps"] = [1]
    field = "cluster" if target == "components" else "changrp"
    args = {"ersp": "on", "itc": "on", "savetrials": "on"}
    raw, _ = std_precomp(study, alleeg, target, **args, erspparams={**_ERSP_GRID, "baseline": np.nan})
    original = raw[field][0]
    trials = np.asarray(original["erspdatatrials"]).reshape(8, 20, 17)
    times = np.asarray(original["ersptimes"])
    baseline = options.get("baseline", 0)
    disabled = np.isnan(baseline).all()
    mask = times < 0
    if isinstance(baseline, list):
        mask = (times >= baseline[0]) & (times <= baseline[1])
    elif disabled:
        mask = np.ones(times.size, dtype=bool)
    mode = options.get("trialbase", "off")
    if mode != "off":
        reference = trials if mode == "full" else trials[:, mask]
        trials = trials / reference.mean(axis=1, keepdims=True)
    base = trials.mean(axis=2)[:, mask]
    mean = base.mean(axis=1, keepdims=True)
    zscore = options.get("basenorm") == "on" and not disabled
    if zscore:
        trials = (trials - mean[..., None]) / base.std(axis=1, ddof=1)[:, None, None]
    elif mode != "on" and not disabled:
        trials = trials / mean[..., None]
    expected = trials.mean(axis=2)
    if options.get("scale") != "abs" and not zscore:
        expected = 10 * np.log10(expected)
        if not disabled and mode == "off":
            mean = 10 * np.log10(mean)

    params = {**_ERSP_GRID, **options}
    reused, _ = std_precomp(raw, alleeg, target, **args, erspparams=params)
    updated, _ = std_precomp(raw, alleeg, target, **args, recompute="on", erspparams=params)
    cache = updated[field][0]
    np.testing.assert_array_equal(reused[field][0]["erspdata"], cache["erspdata"])
    np.testing.assert_array_equal(cache["itcdata"], original["itcdata"])
    np.testing.assert_allclose(np.squeeze(cache["erspbase"]), mean.ravel(), rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.squeeze(cache["erspdatatrials"]), trials, rtol=0, atol=1e-10)
    np.testing.assert_allclose(np.squeeze(cache["erspdata"]), expected, rtol=0, atol=1e-10)


# R2025b, 8f38b7bd5, Cz: maximum absolute error 6.10e-6, relative error 1.64e-3.
@pytest.mark.parity
def test_matlab_std_erspplot_options(eeglab_matlab_engine, double_precision):
    maps, times, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_erspplot_options", str(_SAMPLE_EPOCHS), True, nargout=3
    )
    assert np.isrealobj(maps) and np.isfinite(maps).all()
    for recordings in (1, 2):
        study, alleeg = _ersp_study(recordings)
        for index, options in enumerate(_ERSP_OPTIONS):
            study, alleeg = std_precomp(
                study, alleeg, ["Cz"], ersp="on", recompute="on", erspparams={**_ERSP_GRID, **options}
            )
            _, [actual], t, f, _ = std_erspplot(study, alleeg, channels=["Cz"], noplot="on")
            np.testing.assert_array_equal(t, np.ravel(times))
            np.testing.assert_array_equal(f, np.ravel(freqs))
            assert actual.shape == (8, 20, 1) and np.isrealobj(actual) and np.isfinite(actual).all()
            np.testing.assert_allclose(
                actual[..., 0], maps[:, :, index, recordings - 1], rtol=0, atol=1e-5, err_msg=str((recordings, options))
            )


def test_matlab_std_precomp_two_channel_calls(eeglab_matlab_engine):
    params = _SMALL_GRID
    erp, spectra, specfreqs, ersp, itc, times, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_precomp_two_calls", str(_SAMPLE_EPOCHS), nargout=7, **params
    )
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    labels = [channel["labels"] for channel in eeg["chanlocs"][:2]]
    study, alleeg = pop_study(None, [eeg], name="Sample study")
    study, alleeg = std_precomp(study, alleeg, labels, erp="on", spec="on", recompute="on")
    study, _ = std_precomp(study, alleeg, labels[:1], ersp="on", itc="on", erspparams=params, recompute="on")
    groups = study["changrp"]
    _check_ersp_group(groups[0], np.ravel(freqs), np.ravel(times), ersp, itc)
    np.testing.assert_allclose(groups[0]["specfreqs"], np.ravel(specfreqs), rtol=1e-15, atol=0)
    for field, reference in (("erpdata", erp), ("specdata", spectra)):
        actual = np.stack([group[field][0] for group in groups], axis=1)
        step = np.spacing(np.float32(np.abs(reference).max()))
        np.testing.assert_allclose(actual, reference, rtol=0, atol=step)


def test_std_precomp_baseline_and_design_contract(caplog):
    study, alleeg = _study_pair()
    alleeg[0]["times"] = np.asarray([-100.0, 0.0, 100.0, 200.0])
    alleeg[0]["xmin"] = -0.1
    alleeg[0]["xmax"] = 0.2
    alleeg[0]["pnts"] = 4
    alleeg[0]["data"] = np.asarray([[[1.0, 3.0], [5.0, 7.0], [20.0, 30.0], [40.0, 50.0]]])
    alleeg[0]["nbchan"] = 1
    alleeg[0]["chanlocs"] = [{"labels": "Cz"}]
    alleeg[1] = deepcopy(alleeg[0])
    alleeg[1]["data"] = alleeg[1]["data"] + 10.0

    with caplog.at_level(logging.WARNING, logger="eegprep.functions.studyfunc.std_precomp"):
        study, _alleeg, _command = std_precomp(
            study,
            alleeg,
            [1],
            erp="on",
            design=2,
            erpparams={"rmbase": [-100, 0]},
            interp="on",
            return_com=True,
        )

    erpdata = np.asarray(study["changrp"][0]["erpdata"])
    assert study["changrp"][0]["measureinfo"]["design"] == 2
    assert study["etc"]["eegprep"]["study_measures"]["design"] == 2
    np.testing.assert_allclose(np.mean(erpdata[:, :2], axis=1), 0.0)
    assert "ignoring EEGLAB-only option(s): interp" not in caplog.text


def _removal_study(interpolate=False):
    first = _memory_sample(_SAMPLE_EPOCHS)
    first["subject"] = "S01"
    second = pop_select(first, nochannel=["FPz"]) if interpolate else deepcopy(first)
    # MATLAB pop_select keeps the activations of the original 32-channel decomposition.
    second["icaact"] = first["icaact"]
    for eeg in (first, second):
        eeg["reject"]["gcompreject"] = np.isin(np.arange(1, 33), [1, 3])
    second["subject"] = "S02"
    study, datasets = pop_study(None, [first, second], name="Removal")
    study["cluster"].append({"name": "Artifacts", "sets": [[1, 1, 2]], "comps": [2, 5, 4]})
    return study, datasets


def _removal_measures(options, channels):
    study, datasets = _removal_study("interp" in options)
    original = [eeg["data"].copy() for eeg in datasets]
    study, returned, command = std_precomp(study, datasets, channels, erp="on", spec="on", return_com=True, **options)
    for eeg, data in zip(returned, original, strict=True):
        np.testing.assert_array_equal(eeg["data"], data)
    for key, value in options.items():
        assert study["etc"]["eegprep"]["study_measures"][key] == value
        assert f"{key}={value!r}" in command
    return tuple(np.stack([g[key] for g in study["changrp"]]).transpose(2, 0, 1) for key in ("erpdata", "specdata"))


# MATLAB R2025b, EEGLAB 7620314bc, eegprep_test_std_precomp_rmcomps_interp.
# Samples/bins 1 and 11, FPz and F3, both subjects. std_readdata packs doubles into single cells.
_REMOVAL_CASES = [
    (
        {"rmicacomps": "on"},
        [1.9994456, 1.9994456, 1.3238025, 1.3238025, 0.23222545, 0.23222545, 1.5031765, 1.5031765],
        [21.620787, 21.620787, 20.123251, 20.123251, 10.701349, 10.701349, 12.707369, 12.707369],
    ),
    (
        {"rmicacomps": "processica"},
        [1.4463843, 1.4463843, 1.3744028, 1.3744028, 0.67758566, 0.67758566, -0.842746, -0.842746],
        [26.023354, 26.023354, 20.234272, 20.234272, 5.2191114, 5.2191114, 7.521403, 7.521403],
    ),
    (
        {"rmclust": [2]},
        [3.721231, 3.145184, 2.9121494, 2.3655877, 0.6217645, 0.79736024, 0.31888705, 0.5360211],
        [27.053417, 26.871153, 22.972174, 22.846031, 10.902639, 11.74008, 13.219279, 14.199977],
    ),
    (
        {"interp": "on"},
        [3.4458299, 1.4490873, 2.6982052, 2.6982052, 0.9098111, -0.5262637, 0.6604304, 0.6604304],
        [26.911438, 21.721777, 22.789032, 22.789032, 12.317652, 13.519819, 14.50482, 14.50482],
    ),
    (
        {"rmicacomps": "on", "interp": "on"},
        [1.9994456, 0.16923918, 1.3238025, 1.3238025, 0.23222545, 0.44683608, 1.5031765, 1.5031765],
        [21.620787, 18.341066, 20.123251, 20.123251, 10.701349, 11.01156, 12.707369, 12.707369],
    ),
]


@pytest.mark.parametrize(("options", "erp", "spec"), _REMOVAL_CASES)
def test_std_precomp_removal_interpolation(double_precision, options, erp, spec):
    actual = _removal_measures(options, ["FPz", "F3"])
    for data, expected in zip(actual, (erp, spec), strict=True):
        np.testing.assert_array_equal(data[[0, 10]].ravel().astype(np.float32), np.float32(expected))


@pytest.mark.parametrize("options", [case[0] for case in _REMOVAL_CASES])
def test_matlab_std_precomp_removal_interpolation(
    eeglab_matlab_engine, eeglab_options_directory, double_precision, options
):
    call_matlab(eeglab_matlab_engine, "pop_editoptions", option_single=0.0, nargout=0)
    matlab_options = {key: np.array([value], float) if key == "rmclust" else value for key, value in options.items()}
    expected = call_matlab(
        eeglab_matlab_engine,
        "eegprep_test_std_precomp_rmcomps_interp",
        str(_SAMPLE_EPOCHS),
        "double",
        nargout=2,
        **matlab_options,
    )
    for data, reference in zip(_removal_measures(options, "channels"), expected, strict=True):
        assert data.shape == reference.shape
        assert np.all(np.abs(data - reference) <= np.spacing(np.abs(reference).astype(np.float32)))


@pytest.mark.parametrize(
    "coordinates",
    [
        {},
        {"X": np.nan, "Y": 2.0, "Z": 3.0},
        {"X": 1.0, "Y": np.array([np.nan]), "Z": 3.0},
        {"X": 1.0, "Y": 2.0, "Z": np.inf},
    ],
    ids=["empty", "nan-x", "nan-array-y", "infinite-z"],
)
def test_std_precomp_missing_channel_needs_coordinates(coordinates):
    study, datasets = _removal_study()
    eog = next(loc for loc in datasets[0]["chanlocs"] if loc["labels"] == "EOG1")
    eog.update(coordinates)
    datasets[1] = pop_select(datasets[1], nochannel=["EOG1"])
    with pytest.raises(RuntimeError, match="Channel locations required for interpolation"):
        std_precomp(study, datasets, ["EOG1"], erp="on", spec="on", interp="on")


def test_std_precomp_removal_time_frequency():
    study, datasets = _removal_study()
    cleaned = [{**eeg, "data": eeg_getdatact(eeg, rmcomps=[1, 3])} for eeg in datasets]
    params = {"ersp": "on", "itc": "on", "erspparams": {"nfreqs": 5, "ntimesout": 12}}
    actual, _ = std_precomp(study, datasets, [1], rmicacomps="on", **params)
    expected, _ = std_precomp(study, cleaned, [1], **params)
    for field in ("erspdata", "itcdata"):
        np.testing.assert_allclose(actual["changrp"][0][field], expected["changrp"][0][field], rtol=0, atol=0)


@pytest.mark.parametrize("options", [{"rmicacomps": "yes"}, {"rmclust": [0]}, {"rmclust": [1.5]}, {"rmclust": [3]}])
def test_std_precomp_invalid_removal(options):
    study, datasets = _removal_study()
    with pytest.raises(ValueError, match="rmicacomps|rmclust"):
        std_precomp(study, datasets, [1], erp="on", **options)


def test_precomp_dialog_removal_interpolation():
    study, datasets = _removal_study(interpolate=True)
    study["cluster"].append({"name": "Overlap", "sets": [[1, 2]], "comps": [2, 3]})
    spec = pop_precomp_dialog_spec(study, datasets, "channels")
    values = _precomp_values(spec, erp_on=True, rmica1_on=True, rmica2_on=True, rmica2_val=[2, 3])
    spec.validate(values)
    actual, _, command = pop_precomp(study, datasets, gui=True, renderer=_Renderer(values), return_com=True)
    for option in ("interp='on'", "rmicacomps='on'", "rmclust=[2, 3]"):
        assert option in command
    for index, components in enumerate(([1, 2, 3, 5], [1, 3, 4])):
        cleaned = eeg_getdatact(datasets[index], rmcomps=components, interp=datasets[0]["chanlocs"] if index else None)
        np.testing.assert_array_equal(actual["changrp"][0]["erpdata"][index], cleaned[0].astype(float).mean(axis=1))


# EEGLAB f958b876e, MATLAB R2025b, std_precomp followed by std_readdata.
_ERPIM_PARAMS = {"nlines": 10.0, "smoothing": 10.0}
# The single precision ICA product follows the BLAS library. With these parameters, EEGLAB component
# images differ by 3 float32 steps at the peak between Apple Accelerate and Intel MKL.
_COMPONENT_ERPIM_STEPS = 4


def _assert_erpim_values(actual, reference, peak, steps=1):
    step = float(np.spacing(np.float32(peak)))
    max_error = np.max(np.abs(np.subtract(actual, reference, dtype=float)))
    np.testing.assert_allclose(
        actual,
        reference,
        rtol=0,
        atol=steps * step,
        err_msg=f"Maximum error of {max_error / step:.3f} float32 steps at peak {peak:.6g}",
    )


@pytest.mark.parametrize("params", [None, _ERPIM_PARAMS])
def test_std_precomp_erpim(params):
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    study, alleeg = pop_study(None, [eeg], name="Sample study")
    study, _, command = std_precomp(study, alleeg, [1], erpim="on", erpimparams=params, return_com=True)
    assert "erpim='on'" in command
    assert study["changrp"][0]["erpimevents"] == []
    _, [image], times, trials = std_readdata(study, datatype="erpim", channels=["FPz"])
    assert image.shape == (1, 10, 384)
    np.testing.assert_array_equal(trials, np.arange(1, 11))
    np.testing.assert_array_equal(times, np.ravel(eeg["times"]))
    _assert_erpim_values(
        image[0, [0, 4, 9]][:, [0, 128, 383]],
        [
            [1.7888659238815308, -7.863712787628174, 0.8056004643440247],
            [9.07461929321289, -1.319320797920227, 1.345854640007019],
            [0.9215042591094971, -3.764348030090332, 9.395121574401855],
        ],
        55.320438385009766,
    )


def test_std_precomp_erpim_sorted():
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    study, _ = pop_precomp(study, alleeg, "channels", erpim="on", erpimparams={**_ERPIM_PARAMS, "sorttype": "rt"})
    group = study["changrp"][0]
    _assert_erpim_values(
        np.asarray(group["erpimdata"])[0, [0, 4, 9]][:, [0, 128, 383]],
        [
            [-9.857590675354004, 7.241029739379883, 2.963235855102539],
            [2.3106698989868164, 9.304028511047363, -7.174038410186768],
            [28.82764434814453, -5.993430137634277, -3.6071112155914307],
        ],
        50.7562255859375,
    )
    _assert_erpim_values(
        group["erpimevents"],
        [
            [
                350.7239685058594,
                368.62518310546875,
                380.72601318359375,
                392.82684326171875,
                401.82745361328125,
                414.4283142089844,
                428.4292907714844,
                440.3301086425781,
                452.6309509277344,
                480.4328308105469,
            ]
        ],
        480.4328308105469,
    )


def _sample_component_image(icaact=None):
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    if icaact is not None:
        eeg["icaact"] = icaact
    study, alleeg = pop_study(None, [eeg], name="Sample study")
    study, _ = std_precomp(study, alleeg, "components", erpim="on", allcomps="on", erpimparams=_ERPIM_PARAMS)
    _, [image], _, _ = std_readdata(study, datatype="erpim", clusters=1)
    return image


def test_std_precomp_erpim_components():
    image = _sample_component_image()
    assert image.shape == (1, 32, 10, 384)
    _assert_erpim_values(image[0, 0, 9, 373], 0.49002552032470703, 18.971149444580078, _COMPONENT_ERPIM_STEPS)
    _assert_erpim_values(
        image[0, :2][:, [0, 4, 9]][:, :, [0, 128, 383]],
        [
            [
                [2.8856289386749268, 0.3579668402671814, 1.3450087308883667],
                [3.3164896965026855, -2.004701614379883, -3.363251209259033],
                [-2.0274338722229004, 1.804760456085205, -4.152327537536621],
            ],
            [
                [3.3897008895874023, -2.3009016513824463, 4.3339033126831055],
                [0.5234935283660889, 0.13626082241535187, 2.4122939109802246],
                [-0.10897503048181534, 0.3386426866054535, -2.959371328353882],
            ],
        ],
        18.971149444580078,
        _COMPONENT_ERPIM_STEPS,
    )


def _selected_component_study(comps):
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    study["datasetinfo"][0]["comps"] = comps
    study, _ = std_precomp(study, alleeg, "components", erpim="on", erpimparams=_ERPIM_PARAMS)
    return study, alleeg


@pytest.mark.parametrize("comps", [[2, 4], [1, 3]])
def test_std_precomp_erpim_follows_a_new_component_selection(comps):
    """std_erpimage.m lines 231 to 237 store each image under its component number."""
    fresh = _sample_component_image()
    study, alleeg = _selected_component_study(comps)
    _, [selected], _, _ = std_readdata(study, datatype="erpim", clusters=1)
    np.testing.assert_array_equal(selected[0], fresh[0, np.array(comps) - 1])
    study, _ = std_precomp(study, alleeg, "components", erpim="on", allcomps="on", erpimparams=_ERPIM_PARAMS)
    _, [image], _, _ = std_readdata(study, datatype="erpim", clusters=1)
    np.testing.assert_array_equal(image, fresh)


def test_std_precomp_drops_erpim_of_another_component_selection():
    study, alleeg = _selected_component_study([2, 4])
    study["datasetinfo"][0]["comps"] = [1, 3]
    study, _ = std_precomp(study, alleeg, "components", erp="on")
    assert study["cluster"][0]["comps"] == [1, 3]
    assert "erpimdata" not in study["cluster"][0]
    study, _ = std_precomp(study, alleeg, "components", erp="on", erpim="on", erpimparams=_ERPIM_PARAMS)
    _, [image], _, _ = std_readdata(study, datatype="erpim", clusters=1)
    np.testing.assert_array_equal(image[0], _sample_component_image()[0, [0, 2]])


@pytest.mark.parametrize("other", ["erp", "spec"])
def test_std_precomp_erpim_and_other_channel_measures_keep_each_other(other):
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    image_call = {"erpim": "on", "erpimparams": _ERPIM_PARAMS}
    images, _ = std_precomp(study, alleeg, [1, 2], **image_call)
    measures, _ = std_precomp(study, alleeg, [1, 2], **{other: "on"})
    for first, call in ((images, {other: "on"}), (measures, image_call)):
        second, _ = std_precomp(first, alleeg, [1], **call)
        selected, untouched = second["changrp"]
        assert untouched == first["changrp"][1]
        for field in ("erpimdata", "erpimtimes", "erpimtrials", "erpimevents"):
            np.testing.assert_array_equal(selected[field], images["changrp"][0][field])
        np.testing.assert_array_equal(selected[f"{other}data"], measures["changrp"][0][f"{other}data"])
        assert set(selected["measureinfo"]["computed"]) == {"erpim", other}


def test_std_precomp_erpim_subset():
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    eeg["subject"] = "S01"
    first, alleeg = std_precomp({}, [eeg], ["Cz", "Pz"], erpim="on", recompute="on")
    second, _ = std_precomp(first, alleeg, ["Cz"], erpim="on", recompute="on")
    with pytest.raises(ValueError, match="Pz"):
        std_readdata(second, datatype="erpim", channels=["Pz"])
    assert [group["name"] for group in second["changrp"]] == ["Cz"]
    _, [image], times, lines = std_readdata(second, datatype="erpim", channels="channels")
    fresh, _ = std_precomp({}, [eeg], ["Cz"], erpim="on", recompute="on")
    _, [expected], expected_times, expected_lines = std_readdata(fresh, datatype="erpim", channels=["Cz"])
    np.testing.assert_array_equal(image, expected)
    np.testing.assert_array_equal(times, expected_times)
    np.testing.assert_array_equal(lines, expected_lines)


def test_std_precomp_erpim_subset_keeps_erp_trials(study_subjects):
    first, alleeg = std_precomp(
        {}, study_subjects[:2], ["Cz", "Pz"], erp="on", erpim="on", savetrials="on", recompute="on"
    )
    before = deepcopy(first["changrp"][1])
    second, _ = std_precomp(first, alleeg, ["Cz"], erpim="on", recompute="on", erpimparams={"nlines": 8})
    assert first["changrp"][1] == before
    assert [group["name"] for group in second["changrp"]] == ["Cz", "Pz"]
    pz = second["changrp"][1]
    assert pz.keys().isdisjoint({"erpimdata", "erpimtimes", "erpimtrials", "erpimevents"})
    assert pz["measureinfo"]["computed"] == ["erp"]
    assert pz["measureinfo"]["trial_cache"] == before["measureinfo"]["trial_cache"]
    assert pz["erptrialinfo"] == before["erptrialinfo"]
    np.testing.assert_array_equal(pz["erpdatatrials"], before["erpdatatrials"])
    _, [erp], times, _ = std_readdata(second, datatype="erp", channels=["Pz"])
    np.testing.assert_array_equal(erp, before["erpdata"])
    np.testing.assert_array_equal(times, before["erptimes"])
    _, [image], _, lines = std_readdata(second, datatype="erpim", channels="channels")
    assert image.shape[:2] == (2, 8)
    np.testing.assert_array_equal(lines, np.arange(1, 9))


@pytest.mark.parametrize("options", [{"erpim": "on", "recompute": "off"}, {"erp": "on", "recompute": "on"}])
def test_std_precomp_erpim_subset_keeps_unrequested_image(study_subjects, options):
    first, alleeg = std_precomp({}, study_subjects[:2], ["Cz", "Pz"], erpim="on")
    second, _ = std_precomp(first, alleeg, ["Cz"], **options)
    _, [image], _, _ = std_readdata(second, datatype="erpim", channels=["Pz"])
    np.testing.assert_array_equal(image, first["changrp"][1]["erpimdata"])


@pytest.mark.parametrize(
    ("target", "options", "selection"),
    [([1], {}, {"channels": ["FPz"]}), ("components", {"allcomps": "on"}, {"clusters": 1})],
)
def test_std_readdata_erpim_keeps_all_lines_with_freqrange(target, options, selection):
    """std_readfile.m line 406 cuts an ERP image in time only."""
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    study, _ = std_precomp(study, alleeg, target, erpim="on", erpimparams=_ERPIM_PARAMS, **options)
    _, [full], times, _ = std_readdata(study, datatype="erpim", **selection)
    _, [image], _, lines = std_readdata(study, datatype="erpim", freqrange=[4, 8], **selection)
    np.testing.assert_array_equal(image, full)
    np.testing.assert_array_equal(lines, np.arange(1, 11))
    _, [image], window, lines = std_readdata(
        study, datatype="erpim", timerange=[-200, 800], freqrange=[4, 8], **selection
    )
    kept = (times >= -200) & (times <= 800)
    assert kept.sum() == 128
    np.testing.assert_array_equal(window, times[kept])
    np.testing.assert_array_equal(image, full[..., kept])
    np.testing.assert_array_equal(lines, np.arange(1, 11))


@pytest.mark.parametrize("kind", ["channels", "components"])
def test_std_precomp_erpim_sorts_by_event_code_zero(kind):
    """std_erpimage.m lines 243 to 248 sort whenever sorttype is not empty."""
    codes = {"rt": 0, "square": 1}
    images = {}
    for name, sorttype in (("text", "rt"), ("zero", 0), ("list", [0]), ("array", np.array([0, 1])), ("both", [0, 1])):
        eeg = _memory_sample(_SAMPLE_EPOCHS)
        if name != "text":
            for event in eeg["event"]:
                event["type"] = codes[event["type"]]
        study, alleeg = pop_study(None, [eeg], name="Sample study")
        chanorcomp = [1] if kind == "channels" else "components"
        study, _ = std_precomp(
            study, alleeg, chanorcomp, erpim="on", allcomps="on", erpimparams={**_ERPIM_PARAMS, "sorttype": sorttype}
        )
        group = study["changrp"][0] if kind == "channels" else study["cluster"][0]
        images[name] = np.asarray(group["erpimdata"]), np.asarray(group["erpimevents"])
    for name, same in (("zero", "text"), ("list", "text"), ("array", "both")):
        np.testing.assert_array_equal(images[name][0], images[same][0])
        np.testing.assert_array_equal(images[name][1], images[same][1])
    assert images["zero"][1].size == 10


@pytest.mark.parametrize(
    ("dataset", "params", "error"),
    [
        (_SAMPLE_EPOCHS, {"nlines": 80}, "too large.*dataset 1"),
        (_SAMPLE_EPOCHS, {"erp": "on"}, "Unknown.*erp\\b"),
        (_SAMPLE_EPOCHS, {"concatenate": "off"}, "concatenate"),
        (_SAMPLE_EPOCHS, {"sorttype": "absent"}, "Cannot sort trials.*dataset 1"),
        (_SAMPLE_CONTINUOUS, {}, "dataset 1.*only one trial"),
    ],
)
def test_std_precomp_erpim_errors(dataset, params, error):
    study, alleeg = pop_study(None, [_memory_sample(dataset)], name="Sample study")
    with pytest.raises(ValueError, match=error):
        std_precomp(study, alleeg, [1], erpim="on", erpimparams=params)


def test_matlab_std_readdata_erpim_components(eeglab_matlab_engine):
    reference, *_, activations = call_matlab(
        eeglab_matlab_engine,
        "eegprep_test_std_readdata_erpim",
        str(_SAMPLE_EPOCHS),
        "components",
        nargout=7,
        **_ERPIM_PARAMS,
    )
    image = _sample_component_image(activations)
    _assert_erpim_values(image[0], np.moveaxis(reference, -1, 0), np.abs(reference).max())


@pytest.mark.parametrize("sorttype", ["", "rt"])
def test_matlab_std_readdata_erpim(eeglab_matlab_engine, sorttype):
    params = dict(_ERPIM_PARAMS)
    if sorttype:
        params["sorttype"] = sorttype
    image, times, events = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_readdata_erpim", str(_SAMPLE_EPOCHS), "channels", nargout=3, **params
    )
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    study, _ = std_precomp(study, alleeg, "channels", erpim="on", erpimparams=params)
    _, data, axis, _ = std_readdata(study, datatype="erpim", channels="channels")
    np.testing.assert_array_equal(axis, times.ravel())
    _assert_erpim_values(np.stack(data, axis=-1)[0], image, np.abs(image).max())
    if sorttype:
        _assert_erpim_values(study["changrp"][0]["erpimevents"][0], events.ravel(), np.abs(events).max())


# MATLAB R2025b, EEGLAB f958b876e: eegprep_test_std_ersp(_SAMPLE_EPOCHS, params{:}).
# Samples from the first, middle and last frequency and time, paired along the diagonal.
_ERSP_CASES = [
    (
        {},
        [3, 3.322180402675707, 64],
        [-437.5, 1437.5],
        31,
        [1.0325171322, 0.5749362382, 0.3179449162],
        [0.0926714911, 0.1062289128, 0.05],
    ),
    (
        {"cycles": [3, 0.8], "nfreqs": 100.0, "ntimesout": 200.0},
        [3, 3.094183673726622, 64],
        [-437.5, 1437.5],
        100,
        [1.0325171322, 0.8354541811, -0.0013941056],
        [0.0926714911, 0.1101950952, 0.05],
    ),
    (
        {"cycles": 0.0},
        [2, 4, 64],
        [-750, 1742.1875],
        31,
        [3.9678421874, 0.1872830527, 0.0846842574],
        [0.0233490144, 0.1156539154, 0.025],
    ),
    (
        {"cycles": [9, 0.5]},
        [18, 19.02063465289526, 64],
        [-718.75, 1718.75],
        24,
        [1.0555343083, -0.7456518904, 0.4916371597],
        [0.2202158994, 0.0658729039, 0.1],
    ),
    (
        {"freqs": [0.0, 40.0], "freqscale": "linear", "padratio": 2.0},
        [3, 4, 40],
        [-437.5, 1437.5],
        38,
        [1.0325171322, -1.1749037088, 0.0269917257],
        [0.0926714911, 0.1972186207, 0.0966427977],
    ),
]


def _sample_ersp_group(params, filename=_SAMPLE_EPOCHS):
    study, alleeg = pop_study(None, [_memory_sample(filename)], name="Sample study")
    study, _ = std_precomp(study, alleeg, [1], ersp="on", itc="on", erspparams=params)
    return study["changrp"][0]


def _check_ersp_group(group, freqs, times, ersp, itc, *, samples=False):
    actual_freqs = np.asarray(group["erspfreqs"])
    actual_times = np.asarray(group["ersptimes"])
    if samples:
        actual_freqs = actual_freqs[[0, 1, -1]]
        actual_times = actual_times[[0, -1]]
    np.testing.assert_allclose(actual_times, times, rtol=1e-12)
    # At the FFT midpoint, exp(log(3)) can round toward either the 2 or 4 Hz bin (#1311).
    fft_midpoint = freqs[0] == 2 and actual_freqs[0] == 4
    start = 1 if fft_midpoint else 0
    np.testing.assert_allclose(actual_freqs[start:], freqs[start:], rtol=1e-12)
    for field, expected in (("erspdata", ersp), ("itcdata", itc)):
        values = np.asarray(group[field][0])
        # std_ersp stores complex trials in single precision. Allow one step at the peak of the measure.
        step = np.spacing(np.float32(np.abs(values).max()))
        if fft_midpoint:
            np.testing.assert_array_equal(values[0], values[1])
        if samples:
            values = values[[0, len(values) // 2, -1], [0, 100, -1]]
        np.testing.assert_allclose(values[start:], expected[start:], rtol=0, atol=step)
    if fft_midpoint:
        pytest.xfail("#1311: the first FFT bin is 4 Hz in EEGPrep and 2 Hz in EEGLAB")


@pytest.mark.parametrize(("params", "freqs", "times", "count", "ersp", "itc"), _ERSP_CASES)
def test_std_precomp_ersp_itc_match_eeglab_std_ersp(params, freqs, times, count, ersp, itc):
    group = _sample_ersp_group(params)
    assert len(group["erspfreqs"]) == count
    assert len(group["ersptimes"]) == 200
    _check_ersp_group(group, freqs, times, ersp, itc, samples=True)


@pytest.mark.parametrize("params", [case[0] for case in _ERSP_CASES])
def test_matlab_std_ersp_matches_std_precomp(eeglab_matlab_engine, params):
    ersp, itc, times, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_ersp", str(_SAMPLE_EPOCHS), nargout=4, **params
    )
    _check_ersp_group(_sample_ersp_group(params), np.ravel(freqs), np.ravel(times), ersp, itc)


@pytest.mark.parametrize(
    ("written", "equivalent"),
    [
        ({"freqs": "5:5:40"}, {"freqs": [5, 10, 15, 20, 25, 30, 35, 40]}),
        ({"cycles": 0, "padratio": [2.0]}, {"cycles": 0, "padratio": 2}),
    ],
)
def test_std_precomp_ersp_accepts_the_forms_written_in_the_dialog(written, equivalent):
    """pop_precomp.m evaluates the parameter text: a colon range and a one element vector are valid."""
    actual, expected = _sample_ersp_group(written), _sample_ersp_group(equivalent)
    for field in ("erspfreqs", "ersptimes", "erspdata", "itcdata"):
        np.testing.assert_array_equal(np.asarray(actual[field]), np.asarray(expected[field]))


def test_std_precomp_ersp_rejects_a_zero_padratio():
    """newtimef.m lines 699 to 702."""
    with pytest.raises(ValueError, match="padratio must be an integer power of two"):
        _sample_ersp_group({"cycles": 0, "padratio": 0})


@pytest.mark.parametrize(
    ("trials", "selection", "measure"),
    [
        ([1], [1], "ersp"),
        ([1], [1], "itc"),
        ([1], "components", "ersp"),
        ([1], "components", "itc"),
        (None, [1], "itc"),
        ([12, 12, 1], [1], "ersp"),
    ],
)
def test_std_precomp_rejects_one_trial_for_ersp_or_itc(trials, selection, measure):
    if trials is None:
        datasets = [_memory_sample(_SAMPLE_CONTINUOUS)]
    else:
        eeg = _memory_sample(_SAMPLE_EPOCHS)
        datasets = [pop_select(eeg, trial=list(range(1, count + 1))) for count in trials]
    for index, dataset in enumerate(datasets, start=1):
        dataset["subject"] = f"S{index:02d}"
    study, alleeg = pop_study(None, datasets, name="One trial")
    params = {"nfreqs": 8, "ntimesout": 20, "baseline": np.nan}
    with pytest.raises(ValueError, match="ERSP can only be computed when data trials are present"):
        std_precomp(study, alleeg, selection, erspparams=params, **{measure: "on"})


# MATLAB R2025b, EEGLAB 7620314bc: eegprep_test_std_ersp on _SAMPLE_EPOCHS cut to `pnts` samples from
# -156.25 ms. The 3 Hz window of std_ersp.m fits from 44 samples on; below that the lower limit stays at
# 0 Hz. Every case returns the 16 Hz bin for all rows but the last, which is 64 Hz.
# Samples are the first and last frequency at the first and last time.
_SHORT_FFT_CASES = [
    (
        43,
        {"cycles": 0.0},
        [-125, 140.625],
        [[0.347714315217, 0.496881871036], [-0.0192907241512, -0.203940576164]],
        [[0.221557109599, 0.111676720569], [0, 0.125]],
    ),
    (
        43,
        {"cycles": 0.0, "nfreqs": 100.0},
        [-125, 140.625],
        [[0.347714315217, 0.496881871036], [-0.0192907241512, -0.203940576164]],
        [[0.221557109599, 0.111676720569], [0, 0.125]],
    ),
    (
        44,
        {"cycles": 0.0},
        [-125, 148.4375],
        [[0.347714315217, 0.528251463278], [-0.0192907241512, -0.192749116314]],
        [[0.221557109599, 0.108392809408], [0, 0.125]],
    ),
]


def _short_sample_epochs(tmp_path, pnts):
    filename = tmp_path / "short_epochs.set"
    pop_saveset(pop_select(_memory_sample(_SAMPLE_EPOCHS), point=[109, 109 + pnts]), str(filename))
    return filename


@pytest.mark.parametrize(("pnts", "params", "times", "ersp", "itc"), _SHORT_FFT_CASES)
def test_std_precomp_fft_on_short_epochs_matches_eeglab_std_ersp(tmp_path, pnts, params, times, ersp, itc):
    """timefreq.m lines 256 to 257 and 565 to 568 when the lower frequency limit is 0 Hz."""
    group = _sample_ersp_group(params, _short_sample_epochs(tmp_path, pnts))
    count = int(params.get("nfreqs", 4))
    np.testing.assert_array_equal(group["erspfreqs"], [16.0] * (count - 1) + [64.0])
    np.testing.assert_allclose(np.asarray(group["ersptimes"])[[0, -1]], times, rtol=1e-12)
    for field, expected in (("erspdata", ersp), ("itcdata", itc)):
        values = np.asarray(group[field][0])
        step = np.spacing(np.float32(np.abs(values).max()))
        np.testing.assert_allclose(values[np.ix_([0, -1], [0, -1])], expected, rtol=0, atol=step)


@pytest.mark.parametrize(("pnts", "params"), [case[:2] for case in _SHORT_FFT_CASES])
def test_matlab_std_ersp_matches_std_precomp_on_short_epochs(eeglab_matlab_engine, tmp_path, pnts, params):
    filename = _short_sample_epochs(tmp_path, pnts)
    ersp, itc, times, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_ersp", str(filename), nargout=4, **params
    )
    _check_ersp_group(_sample_ersp_group(params, filename), np.ravel(freqs), np.ravel(times), ersp, itc)


def test_std_precomp_ersp_names_the_wavelet_that_does_not_fit_and_runs_from_4hz(tmp_path):
    """std_ersp.m lines 256 to 261 size the 3 Hz window at 128 samples; dftfilt3.m line 173 builds 143."""
    filename = _short_sample_epochs(tmp_path, 136)
    message = "143 sample window does not fit in the 136 sample epoch. Raise the lowest frequency"
    with pytest.raises(ValueError, match=message):
        _sample_ersp_group({}, filename)
    study, datasets = pop_study(None, [_memory_sample(filename)], name="Short epochs")
    test = _precomp_action(pop_precomp_dialog_spec(study, datasets, "channels"), "ersp_test")
    with pytest.raises(ValueError, match=message):
        test({"ersp_params": "'cycles', [3 0.8], 'nfreqs', 100, 'ntimesout', 200"}, {}.update)

    # MATLAB R2025b, EEGLAB 7620314bc: eegprep_test_std_ersp(filename, 'freqs', [4 64]).
    group = _sample_ersp_group({"freqs": [4.0, 64.0]}, filename)
    assert len(group["erspfreqs"]) == 16
    np.testing.assert_allclose(np.asarray(group["erspfreqs"])[[0, -1]], [4, 64], rtol=1e-12)
    np.testing.assert_array_equal(np.asarray(group["ersptimes"])[[0, 28]], [265.625, 484.375])
    itc = np.asarray(group["itcdata"][0])
    expected = [[0.368996347872, 0.445675134774], [0.075, 0.1]]
    np.testing.assert_allclose(itc[np.ix_([0, -1], [0, -1])], expected, rtol=0, atol=np.spacing(np.float32(1)))


# MATLAB R2025b, EEGLAB 7620314bc: eegprep_test_std_ersp fails for the first parameters of each case
# (timefreq.m line 645) and returns these times and ITC corners with 'freqs', [4 64] added.
@pytest.mark.parametrize(
    ("pnts", "timesout", "message", "times", "itc"),
    [
        (
            136,
            [300.0, 400.0],
            "143 sample window does not fit in the 136 sample epoch. Raise the lowest frequency",
            [296.875, 398.4375],
            [[0.348304190656, 0.4392985025], [0.05, 0.15]],
        ),
        (
            None,
            [1500.0, 1550.0],
            "143 sample window, output times must lie between -441.406 and 1433.59 ms. Move the requested times",
            [1500, 1546.875],
            [[0.106734249403, 0.13686747038], [0.025, 0.125]],
        ),
    ],
)
def test_std_precomp_ersp_says_why_requested_times_cannot_be_computed(tmp_path, pnts, timesout, message, times, itc):
    filename = _short_sample_epochs(tmp_path, pnts) if pnts else _SAMPLE_EPOCHS
    with pytest.raises(ValueError, match=message):
        _sample_ersp_group({"timesout": timesout}, filename)
    group = _sample_ersp_group({"timesout": timesout, "freqs": [4.0, 64.0]}, filename)
    np.testing.assert_array_equal(group["ersptimes"], times)
    values = np.asarray(group["itcdata"][0])[np.ix_([0, -1], [0, -1])]
    np.testing.assert_allclose(values, itc, rtol=0, atol=np.spacing(np.float32(1)))


def _sample_fft_groups(channels, **specparams):
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    study, _alleeg = std_precomp(
        study, alleeg, channels, spec="on", savetrials="on", specparams={"specmode": "fft", **specparams}
    )
    return study["changrp"]


@pytest.mark.parametrize(
    ("specparams", "expected"),
    [
        # EEGLAB 35712da9e, MATLAB R2025b, double precision: mean(X, 3) of
        # std_spec(EEG, 'channels', {'FPz'}, 'specmode', 'fft'), X in dB for each trial.
        ({}, [57.6369498642182, 48.4932757369375, 13.8734070334377]),
        # 'notset' is the value std_spec.m gives logtrials when the caller gives none.
        ({"logtrials": "notset"}, [57.6369498642182, 48.4932757369375, 13.8734070334377]),
        # Same call with 'logtrials', 'off': 10*log10(mean(X, 3)), X in power.
        ({"logtrials": "off"}, [63.8841920149276, 51.6340372048671, 16.9075380811266]),
    ],
)
def test_std_precomp_fft_spectrum_matches_eeglab_std_spec(specparams, expected):
    group = _sample_fft_groups([1], **specparams)[0]

    assert group["name"] == "FPz"
    # std_spec.m line 454: (1:floor(nfft/2)-1) * srate / nfft, 384 points at 128 Hz.
    np.testing.assert_allclose(group["specfreqs"], np.arange(1, 192) * 128 / 384, rtol=1e-15, atol=0)
    # 1/3 Hz, 10 Hz and the last frequency (63.67 Hz).
    np.testing.assert_allclose(np.asarray(group["specdata"])[0, [0, 29, 190]], expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("logtrials", ["on", "off"])
def test_matlab_std_spec_fft_matches_std_precomp(eeglab_matlab_engine, logtrials):
    spectra, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_spec_fft", str(_SAMPLE_EPOCHS), logtrials, nargout=2
    )
    spectra = np.asarray(spectra, dtype=float)
    groups = _sample_fft_groups("channels", logtrials=logtrials)

    np.testing.assert_allclose(groups[0]["specfreqs"], np.ravel(freqs), rtol=1e-15, atol=0)
    power = np.stack([np.asarray(group["specdatatrials"][0]) for group in groups])
    specdata = np.stack([np.asarray(group["specdata"][0]) for group in groups])
    if logtrials == "on":
        trials, decibels, average = 10 * np.log10(power), spectra, spectra.mean(axis=2)
    else:
        trials, decibels = power, 10 * np.log10(spectra)
        average = 10 * np.log10(spectra.mean(axis=2))
    # EEGLAB returns these spectra in single precision (option_single), so the
    # bound is one step of that format at the size of each value.
    assert np.all(np.abs(trials - spectra) <= np.spacing(np.abs(spectra).astype(np.float32)))
    step = float(np.spacing(np.float32(np.abs(decibels).max())))
    np.testing.assert_allclose(specdata, average, rtol=0, atol=step)


@pytest.mark.parametrize(
    "specparams",
    [
        {"specmode": "fft"},
        {"specmode": "fft", "logtrials": "on"},
        {"specmode": "fft", "logtrials": "off"},
        {"specmode": "psd", "logtrials": "on"},
    ],
)
def test_matlab_std_readdata_spec_trial_design_matches_std_specplot(eeglab_matlab_engine, specparams):
    spectra, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_readdata_spec_trialdesign", str(_SAMPLE_EPOCHS), nargout=2, **specparams
    )
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    subjects = []
    for index, trials in enumerate((range(1, 18), range(18, 38)), start=1):
        subject = pop_select(eeg, trial=list(trials))
        subject["subject"] = f"S{index:02d}"
        subjects.append(subject)
    study, alleeg = pop_study(None, subjects)
    study, _ = std_maketrialinfo(study, alleeg)
    study = std_makedesign(study, alleeg, 1, variable1="position", values1=[1, 2])
    study, alleeg = std_precomp(
        study, alleeg, ["Cz"], spec="on", savetrials="on", recompute="on", specparams=specparams
    )
    _, cells, actual_freqs, _ = std_specplot(study, alleeg, channels=["Cz"], noplot="on")
    np.testing.assert_allclose(actual_freqs, np.ravel(freqs), rtol=1e-15, atol=0)
    np.testing.assert_allclose(np.stack(cells, axis=-1), spectra, rtol=0, atol=1e-3)


@pytest.mark.parametrize(
    ("specparams", "expected"),
    [
        # EEGLAB ec04ee6c1 (std_readdata fix of sccn/eeglab#1026, on top of develop 35712da9e), MATLAB R2025b:
        # std_precomp(STUDY, ALLEEG, {}, 'spec', 'on', 'specparams', ...) then std_readdata,
        # channel FPz in dB. Before that fix EEGLAB returned 491.07, 17.05 and 0.0025
        # (linear power) for the first two cases.
        (None, [26.91143798828125, 12.317651748657227, -26.011795043945312]),
        ({"specmode": "psd", "logtrials": "notset"}, [26.91143798828125, 12.317651748657227, -26.011795043945312]),
        ({"specmode": "psd", "logtrials": "off"}, [26.91143798828125, 12.317651748657227, -26.011795043945312]),
        ({"specmode": "psd", "logtrials": "on"}, [19.38780975341797, 10.421789169311523, -27.682676315307617]),
    ],
)
def test_std_precomp_psd_spectrum_matches_eeglab_std_readdata(specparams, expected):
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Sample study")
    study, _alleeg = std_precomp(study, alleeg, [1], spec="on", savetrials="on", specparams=specparams)
    group = study["changrp"][0]

    assert group["name"] == "FPz"
    np.testing.assert_array_equal(group["specfreqs"], np.arange(65))
    # 0 Hz, 10 Hz and 64 Hz. EEGLAB reads the dataset in single precision, so the
    # bound is one step of that format at the size of each value.
    spectrum = np.asarray(group["specdata"])[0, [0, 10, 64]]
    assert np.all(np.abs(spectrum - expected) <= np.spacing(np.abs(np.float32(expected))))


def _assert_psd_spectrum_matches_matlab_std_readdata(engine, dataset, specparams):
    pairs = [item for pair in specparams.items() for item in pair]
    spectra, freqs = call_matlab(engine, "eegprep_test_std_readdata_spec", str(dataset), *pairs, nargout=2)
    spectra = np.asarray(spectra, dtype=float)
    eeg = _memory_sample(dataset)
    study, alleeg = pop_study(None, [eeg], name="Sample study")
    study, _alleeg = std_precomp(study, alleeg, "channels", spec="on", specparams=specparams or None)
    groups = study["changrp"]

    assert [group["name"] for group in groups] == [chan["labels"] for chan in eeg["chanlocs"]]
    np.testing.assert_allclose(groups[0]["specfreqs"], np.ravel(freqs), rtol=1e-15, atol=0)
    specdata = np.stack([np.asarray(group["specdata"][0]) for group in groups], axis=1)
    # std_readdata returns decibels in single precision, so the bound is one step
    # of that format at the largest value.
    step = float(np.spacing(np.float32(np.abs(spectra).max())))
    np.testing.assert_allclose(specdata, spectra, rtol=0, atol=step)


_PSD_SPECPARAMS = [{}, {"specmode": "psd", "logtrials": "off"}, {"specmode": "psd", "logtrials": "on"}]


@pytest.mark.parametrize("specparams", _PSD_SPECPARAMS)
def test_matlab_std_readdata_psd_matches_std_precomp(eeglab_matlab_engine, specparams):
    _assert_psd_spectrum_matches_matlab_std_readdata(eeglab_matlab_engine, _SAMPLE_EPOCHS, specparams)


@pytest.mark.parametrize("specparams", _PSD_SPECPARAMS)
def test_matlab_std_readdata_psd_matches_std_precomp_on_continuous_data(eeglab_matlab_engine, specparams):
    _assert_psd_spectrum_matches_matlab_std_readdata(eeglab_matlab_engine, _SAMPLE_CONTINUOUS, specparams)


@pytest.mark.parametrize("specparams", _PSD_SPECPARAMS)
def test_matlab_std_readdata_psd_matches_std_precomp_on_continuous_data_with_a_boundary_event(
    eeglab_matlab_engine, tmp_path, specparams
):
    dataset = tmp_path / "boundary.set"
    pop_saveset(pop_select(_memory_sample(_SAMPLE_CONTINUOUS), rmtime=[100, 110.25]), str(dataset))
    _assert_psd_spectrum_matches_matlab_std_readdata(eeglab_matlab_engine, dataset, specparams)


@pytest.mark.parametrize(
    ("specparams", "bins", "expected"),
    [
        # EEGLAB f958b876e, MATLAB R2025b: std_precomp(STUDY, ALLEEG, {}, 'spec', 'on', 'specparams', ...)
        # then std_readdata on sample_data/eeglab_data.set (continuous, no boundary event), channel FPz
        # in dB. std_spec.m lines 265 to 303 cut the recording into 475 epochs of 1 s, one every 0.5 s.
        (None, [0, 10, 64], [28.21390724182129, 12.50087833404541, -16.10344123840332]),
        ({"specmode": "psd", "logtrials": "on"}, [0, 10, 64], [17.43366241455078, 8.249608039855957, -27.709716796875]),
        ({"specmode": "fft"}, [0, 9, 62], [48.30394744873047, 43.336727142333984, 12.731996536254883]),
        (
            {"specmode": "fft", "logtrials": "off"},
            [0, 9, 62],
            [56.43888473510742, 47.59348678588867, 22.445520401000977],
        ),
    ],
)
def test_std_precomp_cuts_continuous_data_into_one_second_epochs_as_eeglab_std_spec(specparams, bins, expected):
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_CONTINUOUS)], name="Continuous")
    study, _alleeg = std_precomp(study, alleeg, [1], spec="on", savetrials="on", specparams=specparams)
    group = study["changrp"][0]

    assert group["name"] == "FPz"
    assert np.asarray(group["specdatatrials"][0]).shape[-1] == 475
    # The lowest frequency, 10 Hz and the highest frequency, within one step of single precision.
    spectrum = np.asarray(group["specdata"])[0, bins]
    assert np.all(np.abs(spectrum - expected) <= np.spacing(np.abs(np.float32(expected))))


@pytest.mark.parametrize(
    ("specparams", "bins", "expected"),
    [
        # EEGLAB f958b876e, MATLAB R2025b, as above after pop_select(EEG, 'rmtime', [100 110.25]),
        # which leaves one boundary event at point 12800.5: 453 epochs, channel FPz in dB.
        ({"specmode": "fft"}, [0, 9, 62], [47.619106292724609, 43.340721130371094, 12.964850425720215]),
        (
            {"specmode": "fft", "logtrials": "off"},
            [0, 9, 62],
            [55.741584777832031, 47.595394134521484, 22.533012390136719],
        ),
        # EEGLAB 7620314bc, MATLAB R2025b: the same recording in 'psd' mode.
        # std_spec.m line 303 clears the boundaries after epoching (sccn/eeglab#1036).
        (None, [0, 10, 64], [28.256410598754883, 12.487186431884766, -15.830850601196289]),
        (
            {"specmode": "psd", "logtrials": "on"},
            [0, 10, 64],
            [18.337873458862305, 8.2494449615478516, -28.055877685546875],
        ),
    ],
)
def test_std_precomp_leaves_out_the_one_second_epochs_that_hold_a_boundary_event(specparams, bins, expected):
    eeg = pop_select(_memory_sample(_SAMPLE_CONTINUOUS), rmtime=[100, 110.25])
    study, alleeg = pop_study(None, [eeg], name="Continuous")
    study, _alleeg = std_precomp(study, alleeg, [1], spec="on", savetrials="on", specparams=specparams)
    group = study["changrp"][0]

    assert [event["latency"] for event in eeg["event"] if event["type"] == "boundary"] == [12800.5]
    assert np.asarray(group["specdatatrials"][0]).shape[-1] == 453
    spectrum = np.asarray(group["specdata"])[0, bins]
    assert np.all(np.abs(spectrum - expected) <= np.spacing(np.abs(np.float32(expected))))


def _continuous_study(points, boundaries=()):
    """STUDY of the first points of eeglab_data.set, holding only the given boundary events."""
    eeg = pop_select(_memory_sample(_SAMPLE_CONTINUOUS), point=[1, points])
    eeg["event"] = [{"type": "boundary", "latency": latency, "duration": 0} for latency in boundaries]
    eeg["urevent"] = []
    return pop_study(None, [eeg], name="Continuous")


@pytest.mark.parametrize(
    ("points", "boundaries", "specparams", "bins", "expected"),
    [
        # EEGLAB f958b876e, MATLAB R2025b, double precision: std_spec(EEG, ..., 'savetrials', 'on') on
        # the first points of sample_data/eeglab_data.set (128 Hz), power of channel FPz in the only
        # 1 s epoch that is left. At 7620314bc the boundary leaves the same epoch in both modes.
        (160, [], None, [0, 10, 64], [964.3383694740481, 4.3158511143984235, 0.00214517476829597]),
        (160, [], {"specmode": "fft"}, [0, 9, 62], [16535.273873611946, 13971.158095725219, 7.363456321694171]),
        (256, [150.5], None, [0, 10, 64], [964.3383694740481, 4.3158511143984235, 0.00214517476829597]),
        (256, [150.5], {"specmode": "fft"}, [0, 9, 62], [16535.273873611946, 13971.158095725219, 7.363456321694171]),
    ],
)
def test_std_precomp_computes_the_spectrum_of_a_single_one_second_epoch(points, boundaries, specparams, bins, expected):
    study, alleeg = _continuous_study(points, boundaries)
    study, _alleeg = std_precomp(study, alleeg, [1], spec="on", savetrials="on", specparams=specparams)
    group = study["changrp"][0]
    trials = np.asarray(group["specdatatrials"][0])

    assert group["name"] == "FPz"
    assert trials.shape[-1] == 1
    assert np.all(np.abs(trials[bins, 0] - expected) <= np.spacing(np.float32(expected)))


@pytest.mark.parametrize("specparams", [None, {"specmode": "fft"}])
@pytest.mark.parametrize(("points", "boundaries"), [(40, []), (64, []), (127, []), (128, [60.5])])
def test_std_precomp_refuses_continuous_data_that_holds_no_one_second_epoch(points, boundaries, specparams):
    study, alleeg = _continuous_study(points, boundaries)

    with pytest.raises(ValueError, match="std_precomp: .* no 1 s epoch"):
        std_precomp(study, alleeg, [1], spec="on", specparams=specparams)


def test_std_precomp_names_the_refused_spectral_method_on_short_continuous_data():
    study, alleeg = _continuous_study(40)

    with pytest.raises(ValueError, match="pmtm"):
        std_precomp(study, alleeg, [1], spec="on", specparams={"specmode": "pmtm"})


@pytest.mark.parametrize("specmode", ["pmtm", "pburg", "ft_freqanalysis"])
def test_std_precomp_refuses_spectral_methods_it_does_not_compute(specmode):
    study, alleeg = _study_pair()

    with pytest.raises(ValueError, match=specmode):
        std_precomp(study, alleeg, [1], spec="on", specparams={"specmode": specmode})


def test_std_precomp_logs_progress_and_completion(caplog):
    study, alleeg = _study_pair()
    labels = [chan["labels"] for chan in alleeg[0]["chanlocs"]]

    with caplog.at_level(logging.INFO, logger="eegprep.functions.studyfunc.std_precomp"):
        std_precomp(study, alleeg, "channels", erp="on")

    for position, label in enumerate(labels, start=1):
        assert f"channel {position}/{len(labels)} ({label})" in caplog.text
    assert "std_precomp: done" in caplog.text


def test_std_precomp_logs_component_progress_per_dataset(caplog):
    first = create_test_eeg_with_ica(n_channels=5, n_samples=72, n_trials=3, n_components=4)
    first.update({"setname": "ica1", "subject": "S01", "condition": "target"})
    second = deepcopy(first)
    second.update({"setname": "ica2", "subject": "S02", "condition": "standard"})
    study, alleeg = pop_study(None, [first, second], name="Component progress study")

    with caplog.at_level(logging.INFO, logger="eegprep.functions.studyfunc.std_precomp"):
        std_precomp(study, alleeg, "components", erp="on", spec="on", scalp="on")

    for measure in ("scalp", "erp", "spec"):
        for position, setname in enumerate(("ica1", "ica2"), start=1):
            assert f"std_precomp: component {measure} dataset {position}/2 ({setname})" in caplog.text
    assert "std_precomp: done" in caplog.text


_PRECOMP_SCRIPT = """
import logging
import eegprep
from eegprep.functions.adminfunc import eeglab as eeglab_module
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.std_precomp import std_precomp
from tests.fixtures import create_test_eeg

def precompute(*args, **kwargs):
    first = create_test_eeg(n_channels=2, n_samples=32, n_trials=2)
    first.update({{"setname": "a", "subject": "S01", "condition": "x"}})
    second = dict(first, setname="b", subject="S02")
    study, alleeg = pop_study(None, [first, second], name="Progress")
    std_precomp(study, alleeg, "channels", erp="on")

{run}
"""


@pytest.mark.parametrize(
    "run",
    [
        # Script recipe from docs/source/user_guide/study_workflows.rst.
        "logging.basicConfig(level=logging.INFO, force=True)\nprecompute()",
        # eegprep-gui entry point, with the precompute run in place of the blocking GUI event loop.
        "eeglab_module.eeglab = precompute\neeglab_module.main([])",
    ],
)
def test_std_precomp_progress_reaches_stderr_after_import(run):
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(repo_root), str(repo_root / "src"), env.get("PYTHONPATH")]))
    result = subprocess.run(
        [sys.executable, "-c", _PRECOMP_SCRIPT.format(run=run)],
        cwd=repo_root,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=True,
    )

    assert "std_precomp: channel 1/2" in result.stderr
    assert "std_precomp: done" in result.stderr


def test_component_measure_reads_map_requested_component_ids_to_cached_axis():
    eeg = create_test_eeg_with_ica(n_channels=5, n_samples=72, n_trials=3, n_components=4)
    eeg.update({"setname": "ica1", "subject": "S01", "condition": "target"})
    study, alleeg = pop_study(None, [eeg], name="Component subset study")
    study["datasetinfo"][0]["comps"] = [2, 4]
    study, alleeg = pop_precomp(study, alleeg, "components", erp="on", allcomps="off")
    cluster = study["cluster"][0]
    raw = np.asarray(cluster["erpdata"], dtype=float)

    _study, selected, _times, _freqs = std_readerp(study, alleeg, clusters=1, components=[2])

    assert cluster["measureinfo"]["components"] == [2, 4]
    np.testing.assert_allclose(selected[0], raw[:, [0], :])
    with pytest.raises(ValueError, match="available component IDs: 2, 4"):
        std_readerp(study, alleeg, clusters=1, components=[1])

    study, _command, figure = pop_chanplot(
        study, alleeg, components=[4], measure="erp", mode="components", return_com=True
    )

    assert study["etc"]["last_chanplot"]["components"] == [4]
    assert figure.axes[0].get_legend().get_texts()[0].get_text() == "IC 4"
    plt.close(figure)


def test_component_precompute_preserves_per_dataset_component_pairs():
    first = create_test_eeg_with_ica(n_channels=5, n_samples=72, n_trials=3, n_components=4)
    first.update({"setname": "ica1", "subject": "S01", "condition": "target"})
    second = deepcopy(first)
    second.update({"setname": "ica2", "subject": "S02", "condition": "standard"})
    study, alleeg = pop_study(None, [first, second], name="Component pair study")
    study["datasetinfo"][0]["comps"] = [1, 2]
    study["datasetinfo"][1]["comps"] = [3, 4]

    study, alleeg = pop_precomp(study, alleeg, "components", erp="on", allcomps="off")
    cluster = study["cluster"][0]
    study, alleeg = pop_preclust(study, alleeg, preproc=[{"measure": "erp", "npca": 2, "norm": 0}])

    assert cluster["sets"] == [[1, 1, 2, 2]]
    assert cluster["comps"] == [1, 2, 3, 4]
    assert np.asarray(cluster["erpdata"], dtype=float).shape == (2, 4, first["pnts"])
    assert study["etc"]["preclust"]["preclustcomps"] == [
        {"set": 1, "comp": 1},
        {"set": 1, "comp": 2},
        {"set": 2, "comp": 3},
        {"set": 2, "comp": 4},
    ]


@pytest.mark.parametrize(("full", "short"), [(0, 1), (1, 0)])
def test_component_precompute_allcomps_keeps_every_dataset_component(full, short):
    first = _memory_sample(_SAMPLE_EPOCHS)
    first["subject"] = "S01"
    second = deepcopy(first)
    second["subject"] = "S02"
    second["icaweights"] = second["icaweights"][:-1]
    second["icawinv"] = second["icawinv"][:, :-1]
    second["icaact"] = second["icaact"][:-1]
    options = {
        "allcomps": "on",
        "erp": "on",
        "spec": "on",
        "ersp": "on",
        "itc": "on",
        "erpim": "on",
        "scalp": "on",
        "erspparams": {"cycles": [3, 0.5], "nfreqs": 4, "timesout": 20},
        "erpimparams": _ERPIM_PARAMS,
    }
    reference, alleeg = pop_study(None, [first], name="One subject")
    reference, _ = std_precomp(reference, alleeg, "components", **options)
    datasets = [first, second] if full == 0 else [second, first]
    study, alleeg = pop_study(None, datasets, name="Unequal component counts")
    study, _ = std_precomp(study, alleeg, "components", **options)
    cluster = study["cluster"][0]

    n1, n2 = (32, 31) if full == 0 else (31, 32)
    assert cluster["sets"][0] == [1] * n1 + [2] * n2
    assert cluster["comps"] == list(range(1, n1 + 1)) + list(range(1, n2 + 1))
    assert cluster["measureinfo"]["components"] == list(range(1, 33))
    for field in ("erpdata", "specdata", "erspdata", "itcdata", "erpimdata", "topodata"):
        values = np.asarray(cluster[field])
        alone = np.asarray(reference["cluster"][0][field])
        np.testing.assert_array_equal(values[full], alone[0])
        np.testing.assert_array_equal(values[short, :31], alone[0, :31])
        assert np.isnan(values[short, 31]).all()


@pytest.mark.parametrize(
    ("measure", "field"),
    [("erp", "erpdata"), ("spec", "specdata"), ("ersp", "erspdata"), ("itc", "itcdata")],
)
def test_std_precomp_components_follow_a_new_selection(measure, field):
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    options = {measure: "on", "erspparams": {"cycles": [3, 0.5], "nfreqs": 4, "timesout": 20}}
    reference, alleeg = pop_study(None, [eeg], name="All components")
    reference, _ = std_precomp(reference, alleeg, "components", allcomps="on", **options)
    expected = np.asarray(reference["cluster"][0][field])
    assert expected.shape[1] == 32

    study, alleeg = pop_study(None, [eeg], name="Component subset")
    study["datasetinfo"][0]["comps"] = [2, 4]
    study, alleeg = std_precomp(study, alleeg, "components", **options)
    np.testing.assert_array_equal(study["cluster"][0][field], expected[:, [1, 3]])

    study, _ = std_precomp(study, alleeg, "components", allcomps="on", **options)
    np.testing.assert_array_equal(study["cluster"][0][field], expected)


@pytest.mark.parametrize(("measure", "field"), [("ersp", "erspdata"), ("itc", "itcdata")])
def test_std_precomp_components_follow_new_pairs_across_subjects(measure, field):
    first = _memory_sample(_SAMPLE_EPOCHS)
    first["subject"] = "S01"
    second = deepcopy(first)
    second["subject"] = "S02"
    options = {measure: "on", "erspparams": {"cycles": [3, 0.5], "nfreqs": 4, "timesout": 20}}
    reference, alleeg = pop_study(None, [first], name="One subject")
    reference["datasetinfo"][0]["comps"] = [1, 2]
    reference, _ = std_precomp(reference, alleeg, "components", **options)
    expected = np.asarray(reference["cluster"][0][field])

    study, alleeg = pop_study(None, [first, second], name="Two subjects")
    study["datasetinfo"][0]["comps"] = [1, 2]
    study["datasetinfo"][1]["comps"] = [1, 2]
    study, alleeg = std_precomp(study, alleeg, "components", **options)
    study["datasetinfo"][0]["comps"] = [1]
    study["datasetinfo"][1]["comps"] = [2]
    study, _ = std_precomp(study, alleeg, "components", **options)

    values = np.asarray(study["cluster"][0][field])
    np.testing.assert_array_equal(values[0, 0], expected[0, 0])
    np.testing.assert_array_equal(values[1, 1], expected[0, 1])
    assert np.isnan(values[0, 1]).all()
    assert np.isnan(values[1, 0]).all()


def test_std_precomp_components_drop_measures_of_another_selection():
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Component subset")
    study["datasetinfo"][0]["comps"] = [2, 4]
    study, alleeg = std_precomp(study, alleeg, "components", erp="on", scalp="on")
    study, alleeg = std_precomp(study, alleeg, "components", spec="on", allcomps="on")

    assert {"erpdata", "erptimes", "topodata"}.isdisjoint(study["cluster"][0])
    with pytest.raises(ValueError, match="have not been precomputed"):
        std_readerp(study, alleeg, clusters=1, components=[1])


def test_std_precomp_components_reuse_the_same_selection():
    study, alleeg = pop_study(None, [_memory_sample(_SAMPLE_EPOCHS)], name="Component subset")
    study["datasetinfo"][0]["comps"] = [2, 4]
    study, alleeg = std_precomp(study, alleeg, "components", erp="on", spec="on")
    original = np.asarray(study["cluster"][0]["erpdata"])
    sentinel = (original + 1000.0).tolist()
    study["cluster"][0]["erpdata"] = sentinel

    study, alleeg = std_precomp(study, alleeg, "components", erp="on")
    np.testing.assert_array_equal(study["cluster"][0]["erpdata"], sentinel)
    assert "specdata" in study["cluster"][0]

    study, _ = std_precomp(study, alleeg, "components", erp="on", recompute="on")
    np.testing.assert_array_equal(study["cluster"][0]["erpdata"], original)


def test_std_uniformsetinds_treats_nan_as_matching_missing_dataset() -> None:
    study = {"changrp": [{"sets": [1, np.nan]}, {"sets": [1, np.nan]}]}
    assert std_uniformsetinds(study) == 1

    study["changrp"][1]["sets"] = [1, 2]
    assert std_uniformsetinds(study) == 0


def test_pop_chanplot_gui_component_mode_uses_cached_measures():
    first = create_test_eeg_with_ica(n_channels=4, n_samples=64, n_trials=3, n_components=2)
    first.update({"subject": "S01", "condition": "target"})
    study, alleeg = pop_study(None, [first], name="Component study")
    study, alleeg = pop_precomp(study, alleeg, "components", erp="on")
    renderer = _chanplot_button_renderer("plot_chan_erp")

    study, command, figure = pop_chanplot(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert renderer.spec is not None
    assert study["etc"]["last_chanplot"] == {"measure": "erp", "mode": "components", "components": [1, 2]}
    assert "mode='components'" in command
    plt.close(figure)


def test_std_limodesign_builds_categorical_continuous_and_split_exports(tmp_path):
    factors = [
        {"label": "condition", "value": "target", "vartype": "categorical"},
        {"label": "condition", "value": "standard", "vartype": "categorical"},
        {"label": "group", "value": "control", "vartype": "categorical"},
        {"label": "group", "value": "patient", "vartype": "categorical"},
        {"label": "rt", "vartype": "continuous"},
    ]
    trialinfo = [
        {"condition": "target", "group": "control", "rt": 1.0},
        {"condition": "standard", "group": "control", "rt": 2.0},
        {"condition": "target", "group": "patient", "rt": 3.0},
        {"condition": "standard", "group": "patient", "rt": 4.0},
    ]

    catmat, contmat, limodesign, command = std_limodesign(
        factors,
        trialinfo,
        interaction="on",
        splitreg="on",
        filepath=tmp_path,
        return_com=True,
    )

    np.testing.assert_allclose(catmat.ravel(), [1, 3, 2, 4])
    assert contmat.shape == (4, 4)
    assert np.count_nonzero(contmat[0]) == 0
    assert len(limodesign["categorical"][0]) == 4
    assert len(limodesign["continuous"]) == 4
    assert (tmp_path / "categorical_variables.txt").is_file()
    assert (tmp_path / "continuous_variables.txt").is_file()
    assert command.startswith("catMat, contMat, limodesign = std_limodesign(")
    ast.parse(command)


def test_std_interp_adds_requested_missing_channels_without_dropping_existing():
    study, alleeg = _study_pair()
    reduced = deepcopy(alleeg[1])
    reduced["data"] = reduced["data"][:2]
    reduced["nbchan"] = 2
    reduced["chanlocs"] = reduced["chanlocs"][:2]
    alleeg[1] = reduced

    study, interpolated, command = std_interp(study, alleeg, ["Ch3"], return_com=True)

    assert interpolated[1]["data"].shape[0] == 3
    assert [loc["labels"] for loc in interpolated[1]["chanlocs"]] == ["Ch1", "Ch2", "Ch3"]
    assert study["etc"]["eegprep"]["std_interp"]["channels"] == ["Ch3"]
    assert study["etc"]["eegprep"]["std_interp"]["changed_datasets"] == [2]
    assert command.startswith("STUDY, ALLEEG = std_interp(")
    assert eegprep.std_interp is std_interp


def test_precompute_component_menu_keeps_its_target_on_submission():
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=64, n_trials=3, n_components=2)
    eeg.update({"subject": "S01", "condition": "target"})
    study, datasets = pop_study(None, [eeg], name="Component study")
    renderer = _Renderer({"erp_on": True, "component_rv_on": False})
    study, _, command = pop_precomp(study, datasets, "components", gui=True, renderer=renderer, return_com=True)
    assert "erpdata" in study["cluster"][0]
    assert "'components'" in command


def _dialog_defaults_renderer(overrides: dict):
    class _DefaultsRenderer:
        def run(self, spec, initial_values=None):
            values = {control.tag: control.value for control in spec.controls if control.tag}
            if initial_values:
                values.update(initial_values)
            values.update(overrides)
            return values

    return _DefaultsRenderer()


def test_pop_precomp_gui_ersp_respects_ntimesout():
    first = create_test_eeg(n_channels=2, n_samples=256, n_trials=3, srate=128)
    first["xmin"] = -1.0
    first["xmax"] = 255.0 / 128.0 - 1.0
    first["times"] = (np.arange(256, dtype=float) / 128.0 - 1.0) * 1000.0
    first.update({"setname": "one", "subject": "S01", "condition": "target"})
    second = deepcopy(first)
    second.update({"setname": "two", "subject": "S02", "condition": "standard"})
    study, datasets = pop_study(None, [first, second], name="ERSP study")
    renderer = _dialog_defaults_renderer(
        {
            "ersp_on": True,
            "ersp_params": "'cycles', [3 0.8], 'nfreqs', 10, 'ntimesout', 12",
        }
    )

    study, _datasets = pop_precomp(study, datasets, "channels", gui=True, renderer=renderer)

    assert len(study["changrp"][0]["ersptimes"]) == 12


def test_pop_precomp_gui_components_scalp_only_populates_topodata():
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=64, n_trials=3, n_components=2)
    eeg.update({"subject": "S01", "condition": "target"})
    study, datasets = pop_study(None, [eeg], name="Scalp only study")
    renderer = _dialog_defaults_renderer({"scalp_on": True})

    study, _datasets, command = pop_precomp(study, datasets, "components", gui=True, renderer=renderer, return_com=True)

    topo = np.asarray(study["cluster"][0]["topodata"], dtype=float)
    assert topo.shape == (1, 2, 4)
    assert np.all(np.isfinite(topo))
    assert "scalp='on'" in command


def test_pop_precomp_gui_erp_only_ignores_unchecked_parameter_boxes():
    study, datasets = _study_pair()
    default_renderer = _dialog_defaults_renderer({"erp_on": True})
    _study, _datasets, command = pop_precomp(
        study, datasets, "channels", gui=True, renderer=default_renderer, return_com=True
    )
    assert "specparams" not in command
    assert "erspparams" not in command

    broken_renderer = _dialog_defaults_renderer(
        {
            "erp_on": True,
            "spec_params": "'orphan_key'",
            "ersp_params": "'unclosed",
        }
    )
    study, _datasets, command = pop_precomp(
        study, datasets, "channels", gui=True, renderer=broken_renderer, return_com=True
    )
    assert "erpdata" in study["changrp"][0]
    assert "specparams" not in command
    assert "erspparams" not in command


@pytest.mark.gui
def test_precomp_measure_boxes_enable_their_parameter_controls(qt_dialogs):
    """pop_precomp.m seterp, setspec and setersp: a measure box enables its edit box and its buttons."""
    study, datasets = _study_pair()
    widgets = qt_dialogs.build(pop_precomp_dialog_spec(study, datasets, "channels"))

    def enabled(*tags):
        return [widgets[tag].isEnabled() for tag in tags]

    for box, group in (
        ("erp_on", ("erp_params", "erp_button")),
        ("spectra_on", ("spec_params", "spec_button", "spec_test")),
    ):
        assert not any(enabled(*group))
        widgets[box].setChecked(True)
        assert all(enabled(*group))
        widgets[box].setChecked(False)
        assert not any(enabled(*group))
    ersp_group = ("ersp_params", "ersp_button", "ersp_test")
    assert not any(enabled(*ersp_group))
    widgets["itc_on"].setChecked(True)
    assert all(enabled(*ersp_group))
    widgets["ersp_on"].setChecked(True)
    widgets["ersp_on"].setChecked(False)
    assert all(enabled(*ersp_group))
    widgets["itc_on"].setChecked(False)
    assert not any(enabled(*ersp_group))
    assert not any(enabled("erpimage_on", "erpimage_params", "erpimage_button"))


def _precomp_action(spec, button):
    return controls_by_tag(spec)[button].callback.params["action"]


def test_precomp_parameter_button_writes_the_child_dialog_values_back():
    """pop_precomp.m cb_choices: "..." opens a parameter dialog and rewrites the edit box."""
    study, datasets = _study_pair()
    renderer = _Renderer({"nfreqs": "50"})
    spec = pop_precomp_dialog_spec(study, datasets, "channels", renderer=renderer)
    written = {}

    _precomp_action(spec, "ersp_button")(
        {"ersp_params": "'cycles', [3 0.8], 'nfreqs', 100, 'ntimesout', 200"}, written.update
    )

    child = renderer.spec
    assert [control.string for control in child.controls if control.style == "text"] == [
        "Select parameters for ERSP/ITC",
        'Wavelet cycles & factor (0 is FFT) ("cycles")',
        'Number of frequencies ("nfreqs")',
        'Number of time points ("ntimesout")',
    ]
    assert {c.tag: c.value for c in child.controls if c.style == "edit"} == {
        "cycles": "[3 0.8]",
        "nfreqs": "100",
        "ntimesout": "200",
    }
    assert child.geometry == ((1,), (1, 0.35), (1, 0.35), (1, 0.35))
    assert parse_plot_options_text(written["ersp_params"]) == {"cycles": [3.0, 0.8], "nfreqs": 50, "ntimesout": 200}

    erp_renderer = _Renderer({"rmbase": "-200 0"})
    erp_spec = pop_precomp_dialog_spec(study, datasets, "channels", renderer=erp_renderer)
    _precomp_action(erp_spec, "erp_button")({"erp_params": ""}, written.update)
    assert controls_by_tag(erp_renderer.spec)["rmbase"].value == ""
    assert written["erp_params"] == "'rmbase',[-200 0]"

    cancelled = pop_precomp_dialog_spec(study, datasets, "channels", renderer=_Renderer(None))
    untouched = {}
    _precomp_action(cancelled, "ersp_button")({"ersp_params": "'nfreqs', 100"}, untouched.update)
    assert untouched == {}


def test_precomp_parameter_dialog_ignores_text_it_cannot_parse():
    study, datasets = _study_pair()
    renderer = _Renderer({"specmode": 1, "logtrials": 1, "ft_output": 1})
    spec = pop_precomp_dialog_spec(study, datasets, "channels", renderer=renderer)
    written = {}

    _precomp_action(spec, "spec_button")({"spec_params": "'specmode', 'pburg"}, written.update)

    assert renderer.spec.controls[0].string == "Textbox params ignored (can't parse)"
    assert renderer.spec.geometry == ((1,), (1, 0.5), (1, 0.5), (1, 0.5))
    assert written == {"spec_params": "'specmode','fft','logtrials','off','ft_output','pow'"}

    not_a_number = _Renderer({})
    spec = pop_precomp_dialog_spec(study, datasets, "channels", renderer=not_a_number)
    _precomp_action(spec, "ersp_button")({"ersp_params": "'nfreqs', abc"}, written.update)
    assert not_a_number.spec.controls[0].string == "Textbox params ignored (can't parse)"
    assert written["ersp_params"] == "'cycles',[3 0.8],'nfreqs',100,'ntimesout',200"


@pytest.mark.gui
def test_precomp_spectrum_parameter_dialog_follows_the_method(qt_dialogs):
    """pop_precomp.m 562 to 572: logtrials is for fft and psd, ft_output for ft_freqanalysis."""
    study, datasets = _study_pair()
    renderer = _Renderer(None)
    spec = pop_precomp_dialog_spec(study, datasets, "channels", renderer=renderer)
    _precomp_action(spec, "spec_button")({"spec_params": "'specmode', 'fft', 'logtrials', 'off'"}, {}.update)
    widgets = qt_dialogs.build(renderer.spec)

    states = {}
    for index, method in enumerate(controls_by_tag(renderer.spec)["specmode"].string.split("|")):
        widgets["specmode"].setCurrentIndex(index)
        states[method] = (widgets["logtrials"].isEnabled(), widgets["ft_output"].isEnabled())

    assert states == {
        "fft": (True, False),
        "psd": (True, False),
        "pburg": (False, False),
        "pmtm": (False, False),
        "ft_freqanalysis": (False, True),
    }


def test_precomp_spectrum_parameter_dialog_writes_psd_that_ok_accepts():
    study, datasets = _study_pair()
    renderer = _Renderer({"specmode": 2})
    spec = pop_precomp_dialog_spec(study, datasets, "channels", renderer=renderer)
    written = {}

    _precomp_action(spec, "spec_button")({"spec_params": "'specmode', 'fft', 'logtrials', 'off'"}, written.update)

    assert written == {"spec_params": "'specmode','psd','logtrials','off','ft_output','pow'"}
    spec.validate(_precomp_values(spec, spectra_on=True, **written))


def _precomp_values(spec, **checked):
    return {control.tag: control.value for control in spec.controls if control.tag} | checked


@pytest.mark.parametrize(
    ("checked", "change", "message"),
    [
        ({}, None, "No measure selected: aborting."),
        (
            {"erp_on": True, "interpolate_on": False},
            "different_channels",
            "The datasets do not all have the same channels. Check the spherical interpolation box.",
        ),
        ({"spectra_on": True, "spec_params": "'specmode', 'pburg'"}, None, "'pburg' is not available yet"),
        ({"erp_on": True, "erp_params": "-200 0"}, None, "Plot options must be key/value pairs"),
        ({"itc_on": True, "ersp_params": "'cycles', [3 0.8"}, None, "Unbalanced bracket"),
        ({"erp_on": True}, "continuous", "Some datasets have only one trial, cannot compute ERPs"),
        ({"itc_on": True}, "continuous", "Some datasets have only one trial, cannot compute ERSP/ITC"),
    ],
)
def test_precomp_dialog_refuses_what_it_cannot_compute(checked, change, message):
    study, datasets = _study_pair()
    if change == "different_channels":
        datasets[1]["chanlocs"][2]["labels"] = "Ch4"
    if change == "continuous":
        datasets[1]["data"] = datasets[1]["data"][:, :, 0]
        datasets[1]["trials"] = 1
    spec = pop_precomp_dialog_spec(study, datasets, "channels")

    with pytest.raises(ValueError, match=re.escape(message)):
        spec.validate(_precomp_values(spec, **checked))


def test_precomp_dialog_accepts_a_measure_it_can_compute():
    study, datasets = _study_pair()
    spec = pop_precomp_dialog_spec(study, datasets, "channels")
    spec.validate(_precomp_values(spec, erp_on=True))
    spec.validate(_precomp_values(spec, spectra_on=True, ersp_on=True))

    reordered = deepcopy(datasets)
    reordered[1]["chanlocs"] = reordered[1]["chanlocs"][::-1]
    reordered_spec = pop_precomp_dialog_spec(study, reordered, "channels")
    reordered_spec.validate(_precomp_values(reordered_spec, erp_on=True))

    components = pop_precomp_dialog_spec(study, datasets, "components")
    components.validate(_precomp_values(components, scalp_on=True))

    continuous = deepcopy(datasets)
    continuous[1]["data"] = continuous[1]["data"][:, :, 0]
    continuous[1]["trials"] = 1
    continuous_spec = pop_precomp_dialog_spec(study, continuous, "channels")
    continuous_spec.validate(_precomp_values(continuous_spec, spectra_on=True))


def test_precomp_dialog_proposes_psd_spectrum_for_continuous_datasets():
    study, datasets = _study_pair()
    epoched = _precomp_values(pop_precomp_dialog_spec(study, datasets, "channels"))
    assert epoched["spec_params"] == "'specmode', 'fft', 'logtrials', 'off'"

    datasets[1]["data"] = datasets[1]["data"][:, :, 0]
    datasets[1]["trials"] = 1
    continuous = _precomp_values(pop_precomp_dialog_spec(study, datasets, "channels"))
    assert continuous["spec_params"] == "'specmode', 'psd', 'logtrials', 'off'"


def test_std_precomp_matches_channels_by_label_when_dataset_order_differs():
    ref_study, ref_alleeg = _study_pair()
    perm_study, perm_alleeg = deepcopy(ref_study), deepcopy(ref_alleeg)
    perm = [2, 0, 1]
    perm_alleeg[1]["data"] = perm_alleeg[1]["data"][perm, :, :]
    perm_alleeg[1]["chanlocs"] = [perm_alleeg[1]["chanlocs"][index] for index in perm]

    ref_study, _ = std_precomp(
        ref_study,
        ref_alleeg,
        "channels",
        erp="on",
        spec="on",
        ersp="on",
        erspparams={"nfreqs": 4, "timesout": 10},
    )
    perm_study, _ = std_precomp(
        perm_study,
        perm_alleeg,
        "channels",
        erp="on",
        spec="on",
        ersp="on",
        erspparams={"nfreqs": 4, "timesout": 10},
    )

    ref_groups = {group["name"]: group for group in ref_study["changrp"]}
    perm_groups = {group["name"]: group for group in perm_study["changrp"]}
    assert set(perm_groups) == set(ref_groups)
    for label, ref_group in ref_groups.items():
        perm_group = perm_groups[label]
        for field in ("erpdata", "specdata", "erspdata"):
            np.testing.assert_allclose(perm_group[field], ref_group[field], rtol=0, atol=0)


def test_std_precomp_raises_when_channel_label_is_missing_from_a_dataset():
    study, alleeg = _study_pair()
    alleeg[1]["chanlocs"][2]["labels"] = "Ch4"

    with pytest.raises(ValueError, match=r"(Ch3.*2|Ch4.*1)") as exc_info:
        std_precomp(study, alleeg, "channels", erp="on")
    assert "std_interp" in str(exc_info.value)


@pytest.mark.parametrize(
    ("labels_by_set", "chanorcomp", "expected"),
    [
        ((("Ch1", "Ch2", "Ch2"), ("Ch1", "Ch2", "Ch2")), "channels", r"Duplicate channel.*Ch2 \(datasets 1, 2\)"),
        ((("Ch1", "Ch2", "Ch3"), ("Ch1", "Ch2", "ch2")), ["Ch1", "Ch2"], r"Duplicate channel.*Ch2 \(dataset 2\)"),
    ],
)
def test_std_precomp_raises_when_dataset_has_duplicate_channel_labels(labels_by_set, chanorcomp, expected):
    study, alleeg = _study_pair()
    for eeg, labels in zip(alleeg, labels_by_set):
        for loc, label in zip(eeg["chanlocs"], labels):
            loc["labels"] = label

    with pytest.raises(ValueError, match=expected):
        std_precomp(study, alleeg, chanorcomp, erp="on")


@pytest.mark.parametrize(
    ("text", "specparams"),
    [
        ("'specmode', 'fft', 'logtrials', 'off'", {"specmode": "fft", "logtrials": "off"}),
        ("'specmode', 'fft', 'logtrials', 'on'", {"specmode": "fft", "logtrials": "on"}),
        ("'specmode', 'fft', 'logtrials', 'notset'", {"specmode": "fft", "logtrials": "notset"}),
        ("'specmode', 'fft'", {"specmode": "fft"}),
    ],
)
def test_precomp_spectrum_test_button_plots_the_spectrum_of_the_real_run(text, specparams):
    """pop_precomp.m testspec: one line per channel of the first dataset over its first 20 trials."""
    first = create_test_eeg(n_channels=3, n_samples=64, n_trials=24, srate=128)
    first.update({"setname": "one", "subject": "S01", "condition": "target"})
    study, datasets = pop_study(None, [first], name="Spectrum test")
    cut = deepcopy(first)
    cut["data"] = cut["data"][:, :, :20]
    cut["trials"] = 20
    cut["epoch"] = cut["epoch"][:20]
    cut["event"] = cut["event"][:20]
    reference, cut_datasets = pop_study(None, [cut], name="First 20 trials")
    reference, _ = std_precomp(reference, cut_datasets, "channels", spec="on", specparams=specparams)
    spec = pop_precomp_dialog_spec(study, datasets, "channels")
    spec.validate(_precomp_values(spec, spectra_on=True, spec_params=text))

    figure = _precomp_action(spec, "spec_test")({"spec_params": text}, {}.update)

    axis = figure.axes[0]
    lines = axis.get_lines()
    assert len(lines) == len(reference["changrp"]) == 3
    for line, channel in zip(lines, reference["changrp"]):
        np.testing.assert_allclose(line.get_xdata(), channel["specfreqs"])
        np.testing.assert_allclose(line.get_ydata(), channel["specdata"][0])
    line = lines[0]
    assert (axis.get_xlabel(), axis.get_ylabel()) == ("Frequencies (Hz)", "Power")
    assert axis.get_xlim() == (line.get_xdata()[0], line.get_xdata()[-1])
    assert axis.texts[0].get_text().startswith("This is a test plot performed on\nthe first 20 trials of the first")
    plt.close(figure)

    with pytest.raises(ValueError, match="'pburg' is not available"):
        _precomp_action(spec, "spec_test")({"spec_params": "'specmode', 'pburg'"}, {}.update)


def test_precomp_ersp_test_button_plots_an_image_and_refuses_continuous_data():
    """pop_precomp.m testersp."""
    study, datasets = _study_pair()
    spec = pop_precomp_dialog_spec(study, datasets, "channels")
    action = _precomp_action(spec, "ersp_test")

    figure = action({"ersp_params": "'cycles', [3 0.8], 'nfreqs', 10, 'ntimesout', 12"}, {}.update)
    assert figure.axes[0].collections[0].get_array().shape == (10, 12)
    plt.close(figure)

    with pytest.raises(ValueError, match="Error while calling function, check syntax"):
        action({"ersp_params": "'cycles', [3 0.8"}, {}.update)

    datasets[0]["data"] = datasets[0]["data"][:, :, 0]
    datasets[0]["trials"] = 1
    with pytest.raises(ValueError, match="Cannot calculate ERSP/ITC on continuous data"):
        action({"ersp_params": ""}, {}.update)


def _assert_color_shown(figure, time, frequency, value):
    axis = figure.axes[0]
    figure.canvas.draw()
    pixels = np.asarray(figure.canvas.buffer_rgba()).astype(int)
    x, y = axis.transData.transform((time, frequency))
    shown = pixels[pixels.shape[0] - 1 - int(y), int(x)]
    np.testing.assert_allclose(shown, axis.collections[0].to_rgba(value, bytes=True), atol=1, err_msg=str(frequency))


def _assert_interior_rows_drawn_at_their_frequencies(figure, times, freqs):
    axis = figure.axes[0]
    artist = axis.collections[0]
    values = np.asarray(artist.get_array()).reshape(len(freqs), len(times))
    # tftopo.m lines 475 and 501: the axes end at the first and last time and frequency.
    np.testing.assert_allclose(axis.get_xlim(), (times[0], times[-1]))
    np.testing.assert_allclose(axis.get_ylim(), (freqs[0], freqs[-1]))
    assert np.sum((axis.get_yticks() > min(freqs)) & (axis.get_yticks() < max(freqs))) >= 2
    column = len(times) // 2
    for row in range(1, len(freqs) - 1):
        _assert_color_shown(figure, times[column], freqs[row], values[row, column])


@pytest.mark.parametrize(
    ("freqs", "scale"),
    [
        (np.geomspace(3.0, 100.0, 8), "log"),
        (np.geomspace(3.0, 100.0, 4), "log"),
        (np.geomspace(21.0, 45.0, 8), "log"),
        (np.geomspace(8.0, 9.0, 5), "log"),
        (np.linspace(4.0, 50.0, 8), "linear"),
        (np.geomspace(100.0, 3.0, 8), "log"),
        (np.linspace(40.0, 5.0, 8), "linear"),
    ],
    ids=["log", "sparse log", "narrow log", "log within 1 Hz", "linear", "descending log", "descending linear"],
)
def test_time_frequency_image_draws_each_row_at_its_frequency(freqs, scale):
    """std_plottf.m lines 148 to 152 and tftopo.m 'logfreq', 'native'."""
    times = np.linspace(-200.0, 600.0, 5)
    data = np.tile(np.arange(freqs.size, dtype=float)[:, None], (2, 1, times.size))

    figure = plot_measure_data([data], "ersp", times, freqs)
    assert figure.axes[0].get_yscale() == scale
    _assert_interior_rows_drawn_at_their_frequencies(figure, times, freqs)
    plt.close(figure)


@pytest.mark.parametrize("plotter", [std_erspplot, std_itcplot])
@pytest.mark.parametrize(
    "grid", [{"freqs": [8, 40], "nfreqs": 6}, {"freqs": [40, 32, 24, 16, 8]}], ids=["ascending", "descending"]
)
def test_study_time_frequency_plot_draws_each_row_at_its_frequency(plotter, grid):
    study, datasets = _study_pair()
    erspparams = {"cycles": [3, 0.5], "timesout": 5, "baseline": np.nan, **grid}
    study, datasets = std_precomp(study, datasets, [1], ersp="on", itc="on", erspparams=erspparams)

    _study, _cells, times, freqs, figure = plotter(study, datasets, channels=[1])
    _assert_interior_rows_drawn_at_their_frequencies(figure, times, freqs)
    plt.close(figure)


@pytest.mark.parametrize("plotter", [std_erspplot, std_itcplot])
def test_study_time_frequency_plot_draws_a_repeated_fft_bin_once(plotter):
    """timefreq.m lines 563 to 572: a log grid can select the same FFT bin several times."""
    study, datasets = _study_pair()
    erspparams = {"cycles": 0, "baseline": np.nan}
    study, datasets = std_precomp(study, datasets, [1], ersp="on", itc="on", erspparams=erspparams)

    _study, cells, times, freqs, figure = plotter(study, datasets, channels=[1], freqrange=[10, 20])
    np.testing.assert_array_equal(freqs, [16.0, 16.0, 16.0])
    assert cells[0].shape[0] == 3
    column = len(times) // 2
    _assert_color_shown(figure, times[column], 16.0, np.mean(cells[0], axis=-1)[0, column])
    plt.close(figure)


@pytest.mark.parametrize("plotter", [std_erspplot, std_itcplot])
def test_study_time_frequency_plot_draws_a_repeated_time_once(plotter):
    """timefreq.m lines 657 to 669: output times are rounded to samples, and two can land on the same one."""
    study, datasets = _study_pair()
    erspparams = {
        "cycles": [3, 0.5],
        "freqs": [8, 40],
        "nfreqs": 6,
        "timesout": [220, 240, 241, 270],
        "baseline": np.nan,
    }
    study, datasets = std_precomp(study, datasets, [1], ersp="on", itc="on", erspparams=erspparams)

    _study, cells, times, freqs, figure = plotter(study, datasets, channels=[1], timerange=[240, 245])
    np.testing.assert_array_equal(times, [242.1875, 242.1875])
    assert cells[0].shape[1] == 2
    _assert_color_shown(figure, 242.1875, freqs[2], np.mean(cells[0], axis=-1)[2, 0])
    plt.close(figure)


@pytest.mark.parametrize(("plotter", "datatype"), [(std_erspplot, "ersp"), (std_itcplot, "itc")])
def test_study_frequency_range_keeps_rows_within_rounding_of_its_bounds(plotter, datatype):
    """A log grid is exp(log(x)): its ends land a few floating point steps from the requested limits."""
    study, datasets = _study_pair()
    erspparams = {"cycles": [3, 0.5], "freqs": [8, 40], "nfreqs": 4, "timesout": 5, "baseline": np.nan}
    study, datasets = std_precomp(study, datasets, [1], ersp="on", itc="on", erspparams=erspparams)
    cached = np.asarray(study["changrp"][0][f"{datatype}freqs"])

    for inward, expected in ((np.spacing(cached[[0, -1]]), cached), (np.full(2, 1e-4), cached[1:-1])):
        freqrange = [cached[0] + inward[0], cached[-1] - inward[1]]
        _study, data, _times, freqs = std_readdata(
            study, datasets, datatype=datatype, channels=[1], freqrange=freqrange
        )
        np.testing.assert_array_equal(freqs, expected)
        assert data[0].shape[1] == expected.size
        _study, _cells, _times, freqs, figure = plotter(study, datasets, channels=[1], freqrange=freqrange)
        np.testing.assert_array_equal(freqs, expected)
        assert figure.axes[0].collections[0].get_array().shape[0] == expected.size
        plt.close(figure)


@pytest.fixture(scope="module")
def scalp_ranges():
    first = _memory_sample(_SAMPLE_EPOCHS)
    first.update(subject="S1", condition="A")
    second = deepcopy(first)
    second.update(condition="B", data=3 * first["data"])
    study, alleeg = pop_study(None, [first, second], name="Scalp ranges")
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["A", "B"])
    study, alleeg = std_precomp(
        study, alleeg, "channels", erp="on", spec="on", ersp="on", itc="on", erspparams=_SMALL_GRID
    )
    labels = [channel["labels"] for channel in first["chanlocs"]]
    results = {}
    for datatype, plotter, times, freqs in (
        ("erp", std_erpplot, [100, 200], []),
        ("spec", eegprep.std_specplot, [], [8.1, 11.9]),
        ("ersp", std_erspplot, [0, 600], [8.1, 19.9]),
        ("itc", std_itcplot, [0, 600], [8.1, 19.9]),
    ):
        _, cells, x, *rest = plotter(
            study, alleeg, channels=labels, topotime=times, topofreq=freqs, subbaseline="off", noplot="on"
        )
        y = rest[0] if datatype in ("ersp", "itc") else np.array([])
        maps = np.stack([_topography_values(cell, datatype, x, y, times, freqs) for cell in cells])
        results[datatype] = maps, cells, x, y
    return labels, results


@pytest.mark.parametrize("datatype", ["erp", "spec", "ersp", "itc"])
def test_scalp_ranges_average_nearest_bins(scalp_ranges, datatype):
    _, results = scalp_ranges
    maps, cells, x, y = results[datatype]
    assert maps.shape == (2, 32)
    if datatype == "erp":
        np.testing.assert_array_equal(np.flatnonzero(_nearest_or_range_mask(x, [100, 200])), np.arange(141, 155))
        selected = [cell[141:155] for cell in cells]
    elif datatype == "spec":
        np.testing.assert_array_equal(x[8:13], [8, 9, 10, 11, 12])
        selected = [cell[8:13] for cell in cells]
    else:
        np.testing.assert_array_equal(x[1:3], [-125, 500])
        np.testing.assert_array_equal(y[:3], [8, 12, 20])
        # Sum the six bins in time order, then frequency, to keep float64 rounding identical.
        selected = [cell[:3, 1:3].swapaxes(0, 1) for cell in cells]
    for actual, samples in zip(maps, selected, strict=True):
        np.testing.assert_array_equal(actual, samples.copy().reshape(-1, 32).mean(axis=0))


@pytest.mark.parametrize(
    ("bounds", "indices"),
    [([], np.arange(384)), (100, [141]), ([100, 101], [141]), ([97.65625, 105.46875], [140, 141]), ([200, 100], [])],
)
def test_scalp_ranges_endpoints(scalp_ranges, bounds, indices):
    _, results = scalp_ranges
    times = results["erp"][2]
    np.testing.assert_array_equal(np.flatnonzero(_nearest_or_range_mask(times, bounds)), indices)


def test_matlab_scalp_ranges(eeglab_matlab_engine, scalp_ranges):
    labels, results = scalp_ranges
    *references, channels = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_scalp_ranges", str(_SAMPLE_EPOCHS), nargout=5
    )
    assert channels.split(",") == labels
    for datatype, reference in zip(("erp", "spec", "ersp", "itc"), references, strict=True):
        maps = results[datatype][0]
        assert np.isfinite(reference).all() and np.isfinite(maps).all()
        for actual, expected in zip(maps, reference, strict=True):
            step = float(np.spacing(np.float32(np.max(np.abs(expected)))))
            np.testing.assert_allclose(actual, expected, rtol=0, atol=3 * step, err_msg=datatype)


def test_preclust_and_scalp_map_ranges_keep_rows_within_rounding_of_their_bounds():
    freqs = np.geomspace(5.0, 48.0, 4)
    freqrange = [freqs[0] + np.spacing(freqs[0]), freqs[-1] - np.spacing(freqs[-1])]
    values = np.ones((freqs.size, 3))
    source = {"freqs": freqs.tolist(), "times": [0.0, 1.0, 2.0]}

    assert _slice_measure_axes(values, source, "ersp", {"freqrange": freqrange}).size == values.size
    assert _nearest_or_range_mask(freqs, freqrange).all()


@pytest.mark.parametrize("mode", ["rms", "ave"])
def test_time_frequency_image_follows_averagemode(mode):
    subjects = np.array([[[-3, 1], [3, -1]], [[2, 2], [1, -1]]])
    channels = np.tile([[-3, 3], [1, 0]], (2, 2, 1, 1))
    grouped = GroupedMeasure([[subjects], [channels]], ["A", "B"], ["All"], [[["S1", "S2"]], [["S1", "S2"]]])
    statistics = StudyStatistics([], [], [], [], [], [], 0.05, "param", "none")
    figure = _plot_grouped_images(
        grouped,
        "ersp",
        np.array([0, 100]),
        np.array([8, 16]),
        statistics,
        title="Channels",
        caxis=None,
        plotsubjects=False,
        averagemode=mode,
    )
    magnitude = np.sqrt(5) if mode == "rms" else 1
    np.testing.assert_allclose(figure.axes[0].collections[0].get_array(), [[-magnitude, magnitude], [2, 0]])
    # Channel RMS values are -sqrt(5) and sqrt(4.5). Averaging subjects first would reverse the sign.
    expected = -np.sqrt(4.75) if mode == "rms" else 0.25
    np.testing.assert_allclose(figure.axes[1].collections[0].get_array(), expected)
    plt.close(figure)


@pytest.mark.parametrize("plotter", [std_erspplot, std_itcplot])
def test_study_time_frequency_plot_follows_averagemode(study_subjects, plotter):
    study, alleeg = pop_study(None, study_subjects, name="Subject average")
    study = std_makedesign(study, alleeg, 1, variable1="subject", values1=[["S1", "S2", "S3"]])
    study, alleeg = std_precomp(study, alleeg, [1], ersp="on", itc="on", erspparams=_SMALL_GRID)

    def plotted(study, **options):
        _, cells, _, freqs, figure = plotter(study, alleeg, **options)
        image = figure.axes[0].collections[0].get_array()
        plt.close(figure)
        # The short FFT repeats bins that the plot draws only once.
        rows = np.unique(freqs, return_index=True)[1]
        return cells[0][rows], image

    values, image = plotted(study, channels=[1])
    assert values.shape[-1] == 3
    mean = np.mean(values, axis=-1)
    rms = np.sign(mean) * np.sqrt(np.mean(values**2, axis=-1))
    assert np.max(np.abs(rms - mean)) > 1e-3
    np.testing.assert_allclose(image, rms)
    other, image = plotted(study, channels=[1], averagemode="ave")
    np.testing.assert_array_equal(other, values)
    np.testing.assert_allclose(image, mean)
    saved = pop_erspparams(study, averagemode="ave")
    np.testing.assert_allclose(plotted(saved, channels=[1])[1], mean)
    np.testing.assert_allclose(plotted(saved, channels=[1], averagemode="rms")[1], rms)
    with pytest.raises(ValueError, match="averagemode"):
        plotter(study, alleeg, channels=[1], averagemode="median")

    study, alleeg = std_precomp(study, alleeg, "components", ersp="on", itc="on", allcomps="on", erspparams=_SMALL_GRID)
    for mode in ("rms", "ave"):
        components, image = plotted(study, clusters=1, averagemode=mode)
        np.testing.assert_allclose(image, np.mean(components, axis=-1))


@pytest.mark.parametrize("datatype", ["ersp", "itc"])
@pytest.mark.parametrize("mode", ["rms", "ave"])
@pytest.mark.parametrize("nchan", [1, 2])
def test_matlab_std_tfimage_matches_study_plot(eeglab_matlab_engine, datatype, mode, nchan):
    reference, times, freqs = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_tfimage", str(_SAMPLE_EPOCHS), datatype, mode, nchan, nargout=3
    )
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    subjects = []
    for index in range(3):
        start = 20 * index + 1
        subject = pop_select(eeg, trial=list(range(start, start + 20)))
        subject.update(setname=f"Set {index + 1}", subject=f"S{index + 1}")
        subjects.append(subject)
    study, alleeg = pop_study(None, subjects, name="tf")
    study = std_makedesign(study, alleeg, 1, variable1="subject", values1=[["S1", "S2", "S3"]])
    channels = list(range(1, nchan + 1))
    params = {"cycles": [3, 0.8], "nfreqs": 8.0, "ntimesout": 20.0}
    study, alleeg = std_precomp(study, alleeg, channels, ersp="on", itc="on", erspparams=params)
    plotter = std_erspplot if datatype == "ersp" else std_itcplot
    _, cells, actual_times, actual_freqs, figure = plotter(
        study, alleeg, channels=channels, averagemode=mode, averagechan="on" if nchan > 1 else "off"
    )
    image = figure.axes[0].collections[0].get_array()
    plt.close(figure)
    assert cells[0].shape[-1] == 3
    np.testing.assert_allclose(actual_times, np.ravel(times), rtol=1e-12)
    np.testing.assert_allclose(actual_freqs, np.ravel(freqs), rtol=1e-12)
    np.testing.assert_allclose(image, reference, rtol=0, atol=1e-4 if datatype == "ersp" else 1e-5)


def test_significance_outline_follows_the_plotted_rows():
    times = np.linspace(-200.0, 600.0, 5)
    freqs = np.geomspace(3.0, 100.0, 4)
    mask = np.zeros((freqs.size, times.size), dtype=bool)
    mask[1] = True
    cells = [[np.zeros((freqs.size, times.size, 2))], [np.ones((freqs.size, times.size, 2))]]
    grouped = GroupedMeasure(cells, ["standard", "target"], ["All"], [[["S01", "S02"]], [["S01", "S02"]]])
    statistics = StudyStatistics([], [], [], [mask], [], [], 0.05, "param", "none")

    figure = _plot_grouped_images(
        grouped, "ersp", times, freqs, statistics, title="Fp1", caxis=None, plotsubjects=False, averagemode="rms"
    )
    mesh, outline = figure.axes[0].collections[:2]
    row_edges = np.asarray(mesh.get_coordinates())[:, 0, 1]
    outline_freqs = np.unique(np.concatenate([path.vertices[:, 1] for path in outline.get_paths()]))
    np.testing.assert_allclose(outline_freqs, row_edges[1:3])
    assert row_edges[2] < 20.0
    plt.close(figure)


def test_significance_outline_follows_the_plotted_columns():
    times = np.array([-200.0, 0.0, 0.0, 200.0, 400.0])
    freqs = np.geomspace(3.0, 100.0, 4)
    mask = np.zeros((freqs.size, times.size), dtype=bool)
    mask[:, 3] = True
    cells = [[np.zeros((freqs.size, times.size, 2))], [np.ones((freqs.size, times.size, 2))]]
    grouped = GroupedMeasure(cells, ["standard", "target"], ["All"], [[["S01", "S02"]], [["S01", "S02"]]])
    statistics = StudyStatistics([], [], [], [mask], [], [], 0.05, "param", "none")

    figure = _plot_grouped_images(
        grouped, "ersp", times, freqs, statistics, title="Fp1", caxis=None, plotsubjects=False, averagemode="rms"
    )
    mesh, outline = figure.axes[0].collections[:2]
    assert mesh.get_array().shape == (freqs.size, 4)
    outline_times = np.unique(np.concatenate([path.vertices[:, 0] for path in outline.get_paths()]))
    np.testing.assert_allclose(outline_times, [100.0, 300.0])
    plt.close(figure)


@pytest.mark.parametrize(("chanorcomp", "ending"), [("channels", "...'"), ("components", "...")])
def test_precomp_heading_is_cut_after_80_characters(chanorcomp, ending):
    """pop_precomp.m lines 89 and 99."""
    study, datasets = _study_pair()
    study["name"] = "N" * 80
    heading = pop_precomp_dialog_spec(study, datasets, chanorcomp).controls[0].string

    assert heading == f"Pre-compute {chanorcomp[:-1]} measures for STUDY '{'N' * 80}"[:80] + ending


def test_channel_dialog_second_row_plots_second_channel():
    study, datasets = _study_pair()
    study, datasets = std_precomp(study, datasets, "channels", erp="on")
    study["design"][0]["cases"]["value"] = ["S02"]
    renderer = _chanplot_button_renderer("plot_chan_erp", values={"chan_list": [2]})
    study, command, figure = pop_chanplot(study, datasets, gui=True, renderer=renderer, plot="off", return_com=True)
    subject_list = next(control for control in renderer.spec.controls if control.tag == "chan_onechan")
    assert subject_list.string == "All subjects|S02 Ch1"
    assert study["etc"]["last_chanplot"]["channels"] == [2]
    assert "channels=[2]" in command
    plt.close(figure)


@pytest.mark.parametrize(
    ("cases", "listed"),
    [
        ({"label": "subject", "value": np.array(["S02", "S01"], dtype=object)}, "All subjects|S02 Ch1|S01 Ch1"),
        ({"label": "subject", "value": np.empty((0, 0), dtype=object)}, "All subjects|S01 Ch1|S02 Ch1"),
        (np.empty((0, 0)), "All subjects|S01 Ch1|S02 Ch1"),
    ],
)
def test_channel_dialog_subjects_accept_design_cases_as_loaded_from_matlab(cases, listed):
    study, datasets = _study_pair()
    study["design"][0]["cases"] = cases
    spec = pop_chanplot_dialog_spec(study, datasets)
    assert next(control for control in spec.controls if control.tag == "chan_onechan").string == listed


@pytest.mark.gui
def test_channel_dialog_subset_changrp_spectra_uses_group_channel(qt_dialogs):
    study, datasets = _study_pair()
    study, datasets = std_precomp(study, datasets, ["Ch3"], spec="on")

    class Inspect:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec)
            assert [widgets["chan_list"].item(i).text() for i in range(widgets["chan_list"].count())] == ["All Ch3"]
            widgets["plot_chan_spectra"].click()
            return {"chan_list": [1]}

    study, command, figure = pop_chanplot(study, datasets, gui=True, renderer=Inspect(), plot="off", return_com=True)
    assert study["etc"]["last_chanplot"]["channels"] == [3]
    assert "measure='spec'" in command
    plt.close(figure)


@pytest.mark.gui
def test_channel_dialog_select_all_and_spectra_action(qt_dialogs):
    study, datasets = _study_pair()
    study, datasets = std_precomp(study, datasets, "channels", spec="on")

    class DriveDialog:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec, initial_values=initial_values)
            assert not widgets["plot_chan_erp"].isEnabled()
            assert widgets["plot_chan_spectra"].isEnabled()
            assert [widgets["chan_onechan"].item(i).text() for i in range(widgets["chan_onechan"].count())] == [
                "All subjects",
                "S01 Ch1",
                "S02 Ch1",
            ]
            assert widgets["stats"].text() == "STATS\nparams"
            ersp, itc, params = (widgets[tag].geometry() for tag in ("plot_chan_ersp", "plot_chan_itc", "ersp_params"))
            # 'vertexpand' 2.15 of pop_chanplot.m line 228: 2.15 rows high, down to the ITC row
            assert abs(params.top() - ersp.top()) <= 1
            assert abs(params.height() - 2.15 * ersp.height()) <= 1
            assert params.bottom() >= itc.bottom() - 1
            assert widgets["design"].font().bold()
            widgets["chan_list"].item(1).setSelected(True)
            assert [widgets["chan_onechan"].item(i).text() for i in range(widgets["chan_onechan"].count())] == [
                "All subjects",
                "S01",
                "S02",
            ]
            widgets["select_all_channels"].click()
            assert qt_dialogs.qt._read_widget(widgets["chan_list"]) == [1, 2, 3]
            assert [widgets["chan_onechan"].item(i).text() for i in range(widgets["chan_onechan"].count())] == [
                "All subjects",
                "S01 All",
                "S02 All",
            ]
            assert qt_dialogs.qt._read_widget(widgets["chan_onechan"]) == [1]
            widgets["plot_chan_spectra"].click()
            return {tag: qt_dialogs.qt._read_widget(widget) for tag, widget in widgets.items()}

    study, command, figure = pop_chanplot(
        study, datasets, gui=True, renderer=DriveDialog(), plot="off", return_com=True
    )

    assert study["etc"]["last_chanplot"] == {"measure": "spec", "mode": "channels", "channels": [1, 2, 3]}
    assert "measure='spec'" in command
    assert "channels=[1, 2, 3]" in command
    plt.close(figure)


@pytest.mark.gui
def test_channel_dialog_plots_while_open_and_records_each_command(qt_dialogs):
    study, datasets = _study_pair()
    study, datasets = std_precomp(study, datasets, "channels", spec="on")
    before = list(plt.get_fignums())
    created_fignums: list[int] = []

    class PlotTwice:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec, initial_values=initial_values)
            widgets["plot_chan_spectra"].click()
            after_first = [num for num in plt.get_fignums() if num not in before]
            assert len(after_first) == 1
            widgets["chan_list"].clearSelection()
            widgets["chan_list"].item(1).setSelected(True)
            widgets["plot_chan_spectra"].click()
            after_second = [num for num in plt.get_fignums() if num not in before]
            assert len(after_second) == 2
            created_fignums.extend(after_second)
            return {tag: qt_dialogs.qt._read_widget(widget) for tag, widget in widgets.items()}

    try:
        study, command, figure = pop_chanplot(study, datasets, gui=True, renderer=PlotTwice(), return_com=True)
        lines = command.splitlines()
        assert len(lines) == 2
        assert "channels=[1]" in lines[0]
        assert "channels=[2]" in lines[1]
        assert all("measure='spec'" in line for line in lines)
        assert study["etc"]["last_chanplot"]["channels"] == [2]
        assert figure.number == created_fignums[1]
    finally:
        for num in list(plt.get_fignums()):
            if num not in before:
                plt.close(num)


def test_channel_dialog_ok_without_plot_and_cancel_after_plot():
    study, datasets = _study_pair()
    study, datasets = std_precomp(study, datasets, "channels", spec="on")
    before = set(plt.get_fignums())

    returned_study, command, figure = pop_chanplot(
        study, datasets, gui=True, renderer=_chanplot_button_renderer(), return_com=True
    )
    assert returned_study is study
    assert command == ""
    assert figure is None
    assert set(plt.get_fignums()) == before

    try:
        returned_study, command, figure = pop_chanplot(
            study,
            datasets,
            gui=True,
            renderer=_chanplot_button_renderer("plot_chan_spectra", cancel=True),
            return_com=True,
        )
        assert returned_study is study
        assert command == ""
        assert figure is None
        assert len(set(plt.get_fignums()) - before) == 1
    finally:
        for num in set(plt.get_fignums()) - before:
            plt.close(num)


@pytest.mark.parametrize(
    ("conditions", "group", "subject", "topotime", "expected"),
    [
        (["A"], None, None, [100, 200], ["ERP - A, 100-200ms"]),
        (["A", "B"], None, None, [100, 200], ["ERP - A, 100-200ms", "ERP - B, 100-200ms"]),
        (["A"], "All groups", None, 100, ["ERP - All groups, A, 100ms"]),
        (["A"], None, None, [125.0, 125.0], ["ERP - A, 125ms"]),
        (["A"], None, "S1", [100, 200], ["S1 ERP, A, 100-200ms"]),
        (["A"], None, None, [33.33333, 66.66667], ["ERP - A, 33.3333-66.6667ms"]),
        (["A"], None, None, [0.12345678, 100.5], ["ERP - A, 0.12346-100.5ms"]),
    ],
)
def test_std_erpplot_topography_draws_maps_of_a_loaded_dataset(conditions, group, subject, topotime, expected):
    eeg = _memory_sample(_SAMPLE_EPOCHS)
    datasets = [dict(eeg, subject="S1", condition=condition, group=group or "") for condition in conditions]
    study, alleeg = pop_study(None, datasets, name="Sample study")
    second_factor = {"variable2": "group", "values2": [group]} if group else {}
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=conditions, **second_factor)
    study, alleeg = std_precomp(study, alleeg, "channels", erp="on")
    labels = [channel["labels"] for channel in alleeg[0]["chanlocs"]]
    options = {"channels": labels, "topotime": topotime, "subject": subject}
    _, data, times, figure = std_erpplot(study, alleeg, **options)
    *maps, bar = figure.axes
    assert maps[0].images[0].colorbar.ax is bar
    titles = [axis.get_title() for axis in maps]
    plt.close(figure)
    _, unplotted, unplotted_times, _ = std_erpplot(study, alleeg, **options, noplot="on")
    np.testing.assert_array_equal(data, unplotted)
    np.testing.assert_array_equal(times, unplotted_times)
    assert figure.eegprep_plot_metadata["groups"] == ["All groups"]
    assert titles == expected


def _sample_topography_study(*, constant=False):
    first = _memory_sample(_SAMPLE_EPOCHS)
    first.update(subject="S1", condition="A")
    if constant:
        first["data"].fill(0)
    second = deepcopy(first)
    second.update(condition="B", data=3 * first["data"], icaact=[])
    study, alleeg = pop_study(None, [first, second], name="Sample study")
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["A", "B"])
    study, alleeg = std_precomp(study, alleeg, "channels", erp="on")
    return study, alleeg, [channel["labels"] for channel in alleeg[0]["chanlocs"]]


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"topoplotopt": {"maplimits": [-1, 1], "colorbar": "on", "colormap": "viridis"}},
        {"caxis": [-7, 14]},
        {"ylim": [-7, 14]},
        {"caxis": [-7, 14], "ylim": [-1, 1]},
    ],
)
def test_std_erpplot_topography_shares_channel_limits(options):
    study, alleeg, labels = _sample_topography_study()
    window = [101.5625, 203.125]
    _, cells, times, figure = std_erpplot(study, alleeg, channels=labels, topotime=window, **options)
    try:
        mask = (times >= window[0]) & (times <= window[1])
        means = [cell[mask].mean(axis=(0, 2)) for cell in cells]
        limits = [-7, 14] if "caxis" in options or "ylim" in options else [np.min(means), np.max(means)]
        for axis in figure.axes[:2]:
            np.testing.assert_array_equal(axis.images[0].get_clim(), limits)
        first, second, bar = figure.axes
        assert first.images[0].colorbar.ax is bar
        assert first.images[0].colorbar.cmap == second.images[0].get_cmap()
        np.testing.assert_array_equal(bar.get_ylim(), limits)
        np.testing.assert_allclose(bar.get_yticks(), np.linspace(*limits, 5))
    finally:
        plt.close(figure)


@pytest.mark.parametrize("options", [{"colorbar": "off"}, {"style": "blank"}])
def test_std_erpplot_topography_omits_colorbar(options):
    study, alleeg, labels = _sample_topography_study()
    *_, figure = std_erpplot(study, alleeg, channels=labels, topotime=[100, 200], topoplotopt=options)
    try:
        assert len(figure.axes) == 2
    finally:
        plt.close(figure)


def test_topography_rejects_color_limits_that_do_not_increase():
    study, alleeg, labels = _sample_topography_study()
    study, alleeg = std_precomp(study, alleeg, "channels", spec="on", ersp="on", itc="on", erspparams=_SMALL_GRID)
    window = {"topotime": [100, 200]}
    grid = {"topotime": 500, "topofreq": 8}
    cases = [
        (std_erpplot, {**window, "caxis": [14, -7]}),
        (std_erpplot, {**window, "caxis": [5, 5]}),
        (std_erpplot, {**window, "caxis": 5}),
        (std_erpplot, {**window, "caxis": [-1, 0, 1]}),
        (std_erpplot, {**window, "caxis": [np.nan, 5]}),
        (std_erpplot, {**window, "caxis": [-np.inf, 5]}),
        (std_specplot, {"topofreq": 10, "ylim": [5, 5]}),
        (std_erspplot, {**grid, "ersplim": [3, -3]}),
        (std_itcplot, {**grid, "caxis": [0.5, -0.5]}),
    ]
    before = plt.get_fignums()
    for plot, options in cases:
        with pytest.raises(ValueError, match="two finite increasing values"):
            plot(study, alleeg, channels=labels, **options)
    assert plt.get_fignums() == before


def test_std_erpplot_topography_constant_maps_match_colorbar():
    study, alleeg, labels = _sample_topography_study(constant=True)
    *_, figure = std_erpplot(study, alleeg, channels=labels, topotime=[100, 200])
    try:
        first, second, bar = figure.axes
        assert first.images[0].get_clim() == second.images[0].get_clim() == bar.get_ylim()
        assert bar.get_ylim()[0] < 0 < bar.get_ylim()[1]
    finally:
        plt.close(figure)


@pytest.mark.parametrize(
    ("options", "limits"),
    [
        ({"caxis": [-0.5, 0.5]}, (-0.5, 0.5)),
        ({"itclim": [0, 0.5]}, (-0.5, 0.5)),
        ({"itclim": 0.5}, (-0.5, 0.5)),
        ({"itclim": [0, 0.5], "caxis": [-0.2, 0.3]}, (-0.2, 0.3)),
    ],
)
def test_std_itcplot_topography_and_time_frequency_limits(options, limits):
    study, alleeg, labels = _sample_topography_study()
    study, alleeg = std_precomp(study, alleeg, "channels", itc="on", erspparams=_SMALL_GRID)
    *_, figure = std_itcplot(study, alleeg, channels=labels, topotime=500, topofreq=8, **options)
    try:
        first, second, bar = figure.axes
        for axis in (first, second):
            assert axis.images[0].get_clim() == limits
        np.testing.assert_array_equal(bar.get_ylim(), limits)
        np.testing.assert_array_equal(bar.get_yticks(), np.linspace(*limits, 5))
    finally:
        plt.close(figure)

    *_, figure = std_itcplot(study, alleeg, channels=[labels[0]], **options)
    try:
        panels = [axis for axis in figure.axes if axis.get_ylabel() == "Frequency (Hz)"]
        assert len(panels) == 2
        for axis in panels:
            assert axis.collections[0].get_clim() == limits
    finally:
        plt.close(figure)


_SINGLETON_GRID = {"cycles": 0, "nfreqs": 8, "ntimesout": 20}


def _singleton_study(split_at=1, folder=None, eeg=None):
    if eeg is None:
        eeg = _memory_sample(_SAMPLE_EPOCHS)
    datasets = []
    epochs = (range(1, split_at + 1), range(split_at + 1, 14)) if split_at else (range(1, 14),)
    for k, trials in enumerate(epochs, start=1):
        part = pop_select(eeg, trial=list(trials))
        part.update(subject="S01", session=1, run=k, condition=f"c{k}", filename=f"c{k}.set")
        if folder is None:
            part.update(filepath="", filename="", xmin=eeg["xmin"], xmax=eeg["xmax"], times=eeg["times"])
        else:
            path = str(folder / part["filename"])
            pop_saveset(part, path)
            part = pop_loadset(path)
        datasets.append(part)
    study, alleeg = pop_study(None, datasets, name="Singleton")
    levels = [["c1", "c2"]] if split_at else ["c1"]
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=levels)
    return study, alleeg


def _prepare_double_ica(datasets):
    # Single precision ICA can round differently for one epoch and a full recording.
    for eeg in datasets:
        eeg.update(data=eeg["data"].astype(float), icaact=[])


@pytest.mark.parametrize("measures", [("ersp",), ("itc",), ("ersp", "itc")])
@pytest.mark.parametrize("savetrials", ["on", "off"])
def test_component_singleton_matches_whole(tmp_path, double_precision, measures, savetrials):
    options = {name: "on" for name in measures}
    options.update(savetrials=savetrials, erspparams=_SINGLETON_GRID)
    study, datasets = _singleton_study(folder=tmp_path)
    _prepare_double_ica(datasets)
    limits = [(e["xmin"], e["xmax"]) for e in datasets]
    result = std_precomp(study, datasets, "components", **options)
    assert [(e["xmin"], e["xmax"]) for e in result[1]] == limits
    whole_study, unsplit = _singleton_study(split_at=None)
    _prepare_double_ica(unsplit)
    whole = std_precomp(whole_study, unsplit, "components", **options)
    cache = result[0]["cluster"][0]
    for name in measures:
        plotter = std_erspplot if name == "ersp" else std_itcplot
        _, cells, times, freqs, _ = plotter(*result, clusters=1, noplot="on")
        _, control, t, f, _ = plotter(*whole, clusters=1, noplot="on")
        np.testing.assert_array_equal(times, t)
        np.testing.assert_array_equal(freqs, f)
        assert len(cells) == 1 and cells[0].shape == (8, 20, 32)
        assert np.isfinite(cells[0]).all()
        np.testing.assert_allclose(cells[0], control[0], rtol=0, atol=1e-10)
        assert np.shape(cache[name + "data"]) == (2, 32, 8, 20)
        if savetrials == "on":
            blocks = [block[0] for block in cache[name + "datatrials"]]
            assert np.concatenate(blocks, axis=-1).shape == (8, 20, 13)
        else:
            assert name + "datatrials" not in cache


@pytest.mark.parametrize("savetrials", ["on", "off"])
def test_component_itc_preserves_missing_bins_across_datasets(savetrials):
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    eeg["data"][:, 245, 0] = np.nan
    eeg["icaact"] = []
    params = {**_SINGLETON_GRID, "freqs": [4, 64]}
    cells = []
    for split_at in (None, 5):
        study, datasets = _singleton_study(split_at=split_at, eeg=eeg)
        result = std_precomp(study, datasets, "components", itc="on", savetrials=savetrials, erspparams=params)
        cells.append(std_itcplot(*result, clusters=1, noplot="on")[1][0])
    assert np.isnan(cells[0]).sum() == 1024
    np.testing.assert_allclose(cells[1], cells[0], rtol=0, atol=1e-10)


def test_component_itc_missing_sample_only_affects_selected_trials():
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    eeg["data"][:, 245, 0] = np.nan
    eeg["icaact"] = []
    study, datasets = _singleton_study(split_at=5, eeg=eeg)
    for info, dataset, indices in zip(study["datasetinfo"], datasets, (range(1, 6), range(6, 14)), strict=True):
        info["trialinfo"] = dataset["trialinfo"] = [{"parity": i % 2} for i in indices]
    study = std_makedesign(study, datasets, 1, variable1="parity", values1=[1, 0])
    params = {**_SINGLETON_GRID, "freqs": [4, 64]}
    result = std_precomp(study, datasets, "components", itc="on", savetrials="on", erspparams=params)
    odd, even = std_itcplot(*result, clusters=1, noplot="on")[1]
    assert np.isnan(odd).sum() == 1024
    assert np.isfinite(even).all()


@pytest.mark.parametrize("case", ["reverse", "lone", "subject", "session", "ica", "selection", "srate", "pnts", "xmin"])
def test_component_singleton_validation(case):
    study, datasets = _singleton_study()
    message = "ERSP can only be computed"
    if case == "lone":
        datasets.pop()
    elif case == "reverse":
        datasets.reverse()
        message = "Trying to concatenate"
    elif case in ("subject", "session"):
        study["datasetinfo"][1][case] = "S02" if case == "subject" else 2
    elif case == "ica":
        datasets[1]["icaweights"] = -datasets[1]["icaweights"]
        message = "ICA"
    elif case == "selection":
        study["datasetinfo"][1]["comps"] = [1]
        message = "selected components"
    else:
        datasets[0][case] += 1
        message = "epoch limits" if case == "xmin" else "Trying to concatenate"
    spec = pop_precomp_dialog_spec(study, datasets, "components")
    with pytest.raises(ValueError, match=message):
        spec.validate(_precomp_values(spec, itc_on=True))
    with pytest.raises(ValueError, match=message):
        std_precomp(study, datasets, "components", ersp="on", erspparams=_SINGLETON_GRID)


def test_component_singleton_dialog_and_retained_measures():
    study, datasets = _singleton_study()
    study["datasetinfo"][1]["comps"] = [1]
    spec = pop_precomp_dialog_spec(study, datasets, "components")
    values = _precomp_values(
        spec, component_rv_on=False, itc_on=True, ersp_params="'cycles', 0, 'nfreqs', 8, 'ntimesout', 20"
    )
    spec.validate(values)
    with pytest.raises(ValueError, match="cannot compute ERPs"):
        spec.validate({**values, "erp_on": True})
    study, datasets = pop_precomp(study, datasets, "components", gui=True, renderer=_Renderer(values))
    study, datasets = std_precomp(study, datasets, "components", ersp="on", allcomps="on", erspparams=_SINGLETON_GRID)
    parent = std_itcplot(study, datasets, clusters=1, noplot="on")[1][0]
    study["cluster"].append({"name": "Child", "sets": [[1, 1], [2, 2]], "comps": [3, 1], "child": []})
    child = std_itcplot(study, datasets, clusters=2, noplot="on")[1][0]
    np.testing.assert_array_equal(child, parent[..., [2, 0]])
    with pytest.raises(ValueError, match="selected components"):
        std_precomp(study, datasets, "components", itc="on", allcomps="off", recompute="off")
    del study["cluster"][0]["itcangle"]
    with pytest.raises(ValueError, match="recompute"):
        std_itcplot(study, datasets, clusters=1, noplot="on")


# R2025b, EEGLAB 7620314bc, 4 to 64 Hz. Maximum absolute (relative) differences:
# ERSP 2.59e-6 dB (8.16e-4), ITC 3.29e-8 (5.75e-7).
def test_matlab_component_singleton(eeglab_matlab_engine, eeglab_options_directory, double_precision):
    call_matlab(eeglab_matlab_engine, "pop_editoptions", option_single=0.0, nargout=0)
    ersp, itc, times, freqs = call_matlab(
        eeglab_matlab_engine,
        "eegprep_test_std_precomp_singleton",
        str(_SAMPLE_EPOCHS),
        "forward",
        "components",
        freqs=np.array([[4.0, 64.0]]),
        nargout=4,
    )
    params = {**_SINGLETON_GRID, "freqs": [4, 64]}
    study, datasets = _singleton_study()
    _prepare_double_ica(datasets)
    result = std_precomp(study, datasets, "components", ersp="on", itc="on", savetrials="on", erspparams=params)
    for plotter, expected, atol in ((std_erspplot, ersp, 1e-5), (std_itcplot, itc, 1e-6)):
        _, cells, t, f, _ = plotter(*result, clusters=1, noplot="on")
        np.testing.assert_array_equal(t, times.ravel())
        np.testing.assert_array_equal(f, freqs.ravel())
        np.testing.assert_allclose(cells[0], expected, rtol=0, atol=atol)


@pytest.mark.parametrize("boundary", ["subject", "session", "ica", None])
def test_component_singleton_pooling_boundaries(boundary):
    study, datasets = _singleton_study()
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    for dataset, indices in zip(datasets, (range(1, 6), range(6, 14)), strict=True):
        part = pop_select(eeg, trial=list(indices))
        dataset.update(data=part["data"], trials=part["trials"], icaact=[])
    if boundary == "ica":
        datasets[1]["icaweights"] = -datasets[1]["icaweights"]
    elif boundary:
        study["datasetinfo"][1][boundary] = "S02" if boundary == "subject" else 2
        study["design"][0]["cases"]["value"] = ["S01", "S02"]
    result = std_precomp(study, datasets, "components", itc="on", erspparams=_SINGLETON_GRID)
    actual = std_itcplot(*result, clusters=1, noplot="on")[1][0]
    assert actual.shape == (8, 20, 64 if boundary else 32)


_EXCHANGE = Path("measure_exchange")
_EXCHANGE_OPTIONS = dict(erp="on", spec="on", ersp="on", itc="on", erpim="on", erspparams=_SMALL_GRID)


def _saved_sample(folder, subject="S01"):
    folder.mkdir(exist_ok=True)
    for source in (_SAMPLE_EPOCHS, _SAMPLE_EPOCHS.with_suffix(".fdt")):
        shutil.copyfile(source, folder / source.name)
    eeg = pop_loadset(str(folder / _SAMPLE_EPOCHS.name))
    eeg.update(subject=subject)
    return eeg


def test_measure_files_reuse_and_baseline(tmp_path):
    first = _saved_sample(tmp_path / "one")
    second = _saved_sample(tmp_path / "two", "S02")
    study, datasets = pop_study(None, [first, second], name="exchange")
    study, datasets = std_precomp(study, datasets, ["FPz"], erp="on", spec="on")
    erp = tmp_path / "one/S01.daterp"
    spec = tmp_path / "one/S01.datspec"
    assert loadmat(erp)["chan1"].shape == (384, 80)
    assert "erpdatatrials" not in study["changrp"][0]
    pop_savestudy(study, datasets, filename=tmp_path / "sample.study")
    old = erp.stat().st_mtime_ns
    (tmp_path / "two/S02.daterp").unlink()
    loaded, datasets = pop_loadstudy(tmp_path / "sample.study")
    calls = []
    previous = sys.getprofile()
    try:
        sys.setprofile(lambda frame, event, arg: calls.append(frame.f_code.co_name) if event == "call" else None)
        reused, _ = std_precomp(loaded, datasets, ["FPz"], erp="on", spec="on")
    finally:
        sys.setprofile(previous)
    assert calls.count("_channel_erp") == 1 and "_single_trial_spectra" not in calls
    assert erp.stat().st_mtime_ns == old
    assert (tmp_path / "two/S02.daterp").is_file()
    options = dict(erp="on", erpparams={"rmbase": [-200, 0]})
    corrected, _ = std_precomp(reused, datasets, ["FPz"], **options)
    changed = erp.stat().st_mtime_ns
    forced, _ = std_precomp(reused, datasets, ["FPz"], recompute="on", **options)
    assert old < changed < erp.stat().st_mtime_ns
    assert spec.is_file()
    np.testing.assert_array_equal(corrected["changrp"][0]["erpdata"], forced["changrp"][0]["erpdata"])
    assert not np.allclose(reused["changrp"][0]["erpdata"], corrected["changrp"][0]["erpdata"])


@pytest.mark.parametrize("sessions", [("pre", "post"), (101, 201)])
def test_measure_files_long_sessions(tmp_path, sessions):
    datasets = []
    for i, session in enumerate(sessions):
        eeg = _saved_sample(tmp_path)
        eeg.update(session=session, filename=f"run{i}.set")
        eeg["data"] *= i + 1
        pop_saveset(eeg, str(tmp_path / eeg["filename"]))
        datasets.append(eeg)
    study, datasets = pop_study(None, datasets, name="sessions")
    cached, _ = std_precomp(study, datasets, ["F3"], erp="on")
    for session in sessions:
        assert (tmp_path / f"S01_ses-{session}.daterp").is_file()
    _, [values], _, _ = std_readdata(study, datasets, channels=["F3"])
    np.testing.assert_array_equal(values, cached["changrp"][0]["erpdata"])


def test_measure_files_average_peak_memory(tmp_path):
    datasets = [_saved_sample(tmp_path / str(i), f"S{i:02d}") for i in range(4)]
    peaks = []
    for count in (1, 4):
        study, data = pop_study(None, datasets[:count], name="memory")
        row = []
        for operation in (std_precomp, std_readdata):
            tracemalloc.start()
            try:
                if operation is std_precomp:
                    operation(study, data, ["FPz", "F3"], ersp="on", recompute="on")
                else:
                    operation(study, data, channels=["FPz", "F3"], datatype="ersp")
                row.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
        peaks.append(row)
    # Three more subjects need room for averages, not three more complex trial arrays.
    trials = std_readfile(tmp_path / "0" / "S00.dattimef", ["chan1", "chan2"])
    size = sum(value.nbytes for value in trials.values())
    for first, multiple in zip(*peaks, strict=True):
        assert multiple - first < 2 * size


def test_measure_files_pooled_interleaved(tmp_path):
    datasets = []
    for i, (name, session) in enumerate([("B", 1), ("A", 1), ("B", 1), ("B", 2)]):
        eeg = _memory_sample(_SAMPLE_EPOCHS)
        eeg.update(subject=name, session=session, run=i + 1, filename=f"run{i}.set", filepath=str(tmp_path))
        if i == 2:
            eeg["data"] *= 2
        pop_saveset(eeg, str(tmp_path / eeg["filename"]))
        datasets.append(eeg)
    study, datasets = pop_study(None, datasets, name="runs")
    study, _ = std_precomp(study, datasets, ["FPz"], erp="on", spec="on")
    payload = loadmat(tmp_path / "B_ses-01.daterp", simplify_cells=True)
    assert [row["index"] for row in payload["trialinfo"]] == [1] * 80 + [3] * 80
    assert payload["chan1"].shape == (384, 160)
    assert (tmp_path / "B_ses-02.daterp").is_file()
    order = [2, 1, 0, 3]
    new, data = pop_study(None, [datasets[i] for i in order], name="reordered")
    _, [values], _, _ = std_readdata(new, data, channels=["FPz"])
    np.testing.assert_allclose(values, np.asarray(study["changrp"][0]["erpdata"])[order])
    new, data = pop_study(None, [datasets[2], datasets[3]], name="remaining")
    new, data = std_precomp(new, data, ["FPz"], erp="on", recompute="on")
    _, [values], _, _ = std_readdata(new, data, channels=["FPz"], datatype="spec")
    np.testing.assert_allclose(values, study["changrp"][0]["specdata"][2:])
    duplicate, data = pop_study(None, [datasets[2], datasets[2]], name="duplicate")
    with pytest.raises(ValueError):
        std_readdata(duplicate, data, channels=["FPz"])


@pytest.mark.parametrize("version", ["v6", "v73"])
@pytest.mark.filterwarnings("error:Mean of empty slice")
def test_measure_files_roundtrip(tmp_path, version):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="exchange")
    study["datasetinfo"][0]["comps"] = [1, 3]
    previous = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = int(version == "v6")
        study, datasets = std_precomp(study, datasets, ["FPz", "F3"], **_EXCHANGE_OPTIONS)
        study, datasets = std_precomp(study, datasets, "components", scalp="on", **_EXCHANGE_OPTIONS)
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous
    assert h5py.is_hdf5(tmp_path / "S01.dattimef") == (version == "v73")
    for suffix in ("erp", "spec", "timef", "erpim"):
        meta = std_readfile(tmp_path / f"S01.dat{suffix}", ["chanorder", "labels"])
        assert np.asarray(meta["chanorder"]).item() == 1
        assert list(meta["labels"]) == ["FPz", "F3"]
        assert not std_readfile(tmp_path / f"S01.ica{suffix}", ["chanorder"])
    assert (tmp_path / _SAMPLE_EPOCHS.with_suffix(".icatopo").name).exists()
    pop_savestudy(study, datasets, filename=tmp_path / "saved.study")
    moved = tmp_path / "moved"
    moved.mkdir()
    for item in tmp_path.iterdir():
        if item.is_file():
            item.rename(moved / item.name)
    reopened, data = pop_loadstudy(moved / "saved.study")
    assert "erpdata" not in reopened["changrp"][0]
    for target in (dict(channels=["F3"]), dict(clusters=1, components=[3])):
        for measure in ("erp", "spec", "erpim", "ersp", "itc"):
            _, [expected], x, y = std_readdata(study, datasets, datatype=measure, **target)
            _, [actual], u, v = std_readdata(reopened, data, datatype=measure, **target)
            np.testing.assert_array_equal(u, x)
            np.testing.assert_array_equal(v, y)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    restored, [maps], _ = std_readtopo(reopened, data, clusters=1, components=[3])
    np.testing.assert_allclose(maps[0, 0], eeg["icawinv"][:, 2])
    record = _cluster_maps(restored, data, 1)
    assert record["grid_shape"] == (67, 67)
    np.testing.assert_array_equal(np.isnan(record["centroid"]), np.isnan(record["maps"]).all(axis=0))


@pytest.mark.parametrize("v6", [0, 1])
def test_measure_files_saved_grid_polarity(tmp_path, v6):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="scalp")
    study["datasetinfo"][0]["comps"] = [1, 3]
    study, datasets = std_precomp(study, datasets, "components", scalp="on")
    pop_savestudy(study, datasets, filename=tmp_path / "maps.study")
    path = tmp_path / _SAMPLE_EPOCHS.with_suffix(".icatopo").name
    payload = std_readfile(path)
    first = payload["comp1_grid"]
    # Only the saved grid is inverted. Interpolating the original electrodes would hide it.
    payload["comp3_grid"] = -0.5 * first
    previous = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = v6
        std_savedat(path, payload)
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous
    assert h5py.is_hdf5(path) == (not v6)
    reopened, datasets = pop_loadstudy(tmp_path / "maps.study")
    restored, [raw], _ = std_readtopo(reopened, datasets, clusters=1)
    np.testing.assert_array_equal(raw[0, 1], datasets[0]["icawinv"][:, 2])
    restored["cluster"].append({"name": "Reversed", "sets": [[1, 1]], "comps": [3, 1]})
    record = _cluster_maps(restored, datasets, 2)
    np.testing.assert_array_equal(record["polarity"], [-1, 1])
    np.testing.assert_array_equal(record["maps"][0].reshape(first.shape), 0.5 * first)
    np.testing.assert_array_equal(record["centroid"].reshape(first.shape), 0.75 * first)


@pytest.mark.parametrize("v6", [0, 1])
def test_measure_files_complex_and_singletons(tmp_path, v6):

    path = tmp_path / "S.dattimef"
    data = np.array([[[1 + 2j, 3 - 4j]]], dtype=np.complex64)
    previous = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = v6
        assert _needs_v73({"chan1": np.broadcast_to(data, (2**27, 1, 2))})
        std_savedat(path, dict(chan1=data, chan2=data * 2))
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous
    record = std_readfile(path, ["chan1", "datafile", "date"])
    assert "chan2" not in record and record["date"]
    assert record["datafile"] == str(path.with_suffix(".set"))
    np.testing.assert_array_equal(record["chan1"], data, strict=True)


@pytest.mark.skipif(not (_EXCHANGE / "reference.mat").exists(), reason="Run eegprep_test_std_measure_files write first")
@pytest.mark.parametrize("version", ["v6", "v73"])
def test_measure_files_exchange(version):
    source = _EXCHANGE.resolve() / version
    reference = loadmat(_EXCHANGE / "reference.mat")
    study, datasets = pop_loadstudy(source / "exchange.study")
    for kind, target in (("chan", dict(channels=["FPz"])), ("comp", dict(clusters=1))):
        for name in ("erp", "spec", "erpim", "itc", "ersp"):
            key = kind + name
            loaded, [values], x, y = std_readdata(study, datasets, datatype=name, **target)
            np.testing.assert_array_equal(x, reference[key + "_axis"].ravel())
            if name in ("ersp", "itc"):
                np.testing.assert_array_equal(y, reference[key + "_freqs"].ravel())
            expected = reference[key].squeeze()
            actual = values[0] if kind == "chan" else np.moveaxis(values[0], 0, -1)
            error = np.max(np.abs(actual - expected))
            print(version, key, error, error / np.max(np.abs(expected)))
            steps = _COMPONENT_ERPIM_STEPS if key == "comperpim" else 1
            _assert_erpim_values(actual, expected, np.max(np.abs(expected)), steps)
            if name != "erpim":
                _, [trials], _, _ = std_readdata(study, datasets, datatype=name, singletrials="on", **target)
                expected = reference[key + "_trials"]
                actual = trials[0] if kind == "chan" else np.concatenate(trials[0], axis=-1)
                error = np.max(np.abs(actual - expected))
                print(version, key + "_trials", error, error / np.max(np.abs(expected)))
                np.testing.assert_allclose(
                    actual, expected, rtol=0, atol=np.spacing(np.float32(np.max(np.abs(expected))))
                )
    _, images, *_ = std_erspplot(study, datasets, channels=["FPz"], noplot="on")
    db = reference["chanersp_db"].squeeze()
    np.testing.assert_allclose(np.squeeze(images[0]), db, rtol=0, atol=1e-6 * np.max(np.abs(db)))
    _, [grids], grid_x, grid_y = std_readtopo(study, datasets, clusters=1, components=[3], grid=True)
    np.testing.assert_array_equal(grids[0, 0], reference["grid"])
    np.testing.assert_array_equal(grid_x, reference["x"].ravel())
    np.testing.assert_array_equal(grid_y, reference["y"].ravel())
    paths = {p: p.stat().st_mtime_ns for p in source.iterdir()}
    calls = set()
    previous = sys.getprofile()
    try:
        sys.setprofile(lambda frame, event, arg: calls.add(frame.f_code.co_name) if event == "call" else None)
        std_precomp(study, datasets, ["FPz", "F3"], **_EXCHANGE_OPTIONS)
        std_precomp(study, datasets, "components", scalp="on", **_EXCHANGE_OPTIONS)
    finally:
        sys.setprofile(previous)
    assert calls.isdisjoint({"_newtimef", "_channel_erp", "_single_trial_spectra", "topoplot"})
    assert paths == {p: p.stat().st_mtime_ns for p in source.iterdir()}
    output = source.parent / ("python_" + version)
    output.mkdir(exist_ok=True)
    for file in source.iterdir():
        if file.suffix in (".set", ".fdt"):
            shutil.copyfile(file, output / file.name)
    eeg = pop_loadset(str(output / "run.set"))
    study, datasets = pop_study(None, [eeg], name="exchange")
    # Use the same one-cell design as MATLAB, with no event list as a factor.
    study = std_makedesign(study, datasets, defaultdesign="forceoff")
    study["datasetinfo"][0]["comps"] = [1, 3]
    previous_version = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = int(version == "v6")
        study, datasets = std_precomp(study, datasets, ["FPz", "F3"], recompute="on", **_EXCHANGE_OPTIONS)
        study, datasets = std_precomp(study, datasets, "components", scalp="on", recompute="on", **_EXCHANGE_OPTIONS)
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous_version
    pop_savestudy(study, datasets, filename=output / "exchange.study")


@pytest.mark.skipif(not (_EXCHANGE / "reference.mat").exists(), reason="Run eegprep_test_std_measure_files write first")
def test_measure_files_default_target():
    study, datasets = pop_loadstudy(_EXCHANGE.resolve() / "v6/exchange.study")
    for plotter in (std_erpplot, std_erspplot, std_itcplot):
        _, explicit, *_ = plotter(study, datasets, channels=["FPz", "F3"], noplot="on")
        _, default, *_ = plotter(study, datasets, noplot="on")
        np.testing.assert_array_equal(np.squeeze(explicit[0])[..., 0], np.squeeze(default[0])[..., 0])
    spec = pop_chanplot_dialog_spec(study, datasets)
    controls = controls_by_tag(spec)
    assert all(controls["plot_chan_" + name].enabled for name in ("erp", "spectra", "erpimage", "ersp", "itc"))


@pytest.mark.skipif(not (_EXCHANGE / "reference.mat").exists(), reason="Run eegprep_test_std_measure_files write first")
def test_measure_files_plot():
    study, datasets = pop_loadstudy(_EXCHANGE.resolve() / "v6/exchange.study")
    _, fig = std_topoplot(study, datasets, clusters=1, mode="apart", figure="off")
    plt.close(fig)


def test_measure_files_recorded_timef(tmp_path):
    # EEGLAB 7620314 on R2025b, eegprep_test_std_measure_files write.
    eeg = _saved_sample(tmp_path)
    shutil.copyfile(Path(__file__).with_name("fixtures") / "S01.dattimef", tmp_path / "S01.dattimef")
    study, datasets = pop_study(None, [eeg], name="recorded")
    _, [power], times, freqs = std_readdata(study, datasets, channels=["FPz"], datatype="ersp")
    _, [itc], _, _ = std_readdata(study, datasets, channels=["FPz"], datatype="itc")
    assert power.shape == (1, len(freqs), len(times)) == (1, 4, 5)
    np.testing.assert_allclose(
        power[0, [0, 2, 3], [0, 2, 4]],
        np.array([398.00098, 11.071714, 6.6653204], dtype=np.float32),
        rtol=0,
        atol=np.spacing(np.float32(398)),
    )
    np.testing.assert_allclose(
        itc[0, [0, 2, 3], [0, 2, 4]],
        np.array([0.13336909, 0.21968353, 0.03511877], dtype=np.float32),
        rtol=0,
        atol=np.spacing(np.float32(0.28)),
    )
    _, [complex_trials], _, _ = std_readdata(study, datasets, channels=["F3"], datatype="itc", singletrials="on")
    np.testing.assert_array_equal(complex_trials[0], loadmat(tmp_path / "S01.dattimef")["chan3"])


@pytest.mark.skipif(
    not (_EXCHANGE / "runs/runs.study").exists(), reason="Run eegprep_test_std_measure_files write first"
)
def test_measure_files_matlab_runs():
    folder = _EXCHANGE.resolve() / "runs"
    study, datasets = pop_loadstudy(folder / "runs.study")
    _, [values], _, _ = std_readdata(study, datasets, channels=["FPz"], singletrials="on")
    assert values.shape == (4, 384, 80)
    for i, eeg in enumerate(datasets):
        np.testing.assert_array_equal(values[i], eeg["data"][0])
    np.testing.assert_array_equal(values[2], 2 * values[0])
    rows = std_readfile(folder / "B_ses-01.daterp", ["trialinfo"])["trialinfo"]
    assert [row["index"] for row in rows] == [1] * 80 + [3] * 80


def test_measure_files_timef_options_and_trials(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="timef")
    study, datasets = std_precomp(study, datasets, ["FPz"], itc="on", ersp="on", erspparams=_SMALL_GRID)
    path = tmp_path / "S01.dattimef"
    stamp = path.stat().st_mtime_ns
    changed = {**_SMALL_GRID, "timesout": 7}
    updated, _ = std_precomp(study, datasets, ["FPz"], ersp="on", erspparams=changed)
    assert path.stat().st_mtime_ns > stamp
    _, [itc], times, _ = std_readdata(updated, datasets, channels=["FPz"], datatype="itc")
    assert len(times) == itc.shape[-1] == 7
    expected, _ = std_precomp(study, datasets, ["FPz"], itc="on", erspparams=changed, recompute="on")
    np.testing.assert_allclose(itc, expected["changrp"][0]["itcdata"])


def test_measure_files_identify_renamed_and_replaced_runs(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="single")
    cached, _ = std_precomp(study, datasets, ["FPz"], erp="on")
    old = tmp_path / eeg["filename"]
    renamed = old.rename(tmp_path / "renamed.set")
    eeg.update(filename=renamed.name)
    study, datasets = pop_study(None, [eeg], name="renamed")
    _, [values], _, _ = std_readdata(study, datasets, channels=["FPz"])
    np.testing.assert_array_equal(values, cached["changrp"][0]["erpdata"])
    eeg.update(run=17)
    replaced, datasets = pop_study(None, [eeg], name="replacement")
    with pytest.raises(ValueError, match="run differs"):
        std_readdata(replaced, datasets, channels=["FPz"])


def test_measure_files_reject_mislabeled_rows(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="labels")
    std_precomp(study, datasets, ["FPz", "F3"], erp="on")
    changed = deepcopy(datasets)
    changed[0]["chanlocs"][0]["labels"] = "Other"
    with pytest.raises(ValueError, match="montage"):
        std_readdata(study, changed, channels=["FPz"])


def test_measure_files_task_and_log_spectra(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="task")
    study["task"] = "Oddball"
    cached, _ = std_precomp(study, datasets, ["F3"], spec="on", specparams={"specmode": "fft"}, bids="on")
    path = tmp_path / "S01_Oddball.datspec"
    payload = std_readfile(path)
    assert payload["datatype"] == "SPECTRUMLOG"
    np.testing.assert_array_equal(payload["chan1"], payload["average_spec"][0])
    _, [values], _, _ = std_readdata(study, datasets, channels=["F3"], datatype="spec")
    np.testing.assert_allclose(values, cached["changrp"][0]["specdata"], atol=1e-12)


def test_measure_files_change_trial_count(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="trials")
    study, _ = std_precomp(study, datasets, ["FPz"], erp="on")
    reduced = pop_select(eeg, trial=list(range(1, 41)))
    reduced.update(filename=eeg["filename"], filepath=eeg["filepath"])
    updated, _ = std_precomp(study, [reduced], ["FPz"], erp="on")
    assert loadmat(tmp_path / "S01.daterp")["chan1"].shape == (384, 40)
    np.testing.assert_allclose(updated["changrp"][0]["erpdata"][0], eeg["data"][0, :, :40].astype(float).mean(axis=-1))


@pytest.mark.parametrize("v6", [0, 1])
def test_measure_files_disabled_baseline(tmp_path, v6):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="baseline")
    study = std_makedesign(study, datasets, defaultdesign="forceoff")
    options = dict(ersp="on", erspparams={**_SMALL_GRID, "baseline": np.nan})
    previous = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = v6
        cached, _ = std_precomp(study, datasets, ["FPz"], **options)
        path = tmp_path / "S01.dattimef"
        stamp = path.stat().st_mtime_ns
        _, images, *_ = std_erspplot(study, datasets, channels=["FPz"], noplot="on")
        _, expected, *_ = std_erspplot(cached, datasets, channels=["FPz"], noplot="on")
        np.testing.assert_array_equal(images, expected)
        std_precomp(study, datasets, ["FPz"], **options)
        assert path.stat().st_mtime_ns == stamp
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous


@pytest.mark.parametrize("v6", [0, 1])
def test_measure_files_component_removal(tmp_path, v6):
    eeg = _saved_sample(tmp_path)
    eeg["reject"]["gcompreject"] = [True] + [False] * (len(eeg["icaweights"]) - 1)
    study, datasets = pop_study(None, [eeg], name="removal")
    previous = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = v6
        plain, _ = std_precomp(study, datasets, ["FPz"], erp="on")
        clean, _ = std_precomp(plain, datasets, ["FPz"], erp="on", rmicacomps="on")
        assert not np.allclose(clean["changrp"][0]["erpdata"], plain["changrp"][0]["erpdata"])
        path = tmp_path / "S01.daterp"
        stamp = path.stat().st_mtime_ns
        restored, _ = std_precomp(study, datasets, ["FPz"], erp="on", rmicacomps="on")
        np.testing.assert_array_equal(restored["changrp"][0]["erpdata"], clean["changrp"][0]["erpdata"])
        assert path.stat().st_mtime_ns == stamp
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous


def test_measure_files_interpolated_montage(tmp_path):
    _, datasets = _removal_study(interpolate=True)
    for i, eeg in enumerate(datasets):
        eeg.update(filepath=str(tmp_path), filename=f"run{i}.set")
        pop_saveset(eeg, str(tmp_path / eeg["filename"]))
    study, datasets = pop_study(None, datasets, name="interpolated")
    cached, _ = std_precomp(study, datasets, ["FPz"], erp="on", interp="on")
    path = tmp_path / "S02.daterp"
    stamp = path.stat().st_mtime_ns
    _, [values], _, _ = std_readdata(study, datasets, channels=["FPz"])
    np.testing.assert_array_equal(values, cached["changrp"][0]["erpdata"])
    std_precomp(study, datasets, ["FPz"], erp="on", interp="on")
    assert path.stat().st_mtime_ns == stamp


def test_measure_files_partial_channel_read(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="subset")
    cached, _ = std_precomp(study, datasets, ["FPz", "F3"], erp="on")
    partial, [f3], _, _ = std_readdata(study, datasets, channels=["f3"])
    np.testing.assert_array_equal(f3, cached["changrp"][1]["erpdata"])
    _, [fpz], _, _ = std_readdata(partial, datasets, channels=[1])
    np.testing.assert_array_equal(fpz, cached["changrp"][0]["erpdata"])
    _, values, _, _ = std_readdata(partial, datasets, channels="channels")
    assert len(values) == 2
    for row, group in zip(values, cached["changrp"], strict=True):
        np.testing.assert_array_equal(row, group["erpdata"])


def test_measure_files_reject_invalid_trial_selection(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="selection")
    std_precomp(study, datasets, ["FPz"], erpim="on")
    path = tmp_path / "S01.daterpim"
    payload = {k: v for k, v in loadmat(path).items() if not k.startswith("_")}
    payload["datatrials"][0, 0][0, 0] = 0
    std_savedat(path, payload)
    with pytest.raises(ValueError, match="Invalid trial selection"):
        std_readdata(study, datasets, channels=["FPz"], datatype="erpim")


def test_measure_files_reject_unknown_deferred_step(tmp_path):
    eeg = _saved_sample(tmp_path)
    study, datasets = pop_study(None, [eeg], name="deferred")
    std_precomp(study, datasets, ["FPz"], erpim="on")
    path = tmp_path / "S01.daterpim"
    payload = {k: v for k, v in loadmat(path).items() if not k.startswith("_")}
    payload["chan1"] = "squeeze(eeg_getdatact({'eeglab_data_epochs_ica.set'},'channel',1,'unknown',42));"
    std_savedat(path, payload)
    with pytest.raises(ValueError, match="Unsupported deferred"):
        std_readdata(study, datasets, channels=["FPz"], datatype="erpim")


def test_measure_files_same_recording_two_conditions(tmp_path):
    eeg = _saved_sample(tmp_path)
    datasets = [pop_select(eeg, trial=list(range(start, start + 40))) for start in (1, 41)]
    for data, condition in zip(datasets, ("A", "B"), strict=True):
        data.update(condition=condition, filename=eeg["filename"], filepath=eeg["filepath"])
    study, datasets = pop_study(None, datasets, name="two conditions")
    for info in study["datasetinfo"]:
        info["comps"] = [1, 3]
    pop_chanplot_dialog_spec(study, datasets)
    study, datasets = std_precomp(study, datasets, ["FPz"], erp="on")
    _, [values], _, _ = std_readerp(study, datasets, channels=["FPz"])
    np.testing.assert_allclose(values, [np.mean(data["data"][0], axis=-1, dtype=float) for data in datasets])
    study, datasets = std_precomp(study, datasets, "components", erp="on", scalp="on")
    assert np.asarray(study["cluster"][0]["erpdata"]).shape == (2, 2, 384)
    np.testing.assert_allclose(study["cluster"][0]["topodata"][1][1], eeg["icawinv"][:, 2])
    assert {item.suffix for item in tmp_path.iterdir()} == {".set", ".fdt"}


@pytest.mark.parametrize("measure", ["erp", "ersp"])
def test_measure_files_reopen_preclust(tmp_path, measure):
    study, datasets = pop_study(None, [_saved_sample(tmp_path)], name="preclustering")
    study["datasetinfo"][0]["comps"] = [1, 3, 5]
    study, datasets = std_precomp(study, datasets, "components", **{measure: "on"}, erspparams=_SMALL_GRID)
    pop_savestudy(study, datasets, filename=tmp_path / "saved.study")
    options = {"measure": measure, "npca": 2}
    expected, _ = std_preclust(study, datasets, 1, options)
    reopened, data = pop_loadstudy(tmp_path / "saved.study")
    actual, _ = std_preclust(reopened, data, 1, options)
    np.testing.assert_allclose(actual["etc"]["preclust"]["preclustdata"], expected["etc"]["preclust"]["preclustdata"])
    assert measure + "datatrials" not in actual["cluster"][0]


def test_measure_files_average_then_trial_design(tmp_path):
    study, datasets = pop_study(None, [_saved_sample(tmp_path)], name="trial design")
    study, _ = std_maketrialinfo(study, datasets)
    study = std_makedesign(study, datasets, 1, variable1="position", values1=[1, 2])
    computed, datasets = std_precomp(
        study, datasets, ["FPz"], spec="on", specparams={"specmode": "fft"}, savetrials="on"
    )
    _, expected, *_ = std_specplot(computed, datasets, channels=["FPz"], noplot="on")
    restored, _, *_ = std_readdata(study, datasets, channels=["FPz"], datatype="spec")
    assert "specdatatrials" not in restored["changrp"][0]
    _, actual, *_ = std_specplot(restored, datasets, channels=["FPz"], noplot="on")
    np.testing.assert_allclose(actual, expected)


@pytest.mark.skipif(os.name == "nt", reason="POSIX file permissions")
@pytest.mark.parametrize("v6", [0, 1])
def test_measure_files_permissions(tmp_path, v6):
    path = tmp_path / "S01.daterp"
    control = tmp_path / "control"
    control.write_bytes(b"")
    previous = EEG_OPTIONS["option_saveversion6"]
    try:
        EEG_OPTIONS["option_saveversion6"] = v6
        std_savedat(path, {"chan1": np.arange(3)})
        assert path.stat().st_mode == control.stat().st_mode
        path.chmod(0o640)
        std_savedat(path, {"chan1": np.arange(4)})
        assert path.stat().st_mode & 0o777 == 0o640
    finally:
        EEG_OPTIONS["option_saveversion6"] = previous
