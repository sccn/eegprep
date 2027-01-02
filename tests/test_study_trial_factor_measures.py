"""Regression coverage for STUDY designs whose factors vary within datasets."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from tests.test_study_measures import _prepare_double_ica, _singleton_study, _SINGLETON_GRID, _SAMPLE_EPOCHS
from eegprep import (
    pop_loadset,
    pop_select,
    pop_study,
    std_erpplot,
    std_erspplot,
    std_itcplot,
    std_maketrialinfo,
    std_precomp,
    std_specplot,
)
from eegprep.functions.studyfunc.std_makedesign import std_makedesign


def _trial_factor_study() -> tuple[dict, list[dict]]:
    datasets = []
    srate = 64.0
    pnts = 64
    trials = 6
    seconds = np.arange(pnts, dtype=float) / srate
    conditions = ["standard", "target"] * 3
    for group_index, group in enumerate(("control", "patient")):
        for subject_index in range(2):
            subject = f"{group[0].upper()}{subject_index + 1:02d}"
            data = np.empty((2, pnts, trials), dtype=float)
            activations = np.empty((1, pnts, trials), dtype=float)
            for trial, condition in enumerate(conditions):
                condition_index = int(condition == "target")
                amplitude = 1.0 + 0.25 * group_index + 0.1 * subject_index + 0.4 * condition_index
                phase = 0.07 * trial
                data[0, :, trial] = amplitude * np.sin(2 * np.pi * 8 * seconds + phase) + condition_index
                data[1, :, trial] = (amplitude + 0.2) * np.cos(2 * np.pi * 12 * seconds + phase)
                activations[0, :, trial] = amplitude * np.sin(2 * np.pi * 10 * seconds + phase)
            datasets.append(
                {
                    "setname": subject,
                    "subject": subject,
                    "condition": "",
                    "group": group,
                    "session": 1,
                    "run": 1,
                    "data": data,
                    "nbchan": 2,
                    "pnts": pnts,
                    "trials": trials,
                    "srate": srate,
                    "xmin": 0.0,
                    "xmax": float(seconds[-1]),
                    "times": seconds * 1000.0,
                    "chanlocs": [{"labels": "Cz"}, {"labels": "Pz"}],
                    "icaact": activations,
                    "icawinv": np.asarray([[1.0], [0.0]]),
                    "icaweights": np.asarray([[1.0, 0.0]]),
                    "icasphere": np.eye(2),
                    "icachansind": [0, 1],
                    "trialinfo": [{"condition": condition} for condition in conditions],
                    "event": [],
                    "urevent": [],
                    "epoch": [{"condition": condition} for condition in conditions],
                    "etc": {},
                }
            )
    study, alleeg = pop_study(None, datasets, name="Trial-factor study")
    study = std_makedesign(
        study,
        alleeg,
        1,
        variable1="condition",
        values1=["standard", "target"],
        variable2="group",
        values2=["control", "patient"],
    )
    return study, alleeg


def _precompute_all(study: dict, alleeg: list[dict], specparams: dict | None = None) -> tuple[dict, list[dict]]:
    tf_params = {"cycles": 0, "nfreqs": 4, "timesout": 5, "baseline": np.nan}
    study, alleeg = std_precomp(
        study,
        alleeg,
        [1],
        erp="on",
        spec="on",
        ersp="on",
        itc="on",
        savetrials="on",
        recompute="on",
        specparams=specparams,
        erspparams=tf_params,
    )
    return std_precomp(
        study,
        alleeg,
        "components",
        erp="on",
        spec="on",
        ersp="on",
        itc="on",
        savetrials="on",
        recompute="on",
        specparams=specparams,
        erspparams=tf_params,
    )


def _expected_cells(
    cache: dict, datatype: str, *, component: bool = False, logtrials: bool = False
) -> list[list[np.ndarray]]:
    field = f"{datatype}datatrials"
    info_field = f"{datatype}trialinfo"
    output = []
    for condition in ("standard", "target"):
        row = []
        for dataset_indices in ((0, 1), (2, 3)):
            cases = []
            for dataset_index in dataset_indices:
                values = cache[field][dataset_index]
                if component:
                    values = values[0]
                values = np.asarray(values, dtype=float)
                mask = np.asarray(
                    [item["condition"] == condition for item in cache[info_field][dataset_index]], dtype=bool
                )
                selected = values[..., mask]
                if datatype == "spec" and logtrials:
                    case = np.mean(10 * np.log10(selected), axis=-1)
                elif datatype in {"spec", "ersp"}:
                    case = 10 * np.log10(np.mean(selected, axis=-1))
                elif datatype == "itc":
                    case = np.abs(np.mean(np.exp(1j * selected), axis=-1))
                else:
                    case = np.mean(selected, axis=-1)
                cases.append(case)
            row.append(np.stack(cases, axis=-1))
        output.append(row)
    return output


@pytest.mark.parametrize(
    ("datatype", "plotter"),
    [
        ("erp", std_erpplot),
        ("spec", std_specplot),
        ("ersp", std_erspplot),
        ("itc", std_itcplot),
    ],
)
def test_trial_factor_channel_cells_reconstruct_from_single_trial_caches(datatype, plotter):
    study, alleeg = _precompute_all(*_trial_factor_study())
    cache = study["changrp"][0]

    result = plotter(study, alleeg, channels=[1], noplot="on")
    cells = result[1]

    expected = _expected_cells(cache, datatype)
    assert [[values.shape[-1] for values in row] for row in cells] == [[2, 2], [2, 2]]
    for actual_row, expected_row in zip(cells, expected):
        for actual, expected_values in zip(actual_row, expected_row):
            np.testing.assert_allclose(actual, expected_values, atol=1e-12)


@pytest.mark.parametrize(
    ("datatype", "plotter"),
    [
        ("erp", std_erpplot),
        ("ersp", std_erspplot),
    ],
)
def test_trial_factor_component_cluster_preserves_membership_in_every_cell(datatype, plotter):
    study, alleeg = _precompute_all(*_trial_factor_study())
    study = deepcopy(study)
    study["cluster"].append({"name": "IC1", "sets": [[1, 2, 3, 4]], "comps": [1, 1, 1, 1], "child": []})

    result = plotter(study, alleeg, clusters=2, noplot="on")
    cells = result[1]

    expected = _expected_cells(study["cluster"][0], datatype, component=True)
    for actual_row, expected_row in zip(cells, expected):
        for actual, expected_values in zip(actual_row, expected_row):
            np.testing.assert_allclose(actual, expected_values, atol=1e-12)


def test_pooled_component_erp_by_position():
    eeg = pop_loadset(str(Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"))
    datasets = []
    for index, trials in enumerate((range(1, 18), range(18, 38)), start=1):
        part = pop_select(eeg, trial=list(trials))
        part.update(subject="S01", session=1, condition=f"c{index}")
        datasets.append(part)
    study, alleeg = pop_study(None, datasets, name="Pooled position")
    study, _ = std_maketrialinfo(study, alleeg)
    study = std_makedesign(study, alleeg, 1, variable1="position", values1=[1, 2])
    study, alleeg = std_precomp(study, alleeg, "components", erp="on", savetrials="on")
    cells = std_erpplot(study, alleeg, clusters=1, components=[14], noplot="on")[1]
    parent = study["cluster"][0]
    assert len(cells) == 2
    for level, counts in enumerate(((7, 10), (10, 10)), start=1):
        parts = []
        for data, rows in zip(parent["erpdatatrials"], parent["erptrialinfo"], strict=True):
            mask = [row["position"] == level for row in rows]
            parts.append(np.asarray(data[13])[:, mask])
        assert tuple(part.shape[1] for part in parts) == counts
        np.testing.assert_allclose(cells[level - 1], -np.concatenate(parts, axis=1).mean(axis=1, keepdims=True))


def test_trial_factor_plot_requires_single_trial_precompute():
    study, alleeg = _trial_factor_study()
    study, alleeg = std_precomp(study, alleeg, [1], erp="on")

    with pytest.raises(ValueError, match="savetrials='on'"):
        std_erpplot(study, alleeg, channels=[1], noplot="on")


@pytest.mark.parametrize(
    "erspparams",
    [
        {"cycles": 0, "nfreqs": 4, "timesout": 5, "baseline": np.nan, "freqs": [8, 30]},
        {},
    ],
    ids=["same grid size", "default grid"],
)
def test_component_recompute_without_savetrials_drops_trials_of_the_old_grid(erspparams):
    component = {"name": "IC1", "sets": [[1, 2, 3, 4]], "comps": [1, 1, 1, 1], "child": []}
    refresh = {"ersp": "on", "itc": "on", "recompute": "on", "erspparams": erspparams}
    study, alleeg = _precompute_all(*_trial_factor_study())
    study["cluster"].append(component)

    study, alleeg = std_precomp(study, alleeg, "components", **refresh)

    for plotter in (std_erspplot, std_itcplot):
        with pytest.raises(ValueError, match="savetrials='on'"):
            plotter(study, alleeg, clusters=2, noplot="on")
    assert "erpdatatrials" in study["cluster"][0]

    study, alleeg = std_precomp(study, alleeg, "components", savetrials="on", **refresh)
    fresh, fresh_alleeg = std_precomp(*_trial_factor_study(), "components", savetrials="on", **refresh)
    fresh["cluster"].append(component)
    for plotter in (std_erspplot, std_itcplot):
        cells = plotter(study, alleeg, clusters=2, noplot="on")[1]
        expected = plotter(fresh, fresh_alleeg, clusters=2, noplot="on")[1]
        for actual_row, expected_row in zip(cells, expected):
            for actual, expected_values in zip(actual_row, expected_row):
                np.testing.assert_array_equal(actual, expected_values)


def _pooled_study(split, factor, savetrials, **params):
    eeg = pop_loadset(str(Path(__file__).parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"))
    datasets = []
    for start, stop in [(1, 5), (5, 10)] if split else [(1, 10)]:
        part = pop_select(eeg, trial=list(range(start, stop)))
        part.update(subject="S01", run=len(datasets) + 1)
        datasets.append(part)
    study, alleeg = pop_study(None, datasets, name="Pooled trials")
    study = std_makedesign(study, alleeg, 1, variable1=factor)
    return std_precomp(
        study,
        alleeg,
        ["Cz"],
        ersp="on",
        savetrials=savetrials,
        erspparams={"cycles": 0, "nfreqs": 4, "timesout": 12, **params},
    )


@pytest.mark.parametrize("savetrials", ["on", "off"])
@pytest.mark.parametrize(
    "params",
    [
        {},
        {"baseline": np.nan},
        {"scale": "abs"},
        {"basenorm": "on"},
        {"trialbase": "on"},
        {"trialbase": "full"},
        {"trialbase": "full", "basenorm": "on"},
        {"trialbase": "on", "basenorm": "on"},
    ],
)
def test_pooled_channel_cells_match_unsplit_recording(double_precision, savetrials, params):
    whole = _pooled_study(False, "", savetrials, **params)
    study, alleeg = _pooled_study(True, "", savetrials, **params)
    expected = std_erspplot(*whole, channels=["Cz"], noplot="on")[1]
    study, alleeg = std_precomp(study, alleeg, ["Cz"], erp="on")
    study["datasetinfo"].reverse()
    actual = std_erspplot(study, alleeg[::-1], channels=["Cz"], noplot="on")[1]
    assert len(actual) == 1
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("field", ["ntrials", "erspparams", "erspmean"])
def test_pooled_ersp_requires_current_cache(field):
    study, alleeg = _pooled_study(True, "", "off", basenorm="on")
    cache = study["changrp"][0]
    (cache if field == "erspmean" else cache["measureinfo"]).pop(field, None)
    with pytest.raises(ValueError, match='std_precomp.*recompute="on"'):
        std_erspplot(study, alleeg, channels=["Cz"], noplot="on")


def test_pooled_ersp_omits_missing_power_and_its_baseline():
    study, alleeg = _pooled_study(True, "", "off")
    cache = study["changrp"][0]
    cache["erspdata"][0][0][0] = np.nan
    cells = std_erspplot(study, alleeg, channels=["Cz"], noplot="on")[1]
    np.testing.assert_allclose(cells[0][0, 0, 0], cache["erspdata"][1][0][0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("component", [False, True], ids=["channel", "cluster"])
@pytest.mark.parametrize(
    ("specparams", "logtrials"),
    [
        ({"specmode": "fft"}, True),
        ({"specmode": "psd", "logtrials": "on"}, True),
        ({"specmode": "fft", "logtrials": "off"}, False),
    ],
)
def test_trial_factor_spectrum_follows_logtrials(specparams, logtrials, component):
    study, alleeg = _precompute_all(*_trial_factor_study(), specparams=specparams)
    if component:
        study["cluster"].append({"name": "IC1", "sets": [[1, 2, 3, 4]], "comps": [1, 1, 1, 1], "child": []})
        cells = std_specplot(study, alleeg, clusters=2, noplot="on")[1]
        cache = study["cluster"][0]
    else:
        cells = std_specplot(study, alleeg, channels=[1], noplot="on")[1]
        cache = study["changrp"][0]

    expected = _expected_cells(cache, "spec", component=component, logtrials=logtrials)
    for actual_row, expected_row in zip(cells, expected, strict=True):
        for actual, expected_values in zip(actual_row, expected_row, strict=True):
            np.testing.assert_allclose(actual, expected_values, rtol=0, atol=1e-12)


def test_trial_factor_spectrum_requires_matching_cached_logtrials():
    study, alleeg = _trial_factor_study()
    for channel, setting in enumerate(("on", "off"), start=1):
        study, alleeg = std_precomp(
            study, alleeg, [channel], spec="on", savetrials="on", specparams={"logtrials": setting}
        )
    with pytest.raises(ValueError, match="matching logtrials"):
        std_specplot(study, alleeg, channels=[1, 2], noplot="on")

    del study["changrp"][0]["speclogtrials"]
    with pytest.raises(ValueError, match="rerun std_precomp.*savetrials='on'.*recompute='on'"):
        std_specplot(study, alleeg, channels=[1], noplot="on")


def _pooled_trials_study(split, factor, savetrials, specmode, **params):
    logtrials = params.pop("logtrials", "notset")
    data = np.random.default_rng(1648).normal(size=(2, 64, 9))
    datasets = []
    for start, stop in [(0, 4), (4, 9)] if split else [(0, 9)]:
        rows = [{"condition": i % 2} for i in range(start, stop)]
        datasets.append(
            {
                "subject": "S01",
                "run": len(datasets) + 1,
                "data": data[:, :, start:stop],
                "nbchan": 2,
                "pnts": 64,
                "trials": stop - start,
                "srate": 64.0,
                "xmin": 0.0,
                "xmax": 63 / 64,
                "times": np.arange(64) * 1000 / 64,
                "chanlocs": [{"labels": "Cz"}, {"labels": "Pz"}],
                "trialinfo": rows,
                "epoch": rows,
            }
        )
    study, alleeg = pop_study(None, datasets, name="Pooled trials")
    study = std_makedesign(study, alleeg, 1, variable1=factor)
    study, alleeg = std_precomp(
        study,
        alleeg,
        [1],
        erp="on",
        spec="on",
        specparams={"specmode": specmode, "logtrials": logtrials},
        savetrials=savetrials,
    )
    return std_precomp(
        study,
        alleeg,
        [1],
        ersp="on",
        itc="on",
        savetrials=savetrials,
        erspparams={"cycles": 0, "nfreqs": 4, "timesout": 5, **params},
    )


@pytest.mark.parametrize(
    ("plotter", "factor", "savetrials", "specmode", "params"),
    [
        (plotter, factor, savetrials, specmode, {"baseline": np.nan})
        for plotter in (std_erpplot, std_specplot, std_erspplot, std_itcplot)
        for factor, savetrials, specmode in (
            ("condition", "on", "psd"),
            ("condition", "on", "fft"),
            ("", "off", "psd"),
            ("", "on", "psd"),
            ("", "off", "fft"),
            ("", "on", "fft"),
        )
    ]
    + [
        (std_specplot, "condition", "on", "psd", {"logtrials": "on", "baseline": np.nan}),
        (std_specplot, "condition", "on", "fft", {"logtrials": "off", "baseline": np.nan}),
        (std_specplot, "", "off", "psd", {"logtrials": "on", "baseline": np.nan}),
        (std_specplot, "", "off", "fft", {"logtrials": "off", "baseline": np.nan}),
        (std_erspplot, "", "off", "psd", {"baseline": [180, 500]}),
    ],
)
def test_pooled_measures_match_unsplit_recording(plotter, factor, savetrials, specmode, params):
    whole = _pooled_trials_study(False, factor, savetrials, specmode, **params)
    split = _pooled_trials_study(True, factor, savetrials, specmode, **params)
    expected = plotter(*whole, channels=[1], noplot="on")[1]
    actual = plotter(*split, channels=[1], noplot="on")[1]
    assert len(expected) == (2 if factor else 1)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize(
    ("field", "plotter"),
    [("ntrials", std_erpplot), ("itcangle", std_itcplot), ("erspbase", std_erspplot), ("erspparams", std_erspplot)],
)
def test_pooled_channel_cells_require_current_cache(field, plotter):
    study, alleeg = _pooled_trials_study(True, "", "off", "psd")
    cache = study["changrp"][0]
    (cache["measureinfo"] if field in {"ntrials", "erspparams"} else cache).pop(field, None)
    with pytest.raises(ValueError, match='std_precomp.*recompute="on"'):
        plotter(study, alleeg, channels=[1], noplot="on")


def test_pooled_channel_cells_do_not_depend_on_the_dataset_order():
    study, alleeg = _pooled_trials_study(True, "", "off", "psd")
    plotters = (std_erpplot, std_specplot, std_erspplot, std_itcplot)
    expected = [plotter(study, alleeg, channels=[1], noplot="on")[1] for plotter in plotters]
    study["datasetinfo"] = study["datasetinfo"][::-1]
    for plotter, cells in zip(plotters, expected, strict=True):
        actual = plotter(study, alleeg[::-1], channels=[1], noplot="on")[1]
        np.testing.assert_allclose(actual, cells, rtol=0, atol=1e-12)


def test_pooled_erp_omits_missing_samples_per_channel():
    study, alleeg = _pooled_trials_study(True, "", "off", "psd")
    alleeg[0]["data"][0, 0, :] = np.nan
    study, alleeg = std_precomp(study, alleeg, [1, 2], erp="on", recompute="on")
    cells = std_erpplot(study, alleeg, channels=[1, 2], noplot="on")[1]
    expected = np.nanmean(np.concatenate([eeg["data"] for eeg in alleeg], axis=2), axis=2)
    np.testing.assert_allclose(cells[0][..., 0], expected.T, rtol=0, atol=1e-12)


@pytest.mark.parametrize("trialbase", ["off", "on"])
def test_component_singleton_trial_cells_match_selected_epochs(double_precision, trialbase):
    study, datasets = _singleton_study()
    _prepare_double_ica(datasets)
    for dataset, indices in zip(datasets, ([1], range(2, 14)), strict=True):
        dataset["trialinfo"] = [{"parity": i % 2} for i in indices]
    for info, dataset in zip(study["datasetinfo"], datasets, strict=True):
        info["trialinfo"] = dataset["trialinfo"]
    study = std_makedesign(study, datasets, 1, variable1="parity", values1=[1, 0])
    params = {**_SINGLETON_GRID, "trialbase": trialbase}
    options = dict(ersp="on", itc="on", savetrials="on")
    result = std_precomp(study, datasets, "components", erspparams=params, **options)
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    for index, start in enumerate([1, 2]):
        part = pop_select(eeg, trial=list(range(start, 14, 2)))
        part.update(subject="S01", condition="c1")
        control_study, selected = pop_study(None, [part], name="Selected")
        control_study = std_makedesign(control_study, selected, 1, variable1="condition", values1=["c1"])
        _prepare_double_ica(selected)
        control = std_precomp(control_study, selected, "components", erspparams=_SINGLETON_GRID, **options)
        for plotter in (std_erspplot, std_itcplot):
            actual = plotter(*result, clusters=1, noplot="on")[1][index]
            if trialbase == "on" and plotter is std_erspplot:
                cache = control[0]["cluster"][0]
                power = np.asarray(cache["erspdatatrials"][0])
                # Each trial's ratio cancels the control dataset's shared baseline.
                baseline = power[:, :, np.asarray(cache["ersptimes"]) < 0, :].mean(axis=2, keepdims=True)
                expected = 10 * np.log10((power / baseline).mean(axis=-1)).transpose(1, 2, 0)
            else:
                expected = plotter(*control, clusters=1, noplot="on")[1][0]
            np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
