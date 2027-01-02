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


def _position_runs(lengths, options, component=False):
    _, datasets = _trial_factor_study()
    data = np.random.default_rng(1957).normal(size=(2, 64, 9))
    data[..., 4:] *= 3
    runs = []
    start = 0
    for index, length in enumerate(lengths):
        run = deepcopy(datasets[0])
        rows = [{"condition": ("standard", "target")[i % 2]} for i in range(start, start + length)]
        samples = data[..., start : start + length]
        run.update(
            subject="S01",
            setname=f"run{index}",
            run=index + 1,
            trials=length,
            data=samples,
            icaact=samples[:1],
            trialinfo=rows,
            epoch=rows,
        )
        start += length
        runs.append(run)
    study, alleeg = pop_study(None, runs, name="Trial ERSP")
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["standard", "target"])
    params = dict(cycles=0, nfreqs=4, timesout=10, **options)
    return std_precomp(
        study, alleeg, "components" if component else ["Cz", "Pz"], ersp="on", savetrials="on", erspparams=params
    )


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"baseline": [180, 500]},
        {"baseline": np.nan},
        {"trialbase": "on"},
        {"trialbase": "full"},
        {"scale": "abs"},
        {"basenorm": "on"},
        {"trialbase": "full", "basenorm": "on"},
        {"baseline": np.nan, "scale": "abs"},
    ],
)
def test_ersp_split_trials(options, double_precision):
    whole = std_erspplot(*_position_runs([9], options), channels=["Cz", "Pz"], noplot="on")[1]
    study, runs = _position_runs([4, 5], options)
    study["datasetinfo"].reverse()
    split = std_erspplot(study, runs[::-1], channels=["Pz", "Cz"], noplot="on")[1]
    for actual, expected in zip(split, whole, strict=True):
        assert actual.shape == (4, 10, 2, 1)
        np.testing.assert_allclose(actual, expected[:, :, ::-1, :], rtol=0, atol=1e-9)


@pytest.mark.parametrize("options", [{}, {"scale": "abs"}, {"basenorm": "on"}, {"trialbase": "full", "basenorm": "on"}])
def test_ersp_component_cell_units(options, double_precision):
    study, runs = _position_runs([4, 5], options, component=True)
    study, runs = std_precomp(study, runs, "components", erp="on")
    study["cluster"].append({"name": "IC1", "sets": [[1, 2]], "comps": [1, 1], "child": []})
    cells = std_erspplot(study, runs, clusters=2, noplot="on")[1]
    cache = study["cluster"][0]
    # The runs share a subject, session and ICA, so each cell pools their selected trials (#1966).
    for level, cell in enumerate(cells):
        assert cell.shape[-1] == 1
        trials = [np.asarray(values[0])[..., level::2] for values in cache["erspdatatrials"]]
        mean = np.concatenate(trials, axis=-1).mean(axis=-1)
        base = mean.mean(axis=1, keepdims=True)
        if "basenorm" in options:
            expected = (mean - base) / mean.std(axis=1, ddof=1, keepdims=True)
        elif options.get("scale") == "abs":
            expected = mean / base
        else:
            expected = 10 * np.log10(mean / base)
        np.testing.assert_allclose(cell[..., 0], expected, rtol=0, atol=1e-9)


def test_ersp_shared_baseline(double_precision):
    study, runs = _position_runs([9], {"scale": "abs"})
    cells = std_erspplot(study, runs, channels=["Cz"], subbaseline="on", noplot="on")[1]
    power = np.asarray(study["changrp"][0]["erspdatatrials"][0])
    means = [power[..., i::2].mean(axis=-1) for i in range(2)]
    base = np.mean(means, axis=(0, 2))[:, None]
    for cell, mean in zip(cells, means, strict=True):
        np.testing.assert_allclose(cell[..., 0], mean / base, rtol=0, atol=1e-9)


@pytest.mark.parametrize("subbaseline", ["off", "on"])
@pytest.mark.parametrize(
    ("initial", "updated"),
    [
        ({"scale": "log"}, {"scale": "abs"}),
        ({"scale": "abs"}, {"basenorm": "on"}),
        ({"scale": "abs"}, {"scale": "abs", "baseline": np.nan}),
    ],
)
def test_ersp_rejects_mixed_channel_units(initial, updated, subbaseline):
    study, runs = _position_runs([9], initial)
    params = dict(cycles=0, nfreqs=4, timesout=10, **updated)
    study, runs = std_precomp(study, runs, ["Pz"], ersp="on", savetrials="on", recompute="on", erspparams=params)
    with pytest.raises(ValueError, match='units.*std_precomp.*recompute="on"'):
        std_erspplot(study, runs, channels=["Cz", "Pz"], subbaseline=subbaseline, noplot="on")


def test_ersp_rejects_invalid_scale():
    with pytest.raises(ValueError, match="scale must be 'log' or 'abs'"):
        _position_runs([9], {"scale": "dB"})


@pytest.mark.parametrize("missing", ["erspparams", "unit", "legacy"])
def test_ersp_rejects_old_trials(missing):
    study, runs = _position_runs([9], {})
    info = study["changrp"][0]["measureinfo"]
    if missing == "erspparams":
        info.pop("erspparams", None)
    elif missing == "unit":
        info["trial_cache"].pop("erspdatatrials")
    else:
        info["trial_cache"]["erspdatatrials"] = "linear baseline-corrected power"
    study, runs = std_precomp(study, runs, ["Cz"], ersp="on", savetrials="on")
    with pytest.raises(ValueError, match='std_precomp.*recompute="on"'):
        std_erspplot(study, runs, channels=["Cz"], noplot="on")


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
