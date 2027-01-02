"""Original STUDY parameter workflows and additional Python cache checks."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from eegprep import pop_dipparams
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.studyfunc._std_measureplot import plot_measure_data
from eegprep.functions.studyfunc.pop_chanplot import pop_chanplot
from eegprep.functions.studyfunc.pop_erpimparams import pop_erpimparams
from eegprep.functions.studyfunc.pop_erpparams import pop_erpparams
from eegprep.functions.studyfunc.pop_erspparams import pop_erspparams
from eegprep.functions.studyfunc.pop_specparams import pop_specparams
from eegprep.functions.studyfunc.std_erpplot import std_erpplot
from eegprep.functions.studyfunc.std_erspplot import std_erspplot
from eegprep.functions.studyfunc.std_itcplot import std_itcplot
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_precomp import std_precomp
from eegprep.functions.studyfunc.std_readdata import std_readdata
from eegprep.functions.studyfunc.std_specplot import std_specplot
from tests.eeglab_tests import eeglab_test


STUDYFUNC_ROOT = "unittesting_studyfunc"
_SAMPLE_EPOCHS = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"
_ERSP_GRID = {"cycles": 0, "nfreqs": 10, "ntimesout": 10, "freqs": [4, 64]}


def _reference(wrapper: str, test: str):
    source = f"{STUDYFUNC_ROOT}/{wrapper}/studyfunc_{wrapper}_wrapperTest.m"
    return eeglab_test(source, test)


def _study_with_cached_measures() -> dict:
    fields = {
        "erpdata": [[1.0]],
        "erptimes": [0.0],
        "specdata": [[2.0]],
        "specfreqs": [10.0],
        "erspdata": [[[3.0]]],
        "ersptimes": [0.0],
        "erspfreqs": [10.0],
        "erspbase": [1.0],
        "itcdata": [[[0.5]]],
        "itctimes": [0.0],
        "itcfreqs": [10.0],
        "erpimdata": [[4.0]],
        "erpimtimes": [0.0],
        "erpimtrials": [1],
        "erpimevents": ["stim"],
    }
    return {
        "name": "Generated parameter study",
        "etc": {},
        "cluster": [{"name": "ParentCluster", **deepcopy(fields)}],
        "changrp": [{"name": "Cz", **deepcopy(fields)}],
    }


@pytest.fixture(scope="module")
def _precomputed_pz_study():
    eeg_a = pop_loadset(str(_SAMPLE_EPOCHS))
    eeg_a["subject"] = "S01"
    eeg_a["condition"] = "a"
    eeg_b = deepcopy(eeg_a)
    eeg_b["condition"] = "b"
    eeg_b["data"] = eeg_b["data"] * 2
    study, alleeg = std_precomp(
        {},
        [eeg_a, eeg_b],
        ["Pz"],
        erp="on",
        spec="on",
        ersp="on",
        itc="on",
        interp="off",
        erspparams=_ERSP_GRID,
    )
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["a", "b"])
    return study, alleeg


@pytest.mark.parametrize(
    ("params_fn", "plot_fn", "option", "value", "reset_value"),
    [
        (pop_erspparams, std_erspplot, "subbaseline", "on", "off"),
        (pop_erspparams, std_erspplot, "timerange", [0, 900], []),
        (pop_erspparams, std_erspplot, "freqrange", [10, 40], []),
        (pop_erspparams, std_itcplot, "timerange", [0, 900], []),
        (pop_erpparams, std_erpplot, "timerange", [0, 900], []),
        (pop_specparams, std_specplot, "freqrange", [10, 40], []),
    ],
)
def test_pop_params_preserves_cached_measures_for_plot(
    _precomputed_pz_study, params_fn, plot_fn, option, value, reset_value
):
    base_study, alleeg = _precomputed_pz_study
    orig_result = plot_fn(deepcopy(base_study), alleeg, channels=["Pz"], noplot="on")
    orig_cells, orig_axes = orig_result[1], orig_result[2:-1]

    expected_result = plot_fn(deepcopy(base_study), alleeg, channels=["Pz"], noplot="on", **{option: value})
    expected_cells, expected_axes = expected_result[1], expected_result[2:-1]

    study = params_fn(deepcopy(base_study), **{option: value})
    actual_result = plot_fn(study, alleeg, channels=["Pz"], noplot="on")
    actual_cells, actual_axes = actual_result[1], actual_result[2:-1]

    assert len(actual_cells) == len(expected_cells)
    for actual, expected in zip(actual_cells, expected_cells, strict=True):
        np.testing.assert_array_equal(actual, expected)
    for actual_axis, expected_axis in zip(actual_axes, expected_axes, strict=True):
        np.testing.assert_array_equal(actual_axis, expected_axis)

    study = params_fn(study, **{option: reset_value})
    reset_result = plot_fn(study, alleeg, channels=["Pz"], noplot="on")
    reset_cells, reset_axes = reset_result[1], reset_result[2:-1]

    assert len(reset_cells) == len(orig_cells)
    for reset, orig in zip(reset_cells, orig_cells, strict=True):
        np.testing.assert_array_equal(reset, orig)
    for reset_axis, orig_axis in zip(reset_axes, orig_axes, strict=True):
        np.testing.assert_array_equal(reset_axis, orig_axis)


def _drawn(figure):
    axes = figure.axes[0]
    values = [line.get_xydata() for line in axes.lines] + [mesh.get_array() for mesh in axes.collections]
    return axes.dataLim.get_points(), values


@pytest.mark.parametrize("target", [{"channels": ["Pz"]}, {"components": [1], "mode": "components"}])
@pytest.mark.parametrize(
    ("measure", "params_fn", "ranges"),
    [
        ("ersp", pop_erspparams, {"timerange": [0, 900], "freqrange": [10, 40]}),
        ("itc", pop_erspparams, {"timerange": [0, 900], "freqrange": [10, 40]}),
        ("erp", pop_erpparams, {"timerange": [0, 900]}),
        ("spec", pop_specparams, {"freqrange": [10, 40]}),
    ],
)
def test_pop_chanplot_draws_saved_ranges(_precomputed_pz_study, measure, params_fn, ranges, target):
    study, alleeg = deepcopy(_precomputed_pz_study)
    source = {"channels": ["Pz"]}
    if "components" in target:
        study, alleeg = std_precomp(study, alleeg, "components", **{measure: "on"}, erspparams=_ERSP_GRID)
        source = {"clusters": 1, "components": [1]}
    _, data, x_axis, y_axis = std_readdata(study, alleeg, datatype=measure, **source, **ranges)
    expected_limits, expected_values = _drawn(plot_measure_data(data, measure, x_axis, y_axis))

    study = params_fn(study, **ranges)
    limits, values = _drawn(pop_chanplot(study, alleeg, measure=measure, plot="off", return_com=True, **target)[2])

    np.testing.assert_array_equal(limits, expected_limits)
    for actual, expected in zip(values, expected_values, strict=True):
        np.testing.assert_array_equal(actual, expected)


def test_pop_chanplot_draws_saved_range_of_loaded_erps(_precomputed_pz_study):
    study, alleeg = deepcopy(_precomputed_pz_study)
    del study["changrp"]
    study = pop_erpparams(study, timerange=[0, 900])
    figure = pop_chanplot(study, alleeg, channels=[1], measure="erp", plot="off", return_com=True)[2]
    times = figure.axes[0].lines[0].get_xdata()
    expected = np.asarray(alleeg[0]["times"])
    np.testing.assert_allclose(times, expected[(expected >= 0) & (expected <= 900)])


def test_pop_erpimparams_stores_tested_ranges_and_preserves_erpimage_cache():
    study = _study_with_cached_measures()
    initial = deepcopy(study["changrp"][0])
    for key, value in (
        ("topotime", 100),
        ("topotime", [50, 100]),
        ("timerange", [0, 200]),
        ("timerange", [-100, 200]),
        ("colorlimits", [0, 200]),
    ):
        study = pop_erpimparams(study, key, value)
        assert study["etc"]["erpimparams"][key] == value

    for collection in (study["cluster"], study["changrp"]):
        for field in ("erpimdata", "erpimtimes", "erpimtrials", "erpimevents"):
            assert collection[0][field] == initial[field]


def test_pop_erpparams_stores_every_current_option_and_preserves_erp_cache():
    study = _study_with_cached_measures()
    initial = deepcopy(study["changrp"][0])
    cases = (
        ("topotime", 100),
        ("topotime", [100, 200]),
        ("topotime", []),
        ("filter", 20),
        ("filter", []),
        ("timerange", [-100, 200]),
        ("timerange", []),
        ("ylim", [0, 20]),
        ("plotgroups", "together"),
        ("plotgroups", "apart"),
        ("plotconditions", "together"),
        ("plotconditions", "apart"),
        ("averagechan", "on"),
        ("averagechan", "off"),
    )

    for key, value in cases:
        study = pop_erpparams(study, key, value)
        assert study["etc"]["erpparams"][key] == value

    for collection in (study["cluster"], study["changrp"]):
        for field in ("erpdata", "erptimes"):
            assert collection[0][field] == initial[field]


def test_pop_erspparams_stores_every_current_option_and_preserves_time_frequency_cache():
    study = _study_with_cached_measures()
    initial = deepcopy(study["changrp"][0])
    cases = (
        ("timerange", [-100, 400]),
        ("freqrange", [2, 60]),
        ("ersplim", [1, 20]),
        ("itclim", [0, 1]),
        ("itclim", [0, 2]),
        ("topotime", 100),
        ("topotime", [100, 200]),
        ("topofreq", 10),
        ("topofreq", [8, 12]),
        ("subbaseline", "on"),
        ("subbaseline", "off"),
        ("maskdata", "on"),
        ("maskdata", "off"),
    )

    for key, value in cases:
        study = pop_erspparams(study, key, value)
        assert study["etc"]["erspparams"][key] == value

    for collection in (study["cluster"], study["changrp"]):
        for field in ("erspdata", "ersptimes", "erspfreqs", "erspbase", "itcdata", "itctimes", "itcfreqs"):
            assert collection[0][field] == initial[field]


def test_pop_specparams_stores_every_current_option_and_only_subtractsubjectmean_invalidates_spectrum_cache():
    study = _study_with_cached_measures()
    initial = deepcopy(study["changrp"][0])
    preserved_cases = (
        ("topofreq", 10),
        ("topofreq", [8, 12]),
        ("freqrange", [2, 60]),
        ("ylim", [0, 20]),
        ("plotgroups", "together"),
        ("plotgroups", "apart"),
        ("plotconditions", "together"),
        ("plotconditions", "apart"),
        ("averagechan", "on"),
        ("averagechan", "off"),
    )

    for key, value in preserved_cases:
        study = pop_specparams(study, key, value)
        assert study["etc"]["specparams"][key] == value

    for collection in (study["cluster"], study["changrp"]):
        for field in ("specdata", "specfreqs"):
            assert collection[0][field] == initial[field]

    for value in ("on", "off"):
        for collection in (study["cluster"], study["changrp"]):
            collection[0]["specdata"] = [[2.0]]
            collection[0]["specfreqs"] = [10.0]
        study = pop_specparams(study, "subtractsubjectmean", value)
        assert study["etc"]["specparams"]["subtractsubjectmean"] == value
        for collection in (study["cluster"], study["changrp"]):
            assert "specdata" not in collection[0]
            assert "specfreqs" not in collection[0]


# Keep each source's option order: later calls operate on the modified STUDY.
_PARAMETER_CASES = {
    "dip": [
        (key, value) for key in ("axistight", "projimg", "projlines", "density", "centrline") for value in ("on", "off")
    ],
    "erpim": [
        ("topotime", 100),
        ("topotime", [50, 100]),
        ("timerange", [0, 200]),
        ("timerange", [-100, 200]),
        ("colorlimits", [0, 200]),
    ],
    "erp": [
        ("topotime", 100),
        ("topotime", [100, 200]),
        ("topotime", []),
        ("filter", 20),
        ("filter", []),
        ("timerange", [-100, 200]),
        ("timerange", []),
        ("ylim", [0, 20]),
        ("plotgroups", "together"),
        ("plotgroups", "apart"),
        ("plotconditions", "together"),
        ("plotconditions", "apart"),
        ("averagechan", "on"),
        ("averagechan", "off"),
    ],
    "ersp": [
        ("timerange", [-100, 400]),
        ("freqrange", [2, 60]),
        ("ersplim", [1, 20]),
        ("itclim", [0, 1]),
        ("itclim", [0, 2]),
        ("topotime", 100),
        ("topotime", [100, 200]),
        ("topofreq", 10),
        ("topofreq", [8, 12]),
        ("subbaseline", "on"),
        ("subbaseline", "off"),
        ("maskdata", "on"),
        ("maskdata", "off"),
    ],
    "spec": [
        ("topofreq", 10),
        ("topofreq", [8, 12]),
        ("freqrange", [2, 60]),
        ("ylim", [0, 20]),
        ("plotgroups", "together"),
        ("plotgroups", "apart"),
        ("plotconditions", "together"),
        ("plotconditions", "apart"),
        ("subtractsubjectmean", "on"),
        ("subtractsubjectmean", "off"),
        ("averagechan", "on"),
        ("averagechan", "off"),
    ],
    "stat": [
        ("groupstats", "on"),
        ("groupstats", "off"),
        ("condstats", "on"),
        ("condstats", "off"),
        ("singletrials", "on"),
        ("singletrials", "off"),
        ("mode", "eeglab"),
        ("mode", "fieldtrip"),
        ("method", "param"),
        ("method", "perm"),
        ("method", "bootstrap"),
        ("naccu", 2000),
        ("alpha", 0.5),
        ("mcorrect", "fdr"),
        ("mcorrect", "holms"),
        ("mcorrect", "bonferoni"),
        ("mcorrect", "none"),
        ("fieldtripmethod", "analytic"),
        ("fieldtripmethod", "montecarlo"),
        ("fieldtripnaccu", 2000),
        ("fieldtripalpha", 0.5),
        ("fieldtripmcorrect", "cluster"),
        ("fieldtripmcorrect", "max"),
        ("fieldtripmcorrect", "fdr"),
        ("fieldtripmcorrect", "holms"),
        ("fieldtripmcorrect", "bonferoni"),
        ("fieldtripmcorrect", "none"),
        ("fieldtripclusterparam", []),
        ("fieldtripchannelneighbor", []),
        ("fieldtripchannelneighborparam", []),
    ],
}


def _reference_parameter_workflow(kind):
    function = f"pop_{kind}params"

    @_reference(function, f"test_test_{function}")
    def test(eeglab_backend, eeglab_sample_study):
        study, _alleeg = eeglab_sample_study
        failures = []
        for index, (option, value) in enumerate(_PARAMETER_CASES[kind]):
            if not isinstance(value, str):
                value = np.asarray(value, dtype=float)
                value = value.reshape(1, -1) if value.size else np.empty((0, 0))
            study = eeglab_backend(function, study, option, value)
            if kind == "stat":
                params = study["etc"]["statistics"]
                if index < 8:
                    actual = params[option]
                elif index < 17:
                    actual = params["eeglab"][option]
                else:
                    actual = params["fieldtrip"][option[9:]]
            else:
                actual = study["etc"][f"{kind}params"][option]
            # Source isequal compares exact dimensions/values, not tolerances.
            if not np.array_equal(actual, value):
                failures.append(option)
        if kind == "stat":
            eeglab_backend(function, study, "default", nargout=0)
        assert not failures, f"{function} failed original parameter checks: {failures}"

    return test


for _kind in _PARAMETER_CASES:
    globals()[f"test_reference_pop_{_kind}params"] = _reference_parameter_workflow(_kind)


def test_pop_dipparams_stores_defaults_options_and_command():
    study = pop_dipparams({})
    defaults = {"axistight": "off", "projimg": "off", "projlines": "off", "density": "off", "centrline": "on"}
    assert study["etc"]["dipparams"] == defaults
    updated, command = pop_dipparams(study, "density", "on", return_com=True)
    assert updated["etc"]["dipparams"] == {**defaults, "density": "on"}
    assert command == "STUDY = pop_dipparams(STUDY, density='on')"
