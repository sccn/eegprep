"""Original STUDY parameter workflows and additional Python cache checks."""

from __future__ import annotations

from copy import deepcopy

import matplotlib.pyplot as plt
import numpy as np
import pytest

from eegprep import pop_dipparams, pop_loadset, std_makedesign, std_precomp, std_specplot, std_stat
from eegprep.functions.studyfunc.pop_erpimparams import pop_erpimparams
from eegprep.functions.studyfunc.pop_erpparams import pop_erpparams
from eegprep.functions.studyfunc.pop_erspparams import pop_erspparams
from eegprep.functions.studyfunc.pop_specparams import pop_specparams
from tests.eeglab_tests import eeglab_test


STUDYFUNC_ROOT = "unittesting_studyfunc"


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
        "cluster": [{"name": "ParentCluster", **fields}],
        "changrp": [{"name": "Cz", **fields}],
    }


def test_pop_erpimparams_stores_tested_ranges_and_invalidates_erpimage_cache():
    study = _study_with_cached_measures()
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
        assert not {"erpimdata", "erpimtimes", "erpimtrials", "erpimevents"}.intersection(collection[0])


def test_pop_erpparams_stores_every_current_option_and_invalidates_erp_cache():
    study = _study_with_cached_measures()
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
        assert "erpdata" not in collection[0]
        assert "erptimes" not in collection[0]


def test_pop_erspparams_stores_every_current_option_and_invalidates_time_frequency_cache():
    study = _study_with_cached_measures()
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
        assert not {"erspdata", "ersptimes", "erspfreqs", "erspbase", "itcdata", "itctimes", "itcfreqs"}.intersection(
            collection[0]
        )


def test_pop_specparams_stores_every_current_option_and_preserves_spectrum_cache():
    study = _study_with_cached_measures()
    cases = (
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
    )

    for key, value in cases:
        study = pop_specparams(study, key, value)
        assert study["etc"]["specparams"][key] == value
        assert study["saved"] == "no"
        for collection in (study["cluster"], study["changrp"]):
            assert collection[0]["specdata"] == [[2.0]]
            assert collection[0]["specfreqs"] == [10.0]


def _spectrum_study(records=(("S01", "a", 1), ("S01", "b", 2))):
    alleeg = []
    for subject, condition, scale in records:
        eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
        eeg.update(subject=subject, condition=condition, data=eeg["data"] * scale)
        alleeg.append(eeg)
    study, alleeg = std_precomp({}, alleeg, ["Pz", "Cz"], spec="on", interp="off")
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["a", "b"])
    return study, alleeg


def test_std_specplot_subtractsubjectmean_direct_and_via_pop_specparams():
    study, alleeg = _spectrum_study()
    study, alleeg = std_precomp(study, alleeg, "components", spec="on", allcomps="on", interp="off")
    options = dict(channels=["Pz"], noplot="on")
    original = std_specplot(study, alleeg, **options)[1]
    np.testing.assert_allclose([cell[0, 0] for cell in original], [21.391648, 27.412248], atol=1e-5)
    direct = std_specplot(study, alleeg, subtractsubjectmean="on", **options)[1]
    for cell, sign in zip(direct, (-1, 1), strict=True):
        np.testing.assert_allclose(cell, sign * 10 * np.log10(2), atol=1e-5)

    enabled = pop_specparams(deepcopy(study), subtractsubjectmean="on")
    np.testing.assert_array_equal(std_specplot(enabled, alleeg, **options)[1], direct)
    disabled = pop_specparams(enabled, subtractsubjectmean="off")
    np.testing.assert_array_equal(std_specplot(disabled, alleeg, **options)[1], original)

    cluster = std_specplot(study, alleeg, clusters=1, noplot="on")[1]
    result = std_specplot(study, alleeg, clusters=1, noplot="on", subtractsubjectmean="on")
    np.testing.assert_array_equal(result[1], cluster)


def test_std_specplot_subtractsubjectmean_before_statistics():
    study, alleeg = _spectrum_study((("S01", "a", 1), ("S01", "b", 2), ("S02", "a", 4), ("S02", "b", 3)))
    # A paired test cancels any common offset and cannot detect the order of operations.
    study["design"][0]["variable"][0]["pairing"] = "off"
    options = dict(channels=["Pz", "Cz"], freqrange=[8, 12], noplot="on")
    raw = std_specplot(study, alleeg, **options)[1]
    expected = [cell - np.mean(raw, axis=0) for cell in raw]
    _, cells, freqs, _, pcond, _, _ = std_specplot(
        study, alleeg, subtractsubjectmean="on", condstats="on", statistics="param", return_stats=True, **options
    )
    assert cells[0].shape == (len(freqs), 2, 2)
    np.testing.assert_allclose(cells, expected)
    np.testing.assert_allclose(pcond, std_stat(expected, condstats="on", paired=["off", "off"], method="param")[0])


def test_std_specplot_subtractsubjectmean_rejects_unequal_counts():
    study, alleeg = _spectrum_study((("S01", "a", 1), ("S02", "b", 2), ("S03", "b", 3)))
    with pytest.raises(ValueError, match="matching subject counts"):
        std_specplot(study, alleeg, channels=["Pz"], subtractsubjectmean="on", noplot="on")


@pytest.mark.gui
def test_std_specplot_subtractsubjectmean_ylabel():
    study, alleeg = _spectrum_study()
    for setting, label in (("on", "Deviation from subject mean (dB)"), ("off", "Power 10*log10(uV^2/Hz)")):
        fig = std_specplot(study, alleeg, channels=["Pz"], subtractsubjectmean=setting)[-1]
        try:
            assert fig.axes[0].get_ylabel() == label
        finally:
            plt.close(fig)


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
