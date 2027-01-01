from __future__ import annotations

import ast
from copy import deepcopy
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
import numpy as np
import pytest

import eegprep
from eegprep.functions.adminfunc.eeg_getdatact import eeg_getdatact
from eegprep.functions.adminfunc.pop_delset import pop_delset
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.plot_utils import component_activations
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_pac import std_pac
from eegprep.functions.studyfunc.std_pacplot import std_pacplot
from eegprep.functions.studyfunc.std_precomp import std_precomp
from eegprep.functions.studyfunc.std_readdata import std_readdata
from eegprep.functions.studyfunc.std_readpac import std_readpac
from eegprep.functions.timefreqfunc.pac import PacResult, pac
from tests.eeglab_tests import MATLAB_TEST_EPSILON
from tests.fixtures import create_test_eeg

_SAMPLE_EPOCHS = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"
_PAC_OPTIONS = {"channels2": [2], "freqs": [20, 40], "freqphase": [10], "nfreqs": 4, "timesout": [0, 8, 16, 24, 32, 40]}


@pytest.fixture
def study_subjects():
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    subjects = []
    for index in range(3):
        start = 20 * index + 1
        subject = pop_select(eeg, trial=list(range(start, start + 20)), point=[100, 164])
        subject.update(setname=f"Set {index + 1}", subject=f"S{index + 1}", session=1, run=index + 1)
        subjects.append(subject)
    return subjects


def test_pac_computes_frequency_pair_grid_for_epoched_data():
    amp, phase, srate = _coupled_trials(n_samples=256)

    result = pac(amp, phase, srate, freqs=[20, 40], freqs2=[4, 8], nfreqs=5, ntimesout=8)
    corr = pac(amp, phase, srate, freqs=[20, 40], freqs2=[4, 8], nfreqs=5, ntimesout=8, method="corrsin")

    assert isinstance(result, PacResult)
    # EEGLAB timefreq keeps one output bin per requested frequency, duplicates
    # allowed; nfreqs=5 over [4, 8] Hz snaps to [4, 4, 6, 6, 8] (MATLAB-verified).
    assert result.pac.shape == (5, 5, 8)
    np.testing.assert_allclose(result.freqs2, [4, 4, 6, 6, 8])
    assert result.times.size == 8
    assert np.iscomplexobj(result.pac)
    assert np.isfinite(np.abs(result.pac)).all()
    assert corr.pac.shape == result.pac.shape
    assert not np.iscomplexobj(corr.pac)
    amp_index = int(np.argmin(np.abs(result.freqs1 - 30.0)))
    phase_index = int(np.argmin(np.abs(result.freqs2 - 6.0)))
    edge_amp_index = int(np.argmin(np.abs(result.freqs1 - 20.0)))
    coupled = np.abs(result.pac[amp_index, phase_index]).mean()
    uncoupled_amp = np.abs(result.pac[edge_amp_index, phase_index]).mean()
    assert coupled > 5 * uncoupled_amp
    assert eegprep.pac is pac


_PAC_GRID = {"freqs": [20, 40], "freqphase": 10, "nfreqs": 4, "timesout": list(range(-200, 1001, 50))}


@pytest.fixture
def pac_epochs():
    return pop_select(pop_loadset(str(_SAMPLE_EPOCHS)), trial=list(range(1, 21)))


@pytest.mark.parametrize(
    ("removed", "expected"),
    [
        ([1], [54.244149, 44.33716, 29.827191, 1.6193878]),
        ([1, 3], [56.166869, 34.311057, 37.804294, 9.2392782]),
    ],
)
def test_std_pac_rmcomps_matches_matlab(pac_epochs, removed, expected):
    values = std_pac(pac_epochs, channels1=[1], channels2=[2], rmcomps=removed, **_PAC_GRID)[0]
    magnitudes = np.abs(np.squeeze(values))
    np.testing.assert_allclose(magnitudes[range(4), [0, 8, 16, 24]], expected, atol=MATLAB_TEST_EPSILON, rtol=0)


def test_std_pac_interp_keeps_recorded_channels(pac_epochs):
    locations = pac_epochs["chanlocs"]
    options = dict(channels1=[1], channels2=[2], **_PAC_GRID)
    expected = std_pac(pac_epochs, **options)[0]
    for target in (locations, locations[:2]):
        actual = std_pac(pac_epochs, interp=target, **options)[0]
        np.testing.assert_array_equal(actual, expected)
    with pytest.raises(TypeError, match="channel locations"):
        std_pac(pac_epochs, interp=[1, 2], **options)


def test_std_pac_interp_tracks_channels_after_reordering(pac_epochs):
    locations = pac_epochs["chanlocs"]
    eeg = pop_select(pac_epochs, nochannel=["FPz"])
    expected = std_pac(eeg, channels1="F3", channels2="Fz", **_PAC_GRID)[0]
    fz = locations[3]
    alternate = {**fz, "labels": "FZ", "X": fz["X"] + 1}
    for target in (locations, [alternate]):
        for amp, phase in (("F3", "Fz"), ("F3", "FZ"), ([2], [3])):
            actual = std_pac(eeg, channels1=amp, channels2=phase, interp=target, **_PAC_GRID)[0]
            np.testing.assert_array_equal(actual, expected)

    options = dict(channels1="FPz", channels2="Fz", **_PAC_GRID)
    interpolated = eeg_interp(eeg, locations, "spherical")
    actual = std_pac(eeg, interp=locations, **options)[0]
    np.testing.assert_array_equal(actual, std_pac(interpolated, **options)[0])


@pytest.mark.parametrize("stored", [True, False])
def test_std_pac_components_ignore_channel_options(pac_epochs, stored):
    if not stored:
        pac_epochs["icaact"] = []
    options = dict(components1=[1], components2=[2], **_PAC_GRID)
    expected = std_pac(pac_epochs, **options)[0]
    actual = std_pac(pac_epochs, rmcomps=[1], interp=pac_epochs["chanlocs"], **options)[0]
    np.testing.assert_array_equal(actual, expected)


def test_std_pac_default_and_mixed_sources_use_original_ica(pac_epochs):
    eeg = {
        **pac_epochs,
        "icaact": [],
        "icaweights": pac_epochs["icaweights"][:2],
        "icawinv": pac_epochs["icawinv"][:, :2],
    }
    options = dict(rmcomps=np.array([1]), interp=eeg["chanlocs"], **_PAC_GRID)
    np.testing.assert_array_equal(std_pac(eeg, **options)[0], std_pac(eeg, **_PAC_GRID)[0])

    cleaned = {**eeg, "data": eeg_getdatact(eeg, rmcomps=[1]), "icaact": component_activations(eeg)}
    actual = std_pac(eeg, channels1=[1], components2=[1], **options)[0]
    expected = std_pac(cleaned, channels1=[1], components2=[1], **_PAC_GRID)[0]
    np.testing.assert_array_equal(actual, expected)


def test_std_pac_channel_history_replays_without_mutating_input(pac_epochs):
    locations = pac_epochs["chanlocs"]
    eeg = pop_select(pac_epochs, nochannel=["FPz"])
    original = deepcopy(eeg)
    options = dict(channels1="FPz", channels2="F3", **_PAC_GRID)
    values, *_, command = std_pac(eeg, interp=locations, rmcomps=[1], return_com=True, **options)
    cleaned = {**original, "data": eeg_getdatact(original, rmcomps=[1])}
    expected = std_pac(eeg_interp(cleaned, locations, "spherical"), **options)[0]
    np.testing.assert_array_equal(values, expected)
    namespace = {"EEG": eeg, "std_pac": std_pac}
    exec(command, namespace)
    np.testing.assert_array_equal(namespace["PACDATA"], expected)
    for field in ("data", "icaact", "icachansind"):
        np.testing.assert_array_equal(eeg[field], original[field])
    assert [loc["labels"] for loc in eeg["chanlocs"]] == [loc["labels"] for loc in original["chanlocs"]]


def test_std_pac_study_refuses_channel_options(pac_epochs):
    for option in ({"rmcomps": [1]}, {"interp": list(pac_epochs["chanlocs"])}):
        with pytest.raises(NotImplementedError, match="STUDY"):
            std_pac({"datasetinfo": []}, [pac_epochs], **option)


def test_std_pac_rejects_two_shared_times(epochs):
    eeg = pop_select(epochs, trial=list(range(1, 21)), point=[101, 165])
    with pytest.raises(ValueError, match="^Less than 10 common data points$"):
        std_pac(eeg, channels1=[1], channels2=[2], freqs=[20, 40], freqphase=[10], nfreqs=4, ntimesout=8)


def _wavelet_pac(epochs, n, **options):
    eeg = pop_select(epochs, trial=list(range(1, 21)), point=[101, 101 + n])
    return pac(
        eeg["data"][0],
        eeg["data"][1],
        eeg["srate"],
        freqs=[20, 40],
        freqs2=[10],
        wavelet=8,
        wavelet2=3,
        freqscale="log",
        padratio=1,
        nfreqs=4,
        tlimits=[1000 * eeg["xmin"], 1000 * eeg["xmax"]],
        **options,
    )


@pytest.mark.parametrize(
    "n, ntimesout, subwin",
    [(64, 2, None), (66, 200, None), (67, 200, [-100, 78.125]), (67, 200, [-100, 0])],
)
def test_pac_rejects_unequal_grids_with_too_few_shared_times(epochs, n, ntimesout, subwin):
    with pytest.raises(ValueError, match="^Less than 10 common data points$"):
        _wavelet_pac(epochs, n, ntimesout=ntimesout, subwin=subwin)


def test_pac_accepts_nine_identical_times_after_windowing(epochs):
    result = _wavelet_pac(epochs, 67, ntimesout=200, subwin=[0, 78.125])
    np.testing.assert_array_equal(result.times, 7.8125 * np.arange(1, 10))


@pytest.mark.parametrize("n, count", [(67, 10), (68, 11)])
def test_pac_intersection_matches_explicit_shared_times(epochs, n, count):
    result = _wavelet_pac(epochs, n, ntimesout=200)
    shared = _wavelet_pac(epochs, n, timesout=3.90625 + 7.8125 * np.arange(count))

    assert result.times.size == count
    for field in ("times", "freqs1", "freqs2", "alltf_x", "alltf_y", "pac"):
        np.testing.assert_array_equal(getattr(result, field), getattr(shared, field), err_msg=field)


def test_std_pac_computes_study_cache_and_std_pacplot_reads_it():
    study, alleeg = _study_pair()

    pacdata, times, freqs, params, dataset_command = std_pac(
        alleeg[0],
        channels1=[1],
        channels2=[1],
        freqs=[20, 40],
        freqphase=[6],
        nfreqs=4,
        ntimesout=200,
        return_com=True,
    )
    study, alleeg, study_command = std_pac(
        study,
        alleeg,
        channels1=[1],
        channels2=[1],
        freqs=[20, 40],
        freqphase=[6],
        nfreqs=4,
        ntimesout=200,
        return_com=True,
    )
    _study, read_data, read_times, read_freqs = std_readpac(study, alleeg, channels1=[1], channels2=[1])
    _study, plot_data, plot_times, plot_freqs, figure, plot_command = std_pacplot(
        study, alleeg, channels1=[1], return_com=True
    )

    assert pacdata.shape == (1, 1, freqs.size, times.size)
    assert params["freqphase"] == [6.0]
    assert np.asarray(study["changrp"][0]["pacdata"]).shape == (2, freqs.size, times.size)
    np.testing.assert_allclose(read_data[0], study["changrp"][0]["pacdata"])
    np.testing.assert_allclose(plot_data[0], read_data[0])
    np.testing.assert_allclose(read_times, plot_times)
    np.testing.assert_allclose(read_freqs, plot_freqs)
    assert study["changrp"][0]["measureinfo"]["pac"]["channels2"] == [1]
    assert dataset_command.startswith("PACDATA, PACTIMES, PACFREQS, PARAMETERS = std_pac(")
    assert study_command.startswith("STUDY, ALLEEG = std_pac(")
    assert plot_command.startswith("STUDY, PACDATA, PACTIMES, PACFREQS, FIGURE = std_pacplot(")
    ast.parse(dataset_command)
    ast.parse(study_command)
    ast.parse(plot_command)
    assert eegprep.std_pac is std_pac
    assert eegprep.std_pacplot is std_pacplot
    assert eegprep.std_readpac is std_readpac
    plt.close(figure)


def test_std_readpac_reads_and_slices_eegprep_owned_channel_cache():
    study, alleeg = _study_pair()
    raw = np.arange(2 * 4 * 5, dtype=float).reshape(2, 4, 5)
    study["changrp"] = [
        {
            "name": "Ch1",
            "channels": ["Ch1"],
            "inds": [1],
            "pacdata": raw,
            "pacfreqs": [4.0, 8.0, 12.0, 16.0],
            "pactimes": [-100.0, 0.0, 100.0, 200.0, 300.0],
        }
    ]

    _study, pacdata, pactimes, pacfreqs = std_readpac(
        study,
        alleeg,
        channels=[1],
        timerange=[0.0, 200.0],
        freqrange=[8.0, 16.0],
    )

    np.testing.assert_allclose(pacdata[0], raw[:, 1:4, 1:4])
    np.testing.assert_allclose(pactimes, [0.0, 100.0, 200.0])
    np.testing.assert_allclose(pacfreqs, [8.0, 12.0, 16.0])


def _change_datasets(study, alleeg, subjects, removed):
    if removed:
        alleeg, _ = pop_delset(alleeg, 1)
        return std_checkset(study, alleeg)
    return study, [alleeg[0], subjects[2]]


def _fresh_groups(alleeg, channels1, options):
    fresh, datasets = pop_study(None, deepcopy(alleeg), name="Fresh")
    fresh, _ = std_pac(fresh, datasets, channels1=channels1, recompute="on", **options)
    return fresh["changrp"]


def _fresh_pacdata(alleeg, channels1):
    return [np.asarray(group["pacdata"]) for group in _fresh_groups(alleeg, channels1, _PAC_OPTIONS)]


@pytest.mark.parametrize("removed", [True, False])
def test_std_pac_recomputes_after_dataset_removed_or_replaced(study_subjects, removed):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    study, alleeg = _change_datasets(study, alleeg, study_subjects, removed)

    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)

    expected = _fresh_pacdata(alleeg, [1])[0]
    group = study["changrp"][0]
    np.testing.assert_array_equal(group["pacdata"], expected)
    assert len(group["pacdata"]) == len(alleeg)
    assert group["sets"] == list(range(1, len(alleeg) + 1))
    np.testing.assert_array_equal(std_readpac(study, alleeg, channels=[1])[1][0], expected)


def test_std_pac_reuses_cache_for_unchanged_datasets(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    original = np.asarray(study["changrp"][0]["pacdata"])
    study["changrp"][0]["pacdata"] = (original + 1000).tolist()

    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    np.testing.assert_array_equal(study["changrp"][0]["pacdata"], original + 1000)

    study, alleeg = std_pac(study, alleeg, channels1=[1], recompute="on", **_PAC_OPTIONS)
    np.testing.assert_array_equal(study["changrp"][0]["pacdata"], original)


def test_std_pac_recomputes_after_std_precomp_on_new_datasets(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    study, alleeg = _change_datasets(study, alleeg, study_subjects, removed=False)
    study, alleeg = std_precomp(study, alleeg, [1], erp="on")

    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)

    np.testing.assert_array_equal(study["changrp"][0]["pacdata"], _fresh_pacdata(alleeg, [1])[0])


def test_stale_pac_of_other_channels_is_refused_then_dropped(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1, 2], **_PAC_OPTIONS)
    study, alleeg = _change_datasets(study, alleeg, study_subjects, removed=False)
    study, alleeg = std_checkset(study, alleeg)
    with pytest.raises(ValueError, match="std_pac"):
        std_readpac(study, alleeg, channels=[1])

    study, alleeg = std_precomp(study, alleeg, [1], erp="on")
    with pytest.raises(ValueError, match="std_pac"):
        std_readpac(study, alleeg, channels=[2])

    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    other = study["changrp"][1]
    assert "pacdata" not in other
    assert "pac" not in other["measureinfo"]["computed"]
    np.testing.assert_array_equal(std_readpac(study, alleeg, channels=[1])[1][0], _fresh_pacdata(alleeg, [1])[0])
    std_pacplot(study, alleeg, noplot="on")


@pytest.mark.parametrize("filename", ["pac.study", "pac.json"])
def test_std_pac_reuses_cache_after_save_and_reload(study_subjects, tmp_path, filename):
    datasets = []
    for index, subject in enumerate(study_subjects[:2], start=1):
        pop_saveset(subject, str(tmp_path / f"s{index}.set"))
        datasets.append(pop_loadset(str(tmp_path / f"s{index}.set")))
    study, alleeg = pop_study(None, datasets, name="Saved")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    changed = np.asarray(study["changrp"][0]["pacdata"]) + 1000
    study["changrp"][0]["pacdata"] = changed.tolist()
    pop_savestudy(study, alleeg, filename=filename, filepath=tmp_path)

    study, alleeg = pop_loadstudy(filename, filepath=tmp_path)
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)

    np.testing.assert_allclose(study["changrp"][0]["pacdata"], changed)
    options = {**_PAC_OPTIONS, "freqs": [25, 45]}
    study, alleeg = std_pac(study, alleeg, channels1=[1], **options)
    fresh = _fresh_groups(alleeg, [1], options)[0]
    for field in ("pacdata", "pacfreqs"):
        np.testing.assert_allclose(study["changrp"][0][field], fresh[field])


_PAC_FIELDS = ("pacdata", "pacfreqs", "pactimes", "pacphasefreqs", "pacchannels2")


@pytest.mark.parametrize(
    "change",
    [
        {"freqs": [25, 45]},
        {"freqphase": [12]},
        {"channels2": [3]},
        {"nfreqs": 6},
        {"timerange": [0, 20]},
        {"freqrange": [25, 40]},
    ],
)
def test_std_pac_recomputes_after_change_of_request(study_subjects, change):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    options = {**_PAC_OPTIONS, **change}

    study, alleeg = std_pac(study, alleeg, channels1=[1], **options)

    fresh = _fresh_groups(alleeg, [1], options)[0]
    group = study["changrp"][0]
    for field in _PAC_FIELDS:
        np.testing.assert_array_equal(group[field], fresh[field])
    _study, pacdata, _times, pacfreqs = std_readpac(study, alleeg, channels=[1])
    np.testing.assert_array_equal(pacdata[0], fresh["pacdata"])
    np.testing.assert_array_equal(pacfreqs, fresh["pacfreqs"])


def test_std_pac_reuses_cache_for_same_request_written_another_way(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    changed = np.asarray(study["changrp"][0]["pacdata"]) + 1000
    study["changrp"][0]["pacdata"] = changed.tolist()
    label = alleeg[0]["chanlocs"][1]["labels"]
    options = {**_PAC_OPTIONS, "freqs": np.array([20.0, 40.0]), "channels2": [label]}

    study, alleeg = std_pac(study, alleeg, channels1=[1], plot="on", **options)
    plt.close("all")

    np.testing.assert_array_equal(study["changrp"][0]["pacdata"], changed)


def test_std_readpac_refuses_channels_computed_with_different_requests(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1, 2], **_PAC_OPTIONS)
    kept = deepcopy(study["changrp"][1])
    options = {**_PAC_OPTIONS, "freqs": [25, 45]}

    study, alleeg = std_pac(study, alleeg, channels1=[1], **options)

    other = study["changrp"][1]
    for field in ("pacdata", "pacfreqs"):
        np.testing.assert_array_equal(other[field], kept[field])
    np.testing.assert_array_equal(std_readpac(study, alleeg, channels=[2])[1][0], kept["pacdata"])
    with pytest.raises(ValueError, match="parameters"):
        std_readpac(study, alleeg, channels=[1, 2])
    with pytest.raises(ValueError, match="parameters"):
        std_pacplot(study, alleeg, noplot="on")

    study, alleeg = std_pac(study, alleeg, channels1=[1, 2], **options)
    _study, pacdata, _times, _freqs = std_readpac(study, alleeg, channels=[1, 2])
    for values, fresh in zip(pacdata, _fresh_groups(alleeg, [1, 2], options), strict=True):
        np.testing.assert_array_equal(values, fresh["pacdata"])


def test_std_pac_recomputes_cache_without_recorded_request(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="Original")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    original = np.asarray(study["changrp"][0]["pacdata"])
    study["changrp"][0]["pacdata"] = (original + 1000).tolist()
    del study["changrp"][0]["measureinfo"]["pac"]["request"]

    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)

    np.testing.assert_array_equal(study["changrp"][0]["pacdata"], original)


def _reorder_channels(eeg: dict, labels: list[str]) -> dict:
    selected = pop_select(eeg, channel=labels)
    locs = list(selected["chanlocs"])
    by_label = {str(loc["labels"]).lower(): index for index, loc in enumerate(locs)}
    order = [by_label[label.lower()] for label in labels]
    selected["data"] = np.asarray(selected["data"])[order, ...]
    selected["chanlocs"] = [deepcopy(locs[index]) for index in order]
    for field in ("icaact", "icawinv", "icasphere", "icaweights", "icachansind"):
        selected[field] = []
    return selected


@pytest.mark.parametrize("reverse_datasets", [False, True])
def test_std_pac_matches_channels_by_label_when_montage_order_differs(reverse_datasets):
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    first = _reorder_channels(
        pop_select(eeg, trial=list(range(1, 21))),
        ["Fz", "Cz", "Pz", "Oz"],
    )
    second = _reorder_channels(
        pop_select(eeg, trial=list(range(21, 41))),
        ["Pz", "Fz", "Cz", "Oz"],
    )
    first.update(setname="Set 1", subject="S01")
    second.update(setname="Set 2", subject="S02")
    datasets = [second, first] if reverse_datasets else [first, second]
    options = {**_PAC_OPTIONS, "channels2": ["Fz", "Pz"]}

    study, alleeg = pop_study(None, deepcopy(datasets), name="Reordered")
    study, alleeg = std_pac(study, alleeg, channels1=["Cz"], **options)

    assert [group["name"] for group in study["changrp"]] == ["Cz"]
    stored = np.abs(np.asarray(study["changrp"][0]["pacdata"]))
    read_back = np.abs(std_readpac(study, alleeg, channels=["Cz"])[1][0])
    np.testing.assert_array_equal(read_back, stored)
    for row_index, dataset in enumerate(datasets):
        alone, _, _, _ = std_pac(dataset, channels1=["Cz"], **options)
        np.testing.assert_allclose(stored[row_index], np.abs(np.squeeze(alone, axis=0)))


@pytest.mark.parametrize(
    ("channels1", "channels2"),
    [
        ([2], [1]),
        (["Fz"], ["Cz"]),
    ],
)
def test_std_pac_raises_when_selected_channel_is_missing_from_dataset(channels1, channels2):
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    first = pop_select(eeg, channel=["Fz", "Cz", "Pz", "Oz"], trial=list(range(1, 21)), point=[100, 164])
    second = pop_select(eeg, channel=["Fz", "Pz", "Oz"], trial=list(range(21, 41)), point=[100, 164])
    first["subject"], second["subject"] = "S01", "S02"
    prior_changrp = [{"name": "Fz", "channels": ["Fz"], "inds": [1]}]
    study = {"datasetinfo": [], "changrp": deepcopy(prior_changrp)}

    with pytest.raises(ValueError, match=r"Cz \(dataset 2\)"):
        std_pac(
            study,
            [first, second],
            channels1=channels1,
            channels2=channels2,
            freqs=[20, 30],
            freqphase=6,
            cycles=[3, 0.5],
        )

    assert study["changrp"] == prior_changrp


def test_std_pac_updates_existing_channel_group_by_name_and_keeps_erp():
    eeg = pop_loadset(str(_SAMPLE_EPOCHS))
    first = _reorder_channels(
        pop_select(eeg, trial=list(range(1, 21)), point=[100, 164]),
        ["Pz", "Fz", "Cz", "Oz"],
    )
    second = _reorder_channels(
        pop_select(eeg, trial=list(range(21, 41)), point=[100, 164]),
        ["Fz", "Cz", "Pz", "Oz", "FPz"],
    )
    first.update(setname="Set 1", subject="S01")
    second.update(setname="Set 2", subject="S02")
    study, alleeg = pop_study(None, [first, second], name="GroupByName")
    study, alleeg = std_precomp(study, alleeg, ["Cz", "Fz"], erp="on")
    _, expected_erp, expected_times, _ = std_readdata(study, alleeg, datatype="erp", channels=["Cz", "Fz"])

    options = {**_PAC_OPTIONS, "channels2": ["Fz"]}
    study, alleeg = std_pac(study, alleeg, channels1=["Cz"], **options)

    assert [group["name"] for group in study["changrp"]] == ["Cz", "Fz"]
    assert "pacdata" in study["changrp"][0]
    assert "pacdata" not in study["changrp"][1]
    assert study["changrp"][0]["inds"] == [2]
    _, actual_erp, actual_times, _ = std_readdata(study, alleeg, datatype="erp", channels=["Cz", "Fz"])
    for actual, expected in zip(actual_erp, expected_erp, strict=True):
        np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_times, expected_times)


def test_std_pac_preserves_erp_contributor_list_after_dataset_removal(study_subjects):
    study, alleeg = pop_study(None, deepcopy(study_subjects), name="Contributors")
    study, alleeg = std_precomp(study, alleeg, ["Cz"], erp="on")
    alleeg, _ = pop_delset(alleeg, 1)
    study, alleeg = std_checkset(study, alleeg)
    _, expected_erp, expected_times, _ = std_readdata(study, alleeg, datatype="erp", channels=["Cz"])

    study, alleeg = std_pac(study, alleeg, channels1=["Cz"], **_PAC_OPTIONS)

    group = study["changrp"][0]
    assert len(group["measureinfo"]["datasets"]) == len(group["erpdata"]) == 3
    assert group["sets"] == [1, 2, 3]
    _, actual_erp, actual_times, _ = std_readdata(study, alleeg, datatype="erp", channels=["Cz"])
    np.testing.assert_array_equal(actual_erp[0], expected_erp[0])
    np.testing.assert_array_equal(actual_times, expected_times)


def test_std_pac_recomputes_legacy_numeric_channels2_request(study_subjects):
    study, alleeg = pop_study(None, study_subjects[:2], name="LegacyRequest")
    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)
    group = study["changrp"][0]
    original = np.asarray(group["pacdata"])
    legacy_request = json.loads(group["measureinfo"]["pac"]["request"])
    legacy_request["channels2"] = [2]
    group["measureinfo"]["pac"]["request"] = json.dumps(legacy_request, sort_keys=True)
    group["pacdata"] = (original + 1000).tolist()

    study, alleeg = std_pac(study, alleeg, channels1=[1], **_PAC_OPTIONS)

    np.testing.assert_array_equal(study["changrp"][0]["pacdata"], original)


def _coupled_trials(n_samples: int = 128):
    srate = 128
    times = np.arange(n_samples) / srate
    phase = np.column_stack(
        [
            np.sin(2 * np.pi * 6 * times),
            np.sin(2 * np.pi * 6 * times + 0.4),
            np.sin(2 * np.pi * 6 * times + 0.8),
        ]
    )
    amp = np.column_stack(
        [
            (1.0 + 0.5 * np.sin(2 * np.pi * 6 * times + offset)) * np.sin(2 * np.pi * 30 * times)
            for offset in (0.0, 0.4, 0.8)
        ]
    )
    return amp, phase, srate


def _study_pair():
    first = create_test_eeg(n_channels=2, n_samples=128, n_trials=3, srate=128)
    first.update({"setname": "one", "subject": "S01", "condition": "target"})
    second = deepcopy(first)
    second.update({"setname": "two", "subject": "S02", "condition": "standard"})
    second["data"] = second["data"] * 2.0
    return pop_study(None, [first, second], name="PAC cache study")
