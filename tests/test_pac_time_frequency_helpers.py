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
from scipy.io import savemat

import eegprep
from eegprep.functions.adminfunc.pop_delset import pop_delset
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


def _pac_clusters(folder, *subjects):
    datasets = [dict(subject=name, filename=f"{name}.set", filepath=str(folder), srate=250) for name in subjects]
    indices = list(range(1, len(subjects) + 1))
    study = dict(
        filename="S1.study",
        subject=list(subjects),
        datasetinfo=[dict(subject=name) for name in subjects],
        cluster=[dict(name=f"C{k}", setinds=[indices], allinds=[[k] * len(subjects)]) for k in (1, 2)],
    )
    return study, datasets


def _save_icapac(path, *, phase=10, offset=0, freqs=(20, 26, 34, 40), dtype=None, **pairs):
    times = (np.arange(-200, 1001, 50) + offset).astype(dtype)
    freqs = np.asarray(freqs, dtype=dtype)
    parameters = np.array(["freqphase", phase, "method", "mi"], dtype=object)
    savemat(path, dict(times=times, freqs=freqs, parameters=parameters, **pairs), appendmat=False)
    return times, freqs


def test_std_readpac_reads_complex_icapac_pair_without_changing_study_or_file(tmp_path):
    study, datasets = _pac_clusters(tmp_path, "S1")
    original = deepcopy(study)
    path = tmp_path / "S1.icapac"
    pair = np.arange(100, dtype=np.float32).reshape(4, 25) + 2j
    times, freqs = _save_icapac(path, comp1_2_pac=pair, comp2_1_pac=pair.conj())
    before = path.read_bytes()

    result, data, t, f = std_readpac(study, datasets, clusters1=1, clusters2=2, forceread="on")
    np.testing.assert_array_equal(data[0], pair[None].astype(np.complex128), strict=True)
    np.testing.assert_array_equal(t, times)
    np.testing.assert_array_equal(f, freqs)
    assert result["cluster"] == original["cluster"]
    assert study == original

    _, cropped, t, f = std_readpac(result, datasets, clusters1=1, clusters2=2, timerange=[0, 100], freqrange=[26, 26])
    np.testing.assert_array_equal(cropped[0], pair[None, 1:2, 4:7])
    np.testing.assert_array_equal(t, [0, 50, 100])
    np.testing.assert_array_equal(f, [26])
    assert path.read_bytes() == before


@pytest.mark.parametrize("shape", [(25, 1), (1, 25)])
def test_std_readpac_single_amplitude_frequency(tmp_path, shape):
    study, datasets = _pac_clusters(tmp_path, "S1")
    pair = np.arange(25, dtype=np.float32) + 2j
    times, _ = _save_icapac(tmp_path / "S1.icapac", freqs=[20], comp1_2_pac=pair.reshape(shape))

    _, data, t, f = std_readpac(study, datasets, clusters1=1, clusters2=2)
    np.testing.assert_array_equal(data[0], pair[None, None, :])
    np.testing.assert_array_equal(t, times)
    np.testing.assert_array_equal(f, [20])

    _, cropped, t, f = std_readpac(study, datasets, clusters1=1, clusters2=2, timerange=[0, 100])
    np.testing.assert_array_equal(cropped[0], pair[None, None, 4:7])
    np.testing.assert_array_equal(t, [0, 50, 100])
    np.testing.assert_array_equal(f, [20])


def test_std_readpac_rejects_misshapen_single_frequency_pair(tmp_path):
    study, datasets = _pac_clusters(tmp_path, "S1")
    _save_icapac(tmp_path / "S1.icapac", freqs=[20], comp1_2_pac=np.ones((5, 5)))
    with pytest.raises(ValueError, match="comp1_2_pac does not match"):
        std_readpac(study, datasets, clusters1=1, clusters2=2)


@pytest.mark.parametrize("saved_phase", [1, 2])
@pytest.mark.parametrize(("amp", "phase"), [(1, 1), (1, 2), (2, 1)])
def test_std_readpac_reads_icapac_when_study_has_eeglab_cells(tmp_path, saved_phase, amp, phase):
    study, datasets = _pac_clusters(tmp_path, "S1")
    pairs = {f"comp{i}_{j}_pac": np.full((4, 25), i + j * 1j, np.complex64) for i, j in [(1, 1), (1, 2), (2, 1)]}
    times, freqs = _save_icapac(tmp_path / "S1.icapac", **pairs)
    # EEGLAB stores pacdata{phase}{condition, group} and leaves the other cluster empty.
    cells = np.empty(saved_phase, dtype=object)
    cells.fill([])
    cells[-1] = np.empty(1, dtype=object)
    cells[-1][0] = pairs[f"comp1_{saved_phase}_pac"]
    study["cluster"][0].update(pacdata=cells, pactimes=times, pacfreqs=freqs)
    study["cluster"][1].update(pacdata=[], pactimes=[], pacfreqs=[])
    path = tmp_path / "S1.study"
    savemat(path, {"STUDY": study}, appendmat=False)
    loaded, _ = pop_loadstudy(path, load_datasets=False)

    _, data, t, f = std_readpac(loaded, datasets, clusters1=amp, clusters2=phase)
    np.testing.assert_array_equal(data[0], pairs[f"comp{amp}_{phase}_pac"][None])
    np.testing.assert_array_equal(t, times)
    np.testing.assert_array_equal(f, freqs)
    with pytest.raises(NotImplementedError, match="recompute"):
        std_readpac(loaded, datasets, clusters1=amp, clusters2=phase, recompute="on")


def test_std_readpac_prefers_numeric_cluster_cache_unless_forced(tmp_path):
    study, datasets = _pac_clusters(tmp_path, "S1")
    pair = np.ones((4, 25))
    times, freqs = _save_icapac(tmp_path / "S1.icapac", comp1_2_pac=pair)
    cached = pair[None] + 1
    study["cluster"][0].update(pacdata=cached, pactimes=times, pacfreqs=freqs, pacchannels2=[2])

    _, data, _, _ = std_readpac(study, datasets, clusters1=1, clusters2=2)
    np.testing.assert_array_equal(data[0], cached)
    _, forced, _, _ = std_readpac(study, datasets, clusters1=1, clusters2=2, forceread="on")
    np.testing.assert_array_equal(forced[0], pair[None])


def test_std_readpac_icapac_pairs_follow_subject_then_phase_then_amplitude(tmp_path):
    study, datasets = _pac_clusters(tmp_path, "S1", "S10")
    study["subject"].reverse()
    for cluster, components in zip(study["cluster"], ([1, 3, 1], [2, 4, 2]), strict=True):
        cluster.update(setinds=[np.array([1, 1, 2])], allinds=[np.array(components)])
    pairs = {
        f"comp{amp}_{phase}_pac": np.full((4, 25), 10 * amp + phase, np.float32) for amp in (1, 3) for phase in (2, 4)
    }
    _save_icapac(tmp_path / "S1.icapac", **pairs, offset=1)
    times, _ = _save_icapac(tmp_path / "S10.icapac", comp1_2_pac=np.ones((4, 25)))

    _, data, t, _ = std_readpac(study, datasets, clusters1=1, clusters2=2)
    np.testing.assert_array_equal(data[0][:, 0, 0], [1, 12, 32, 14, 34])
    np.testing.assert_array_equal(t, times)
    _, means, _, _ = std_readpac(study, datasets, clusters1=1, clusters2=2, onepersubj="on")
    np.testing.assert_array_equal(means[0][:, 0, 0], [1, 23])


@pytest.mark.parametrize("offsets", [(200, 201), (201, 200)])
def test_std_readpac_joins_unsigned_times_within_one_sample(tmp_path, offsets):
    # MATLAB v6 and v7 files store whole-number doubles as uint16, and loadmat returns them as such.
    study, datasets = _pac_clusters(tmp_path, "S1", "S10")
    pair = np.ones((4, 25))
    times, freqs = _save_icapac(tmp_path / "S1.icapac", offset=offsets[0], dtype=np.uint16, comp1_2_pac=pair)
    _save_icapac(tmp_path / "S10.icapac", offset=offsets[1], dtype=np.uint16, comp1_2_pac=2 * pair)

    _, data, t, f = std_readpac(study, datasets, clusters1=1, clusters2=2)
    np.testing.assert_array_equal(data[0], [pair, 2 * pair])
    np.testing.assert_array_equal(t, times.astype(float), strict=True)
    np.testing.assert_array_equal(f, freqs.astype(float), strict=True)


def test_std_readpac_icapac_rejects_missing_pairs_incompatible_files_and_multiple_cells(tmp_path):
    study, datasets = _pac_clusters(tmp_path, "S1", "S10")
    pair = np.ones((4, 25))
    _save_icapac(tmp_path / "S1.icapac", comp1_2_pac=pair)
    path = tmp_path / "S10.icapac"
    _save_icapac(path, comp2_1_pac=pair)
    with pytest.raises(ValueError, match="S10.icapac.*comp1_2_pac"):
        std_readpac(study, datasets, clusters1=1, clusters2=2)
    for options in (dict(phase=6), dict(offset=4)):
        _save_icapac(path, comp1_2_pac=pair, **options)
        with pytest.raises(ValueError, match="S10"):
            std_readpac(study, datasets, clusters1=1, clusters2=2)
    study["condition"] = ["A", "B"]
    with pytest.raises(NotImplementedError, match="condition"):
        std_readpac(study, datasets, clusters1=1, clusters2=2)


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
