"""Original STUDY workflows and additional generated-fixture Python tests."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from scipy.cluster import vq

import eegprep
from eegprep.functions.studyfunc.pop_corrmap import pop_corrmap
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.functions.studyfunc.std_precomp import std_precomp
from eegprep.functions.studyfunc.std_readdata import std_readdata
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.corrmap import corrmap
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_preclust import std_preclust
from eegprep.functions.studyfunc.std_selectdesign import std_selectdesign
from tests.eeglab_tests import eeglab_test
from tests.eeglab_tests.backend import call_matlab
from tests.eeglab_tests.gui import close_reference_gui


STUDYFUNC_ROOT = "unittesting_studyfunc"


def _reference(wrapper: str, test: str):
    source = f"{STUDYFUNC_ROOT}/{wrapper}/studyfunc_{wrapper}_wrapperTest.m"
    return eeglab_test(source, test)


def _deterministic_eeg(
    setname: str,
    subject: str,
    condition: str,
    *,
    offset: float = 0.0,
    n_channels: int = 4,
    n_components: int = 3,
) -> dict:
    srate = 64.0
    pnts = 128
    trials = 4
    seconds = np.arange(pnts, dtype=float) / srate
    data = np.empty((n_channels, pnts, trials), dtype=float)
    activations = np.empty((n_components, pnts, trials), dtype=float)
    for trial in range(trials):
        phase = trial * np.pi / 8
        for channel in range(n_channels):
            frequency = 6.0 + 2.0 * channel
            data[channel, :, trial] = np.sin(2 * np.pi * frequency * seconds + phase) + offset
        for component in range(n_components):
            frequency = 8.0 + 2.0 * component
            activations[component, :, trial] = np.sin(2 * np.pi * frequency * seconds + phase) + offset / 2
    mixing = np.zeros((n_channels, n_components), dtype=float)
    mixing[:n_components, :] = np.eye(n_components)
    weights = np.zeros((n_components, n_channels), dtype=float)
    weights[:, :n_components] = np.eye(n_components)
    chanlocs = []
    for channel in range(n_channels):
        angle = 2 * np.pi * channel / n_channels
        chanlocs.append(
            {
                "labels": f"Ch{channel + 1}",
                "theta": float(np.degrees(angle)),
                "radius": 0.35,
                "X": float(np.cos(angle)),
                "Y": float(np.sin(angle)),
                "Z": 0.0,
            }
        )
    dipoles = [
        {
            "posxyz": [float(component + 1), float((-1) ** component), float(component) / 2],
            "momxyz": [1.0, 0.0, 0.5],
            "rv": 0.05,
        }
        for component in range(n_components)
    ]
    return {
        "setname": setname,
        "subject": subject,
        "condition": condition,
        "group": "control",
        "session": 1,
        "run": 1,
        "data": data,
        "nbchan": n_channels,
        "pnts": pnts,
        "trials": trials,
        "srate": srate,
        "xmin": 0.0,
        "xmax": float(seconds[-1]),
        "times": seconds * 1000.0,
        "chanlocs": chanlocs,
        "icaact": activations,
        "icawinv": mixing,
        "icaweights": weights,
        "icasphere": np.eye(n_channels),
        "icachansind": list(range(n_channels)),
        "event": [
            {"type": "stim", "latency": trial * pnts + 1, "epoch": trial + 1, "urevent": trial + 1}
            for trial in range(trials)
        ],
        "urevent": [{"type": "stim", "latency": trial * pnts + 1, "epoch": trial + 1} for trial in range(trials)],
        "epoch": [{"event": [trial], "eventtype": ["stim"]} for trial in range(trials)],
        "dipfit": {"model": dipoles},
        "etc": {},
    }


def _study_pair(*, n_channels: int = 4, n_components: int = 3) -> tuple[dict, list[dict]]:
    datasets = [
        _deterministic_eeg("s01_target", "S01", "target", n_channels=n_channels, n_components=n_components),
        _deterministic_eeg(
            "s02_standard",
            "S02",
            "standard",
            offset=0.2,
            n_channels=n_channels,
            n_components=n_components,
        ),
    ]
    return pop_study(None, datasets, name="Generated N400 study")


def _corrmap_study(*, scales: tuple[float, float] = (4.0, 0.2)) -> tuple[dict, list[dict]]:
    template = np.array([-2.0, -1.0, -0.2, 0.5, 1.2, 2.0])
    alternating = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    biphasic = np.array([1.0, 0.0, -1.0, 1.0, 0.0, -1.0])
    unrelated = np.array([-0.5, 0.5, 1.0, -1.0, 0.5, -0.5])
    near_template = template + np.array([0.1, -0.05, 0.03, -0.04, 0.02, -0.08])
    inverse_maps = (
        np.column_stack([template, alternating, biphasic]),
        np.column_stack([alternating, -scales[0] * template, unrelated]),
        np.column_stack([biphasic, unrelated, scales[1] * near_template]),
        np.column_stack([alternating, biphasic, unrelated]),
    )
    datasets = []
    for dataset_index, maps in enumerate(inverse_maps, start=1):
        eeg = _deterministic_eeg(
            f"corrmap_{dataset_index}",
            f"S{dataset_index:02d}",
            "target",
            n_channels=6,
            n_components=3,
        )
        eeg["icawinv"] = maps
        eeg["icaweights"] = np.linalg.pinv(maps)
        eeg["icasphere"] = np.eye(6)
        datasets.append(eeg)
    return pop_study(None, datasets, name="Generated CORRMAP study")


def test_pop_corrmap_matches_polarity_builds_cluster_and_is_scale_invariant():
    study, alleeg = _corrmap_study()

    result, matched_study, matched_datasets, command = pop_corrmap(
        study,
        alleeg,
        1,
        1,
        "chanlocs",
        "",
        "th",
        "auto",
        "ics",
        1,
        "title",
        "Cluster test2",
        "clname",
        "test2",
        "badcomps",
        "yes",
        "resetclusters",
        "off",
        return_com=True,
    )

    second_pairs = dict(zip(result["output"]["sets"][1], result["output"]["ics"][1], strict=True))
    second_polarities = dict(zip(result["output"]["sets"][1], result["output"]["polarity"][1], strict=True))
    # Direct output from CORRMAP 6d1b06e on these maps is first-pass sets
    # [2, 3], components [2, 3], then second-pass sets/components [1, 2, 3].
    assert second_pairs == {1: 1, 2: 2, 3: 3}
    assert second_polarities == {1: 1, 2: -1, 3: 1}
    np.testing.assert_array_equal(result["output"]["sets"][0], [2, 3])
    np.testing.assert_array_equal(result["output"]["ics"][0], [2, 3])
    np.testing.assert_allclose(result["corr"]["abs_values"][0][:3], [1.0, 0.9993692940674627, 0.5046949386828399])
    np.testing.assert_array_equal(result["clust"]["sets"]["absent"][0], [1, 4])
    np.testing.assert_array_equal(result["clust"]["sets"]["absent"][1], [4])
    assert result["clust"]["best_th"] == 0.95
    assert result["clust"]["similarity"] > 0.999

    child = matched_study["cluster"][1]
    assert child["name"] == "test2 1"
    assert child["algorithm"][0] == "correlation (CORRMAP)"
    assert dict(zip(child["sets"][0], child["comps"], strict=True)) == second_pairs
    assert matched_study["cluster"][0]["child"] == ["test2 1"]
    assert [eeg.get("badcomps", []) for eeg in matched_datasets] == [[1], [2], [3], []]
    assert all("badcomps" not in eeg for eeg in alleeg)
    assert command.startswith("CORRMAP, STUDY, ALLEEG = pop_corrmap(")

    scaled_study, scaled_alleeg = _corrmap_study(scales=(400.0, 0.002))
    scaled, _study, _datasets = pop_corrmap(scaled_study, scaled_alleeg, 1, 1, th="auto", ics=1)
    np.testing.assert_allclose(result["output"]["average_plot"], scaled["output"]["average_plot"], atol=1e-12)


def test_corrmap_aligns_labelled_montages_and_rejects_unsupported_inputs():
    study, alleeg = _corrmap_study()
    expected, _study, _datasets = corrmap(study, alleeg, 1, 1, th=0.95, ics=1)
    permutation = np.array([5, 3, 1, 4, 2, 0])
    alleeg[1]["icawinv"] = np.asarray(alleeg[1]["icawinv"])[permutation]
    alleeg[1]["icaweights"] = np.linalg.pinv(alleeg[1]["icawinv"])
    alleeg[1]["chanlocs"] = [alleeg[1]["chanlocs"][index] for index in permutation]
    reordered_study, alleeg = pop_study(None, alleeg, name="Reordered CORRMAP study")

    actual, _study, _datasets = corrmap(reordered_study, alleeg, 1, 1, th=0.95, ics=1)

    np.testing.assert_allclose(actual["corr"]["abs_values"], expected["corr"]["abs_values"], atol=1e-12)
    np.testing.assert_allclose(actual["output"]["average_plot"], expected["output"]["average_plot"], atol=1e-12)
    with pytest.raises(ValueError, match="strictly between 0 and 1"):
        corrmap(study, alleeg, 1, 1, th=1.0)
    with pytest.raises(ValueError, match="1, 2, or 3"):
        corrmap(study, alleeg, 1, 1, ics=4)
    with pytest.raises(ValueError, match="template component"):
        corrmap(study, alleeg, 1, 4, th=0.8, ics=1)
    with pytest.raises(NotImplementedError, match="summary plotting"):
        corrmap(study, alleeg, 1, 1, th=0.8, ics=1, plot="on")


def _cell_row(*values):
    cells = np.empty((1, len(values)), dtype=object)
    for index, value in enumerate(values):
        cells[0, index] = value
    return cells


@_reference("pop_corrmap", "test_test_pop_corrmap")
@pytest.mark.gui
def test_reference_pop_corrmap(eeglab_backend, eeglab_sample_study):
    version = eeglab_backend("eeg_getversion")
    prefix = version[:2]
    if prefix.rstrip(".").isdigit() and float(prefix) > 9:
        study, alleeg = eeglab_sample_study
        eeglab_backend(
            "pop_corrmap",
            study,
            alleeg,
            1.0,
            1.0,
            chanlocs="",
            th="auto",
            ics=1.0,
            title="Cluster test2",
            clname="test2",
            badcomps="no",
            resetclusters="off",
            nargout=0,
        )


@_reference("std_editset", "test_test_std_editset")
@pytest.mark.gui
def test_reference_std_editset(eeglab_backend, eeglab_suite_root, request):
    directory = eeglab_suite_root / "unittesting_studyfunc/teststudy2/S02"
    matlab = request.config.getoption("--eeglab-backend") == "matlab"
    window = eeglab_backend("eeglab", nargout=0 if matlab else 1)
    # The pinned checkout is the source project's RootFolder.
    study, alleeg = eeglab_backend(
        "std_editset",
        np.empty((0, 0)),
        np.empty((0, 0)),
        commands=_cell_row(
            _cell_row("index", 1.0, "load", str(directory / "Ignore.set")),
            _cell_row("index", 2.0, "load", str(directory / "Probe.set")),
            _cell_row("index", 1.0, "subject", "S01"),
            _cell_row("index", 2.0, "subject", "S01"),
            _cell_row("index", 1.0, "condition", "ignore"),
            _cell_row("index", 2.0, "condition", "probe"),
        ),
        updatedat="off",
        nargout=2,
    )
    study = eeglab_backend(
        "std_makedesign",
        study,
        alleeg,
        1.0,
        "variable1",
        "condition",
        "variable2",
        "load",
        "name",
        "STUDY.design 1",
        "values1",
        _cell_row("ignore", "probe"),
        "values2",
        _cell_row(3.0, 5.0, 7.0),
        "subjselect",
        _cell_row("S01"),
    )
    eeglab_backend(
        "std_editset",
        study,
        alleeg,
        commands=_cell_row(_cell_row("remove", 2.0)),
        updatedat="off",
        nargout=2,
    )
    close_reference_gui(eeglab_backend, request, window=window)


@_reference("std_makedesign", "test_test_std_makedesign")
def test_reference_std_makedesign(eeglab_backend, eeglab_sample_study):
    study, alleeg = eeglab_sample_study
    subjects = _cell_row("S02", "S07", "S08", "S10")
    for index, name, values in (
        (1.0, "STUDY.design 1", _cell_row("non-synonyms", "synonyms")),
        (2.0, "Design 2 test", _cell_row("non-synonyms", _cell_row("non-synonyms", "synonyms"))),
    ):
        study = eeglab_backend(
            "std_makedesign",
            study,
            alleeg,
            index,
            "name",
            name,
            variable1="condition",
            variable2="",
            values1=values,
            subjselect=subjects,
        )
    designs = study["design"]
    if "cell" in designs.dtype.names:
        assert designs["cell"][0, 0].size == 8
        assert designs["cell"][0, 1].size == 8


def test_matlab_std_readdata_erpim_n400(eeglab_matlab_engine, eeglab_writable_study):
    path = eeglab_writable_study / "n400clustedit.study"
    params = {"nlines": 10.0, "smoothing": 10.0}
    image, times, _, subjects, conditions, labels = call_matlab(
        eeglab_matlab_engine, "eegprep_test_std_readdata_erpim", str(path), "channels", nargout=6, **params
    )
    study, alleeg = pop_loadstudy(path)
    labels = labels.ravel().tolist()
    study, _ = std_precomp(study, alleeg, labels, erpim="on", erpimparams=params)
    _, data, axis, _ = std_readdata(study, datatype="erpim", channels=labels)
    np.testing.assert_array_equal(axis, times.ravel())
    rows = {(info["subject"], info["condition"]): i for i, info in enumerate(study["datasetinfo"])}
    # Fp1, lines 1, 5, 10 at samples 1, 129, 384 from EEGLAB f958b876e, MATLAB R2025b.
    held = {
        ('S02', 'non-synonyms'): [
            [-3.9878852, -1.2111688, 1.9285622],
            [-7.4422956, -9.2387, -2.3933759],
            [33.984577, -13.506731, 10.572622],
        ],
        ('S05', 'non-synonyms'): [
            [-4.3862367, -5.3305717, -0.90903103],
            [0.8500591, -2.6268983, -4.38904],
            [-10.987267, -2.8137257, -10.131028],
        ],
        ('S07', 'non-synonyms'): [
            [-2.7477515, -0.01568367, -3.0526464],
            [-2.5183518, -2.2865448, -4.7485013],
            [0.8136736, 0.32100874, -3.8850203],
        ],
        ('S08', 'non-synonyms'): [
            [18.514053, -26.532366, 6.94684],
            [15.587269, -3.36344, -20.147778],
            [12.87114, -29.128263, -22.301844],
        ],
        ('S10', 'non-synonyms'): [
            [2.8627799, -5.186347, -2.0578194],
            [-3.970223, -4.66756, -3.135448],
            [-0.5848506, -5.0888104, -3.0001493],
        ],
        ('S02', 'synonyms'): [
            [61.2576, -5.7747846, 16.868273],
            [30.355343, -13.902296, 15.450598],
            [31.889067, -26.831266, 10.104308],
        ],
        ('S05', 'synonyms'): [
            [-3.9878852, -1.2111688, 1.9285622],
            [-7.4422956, -9.2387, -2.3933759],
            [33.984577, -13.506731, 10.572622],
        ],
        ('S07', 'synonyms'): [
            [-2.7445073, -0.8041632, -2.1732686],
            [1.9304241, -4.9804735, -3.197728],
            [-4.1161547, 0.8252006, 4.9218655],
        ],
        ('S08', 'synonyms'): [
            [7.5184803, 22.647402, -1.215204],
            [56.20439, 1.6773965, 11.1783],
            [-8.891266, 0.36136067, 1.7107482],
        ],
        ('S10', 'synonyms'): [
            [1.8177568, -1.9103398, -4.4149356],
            [-1.3625132, -5.2797227, -6.3200707],
            [-2.3291812, 0.72700185, -2.9711347],
        ],
    }
    assert rows.keys() == held.keys()
    step = float(np.spacing(np.float32(np.abs(image).max())))
    for cell, condition in enumerate(conditions.ravel()):
        for case, subject in enumerate(subjects.ravel()):
            key = (subject, condition)
            row = rows[key]
            actual = np.stack([channel[row] for channel in data], axis=-1)
            np.testing.assert_allclose(actual, image[..., case, cell], rtol=0, atol=step)
            fp1 = actual[:, :, labels.index("Fp1")]
            np.testing.assert_allclose(
                fp1[[0, 4, 9]][:, [0, 128, 383]], np.asarray(held[key], dtype=np.float32), rtol=0, atol=step
            )


def _read_writable_n400(backend, directory):
    study, alleeg = backend("pop_loadstudy", filename="n400clustedit.study", filepath=str(directory), nargout=2)
    study = backend("std_checkset", study, alleeg)
    assert Path(study["filepath"]).is_relative_to(directory)
    assert all(Path(path).is_relative_to(directory) for path in alleeg["filepath"].ravel())
    return study, alleeg


@pytest.mark.slow
@pytest.mark.matlab_oracle
@pytest.mark.parametrize(
    ("removal", "first_erp", "first_spec"),
    [
        # EEGLAB 7620314bc, R2025b, Fp1 of S02 in dataset order (synonyms, non-synonyms).
        ("rmclust", [35.98127746582031, 4.15236234664917], [63.766334533691406, 57.39588928222656]),
        ("rmicacomps", [6.8486528396606445, 1.479341983795166], [55.58690643310547, 56.46998977661133]),
    ],
)
def test_n400_precomp_removal(
    eeglab_backend, eeglab_writable_study, eeglab_options_directory, double_precision, removal, first_erp, first_spec
):
    eeglab_backend("pop_editoptions", option_single=0.0, nargout=0)
    erp, spec = eeglab_backend("eegprep_test_std_precomp_n400", str(eeglab_writable_study), removal, nargout=2)
    study, datasets = eegprep.pop_loadstudy("n400clustedit.study", filepath=eeglab_writable_study)
    if removal == "rmicacomps":
        for eeg in datasets:
            eeg["reject"]["gcompreject"] = np.isin(np.arange(1, 62), [1, 2])
    study, _ = eegprep.std_precomp(
        study,
        datasets,
        "channels",
        erp="on",
        spec="on",
        specparams={"specmode": "fft"},
        interp="on",
        recompute="on",
        **{removal: "on" if removal == "rmicacomps" else [3]},
    )
    for field, reference, fixed in (("erpdata", erp, first_erp), ("specdata", spec, first_spec)):
        data = np.stack([g[field] for g in study["changrp"]]).transpose(2, 0, 1)
        assert data.shape == reference.shape
        assert data.shape[1:] == (61, 10)
        np.testing.assert_array_equal(data[0, 0, [0, 5]].astype(np.float32), fixed)
        assert np.all(np.abs(data - reference) <= np.spacing(np.abs(reference).astype(np.float32)))


@pytest.mark.slow
@_reference("std_itcplot", "test_test_std_itcplot")
@pytest.mark.gui
def test_reference_std_itcplot(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_writable_n400(eeglab_backend, eeglab_writable_study)
    study = eeglab_backend("std_selectdesign", study, alleeg, 1.0)
    for selection in ("components", "channels"):
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            selection,
            recompute="on",
            interp="on",
            itc="on",
            erspparams=_cell_row(
                "cycles",
                np.array([[3.0, 0.8]]),
                "nfreqs",
                10.0,
                "ntimesout",
                10.0,
                "baseline",
                np.nan,
                "verbose",
                "off",
            ),
            nargout=2,
        )
    for options in (
        {"clusters": 3.0, "mode": "centroid"},
        {"clusters": 3.0, "mode": "comps"},
        {"clusters": 3.0, "comps": 4.0},
        {"channels": _cell_row("Cz")},
        {"channels": _cell_row("Cz"), "plotsubjects": "on"},
        {"channels": _cell_row("Cz"), "subject": "S02"},
    ):
        eeglab_backend("std_itcplot", study, alleeg, **options, nargout=0)
        close_reference_gui(eeglab_backend, request)


@pytest.mark.slow
@_reference("std_erspplot", "test_test_std_erspplot")
@pytest.mark.gui
def test_reference_std_erspplot(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_writable_n400(eeglab_backend, eeglab_writable_study)
    labels = alleeg["chanlocs"].flat[0]["labels"].ravel()
    channel, channels, all_channels = _cell_row(labels[15]), _cell_row(*labels[:4]), _cell_row(*labels)
    for selection in ("channels", "components"):
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            selection,
            savetrials="on",
            recompute="on",
            interp="on",
            ersp="on",
            itc="on",
            erspparams=_cell_row("ntimesout", 12.0, "nfreqs", 10.0, "verbose", "off"),
            nargout=2,
        )
    for store, options in (
        (True, {"clusters": np.array([[2.0, 3.0, 4.0]])}),
        (True, {"channels": channels}),
        (False, {"clusters": 2.0}),
        (False, {"clusters": 2.0, "comps": 1.0}),
        (False, {"channels": channel}),
        (False, {"channels": channel, "subject": study["subject"].flat[0]}),
        (False, {"channels": channel, "plotsubjects": "on"}),
        (True, {"channels": all_channels, "topofreq": 5.0, "topotime": 100.0}),
        (False, {"channels": all_channels, "condstats": "on", "topofreq": 5.0, "topotime": 100.0}),
        (
            False,
            {
                "channels": all_channels,
                "subject": study["subject"].flat[0],
                "topofreq": 5.0,
                "topotime": 100.0,
                "caxis": np.array([[-3.0, 3.0]]),
            },
        ),
    ):
        result = eeglab_backend("std_erspplot", study, alleeg, **options, nargout=int(store))
        if store:
            study = result
        close_reference_gui(eeglab_backend, request)


@pytest.mark.slow
@_reference("std_specplot", "test_test_std_specplot")
@pytest.mark.gui
def test_reference_std_specplot(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_writable_n400(eeglab_backend, eeglab_writable_study)
    labels = alleeg["chanlocs"].flat[0]["labels"].ravel()
    channel, all_channels = _cell_row(labels[15]), _cell_row(*labels)
    for selection in ("channels", "components"):
        kwargs = {"interp": "on"} if selection == "channels" else {}
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            selection,
            savetrials="on",
            recompute="on",
            spec="on",
            specparams=_cell_row("specmode", "fft"),
            nargout=2,
            **kwargs,
        )
    study = eeglab_backend("pop_statparams", study, "mode", "eeglab", "method", "param")
    for store, options in (
        (False, {"clusters": np.array([[2.0, 3.0, 4.0, 5.0]])}),
        (False, {"clusters": 3.0}),
        (False, {"clusters": 3.0, "comps": 1.0}),
        (False, {"clusters": 3.0, "condstats": "on"}),
        (False, {"clusters": 3.0, "condstats": "on", "plotconditions": "together"}),
        (False, {"clusters": 3.0, "condstats": "on", "plotconditions": "together", "threshold": 0.05}),
        (
            False,
            {"clusters": 3.0, "condstats": "on", "plotconditions": "together", "threshold": 0.05, "mcorrect": "fdr"},
        ),
        (False, {"channels": channel}),
        (False, {"channels": channel, "plotsubjects": "on"}),
        (False, {"channels": channel, "subject": study["subject"].flat[0], "plotconditions": "together"}),
        (False, {"channels": channel, "condstats": "on"}),
        (True, {"channels": all_channels}),
        (True, {"channels": all_channels, "plotconditions": "together", "condstats": "on"}),
        (False, {"channels": all_channels, "topofreq": 5.0}),
        (False, {"channels": all_channels, "condstats": "on", "topofreq": 5.0}),
    ):
        result = eeglab_backend("std_specplot", study, alleeg, **options, nargout=int(store))
        if store:
            study = result
        close_reference_gui(eeglab_backend, request)


@pytest.mark.slow
@pytest.mark.gui  # The original STUDY/precomputation chain can open MATLAB dialogs.
@_reference("std_precomp", "test_test_std_precomp")
def test_reference_std_precomp(eeglab_backend, eeglab_writable_study):
    for design_phase in (0, 1):
        # Source reloads the original STUDY between the two pairs of calls.
        study, alleeg = _read_writable_n400(eeglab_backend, eeglab_writable_study)
        if design_phase:
            study = eeglab_backend(
                "std_makedesign",
                study,
                alleeg,
                1.0,
                "variable1",
                "condition",
                "variable2",
                "",
                "name",
                "STUDY.design 1",
                "values1",
                _cell_row("non-synonyms", "synonyms"),
                "subjselect",
                _cell_row("S02", "S07", "S08", "S10"),
            )
            study = eeglab_backend(
                "std_makedesign",
                study,
                alleeg,
                2.0,
                "variable1",
                "condition",
                "variable2",
                "",
                "name",
                "Design 2 test",
                "values1",
                _cell_row("non-synonyms", _cell_row("non-synonyms", "synonyms")),
                "subjselect",
                _cell_row("S02"),
            )
            study["currentdesign"] = np.array([[2.0]])
            study = eeglab_backend("std_selectdesign", study, alleeg, 2.0)
        for selection in ("components", "channels"):
            ersp_parameters = ["cycles", np.array([[3.0, 0.8]]), "nfreqs", 2.0, "timesout", 30.0]
            if not design_phase:
                ersp_parameters.extend(("verbose", "off"))
            kwargs = {"scalp": "on"} if selection == "components" else {}
            study, alleeg = eeglab_backend(
                "std_precomp",
                study,
                alleeg,
                selection,
                recompute="on",
                erp="on",
                spec="on",
                specparams=_cell_row("specmode", "fft"),
                ersp="on",
                erspparams=_cell_row(*ersp_parameters),
                itc="on",
                nargout=2,
                **kwargs,
            )


@pytest.mark.slow
@pytest.mark.gui  # Preserve the original precomputation options, including dialog paths.
@_reference("std_preclust", "test_test_std_preclust")
def test_reference_std_preclust(eeglab_backend, eeglab_writable_study):
    study, alleeg = _read_writable_n400(eeglab_backend, eeglab_writable_study)
    study, alleeg = eeglab_backend(
        "std_precomp",
        study,
        alleeg,
        "components",
        savetrials="on",
        recompute="on",
        interp="on",
        erp="on",
        spec="on",
        specparams=_cell_row("specmode", "fft"),
        scalp="on",
        ersp="on",
        itc="on",
        erspparams=_cell_row("ntimesout", 12.0, "nfreqs", 10.0, "verbose", "off"),
        nargout=2,
    )
    empty = np.empty((0, 0))
    eeglab_backend(
        "std_preclust",
        study,
        alleeg,
        1.0,
        _cell_row("spec", "npca", 10.0, "norm", 1.0, "weight", 1.0, "freqrange", np.array([[3.0, 25.0]])),
        _cell_row("erp", "npca", 10.0, "norm", 1.0, "weight", 1.0, "timewindow", empty),
        _cell_row("scalp", "npca", 10.0, "norm", 1.0, "weight", 1.0, "abso", 1.0),
        _cell_row("dipoles", "norm", 1.0, "weight", 10.0),
        _cell_row("ersp", "npca", 10.0, "freqrange", empty, "timewindow", empty, "norm", 1.0, "weight", 1.0),
        _cell_row("itc", "npca", 10.0, "freqrange", empty, "timewindow", empty, "norm", 1.0, "weight", 1.0),
        _cell_row("finaldim", "npca", 10.0),
        nargout=2,
    )


@_reference("pop_clust", "test_test_pop_clust")
def test_reference_pop_clust(eeglab_backend, eeglab_sample_study, request):
    study, alleeg = eeglab_sample_study
    study = eeglab_backend("pop_clust", study, alleeg, algorithm="kmeanscluster", clus_num=10.0)
    if request.config.getoption("--eeglab-backend") == "matlab":
        available = (
            eeglab_backend("license", "checkout", "statistics_toolbox").item()
            and eeglab_backend("exist", "kmean").item()
        )
    else:
        # There is no MATLAB license on Python. Preserve the source's misspelled
        # kmean query in the real public/library namespaces, not corrected kmeans.
        available = any(getattr(module, "kmean", None) is not None for module in (eegprep, vq))
    request.node.user_properties.append(("eeglab_optional_kmeans_branch_entered", bool(available)))
    if available:
        eeglab_backend("pop_clust", study, alleeg, algorithm="kmeans", clus_num=10.0, outliers=3.0)


def test_std_selectdesign_scans_generated_designs_without_corrupting_component_membership():
    study, alleeg = _study_pair()
    study = std_makedesign(study, alleeg, 2, variable1="subject", values1=["S01"], name="S01")
    study = std_makedesign(study, alleeg, 3, variable1="subject", values1=["S02"], name="S02")
    study, alleeg = std_preclust(study, alleeg)
    original_pairs = (deepcopy(study["cluster"][0]["sets"]), deepcopy(study["cluster"][0]["comps"]))

    for design_index in range(1, 4):
        selected = std_selectdesign(study, alleeg, design_index)
        assert selected["currentdesign"] == design_index
        assert (selected["cluster"][0]["sets"], selected["cluster"][0]["comps"]) == original_pairs


def _count(value):
    if isinstance(value, (list, tuple)):
        return len(value)
    return int(np.asarray(value).size)


def _flat(value):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, (list, tuple)):
        return list(value)
    return list(np.asarray(value).ravel(order="F"))


def _legacy_membership_check(version: str) -> bool:
    # test_std_selectdesign.m indexes cluster membership when
    # str2num(eegvers(1:2)) <= 13. EEGLAB d0963be9 returns 'dev', so the
    # block does not run. A leading 0 is EEGPrep's package version.
    prefix = version[:2].rstrip(".")
    return prefix.isdigit() and 9 <= float(prefix) <= 13


@pytest.mark.parametrize("eeglab_sample_study", [("teststudy2", "stern2s.study")], indirect=True)
@_reference("std_selectdesign", "test_test_std_selectdesign")
def test_reference_std_selectdesign(eeglab_backend, eeglab_sample_study):
    study, alleeg = eeglab_sample_study
    version = eeglab_backend("eeg_getversion")
    for design_index in range(_count(study["design"])):
        design = _flat(study["design"])[design_index]
        skip_design = False
        if version.startswith("9"):
            for variable in _flat(design["variable"]):
                values = _flat(variable["value"])
                if any(np.asarray(value).dtype == object for value in values):
                    skip_design = True
                if (
                    values
                    and np.asarray(values[0]).dtype.kind in "biufc"
                    and any(np.asarray(value).size > 1 for value in values)
                ):
                    skip_design = True
            if any(np.asarray(_flat(cell["trials"])[0]).size == 0 for cell in _flat(design["cell"])):
                skip_design = True
        if skip_design:
            continue
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        if _legacy_membership_check(version):
            for cluster in _flat(study["cluster"]):
                for indices, sets in zip(_flat(cluster["allinds"]), _flat(cluster["setinds"]), strict=True):
                    for component, dataset_index in zip(
                        np.asarray(indices).ravel(), np.asarray(sets).ravel(), strict=True
                    ):
                        selected_set = _flat(_flat(study["design"])[design_index]["cell"])[int(dataset_index) - 1]
                        columns = np.flatnonzero(np.asarray(cluster["comps"]).ravel() == component)
                        dataset = np.asarray(selected_set["dataset"])
                        assert dataset.size == 0 or np.isin(dataset, np.asarray(cluster["sets"])[:, columns]).any(), (
                            "Clusters corrupted"
                        )


def test_shared_ica_corrmap():
    _, datasets = _corrmap_study()
    datasets.insert(1, dict(deepcopy(datasets[0]), setname="copy", condition="other"))
    study, datasets = pop_study(None, datasets, name="Shared ICA")
    _, matched, _ = pop_corrmap(study, datasets, 1, 1, th="auto", ics=1, clname="Matched")
    child = matched["cluster"][1]
    np.testing.assert_array_equal(np.asarray(child["sets"])[:, 0], [2, 1])
    assert child["comps"][0] == 1
