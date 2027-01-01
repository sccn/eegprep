"""Original LIMO workflows and separately retained generated Python checks."""

from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import logging
from pathlib import Path
import shutil

import matplotlib
import numpy as np
import pytest
from scipy import stats
from scipy.io import savemat

matplotlib.use("Agg")

from matplotlib import pyplot as plt

import eegprep
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.studyfunc._limo_io import save_limo_result
from eegprep.functions.studyfunc.pop_limo import pop_limo
from eegprep.functions.studyfunc.pop_limoresults import pop_limoresults
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.std_limo import std_limo
from eegprep.functions.studyfunc.std_limoresults import std_limoresults
from eegprep.functions.studyfunc.std_maketrialinfo import std_maketrialinfo
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_readfilelimo import std_readfilelimo
from tests.eeglab_tests import eeglab_test
from tests.eeglab_tests.limo_irls import (
    IRLS_CHANLOCS_ASSIGNMENT,
    IRLS_HELPER_SHA256,
    IRLS_SOURCE,
    IRLS_SOURCE_SHA256,
    RESULT_FIELDS,
    _matlab_max,
    load_irls_mat,
    matlab_binofit,
    prepare_irls_source_overlay,
    reference_limo_glmboot,
)
from tests.test_eeg_store import _source_dataset_row
from tests.test_tutorial_eeglab_tests import _tutorial_redraw, _tutorial_start


LIMO_WRAPPER = "unittesting_limo/limo_wrapperTest.m"
LIMO_PREPROCESSING_SOURCE = "unittesting_limo/limo_preproc_stats_hw.m"
LIMO_INTEGRATION_SOURCE = "unittesting_limo/limo_test_integration.m"
LIMO_SECOND_LEVEL_SOURCE = "unittesting_limo/limo_test_second_level.m"
# The ports below are read from these revisions, helpers included.
LIMO_SOURCE_SHA256 = {
    LIMO_PREPROCESSING_SOURCE: "4a8253eb43b5972c6db8540a6e15bcfb98bc893418a900c0b2f5150cf8522dec",
    LIMO_INTEGRATION_SOURCE: "64b8dfe0a24a5ba9205f1fe56067d3e4776a908c8da4e962e36cebd905e22734",
    LIMO_SECOND_LEVEL_SOURCE: "9869b10ffe1d1b7d56ed04ff4c5db953a8a3e81324d857cac3c94c1a4fd69f0e",
    "unittesting_limo/limo_test_lists.m": "e702dd15bb7a88300e3194598b986df4b05c95657a7e5abc21b65f3cb399064f",
    "unittesting_limo/limo_test_output.m": "55200680b8f3d43b82b1a15ad55bba0b45c7385b6e916a59ed8b9c5dd8d0dedb",
}
LIMO_PYTHON_WAITING = (
    "LIMO in Python is delayed by Arno Delorme's decision of December 16, 2026 (sccn/eegprep#1130). "
    "This port follows the rewritten MATLAB scripts and runs on the MATLAB backend only."
)
FACE_EVENTS = tuple(
    f"{face}_{repetition}"
    for face in ("famous", "scrambled", "unfamiliar")
    for repetition in ("new", "second_early", "second_late")
)
logger = logging.getLogger(__name__)


def _cell_row(*values):
    result = np.empty((1, len(values)), dtype=object)
    result[0] = values
    return result


@pytest.fixture
def limo_source_directory(request, eeglab_suite_root, eeglab_options_directory, monkeypatch, tmp_path):
    """The original BIDS subjects, copied before any preprocessing writes."""
    directory = Path(shutil.copytree(eeglab_suite_root / "ds002718", tmp_path / "ds002718"))
    monkeypatch.chdir(directory)
    if request.config.getoption("--eeglab-backend") == "matlab":
        # The options fixture restores the original MATLAB directory afterward.
        request.getfixturevalue("eeglab_matlab_engine").cd(str(directory), nargout=0)
    return directory


def _limo_cd(request, monkeypatch, directory):
    monkeypatch.chdir(directory)
    if request.config.getoption("--eeglab-backend") == "matlab":
        request.getfixturevalue("eeglab_matlab_engine").cd(str(directory), nargout=0)


def _limo_graphics(request, operation, *args, **kwargs):
    if request.config.getoption("--eeglab-backend") == "matlab":
        engine = request.getfixturevalue("eeglab_matlab_engine")
        options = [value for pair in kwargs.items() for value in pair]
        engine.feval(operation, *args, *options, nargout=0)
    elif operation == "subplot":
        plt.subplot(*(int(value) for value in args))
    else:
        getattr(plt, operation)(*args, **kwargs)


@contextmanager
def _limo_status(statuses, section):
    # The source catches each section separately, then asserts all nine passed.
    try:
        yield
    except Exception as error:
        statuses.append((False, f"{section} failed\n{type(error).__name__}: {error}"))
    else:
        statuses.append((True, f"{section} successful"))


def _limo_entries(values):
    # MATLAB cells/struct arrays retain their dimensions in the test transport;
    # Python's equivalents are lists. Index both in MATLAB's linear order.
    return values.ravel(order="F") if isinstance(values, np.ndarray) else values


def _suite_root_or_skip(request, reason: str) -> Path:
    """The pinned eeglab_tests checkout, or skip when none was given.

    ``--eeglab-root`` defaults to ``EEGPREP_EEGLAB_ROOT``, which usually names an
    ordinary EEGLAB checkout. Its parent counts as the suite only when it holds
    ``unittesting_limo``. A suite at another commit still fails in the fixture.
    """
    if not request.config.getoption("--eeglab-suite-root"):
        reference = request.config.getoption("--eeglab-root")
        if not reference or not (Path(reference).parent / "unittesting_limo").is_dir():
            pytest.skip(reason)
    return request.getfixturevalue("eeglab_suite_root")


def require_pinned_limo_sources(suite_root: Path, *sources: str) -> None:
    """Refuse to run a port whose suite source is not the revision it was read from."""
    for source in (*sources, "unittesting_limo/limo_test_lists.m", "unittesting_limo/limo_test_output.m"):
        if sha256((suite_root / source).read_bytes()).hexdigest() != LIMO_SOURCE_SHA256[source]:
            raise ValueError(f"LIMO test source differs from the ported revision: {suite_root / source}")


def _limo_test_output(studypath: Path, outputdir: Path) -> Path:
    # limo_test_output.m: every product goes to a new folder, never into the source data.
    assert (studypath / "participants.tsv").is_file(), "LIMO test requires the local ds002718 dataset."
    assert not outputdir.exists(), "Choose a new LIMO output directory. Existing results are preserved."
    outputdir.mkdir()
    return outputdir.resolve()


def _limo_test_lists(files, study, folder: Path) -> dict:
    """Text lists built from the returned file references, as limo_test_lists.m writes them."""

    def write_list(name, paths):
        assert all(Path(path).is_file() for path in paths), "A returned LIMO output file does not exist."
        (folder / name).write_text("".join(f"{path}\n" for path in paths))
        return str(folder / name)

    datasetinfo = _limo_entries(study["datasetinfo"])
    models = [str(path) for path in _limo_entries(files["mat"])]
    betas = [str(path) for path in _limo_entries(files["Beta"])]
    assert len(models) == len(datasetinfo), "Missing first level subjects."
    folder.mkdir()
    lists = {"mat": write_list("LIMO_files.txt", models), "beta": write_list("Beta_files.txt", betas)}
    contrasts = [[str(path) for path in _limo_entries(entry)] for entry in _limo_entries(files.get("con", ()))]
    if contrasts:
        lists["con"] = [
            write_list(f"con_{index}_files.txt", [entry[index - 1] for entry in contrasts])
            for index in range(1, len(contrasts[0]) + 1)
        ]
    lists["group_beta"], lists["group_con"] = [], []
    # An empty MATLAB char, the group of a study without groups, arrives as an empty array.
    groups = [
        info["group"] if isinstance(info["group"], str) else "".join(np.ravel(info["group"])) for info in datasetinfo
    ]
    # unique(..., 'stable'): groups in order of first appearance.
    for number, group in enumerate(dict.fromkeys(groups), 1):
        selected = [index for index, name in enumerate(groups) if name == group]
        lists["group_beta"].append(write_list(f"Beta_group_{number}.txt", [betas[index] for index in selected]))
        if contrasts:
            lists["group_con"].append(
                [
                    write_list(
                        f"con_{index}_group_{number}.txt", [contrasts[subject][index - 1] for subject in selected]
                    )
                    for index in range(1, len(contrasts[0]) + 1)
                ]
            )
    return lists


def _limo_seed(request):
    # The source functions call rng(0) and restore the caller's generator on exit.
    engine = request.getfixturevalue("eeglab_matlab_engine")
    engine.eval("eegprep_limo_random = rng; rng(0);", nargout=0)
    request.addfinalizer(lambda: engine.eval("rng(eegprep_limo_random); clear eegprep_limo_random;", nargout=0))


def _limo_assign_groups(study):
    for index, info in enumerate(_limo_entries(study["datasetinfo"])):
        info["group"] = "1" if index < 6 else "2" if index < 13 else "3"


def _irls_remove_directory(directory, study_path):
    # The source removes previous derivative/H0 results, never source recordings.
    # Its try/catch permits absent or unremovable directories. Restrict this
    # destructive setup to the explicit copied study before preserving that catch.
    directory.resolve().relative_to(study_path.resolve())
    try:
        shutil.rmtree(directory)
    except OSError as error:
        logger.info("IRLS source cleanup: %s", error)


@eeglab_test(IRLS_SOURCE, "limo_zIRLS_validation_4_Arno")
@pytest.mark.slow
@pytest.mark.gui
def test_reference_limo_irls_validation(eeglab_backend, limo_source_directory, eeglab_suite_root, request):
    """Full standalone IRLS workflow with the explicitly approved input repairs.

    The native overlay supplies chanlocs, captures the generated model paths,
    and discovers the generated H0 filenames.
    No complete MATLAB test or validation-helper script is evaluated here.
    """
    call = eeglab_backend
    native = request.config.getoption("--eeglab-backend") == "matlab"
    overlay = prepare_irls_source_overlay(eeglab_suite_root, limo_source_directory.parent)
    if native:
        call("eegprep_test_base_workspace", "snapshot", nargout=0)
        request.addfinalizer(lambda: call("eegprep_test_base_workspace", "restore", nargout=0))
        call("evalin", "base", "clear variables", nargout=0)
        call("addpath", str(overlay), nargout=0)
    for function, message in (
        ("eeglab", "EEGLAB is not in your path"),
        ("pop_importbids", "EEGLAB BIDS import tools are not your path"),
        ("limo_eeg", "LIMO tools are not in your path"),
    ):
        available = call("exist", f"{function}.m", "file") if native else getattr(eegprep, function, None)
        if not available:
            raise RuntimeError(message)
    if native and not call("exist", "limo_test_glmboot.m", "file"):
        raise RuntimeError("get/set limo validation tools to check type 1 error")
    derivative_path = limo_source_directory / "derivative_IRLS"
    _irls_remove_directory(derivative_path, limo_source_directory)
    window, _alleeg, _eeg, _currentset, allcom = _tutorial_start(call, request, outputs=4)
    study, alleeg = call(
        "pop_importbids",
        str(limo_source_directory),
        bidsevent="on",
        bidschanloc="on",
        studyName="Face_detection",
        eventtype="trial_type",
        outputdir=str(derivative_path),
        nargout=2,
    )
    study["studypath"] = str(derivative_path)
    alleeg = call("pop_select", alleeg, "nochannel", _cell_row("EEG061", "EEG062", "EEG063", "EEG064"))
    eeg = alleeg
    currentset = np.arange(1.0, len(_limo_entries(eeg)) + 1).reshape(1, -1)
    eeg = call(
        "pop_clean_rawdata",
        eeg,
        "FlatlineCriterion",
        5.0,
        "ChannelCriterion",
        0.8,
        "LineNoiseCriterion",
        4.0,
        "Highpass",
        np.array([[0.25, 0.75]]),
        "BurstCriterion",
        "off",
        "WindowCriterion",
        "off",
        "BurstRejection",
        "off",
        "Distance",
        "Euclidian",
        "WindowCriterionTolerances",
        "off",
    )
    eeg = call("pop_reref", eeg, np.empty((0, 0)), "interpchan", np.empty((0, 0)))
    thresholds = np.full((7, 2), np.nan)
    thresholds[1:3] = [0.8, 1.0]
    processed = []
    for dataset in _limo_entries(eeg):
        if native:
            dataset = {field: dataset[field] for field in dataset.dtype.names}
        dataset = call(
            "pop_runica",
            dataset,
            "icatype",
            "picard",
            "concatcond",
            "on",
            "options",
            _cell_row("pca", float(np.asarray(dataset["nbchan"]).item()) - 1),
        )
        dataset = call("pop_iclabel", dataset, "default")
        dataset = call("pop_icflag", dataset, thresholds)
        rejected = np.asarray(dataset["reject"]["gcompreject"])
        components = np.flatnonzero(rejected.ravel(order="F")).astype(float) + 1
        components = (
            components.reshape(1, -1) if rejected.ndim == 1 or rejected.shape[0] == 1 else components.reshape(-1, 1)
        )
        processed.append(call("pop_subcomp", dataset, components, 0.0))
    eeg = _source_dataset_row(*processed) if native else processed
    eeg = call(
        "pop_clean_rawdata",
        eeg,
        "FlatlineCriterion",
        "off",
        "ChannelCriterion",
        "off",
        "LineNoiseCriterion",
        "off",
        "Highpass",
        "off",
        "BurstCriterion",
        20.0,
        "WindowCriterion",
        0.25,
        "BurstRejection",
        "on",
        "Distance",
        "Euclidian",
        "WindowCriterionTolerances",
        np.array([[-np.inf, 7.0]]),
    )
    eeg = call("pop_epoch", eeg, _cell_row(*FACE_EVENTS), np.array([[-0.5, 1.0]]), "epochinfo", "yes")
    eeg = call("eeg_checkset", eeg)
    eeg = call("pop_saveset", eeg, "savemode", "resave")
    alleeg = eeg
    study = call("std_checkset", study, alleeg)
    study = call(
        "std_makedesign",
        study,
        eeg,
        1.0,
        "name",
        "STUDY.FaceRepetition",
        "delfiles",
        "off",
        "defaultdesign",
        "off",
        "variable1",
        "type",
        "values1",
        np.empty((0, 0), dtype=object),
    )
    workspace = _tutorial_redraw(
        call,
        request,
        window,
        STUDY=study,
        ALLEEG=alleeg,
        EEG=eeg,
        CURRENTSTUDY=1.0,
        CURRENTSET=currentset,
        ALLCOM=allcom,
    )
    study, alleeg, eeg = workspace["STUDY"], workspace["ALLEEG"], workspace["EEG"]
    study, eeg = call(
        "std_precomp",
        study,
        eeg,
        np.empty((0, 0), dtype=object),
        "savetrials",
        "on",
        "interp",
        "on",
        "recompute",
        "on",
        "erp",
        "on",
        "erpparams",
        _cell_row("rmbase", np.array([[-200.0, 0.0]])),
        "spec",
        "on",
        "ersp",
        "on",
        "itc",
        "on",
        "specparams",
        _cell_row("specmode", "fft", "logtrials", "off"),
        nargout=2,
    )
    workspace = _tutorial_redraw(call, request, window, STUDY=study, EEG=eeg)
    study, alleeg, eeg = workspace["STUDY"], workspace["ALLEEG"], workspace["EEG"]
    study, _, model_files = call(
        "pop_limo",
        study,
        alleeg,
        "method",
        "IRLS",
        "measure",
        "daterp",
        "timelim",
        np.array([[-50.0, 650.0]]),
        "erase",
        "on",
        "splitreg",
        "off",
        "interaction",
        "off",
        nargout=3,
    )
    workspace = _tutorial_redraw(call, request, window, STUDY=study)
    study, alleeg, eeg = workspace["STUDY"], workspace["ALLEEG"], workspace["EEG"]
    h0 = []
    for subject in range(1, len(_limo_entries(study["datasetinfo"])) + 1):
        logger.info("running bootstrap on subject %g", subject)
        # Approved input repair: consume the actual subject-ordered paths from
        # pop_limo, rather than reproduce a version-dependent naming convention.
        model_file = Path(_limo_entries(model_files["mat"])[subject - 1])
        limo = load_irls_mat(call, native, model_file)["LIMO"]
        limo["design"]["bootstrap"] = 2500.0
        limo["design"]["status"] = "to do"
        model_directory = Path(limo["dir"])
        model_directory.resolve().relative_to(limo_source_directory.resolve())
        savemat(model_directory / "LIMO.mat", {"LIMO": limo}, long_field_names=True)
        _irls_remove_directory(model_directory / "H0", limo_source_directory)
        h0.append(str(model_file.parent / "H0"))
        call("limo_eeg", 4.0, limo, nargout=0)
    # User-approved missing assignment, identical to the checked native patch.
    # std_limo writes this file; no montage or adjacency is synthesized here.
    chanlocs = Path(study["filepath"]) / "derivatives" / "limo_gp_level_chanlocs.mat"
    values = reference_limo_glmboot(call, native, str(chanlocs), h0, step_size=300, Nboot=1000, MinSamp=300)
    results = dict(zip(RESULT_FIELDS, values, strict=True))
    directory = Path(call("pwd")) if native else Path.cwd()
    savemat(directory / "results.mat", {"results": results}, long_field_names=True)


def test_irls_native_overlay_applies_only_approved_input_repairs(request, tmp_path):
    eeglab_suite_root = _suite_root_or_skip(
        request, "IRLS overlay verification requires the optional pinned EEGLAB tests checkout"
    )
    original = eeglab_suite_root / IRLS_SOURCE
    before = original.read_bytes()
    original_helper = original.with_name("limo_test_glmboot.m")
    helper_before = original_helper.read_bytes()
    directory = prepare_irls_source_overlay(eeglab_suite_root, tmp_path)
    corrected = (directory / original.name).read_text()
    assert corrected.count(IRLS_CHANLOCS_ASSIGNMENT) == 1
    restored = corrected.replace(IRLS_CHANLOCS_ASSIGNMENT, "")
    for source, replacement in (
        ("STUDY = pop_limo(", "[STUDY,~,LIMOfiles] = pop_limo("),
        (
            "    LIMO = load(fullfile(STUDY.datasetinfo(s).filepath,['FaceRepetition_GLM_Channels_Time_IRLS' filesep 'LIMO.mat']));",
            "    LIMO = load(LIMOfiles.mat{s});",
        ),
        (
            "    H0iw{s} = fullfile(STUDY.datasetinfo(s).filepath,['FaceRepetition_GLM_Channels_Time_IRLS' filesep 'H0']);",
            "    H0iw{s} = fullfile(fileparts(LIMOfiles.mat{s}), 'H0');",
        ),
    ):
        assert restored.count(replacement) == 1
        restored = restored.replace(replacement, source)
    assert restored.encode() == before
    assert original.read_bytes() == before
    assert sha256(before).hexdigest() == IRLS_SOURCE_SHA256
    corrected_helper = (directory / original_helper.name).read_text()
    assert corrected_helper.count("'*H0.mat'") == 1
    assert corrected_helper.replace("'*H0.mat'", "'H0_*.mat'").encode() == helper_before
    assert original_helper.read_bytes() == helper_before
    assert sha256(helper_before).hexdigest() == IRLS_HELPER_SHA256


@pytest.mark.parametrize("successes, expected", [(0, (0.0, 0.975)), (1, (0.025, 1.0))])
def test_irls_binomial_interval_retains_source_default_confidence(successes, expected):
    estimate, interval = matlab_binofit(successes, 1)
    assert estimate == successes
    np.testing.assert_allclose(interval, expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize(
    "values, maximum, index",
    [
        ([[np.nan, 5.0], [2.0, np.nan]], 5.0, 2),
        ([[2.0, 5.0], [5.0, np.nan]], 5.0, 1),
        ([[np.nan, -np.inf]], -np.inf, 1),
        ([[np.nan, np.nan]], np.nan, 0),
    ],
)
def test_irls_maximum_preserves_matlab_nan_and_first_index_semantics(values, maximum, index):
    value, position = _matlab_max(np.asarray(values))
    np.testing.assert_equal(value, maximum)
    assert position == index


def test_limo_ported_sources_match_the_pinned_suite(request):
    """The heavy LIMO ports run by hand, so a moved pin must flag changed sources here."""
    require_pinned_limo_sources(
        _suite_root_or_skip(request, "LIMO source verification requires the optional pinned EEGLAB tests checkout"),
        LIMO_PREPROCESSING_SOURCE,
        LIMO_INTEGRATION_SOURCE,
        LIMO_SECOND_LEVEL_SOURCE,
    )


@eeglab_test(LIMO_WRAPPER, "test_preprocessing")
@pytest.mark.slow
@pytest.mark.gui
def test_reference_limo_preprocessing_and_statistics(
    eeglab_backend, limo_source_directory, eeglab_suite_root, request, monkeypatch
):
    """The full pipeline of limo_preproc_stats_hw.m; completion is its smoke oracle."""
    require_pinned_limo_sources(eeglab_suite_root, LIMO_PREPROCESSING_SOURCE)
    call = eeglab_backend
    native = request.config.getoption("--eeglab-backend") == "matlab"
    if not native:
        pytest.xfail(LIMO_PYTHON_WAITING)
    outputdir = _limo_test_output(limo_source_directory, limo_source_directory.parent / "limo_preprocessing")
    if native:
        _limo_seed(request)
        call("eegprep_test_base_workspace", "snapshot", nargout=0)
        request.addfinalizer(lambda: call("eegprep_test_base_workspace", "restore", nargout=0))
    empty = np.empty((0, 0))
    window, _alleeg, _eeg, _currentset, allcom = _tutorial_start(call, request, outputs=4)
    call("pop_editoptions", option_storedisk=1.0, nargout=0)
    study, alleeg = call(
        "pop_importbids",
        str(limo_source_directory),
        "bidsevent",
        "on",
        "bidschanloc",
        "on",
        "studyName",
        "Face_detection",
        "outputdir",
        str(outputdir),
        "eventtype",
        "trial_type",
        nargout=2,
    )
    alleeg = call("pop_select", alleeg, "nochannel", _cell_row("EEG061", "EEG062", "EEG063", "EEG064"))
    eeg = call(
        "pop_clean_rawdata",
        alleeg,
        "FlatlineCriterion",
        5.0,
        "ChannelCriterion",
        0.8,
        "LineNoiseCriterion",
        2.5,
        "Highpass",
        np.array([[0.25, 0.75]]),
        "BurstCriterion",
        "off",
        "WindowCriterion",
        "off",
        "BurstRejection",
        "off",
        "Distance",
        "Euclidian",
        "WindowCriterionTolerances",
        "off",
    )
    eeg = call("pop_reref", eeg, empty, "interpchan", empty)
    eeg = call("pop_runica", eeg, "icatype", "runica", "concatcond", "on", "options", _cell_row("pca", -1.0))
    eeg = call("pop_iclabel", eeg, "default")
    thresholds = np.full((7, 2), np.nan)
    thresholds[1:3] = [0.8, 1.0]
    eeg = call("pop_icflag", eeg, thresholds)
    eeg = call("pop_subcomp", eeg, empty, 0.0)
    eeg = call(
        "pop_clean_rawdata",
        eeg,
        "FlatlineCriterion",
        "off",
        "ChannelCriterion",
        "off",
        "LineNoiseCriterion",
        "off",
        "Highpass",
        "off",
        "BurstCriterion",
        20.0,
        "WindowCriterion",
        0.25,
        "BurstRejection",
        "on",
        "Distance",
        "Euclidian",
        "WindowCriterionTolerances",
        np.array([[-np.inf, 7.0]]),
    )
    eeg = call("pop_epoch", eeg, _cell_row(*FACE_EVENTS), np.array([[-0.5, 1.0]]), "epochinfo", "yes")
    eeg = call("eeg_checkset", eeg)
    eeg = call("pop_saveset", eeg, "savemode", "resave")
    alleeg = eeg
    study = call("std_checkset", study, alleeg)
    study, eeg = call(
        "std_precomp",
        study,
        eeg,
        np.empty((0, 0), dtype=object),
        "savetrials",
        "on",
        "interp",
        "on",
        "recompute",
        "on",
        "erp",
        "on",
        "erpparams",
        _cell_row("rmbase", np.array([[-200.0, 0.0]])),
        "spec",
        "off",
        "ersp",
        "off",
        "itc",
        "off",
        nargout=2,
    )
    workspace = _tutorial_redraw(
        call,
        request,
        window,
        STUDY=study,
        ALLEEG=alleeg,
        EEG=eeg,
        CURRENTSTUDY=1.0,
        CURRENTSET=np.arange(1.0, 19.0)[None, :],
        ALLCOM=allcom,
    )
    study, alleeg, eeg = workspace["STUDY"], workspace["ALLEEG"], workspace["EEG"]
    study = call(
        "std_makedesign",
        study,
        alleeg,
        1.0,
        "name",
        "FaceRepetition",
        "delfiles",
        "off",
        "defaultdesign",
        "off",
        "variable1",
        "type",
        "values1",
        _cell_row(*FACE_EVENTS),
        "vartype1",
        "categorical",
        "subjselect",
        _cell_row(*(f"sub-{index:03d}" for index in range(2, 20))),
    )
    study, eeg = call("pop_savestudy", study, eeg, "savemode", "resave", nargout=2)
    study, _, limo_files = call(
        "pop_limo",
        study,
        alleeg,
        "method",
        "WLS",
        "measure",
        "daterp",
        "timelim",
        np.array([[-50.0, 650.0]]),
        "erase",
        "on",
        "splitreg",
        "off",
        "interaction",
        "off",
        "verbose",
        "noGUI",
        nargout=3,
    )
    lists = _limo_test_lists(limo_files, study, outputdir / "input_lists")
    study_path = Path(study["filepath"])
    assert study_path.is_relative_to(outputdir)
    analysis_path = study_path / "2-ways-ANOVA"
    analysis_path.mkdir()
    _limo_cd(request, monkeypatch, analysis_path)
    chanlocs = study["limo"]["chanloc"]
    parameters = tuple(np.arange(start, start + 3, dtype=float)[None, :] for start in (1, 4, 7))
    call(
        "limo_random_select",
        "Repeated Measures ANOVA",
        chanlocs,
        "LIMOfiles",
        _cell_row(lists["beta"]),
        "analysis_type",
        "Full scalp analysis",
        "parameters",
        _cell_row(*parameters),
        "factor names",
        _cell_row("face", "repetition"),
        "type",
        "Channels",
        "nboot",
        1000.0,
        "tfce",
        0.0,
        "skip design check",
        "yes",
        nargout=0,
    )
    erp_path = analysis_path / "ERPs"
    erp_path.mkdir()
    _limo_cd(request, monkeypatch, erp_path)
    files = lists["mat"]
    # The original output spelling 'srambled_faces' is intentional here.
    names = tuple(str(erp_path / name) for name in ("famous_faces", "srambled_faces", "unfamiliar_faces"))
    limo_file = str(analysis_path / "LIMO.mat")
    for estimator, title in (
        ("Mean", "Mean Face types at channel 50"),
        ("Weighted mean", "Weighted mean Face types at channel 50"),
    ):
        for parameter, name in zip(parameters, names, strict=True):
            call("limo_central_tendency_and_ci", files, parameter, chanlocs, estimator, "Mean", empty, name, nargout=0)
        call(
            "limo_add_plots",
            _cell_row(*(f"{name}_Mean_of_{estimator}.mat" for name in names)),
            limo_file,
            "channel",
            50.0,
            nargout=0,
        )
        _limo_graphics(request, "title", title)
    _limo_graphics(request, "figure")
    for index, (name, face) in enumerate(zip(names, ("Famous", "srambled", "unfamiliar"), strict=True), 1):
        _limo_graphics(request, "subplot", 1.0, 3.0, float(index))
        call(
            "limo_add_plots",
            _cell_row(f"{name}_Mean_of_Mean.mat", f"{name}_Mean_of_Weighted mean.mat"),
            limo_file,
            "channel",
            50.0,
            "figure",
            "hold",
            nargout=0,
        )
        _limo_graphics(request, "title", f"mean and weighed mean {face} Faces", fontsize=12.0)
    _limo_graphics(request, "figure")
    for subject in range(1, 19):
        _limo_graphics(request, "subplot", 3.0, 6.0, float(subject))
        call(
            "limo_add_plots",
            _cell_row(
                *(f"{name}_single_subjects_{suffix}.mat" for name in names for suffix in ("Mean", "Weighted mean"))
            ),
            limo_file,
            "variable",
            float(subject),
            "channel",
            50.0,
            "figure",
            "hold",
            nargout=0,
        )
        _limo_graphics(request, "title", f"subject: {subject}", fontsize=12.0)
    _limo_cd(request, monkeypatch, analysis_path)
    _, _, files = call("limo_get_files", empty, empty, empty, lists["mat"], nargout=3)
    contrast = {
        "LIMO_files": files,
        "mat": np.array(
            [
                [1.0, 1, 1, 0, 0, 0, 0, 0, 0, 0],
                [0.0, 0, 0, 1, 1, 1, 0, 0, 0, 0],
                [0.0, 0, 0, 0, 0, 0, 1, 1, 1, 0],
            ]
        ),
    }
    limo_files["con"] = call("limo_batch", "contrast only", empty, contrast, study)["con"]
    lists = _limo_test_lists(limo_files, study, outputdir / "contrast_lists")
    # limo_batch changes directory to its batch output folder.
    _limo_cd(request, monkeypatch, analysis_path)
    names = []
    for index, face in enumerate(("famous_faces", "scrambled_faces", "unfamiliar_faces"), 1):
        directory = analysis_path / face
        directory.mkdir()
        _limo_cd(request, monkeypatch, directory)
        call(
            "limo_random_select",
            "one sample t-test",
            chanlocs,
            "LIMOfiles",
            _cell_row(lists["con"][index - 1]),
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
            "nboot",
            0.0,
            "tfce",
            0.0,
            nargout=0,
        )
        names.append(str(directory / face))
        call("limo_central_tendency_and_ci", str(directory / "Yr.mat"), "Mean", 50.0, names[-1], nargout=0)
        _limo_cd(request, monkeypatch, analysis_path)
    call("limo_add_plots", _cell_row(*(f"{name}_Mean.mat" for name in names)), limo_file, "channel", 50.0, nargout=0)
    _limo_graphics(request, "title", "Means at channel 50")
    for face, output in (("famous", "diff_to_famous"), ("unfamiliar", "diff_to_unfamiliar")):
        call(
            "limo_plot_difference",
            str(analysis_path / f"{face}_faces" / "Yr.mat"),
            str(analysis_path / "scrambled_faces" / "Yr.mat"),
            "LIMO",
            limo_file,
            "type",
            "paired",
            "percent",
            20.0,
            "alpha",
            0.05,
            "fig",
            "on",
            "name",
            str(analysis_path / output),
            nargout=0,
        )
    call(
        "limo_add_plots",
        _cell_row(*(str(analysis_path / name) for name in ("diff_to_famous", "diff_to_unfamiliar"))),
        limo_file,
        "channel",
        50.0,
        nargout=0,
    )
    _limo_graphics(request, "title", "Mean differences at channel 50")
    call("limo_eeg", 5.0, limo_file, nargout=0)


@eeglab_test(LIMO_WRAPPER, "test_integration")
@pytest.mark.slow
@pytest.mark.gui
def test_reference_limo_integration(eeglab_backend, limo_source_directory, eeglab_suite_root, request, monkeypatch):
    """The 18-subject, nine-section workflow of limo_test_integration.m and limo_test_second_level.m."""
    require_pinned_limo_sources(eeglab_suite_root, LIMO_INTEGRATION_SOURCE, LIMO_SECOND_LEVEL_SOURCE)
    call = eeglab_backend
    native = request.config.getoption("--eeglab-backend") == "matlab"
    if not native:
        pytest.xfail(LIMO_PYTHON_WAITING)
    root = _limo_test_output(limo_source_directory, limo_source_directory.parent / "limo_integration")
    if native:
        _limo_seed(request)
        call("eegprep_test_base_workspace", "snapshot", nargout=0)
        request.addfinalizer(lambda: call("eegprep_test_base_workspace", "restore", nargout=0))
    empty = np.empty((0, 0))
    statuses = []
    model1 = model2 = list1 = list2 = None
    window, _alleeg, _eeg, _currentset, allcom = _tutorial_start(call, request, outputs=4)
    study, alleeg = call(
        "pop_importbids",
        str(limo_source_directory),
        "bidsevent",
        "on",
        "bidschanloc",
        "on",
        "studyName",
        "Face_detection",
        "outputdir",
        str(root),
        "eventtype",
        "trial_type",
        nargout=2,
    )
    alleeg = call("pop_select", alleeg, "nochannel", _cell_row("EEG061", "EEG062", "EEG063", "EEG064"))
    # Cleaning, rereferencing and ICA are commented out in this source workflow.
    eeg = call("pop_epoch", alleeg, _cell_row(*FACE_EVENTS), np.array([[-0.5, 1.0]]), "epochinfo", "yes")
    eeg = call("eeg_checkset", eeg)
    eeg = call("pop_saveset", eeg, "savemode", "resave")
    alleeg = eeg
    study = call("std_checkset", study, alleeg)
    study, eeg = call(
        "std_precomp",
        study,
        eeg,
        np.empty((0, 0), dtype=object),
        "savetrials",
        "on",
        "interp",
        "on",
        "recompute",
        "on",
        "erp",
        "on",
        "erpparams",
        _cell_row("rmbase", np.array([[-200.0, 0.0]])),
        "spec",
        "off",
        "ersp",
        "off",
        "itc",
        "off",
        nargout=2,
    )
    workspace = _tutorial_redraw(
        call,
        request,
        window,
        STUDY=study,
        ALLEEG=alleeg,
        EEG=eeg,
        CURRENTSTUDY=1.0,
        CURRENTSET=np.arange(1.0, 19.0)[None, :],
        ALLCOM=allcom,
    )
    study, alleeg, eeg = workspace["STUDY"], workspace["ALLEEG"], workspace["EEG"]
    _limo_assign_groups(study)
    study_file = root / "Face_detection.study"
    assert study_file.is_file(), "study file nout found"
    _limo_cd(request, monkeypatch, root)
    # The source assigns EEG = eeglab, deliberately taking its first output
    # (ALLEEG), rather than the second output conventionally named EEG.
    if native:
        eeg = call("eeglab")
    else:
        window = _tutorial_start(call, request)
        eeg = window.session.ALLEEG
    study, alleeg = call("pop_loadstudy", "filename", study_file.name, "filepath", str(root), nargout=2)
    _limo_assign_groups(study)

    subjects = _cell_row(*(f"sub-{index:03d}" for index in range(2, 20)))
    with _limo_status(statuses, "categorical design + contrasts with OLS estimates"):
        study = call(
            "std_makedesign",
            study,
            alleeg,
            1.0,
            "name",
            "FaceRepetition",
            "delfiles",
            "off",
            "defaultdesign",
            "off",
            "variable1",
            "type",
            "values1",
            _cell_row(*FACE_EVENTS),
            "vartype1",
            "categorical",
            "subjselect",
            subjects,
        )
        study, eeg = call("pop_savestudy", study, eeg, "savemode", "resave", nargout=2)
        study, _, model1 = call(
            "pop_limo",
            study,
            alleeg,
            "method",
            "OLS",
            "measure",
            "daterp",
            "timelim",
            np.array([[-50.0, 650.0]]),
            "erase",
            "on",
            "splitreg",
            "off",
            "interaction",
            "off",
            "verbose",
            "noGUI",
            nargout=3,
        )
        contrast = {
            "LIMO_files": model1["mat"],
            "mat": np.array([[1.0, 1, 1, -1, -1, -1, 0, 0, 0, 0], [0.0, 0, 0, 1, 1, 1, -1, -1, -1, 0]]),
        }
        confiles = call("limo_batch", "contrast only", empty, contrast, study)
        model1["con"] = confiles["con"]
        list1 = _limo_test_lists(model1, study, root / "model1_lists")

    with _limo_status(statuses, "mixed design with WLS estimates + contrast"):
        study = call(
            "std_makedesign",
            study,
            alleeg,
            2.0,
            "name",
            "Face_time",
            "delfiles",
            "off",
            "defaultdesign",
            "off",
            "variable1",
            "face_type",
            "values1",
            _cell_row("famous", "scrambled", "unfamiliar"),
            "vartype1",
            "categorical",
            "variable2",
            "time_dist",
            "values2",
            empty,
            "vartype2",
            "continuous",
            "subjselect",
            subjects,
        )
        study, eeg = call("pop_savestudy", study, eeg, "savemode", "resave", nargout=2)
        study, _, model2 = call(
            "pop_limo",
            study,
            alleeg,
            "method",
            "WLS",
            "measure",
            "daterp",
            "timelim",
            np.array([[-50.0, 650.0]]),
            "erase",
            "on",
            "splitreg",
            "on",
            "interaction",
            "off",
            "verbose",
            "noGUI",
            nargout=3,
        )
        contrast = {"LIMO_files": model2["mat"], "mat": np.array([[0.0, 0, 0, -1, 0, 1]])}
        # The second call intentionally omits STUDY, as the source tests discovery.
        confiles = call("limo_batch", "contrast only", empty, contrast)
        model2["con"] = confiles["con"]
        list2 = _limo_test_lists(model2, study, root / "model2_lists")

    # limo_test_second_level.m: every rerun writes into a new folder and seeds again.
    if native:
        request.getfixturevalue("eeglab_matlab_engine").eval("rng(0);", nargout=0)
    rng = np.random.default_rng(0)
    # The source uses tempname here. limo_tfce_handling.m reads the file type from the
    # whole path (contains(filename,'con')), so no folder name may contain "con".
    second_level_root = root / "level2" / "2nd_level_tests"
    second_level_root.mkdir(parents=True)
    _limo_cd(request, monkeypatch, second_level_root)
    channel_vector = None
    if list2 is not None or list1 is not None:
        channel_vector = call("limo_best_electrodes", (list2 or list1)["mat"])
        channel_file = second_level_root / "virtual_electrode.mat"
        savemat(channel_file, {"channel_vector": channel_vector})

    def require_models(*lists):
        assert all(lists), (
            "Second level analysis requires successful first level models and contrasts. "
            "See the original failure stacks."
        )

    def second_level(directory, analysis, *options, nargout=1):
        destination = second_level_root / directory
        destination.mkdir()
        _limo_cd(request, monkeypatch, destination)
        call(
            "limo_random_select",
            analysis,
            study["limo"]["chanloc"],
            *options,
            "nboot",
            101.0,
            "tfce",
            1.0,
            nargout=nargout,
        )

    def group_contrasts():
        # Ragged MATLAB cell: one row per group, empty cells after the last subject.
        data = np.empty((3, 7), dtype=object)
        data.fill(empty)
        for group in range(1, 4):
            indices = [
                index for index, info in enumerate(_limo_entries(study["datasetinfo"])) if str(group) in info["group"]
            ]
            for subject, index in enumerate(indices):
                data[group - 1, subject] = _cell_row(_limo_entries(_limo_entries(model1["con"])[index])[0])
        return data

    def subject_contrasts():
        data = np.empty((2, len(_limo_entries(model1["con"]))), dtype=object)
        for subject, contrasts in enumerate(_limo_entries(model1["con"])):
            for index in range(2):
                # MATLAB's con{N}(index) retains a singleton inner cell.
                data[index, subject] = _cell_row(_limo_entries(contrasts)[index])
        return data

    with _limo_status(statuses, "one sample t-tests"):
        require_models(list2)
        second_level(
            "one_sample",
            "one sample t-test",
            "LIMOfiles",
            model2["con"],
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
        )
        second_level(
            "one_sample50",
            "one sample t-test",
            "LIMOfiles",
            list2["con"][0],
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "type",
            "Channels",
        )
        second_level(
            "one_sampleOPT",
            "one sample t-test",
            "LIMOfiles",
            model2["Beta"],
            "analysis_type",
            "1 channel/component only",
            "Channel",
            channel_vector,
            "type",
            "Channels",
            "parameter",
            _cell_row(np.array([[1.0, 3, 7]])),
        )

    with _limo_status(statuses, "regressions"):
        require_models(list2)
        count = len(_limo_entries(model2["con"]))
        second_level(
            "regression",
            "regression",
            "LIMOfiles",
            model2["con"],
            "regressor_file",
            rng.integers(1, count + 1, (count, 2)).astype(float),
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
            "zscore",
            "yes",
            "skip design check",
            "yes",
        )
        regressor_file = second_level_root / "regression50" / "reg.mat"
        # Save the same named variable as the source before the file-input call.
        regressor_file.parent.mkdir()
        _limo_cd(request, monkeypatch, regressor_file.parent)
        savemat(regressor_file, {"randomreg": rng.standard_normal((count, 1))})
        call(
            "limo_random_select",
            "regression",
            study["limo"]["chanloc"],
            "regressor_file",
            str(regressor_file),
            "LIMOfiles",
            list2["con"][0],
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "type",
            "Channels",
            "zscore",
            "yes",
            "skip design check",
            "yes",
            "nboot",
            101.0,
            "tfce",
            1.0,
        )
        second_level(
            "regressionOPT",
            "regression",
            "LIMOfiles",
            list2["beta"],
            "parameter",
            3.0,
            "regressor_file",
            rng.integers(1, count + 1, (count, 2)).astype(float),
            "analysis_type",
            "1 channel/component only",
            "type",
            "Channels",
            "Channel",
            str(channel_file),
            "zscore",
            "yes",
            "skip design check",
            "yes",
        )

    with _limo_status(statuses, "paired t-test"):
        require_models(list1)
        second_level(
            "paired_t-test",
            "paired t-test",
            "LIMOfiles",
            subject_contrasts(),
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
        )
        second_level(
            "paired_t-test50",
            "paired t-test",
            "LIMOfiles",
            _cell_row(*list1["con"][:2]),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "type",
            "Channels",
        )
        second_level(
            "paired_t-testOPT",
            "paired t-test",
            "LIMOfiles",
            list1["beta"],
            "analysis_type",
            "1 channel/component only",
            "Channel",
            channel_vector,
            "type",
            "Channels",
            "parameter",
            np.array([[1.0, 4.0]]),
        )

    with _limo_status(statuses, "two samples t-test"):
        require_models(list1, list2)
        second_level(
            "two-samples_t-test",
            "two-samples t-test",
            "LIMOfiles",
            subject_contrasts(),
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
        )
        second_level(
            "two-samples_t-test50",
            "two-samples t-test",
            "LIMOfiles",
            _cell_row(*list1["con"][:2]),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "type",
            "Channels",
        )
        second_level(
            "two-samples_t-testOPT",
            "two-samples t-test",
            "LIMOfiles",
            _cell_row(list1["beta"], list2["beta"]),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            np.tile(channel_vector, (2, 1)),
            "type",
            "Channels",
            "parameter",
            np.array([[1.0, 4.0]]),
        )

    with _limo_status(statuses, "1-way ANOVA"):
        require_models(list1)
        second_level(
            "N-Ways ANOVA",
            "N-Ways ANOVA",
            "LIMOfiles",
            group_contrasts().T,
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
            "skip design check",
            "yes",
            "zscore",
            "yes",
        )
        second_level(
            "N-Ways ANOVA50",
            "N-Ways ANOVA",
            "LIMOfiles",
            _cell_row(*(contrasts[0] for contrasts in list1["group_con"])),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "type",
            "Channels",
            "skip design check",
            "yes",
            "zscore",
            "yes",
        )
        second_level(
            "N-Ways ANOVAOPT",
            "N-Ways ANOVA",
            "LIMOfiles",
            _cell_row(*list1["group_beta"]),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            str(channel_file),
            "type",
            "Channels",
            "parameter",
            np.ones((1, 3)),
            "skip design check",
            "yes",
            "zscore",
            "yes",
        )

    with _limo_status(statuses, "ANCOVA + contrast"):
        require_models(list1)
        # Unlike ANOVA, this deliberately passes the wrong orientation for LIMO to fix.
        second_level(
            "ANCOVA",
            "ANCOVA",
            "LIMOfiles",
            group_contrasts(),
            "analysis_type",
            "Full scalp analysis",
            "type",
            "Channels",
            "regressor_file",
            rng.standard_normal((18, 2)),
            "skip design check",
            "yes",
            "zscore",
            "yes",
        )
        for mode, beta in ((1.0, "Betas.mat"), (2.0, "H0/Betas_desc-H0.mat")):
            directory = second_level_root / "ANCOVA"
            call(
                "limo_contrast",
                str(directory / "Yr.mat"),
                str(directory / beta),
                str(directory / "LIMO.mat"),
                "T",
                mode,
                np.array([[0.0, 0, 0, 1, -1, 0]]),
                nargout=0,
            )
        second_level(
            "ANCOVA50",
            "ANCOVA",
            "LIMOfiles",
            _cell_row(*(contrasts[0] for contrasts in list1["group_con"][:2])),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "type",
            "Channels",
            "regressor_file",
            rng.standard_normal((13, 2)),
            "skip design check",
            "yes",
            "zscore",
            "yes",
        )
        for mode, beta in ((1.0, "Betas.mat"), (2.0, "H0/Betas_desc-H0.mat")):
            directory = second_level_root / "ANCOVA50"
            call(
                "limo_contrast",
                str(directory / "Yr.mat"),
                str(directory / beta),
                str(directory / "LIMO.mat"),
                "T",
                mode,
                np.array([[0.0, 0, 1, -1, 0]]),
                nargout=0,
            )
        second_level(
            "ANCOVAOPT",
            "ANCOVA",
            "LIMOfiles",
            _cell_row(*list1["group_beta"]),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            channel_vector,
            "regressor_file",
            rng.standard_normal((18, 2)),
            "type",
            "Channels",
            "parameter",
            np.array([[1.0, 4.0, 1.0]]),
            "skip design check",
            "yes",
            "zscore",
            "yes",
        )

    with _limo_status(statuses, "Repeated measures ANOVA + contrast"):
        require_models(list1, list2)
        second_level(
            "Rep-ANOVA",
            "Repeated Measures ANOVA",
            "LIMOfiles",
            _cell_row(list1["beta"]),
            "analysis_type",
            "Full scalp analysis",
            "parameters",
            _cell_row(*(np.arange(start, start + 3, dtype=float)[None, :] for start in (1, 4, 7))),
            "factor names",
            _cell_row("face", "repetition"),
            "type",
            "Channels",
            "skip design check",
            "yes",
            "zscore",
            "yes",
            nargout=0,
        )
        for mode in (3.0, 4.0):
            directory = second_level_root / "Rep-ANOVA"
            call(
                "limo_contrast",
                str(directory / "Yr.mat"),
                str(directory / "LIMO.mat"),
                mode,
                np.array([[1.0, 1, 1, -2, -2, -2, 1, 1, 1]]),
                nargout=0,
            )
        second_level(
            "GpRep-ANOVA",
            "Repeated Measures ANOVA",
            "LIMOfiles",
            _cell_row(*list2["group_beta"]).T,
            "analysis_type",
            "Full scalp analysis",
            "parameters",
            _cell_row(np.array([[1.0, 2.0, 3.0]])),
            "factor names",
            _cell_row("face"),
            "type",
            "Channels",
            "skip design check",
            "yes",
            "zscore",
            "yes",
            nargout=0,
        )
        for mode in (3.0, 4.0):
            directory = second_level_root / "GpRep-ANOVA"
            call(
                "limo_contrast",
                str(directory / "Yr.mat"),
                str(directory / "LIMO.mat"),
                mode,
                np.array([[1.0, -2, 1]]),
                nargout=0,
            )
        second_level(
            "Rep-ANOVA50",
            "Repeated Measures ANOVA",
            "LIMOfiles",
            _cell_row(list1["con"][0], list2["con"][0], list1["con"][1]),
            "analysis_type",
            "1 channel/component only",
            "Channel",
            50.0,
            "factor names",
            _cell_row("face"),
            "parameters",
            _cell_row(np.ones((1, 3))),
            "type",
            "Channels",
            "skip design check",
            "yes",
            "zscore",
            "yes",
            nargout=0,
        )
        datafiles = np.empty((3, 2), dtype=object)
        for group, contrasts in enumerate(list1["group_con"]):
            datafiles[group] = contrasts[:2]
        second_level(
            "GpRep-ANOVAOPT",
            "Repeated Measures ANOVA",
            "LIMOfiles",
            datafiles,
            "analysis_type",
            "1 channel/component only",
            "Channel",
            channel_vector,
            "factor names",
            _cell_row("face"),
            "parameters",
            _cell_row(*(np.ones((1, 2)) for _ in range(3))).T,
            "type",
            "Channels",
            "skip design check",
            "yes",
            "zscore",
            "yes",
            nargout=0,
        )
    _limo_cd(request, monkeypatch, root)
    assert all(success for success, _ in statuses), "\n".join(message for _, message in statuses)


def _limo_eeg(subject_index: int) -> dict:
    rng = np.random.default_rng(900 + subject_index)
    trials = 24
    times = np.linspace(-100.0, 300.0, 9)
    waveform = np.exp(-(((times - 150.0) / 90.0) ** 2))
    faces = np.asarray(["famous"] * (trials // 2) + ["scrambled"] * (trials // 2))
    reaction_time = np.linspace(0.25, 0.75, trials)
    data = np.empty((2, times.size, trials), dtype=float)
    for trial, face in enumerate(faces):
        face_effect = 0.75 if face == "famous" else -0.75
        for channel in range(2):
            data[channel, :, trial] = (
                0.2 * (channel + 1)
                + face_effect * waveform
                + 0.35 * reaction_time[trial]
                + 0.02 * rng.standard_normal(times.size)
            )
    data[:, :, -1] += 3.0
    events = [
        {
            "type": str(face),
            "face": str(face),
            "rt": float(reaction_time[trial]),
            "epoch": trial + 1,
            "latency": trial * times.size + 3,
            "urevent": trial + 1,
        }
        for trial, face in enumerate(faces)
    ]
    return {
        "setname": f"subject_{subject_index:02d}",
        "subject": f"S{subject_index:02d}",
        "condition": "face task",
        "group": "control" if subject_index <= 3 else "patient",
        "data": data,
        "nbchan": 2,
        "pnts": times.size,
        "trials": trials,
        "srate": 20.0,
        "xmin": -0.1,
        "xmax": 0.3,
        "times": times,
        "chanlocs": [{"labels": "Fz"}, {"labels": "Cz"}],
        "event": events,
        "urevent": [{key: value for key, value in event.items() if key != "urevent"} for event in events],
        "epoch": [{"event": [trial + 1], "eventtype": [str(faces[trial])]} for trial in range(trials)],
        "etc": {},
    }


def test_limo_preprocessing_statistics_workflow_fits_wls_and_repeated_measures(tmp_path: Path):
    """Additional generated Python regression, not the original LIMO workflow."""
    datasets = [_limo_eeg(index) for index in range(1, 7)]
    study, alleeg = pop_study(None, datasets, name="Generated face study")
    study, _trialinfo = std_maketrialinfo(study, alleeg)
    study = std_makedesign(
        study,
        alleeg,
        1,
        name="FaceRepetition",
        variable1="face",
        values1=["famous", "scrambled"],
        vartype1="categorical",
        subjselect=[f"S{index:02d}" for index in range(1, 7)],
    )

    study, returned, model_files, command = pop_limo(
        study,
        alleeg,
        method="WLS",
        measure="daterp",
        timelim=[-50, 250],
        outputdir=tmp_path / "models",
        return_com=True,
    )

    assert len(returned) == len(alleeg)
    assert all(left is right for left, right in zip(returned, alleeg))
    assert study["limo"]["method"] == "WLS"
    with pytest.raises(NotImplementedError, match="time-domain"):
        pop_limo(study, alleeg, measure="datspec")
    assert study["limo"]["unsupported"] == [
        "MATLAB .mat interchange",
        "bootstrap",
        "TFCE",
        "LIMO plotting and GUI dialogs",
        "non-time-domain measures",
        "multi-factor and factorial repeated-measures ANOVA",
        "external limo_* toolbox functions",
    ]
    assert len(model_files["files"]) == 6
    assert command.startswith("STUDY, ALLEEG, model_files = pop_limo(")
    assert all(Path(file).is_file() for file in model_files["files"])
    first = std_readfilelimo(model_files["files"][0])
    np.testing.assert_allclose(first["betas"], model_files["models"][0]["betas"])
    assert first["parameter_names"] == ["face=famous", "face=scrambled", "constant"]
    assert first["weights"][-1] < np.median(first["weights"])

    conditions = std_limoresults(
        model_files,
        "contrast",
        contrast=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
    )
    repeated = std_limoresults(conditions["estimates"], "Repeated Measures ANOVA")
    assert repeated["condition_means"].shape == (2, 2, 7)
    assert np.nanmedian(repeated["f"]) > 100.0
    assert np.nanmedian(repeated["p"]) < 1e-6

    differences = conditions["estimates"][:, 0] - conditions["estimates"][:, 1]
    variances = np.full_like(differences, 0.04)
    summary = std_limoresults(
        differences,
        "central tendency",
        estimator="weighted mean",
        variances=variances,
    )
    np.testing.assert_allclose(summary["estimate"], np.mean(differences, axis=0), atol=1e-12)
    assert np.all(summary["ci"][0] <= summary["estimate"])
    assert np.all(summary["ci"][1] >= summary["estimate"])

    updated, contrast_result, result_command = pop_limoresults(
        study,
        model_files,
        analysis="contrast",
        contrast=[1.0, -1.0, 0.0],
        return_com=True,
    )
    assert updated["limo"]["results"][-1]["analysis"] == "contrast"
    assert contrast_result["estimates"].shape == (6, 1, 2, 7)
    assert result_command.startswith("STUDY, result = pop_limoresults(")
    assert eegprep.pop_limo is pop_limo
    assert eegprep.std_limoresults is std_limoresults

    mixed_study = std_makedesign(
        study,
        returned,
        2,
        name="Face_time",
        variable1="face",
        values1=["famous", "scrambled"],
        variable2="rt",
        vartype2="continuous",
    )
    _mixed_study, _mixed_eeg, mixed_files = pop_limo(mixed_study, returned, method="OLS", splitreg="on")
    assert mixed_files["models"][0]["parameter_names"] == [
        "face=famous",
        "face=scrambled",
        "rt|face=famous",
        "rt|face=scrambled",
        "constant",
    ]


def test_limo_integration_covers_first_level_contrasts_and_core_group_models(tmp_path: Path):
    """Additional generated Python regression, not the original integration script."""
    rng = np.random.default_rng(44)
    trials = 30
    condition = np.tile([0.0, 1.0], trials // 2)
    covariate = np.linspace(-1.0, 1.0, trials)
    design = np.column_stack((condition, covariate, np.ones(trials)))
    true_beta = np.asarray(
        [
            [[1.2, 0.5, -0.3], [0.8, -0.25, 0.1], [1.5, 0.2, 0.0]],
            [[-0.4, 0.75, 0.5], [0.6, 0.1, -0.2], [0.2, -0.5, 0.9]],
        ]
    )
    response = np.einsum("tp,cfp->cft", design, true_beta)
    response += 0.01 * rng.standard_normal(response.shape)

    ols = std_limo(response, design, method="OLS", parameter_names=["condition", "rt", "constant"])
    expected = np.linalg.pinv(design) @ np.moveaxis(response, -1, 0).reshape(trials, -1)
    expected = np.moveaxis(expected.reshape((3, 2, 3)), 0, -1)
    np.testing.assert_allclose(ols["betas"], expected, rtol=1e-12, atol=1e-12)
    assert np.min(ols["r2"]) > 0.998
    assert np.all((ols["p"] >= 0.0) & (ols["p"] <= 1.0))

    # Golden output from limo_WLS at LIMO Toolbox bff6d166c5338f05d7ed9b37c1b7615d667492af.
    limo_x = np.column_stack((np.ones(12), np.linspace(-1.0, 1.0, 12)))
    limo_beta = np.asarray([[1.0, 2.0, 3.0, 4.0], [0.5, -1.0, 1.5, -0.25]])
    limo_y = limo_x @ limo_beta
    limo_y[-1] += [5.0, 4.0, 6.0, 3.0]
    wls = std_limo(limo_y.T, limo_x, method="WLS")
    np.testing.assert_allclose(
        wls["betas"].T,
        [
            [1.00173322768859, 2.00138658215087, 3.00207987322631, 4.00103993661315],
            [0.504984652334702, -0.996012278132239, 1.50598158280164, -0.247009208599179],
        ],
        rtol=2e-12,
        atol=2e-12,
    )
    np.testing.assert_allclose(
        wls["weights"],
        [
            0.620542368031203,
            0.846061602506803,
            0.972393649026113,
            0.99996019537856,
            1.0,
            1.0,
            0.999977822653864,
            0.975127729877988,
            0.860292565590187,
            0.657526761562131,
            0.404658627171921,
            0.04,
        ],
        rtol=2e-12,
        atol=2e-12,
    )
    assert wls["weight_reduction"] == 3
    limo_irls = std_limo(limo_y.T, limo_x, method="IRLS")
    np.testing.assert_allclose(limo_irls["betas"].T, limo_beta, rtol=2e-12, atol=2e-12)
    np.testing.assert_allclose(limo_irls["weights"][:, -1], 0.0, atol=1e-15)

    contaminated = response.copy()
    contaminated[:, :, -1] += 30.0
    contaminated_ols = std_limo(contaminated, design, method="OLS")
    irls = std_limo(contaminated, design, method="IRLS")
    ols_error = np.linalg.norm(contaminated_ols["betas"] - true_beta)
    irls_error = np.linalg.norm(irls["betas"] - true_beta)
    assert irls_error < ols_error * 0.2
    assert np.max(irls["weights"][..., -1]) < 0.1

    file = tmp_path / "first_level.npz"
    saved = save_limo_result({**ols, "dataset_index": 1, "subject": "S01"}, file)
    loaded = std_limoresults(saved, "load")
    np.testing.assert_allclose(loaded["residuals"], ols["residuals"])
    with pytest.raises(NotImplementedError, match="MATLAB LIMO .mat"):
        std_readfilelimo(tmp_path / "LIMO.mat")
    with pytest.raises(NotImplementedError, match="bootstrap and TFCE"):
        std_limoresults(np.ones((6, 2)), nboot=101)

    subjects = 12
    x = np.linspace(-1.0, 1.0, subjects)
    noise = rng.normal(scale=0.05, size=(subjects, 2, 3))
    group_values = 0.4 + 1.7 * x[:, None, None] + noise
    one_sample = std_limoresults(group_values, "one sample t-test", outputfile=tmp_path / "one_sample.npz")
    scipy_one = stats.ttest_1samp(group_values, 0.0, axis=0)
    np.testing.assert_allclose(one_sample["t"], scipy_one.statistic)
    np.testing.assert_allclose(one_sample["p"], scipy_one.pvalue)
    reloaded_one_sample = std_readfilelimo(one_sample["file"])
    np.testing.assert_allclose(reloaded_one_sample["t"], one_sample["t"])

    paired_other = group_values - (0.25 + 0.01 * x[:, None, None])
    paired = std_limoresults(group_values, "paired t-test", data2=paired_other)
    np.testing.assert_allclose(paired["difference"], 0.25, atol=1e-12)
    first_group, second_group = group_values[:6], group_values[6:]
    independent = std_limoresults(first_group, "two samples t-test", data2=second_group)
    scipy_two = stats.ttest_ind(first_group, second_group, axis=0, equal_var=False)
    np.testing.assert_allclose(independent["t"], scipy_two.statistic)
    np.testing.assert_allclose(independent["p"], scipy_two.pvalue)

    regression = std_limoresults(group_values, "regression", regressors=x)
    np.testing.assert_allclose(regression["betas"][..., 0], 1.7, atol=0.1)
    assert np.min(regression["r2"]) > 0.98
    anova = std_limoresults([first_group, second_group], "N-Ways ANOVA")
    scipy_anova = stats.f_oneway(first_group, second_group, axis=0)
    np.testing.assert_allclose(anova["f"], scipy_anova.statistic)

    labels = np.asarray(["control"] * 6 + ["patient"] * 6)
    ancova_data = 1.2 * x[:, None] + (labels == "patient")[:, None] * 0.8 + rng.normal(0.0, 0.02, (subjects, 2))
    ancova = std_limoresults(ancova_data, "ANCOVA", groups=labels, covariates=x)
    assert np.min(ancova["f"]) > 100.0
    assert np.max(ancova["p"]) < 1e-6


def test_pop_limo_stores_channel_locations_of_a_loaded_dataset():
    sample = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"
    eeg = pop_loadset(str(sample))
    eeg.update({"subject": "S1", "condition": "A"})
    study, alleeg = pop_study(None, [eeg], name="Sample study")
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["A"])
    study, alleeg, _model_files = pop_limo(study, alleeg)
    assert [channel["labels"] for channel in study["limo"]["chanloc"]] == [
        channel["labels"] for channel in alleeg[0]["chanlocs"]
    ]


@pytest.mark.parametrize("selected", [[""], ["S02"]])
def test_pop_limo_fits_all_datasets_without_changing_design_cases(selected):
    study, alleeg = pop_study(None, [_limo_eeg(1), _limo_eeg(2)], name="Subjects")
    study["datasetinfo"][0]["subject"] = ""
    study, _ = std_maketrialinfo(study, alleeg)
    study = std_makedesign(study, alleeg, 1, variable1="face", subjselect=selected)
    fitted, _, files = pop_limo(study, alleeg, method="OLS")
    assert fitted["design"][0]["cases"]["value"] == selected
    assert files["dataset_indices"] == [1, 2]
