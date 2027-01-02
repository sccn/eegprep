from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from eegprep import (
    clean_artifacts,
    clean_drifts,
    eeg_checkset,
    eeg_interp,
    eeg_runica,
    pop_loadset,
    pop_runica,
    pop_saveset,
    pop_select,
)
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS, EEGOptions, double_precision_inside
from eegprep.functions.adminfunc.eeg_readoptions import eeg_readoptions
from eegprep.functions.adminfunc.pop_editoptions import pop_editoptions
from eegprep.functions.popfunc.eeg_amica import load_amica_model
from tests.eeglab_tests import eeglab_test
from tests.fixtures import SAMPLE_DATASET_PATH


def _reference_option_script(eeglab_backend, request, script, *variables):
    if request.config.getoption("--eeglab-backend") == "matlab":
        return eeglab_backend(
            "eegprep_test_run_script", script, np.array([variables], dtype=object), nargout=int(bool(variables))
        )
    # MATLAB initializes caller variables with scripts; Python exposes the
    # actual defaults/settings object instead of executing .m files at runtime.
    return EEGOptions().to_dict() if script == "eeg_optionsbackup" else EEG_OPTIONS


@eeglab_test("unittesting_adminfunc/eeg_options/adminfunc_eeg_options_wrapperTest.m", "test_pass_general")
def test_reference_eeg_options_script(eeglab_backend, eeglab_suite_root, request):
    if (eeglab_suite_root / "eeglab/functions/adminfunc/eeg_options.m").is_file():
        _reference_option_script(eeglab_backend, request, "eeg_options")


@eeglab_test("unittesting_adminfunc/eeg_optionsbackup/adminfunc_eeg_optionsbackup_wrapperTest.m", "test_pass_general")
def test_reference_eeg_optionsbackup_script(eeglab_backend, eeglab_suite_root, request):
    if (eeglab_suite_root / "eeglab/functions/adminfunc/eeg_optionsbackup.m").is_file():
        _reference_option_script(eeglab_backend, request, "eeg_optionsbackup")


@eeglab_test("unittesting_adminfunc/eeglab_options/adminfunc_eeglab_options_wrapperTest.m", "test_pass_general")
def test_reference_eeglab_options_storedisk_exists(eeglab_backend, eeglab_suite_root, request):
    assert (eeglab_suite_root / "eeglab/functions/adminfunc/eeg_options.m").is_file()
    variables = _reference_option_script(eeglab_backend, request, "eeglab_options", "option_storedisk")
    assert "option_storedisk" in variables


@eeglab_test("unittesting_adminfunc/eeg_readoptions/adminfunc_eeg_readoptions_wrapperTest.m", "test_pass_general")
def test_reference_eeg_readoptions_general(eeglab_backend, eeglab_suite_root):
    path = eeglab_suite_root / "eeglab/functions/adminfunc/eeg_options.m"
    if path.is_file():
        _, options = eeglab_backend("eeg_readoptions", str(path), nargout=2)
        assert np.asarray(options).size


@eeglab_test("unittesting_adminfunc/eeg_readoptions/adminfunc_eeg_readoptions_wrapperTest.m", "test_pass_backup")
def test_reference_eeg_readoptions_backup(eeglab_backend, eeglab_suite_root):
    backup = np.array([[("option_storedisk",), ("option_rememberfolder",)]], dtype=[("varname", object)])
    path = eeglab_suite_root / "eeglab/functions/adminfunc/eeg_options.m"
    if path.is_file():
        _, options = eeglab_backend("eeg_readoptions", str(path), backup, nargout=2)
        records = options.ravel(order="F") if isinstance(options, np.ndarray) else options
        assert np.asarray(records[0]["value"]).size
        assert np.asarray(records[1]["value"]).size


@pytest.fixture(autouse=True)
def restore_eeg_options():
    original = dict(EEG_OPTIONS)
    try:
        yield
    finally:
        EEG_OPTIONS.clear()
        EEG_OPTIONS.update(original)


def test_pop_editoptions_updates_known_options_and_returns_history_command():
    command = pop_editoptions(option_computeica=0, option_storedisk=1)

    assert EEG_OPTIONS["option_computeica"] == 0
    assert EEG_OPTIONS["option_storedisk"] == 1
    assert command == "pop_editoptions('option_computeica', 0, 'option_storedisk', 1);"


def test_pop_editoptions_accepts_matlab_name_value_pairs():
    command = pop_editoptions("option_computeica", 0, "option_storedisk", 1)

    assert EEG_OPTIONS["option_computeica"] == 0
    assert EEG_OPTIONS["option_storedisk"] == 1
    assert command == "pop_editoptions('option_computeica', 0, 'option_storedisk', 1);"


@pytest.mark.parametrize("option_single", [1, 0])
def test_processed_dataset_equals_its_saved_and_reloaded_copy(tmp_path, option_single):
    """A save and reload between two steps changes nothing (Arnaud Delorme, sccn/eegprep issue 1182)."""
    pop_editoptions(option_single=option_single)
    full = pop_loadset(str(SAMPLE_DATASET_PATH))
    eeg = eeg_runica(clean_drifts(pop_select(full, channel=[1, 2, 3, 4, 5, 6]), [0.25, 0.75]), maxsteps=2)
    precision = np.float32 if option_single else np.float64
    assert eeg["data"].dtype == precision
    assert eeg["icaact"].dtype == precision
    assert eeg_interp(eeg, full["chanlocs"])["data"].dtype == precision

    pop_saveset(deepcopy(eeg), str(tmp_path / "step.set"))
    reloaded = pop_loadset(str(tmp_path / "step.set"))

    if option_single:
        np.testing.assert_array_equal(reloaded["data"], eeg["data"])
        np.testing.assert_array_equal(reloaded["icaact"], eeg["icaact"])
    else:
        assert np.any(reloaded["data"] != eeg["data"])


def _six_channels():
    return pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), channel=[1, 2, 3, 4, 5, 6])


def _in_double_precision(eeg):
    """Give the data values that single precision cannot hold, as a gain applied in the console does."""
    eeg["data"] = eeg["data"].astype(np.float64) / 3
    return eeg


def _saved_and_reloaded(eeg, folder):
    pop_saveset(deepcopy(eeg), str(folder / "step.set"))
    return pop_loadset(str(folder / "step.set"))


@pytest.mark.parametrize("mode", ["subset", "all", "separate", "concatenate", "concatcond"])
def test_pop_runica_refreshes_ica_channels_in_chaninfo(mode):
    eeg = eeg_checkset(pop_runica(_six_channels(), icatype="runica", maxsteps=2))
    subset = [2, 3, 4]
    if mode == "all":
        eeg = eeg_checkset(pop_runica(eeg, icatype="runica", chanind=subset, maxsteps=2))
    original = eeg["chaninfo"]["icachansind"].copy()

    if mode in ("subset", "all"):
        options = {} if mode == "all" else {"chanind": subset}
        outputs = [pop_runica(eeg, icatype="runica", maxsteps=2, **options)]
    else:
        options = {} if mode == "separate" else {mode: "on"}
        outputs = pop_runica([eeg, eeg], icatype="runica", chanind=subset, dataset=[1, 2], maxsteps=2, **options)

    np.testing.assert_array_equal(eeg["chaninfo"]["icachansind"], original)
    expected = np.arange(6) if mode == "all" else [1, 2, 3]
    for output in outputs:
        np.testing.assert_array_equal(output["icachansind"], expected)
        np.testing.assert_array_equal(output["chaninfo"]["icachansind"], expected)
        assert not np.shares_memory(output["icachansind"], output["chaninfo"]["icachansind"])


def test_pop_runica_on_a_channel_subset_equals_its_saved_and_reloaded_copy(tmp_path):
    """``pop_runica.m:655`` ends with ``eeg_checkset``, which rounds the channels left out of the ICA too."""
    eeg = pop_runica(_in_double_precision(_six_channels()), icatype="runica", chanind=[1, 2, 3, 4], maxsteps=2)
    reloaded = _saved_and_reloaded(eeg, tmp_path)

    assert eeg["data"].dtype == np.float32
    np.testing.assert_array_equal(reloaded["data"], eeg["data"])
    np.testing.assert_array_equal(reloaded["icaact"], eeg["icaact"])


def test_pop_runica_on_concatenated_datasets_equals_their_saved_and_reloaded_copies(tmp_path):
    """``pop_runica.m:653``: ``eeg_checkset`` rounds each dataset and computes its activations."""
    eeg = _six_channels()
    half = eeg["pnts"] // 2
    parts = [
        _in_double_precision(pop_select(eeg, point=[1, half])),
        _in_double_precision(pop_select(eeg, point=[half + 1, eeg["pnts"]])),
    ]

    for part in pop_runica(parts, icatype="runica", dataset=[1, 2], concatenate="on", maxsteps=2):
        reloaded = _saved_and_reloaded(part, tmp_path)
        assert part["data"].dtype == np.float32
        assert part["icaact"].shape == (6, half)
        np.testing.assert_array_equal(reloaded["data"], part["data"])
        np.testing.assert_array_equal(reloaded["icaact"], part["icaact"])


@pytest.mark.parametrize("icachansind", [None, [0, 1, 2, 3, 4, 5]])
def test_load_amica_model_takes_a_dataset_eeg_checkset_has_not_normalized(icachansind):
    """``load_amica_model`` worked without ``icachansind``, and with a list, before the activations were rounded."""
    eeg = eeg_runica(_six_channels(), maxsteps=2)
    mods = {
        "W": eeg["etc"]["icaweights_beforerms"][:, :, np.newaxis],
        "S": eeg["etc"]["icasphere_beforerms"],
        "A": eeg["icawinv"][:, :, np.newaxis],
        "num_pcs": 6,
        "num_models": 1,
    }
    expected = load_amica_model(eeg, mods)["icaact"]

    del eeg["icachansind"]
    if icachansind is not None:
        eeg["icachansind"] = icachansind

    np.testing.assert_array_equal(load_amica_model(eeg, mods)["icaact"], expected)


def test_ica_inside_double_precision_returns_the_activations_of_the_option_off():
    """Inside ``double_precision_inside`` nothing is rounded, so no activation is computed again from rounded data."""
    eeg = _in_double_precision(_six_channels())
    with double_precision_inside():
        inside = eeg_runica(deepcopy(eeg), maxsteps=2)
    pop_editoptions(option_single=0)

    np.testing.assert_array_equal(inside["icaact"], eeg_runica(deepcopy(eeg), maxsteps=2)["icaact"])


def test_clean_artifacts_rounds_once_at_its_end():
    """Without pre-ASR channel selection or removal, stages keep double precision until the final rounding."""
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    options = {"ChannelCriterion": "off", "LineNoiseCriterion": "off", "WindowCriterion": "off"}
    rounded = clean_artifacts(eeg, **options)[0]
    pop_editoptions(option_single=0)
    double = clean_artifacts(eeg, **options)[0]

    assert eeg["data"].dtype == rounded["data"].dtype == np.float32
    assert double["data"].dtype == np.float64
    np.testing.assert_array_equal(rounded["data"], double["data"].astype(np.float32))


def test_double_precision_inside_leaves_the_shared_options_alone():
    """A long task keeps double precision between its steps without changing what the console or another task sees."""
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    eeg["data"] = eeg["data"].astype(np.float64)

    with double_precision_inside():
        inside = eeg_checkset(deepcopy(eeg))["data"].dtype
        with ThreadPoolExecutor(max_workers=1) as pool:
            elsewhere = pool.submit(lambda: eeg_checkset(deepcopy(eeg))["data"].dtype).result()
        assert EEG_OPTIONS["option_single"] == 1

    assert inside == np.float64
    assert elsewhere == np.float32


def test_eeg_readoptions_parses_matlab_option_file():
    option_file = Path(__file__).parent / "data" / "eeg_options_parser_input.m"

    header, options = eeg_readoptions(option_file)

    values = {option["varname"]: option["value"] for option in options}
    assert "Do not edit or remove this file" in header
    assert values["option_storedisk"] == 0
    assert values["option_single"] == 1
    assert values["option_cachesize"] == 500
    assert all(set(option) == {"varname", "value", "description"} for option in options)


def test_eeg_readoptions_fills_requested_backup_records_only():
    option_file = Path(__file__).parent / "data" / "eeg_options_parser_input.m"
    backup = [
        {"varname": "option_storedisk", "description": "stored", "value": None},
        {"varname": "option_rememberfolder", "description": "folder", "value": None},
    ]

    _header, options = eeg_readoptions(option_file, backup)

    assert options == [
        {"varname": "option_storedisk", "description": "stored", "value": 0},
        {"varname": "option_rememberfolder", "description": "folder", "value": 1},
    ]


def test_preferences_height_follows_the_visible_rows(qt_dialogs):
    from dataclasses import replace

    from eegprep.functions.adminfunc.pop_editoptions import pop_editoptions_dialog_spec

    spec = pop_editoptions_dialog_spec(EEG_OPTIONS)
    heights = []
    for form in (
        spec,
        replace(
            spec,
            geometry=spec.geometry[:-1],
            controls=spec.controls[:-2],
            geomvert=spec.geomvert[:-1] if spec.geomvert else (),
        ),
    ):
        qt_dialogs.build(form)
        dialog = qt_dialogs.dialogs[-1]
        dialog.show()
        heights.append(dialog.height())
    assert heights[0] > heights[1]
