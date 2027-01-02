"""Original EEGLAB administrative workflows and supplemental regressions."""

from __future__ import annotations

from copy import deepcopy
import logging
import shutil

import numpy as np
import pytest
from scipy.io import loadmat, savemat

from eegprep import eeg_checkchanlocs, eeg_getdatact
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from tests.eeglab_tests import eeglab_test
from tests.fixtures import SAMPLE_DATASET_PATH


@eeglab_test(
    "unittesting_adminfunc/eeg_checkchanlocs/adminfunc_eeg_checkchanlocs_wrapperTest.m",
    "test_test_eeg_checkchanlocs",
)
def test_upstream_eeg_checkchanlocs_original_continuous_and_epoched_recordings(eeglab_backend, eeglab_suite_root):
    sample_data = eeglab_suite_root / "eeglab/sample_data"
    continuous = eeglab_backend("pop_loadset", str(sample_data / "eeglab_data.set"))
    locations = np.asarray(continuous["chanlocs"])

    eeglab_backend("eeg_checkchanlocs", continuous)

    # MATLAB struct growth fills every other existing field with []. Keep each
    # backend's native struct-array or list-of-dictionaries representation.
    if locations.dtype.names:
        extra = np.empty((1, 2), dtype=locations.dtype)
        for field in locations.dtype.names:
            extra[field].fill(np.empty((0, 0)))
        extra["labels"] = "test"
        continuous["chanlocs"] = np.concatenate((locations, extra), axis=1)
    else:
        continuous["chanlocs"] = [*locations, {"labels": "test"}, {"labels": "test"}]

    eeglab_backend("eeg_checkchanlocs", continuous)

    epoched = eeglab_backend("pop_loadset", str(sample_data / "eeglab_data_epochs_ica.set"))
    eeglab_backend("eeg_checkchanlocs", epoched)


@eeglab_test(
    "unittesting_adminfunc/eeg_getdatact/adminfunc_eeg_getdatact_wrapperTest.m",
    "test_test_eeg_getdatact",
)
def test_upstream_eeg_getdatact_original_recordings_and_eight_calls(eeglab_backend, eeglab_suite_root):
    sample_data = eeglab_suite_root / "eeglab/sample_data"
    continuous = eeglab_backend("pop_loadset", str(sample_data / "eeglab_data.set"))
    channels = np.array([[1.0, 10.0, 32.0]])

    eeglab_backend("eeg_getdatact", continuous)

    eeglab_backend("eeg_getdatact", continuous, "channel", channels, "trialindices", 1.0, "verbose", "on")

    eeglab_backend("eeg_getdatact", continuous, "channel", channels, "trialindices", 1.0, "verbose", "off")

    epoched = eeglab_backend("pop_loadset", str(sample_data / "eeglab_data_epochs_ica.set"))

    eeglab_backend("eeg_getdatact", epoched)

    eeglab_backend("eeg_getdatact", epoched, "channel", channels, "trialindices", 1.0, "verbose", "on")

    eeglab_backend(
        "eeg_getdatact", epoched, "channel", channels, "trialindices", np.arange(1.0, 31.0)[None, :], "verbose", "on"
    )

    eeglab_backend(
        "eeg_getdatact", epoched, "component", np.array([[5.0, 8.0, 20.0]]), "trialindices", 1.0, "verbose", "on"
    )

    eeglab_backend(
        "eeg_getdatact", epoched, "rmcomps", np.arange(1.0, 21.0)[None, :], "trialindices", 1.0, "verbose", "on"
    )


def _load_with_reference(eeglab_backend, sample_data, option_single):
    eeglab_backend("pop_editoptions", "option_single", option_single, nargout=0)
    eeg = eeglab_backend("pop_loadset", "filename", "eeglab_data_epochs_ica.set", "filepath", str(sample_data))
    reference = np.fromfile(sample_data / "eeglab_data_epochs_ica.fdt", dtype="<f4")
    return eeg, reference.reshape(int(eeg["nbchan"]), int(eeg["pnts"]), int(eeg["trials"]), order="F")


@eeglab_test("regression_tests/t_eeg_getdatact_precision.m", "testSinglePrecisionRead")
def test_upstream_eeg_getdatact_single_precision_read(eeglab_backend, eeglab_suite_root, eeglab_options_directory):
    sample_data = eeglab_suite_root / "eeglab/sample_data"
    eeg, reference = _load_with_reference(eeglab_backend, sample_data, 1.0)
    assert eeg["data"].dtype == np.float32
    np.testing.assert_array_equal(eeg["data"], reference)
    info = eeglab_backend(
        "pop_loadset", "filename", "eeglab_data_epochs_ica.set", "filepath", str(sample_data), "loadmode", "info"
    )
    subset = eeglab_backend("eeg_getdatact", info, "channel", np.array([[3.0, 7.0]]))
    assert subset.dtype == np.float32
    np.testing.assert_array_equal(subset, reference[[2, 6]])


@eeglab_test("regression_tests/t_eeg_getdatact_precision.m", "testDoublePrecisionRead")
def test_upstream_eeg_getdatact_double_precision_read(eeglab_backend, eeglab_suite_root, eeglab_options_directory):
    eeg, reference = _load_with_reference(eeglab_backend, eeglab_suite_root / "eeglab/sample_data", 0.0)
    assert eeg["data"].dtype == np.float64
    np.testing.assert_array_equal(eeg["data"], reference.astype(np.float64))


def test_parity_header_only_checkset_and_loaddata(eeglab_backend, eeglab_suite_root, eeglab_options_directory):
    sample_data = eeglab_suite_root / "eeglab/sample_data"
    eeglab_backend("pop_editoptions", "option_single", 1.0, nargout=0)
    info = eeglab_backend(
        "pop_loadset", "filename", "eeglab_data_epochs_ica.set", "filepath", str(sample_data), "loadmode", "info"
    )
    assert info["data"] == "eeglab_data_epochs_ica.fdt"
    assert np.asarray(info["icaact"]).size == 0

    checked = eeglab_backend("eeg_checkset", info)
    assert checked["data"] == "eeglab_data_epochs_ica.fdt"
    assert np.asarray(checked["icaact"]).size == 0

    loaded = eeglab_backend("eeg_checkset", info, "loaddata")
    reference = np.fromfile(sample_data / "eeglab_data_epochs_ica.fdt", dtype="<f4").reshape(32, 384, 80, order="F")
    assert loaded["data"].dtype == np.float32
    np.testing.assert_array_equal(loaded["data"], reference)
    assert loaded["icaact"].shape == (32, 384, 80)


def test_parity_header_only_sample_and_metadata_callers(eeglab_backend, eeglab_suite_root, eeglab_options_directory):
    sample_data = eeglab_suite_root / "eeglab/sample_data"
    eeglab_backend("pop_editoptions", "option_single", 1.0, nargout=0)
    reference = np.fromfile(sample_data / "eeglab_data_epochs_ica.fdt", dtype="<f4").reshape(32, 384, 80, order="F")
    info = eeglab_backend(
        "pop_loadset", "filename", "eeglab_data_epochs_ica.set", "filepath", str(sample_data), "loadmode", "info"
    )

    selected = eeglab_backend("pop_select", info, "channel", np.array([["F3", "FC5"]], dtype=object))
    assert selected["data"].dtype == np.float32
    np.testing.assert_array_equal(selected["data"], reference[[2, 6]])

    cont_info = eeglab_backend(
        "pop_loadset", "filename", "eeglab_data.set", "filepath", str(sample_data), "loadmode", "info"
    )
    cont_full = eeglab_backend("pop_loadset", "filename", "eeglab_data.set", "filepath", str(sample_data))
    types = np.array([["square"]], dtype=object)
    limits = np.array([[-1.0, 2.0]])
    ep_info = eeglab_backend("pop_epoch", cont_info, types, limits)
    ep_full = eeglab_backend("pop_epoch", cont_full, types, limits)
    np.testing.assert_array_equal(ep_info["data"], ep_full["data"])

    edited = eeglab_backend("pop_editset", info, "setname", "x")
    assert edited["data"] == "eeglab_data_epochs_ica.fdt"
    assert edited["setname"] == "x"


def _eeg(*, epoched: bool = False) -> dict:
    data = np.arange(3 * 20, dtype=float).reshape(3, 20)
    pnts = 5 if epoched else 20
    trials = 4 if epoched else 1
    data = data.reshape(3, pnts, trials, order="F") if epoched else data
    weights = np.array([[1.0, 0.5, 0.0], [0.0, 1.0, -0.25], [0.25, 0.0, 1.0]])
    inverse = np.linalg.inv(weights)
    flattened = data.reshape(3, -1, order="F")
    activity = (weights @ flattened).reshape(3, pnts, trials, order="F")
    if not epoched:
        activity = activity[:, :, 0]
    return {
        "data": data,
        "nbchan": 3,
        "pnts": pnts,
        "trials": trials,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": (pnts - 1) / 100.0,
        "chanlocs": np.asarray(
            [
                {"labels": "EEG Fz", "X": 1.0, "Y": 0.0, "Z": 0.0},
                {"labels": "RDA_Cz", "theta": 0.0, "radius": 0.0},
                {"labels": "'Pz'", "theta": 180.0, "radius": 0.5},
            ],
            dtype=object,
        ),
        "urchanlocs": np.array([], dtype=object),
        "chaninfo": {},
        "event": [],
        "icaweights": weights,
        "icasphere": np.eye(3),
        "icawinv": inverse,
        "icachansind": np.arange(3),
        "icaact": activity,
    }


def test_current_eeg_checkchanlocs_normalizes_continuous_epoched_and_extended_locations(caplog):
    continuous = eeg_checkchanlocs(_eeg())
    assert [location["labels"] for location in continuous["chanlocs"]] == ["Fz", "Cz", "Pz"]
    assert all(all(location[field] is not None for field in ("X", "Y", "Z")) for location in continuous["chanlocs"])
    np.testing.assert_allclose(
        [[location[axis] for axis in ("X", "Y", "Z")] for location in continuous["chanlocs"]],
        [[1.0, 0.0, 0.0], [0.0, 0.0, 85.0], [-85.0, 0.0, 0.0]],
        atol=1e-12,
    )
    assert continuous["chaninfo"] == {"plotrad": None, "shrink": None, "nosedir": "+X", "nodatchans": []}
    assert "urchan" not in continuous["chanlocs"][0]

    extended = _eeg()
    extended["chanlocs"] = list(extended["chanlocs"]) + [{"labels": "test"}, {"labels": "test"}]
    with caplog.at_level("WARNING"):
        checked = eeg_checkchanlocs(extended)
    assert len(checked["chanlocs"]) == 5
    assert "same label" in caplog.text

    epoched = eeg_checkchanlocs(_eeg(epoched=True))
    assert epoched["data"].shape == (3, 5, 4)
    assert [location["labels"] for location in epoched["chanlocs"]] == ["Fz", "Cz", "Pz"]


def test_current_eeg_getdatact_channel_component_trial_and_removal_cases():
    continuous = _eeg()
    np.testing.assert_array_equal(eeg_getdatact(continuous), continuous["data"][:, :, None])
    np.testing.assert_array_equal(
        eeg_getdatact(continuous, "channel", [1, 3], "trialindices", 1, "verbose", "on"),
        continuous["data"][[0, 2], :, None],
    )
    np.testing.assert_array_equal(
        eeg_getdatact(continuous, "channel", [1, 3], "trialindices", 1, "verbose", "off"),
        continuous["data"][[0, 2], :, None],
    )

    epoched = _eeg(epoched=True)
    np.testing.assert_array_equal(eeg_getdatact(epoched), epoched["data"])
    np.testing.assert_array_equal(
        eeg_getdatact(epoched, channel=[1, 3], trialindices=1),
        epoched["data"][[0, 2], :, :1],
    )
    np.testing.assert_array_equal(
        eeg_getdatact(epoched, channel=[1, 3], trialindices="1:4"),
        epoched["data"][[0, 2]],
    )
    np.testing.assert_array_equal(
        eeg_getdatact(epoched, component=[1, 3], trialindices=1), epoched["icaact"][[0, 2], :, :1]
    )

    expected = epoched["data"] - np.einsum(
        "c,st->cst",
        epoched["icawinv"][:, 0],
        epoched["icaact"][0],
    )
    np.testing.assert_allclose(eeg_getdatact(epoched, rmcomps=[1]), expected, atol=1e-12)


@pytest.fixture
def five_channels_and_montage(epochs):
    eeg = pop_select(epochs, channel=["Fz", "Cz", "Pz", "Oz", "C3"])
    locations = [*eeg["chanlocs"], next(loc for loc in epochs["chanlocs"] if loc["labels"] == "C4")]
    return eeg, locations


@pytest.mark.parametrize("interpolate", [False, True])
def test_eeg_getdatact_returns_reversed_request_in_recorded_order(five_channels_and_montage, interpolate):
    eeg, locations = five_channels_and_montage
    result = eeg_getdatact(eeg, channel=[5, 4, 3, 2, 1], interp=locations if interpolate else None)
    assert result.shape == (5, 384, 80)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, eeg["data"])


def test_eeg_getdatact_checks_channel_numbers_after_interpolation(five_channels_and_montage):
    eeg, locations = five_channels_and_montage
    result = eeg_getdatact(eeg, channel=[1, 2, 3, 4, 5, 6, 7], interp=locations)
    assert result.shape == (6, 384, 80)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, eeg_getdatact(eeg, interp=locations))


def test_eeg_getdatact_selects_montage_rows_when_all_recorded_channels_are_requested(five_channels_and_montage):
    eeg, locations = five_channels_and_montage
    four_channels = pop_select(eeg, channel=["Fz", "Cz", "Pz", "Oz"])
    channels = [1, 2, 3, 4, 5]

    np.testing.assert_array_equal(eeg_getdatact(eeg, channel=channels, interp=locations), eeg["data"])

    combined = eeg_getdatact([eeg, four_channels], channel=channels, interp=locations)
    assert combined.shape == (5, 384, 160)


def test_eeg_getdatact_skips_repeated_and_missing_channels(five_channels_and_montage):
    eeg, _ = five_channels_and_montage
    result = eeg_getdatact(eeg, channel=[7, 5, 2, 5])
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, eeg["data"][[1, 4]])


def test_eeg_getdatact_no_matching_channels_preserves_sample_count(five_channels_and_montage):
    eeg, _ = five_channels_and_montage
    empty = eeg_getdatact(eeg, channel=[7])
    flat = eeg_getdatact(eeg, channel=[7], reshape="2d")
    combined = eeg_getdatact([eeg, eeg], channel=[7], reshape="2d")
    assert empty.shape == (0, 384, 80)
    assert flat.shape == (0, 30720)
    assert combined.shape == (0, 61440)
    assert empty.dtype == flat.dtype == combined.dtype == np.float32


def test_eeg_getdatact_computes_component_activity_when_icaact_is_none():
    eeg = _eeg()
    expected = (eeg["icaweights"][[0, 2]] @ eeg["icasphere"] @ eeg["data"])[:, :, np.newaxis]
    missing = _eeg()
    del missing["icaact"]
    for dataset in ({**eeg, "icaact": None}, {**eeg, "icaact": np.array([])}, missing):
        np.testing.assert_allclose(eeg_getdatact(dataset, component=[1, 3]), expected)


def test_eeg_getdatact_computes_uncached_activity_backprojection_and_two_dimensional_shape():
    eeg = _eeg(epoched=True)
    eeg["icaact"] = np.array([])
    components = eeg_getdatact(eeg, component=[1, 2], trialindices=[2, 4])
    expected = (eeg["icaweights"] @ eeg["data"].reshape(3, -1, order="F")).reshape(3, 5, 4, order="F")
    np.testing.assert_allclose(components, expected[[0, 1]][:, :, [1, 3]])

    projection = eeg_getdatact(eeg, component=[1, 2], projchan=[1, 3])
    np.testing.assert_allclose(
        projection,
        np.einsum("ci,ist->cst", eeg["icawinv"][[0, 2], :2], expected[:2]),
        atol=1e-12,
    )
    labeled_projection = eeg_getdatact(eeg, component=[1, 2], projchan=["EEG Fz", "'Pz'"])
    np.testing.assert_allclose(labeled_projection, projection)
    flattened = eeg_getdatact(eeg, channel=[1, 3], reshape="2d")
    np.testing.assert_array_equal(flattened, eeg["data"][[0, 2]].reshape(2, -1, order="F"))


def test_eeg_getdatact_concatenates_datasets_and_reports_continuous_boundaries():
    first = _eeg()
    first["data"] = first["data"][:, :5]
    first["icaact"] = first["icaact"][:, :5]
    first["pnts"] = 5
    first["event"] = [{"type": "boundary", "latency": 3.5}]
    second = deepcopy(first)
    second["data"] = second["data"] + 100
    second["icaact"] = second["icaweights"] @ second["data"]

    combined, boundaries = eeg_getdatact([first, second], return_boundaries=True)
    np.testing.assert_array_equal(combined, np.concatenate([first["data"], second["data"]], axis=1)[:, :, None])
    np.testing.assert_array_equal(boundaries, [3.0, 5.0, 8.0])


def test_eeg_checkchanlocs_separates_fiducials_and_rotates_nose_direction():
    eeg = _eeg()
    eeg["chanlocs"] = [
        {"labels": "Cz", "type": "EEG", "X": 0.0, "Y": 1.0, "Z": 0.0, "theta": 0.0, "sph_theta": 90.0},
        {"labels": "Nz", "type": "FID", "X": 1.0, "Y": 0.0, "Z": 0.0, "theta": 90.0, "sph_theta": 0.0},
    ]
    eeg["chaninfo"] = {"nosedir": "+Y"}

    checked = eeg_checkchanlocs(eeg)

    assert [location["labels"] for location in checked["chanlocs"]] == ["Cz"]
    assert [location["labels"] for location in checked["chaninfo"]["nodatchans"]] == ["Nz"]
    assert checked["chaninfo"]["nosedir"] == "+X"
    assert checked["chaninfo"]["originalnosedir"] == "+Y"
    np.testing.assert_allclose(
        [checked["chanlocs"][0]["X"], checked["chanlocs"][0]["Y"]],
        [1.0, 0.0],
        atol=1e-12,
    )


def test_eeg_checkchanlocs_lower_form_preserves_datachan_flags_and_meg_defaults():
    locations = [
        {"labels": "MLC11", "type": "MEG", "datachan": 1},
        {"labels": "Explicit", "type": "FID", "datachan": 1},
        {"labels": "Fid", "type": "", "datachan": 0, "urchan": 4},
    ]

    data_locations, info, all_locations = eeg_checkchanlocs(locations)

    assert [location["labels"] for location in data_locations] == ["MLC11", "Explicit"]
    assert [location["labels"] for location in info["nodatchans"]] == ["Fid"]
    assert [location["datachan"] for location in all_locations] == [1, 1, 0]
    assert all("datachan" not in location for location in data_locations)
    assert info["nodatchans"][0]["datachan"] == 0
    assert info["topoplot"] == ["conv", "on", "headrad", 0.3]


def test_eeg_getdatact_reads_fdt_dat_and_info_only_set_storage(tmp_path):
    eeg = _eeg()
    expected = np.asarray(eeg["data"][:, :5], dtype=np.float32)
    metadata = {**eeg, "pnts": 5, "data": "samples.fdt", "filepath": str(tmp_path), "filename": "source.set"}
    expected.reshape(-1, order="F").tofile(tmp_path / "samples.fdt")
    np.testing.assert_array_equal(eeg_getdatact(metadata)[:, :, 0], expected)

    frames = expected.T
    frames.reshape(-1, order="F").tofile(tmp_path / "samples.dat")
    metadata["data"] = "samples.dat"
    np.testing.assert_array_equal(eeg_getdatact(metadata)[:, :, 0], expected)

    saved = {
        **eeg,
        "data": expected,
        "pnts": 5,
        "trials": 1,
        "xmax": 0.04,
        "times": np.arange(5, dtype=float) * 10.0,
        "icaact": np.array([]),
    }
    set_path = tmp_path / "embedded.set"
    pop_saveset(saved, set_path, savemode="onefile")
    info_only = pop_loadset(set_path, loadmode="info")
    np.testing.assert_array_equal(eeg_getdatact(info_only)[:, :, 0], expected)


def test_eeg_getdatact_accepts_cached_components_without_inverse_and_interpolates_target_locations():
    eeg = _eeg(epoched=True)
    expected = np.asarray(eeg["icaact"][[0], :, :1])
    eeg["icasphere"] = np.array([])
    eeg["icawinv"] = np.array([])
    np.testing.assert_array_equal(eeg_getdatact(eeg, component=[1], trialindices=1), expected)

    interpolation_eeg = {
        "data": np.arange(4 * 8, dtype=float).reshape(4, 8),
        "nbchan": 4,
        "pnts": 8,
        "trials": 1,
        "xmin": 0.0,
        "xmax": 0.07,
        "chanlocs": [
            {"labels": "X+", "X": 1.0, "Y": 0.0, "Z": 0.0},
            {"labels": "X-", "X": -1.0, "Y": 0.0, "Z": 0.0},
            {"labels": "Y+", "X": 0.0, "Y": 1.0, "Z": 0.0},
            {"labels": "Y-", "X": 0.0, "Y": -1.0, "Z": 0.0},
        ],
    }
    target = deepcopy(interpolation_eeg["chanlocs"])
    target.append({"labels": "Z+", "X": 0.0, "Y": 0.0, "Z": 1.0})
    interpolated = eeg_getdatact(interpolation_eeg, interp=target)
    assert interpolated.shape == (5, 8, 1)
    np.testing.assert_array_equal(interpolated[:4, :, 0], interpolation_eeg["data"])
    assert np.all(np.isfinite(interpolated[4]))


def test_eeg_getdatact_reads_external_component_activity(tmp_path):
    eeg = _eeg(epoched=True)
    activity = np.asarray(eeg["icaact"], dtype=np.float32)
    rows = np.stack([component.reshape(-1, order="F") for component in activity])
    rows.tofile(tmp_path / "external.icaact")
    eeg["data"] = np.array([])
    eeg["icaact"] = np.array([])
    eeg["filepath"] = str(tmp_path)
    eeg["filename"] = "external.set"

    np.testing.assert_array_equal(eeg_getdatact(eeg, component=[2]), activity[[1]])


def test_eeg_getdatact_names_the_float_file_unless_verbose_is_off(caplog):
    expected_message = f"Reading float file '{SAMPLE_DATASET_PATH.with_suffix('.fdt')}'..."
    with caplog.at_level(logging.INFO, logger="eegprep"):
        info = pop_loadset(SAMPLE_DATASET_PATH, loadmode="info")
    assert expected_message not in caplog.messages

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep"):
        data = eeg_getdatact(info)
    assert caplog.messages == [expected_message]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep"):
        silent = eeg_getdatact(info, verbose="off")
    assert caplog.messages == []
    np.testing.assert_array_equal(silent, data)

    load_message = f"pop_loadset(): loading file {SAMPLE_DATASET_PATH} ..."
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep"):
        from_path = eeg_getdatact(SAMPLE_DATASET_PATH)
    assert caplog.messages == [load_message, expected_message]

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep"):
        silent_from_path = eeg_getdatact(str(SAMPLE_DATASET_PATH), verbose="off")
    assert caplog.messages == [load_message]
    np.testing.assert_array_equal(silent_from_path, from_path, strict=True)
    np.testing.assert_array_equal(from_path, data)


@pytest.mark.parametrize("verbose", ["on", "off"])
@pytest.mark.parametrize("stored_in", ["set", "icaact"])
def test_eeg_getdatact_stored_activity_gives_no_float_file_message(stored_in, verbose, tmp_path, caplog):
    original = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
    path = tmp_path / original.name
    shutil.copyfile(original.with_suffix(".fdt"), path.with_suffix(".fdt"))
    activity = pop_loadset(original)["icaact"]
    eeg = loadmat(original, mat_dtype=True)["EEG"]
    if stored_in == "set":
        eeg["icaact"][0, 0] = activity
    else:
        activity.astype("<f4").transpose(0, 2, 1).tofile(path.with_suffix(".icaact"))
    savemat(path, {"EEG": eeg}, long_field_names=True)
    caplog.clear()

    with caplog.at_level(logging.INFO, logger="eegprep"):
        result = eeg_getdatact(path, component=[1, 2, 3], verbose=verbose)
    assert not [message for message in caplog.messages if message.startswith("Reading float file")]
    np.testing.assert_allclose(result, activity[:3], rtol=1e-6)


def test_eeg_getdatact_component_read_keeps_the_float_file_message(caplog):
    path = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
    expected = eeg_getdatact(path, component=[1, 2, 3])
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep"):
        actual = eeg_getdatact(path, component=[1, 2, 3], verbose="off")
    assert caplog.messages.count(f"Reading float file '{path.with_suffix('.fdt')}'...") == 1
    np.testing.assert_array_equal(actual, expected, strict=True)


def _removal_messages(caplog):
    return [message for message in caplog.messages if message.startswith(("Reading float file", "Removing "))]


@pytest.mark.parametrize("source", ["path", "info", "all"])
def test_eeg_getdatact_removal_messages(source, caplog):
    path = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
    dataset = path if source == "path" else pop_loadset(path, loadmode=source)
    reading = f"Reading float file '{path.with_suffix('.fdt')}'..."
    removing = "Removing 3 artifactual components"
    caplog.set_level(logging.INFO, logger="eegprep")
    caplog.clear()
    result = eeg_getdatact(dataset, rmcomps=[1, 2, 3])
    assert _removal_messages(caplog) == ([removing] if source == "all" else [reading, removing, reading])

    caplog.clear()
    quiet = eeg_getdatact(dataset, rmcomps=[1, 2, 3], verbose="off")
    assert _removal_messages(caplog) == ([] if source == "all" else [reading])
    np.testing.assert_array_equal(quiet, result, strict=True)


@pytest.mark.parametrize("source", ["external", "stored", "embedded"])
def test_eeg_getdatact_removal_without_second_float_message(source, tmp_path, caplog):
    original = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
    path = tmp_path / original.name
    loaded = pop_loadset(original)
    eeg = loadmat(original, mat_dtype=True)["EEG"]
    if source == "embedded":
        eeg["data"][0, 0] = loaded["data"]
        eeg["datfile"][0, 0] = ""
    else:
        shutil.copyfile(original.with_suffix(".fdt"), path.with_suffix(".fdt"))
        if source == "stored":
            eeg["icaact"][0, 0] = loaded["icaact"]
        else:
            loaded["icaact"].astype("<f4").transpose(0, 2, 1).tofile(path.with_suffix(".icaact"))
    savemat(path, {"EEG": eeg}, long_field_names=True)

    expected = [] if source == "embedded" else [f"Reading float file '{path.with_suffix('.fdt')}'..."]
    caplog.set_level(logging.INFO, logger="eegprep")
    caplog.clear()
    result = eeg_getdatact(path, rmcomps=[1, 2, 3])
    assert _removal_messages(caplog) == [*expected, "Removing 3 artifactual components"]

    caplog.clear()
    quiet = eeg_getdatact(path, rmcomps=[1, 2, 3], verbose="off")
    assert _removal_messages(caplog) == []
    np.testing.assert_array_equal(quiet, result, strict=True)

    for verbose in ("on", "off"):
        caplog.clear()
        eeg_getdatact(path, component=[1, 2, 3], verbose=verbose)
        assert _removal_messages(caplog) == []
