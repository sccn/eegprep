import copy
import os
import unittest
import numpy as np
import pytest

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.popfunc.eeg_interp import eeg_interp, spheric_spline, computeg
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_select import pop_select
from tests.eeglab_tests import eeglab_test
from tests.eeglab_tests.matlab_output_transport import present_compared_output

# Test Case	(Python vs. MATLAB)         Max Absolute	Max Relative	Scenario
# test_parity_multiple_trials	        5.11e-04	1.99e-02 (1.99%)	3 trials, 3 channels, 1 trial
# test_parity_spherical_crd	            3.89e-04	2.76e-03 (0.28%)	SphericalCRD method, 3 channels, 1 trial
# test_parity_custom_params	            3.43e-04	2.08e-03 (0.21%)	Custom parameters, 3 channels, 1 trial
# test_parity_spherical_kang	        2.81e-04	2.98e-03 (0.30%)	SphericalKang method, 3 channels, 1 trial
# test_parity_spherical_basic	        2.50e-04	3.18e-03 (0.32%)	Basic spherical, 3 channels, 1 trial
# test_parity_custom_time_range	        2.49e-04	2.02e-03 (0.20%)	Custom time range, 3 channels


def test_ica_channel_copy_after_reorder(subset_ica):
    locations = subset_ica["chanlocs"]
    labels = [locations[i]["labels"] for i in subset_ica["icachansind"]]
    order = [*range(30), 31, 30]
    result = eeg_interp(subset_ica, [copy.deepcopy(locations[i]) for i in order], "spherical")
    indices = result["icachansind"]
    assert [result["chanlocs"][i]["labels"] for i in indices] == labels
    copied = result["chaninfo"]["icachansind"]
    np.testing.assert_array_equal(copied, indices)
    assert isinstance(indices, np.ndarray) and isinstance(copied, np.ndarray)
    assert not np.shares_memory(indices, copied)


def test_spherical_interpolation_computes_in_double_and_keeps_the_input_dtype():
    coords = np.array(
        [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ]
    )
    chanlocs = [
        {"labels": f"E{index + 1}", "X": float(x), "Y": float(y), "Z": float(z)}
        for index, (x, y, z) in enumerate(coords)
    ]
    values = (np.random.RandomState(5).standard_normal((5, 40)) * 80.0).astype(np.float32)
    eeg32 = {
        "data": values,
        "nbchan": 5,
        "pnts": 40,
        "trials": 1,
        "srate": 100,
        "xmin": 0.0,
        "xmax": 0.39,
        "chanlocs": chanlocs,
    }
    eeg64 = copy.deepcopy(eeg32)
    eeg64["data"] = values.astype(np.float64)

    out32 = eeg_interp(eeg32, [1])
    out64 = eeg_interp(eeg64, [1])
    single_computation = eeg_interp(eeg32, [1], dtype="float32")

    assert out32["data"].dtype == np.float32
    assert out64["data"].dtype == np.float64
    np.testing.assert_array_equal(out32["data"], out64["data"].astype(np.float32))
    assert np.max(np.abs(single_computation["data"][0] - out32["data"][0])) > 0


def test_current_suite_checkinterp_preserves_existing_channels_when_restoring_montage():
    eeg = pop_loadset("sample_data/eeglab_data.set")
    eeg["data"] = eeg["data"][:, :1000]
    eeg["pnts"] = 1000
    original_locs = eeg["chanlocs"]
    reduced = pop_select(eeg, nochannel=list(range(0, eeg["nbchan"], 4)))

    restored = eeg_interp(reduced, original_locs)

    restored_labels = [loc["labels"] for loc in restored["chanlocs"]]
    reduced_labels = [loc["labels"] for loc in reduced["chanlocs"]]
    for reduced_index, label in enumerate(reduced_labels):
        restored_index = restored_labels.index(label)
        np.testing.assert_array_equal(restored["data"][restored_index], reduced["data"][reduced_index])


@pytest.mark.parametrize(
    "method, first, last",
    [
        # EEGLAB 4ef2319ec, MATLAB R2025b: pop_interp(EEG, [3 11 28], method), EEG.data(3, 1:3, 1) and (28, end-2:end, 80)
        ("spherical", [3.7650812, 20.935234, 12.156916], [-4.3911514, 3.4472926, -2.9878838]),
        # EEGLAB 'spherical' values: 'sphericalfast' uses the same spline and parameters.
        ("sphericalfast", [3.7650812, 20.935234, 12.156916], [-4.3911514, 3.4472926, -2.9878838]),
        ("sphericalKang", [3.6159534, 20.69146, 12.006569], [-4.4803, 3.3543127, -3.0622766]),
    ],
)
def test_channels_without_location_are_left_out(method, first, last):
    # eeg_interp.m lines 221-226: a channel without location is neither a source nor a target
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    original = eeg["data"].copy()
    labels = [loc["labels"] for loc in eeg["chanlocs"]]
    assert [label for label, loc in zip(labels, eeg["chanlocs"]) if np.size(loc["X"]) == 0] == ["EOG1", "EOG2"]

    out = eeg_interp(eeg, [3, 11, 28], method=method)

    kept = np.setdiff1d(np.arange(32), [2, 10, 27])
    np.testing.assert_array_equal(out["data"][kept], original[kept])
    np.testing.assert_allclose(out["data"][2, :3, 0], first, rtol=1e-6)
    np.testing.assert_allclose(out["data"][27, -3:, 79], last, rtol=1e-6)


@pytest.mark.parametrize("method", ["spherical", "invdist", "spacetime"])
def test_request_for_a_channel_without_location_returns_the_dataset_unchanged(method):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    original = eeg["data"].copy()

    out = eeg_interp(eeg, ["EOG1"], method=method)

    assert out["nbchan"] == 32
    np.testing.assert_array_equal(out["data"], original)


@pytest.mark.parametrize(
    "order, selection, expected",
    [
        ("reverse", np.array([31, 8, 19, 4]), [2, 25, 14, 29]),
        ("rotate_left", np.array([[31], [8], [19], [4]]), [[30], [7], [18], [3]]),
    ],
)
def test_reordering_preserves_dipfit_electrodes(order, selection, expected):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    eeg["dipfit"] = {"chansel": selection.copy()}
    locations = list(eeg["chanlocs"])
    requested = locations[::-1] if order == "reverse" else locations[1:] + locations[:1]
    original = eeg["data"].copy()
    labels = [loc["labels"] for loc in locations]

    out = eeg_interp(eeg, requested, "spherical")

    selected = out["dipfit"]["chansel"]
    assert isinstance(selected, np.ndarray)
    np.testing.assert_array_equal(selected, expected)
    old_rows = selection.ravel() - 1
    new_rows = selected.ravel() - 1
    assert [out["chanlocs"][i]["labels"] for i in new_rows] == [labels[i] for i in old_rows]
    np.testing.assert_array_equal(out["data"][new_rows], original[old_rows])
    np.testing.assert_array_equal(eeg["dipfit"]["chansel"], selection)
    np.testing.assert_array_equal(eeg["data"], original)
    assert [loc["labels"] for loc in eeg["chanlocs"]] == labels


def test_reordering_remaps_dipfit_list_without_ica():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    for field in ("icasphere", "icaweights", "icawinv", "icaact", "icachansind"):
        eeg[field] = np.array([])
    eeg["dipfit"] = {"chansel": [31, 8, 19, 4]}

    out = eeg_interp(eeg, list(eeg["chanlocs"])[::-1], "spherical")

    assert out["dipfit"]["chansel"] == [2, 25, 14, 29]
    assert eeg["dipfit"]["chansel"] == [31, 8, 19, 4]


@pytest.mark.parametrize("restore", [False, True], ids=["same_order", "restore_channel_10"])
def test_dipfit_indices_stay_unchanged_without_a_pure_reorder(restore):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    locations = list(eeg["chanlocs"])
    if restore:
        eeg = pop_select(eeg, nochannel=[9])
    eeg["dipfit"] = {"chansel": [31, 8, 19, 4]}

    out = eeg_interp(eeg, locations, "spherical")

    assert out["dipfit"]["chansel"] == [31, 8, 19, 4]


@pytest.mark.parametrize("dipfit", [{}, {"chansel": []}, {"chansel": ["Oz", "FC1"]}])
def test_reordering_leaves_dipfit_without_numeric_indices_unchanged(dipfit):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    eeg["dipfit"] = copy.deepcopy(dipfit)

    out = eeg_interp(eeg, list(eeg["chanlocs"])[::-1], "spherical")

    assert out["dipfit"] == dipfit


def test_own_channel_locations_with_unlocated_channels_return_the_dataset_unchanged():
    # eeg_interp.m line 146: the same number of channels is a return before any interpolation
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    original = eeg["data"].copy()

    out = eeg_interp(eeg, eeg["chanlocs"])

    assert out["nbchan"] == 32
    np.testing.assert_array_equal(out["data"], original)


@pytest.mark.parametrize(
    "order",
    [np.arange(32), np.arange(31, -1, -1), np.roll(np.arange(32), -2)],
    ids=["original", "reversed", "rotated"],
)
def test_complete_location_list_keeps_recorded_positions_and_samples(order):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    locations = eeg["chanlocs"]
    requested = copy.deepcopy(list(locations[order]))
    requested[0]["X"] += 10
    expected_data = eeg["data"][order]
    labels = [loc["labels"] for loc in locations]
    ica_labels = [labels[i] for i in eeg["icachansind"]]

    out = eeg_interp(eeg, requested, "spherical")

    assert out["nbchan"] == len(order)
    assert out["data"].dtype == eeg["data"].dtype
    np.testing.assert_array_equal(out["data"], expected_data)
    for actual, original in zip(out["chanlocs"], locations[order], strict=True):
        for field in ("labels", "X", "Y", "Z"):
            np.testing.assert_array_equal(actual[field], original[field])
    assert requested[0]["X"] == locations[order[0]]["X"] + 10
    if order[0] != 0:
        assert [out["chanlocs"][i]["labels"] for i in out["icachansind"]] == ica_labels
        np.testing.assert_array_equal(out["icachansind"], out["chaninfo"]["icachansind"])


def test_missing_channel_uses_supplied_positions_and_keeps_recorded_samples():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    requested = copy.deepcopy(list(eeg["chanlocs"]))
    requested[0]["X"] += 10
    reduced = pop_select(eeg, nochannel=["FC6"])

    out = eeg_interp(reduced, requested, "spherical")

    assert out["nbchan"] == 32
    assert out["chanlocs"][0]["labels"] == "FPz"
    assert out["chanlocs"][0]["X"] == requested[0]["X"]
    kept = [i for i, loc in enumerate(requested) if loc["labels"] != "FC6"]
    np.testing.assert_array_equal(out["data"][kept], reduced["data"])


def test_dataset_without_any_channel_location_is_refused():
    # eeg_interp.m lines 106-108: isempty([tmplocs.X]) is an error before the request is read
    eeg = pop_select(pop_loadset("sample_data/eeglab_data_epochs_ica.set"), channel=["EOG1", "EOG2"])

    with pytest.raises(RuntimeError, match="Channel locations required"):
        eeg_interp(eeg, [1])


@eeglab_test("unittesting_popfunc/eeg_interp/popfunc_eeg_interp_wrapperTest.m", "test_test_eeg_interp")
def test_reference_interp_original_methods_and_shuffled_montage(eeglab_backend, eeglab_suite_root):
    directory = eeglab_suite_root / "eeglab/sample_data"
    eeg = eeglab_backend("pop_loadset", str(directory / "eeglab_data.set"))
    eeg["chanlocs"] = eeglab_backend(
        "pop_chanedit",
        eeg["chanlocs"],
        "load",
        np.array([[str(directory / "eeglab_chan32.locs"), "filetype", ""]], dtype=object),
        "shrink",
        -0.1,
    )
    eeg["pnts"] = 1000.0
    eeg["data"] = eeg["data"][:, :1000]
    eeg = eeglab_backend("eeg_checkset", eeg)
    for method in ("spherical", "invdist"):
        eeglab_backend("eeg_interp", eeg, np.arange(1.0, 17.0)[None, :], method)
        eeglab_backend("eeg_interp", eeg, np.empty((0, 0)), method)
    locations = eeg["chanlocs"]
    eeg = eeglab_backend(
        "pop_select", eeg, "nochannel", np.arange(1.0, float(np.asarray(eeg["nbchan"]).item()) + 1, 4)[None, :]
    )
    _reference_checkinterp(eeg, eeglab_backend("eeg_interp", eeg, locations))
    shuffled = eeglab_backend("shuffle", locations)
    _reference_checkinterp(eeg, eeglab_backend("eeg_interp", eeg, shuffled))


def _reference_checkinterp(first, second):
    first = present_compared_output("eeg_interp", first)
    second = present_compared_output("eeg_interp", second)
    first_labels = first["chanlocs"]["labels"].ravel(order="F").tolist()
    second_labels = second["chanlocs"]["labels"].ravel(order="F").tolist()
    if len(first_labels) > len(second_labels):
        _reference_checkinterp(second, first)
        return
    for index, label in enumerate(first_labels):
        matches = [other for other, candidate in enumerate(second_labels) if candidate == label]
        if matches:
            # checkinterp.m checks only the first sample of matching channels.
            assert np.all(first["data"][index, 0] == second["data"][matches, 0])


class TestEegInterpPlanarGeometry(unittest.TestCase):
    def test_planar_theta_radius_degrees_match_xy_fallback(self):
        n_channels = 6
        n_points = 24
        data = np.arange(n_channels * n_points, dtype=float).reshape(n_channels, n_points)
        chanlocs = []
        for theta in np.linspace(-150, 150, n_channels):
            theta_rad = np.deg2rad(theta)
            radius = 0.45
            x = radius * np.sin(theta_rad)
            y = radius * np.cos(theta_rad)
            chanlocs.append(
                {
                    "labels": f"Ch{len(chanlocs) + 1}",
                    "theta": theta,
                    "radius": radius,
                    "X": x,
                    "Y": y,
                    "Z": 0.75,
                }
            )

        eeg_theta = {
            "data": data.copy(),
            "nbchan": n_channels,
            "pnts": n_points,
            "trials": 1,
            "srate": 100,
            "xmin": 0.0,
            "xmax": (n_points - 1) / 100,
            "chanlocs": chanlocs,
        }
        eeg_xy = copy.deepcopy(eeg_theta)
        for loc in eeg_xy["chanlocs"]:
            loc["theta"] = []
            loc["radius"] = []

        by_theta = eeg_interp(eeg_theta, [1], method="invdist")
        by_xy = eeg_interp(eeg_xy, [1], method="invdist")

        np.testing.assert_allclose(by_theta["data"], by_xy["data"], rtol=1e-12, atol=1e-12)

    def test_invdist_matches_matlab_griddata_v4_reference(self):
        # Reference values from tests/matlab/eeg_interp_invdist_reference.m.
        theta = [-140, -75, -20, 35, 90, 160, 10, -110]
        radius = [0.42, 0.31, 0.48, 0.20, 0.37, 0.45, 0.12, 0.26]
        t = np.arange(4.0)
        ch = np.arange(1.0, 9.0)[:, None]
        data = 30 * np.sin(0.7 * ch + 0.9 * t) + 5 * ch - 2 * t
        chanlocs = [
            {
                "labels": f"Ch{index + 1}",
                "theta": float(th),
                "radius": float(rad),
                "X": float(rad * np.sin(np.deg2rad(th))),
                "Y": float(rad * np.cos(np.deg2rad(th))),
                "Z": 0.5,
            }
            for index, (th, rad) in enumerate(zip(theta, radius, strict=True))
        ]
        eeg = {
            "data": data.copy(),
            "nbchan": 8,
            "pnts": 4,
            "trials": 1,
            "srate": 100,
            "xmin": 0.0,
            "xmax": 0.03,
            "chanlocs": chanlocs,
        }
        expected = np.array(
            [
                [19.293392274206361, 12.459539788326644, 18.446712421667883, 31.405583222582891],
                [19.049689241564323, 19.391389774225093, 29.296517434036119, 39.989660193181265],
            ]
        )

        result = eeg_interp(eeg, [4, 7], method="invdist")

        np.testing.assert_allclose(result["data"][[3, 6]], expected, rtol=1e-10)
        np.testing.assert_array_equal(result["data"][[0, 1, 2, 4, 5, 7]], data[[0, 1, 2, 4, 5, 7]])


@pytest.mark.matlab_oracle
@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestEegInterpParity(unittest.TestCase):
    """Test parity between Python eeg_interp and MATLAB eeg_interp.m"""

    def setUp(self):
        """Set up MATLAB interface and test EEG data"""
        self.eeglab = get_eeglab('MAT')

        # Create a simple EEG structure for parity testing
        n_channels = 32
        n_timepoints = 1000
        n_trials = 1

        np.random.seed(42)  # For reproducible tests
        self.test_EEG = {
            'data': np.random.randn(n_channels, n_timepoints, n_trials) * 50,
            'nbchan': n_channels,
            'pnts': n_timepoints,
            'trials': n_trials,
            'srate': 500,
            'xmin': -1.0,
            'xmax': 1.0,
            'times': linspace(-1.0 * 1000.0, 1.0 * 1000.0, n_timepoints),
            'chanlocs': [],
            # Required fields for pop_saveset
            'icaact': np.array([]),
            'icawinv': np.array([]),
            'icasphere': np.array([]),
            'icaweights': np.array([]),
            'icachansind': np.array([]),
            'urchanlocs': [],
            'chaninfo': {},
            'ref': 'common',
            'history': '',
            'saved': 'no',
            'etc': {},
        }

        for i in range(n_channels):
            theta = 2 * np.pi * i / n_channels
            phi = np.pi / 6 + (np.pi / 3) * (i % 8) / 8

            x = np.cos(phi) * np.cos(theta)
            y = np.cos(phi) * np.sin(theta)
            z = np.sin(phi)

            # Add some standard channel names for first few channels
            if i == 0:
                label = 'Fp1'
            elif i == 1:
                label = 'Fp2'
            elif i == 2:
                label = 'F7'
            elif i == 3:
                label = 'F3'
            else:
                label = f'Ch{i + 1}'

            self.test_EEG['chanlocs'].append(
                {
                    'labels': label,
                    'X': x,
                    'Y': y,
                    'Z': z,
                    'theta': np.arctan2(y, x),
                    'radius': np.sqrt(x**2 + y**2),
                    'sph_theta': theta,
                    'sph_phi': phi,
                    'sph_radius': 1.0,  # Unit sphere
                    'type': 'EEG',
                    'urchan': i,  # 0-based original channel index
                    'ref': '',
                }
            )

    def _compare_eeg_results(self, py_result, ml_result):
        """Helper method to compare Python and MATLAB EEG results"""
        # Compare interpolated data (handle shape differences for single trial)
        if py_result['data'].ndim == 3 and ml_result['data'].ndim == 2 and py_result['trials'] == 1:
            # MATLAB returns 2D for single trial, Python returns 3D
            py_data_2d = py_result['data'][:, :, 0]  # Extract single trial
            self.assertEqual(py_data_2d.shape, ml_result['data'].shape)

            # Check if the data is close (allow for numerical differences)
            max_abs_diff = np.max(np.abs(py_data_2d - ml_result['data']))
            max_rel_diff = np.max(np.abs(py_data_2d - ml_result['data']) / (np.abs(ml_result['data']) + 1e-12))

            # Allow for reasonable numerical differences in interpolation
            self.assertLess(max_abs_diff, 5e-2, f"Max absolute difference: {max_abs_diff}")
            self.assertLess(max_rel_diff, 5e-2, f"Max relative difference: {max_rel_diff}")
        else:
            self.assertEqual(py_result['data'].shape, ml_result['data'].shape)
            max_abs_diff = np.max(np.abs(py_result['data'] - ml_result['data']))
            max_rel_diff = np.max(np.abs(py_result['data'] - ml_result['data']) / (np.abs(ml_result['data']) + 1e-12))

            self.assertLess(max_abs_diff, 5e-2, f"Max absolute difference: {max_abs_diff}")
            self.assertLess(max_rel_diff, 5e-2, f"Max relative difference: {max_rel_diff}")

        # Compare structure fields
        self.assertEqual(py_result['nbchan'], ml_result['nbchan'])
        self.assertEqual(py_result['pnts'], ml_result['pnts'])
        self.assertEqual(py_result['trials'], ml_result['trials'])

    def test_parity_spherical_basic(self):
        """Test parity for basic spherical interpolation with channel indices"""
        bad_chans = [0, 1, 2]  # NumPy rows of the first three channels
        bad_chans_matlab = [1, 2, 3]  # 1-based for MATLAB

        # Python interpolation
        py_result = eeg_interp(self.test_EEG, np.asarray(bad_chans) + 1, method='spherical')

        # MATLAB interpolation
        ml_result = self.eeglab.eeg_interp(self.test_EEG, bad_chans_matlab, 'spherical')

        self._compare_eeg_results(py_result, ml_result)

    def test_parity_spherical_kang(self):
        """Test parity for sphericalKang method"""
        bad_chans = [5, 10]
        bad_chans_matlab = [6, 11]  # 1-based for MATLAB

        py_result = eeg_interp(self.test_EEG, np.asarray(bad_chans) + 1, method='sphericalKang')
        ml_result = self.eeglab.eeg_interp(self.test_EEG, bad_chans_matlab, 'sphericalKang')

        # Compare results using the helper method
        self._compare_eeg_results(py_result, ml_result)

    def test_parity_spherical_crd(self):
        """Test parity for sphericalCRD method"""
        bad_chans = [3, 7]
        bad_chans_matlab = [4, 8]  # 1-based for MATLAB

        py_result = eeg_interp(self.test_EEG, np.asarray(bad_chans) + 1, method='sphericalCRD')
        ml_result = self.eeglab.eeg_interp(self.test_EEG, bad_chans_matlab, 'sphericalCRD')

        # Compare results using the helper method
        self._compare_eeg_results(py_result, ml_result)

    def test_parity_custom_params(self):
        """Test parity with custom parameters"""
        bad_chans = [1, 4]
        bad_chans_matlab = [2, 5]  # 1-based for MATLAB
        custom_params = (1e-6, 3, 10)

        py_result = eeg_interp(self.test_EEG, np.asarray(bad_chans) + 1, params=custom_params)

        # Convert tuple to numpy array for MATLAB
        custom_params_array = np.array(custom_params)
        ml_result = self.eeglab.eeg_interp(self.test_EEG, bad_chans_matlab, [], [], custom_params_array)

        # Compare results using the helper method
        self._compare_eeg_results(py_result, ml_result)

    def test_parity_custom_time_range(self):
        bad_chans = [2, 8]
        bad_chans_matlab = [3, 9]
        t_range = (-0.5, 0.5)
        times_ms = linspace(
            self.test_EEG["xmin"] * 1000.0,
            self.test_EEG["xmax"] * 1000.0,
            self.test_EEG["pnts"],
        )
        inside = (times_ms >= t_range[0] * 1000.0) & (times_ms <= t_range[1] * 1000.0)

        py_partial = eeg_interp(self.test_EEG, np.asarray(bad_chans) + 1, method="spherical", t_range=t_range)
        py_full = eeg_interp(self.test_EEG, np.asarray(bad_chans) + 1, method="spherical")
        ml_full = self.eeglab.eeg_interp(self.test_EEG, bad_chans_matlab, "spherical")
        ml_partial = self.eeglab.eeg_interp(self.test_EEG, bad_chans_matlab, "spherical", np.array(t_range))

        py_data = py_partial["data"][:, :, 0] if py_partial["data"].ndim == 3 else py_partial["data"]
        full_data = py_full["data"][:, :, 0] if py_full["data"].ndim == 3 else py_full["data"]
        original = self.test_EEG["data"][:, :, 0]
        np.testing.assert_array_equal(py_data[np.ix_(bad_chans, ~inside)], original[np.ix_(bad_chans, ~inside)])
        np.testing.assert_array_equal(py_data[:, inside], full_data[:, inside])

        ml_partial_data = np.asarray(ml_partial["data"])
        if ml_partial_data.ndim == 3:
            ml_partial_data = ml_partial_data[:, :, 0]
        self._compare_eeg_results(py_full, ml_full)
        self._compare_eeg_results(py_partial, ml_partial)
        # the samples outside the range are the original ones in EEGLAB too (single precision through the bridge)
        np.testing.assert_allclose(
            ml_partial_data[np.ix_(bad_chans, ~inside)], original[np.ix_(bad_chans, ~inside)], rtol=0, atol=1e-5
        )

    def test_parity_multiple_trials(self):
        """Test parity with multiple trials (epochs)"""
        multi_trial_EEG = self.test_EEG.copy()
        multi_trial_EEG['trials'] = 3
        multi_trial_EEG['data'] = np.random.randn(32, 1000, 3) * 50

        bad_chans = [0, 5, 10]
        bad_chans_matlab = [1, 6, 11]  # 1-based for MATLAB

        py_result = eeg_interp(multi_trial_EEG, np.asarray(bad_chans) + 1, method='spherical')
        ml_result = self.eeglab.eeg_interp(multi_trial_EEG, bad_chans_matlab, 'spherical')

        # Compare results using the helper method
        self._compare_eeg_results(py_result, ml_result)


@pytest.mark.matlab_oracle
@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestSphericalSplineParity(unittest.TestCase):
    """Test parity between Python spheric_spline and MATLAB spheric_spline"""

    def setUp(self):
        """Set up MATLAB interface and test data"""
        self.eeglab = get_eeglab('MAT')

        np.random.seed(42)
        n_good = 10
        n_bad = 3
        n_points = 100

        xyz_good = np.random.randn(3, n_good)
        xyz_good /= np.linalg.norm(xyz_good, axis=0)

        xyz_bad = np.random.randn(3, n_bad)
        xyz_bad /= np.linalg.norm(xyz_bad, axis=0)

        self.xelec, self.yelec, self.zelec = xyz_good
        self.xbad, self.ybad, self.zbad = xyz_bad
        self.values = np.random.randn(n_good, n_points)
        self.params = (0, 4, 7)

    def test_parity_spheric_spline_different_params(self):
        """Test parity with different parameter sets"""
        param_sets = [
            (0, 4, 7),  # spherical
            (1e-8, 3, 50),  # sphericalKang
            (1e-5, 4, 100),  # sphericalCRD (reduced iterations for speed)
        ]

        for params in param_sets:
            with self.subTest(params=params):
                py_result = spheric_spline(
                    self.xelec, self.yelec, self.zelec, self.xbad, self.ybad, self.zbad, self.values, params
                )

                # Convert tuple to numpy array for MATLAB
                params_array = np.array(params)
                ml_result = self.eeglab.spheric_spline(
                    self.xelec, self.yelec, self.zelec, self.xbad, self.ybad, self.zbad, self.values, params_array
                )

                # Extract interpolated values (4th output from MATLAB)
                if isinstance(ml_result, (list, tuple)) and len(ml_result) >= 4:
                    ml_interpolated = ml_result[3]
                else:
                    ml_interpolated = ml_result

                self.assertEqual(py_result.shape, ml_interpolated.shape)
                self.assertTrue(np.allclose(py_result, ml_interpolated, atol=1e-10))


@pytest.mark.matlab_oracle
@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestComputeGParity(unittest.TestCase):
    """Test parity between Python computeg and MATLAB computeg"""

    def setUp(self):
        """Set up MATLAB interface and test data"""
        self.eeglab = get_eeglab('MAT')

        self.x = np.array([0.1, 0.2, 0.3])
        self.y = np.array([0.4, 0.5, 0.6])
        self.z = np.array([0.7, 0.8, 0.9])
        self.xelec = np.array([0.0, 1.0])
        self.yelec = np.array([0.0, 0.0])
        self.zelec = np.array([1.0, 1.0])
        self.params = (0, 4, 7)

    def test_parity_computeg_different_params(self):
        """Test parity with different parameter values"""
        param_sets = [
            (0, 2, 5),
            (0, 4, 7),
            (1e-8, 3, 20),  # Reduced iterations for speed
        ]

        for params in param_sets:
            with self.subTest(params=params):
                py_result = computeg(self.x, self.y, self.z, self.xelec, self.yelec, self.zelec, params)

                # Convert tuple to numpy array for MATLAB
                params_array = np.array(params)
                ml_result = self.eeglab.computeg(
                    self.x, self.y, self.z, self.xelec, self.yelec, self.zelec, params_array
                )

                self.assertEqual(py_result.shape, ml_result.shape)
                self.assertTrue(np.allclose(py_result, ml_result, atol=1e-10))

        # The time range restoration code should have been executed
        # (lines 86-87 in the original code)
        # Note: Some values might be NaN or Inf for identical points, that's expected


class TestEegInterpChanlocs(unittest.TestCase):
    """Test the new chanloc structure functionality in eeg_interp"""

    def setUp(self):
        """Set up test EEG structure with known channel layout"""
        self.test_EEG = {
            'data': np.random.randn(4, 100, 1),  # 4 channels, 100 time points, 1 trial
            'nbchan': 4,
            'pnts': 100,
            'trials': 1,
            'srate': 500,
            'xmin': 0,
            'xmax': 0.2,
            'chanlocs': [
                {'labels': 'Fp1', 'X': 0.1, 'Y': 0.8, 'Z': 0.6},
                {'labels': 'Fp2', 'X': -0.1, 'Y': 0.8, 'Z': 0.6},
                {'labels': 'F3', 'X': 0.4, 'Y': 0.6, 'Z': 0.7},
                {'labels': 'F4', 'X': -0.4, 'Y': 0.6, 'Z': 0.7},
            ],
        }

        self.original_data = self.test_EEG['data'].copy()

    def test_chanloc_no_overlap_appends_channels(self):
        """Test Case 2: No overlap should append new channels"""
        new_chanlocs = [
            {'labels': 'T7', 'X': 0.8, 'Y': 0.0, 'Z': 0.6},
            {'labels': 'T8', 'X': -0.8, 'Y': 0.0, 'Z': 0.6},
        ]

        result = eeg_interp(self.test_EEG.copy(), new_chanlocs)

        # Should have original 4 + 2 new = 6 channels
        self.assertEqual(result['nbchan'], 6)
        self.assertEqual(len(result['chanlocs']), 6)
        self.assertEqual(result['data'].shape, (6, 100, 1))

        # Original data should be preserved in first 4 channels
        np.testing.assert_array_equal(result['data'][:4, :, :], self.original_data)

        # New channels should have interpolated data (not zeros)
        new_channel_data = result['data'][4:, :, :]
        self.assertFalse(np.allclose(new_channel_data, 0))

        # Channel labels should be correct
        expected_labels = ['Fp1', 'Fp2', 'F3', 'F4', 'T7', 'T8']
        actual_labels = [ch['labels'] for ch in result['chanlocs']]
        self.assertEqual(actual_labels, expected_labels)

    def test_chanloc_partial_overlap_case(self):
        """Test partial overlap case (not subset, not disjoint)"""
        partial_overlap_chanlocs = [
            {'labels': 'Fp1', 'X': 0.1, 'Y': 0.8, 'Z': 0.6},  # exists
            {'labels': 'T7', 'X': 0.8, 'Y': 0.0, 'Z': 0.6},  # new
            {'labels': 'F3', 'X': 0.4, 'Y': 0.6, 'Z': 0.7},  # exists
        ]

        result = eeg_interp(self.test_EEG.copy(), partial_overlap_chanlocs)

        # Should interpolate the channels that exist (Fp1=0, F3=2)
        # Original data should be preserved, but interpolated channels should change
        self.assertEqual(result['nbchan'], 4)  # Original structure preserved
        self.assertEqual(result['data'].shape, (4, 100, 1))

        # Channels 0 (Fp1) and 2 (F3) should have been interpolated
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(result['data'][0, :, :], self.original_data[0, :, :])
        with self.assertRaises(AssertionError):
            np.testing.assert_array_equal(result['data'][2, :, :], self.original_data[2, :, :])

        # Channels 1 (Fp2) and 3 (F4) should be preserved (not in bad_chans)
        np.testing.assert_array_equal(result['data'][1, :, :], self.original_data[1, :, :])
        np.testing.assert_array_equal(result['data'][3, :, :], self.original_data[3, :, :])

    def test_chanloc_with_multiple_trials(self):
        """Test chanloc functionality with multiple trials"""
        multi_trial_EEG = self.test_EEG.copy()
        multi_trial_EEG['data'] = np.random.randn(4, 100, 3)  # 3 trials
        multi_trial_EEG['trials'] = 3
        original_multi_data = multi_trial_EEG['data'].copy()

        # Test superset case with multi-trial data
        superset_chanlocs = [
            {'labels': 'Fp1', 'X': 0.1, 'Y': 0.8, 'Z': 0.6},
            {'labels': 'Fp2', 'X': -0.1, 'Y': 0.8, 'Z': 0.6},
            {'labels': 'F3', 'X': 0.4, 'Y': 0.6, 'Z': 0.7},
            {'labels': 'F4', 'X': -0.4, 'Y': 0.6, 'Z': 0.7},
            {'labels': 'C3', 'X': 0.6, 'Y': 0.0, 'Z': 0.8},
        ]

        result = eeg_interp(multi_trial_EEG, superset_chanlocs)

        # Should handle 3D data correctly
        self.assertEqual(result['data'].shape, (5, 100, 3))
        self.assertEqual(result['nbchan'], 5)

        # Original data should be preserved in correct positions
        np.testing.assert_array_equal(result['data'][:4, :, :], original_multi_data)


if __name__ == '__main__':
    unittest.main()


_ICA_FIELDS = ("icaweights", "icasphere", "icawinv", "icaact", "specicaact")
_REJECTIONS = [
    f"icarej{name}{suffix}" for name in ("jp", "kurt", "manual", "thresh", "const", "freq") for suffix in ("", "E")
]
_STATS = ("icajp", "icajpE", "icakurt", "icakurtE", "compenta", "compentr", "compkurta", "compkurtr", "compkurtdist")


def _comparable_fields(eeg):
    # NumPy cannot compare object arrays of dictionaries containing empty arrays.
    return {k: v.tolist() if isinstance(v, np.ndarray) and v.dtype == object else v for k, v in eeg.items()}


@pytest.fixture
def ica_recording():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    eeg["reject"].update({key: np.ones(32) for key in _REJECTIONS})
    eeg["reject"]["gcompreject"] = np.arange(32) < 2
    eeg["reject"]["rejmanual"] = np.arange(80) == 2
    eeg["stats"].update({key: np.ones(32) for key in _STATS})
    eeg["stats"]["jp"] = np.arange(32)
    eeg["etc"]["ic_classification"] = {"ICLabel": {"classifications": np.full((32, 7), 1 / 7)}}
    eeg["etc"]["oldicaweights"] = eeg["icaweights"].copy()
    eeg["specicaact"] = np.ones((32, 2))
    eeg["dipfit"] = {"model": [{"rv": 0.1}] * 32, "chansel": np.arange(1, 33)}
    return eeg


@pytest.mark.parametrize(
    "channels, options, labels",
    [
        ([1], {}, "FPz"),
        (["FPz"], {}, "FPz"),
        ([3, 11, 28], {}, "F3 T7 PO4"),
        (["PO4", "T7", "F3"], {}, "F3 T7 PO4"),
        ([1], {"method": "invdist"}, "FPz"),
        ([1], {"method": "sphericalfast", "params": (0, 4, 7)}, "FPz"),
        ([1], {"t_range": (0, 0.2)}, "FPz"),
    ],
)
def test_replaced_ica_inputs(ica_recording, channels, options, labels, caplog, capsys):
    eeg = ica_recording
    before = copy.deepcopy(eeg)
    reference = eeg_interp(dict(eeg, **{k: np.array([]) for k in (*_ICA_FIELDS, "icachansind")}), channels, **options)
    assert not caplog.messages
    out = eeg_interp(eeg, channels, **options)
    assert caplog.messages == [
        f"eeg_interp: ICA decomposition removed because interpolated channel(s) were used to compute it: {labels}. "
        "Subtract components before interpolating, or compute the ICA again."
    ]
    np.testing.assert_equal(_comparable_fields(eeg), _comparable_fields(before))
    np.testing.assert_array_equal(out["data"], reference["data"], strict=True)
    for key in (*_ICA_FIELDS, "icachansind"):
        assert out[key].size == 0
    assert out["chaninfo"]["icachansind"].size == 0
    for key in (*_REJECTIONS, "gcompreject"):
        assert out["reject"][key].size == 0
    for key in _STATS:
        assert out["stats"][key].size == 0
    assert "ic_classification" not in out["etc"]
    assert out["dipfit"]["model"] == []
    for field, key in (("reject", "rejmanual"), ("stats", "jp"), ("etc", "oldicaweights"), ("dipfit", "chansel")):
        np.testing.assert_equal(out[field][key], before[field][key])
    for key in ("chanlocs", "event", "history"):
        np.testing.assert_equal(_comparable_fields(out)[key], _comparable_fields(before)[key])
    caplog.clear()
    capsys.readouterr()
    eeg_checkset(out)
    captured = capsys.readouterr()
    assert "ica activ" not in (captured.out + captured.err + caplog.text).lower()


def test_interpolated_ica_round_trip(ica_recording, tmp_path):
    path = str(tmp_path / "interp.set")
    pop_saveset(eeg_interp(ica_recording, [1]), path, savemode="onefile")
    loaded = pop_loadset(path)
    for key in (*_ICA_FIELDS, "icachansind"):
        assert np.size(loaded[key]) == 0
    assert np.size(loaded["reject"]["gcompreject"]) == 0


@pytest.mark.parametrize("label", ["FPz", "PO4"])
@pytest.mark.parametrize("implicit_inputs", [False, True])
def test_restore_outside_ica(label, implicit_inputs, caplog):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    reduced = pop_select(eeg, nochannel=[label])
    if implicit_inputs:
        reduced["icachansind"] = np.array([], dtype=int)
        reduced["chaninfo"]["icachansind"] = reduced["icachansind"]
    caplog.clear()
    restored = eeg_interp(reduced, eeg["chanlocs"])
    assert not caplog.messages
    for key in _ICA_FIELDS:
        np.testing.assert_equal(restored[key], reduced[key])
    indices = restored["icachansind"]
    np.testing.assert_array_equal(restored["chaninfo"]["icachansind"], indices)
    assert [restored["chanlocs"][i]["labels"] for i in indices] == [c["labels"] for c in reduced["chanlocs"]]
    weights = finite_matmul(reduced["icaweights"], reduced["icasphere"])
    original = finite_matmul(weights, reduced["data"].reshape(31, -1))
    assert np.isfinite(original).all()
    np.testing.assert_array_equal(finite_matmul(weights, restored["data"][indices].reshape(31, -1)), original)


@pytest.mark.parametrize("case", ["outside", "empty", "unlocated", "reverse", "no_samples"])
def test_unchanged_ica_inputs(ica_recording, case, caplog):
    eeg = ica_recording
    if case == "outside":
        eeg["icawinv"] = eeg["icawinv"][1:]
        eeg["icaweights"] = np.linalg.pinv(eeg["icawinv"])
        eeg["icasphere"] = np.eye(31)
        eeg["icachansind"] = np.arange(1, 32)
        eeg["icaact"] = np.array([])
        eeg_checkset(eeg)
    channels = {"empty": [], "unlocated": ["EOG1"], "reverse": list(reversed(eeg["chanlocs"]))}.get(case, [1])
    caplog.clear()
    out = eeg_interp(eeg, channels, t_range=(10, 11) if case == "no_samples" else None)
    assert not caplog.messages
    for key in (*_ICA_FIELDS, "reject", "stats", "etc"):
        np.testing.assert_equal(out[key], eeg[key])
    np.testing.assert_array_equal(out["data"][out["icachansind"]], eeg["data"][eeg["icachansind"]])
    if case == "outside":
        assert not np.array_equal(eeg["data"][0], out["data"][0])


def test_implicit_ica_inputs(ica_recording, caplog):
    ica_recording["icachansind"] = np.array([], dtype=int)
    ica_recording["chanlocs"][0]["labels"] = ""
    out = eeg_interp(ica_recording, [1])
    assert out["icaweights"].size == 0
    assert "compute it: 1." in caplog.messages[0]


def test_partial_locations_replace_ica_input(ica_recording, caplog):
    locations = ica_recording["chanlocs"]
    out = eeg_interp(ica_recording, [locations[0], dict(locations[2], labels="New")])
    changed = not np.array_equal(out["data"][0], ica_recording["data"][0])
    assert (out["icaweights"].size == 0) == changed
    assert len(caplog.messages) == int(changed)
