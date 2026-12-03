# test_eeg_lat2point.py
import numpy as np
import pytest

from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.popfunc.eeg_lat2point import eeg_lat2point
from eegprep.functions.popfunc.eeg_point2lat import eeg_point2lat
from eegprep.functions.popfunc.pop_select import pop_select
from tests.eeglab_tests import assert_matlab_near, eeglab_test


def _assert_lat2point(eeglab_backend, latencies, epochs, expected, *, time_limits=(-1000, 2000), time_unit=1 / 1000):
    # Source arrays are MATLAB double rows, including the numeric contents of cells.
    latencies = np.asarray(latencies) if isinstance(latencies, np.ndarray) else np.asarray(latencies, dtype=float)
    epochs = np.asarray(epochs) if isinstance(epochs, np.ndarray) else np.asarray(epochs, dtype=float)
    arguments = [np.atleast_2d(latencies), np.atleast_2d(epochs), 1.0, np.array([time_limits], dtype=float)]
    if time_unit is not None:
        arguments.append(time_unit)
    actual = eeglab_backend("eeg_lat2point", *arguments)
    expected = np.array([expected], dtype=float)
    assert_matlab_near(actual, expected)


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_general")
def test_eeg_lat2point_current_suite_general_case(eeglab_backend):
    _assert_lat2point(
        eeglab_backend, [0, 300, 0, 0, 400, 0, 250], [1, 1, 2, 3, 3, 4, 4], [2, 2.3, 6, 10, 10.4, 14, 14.25]
    )


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_cell_epoch")
def test_eeg_lat2point_current_suite_cell_epoch_case(eeglab_backend):
    epochs = np.array([1, 1, 2, 3, 3, 4, 4], dtype=float).astype(object)
    _assert_lat2point(eeglab_backend, [0, 300, 0, 0, 400, 0, 250], epochs, [2, 2.3, 6, 10, 10.4, 14, 14.25])


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_cell_lat")
def test_eeg_lat2point_current_suite_cell_latency_case(eeglab_backend):
    latencies = np.array([0, 300, 0, 0, 400, 0, 250], dtype=float).astype(object)
    _assert_lat2point(eeglab_backend, latencies, [1, 1, 2, 3, 3, 4, 4], [2, 2.3, 6, 10, 10.4, 14, 14.25])


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_one_epoch")
def test_eeg_lat2point_current_suite_single_epoch_broadcast(eeglab_backend):
    _assert_lat2point(eeglab_backend, [0, 300, 0, 0, 400, 0, 250], [1], [2, 2.3, 2, 2, 2.4, 2, 2.25])


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_outbound")
def test_eeg_lat2point_current_suite_clamps_out_of_range_latency(eeglab_backend):
    _assert_lat2point(
        eeglab_backend,
        [0, 300, 0, 0, 400, 0, 250, 3500],
        [1, 1, 2, 3, 3, 4, 4, 4],
        [2, 2.3, 6, 10, 10.4, 14, 14.25, 16],
    )


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_std_timeunit")
def test_eeg_lat2point_current_suite_default_time_unit(eeglab_backend):
    _assert_lat2point(
        eeglab_backend,
        [0, 0.3, 0, 0, 0.4, 0, 0.25],
        [1, 1, 2, 3, 3, 4, 4],
        [2, 2.3, 6, 10, 10.4, 14, 14.25],
        time_limits=(-1, 2),
        time_unit=None,
    )


@eeglab_test("unittesting_popfunc/eeg_lat2point/popfunc_eeg_lat2point_wrapperTest.m", "test_pass_roundoff")
def test_eeg_lat2point_current_suite_last_sample_is_in_range(eeglab_backend):
    n, xmin, epoch = 10, 0.0, np.array([[1.0]])
    for srate in (250.0, 500.0, 1000.0):
        xmax = xmin + (n - 1) / srate
        limits = np.array([[xmin, xmax]])
        last_sample = ((n - 2) / srate + xmin) + 1 / srate  # one eps above xmax, as in pop_select

        points, flag = eeglab_backend("eeg_lat2point", np.array([[0.0, last_sample]]), epoch, srate, limits, nargout=2)
        assert np.ravel(flag).item() == 0
        np.testing.assert_array_equal(np.ravel(points), [1, n])

        # one thousandth of a sample after the last sample: replaced and flagged, with the last sample in the same call
        beyond = xmax + 0.001 / srate
        points, flag = eeglab_backend(
            "eeg_lat2point", np.array([[0.0, last_sample, beyond]]), epoch, srate, limits, nargout=2
        )
        assert np.ravel(flag).item() == 1
        np.testing.assert_array_equal(np.ravel(points), [1, n, n])

        with pytest.raises(Exception, match="out of range"):
            eeglab_backend("eeg_lat2point", np.array([[0.0, beyond]]), epoch, srate, limits, 1.0, outrange=0.0)

    # time limits so large that one eps is more than a sample: a point one sample after the end is still flagged
    points, flag = eeglab_backend(
        "eeg_lat2point", np.array([[1e12 + 1 + 0.001]]), epoch, 1000.0, np.array([[1e12, 1e12 + 1]]), nargout=2
    )
    assert np.ravel(flag).item() == 1
    np.testing.assert_array_equal(np.ravel(points), [1001])


@pytest.mark.parametrize("n", [10, 100_000])
@pytest.mark.parametrize("srate", [250.0, 500.0, 1000.0])
def test_eeg_lat2point_roundoff_tolerance_matches_eeglab(n, srate, caplog):
    # Matches sccn/eeglab#1002 (579a27d0d) and sccn/eeglab_tests#17 (pass_roundoff.m).
    xmin = 0.0
    xmax = xmin + (n - 1) / srate
    last_region_start = float(eeg_point2lat(n - 1, 1, srate, [xmin, xmax])[0]) + 1.0 / srate

    caplog.clear()
    pts, flag = eeg_lat2point([xmin, last_region_start], 1, srate, [xmin, xmax])
    assert flag == 0
    assert caplog.records == []
    np.testing.assert_array_equal(pts, [1.0, float(n)])

    pts_strict, flag_strict = eeg_lat2point([xmin, last_region_start], 1, srate, [xmin, xmax], outrange=0)
    assert flag_strict == 0
    np.testing.assert_array_equal(pts_strict, [1.0, float(n)])

    pts_mixed, flag_mixed = eeg_lat2point([xmin, last_region_start, xmax + 1e-3 / srate], 1, srate, [xmin, xmax])
    assert flag_mixed == 1
    np.testing.assert_array_equal(pts_mixed, [1.0, float(n), float(n)])


@pytest.mark.parametrize("excess_samples", [1e-6, 1.0])
def test_eeg_lat2point_out_of_range_on_long_recording(excess_samples):
    n = 100_000
    srate = 250.0
    xmax = (n - 1) / srate
    beyond = xmax + excess_samples / srate

    pts, flag = eeg_lat2point([0.0, beyond], 1, srate, [0.0, xmax])
    assert flag == 1
    np.testing.assert_array_equal(pts, [1.0, float(n)])

    with pytest.raises(ValueError, match="Points out of range"):
        eeg_lat2point([0.0, beyond], 1, srate, [0.0, xmax], outrange=0)


def test_eeg_lat2point_extreme_and_nonfinite_limits_match_eeglab():
    pts, flag = eeg_lat2point(1e12 + 1.0 + 0.001, 1, 1000.0, [1e12, 1e12 + 1.0])
    assert flag == 1
    np.testing.assert_array_equal(pts, [1001.0])

    pts_ovf, flag_ovf = eeg_lat2point(1e306 + 1e292, 1, 1e3, [1e306, 1e306 + 1e291])
    assert flag_ovf == 1
    np.testing.assert_array_equal(pts_ovf, [9.3555014509439988e293])
    with pytest.raises(ValueError, match="Points out of range"):
        eeg_lat2point(1e306 + 1e292, 1, 1e3, [1e306, 1e306 + 1e291], outrange=0)

    pts_nan, flag_nan = eeg_lat2point([np.nan, 0.05], [1, 1], 250.0, [0.0, 0.036])
    assert flag_nan == 1
    assert np.isnan(pts_nan[0]) and pts_nan[1] == 10.0


def test_pop_select_long_recording_drops_last_sample():
    eeg = eeg_from_data(np.arange(100_000, dtype=float).reshape(1, -1), srate=250.0, xmin=0.0)
    out = pop_select(eeg, point=[2, 99999])
    assert out["pnts"] == 99_998
    np.testing.assert_array_equal(np.ravel(out["data"]), np.arange(1, 99_999, dtype=float))
