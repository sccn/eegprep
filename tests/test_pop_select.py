# test_pop_select.py
import os
import unittest
import math
from pathlib import Path
import numpy as np
import copy
import pytest
import scipy.io

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.miscfunc.pinv import pinv
from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_epoch import pop_epoch
from tests.fixtures import SAMPLE_DATASET_PATH, create_test_eeg

# where the test resources
web_root = 'https://sccntestdatasets.s3.us-east-2.amazonaws.com/'
local_url = os.path.join(os.path.dirname(__file__), '../sample_data/')


def ensure_file(fname: str) -> str:  # duplicate of test_clean_rawdata.py
    """Download a file if it does not exist and return the local path."""
    full_url = f"{web_root}{fname}"
    local_file = os.path.abspath(f"{local_url}{fname}")
    if not os.path.exists(local_file):
        from urllib.request import urlretrieve

        urlretrieve(full_url, local_file)
    return local_file


def _chan_labels(EEG):
    labs = []
    if EEG['chanlocs'] is not None and len(EEG['chanlocs']) > 0:
        for ch in EEG['chanlocs']:
            # EEGLAB uses 'labels'
            labs.append(ch.get('labels') or ch.get('label') or '')
    return labs


@pytest.mark.parametrize("override", [False, True])
def test_multi_select_channel_history(override):
    pair = [pop_loadset(str(SAMPLE_DATASET_PATH)) for _ in range(2)]
    pair[1]["chanlocs"][0]["labels"] = "OnlyB"
    args = ("erroronempty", "on") if override else ()
    selected, command = pop_select(pair, *args, "channel", ["F3"], return_com=True)

    explicit = "'erroronempty', 'on', " if override else ""
    assert command == f"EEG = pop_select( EEG, 'erroronempty', 'off', {explicit}'channel', {{'F3'}});"
    for source, result in zip(pair, selected, strict=True):
        assert _chan_labels(result) == ["F3"]
        np.testing.assert_array_equal(result["data"], source["data"][[_chan_labels(source).index("F3")]])


def test_single_select_history_and_empty_error():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    epochs = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")))
    two = pop_select(epochs, trial=[1, 2])
    for single in (eeg, [eeg]):
        _, command = pop_select(single, channel=["F3"], return_com=True)
        assert command == "EEG = pop_select( EEG, 'channel', {'F3'});"
    for single in (two, [two]):
        with pytest.raises(ValueError, match="dataset .* is empty"):
            pop_select(single, rmtrial=[1, 2])


def test_multi_select_channel_matches_matlab(eeglab_matlab_engine, tmp_path):
    path = tmp_path / "pair.mat"
    eeglab_matlab_engine.eval(
        f"A = pop_loadset('filename', '{_matlab_literal(SAMPLE_DATASET_PATH)}'); "
        "B = A; B.chanlocs(1).labels = 'OnlyB'; EEG = [A B]; "
        "[EEG, com] = pop_select(EEG, 'channel', {'F3'}); data = vertcat(EEG.data); "
        f"save('{_matlab_literal(path)}', 'data', 'com', '-v7'); clear A B EEG data com;",
        nargout=0,
    )
    saved = scipy.io.loadmat(path)
    pair = [pop_loadset(str(SAMPLE_DATASET_PATH)) for _ in range(2)]
    pair[1]["chanlocs"][0]["labels"] = "OnlyB"
    selected, command = pop_select(pair, channel=["F3"], return_com=True)
    assert command.replace(", ", ",") == saved["com"].item().replace(", ", ",")
    np.testing.assert_array_equal(np.vstack([item["data"] for item in selected]), saved["data"])


def test_empty_selection_keeps_epoch_times():
    epochs = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")))
    two = pop_select(epochs, trial=[1, 2])
    empty = pop_select(two, erroronempty="off", rmtrial=[1, 2])
    np.testing.assert_array_equal(empty["times"], two["times"])


def test_multi_select_empty_trials():
    epochs = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")))
    pair = [pop_select(epochs, trial=[1, 2, 3]), pop_select(epochs, trial=[1, 2])]
    with pytest.raises(ValueError, match="dataset .* is empty"):
        pop_select(pair, "erroronempty", "on", "rmtrial", [1, 2])

    kept, empty = pop_select(pair, rmtrial=[1, 2])
    assert kept["trials"] == 1
    np.testing.assert_array_equal(kept["data"].squeeze(), epochs["data"][:, :, 2])
    assert empty["trials"] == 0
    assert empty["data"].size == 0


def test_multi_select_empty_trials_matches_matlab(eeglab_matlab_engine, tmp_path):
    path = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
    result_path = tmp_path / "trials.mat"
    eeglab_matlab_engine.eval(
        f"E = pop_loadset('filename', '{_matlab_literal(path)}'); "
        "EEG = [pop_select(E, 'trial', 1:3) pop_select(E, 'trial', 1:2)]; "
        "[EEG, com] = pop_select(EEG, 'rmtrial', [1 2]); "
        "first = EEG(1).data; second = EEG(2).data; trials = [EEG.trials]; times = EEG(2).times; "
        f"save('{_matlab_literal(result_path)}', 'first', 'second', 'trials', 'times', 'com', '-v7'); "
        "clear E EEG com first second trials times;",
        nargout=0,
    )
    saved = scipy.io.loadmat(result_path)
    epochs = pop_loadset(str(path))
    pair = [pop_select(epochs, trial=[1, 2, 3]), pop_select(epochs, trial=[1, 2])]
    selected, command = pop_select(pair, rmtrial=[1, 2], return_com=True)
    assert command.replace(", ", ",") == saved["com"].item().replace(", ", ",")
    np.testing.assert_array_equal([item["trials"] for item in selected], saved["trials"].ravel())
    np.testing.assert_array_equal(selected[0]["data"].squeeze(), saved["first"])
    np.testing.assert_array_equal(selected[1]["data"], saved["second"])
    np.testing.assert_array_equal(selected[1]["times"], saved["times"].ravel())


def test_channel_range_error_explains_zero_based_fix():
    eeg = create_test_eeg(n_channels=4, n_samples=8)

    with pytest.raises(ValueError) as exc:
        pop_select(eeg, gui=False, channel=[-1, 0, 4])

    message = str(exc.value)
    for detail in ("pop_select", "[-1, 4]", "nbchan=4", "0..3", "1..4", "subtract 1", "labels"):
        assert detail in message


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("option", ["channel", "nochannel"])
def test_numeric_channels_stay_zero_based_and_deduplicate(option):
    eeg = create_test_eeg(n_channels=4, n_samples=8)
    expected = [0, 1, 3] if option == "channel" else [2]

    out = pop_select(eeg, gui=False, **{option: [0, 0, 3, 1]})

    np.testing.assert_array_equal(out["data"], eeg["data"][expected])
    assert _chan_labels(out) == [_chan_labels(eeg)[index] for index in expected]


@pytest.fixture
def digit_label_eeg():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    for row, loc in enumerate(eeg["chanlocs"], start=1):
        loc["labels"] = str(row)
    return eeg


@pytest.mark.parametrize("option", ["channel", "nochannel", "rmchannel"])
@pytest.mark.parametrize(("identifier", "index"), [("5", 4), ("32", 31), (5, 5)])
def test_digit_labels_and_numeric_positions(digit_label_eeg, option, identifier, index):
    eeg = digit_label_eeg
    rows = [index] if option == "channel" else [i for i in range(32) if i != index]
    out = pop_select(eeg, **{option: [identifier]})

    assert _chan_labels(out) == [str(i + 1) for i in rows]
    np.testing.assert_array_equal(out["data"], eeg["data"][rows])


@pytest.mark.parametrize("option", ["channel", "nochannel", "rmchannel"])
@pytest.mark.parametrize("label", ["5", "32"])
def test_digit_labels_match_matlab(digit_label_eeg, option, label, eeglab_matlab_engine, tmp_path):
    mat_path = tmp_path / "selected.mat"
    eeglab_matlab_engine.eval(
        f"EEG = pop_loadset('filename', '{_matlab_literal(SAMPLE_DATASET_PATH)}'); "
        "for i = 1:EEG.nbchan, EEG.chanlocs(i).labels = num2str(i); end; "
        f"EEG = pop_select(EEG, '{option}', {{'{label}'}}); "
        "labels = {EEG.chanlocs.labels}; data = EEG.data; "
        f"save('{_matlab_literal(mat_path)}', 'labels', 'data', '-v7'); "
        "clear EEG labels data i;",
        nargout=0,
    )
    saved = scipy.io.loadmat(mat_path)
    out = pop_select(digit_label_eeg, **{option: [label]})

    assert _chan_labels(out) == _matlab_strings(saved["labels"])
    np.testing.assert_array_equal(out["data"], saved["data"])


@pytest.mark.matlab_oracle
@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestPopSelectParity(unittest.TestCase):
    def setUp(self):
        self.EEG_py = pop_loadset(ensure_file('FlankerTest.set'))
        self.eeglab = get_eeglab('MAT')  # MATLAB bridge

    def test_parity_trial_subset(self):
        EEG_py_epochs, _ = pop_epoch(self.EEG_py, 'S 11', [-0.2, 0.2])

        trials = int(EEG_py_epochs['trials'])
        k = min(5, trials)
        keep_trials = list(range(1, k + 1))  # 1-based

        EEG_py_out = pop_select(copy.deepcopy(EEG_py_epochs), trial=keep_trials)
        EEG_mat_out = self.eeglab.pop_select(copy.deepcopy(EEG_py_epochs), 'trial', keep_trials)

        self.assertEqual(EEG_py_out['trials'], k)
        self.assertEqual(EEG_mat_out['trials'], k)
        self.assertEqual(EEG_py_out['nbchan'], EEG_mat_out['nbchan'])
        self.assertEqual(EEG_py_out['pnts'], EEG_mat_out['pnts'])
        self.assertTrue(np.allclose(EEG_py_out['data'], EEG_mat_out['data'], atol=1e-7, equal_nan=True))

        # If events exist, ensure counts match
        if EEG_py_out.get('event') is not None and EEG_mat_out.get('event') is not None:
            self.assertEqual(len(EEG_py_out['event']), len(EEG_mat_out['event']))


def _boundary_events(EEG):
    """Return (latency, duration) pairs of boundary events, in order."""
    return [(float(ev['latency']), float(ev['duration'])) for ev in EEG['event'] if str(ev.get('type')) == 'boundary']


class TestPopSelectContinuousRemoval(unittest.TestCase):
    """Sample-exact removal/keep semantics on continuous data.

    Expected values were confirmed against EEGLAB pop_select on
    sample_data/eeglab_data.set (30504 samples, 128 Hz). Point ranges are
    1-based and inclusive at both ends; a boundary event sits half a sample
    before the first removed sample with duration equal to the removed count.
    """

    def setUp(self):
        self.EEG = pop_loadset(str(SAMPLE_DATASET_PATH))
        self.assertEqual(self.EEG['pnts'], 30504)

    def _check(self, EEG_out, pnts, boundaries):
        self.assertEqual(EEG_out['pnts'], pnts)
        self.assertEqual(EEG_out['data'].shape[1], pnts)
        self.assertEqual(_boundary_events(EEG_out), boundaries)

    def test_nopoint_removes_inclusive_range(self):
        for key in ('nopoint', 'rmpoint'):
            EEG_out = pop_select(copy.deepcopy(self.EEG), **{key: [276, 525]})
            self._check(EEG_out, 30254, [(275.5, 250.0)])

    def test_nopoint_first_and_last_samples(self):
        EEG_out = pop_select(copy.deepcopy(self.EEG), nopoint=[1, 10])
        self._check(EEG_out, 30494, [(0.5, 10.0)])
        np.testing.assert_array_equal(EEG_out['data'], self.EEG['data'][:, 10:])

        EEG_out = pop_select(copy.deepcopy(self.EEG), nopoint=[30495, 30504])
        self._check(EEG_out, 30494, [(30494.5, 10.0)])
        np.testing.assert_array_equal(EEG_out['data'], self.EEG['data'][:, :30494])

    def test_nopoint_two_regions(self):
        EEG_out = pop_select(copy.deepcopy(self.EEG), nopoint=[[100, 200], [300, 400]])
        self._check(EEG_out, 30302, [(99.5, 101.0), (198.5, 101.0)])

    def test_notime_removes_inclusive_range(self):
        for key in ('notime', 'rmtime'):
            EEG_out = pop_select(copy.deepcopy(self.EEG), **{key: [2.15, 4.1]})
            self._check(EEG_out, 30253, [(275.5, 251.0)])

    def test_point_and_time_keep_range(self):
        EEG_out = pop_select(copy.deepcopy(self.EEG), point=[276, 525])
        self._check(EEG_out, 250, [(0.5, 275.0), (250.5, 29979.0)])

        EEG_out = pop_select(copy.deepcopy(self.EEG), time=[2.15, 4.1])
        self._check(EEG_out, 251, [(0.5, 275.0), (251.5, 29978.0)])

    def test_point_keep_range_drops_single_edge_samples(self):
        EEG_out = pop_select(copy.deepcopy(self.EEG), point=[2, 30503])
        self._check(EEG_out, 30502, [(0.5, 1.0), (30502.5, 1.0)])
        np.testing.assert_array_equal(EEG_out['data'], self.EEG['data'][:, 1:30503])

    def test_point_keep_range_when_sample_period_is_inexact(self):
        # 1/2048 s is not exact once eeg_point2lat rounds times. MATLAB R2025b
        # returns samples 2:5000 and 1000:122882 of a 122882-sample recording.
        EEG = eeg_from_data(np.arange(122882, dtype=float).reshape(1, -1), srate=2048, xmin=0)
        EEG_out = pop_select(copy.deepcopy(EEG), point=[2, 5000])
        np.testing.assert_array_equal(EEG_out['data'], EEG['data'][:, 1:5000])
        EEG_out = pop_select(copy.deepcopy(EEG), point=[1000, 122882])
        np.testing.assert_array_equal(EEG_out['data'], EEG['data'][:, 999:])

    def test_one_sample_regions_match_eeglab(self):
        # Kept values of pop_select on data 0:9 in MATLAB R2025b, at 100 and 2048 Hz.
        cases = [
            ({'nopoint': [5, 5]}, [0, 1, 2, 3, 5, 6, 7, 8, 9]),
            ({'rmpoint': [1, 1]}, [1, 2, 3, 4, 5, 6, 7, 8, 9]),
            ({'nopoint': [10, 10]}, [0, 1, 2, 3, 4, 5, 6, 7, 8]),
            ({'nopoint': [[10, 10], [3, 4]]}, [0, 1, 4, 5, 6, 7, 8]),
            ({'nopoint': [[2, 2], [7, 7]]}, [0, 2, 3, 4, 5, 7, 8, 9]),
            ({'point': [[1, 3], [5, 8]]}, [0, 1, 2, 4, 5, 6, 7]),
            ({'point': [[2, 3], [4, 9]]}, [1, 4, 5, 6, 7, 8]),
        ]
        for srate in (100, 2048):
            EEG = eeg_from_data(np.arange(10, dtype=float).reshape(1, -1), srate=srate, xmin=0)
            for kwargs, kept in cases:
                with self.subTest(srate=srate, **kwargs):
                    EEG_out = pop_select(copy.deepcopy(EEG), **kwargs)
                    np.testing.assert_array_equal(np.ravel(EEG_out['data']), kept)

    def test_adjacent_keep_ranges_match_eeglab(self):
        # MATLAB R2025b keeps 0,1,4,5,6,7 of 0:9: the two samples where the keep
        # ranges touch are removed. sccn/eegprep#864 fixes EEGLAB and EEGPrep together.
        for srate in (100, 2048):
            with self.subTest(srate=srate):
                EEG = eeg_from_data(np.arange(10, dtype=float).reshape(1, -1), srate=srate, xmin=0)
                EEG_out = pop_select(EEG, point=[[1, 3], [4, 8]])
                np.testing.assert_array_equal(np.ravel(EEG_out['data']), [0, 1, 4, 5, 6, 7])

    def test_point_ranges_do_not_keep_last_sample_from_1e9_time_rounding(self):
        # At 300, 1024, 2048 and 30000 Hz, eeg_point2lat's 1e-9 s rounding used to
        # push (n-1) + 1 sample ~1e-7 sample past xmax (keeping sample n) or push
        # sample n past xmax on n=10 at 1024 Hz (refusing nopoint=[10, 10]).
        # Expected data, pnts, xmax and boundary events match fixed EEGLAB (R2025b).
        for srate in (300, 1024, 2048, 30000):
            for n in (10, 37):
                EEG = eeg_from_data(np.arange(n, dtype=float).reshape(1, -1), srate=srate, xmin=0)
                with self.subTest(srate=srate, n=n, case='point_3_n_minus_1'):
                    EEG_out = pop_select(copy.deepcopy(EEG), point=[3, n - 1])
                    self._check(EEG_out, n - 3, [(0.5, 2.0), (n - 2.5, 1.0)])
                    np.testing.assert_array_equal(np.ravel(EEG_out['data']), np.arange(2, n - 1, dtype=float))
                    self.assertAlmostEqual(EEG_out['xmax'], ((n - 1) / srate) * ((n - 3) / n), places=15)
                with self.subTest(srate=srate, n=n, case='point_1_n_minus_1'):
                    EEG_out = pop_select(copy.deepcopy(EEG), point=[1, n - 1])
                    self._check(EEG_out, n - 1, [(n - 0.5, 1.0)])
                    np.testing.assert_array_equal(np.ravel(EEG_out['data']), np.arange(0, n - 1, dtype=float))
                with self.subTest(srate=srate, n=n, case='point_3_n'):
                    EEG_out = pop_select(copy.deepcopy(EEG), point=[3, n])
                    self._check(EEG_out, n - 2, [(0.5, 2.0)])
                    np.testing.assert_array_equal(np.ravel(EEG_out['data']), np.arange(2, n, dtype=float))
                for key in ('nopoint', 'rmpoint'):
                    with self.subTest(srate=srate, n=n, case=key):
                        EEG_out = pop_select(copy.deepcopy(EEG), **{key: [n, n]})
                        self._check(EEG_out, n - 1, [(n - 0.5, 1.0)])
                        np.testing.assert_array_equal(np.ravel(EEG_out['data']), np.arange(0, n - 1, dtype=float))
                with self.subTest(srate=srate, n=n, case='event_on_first_removed_sample'):
                    # EEGLAB kept this event at 1024 Hz before the fix: the region
                    # started 1e-7 sample after the event.
                    EEG_ev = copy.deepcopy(EEG)
                    EEG_ev['event'] = [{'type': 'a', 'latency': 2.0}]
                    EEG_out = pop_select(EEG_ev, nopoint=[2, 4])
                    self._check(EEG_out, n - 3, [(1.5, 3.0)])
                    self.assertEqual(len(EEG_out['event']), 1)
                with self.subTest(srate=srate, n=n, case='disjoint_point_refused'):
                    with self.assertRaisesRegex(ValueError, 'does not overlap'):
                        pop_select(EEG, point=[n + 5, n + 10])

    def test_removal_ranges_past_end_remove_nothing_and_warn(self):
        # EEGLAB 8d269059 (pop_select.m lines 371 to 373) raised only once the range
        # started in a later whole second than xmax. sccn/eeglab#1012 makes every
        # removal range wholly after the end remove nothing, with a warning.
        cases = [
            (1000, {'nopoint': [1001, 1001]}),
            (1000, {'rmpoint': [1100, 1100]}),
            (1050, {'nopoint': [1101, 1101]}),
            (1000, {'notime': [10.0, 10.5]}),
            (1050, {'notime': [10.5, 10.6]}),
            (1050, {'rmtime': [11.0, 11.1]}),
        ]
        for pnts, kwargs in cases:
            EEG = eeg_from_data(np.arange(pnts, dtype=float).reshape(1, -1), srate=100, xmin=0)
            with self.subTest(pnts=pnts, **kwargs):
                with self.assertLogs('eegprep.functions.popfunc.pop_select', 'WARNING') as logs:
                    EEG_out = pop_select(copy.deepcopy(EEG), **kwargs)
                self._check(EEG_out, pnts, [])
                np.testing.assert_array_equal(EEG_out['data'], EEG['data'])
                self.assertIn('after the end of the data', logs.output[0])

    def test_past_end_removal_range_is_dropped_next_to_a_valid_one(self):
        EEG = eeg_from_data(np.arange(1000, dtype=float).reshape(1, -1), srate=100, xmin=0)
        for key, valid, past in (('nopoint', [1, 10], [1001, 1001]), ('notime', [0, 0.095], [10.5, 10.6])):
            with self.subTest(key=key):
                expected = pop_select(copy.deepcopy(EEG), **{key: valid})
                with self.assertLogs('eegprep.functions.popfunc.pop_select', 'WARNING'):
                    EEG_out = pop_select(copy.deepcopy(EEG), **{key: [valid, past]})
                self._check(EEG_out, expected['pnts'], _boundary_events(expected))
                self.assertLess(expected['pnts'], 1000)
                np.testing.assert_array_equal(EEG_out['data'], expected['data'])

    def test_range_starting_on_last_sample_removes_it_without_warning(self):
        # 2499 * (1 / 100) lands one ulp above xmax = 2499 / 100: still the last
        # sample, within the eeg_lat2point round-off tolerance (sccn/eeglab#1012).
        last = 2499 * (1 / 100)
        for pnts, kwargs in ((2500, {'notime': [last, last]}), (1050, {'nopoint': [1050, 1050]})):
            EEG = eeg_from_data(np.arange(pnts, dtype=float).reshape(1, -1), srate=100, xmin=0)
            with self.subTest(pnts=pnts, **kwargs):
                with self.assertNoLogs('eegprep.functions.popfunc.pop_select', 'WARNING'):
                    EEG_out = pop_select(copy.deepcopy(EEG), **kwargs)
                np.testing.assert_array_equal(EEG_out['data'], EEG['data'][:, :-1])

    def test_selection_and_before_start_ranges_outside_data_still_raise(self):
        EEG = eeg_from_data(np.arange(1000, dtype=float).reshape(1, -1), srate=100, xmin=0)
        for kwargs in ({'point': [1001, 1001]}, {'time': [10.5, 10.6]}, {'notime': [-2, -1]}):
            with self.subTest(**kwargs):
                with self.assertRaisesRegex(ValueError, 'does not overlap'):
                    pop_select(copy.deepcopy(EEG), **kwargs)
        # EEGLAB still raises "Wrong notime range" for epoched data (sccn/eeglab#1012).
        epoched = eeg_from_data(np.zeros((1, 100, 3)), srate=100, xmin=0)
        for kwargs in ({'notime': [1.5, 2]}, {'nopoint': [101, 110]}):
            with self.subTest(epoched=True, **kwargs):
                with self.assertRaises(ValueError):
                    pop_select(copy.deepcopy(epoched), **kwargs)


class TestPopSelectFunctional(unittest.TestCase):
    def setUp(self):
        self.EEG = pop_loadset(ensure_file('FlankerTest.set'))

    def test_nochannel_records_removed(self):
        labels = _chan_labels(self.EEG)
        if len(labels) < 4:
            self.skipTest("Need at least 4 channels to test removal bookkeeping")

        drop = labels[2:4]
        EEG_out = pop_select(copy.deepcopy(self.EEG), nochannel=drop)

        self.assertEqual(EEG_out['nbchan'], len(labels) - 2)
        # removedchans bookkeeping
        chaninfo = EEG_out.get('chaninfo', {})
        removed = chaninfo.get('removedchans', [])
        self.assertGreaterEqual(len(removed), 2)

    def test_caller_eeg_is_not_mutated(self):
        EEG = copy.deepcopy(self.EEG)
        original_data = EEG['data'].copy()
        original_nbchan = int(EEG['nbchan'])
        events = EEG.get('event')
        original_event_count = 0 if events is None else len(events)
        original_first_latency = (
            float(events[0]['latency']) if original_event_count and 'latency' in events[0] else None
        )

        labels = _chan_labels(EEG)
        self.assertGreaterEqual(len(labels), 2, "Dataset must have at least 2 channels")
        EEG_out = pop_select(EEG, channel=labels[:2])

        # The returned dataset reflects the selection ...
        self.assertEqual(EEG_out['nbchan'], 2)
        # ... while the caller's EEG is left completely untouched.
        self.assertTrue(np.array_equal(original_data, EEG['data']))
        self.assertEqual(int(EEG['nbchan']), original_nbchan)
        events_after = EEG.get('event')
        self.assertEqual(0 if events_after is None else len(events_after), original_event_count)
        if original_first_latency is not None:
            self.assertEqual(float(events_after[0]['latency']), original_first_latency)


class TestPopSelectEdgeCases(unittest.TestCase):
    """Test edge cases and error conditions in pop_select."""

    def setUp(self):
        """Create a minimal test EEG structure."""
        self.EEG = {
            'data': np.random.randn(4, 100, 3),  # 4 channels, 100 points, 3 trials
            'nbchan': 4,
            'pnts': 100,
            'trials': 3,
            'srate': 250.0,
            'xmin': -0.2,
            'xmax': 0.2,
            'chanlocs': [
                {'labels': 'Fz', 'X': 0, 'Y': 1, 'Z': 0},
                {'labels': 'Cz', 'X': 0, 'Y': 0, 'Z': 1},
                {'labels': 'Pz', 'X': 0, 'Y': -1, 'Z': 0},
                {'labels': 'Oz', 'X': 0, 'Y': -1, 'Z': -1},
            ],
            'event': [
                {'type': 'stimulus', 'latency': 50, 'epoch': 1},
                {'type': 'response', 'latency': 150, 'epoch': 2},
                {'type': 'stimulus', 'latency': 250, 'epoch': 3},
            ],
            'epoch': [{}, {}, {}],
            'icaact': None,
            'icawinv': None,
            'icaweights': None,
            'icasphere': None,
            'icachansind': None,
            'specdata': None,
            'specicaact': None,
            'reject': {},
            'stats': {},
            'dipfit': None,
            'roi': None,
            'chaninfo': {},
        }

    def test_channel_selection_by_indices(self):
        """Test channel selection by integer indices."""
        EEG = copy.deepcopy(self.EEG)

        # Select channels by 0-based indices
        EEG_out = pop_select(EEG, channel=[0, 2])  # Fz and Pz

        self.assertEqual(EEG_out['nbchan'], 2)
        self.assertEqual(len(EEG_out['chanlocs']), 2)
        self.assertEqual(EEG_out['chanlocs'][0]['labels'], 'Fz')
        self.assertEqual(EEG_out['chanlocs'][1]['labels'], 'Pz')
        self.assertEqual(EEG_out['data'].shape[0], 2)

    def test_channel_selection_by_type(self):
        """Selecting by chantype keeps only channels whose type matches (no unpack crash)."""
        EEG = copy.deepcopy(self.EEG)
        types = ['EEG', 'EEG', 'EOG', 'EOG']
        for chan, ctype in zip(EEG['chanlocs'], types):
            chan['type'] = ctype

        EEG_out = pop_select(EEG, chantype=['EEG'])

        self.assertEqual(EEG_out['nbchan'], 2)
        self.assertEqual([chan['labels'] for chan in EEG_out['chanlocs']], ['Fz', 'Cz'])

    def test_channel_removal_by_type(self):
        """Removing by rmchantype drops channels whose type matches (no unpack crash)."""
        EEG = copy.deepcopy(self.EEG)
        types = ['EEG', 'EEG', 'EOG', 'EOG']
        for chan, ctype in zip(EEG['chanlocs'], types):
            chan['type'] = ctype

        EEG_out = pop_select(EEG, rmchantype=['EOG'])

        self.assertEqual(EEG_out['nbchan'], 2)
        self.assertEqual([chan['labels'] for chan in EEG_out['chanlocs']], ['Fz', 'Cz'])

    def test_trial_selection_with_events(self):
        """Test trial selection updates events correctly."""
        EEG = copy.deepcopy(self.EEG)

        EEG_out = pop_select(EEG, trial=[1, 2])

        self.assertEqual(EEG_out['trials'], 2)
        # Should have 2 events (from epochs 1 and 2)
        self.assertEqual(len(EEG_out['event']), 2)
        self.assertEqual(EEG_out['event'][0]['epoch'], 1)
        self.assertEqual(EEG_out['event'][1]['epoch'], 2)

    def test_dipfit_removal_warning(self):
        """Test that dipfit is removed when channels are removed."""
        EEG = copy.deepcopy(self.EEG)
        EEG['dipfit'] = [{'some': 'dipole_info'}]
        EEG['roi'] = [{'some': 'roi_info'}]

        EEG_out = pop_select(EEG, channel=[0, 1, 2])  # Remove channel 3

        # dipfit and roi should be cleared
        self.assertEqual(np.asarray(EEG_out['dipfit']).size, 0)
        self.assertEqual(EEG_out['roi'], {})

    def test_single_trial_epoch_field_removal(self):
        """Test that epoch fields are removed from events when only one trial remains."""
        EEG = copy.deepcopy(self.EEG)

        EEG_out = pop_select(EEG, trial=[1])

        self.assertEqual(EEG_out['trials'], 1)
        # epoch field should be removed from events
        for event in EEG_out['event']:
            self.assertNotIn('epoch', event)
        # epoch list should be empty
        self.assertEqual(np.asarray(EEG_out['epoch']).size, 0)


def _dataset(events, *, trials=1, pnts=100):
    data = np.arange(2 * pnts * trials, dtype=np.float64).reshape(2, pnts, trials)
    if trials == 1:
        data = data[:, :, 0]
    srate = 100.0
    xmin = 0.0 if trials == 1 else -0.1
    xmax = xmin + (pnts - 1) / srate
    return {
        'setname': 'eventconsistency',
        'data': data,
        'nbchan': 2,
        'pnts': pnts,
        'trials': trials,
        'srate': srate,
        'xmin': xmin,
        'xmax': xmax,
        'times': np.linspace(xmin * 1000, xmax * 1000, pnts),
        'chanlocs': [
            {'labels': 'Fz', 'type': 'EEG'},
            {'labels': 'Cz', 'type': 'EOG'},
        ],
        'event': events,
        'epoch': [],
        'chaninfo': {},
        'reject': {},
        'stats': {},
    }


def _event_rows(eeg):
    events = eeg.get('event')
    if events is None:
        return []
    if isinstance(events, np.ndarray):
        events = [] if events.size == 0 else list(events)
    rows = []
    for event in events:
        event_type = event.get('type', '')
        if isinstance(event_type, bytes):
            event_type = event_type.decode()
        duration = event.get('duration', 0)
        rows.append((str(event_type), float(event['latency']), float(0 if duration is None else duration)))
    return rows


class TestPopSelectEventConsistency(unittest.TestCase):
    def test_leading_boundary_with_duration_zero_is_removed(self):
        eeg = _dataset(
            [
                {'type': 'Boundary', 'latency': 0.5, 'duration': 0},
                {'type': 'stim', 'latency': 10, 'duration': 1},
            ]
        )
        out = pop_select(eeg, channel=['Fz'])
        self.assertEqual(_event_rows(out), [('stim', 10.0, 1.0)])
        np.testing.assert_array_equal(out['data'], eeg['data'][0:1])

    def test_leading_boundary_latency_in_open_unit_interval_is_clamped(self):
        eeg = _dataset(
            [
                {'type': 'boundary', 'latency': 0.25, 'duration': 2},
                {'type': 'stim', 'latency': 10, 'duration': 0},
            ]
        )
        out = pop_select(eeg, channel=['Fz'])
        self.assertEqual(_event_rows(out), [('boundary', 0.5, 2.0), ('stim', 10.0, 0.0)])

    def test_duplicate_boundaries_merge_every_duration_and_sort(self):
        eeg = _dataset(
            [
                {'type': 'boundary', 'latency': 20, 'duration': 4},
                {'type': 'stim', 'latency': 40, 'duration': 0},
                {'type': 'boundary', 'latency': 20, 'duration': 1},
                {'type': 'boundary', 'latency': 20, 'duration': 2},
                {'type': 'stim', 'latency': 10, 'duration': 0},
            ]
        )
        out = pop_select(eeg, channel=['Fz'])
        self.assertEqual(
            _event_rows(out),
            [('stim', 10.0, 0.0), ('boundary', 20.0, 7.0), ('stim', 40.0, 0.0)],
        )

    def test_out_of_range_epoch_numbers_are_removed(self):
        eeg = _dataset(
            [
                {'type': 'late', 'latency': 30, 'epoch': 4, 'duration': 0},
                {'type': 'second', 'latency': 5, 'epoch': np.int64(2), 'duration': 0},
                {'type': 'bad', 'latency': 12, 'epoch': 0, 'duration': 0},
                {'type': 'first', 'latency': 30, 'epoch': 1, 'duration': 0},
            ],
            trials=3,
            pnts=20,
        )
        out = pop_select(eeg, channel=['Fz'])
        self.assertEqual(_event_rows(out), [('first', 30.0, 0.0), ('second', 5.0, 0.0)])
        np.testing.assert_array_equal(out['data'], eeg['data'][0:1])

    def test_mixed_numeric_boundary_is_text_before_the_boundary_check(self):
        eeg = _dataset(
            [
                {'type': -99, 'latency': 0.5, 'duration': 0},
                {'type': 'stim', 'latency': 8, 'duration': 0},
            ],
            pnts=20,
        )
        previous = EEG_OPTIONS['option_boundary99']
        EEG_OPTIONS['option_boundary99'] = 1
        try:
            out = pop_select(eeg, channel=['Fz'])
        finally:
            EEG_OPTIONS['option_boundary99'] = previous
        # eeg_checkset.m:395-400 converts the mix before eeg_isboundary, so '-99' stays.
        self.assertEqual(_event_rows(out), [('-99', 0.5, 0.0), ('stim', 8.0, 0.0)])

    def test_numeric_boundary_duplicates_are_merged(self):
        eeg = _dataset(
            [
                {'type': -99, 'latency': 20, 'duration': 1},
                {'type': -99, 'latency': 20, 'duration': 2},
            ]
        )
        previous = EEG_OPTIONS['option_boundary99']
        EEG_OPTIONS['option_boundary99'] = 1
        try:
            out = pop_select(eeg, channel=['Fz'])
        finally:
            EEG_OPTIONS['option_boundary99'] = previous
        self.assertEqual(_event_rows(out), [('-99', 20.0, 3.0)])

    def test_boundary_runs_chain_only_consecutive_equal_latencies(self):
        eeg = _dataset(
            [
                {'type': 'boundary', 'latency': 20, 'duration': 4},
                {'type': 'stim', 'latency': 10, 'duration': 0},
                {'type': 'boundary', 'latency': 20, 'duration': 1},
                {'type': 'boundary', 'latency': 30, 'duration': 8},
                {'type': 'boundary', 'latency': 20, 'duration': 2},
            ]
        )
        out = pop_select(eeg, channel=['Fz'])
        self.assertEqual(
            _event_rows(out),
            [
                ('stim', 10.0, 0.0),
                ('boundary', 20.0, 5.0),
                ('boundary', 20.0, 2.0),
                ('boundary', 30.0, 8.0),
            ],
        )

    def test_epoched_events_sort_by_epoch_then_latency(self):
        crossed = _dataset(
            [
                {'type': 'A', 'latency': 75, 'epoch': 2, 'duration': 0},
                {'type': 'B', 'latency': 15, 'epoch': 1, 'duration': 0},
                {'type': 'C', 'latency': 5, 'epoch': 1, 'duration': 0},
                {'type': 'D', 'latency': 145, 'epoch': 3, 'duration': 0},
            ],
            trials=3,
            pnts=50,
        )
        same_epoch = _dataset(
            [
                {'type': 'X', 'latency': 85, 'epoch': 2, 'duration': 0},
                {'type': 'Y', 'latency': 72, 'epoch': 2, 'duration': 0},
                {'type': 'Z', 'latency': 8, 'epoch': 1, 'duration': 0},
            ],
            trials=3,
            pnts=50,
        )
        self.assertEqual(
            _epoch_rows(pop_select(crossed, channel=['Fz'])),
            [('C', 5.0, 1.0), ('B', 15.0, 1.0), ('A', 75.0, 2.0), ('D', 145.0, 3.0)],
        )
        self.assertEqual(
            _epoch_rows(pop_select(same_epoch, channel=['Fz'])),
            [('Z', 8.0, 1.0), ('Y', 72.0, 2.0), ('X', 85.0, 2.0)],
        )


def _epoch_rows(eeg):
    events = eeg.get('event')
    if isinstance(events, np.ndarray):
        events = [] if events.size == 0 else list(events)
    return [(str(event['type']), float(event['latency']), float(event['epoch'])) for event in events or []]


def _eeg_channel_labels(eeg):
    locations = eeg.get('chanlocs')
    if isinstance(locations, np.ndarray):
        locations = [] if locations.size == 0 else list(locations)
    labels = []
    for location in locations or []:
        channel_type = location.get('type')
        if isinstance(channel_type, bytes):
            channel_type = channel_type.decode()
        if str(channel_type) == 'EEG':
            labels.append(str(location.get('labels', '')))
    return labels


def _exact_number(left, right):
    left = float(left)
    right = float(right)
    if math.isnan(left) or math.isnan(right):
        return math.isnan(left) and math.isnan(right)
    return left == right


def _matlab_strings(value):
    strings = []
    for item in np.asarray(value, dtype=object).ravel():
        if isinstance(item, np.ndarray):
            if item.dtype.kind in 'SU':
                strings.append(''.join(item.astype(str).ravel()))
            elif item.size == 0:
                strings.append('')
            else:
                strings.append(str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            strings.append(item.decode())
        else:
            strings.append(str(item))
    return strings


def _matlab_literal(path):
    return str(path).replace('\\', '/').replace("'", "''")


def _matlab_pop_select(engine, set_path, labels, mat_path):
    channel = ', '.join("'" + label.replace("'", "''") + "'" for label in labels)
    engine.eval(
        "EEG = pop_loadset('filename', '" + _matlab_literal(set_path) + "'); "
        "EEG = pop_select(EEG, 'channel', {" + channel + "}); "
        "n = numel(EEG.event); "
        "event_type = cell(1, n); "
        "event_latency = nan(1, n); "
        "event_duration = nan(1, n); "
        "event_epoch = nan(1, n); "
        "has_epoch = isfield(EEG.event, 'epoch'); "
        "for iEvent = 1:n, "
        "event_type{iEvent} = char(string(EEG.event(iEvent).type)); "
        "event_latency(iEvent) = double(EEG.event(iEvent).latency); "
        "if isfield(EEG.event, 'duration') && ~isempty(EEG.event(iEvent).duration), "
        "event_duration(iEvent) = double(EEG.event(iEvent).duration); "
        "end; "
        "if has_epoch && ~isempty(EEG.event(iEvent).epoch), "
        "event_epoch(iEvent) = double(EEG.event(iEvent).epoch); "
        "end; "
        "end; "
        "data = double(EEG.data); "
        "save('"
        + _matlab_literal(mat_path)
        + "', 'event_type', 'event_latency', 'event_duration', 'event_epoch', 'data', '-v7'); "
        "clear EEG data event_type event_latency event_duration event_epoch;",
        nargout=0,
    )
    return scipy.io.loadmat(mat_path, squeeze_me=False)


def _assert_matlab_match(python_eeg, saved):
    python_rows = _event_rows(python_eeg)
    matlab_types = _matlab_strings(saved['event_type'])
    matlab_latency = np.asarray(saved['event_latency'], dtype=float).ravel()
    matlab_duration = np.asarray(saved['event_duration'], dtype=float).ravel()
    assert len(python_rows) == len(matlab_types) == matlab_latency.size == matlab_duration.size, (
        f'{len(python_rows)} Python events vs {len(matlab_types)} MATLAB events'
    )
    for index, (event_type, latency, duration) in enumerate(python_rows):
        assert event_type == matlab_types[index], f'event {index} type {event_type} vs {matlab_types[index]}'
        assert _exact_number(latency, matlab_latency[index]), (
            f'event {index} latency {latency} vs {matlab_latency[index]}'
        )
        assert _exact_number(duration, matlab_duration[index]), (
            f'event {index} duration {duration} vs {matlab_duration[index]}'
        )
    python_data = np.asarray(python_eeg['data'], dtype=np.float64)
    matlab_data = np.asarray(saved['data'], dtype=np.float64)
    np.testing.assert_allclose(python_data, matlab_data, rtol=0, atol=1e-7, equal_nan=True)


def _matlab_event_rows(saved, *, with_epoch=False):
    event_types = _matlab_strings(saved['event_type'])
    latency = np.asarray(saved['event_latency'], dtype=float).ravel()
    duration = np.asarray(saved['event_duration'], dtype=float).ravel()
    if not with_epoch:
        return [
            (event_types[index], float(latency[index]), float(duration[index])) for index in range(len(event_types))
        ]
    epoch = np.asarray(saved['event_epoch'], dtype=float).ravel()
    return [(event_types[index], float(latency[index]), float(epoch[index])) for index in range(len(event_types))]


def _require_empty_saved_epoch(eeg, name):
    if np.size(eeg.get('epoch')) != 0:
        raise AssertionError(
            f'{name} must save an empty epoch array; a cell of empty structs makes EEGLAB open errordlg2'
        )


def _save_and_compare(engine, eeg, tmp_path, name):
    set_path = tmp_path / f'{name}.set'
    _require_empty_saved_epoch(eeg, name)
    pop_saveset(eeg, str(set_path))
    labels = _eeg_channel_labels(pop_loadset(str(set_path)))
    if not labels:
        raise AssertionError(f'{name} has no EEG-type channels')
    python_eeg = pop_select(pop_loadset(str(set_path)), channel=labels)
    saved = _matlab_pop_select(engine, set_path, labels, tmp_path / f'{name}.mat')
    _assert_matlab_match(python_eeg, saved)


SYNTHETIC_CASES = {
    'leading_boundary': lambda: _dataset(
        [
            {'type': 'boundary', 'latency': 0.5, 'duration': 0},
            {'type': 'stim', 'latency': 10, 'duration': 1},
        ]
    ),
    'duplicate_boundaries': lambda: _dataset(
        [
            {'type': 'boundary', 'latency': 20, 'duration': 4},
            {'type': 'stim', 'latency': 40, 'duration': 0},
            {'type': 'boundary', 'latency': 20, 'duration': 1},
            {'type': 'boundary', 'latency': 20, 'duration': 2},
            {'type': 'stim', 'latency': 10, 'duration': 0},
        ]
    ),
    'invalid_epochs': lambda: _dataset(
        [
            {'type': 'late', 'latency': 30, 'epoch': 4, 'duration': 0},
            {'type': 'second', 'latency': 5, 'epoch': np.int64(2), 'duration': 0},
            {'type': 'bad', 'latency': 12, 'epoch': 0, 'duration': 0},
            {'type': 'first', 'latency': 30, 'epoch': 1, 'duration': 0},
        ],
        trials=3,
        pnts=20,
    ),
    'split_boundary_run': lambda: _dataset(
        [
            {'type': 'boundary', 'latency': 20, 'duration': 4},
            {'type': 'stim', 'latency': 10, 'duration': 0},
            {'type': 'boundary', 'latency': 20, 'duration': 1},
            {'type': 'boundary', 'latency': 30, 'duration': 8},
            {'type': 'boundary', 'latency': 20, 'duration': 2},
        ]
    ),
}


_EPOCH_SORT_CASES = {
    'crossed_epochs': (
        [
            {'type': 'A', 'latency': 75, 'epoch': 2, 'duration': 0},
            {'type': 'B', 'latency': 15, 'epoch': 1, 'duration': 0},
            {'type': 'C', 'latency': 5, 'epoch': 1, 'duration': 0},
            {'type': 'D', 'latency': 145, 'epoch': 3, 'duration': 0},
        ],
        [('C', 5.0, 1.0), ('B', 15.0, 1.0), ('A', 75.0, 2.0), ('D', 145.0, 3.0)],
        [('B', 15.0, 1.0), ('A', 75.0, 2.0), ('C', 5.0, 1.0), ('D', 145.0, 3.0)],
    ),
    'same_epoch_pair': (
        [
            {'type': 'X', 'latency': 85, 'epoch': 2, 'duration': 0},
            {'type': 'Y', 'latency': 72, 'epoch': 2, 'duration': 0},
            {'type': 'Z', 'latency': 8, 'epoch': 1, 'duration': 0},
        ],
        [('Z', 8.0, 1.0), ('Y', 72.0, 2.0), ('X', 85.0, 2.0)],
        [('X', 85.0, 2.0), ('Z', 8.0, 1.0), ('Y', 72.0, 2.0)],
    ),
}


@pytest.mark.parametrize('case_name', list(SYNTHETIC_CASES))
def test_pop_select_synthetic_events_match_matlab(case_name, eeglab_matlab_engine, tmp_path):
    _save_and_compare(eeglab_matlab_engine, SYNTHETIC_CASES[case_name](), tmp_path, case_name)


@pytest.mark.parametrize('case_name', list(_EPOCH_SORT_CASES))
def test_epoched_sort_differs_from_eeglab(case_name, eeglab_matlab_engine, tmp_path):
    events, python_order, matlab_order = _EPOCH_SORT_CASES[case_name]
    eeg = _dataset(events, trials=3, pnts=50)
    _require_empty_saved_epoch(eeg, case_name)
    set_path = tmp_path / f'{case_name}.set'
    pop_saveset(eeg, str(set_path))
    labels = _eeg_channel_labels(pop_loadset(str(set_path)))
    python_rows = _epoch_rows(pop_select(pop_loadset(str(set_path)), channel=labels))
    saved = _matlab_pop_select(eeglab_matlab_engine, set_path, labels, tmp_path / f'{case_name}.mat')
    assert python_rows == python_order
    assert _matlab_event_rows(saved, with_epoch=True) == matlab_order


def test_numeric_boundary_merge_differs_from_eeglab(eeglab_matlab_engine, eeglab_options_directory, tmp_path):
    eeg = _dataset(
        [
            {'type': -99, 'latency': 20, 'duration': 1},
            {'type': -99, 'latency': 20, 'duration': 2},
        ]
    )
    previous = EEG_OPTIONS['option_boundary99']
    EEG_OPTIONS['option_boundary99'] = 1
    try:
        eeglab_matlab_engine.eval("pop_editoptions('option_boundary99', 1);", nargout=0)
        _require_empty_saved_epoch(eeg, 'numeric_boundary')
        set_path = tmp_path / 'numeric_boundary.set'
        pop_saveset(eeg, str(set_path))
        labels = _eeg_channel_labels(pop_loadset(str(set_path)))
        python_eeg = pop_select(pop_loadset(str(set_path)), channel=labels)
        saved = _matlab_pop_select(eeglab_matlab_engine, set_path, labels, tmp_path / 'numeric_boundary.mat')
    finally:
        EEG_OPTIONS['option_boundary99'] = previous
        eeglab_matlab_engine.eval(f"pop_editoptions('option_boundary99', {int(previous)});", nargout=0)

    def _numeric_rows(rows):
        return [(float(event_type), latency, duration) for event_type, latency, duration in rows]

    assert _numeric_rows(_event_rows(python_eeg)) == [(-99.0, 20.0, 3.0)]
    assert _numeric_rows(_matlab_event_rows(saved)) == [(-99.0, 20.0, 1.0), (-99.0, 20.0, 2.0)]


@pytest.mark.parametrize('run', [1, 2])
def test_ds003061_sub001_pop_select_matches_matlab(run, eeglab_matlab_engine, eeglab_suite_root, tmp_path):
    directory = Path(eeglab_suite_root) / 'ds003061' / 'sub-001' / 'eeg'
    matches = sorted(directory.glob(f'*_run-{run}_eeg.set'))
    if len(matches) != 1:
        pytest.fail(f'expected one sub-001 run-{run} .set under {directory}, found {[str(path) for path in matches]}')
    imported = pop_load_frombids(
        str(matches[0]),
        bidsmetadata=True,
        bidschanloc=True,
        bidsevent=True,
        eventtype='value',
        verbose=False,
    )
    labels = _eeg_channel_labels(imported)
    if not labels:
        pytest.fail(f'run-{run} import has no EEG-type channels')
    set_path = tmp_path / matches[0].name
    pop_saveset(imported, str(set_path))
    python_eeg = pop_select(pop_loadset(str(set_path)), channel=labels)
    saved = _matlab_pop_select(eeglab_matlab_engine, set_path, labels, tmp_path / f'run-{run}.mat')
    _assert_matlab_match(python_eeg, saved)


def test_sorttrial_off_keeps_the_first_copy_of_a_duplicate():
    eeg = create_test_eeg(n_channels=1, n_samples=4, srate=100.0, n_trials=5)
    data = np.zeros((1, 4, 5))
    for trial in range(5):
        data[0, :, trial] = trial + 1
    eeg['data'] = data

    out = pop_select(eeg, trial=[5, 4, 3, 2, 1, 5], sorttrial='off')

    assert out['data'][0, 0, :].tolist() == [5, 4, 3, 2, 1]


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_selection_preserves_input_precision(dtype):
    eeg = create_test_eeg(n_channels=2, n_samples=20, srate=10)
    eeg["data"] = np.linspace(-1000, 1000, 40, dtype=dtype).reshape(2, 20)

    out = pop_select(eeg, time=[0.2, 0.6], channel=[0])

    assert out["data"].dtype == dtype
    np.testing.assert_array_equal(out["data"], eeg["data"][:1, 2:7])


def test_notime_inside_an_epoch_names_the_fix():
    eeg = create_test_eeg(n_channels=1, n_samples=8, srate=100.0, n_trials=2)
    eeg['xmin'] = -0.04
    eeg['xmax'] = 0.03
    with pytest.raises(ValueError, match="pop_select: notime on epoched data"):
        pop_select(eeg, notime=[[-0.02, 0.01]])


def test_tutorial_epoch_crop_matches_epoch_half_open_window():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")))

    out = pop_select(eeg, time=[-0.5, 0.5], trial=[1, 3, 5, 7, 9])

    # epoch.m: reallim = [round(-64), round(64 - 1)] = [-64, 63] at 128 Hz.
    assert out["pnts"] == 128
    assert len(out["event"]) == 8
    assert out["xmax"] == 63 / 128
    assert out["xmin"] == -0.5
    np.testing.assert_array_equal(out["data"], eeg["data"][:, 64:192, [0, 2, 4, 6, 8]])
    assert [event["epoch"] for event in out["event"]] == [1, 2, 2, 3, 4, 4, 5, 5]
    assert [event["type"] for event in out["event"]] == [
        "square",
        "square",
        "rt",
        "square",
        "square",
        "rt",
        "square",
        "rt",
    ]
    assert [len(epoch["event"]) for epoch in out["epoch"]] == [1, 2, 1, 2, 2]


@pytest.mark.parametrize(
    "point, first, last, xmin, xmax",
    [
        ([2, 9], 2, 8, -0.01, 0.05),
        ([1, 10], 1, 9, -0.02, 0.06),
        ([1, 12], 1, 9, -0.02, 0.06),
        ([0, 5], 1, 4, -0.02, 0.01),
        ([1, 2, 3, 4, 5, 6], 1, 5, -0.02, 0.02),
    ],
)
def test_epoched_point_range_excludes_upper_limit(point, first, last, xmin, xmax):
    samples = np.arange(1, 11)[:, None] + 100 * np.arange(1, 4)
    data = np.stack([samples, samples + 1000]).astype(float)
    eeg = eeg_from_data(data, srate=100, xmin=-0.02)
    eeg["event"] = [
        {"type": f"s{k}", "latency": k + 10 * trial, "epoch": trial + 1} for trial in range(3) for k in range(1, 11)
    ]

    out = pop_select(eeg, point=point)

    count = last - first + 1
    np.testing.assert_array_equal(out["data"], data[:, first - 1 : last, :])
    assert out["pnts"] == count
    assert out["xmin"] == xmin
    assert out["xmax"] == xmax
    assert [ev["type"] for ev in out["event"]] == [f"s{k}" for k in range(first, last + 1)] * 3
    assert [ev["latency"] for ev in out["event"]] == list(range(1, 3 * count + 1))
    np.testing.assert_array_equal([ev["epoch"] for ev in out["event"]], np.repeat([1, 2, 3], count))


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize(
    "window, first, last, latencies",
    [
        ({"point": [29, 37]}, 29, 36, [10, 18]),
        ({"time": [-0.01, 0.07]}, 29, 36, [10, 18]),
        ({"nopoint": [1, 28]}, 28, 127, [103, 203]),
        ({"notime": [-0.29, -0.02]}, 28, 127, [103, 203]),
    ],
)
def test_epoch_crop_uses_each_trials_time_zero(window, first, last, latencies):
    data = np.zeros((2, 128, 3))
    data[0] = np.arange(1, 129)[:, None]
    data[1, 29] = 1
    eeg = eeg_from_data(data, srate=100, xmin=-0.29)
    eeg.update(
        icaweights=np.eye(2),
        icasphere=np.eye(2),
        icawinv=np.eye(2),
        icachansind=np.arange(2),
        icaact=data.copy(),
        event=[{"type": "pulse", "latency": 30 + 128 * trial, "epoch": trial + 1} for trial in range(3)],
    )

    out = pop_select(eeg, **window)

    # EEGLAB issue 1107 tracks the one-sample shift in trial 1.
    expected = data[:, first - 1 : last, 1:]
    np.testing.assert_array_equal(out["data"][:, :, 1:], expected)
    np.testing.assert_array_equal(out["icaact"][:, :, 1:], expected)
    assert [ev["epoch"] for ev in out["event"][1:]] == [2, 3]
    assert [ev["latency"] for ev in out["event"][1:]] == latencies


def test_continuous_point_range_includes_upper_limit():
    data = np.arange(1, 11, dtype=float)[None, :]
    out = pop_select(eeg_from_data(data, srate=100), point=[2, 9])
    np.testing.assert_array_equal(out["data"], data[:, 1:9])


def test_time_range_outside_the_data_raises_and_keeps_the_dataset():
    eeg = create_test_eeg(n_channels=1, n_samples=20, srate=100.0)
    original = eeg["data"].copy()

    with pytest.raises(ValueError, match="pop_select: time range \\[60 100\\] s does not overlap"):
        pop_select(eeg, time=[60, 100])

    np.testing.assert_array_equal(eeg["data"], original)


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("trials", [[1, 2], [2]])
def test_epoch_crop_event_endpoints_and_cached_ica(trials):
    eeg = create_test_eeg(n_channels=1, n_samples=6, n_trials=2, srate=10)
    eeg.update(
        xmin=-0.2,
        xmax=0.3,
        icaweights=np.eye(1),
        icasphere=np.eye(1),
        icawinv=np.eye(1),
        icachansind=np.array([0]),
        icaact=eeg["data"].copy(),
    )
    eeg["event"] = [
        {"type": label, "latency": point + epoch * 6, "epoch": epoch + 1}
        for epoch in range(2)
        for point, label in [(1, "before"), (2, "left"), (4, "right"), (5, "after")]
    ]

    out = pop_select(eeg, time=[-0.1, 0.1], trial=trials)

    assert out["pnts"] == 2
    if len(trials) > 1:
        assert out["xmin"] == -0.1
        assert out["xmax"] == 0.0
    assert [event["type"] for event in out["event"]] == ["left"] * len(trials)
    assert [event["latency"] for event in out["event"]] == [1 + 2 * epoch for epoch in range(len(trials))]
    expected_ica = eeg["icaact"][:, 1:3, np.asarray(trials) - 1]
    if len(trials) == 1:
        expected_ica = expected_ica[:, :, 0]
    np.testing.assert_array_equal(out["icaact"], expected_ica)


EXPECTED_REJECT_KEYS = {
    "rejjp",
    "rejjpE",
    "rejkurt",
    "rejkurtE",
    "rejmanual",
    "rejmanualE",
    "rejthresh",
    "rejthreshE",
    "rejconst",
    "rejconstE",
    "rejfreq",
    "rejfreqE",
    "icarejjp",
    "icarejjpE",
    "icarejkurt",
    "icarejkurtE",
    "icarejmanual",
    "icarejmanualE",
    "icarejthresh",
    "icarejthreshE",
    "icarejconst",
    "icarejconstE",
    "icarejfreq",
    "icarejfreqE",
    "rejglobal",
    "rejglobalE",
    "rejmanualcol",
    "rejthreshcol",
    "rejconstcol",
    "rejjpcol",
    "rejkurtcol",
    "rejfreqcol",
    "disprej",
    "threshold",
    "threshentropy",
    "threshkurtact",
    "threshkurtdist",
    "gcompreject",
}

EXPECTED_STATS_KEYS = {
    "jp",
    "jpE",
    "icajp",
    "icajpE",
    "kurt",
    "kurtE",
    "icakurt",
    "icakurtE",
    "compenta",
    "compentr",
    "compkurta",
    "compkurtr",
    "compkurtdist",
}


def test_rmchannel_refills_reject_and_stats_fields(tmp_path):
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")))

    out = pop_select(eeg, rmchannel=[31])

    assert set(out["reject"].keys()) == EXPECTED_REJECT_KEYS
    assert set(out["stats"].keys()) == EXPECTED_STATS_KEYS
    np.testing.assert_array_equal(out["reject"]["gcompreject"], np.zeros(32))

    saved_path = tmp_path / "removed_chan.set"
    pop_saveset(out, str(saved_path))
    reloaded = pop_loadset(str(saved_path))

    assert set(reloaded["reject"].keys()) == EXPECTED_REJECT_KEYS
    assert set(reloaded["stats"].keys()) == EXPECTED_STATS_KEYS
    np.testing.assert_array_equal(reloaded["reject"]["gcompreject"], np.zeros(32))


def _assert_struct_fields_match_matlab(python_struct: dict, matlab_struct_arr: np.ndarray, label: str) -> None:
    matlab_names = set(matlab_struct_arr.dtype.names or ())
    assert set(python_struct.keys()) == matlab_names, f"{label} keys differ: {set(python_struct.keys()) ^ matlab_names}"
    for field in matlab_struct_arr.dtype.names or ():
        py_val = python_struct[field]
        mat_val = matlab_struct_arr[field][0, 0]
        py_arr = np.asarray(py_val)
        if mat_val.size == 0:
            assert py_arr.size == 0, f"{label}.{field}: expected empty, got {py_val!r}"
        else:
            np.testing.assert_allclose(
                np.asarray(py_val, dtype=float).ravel(),
                np.asarray(mat_val, dtype=float).ravel(),
                rtol=0,
                atol=0,
                err_msg=f"{label}.{field} mismatch",
            )


@pytest.mark.parametrize(
    "case_name",
    ["ica_rmchannel", "no_ica_rmchannel", "ica_trial_keep_flags"],
)
def test_parity_pop_select_reject_and_stats_match_matlab(case_name, eeglab_matlab_engine, tmp_path):
    mat_path = tmp_path / f"{case_name}.mat"
    if case_name == "ica_rmchannel":
        set_path = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
        python_eeg = pop_select(pop_loadset(str(set_path)), rmchannel=[31])
        matlab_cmd = (
            f"EEG = pop_loadset('filename', '{_matlab_literal(set_path)}'); EEG = pop_select(EEG, 'rmchannel', 32);"
        )
    elif case_name == "no_ica_rmchannel":
        set_path = SAMPLE_DATASET_PATH
        python_eeg = pop_select(pop_loadset(str(set_path)), rmchannel=[31])
        matlab_cmd = (
            f"EEG = pop_loadset('filename', '{_matlab_literal(set_path)}'); EEG = pop_select(EEG, 'rmchannel', 32);"
        )
    else:
        set_path = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
        loaded = pop_loadset(str(set_path))
        loaded["reject"]["gcompreject"][2] = 1
        python_eeg = pop_select(loaded, trial=[1, 2, 3])
        matlab_cmd = (
            f"EEG = pop_loadset('filename', '{_matlab_literal(set_path)}'); "
            "EEG.reject.gcompreject(3) = 1; "
            "EEG = pop_select(EEG, 'trial', [1 2 3]);"
        )

    eeglab_matlab_engine.eval(
        f"{matlab_cmd} "
        "reject = EEG.reject; stats = EEG.stats; "
        f"save('{_matlab_literal(mat_path)}', 'reject', 'stats', '-v7'); "
        "clear EEG reject stats;",
        nargout=0,
    )
    saved = scipy.io.loadmat(mat_path, squeeze_me=False)
    _assert_struct_fields_match_matlab(python_eeg["reject"], saved["reject"], "reject")
    _assert_struct_fields_match_matlab(python_eeg["stats"], saved["stats"], "stats")


def test_pop_select_nochannel_keeps_unrescaled_sliced_icawinv():
    set_path = SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")
    loaded = pop_loadset(str(set_path))
    expected_icawinv = loaded["icawinv"][3:].copy()
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        expected_icaweights = pinv(expected_icawinv)

    selected = pop_select(loaded, nochannel=[0, 1, 2])

    np.testing.assert_array_equal(selected["icawinv"], expected_icawinv)
    np.testing.assert_allclose(selected["icaweights"], expected_icaweights, rtol=1e-12, atol=0.0)


if __name__ == '__main__':
    unittest.main()
