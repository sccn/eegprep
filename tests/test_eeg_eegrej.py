import os
import tempfile
import unittest
import numpy as np
import pytest

from eegprep import eeg_eegrej, pop_select
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset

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


@pytest.mark.parametrize("cut", [eeg_eegrej, pop_select])
def test_cut_keeps_original_events_when_only_boundary_remains(cut):
    eeg = pop_loadset(ensure_file("eeglab_data.set"))
    points = [100, eeg["pnts"] - 100]
    out = cut(eeg, [points]) if cut is eeg_eegrej else cut(eeg, rmpoint=points)

    (boundary,) = out["event"]
    assert len(out["urevent"]) == 154
    assert list(boundary) == ["type", "position", "latency", "urevent", "duration"]
    assert boundary["type"] == "boundary"
    assert boundary["latency"] == 99.5
    assert boundary["duration"] == 30305
    assert boundary["urevent"].size == 0
    assert boundary["position"].size == 0


@pytest.mark.parametrize("cut", [eeg_eegrej, pop_select])
def test_cut_clears_stale_urevent_when_events_lack_links(cut):
    eeg = pop_loadset(ensure_file("eeglab_data.set"))
    assert len(eeg["urevent"]) == 154
    for event in eeg["event"]:
        del event["urevent"]
    points = [100, eeg["pnts"] - 100]
    out = cut(eeg, [points]) if cut is eeg_eegrej else cut(eeg, rmpoint=points)

    assert len(out["urevent"]) == 0


def _make_continuous_eeg():
    # 2 channels × 20 samples, 1-based event latencies
    data = np.arange(40, dtype=float).reshape(2, 20)
    EEG = {
        "data": data,
        "xmin": 0.0,
        "xmax": 2.0,
        "pnts": data.shape[1],
        "srate": 100,
        "trials": 1,
        "event": [
            {"type": "stim", "latency": 3.0},
            {"type": "boundary", "latency": 6.0, "duration": 0.0},
            {"type": "stim", "latency": 7.0},
            {"type": "resp", "latency": 12.0},
        ],
    }
    return EEG


def _make_continuous_eeg2():
    # 2 channels × 20 samples, 1-based event latencies
    data = np.arange(75350 * 4, dtype=float).reshape(4, 75350)
    timevals = np.array(range(data.shape[1])) / 100
    EEG = dict(
        {
            "data": data,
            "xmin": 0.0,
            "xmax": 753.4900,
            "pnts": data.shape[1],
            "srate": 100,
            "nbchan": 4,
            "trials": 1,
            "times": timevals,
            "event": [
                {"type": "stim", "latency": 3.0},
                {"type": "boundary", "latency": 6.0, "duration": 0.0},
                {"type": "stim", "latency": 7.0},
                {"type": "resp", "latency": 12.0},
            ],
        }
    )
    EEG = eeg_checkset(EEG)
    return EEG


def _save_eeg(path, EEG):
    np.save(path, EEG, allow_pickle=True)


@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestEEGEegrej(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.fpath = os.path.join(self.tmpdir.name, "eeg.npy")
        self.fpath_eeglab = ensure_file('FlankerTest.set')
        self.eeglab = get_eeglab('MAT')

        _save_eeg(self.fpath, _make_continuous_eeg())

    def tearDown(self):
        self.tmpdir.cleanup()

    def test_rmtime_continuous2(self):
        EEG = pop_loadset(self.fpath_eeglab)
        rm_seg = np.array([[7535.900000, 15070.800000]], dtype=float)
        EEG_py = eeg_eegrej(EEG, rm_seg)

        EEG_mat = self.eeglab.eeg_eegrej(EEG, rm_seg)
        self.assertEqual(EEG_py['pnts'], EEG_mat['pnts'])
        np.testing.assert_array_equal(EEG_py["data"], EEG_mat["data"])


@pytest.fixture(
    params=[
        (
            [[101, 150]],
            [("boundary", 98.5, 3), ("boundary", 148.5, 9)],
            350,
            [("boundary", 98.5, 3), ("boundary", 100.5, 59)],
        ),
        (
            [[9, 48], [50, 77]],
            [("boundary", 47.5, 8), ("boundary", 75.5, 6)],
            332,
            [("boundary", 8.5, 48), ("boundary", 9.5, 34)],
        ),
        ([[1, 10]], [("boundary", 10, 3), ("boundary", 10.25, 5)], 390, [("boundary", 0.5, 10)]),
        ([[101, 150]], [("boundary", 400, 3)], 350, [("boundary", 100.5, 50), ("boundary", 350, 3)]),
        (
            [[101, 150]],
            [("a", 50, 0), ("x", 300, 0), ("x", 300, 0)],
            350,
            [("a", 50, 0), ("boundary", 100.5, 50), ("x", 250, 0), ("x", 250, 0)],
        ),
    ],
    ids=["retained-boundary", "two-nested", "zero", "last-sample", "duplicate-stim"],
)
def rejection_case(request):
    regions, events, pnts, expected = request.param
    eeg = _make_continuous_eeg()
    eeg.update(
        data=np.arange(1, 401, dtype=float)[None, :],
        pnts=400.0,
        nbchan=1.0,
        srate=100.0,
        trials=1.0,
        xmin=0.0,
        xmax=3.99,
    )
    eeg["event"] = np.array([events], dtype=[("type", object), ("latency", "f8"), ("duration", "f8")])
    return eeg, np.array(regions, dtype=float), pnts, expected


def _assert_rejection_events(result, pnts, expected):
    assert result["pnts"] == pnts
    events = result["event"]
    if isinstance(events, dict):
        events = [events]
    elif isinstance(events, np.ndarray):
        events = events.flat
    assert [(e["type"], e["latency"], e["duration"]) for e in events] == expected


def test_rejection_events(rejection_case):
    """EEGLAB 27c1af4c returns the events from eeg_insertbound after eventconsistency."""
    eeg, regions, pnts, expected = rejection_case
    _assert_rejection_events(eeg_eegrej(eeg, regions), pnts, expected)


def test_nested_numeric_boundary_sets_replacement_type(monkeypatch):
    monkeypatch.setitem(EEG_OPTIONS, "option_boundary99", 1)
    eeg = _make_continuous_eeg()
    eeg["event"] = [{"type": -99, "latency": 11, "duration": 4}]
    result = eeg_eegrej(eeg, np.array([[10, 12]]))
    _assert_rejection_events(result, 17, [(-99, 9.5, 7)])


def test_reference_rejection_events(rejection_case, eeglab_backend):
    eeg, regions, pnts, expected = rejection_case
    eeg = {**eeglab_backend("eeg_emptyset"), **eeg}
    _assert_rejection_events(eeglab_backend("eeg_eegrej", eeg, regions), pnts, expected)


class TestEEGEegrejExtended(unittest.TestCase):
    """Extended tests for eeg_eegrej functionality."""

    def setUp(self):
        """Set up test fixtures."""
        self.base_eeg = _make_continuous_eeg()

    def test_eeg_eegrej_overlapping_regions(self):
        """Test eeg_eegrej with overlapping regions that should be merged."""
        EEG = self.base_eeg.copy()

        # Overlapping regions: [3, 7] and [5, 10] should merge to [3, 10]
        regions = np.array([[3, 7], [5, 10]])

        with self.assertLogs("eegprep.functions.popfunc.eeg_eegrej", level="WARNING") as captured:
            result = eeg_eegrej(EEG, regions)

        self.assertTrue(
            any("Overlapping regions detected and fixed in eeg_eegrej" in message for message in captured.output)
        )

        # Should have 20 - 8 = 12 samples remaining (removed samples 3-10)
        self.assertEqual(result['pnts'], 12)
        self.assertEqual(result['data'].shape[1], 12)

    def test_eeg_eegrej_eegplot_style_regions(self):
        """Test eeg_eegrej with eegplot-style regions (4 columns)."""
        EEG = self.base_eeg.copy()

        # eegplot-style: [channel1, channel2, start, end]
        regions = np.array([[1, 2, 5, 8], [1, 2, 15, 17]])
        result = eeg_eegrej(EEG, regions)

        # Should extract columns 2:4 (start, end) and process normally
        # Removing samples 5-8 and 15-17: 20 - 4 - 3 = 13 samples remaining
        self.assertEqual(result['pnts'], 13)
        self.assertEqual(result['data'].shape[1], 13)

    def test_eeg_eegrej_preserves_numeric_boundary99_when_enabled(self):
        """eeg_eegrej.m:144 keeps -99 when every event type is numeric."""
        EEG = self.base_eeg.copy()
        EEG["event"] = [dict(event) for event in EEG["event"]]
        for event, code in zip(EEG["event"], (1, -99, 2, 3), strict=True):
            event["type"] = code
        old = EEG_OPTIONS["option_boundary99"]
        EEG_OPTIONS["option_boundary99"] = 1
        try:
            result = eeg_eegrej(EEG, np.array([[6, 10]], dtype=int))
        finally:
            EEG_OPTIONS["option_boundary99"] = old

        preserved = [event for event in result["event"] if event.get("latency") == 6.0]
        self.assertEqual(len(preserved), 1)
        self.assertEqual(preserved[0]["type"], -99)

    def test_eeg_eegrej_stringifies_a_numeric_boundary_beside_text(self):
        """eeg_checkset.m:395-400 num2str's -99 when another type is text."""
        EEG = self.base_eeg.copy()
        EEG["event"] = [dict(event) for event in EEG["event"]]
        EEG["event"][1]["type"] = -99
        old = EEG_OPTIONS["option_boundary99"]
        EEG_OPTIONS["option_boundary99"] = 1
        try:
            result = eeg_eegrej(EEG, np.array([[6, 10]], dtype=int))
        finally:
            EEG_OPTIONS["option_boundary99"] = old

        preserved = [event for event in result["event"] if event.get("type") == "-99"]
        self.assertEqual(len(preserved), 1)
        self.assertEqual(preserved[0]["latency"], 6.0)

    def test_eeg_eegrej_xmax_update(self):
        """Test eeg_eegrej correctly updates xmax."""
        EEG = self.base_eeg.copy()
        original_duration = EEG['xmax'] - EEG['xmin']
        original_pnts = EEG['pnts']

        # Remove samples 5-9 (1-based indexing)
        regions = np.array([[5, 9]])
        result = eeg_eegrej(EEG, regions)

        new_pnts = result['pnts']
        proportional = EEG['xmin'] + original_duration * (new_pnts / original_pnts)
        # eeg_checkset.m:849 snaps when round(srate*(xmax-xmin)+1) is not pnts.
        # 15 kept samples of a 2 s, 100 Hz recording are not on that grid.
        self.assertEqual(new_pnts, 15)
        self.assertAlmostEqual(proportional, 1.5, places=10)
        self.assertAlmostEqual(result['xmax'], 0.14, places=10)

    def test_eeg_eegrej_event_cleanup(self):
        """eventconsistency removes latency zero and keeps the boundary on the last sample."""
        EEG = self.base_eeg.copy()
        EEG['event'] = [
            {"type": "boundary", "latency": 0.0},
            {"type": "stim", "latency": 5.0},
            {"type": "boundary", "latency": 20.0},
        ]
        result = eeg_eegrej(EEG, np.array([[10, 12]]))
        _assert_rejection_events(result, 17, [("stim", 5, 0), ("boundary", 9.5, 3), ("boundary", 17, 0)])

    def test_eeg_eegrej_drops_events_before_half_a_sample(self):
        """eventconsistency removes latency < 0.5 and keeps a stim on the last sample."""
        EEG = self.base_eeg.copy()
        EEG['event'] = [
            {"type": "stim", "latency": 0.0},
            {"type": "stim", "latency": 20.0},
        ]

        regions = np.array([[3, 5]])
        result = eeg_eegrej(EEG, regions)

        self.assertEqual(result['pnts'], 17)
        stim_events = [e for e in result['event'] if e.get('type') == 'stim']
        stim_latencies = sorted(e['latency'] for e in stim_events)
        self.assertEqual(stim_latencies, [17.0])

    def test_eeg_eegrej_floating_point_regions(self):
        """Test eeg_eegrej with floating point regions (should be rounded)."""
        EEG = self.base_eeg.copy()

        # Provide floating point regions
        regions = np.array([[5.3, 8.7], [15.1, 17.9]])
        result = eeg_eegrej(EEG, regions)

        # Should round to [5, 9] and [15, 18]
        # 20 - (9-5+1) - (18-15+1) = 20 - 5 - 4 = 11
        self.assertEqual(result['pnts'], 11)
        self.assertEqual(result['data'].shape[1], 11)

    def test_eeg_eegrej_adjacent_regions_stay_separate(self):
        """combineregions closes on cumsum 0, so a one-sample gap is not a merge."""
        EEG = self.base_eeg.copy()
        regions = np.array([[1, 5], [6, 10]])
        with self.assertNoLogs("eegprep.functions.popfunc.eeg_eegrej", level="WARNING"):
            result = eeg_eegrej(EEG, regions)
        self.assertEqual(result["pnts"], 10)

    def test_eeg_eegrej_merges_reversed_fractional_regions_before_shifting(self):
        """Overlapping reversed bounds are one span before event latencies move."""
        EEG = self.base_eeg.copy()
        EEG["data"] = np.zeros((1, 400), dtype=float)
        EEG["pnts"] = 400
        EEG["nbchan"] = 1
        EEG["event"] = [{"type": "stim", "latency": 340.0}]
        regions = np.array(
            [
                [145.9771655965767, 123.72682490095676],
                [320.3381323213592, 26.319768749552097],
                [272.79633006697026, 151.05315648702828],
            ]
        )
        with self.assertLogs("eegprep.functions.popfunc.eeg_eegrej", level="WARNING"):
            result = eeg_eegrej(EEG, regions)
        stims = [event["latency"] for event in result["event"] if event.get("type") == "stim"]
        self.assertEqual(stims, [45.0])
        self.assertEqual(result["pnts"], 105)

    def test_eeg_eegrej_edge_events_follow_rounded_bounds(self):
        """EEGLAB 27c1af4c includes endpoints of raw or rounded, clamped bounds."""
        latencies = [52.8, 53, 53.1, 100, 288.9, 289, 289.1, 300]
        edge_latencies = [0.5, 1, 60, 60.2, 60.4, 61, 350, 350.3, 351, 400, 400.5]
        samples = [1, 53, 100, 200, 289, 300]
        fractional = [[53.25, 288.75]]
        cases = [
            ([[52.75, 289.25]], latencies, [], 163, ["boundary", "h"], [52.5, 63], [237]),
            (fractional, latencies, [], 163, ["g", "boundary", "a", "h"], [52.1, 52.5, 52.8, 63], [237]),
            ([[52.5, 289.5]], latencies, [], 162, ["boundary", "h"], [52.5, 62], [238]),
            (
                [[-3, 60.2]],
                edge_latencies,
                [],
                340,
                ["boundary", "f", "g", "h", "i", "j", "k"],
                [0.5, 1, 290, 290.3, 291, 340, 340.5],
                [60],
            ),
            (fractional, samples, [], 163, ["a", "boundary", "f"], [1, 52.5, 63], [237]),
            ([[53, 289]], samples, [], 163, ["a", "boundary", "f"], [1, 52.5, 63], [237]),
            (fractional, samples, [(150.5, 40)], 163, ["a", "boundary", "f"], [1, 52.5, 63], [277]),
            ([[350.5, 400.5]], [340, 350, 351, 399, 400], [], 350, ["a", "b", "boundary"], [340, 350, 350.5], [50]),
            ([[52.5, 288.5]], [1, 53, 289, 300], [], 163, ["a", "boundary", "d"], [1, 52.5, 63], [237]),
            (
                fractional,
                [1, 300],
                [(53, 5), (289, 7)],
                163,
                ["a", "boundary", "boundary", "boundary", "b"],
                [1, 52, 52.5, 53, 63],
                [7, 237, 5],
            ),
            (
                [[53.25, 100.75], [200.25, 288.75]],
                [1, 53, 101, 200, 289, 300],
                [],
                261,
                ["a", "boundary", "boundary", "f"],
                [1, 52.5, 150.5, 161],
                [49, 90],
            ),
            ([[-10, -5]], [1, 2, 400], [], 399, ["boundary", "b", "c"], [0.5, 1, 399], [1]),
            (
                [[10, 53], [53.25, 70]],
                [5, 53, 53.125, 54, 80],
                [],
                339,
                ["a", "boundary", "e"],
                [5, 9.5, 19],
                [61],
            ),
            ([[10, 53], [53.75, 70]], [53.125], [], 339, ["a", "boundary"], [9.125, 9.5], [61]),
        ]
        for regions, original, boundaries, pnts, types, expected, durations in cases:
            with self.subTest(regions=regions, original=original, boundaries=boundaries):
                EEG = self.base_eeg.copy()
                EEG.update(data=np.zeros((2, 400)), pnts=400, nbchan=2, xmax=3.99)
                EEG["event"] = [{"type": t, "latency": lat} for t, lat in zip("abcdefghijk", original)]
                EEG["event"].extend({"type": "boundary", "latency": lat, "duration": dur} for lat, dur in boundaries)
                EEG["event"].sort(key=lambda event: event["latency"])
                result = eeg_eegrej(EEG, np.array(regions))
                events = result["event"]
                self.assertEqual(result["pnts"], pnts)
                self.assertEqual([event["type"] for event in events], types)
                np.testing.assert_allclose([event["latency"] for event in events], expected, atol=1e-9, rtol=0)
                self.assertEqual([event["duration"] for event in events if event["type"] == "boundary"], durations)

    def test_eeg_eegrej_preserves_boundaries_one_sample_apart(self):
        """EEGLAB 27c1af4c keeps distinct boundaries even at large latencies."""
        cases = [
            (
                [[120003.25, 120051.75]],
                [{"type": "stim", "latency": 120003}, {"type": "boundary", "latency": 120053.5, "duration": 7}],
                120950,
            ),
            ([[120003, 120052], [120054, 120060]], [], 120943),
        ]
        for regions, events, pnts in cases:
            with self.subTest(regions=regions):
                EEG = self.base_eeg.copy()
                EEG.update(data=np.zeros((2, 121000)), pnts=121000, nbchan=2, xmax=1209.99, event=events)
                result = eeg_eegrej(EEG, np.array(regions))
                self.assertEqual(result["pnts"], pnts)
                self.assertEqual(
                    [(e["type"], e["latency"], e["duration"]) for e in result["event"]],
                    [("boundary", 120002.5, 50), ("boundary", 120003.5, 7)],
                )

    def test_eeg_eegrej_empty_result_xmax_is_minus_one_sample(self):
        EEG = self.base_eeg.copy()
        result = eeg_eegrej(EEG, np.array([[1, 20]]))
        self.assertEqual(result["pnts"], 0)
        self.assertAlmostEqual(result["xmax"], -1.0 / EEG["srate"])
        self.assertEqual(np.asarray(result["times"]).size, 0)

    def test_structured_events_are_kept_as_a_list(self):
        """A MATLAB struct array is converted; it is not replaced with an empty list."""
        EEG = self.base_eeg.copy()
        EEG["event"] = np.array(
            [[("mrk1", 5.0), ("mrk2", 12.0)]],
            dtype=[("type", object), ("latency", object)],
        )
        result = eeg_eegrej(EEG, np.array([[10.0, 12.0]]))
        self.assertIsInstance(result["event"], list)
        self.assertEqual([event["latency"] for event in result["event"] if event.get("type") == "mrk1"], [5.0])
        self.assertFalse(any(event.get("type") == "mrk2" for event in result["event"]))

    def test_non_event_array_raises(self):
        EEG = self.base_eeg.copy()
        EEG["event"] = np.array([1.0, 2.0, 3.0])
        with self.assertRaises(TypeError):
            eeg_eegrej(EEG, np.array([[10.0, 12.0]]))

    def test_last_event_pop_follows_eventconsistency(self):
        """eeg_eegrej.m:144-147 drops the new last event after out-of-range events are gone."""
        EEG = self.base_eeg.copy()
        EEG["event"] = [
            {"type": "stim", "latency": 5.0},
            {"type": "stim", "latency": 20.6},
            {"type": "stim", "latency": 21.2},
        ]
        result = eeg_eegrej(EEG, np.array([[1.0, 3.0]]))
        stims = [event["latency"] for event in result["event"] if event.get("type") == "stim"]
        self.assertEqual(stims, [2.0])

    def test_zero_trials_keeps_events_past_sample_one_unlike_eeglab(self):
        """Intentionally different from EEGLAB.

        eeg_checkset.m:440-449 removes events past sample 1 while trials is
        still 0. Lines 821-826 then set trials from the data shape. EEGPrep
        sets trials first, so the event at sample 5 stays.
        """
        EEG = self.base_eeg.copy()
        EEG["trials"] = 0
        EEG["event"] = [{"type": "stim", "latency": 5.0}]
        result = eeg_eegrej(EEG, np.array([[1, 2]]))
        self.assertEqual(result["trials"], 1)
        stims = [event["latency"] for event in result["event"] if event.get("type") == "stim"]
        self.assertEqual(stims, [3.0])

    def test_full_rejection_with_stored_zero_trials_reports_one_trial(self):
        """Empty data leaves a stored trials of 0 in EEGLAB.

        eeg_checkset.m lines 792-827 replace trials from size(data, 3) only
        while EEG.data is non-empty. Rejecting every sample, including a
        span that covers the whole recording, leaves the array empty, so
        the stored 0 remains. Continuous data is one trial (lines 49-50).
        The boundary at latency 0.5 stays, and xmax is xmin - 1/srate.
        """
        EEG = self.base_eeg.copy()
        EEG["trials"] = 0
        regions = np.array([[3.5, 8.0], [6.0, 4.25], [1, EEG["pnts"]]], dtype=float)
        with self.assertLogs("eegprep.functions.popfunc.eeg_eegrej", level="WARNING"):
            result = eeg_eegrej(EEG, regions)
        self.assertEqual(result["pnts"], 0)
        self.assertEqual(result["trials"], 1)
        self.assertAlmostEqual(result["xmax"], -1.0 / EEG["srate"])
        self.assertEqual(np.asarray(result["data"]).shape, (EEG["data"].shape[0], 0))
        boundaries = [event for event in result["event"] if event.get("type") == "boundary"]
        self.assertEqual([(event["latency"], event["duration"]) for event in boundaries], [(0.5, 20.0)])


if __name__ == "__main__":
    unittest.main()
