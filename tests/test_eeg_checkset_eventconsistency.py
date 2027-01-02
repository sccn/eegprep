"""Tests for eeg_checkset eventconsistency mode and pop_epoch boundary detection."""

from copy import deepcopy

import numpy as np
import pytest

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset, _eventconsistency
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.popfunc.eeg_eegrej import eeg_eegrej
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_mergeset import pop_mergeset
from eegprep.functions.popfunc.pop_resample import pop_resample
from eegprep.functions.popfunc.pop_select import pop_select


class TestCheckedNanEpoch:
    @pytest.fixture(params=[np.nan, np.float32("nan")])
    def raw_eeg(self, request):
        EEG = eeg_emptyset()
        EEG.update(nbchan=1, srate=100, pnts=100, trials=3, xmin=0, xmax=0.99, data=np.zeros((1, 100, 3)))
        EEG["event"] = np.array(
            [
                {"type": "X", "latency": latency, "duration": 0, "epoch": epoch}
                for latency, epoch in [(1, 1), (151, request.param), (226, 3)]
            ],
            dtype=object,
        )

        return EEG

    @pytest.fixture
    def checked_eeg(self, raw_eeg):
        return eeg_checkset(raw_eeg, "eventconsistency")

    def test_keeps_nan_epoch_after_numbered_events(self, checked_eeg):
        result = checked_eeg
        np.testing.assert_array_equal([e["latency"] for e in result["event"]], [1, 226, 151])
        np.testing.assert_array_equal([e["epoch"] for e in result["event"]], [1, 3, np.nan])
        assert [trial["event"] for trial in result["epoch"]] == [[0], [], [1]]

    def test_resample_drops_nan_epoch(self, checked_eeg):
        result = pop_resample(checked_eeg, 50)

        np.testing.assert_array_equal([e["latency"] for e in result["event"]], [1, 113.5])
        np.testing.assert_array_equal([e["epoch"] for e in result["event"]], [1, 3])

    @pytest.mark.parametrize("order", [[0, 1, 2], [1, 2, 0]])
    def test_resample_rebuilds_trial_event_indices(self, raw_eeg, order, caplog):
        raw_eeg["event"] = raw_eeg["event"][order]
        eeg = eeg_checkset(raw_eeg)

        with caplog.at_level("INFO"):
            result = pop_resample(eeg, 50)

        assert any("The urevent structure will be cleared." in msg for msg in caplog.messages)
        assert f"Deleted event index(es):[ {order.index(1) + 1}]" in caplog.text

        assert [event["latency"] for event in result["event"]] == [1, 113.5]
        assert [trial["event"] for trial in result["epoch"]] == [[0], [], [1]]

    def test_resample_clears_epochs_when_only_nan_events_remain(self, raw_eeg):
        raw_eeg["event"] = raw_eeg["event"][1:2]
        eeg = eeg_checkset(raw_eeg, "eventconsistency")

        result = pop_resample(eeg, 50)

        assert len(result["event"]) == 0
        assert len(result["epoch"]) == 0

    def test_mergeset_offsets_latency_and_keeps_nan_epoch(self, checked_eeg):
        result = pop_mergeset(checked_eeg, checked_eeg)

        np.testing.assert_array_equal([e["latency"] for e in result["event"]], [1, 226, 301, 526, 151, 451])
        np.testing.assert_array_equal([e["epoch"] for e in result["event"]], [1, 3, 4, 6, np.nan, np.nan])

    def test_time_selection_assigns_epoch_from_latency(self, checked_eeg):
        result = pop_select(checked_eeg, time=[0.1, 0.8])

        np.testing.assert_array_equal([e["latency"] for e in result["event"]], [111, 156])
        np.testing.assert_array_equal([e["epoch"] for e in result["event"]], [2, 3])
        assert [trial["event"] for trial in result["epoch"]] == [[], [0], [1]]


@pytest.mark.parametrize('options', [(), ('eventconsistency',)])
@pytest.mark.parametrize(
    'events, plain_count, checked_count',
    [
        ([{'latency': 10}], 0, 0),
        ([], 1, 1),
        ([{'latency': 500}], 0, 1),
        ([{'latency': 10, 'urevent': 0}, {'latency': 20}], 1, 1),
        ([{'latency': 10, 'urevent': None}], 1, 1),
    ],
)
def test_urevent_depends_on_remaining_event_fields(events, plain_count, checked_count, options, caplog):
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=1,
        pnts=100,
        trials=2,
        srate=100,
        xmin=0,
        xmax=0.99,
        data=np.zeros((1, 100, 2), np.float32),
        event=[{'type': 'a', 'epoch': 1, **event} for event in events],
        urevent=[{'type': 'a', 'latency': 500}],
    )

    result = eeg_checkset(eeg, *options)

    expected = checked_count if options else plain_count
    assert len(result['urevent']) == expected
    warning = 'Inconsistency between urevent (backup) and event structures, removing urevent structure'
    assert caplog.messages.count(warning) == (1 if expected == 0 else 0)


@pytest.fixture
def two_trials():
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=1,
        pnts=100,
        trials=2,
        srate=100,
        xmin=0,
        xmax=0.99,
        data=np.arange(200, dtype=np.float32).reshape(1, 100, 2),
        event=[{'type': 'a', 'latency': 500, 'epoch': 1}],
        urevent=[{'type': 'a', 'latency': 500}],
        eventdescription=['stimulus', 'time', 'trial'],
        epochdescription=['condition'],
        epoch=np.array([{'event': 1, 'eventtype': 'a', 'cond': 'A'}, {'event': [], 'eventtype': [], 'cond': 'B'}]),
    )
    return eeg


@pytest.mark.parametrize(
    'event',
    [
        {'type': 'a', 'latency': 500, 'epoch': 1},
        {'type': 'a', 'latency': np.nan, 'epoch': 1},
        {'type': 'a', 'latency': 10, 'epoch': 3},
        {'type': 'boundary', 'latency': 0.5, 'epoch': 1, 'duration': 0},
    ],
)
def test_removing_last_event_keeps_trial_labels_and_original_records(two_trials, event):
    two_trials['event'] = [event]
    data = two_trials['data'].copy()
    urevent = deepcopy(two_trials['urevent'])

    result = eeg_checkset(two_trials, 'eventconsistency')

    assert result['event'].size == 0
    assert result['eventdescription'].size == 0
    assert result['epoch'].tolist() == [{'cond': 'A'}, {'cond': 'B'}]
    assert result['epochdescription'].tolist() == ['condition']
    assert result['urevent'].tolist() == urevent
    np.testing.assert_array_equal(result['data'], data)


@pytest.mark.parametrize('epochs', [[{'event': 1}, {'event': []}], [{'cond': 'A'}]])
def test_removing_last_event_discards_unusable_epochs(two_trials, epochs):
    two_trials['epoch'] = np.array(epochs, dtype=object)
    result = eeg_checkset(two_trials, 'eventconsistency')
    assert result['epoch'].size == 0


def test_removing_last_event_preserves_structured_epoch_labels(two_trials):
    two_trials['epoch'] = np.array([[('A', 0), ('B', 10)]], dtype=[('cond', 'U1'), ('eventlatency', float)])
    result = eeg_checkset(two_trials, 'eventconsistency')
    assert result['epoch'].tolist() == [{'cond': 'A'}, {'cond': 'B'}]


def test_initially_empty_events_keep_epochs_and_descriptions(two_trials):
    two_trials['event'] = []
    epochs = deepcopy(two_trials['epoch'].tolist())
    result = eeg_checkset(two_trials, 'eventconsistency')
    assert result['epoch'].tolist() == epochs
    assert result['eventdescription'].tolist() == ['stimulus', 'time', 'trial']


def test_surviving_event_rebuilds_links_and_keeps_labels(two_trials):
    two_trials['event'].append({'type': 'b', 'latency': 110, 'epoch': 2})
    result = eeg_checkset(two_trials, 'eventconsistency')
    first, second = result['epoch']
    assert (first['cond'], first['event'], first['eventtype']) == ('A', [], [])
    assert (second['cond'], second['event'], second['eventtype']) == ('B', [0], ['b'])
    assert result['eventdescription'].tolist() == ['stimulus', 'time', 'trial']


class TestEventconsistencyOperations:
    """Unit tests for _eventconsistency helper."""

    def test_removes_out_of_bounds_events(self):
        EEG = {
            'event': [
                {'type': 'stim', 'latency': 0.3},  # < 0.5 -> remove
                {'type': 'stim', 'latency': 0.5},  # == 0.5 -> keep
                {'type': 'stim', 'latency': 500},  # ok
                {'type': 'stim', 'latency': 1001},  # == pnts*trials+1 -> keep
                {'type': 'stim', 'latency': 1002},  # > pnts*trials+1 -> remove
            ],
            'pnts': 1000,
            'trials': 1,
        }
        result = _eventconsistency(EEG)
        lats = [e['latency'] for e in result['event']]
        assert 0.3 not in lats
        assert 1002 not in lats
        assert 0.5 in lats
        assert 500 in lats
        assert 1001 in lats

    def test_removes_invalid_epoch_numbers(self):
        EEG = {
            'event': [
                {'type': 'stim', 'latency': 10, 'epoch': 1},
                {'type': 'stim', 'latency': 20, 'epoch': 0},  # invalid
                {'type': 'stim', 'latency': 30, 'epoch': 3},
                {'type': 'stim', 'latency': 40, 'epoch': 4},  # invalid (> trials)
                {'type': 'stim', 'latency': 50, 'epoch': -np.inf},
                {'type': 'stim', 'latency': 60, 'epoch': np.inf},
            ],
            'pnts': 100,
            'trials': 3,
        }
        result = _eventconsistency(EEG)
        epochs = [e['epoch'] for e in result['event']]
        assert epochs == [1, 3]

    def test_removes_duplicate_boundary_events(self):
        EEG = {
            'event': [
                {'type': 'stim', 'latency': 50},
                {'type': 'boundary', 'latency': 100.5, 'duration': 30},
                {'type': 'boundary', 'latency': 100.5, 'duration': 20},  # duplicate
                {'type': 'stim', 'latency': 200},
            ],
            'pnts': 1000,
            'trials': 1,
            'setname': 'test',
        }
        result = _eventconsistency(EEG)
        boundaries = [e for e in result['event'] if e['type'] == 'boundary']
        assert len(boundaries) == 1
        assert boundaries[0]['duration'] == 50  # merged: 30 + 20

    def test_resorts_events_by_epoch_latency(self):
        EEG = {
            'event': [
                {'type': 'b', 'latency': 200, 'epoch': 2},
                {'type': 'a', 'latency': 100, 'epoch': 1},
                {'type': 'c', 'latency': 150, 'epoch': 1},
            ],
            'pnts': 300,
            'trials': 2,
        }
        result = _eventconsistency(EEG)
        lats = [(e['epoch'], e['latency']) for e in result['event']]
        assert lats == [(1, 100), (1, 150), (2, 200)]

    def test_first_boundary_duration_lt_1_removed(self):
        EEG = {
            'event': [
                {'type': 'boundary', 'latency': 0.5, 'duration': 0.5},
                {'type': 'stim', 'latency': 100},
            ],
            'pnts': 1000,
            'trials': 1,
        }
        result = _eventconsistency(EEG)
        assert result['event'][0]['type'] == 'stim'

    def test_leading_boundary_duration_zero_and_open_unit_latency(self):
        removed = _eventconsistency(
            {
                'event': [
                    {'type': 'Boundary', 'latency': 0.5, 'duration': 0},
                    {'type': 'stim', 'latency': 10, 'duration': 1},
                ],
                'pnts': 100,
                'trials': 1,
            }
        )
        assert [(event['type'], event['latency']) for event in removed['event']] == [('stim', 10)]

        clamped = _eventconsistency(
            {
                'event': [
                    {'type': 'boundary', 'latency': 0.25, 'duration': 2},
                    {'type': 'stim', 'latency': 10, 'duration': 0},
                ],
                'pnts': 100,
                'trials': 1,
            }
        )
        assert [(event['type'], event['latency'], event['duration']) for event in clamped['event']] == [
            ('boundary', 0.5, 2),
            ('stim', 10, 0),
        ]

    def test_duplicate_boundary_run_keeps_every_duration(self):
        EEG = {
            'event': [
                {'type': 'boundary', 'latency': 20, 'duration': 4},
                {'type': 'stim', 'latency': 40, 'duration': 0},
                {'type': 'boundary', 'latency': 20, 'duration': 1},
                {'type': 'boundary', 'latency': 20, 'duration': 2},
                {'type': 'stim', 'latency': 10, 'duration': 0},
            ],
            'pnts': 100,
            'trials': 1,
            'setname': 'test',
        }
        result = _eventconsistency(EEG)
        assert [(event['type'], event['latency'], event['duration']) for event in result['event']] == [
            ('stim', 10, 0),
            ('boundary', 20, 7),
            ('stim', 40, 0),
        ]

    def test_final_boundary_at_even_pnts_plus_one_is_removed(self):
        EEG = {
            'event': [
                {'type': 'boundary', 'latency': 4.5, 'duration': 1},
                {'type': 'boundary', 'latency': 5, 'duration': 3},
                {'type': 'stim', 'latency': 2, 'duration': 0},
            ],
            'pnts': 4,
            'trials': 1,
            'setname': 'test',
        }
        result = _eventconsistency(EEG)
        assert [(event['type'], event['latency'], event['duration']) for event in result['event']] == [
            ('stim', 2, 0),
            ('boundary', 4.5, 1),
        ]

    def test_numeric_boundary_follows_option_boundary99(self):
        EEG = {
            'event': [
                {'type': -99, 'latency': 0.5, 'duration': 0},
                {'type': 'stim', 'latency': 8, 'duration': 0},
            ],
            'pnts': 20,
            'trials': 1,
        }
        previous = EEG_OPTIONS['option_boundary99']
        EEG_OPTIONS['option_boundary99'] = 0
        try:
            kept = _eventconsistency({**EEG, 'event': [dict(event) for event in EEG['event']]})
            assert [event['type'] for event in kept['event']] == ['-99', 'stim']
            EEG_OPTIONS['option_boundary99'] = 1
            still_text = _eventconsistency({**EEG, 'event': [dict(event) for event in EEG['event']]})
            assert [event['type'] for event in still_text['event']] == ['-99', 'stim']
            numeric = {
                **EEG,
                'event': [
                    {'type': -99, 'latency': 0.5, 'duration': 0},
                    {'type': 1, 'latency': 8, 'duration': 0},
                ],
            }
            removed = _eventconsistency(numeric)
            assert [event['type'] for event in removed['event']] == [1]
        finally:
            EEG_OPTIONS['option_boundary99'] = previous

    def test_eeg_checkset_accepts_eventconsistency_arg(self):
        """Verify eeg_checkset('eventconsistency') calls _eventconsistency."""
        EEG = {
            'data': np.random.randn(2, 200).astype(np.float32),
            'srate': 100.0,
            'nbchan': 2,
            'pnts': 200,
            'trials': 1,
            'xmin': 0.0,
            'xmax': 1.99,
            'event': [
                {'type': 'stim', 'latency': float('nan')},
                {'type': 'stim', 'latency': 100},
            ],
            'epoch': [],
            'saved': 'no',
        }
        result = eeg_checkset(EEG, 'eventconsistency')
        # NaN event should have been removed
        assert len(result['event']) == 1

    @pytest.mark.parametrize(
        ('epochs', 'expected_latencies'),
        [
            ([2], []),
            ([0], []),
            ([1], [10]),
            ([None], [10]),
            ([np.nan], [10]),
            ([2, 1], [20]),
        ],
    )
    def test_single_trial_event_epochs(self, epochs, expected_latencies):
        EEG = eeg_emptyset()
        EEG.update(nbchan=1, pnts=100, trials=1, srate=100, xmin=0, xmax=0.99, data=np.zeros((1, 100), np.float32))
        EEG['event'] = []
        for latency, epoch in zip((10, 20), epochs):
            event = {'type': 'stim', 'latency': latency}
            if epoch is not None:
                event['epoch'] = epoch
            EEG['event'].append(event)

        result = eeg_checkset(EEG, 'eventconsistency')

        assert list(result['event']) == [{'type': 'stim', 'latency': lat} for lat in expected_latencies]
        assert len(result['epoch']) == 0

    def test_duration_is_filled_on_every_event_when_any_event_has_one(self):
        # EEGLAB eeg_checkset.m:564-577 (d0963be9): isfield is true for the
        # whole struct array, then isempty durations become 0.
        filled = _eventconsistency(
            {
                'event': [
                    {'type': 'boundary', 'latency': 50, 'duration': 100},
                    {'type': 'square', 'latency': 10},
                    {'type': 'rt', 'latency': 80, 'duration': ''},
                    {'type': 'stim', 'latency': 90, 'duration': np.array([])},
                ],
                'pnts': 200,
                'trials': 1,
            }
        )
        assert [event['duration'] for event in filled['event']] == [0, 100, 0, 0]

        untouched = _eventconsistency(
            {
                'event': [
                    {'type': 'square', 'latency': 10},
                    {'type': 'rt', 'latency': 80},
                ],
                'pnts': 200,
                'trials': 1,
            }
        )
        assert all('duration' not in event for event in untouched['event'])

    def test_epoched_events_sort_by_epoch_and_fill_duration(self):
        filled = _eventconsistency(
            {
                'event': [
                    {'type': 'stim', 'latency': 10.0, 'epoch': 2, 'duration': 1.0},
                    {'type': 'stim', 'latency': 4.0, 'epoch': 1},
                ],
                'pnts': 20,
                'trials': 2,
            }
        )
        events = list(filled['event'])
        assert [(event['epoch'], event['latency'], event['duration']) for event in events] == [
            (1, 4.0, 0),
            (2, 10.0, 1.0),
        ]

    @pytest.mark.parametrize(
        ('epochs', 'kept'),
        [
            (['1', '1'], []),
            ([1, 1], ['s1', 's2']),
            (['1', 1], ['s2']),
            ([1, '1'], ['s1']),
            (['12'], []),
            (['a', np.nan], ['s2']),
            (['', 1], ['s1', 's2']),
            ([None, 1], ['s1', 's2']),
            ([np.nan], ['s1']),
        ],
    )
    def test_single_trial_removes_events_with_text_epoch(self, epochs, kept):
        EEG = eeg_emptyset()
        EEG.update(nbchan=1, pnts=100, trials=1, srate=100, xmin=0, xmax=0.99, data=np.zeros((1, 100), np.float32))
        EEG['event'] = [
            {'type': f's{index}', 'latency': 10 * index, 'epoch': epoch} for index, epoch in enumerate(epochs, 1)
        ]
        checked = eeg_checkset(EEG, 'eventconsistency')
        assert [event['type'] for event in checked['event']] == kept
        assert all('epoch' not in event for event in checked['event'])

    def test_empty_event_list_stays_empty(self):
        eeg = {'event': [], 'pnts': 10, 'trials': 1}
        _eventconsistency(eeg)
        assert list(np.asarray(eeg['event'], dtype=object).ravel()) == []

    def test_nan_duration_is_not_empty(self):
        # MATLAB isempty(NaN) is false: NaN is a 1-by-1 double, not [].
        filled = _eventconsistency(
            {
                'event': [
                    {'type': 'boundary', 'latency': 5.0, 'duration': 3.0},
                    {'type': 'stim', 'latency': 8.0, 'duration': np.nan},
                ],
                'pnts': 20,
                'trials': 1,
            }
        )
        stim = next(event for event in filled['event'] if event['type'] == 'stim')
        assert np.isnan(stim['duration'])

    def test_rejection_gives_every_event_a_duration(self):
        eeg = pop_loadset('sample_data/eeglab_data.set')

        def durations_of(dataset):
            events = list(np.asarray(dataset['event'], dtype=object).ravel())
            return [event['duration'] for event in events]

        rejected = durations_of(eeg_eegrej(eeg, np.array([[101, 200]])))
        assert rejected[0] == 100
        assert set(rejected[1:]) == {0}
        selected = durations_of(pop_select(eeg, rmtime=[1, 2]))
        assert selected[0] == 129
        assert set(selected[1:]) == {0}

    @pytest.mark.parametrize('nan_epoch', [np.nan, np.float32('nan')])
    @pytest.mark.parametrize(
        ('input_pairs', 'expected_latencies'),
        [
            ([(1, 1), (151, None)], [1, 151]),
            ([(1, 1), (51, None), (151, 1)], [1, 151, 51]),
        ],
    )
    def test_continuous_nan_epoch_sorts_last(self, nan_epoch, input_pairs, expected_latencies, caplog):
        eeg = eeg_emptyset()
        eeg.update(
            nbchan=1,
            srate=100,
            pnts=1000,
            trials=1,
            xmin=0,
            xmax=9.99,
            data=np.zeros((1, 1000), np.float32),
        )
        eeg['event'] = np.array(
            [
                {'type': 'X', 'latency': latency, 'duration': 0, 'epoch': nan_epoch if epoch is None else epoch}
                for latency, epoch in input_pairs
            ],
            dtype=object,
        )
        with caplog.at_level("INFO"):
            result = eeg_checkset(eeg, 'eventconsistency')
        assert "eeg_checkset note: events' order (re)sorted by time" in caplog.messages
        assert [ev['latency'] for ev in result['event']] == expected_latencies
        assert all('epoch' not in ev for ev in result['event'])
