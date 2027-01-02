"""
Test suite for eeg_mne2eeg.py - MNE to EEGLAB conversion.

This module tests the eeg_mne2eeg function that converts MNE objects to EEGLAB datasets.
"""

from datetime import date, datetime, timezone
import unittest
import sys
import numpy as np
import pytest
import tempfile
import os
import shutil
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, 'src')

try:
    import mne

    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False

from eegprep import eeg_checkchanlocs, eeg_checkset
from eegprep.functions.miscfunc.matlab_inputs import is_matlab_empty
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS, double_precision_inside
from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.miscfunc._eeg_mne import _apply_eeg_events_to_mne, _subject_text
from eegprep.functions.miscfunc.eeg_eeg2mne import eeg_eeg2mne
from eegprep.functions.miscfunc.eeg_mne2eeg import eeg_mne2eeg, _mne_events_to_eeglab_events
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset

REPO_ROOT = Path(__file__).resolve().parents[1]
EPOCHED_DATASET = REPO_ROOT / 'sample_data' / 'eeglab_data_epochs_ica.set'
CONTINUOUS_DATASET = REPO_ROOT / 'sample_data' / 'eeglab_data.set'

# Import fixtures - use absolute import to work with unittest discovery
try:
    # Try pytest-style relative import first
    from .fixtures import create_test_eeg
except (ImportError, ValueError):
    # Fallback for unittest: add tests dir to path if needed
    import os

    test_dir = os.path.dirname(os.path.abspath(__file__))
    if test_dir not in sys.path:
        sys.path.insert(0, test_dir)
    from fixtures import create_test_eeg


class TestEEGMNE2EEG(unittest.TestCase):
    """Test cases for eeg_mne2eeg function."""

    def setUp(self):
        """Set up test fixtures."""
        self.test_eeg = create_test_eeg()
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_raw_object(self):
        """Test conversion of MNE Raw object."""
        n_channels = 32
        n_times = 1000
        sfreq = 500.0

        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]

        info = mne.create_info(ch_names, sfreq, ch_types='eeg')

        data = np.random.randn(n_channels, n_times)

        raw = mne.io.RawArray(data, info)

        result = eeg_mne2eeg(raw)

        # Check that result is a dict (EEGLAB format)
        self.assertIsInstance(result, dict)

        self.assertIn('data', result)
        self.assertIn('srate', result)
        self.assertIn('nbchan', result)
        self.assertIn('pnts', result)
        self.assertIn('trials', result)

        self.assertEqual(result['nbchan'], n_channels)
        self.assertEqual(result['pnts'], n_times)
        self.assertEqual(result['trials'], 1)
        self.assertEqual(result['srate'], sfreq)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_epochs_object(self):
        """Test conversion of MNE Epochs object."""
        n_channels = 32
        n_times = 100
        n_epochs = 10
        sfreq = 500.0

        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]

        info = mne.create_info(ch_names, sfreq, ch_types='eeg')

        data = np.random.randn(n_epochs, n_channels, n_times)

        events = np.array([[i, 0, 1] for i in range(n_epochs)])
        event_id = {'event': 1}

        epochs = mne.EpochsArray(data, info, events, tmin=0, event_id=event_id)

        result = eeg_mne2eeg(epochs)

        # Check that result is a dict (EEGLAB format)
        self.assertIsInstance(result, dict)

        self.assertIn('data', result)
        self.assertIn('srate', result)
        self.assertIn('nbchan', result)
        self.assertIn('pnts', result)
        self.assertIn('trials', result)

        self.assertEqual(result['nbchan'], n_channels)
        self.assertEqual(result['pnts'], n_times)
        self.assertEqual(result['trials'], n_epochs)
        self.assertEqual(result['srate'], sfreq)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_with_events(self):
        """Test conversion with MNE events."""
        n_channels = 16
        n_times = 100
        n_epochs = 5
        sfreq = 500.0

        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]
        info = mne.create_info(ch_names, sfreq, ch_types='eeg')
        data = np.random.randn(n_epochs, n_channels, n_times)

        events = np.array(
            [
                [0, 0, 1],  # event type 1
                [1, 0, 2],  # event type 2
                [2, 0, 1],  # event type 1
                [3, 0, 3],  # event type 3
                [4, 0, 2],  # event type 2
            ]
        )
        event_id = {'stimulus': 1, 'response': 2, 'feedback': 3}

        epochs = mne.EpochsArray(data, info, events, tmin=0, event_id=event_id)

        result = eeg_mne2eeg(epochs)

        self.assertIsInstance(result, dict)

        self.assertIn('event', result)
        self.assertIsInstance(result['event'], (list, np.ndarray))

        self.assertEqual(len(result['event']), 5)

        event_types = [event['type'] for event in result['event']]
        self.assertIn('stimulus', event_types)
        self.assertIn('response', event_types)
        self.assertIn('feedback', event_types)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_no_events(self):
        """Test conversion with no events."""
        n_channels = 16
        n_times = 100
        n_epochs = 3
        sfreq = 500.0

        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]
        info = mne.create_info(ch_names, sfreq, ch_types='eeg')
        data = np.random.randn(n_epochs, n_channels, n_times)

        events = np.array([[i, 0, 999] for i in range(n_epochs)])  # Unknown event type

        epochs = mne.EpochsArray(data, info, events, tmin=0)

        result = eeg_mne2eeg(epochs)

        self.assertIsInstance(result, dict)

        self.assertIn('event', result)
        self.assertIsInstance(result['event'], (list, np.ndarray))
        self.assertEqual(len(result['event']), 3)

        for event in result['event']:
            self.assertIsInstance(event['type'], int)
            self.assertEqual(event['type'], 999)


def _event_rows(events):
    return [
        (
            event['type'],
            event['latency'],
            int(event['epoch']),
            int(event['position']),
        )
        for event in events
    ]


def _epoch_rows(epochs):
    rows = []
    for epoch in epochs:
        rows.append(
            (
                [int(value) for value in epoch['event']],
                [str(value) for value in epoch['eventtype']],
                [float(value) for value in epoch['eventlatency']],
                [int(value) for value in epoch['eventposition']],
            )
        )
    return rows


def _mne_rows(epochs):
    subject = (epochs.info.get('subject_info') or {}).get('his_id')
    names = {code: name for name, code in epochs.event_id.items()}
    locking = [names[int(code)] for code in epochs.events[:, 2]]
    per_epoch = epochs.get_annotations_per_epoch(with_extras=True)
    markers = []
    for epoch_annots in per_epoch:
        markers.append(
            tuple(
                (str(description), extras.get('latency'), int(extras.get('epoch')))
                for _onset, _duration, description, extras in epoch_annots
            )
        )
    return subject, tuple(locking), tuple(markers)


class TestMNERoundTrip(unittest.TestCase):
    """EEG and MNE epoch conversions preserve events and subject."""

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_native_gsr_keeps_conductance_units(self):
        data = pop_loadset(CONTINUOUS_DATASET)['data'][:1, :128].astype(float)
        raw = mne.io.RawArray(data, mne.create_info(['Skin'], 128, 'gsr'), verbose=False)
        restored = eeg_eeg2mne(eeg_mne2eeg(raw))
        self.assertEqual(restored.get_channel_types(), ['gsr'])
        np.testing.assert_array_equal(restored.get_data(), data)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_double_precision_and_selected_epochs(self):
        original = pop_loadset(EPOCHED_DATASET)
        epochs = eeg_eeg2mne(original)[[1, 3]]
        epochs.apply_function(lambda data: data + 1e-13)
        with double_precision_inside():
            restored = eeg_mne2eeg(epochs)
        np.testing.assert_array_equal(restored['data'], epochs.get_data().transpose(1, 2, 0) * 1e6)
        expected = [e['position'] for e in original['event'] if e['epoch'] in (2, 4)]
        self.assertEqual([e['position'] for e in restored['event']], expected)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_continuous_metadata_and_fractional_events(self):
        eeg = pop_loadset(CONTINUOUS_DATASET)
        fields = dict(
            setname='Recording',
            group='control',
            condition='rest',
            session=2,
            run=3,
            comments='notes',
            history='command',
            ref='Cz',
        )
        eeg.update(fields, etc={'nested': {'key': 5}})
        eeg['chanlocs'][0]['ref'] = 'Cz'
        eeg['xmin'] = 1
        raw = eeg_eeg2mne(eeg)
        self.assertEqual(raw.first_samp, 128)
        self.assertTrue(raw.info['custom_ref_applied'])
        restored = eeg_mne2eeg(raw)
        self.assertEqual({key: restored[key] for key in fields}, fields)
        self.assertEqual(restored['chanlocs'][0]['ref'], 'Cz')
        self.assertEqual(restored['etc']['nested'], {'key': 5})
        event = restored['event'][0]
        self.assertEqual(set(event), {'type', 'position', 'latency'})
        self.assertEqual((event['type'], event['position']), ('square', 2))
        np.testing.assert_array_max_ulp(event['latency'], eeg['event'][0]['latency'], maxulp=1)
        raw.crop(tmin=0.5)
        self.assertAlmostEqual(eeg_mne2eeg(raw)['event'][0]['latency'], 65.00875)
        raw.annotations.onset[0] += 0.125
        self.assertAlmostEqual(
            eeg_mne2eeg(raw)['event'][0]['latency'], raw.annotations.onset[0] * 128 - raw.first_samp + 1
        )

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_info_and_all_channels_round_trip(self):
        names = ['EEG000', 'STI 014', 'epoc', 'EOG']
        types = ['eeg', 'stim', 'misc', 'eog']
        info = mne.create_info(names, 128, types)
        data = pop_loadset(CONTINUOUS_DATASET)['data'][:4, :512].astype(float)
        data[[0, 3]] *= 1e-6
        raw = mne.io.RawArray(data, info, verbose=False)
        raw.set_meas_date(datetime(2020, 1, 1, tzinfo=timezone.utc))
        raw.info.update(
            description='record',
            subject_info=dict(his_id='s1', first_name='A'),
            line_freq=60.0,
            bads=['EEG000'],
            experimenter='AB',
            proj_name='P',
            device_info=dict(type='amp'),
        )
        eeg = eeg_mne2eeg(raw)
        self.assertEqual([loc['labels'] for loc in eeg['chanlocs']], names)
        for loc in eeg['chanlocs']:
            for key in 'XYZ':
                self.assertEqual(loc[key].size, 0)
        np.testing.assert_array_equal(eeg['data'][1:3], data[1:3])
        restored = eeg_eeg2mne(eeg)
        self.assertEqual(restored.get_channel_types(), types)
        for key in (
            'description',
            'subject_info',
            'meas_date',
            'line_freq',
            'bads',
            'experimenter',
            'proj_name',
            'device_info',
        ):
            self.assertEqual(restored.info[key], raw.info[key])
        np.testing.assert_array_equal(restored.get_data(), data)
        restored.set_channel_types({'epoc': 'resp'}, on_unit_change='ignore')
        self.assertEqual(eeg_mne2eeg(restored)['chanlocs'][2]['type'].lower(), 'resp')

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_mne_metadata_survives_set_file(self):
        sample = pop_loadset(CONTINUOUS_DATASET)
        data = sample['data'][:4, :512].astype(float) * 1e-6
        names = [loc['labels'] for loc in sample['chanlocs'][:4]]
        raw = mne.io.RawArray(data, mne.create_info(names, sample['srate'], 'eeg'), verbose=False)
        raw.set_meas_date(datetime(2020, 1, 2, 3, 4, 5, 123456, tzinfo=timezone.utc))
        raw.info['subject_info'] = dict(
            his_id='s1',
            first_name='J',
            middle_name='',
            last_name='Doe',
            birthday=date(1990, 1, 1),
            id=8,
            sex=1,
            hand=2,
            weight=70.5,
            height=1.75,
        )
        raw.info['bads'] = ['FPz', 'EOG1', 'Fz']
        for version in ('6', '7.3'):
            with self.subTest(version=version), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / 'recording.set'
                pop_saveset(eeg_mne2eeg(raw), str(path), version=version)
                restored = eeg_eeg2mne(pop_loadset(path))
                for key in ('meas_date', 'subject_info', 'bads'):
                    self.assertEqual(restored.info[key], raw.info[key])

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_gsr_channels_and_empty_birthday_in_set_file(self):
        sample = pop_loadset(CONTINUOUS_DATASET)
        data = sample['data'][[0, 1, 13], :128] * 1e-6
        for gsr_names in (['Skin'], ['Skin', 'Sk']):
            with self.subTest(gsr_names=gsr_names), tempfile.TemporaryDirectory() as folder:
                types = ['gsr'] * len(gsr_names) + ['eeg']
                info = mne.create_info(gsr_names + ['Cz'], sample['srate'], types)
                info['bads'] = ['Cz']
                info['subject_info'] = dict(his_id='s1', birthday=None)
                raw = mne.io.RawArray(data[-len(types) :], info, verbose=False)
                path = Path(folder) / 'recording.set'
                pop_saveset(eeg_mne2eeg(raw), str(path))
                restored = eeg_eeg2mne(pop_loadset(path))
                self.assertEqual(restored.info['subject_info'], raw.info['subject_info'])
                self.assertEqual(restored.info['bads'], ['Cz'])
                self.assertEqual(restored.get_channel_types(), types)
                np.testing.assert_array_equal(restored.get_data()[:-1], raw.get_data()[:-1])

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_saved_ica_follows_channel_names(self):
        original = pop_loadset(EPOCHED_DATASET)
        epochs = eeg_eeg2mne(original)
        epochs.pick(epochs.ch_names[::-1])
        restored = eeg_mne2eeg(epochs)
        for field in ('icaweights', 'icasphere', 'icawinv'):
            np.testing.assert_array_equal(restored[field], original[field])
        np.testing.assert_array_equal(restored['icachansind'], original['icachansind'][::-1])
        np.testing.assert_array_equal(restored['icaact'], original['icaact'])
        np.testing.assert_array_equal(restored['etc']['icaweights_beforerms'], original['etc']['icaweights_beforerms'])
        epochs.drop_channels(epochs.ch_names[:1])
        self.assertEqual(eeg_mne2eeg(epochs)['icaweights'].size, 0)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_explicit_ica_on_raw_and_epochs(self):
        ica = mne.preprocessing.read_ica_eeglab(EPOCHED_DATASET)
        for filename in (CONTINUOUS_DATASET, EPOCHED_DATASET):
            inst = eeg_eeg2mne(pop_loadset(filename))
            eeg = eeg_mne2eeg(inst, ica=ica)
            self.assertEqual(eeg['icaact'].shape, eeg['data'].shape)
            unmixing = finite_matmul(ica.unmixing_matrix_, ica.pca_components_)
            np.testing.assert_allclose(eeg['etc']['icaweights_beforerms'], unmixing, atol=1e-12)
            reconstructed = finite_matmul(eeg['icawinv'], eeg['icaact'].reshape(32, -1))
            np.testing.assert_allclose(reconstructed, eeg['data'].reshape(32, -1), atol=1e-3)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_mne_fitted_ica_without_rms_uses_microvolts(self):
        data = pop_loadset(CONTINUOUS_DATASET)['data'][[3, 0, 2, 4], :4096].astype(float)
        # MNE subtracts the channel means when transforming data. EEGPrep applies a linear matrix.
        data -= data.mean(axis=1, keepdims=True)
        raw = mne.io.RawArray(data * 1e-6, mne.create_info(4, 128, 'eeg'), verbose=False)
        ica = mne.preprocessing.ICA(n_components=4, random_state=0, max_iter=500).fit(raw, verbose=False)
        sources = ica.get_sources(raw).get_data()
        previous = EEG_OPTIONS['option_scaleicarms']
        try:
            EEG_OPTIONS['option_scaleicarms'] = 0
            with double_precision_inside():
                eeg = eeg_mne2eeg(raw, ica=ica)
        finally:
            EEG_OPTIONS['option_scaleicarms'] = previous
        np.testing.assert_allclose(eeg['icaact'], sources, atol=1e-10)
        np.testing.assert_allclose(finite_matmul(eeg['icawinv'], sources), data, atol=1e-10)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_mne_fitted_ica_mixed_channel_units(self):
        # Use recorded traces at EEG and magnetometer magnitudes, with a channel excluded from ICA.
        data = pop_loadset(CONTINUOUS_DATASET)['data'][[3, 0, 2, 4, 6], :4096].astype(float)
        data -= data.mean(axis=1, keepdims=True)
        data *= np.array([1e-6, 1, 1e-13, 1e-6, 1e-13])[:, None]
        info = mne.create_info(['Fz', 'other', 'M1', 'F4', 'M2'], 128, ['eeg', 'misc', 'mag', 'eeg', 'mag'])
        epochs = mne.EpochsArray(data.reshape(5, 8, -1).transpose(1, 0, 2), info, verbose=False)
        ica = mne.preprocessing.ICA(n_components=4, random_state=0, max_iter=500).fit(epochs, verbose=False)
        sources = np.hstack(ica.get_sources(epochs).get_data())
        epochs.pick(epochs.ch_names[::-1])
        with double_precision_inside():
            eeg = eeg_mne2eeg(epochs, ica=ica)
        selected = eeg['data'][eeg['icachansind']].reshape(4, -1, order='F')
        before = finite_matmul(eeg['etc']['icaweights_beforerms'], selected)
        np.testing.assert_allclose(before, sources, atol=1e-10)
        activations = eeg['icaact'].reshape(4, -1, order='F')
        np.testing.assert_allclose(
            activations / activations.std(axis=1, keepdims=True),
            sources / sources.std(axis=1, keepdims=True),
            atol=1e-10,
        )

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_sample_epochs_round_trip_events_and_subject(self):
        original = pop_loadset(str(EPOCHED_DATASET))
        original['subject'] = 'sub-01'
        expected_events = _event_rows(original['event'])
        expected_epochs = _epoch_rows(original['epoch'])

        as_mne = eeg_eeg2mne(original)
        restored = eeg_mne2eeg(as_mne)
        self.assertEqual(restored['subject'], 'sub-01')
        self.assertEqual(_event_rows(restored['event']), expected_events)
        self.assertEqual(_epoch_rows(restored['epoch']), expected_epochs)
        for original_event, restored_event in zip(original['event'], restored['event']):
            self.assertNotIn('urevent', restored_event)
            self.assertEqual(set(restored_event), set(original_event) - {'urevent'})
        for original_epoch, restored_epoch in zip(original['epoch'], restored['epoch']):
            self.assertNotIn('eventurevent', restored_epoch)
            self.assertEqual(set(restored_epoch), set(original_epoch) - {'eventurevent'})

        as_mne_again = eeg_eeg2mne(restored)
        self.assertEqual(_mne_rows(as_mne_again), _mne_rows(as_mne))

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_sample_continuous_round_trip_subject(self):
        original = pop_loadset(str(CONTINUOUS_DATASET))
        original['subject'] = 'sub-02'
        as_mne = eeg_eeg2mne(original)
        self.assertEqual(as_mne.info['subject_info']['his_id'], 'sub-02')
        restored = eeg_mne2eeg(as_mne)
        self.assertEqual(restored['subject'], 'sub-02')
        as_mne_again = eeg_eeg2mne(restored)
        self.assertEqual(as_mne_again.info['subject_info']['his_id'], 'sub-02')

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_half_open_window_assigns_boundary_event_once(self):
        sfreq = 100.0
        n_times = 71
        tmin = -0.2
        info = mne.create_info(['EEG000'], sfreq, ch_types='eeg')
        data = np.zeros((2, 1, n_times))
        events = np.array([[0, 0, 1], [n_times, 0, 1]])
        epochs = mne.EpochsArray(data, info, events, tmin=tmin, event_id={'target': 1}, verbose=False)
        epochs.set_annotations(
            mne.Annotations(
                onset=[0.505, 0.51],
                duration=[0.0, 0.0],
                description=['edge', 'next'],
            )
        )

        result = eeg_mne2eeg(epochs)

        got = [(event['type'], int(event['epoch'])) for event in result['event']]
        self.assertEqual(got.count(('edge', 1)), 1)
        self.assertEqual(got.count(('next', 2)), 1)
        self.assertNotIn(('edge', 2), got)
        self.assertNotIn(('next', 1), got)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_numeric_types_and_duration_round_trip(self):
        eeg = create_test_eeg(n_channels=2, n_samples=50, srate=128.0, n_trials=2)
        eeg['event'] = [
            {'type': 1, 'latency': 1, 'epoch': 1, 'duration': 16, 'urevent': 3},
            {'type': 2, 'latency': 51, 'epoch': 2, 'duration': 0, 'urevent': 4},
        ]
        eeg['urevent'] = []
        eeg['subject'] = 'sub-01'

        restored = eeg_mne2eeg(eeg_eeg2mne(eeg))

        self.assertEqual([event['type'] for event in restored['event']], [1, 2])
        self.assertTrue(all(type(event['type']) is int for event in restored['event']))
        self.assertEqual(restored['event'][0]['duration'], 16)
        self.assertEqual(restored['event'][1]['duration'], 0)
        self.assertTrue(all('duration' in event for event in restored['event']))
        self.assertTrue(all('urevent' not in event for event in restored['event']))

        padded = create_test_eeg(n_channels=2, n_samples=50, srate=128.0, n_trials=2)
        padded['event'] = [
            {'type': '001', 'latency': 1, 'epoch': 1},
            {'type': '002', 'latency': 51, 'epoch': 2},
        ]
        padded['urevent'] = []
        padded_restored = eeg_mne2eeg(eeg_eeg2mne(padded))
        self.assertEqual([event['type'] for event in padded_restored['event']], ['001', '002'])
        self.assertTrue(all(type(event['type']) is str for event in padded_restored['event']))

        mixed = create_test_eeg(n_channels=2, n_samples=50, srate=128.0, n_trials=2)
        mixed['event'] = [
            {'type': 1, 'latency': 1, 'epoch': 1},
            {'type': 'square', 'latency': 51, 'epoch': 2},
        ]
        mixed['urevent'] = []
        mixed_restored = eeg_mne2eeg(eeg_eeg2mne(mixed))
        self.assertEqual([event['type'] for event in mixed_restored['event']], ['1', 'square'])
        self.assertTrue(all(type(event['type']) is str for event in mixed_restored['event']))

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_event_id_keys_are_plain_str(self):
        eeg = create_test_eeg(n_channels=2, n_samples=50, srate=128.0, n_trials=2)
        eeg['event'][0]['type'] = np.str_('square')
        eeg['event'][1]['type'] = np.str_('rt')
        converted = eeg_eeg2mne(eeg)
        self.assertTrue(all(type(name) is str for name in converted.event_id))

        info = mne.create_info(['EEG000'], 100.0, ch_types='eeg')
        data = np.zeros((1, 1, 10))
        epochs = mne.EpochsArray(
            data,
            info,
            np.array([[0, 0, 1]]),
            tmin=0.0,
            event_id={np.str_('stimulus'): 1},
            verbose=False,
        )
        restored = eeg_mne2eeg(epochs)
        self.assertTrue(all(type(event['type']) is str for event in restored['event']))
        self.assertEqual(restored['event'][0]['type'], 'stimulus')

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_apply_eeg_events_to_mne_rejects_empty_epoch(self):
        info = mne.create_info(['EEG000'], 100.0, ch_types='eeg')
        data = np.zeros((2, 1, 10))
        epochs = mne.EpochsArray(
            data,
            info,
            np.array([[0, 0, 1], [10, 0, 1]]),
            tmin=0.0,
            event_id={'target': 1},
            verbose=False,
        )
        eeg = {
            'trials': 2,
            'pnts': 10,
            'srate': 100.0,
            'xmin': 0.0,
            'xmax': 0.09,
            'event': [{'type': 'target', 'latency': 1, 'epoch': 1}],
        }
        with self.assertRaisesRegex(ValueError, 'epoch 2 has no events'):
            _apply_eeg_events_to_mne(epochs, eeg)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_eeg2mne_rejects_epoch_without_events(self):
        middle = create_test_eeg(n_channels=2, n_samples=20, srate=100.0, n_trials=3)
        middle['event'] = [middle['event'][0], middle['event'][2]]
        with self.assertRaisesRegex(ValueError, 'epoch 2 has no events'):
            eeg_eeg2mne(middle)

        last = create_test_eeg(n_channels=2, n_samples=20, srate=100.0, n_trials=3)
        last['event'] = last['event'][:-1]
        with self.assertRaisesRegex(ValueError, 'epoch 3 has no events'):
            eeg_eeg2mne(last)

    def test_subject_text_rejects_multiple_values(self):
        self.assertEqual(_subject_text(np.array([])), '')
        with self.assertRaises(ValueError):
            _subject_text(np.array(['a', 'b']))


def _mne_object_and_saved_file(kind, tmp_path):
    path = tmp_path / f'{kind}.set'
    if kind == 'continuous':
        obj = mne.io.read_raw_eeglab(CONTINUOUS_DATASET, preload=True, verbose=False)
        mne.export.export_raw(path, obj, fmt='eeglab')
    else:
        obj = mne.read_epochs_eeglab(EPOCHED_DATASET, verbose=False)
        mne.export.export_epochs(path, obj, fmt='eeglab')
    return obj, path


def _locking_latencies(original):
    latencies = []
    for epoch in original['epoch']:
        indices = np.atleast_1d(epoch['event'])
        locking = indices[np.atleast_1d(epoch['eventlatency']) == 0].item()
        latencies.append(original['event'][locking]['latency'])
    return latencies


_MNE_SCALARS = ('srate', 'pnts', 'trials', 'nbchan', 'xmin', 'xmax')


def _assert_mne_export(
    memory, kind, *, data, scalars, times, labels, positions, empty_types, event_types, latencies, epochs
):
    np.testing.assert_array_equal(memory['data'], data)
    np.testing.assert_array_equal(memory['times'], times)
    for field in _MNE_SCALARS:
        assert memory[field] == scalars[field], field

    channels = memory['chanlocs']
    assert [ch['labels'] for ch in channels] == labels
    eog_labels = ['EOG1', 'EOG2'] if kind == 'epoched' else []
    assert [ch['type'] for ch in channels] == ['EOG' if label in eog_labels else 'EEG' for label in labels]
    # MNE's EEGLAB export leaves chanlocs.type empty.
    np.testing.assert_array_equal(empty_types, [True] * len(channels))
    for axis in 'XYZ':
        missing, values = positions[axis]
        absent = [is_matlab_empty(ch[axis]) for ch in channels]
        assert [ch['labels'] for ch in channels if is_matlab_empty(ch[axis])] == eog_labels
        np.testing.assert_array_equal(absent, missing)
        np.testing.assert_array_equal([ch[axis] for ch in channels if not is_matlab_empty(ch[axis])], values)

    events = memory['event']
    assert [event['type'] for event in events] == event_types
    in_memory = np.asarray([event['latency'] for event in events], dtype=float)
    saved = np.asarray(latencies, dtype=float)
    np.testing.assert_array_equal(in_memory, saved)
    if kind == 'epoched':
        # Epoch 2 has two square events. The second, at latency 513, marks time zero.
        np.testing.assert_array_equal(in_memory, _locking_latencies(pop_loadset(EPOCHED_DATASET)))
        expected_epochs = np.arange(1, 81)
        np.testing.assert_array_equal([event['epoch'] for event in events], expected_epochs)
        np.testing.assert_array_equal(epochs, expected_epochs)


@pytest.mark.skipif(not MNE_AVAILABLE, reason='MNE not available')
@pytest.mark.parametrize('kind', ['continuous', 'epoched'])
def test_memory_conversion_matches_file_saved_by_mne(tmp_path, kind):
    obj, path = _mne_object_and_saved_file(kind, tmp_path)
    saved = pop_loadset(str(path))
    channels = saved['chanlocs']
    events = saved['event']
    positions = {}
    for axis in 'XYZ':
        values = np.array([ch[axis] for ch in channels])
        # MNE writes NaN for a channel without position. EEGLAB reads it as empty.
        missing = np.isnan(values)
        positions[axis] = missing, values[~missing]

    _assert_mne_export(
        eeg_mne2eeg(obj),
        kind,
        data=saved['data'],
        scalars=saved,
        times=saved['times'],
        labels=[ch['labels'] for ch in channels],
        positions=positions,
        empty_types=[len(ch['type']) == 0 for ch in channels],
        event_types=[event['type'] for event in events],
        latencies=[event['latency'] for event in events],
        epochs=[event['epoch'] for event in events] if kind == 'epoched' else None,
    )


@pytest.mark.skipif(not MNE_AVAILABLE, reason='MNE not available')
@pytest.mark.parametrize('kind', ['continuous', 'epoched'])
def test_memory_conversion_matches_mne_file_loaded_by_eeglab(eeglab_matlab_engine, tmp_path, kind):
    obj, path = _mne_object_and_saved_file(kind, tmp_path)
    engine = eeglab_matlab_engine
    folder = tmp_path.as_posix().replace("'", "''")
    engine.eval(f"ML = pop_loadset('{path.name}', '{folder}');", nargout=0)

    def vector(expression):
        return np.array(engine.eval(expression, nargout=1), dtype=np.float64).reshape(-1)

    def empty(field):
        return vector(f"double(cellfun(@isempty, {{ML.chanlocs.{field}}}))")

    _assert_mne_export(
        eeg_mne2eeg(obj),
        kind,
        data=np.array(engine.eval('ML.data', nargout=1)),
        scalars={field: engine.eval(f'ML.{field}', nargout=1) for field in _MNE_SCALARS},
        times=vector('ML.times'),
        labels=engine.eval('strjoin({ML.chanlocs.labels}, char(10))', nargout=1).splitlines(),
        positions={axis: (empty(axis), vector(f'[ML.chanlocs.{axis}]')) for axis in 'XYZ'},
        empty_types=empty('type'),
        event_types=engine.eval('strjoin({ML.event.type}, char(10))', nargout=1).splitlines(),
        latencies=vector('[ML.event.latency]'),
        epochs=vector('[ML.event.epoch]') if kind == 'epoched' else None,
    )


class TestMNEEventsToEEGLABEvents(unittest.TestCase):
    """Test cases for _mne_events_to_eeglab_events function."""

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_mne_events_to_eeglab_events_annotations(self):
        """Test conversion of MNE annotations to EEGLAB events."""
        annotations = mne.Annotations(
            onset=[0.1, 0.5, 1.0], duration=[0.05, 0.05, 0.05], description=['event1', 'event2', 'event3']
        )

        class MockRaw:
            def __init__(self, annotations, sfreq):
                self.annotations = annotations
                self.info = {'sfreq': sfreq}

        raw = MockRaw(annotations, 500.0)

        result = _mne_events_to_eeglab_events(raw)

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 3)

        for event in result:
            self.assertIn('latency', event)
            self.assertIn('type', event)
            self.assertIsInstance(event['latency'], int)
            self.assertIsInstance(event['type'], str)

        # Check latency values (1-based indexing)
        latencies = [event['latency'] for event in result]
        expected_latencies = [int(0.1 * 500) + 1, int(0.5 * 500) + 1, int(1.0 * 500) + 1]
        self.assertEqual(latencies, expected_latencies)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_annotations_with_nonzero_first_samp(self):
        """Annotations on Raw with nonzero first_samp are placed relative to the first imported sample."""
        sfreq = 100.0
        info = mne.create_info(['EEG000'], sfreq, ch_types='eeg')
        raw = mne.io.RawArray(np.zeros((1, 100)), info, first_samp=100, verbose=False)
        raw.set_annotations(mne.Annotations(onset=[0.2], duration=[0.0], description=['stim']))

        with tempfile.TemporaryDirectory() as tmpdir:
            fif_path = Path(tmpdir) / 'nonzero_first_samp_raw.fif'
            raw.save(fif_path, verbose=False)
            loaded = mne.io.read_raw_fif(fif_path, preload=True, verbose=False)

        result = eeg_mne2eeg(loaded)
        self.assertEqual(result['pnts'], 100)
        self.assertEqual(len(result['event']), 1)
        self.assertEqual(result['event'][0]['type'], 'stim')
        self.assertEqual(result['event'][0]['latency'], 21)

        cropped = mne.io.RawArray(np.zeros((1, 500)), info.copy(), verbose=False)
        cropped.set_annotations(mne.Annotations(onset=[2.5], duration=[0.0], description=['stim']))
        cropped.crop(tmin=2.0)

        cropped_result = eeg_mne2eeg(cropped)
        self.assertEqual(len(cropped_result['event']), 1)
        self.assertEqual(cropped_result['event'][0]['latency'], 51)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_mne_events_to_eeglab_events_events_array(self):
        """Test conversion of MNE events array to EEGLAB events."""
        events = np.array(
            [
                [0, 0, 1],  # sample 0, event type 1
                [100, 0, 2],  # sample 100, event type 2
                [200, 0, 1],  # sample 200, event type 1
            ]
        )

        class MockEpochs:
            def __init__(self, events, event_id, sfreq):
                self.events = events
                self.event_id = event_id
                self.info = {'sfreq': sfreq}

        event_id = {'stimulus': 1, 'response': 2}
        epochs = MockEpochs(events, event_id, 500.0)

        result = _mne_events_to_eeglab_events(epochs)

        self.assertIsInstance(result, list)
        self.assertEqual(len(result), 3)

        for event in result:
            self.assertIn('latency', event)
            self.assertIn('type', event)
            self.assertIsInstance(event['latency'], int)
            self.assertIsInstance(event['type'], str)

        # Check latency values (1-based indexing)
        latencies = [event['latency'] for event in result]
        expected_latencies = [1, 101, 201]
        self.assertEqual(latencies, expected_latencies)

        event_types = [event['type'] for event in result]
        expected_types = ['stimulus', 'response', 'stimulus']
        self.assertEqual(event_types, expected_types)


@pytest.mark.skipif(not MNE_AVAILABLE, reason="MNE not available")
def test_mne_without_montage_keeps_empty_coordinates():
    def check_values(value):
        assert value is not None
        if isinstance(value, dict):
            for item in value.values():
                check_values(item)
        elif isinstance(value, (list, tuple)) or (isinstance(value, np.ndarray) and value.dtype == object):
            for item in value:
                check_values(item)

    def check_channels(eeg):
        check_values(eeg["chanlocs"])
        check_values(eeg["chaninfo"])
        for loc in eeg["chanlocs"]:
            for key in "XYZ":
                assert loc[key].size == 0

    raw = mne.io.RawArray(np.zeros((2, 1000)), mne.create_info(["A", "B"], 100.0, "eeg"))
    eeg = eeg_mne2eeg(raw)
    check_channels(eeg)
    eeg = eeg_checkset(eeg)
    check_channels(eeg)
    eeg = eeg_checkchanlocs(eeg)
    check_channels(eeg)
    assert eeg["chaninfo"]["plotrad"].size == eeg["chaninfo"]["shrink"].size == 0


if __name__ == '__main__':
    unittest.main()
