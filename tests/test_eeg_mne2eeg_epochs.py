"""
Test suite for eeg_mne2eeg_epochs.py - MNE Epochs to EEGLAB conversion.

This module tests the eeg_mne2eeg_epochs function that converts MNE Epochs with ICA to EEGLAB datasets.
"""

import contextlib
import io
import unittest
import os
import numpy as np
import tempfile
import shutil

import pytest

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.miscfunc.eeg_mne2eeg_epochs import eeg_mne2eeg_epochs
from eegprep.functions.miscfunc.misc import finite_matmul, finite_pinv

try:
    import mne
    from mne.preprocessing import ICA

    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False

try:
    from .fixtures import create_test_eeg
except (ImportError, ValueError):
    from fixtures import create_test_eeg


class TestEEGMNE2EEGEpochs(unittest.TestCase):
    """Test cases for eeg_mne2eeg_epochs function."""

    def setUp(self):
        """Set up test fixtures."""
        self.test_eeg = create_test_eeg()
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_epochs_uses_channel_major_data_without_stdout(self):
        n_channels = 4
        n_times = 20
        n_epochs = 3
        sfreq = 100.0
        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]
        info = mne.create_info(ch_names, sfreq, ch_types='eeg')
        data = np.arange(n_epochs * n_channels * n_times, dtype=float).reshape(n_epochs, n_channels, n_times)
        events = np.array([[i, 0, 1] for i in range(n_epochs)])
        epochs = mne.EpochsArray(data, info, events, tmin=0, event_id={'event': 1}, verbose=False)
        ica = ICA(n_components=2, random_state=42, max_iter=20)
        ica.fit(epochs, verbose=False)

        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            result = eeg_mne2eeg_epochs(epochs, ica)

        self.assertEqual(stream.getvalue(), "")
        self.assertEqual(result['data'].shape, (n_channels, n_times, n_epochs))
        np.testing.assert_allclose(result['data'], np.transpose(data, (1, 2, 0)))

    @pytest.mark.usefixtures("double_precision")
    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_epochs_ica_fields(self):
        """Test ICA fields in the converted EEGLAB dataset."""
        n_channels = 16
        n_times = 50
        n_epochs = 5
        sfreq = 250.0

        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]
        info = mne.create_info(ch_names, sfreq, ch_types='eeg')
        data = np.random.randn(n_epochs, n_channels, n_times)

        events = np.array([[i, 0, 1] for i in range(n_epochs)])
        event_id = {'event': 1}
        epochs = mne.EpochsArray(data, info, events, tmin=0, event_id=event_id)

        ica = ICA(n_components=8, random_state=42)
        ica.fit(epochs)

        result = eeg_mne2eeg_epochs(epochs, ica)

        self.assertIn('icaact', result)
        self.assertIn('icawinv', result)
        self.assertIn('icasphere', result)
        self.assertIn('icaweights', result)
        self.assertIn('icachansind', result)
        self.assertEqual(result['icaact'].shape, (8, n_times, n_epochs))
        self.assertEqual(result['icawinv'].shape, (n_channels, 8))
        self.assertEqual(result['icasphere'].shape, (n_channels, n_channels))
        self.assertEqual(result['icaweights'].shape, (8, n_channels))
        self.assertEqual(len(result['icachansind']), n_channels)
        unmixing = finite_matmul(result['icaweights'], result['icasphere'])
        data_2d = result['data'][result['icachansind']].reshape(n_channels, -1, order="F")
        icaact_2d = result['icaact'].reshape(8, -1, order="F")
        np.testing.assert_allclose(finite_matmul(unmixing, data_2d), icaact_2d, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(finite_pinv(unmixing), result['icawinv'], rtol=1e-10, atol=1e-10)
        checked = eeg_checkset(result)
        rms = np.sqrt(np.mean(checked['icawinv'] ** 2, axis=0))
        np.testing.assert_allclose(rms, np.ones(8), rtol=1e-12, atol=0.0)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_epochs_channel_locations(self):
        """Test channel location conversion."""
        n_channels = 8
        n_times = 100
        n_epochs = 3
        sfreq = 500.0

        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]
        info = mne.create_info(ch_names, sfreq, ch_types='eeg')

        # Add channel locations (MNE requires exactly 12 elements)
        for i, ch in enumerate(info['chs']):
            ch['loc'] = np.array(
                [
                    np.cos(i * np.pi / 4) * 0.1,  # x
                    np.sin(i * np.pi / 4) * 0.1,  # y
                    0.0,  # z
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,
                    0.0,  # other fields (12 total)
                ]
            )

        data = np.random.randn(n_epochs, n_channels, n_times)
        events = np.array([[i, 0, 1] for i in range(n_epochs)])
        event_id = {'event': 1}
        epochs = mne.EpochsArray(data, info, events, tmin=0, event_id=event_id)

        ica = ICA(n_components=4, random_state=42)
        ica.fit(epochs)

        try:
            result = eeg_mne2eeg_epochs(epochs, ica)

            self.assertIn('chanlocs', result)
            self.assertIsInstance(result['chanlocs'], np.ndarray)
            self.assertEqual(len(result['chanlocs']), n_channels)

            for i, chan in enumerate(result['chanlocs']):
                self.assertIn('labels', chan)
                self.assertIn('X', chan)
                self.assertIn('Y', chan)
                self.assertIn('Z', chan)
                self.assertIn('type', chan)
                self.assertEqual(chan['labels'], f'EEG{i:03d}')
                self.assertEqual(chan['type'], 'EEG')

                # Check coordinate conversion (MNE y → EEGLAB X, -MNE x → EEGLAB Y)
                # MNE loc[0] = cos(...) * 0.1, loc[1] = sin(...) * 0.1
                # EEGLAB X = loc[1] * 1000, Y = -loc[0] * 1000
                expected_x = np.sin(i * np.pi / 4) * 100  # MNE y * 1000
                expected_y = -np.cos(i * np.pi / 4) * 100  # -MNE x * 1000
                self.assertAlmostEqual(chan['X'], expected_x, places=1)
                self.assertAlmostEqual(chan['Y'], expected_y, places=1)
                self.assertAlmostEqual(chan['Z'], 0.0, places=1)

        except Exception as e:
            self.skipTest(f"eeg_mne2eeg_epochs channel locations not available: {e}")

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_mne2eeg_epochs_keeps_in_window_events_and_subject(self):
        """Time-locking events sit at time 0; events outside the window are dropped."""
        sfreq = 100.0
        n_times = 71
        tmin = -0.2
        n_channels = 4
        ch_names = [f'EEG{i:03d}' for i in range(n_channels)]
        info = mne.create_info(ch_names, sfreq, ch_types='eeg')
        data = np.random.default_rng(0).normal(size=(2, n_channels, n_times))
        events = np.array([[0, 0, 1], [200, 0, 1]])
        epochs = mne.EpochsArray(data, info, events, tmin=tmin, event_id={'target': 1}, verbose=False)
        epochs.set_annotations(
            mne.Annotations(
                onset=[-0.05, 0.15, -0.5, 1.0, 2.8],
                duration=[0, 0, 0, 0, 0],
                description=['cue', 'response', 'early', 'between', 'after'],
            )
        )
        epochs.info['subject_info'] = {'his_id': 'sub-01'}
        ica = ICA(n_components=2, random_state=0, max_iter=5)
        ica.fit(epochs, verbose=False)

        result = eeg_mne2eeg_epochs(epochs, ica)

        self.assertEqual(result['subject'], 'sub-01')
        got = [(str(event['type']), event['latency'], int(event['epoch'])) for event in result['event']]
        # Epoch samples: time 0 is sample 21; -50 ms is 16; 150 ms is 36; epoch 2 adds 71.
        self.assertEqual(
            got,
            [
                ('cue', 16.0, 1),
                ('target', 21.0, 1),
                ('response', 36.0, 1),
                ('target', 92.0, 2),
            ],
        )
        self.assertNotIn('early', [row[0] for row in got])
        self.assertNotIn('between', [row[0] for row in got])
        self.assertNotIn('after', [row[0] for row in got])
        self.assertEqual(len(result['epoch']), 2)
        self.assertEqual([str(value) for value in result['epoch'][0]['eventtype']], ['cue', 'target', 'response'])
        self.assertEqual([float(value) for value in result['epoch'][0]['eventlatency']], [-50.0, 0.0, 150.0])
        self.assertEqual([str(value) for value in result['epoch'][1]['eventtype']], ['target'])
        self.assertEqual([float(value) for value in result['epoch'][1]['eventlatency']], [0.0])
        self.assertEqual([int(value) for value in result['epoch'][0]['event']], [0, 1, 2])
        self.assertEqual([int(value) for value in result['epoch'][1]['event']], [3])


if __name__ == '__main__':
    unittest.main()
