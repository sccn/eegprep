"""
Test suite for eeg_eeg2mne.py - EEGLAB to MNE conversion.

This module tests the eeg_eeg2mne function that converts EEGLAB datasets to MNE objects.
"""

import unittest
import os
import numpy as np
import tempfile
import shutil

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.miscfunc.eeg_eeg2mne import eeg_eeg2mne
from eegprep.functions.popfunc.pop_loadset import pop_loadset

try:
    import mne
    from mne.io.base import BaseRaw

    MNE_AVAILABLE = True
except ImportError:
    MNE_AVAILABLE = False
    BaseRaw = None

try:
    from .fixtures import create_test_eeg
except (ImportError, ValueError):
    from fixtures import create_test_eeg


class TestEEGEEG2MNE(unittest.TestCase):
    """Test cases for eeg_eeg2mne function."""

    def setUp(self):
        """Set up test fixtures."""
        self.test_eeg = create_test_eeg()
        self.temp_dir = tempfile.mkdtemp()

    def tearDown(self):
        """Clean up test fixtures."""
        if os.path.exists(self.temp_dir):
            shutil.rmtree(self.temp_dir)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_eeg2mne_continuous_data(self):
        """Test conversion of continuous EEG data."""
        continuous_eeg = self.test_eeg.copy()
        continuous_eeg['data'] = np.random.randn(32, 1000)
        continuous_eeg['trials'] = 1

        result = eeg_eeg2mne(continuous_eeg)

        # Check that result is an MNE Raw object (RawEEGLAB is a subclass of BaseRaw)
        self.assertIsInstance(result, BaseRaw)

        self.assertEqual(result.info['nchan'], continuous_eeg['nbchan'])
        self.assertEqual(result.n_times, continuous_eeg['pnts'])

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_eeg2mne_epoched_data(self):
        """Test conversion of epoched EEG data."""
        epoched_eeg = create_test_eeg(n_channels=32, n_samples=100, n_trials=10)
        epoched_eeg['data'] = np.arange(32 * 100 * 10).reshape(32, 100, 10) * 0.25

        result = eeg_eeg2mne(epoched_eeg)

        self.assertIsInstance(result, mne.BaseEpochs)
        self.assertEqual(result.info['nchan'], epoched_eeg['nbchan'])
        self.assertEqual(len(result.times), epoched_eeg['pnts'])
        self.assertEqual(len(result), epoched_eeg['trials'])
        # MNE uses (epochs, channels, samples) and volts rather than microvolts.
        np.testing.assert_array_equal(result.get_data(), epoched_eeg['data'].transpose(2, 0, 1) * 1e-6)

    @unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
    def test_eeg_eeg2mne_ignores_saveversion6_preference(self):
        """Convert continuous and epoched sample datasets when option_saveversion6 is 0."""
        sample_dir = os.path.join(os.path.dirname(__file__), '../sample_data')
        continuous = pop_loadset(os.path.join(sample_dir, 'eeglab_data.set'))
        epoched = pop_loadset(os.path.join(sample_dir, 'eeglab_data_epochs_ica.set'))

        previous = EEG_OPTIONS['option_saveversion6']
        try:
            EEG_OPTIONS['option_saveversion6'] = 0
            raw = eeg_eeg2mne(continuous)
            epochs = eeg_eeg2mne(epoched)
        finally:
            EEG_OPTIONS['option_saveversion6'] = previous

        self.assertIsInstance(raw, BaseRaw)
        self.assertEqual(raw.info['nchan'], continuous['nbchan'])
        self.assertEqual(raw.n_times, continuous['pnts'])
        self.assertIsInstance(epochs, mne.BaseEpochs)
        self.assertEqual(epochs.info['nchan'], epoched['nbchan'])
        self.assertEqual(len(epochs.times), epoched['pnts'])
        self.assertEqual(len(epochs), epoched['trials'])


if __name__ == '__main__':
    unittest.main()
