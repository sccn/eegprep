"""
Test suite for eeg_eeg2mne.py - EEGLAB to MNE conversion.

This module tests the eeg_eeg2mne function that converts EEGLAB datasets to MNE objects.
"""

import cProfile
from pathlib import Path
import unittest
import warnings
import os
import numpy as np
import tempfile
import shutil

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.miscfunc.eeg_eeg2mne import eeg_eeg2mne
from eegprep.functions.miscfunc.eeg_mne2eeg import eeg_mne2eeg
from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_saveset import pop_saveset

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


SAMPLES = Path(__file__).resolve().parents[1] / 'sample_data'


def _assert_same_recording(actual, expected):
    np.testing.assert_array_equal(actual.get_data(), expected.get_data())
    assert actual.ch_names == expected.ch_names
    assert actual.get_channel_types() == expected.get_channel_types()
    np.testing.assert_array_equal(
        [ch['loc'][:3] for ch in actual.info['chs']], [ch['loc'][:3] for ch in expected.info['chs']]
    )
    np.testing.assert_array_equal(actual.times, expected.times)


@unittest.skipUnless(MNE_AVAILABLE, "MNE not available")
class TestInMemoryConversion(unittest.TestCase):
    def test_continuous_matches_saved_set(self):
        eeg = pop_loadset(SAMPLES / 'eeglab_data.set')
        raw = eeg_eeg2mne(eeg)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'saved.set'
            pop_saveset(eeg, str(path))
            expected = mne.io.read_raw_eeglab(path, preload=True)
            _assert_same_recording(raw, expected)
            self.assertEqual(len(raw.annotations), 154)
            self.assertEqual(list(raw.annotations.description), list(expected.annotations.description))
            np.testing.assert_array_equal(raw.annotations.onset, expected.annotations.onset)
            np.testing.assert_array_equal(raw.annotations.duration, expected.annotations.duration)

    def test_checked_nan_epoch_uses_latency_on_export(self):
        eeg = eeg_emptyset()
        eeg.update(nbchan=1, srate=100, pnts=100, trials=3, xmin=0, xmax=0.99, data=np.zeros((1, 100, 3)))
        eeg['event'] = [
            {'type': 'X', 'latency': latency, 'epoch': epoch, 'duration': 0}
            for latency, epoch in [(1, 1), (51, np.nan), (101, 2), (201, 3)]
        ]
        checked = eeg_checkset(eeg, 'eventconsistency')

        restored = eeg_mne2eeg(eeg_eeg2mne(checked))

        pairs = [(e['latency'], e['epoch']) for e in restored['event']]
        self.assertEqual(pairs, [(1, 1), (51, 1), (101, 2), (201, 3)])
        self.assertTrue(np.isnan(checked['event'][-1]['epoch']))

    def test_epochs_match_saved_set(self):
        eeg = pop_loadset(SAMPLES / 'eeglab_data_epochs_ica.set')
        epochs = eeg_eeg2mne(eeg)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'saved.set'
            pop_saveset(eeg, str(path))
            expected = mne.read_epochs_eeglab(path)
            _assert_same_recording(epochs, expected)

            # MNE joins each epoch's event types and keeps only the first event sample.
            names = {code: name for name, code in expected.event_id.items()}
            groups = [[] for _ in range(len(epochs))]
            for annotation in epochs.annotations:
                groups[int(annotation['extras']['epoch']) - 1].append(annotation)
            self.assertEqual(
                [[str(a['description']) for a in group] for group in groups],
                [names[code].split('/') for code in expected.events[:, 2]],
            )
            first = [(min(a['onset'] for a in group) - epochs.tmin) * epochs.info['sfreq'] for group in groups]
            np.testing.assert_allclose(first, expected.events[:, 0], rtol=0, atol=1e-6)

    def test_no_file_bridge_or_path_mutation(self):
        eeg = pop_loadset(SAMPLES / 'eeglab_data.set')
        paths = {key: eeg[key] for key in ('filename', 'filepath', 'datfile', 'saved')}
        with cProfile.Profile() as profile:
            restored = eeg_mne2eeg(eeg_eeg2mne(eeg))
        calls = {entry.code for entry in profile.getstats()}
        for function in (pop_saveset, pop_loadset, tempfile.TemporaryDirectory.__init__):
            self.assertFalse(function.__code__ in calls, function.__name__)
        self.assertEqual(paths, {key: eeg[key] for key in paths})
        self.assertEqual([restored[key] for key in paths], ['', '', '', 'no'])

    def test_unloaded_recording(self):
        filename = SAMPLES / 'eeglab_data.set'
        eeg = pop_loadset(filename, loadmode='info')
        source = eeg['data']
        raw, ica = eeg_eeg2mne(eeg, return_ica=True)
        self.assertIsNone(ica)
        self.assertEqual(eeg['data'], source)
        np.testing.assert_array_equal(raw.get_data(), pop_loadset(filename)['data'].astype(float) * 1e-6)

    def test_types_units_and_head_coordinates(self):
        eeg = pop_loadset(SAMPLES / 'eeglab_data.set')
        types = ['EEG', 'HEOG', 'VEOG', 'EKG', 'TRIG', 'STIM', 'MISC', 'NIRS', 'unknown']
        for loc, kind in zip(eeg['chanlocs'], types):
            loc['type'] = kind
        eeg['chaninfo'] = dict(
            nosedir='+Y',
            nodatchans=[
                dict(labels='Nz', X=0, Y=0.9, Z=0),
                dict(labels='LPA', X=-0.8, Y=0, Z=0),
                dict(labels='RPA', X=0.8, Y=0, Z=0),
            ],
        )
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            raw = eeg_eeg2mne(eeg)
            restored = eeg_mne2eeg(raw)
        self.assertEqual(
            raw.get_channel_types()[:9],
            ['eeg', 'eog', 'eog', 'ecg', 'stim', 'stim', 'misc', 'fnirs_cw_amplitude', 'misc'],
        )
        np.testing.assert_array_equal(raw.get_data()[:4], eeg['data'][:4].astype(float) * 1e-6)
        np.testing.assert_array_equal(raw.get_data()[4:9], eeg['data'][4:9])
        self.assertEqual([loc['type'] for loc in restored['chanlocs'][:9]], types)
        x, y, z = [eeg['chanlocs'][1][key] for key in 'XYZ']
        np.testing.assert_allclose(raw.info['chs'][1]['loc'][:3], np.array([x, y, z]) * 0.1)
        np.testing.assert_allclose([restored['chanlocs'][1][key] for key in 'XYZ'], np.array([y, -x, z]) * 0.1)
        fids = {loc['labels']: [loc[key] for key in 'XYZ'] for loc in restored['chaninfo']['nodatchans']}
        np.testing.assert_allclose([fids['Nz'], fids['LPA'], fids['RPA']], [[0.09, 0, 0], [0, 0.08, 0], [0, -0.08, 0]])

    def test_reference_channel_uses_recorded_channel_frame(self):
        eeg = pop_reref(pop_loadset(SAMPLES / 'eeglab_data_epochs_ica.set'), 3)
        eeg['chaninfo']['nosedir'] = '+Y'
        original = eeg['chaninfo']['nodatchans'][0]
        x, y, z = (original[key] for key in 'XYZ')
        restored = eeg_mne2eeg(eeg_eeg2mne(eeg))
        ref = restored['chaninfo']['nodatchans'][0]
        self.assertEqual((ref['labels'], ref['ref']), ('F3', 'F3'))
        np.testing.assert_allclose([ref[key] for key in 'XYZ'], np.array([y, -x, z]) / 1000)
        self.assertAlmostEqual(ref['sph_radius'], restored['chanlocs'][0]['sph_radius'])
        self.assertAlmostEqual(ref['sph_theta'], original['sph_theta'] - 90)
        self.assertAlmostEqual(ref['theta'], original['theta'] + 90)
        self.assertEqual(original['sph_radius'], 85.0)

    def test_reference_only_distance_scale(self):
        eeg = pop_loadset(SAMPLES / 'eeglab_data.set')
        eeg['chanlocs'] = [dict(labels=loc['labels']) for loc in eeg['chanlocs']]
        missing = dict(labels='unused', X=0, Y=0, Z=0)
        eeg['chaninfo'] = dict(nosedir='-Y', nodatchans=[dict(labels='REF', X=8, Y=2, Z=1), missing])
        restored = eeg_mne2eeg(eeg_eeg2mne(eeg))
        ref, unused = restored['chaninfo']['nodatchans']
        np.testing.assert_allclose([ref[key] for key in 'XYZ'], [-0.02, 0.08, 0.01])
        self.assertEqual(unused, missing)

    def test_ica_matches_mne_reader(self):
        filename = SAMPLES / 'eeglab_data_epochs_ica.set'
        epochs, ica = eeg_eeg2mne(pop_loadset(filename), return_ica=True)
        with np.errstate(all='ignore'):
            reference = mne.preprocessing.read_ica_eeglab(filename)
            expected = reference.get_sources(epochs).get_data()
            actual = ica.get_sources(epochs).get_data()
        self.assertEqual(ica.ch_names, reference.ch_names)
        np.testing.assert_allclose(actual, expected, atol=1e-15)
        np.testing.assert_allclose(
            finite_matmul(ica.unmixing_matrix_, ica.pca_components_),
            finite_matmul(reference.unmixing_matrix_, reference.pca_components_),
            atol=1e-12,
        )


if __name__ == '__main__':
    unittest.main()
