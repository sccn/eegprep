import logging
import os
import unittest

if os.getenv('EEGPREP_SKIP_MATLAB') == '1':
    raise unittest.SkipTest("MATLAB not available")
from copy import deepcopy

import numpy as np
import pytest

from eegprep import (
    clean_artifacts,
    clean_asr,
    clean_channels,
    clean_channels_nolocs,
    clean_drifts,
    clean_flatlines,
    clean_windows,
    pop_loadset,
)
from eegprep.functions.adminfunc import eeglabcompat
from eegprep.functions.popfunc.eeg_findboundaries import eeg_findboundaries
from eegprep.utils.testing import DebuggableTestCase, compare_eeg, is_debug
from tests.fixtures import create_test_eeg, matlab_engine_available

logger = logging.getLogger(__name__)

# where the test resources
web_root = 'https://sccntestdatasets.s3.us-east-2.amazonaws.com/'
local_url = os.path.join(os.path.dirname(__file__), '../sample_data/')


def ensure_file(fname: str) -> str:
    """Download a file if it does not exist and return the local path."""
    full_url = f"{web_root}{fname}"
    local_file = os.path.abspath(f"{local_url}{fname}")
    if not os.path.exists(local_file):
        from urllib.request import urlretrieve

        urlretrieve(full_url, local_file)
    return local_file


class TestCleanFlatlines(unittest.TestCase):
    def setUp(self):
        # download file
        self.EEG = pop_loadset(ensure_file('FlankerTest.set'))
        self.EEG['data'][5, 1000:2000] = 3.5  # this should trigger
        self.EEG['data'][7, 2000:2100] = 4.5  # this should not (too short)
        self.EEG['data'][9, 3000:4000] = 5.5  # should trigger too
        self.EEG['data'][15, 5000:10000] = np.random.randn(5000) * 1e-10  # should not trigger (too large amplitude)
        self.expected = self.EEG['data'][~np.isin(np.arange(self.EEG['nbchan']), [5, 9]), :]

    def test_clean_flatlines(self):
        cleaned_EEG = clean_flatlines(deepcopy(self.EEG), 3.5)
        np.testing.assert_almost_equal(cleaned_EEG['data'], self.expected, err_msg='clean_flatlines() test failed')


@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestUtilFuncs(DebuggableTestCase):
    def setUp(self):
        self.eeglab = eeglabcompat.get_eeglab('MAT')

    def test_design_kaiser(self):
        from eegprep.plugins.firfilt.design import design_kaiser

        observed = design_kaiser(0.06, 0.08, 75, True)
        expected = np.asarray(self.eeglab.design_kaiser(0.06, 0.08, 75.0, True))
        np.testing.assert_almost_equal(observed.flatten(), expected.flatten(), err_msg='design_kaiser() test failed')

    def test_design_fir_default_wnd(self):
        from eegprep.plugins.firfilt.design import design_fir

        observed = design_fir(234, [0.0, 0.06, 0.08, 1.0], [0, 0, 1, 1])
        expected = np.asarray(
            self.eeglab.design_fir(234.0, np.asarray([0.0, 0.06, 0.08, 1.0]), np.asarray([0.0, 0.0, 1.0, 1.0]))
        )
        np.testing.assert_almost_equal(
            observed.flatten(), expected.flatten(), err_msg='test_design_fir_default_wnd() test failed'
        )

    def test_design_fir_custom_wnd(self):
        from eegprep.plugins.firfilt.design import design_fir, design_kaiser

        wnd = design_kaiser(0.06, 0.08, 75.0, True)
        observed = design_fir(234, [0.0, 0.06, 0.08, 1.0], [0, 0, 1.0, 1.0], w=wnd)
        expected = np.asarray(
            self.eeglab.design_fir(
                234.0, np.asarray([0.0, 0.06, 0.08, 1.0]), np.asarray([0, 0, 1.0, 1.0]), np.asarray([]), wnd
            )
        )
        np.testing.assert_almost_equal(
            observed.flatten(), expected.flatten(), err_msg='test_design_fir_custom_wnd() test failed'
        )

    def test_block_geometric_median(self):
        from eegprep.plugins.clean_rawdata.private.stats import block_geometric_median

        np.random.seed(42)
        df = 3  # degrees of freedom for t-distribution
        center = np.arange(1, 33)  # non-zero centroid vector
        # random noise transform
        R = np.random.randn(32, 32)
        noise = np.random.standard_t(df, size=(5007, 32))
        X = noise.dot(R) + center
        observed = block_geometric_median(X, 10)
        expected = np.asarray(self.eeglab.block_geometric_median(X, 10.0))
        np.testing.assert_almost_equal(
            observed.flatten(), expected.flatten(), err_msg='block_geometric_median() test failed'
        )

    def test_fit_eeg_distribution(self):
        from eegprep.plugins.clean_rawdata.private.stats import fit_eeg_distribution
        from scipy.stats import genextreme

        x = genextreme.rvs(0.1, size=5007)
        observed = fit_eeg_distribution(x)
        expected = self.eeglab.fit_eeg_distribution(x, nargout=4)
        self.assertEqual(len(expected), 4)
        for name, got, want in zip(('mu', 'sigma', 'alpha', 'beta'), observed, expected):
            np.testing.assert_almost_equal(got, want, err_msg=f'fit_eeg_distribution() {name} test failed')


class TestCleanDrifts(DebuggableTestCase):
    def setUp(self):
        self.EEG = pop_loadset(ensure_file('FlankerTest.set'))

    def test_clean_drifts(self):
        eeglab = eeglabcompat.get_eeglab('MAT')

        # compare vs MATLAB
        expected = eeglab.clean_drifts(self.EEG, [3, 4], 75)
        cleaned1 = clean_drifts(deepcopy(self.EEG), [3, 4], 75, method='fir')
        compare_eeg(cleaned1['data'], expected['data'], err_msg='clean_drifts() failed')

        # compare FFT vs FIR
        cleaned2 = clean_drifts(deepcopy(self.EEG), [3, 4], 75, method='fft')
        compare_eeg(cleaned1['data'], cleaned2['data'], err_msg='clean_drifts() FFT mode test failed', atol=2e-7)


class TestCleanChannels(DebuggableTestCase):
    def setUp(self):
        self.EEG = pop_loadset(ensure_file('EmotionValence.set'))

    def test_clean_channels_nolocs(self):
        eeglab = eeglabcompat.get_eeglab('MAT')
        cleaned, _ = clean_channels_nolocs(deepcopy(self.EEG), 0.9)
        expected = eeglab.clean_channels_nolocs(self.EEG, 0.9)
        compare_eeg(cleaned['data'], expected['data'], err_msg='clean_channels_nolocs() failed')

    def test_clean_channels_locs(self):
        cleaned = clean_channels(deepcopy(self.EEG), 0.9)
        eeglab = eeglabcompat.get_eeglab('MAT')
        expected = eeglab.clean_channels(self.EEG, 0.9)
        compare_eeg(cleaned['data'], expected['data'], err_msg='clean_channels() failed')


class TestCleanASR(DebuggableTestCase):
    def setUp(self):
        self.EEG = pop_loadset(ensure_file('EmotionValence.set'))

    def test_clean_asr_nowindow(self):
        cleaned = clean_asr(deepcopy(self.EEG), ref_maxbadchannels='off')
        eeglab = eeglabcompat.get_eeglab('MAT')
        expected = eeglab.clean_asr(self.EEG, [], [], [], [], 'off')
        compare_eeg(
            cleaned['data'],
            expected['data'],
            atol=0,
            rtol=1e-6,  # because of eigh() precision differences
            err_msg='clean_asr() failed vs MATLAB',
        )


@unittest.skipUnless(matlab_engine_available(), 'MATLAB engine not available or skipped')
class TestRiemannianASRMatlab(DebuggableTestCase):
    """MATLAB reference for clean_asr(..., useriemannian=True).

    The batch engine receives a double-precision struct. The .set round-trip
    stores this burst in single precision and disagrees by about 2e-6.
    """

    def test_clean_asr_riemannian_matches_matlab(self):
        eeg = create_test_eeg(n_channels=6, n_samples=1536, srate=128.0)
        time = np.arange(eeg['pnts']) / eeg['srate']
        rng = np.random.default_rng(443)
        data = np.vstack([(1.0 + 0.04 * channel) * np.sin(2 * np.pi * 8 * time) for channel in range(eeg['nbchan'])])
        data += 0.05 * rng.standard_normal(data.shape)
        data[:, 600:760] += 25.0
        eeg['data'] = data

        cleaned = clean_asr(deepcopy(eeg), cutoff=5, ref_maxbadchannels='off', useriemannian=True, maxmem=64)
        engine = eeglabcompat.get_eeglab('MAT', auto_file_roundtrip=False)
        signal = {
            'data': data,
            'srate': float(eeg['srate']),
            'nbchan': float(eeg['nbchan']),
            'pnts': float(eeg['pnts']),
            'trials': 1.0,
            'xmin': 0.0,
        }
        expected = engine.clean_asr(signal, 5.0, None, None, None, 'off', None, None, False, True, 64.0)
        matlab_data = np.asarray(expected['data'], dtype=float)
        python_data = np.asarray(cleaned['data'], dtype=float)
        abs_gap = np.abs(python_data - matlab_data)
        denominator = np.abs(matlab_data)
        rel_gap = np.divide(abs_gap, denominator, out=np.zeros_like(abs_gap), where=denominator > 0)
        rel_gap = np.where((denominator == 0) & (abs_gap > 0), np.inf, rel_gap)
        worst = np.unravel_index(int(np.argmax(rel_gap)), rel_gap.shape)
        compare_eeg(
            python_data,
            matlab_data,
            atol=0,
            rtol=1e-8,
            use_32_bit=False,
            err_msg=(
                'Riemannian clean_asr() failed vs MATLAB '
                f'max_rel={float(np.max(rel_gap)):.6e} max_abs={float(np.max(abs_gap)):.6e} at index {worst}'
            ),
        )


class TestCleanWindows(DebuggableTestCase):
    def setUp(self):
        self.EEG = pop_loadset(ensure_file('EmotionValence.set'))

        # Inject synthetic high‑amplitude artefacts so that clean_windows()
        # has something to remove. We draw 20 random stretches (200‑2000
        # samples) and corrupt a random subset of channels in each stretch
        # by adding scaled Gaussian noise.
        rng = np.random.default_rng(seed=42)  # deterministic for the test

        n_stretches = 20
        n_chans = self.EEG['nbchan']
        n_samp = self.EEG['pnts']

        for _ in range(n_stretches):
            # Random stretch length between 200 and 2000 samples (inclusive)
            stretch_len = int(rng.integers(200, 2001))

            # Random start index ensuring we stay within bounds
            start = int(rng.integers(0, max(1, n_samp - stretch_len)))
            stop = start + stretch_len

            # Random number of channels (at least 1, at most all channels)
            n_corrupt = int(rng.integers(1, n_chans + 1))
            chan_idx = rng.choice(n_chans, size=n_corrupt, replace=False)

            # Local scale (robust): std of the windowed data
            window_data = self.EEG['data'][chan_idx, start:stop]
            local_std = float(np.std(window_data, ddof=0))
            if local_std == 0:
                local_std = 1.0  # avoid degenerate case

            # Heavy‑tailed positive scale factor (Gamma with mean ≈3)
            scale_factor = float(rng.gamma(shape=2.0, scale=1.5))

            noise = rng.standard_normal(size=(n_corrupt, stretch_len)) * local_std * scale_factor
            self.EEG['data'][chan_idx, start:stop] += noise

    def test_clean_windows(self):
        cleaned, _ = clean_windows(deepcopy(self.EEG))
        eeglab = eeglabcompat.get_eeglab('MAT')
        expected = eeglab.clean_windows(self.EEG)
        compare_eeg(cleaned['data'], expected['data'], err_msg='clean_windows() failed vs MATLAB')


#                               clean_artifacts


@pytest.mark.parametrize("option, rejection", [("Channels_ignore", "off"), ("Channels", "off"), ("Channels", "on")])
def test_clean_artifacts_restores_excluded_channels(option, rejection):
    eeg = pop_loadset(ensure_file("eeglab_data.set"))
    labels = [loc["labels"] for loc in eeg["chanlocs"]]
    selection = ["P3", "EOG1"] if option == "Channels_ignore" else labels[:20]
    excluded = [label in selection if option == "Channels_ignore" else label not in selection for label in labels]
    options = {option: selection, "ChannelCriterion": "off", "LineNoiseCriterion": "off", "BurstRejection": rejection}
    cleaned, *_ = clean_artifacts(eeg, **options)
    expected = eeglabcompat.get_eeglab("MAT").clean_artifacts(eeg, **options)

    assert cleaned["nbchan"] == expected["nbchan"] == len(labels)
    assert cleaned["pnts"] == expected["pnts"]
    assert [loc["labels"] for loc in cleaned["chanlocs"]] == [loc["labels"] for loc in expected["chanlocs"]] == labels
    np.testing.assert_array_equal(
        [event["latency"] for event in cleaned["event"]], [event["latency"] for event in expected["event"]]
    )
    boundaries = eeg_findboundaries(EEG=expected)
    assert eeg_findboundaries(EEG=cleaned) == boundaries
    np.testing.assert_array_equal(
        [cleaned["event"][i]["duration"] for i in boundaries], [expected["event"][i]["duration"] for i in boundaries]
    )
    np.testing.assert_array_equal(cleaned["data"][excluded], expected["data"][excluded])
    np.testing.assert_allclose(cleaned["data"], expected["data"], rtol=0, atol=2e-5)


@pytest.mark.parametrize("noisy_row", [9, 10])
def test_clean_artifacts_rejects_repeated_label(noisy_row):
    eeg = pop_loadset(ensure_file("eeglab_data.set"))
    eeg["chanlocs"][10]["labels"] = eeg["chanlocs"][9]["labels"]
    eeg["data"][noisy_row] = np.random.default_rng(1).normal(0, 50, eeg["pnts"])
    options = dict(Channels_ignore=["EOG1"], BurstCriterion="off", WindowCriterion="off")
    cleaned, *_ = clean_artifacts(eeg, **options)
    expected = eeglabcompat.get_eeglab("MAT").clean_artifacts(eeg, **options)

    assert [loc["labels"] for loc in cleaned["chanlocs"]] == [loc["labels"] for loc in expected["chanlocs"]]
    np.testing.assert_allclose(cleaned["data"], expected["data"], rtol=0, atol=2e-5)


class TestCleanArtifacts(DebuggableTestCase):
    def setUp(self):
        # Use the same dataset as other heavy‑duty tests
        self.EEG = pop_loadset(ensure_file('EmotionValence.set'))

    def test_clean_artifacts_defaults(self):
        """Compare Python clean_artifacts against MATLAB implementation (default params)."""
        # --- Python version ---
        eeg = deepcopy(self.EEG)
        eeg['data'] = np.asarray(eeg['data'], dtype=np.float64)
        cleaned_py, _, _, _ = clean_artifacts(deepcopy(eeg))

        # --- MATLAB reference ---
        eeglab = eeglabcompat.get_eeglab('MAT')
        expected_mat = eeglab.clean_artifacts(eeg)

        compare_eeg(
            cleaned_py['data'],
            expected_mat['data'],
            rtol=0,
            # Proposed for Arno approval (#1209): clean_channels.m:149 stores
            # single via pop_select before ASR runs (max diff 3.46e-3 uV until #1182).
            atol=5e-3,
            err_msg='clean_artifacts() failed vs MATLAB',
        )


class TestCleanArtifactsAdvanced(DebuggableTestCase):
    def setUp(self):
        # Use the same dataset as other heavy‑duty tests
        self.EEG = pop_loadset(ensure_file('eeglab_data_with_ica_tmp.set'))

    def test_clean_artifacts_alt_defaults(self):
        """Compare Python clean_artifacts against MATLAB implementation (alt parameters)."""
        kwargs = dict(
            FlatlineCriterion=5,
            ChannelCriterion=0.87,
            LineNoiseCriterion=4,
            Highpass=[0.25, 0.75],
            BurstCriterion=20,
            WindowCriterion=0.25,
            WindowCriterionTolerances=[float('-inf'), 7],
        )

        # --- Python version ---
        cleaned_py, _, _, _ = clean_artifacts(deepcopy(self.EEG), **kwargs)

        # --- MATLAB reference ---
        eeglab = eeglabcompat.get_eeglab('MAT')
        expected_mat = eeglab.clean_artifacts(self.EEG, **kwargs)

        compare_eeg(
            cleaned_py['data'],
            expected_mat['data'],
            rtol=0,
            atol=2e-5,  # limit to 2e-5 uV due to solver and floating point differences
            err_msg='clean_artifacts() failed vs MATLAB',
        )


if __name__ == "__main__":
    # run TestCleanDrifts only
    if is_debug():
        # put the test here that you want to run in the debugger
        TestCleanASR.debugTestCase()
    else:
        unittest.main()
