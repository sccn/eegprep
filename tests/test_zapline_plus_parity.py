"""Zapline-plus parity with the MATLAB plugin, from stored MATLAB outputs.

The MATLAB outputs are produced by ``tools/zapline_plus/zapline_plus_reference.m``
(see ``tools/zapline_plus/parity_cases.py``); each case is skipped until its
``<case>_matlab.mat`` exists under ``tests/parity_expected/zapline_plus``.

Tolerances:
- Fixed chunks and given frequencies (no dependence on MATLAB's ``bandpass``):
  same frequencies, removed components and individual peaks; scores to 1e-6
  relative; cleaned data to 1e-6 of the raw data's peak amplitude.
- Adaptive chunks or detected frequencies: frequencies within one spectral
  bin, and power at each noise frequency after cleaning within 1 dB.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.io import loadmat
from scipy.signal import welch

from eegprep import clean_data_with_zapline_plus
from tools.zapline_plus.parity_cases import CASES, DEFAULT_FOLDER, STRICT_CASES, case_input

pytestmark = pytest.mark.parity


def _matlab_reference(name: str) -> dict:
    path = DEFAULT_FOLDER / f"{name}_matlab.mat"
    if not path.exists():
        pytest.skip(f"MATLAB reference {path.name} not generated yet (tools/zapline_plus/zapline_plus_reference.m)")
    return loadmat(path, squeeze_me=True, struct_as_record=False)


def _band_power_db(data: np.ndarray, srate: float, freq: float) -> float:
    f, pxx = welch(data, fs=srate, nperseg=int(4 * srate), axis=1)
    band = (f >= freq - 0.5) & (f <= freq + 0.5)
    return float(10 * np.log10(pxx[:, band].mean()))


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_matlab_zapline_plus(name):
    reference = _matlab_reference(name)
    data, srate, options = case_input(name)
    noisefreqs = options.pop("noisefreqs", None)

    clean, config, analytics = clean_data_with_zapline_plus(data, srate, noisefreqs, **options)

    matlab_freqs = np.atleast_1d(reference["noisefreqs"]).astype(float)
    matlab_clean = np.asarray(reference["cleanData"], dtype=np.float64)
    assert len(config["noisefreqs"]) == len(matlab_freqs)
    if name in STRICT_CASES:
        matlab = reference["analytics"]
        np.testing.assert_allclose(config["noisefreqs"], matlab_freqs, rtol=0, atol=1e-9)
        np.testing.assert_array_equal(
            np.concatenate(analytics["NremoveFinal"]), np.ravel(np.atleast_2d(matlab.NremoveFinal))
        )
        np.testing.assert_allclose(
            np.concatenate(analytics["noisePeaks"]), np.ravel(np.atleast_2d(matlab.noisePeaks)), rtol=0, atol=1e-9
        )
        np.testing.assert_allclose(analytics["sigmaFinal"], np.atleast_1d(matlab.sigmaFinal), rtol=0, atol=1e-12)
        ours = np.vstack(analytics["scores"])
        theirs = np.reshape(np.asarray(matlab.scores, dtype=float), ours.shape)
        np.testing.assert_allclose(ours, theirs, rtol=1e-6, equal_nan=True)
        np.testing.assert_allclose(clean, matlab_clean, rtol=0, atol=1e-6 * np.abs(data).max())
        return
    resolution = srate / max(256, 1 << (int(config["winSizeCompleteSpectrum"] * srate) - 1).bit_length())
    np.testing.assert_allclose(config["noisefreqs"], matlab_freqs, rtol=0, atol=resolution + 1e-9)
    for freq in matlab_freqs:
        assert abs(_band_power_db(clean, srate, freq) - _band_power_db(matlab_clean, srate, freq)) < 1.0
