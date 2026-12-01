"""Zapline-plus parity with the MATLAB plugin, from stored MATLAB outputs.

``tests/parity_expected/zapline_plus.json`` summarizes the MATLAB Zapline-plus
run on the cases of ``tools/zapline_plus/parity_cases.py`` (its ``provenance``
records the plugin file, its SHA-256 and the MATLAB version): frequencies,
components removed and noise peaks per chunk, final sigma, DSS scores, the
removed signal (raw - clean) as per-channel RMS and at 200 evenly spaced
samples per channel, and the power after cleaning at each noise frequency and
its harmonics. ``tools/zapline_plus/zapline_plus_reference.m`` regenerates it.

Tolerances:
- Strict cases (fixed chunks, and a given frequency or 'line': whole-recording
  pwelch only, no bandpass): same frequencies, removed components and
  individual peaks; sigma exact; scores to 1e-6 relative; removed signal to
  1e-6 of the raw data's peak.
- Other cases (adaptive chunks, which depend on MATLAB's ``bandpass``):
  frequencies within one spectral bin, mean removed components per frequency
  within 1, per-channel removed-signal RMS within 10%, and power after cleaning
  at each noise frequency and harmonic within 1 dB.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from eegprep import clean_data_with_zapline_plus
from tools.zapline_plus.parity_cases import (
    CASES,
    REFERENCE_JSON,
    STRICT_CASES,
    case_input,
    input_digest,
    summarize,
)

pytestmark = pytest.mark.parity


def _reference(name: str) -> dict:
    if not REFERENCE_JSON.exists():
        pytest.skip("MATLAB reference not generated (tools/zapline_plus/zapline_plus_reference.m)")
    return json.loads(REFERENCE_JSON.read_text())["cases"][name]


def _nan(values):
    return np.array([[np.nan if v is None else v for v in row] for row in values], dtype=float)


@pytest.mark.parametrize("name", sorted(CASES))
def test_matches_matlab_zapline_plus(name):
    matlab = _reference(name)
    raw, srate, options = case_input(name)
    assert input_digest(raw) == matlab["input_sha256"], "parity inputs changed; regenerate"
    noisefreqs = options.pop("noisefreqs", None)

    clean, config, analytics = clean_data_with_zapline_plus(raw, srate, noisefreqs, **options)
    ours = summarize(raw, clean, srate, config["noisefreqs"], analytics)

    assert len(ours["noisefreqs"]) == len(matlab["noisefreqs"])
    if name in STRICT_CASES:
        np.testing.assert_allclose(ours["noisefreqs"], matlab["noisefreqs"], rtol=0, atol=1e-9)
        assert ours["NremoveFinal"] == matlab["NremoveFinal"]
        for stage_ours, stage_matlab in zip(ours["noisePeaks"], matlab["noisePeaks"]):
            np.testing.assert_allclose(stage_ours, stage_matlab, rtol=0, atol=1e-9)
        assert ours["sigmaFinal"] == matlab["sigmaFinal"]
        for stage_ours, stage_matlab in zip(ours["scores"], matlab["scores"]):
            np.testing.assert_allclose(_nan(stage_ours), _nan(stage_matlab), rtol=1e-6, equal_nan=True)
        atol = 1e-6 * np.abs(raw).max()
        np.testing.assert_allclose(ours["removed_sampled"], matlab["removed_sampled"], rtol=0, atol=atol)
        np.testing.assert_allclose(ours["removed_rms"], matlab["removed_rms"], rtol=1e-6)
        return
    resolution = srate / max(256, 1 << (int(config["winSizeCompleteSpectrum"] * srate) - 1).bit_length())
    np.testing.assert_allclose(ours["noisefreqs"], matlab["noisefreqs"], rtol=0, atol=resolution + 1e-9)
    for stage_ours, stage_matlab in zip(ours["NremoveFinal"], matlab["NremoveFinal"]):
        assert abs(np.mean(stage_ours) - np.mean(stage_matlab)) <= 1
    np.testing.assert_allclose(ours["removed_rms"], matlab["removed_rms"], rtol=0.1)
    for stage_ours, stage_matlab in zip(ours["clean_noise_power_db"], matlab["clean_noise_power_db"]):
        np.testing.assert_allclose(stage_ours, stage_matlab, rtol=0, atol=1.0)
