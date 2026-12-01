"""Inputs for the Zapline-plus MATLAB parity comparison.

``python -m tools.zapline_plus.parity_cases [folder]`` writes one
``<case>_input.mat`` per case (``data`` as channels x samples float64,
``srate``, ``options_json``). ``zapline_plus_reference.m`` then runs the
MATLAB Zapline-plus on each and writes ``<case>_matlab.mat``, which
``tests/test_zapline_plus_parity.py`` compares with this port.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import savemat

from eegprep.functions.popfunc.pop_loadset import pop_loadset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FOLDER = REPO_ROOT / "tests" / "parity_expected" / "zapline_plus"
SAMPLE_DATASET = REPO_ROOT / "sample_data" / "eeglab_data.set"
SRATE = 250

# Cases whose chunks are fixed and frequencies given do not depend on MATLAB's
# `bandpass` (used only for adaptive chunking), so they are compared strictly.
CASES: dict[str, dict] = {
    "synthetic_fixed_50": {"source": "synthetic", "fline": 50.0, "options": {"noisefreqs": 50, "chunkLength": 30}},
    "synthetic_line_60": {"source": "synthetic", "fline": 60.0, "options": {"noisefreqs": "line", "chunkLength": 30}},
    "synthetic_auto_50": {"source": "synthetic", "fline": 50.0, "options": {}},
    "sample_data_line": {"source": "sample", "options": {"noisefreqs": "line"}},
}
STRICT_CASES = ("synthetic_fixed_50", "synthetic_line_60")


def synthetic_data(fline: float, seconds: int = 180, n_channels: int = 16, seed: int = 0) -> np.ndarray:
    """Seeded 1/f noise, a 10 Hz rhythm, and drifting line noise with one harmonic."""
    rng = np.random.default_rng(seed)
    n_samples = seconds * SRATE
    spectrum = np.fft.rfft(rng.standard_normal((n_channels, n_samples)), axis=1)
    freqs = np.fft.rfftfreq(n_samples, 1 / SRATE)
    spectrum[:, 1:] /= np.sqrt(freqs[1:])
    spectrum[:, 0] = 0
    brain = np.fft.irfft(spectrum, n=n_samples, axis=1)
    t = np.arange(n_samples) / SRATE
    alpha = np.sin(2 * np.pi * 10 * t + rng.uniform(0, 2 * np.pi, (n_channels, 1)))
    envelope = 1 + 0.5 * np.sin(2 * np.pi * t / t[-1])
    line = envelope * (np.sin(2 * np.pi * fline * t) + 0.3 * np.sin(2 * np.pi * 2 * fline * t + 0.4))
    return 5 * brain / brain.std() + 2 * alpha + 20 * rng.uniform(0.5, 1.5, (n_channels, 1)) * line


def case_input(name: str) -> tuple[np.ndarray, float, dict]:
    """Return ``(data, srate, options)`` for one case."""
    case = CASES[name]
    if case["source"] == "sample":
        eeg = pop_loadset(str(SAMPLE_DATASET))
        return np.asarray(eeg["data"], dtype=np.float64), float(eeg["srate"]), dict(case["options"])
    return synthetic_data(case["fline"]), float(SRATE), dict(case["options"])


def write_inputs(folder: Path = DEFAULT_FOLDER) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        data, srate, options = case_input(name)
        savemat(folder / f"{name}_input.mat", {"data": data, "srate": srate, "options_json": json.dumps(options)})
        print(f"wrote {folder / f'{name}_input.mat'}")


if __name__ == "__main__":
    write_inputs(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FOLDER)
