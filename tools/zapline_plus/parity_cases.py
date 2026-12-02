"""Inputs for the Zapline-plus MATLAB parity comparison.

``python -m tools.zapline_plus.parity_cases [folder]`` writes one
``<case>_input.mat`` per case (``data`` as channels x samples float64,
``srate``, ``options_json``). ``zapline_plus_reference.m`` then runs the
MATLAB Zapline-plus on each and writes ``<case>_matlab.mat``.
``python -m tools.zapline_plus.parity_cases summarize [folder]`` reduces those
outputs to ``tests/parity_expected/zapline_plus.json`` (a few hundred kB instead
of about 25 MB of cleaned data), which ``tests/test_zapline_plus_parity.py``
compares with this port.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat
from scipy.signal import welch

from eegprep.functions.popfunc.pop_loadset import pop_loadset

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_FOLDER = REPO_ROOT / "tests" / "parity_expected" / "zapline_plus"
REFERENCE_JSON = REPO_ROOT / "tests" / "parity_expected" / "zapline_plus.json"
# The removed signal (raw - clean) is stored at this many evenly spaced samples per channel.
N_SAMPLED = 200
SAMPLE_DATASET = REPO_ROOT / "sample_data" / "eeglab_data.set"
SRATE = 250

# Strict cases have fixed chunks, and a given frequency or 'line' (whole-recording pwelch only,
# no bandpass): they do not depend on MATLAB's `bandpass`, which only adaptive chunking uses.
CASES: dict[str, dict] = {
    "synthetic_fixed_50": {"source": "synthetic", "fline": 50.0, "options": {"noisefreqs": 50, "chunkLength": 30}},
    # Rank-2 noise at 50 Hz and at 37 Hz: several components per chunk, both sigma-loop branches
    # (too weak, then too strong), and two stages.
    "synthetic_rank2_50_37": {
        "source": "synthetic_rank2",
        "fline": 50.0,
        "options": {"noisefreqs": [50, 37], "chunkLength": 30},
    },
    "synthetic_line_60": {"source": "synthetic", "fline": 60.0, "options": {"noisefreqs": "line", "chunkLength": 30}},
    "synthetic_auto_50": {"source": "synthetic", "fline": 50.0, "options": {}},
    "sample_data_line": {"source": "sample", "options": {"noisefreqs": "line"}},
}
STRICT_CASES = ("synthetic_fixed_50", "synthetic_rank2_50_37", "synthetic_line_60")
# Rounding before hashing the inputs, so last-bit FFT differences between platforms do not change the hash.
INPUT_HASH_DECIMALS = 4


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


def synthetic_rank2_data(seed: int = 1) -> np.ndarray:
    """``synthetic_data(50)`` plus 50 Hz with a per-channel phase and 37 Hz from two spatial patterns."""
    data = synthetic_data(50.0)
    rng = np.random.default_rng(seed)
    n_channels, n_samples = data.shape
    t = np.arange(n_samples) / SRATE
    phase = rng.uniform(0, 2 * np.pi, (n_channels, 1))
    data = data + 10 * rng.uniform(0.5, 1.5, (n_channels, 1)) * np.sin(2 * np.pi * 50 * t + phase)
    first = (1 + 0.5 * np.sin(2 * np.pi * t / t[-1])) * np.sin(2 * np.pi * 37 * t)
    second = (1 + 0.5 * np.cos(2 * np.pi * 3 * t / t[-1])) * np.sin(2 * np.pi * 37 * t + 1.0)
    pattern1, pattern2 = rng.uniform(-1, 1, (n_channels, 1)), rng.uniform(-1, 1, (n_channels, 1))
    return data + 8 * (pattern1 * first + pattern2 * second)


def input_digest(raw: np.ndarray) -> str:
    """sha256 of the input rounded to ``INPUT_HASH_DECIMALS`` decimals, C order."""
    return hashlib.sha256(np.round(np.asarray(raw, dtype=np.float64), INPUT_HASH_DECIMALS).tobytes()).hexdigest()


def case_input(name: str) -> tuple[np.ndarray, float, dict]:
    """Return ``(data, srate, options)`` for one case."""
    case = CASES[name]
    if case["source"] == "sample":
        eeg = pop_loadset(str(SAMPLE_DATASET))
        return np.asarray(eeg["data"], dtype=np.float64), float(eeg["srate"]), dict(case["options"])
    if case["source"] == "synthetic_rank2":
        return synthetic_rank2_data(), float(SRATE), dict(case["options"])
    return synthetic_data(case["fline"]), float(SRATE), dict(case["options"])


def write_inputs(folder: Path = DEFAULT_FOLDER) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in CASES:
        data, srate, options = case_input(name)
        savemat(folder / f"{name}_input.mat", {"data": data, "srate": srate, "options_json": json.dumps(options)})
        print(f"wrote {folder / f'{name}_input.mat'}")


def sample_indices(n_samples: int) -> np.ndarray:
    """Evenly spaced sample indices at which the removed signal is compared."""
    return np.linspace(0, n_samples - 1, N_SAMPLED).round().astype(int)


def band_power_db(data: np.ndarray, srate: float, freq: float) -> float:
    """Mean power within 0.5 Hz of ``freq`` over channels, in dB (Welch, 4 s windows)."""
    f, pxx = welch(data, fs=srate, nperseg=int(4 * srate), axis=1)
    band = (f >= freq - 0.5) & (f <= freq + 0.5)
    return float(10 * np.log10(pxx[:, band].mean()))


def summarize(raw: np.ndarray, clean: np.ndarray, srate: float, noisefreqs: list[float], analytics: dict) -> dict:
    """Reduce one run to what the parity test compares.

    ``analytics`` maps NremoveFinal, noisePeaks, sigmaFinal and scores to one
    entry per noise frequency (per-chunk arrays for the first three).
    """
    removed = raw - clean
    return {
        "noisefreqs": [float(v) for v in noisefreqs],
        "NremoveFinal": [np.asarray(v, dtype=float).ravel().tolist() for v in analytics["NremoveFinal"]],
        "noisePeaks": [np.asarray(v, dtype=float).ravel().tolist() for v in analytics["noisePeaks"]],
        "sigmaFinal": [float(v) for v in analytics["sigmaFinal"]],
        "scores": [
            np.where(np.isnan(v), None, v).tolist() for v in (np.asarray(x, float) for x in analytics["scores"])
        ],
        # Power after cleaning at each noise frequency and its harmonics below Nyquist.
        "clean_noise_power_db": [
            [band_power_db(clean, srate, k * f) for k in range(1, int((srate / 2 - 0.5) // f) + 1)] for f in noisefreqs
        ],
        "removed_rms": np.sqrt(np.mean(removed**2, axis=1)).tolist(),
        "removed_sampled": removed[:, sample_indices(raw.shape[1])].tolist(),
    }


def _matlab_analytics(reference: dict, n_freqs: int) -> dict:
    """Per-frequency entries from MATLAB's analyticsResults (zero-padded to the longest stage)."""
    matlab = reference["analytics"]
    nremove = np.atleast_2d(np.asarray(matlab.NremoveFinal, dtype=float)).reshape(n_freqs, -1)
    peaks = np.atleast_2d(np.asarray(matlab.noisePeaks, dtype=float)).reshape(n_freqs, -1)
    scores = np.asarray(matlab.scores, dtype=float).reshape(n_freqs, nremove.shape[1], -1)
    # MATLAB pads shorter stages with zeros; a stage's chunks all remove at least one component
    # or have a positive peak, so trailing zero peaks mark padding.
    lengths = [int(np.count_nonzero(row)) for row in peaks]
    return {
        "NremoveFinal": [nremove[k, : lengths[k]] for k in range(n_freqs)],
        "noisePeaks": [peaks[k, : lengths[k]] for k in range(n_freqs)],
        "sigmaFinal": np.atleast_1d(np.asarray(matlab.sigmaFinal, dtype=float)).tolist(),
        "scores": [scores[k, : lengths[k]] for k in range(n_freqs)],
    }


def write_summary(folder: Path = DEFAULT_FOLDER, output: Path = REFERENCE_JSON) -> None:
    """Reduce each ``<case>_matlab.mat`` (with the ``<case>_input.mat`` it came from) into ``output``."""
    summary = {}
    provenance = None
    for name in CASES:
        reference = loadmat(folder / f"{name}_matlab.mat", squeeze_me=True, struct_as_record=False)
        given = loadmat(folder / f"{name}_input.mat", squeeze_me=True)
        raw, srate = np.asarray(given["data"], dtype=np.float64), float(given["srate"])
        noisefreqs = np.atleast_1d(np.asarray(reference["noisefreqs"], dtype=float)).tolist()
        clean = np.asarray(reference["cleanData"], dtype=np.float64)
        summary[name] = summarize(raw, clean, srate, noisefreqs, _matlab_analytics(reference, len(noisefreqs)))
        summary[name]["input_sha256"] = input_digest(raw)
        provenance = {
            "matlab_version": str(reference["matlabVersion"]),
            # File name only: the full path from `which` names the machine; the hash identifies the file.
            "plugin_file": Path(str(reference["pluginFile"])).name,
            "plugin_sha256": str(reference["pluginSha256"]),
        }
    output.write_text(json.dumps({"provenance": provenance, "cases": summary}) + "\n")
    print(f"wrote {output}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "summarize":
        write_summary(Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_FOLDER)
    else:
        write_inputs(Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_FOLDER)
