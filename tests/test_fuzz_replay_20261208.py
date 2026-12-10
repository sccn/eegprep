"""Replay the shrunk 20261208 ``clean_asr|numeric|data`` input."""

from __future__ import annotations

import copy

import numpy as np

from eegprep.functions.adminfunc.eeglabcompat import MatlabWrapper
from tests.fuzz.harness import (
    EEGSpec,
    FuzzCase,
    compare_data,
    data_sha256,
    dispatch_matlab,
    dispatch_python,
    freeze_params,
    load_tolerances,
    materialize_eeg,
    resume_eeg_options,
    suspend_option_single,
    tolerance_for,
)

_CLEAN_ASR_20261208 = FuzzCase(
    "clean_asr",
    EEGSpec(
        channels=tuple(range(4, 17)),
        start=14934,
        length=631,
        decimate=2,
        nan_channel=-1,
        nan_start=0,
        nan_length=0,
        flat_channel=1,
    ),
    freeze_params(
        {
            "cutoff": 3.0,
            "entry": "clean_asr",
            "ref_maxbadchannels": 0.05,
            "window_len": None,
        }
    ),
)
_INPUT_SHA256 = "00403b4c3879f0fa69df2ab2a65a4a9c7242c9503557370e7905aab4cb3e6e2e"


def test_20261208_clean_asr_input_matches_the_shrunk_artifact():
    eeg = materialize_eeg(_CLEAN_ASR_20261208)
    assert data_sha256(np.asarray(eeg["data"])) == _INPUT_SHA256


def test_replay_20261208_clean_asr(eeglab_matlab_engine):
    """Replay issue #1145. Run with --eeglab-backend=matlab -s."""
    engine = MatlabWrapper(eeglab_matlab_engine)
    snapshot = suspend_option_single(eeglab_matlab_engine)
    tolerances = load_tolerances()
    try:
        case = _CLEAN_ASR_20261208
        eeg = materialize_eeg(case)
        assert data_sha256(np.asarray(eeg["data"])) == _INPUT_SHA256
        python = np.asarray(dispatch_python(case, copy.deepcopy(eeg))["data"], dtype=np.float64)
        oracle = np.asarray(dispatch_matlab(engine, case, copy.deepcopy(eeg))["data"], dtype=np.float64)
        diverged, error_class, max_abs, max_rel, detail = compare_data(
            python,
            oracle,
            float(eeg["srate"]),
            float(eeg["srate"]),
            tolerance_for(case.function, tolerances),
        )
        print(f"clean_asr diverged={diverged} class={error_class} abs={max_abs} rel={max_rel} {detail}")
        assert diverged is False, detail
    finally:
        resume_eeg_options(eeglab_matlab_engine, snapshot)
