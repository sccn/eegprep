"""Tests for bids_list_eeg_files."""

import itertools
import json

import numpy as np
import pytest

from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files


@pytest.fixture(scope="module")
def bids_root(tmp_path_factory):
    pytest.importorskip("bids")
    root = tmp_path_factory.mktemp("bids_list")
    (root / "dataset_description.json").write_text(json.dumps({"Name": "Test", "BIDSVersion": "1.9.0"}))
    labels = itertools.product(("01", "02", "03"), ("pre", "mid", "post"), ("rest", "oddball", "nback"), (1, 2, 3))
    for sub, ses, task, run in labels:
        folder = root / f"sub-{sub}" / f"ses-{ses}" / "eeg"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"sub-{sub}_ses-{ses}_task-{task}_run-{run}_eeg.set").touch()
    return str(root)


@pytest.mark.parametrize(
    ("option", "labels", "n_files"),
    [
        ("subjects", ["01", "03"], 54),
        ("subjects", [0, 2], 54),
        ("subjects", [0], 27),
        ("sessions", ["pre", "post"], 54),
        ("sessions", [0], 27),
        ("runs", [1, 3], 54),
        ("runs", ["1", "3"], 54),
        ("runs", [0], 0),
        ("tasks", ["rest", "nback"], 54),
        ("tasks", [0], 27),
    ],
)
def test_numpy_array_selects_the_same_files_as_a_list(bids_root, option, labels, n_files):
    expected = bids_list_eeg_files(bids_root, **{option: labels})
    assert len(expected) == n_files
    assert bids_list_eeg_files(bids_root, **{option: np.array(labels)}) == expected


def test_numpy_scalar_selects_the_same_files_as_a_python_scalar(bids_root):
    expected = bids_list_eeg_files(bids_root, subjects=0)
    assert len(expected) == 27
    assert bids_list_eeg_files(bids_root, subjects=np.int64(0)) == expected
