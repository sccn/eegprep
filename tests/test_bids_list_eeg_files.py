"""Tests for bids_list_eeg_files."""

import itertools
import json
from pathlib import Path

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


PADDED_RUNS = ("sub-01_task-a_run-01_eeg.edf", "sub-01_task-a_run-02_eeg.edf")
PADDED_AND_RUNLESS = (*PADDED_RUNS, "sub-01_task-rest_eeg.edf")
UNPADDED_AND_RUNLESS = (
    "sub-01_task-a_run-1_eeg.edf",
    "sub-01_task-a_run-2_eeg.edf",
    "sub-01_task-rest_eeg.edf",
)


@pytest.fixture
def make_bids_dataset(tmp_path: Path):
    pytest.importorskip("bids")

    def _make(filenames: tuple[str, ...]) -> str:
        eeg = tmp_path / "sub-01" / "eeg"
        eeg.mkdir(parents=True)
        (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}))
        for name in filenames:
            (eeg / name).touch()
        return str(tmp_path)

    return _make


@pytest.mark.parametrize(
    ("filenames", "runs", "expected"),
    [
        (PADDED_RUNS, [2], ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_RUNS, ["2"], ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_RUNS, ["02"], ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_RUNS, 2, ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_AND_RUNLESS, [2], ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_AND_RUNLESS, ["2"], ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_AND_RUNLESS, ["02"], ["sub-01_task-a_run-02_eeg.edf"]),
        (PADDED_AND_RUNLESS, 2, ["sub-01_task-a_run-02_eeg.edf"]),
        (UNPADDED_AND_RUNLESS, ["02"], ["sub-01_task-a_run-2_eeg.edf"]),
    ],
)
def test_run_filter_matches_run_number_with_or_without_runless_recording(
    make_bids_dataset,
    filenames: tuple[str, ...],
    runs: list[int | str] | int,
    expected: list[str],
) -> None:
    root = make_bids_dataset(filenames)
    assert [Path(p).name for p in bids_list_eeg_files(root, runs=runs)] == expected


def test_non_integer_run_filter_raises_with_runless_recording(make_bids_dataset) -> None:
    root = make_bids_dataset(PADDED_AND_RUNLESS)
    with pytest.raises(ValueError):
        bids_list_eeg_files(root, runs=["abc"])


def test_task_labels_match_exactly(make_bids_dataset):
    names = tuple(f"sub-01_task-{task}_eeg.set" for task in ("go-nogo", "go-control", "rest", "resting"))
    root = make_bids_dataset(names)
    for query, expected in [("go-nogo", names[0]), ("rest", names[2])]:
        assert [Path(path).name for path in bids_list_eeg_files(root, tasks=query)] == [expected]
    assert bids_list_eeg_files(root, tasks="go") == []
