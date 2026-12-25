"""Tests for bids_list_eeg_files."""

import json
from pathlib import Path

import pytest

from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files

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
