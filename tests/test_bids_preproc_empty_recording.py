"""Tests for bids_preproc leaving out recordings emptied by cleaning."""

import json
from pathlib import Path

import pytest

from eegprep import bids_preproc, pop_loadset, pop_saveset, pop_select
from tests.fixtures import SAMPLE_DATASET_PATH


def test_bids_preproc_leaves_out_emptied_cleaned_recording(tmp_path: Path) -> None:
    pytest.importorskip("bids")

    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}),
        encoding="utf-8",
    )
    sample_eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    src_01 = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src_02 = tmp_path / "sub-02" / "eeg" / "sub-02_task-rest_eeg.set"
    src_01.parent.mkdir(parents=True, exist_ok=True)
    src_02.parent.mkdir(parents=True, exist_ok=True)
    pop_saveset(sample_eeg, str(src_01))
    pop_saveset(sample_eeg, str(src_02))

    source_files = sorted([*src_01.parent.iterdir(), *src_02.parent.iterdir()])
    source_sizes = {p: p.stat().st_size for p in source_files}

    root = str(tmp_path)
    deriv = tmp_path / "derivatives" / "eegprep"
    sub02_deriv = deriv / "sub-02" / "eeg"
    sub02_report_path = sub02_deriv / "sub-02_task-rest_desc-report_eeg.json"
    excluded_list_path = deriv / "excluded_recordings.json"

    bids_preproc(root, NumJobs=1, SkipIfPresent=True)
    run1_report = json.loads(sub02_report_path.read_text(encoding="utf-8"))
    run1_errors_len = len(run1_report["Errors"])

    sub02_cln = sub02_deriv / "sub-02_task-rest_desc-cleaned_eeg.set"
    cln_eeg = pop_loadset(str(sub02_cln))
    emptied_eeg = pop_select(cln_eeg, nopoint=[[1, cln_eeg["pnts"]]])
    pop_saveset(emptied_eeg, str(sub02_cln))
    for final_file in sub02_deriv.glob("*desc-final*"):
        final_file.unlink()

    run_opts = dict(
        WithICA=True,
        ICAAlgorithm="picard",
        EpochEvents=["square"],
        EpochLimits=(-0.5, 1.0),
        ReturnData=True,
        NumJobs=1,
        SkipIfPresent=True,
    )

    results = bids_preproc(root, **run_opts)
    assert isinstance(results, list)
    assert len(results) == 1
    assert results[0]["data"].ndim == 3
    assert results[0]["trials"] > 0

    run2_report = json.loads(sub02_report_path.read_text(encoding="utf-8"))
    reason = "No data left after clean_artifacts"
    assert run2_report.get("Excluded") == {"Reason": reason}
    for stage in ("ICA", "Epoching", "CommonAverageReference"):
        assert run2_report[stage] == {"Applied": "Skipped", "Reason": reason}
    assert len(run2_report["Errors"]) == run1_errors_len

    excluded_text_run2 = excluded_list_path.read_text(encoding="utf-8")
    assert json.loads(excluded_text_run2) == {
        "Excluded": [{"File": "sub-02/eeg/sub-02_task-rest_eeg.set", "Reason": reason}]
    }
    assert list(sub02_deriv.glob("*desc-picard*")) == []
    assert list(sub02_deriv.glob("*desc-epoch*")) == []
    for path, size in source_sizes.items():
        assert path.exists()
        assert path.stat().st_size == size

    results_repeat = bids_preproc(root, **run_opts)
    assert isinstance(results_repeat, list)
    assert len(results_repeat) == 1
    assert results_repeat[0]["data"].ndim == 3
    assert results_repeat[0]["trials"] > 0
    assert excluded_list_path.read_text(encoding="utf-8") == excluded_text_run2

    results_subset = bids_preproc(root, Subjects=["01"], **run_opts)
    assert isinstance(results_subset, list)
    assert len(results_subset) == 1
    assert excluded_list_path.read_text(encoding="utf-8") == excluded_text_run2
