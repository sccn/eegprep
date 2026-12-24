"""Test BIDS epoching when a recording lacks the requested event types."""

import json
from pathlib import Path

import pytest

from eegprep import bids_preproc, pop_loadset, pop_saveset
from tests.fixtures import SAMPLE_DATASET_PATH


def test_missing_event_type_keeps_continuous_recording(tmp_path: Path) -> None:
    pytest.importorskip("bids")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "Epoching", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    source = pop_loadset(str(SAMPLE_DATASET_PATH))
    src = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src.parent.mkdir(parents=True)
    pop_saveset(source, str(src))
    out = tmp_path / "derivatives" / "eegprep"
    out.mkdir(parents=True)

    (eeg,) = bids_preproc(
        str(tmp_path),
        OutputDir=str(out),
        NumJobs=1,
        SkipIfPresent=False,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        CommonAverageReference=True,
        EpochEvents=["no_such_event"],
        EpochLimits=(-0.2, 0.5),
        ReturnData=True,
    )

    assert eeg is not None
    assert eeg["data"].ndim == 2
    assert eeg["trials"] == 1
    assert eeg["pnts"] == source["pnts"]
    (report_path,) = out.rglob("*desc-report*_eeg.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["Errors"] == []
    assert report["Epoching"] == {"Applied": False, "Reason": "No epochs found for the requested event types"}
    assert report["CommonAverageReference"]["Applied"] is True
    assert not any(out.rglob("*desc-epoch*_eeg.set"))
