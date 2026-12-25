"""Tests for the stage that bids_preproc names in its report after an error."""

import json
from pathlib import Path

import pytest

from eegprep import bids_preproc, pop_loadset, pop_saveset, pop_select
from eegprep.functions.miscfunc.misc import is_debug
from tests.fixtures import SAMPLE_DATASET_PATH


@pytest.mark.parametrize("with_interp", [True, False])
def test_epoching_error_reported_under_epoching_when_all_channels_survive(tmp_path: Path, with_interp: bool) -> None:
    pytest.importorskip("bids")
    if is_debug():
        pytest.skip("bids_preproc does not catch processing errors under a debugger or tracer")

    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    EEG = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), point=[1, 2305])
    src = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src.parent.mkdir(parents=True)
    pop_saveset(EEG, str(src))
    out = tmp_path / "derivatives" / "eegprep"
    out.mkdir(parents=True)

    bids_preproc(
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
        CommonAverageReference=False,
        WithInterp=with_interp,
        EpochEvents=["square"],
        EpochLimits=[0],
    )

    (report_path,) = out.rglob("*desc-report*_eeg.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["Epoching"]["Applied"] == "Error"
    assert "EpochLimits" in report["Epoching"]["Error"]["Message"]
    assert report["ChannelInterp"]["Applied"] is False
    assert len(report["Errors"]) == 1
