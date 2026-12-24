"""Test BIDS epoching when a recording lacks the requested event types."""

import json
from pathlib import Path

import numpy as np
import pytest

from eegprep import bids_preproc, pop_loadset, pop_saveset
from tests.fixtures import SAMPLE_DATASET_PATH


@pytest.mark.parametrize(("interpolate", "rereference"), [(False, True), (True, False)])
def test_missing_event_type_keeps_continuous_recording(tmp_path: Path, interpolate: bool, rereference: bool) -> None:
    pytest.importorskip("bids")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "Epoching", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    source = pop_loadset(str(SAMPLE_DATASET_PATH))
    if interpolate:
        source["data"][0, :] = 0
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
        FlatlineCriterion=5 if interpolate else "off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        WithInterp=interpolate,
        CommonAverageReference=rereference,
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
    assert report["CommonAverageReference"]["Applied"] is rereference
    if interpolate:
        assert report["ChannelInterp"]["NumInterpolated"] == 1
    assert not any(out.rglob("*desc-epoch*_eeg.set"))
    (final_path,) = out.rglob("*desc-final*_eeg.set")
    saved = pop_loadset(str(final_path))
    assert saved["nbchan"] == source["nbchan"]
    np.testing.assert_array_equal(saved["data"], eeg["data"].astype(np.float32))
