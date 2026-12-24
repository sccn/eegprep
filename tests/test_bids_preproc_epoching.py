"""Test BIDS epoching with events near the edge of a recording."""

import json
from pathlib import Path

import pytest

from eegprep import bids_preproc, pop_loadset, pop_saveset
from tests.fixtures import SAMPLE_DATASET_PATH


@pytest.mark.parametrize("reference", [True, False])
def test_no_epoch_window_fits(tmp_path: Path, reference: bool) -> None:
    pytest.importorskip("bids")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "Epoching", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    source = pop_loadset(str(SAMPLE_DATASET_PATH))
    src = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src.parent.mkdir(parents=True)
    out = tmp_path / "derivatives" / "eegprep"
    out.mkdir(parents=True)

    def run_at(latency: float):
        source["event"] = [{"type": "square", "latency": latency, "duration": 0.0}]
        source["urevent"] = []
        pop_saveset(source, str(src))
        eeg = bids_preproc(
            str(src),
            OutputDir=str(out),
            ReturnData=True,
            NumJobs=1,
            SkipIfPresent=False,
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            Highpass="off",
            FlatlineCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
            CommonAverageReference=reference,
            EpochEvents=["square"],
            EpochLimits=(-0.2, 0.5),
        )
        (report_path,) = out.rglob("*desc-report*_eeg.json")
        return eeg, json.loads(report_path.read_text(encoding="utf-8"))

    control, report = run_at(1000.0)
    assert control["trials"] == 1
    assert control["pnts"] == 90
    assert report["Epoching"]["Applied"] is True
    (epoch_data,) = out.rglob("*desc-epoch*.fdt")
    assert epoch_data.stat().st_size > 0

    result, report = run_at(2.0)
    assert result is not None
    assert result["data"].shape == (32, 30504)
    assert report["Errors"] == []
    assert report["Epoching"] == {"Applied": False, "Reason": "No epoch window fits inside the recording"}
    assert report["CommonAverageReference"]["Applied"] is reference
    assert not any(out.rglob("*desc-epoch*"))
    (cleaned,) = out.rglob("*desc-cleaned*.set")
    assert pop_loadset(str(cleaned))["data"].shape == (32, 30504)
