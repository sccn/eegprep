import copy
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from eegprep.cli.core import read_manifest
from eegprep.cli.dataset import load_dataset
from eegprep.cli.commands import transforms as transforms_cli
from eegprep.cli.commands.pipeline import (
    _channel_indices,
    plan_pipeline_config,
    run_pipeline_config,
    validate_pipeline_config,
)
from eegprep.cli.commands.qc import compute_qc_metrics, qc_report_dataset
from eegprep.cli.commands.report import report_dataset
from eegprep.cli.main import main
from tests.test_clean_asr import _burst_recording


SAMPLE_SET = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set"


def test_pipeline_validate_plan_and_dry_run_do_not_write(tmp_path):
    config_path = _write_pipeline_config(
        tmp_path,
        steps=[{"name": "resample", "freq": 128}, {"name": "qc"}],
    )
    output_dir = tmp_path / "out"

    validation = validate_pipeline_config(config_path)
    assert validation["status"] == "ok"
    assert validation["validation"]["normalized_steps"][0]["name"] == "resample"

    plan = plan_pipeline_config(config_path)
    assert plan["status"] == "ok"
    assert output_dir.exists() is False
    assert plan["plan"]["mutates_input"] is False
    assert {item["type"] for item in plan["plan"]["output_files"]} == {"eeglab_set", "json", "manifest"}

    dry_run = run_pipeline_config(config_path, dry_run=True)
    assert dry_run["status"] == "ok"
    assert dry_run["dry_run"] is True
    assert output_dir.exists() is False


def _clean_parameters(tmp_path, value):
    step = {"name": "clean", "method": "asr", "burst_criterion": 5, "burst_rejection": value}
    validation = validate_pipeline_config(_write_pipeline_config(tmp_path, steps=[step]))
    assert validation["status"] == "ok"
    return validation["validation"]["normalized_steps"][0]["parameters"]


@pytest.mark.parametrize(
    ("value", "same_as"), [("off", False), ("OFF", False), (None, False), ("on", True), ("ON", True)]
)
def test_pipeline_clean_reads_quoted_burst_rejection(tmp_path, value, same_as):
    expected = transforms_cli.apply_transform(_burst_recording(), "clean", _clean_parameters(tmp_path, same_as))
    result = transforms_cli.apply_transform(_burst_recording(), "clean", _clean_parameters(tmp_path, value))
    assert (expected.eeg["data"].shape[1] == 3000) is (not same_as)
    np.testing.assert_array_equal(result.eeg["data"], expected.eeg["data"])
    assert result.history == expected.history
    assert result.parameters["burst_rejection"] is same_as


@pytest.mark.parametrize("value", ["no", "false", "true", "", 0, 1])
def test_pipeline_check_refuses_other_burst_rejection_values(tmp_path, value):
    step = {"name": "clean", "method": "asr", "burst_rejection": value}
    result = validate_pipeline_config(_write_pipeline_config(tmp_path, steps=[step]))
    assert result["code"] == "CONFIG_SCHEMA_ERROR"
    assert [e["path"] for e in result["error"]["details"]["errors"]] == ["steps[0].burst_rejection"]


@pytest.mark.parametrize("command", ["batch", "pipeline"])
@pytest.mark.parametrize(
    ("directory", "expected"), [("~/tout", "home/tout"), ("./~backup", "~backup"), ("./~/tout", "~/tout")]
)
def test_pipeline_output_paths_with_tilde(command, directory, expected, tmp_path, monkeypatch, capsys):
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))
    config = _write_pipeline_config(
        tmp_path, steps=[{"name": "qc"}], output={"directory": directory, "qc": "~/custom/qc.json"}
    )

    if command == "batch":
        args = ["batch", "run", str(SAMPLE_SET), "--pipeline", str(config), "--json"]
    else:
        args = ["pipeline", "run", str(config), "--json"]
    assert main(args) == 0
    payload = json.loads(capsys.readouterr().out.splitlines()[-1])
    result = payload["results"][0] if command == "batch" else payload
    manifest = Path(result["manifest"])
    assert manifest == (tmp_path / expected / "eegprep_manifest.json").resolve()
    assert manifest.is_file()
    assert (home / "custom" / "qc.json").is_file()
    if directory == "~/tout":
        assert not (tmp_path / "~").exists()


def test_pipeline_run_writes_qc_report_and_manifest(tmp_path):
    config_path = _write_pipeline_config(
        tmp_path,
        steps=[{"name": "qc"}, {"name": "report", "format": "html"}],
    )

    result = run_pipeline_config(config_path)

    assert result["status"] == "ok"
    assert (tmp_path / "out" / "qc.json").is_file()
    assert (tmp_path / "out" / "report.html").is_file()
    manifest_path = tmp_path / "out" / "eegprep_manifest.json"
    assert manifest_path.is_file()
    stored_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert {item["path"] for item in stored_manifest["output_files"]} == {"qc.json", "report.html"}
    manifest = read_manifest(manifest_path)
    assert manifest["schema_version"] == "eegprep.manifest.v2"
    assert manifest["command"] == "pipeline run"
    assert {item["type"] for item in manifest["output_files"]} == {"json", "html_report"}
    assert all(Path(item["path"]).is_absolute() for item in manifest["input_files"] + manifest["output_files"])
    assert isinstance(result["qc"]["recommendations"], list)


def test_pipeline_run_resample_writes_dataset_manifest_and_history(tmp_path):
    config_path = _write_pipeline_config(
        tmp_path,
        steps=[{"name": "resample", "freq": 128}],
    )

    result = run_pipeline_config(config_path)

    assert result["status"] == "ok"
    assert (tmp_path / "out" / "eeglab_data_eegprep.set").is_file()
    manifest = read_manifest(tmp_path / "out" / "eegprep_manifest.json")
    assert "pop_resample" in manifest["history"]
    assert any(item["type"] == "eeglab_set" for item in manifest["output_files"])
    assert any("pop_resample" in item for item in result["history"])


@pytest.mark.parametrize("output", [{}, {"overwrite": "off"}, {"overwrite": "OFF"}])
def test_pipeline_refuses_existing_outputs_without_overwrite(tmp_path, output):
    config_path = _write_pipeline_config(
        tmp_path,
        steps=[{"name": "qc"}],
        output=output,
    )
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    existing_qc = output_dir / "qc.json"
    existing_qc.write_text("existing", encoding="utf-8")

    result = run_pipeline_config(config_path)

    assert result["status"] == "error"
    assert result["code"] == "OUTPUT_EXISTS"
    assert result["error"]["path"] == str(existing_qc)
    assert existing_qc.read_text(encoding="utf-8") == "existing"


def test_pipeline_filter_history_uses_modern_eegfiltnew(monkeypatch, tmp_path):
    calls = []

    def fake_pop_eegfiltnew(eeg, **kwargs):
        calls.append(kwargs)
        return eeg, "EEG = pop_eegfiltnew(EEG, 'locutoff', 1);"

    monkeypatch.setattr(transforms_cli, "pop_eegfiltnew", fake_pop_eegfiltnew)
    config_path = _write_pipeline_config(
        tmp_path,
        steps=[
            {
                "name": "filter",
                "highpass": 1.0,
                "lowpass": 40.0,
                "order": 128,
                "minphase": True,
                "usefftfilt": True,
            }
        ],
    )

    result = run_pipeline_config(config_path)

    assert result["status"] == "ok"
    assert calls == [
        {
            "locutoff": 1.0,
            "hicutoff": 40.0,
            "filtorder": 128,
            "plotfreqz": False,
            "minphase": True,
            "usefftfilt": True,
            "gui": False,
            "return_com": True,
        }
    ]
    assert "pop_eegfiltnew" in result["history"][0]


PIPELINE_FLAGS = [
    ({"name": "filter", "highpass": 1}, "minphase"),
    ({"name": "filter", "highpass": 1}, "usefftfilt"),
    ({"name": "rereference", "method": "channels", "channels": ["Cz"]}, "keep_ref"),
    ({"name": "rereference", "method": "channels", "channels": ["Cz"]}, "keepref"),
    ({"name": "ica", "maxsteps": 2}, "deterministic"),
    ({"name": "ica", "maxsteps": 2}, "reorder"),
]


def _apply_pipeline_step(tmp_path, eeg, step, input_path=SAMPLE_SET):
    config_path = _write_pipeline_config(tmp_path, steps=[step], input_path=input_path)
    result = validate_pipeline_config(config_path)
    assert result["status"] == "ok"
    normalized = result["validation"]["normalized_steps"][0]
    return transforms_cli.apply_transform(copy.deepcopy(eeg), normalized["name"], normalized["parameters"])


@pytest.mark.parametrize(("step", "key"), PIPELINE_FLAGS)
def test_pipeline_on_off_matches_boolean(tmp_path, step, key):
    eeg = load_dataset(SAMPLE_SET)

    def run(value):
        return _apply_pipeline_step(tmp_path, eeg, {**step, key: value})

    off = run(False)
    on = run(True)
    assert off.history != on.history
    default = on if step["name"] == "ica" else off
    for value, expected in [("off", off), ("OFF", off), ("on", on), ("On", on), (None, default)]:
        actual = run(value)
        np.testing.assert_array_equal(actual.eeg["data"], expected.eeg["data"])
        assert actual.history == expected.history


@pytest.mark.parametrize(("step", "key"), [*PIPELINE_FLAGS, ({"name": "rereference"}, "refica")])
@pytest.mark.parametrize("value", ["no", "false", "true", "", 0, 1])
def test_pipeline_rejects_invalid_flags(tmp_path, step, key, value):
    config_path = _write_pipeline_config(tmp_path, steps=[{**step, key: value}])
    result = validate_pipeline_config(config_path)
    assert result["code"] == "CONFIG_SCHEMA_ERROR"
    assert [error["path"] for error in result["error"]["details"]["errors"]] == [f"steps[0].{key}"]


def test_pipeline_refica_boolean_matches_string(tmp_path):
    input_path = SAMPLE_SET.with_name("eeglab_data_epochs_ica.set")
    eeg = load_dataset(input_path)

    def run(value):
        step = {"name": "rereference", "method": "average", "refica": value}
        return _apply_pipeline_step(tmp_path, eeg, step, input_path)

    off = run("off")
    on = run("on")
    assert not np.array_equal(off.eeg["icawinv"], on.eeg["icawinv"])
    for value, expected in [(False, off), (True, on)]:
        actual = run(value)
        assert actual.history == expected.history
        np.testing.assert_array_equal(actual.eeg["icawinv"], expected.eeg["icawinv"])


def test_pipeline_overwrite_on_replaces_existing_output(tmp_path):
    config_path = _write_pipeline_config(tmp_path, steps=[{"name": "qc"}], output={"overwrite": "on"})
    existing_qc = tmp_path / "out" / "qc.json"
    existing_qc.parent.mkdir()
    existing_qc.write_text("existing", encoding="utf-8")

    result = run_pipeline_config(config_path)

    assert result["status"] == "ok"
    assert json.loads(existing_qc.read_text(encoding="utf-8")) == result["qc"]


@pytest.mark.parametrize("value", ["no", 1, ""])
def test_pipeline_rejects_invalid_overwrite(tmp_path, value):
    config_path = _write_pipeline_config(tmp_path, steps=[{"name": "qc"}], output={"overwrite": value})
    result = validate_pipeline_config(config_path)
    assert result["code"] == "CONFIG_SCHEMA_ERROR"
    assert [error["path"] for error in result["error"]["details"]["errors"]] == ["output.overwrite"]


def test_qc_metrics_include_agent_recommendation_codes_for_bad_events():
    eeg = {
        "data": np.zeros((2, 10)),
        "nbchan": 2,
        "pnts": 10,
        "trials": 1,
        "srate": 100,
        "xmin": 0,
        "xmax": 0.09,
        "chanlocs": [
            {"labels": "Fz", "X": 0.0, "Y": 1.0, "Z": 0.0},
            {"labels": "Cz", "X": 0.0, "Y": 0.0, "Z": 1.0},
        ],
        "event": [{"type": "target", "latency": 0}],
    }

    metrics = compute_qc_metrics(eeg)

    codes = {item["code"] for item in metrics["recommendations"]}
    assert "INVALID_EVENT_LATENCY" in codes
    assert "FLAT_CHANNELS_DETECTED" in codes
    assert metrics["events"]["invalid_latency_indices"] == [1]
    assert metrics["data_quality"]["flat_channel_indices"] == [1, 2]
    assert metrics["events"]["index_base"] == 1


def test_pipeline_channel_indices_are_eeglab_facing_one_based():
    assert _channel_indices([1, "2", "Cz"]) == [0, 1, "Cz"]


def test_report_and_qc_report_write_html_and_manifests(tmp_path):
    report_result = report_dataset(
        SAMPLE_SET,
        tmp_path / "dataset_report.html",
        manifest_path=tmp_path / "dataset_report.manifest.json",
    )
    qc_result = qc_report_dataset(
        SAMPLE_SET,
        tmp_path / "qc_report.html",
        manifest_path=tmp_path / "qc_report.manifest.json",
    )

    assert report_result["status"] == "ok"
    assert qc_result["status"] == "ok"
    assert "EEGPrep Report" in (tmp_path / "dataset_report.html").read_text(encoding="utf-8")
    assert "EEGPrep QC Report" in (tmp_path / "qc_report.html").read_text(encoding="utf-8")
    assert read_manifest(tmp_path / "dataset_report.manifest.json")["command"] == "report"
    assert read_manifest(tmp_path / "qc_report.manifest.json")["command"] == "qc report"


def _write_pipeline_config(tmp_path, *, steps, input_path=SAMPLE_SET, output=None):
    config_path = tmp_path / "pipeline.yaml"
    config = {
        "schema_version": "eegprep.pipeline.v1",
        "input": {"path": str(input_path), "format": "eeglab"},
        "output": {"directory": str(tmp_path / "out"), **(output or {})},
        "steps": steps,
    }
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    return config_path
