from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest
import yaml

from eegprep.cli.core import EEGPrepCLIError, command_error, emit_command_result
from tests.fixtures import SAMPLE_DATASET_PATH


ROOT = Path(__file__).resolve().parents[1]


def _run_cli(*args: str, cwd: Path = ROOT) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env["PYTHONPATH"] = f"{ROOT / 'src'}{os.pathsep}{env.get('PYTHONPATH', '')}"
    return subprocess.run(
        [sys.executable, "-m", "eegprep.cli", *args],
        cwd=cwd,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _json_stdout(result: subprocess.CompletedProcess[str]) -> dict:
    return json.loads(result.stdout)


def test_batch_run_relative_output_dir_resolves_from_cwd(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = config_dir / "pipeline.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": "eegprep.pipeline.v1",
                "input": {"path": str(SAMPLE_DATASET_PATH), "format": "eeglab"},
                "output": {"directory": "fromfile"},
                "steps": [{"name": "qc"}],
            }
        ),
        encoding="utf-8",
    )

    result = _run_cli(
        "batch",
        "run",
        str(SAMPLE_DATASET_PATH),
        "--pipeline",
        str(config),
        "--output-dir",
        "out",
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    payload = _json_stdout(result)
    assert payload["status"] == "ok"
    output_dir = tmp_path / "out" / SAMPLE_DATASET_PATH.stem
    manifest = output_dir / "eegprep_manifest.json"
    assert manifest.is_file()
    assert (output_dir / "qc.json").is_file()
    assert Path(payload["results"][0]["manifest"]).resolve() == manifest.resolve()


def test_batch_run_output_dir_keeps_config_relative_qc_path(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = config_dir / "pipeline.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": "eegprep.pipeline.v1",
                "input": {"path": str(SAMPLE_DATASET_PATH), "format": "eeglab"},
                "output": {"directory": "fromfile", "qc": "custom/qc.json"},
                "steps": [{"name": "qc"}],
            }
        ),
        encoding="utf-8",
    )
    output_dir = tmp_path / "out"

    result = _run_cli(
        "batch",
        "run",
        str(SAMPLE_DATASET_PATH),
        "--pipeline",
        str(config),
        "--output-dir",
        str(output_dir),
        "--json",
        cwd=tmp_path,
    )

    assert result.returncode == 0, result.stderr
    payload = _json_stdout(result)
    assert payload["status"] == "ok"
    manifest = output_dir / SAMPLE_DATASET_PATH.stem / "eegprep_manifest.json"
    assert manifest.is_file()
    assert Path(payload["results"][0]["manifest"]).resolve() == manifest.resolve()
    assert (config_dir / "custom" / "qc.json").is_file()


def test_batch_run_without_output_dir_preserves_config_relative_outputs(tmp_path):
    config_dir = tmp_path / "configs"
    config_dir.mkdir()
    config = config_dir / "pipeline.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": "eegprep.pipeline.v1",
                "input": {"path": str(SAMPLE_DATASET_PATH), "format": "eeglab"},
                "output": {"directory": "relative-out"},
                "steps": [{"name": "qc"}],
            }
        ),
        encoding="utf-8",
    )

    result = _run_cli("batch", "run", str(SAMPLE_DATASET_PATH), "--pipeline", str(config), "--json")

    assert result.returncode == 0, result.stderr
    payload = _json_stdout(result)
    assert payload["status"] == "ok"
    assert (config_dir / "relative-out" / "qc.json").is_file()
    assert Path(payload["results"][0]["manifest"]).is_file()


@pytest.mark.parametrize(
    ("overwrite", "extra_args", "expected_error"),
    [
        (True, (), None),
        ("off", (), "OUTPUT_EXISTS"),
        ("no", (), "CONFIG_SCHEMA_ERROR"),
        ("off", ("--overwrite",), None),
    ],
)
def test_batch_run_honors_pipeline_output_overwrite(tmp_path, overwrite, extra_args, expected_error):
    config = tmp_path / "pipeline.yaml"
    output_dir = tmp_path / "out"
    existing_qc = output_dir / SAMPLE_DATASET_PATH.stem / "qc.json"
    existing_qc.parent.mkdir(parents=True)
    existing_qc.write_text("stale", encoding="utf-8")
    config.write_text(
        yaml.safe_dump(
            {
                "schema_version": "eegprep.pipeline.v1",
                "input": {"path": str(SAMPLE_DATASET_PATH), "format": "eeglab"},
                "output": {"directory": str(output_dir), "overwrite": overwrite},
                "steps": [{"name": "qc"}],
            }
        ),
        encoding="utf-8",
    )

    result = _run_cli(
        "batch",
        "run",
        str(SAMPLE_DATASET_PATH),
        "--pipeline",
        str(config),
        "--output-dir",
        str(output_dir),
        "--json",
        *extra_args,
    )

    payload = _json_stdout(result)
    if expected_error is None:
        assert result.returncode == 0, result.stderr
        assert payload["status"] == "ok"
        assert json.loads(existing_qc.read_text(encoding="utf-8")) == payload["results"][0]["pipeline_result"]["qc"]
    else:
        assert result.returncode == 1, result.stderr
        assert payload["results"][0]["error"]["code"] == expected_error
        assert existing_qc.read_text(encoding="utf-8") == "stale"


def test_batch_run_reports_yaml_syntax_error(tmp_path):
    config = tmp_path / "bad.yaml"
    config.write_text("schema_version: [unclosed\n", encoding="utf-8")

    result = _run_cli("batch", "run", str(SAMPLE_DATASET_PATH), "--pipeline", str(config), "--json")

    assert result.returncode == 1, result.stderr
    payload = _json_stdout(result)
    assert payload["code"] == "CONFIG_SCHEMA_ERROR"
    assert payload["path"] == str(config)


@pytest.mark.parametrize(
    "command", [("pipeline", "validate"), ("batch", "run", str(SAMPLE_DATASET_PATH), "--pipeline")]
)
def test_pipeline_file_requires_utf8(tmp_path, command):
    config = tmp_path / "enc.yaml"
    config.write_bytes(b"a: \xff\n")

    result = _run_cli(*command, str(config), "--json")

    assert result.returncode == 1, result.stderr
    payload = _json_stdout(result)
    assert payload["status"] == "error"
    assert payload["code"] == "CONFIG_SCHEMA_ERROR"
    error = payload["error"] if command[0] == "pipeline" else payload
    assert error["path"] == str(config)
    assert "Save the pipeline file as UTF-8" in error["suggestion"]


def test_migrate_convert_script_requires_utf8(tmp_path):
    script = tmp_path / "old.m"
    script.write_bytes(b"% caf\xe9\nEEG = pop_reref(EEG, []);\n")
    output = tmp_path / "out.yaml"

    result = _run_cli("migrate", "convert-script", str(script), "--output", str(output), "--json")

    assert result.returncode == 2, result.stdout
    payload = _json_stdout(result)
    assert payload["code"] == "UNSUPPORTED_FORMAT"
    assert payload["path"] == str(script)
    assert "UTF-8" in payload["suggestion"]
    assert not output.exists()


def test_structured_command_error_preserves_non_default_exit_code(capsys):
    error = EEGPrepCLIError("CONFIG_SCHEMA_ERROR", "bad config", exit_code=2)

    result = command_error("pipeline run", error)
    exit_code = emit_command_result(result, json_output=True)

    # A structured-result usage error (exit_code=2) must not be silently downgraded to 1, so the
    # structured path matches the exception path for the same error class.
    assert result["exit_code"] == 2
    assert exit_code == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["exit_code"] == 2
    assert payload["error"]["code"] == "CONFIG_SCHEMA_ERROR"


@pytest.mark.parametrize(
    ("section", "value", "use_output_dir"),
    [
        ("input", None, True),
        ("output", None, True),
        ("output", None, False),
        ("output", "out", True),
        ("output", ["a"], False),
    ],
)
def test_batch_run_rejects_non_mapping_input_or_output(tmp_path, section, value, use_output_dir):
    config = tmp_path / "pipeline.yaml"
    output_dir = tmp_path / "out"
    pipeline = {
        "schema_version": "eegprep.pipeline.v1",
        "input": {"path": str(SAMPLE_DATASET_PATH), "format": "eeglab"},
        "output": {"directory": str(output_dir)},
        "steps": [{"name": "qc"}],
    }
    pipeline[section] = value
    config.write_text(yaml.safe_dump(pipeline), encoding="utf-8")
    extra_args = ("--output-dir", str(output_dir)) if use_output_dir else ()

    result = _run_cli("batch", "run", str(SAMPLE_DATASET_PATH), "--pipeline", str(config), "--json", *extra_args)

    assert result.returncode == 1, result.stderr
    payload = _json_stdout(result)
    assert payload["code"] == "CONFIG_SCHEMA_ERROR"
    assert payload["message"].startswith(section)
    assert payload["path"] == str(config)
