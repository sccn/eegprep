"""Keep the CI and release workflows consistent with the rest of the repository.

These tests read ``test.yml``, ``release.yml``, ``amica-comparison.yml`` and ``uv.lock``
as data so a change that breaks one of the rules below fails here, in the fast suite,
instead of in a CI run or after a secret has already leaked to a job.
"""

from __future__ import annotations

import re
import tomllib
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS = REPO_ROOT / ".github" / "workflows"
AMICA_WORKFLOW = WORKFLOWS / "amica-comparison.yml"
RELEASE_WORKFLOW = WORKFLOWS / "release.yml"
TEST_WORKFLOW = WORKFLOWS / "test.yml"
UV_LOCK = REPO_ROOT / "uv.lock"


def _locked_linux_onnxruntime() -> str:
    """Version of the ``uv.lock`` onnxruntime entry that has a manylinux x86_64 wheel.

    The lock holds more than one onnxruntime entry once an Intel Mac marker splits the
    ``dev`` group, so the entry is chosen by its Linux wheel, not by its position.
    """
    lock = tomllib.loads(UV_LOCK.read_text(encoding="utf-8"))
    versions = [
        package["version"]
        for package in lock["package"]
        if package["name"] == "onnxruntime"
        and any("manylinux_2_28_x86_64" in wheel["url"] for wheel in package.get("wheels", []))
    ]
    assert len(versions) == 1, f"expected one Linux onnxruntime entry in uv.lock, got {versions}"
    return versions[0]


def test_release_smoke_tests_pin_the_locked_onnxruntime() -> None:
    """The wheel and sdist smoke tests run the onnxruntime the test suite validated."""
    pins = re.findall(r"onnxruntime==([0-9][0-9A-Za-z.]*)", RELEASE_WORKFLOW.read_text(encoding="utf-8"))
    assert len(pins) == 2, f"expected a pin in each of the wheel and sdist smoke tests, got {pins}"
    locked = _locked_linux_onnxruntime()
    assert pins == [locked, locked], f"release.yml pins {pins} but uv.lock resolves onnxruntime {locked}"


def test_release_checks_the_full_precision_network_against_the_report() -> None:
    """``release.yml`` compares ``iclabel.onnx`` with ``float32_model.sha256`` in the report."""
    text = RELEASE_WORKFLOW.read_text(encoding="utf-8")
    assert '["float32_model"]["sha256"]' in text, "release.yml does not read float32_model.sha256 from the report"
    hashed = re.search(r"sha256sum src/eegprep/plugins/ICLabel/iclabel\.onnx\b", text)
    assert hashed, "release.yml does not hash src/eegprep/plugins/ICLabel/iclabel.onnx"
    # The comparison must fail the build, mirroring the int8 check beside it.
    check = text[hashed.start() :]
    assert re.search(
        r'if \[ "\$float32_model_sha256" != "\$report_float32_sha256" \]; then\s+echo "::error::.*exit 1', check
    ), "release.yml does not fail when iclabel.onnx differs from the report"


def _test_workflow() -> dict:
    return yaml.safe_load(TEST_WORKFLOW.read_text(encoding="utf-8"))


def test_slow_amica_comparison_runs_only_in_its_own_workflow() -> None:
    test_file = "tests/test_pop_runica_pamica.py"
    node_id = rf"{re.escape(test_file)}::(\w+)(?=\s|$)"
    deselected = re.findall(rf"--deselect\s+{node_id}", TEST_WORKFLOW.read_text(encoding="utf-8"))
    selected = re.findall(rf"\bpytest\s+{node_id}", AMICA_WORKFLOW.read_text(encoding="utf-8"))
    assert len(selected) == 1
    assert deselected == selected

    test_source = (REPO_ROOT / test_file).read_text(encoding="utf-8")
    assert re.search(rf"^def {selected[0]}\(", test_source, re.MULTILINE)


def _pyodide_checkout() -> dict:
    steps = _test_workflow()["jobs"]["pyodide"]["steps"]
    checkouts = [step for step in steps if str(step.get("uses", "")).startswith("actions/checkout@")]
    assert len(checkouts) == 1, "the pyodide job should check the repository out exactly once"
    return checkouts[0]


def test_test_workflow_has_no_workflow_level_secret() -> None:
    """A workflow-level ``env`` reaches every job, so no secret may live there."""
    workflow_env = _test_workflow().get("env") or {}
    leaked = {name: value for name, value in workflow_env.items() if "secrets." in str(value)}
    assert not leaked, f"test.yml exposes {sorted(leaked)} to every job"


def test_only_the_test_job_sees_the_matlab_license_token() -> None:
    holders = [name for name, job in _test_workflow()["jobs"].items() if "MLM_LICENSE_TOKEN" in (job.get("env") or {})]
    assert holders == ["test"]


def test_pyodide_job_holds_no_secret() -> None:
    """The harness installs PyPI packages without hash pins, so no step may name a secret."""
    job = _test_workflow()["jobs"]["pyodide"]
    assert "secrets." not in yaml.safe_dump(job)


def test_pyodide_job_waits_for_lint_and_is_bounded() -> None:
    job = _test_workflow()["jobs"]["pyodide"]
    needs = job.get("needs")
    assert "lint" in ([needs] if isinstance(needs, str) else needs or [])
    assert job.get("timeout-minutes") == 120


def test_pyodide_job_has_a_read_only_token_and_stores_no_git_credential() -> None:
    job = _test_workflow()["jobs"]["pyodide"]
    assert job.get("permissions") == {"contents": "read"}
    assert _pyodide_checkout().get("with", {}).get("persist-credentials") is False


def test_agent_workflows_wait_for_one_turn() -> None:
    """Every job must depend on the same gate, even through intermediate jobs."""
    environment = None
    for filename in (
        "test.yml",
        "docs.yml",
        "eeglab-reference.yml",
        "lean-wheel.yml",
        "synced-release.yml",
        AMICA_WORKFLOW.name,
    ):
        jobs = yaml.safe_load((WORKFLOWS / filename).read_text(encoding="utf-8"))["jobs"]
        assert "turn" in jobs, filename
        turn = jobs["turn"]
        assert "needs" not in turn, filename
        if environment is None:
            environment = turn["environment"]
            assert "agent-ci" in environment
        assert turn["environment"] == environment, filename

        gated = {"turn"}
        while True:
            previous = len(gated)
            for name, job in jobs.items():
                needs = job.get("needs", [])
                if gated.intersection([needs] if isinstance(needs, str) else needs):
                    gated.add(name)
            if len(gated) == previous:
                break
        assert gated == jobs.keys(), filename
