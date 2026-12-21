"""Exercise the changelog workflow with real Towncrier and Git repositories."""

import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
CHANGELOG = Path("docs/source/changelog.rst")
CHANGES = Path("docs/changes")
INITIAL = ".. towncrier-draft-entries\n\n.. towncrier release notes start\n\nVersion 0.6.0\n=============\n"


def _git(repo, *args):
    subprocess.run(["git", *args], cwd=repo, check=True)


def _commit(repo):
    _git(repo, "add", ".")
    _git(repo, "-c", "user.name=Test", "-c", "user.email=test@example.org", "commit", "-m", "Test changes")


def test_repository_changelog_draft_renders():
    pytest.importorskip("towncrier")
    draft = subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--draft", "--version", "Unreleased"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    # After the first release the migrated entries belong in the published section.
    published = (REPO_ROOT / CHANGELOG).read_text().partition(".. towncrier release notes start")[2]
    for number in (391, 1215, 1226, 1234, 1266, 1271, 1285, 1286, 1296, 1299):
        assert f"(#{number})" in draft.stdout or f"(#{number})" in published
    for fragment in (REPO_ROOT / CHANGES).glob("[0-9]*.rst"):
        assert f"#{fragment.name.split('.')[0]}" in draft.stdout


def test_towncrier_template_and_sphinx_hook_lifecycle(tmp_path):
    pytest.importorskip("towncrier")
    _git(tmp_path, "init")
    shutil.copy(REPO_ROOT / "pyproject.toml", tmp_path)
    changes = tmp_path / CHANGES
    changes.mkdir(parents=True)
    for name in ("template.rst.jinja", "README.rst"):
        shutil.copy(REPO_ROOT / CHANGES / name, changes)
    (changes / "9901.bugfix.rst").write_text("First fix.\n")
    (changes / "9910.feature.rst").write_text("New feature.\n")
    changelog = tmp_path / CHANGELOG
    changelog.parent.mkdir()
    changelog.write_text(INITIAL)
    _commit(tmp_path)

    spec = importlib.util.spec_from_file_location("conf", REPO_ROOT / "docs/source/conf.py")
    assert spec and spec.loader
    conf = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(conf)
    source = [changelog.read_text()]
    conf._unreleased_changelog(None, "changelog", source, repo_root=tmp_path)
    bullets = "- New feature. (#9910)\n\n- First fix. (#9901)"
    assert f"Unreleased\n==========\n\n{bullets}" in source[0]
    assert changelog.read_text() == INITIAL

    subprocess.run(
        [sys.executable, "-m", "towncrier", "build", "--version", "0.7.0", "--yes"], cwd=tmp_path, check=True
    )
    source = [changelog.read_text()]
    assert f"Version 0.7.0\n=============\n\n{bullets}\n\nVersion 0.6.0" in source[0]
    assert {p.name for p in changes.iterdir()} == {"README.rst", "template.rst.jinja"}
    conf._unreleased_changelog(None, "changelog", source, repo_root=tmp_path)
    assert ".. towncrier-draft-entries" not in source[0]
    assert "Unreleased" not in source[0]
    assert "No significant changes" not in source[0]


def test_pre_commit_blocks_direct_changelog_edit_outside_release(tmp_path):
    _git(tmp_path, "init", "-b", "develop")
    shutil.copy(REPO_ROOT / "pre-commit.py", tmp_path)
    changelog = tmp_path / CHANGELOG
    changelog.parent.mkdir(parents=True)
    changelog.write_text(INITIAL)
    init = tmp_path / "src/eegprep/__init__.py"
    init.parent.mkdir(parents=True)
    init.write_text('__version__ = "0.6.0"\n')
    _commit(tmp_path)
    _git(tmp_path, "switch", "-c", "feature")

    def check(*args):
        return subprocess.run(
            [sys.executable, "pre-commit.py", *args], cwd=tmp_path, capture_output=True, text=True, check=False
        )

    changelog.write_text(INITIAL + "\nManual edit.\n")
    init.write_text(init.read_text() + "_LAZY_EXPORTS = {}\n")
    _git(tmp_path, "add", ".")
    assert check().returncode == 1
    _commit(tmp_path)
    blocked = check("--changed-from", "develop")
    assert blocked.returncode == 1
    assert "docs/changes/" in blocked.stdout

    changelog.write_text(INITIAL)
    (tmp_path / CHANGES).mkdir()
    (tmp_path / CHANGES / "1400.bugfix.rst").write_text("Fixed an error.\n")
    _commit(tmp_path)
    assert check("--changed-from", "develop").returncode == 0

    changelog.write_text(INITIAL + "\nRelease notes.\n")
    init.write_text('__version__ = "0.7.0"\n')
    _commit(tmp_path)
    assert check("--changed-from", "develop").returncode == 0
