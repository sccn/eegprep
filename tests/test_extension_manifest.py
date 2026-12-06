"""Plugins declared by a manifest file (``eeglab_plugin.json``), read without running plugin code."""

from __future__ import annotations

from importlib import metadata
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from eegprep.extensions import PLUGIN_ENTRY_POINT_GROUP, ExtensionRegistry, ExtensionStatus

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "extensions" / "eeglab_plugin_example" / "src"
PACKAGE = "eeglab_plugin_example"


def _registry(src: Path, monkeypatch: pytest.MonkeyPatch) -> ExtensionRegistry:
    monkeypatch.syspath_prepend(str(src))
    for name in [name for name in sys.modules if name.split(".")[0] == PACKAGE]:
        monkeypatch.delitem(sys.modules, name)
    entry_point = metadata.EntryPoint("example", f"{PACKAGE}:eeglab_plugin.json", PLUGIN_ENTRY_POINT_GROUP)
    return ExtensionRegistry(
        include_bundled=False,
        entry_points_provider=lambda group: (entry_point,) if group == PLUGIN_ENTRY_POINT_GROUP else (),
    )


def test_manifest_plugin_is_registered_without_importing_its_code(monkeypatch: pytest.MonkeyPatch) -> None:
    (record,) = _registry(EXAMPLE, monkeypatch).discover()

    assert record.status == ExtensionStatus.INSTALLED, record.errors
    assert PACKAGE not in sys.modules
    spec = record.spec
    assert (spec.name, spec.display_name) == ("example", "Example plugin")
    assert [(menu.path, menu.label, menu.action) for menu in spec.menus] == [
        (("Tools", "Example plugin"), "Apply gain", "pop_example_gain")
    ]
    assert "pop_example_gain" in spec.help_resources[0].read_text()
    assert PACKAGE not in sys.modules

    pop_example_gain = spec.pop_functions[0].load()
    output, command = pop_example_gain({"data": np.ones((2, 3))}, 2, return_com=True)
    np.testing.assert_array_equal(output["data"], np.full((2, 3), 2.0))
    assert command == "EEG = pop_example_gain(EEG, 2);"


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda m, root: (root / "help" / "pop_example_gain.md").unlink(), "help/pop_example_gain.md"),
        (lambda m, root: m["functions"][0].update(target="os.path:join"), "must be inside the package"),
        (lambda m, root: m.update(manifest_version=99), "manifest_version"),
        (lambda m, root: m["functions"][0].pop("label"), "label"),
    ],
)
def test_broken_manifest_is_reported_not_loaded(change, message, tmp_path, monkeypatch) -> None:
    shutil.copytree(EXAMPLE / PACKAGE, tmp_path / PACKAGE)
    manifest_file = tmp_path / PACKAGE / "eeglab_plugin.json"
    manifest = json.loads(manifest_file.read_text())
    change(manifest, tmp_path / PACKAGE)
    manifest_file.write_text(json.dumps(manifest))

    (record,) = _registry(tmp_path, monkeypatch).discover()

    assert record.status == ExtensionStatus.INVALID_SPEC
    assert message in " ".join(record.errors)
    assert PACKAGE not in sys.modules
