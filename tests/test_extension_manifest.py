"""Plugins declared by a manifest file (``eeglab_plugin.json``), read without running plugin code."""

from __future__ import annotations

from importlib import metadata, util
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import pytest

from eegprep import __version__
from eegprep.extension_manifest import ManifestError, installed_plugin_functions, parse_plugin_manifest
from eegprep.extension_runtime import ExtensionRuntime
from eegprep.extensions import PLUGIN_ENTRY_POINT_GROUP, ExtensionRegistry, ExtensionStatus
from eegprep.extras import PLUGIN_FUNCTIONS
from eegprep.functions.adminfunc.plugin_check import plugin_check
from eegprep.functions.adminfunc.eeglab_execmenu import _walk_menu_items
from eegprep.functions.guifunc import menu_actions
from eegprep.functions.guifunc.eeglab_menu import eeglab_menus
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.pophelp import pophelp_text
from eegprep.functions.guifunc.session import EEGPrepSession
from tests.fixtures import create_test_eeg, drive_file_dialog

EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "extensions" / "eeglab_example" / "src"
PACKAGE = "eeglab_example"


def _registry(
    src: Path, monkeypatch: pytest.MonkeyPatch, value: str = f"{PACKAGE}:eeglab_plugin.json"
) -> ExtensionRegistry:
    monkeypatch.syspath_prepend(str(src))
    _forget_package(monkeypatch)
    entry_point = metadata.EntryPoint("example", value, PLUGIN_ENTRY_POINT_GROUP)
    return ExtensionRegistry(
        include_bundled=False,
        entry_points_provider=lambda group: (entry_point,) if group == PLUGIN_ENTRY_POINT_GROUP else (),
    )


def _forget_package(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in [name for name in sys.modules if name.split(".")[0] == PACKAGE]:
        monkeypatch.delitem(sys.modules, name)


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


def test_a_function_without_the_pop_prefix_is_accepted_next_to_its_pop_function(tmp_path, monkeypatch) -> None:
    shutil.copytree(EXAMPLE / PACKAGE, tmp_path / PACKAGE)
    manifest_file = tmp_path / PACKAGE / "eeglab_plugin.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["functions"].append({"name": "example_gain", "target": f"{PACKAGE}.pop_example_gain:pop_example_gain"})
    manifest_file.write_text(json.dumps(manifest))
    (tmp_path / PACKAGE / "help" / "example_gain.md").write_text("EXAMPLE_GAIN - multiply the data by a gain.\n")

    (record,) = _registry(tmp_path, monkeypatch).discover()

    assert record.status == ExtensionStatus.INSTALLED, record.errors
    assert [function.name for function in record.spec.pop_functions] == ["pop_example_gain"]
    assert [action.name for action in record.spec.actions] == ["pop_example_gain", "example_gain"]
    assert [menu.action for menu in record.spec.menus] == ["pop_example_gain"]


@pytest.mark.parametrize(
    "value", [PACKAGE, f"{PACKAGE}:pop_example_gain", f"{PACKAGE}.pop_example_gain:pop_example_gain"]
)
def test_an_entry_that_names_code_instead_of_a_manifest_file_runs_no_plugin_code(value, tmp_path, monkeypatch) -> None:
    (record,) = _registry(EXAMPLE, monkeypatch, value).discover()

    assert record.status == ExtensionStatus.INVALID_SPEC
    assert "eeglab_plugin.json" in " ".join(record.errors)
    assert PACKAGE not in sys.modules

    # the same entry as an installer writes it: import eegprep must not fail on it, nor import the plugin
    _write_metadata(tmp_path, monkeypatch, value=value)

    assert "pop_example_gain" not in installed_plugin_functions(__version__)
    assert PACKAGE not in sys.modules


def _write_metadata(
    folder: Path, monkeypatch: pytest.MonkeyPatch, *, value: str = f"{PACKAGE}:eeglab_plugin.json", requires=()
) -> None:
    """Write what an installer leaves beside the package: its name, requirements and entry point."""
    dist_info = folder / f"{PACKAGE}-0.1.0.dist-info"
    dist_info.mkdir()
    lines = ["Metadata-Version: 2.1", f"Name: {PACKAGE}", "Version: 0.1.0", *(f"Requires-Dist: {r}" for r in requires)]
    (dist_info / "METADATA").write_text("\n".join(lines) + "\n")
    (dist_info / "entry_points.txt").write_text(f"[{PLUGIN_ENTRY_POINT_GROUP}]\nexample = {value}\n")
    monkeypatch.syspath_prepend(str(folder))


def _installed_record(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, requires: tuple[str, ...]):
    monkeypatch.syspath_prepend(str(EXAMPLE))
    _write_metadata(tmp_path, monkeypatch, requires=requires)
    (record,) = [r for r in ExtensionRegistry(include_bundled=False).discover() if r.package_name == PACKAGE]
    return record


def test_dialog_help_follows_a_function_moved_to_a_plugin(tmp_path, monkeypatch):
    _installed_record(tmp_path, monkeypatch, ())
    monkeypatch.setitem(PLUGIN_FUNCTIONS, "pop_example_gain", PACKAGE)

    text, source = pophelp_text("pop_example_gain")

    assert "pop_example_gain" in text
    assert source.endswith("help/pop_example_gain.md")


def test_a_requirement_of_an_extra_does_not_hide_the_plugin(tmp_path, monkeypatch) -> None:
    record = _installed_record(tmp_path, monkeypatch, ('eegprep>=99; extra == "future"', "eegprep>=0.5"))

    assert record.status == ExtensionStatus.INSTALLED, record.errors
    assert "pop_example_gain" in installed_plugin_functions(__version__)


@pytest.mark.parametrize(
    ("platform", "status"),
    [(sys.platform, ExtensionStatus.MISSING_DEPENDENCY), ("another_system", ExtensionStatus.INSTALLED)],
)
def test_a_dependency_with_a_condition_counts_where_the_condition_holds(
    platform, status, tmp_path, monkeypatch
) -> None:
    requires = (f'eegprep_no_such_package; sys_platform == "{platform}"',)

    assert _installed_record(tmp_path, monkeypatch, requires).status == status


def test_the_check_fails_a_plugin_named_like_a_bundled_one(tmp_path, monkeypatch) -> None:
    shutil.copytree(EXAMPLE / PACKAGE, tmp_path / PACKAGE)
    manifest_file = tmp_path / PACKAGE / "eeglab_plugin.json"
    manifest_file.write_text(json.dumps(json.loads(manifest_file.read_text()) | {"name": "ICLabel"}))
    _write_metadata(tmp_path, monkeypatch)
    _forget_package(monkeypatch)

    check = plugin_check(PACKAGE)

    # EEGPrep's menus would leave this plugin out, so the check must not pass it
    assert not check.ok
    assert "ICLabel" in " ".join(check.errors)


@pytest.mark.parametrize(
    ("kind", "field", "value"),
    [
        ("process", "file_title", "Pick"),
        ("export", "file_title", "Pick"),
        ("process", "file_patterns", ["*.csv"]),
        ("export", "file_patterns", ["*.csv"]),
        ("import", "file_title", None),
        ("import", "file_title", "   "),
        ("import", "file_patterns", "*.csv"),
        ("import", "file_patterns", []),
        ("import", "file_patterns", ["*.csv", 1]),
        ("import", "file_patterns", [""]),
        ("import", "file_patterns", ["*.csv *.tsv"]),
        ("import", "file_patterns", ["*.csv;*.tsv"]),
        ("import", "file_patterns", ["(*.csv"]),
        ("import", "file_patterns", ["*.csv)"]),
    ],
)
def test_invalid_file_dialog_settings(kind, field, value):
    root = EXAMPLE / PACKAGE
    manifest = json.loads((root / "eeglab_plugin.json").read_text())
    manifest["functions"][0].update(kind=kind, **{field: value})
    with pytest.raises(ManifestError, match=field):
        parse_plugin_manifest(manifest, package=PACKAGE, root=root)


@pytest.mark.parametrize(
    ("package", "settings", "title", "patterns"),
    [
        (PACKAGE, {}, "", ()),
        ("eeglab_neuroscanio", {"file_title": "Pick"}, "Pick", ("*.CNT", "*.cnt")),
        ("eeglab_neuroscanio", {"file_patterns": ["*.dat"]}, "Choose a CNT file -- pop_loadcnt()", ("*.dat",)),
    ],
)
def test_import_dialog_defaults_follow_target_and_fill_only_missing_fields(
    tmp_path, monkeypatch, package, settings, title, patterns
):
    root = tmp_path / package
    (root / "help").mkdir(parents=True)
    (root / "__init__.py").write_text("raise AssertionError('imported during discovery')")
    (root / "help" / "pop_loadcnt.md").write_text("Read a recording.")
    function = {"name": "pop_loadcnt", "target": f"{package}.pop_loadcnt:pop_loadcnt", "kind": "import", **settings}
    manifest = {"manifest_version": 1, "name": "example", "functions": [function]}
    (root / "eeglab_plugin.json").write_text(json.dumps(manifest))
    monkeypatch.delitem(sys.modules, package, raising=False)

    (record,) = _registry(tmp_path, monkeypatch, f"{package}:eeglab_plugin.json").discover()

    assert record.status == ExtensionStatus.INSTALLED, record.errors
    assert package not in sys.modules
    assert record.spec is not None
    (action,) = record.spec.actions
    assert (action.file_title, action.file_patterns) == (title, patterns)


@pytest.mark.parametrize(
    ("name", "title", "name_filter"),
    [
        ("pop_loadcnt", "Choose a CNT file -- pop_loadcnt()", "Files (*.CNT *.cnt);;All files (*)"),
        ("pop_loadeeg", "Choose an EEG file -- pop_loadeeg()", "Files (*.eeg *.EEG);;All files (*)"),
    ],
)
def test_neuroscan_import_dialog(name, title, name_filter, qt_dialogs, monkeypatch):
    if util.find_spec("eeglab_neuroscanio") is None:
        pytest.skip("eeglab_neuroscanio is not installed")
    runtime = ExtensionRuntime.discover()
    session = EEGPrepSession()
    session.store_current(create_test_eeg(2, 10), new=True)
    session.add_history("EEG = pop_loadset('original.set');")
    original = session.EEG
    dispatcher = MenuActionDispatcher(session, extension_runtime=runtime, native_file_dialogs=False)
    calls = drive_file_dialog(qt_dialogs, monkeypatch, menu_actions, None)

    dispatcher._run_extension_action(runtime.action(name), name, "", None)

    assert calls == [(title, "", name_filter, "open", False)]
    assert session.ALLEEG == [original]
    assert session.CURRENTSET == [1]
    assert session.ALLCOM == ["EEG = pop_loadset('original.set');"]
    assert session.LASTCOM == session.ALLCOM[0]


@pytest.mark.parametrize("all_menus", [False, True])
def test_manifest_importers_share_the_tagged_submenu(tmp_path, monkeypatch, all_menus) -> None:
    root = tmp_path / PACKAGE
    shutil.copytree(EXAMPLE / PACKAGE, root)
    manifest_file = root / "eeglab_plugin.json"
    manifest = json.loads(manifest_file.read_text())
    readers = [("Example CSV", "pop_example_csv"), ("Example text", "pop_example_text")]
    for label, name in readers:
        (root / f"{name}.py").write_text(_IMPORT_FUNCTION.replace("pop_example_import", name))
        (root / "help" / f"{name}.md").write_text(label)
        manifest["functions"].append(
            {
                "name": name,
                "target": f"{PACKAGE}.{name}:{name}",
                "menu": ["File", "Import data"],
                "label": label,
                "kind": "import",
            }
        )
    manifest_file.write_text(json.dumps(manifest))
    runtime = ExtensionRuntime.from_records(_registry(tmp_path, monkeypatch).discover())

    menus = eeglab_menus(all_menus=all_menus, extension_runtime=runtime)
    items = _walk_menu_items(menus)
    outer = next(item for item in items if item.label == "Import data")
    inner = next(item for item in outer.children if item.tag == "import data")
    assert [(item.label, item.action) for item in inner.children[-2:]] == readers
    assert [item.origin for item in inner.children[-2:]] == ["extension:example", "extension:example"]
    assert [item.separator for item in inner.children[-2:]] == [True, False]
    for label, name in readers:
        assert sum(item.label == label for item in items) == 1
        assert sum(item.action == name for item in items) == 1
    assert [item.label for item in outer.children] == [
        "Using EEGPrep functions and plugins",
        "Using the BIOSIG interface",
        "Using the MNE-IO interface",
        "Troubleshooting data formats...",
    ]


_IMPORT_FUNCTION = """
import numpy as np

def pop_example_import(filename, *, gui=False, return_com=False):
    data = np.loadtxt(filename, delimiter=",", ndmin=2)
    EEG = {"setname": "imported", "data": data, "nbchan": data.shape[0], "pnts": data.shape[1], "trials": 1,
           "srate": 100.0, "xmin": 0.0, "xmax": (data.shape[1] - 1) / 100.0, "chanlocs": [], "event": [],
           "urevent": [], "epoch": [], "history": ""}
    command = f"EEG = pop_example_import({str(filename)!r});"
    EEG["etc"] = {"gui": gui}
    if str(filename).endswith("with_history.csv"):
        EEG["history"] = command
    return (EEG, command) if return_com else EEG
"""


@pytest.mark.parametrize("filename", ["recording.csv", "with_history.csv"])
def test_a_plugin_import_adds_a_dataset_and_keeps_the_one_loaded(tmp_path, monkeypatch, qt_dialogs, filename) -> None:
    root = tmp_path / PACKAGE
    shutil.copytree(EXAMPLE / PACKAGE, root)
    (root / "pop_example_import.py").write_text(_IMPORT_FUNCTION)
    (root / "help" / "pop_example_import.md").write_text("pop_example_import - import a CSV file.")
    manifest = json.loads((root / "eeglab_plugin.json").read_text())
    manifest["functions"].append(
        {
            "name": "pop_example_import",
            "target": f"{PACKAGE}.pop_example_import:pop_example_import",
            "menu": ["File", "Import data"],
            "label": "Example CSV file",
            "kind": "import",
            "file_title": "Open CSV",
            "file_patterns": ["*.csv", "*.CSV"],
        }
    )
    (root / "eeglab_plugin.json").write_text(json.dumps(manifest))
    csv_file = tmp_path / filename
    np.savetxt(csv_file, np.array([[5.0, 6.0, 7.0]]), delimiter=",")
    session = EEGPrepSession()
    unsaved = {"setname": "unsaved", "data": np.array([[1.0, 2.0], [3.0, 4.0]]), "nbchan": 2, "pnts": 2, "trials": 1,
               "srate": 100.0, "xmin": 0.0, "xmax": 0.01, "chanlocs": [], "event": [], "urevent": [], "epoch": []}  # fmt: skip
    session.store_current(unsaved, new=True)
    runtime = ExtensionRuntime.from_records(_registry(tmp_path, monkeypatch).discover())
    assert PACKAGE not in sys.modules
    dispatcher = MenuActionDispatcher(session, extension_runtime=runtime, native_file_dialogs=False)
    calls = drive_file_dialog(qt_dialogs, monkeypatch, menu_actions, csv_file)

    dispatcher.dispatch("pop_example_import")

    assert calls == [("Open CSV", "", "Files (*.csv *.CSV);;All files (*)", "open", False)]
    assert [eeg["setname"] for eeg in session.ALLEEG] == ["unsaved", "imported"]
    np.testing.assert_array_equal(session.ALLEEG[0]["data"], np.array([[1.0, 2.0], [3.0, 4.0]]))
    assert session.CURRENTSET == [2]
    assert session.ALLCOM[0] == f"EEG = pop_example_import({csv_file.as_posix()!r});"
    assert session.EEG["history"].count(session.ALLCOM[0]) == 1
    assert session.EEG["etc"]["gui"] is True
