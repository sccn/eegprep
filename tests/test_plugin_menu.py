"""Tests for bundled plugin inventory and manager behavior."""

from __future__ import annotations

import importlib
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from typing import Any

import pytest

import eegprep

from eegprep.extensions import ExtensionRecord, ExtensionSourceType, ExtensionSpec, ExtensionStatus
from eegprep.functions.adminfunc.plugin_menu import (
    OPTIONAL_READERS,
    _build_plugin_dialog,
    _details_html,
    bundled_plugins,
    ensure_reader_installed,
    format_plugin_menu,
    merge_server_plugins,
    plugin_actions,
    plugin_menu,
    plugin_status,
)
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.theme import EEGLAB_BACKGROUND
from eegprep.extensions import ExtensionRegistry
from tests.fixtures import questdlg2_button, questdlg2_text


def test_bundled_plugins_match_extension_registry_records() -> None:
    plugins = bundled_plugins()
    records = ExtensionRegistry(include_entry_points=False).discover()

    assert [plugin["plugin"] for plugin in plugins] == [record.name for record in records]
    assert [plugin["funcname"] for plugin in plugins] == [
        record.spec.pop_functions[0].name for record in records if record.spec is not None
    ]
    # Registry-owned metadata must come from the registry so it cannot drift.
    for plugin, record in zip(plugins, records):
        assert record.spec is not None
        assert plugin["description"] == record.spec.description
        assert plugin["version"] == record.spec.version
        assert plugin["tags"] == record.spec.capabilities


def test_plugin_status_supports_partial_and_exact_matches() -> None:
    partial_status, partial_names, partial_struct = plugin_status("label")
    exact_status, exact_names, exact_struct = plugin_status("ICLabel", exactmatch=True)
    missing_status, missing_names, missing_struct = plugin_status("external")

    assert partial_status == [1]
    assert partial_names == ["ICLabel"]
    assert partial_struct[0]["name"] == "ICLabel"
    assert exact_status == [1]
    assert exact_names == ["ICLabel"]
    assert exact_struct[0]["foldername"] == "ICLabel"
    assert missing_status == []
    assert missing_names == []
    assert missing_struct == []


def test_file_menu_plugin_action_uses_bundled_inventory_headlessly() -> None:
    session = EEGPrepSession()
    dispatcher = MenuActionDispatcher(session)

    dispatcher.dispatch("plugin_menu", parent=None)

    assert [plugin["plugin"] for plugin in session.PLUGINLIST] == [
        "clean_rawdata",
        "ICLabel",
        "firfilt",
        "dipfit",
        "EEG_BIDS",
        "neuroscanio",
        "BioSig",
        "MNE-IO",
    ]


def test_neuroscanio_plugin_status_and_top_level_exports() -> None:
    status, names, structs = plugin_status("neuroscanio", exactmatch=True)
    package = importlib.import_module("eegprep.plugins.neuroscanio")
    importlib.import_module("eegprep.functions.popfunc.pop_fileio")

    assert status == [1]
    assert names == ["neuroscanio"]
    assert structs[0]["foldername"] == "neuroscanio"
    assert structs[0]["funcname"] == "pop_loadcnt"
    assert "__getattr__" not in vars(package)
    assert "__all__" not in vars(package)
    assert eegprep.loadcnt is importlib.import_module("eegprep.plugins.neuroscanio.loadcnt").loadcnt
    assert eegprep.loadeeg is importlib.import_module("eegprep.plugins.neuroscanio.loadeeg").loadeeg
    assert eegprep.pop_loadcnt is importlib.import_module("eegprep.plugins.neuroscanio.pop_loadcnt").pop_loadcnt
    assert eegprep.pop_loadeeg is importlib.import_module("eegprep.plugins.neuroscanio.pop_loadeeg").pop_loadeeg
    assert all(callable(fn) for fn in (eegprep.loadcnt, eegprep.loadeeg, eegprep.pop_loadcnt, eegprep.pop_loadeeg))


def test_installed_only_private_extension_stays_visible() -> None:
    record = _record(
        "private_lab_extension",
        package_name="/Users/lab/src/private_lab_extension",
        spec_kwargs={
            "display_name": "Private Lab Extension",
            "description": "Local lab QA tools.",
            "maintainer": "Local EEG lab",
        },
    )

    plugin = plugin_menu(registry=_registry(record), include_bundled=False, show=False)[0]

    assert plugin["status"] == "installed"
    assert plugin["installed"] is True
    assert plugin["active"] is True
    assert plugin["install_commands"] == {}


def test_problem_registry_states_are_reported_headlessly() -> None:
    records = (
        _record("disabled_extension", status=ExtensionStatus.DISABLED, enabled=False),
        _record(
            "incompatible_extension",
            status=ExtensionStatus.INCOMPATIBLE,
            errors=("Extension requires EEGPrep >=999.0; current version is 0.2.23",),
        ),
        _record(
            "missing_dependency_extension",
            status=ExtensionStatus.MISSING_DEPENDENCY,
            errors=("Required dependency 'foo' is not installed",),
        ),
        ExtensionRecord(
            name="failed_extension",
            status=ExtensionStatus.FAILED_IMPORT,
            spec=None,
            source_type=ExtensionSourceType.UNKNOWN,
            package_name="eegprep-ext-failed",
            entry_point_name="failed",
            enabled=True,
            errors=("Entry point 'failed' failed to import: boom",),
        ),
    )

    plugins = plugin_menu(registry=_registry(*records), include_bundled=False, show=False)
    by_plugin = {plugin["plugin"]: plugin for plugin in plugins}

    assert by_plugin["disabled_extension"]["state_label"] == "Disabled"
    assert by_plugin["incompatible_extension"]["state_label"] == "Incompatible"
    assert by_plugin["missing_dependency_extension"]["state_label"] == "Missing dependency"
    assert by_plugin["failed_extension"]["state_label"] == "Failed"
    status, names, _structs = plugin_status("extension", registry=_registry(*records), include_bundled=False)
    assert names == [
        "disabled_extension",
        "incompatible_extension",
        "missing_dependency_extension",
        "failed_extension",
    ]
    assert status == [0, 0, 0, 0]


def test_gui_extension_manager_dialog_renders_details() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    record = _record(
        "lab_tools",
        spec_kwargs={"display_name": "Lab Tools", "description": "Local lab QA tools.", "maintainer": "SCCN"},
    )
    plugins = plugin_menu(registry=_registry(record), include_bundled=False, show=False)

    dialog = _build_plugin_dialog(plugins)
    app.processEvents()
    table = dialog.findChild(qt_widgets.QTableWidget, "extension_table")
    details = dialog.findChild(qt_widgets.QTextBrowser, "extension_details")

    assert table is not None
    assert details is not None
    assert table.rowCount() == 1
    assert "Lab Tools" in details.toPlainText()
    assert "Local lab QA tools." in details.toPlainText()
    dialog.close()


def test_gui_extension_manager_uses_eeglab_background() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    plugins = plugin_menu(registry=_registry(), include_bundled=False, show=False)

    dialog = _build_plugin_dialog(plugins)
    dialog.show()
    app.processEvents()
    margin_pixel = dialog.grab().toImage().pixelColor(2, 2)

    assert margin_pixel.name() == EEGLAB_BACKGROUND
    dialog.close()


def test_gui_extension_manager_uses_the_font_size_of_the_other_dialogs() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_gui = pytest.importorskip("PySide6.QtGui")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    plugins = plugin_menu(registry=_registry(_record("lab_tools")), include_bundled=False, show=False)

    dialog = _build_plugin_dialog(plugins)
    dialog.show()
    app.processEvents()

    # _apply_eeglab_style gives every EEGPrep dialog 16 pixel text
    for kind in (qt_widgets.QTableWidget, qt_widgets.QTextBrowser, qt_widgets.QPushButton):
        for widget in dialog.findChildren(kind):
            assert qt_gui.QFontInfo(widget.font()).pixelSize() == 16, widget.objectName()
    subtitle = dialog.findChild(qt_widgets.QLabel, "extension_manager_subtitle")
    assert qt_gui.QFontInfo(subtitle.font()).pixelSize() == 16
    dialog.close()


def test_gui_extension_manager_keeps_the_text_selected_in_the_details() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_test = pytest.importorskip("PySide6.QtTest")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    plugins = plugin_menu(registry=_registry(_record("lab_tools")), include_bundled=False, show=False)
    dialog = _build_plugin_dialog(plugins)
    dialog.show()
    app.processEvents()
    details = dialog.findChild(qt_widgets.QTextBrowser, "extension_details")

    details.selectAll()
    qt_test.QTest.qWait(350)  # several ticks of the dialog's 100 ms timer

    assert details.textCursor().selectedText()
    dialog.close()


def test_server_list_is_merged_and_each_row_gets_its_actions() -> None:
    plugins = plugin_menu(
        registry=_registry(
            _record("iclabel", status=ExtensionStatus.BUNDLED, source_type=ExtensionSourceType.BUNDLED),
            _record("biopac", package_name="eeglab_plugin_biopac", spec_kwargs={"version": "1.1"}),
            _record("lab_tools", package_name="lab-tools", spec_kwargs={"version": "0.3"}),
        ),
        include_bundled=False,
        show=False,
    )
    listed = [
        {"plugin": "biopac", "pypi_name": "eeglab-plugin-biopac", "version": "1.2", "status": "update",
         "installed": "1.1", "description": "Import BIOPAC files.", "webdoc": "https://example.org/biopac",
         "requires_eegprep": ">=0.5"},
        {"plugin": "cgxio", "pypi_name": "eeglab_plugin_cgxio", "version": "1.0", "status": "notinstalled",
         "installed": "", "description": "CGX files.", "webdoc": "", "requires_eegprep": ">=0.5"},
        {"plugin": "future", "pypi_name": "eeglab_plugin_future", "version": "2.0", "status": "incompatible",
         "installed": "", "description": "", "webdoc": "", "requires_eegprep": ">=99"},
    ]  # fmt: skip

    merged = {plugin["plugin"]: plugin for plugin in merge_server_plugins(plugins, listed)}

    assert list(merged) == ["iclabel", "biopac", "lab_tools", "cgxio", "future"]
    assert plugin_actions(merged["iclabel"]) == set()  # bundled: updated with EEGPrep
    assert (merged["biopac"]["state_label"], plugin_actions(merged["biopac"])) == (
        "Update available",
        {"update", "remove"},
    )
    assert plugin_actions(merged["lab_tools"]) == {"remove"}  # installed by hand, not on the server
    assert (merged["cgxio"]["state_label"], merged["cgxio"]["version"]) == ("Not installed", "1.0")
    assert plugin_actions(merged["cgxio"]) == {"install"}
    assert "99" in merged["future"]["state_label"] and plugin_actions(merged["future"]) == set()
    assert merge_server_plugins(merged.values(), listed) == list(merged.values())  # merging twice changes nothing
    # the details give the command for an install without the window
    # with the version of the server, the one the Install and Update buttons install
    assert "pip install eeglab_plugin_cgxio==1.0<" in _details_html(merged["cgxio"])
    assert "pip install eeglab-plugin-biopac==1.2<" in _details_html(merged["biopac"])  # the server's spelling
    assert "pip install" not in _details_html(merged["iclabel"])
    assert "pip install" not in _details_html(merged["future"])  # no Install button, so no command either


@pytest.mark.parametrize(
    ("pypi_name", "listed_version"),
    [
        ("eeglab_plugin_cgxio; rm -rf ~", "1.0"),
        ("eeglab_plugin_cgxio", "1.0; rm -rf ~"),
        ("eeglab_plugin_cgxio", "new"),
        ("eeglab_plugin_cgxio", "1!2.0"),  # a valid version, but "!2" recalls a command in bash and zsh
    ],
)
def test_details_give_no_command_when_the_server_text_is_not_a_name_and_a_version(pypi_name, listed_version) -> None:
    listed = [
        {"plugin": "cgxio", "pypi_name": pypi_name, "version": listed_version, "status": "notinstalled",
         "installed": "", "description": "CGX files.", "webdoc": "", "requires_eegprep": ">=0.5"},
    ]  # fmt: skip

    (row,) = merge_server_plugins([], listed)

    assert plugin_actions(row) == {"install"}
    assert "pip install" not in _details_html(row)


def test_rows_follow_an_update_and_a_removal_before_the_server_list_is_read_again() -> None:
    # what the server answered while biopac 1.1 was installed
    listed = [
        {"plugin": "biopac", "pypi_name": "eeglab-plugin-biopac", "version": "1.2", "status": "update",
         "installed": "1.1", "description": "", "webdoc": "", "requires_eegprep": ">=0.5"},
    ]  # fmt: skip

    def biopac_row(*records: ExtensionRecord) -> dict[str, Any]:
        rows = plugin_menu(registry=_registry(*records), include_bundled=False, show=False)
        return {plugin["plugin"]: plugin for plugin in merge_server_plugins(rows, listed)}["biopac"]

    updated = biopac_row(_record("biopac", package_name="eeglab_plugin_biopac", spec_kwargs={"version": "1.2"}))
    removed = biopac_row()

    assert (updated["state_label"], plugin_actions(updated)) == ("Installed", {"remove"})
    assert (removed["state_label"], plugin_actions(removed)) == ("Not installed", {"install"})


class _Registry:
    def __init__(self, *records: ExtensionRecord) -> None:
        self.records = tuple(records)

    def discover(self) -> tuple[ExtensionRecord, ...]:
        return self.records


def _registry(*records: ExtensionRecord) -> _Registry:
    return _Registry(*records)


def _record(
    name: str,
    *,
    status: ExtensionStatus = ExtensionStatus.INSTALLED,
    source_type: ExtensionSourceType = ExtensionSourceType.INSTALLED,
    package_name: str = "",
    enabled: bool = True,
    errors: tuple[str, ...] = (),
    spec_kwargs: dict[str, Any] | None = None,
) -> ExtensionRecord:
    spec_kwargs = dict(spec_kwargs or {})
    package_name = package_name or spec_kwargs.get("package_name") or f"eegprep-ext-{name.replace('_', '-')}"
    spec = ExtensionSpec(
        name=name,
        display_name=spec_kwargs.pop("display_name", name),
        version=spec_kwargs.pop("version", "1.0.0"),
        package_name=package_name,
        source_type=source_type,
        description=spec_kwargs.pop("description", ""),
        docs_url=spec_kwargs.pop("docs_url", ""),
        maintainer=spec_kwargs.pop("maintainer", ""),
        capabilities=spec_kwargs.pop("capabilities", ()),
        **spec_kwargs,
    )
    return ExtensionRecord(
        name=name,
        status=status,
        spec=spec,
        source_type=source_type,
        package_name=package_name,
        entry_point_name=name,
        enabled=enabled,
        errors=errors,
    )


def test_builtin_reader_offers_install_and_cancel_preserves_session(qt_dialogs):
    qt = qt_dialogs.qt
    plugins = plugin_menu(show=False)
    reader = next(p for p in plugins if p.get("reader_module") == "biosig")
    dialog = _build_plugin_dialog(plugins)
    dialog.show()
    table = dialog.findChild(qt.QtWidgets.QTableWidget, "extension_table")
    table.selectRow(plugins.index(reader))
    install = dialog.findChild(qt.QtWidgets.QPushButton, "install_reader")
    assert install.isVisible() == (not reader["reader_complete"])
    if not reader["reader_complete"]:
        prompts = []

        def decline():
            prompt = qt.QtWidgets.QApplication.activeModalWidget()
            prompts.append(questdlg2_text(prompt))
            questdlg2_button(prompt, "No").click()

        qt.QtCore.QTimer.singleShot(0, decline)
        assert not ensure_reader_installed("biosig", dialog, complete=True)
        system_library = {"linux": "sudo apt install libbiosig-dev", "darwin": "brew install biosig"}
        assert system_library.get(sys.platform, "") in prompts[0]
    dialog.close()


def test_mne_io_menu_needs_only_mne_and_manager_installs_every_reader(qt_dialogs, monkeypatch):
    pytest.importorskip("mne")
    calls = []

    def installed_version(name):
        if name == "antio":
            raise PackageNotFoundError(name)
        return version(name)

    def decline(prompt, title, *_buttons, **_kwargs):
        calls.append((title, prompt))
        return "No"

    monkeypatch.setattr("eegprep.functions.adminfunc.plugin_menu.version", installed_version)
    monkeypatch.setattr("eegprep.functions.adminfunc.plugin_menu.questdlg2", decline)
    # Import menu (Arno, November 28, 2026): MNE is enough, the other eight packages are not asked for.
    assert ensure_reader_installed("mne", None)
    assert calls == []
    # Extension Manager: every package of the mne-io extra.
    assert not ensure_reader_installed("mne", None, complete=True)
    assert len(calls) == 1 and "antio" in calls[0][1] and "pymatreader" in calls[0][1]


def test_mne_io_row_is_installed_when_mne_imports_and_offers_missing_readers(qt_dialogs, monkeypatch):
    pytest.importorskip("mne")

    def installed_version(name):
        if name == "antio":
            raise PackageNotFoundError(name)
        return version(name)

    monkeypatch.setattr("eegprep.functions.adminfunc.plugin_menu.version", installed_version)
    plugins = plugin_menu(show=False)
    reader = next(p for p in plugins if p.get("reader_module") == "mne")
    assert reader["installed"] and reader["state_label"] == "Partly installed"
    assert '"antio' in format_plugin_menu(plugins)

    dialog = _build_plugin_dialog(plugins)
    dialog.show()
    dialog.findChild(qt_dialogs.qt.QtWidgets.QTableWidget, "extension_table").selectRow(plugins.index(reader))
    assert dialog.findChild(qt_dialogs.qt.QtWidgets.QPushButton, "install_reader").isVisible()
    dialog.close()


def test_failed_reader_install_logs_full_output_and_shows_short_warning(qt_dialogs, monkeypatch, tmp_path, caplog):
    pkg_dir = tmp_path / "broken_reader"
    pkg_dir.mkdir()
    (pkg_dir / "pyproject.toml").write_text(
        '[build-system]\nrequires = []\nbuild-backend = "backend"\nbackend-path = ["."]\n',
        encoding="utf-8",
    )
    (pkg_dir / "backend.py").write_text(
        "def get_requires_for_build_wheel(*_a, **_k):\n"
        "    return []\n\n"
        "def build_wheel(*_a, **_k):\n"
        '    print("fatal error: missing_header.h file not found")\n'
        "    for idx in range(8):\n"
        '        print(f"trailing summary line {idx}")\n'
        "    raise SystemExit(1)\n",
        encoding="utf-8",
    )
    monkeypatch.setitem(
        OPTIONAL_READERS,
        "_broken_reader_test",
        ("BrokenReader", ("--no-index", "--no-build-isolation", "--no-deps", str(pkg_dir))),
    )
    qt = qt_dialogs.qt
    qt.QtWidgets.QApplication.instance() or qt.QtWidgets.QApplication([])
    qt.QtCore.QTimer.singleShot(
        0,
        lambda: questdlg2_button(qt.QtWidgets.QApplication.activeModalWidget(), "Yes").click(),
    )

    with caplog.at_level("WARNING", logger="eegprep.functions.adminfunc.plugin_menu"):
        assert not ensure_reader_installed("_broken_reader_test", None, complete=True)

    assert "fatal error: missing_header.h file not found" in caplog.text
    assert len(qt_dialogs.messages) == 1
    title, body = qt_dialogs.messages[0]
    assert title == "BrokenReader installation failed"
    assert "Installing BrokenReader failed." in body
    assert "fatal error: missing_header.h file not found" not in body
