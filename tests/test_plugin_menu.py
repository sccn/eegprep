"""Tests for bundled plugin inventory and manager behavior."""

from __future__ import annotations

import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import pytest

from eegprep.extensions import ExtensionRecord, ExtensionSourceType, ExtensionSpec, ExtensionStatus
from eegprep.extension_catalog import (
    INSTALL_TRUST_WARNING,
    CATALOG_KIND_MANAGER,
    ExtensionCatalog,
    ExtensionCatalogEntry,
    load_extension_catalog,
)
from eegprep.functions.adminfunc.plugin_menu import (
    _build_plugin_dialog,
    _command_text,
    bundled_plugins,
    format_plugin_menu,
    merge_server_plugins,
    plugin_actions,
    ensure_reader_installed,
    plugin_menu,
    plugin_status,
)
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.theme import EEGLAB_BACKGROUND
from eegprep.extensions import ExtensionRegistry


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
        "BioSig",
        "MNE-IO",
    ]


def test_catalog_only_extension_gets_safe_install_guidance() -> None:
    catalog = _catalog(
        ExtensionCatalogEntry(
            name="asr_tools",
            display_name="ASR Tools",
            version="1.2.0",
            package_name="eegprep-ext-asr-tools",
            description="Additional ASR reports.",
            maintainer="SCCN",
            docs_url="https://example.org/asr-tools",
            capabilities=("artifact", "report"),
        )
    )

    plugins = plugin_menu(registry=_registry(), catalog=catalog, include_bundled=False, show=False)

    assert len(plugins) == 1
    plugin = plugins[0]
    assert plugin["status"] == "curated"
    assert plugin["installed"] is False
    assert plugin["catalog_status"] == "catalog_only"
    assert plugin["install_commands"]["uv"] == "uv add eegprep-ext-asr-tools"
    assert plugin["install_commands"]["pip"] == "pip install eegprep-ext-asr-tools"
    assert plugin["trust_warning"] == INSTALL_TRUST_WARNING
    status, names, structs = plugin_status("asr", registry=_registry(), catalog=catalog, include_bundled=False)
    assert status == [0]
    assert names == ["asr_tools"]
    assert structs[0]["install_commands"]["uv"] == "uv add eegprep-ext-asr-tools"


def test_installed_only_private_extension_stays_visible_without_catalog() -> None:
    record = _record(
        "private_lab_extension",
        package_name="/Users/lab/src/private_lab_extension",
        spec_kwargs={
            "display_name": "Private Lab Extension",
            "description": "Local lab QA tools.",
            "maintainer": "Local EEG lab",
        },
    )

    plugin = plugin_menu(registry=_registry(record), catalog=_catalog(), include_bundled=False, show=False)[0]

    assert plugin["status"] == "installed"
    assert plugin["installed"] is True
    assert plugin["active"] is True
    assert plugin["curated"] is False
    assert plugin["catalog_status"] == "not_curated"
    assert plugin["install_commands"] == {}
    assert "not in the curated catalog" in plugin["install_guidance"]


def test_installed_plus_catalog_entry_merges_metadata_and_update_guidance() -> None:
    record = _record(
        "erp_reports",
        package_name="eegprep-ext-erp-reports",
        spec_kwargs={
            "display_name": "ERP Reports",
            "version": "1.0.0",
            "description": "Installed description.",
            "capabilities": ("erp",),
        },
    )
    catalog = _catalog(
        ExtensionCatalogEntry(
            name="erp_reports",
            display_name="ERP Reports",
            version="1.1.0",
            package_name="eegprep-ext-erp-reports",
            maintainer="SCCN",
            docs_url="https://example.org/erp-reports",
            capabilities=("report",),
        )
    )

    plugin = plugin_menu(registry=_registry(record), catalog=catalog, include_bundled=False, show=False)[0]

    assert plugin["status"] == "installed"
    assert plugin["catalog_status"] == "curated"
    assert plugin["version"] == "1.0.0"
    assert plugin["catalog_version"] == "1.1.0"
    assert plugin["update_available"] is True
    assert plugin["maintainer"] == "SCCN"
    assert plugin["docs_url"] == "https://example.org/erp-reports"
    assert plugin["capabilities"] == ("erp", "report")
    assert plugin["update_commands"]["pip"] == "pip install --upgrade eegprep-ext-erp-reports"


def test_update_available_uses_version_order_not_raw_difference() -> None:
    older_catalog = _catalog(
        ExtensionCatalogEntry(
            name="versioned_extension",
            version="1.9.0",
            package_name="eegprep-ext-versioned",
        )
    )
    newer_catalog = _catalog(
        ExtensionCatalogEntry(
            name="versioned_extension",
            version="1.10.0",
            package_name="eegprep-ext-versioned",
        )
    )
    equal_catalog = _catalog(
        ExtensionCatalogEntry(
            name="versioned_extension",
            version="1.10.0",
            package_name="eegprep-ext-versioned",
        )
    )

    installed_newer = _record(
        "versioned_extension",
        package_name="eegprep-ext-versioned",
        spec_kwargs={"version": "1.10.0"},
    )
    installed_older = _record(
        "versioned_extension",
        package_name="eegprep-ext-versioned",
        spec_kwargs={"version": "1.9.0"},
    )

    downgrade_plugin = plugin_menu(
        registry=_registry(installed_newer), catalog=older_catalog, include_bundled=False, show=False
    )[0]
    update_plugin = plugin_menu(
        registry=_registry(installed_older), catalog=newer_catalog, include_bundled=False, show=False
    )[0]
    equal_plugin = plugin_menu(
        registry=_registry(installed_newer), catalog=equal_catalog, include_bundled=False, show=False
    )[0]

    assert downgrade_plugin["update_available"] is False
    assert "Update" not in _command_text(downgrade_plugin)
    assert update_plugin["update_available"] is True
    assert "Update" in _command_text(update_plugin)
    assert equal_plugin["update_available"] is False


def test_problem_states_do_not_show_update_commands_before_errors_are_resolved() -> None:
    record = _record(
        "incompatible_extension",
        status=ExtensionStatus.INCOMPATIBLE,
        package_name="eegprep-ext-incompatible",
        errors=("Extension requires EEGPrep >=999.0; current version is 0.2.23",),
        spec_kwargs={"version": "1.0.0"},
    )
    catalog = _catalog(
        ExtensionCatalogEntry(
            name="incompatible_extension",
            version="2.0.0",
            package_name="eegprep-ext-incompatible",
        )
    )

    plugin = plugin_menu(registry=_registry(record), catalog=catalog, include_bundled=False, show=False)[0]
    text = format_plugin_menu(registry=_registry(record), catalog=catalog, include_bundled=False)

    assert plugin["update_available"] is True
    assert plugin["active"] is False
    assert "Update" not in _command_text(plugin)
    assert "  Update:" not in text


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
    catalog = _catalog(
        ExtensionCatalogEntry(
            name="failed_extension",
            display_name="Failed Extension",
            version="0.1.0",
            package_name="eegprep-ext-failed",
            description="Catalog metadata remains visible.",
        )
    )

    plugins = plugin_menu(registry=_registry(*records), catalog=catalog, include_bundled=False, show=False)
    by_plugin = {plugin["plugin"]: plugin for plugin in plugins}

    assert by_plugin["disabled_extension"]["state_label"] == "Disabled"
    assert by_plugin["incompatible_extension"]["state_label"] == "Incompatible"
    assert by_plugin["missing_dependency_extension"]["state_label"] == "Missing dependency"
    assert by_plugin["failed_extension"]["state_label"] == "Failed"
    assert by_plugin["failed_extension"]["description"] == "Catalog metadata remains visible."
    assert by_plugin["failed_extension"]["install_commands"]["uv"] == "uv add eegprep-ext-failed"
    status, names, _structs = plugin_status(
        "extension", registry=_registry(*records), catalog=catalog, include_bundled=False
    )
    assert names == [
        "disabled_extension",
        "incompatible_extension",
        "missing_dependency_extension",
        "failed_extension",
    ]
    assert status == [0, 0, 0, 0]


def test_catalog_metadata_conflicts_are_preserved() -> None:
    record = _record(
        "conflicting_extension",
        package_name="eegprep-ext-installed",
        spec_kwargs={
            "display_name": "Installed Name",
            "docs_url": "https://installed.example/docs",
        },
    )
    catalog = _catalog(
        ExtensionCatalogEntry(
            name="conflicting_extension",
            display_name="Catalog Name",
            package_name="eegprep-ext-catalog",
            docs_url="https://catalog.example/docs",
        )
    )

    plugin = plugin_menu(registry=_registry(record), catalog=catalog, include_bundled=False, show=False)[0]

    assert plugin["catalog_status"] == "conflict"
    assert len(plugin["catalog_conflicts"]) == 3
    assert "eegprep-ext-catalog" in plugin["catalog_conflicts"][0]
    assert "Review details before updating" in plugin["install_guidance"]


def test_catalog_unavailable_path_does_not_hide_installed_extensions() -> None:
    record = _record("installed_extension", package_name="eegprep-ext-installed")
    catalog = ExtensionCatalog(source="/tmp/missing-catalog.json", errors=("catalog unavailable",))

    plugin = plugin_menu(registry=_registry(record), catalog=catalog, include_bundled=False, show=False)[0]
    text = format_plugin_menu(registry=_registry(record), catalog=catalog, include_bundled=False)

    assert plugin["catalog_status"] == "catalog_unavailable"
    assert plugin["catalog_errors"] == ("catalog unavailable",)
    assert "Catalog warning: catalog unavailable" in text
    assert "installed_extension" in text


def test_local_catalog_json_supports_git_and_rejects_archives(tmp_path: Path) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        """
        {
          "catalog_kind": "extension_manager",
          "schema_version": 1,
          "extensions": [
            {
              "name": "git_extension",
              "display_name": "Git Extension",
              "package_name": "eegprep-ext-git",
              "version": "0.3.0",
              "source": {"type": "git", "url": "https://github.com/sccn/eegprep-ext-git.git"},
              "docs_url": "https://example.org/git-extension",
              "capabilities": ["qa"]
            },
            {
              "name": "zip_extension",
              "package_name": "eegprep-ext-zip",
              "source": {"type": "git", "url": "https://example.org/ext.zip"}
            }
          ]
        }
        """,
        encoding="utf-8",
    )

    catalog = load_extension_catalog(catalog_path)

    assert [entry.name for entry in catalog.entries] == ["git_extension"]
    assert "not an archive" in catalog.errors[0]
    assert plugin_menu(registry=_registry(), catalog=catalog, include_bundled=False, show=False)[0][
        "install_commands"
    ] == {
        "uv": "uv add git+https://github.com/sccn/eegprep-ext-git.git",
        "pip": "pip install git+https://github.com/sccn/eegprep-ext-git.git",
    }


def test_environment_catalog_path_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    catalog_path = tmp_path / "catalog.json"
    catalog_path.write_text(
        (
            '{"catalog_kind": "extension_manager", "schema_version": 1, '
            '"extensions": [{"name": "env_extension", "package_name": "eegprep-ext-env"}]}'
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("EEGPREP_EXTENSION_CATALOG", str(catalog_path))

    plugins = plugin_menu(registry=_registry(), include_bundled=False, show=False)

    assert [plugin["plugin"] for plugin in plugins] == ["env_extension"]
    assert plugins[0]["install_commands"]["uv"] == "uv add eegprep-ext-env"


def test_extension_manager_catalog_rejects_curation_schema_and_unsafe_urls(tmp_path: Path) -> None:
    curation_path = tmp_path / "curation.json"
    curation_path.write_text(
        (
            '{"catalog_kind": "extension_curation", "schema_version": 1, '
            '"extensions": [{"id": "curated_ext", "extension_name": "curated_ext", '
            '"entry_point": "curated", "package_name": "eegprep-ext-curated"}]}'
        ),
        encoding="utf-8",
    )
    unsafe_path = tmp_path / "unsafe.json"
    unsafe_path.write_text(
        (
            '{"catalog_kind": "extension_manager", "schema_version": 1, '
            '"extensions": [{"name": "unsafe_extension", "package_name": "eegprep-ext-unsafe", '
            '"docs_url": "javascript:alert(1)", '
            '"source": {"type": "pypi", "url": "https://pypi.org/project/eegprep-ext-unsafe/"}}]}'
        ),
        encoding="utf-8",
    )

    curation_catalog = load_extension_catalog(curation_path)
    unsafe_catalog = load_extension_catalog(unsafe_path)

    assert curation_catalog.entries == ()
    assert f"catalog_kind must be {CATALOG_KIND_MANAGER!r}" in curation_catalog.errors[0]
    assert unsafe_catalog.entries == ()
    assert "docs_url must be an https:// or http:// URL" in unsafe_catalog.errors[0]


def test_gui_extension_manager_dialog_renders_details_and_commands() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    catalog = _catalog(
        ExtensionCatalogEntry(
            name="catalog_extension",
            display_name="Catalog Extension",
            package_name="eegprep-ext-catalog",
            description="Catalog-only EEGPrep tooling.",
            maintainer="SCCN",
            docs_url="https://example.org/catalog-extension",
            capabilities=("visual",),
        )
    )
    plugins = plugin_menu(registry=_registry(), catalog=catalog, include_bundled=False, show=False)
    catalog_info = {
        "catalog_source": catalog.source,
        "catalog_available": catalog.available,
        "catalog_entry_count": len(catalog.entries),
        "catalog_errors": catalog.errors,
    }

    dialog = _build_plugin_dialog(plugins, catalog_info=catalog_info)
    app.processEvents()
    table = dialog.findChild(qt_widgets.QTableWidget, "extension_table")
    details = dialog.findChild(qt_widgets.QTextBrowser, "extension_details")
    commands = dialog.findChild(qt_widgets.QPlainTextEdit, "extension_install_commands")
    copy_button = dialog.findChild(qt_widgets.QPushButton, "copy_extension_commands")

    assert table is not None
    assert details is not None
    assert commands is not None
    assert copy_button is not None
    assert table.rowCount() == 1
    assert "Catalog Extension" in details.toPlainText()
    assert "Catalog-only EEGPrep tooling." in details.toPlainText()
    assert "uv add eegprep-ext-catalog" in commands.toPlainText()
    copy_button.click()
    assert "uv add eegprep-ext-catalog" in qt_widgets.QApplication.clipboard().text()
    dialog.close()


def test_gui_extension_manager_uses_eeglab_background() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    plugins = plugin_menu(registry=_registry(), catalog=_catalog(), include_bundled=False, show=False)

    dialog = _build_plugin_dialog(plugins, catalog_info={"catalog_source": "test catalog"})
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
    plugins = plugin_menu(
        registry=_registry(_record("lab_tools")), catalog=_catalog(), include_bundled=False, show=False
    )

    dialog = _build_plugin_dialog(plugins, catalog_info={"catalog_source": "test catalog"})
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
    plugins = plugin_menu(
        registry=_registry(_record("lab_tools")), catalog=_catalog(), include_bundled=False, show=False
    )
    dialog = _build_plugin_dialog(plugins, catalog_info={"catalog_source": "test catalog"})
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
        catalog=_catalog(),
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


def test_rows_follow_an_update_and_a_removal_before_the_server_list_is_read_again() -> None:
    # what the server answered while biopac 1.1 was installed
    listed = [
        {"plugin": "biopac", "pypi_name": "eeglab-plugin-biopac", "version": "1.2", "status": "update",
         "installed": "1.1", "description": "", "webdoc": "", "requires_eegprep": ">=0.5"},
    ]  # fmt: skip

    def biopac_row(*records: ExtensionRecord) -> dict[str, Any]:
        rows = plugin_menu(registry=_registry(*records), catalog=_catalog(), include_bundled=False, show=False)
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


def _catalog(*entries: ExtensionCatalogEntry) -> ExtensionCatalog:
    return ExtensionCatalog(entries=tuple(entries), source="test catalog")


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
            prompts.append(prompt.text())
            prompt.button(qt.QtWidgets.QMessageBox.StandardButton.No).click()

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

    def decline(parent, title, prompt):
        calls.append((title, prompt))
        return qt_dialogs.qt.QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr("eegprep.functions.adminfunc.plugin_menu.version", installed_version)
    monkeypatch.setattr(qt_dialogs.qt.QtWidgets.QMessageBox, "question", decline)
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
    assert "antio" in _command_text(reader)
    assert '"antio' in format_plugin_menu(plugins)

    dialog = _build_plugin_dialog(plugins)
    dialog.show()
    dialog.findChild(qt_dialogs.qt.QtWidgets.QTableWidget, "extension_table").selectRow(plugins.index(reader))
    assert dialog.findChild(qt_dialogs.qt.QtWidgets.QPushButton, "install_reader").isVisible()
    dialog.close()


def test_gui_extension_manager_message_boxes_use_eeglab_background() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    plugins = plugin_menu(registry=_registry(), catalog=_catalog(), include_bundled=False, show=False)
    dialog = _build_plugin_dialog(plugins, catalog_info={"catalog_source": "test catalog"})

    box = qt_widgets.QMessageBox(qt_widgets.QMessageBox.Icon.Warning, "Install BioSig", "Failed.", parent=dialog)
    box.show()
    app.processEvents()

    assert box.grab().toImage().pixelColor(2, 2).name() == EEGLAB_BACKGROUND
    box.close()
    dialog.close()
