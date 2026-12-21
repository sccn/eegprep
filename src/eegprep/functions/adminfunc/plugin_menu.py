"""EEGLAB-style extension inventory, status checks, and manager dialog."""

from __future__ import annotations

from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
import html
import importlib
import importlib.util
from importlib.metadata import PackageNotFoundError, version
import logging
from pathlib import Path
import platform
import shutil
import sys
from typing import Any
import urllib.parse
import urllib.request

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name
from packaging.version import InvalidVersion, Version

from eegprep.extensions import (
    ExtensionRecord,
    ExtensionRegistry,
    ExtensionSourceType,
    ExtensionStatus,
    compare_extension_versions,
    extension_status_is_active,
    extension_status_is_installed,
)
from eegprep.functions.adminfunc.plugin_getweb import (
    PLUGIN_SERVER_URL,
    STATUS_INCOMPATIBLE,
    STATUS_INSTALLED,
    STATUS_NOT_INSTALLED,
    STATUS_UPDATE,
    PluginServerError,
    plugin_getweb,
)
from eegprep.functions.adminfunc.plugin_install import PluginInstallResult, plugin_install, valid_package_name
from eegprep.functions.adminfunc.plugin_remove import plugin_remove
from eegprep.functions.guifunc.questdlg2 import questdlg2
from eegprep.functions.guifunc.theme import (
    EEGLAB_BACKGROUND,
    EEGLAB_TEXT,
    eeglab_floating_dialog_stylesheet,
    set_window_stylesheet,
)
from eegprep.functions.guifunc.warndlg2 import warndlg2

logger = logging.getLogger(__name__)

_WAIT_TO_CLOSE = " Wait until it has finished to close this window."
EXTERNAL_PLUGIN_NOTICE = (
    "EEGPrep discovers installed Python extension packages through entry points. "
    "Install reader adds an optional file reader to this Python environment."
)
INSTALL_TRUST_WARNING = (
    "Installing Python packages executes third-party code. Review the package, maintainer, "
    "and source before running any install command."
)

OPTIONAL_READERS = {
    "biosig": ("BioSig", ("biosig>=4.0.2",)),
    "mne": (
        "MNE-IO",
        (
            "mne>=1.10.0",
            "antio>=0.5.0",
            "curryreader>=0.1.2",
            "defusedxml>=0.7.1",
            "mffpy>=0.5.7",
            "neo",
            "pandas>=2.2",
            "pymef",
            "pymatreader",
        ),
    ),
}


_BIOSIG_SYSTEM_LIBRARY = {"linux": "sudo apt install libbiosig-dev", "darwin": "brew install biosig"}


def _system_library_note(module: str) -> str:
    """Name the system library BioSig compiles against, with the command that installs it."""
    command = _BIOSIG_SYSTEM_LIBRARY.get(sys.platform) if module == "biosig" else None
    if command is None:
        return ""
    return (
        "BioSig is compiled during installation and needs the system library libbiosig. "
        f"If it is missing, run this command in a terminal first:\n{command}"
    )


def _reader_available(module: str, *, complete: bool = False) -> bool:
    try:
        importlib.import_module(module)
    except (ImportError, OSError):
        return False
    if complete:
        try:
            return all(version(req.name) in req.specifier for req in map(Requirement, OPTIONAL_READERS[module][1]))
        except PackageNotFoundError:
            return False
    return True


def ensure_reader_installed(module: str, parent: Any, *, complete: bool = False) -> bool:
    """Offer to install a built-in reader in the interpreter running EEGPrep.

    The import menus pass ``complete=False``: MNE-IO opens once MNE imports and, when MNE is
    missing, offers to install MNE only. The Extension Manager passes ``complete=True`` and
    installs every package of the reader (for MNE-IO, the nine packages of the ``mne-io`` extra).
    """
    name, requirements = OPTIONAL_READERS[module]
    requirements = requirements if complete else requirements[:1]
    target = " ".join(requirements)
    if _reader_available(module, complete=complete):
        return True
    widgets = importlib.import_module("PySide6.QtWidgets")
    core = importlib.import_module("PySide6.QtCore")
    if (
        questdlg2(
            "\n\n".join(filter(None, (f"Install {target} in this Python environment?", _system_library_note(module)))),
            f"Install {name}",
            "No",
            "Yes",
            "Yes",
            parent=parent,
        )
        != "Yes"
    ):
        return False
    if importlib.util.find_spec("pip") is not None:
        program, args = sys.executable, ["-m", "pip", "install", *requirements]
    elif uv := shutil.which("uv"):
        program, args = uv, ["pip", "install", "--python", sys.executable, *requirements]
    else:
        warndlg2(f"Install {target} in {sys.executable} using pip or uv.", name, parent=parent)
        return False

    progress = widgets.QProgressDialog(f"Installing {name}…", "Cancel", 0, 0, parent)
    progress.setWindowTitle(f"Install {name}")
    process = core.QProcess(progress)
    if module == "biosig" and sys.platform == "darwin":
        brew = shutil.which("brew")
        prefix = (
            Path(brew).parent.parent
            if brew
            else Path("/opt/homebrew" if platform.machine() == "arm64" else "/usr/local")
        )
        env = core.QProcessEnvironment.systemEnvironment()
        for variable, directory in (("C_INCLUDE_PATH", "include"), ("LIBRARY_PATH", "lib")):
            value = str(prefix / "opt" / "biosig" / directory)
            env.insert(variable, ":".join(filter(None, (value, env.value(variable)))))
        process.setProcessEnvironment(env)
    process.setProcessChannelMode(core.QProcess.ProcessChannelMode.MergedChannels)
    process.finished.connect(progress.accept)
    progress.canceled.connect(process.kill)
    process.start(program, args)
    if not process.waitForStarted():
        warndlg2(process.errorString(), name, parent=parent)
        return False
    progress.exec()
    process.waitForFinished()
    if progress.wasCanceled():
        return False
    importlib.invalidate_caches()
    if process.exitCode() == 0 and _reader_available(module, complete=complete):
        return True
    output = bytes(process.readAllStandardOutput()).decode(errors="replace").strip()
    logger.warning("%s installation failed:\n%s", name, output or process.errorString())
    tail = "\n".join((output.splitlines() if output else [process.errorString()])[-6:]).strip()
    warndlg2(
        "\n\n".join(filter(None, (f"Installing {name} failed.", _system_library_note(module), tail))),
        f"{name} installation failed",
        parent=parent,
    )
    return False


_STATUS_LABELS = {
    ExtensionStatus.BUNDLED.value: "Bundled",
    ExtensionStatus.INSTALLED.value: "Installed",
    ExtensionStatus.CURATED.value: "Curated",
    ExtensionStatus.DISABLED.value: "Disabled",
    ExtensionStatus.INCOMPATIBLE.value: "Incompatible",
    ExtensionStatus.FAILED_IMPORT.value: "Failed",
    ExtensionStatus.INVALID_SPEC.value: "Invalid",
    ExtensionStatus.MISSING_DEPENDENCY.value: "Missing dependency",
    ExtensionStatus.UNKNOWN.value: "Unknown",
    "ok": "Installed",
    "unavailable": "Unavailable",
}
_STATUS_COLORS = {
    ExtensionStatus.BUNDLED.value: "#dff0d8",
    ExtensionStatus.INSTALLED.value: "#e7f0fd",
    ExtensionStatus.CURATED.value: "#fff4ce",
    ExtensionStatus.DISABLED.value: "#eeeeee",
    ExtensionStatus.INCOMPATIBLE.value: "#fde7e9",
    ExtensionStatus.FAILED_IMPORT.value: "#f8d7da",
    ExtensionStatus.INVALID_SPEC.value: "#f8d7da",
    ExtensionStatus.MISSING_DEPENDENCY.value: "#ffe9cc",
    ExtensionStatus.UNKNOWN.value: "#eeeeee",
}
_BUNDLED_PLUGIN_MENU_SUMMARIES = {
    "clean_rawdata": "Tools > Reject data using Clean Rawdata and ASR",
    "ICLabel": "Tools > Classify components using ICLabel",
    "firfilt": "Tools > Filter the data",
    "dipfit": "Tools > Source localization using DIPFIT",
    "EEG_BIDS": "File > Import BIDS folder to STUDY",
    "neuroscanio": "File > Import data > Using EEGPrep functions and plugins",
}


def bundled_plugins() -> tuple[dict[str, Any], ...]:
    """Return metadata for EEGPrep extensions bundled in the installed package."""
    records = ExtensionRegistry(include_entry_points=False).discover()
    plugins: list[dict[str, Any]] = []
    for record in records:
        spec = record.spec
        package_name = record.package_name or (spec.package_name if spec is not None else "")
        plugins.append(
            {
                "plugin": record.name,
                "name": (spec.display_name if spec is not None else "") or record.name,
                "version": (spec.version if spec is not None else "") or "bundled",
                "foldername": _folder_name(record, package_name),
                "funcname": _first_pop_function(record),
                "status": "ok",
                "installed": True,
                "source": record.source_type.value,
                "menu": _menu_text(record),
                "description": spec.description if spec is not None else "",
                "tags": tuple(spec.capabilities if spec is not None else ()),
            }
        )
    return tuple(plugins)


def plugin_status(
    pluginname: str,
    *,
    exactmatch: bool = False,
    pluginlist: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    registry: ExtensionRegistry | None = None,
    include_bundled: bool = True,
    include_entry_points: bool = True,
    disabled_extensions: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[list[int], list[str], list[dict[str, Any]]]:
    """Return EEGLAB-style installed status for EEGPrep extensions.

    Args:
        pluginname: Plugin or extension name, package name, or substring to search.
        exactmatch: Require exact case-insensitive name matching.
        pluginlist: Optional precomputed extension inventory. Defaults to the
            registry.
        registry: Optional discovered registry for tests or callers that need
            explicit discovery control.
        include_bundled: Include bundled EEGPrep plugin ports in default discovery.
        include_entry_points: Include installed entry-point extensions in default discovery.
        disabled_extensions: Registry names to mark disabled during default discovery.

    Returns:
        A tuple ``(status, names, pluginstruct)`` where status values are ``1``
        for active installed/bundled extensions and ``0`` for not installed,
        disabled, incompatible, failed, or missing-dependency matches.
    """
    needle = pluginname.lower()
    plugins = _plugins_for_manager(
        pluginlist,
        registry=registry,
        include_bundled=include_bundled,
        include_entry_points=include_entry_points,
        disabled_extensions=disabled_extensions,
    )
    matches: list[dict[str, Any]] = []
    for plugin in plugins:
        names = {
            str(plugin.get("plugin", "")),
            str(plugin.get("name", "")),
            str(plugin.get("display_name", "")),
            str(plugin.get("foldername", "")),
            str(plugin.get("package_name", "")),
        }
        lowered = {name.lower() for name in names if name}
        if exactmatch and needle not in lowered:
            continue
        if not exactmatch and not any(needle in name for name in lowered):
            continue
        matches.append(plugin)
    return (
        [1 if _is_active(plugin) else 0 for plugin in matches],
        [str(plugin.get("plugin") or plugin.get("name") or "") for plugin in matches],
        [deepcopy(plugin) for plugin in matches],
    )


def plugin_menu(
    pluginlist: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    *,
    parent: Any | None = None,
    session: Any | None = None,
    show: bool = True,
    registry: ExtensionRegistry | None = None,
    include_bundled: bool = True,
    include_entry_points: bool = True,
    disabled_extensions: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[dict[str, Any]]:
    """Show or return the EEGPrep Extension Manager inventory.

    Args:
        pluginlist: Optional extension inventory to display. Defaults to the
            extension registry.
        parent: Optional Qt parent widget for the dialog.
        session: Optional :class:`EEGPrepSession`; its ``PLUGINLIST`` mirror is
            updated with the displayed inventory.
        show: Show the Qt dialog when ``True``. Use ``False`` for scripts,
            examples, tests, or console inventory checks.
        registry: Optional discovered registry for tests or explicit control.
        include_bundled: Include bundled EEGPrep plugin ports in default discovery.
        include_entry_points: Include installed entry-point extensions in default discovery.
        disabled_extensions: Registry names to mark disabled during default discovery.

    Returns:
        The normalized extension inventory as a mutable list of dictionaries.
    """
    plugins = _plugins_for_manager(
        pluginlist,
        registry=registry,
        include_bundled=include_bundled,
        include_entry_points=include_entry_points,
        disabled_extensions=disabled_extensions,
    )
    if session is not None:
        session.PLUGINLIST = [deepcopy(plugin) for plugin in plugins]
    if show:
        _show_plugin_dialog(plugins, parent)
    return plugins


def format_plugin_menu(
    pluginlist: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None = None,
    *,
    registry: ExtensionRegistry | None = None,
    include_bundled: bool = True,
    include_entry_points: bool = True,
    disabled_extensions: set[str] | list[str] | tuple[str, ...] | None = None,
) -> str:
    """Return a plain-text extension inventory for console display."""
    plugins = _plugins_for_manager(
        pluginlist,
        registry=registry,
        include_bundled=include_bundled,
        include_entry_points=include_entry_points,
        disabled_extensions=disabled_extensions,
    )
    lines = ["Available EEGPrep extensions", ""]

    if not plugins:
        lines.append("No extensions discovered.")
    for plugin in plugins:
        version = str(plugin.get("version") or plugin.get("catalog_version") or "unknown")
        installed = "installed" if plugin.get("installed", False) else "not installed"
        lines.append(f"- {plugin['name']} v{version} ({plugin['state_label']}; {installed})")
        if plugin.get("description"):
            lines.append(f"  {plugin['description']}")
        if plugin.get("package_name"):
            lines.append(f"  Package: {plugin['package_name']}")
        if plugin.get("docs_url"):
            lines.append(f"  Docs: {plugin['docs_url']}")
        if plugin.get("menu"):
            lines.append(f"  Menu: {plugin['menu']}")
        if plugin.get("errors"):
            lines.append(f"  Errors: {'; '.join(plugin['errors'])}")
        install_commands = plugin.get("install_commands") or {}
        if install_commands and _can_show_install_commands(plugin):
            lines.append(f"  Install: {install_commands.get('uv') or next(iter(install_commands.values()))}")
    lines.extend(["", EXTERNAL_PLUGIN_NOTICE, INSTALL_TRUST_WARNING])
    return "\n".join(lines)


def merge_server_plugins(plugins: Sequence[dict[str, Any]], listed: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return the manager rows with the plugin server's list merged in.

    A listed plugin that is installed keeps its row and gains ``server`` (the
    server's entry). One that is not installed gets a new row. ``listed`` is what
    ``plugin_getweb`` returns. Its ``status`` is set again from ``plugins``, because
    the list can be older than an install, an update or a removal made since.
    """
    merged = [dict(plugin) for plugin in plugins]
    by_package = {canonicalize_name(plugin["package_name"]): plugin for plugin in merged if plugin.get("package_name")}
    for entry in listed:
        key = canonicalize_name(entry["pypi_name"])
        row = by_package.get(key)
        entry = dict(entry, status=_listed_status(entry, row))
        if row is None:
            requires = entry.get("requires_eegprep", "")
            label = f"Needs EEGPrep {requires}" if entry["status"] == STATUS_INCOMPATIBLE else "Not installed"
            row = _normalize_plugin(
                {
                    "name": entry["plugin"],
                    "package_name": entry["pypi_name"],
                    "version": entry["version"],
                    "description": entry.get("description", ""),
                    "docs_url": entry.get("webdoc", ""),
                    "maintainer": entry.get("contactname", ""),
                    "source": "Plugin server",
                    "installed": False,
                    "status": "unavailable",
                    "state_label": label,
                }
            )
            by_package[key] = row
            merged.append(row)
        row["server"] = entry
        if entry["status"] == STATUS_UPDATE:
            row.update(state_label="Update available", update_available=True, catalog_version=entry["version"])
    return merged


def _listed_status(entry: dict[str, Any], row: dict[str, Any] | None) -> str:
    if entry["status"] == STATUS_INCOMPATIBLE:
        return STATUS_INCOMPATIBLE
    if row is None or not row.get("installed"):
        return STATUS_NOT_INSTALLED
    newer = compare_extension_versions(str(entry["version"]), str(row.get("version") or "")) > 0
    return STATUS_UPDATE if newer else STATUS_INSTALLED


def plugin_actions(plugin: dict[str, Any]) -> set[str]:
    """Return what the manager can do with one row: ``install``, ``update``, ``remove``.

    Bundled plugins and the optional readers get none: they come with EEGPrep and
    are updated with it.
    """
    if plugin.get("status") == ExtensionStatus.BUNDLED.value or plugin.get("reader_module"):
        return set()
    if plugin.get("source") in {"bundled", ExtensionSourceType.BUNDLED.value}:
        return set()
    server = plugin.get("server") or {}
    installed = bool(plugin.get("installed"))
    actions = set()
    if not installed and server.get("status") == STATUS_NOT_INSTALLED:
        actions.add("install")
    if installed and server.get("status") == STATUS_UPDATE:
        actions.add("update")
    if installed and plugin.get("package_name"):
        actions.add("remove")
    return actions


def run_plugin_action(
    action: str, plugin: dict[str, Any], *, allow_changes: bool = False, **install_options: Any
) -> PluginInstallResult:
    """Install, update or remove the plugin of one manager row (blocking; the dialog runs it in a thread)."""
    if action == "remove":
        return plugin_remove(plugin["package_name"], **{k: v for k, v in install_options.items() if k == "python"})
    server = plugin["server"]
    return plugin_install(
        server["pypi_name"],
        str(server["version"]),
        requires_eegprep=str(server.get("requires_eegprep") or ""),
        allow_changes=allow_changes,
        **install_options,
    )


def _plugins_for_manager(
    pluginlist: list[dict[str, Any]] | tuple[dict[str, Any], ...] | None,
    *,
    registry: ExtensionRegistry | None,
    include_bundled: bool,
    include_entry_points: bool,
    disabled_extensions: set[str] | list[str] | tuple[str, ...] | None,
) -> list[dict[str, Any]]:
    if pluginlist is not None:
        return [_normalize_plugin(plugin) for plugin in pluginlist]

    if registry is None:
        registry = ExtensionRegistry(
            disabled_extensions=disabled_extensions,
            include_bundled=include_bundled,
            include_entry_points=include_entry_points,
        )
        records = registry.discover()
    else:
        records = registry.records or registry.discover()

    plugins = _plugins_from_records(records)
    if include_bundled:
        for module, (name, requirements) in OPTIONAL_READERS.items():
            targets = " ".join(f'"{req}"' for req in requirements)
            installed = _reader_available(module)
            complete = _reader_available(module, complete=True)
            status = "ok" if installed else "unavailable"
            plugins.append(
                _normalize_plugin(
                    {
                        "name": name,
                        "reader_module": module,
                        "package_name": module,
                        "version": "",
                        "source": "Optional reader",
                        "installed": installed,
                        "reader_complete": complete,
                        "status": status,
                        "state_label": "Partly installed" if installed and not complete else _STATUS_LABELS[status],
                        "description": f"Import data using {name}.",
                        "install_commands": {"pip": f"pip install {targets}"},
                    }
                )
            )
    return plugins


def _plugins_from_records(records: Sequence[ExtensionRecord]) -> list[dict[str, Any]]:
    plugins: list[dict[str, Any]] = []

    for order, record in enumerate(records):
        plugin = _plugin_from_record(record)
        plugin["_order"] = order
        plugins.append(plugin)

    sorted_plugins = sorted(plugins, key=_plugin_sort_key)
    for plugin in sorted_plugins:
        plugin.pop("_order", None)
    return sorted_plugins


def _plugin_from_record(record: ExtensionRecord) -> dict[str, Any]:
    spec = record.spec
    spec_display_name = spec.display_name if spec is not None else ""
    display_name = spec_display_name or record.name
    description = spec.description if spec is not None else ""
    version = (spec.version if spec is not None else "") or ""
    package_name = record.package_name or (spec.package_name if spec is not None else "")
    docs_url = spec.docs_url if spec is not None else ""
    maintainer = spec.maintainer if spec is not None else ""
    capabilities = _dedupe(spec.capabilities if spec is not None else ())
    status = record.status.value
    installed = extension_status_is_installed(status)
    menu = _menu_text(record)
    plugin = {
        "plugin": record.name,
        "name": display_name,
        "display_name": display_name,
        "version": version,
        "foldername": _folder_name(record, package_name),
        "funcname": _first_pop_function(record),
        "status": status,
        "state_label": _STATUS_LABELS.get(status, status.replace("_", " ").title()),
        "installed": installed,
        "enabled": record.enabled,
        "source": record.source_type.value,
        "source_detail": _source_detail(record),
        "package_name": package_name,
        "entry_point_name": record.entry_point_name,
        "menu": menu,
        "description": description,
        "maintainer": maintainer,
        "docs_url": docs_url,
        "capabilities": capabilities,
        "tags": capabilities,
        "errors": tuple(record.errors),
        "trust_warning": INSTALL_TRUST_WARNING,
    }
    return _normalize_plugin(plugin)


def _normalize_plugin(plugin: dict[str, Any]) -> dict[str, Any]:
    normalized = dict(plugin)
    name = str(normalized.get("name") or normalized.get("display_name") or normalized.get("plugin") or "")
    plugin_name = str(normalized.get("plugin") or normalized.get("foldername") or name)
    if not name and not plugin_name:
        raise ValueError("Plugin entries must include a name, display_name, plugin, or foldername")
    normalized.setdefault("plugin", plugin_name or name)
    normalized.setdefault("name", name or plugin_name)
    normalized.setdefault("display_name", normalized["name"])
    normalized.setdefault("version", "bundled")
    normalized.setdefault("catalog_version", "")
    normalized.setdefault("foldername", normalized["plugin"])
    normalized.setdefault("funcname", "")
    normalized.setdefault("status", "ok" if normalized.get("installed", True) else "unavailable")
    normalized.setdefault("state_label", _STATUS_LABELS.get(str(normalized["status"]), str(normalized["status"])))
    normalized.setdefault("installed", extension_status_is_installed(str(normalized.get("status"))))
    normalized["active"] = _is_active(normalized)
    normalized.setdefault("enabled", normalized["active"])
    normalized.setdefault("source", "bundled")
    normalized.setdefault("source_detail", normalized["source"])
    normalized.setdefault("source_url", "")
    normalized.setdefault("repository_url", "")
    normalized.setdefault("package_name", "")
    normalized.setdefault("entry_point_name", "")
    normalized.setdefault("menu", "")
    normalized.setdefault("description", "")
    normalized.setdefault("maintainer", "")
    normalized.setdefault("docs_url", "")
    normalized.setdefault("capabilities", tuple(normalized.get("tags", ())))
    normalized.setdefault("tags", tuple(normalized.get("capabilities", ())))
    normalized.setdefault("errors", ())
    normalized.setdefault("install_commands", {})
    normalized.setdefault("update_available", False)
    normalized.setdefault("trust_warning", INSTALL_TRUST_WARNING)
    normalized["capabilities"] = _dedupe(normalized.get("capabilities", ()))
    normalized["tags"] = _dedupe(normalized.get("tags", normalized["capabilities"]))
    normalized["errors"] = tuple(normalized.get("errors") or ())
    normalized["install_commands"] = dict(normalized.get("install_commands") or {})
    return normalized


def _show_plugin_dialog(plugins: list[dict[str, Any]], parent: Any | None) -> None:
    try:
        QtWidgets = importlib.import_module("PySide6.QtWidgets")
    except ImportError as exc:  # pragma: no cover - optional GUI dependency
        raise RuntimeError(
            "PySide6 is required to show the EEGPrep Extension Manager. "
            "Call plugin_menu(show=False) to inspect extensions without a GUI."
        ) from exc

    _app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    dialog = _build_plugin_dialog(plugins, parent=parent, server_url=PLUGIN_SERVER_URL)
    dialog.exec()


def _build_plugin_dialog(
    plugins: list[dict[str, Any]],
    *,
    parent: Any | None = None,
    server_url: str = "",
    install_options: dict[str, Any] | None = None,
) -> Any:
    """Build the manager dialog.

    With ``server_url``, the plugin server's list is fetched in the background and
    merged into the table. ``install_options`` are passed to ``plugin_install``.
    """
    plugins = list(plugins)
    local_plugins = list(plugins)
    install_options = dict(install_options or {})
    QtCore = importlib.import_module("PySide6.QtCore")
    QtGui = importlib.import_module("PySide6.QtGui")
    QtWidgets = importlib.import_module("PySide6.QtWidgets")

    # The note of the install, update or removal that is running. Empty when none is.
    changing: list[str] = []

    class ManagerDialog(QtWidgets.QDialog):
        def reject(self) -> None:
            # Closing now would rebuild the menus from an environment that is still being changed.
            if changing:
                changing[0] = changing[0].removesuffix(_WAIT_TO_CLOSE) + _WAIT_TO_CLOSE
                action_note.setText(changing[0])
                return
            super().reject()

    dialog = ManagerDialog(parent)
    dialog.setObjectName("extension_manager")
    dialog.setWindowTitle("EEGPrep Extension Manager")
    set_window_stylesheet(
        dialog,
        f"""
        QDialog#extension_manager {{
            background: {EEGLAB_BACKGROUND};
            color: {EEGLAB_TEXT};
            font-size: 16px;
        }}
        QDialog#extension_manager QLabel, QDialog#extension_manager QPushButton,
        QDialog#extension_manager QTableWidget, QDialog#extension_manager QHeaderView,
        QDialog#extension_manager QTextBrowser {{
            font-size: 16px;
        }}
        QDialog#extension_manager QLabel {{
            background: transparent;
            color: {EEGLAB_TEXT};
        }}
        QDialog#extension_manager QLabel#extension_manager_title {{
            font-size: 20px;
            font-weight: bold;
        }}
        """
        + eeglab_floating_dialog_stylesheet(),
    )
    dialog.resize(1120, 620)

    layout = QtWidgets.QVBoxLayout(dialog)
    layout.setContentsMargins(14, 12, 14, 12)
    layout.setSpacing(8)

    title = QtWidgets.QLabel("EEGPrep Extension Manager")
    title.setObjectName("extension_manager_title")
    layout.addWidget(title)

    subtitle = QtWidgets.QLabel(
        "Plugins installed in this Python environment, those bundled with EEGPrep, "
        "and those available from the plugin server."
    )
    subtitle.setObjectName("extension_manager_subtitle")
    subtitle.setWordWrap(True)
    layout.addWidget(subtitle)

    splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
    splitter.setObjectName("extension_manager_splitter")
    layout.addWidget(splitter, 1)

    table = QtWidgets.QTableWidget(0, 4, dialog)
    table.setObjectName("extension_table")
    table.setHorizontalHeaderLabels(["Extension", "State", "Version", "Source"])
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setAlternatingRowColors(True)
    table.setWordWrap(False)

    def fill_table() -> None:
        selected = table.currentRow()
        table.setRowCount(len(plugins))
        for row, plugin in enumerate(plugins):
            values = (
                plugin["name"],
                plugin["state_label"],
                plugin.get("version") or plugin.get("catalog_version") or "",
                plugin.get("source_detail") or plugin.get("source") or "",
            )
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(str(value))
                item.setData(QtCore.Qt.ItemDataRole.UserRole, row)
                if column == 1:
                    color = _STATUS_COLORS.get(str(plugin.get("status")), "#ffffff")
                    item.setBackground(QtGui.QColor(color))
                if column == 0 and plugin.get("active"):
                    item_font = item.font()
                    item_font.setBold(True)
                    item.setFont(item_font)
                table.setItem(row, column, item)
        if plugins:
            table.selectRow(min(max(selected, 0), len(plugins) - 1))

    fill_table()
    table.verticalHeader().setDefaultSectionSize(28)
    table.verticalHeader().setVisible(False)
    header = table.horizontalHeader()
    table.setColumnWidth(0, 210)
    header.setMinimumSectionSize(72)
    header.setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Interactive)
    header.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(3, QtWidgets.QHeaderView.ResizeMode.Stretch)
    splitter.addWidget(table)

    detail_widget = QtWidgets.QWidget(dialog)
    detail_layout = QtWidgets.QVBoxLayout(detail_widget)
    detail_layout.setContentsMargins(10, 0, 0, 0)
    detail_layout.setSpacing(8)

    details = QtWidgets.QTextBrowser(detail_widget)
    details.setObjectName("extension_details")
    details.setOpenExternalLinks(True)
    detail_layout.addWidget(details, 1)

    install = QtWidgets.QPushButton("Install reader", detail_widget)
    install.setObjectName("install_reader")
    detail_layout.addWidget(install)
    action_row = QtWidgets.QHBoxLayout()
    action_buttons = {}
    for action, label in (("install", "Install"), ("update", "Update"), ("remove", "Uninstall")):
        action_buttons[action] = QtWidgets.QPushButton(label, detail_widget)
        action_buttons[action].setObjectName(f"{action}_plugin")
        action_row.addWidget(action_buttons[action])
    detail_layout.addLayout(action_row)
    action_note = QtWidgets.QLabel(detail_widget)
    action_note.setObjectName("plugin_action_note")
    action_note.setWordWrap(True)
    detail_layout.addWidget(action_note)
    splitter.addWidget(detail_widget)
    splitter.setSizes([520, 580])

    warning = QtWidgets.QLabel(INSTALL_TRUST_WARNING)
    warning.setObjectName("extension_trust_warning")
    warning.setWordWrap(True)
    warning.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
    layout.addWidget(warning)

    server_notice = QtWidgets.QLabel("Reading the plugin server's list..." if server_url else "")
    server_notice.setObjectName("plugin_server_notice")
    server_notice.setWordWrap(True)
    layout.addWidget(server_notice)

    buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
    help_button = buttons.addButton("Help", QtWidgets.QDialogButtonBox.ButtonRole.HelpRole)
    help_button.setObjectName("extension_manager_help")
    buttons.rejected.connect(dialog.reject)
    buttons.helpRequested.connect(lambda: _open_plugin_help(dialog))
    layout.addWidget(buttons)

    def selected_plugin() -> dict[str, Any] | None:
        selected = table.selectedItems()
        if not selected:
            return plugins[0] if plugins else None
        row = selected[0].row()
        return plugins[row] if 0 <= row < len(plugins) else None

    def update_details() -> None:
        plugin = selected_plugin()
        install.setVisible(bool(plugin and plugin.get("reader_module") and not plugin["reader_complete"]))
        actions = plugin_actions(plugin) if plugin else set()
        for action, button in action_buttons.items():
            button.setEnabled(action in actions and not tasks)
        bundled = bool(plugin) and plugin.get("status") == ExtensionStatus.BUNDLED.value
        if changing:
            action_note.setText(changing[0])
        else:
            action_note.setText("Bundled with EEGPrep: it is updated with EEGPrep itself." if bundled else "")
        if plugin is None:
            details.setHtml(_empty_details_html())
            return
        details.setHtml(_details_html(plugin))

    def install_selected() -> None:
        plugin = selected_plugin()
        if plugin and ensure_reader_installed(plugin["reader_module"], dialog, complete=True):
            plugin.update(installed=True, reader_complete=True, active=True, status="ok", state_label="Installed")
            table.setItem(table.currentRow(), 1, QtWidgets.QTableWidgetItem("Installed"))
            update_details()

    # Network and installer work runs in one worker thread; a timer of the dialog collects the results.
    executor = ThreadPoolExecutor(max_workers=1)
    tasks: list[tuple[Future, Any]] = []
    server_list: list[dict[str, Any]] = []

    def start(function: Any, done: Any, *args: Any, **kwargs: Any) -> None:
        tasks.append((executor.submit(function, *args, **kwargs), done))
        update_details()

    def collect() -> None:
        finished = [task for task in tasks if task[0].done()]
        for task in finished:
            tasks.remove(task)
            task[1](task[0])
        # Not at every tick: replacing the details clears the text the user has selected there.
        if finished:
            update_details()

    timer = QtCore.QTimer(dialog)
    timer.timeout.connect(collect)
    timer.start(100)
    dialog.finished.connect(lambda _result: executor.shutdown(wait=False, cancel_futures=True))

    def show_plugins() -> None:
        plugins[:] = merge_server_plugins(local_plugins, server_list)
        fill_table()

    def server_answered(future: Future) -> None:
        try:
            server_list[:] = future.result()
        except PluginServerError as exc:
            server_notice.setText(f"{exc} Only installed and bundled plugins are listed.")
            return
        server_notice.setText(f"The plugin server lists {len(server_list)} plugin(s).")
        show_plugins()

    def action_finished(action: str, plugin: dict[str, Any], future: Future) -> None:
        changing.clear()
        result = future.result()
        if result.reason == "changes_packages":
            question = f"{result.message}\n\nInstall anyway?"
            if questdlg2(question, "Install plugin", "No", "Yes", "Yes", parent=dialog) == "Yes":
                run_action(action, plugin, allow_changes=True)
            return
        if not result.ok:
            warndlg2(result.message, "Plugin manager", parent=dialog)
            return
        importlib.import_module("eegprep")._forget_plugin_code()
        if server_url:
            if action != "remove":
                start(_count_install, lambda _future: None, server_url, plugin["server"])
            start(plugin_getweb, server_answered, server_url)
        local_plugins[:] = plugin_menu(show=False)
        show_plugins()
        warndlg2(
            f"{result.message}\n\nMenus are updated when this window closes.",
            "Plugin manager",
            parent=dialog,
        )

    def run_action(action: str, plugin: dict[str, Any], *, allow_changes: bool = False) -> None:
        changing.append(f"{action_buttons[action].text()} {plugin['name']}: working...")
        start(
            run_plugin_action,
            lambda future: action_finished(action, plugin, future),
            action,
            plugin,
            allow_changes=allow_changes,
            **install_options,
        )

    for action, button in action_buttons.items():
        button.clicked.connect(lambda _checked=False, action=action: run_action(action, selected_plugin()))
    install.clicked.connect(install_selected)
    table.itemSelectionChanged.connect(update_details)
    update_details()
    if server_url:
        start(plugin_getweb, server_answered, server_url)
    return dialog


def _count_install(server_url: str, server: dict[str, Any]) -> None:
    """Tell the plugin server about one install, as EEGLAB does. A failure here is not the user's concern."""
    query = urllib.parse.urlencode({"plugin": server["plugin"], "version": server["version"]})
    url = urllib.parse.urljoin(server_url, f"plugin_increment.php?{query}")
    try:
        urllib.request.urlopen(url, timeout=5).close()
    except OSError:
        logger.info("The plugin server did not count the install of %s", server["plugin"])


def _open_plugin_help(parent: Any) -> None:
    from eegprep.functions.guifunc.pophelp import pophelp

    parent._eegprep_extension_help_dialog = pophelp("plugin_menu", parent=parent)


def _details_html(plugin: dict[str, Any]) -> str:
    rows = [
        ("State", plugin.get("state_label", "")),
        ("Version", plugin.get("version") or plugin.get("catalog_version") or ""),
        ("Server version", plugin.get("catalog_version", "")),
        ("Package", plugin.get("package_name", "")),
        ("Manual install", _manual_install(plugin)),
        ("Maintainer", plugin.get("maintainer", "")),
        ("Source", plugin.get("source_detail", "")),
        ("Source URL", _link(plugin.get("source_url", ""))),
        ("Repository", _link(plugin.get("repository_url", ""))),
        ("Docs", _link(plugin.get("docs_url", ""))),
        ("Entry point", plugin.get("entry_point_name", "")),
        ("Menu", plugin.get("menu", "")),
        ("Capabilities", ", ".join(plugin.get("capabilities", ()))),
    ]
    problem_blocks = []
    if plugin.get("errors"):
        problem_blocks.append(_list_block("Errors", plugin["errors"]))
    description = plugin.get("description") or "No description provided."
    table_rows = "\n".join(
        f"<tr><th>{html.escape(label)}</th><td>{value if label in {'Source URL', 'Repository', 'Docs'} else html.escape(str(value))}</td></tr>"
        for label, value in rows
        if value
    )
    return f"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<style>
h2 {{ margin: 0 0 8px 0; }}
p {{ margin: 0 0 10px 0; line-height: 1.35; }}
table {{ border-collapse: collapse; width: 100%; }}
th {{ text-align: left; color: #555; padding: 3px 10px 3px 0; white-space: nowrap; vertical-align: top; }}
td {{ padding: 3px 0; vertical-align: top; }}
.problem {{ margin-top: 10px; color: #7a1f12; }}
</style>
</head>
<body>
<h2>{html.escape(str(plugin.get("name") or plugin.get("plugin") or "Extension"))}</h2>
<p>{html.escape(str(description))}</p>
<table>{table_rows}</table>
{''.join(problem_blocks)}
</body>
</html>"""


def _manual_install(plugin: dict[str, Any]) -> str:
    """Return the pip command for what Install or Update would do, or "" when neither is offered.

    The command names the server's version, as the buttons do. The user pastes it
    in a shell, so it is only given when the server's name and version are a
    package name and a version, with no character a shell acts on.
    """
    if not plugin_actions(plugin) & {"install", "update"}:
        return ""
    server = plugin["server"]
    name = str(server["pypi_name"])
    try:
        listed = Version(str(server["version"]))
    except InvalidVersion:
        return ""
    # The "!" of a version epoch recalls a command in bash and zsh.
    if not valid_package_name(name) or listed.epoch:
        return ""
    return f"pip install {name}=={listed}"


def _empty_details_html() -> str:
    return """<!doctype html><html><body><h2>No extensions discovered</h2></body></html>"""


def _link(url: Any) -> str:
    text = str(url or "").strip()
    if not text:
        return ""
    escaped = html.escape(text)
    return f'<a href="{escaped}">{escaped}</a>'


def _list_block(title: str, values: Sequence[str]) -> str:
    items = "".join(f"<li>{html.escape(str(value))}</li>" for value in values)
    return f'<div class="problem"><b>{html.escape(title)}</b><ul>{items}</ul></div>'


def _can_show_install_commands(plugin: dict[str, Any]) -> bool:
    # A Partly installed reader (MNE imports, other readers missing) still shows its install command.
    return not plugin.get("reader_complete", plugin.get("installed"))


def _menu_text(record: ExtensionRecord) -> str:
    if record.source_type == ExtensionSourceType.BUNDLED and record.name in _BUNDLED_PLUGIN_MENU_SUMMARIES:
        return _BUNDLED_PLUGIN_MENU_SUMMARIES[record.name]
    if record.spec is None or not record.spec.menus:
        return ""
    menu = record.spec.menus[0]
    return " > ".join(part for part in (*menu.path, menu.label) if part)


def _first_pop_function(record: ExtensionRecord) -> str:
    if record.spec is None or not record.spec.pop_functions:
        return ""
    return record.spec.pop_functions[0].name


def _folder_name(record: ExtensionRecord, package_name: str) -> str:
    if record.source_type == ExtensionSourceType.BUNDLED and package_name:
        return package_name.rsplit(".", 1)[-1]
    return package_name or record.name


def _source_detail(record: ExtensionRecord) -> str:
    if record.source_type == ExtensionSourceType.BUNDLED:
        return "Bundled with EEGPrep"
    if record.entry_point_name:
        return f"{record.source_type.value}; entry point {record.entry_point_name}"
    return record.source_type.value


def _is_active(plugin: dict[str, Any]) -> bool:
    status = str(plugin.get("status", ""))
    return bool(plugin.get("installed", extension_status_is_installed(status))) and extension_status_is_active(status)


def _plugin_sort_key(plugin: dict[str, Any]) -> tuple[int, int, str]:
    status_rank = {
        ExtensionStatus.BUNDLED.value: 0,
        ExtensionStatus.INSTALLED.value: 1,
        ExtensionStatus.DISABLED.value: 2,
        ExtensionStatus.INCOMPATIBLE.value: 3,
        ExtensionStatus.MISSING_DEPENDENCY.value: 4,
        ExtensionStatus.FAILED_IMPORT.value: 5,
        ExtensionStatus.INVALID_SPEC.value: 6,
        ExtensionStatus.CURATED.value: 7,
        ExtensionStatus.UNKNOWN.value: 8,
    }
    return (
        status_rank.get(str(plugin.get("status")), 9),
        int(plugin.get("_order", 9999)),
        _normalize_name(str(plugin.get("name") or "")),
    )


def _dedupe(values: Any) -> tuple[str, ...]:
    result: list[str] = []
    seen: set[str] = set()
    if values is None:
        return ()
    if isinstance(values, str):
        iterable = (values,)
    else:
        iterable = values
    for value in iterable:
        text = str(value).strip()
        if not text:
            continue
        key = _normalize_name(text)
        if key in seen:
            continue
        seen.add(key)
        result.append(text)
    return tuple(result)


def _normalize_name(name: str) -> str:
    return str(name).strip().lower()


__all__ = [
    "EXTERNAL_PLUGIN_NOTICE",
    "bundled_plugins",
    "format_plugin_menu",
    "plugin_menu",
    "plugin_status",
]
