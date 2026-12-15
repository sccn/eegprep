"""Read the list of available plugins from the plugin server (EEGLAB's plugin_getweb.m)."""

from __future__ import annotations

from importlib import metadata
import json
from typing import Any
import urllib.error
import urllib.request

from packaging.version import InvalidVersion, Version

from eegprep import __version__
from eegprep.extensions import extension_version_satisfies

PLUGIN_SERVER_URL = "https://sccn.ucsd.edu/eeglab/plugin_uploader/python/plugin_list_json.php"

STATUS_INSTALLED = "installed"
STATUS_UPDATE = "update"
STATUS_NOT_INSTALLED = "notinstalled"
STATUS_INCOMPATIBLE = "incompatible"


class PluginServerError(RuntimeError):
    """Raised when the list of plugins cannot be read from the server."""


def plugin_getweb(url: str = PLUGIN_SERVER_URL, *, timeout: float = 5.0) -> list[dict[str, Any]]:
    """Return the plugins the server lists, each with its status in this Python environment.

    The server answers with a JSON list. Each plugin has at least ``plugin`` (its
    name), ``pypi_name``, ``version`` and ``requires_eegprep``. This function adds
    ``installed`` (the installed version, or ``""``) and ``status``: ``installed``,
    ``update``, ``notinstalled``, or ``incompatible`` when this EEGPrep is not in
    ``requires_eegprep``. No list of installed plugins is kept: each package name
    is looked up in the environment.
    """
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            body = response.read()
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        raise PluginServerError(f"Cannot reach the plugin server ({url}): {getattr(exc, 'reason', exc)}") from exc
    try:
        listed = json.loads(body)
        plugins = [dict(plugin, **_local_status(plugin)) for plugin in listed]
    except (ValueError, TypeError, KeyError) as exc:
        raise PluginServerError(f"The plugin server gave an answer that is not a plugin list ({url})") from exc
    return plugins


def _local_status(plugin: dict[str, Any]) -> dict[str, str]:
    try:
        installed = metadata.version(plugin["pypi_name"])
    except metadata.PackageNotFoundError:
        installed = ""
    requires = str(plugin.get("requires_eegprep") or "")
    if requires and not extension_version_satisfies(__version__, requires):
        status = STATUS_INCOMPATIBLE
    elif not installed:
        status = STATUS_NOT_INSTALLED
    elif _newer(str(plugin["version"]), installed):
        status = STATUS_UPDATE
    else:
        status = STATUS_INSTALLED
    return {"installed": installed, "status": status}


def _newer(listed: str, installed: str) -> bool:
    try:
        return Version(listed) > Version(installed)
    except InvalidVersion:
        return listed != installed
