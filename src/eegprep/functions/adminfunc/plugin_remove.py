"""Remove an installed plugin package (EEGLAB's plugin_remove.m)."""

from __future__ import annotations

import sys

from packaging.utils import canonicalize_name

from eegprep.functions.adminfunc.plugin_install import (
    PluginInstallResult,
    _environment,
    _forget_loaded_plugin,
    _installer,
    _invalid_name,
    _new_log,
    _plugin_packages,
    _run,
    valid_package_name,
)


def plugin_remove(pip_name: str, *, python: str = sys.executable) -> PluginInstallResult:
    """Remove the plugin package ``pip_name`` from the environment of ``python``.

    Only a package that declares an EEGPrep plugin is removed, so this cannot be
    used to remove EEGPrep or one of its dependencies. The packages the plugin
    brought in stay installed.

    Returns:
        The result. ``reason`` is ``removed`` on success, else ``invalid_name``,
        ``not_installed``, ``not_a_plugin``, ``no_installer`` or ``failed``.
    """
    if not valid_package_name(pip_name):
        return _invalid_name(pip_name)
    name = canonicalize_name(pip_name)
    installed = _environment(python)
    if name not in installed:
        return PluginInstallResult(False, "not_installed", f"{pip_name} is not installed.")
    if not installed[name][1]:
        return PluginInstallResult(False, "not_a_plugin", f"{pip_name} is not an EEGPrep plugin and was not removed.")
    installer = _installer(python)
    if installer is None:
        return PluginInstallResult(False, "no_installer", f"Neither pip nor uv is available to change {python}.")
    packages = _plugin_packages(pip_name, python)
    log = _new_log(pip_name)
    done = _run([*installer.uninstall, pip_name], log)
    if done.returncode != 0 or name in _environment(python):
        return PluginInstallResult(False, "failed", f"{pip_name} could not be removed. Details are in {log}.", str(log))
    note = _forget_loaded_plugin(packages, python)
    return PluginInstallResult(True, "removed", f"{pip_name} was removed.{note}", str(log))
