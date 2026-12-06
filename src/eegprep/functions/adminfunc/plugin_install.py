"""Install a plugin package and check it afterwards (EEGLAB's plugin_install.m)."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import NamedTuple
import urllib.error
import urllib.request

from packaging.utils import canonicalize_name

from eegprep import __version__, _forget_plugin_code
from eegprep.extensions import EXTENSION_ENTRY_POINT_GROUP, PLUGIN_ENTRY_POINT_GROUP, extension_version_satisfies
from eegprep.functions.adminfunc.plugin_check import run_plugin_check

PYPI_INDEX_URL = "https://pypi.org/simple/"
# Printed by the installed packages of an environment: name, version, and whether it declares a plugin.
_ENVIRONMENT_SCRIPT = """
import importlib.metadata as m, json
print(json.dumps({d.metadata["Name"]: [d.version, any(e.group in ("eeglab.plugins", "eegprep.extensions")
      for e in d.entry_points)] for d in m.distributions() if d.metadata["Name"]}))
"""
# Printed by the environment of a package: where each file of its RECORD is on disk.
_FILES_SCRIPT = """
import importlib.metadata as m, json, sys
d = m.distribution(sys.argv[1])
print(json.dumps([str(d.locate_file(f)) for f in d.files or []]))
"""
# A bare distribution name. A requirement such as "numpy>=2" names an installed package to pip.
_PACKAGE_NAME = re.compile(r"[A-Za-z0-9]([A-Za-z0-9._-]*[A-Za-z0-9])?")
# The user and password of a URL such as https://user:password@host/simple, which the log must not keep.
_URL_CREDENTIALS = re.compile(r"(?<=://)[^/@\s]+@")
_RESTART_NOTE = " Restart EEGPrep to be sure that nothing still uses the code loaded before."
# What pip and uv print for each kind of failure, most specific first.
_FAILURES = (
    (
        "no_connection",
        r"connection|connect error|name resolution|name or service not known|nodename nor servname"
        r"|network is unreachable|timed out|dns error|error sending request",
        "The package server cannot be reached. Check the internet connection and try again.",
    ),
    (
        "not_found",
        r"no matching distribution|could not find a version|was not found in the package registry"
        r"|no version of|there is no version",
        "The package or this version of it was not found.",
    ),
    (
        "conflict",
        r"resolutionimpossible|conflicting dependencies|no solution found|unsatisfiable",
        "The plugin needs packages that conflict with those installed.",
    ),
    (
        "not_writable",
        r"permission denied|externally-managed-environment|read-only file system",
        "This Python environment cannot be changed (no permission to write to it).",
    ),
)


@dataclass(frozen=True)
class PluginInstallResult:
    """Outcome of installing or removing a plugin: ``reason`` names it, ``message`` is for the user."""

    ok: bool
    reason: str
    message: str
    log: str = ""


def valid_package_name(name: str) -> bool:
    """Return whether ``name`` is a package name alone, without a version, an option or a URL."""
    return bool(_PACKAGE_NAME.fullmatch(name))


def _invalid_name(pip_name: str) -> PluginInstallResult:
    """Return the result for a plugin name that is not a package name."""
    message = f"{pip_name!r} is not a package name. Give the name alone, such as eeglab_plugin_biopac."
    return PluginInstallResult(False, "invalid_name", message)


def plugin_install(
    pip_name: str,
    version: str = "",
    *,
    requires_eegprep: str = "",
    python: str = sys.executable,
    index_args: tuple[str, ...] = (),
    allow_changes: bool = False,
) -> PluginInstallResult:
    """Install the plugin package ``pip_name`` into the environment of ``python`` and check it.

    Args:
        pip_name: Package name, such as ``eeglab_plugin_biopac``.
        version: Version to install. The latest when empty.
        requires_eegprep: EEGPrep versions the plugin accepts, as the server lists
            them. Checked before anything is downloaded.
        python: Interpreter of the environment to install into.
        index_args: Extra arguments for pip or uv that choose the package index.
        allow_changes: Install even when packages already installed would change.

    Returns:
        The result. ``reason`` is ``installed`` on success, else one of
        ``invalid_name``, ``incompatible``, ``not_a_plugin``, ``no_installer``, ``no_connection``, ``not_found``,
        ``conflict``, ``not_writable``, ``changes_eegprep``, ``changes_packages``,
        ``check_failed`` or ``failed``. A plugin that fails its check is removed
        again. When it replaced another version, the files of that version are
        put back and checked, and the message says whether this worked. After a
        change to the running environment, the code this process had loaded from
        the plugin is forgotten, and the message asks for a restart when there
        was some.
    """
    if not valid_package_name(pip_name):
        return _invalid_name(pip_name)
    if requires_eegprep and not extension_version_satisfies(__version__, requires_eegprep):
        message = f"{pip_name} needs EEGPrep {requires_eegprep}. This is EEGPrep {__version__}."
        return PluginInstallResult(False, "incompatible", message)
    installed = _environment(python)
    previous, is_plugin = installed.get(canonicalize_name(pip_name), ["", True])
    if previous and not is_plugin:
        message = f"{pip_name} is installed and is not an EEGPrep plugin, so it was left as it is."
        return PluginInstallResult(False, "not_a_plugin", message)
    installer = _installer(python)
    if installer is None:
        return PluginInstallResult(False, "no_installer", f"Neither pip nor uv is available to install into {python}.")
    packages = _plugin_packages(pip_name, python)
    log = _new_log(pip_name)
    target = f"{pip_name}=={version}" if version else pip_name
    install = [*installer.install, *index_args, target]

    planned = _run([*install, "--dry-run"], log)
    if planned.returncode != 0:
        return _failure(planned, log, index_args)
    changed = _changed_packages(planned, installed, pip_name)
    if "eegprep" in changed:
        message = f"Installing {pip_name} would replace EEGPrep itself. Update EEGPrep first."
        return PluginInstallResult(False, "changes_eegprep", message, str(log))
    if changed and not allow_changes:
        message = f"Installing {pip_name} would change packages already installed: {', '.join(sorted(changed))}."
        return PluginInstallResult(False, "changes_packages", message, str(log))

    with tempfile.TemporaryDirectory(prefix="eegprep-plugin-") as backup:
        # The index may not have the installed version (a local wheel, an editable install): its files are kept.
        saved = _save_installed_files(pip_name, python, Path(backup)) if previous else []
        done = _run(install, log)
        if done.returncode != 0:
            return _failure(done, log, index_args)
        check = run_plugin_check(pip_name, version, python=python)
        if check.ok:
            note = _forget_loaded_plugin(packages, python)
            return PluginInstallResult(True, "installed", f"{pip_name} {check.version} is installed.{note}", str(log))
        _run([*installer.uninstall, pip_name], log)
        outcome = ", so it was removed again"
        if previous and previous != check.version:
            outcome = _put_back(saved, pip_name, previous, python, log)
    _forget_loaded_plugin(packages, python)
    message = f"{pip_name} was installed but does not work{outcome}: " + "; ".join(check.errors)
    return PluginInstallResult(False, "check_failed", message, str(log))


def _save_installed_files(pip_name: str, python: str, backup: Path) -> list[tuple[Path, Path]]:
    """Copy the files of the installed ``pip_name`` into ``backup`` and return ``(copy, original)`` pairs."""
    done = subprocess.run([python, "-c", _FILES_SCRIPT, pip_name], capture_output=True, text=True, check=True)
    saved = []
    for index, original in enumerate(map(Path, json.loads(done.stdout))):
        if original.is_file():
            saved.append((Path(shutil.copy2(original, backup / str(index))), original))
    return saved


def _put_back(saved: list[tuple[Path, Path]], pip_name: str, previous: str, python: str, log: Path) -> str:
    """Copy the saved files of version ``previous`` back, check it, and return what to tell the user."""
    for copy, original in saved:
        original.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(copy, original)
    restored = run_plugin_check(pip_name, previous, python=python)
    if restored.ok:
        return f", so version {previous} was put back"
    with log.open("a") as handle:
        handle.write(f"Version {previous} was not put back: {'; '.join(restored.errors)}\n")
    return f" and version {previous} could not be put back (details are in {log})"


def _plugin_packages(pip_name: str, python: str) -> set[str]:
    """Return the top-level packages of the plugin ``pip_name`` installed in the running environment.

    Empty when ``python`` is another environment: this process holds none of its code.
    """
    if python != sys.executable:
        return set()
    try:
        entry_points = metadata.distribution(pip_name).entry_points
    except metadata.PackageNotFoundError:
        return set()
    groups = (PLUGIN_ENTRY_POINT_GROUP, EXTENSION_ENTRY_POINT_GROUP)
    return {entry_point.module.split(".")[0] for entry_point in entry_points if entry_point.group in groups}


def _forget_loaded_plugin(packages: set[str], python: str) -> str:
    """Forget the plugin code of this process once ``python``, when it runs it, was changed.

    Returns:
        The note for the result message when code of ``packages`` had been loaded, else "".
    """
    if python != sys.executable:
        return ""
    return _RESTART_NOTE if _forget_plugin_code(packages) else ""


class _Installer(NamedTuple):
    """The start of the install and uninstall commands of pip, or of uv where pip is absent."""

    install: list[str]
    uninstall: list[str]


def _installer(python: str) -> _Installer | None:
    if subprocess.run([python, "-m", "pip", "--version"], capture_output=True).returncode == 0:
        pip = [python, "-m", "pip"]
        return _Installer([*pip, "install"], [*pip, "uninstall", "--yes"])
    uv = shutil.which("uv")
    if uv is None:
        return None
    # --no-config: uv would apply the settings of a project in the folder EEGPrep was started from.
    uv_pip = [uv, "--no-config", "pip"]
    return _Installer([*uv_pip, "install", "--python", python], [*uv_pip, "uninstall", "--python", python])


def _new_log(pip_name: str) -> Path:
    """Create the log of one operation: a new file that only the user can read."""
    handle, path = tempfile.mkstemp(prefix=f"eegprep-plugin-{canonicalize_name(pip_name)}-", suffix=".log")
    os.close(handle)
    return Path(path)


def _run(command: list[str], log: Path) -> subprocess.CompletedProcess[str]:
    done = subprocess.run(command, capture_output=True, text=True, cwd=tempfile.gettempdir())
    with log.open("a") as handle:
        handle.write(_URL_CREDENTIALS.sub("***@", f"$ {' '.join(command)}\n{done.stdout}{done.stderr}\n"))
    return done


def _environment(python: str) -> dict[str, list]:
    """Return ``{canonical name: [version, is a plugin]}`` for the packages installed for ``python``."""
    done = subprocess.run([python, "-c", _ENVIRONMENT_SCRIPT], capture_output=True, text=True, check=True)
    return {canonicalize_name(name): info for name, info in json.loads(done.stdout).items()}


def _changed_packages(planned: subprocess.CompletedProcess[str], installed: dict[str, list], pip_name: str) -> set[str]:
    """Return the installed packages, other than the plugin, that a dry run says would be replaced."""
    names = re.findall(r"^\s*[-~] ([A-Za-z0-9_.-]+)==", planned.stderr, flags=re.MULTILINE)  # uv
    found = re.search(r"Would install (.+)", planned.stdout)  # pip: "Would install name-1.0 other-2.0"
    if found:
        names += [item.rsplit("-", 1)[0] for item in found.group(1).split()]
    return {canonicalize_name(name) for name in names} & set(installed) - {canonicalize_name(pip_name)}


def _index_reachable(index_args: tuple[str, ...]) -> bool:
    """Return whether the package index answers. pip reports an unreachable index as a missing package."""
    if "--no-index" in index_args:
        return True
    url = index_args[index_args.index("--index-url") + 1] if "--index-url" in index_args else PYPI_INDEX_URL
    # The probe asks whether the host answers, so it goes without the index's user and password
    # (urllib does not read them from the address; an index that wants them answers 401).
    url = _URL_CREDENTIALS.sub("", url)
    try:
        urllib.request.urlopen(url, timeout=5).close()
    except urllib.error.HTTPError:
        return True
    except (urllib.error.URLError, OSError):
        return False
    return True


def _failure(
    done: subprocess.CompletedProcess[str], log: Path, index_args: tuple[str, ...] = ()
) -> PluginInstallResult:
    output = f"{done.stdout}\n{done.stderr}"
    for reason, pattern, message in _FAILURES:
        if reason == "no_connection" and not _index_reachable(index_args):
            return PluginInstallResult(False, reason, f"{message} Details are in {log}.", str(log))
        if re.search(pattern, output, flags=re.IGNORECASE):
            return PluginInstallResult(False, reason, f"{message} Details are in {log}.", str(log))
    last = (output.strip().splitlines() or ["no output"])[-1]
    return PluginInstallResult(False, "failed", f"The install failed: {last} Details are in {log}.", str(log))
