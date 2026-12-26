"""Plugin manifests: a plugin declared by a JSON data file instead of registration code.

A plugin package ships ``eeglab_plugin.json`` and names it in its ``eeglab.plugins``
entry point (``example = "eeglab_example:eeglab_plugin.json"``). The manifest
lists each function the plugin adds and the menu where it appears. It is read from
disk without importing the package, so discovering plugins runs no plugin code, and
the same file can be checked from a wheel without installing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import metadata
import importlib.util
import json
from pathlib import Path
import re
from typing import Any

from packaging.requirements import Requirement

MANIFEST_VERSION = 1
PLUGIN_ENTRY_POINT_GROUP = "eeglab.plugins"
MANIFEST_HELP_DIRECTORY = "help"
MANIFEST_KINDS = ("process", "import", "export")

_NAME_PATTERN = re.compile(r"^[A-Za-z][A-Za-z0-9_]*$")
_TARGET_PATTERN = re.compile(r"^([A-Za-z_][\w.]*):([A-Za-z_]\w*)$")
_MANIFEST_FILE_PATTERN = re.compile(r"\w[\w.-]*\.json")


class ManifestError(ValueError):
    """Raised when a plugin manifest is missing or not valid."""


@dataclass(frozen=True)
class ManifestFunction:
    """One function a plugin adds, with its optional menu item."""

    name: str
    module: str
    attr: str
    menu: tuple[str, ...]
    label: str
    kind: str
    file_title: str = ""
    file_patterns: tuple[str, ...] = ()

    @property
    def help_path(self) -> str:
        """Return the help file of this function, relative to the package."""
        return f"{MANIFEST_HELP_DIRECTORY}/{self.name}.md"


@dataclass(frozen=True)
class PluginManifest:
    """A validated plugin manifest and the package folder it was read from."""

    name: str
    display_name: str
    description: str
    package: str
    root: Path
    functions: tuple[ManifestFunction, ...]


def read_plugin_manifest(package: str, filename: str | None) -> PluginManifest:
    """Read and validate the manifest ``filename`` of the top-level ``package``.

    These are the two parts of an ``eeglab.plugins`` entry point, and ``filename``
    is None when the entry names a module only. The package is located, not
    imported. Every problem found is reported in one ``ManifestError``.
    """
    if not filename or not _MANIFEST_FILE_PATTERN.fullmatch(filename):
        entry = f"{package}:{filename}" if filename else package
        raise ManifestError(
            f"Plugin entry point {entry!r} must name a manifest file, written 'package:eeglab_plugin.json'"
        )
    if "." in package:
        raise ManifestError(f"Plugin manifest package {package!r} must be a top-level package")
    spec = importlib.util.find_spec(package)
    if spec is None or not spec.submodule_search_locations:
        raise ManifestError(f"Plugin package {package!r} is not installed")
    root = Path(next(iter(spec.submodule_search_locations)))
    path = root / filename
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ManifestError(f"Plugin manifest {package}:{filename} cannot be read: {exc}") from exc
    except ValueError as exc:
        raise ManifestError(f"Plugin manifest {package}:{filename} is not valid JSON: {exc}") from exc
    return parse_plugin_manifest(raw, package=package, root=root)


def active_requirements(dist: metadata.Distribution | None) -> list[Requirement]:
    """Return the requirements of ``dist`` that apply to this Python environment.

    A requirement whose marker does not hold here is left out, and so is one
    that only applies to an extra.
    """
    requirements = [Requirement(text) for text in (dist.requires or [])] if dist is not None else []
    return [req for req in requirements if req.marker is None or req.marker.evaluate()]


def installed_plugin_functions(eegprep_version: str) -> dict[str, tuple[str, str]]:
    """Return ``{function name: (module, attribute)}`` for the installed manifest plugins.

    A plugin with a broken manifest, or one that does not accept ``eegprep_version``,
    contributes nothing here; the plugin manager reports why.
    """
    functions: dict[str, tuple[str, str]] = {}
    for entry_point in metadata.entry_points(group=PLUGIN_ENTRY_POINT_GROUP):
        requirements = active_requirements(entry_point.dist)
        if any(req.name.lower() == "eegprep" and eegprep_version not in req.specifier for req in requirements):
            continue
        try:
            manifest = read_plugin_manifest(entry_point.module, entry_point.attr)
        except ManifestError:
            continue
        for function in manifest.functions:
            functions.setdefault(function.name, (function.module, function.attr))
    return functions


def parse_plugin_manifest(raw: Any, *, package: str, root: Path) -> PluginManifest:
    """Validate manifest data and return it, or raise one ``ManifestError`` listing every problem."""
    if not isinstance(raw, dict):
        raise ManifestError("Plugin manifest must be a JSON object")
    errors: list[str] = []
    if raw.get("manifest_version") != MANIFEST_VERSION:
        errors.append(f"manifest_version must be {MANIFEST_VERSION}, got {raw.get('manifest_version')!r}")
    name = raw.get("name")
    if not isinstance(name, str) or not _NAME_PATTERN.match(name):
        errors.append(f"name {name!r} must start with a letter and contain only letters, numbers and _")
    entries = raw.get("functions")
    if not isinstance(entries, list) or not entries:
        errors.append("functions must be a list with at least one function")
        entries = []
    functions = [_parse_function(entry, package, root, errors) for entry in entries]
    if errors:
        raise ManifestError("; ".join(errors))
    return PluginManifest(
        name=name,
        display_name=str(raw.get("display_name") or name),
        description=str(raw.get("description") or ""),
        package=package,
        root=root,
        functions=tuple(function for function in functions if function is not None),
    )


def _parse_function(entry: Any, package: str, root: Path, errors: list[str]) -> ManifestFunction | None:
    if not isinstance(entry, dict):
        errors.append("each function must be a JSON object")
        return None
    name = entry.get("name")
    if not isinstance(name, str) or not _NAME_PATTERN.match(name):
        errors.append(f"function name {name!r} must start with a letter and contain only letters, numbers and _")
        return None
    target = _TARGET_PATTERN.match(str(entry.get("target") or ""))
    if target is None:
        errors.append(f"function {name}: target must be written 'module:function'")
        return None
    module, attr = target.groups()
    if module != package and not module.startswith(f"{package}."):
        errors.append(f"function {name}: target module {module!r} must be inside the package {package!r}")
    menu = entry.get("menu", [])
    if not isinstance(menu, list) or not all(isinstance(part, str) and part for part in menu):
        errors.append(f"function {name}: menu must be a list of menu names, such as ['File', 'Import data']")
        menu = []
    label = entry.get("label", "")
    if menu and not (isinstance(label, str) and label):
        errors.append(f"function {name}: a function with a menu needs a label")
    kind = entry.get("kind", MANIFEST_KINDS[0])
    if kind not in MANIFEST_KINDS:
        errors.append(f"function {name}: kind must be one of {', '.join(MANIFEST_KINDS)}")
    for key in ("file_title", "file_patterns"):
        if key in entry and kind != "import":
            errors.append(f"function {name}: {key} is only allowed for imports")
    title = entry.get("file_title", "")
    if "file_title" in entry and (not isinstance(title, str) or not title.strip()):
        errors.append(f"function {name}: file_title must be a nonblank string")
    patterns = entry.get("file_patterns", [])
    if "file_patterns" in entry and (
        not isinstance(patterns, list)
        or not patterns
        or not all(isinstance(pattern, str) and re.fullmatch(r"[^\s();]+", pattern) for pattern in patterns)
    ):
        errors.append(
            f"function {name}: file_patterns must list one or more globs without whitespace, parentheses or semicolons"
        )
        patterns = []
    function = ManifestFunction(
        name=name,
        module=module,
        attr=attr,
        menu=tuple(menu),
        label=str(label),
        kind=str(kind),
        file_title=title,
        file_patterns=tuple(patterns),
    )
    if not (root / function.help_path).is_file():
        errors.append(f"function {name}: help file {function.help_path} is missing")
    return function
