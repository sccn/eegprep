"""Check that an installed plugin works: the same check after an install, at submission, and in a plugin's own tests.

Command line: ``eegprep-check-plugin eeglab_plugin_biopac --version 1.1``.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from importlib import metadata
import json
import subprocess
import sys

from packaging.utils import canonicalize_name

from eegprep.extensions import ExtensionRegistry, extension_status_is_active


@dataclass(frozen=True)
class PluginCheck:
    """Result of checking one installed plugin package."""

    name: str
    version: str = ""
    errors: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Return whether the plugin is installed and works."""
        return not self.errors


def plugin_check(pip_name: str, version: str = "") -> PluginCheck:
    """Check the plugin package ``pip_name`` in this Python environment.

    The package must be installed (at ``version`` when given), declare a plugin
    that EEGPrep accepts, and every function it declares must import.
    """
    try:
        installed = metadata.version(pip_name)
    except metadata.PackageNotFoundError:
        return PluginCheck(pip_name, errors=(f"{pip_name} is not installed",))
    errors = []
    if version and installed != version:
        errors.append(f"{pip_name} {installed} is installed, not {version}")

    # The registry of the menus, bundled plugins included: a name one of them has makes the plugin invalid.
    registry = ExtensionRegistry()
    records = [
        record
        for record in registry.discover()
        if canonicalize_name(record.package_name) == canonicalize_name(pip_name)
    ]
    if not records:
        errors.append(f"{pip_name} declares no EEGPrep plugin (no eeglab.plugins entry point)")
    for record in records:
        if record.spec is None or not extension_status_is_active(record.status):
            errors.extend(record.errors or (f"plugin {record.name} has status {record.status.value}",))
            continue
        for function in (*record.spec.pop_functions, *record.spec.actions):
            try:
                if not callable(function.load()):
                    errors.append(f"{function.name} is not a function")
            except Exception as exc:
                errors.append(f"{function.name} cannot be imported: {exc.__cause__ or exc}")
    return PluginCheck(pip_name, installed, tuple(dict.fromkeys(errors)))


def run_plugin_check(pip_name: str, version: str = "", *, python: str = sys.executable) -> PluginCheck:
    """Run ``plugin_check`` in a new process of ``python``.

    A new process sees a package installed a moment ago, and a plugin that
    crashes at import cannot take the caller down with it.
    """
    command = [python, "-m", "eegprep.functions.adminfunc.plugin_check", pip_name, "--json"]
    if version:
        command += ["--version", version]
    done = subprocess.run(command, capture_output=True, text=True)
    try:
        report = json.loads(done.stdout.strip().splitlines()[-1])
    except (IndexError, ValueError):
        return PluginCheck(pip_name, errors=(f"the check did not finish: {done.stderr.strip()[-500:]}",))
    return PluginCheck(report["name"], report["version"], tuple(report["errors"]))


def main(argv: list[str] | None = None) -> int:
    """Check one installed plugin package and return 0 when it works."""
    parser = argparse.ArgumentParser(description="Check that an installed EEGPrep plugin works.")
    parser.add_argument("pip_name", help="package name, such as eeglab_plugin_biopac")
    parser.add_argument("--version", default="", help="version that must be installed")
    parser.add_argument("--json", action="store_true", help="print the result as one line of JSON")
    args = parser.parse_args(argv)
    check = plugin_check(args.pip_name, args.version)
    if args.json:
        print(json.dumps(asdict(check)))
    elif check.ok:
        print(f"{check.name} {check.version}: OK")
    else:
        print(f"{check.name}: " + "\n  ".join(("FAILED", *check.errors)))
    return 0 if check.ok else 1


if __name__ == "__main__":
    sys.exit(main())
