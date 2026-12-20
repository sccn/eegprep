"""Install, check and remove a plugin in a real throwaway environment, and read the plugin server's list."""

from __future__ import annotations

from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from importlib import metadata
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import threading
import time

import pytest

from eegprep import __version__
from eegprep.functions.adminfunc.plugin_check import run_plugin_check
from eegprep.functions.adminfunc.plugin_getweb import PluginServerError, plugin_getweb
from eegprep.functions.adminfunc.plugin_install import plugin_install
from eegprep.functions.adminfunc.plugin_menu import _build_plugin_dialog, _count_install, plugin_menu
from eegprep.functions.adminfunc.plugin_remove import plugin_remove

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / "examples" / "extensions" / "eeglab_plugin_example"
PLUGIN = "eeglab_plugin_example"
UV = shutil.which("uv")

pytestmark = [pytest.mark.slow, pytest.mark.skipif(UV is None, reason="uv builds the test environment")]


def _run(*command: str) -> None:
    subprocess.run(command, check=True, capture_output=True, text=True)


def _build_wheel(source: Path, wheels: Path) -> None:
    _run(UV, "build", "--quiet", "--wheel", "--out-dir", str(wheels), str(source))


def _build_variant(tmp_path_factory: pytest.TempPathFactory, wheels: Path, version: str, change) -> None:
    """Build into ``wheels`` a copy of the example plugin at ``version``, after ``change(package folder)``."""
    source = tmp_path_factory.mktemp("variant") / PLUGIN
    shutil.copytree(EXAMPLE, source, ignore=shutil.ignore_patterns("build", "*.egg-info"))
    change(source / "src" / PLUGIN)
    pyproject = source / "pyproject.toml"
    pyproject.write_text(pyproject.read_text().replace('version = "0.1.0"', f'version = "{version}"'))
    _build_wheel(source, wheels)


def _hundredfold_gain(package: Path) -> None:
    function = package / "pop_example_gain.py"
    function.write_text(function.read_text().replace("* float(gain)", "* float(gain) * 100"))


@pytest.fixture(scope="module")
def wheels(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A folder used as an offline package index: the example plugin 0.1.0, a broken 0.2.0 and a working 0.3.0."""
    root = tmp_path_factory.mktemp("wheels")
    _build_wheel(EXAMPLE, root)
    _build_variant(tmp_path_factory, root, "0.2.0", lambda package: (package / "help" / "pop_example_gain.md").unlink())
    _build_variant(tmp_path_factory, root, "0.3.0", _hundredfold_gain)
    return root


def _environment(tmp_path_factory: pytest.TempPathFactory, *, pip: bool) -> str:
    root = tmp_path_factory.mktemp("env")
    _run(UV, "venv", "--quiet", "--python", sys.executable, *(["--seed"] if pip else []), str(root))
    python = str(root / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python"))
    _run(UV, "pip", "install", "--quiet", "--python", python, "-e", str(REPO))
    return python


@pytest.fixture(scope="module")
def python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The interpreter of a fresh environment that has EEGPrep and pip."""
    return _environment(tmp_path_factory, pip=True)


def _offline(wheels: Path) -> tuple[str, ...]:
    return ("--no-index", "--find-links", str(wheels))


def test_install_check_remove_cycle(python: str, wheels: Path) -> None:
    assert not run_plugin_check(PLUGIN, python=python).ok

    installed = plugin_install(PLUGIN, "0.1.0", python=python, index_args=_offline(wheels))

    assert installed.ok, installed.message
    assert run_plugin_check(PLUGIN, "0.1.0", python=python).ok
    # import eegprep gives the plugin's functions, and imports the plugin only when one is used
    _run(
        python,
        "-c",
        "import sys, eegprep\n"
        f"assert '{PLUGIN}' not in sys.modules\n"
        f"assert eegprep.pop_example_gain.__module__ == '{PLUGIN}.pop_example_gain'\n"
        "from eegprep import pop_example_gain\n",
    )

    removed = plugin_remove(PLUGIN, python=python)

    assert removed.ok, removed.message
    _run(python, "-c", "import eegprep; assert not hasattr(eegprep, 'pop_example_gain')")
    check = run_plugin_check(PLUGIN, python=python)
    assert not check.ok and "not installed" in " ".join(check.errors)


def test_install_with_uv_when_the_environment_has_no_pip(tmp_path_factory, wheels: Path, tmp_path, monkeypatch) -> None:
    python = _environment(tmp_path_factory, pip=False)
    # EEGPrep started from a project folder whose uv settings the installed numpy does not meet
    (tmp_path / "pyproject.toml").write_text('[tool.uv]\nconstraint-dependencies = ["numpy<1.0"]\n')
    monkeypatch.chdir(tmp_path)

    installed = plugin_install(PLUGIN, "0.1.0", python=python, index_args=_offline(wheels))

    assert installed.ok, installed.message
    assert plugin_remove(PLUGIN, python=python).ok


def test_a_plugin_that_fails_its_check_is_removed_again(python: str, wheels: Path) -> None:
    result = plugin_install(PLUGIN, "0.2.0", python=python, index_args=_offline(wheels))

    assert (result.ok, result.reason) == (False, "check_failed")
    assert "help/pop_example_gain.md" in result.message
    assert "not installed" in " ".join(run_plugin_check(PLUGIN, python=python).errors)


def test_a_failed_update_puts_the_working_version_back(python: str, wheels: Path) -> None:
    assert plugin_install(PLUGIN, "0.1.0", python=python, index_args=_offline(wheels)).ok

    result = plugin_install(PLUGIN, "0.2.0", python=python, index_args=_offline(wheels))

    assert (result.ok, result.reason) == (False, "check_failed")
    assert "0.1.0 was put back" in result.message
    assert run_plugin_check(PLUGIN, "0.1.0", python=python).ok
    assert plugin_remove(PLUGIN, python=python).ok


def test_a_failed_update_puts_back_a_version_the_index_does_not_have(python: str, wheels: Path, tmp_path) -> None:
    # version 0.1.0 came from a local wheel: the index used for the update only has the broken 0.2.0
    (broken,) = wheels.glob("*-0.2.0-*.whl")
    shutil.copy(broken, tmp_path)
    assert plugin_install(PLUGIN, "0.1.0", python=python, index_args=_offline(wheels)).ok

    result = plugin_install(PLUGIN, "0.2.0", python=python, index_args=_offline(tmp_path))

    assert (result.ok, result.reason) == (False, "check_failed")
    assert "0.1.0 was put back" in result.message
    assert run_plugin_check(PLUGIN, "0.1.0", python=python).ok
    assert plugin_remove(PLUGIN, python=python).ok


def test_a_version_that_could_not_be_put_back_is_not_reported_as_put_back(python: str, wheels: Path) -> None:
    assert plugin_install(PLUGIN, "0.1.0", python=python, index_args=_offline(wheels)).ok
    # the installed version no longer lists its manifest among its files, so the manifest is not kept for the update
    find_site = f"import importlib.metadata as m; print(m.distribution('{PLUGIN}').locate_file(''))"
    site = subprocess.run([python, "-c", find_site], capture_output=True, text=True, check=True).stdout.strip()
    record = Path(site) / f"{PLUGIN}-0.1.0.dist-info" / "RECORD"
    record.write_text("".join(line for line in record.read_text().splitlines(True) if "eeglab_plugin.json" not in line))

    result = plugin_install(PLUGIN, "0.2.0", python=python, index_args=_offline(wheels))

    assert (result.ok, result.reason) == (False, "check_failed")
    assert "0.1.0 could not be put back" in result.message and result.log in result.message
    assert not run_plugin_check(PLUGIN, python=python).ok
    assert plugin_remove(PLUGIN, python=python).ok


def test_the_running_session_uses_the_plugin_code_that_is_installed_now(python: str, wheels: Path) -> None:
    # EEGPrep itself installs, updates and removes: the script runs in the environment it changes
    script = f"""
import sys
import numpy as np
import eegprep
from eegprep.functions.adminfunc.plugin_install import plugin_install
from eegprep.functions.adminfunc.plugin_remove import plugin_remove

index = {_offline(wheels)!r}
EEG = {{"data": np.ones((1, 2))}}
installed = plugin_install("{PLUGIN}", "0.1.0", index_args=index)
assert installed.ok and "Restart" not in installed.message, installed.message
assert eegprep.pop_example_gain(EEG, 2)["data"][0, 0] == 2

updated = plugin_install("{PLUGIN}", "0.3.0", index_args=index)
assert updated.ok, updated.message
assert eegprep.pop_example_gain(EEG, 2)["data"][0, 0] == 200, "the function of version 0.1.0 still runs"
assert "Restart EEGPrep" in updated.message, updated.message

removed = plugin_remove("{PLUGIN}")
assert removed.ok and "Restart EEGPrep" in removed.message, removed.message
assert not hasattr(eegprep, "pop_example_gain"), "the function of the removed plugin can still be called"
assert "{PLUGIN}" not in sys.modules
"""
    done = subprocess.run([python, "-c", script], capture_output=True, text=True)

    assert done.returncode == 0, done.stderr


def test_install_failures_say_why(python: str, wheels: Path) -> None:
    missing = plugin_install("eeglab_plugin_does_not_exist", python=python, index_args=_offline(wheels))
    assert (missing.ok, missing.reason) == (False, "not_found")

    # nothing listens on port 9 of this machine: a real refused connection
    unreachable = ("--index-url", "http://127.0.0.1:9/simple", "--retries", "0", "--timeout", "3")
    offline = plugin_install(PLUGIN, "0.1.0", python=python, index_args=unreachable)
    assert (offline.ok, offline.reason) == (False, "no_connection")

    old = plugin_install(PLUGIN, "0.1.0", requires_eegprep=">=99", python=python, index_args=_offline(wheels))
    assert (old.ok, old.reason) == (False, "incompatible")
    assert __version__ in old.message
    assert Path(missing.log).is_file()


def test_the_log_is_private_and_leaves_out_the_password_of_the_index(python: str) -> None:
    index = ("--index-url", "http://reader:s3cret@127.0.0.1:9/simple", "--retries", "0", "--timeout", "3")

    first = plugin_install(PLUGIN, "0.1.0", python=python, index_args=index)
    second = plugin_install(PLUGIN, "0.1.0", python=python, index_args=index)

    text = Path(first.log).read_text()
    assert "127.0.0.1:9/simple" in text and "s3cret" not in text
    assert first.log != second.log
    if sys.platform != "win32":
        assert stat.S_IMODE(Path(first.log).stat().st_mode) == 0o600


def test_a_failed_install_from_an_index_with_a_password_says_why(python: str) -> None:
    # The address carries credentials, with and without a port. Nothing listens on port 9, and a name
    # under .invalid never resolves (a runner can have a web server on port 80 of 127.0.0.1).
    for index in ("http://user:secret@127.0.0.1:9/simple", "http://user:secret@plugin-index.invalid/simple"):
        result = plugin_install(
            PLUGIN, "0.1.0", python=python, index_args=("--index-url", index, "--retries", "0", "--timeout", "3")
        )

        assert (result.ok, result.reason) == (False, "no_connection"), result.message
        assert "secret" not in Path(result.log).read_text()


def test_only_plugins_can_be_removed(python: str) -> None:
    result = plugin_remove("numpy", python=python)

    assert (result.ok, result.reason) == (False, "not_a_plugin")
    _run(python, "-c", "import numpy")


def test_an_installed_package_that_is_not_a_plugin_is_left_alone(python: str, wheels: Path) -> None:
    result = plugin_install("numpy", python=python, index_args=_offline(wheels))

    assert (result.ok, result.reason) == (False, "not_a_plugin")
    _run(python, "-c", "import numpy")


def test_a_requirement_is_refused_as_a_plugin_name(python: str, wheels: Path) -> None:
    # pip takes "numpy>=2" for the installed numpy: installing it changes nothing, uninstalling it removes numpy
    installed = plugin_install("numpy>=2", python=python, index_args=_offline(wheels))
    removed = plugin_remove("numpy>=2", python=python)

    for result in (installed, removed):
        assert (result.ok, result.reason, result.log) == (False, "invalid_name", "")
    _run(python, "-c", "import numpy")


class _ListHandler(BaseHTTPRequestHandler):
    def __init__(self, body: bytes, *args, **kwargs) -> None:
        self.body = body
        super().__init__(*args, **kwargs)

    def do_GET(self) -> None:
        self.server.paths.append(self.path)
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(self.body)

    def log_message(self, format: str, *args) -> None:
        pass


def _serve(body: bytes) -> HTTPServer:
    server = HTTPServer(("127.0.0.1", 0), partial(_ListHandler, body))
    server.paths = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def test_server_list_gets_the_installed_status_of_each_plugin() -> None:
    numpy_version = metadata.version("numpy")
    listed = [
        {"plugin": "same", "pypi_name": "numpy", "version": numpy_version, "requires_eegprep": ""},
        {"plugin": "newer", "pypi_name": "numpy", "version": "999.0", "requires_eegprep": ""},
        {"plugin": "absent", "pypi_name": PLUGIN, "version": "0.1.0", "requires_eegprep": ">=0.5"},
        {"plugin": "future", "pypi_name": PLUGIN, "version": "0.1.0", "requires_eegprep": ">=99"},
    ]
    server = _serve(json.dumps(listed).encode())
    try:
        plugins = plugin_getweb(f"http://127.0.0.1:{server.server_port}/list")
    finally:
        server.shutdown()

    assert [(p["plugin"], p["status"], p["installed"]) for p in plugins] == [
        ("same", "installed", numpy_version),
        ("newer", "update", numpy_version),
        ("absent", "notinstalled", ""),
        ("future", "incompatible", ""),
    ]


def test_server_list_errors_are_reported() -> None:
    with pytest.raises(PluginServerError, match="reach"):
        plugin_getweb("http://127.0.0.1:9/list", timeout=3)

    server = _serve(b"<html>maintenance</html>")
    try:
        with pytest.raises(PluginServerError, match="answer"):
            plugin_getweb(f"http://127.0.0.1:{server.server_port}/list")
    finally:
        server.shutdown()


def test_an_install_is_counted_on_the_server_the_list_came_from() -> None:
    server = _serve(b"")
    try:
        _count_install(f"http://127.0.0.1:{server.server_port}/python/list.php", {"plugin": "biopac", "version": "1.1"})
    finally:
        server.shutdown()

    assert server.paths == ["/python/plugin_increment.php?plugin=biopac&version=1.1"]


def _process_events_until(qt, condition, seconds: float = 120) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "the dialog did not get there in time"
        qt.QtWidgets.QApplication.processEvents()
        time.sleep(0.02)


def test_the_manager_stays_open_until_an_install_has_finished(qt_dialogs, python: str, wheels: Path) -> None:
    qt = qt_dialogs.qt
    _app = qt.QtWidgets.QApplication.instance() or qt.QtWidgets.QApplication([])
    listed = [{"plugin": "example", "pypi_name": PLUGIN, "version": "0.1.0", "requires_eegprep": ""}]
    server = _serve(json.dumps(listed).encode())
    dialog = _build_plugin_dialog(
        plugin_menu(show=False),
        server_url=f"http://127.0.0.1:{server.server_port}/list",
        install_options={"python": python, "index_args": _offline(wheels)},
    )
    dialog.show()
    table = dialog.findChild(qt.QtWidgets.QTableWidget, "extension_table")
    try:
        _process_events_until(qt, lambda: table.findItems("example", qt.QtCore.Qt.MatchFlag.MatchExactly))
        table.selectRow(table.findItems("example", qt.QtCore.Qt.MatchFlag.MatchExactly)[0].row())
        dialog.findChild(qt.QtWidgets.QPushButton, "install_plugin").click()

        dialog.close()

        assert dialog.isVisible()
        assert "wait" in dialog.findChild(qt.QtWidgets.QLabel, "plugin_action_note").text().lower()
        _process_events_until(qt, lambda: qt_dialogs.messages)
        assert "is installed" in qt_dialogs.messages[0][1]
        assert run_plugin_check(PLUGIN, "0.1.0", python=python).ok
        dialog.close()
        assert not dialog.isVisible()
    finally:
        server.shutdown()
        plugin_remove(PLUGIN, python=python)
