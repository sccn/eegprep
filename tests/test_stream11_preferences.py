"""Preferences and persistence regressions for F29/F89."""

import importlib
import io
import json
import logging
import os
import sys
from pathlib import Path

import pytest

try:
    from PySide6.QtWidgets import QCheckBox, QScrollArea
except ImportError:
    pytest.skip("PySide6 is required for GUI workflows", allow_module_level=True)

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace, run_console
from eegprep.functions.adminfunc.eeglab import eeglab
from eegprep.functions.adminfunc.pop_editoptions import (
    pop_editoptions,
    pop_editoptions_dialog_spec,
)
from eegprep.functions.guifunc.main_window import build_main_window
from eegprep.functions.guifunc.qt import QtDialogRenderer
from eegprep.functions.guifunc.theme import EEGLAB_BACKGROUND
from tests.test_console_workspace import _FakeShell
from tests.test_stream11_datasets import accept, dialogs as dialogs
from tests.test_stream11_menus import qapp as qapp

pytestmark = [pytest.mark.gui, pytest.mark.modal_dialogs]

_OPTIONS_LEFT_OUT = (
    "option_savetwofiles",
    "option_saveasstruct",
    "option_memmapdata",
    "option_single",
    "option_eegobject",
    "option_scaleicarms",
    "option_showadvanced",
    "option_showpendingplugins",
    "option_htmlingraphics",
    "option_donotusetoolboxes",
    "option_allmenus",
)


@pytest.fixture
def options(tmp_path, monkeypatch):
    previous = dict(EEG_OPTIONS)
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    yield tmp_path / ".eegprep" / "options.json"
    EEG_OPTIONS.clear()
    EEG_OPTIONS.update(previous)


def test_f89_preferences_apply_immediately_and_reload(options, qapp, dialogs):
    window = build_main_window(include_plugins=False)
    pending, _ = dialogs

    def edit(dialog):
        assert dialog.windowTitle() == "Memory options - pop_editoptions()"
        for key in (
            "option_storedisk",
            "option_parallel",
            "option_computeica",
            "option_rememberfolder",
            "option_boundary99",
            "option_checkversion",
        ):
            assert dialog.findChild(QCheckBox, key) is not None
        for key in _OPTIONS_LEFT_OUT:
            assert dialog.findChild(QCheckBox, key) is None
        dialog.findChild(QCheckBox, "option_storedisk").setChecked(True)
        dialog.findChild(QCheckBox, "option_boundary99").setChecked(True)
        accept(dialog)

    pending.append(edit)
    try:
        window.dispatcher.dispatch("pop_editoptions", window.window)
        assert EEG_OPTIONS["option_storedisk"] == EEG_OPTIONS["option_boundary99"] == 1
        saved = json.loads(options.read_text())
        assert saved["option_storedisk"] == 1
        assert (saved["option_savetwofiles"], saved["option_saveasstruct"], saved["option_scaleicarms"]) == (0, 1, 1)
        EEG_OPTIONS.update(option_storedisk=0, option_boundary99=0)
        restarted = eeglab(show=False, include_plugins=False)
        assert EEG_OPTIONS["option_storedisk"] == EEG_OPTIONS["option_boundary99"] == 1
        restarted.window.close()
    finally:
        window.window.close()


@pytest.mark.skipif(sys.platform == "win32", reason="Creating symbolic links may require extra privileges on Windows")
@pytest.mark.parametrize(("existing", "expected_mode"), [(True, 0o664), (False, 0o600)])
def test_preferences_save_through_a_symbolic_link(tmp_path, existing, expected_mode):
    store = tmp_path / "store"
    store.mkdir()
    target = store / "opt.json"
    if existing:
        target.write_text("{}")
        target.chmod(0o664)
    link = tmp_path / "opt.json"
    link.symlink_to(Path("store") / "opt.json")

    pop_editoptions({"option_single": 1}, "option_single", 0, options_path=link, persist=True, gui=False)

    assert link.is_symlink()
    assert link.readlink() == Path("store") / "opt.json"
    assert json.loads(target.read_text())["option_single"] == 0
    assert target.stat().st_mode & 0o777 == expected_mode
    assert list(store.iterdir()) == [target]


@pytest.mark.skipif(sys.platform == "win32", reason="Creating symbolic links may require extra privileges on Windows")
@pytest.mark.parametrize("destination", ["old/../other.json", "old/../opt.json", "missing/opt.json"])
def test_preferences_reject_missing_link_folder(tmp_path, destination):
    other = tmp_path / "other.json"
    other.write_bytes(b"{}")
    link = tmp_path / "opt.json"
    link.symlink_to(destination)

    with pytest.raises(FileNotFoundError):
        pop_editoptions({"option_single": 1}, "option_single", 0, options_path=link, persist=True, gui=False)

    assert link.readlink() == Path(destination)
    assert other.read_bytes() == b"{}"
    assert set(tmp_path.iterdir()) == {link, other}


@pytest.mark.skipif(sys.platform == "win32" or os.geteuid() == 0, reason="Requires Unix write permissions without root")
def test_preferences_reject_read_only_link_target(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    target = store / "opt.json"
    target.write_bytes(b"{}")
    target.chmod(0o444)
    link = tmp_path / "opt.json"
    link.symlink_to(Path("store") / "opt.json")

    with pytest.raises(PermissionError):
        pop_editoptions({"option_single": 1}, "option_single", 0, options_path=link, persist=True, gui=False)

    assert link.readlink() == Path("store") / "opt.json"
    assert target.read_bytes() == b"{}"
    assert list(store.iterdir()) == [target]
    assert set(tmp_path.iterdir()) == {link, store}


def test_importing_pop_editoptions_does_not_load_saved_preferences(options):
    EEG_OPTIONS["option_allmenus"] = 0
    before = dict(EEG_OPTIONS)
    options.parent.mkdir()
    options.write_text(json.dumps({"option_allmenus": 1}))

    importlib.reload(importlib.import_module("eegprep.functions.adminfunc.pop_editoptions"))

    assert EEG_OPTIONS == before


@pytest.mark.parametrize("startup", ["eeglab", "console"])
def test_interactive_startup_loads_saved_preferences(options, qapp, startup):
    EEG_OPTIONS["option_allmenus"] = 0
    options.parent.mkdir()
    options.write_text(json.dumps({"option_allmenus": 1}))

    if startup == "console":

        def shell_factory(namespace, _banner):
            assert EEG_OPTIONS["option_allmenus"] == 1
            assert namespace["window"].all_menus
            namespace["window"].window.close()
            return _FakeShell()

        logger = logging.getLogger("eegprep.tests.startup_streams")
        delayed = logging.FileHandler(options.parent / "console.log", delay=True)
        stream = io.StringIO()
        closed = logging.StreamHandler(stream)
        stream.close()
        logger.addHandler(delayed)
        logger.addHandler(closed)
        try:
            assert run_console(["--no-plugins"], shell_factory=shell_factory) == 0
            assert delayed.stream is None
            assert closed.stream is stream
        finally:
            logger.removeHandler(delayed)
            logger.removeHandler(closed)
            delayed.close()
            closed.close()
        return
    window = eeglab(show=False, include_plugins=False)
    try:
        assert EEG_OPTIONS["option_allmenus"] == 1
        assert window.all_menus
    finally:
        window.window.close()


@pytest.mark.parametrize("constructor", ["main_window", "console_workspace"])
def test_constructors_preserve_scripted_options(options, qapp, constructor):
    pop_editoptions(option_allmenus=1, persist=True)
    first = eeglab(show=False, include_plugins=False)
    pop_editoptions(option_allmenus=0, persist=False)
    try:
        if constructor == "console_workspace":
            workspace = EEGPrepConsoleWorkspace(first.session)
            try:
                assert EEG_OPTIONS["option_allmenus"] == 0
            finally:
                workspace.close()
        else:
            second = build_main_window(first.session, include_plugins=False)
            try:
                assert EEG_OPTIONS["option_allmenus"] == 0
                assert not second.all_menus
            finally:
                second.window.close()
    finally:
        first.window.close()


@pytest.mark.parametrize("launcher", ["gui", "eeglab", "eegprep.gui", "eegprep.eeglab", "imported_gui"])
def test_console_gui_commands_preserve_scripted_options(options, qapp, launcher):
    pop_editoptions(option_allmenus=1, persist=True)
    window = eeglab(show=False, include_plugins=False)
    workspace = EEGPrepConsoleWorkspace(window.session, window=window)
    try:
        workspace.namespace["pop_editoptions"](option_allmenus=0, persist=False)
        if launcher == "imported_gui":
            source = "from eegprep import gui as imported_gui"
            exec(source, workspace.namespace)
            workspace.after_execute(source)
        second = eval(f"{launcher}(show=False, include_plugins=False)", workspace.namespace)
        try:
            assert EEG_OPTIONS["option_allmenus"] == 0
            assert not second.all_menus
            assert second.session is workspace.session
            assert json.loads(options.read_text())["option_allmenus"] == 1
        finally:
            second.window.close()
    finally:
        workspace.close()
        window.window.close()


def test_f29_preferences_cancel_changes_neither_options_nor_file(options, qapp, dialogs):
    previous = dict(EEG_OPTIONS)
    window = build_main_window(include_plugins=False)
    pending, _ = dialogs
    pending.append(lambda dialog: dialog.reject())
    try:
        window.dispatcher.dispatch("pop_editoptions", window.window)
        assert EEG_OPTIONS == previous
        assert not options.exists()
        assert not window.session.ALLCOM
    finally:
        window.window.close()


def test_f89_invalid_preference_is_atomic(options):
    previous = dict(EEG_OPTIONS)
    with pytest.raises(ValueError, match="pop_editoptions.*option_cachesize"):
        pop_editoptions(option_allmenus=1, option_cachesize="abc", persist=True)
    assert EEG_OPTIONS == previous
    assert not options.exists()


def test_f89_preferences_history_records_replayable_values(options):
    command = pop_editoptions(option_allmenus=1, option_cachesize=128, persist=True)
    assert command == "pop_editoptions('option_allmenus', 1, 'option_cachesize', 128);"


@pytest.mark.parametrize(
    ("existing", "value", "persist", "expected_folder", "expected_unchanged", "expected_com", "expected_saved"),
    [
        (True, 1, True, True, True, "", 1),
        (True, 0, True, True, False, "pop_editoptions('option_single', 0);", 0),
        (False, 1, True, False, True, "", 1),
        (True, 1, False, False, True, "", 1),
    ],
)
def test_pop_editoptions_prints_folder_and_unchanged_messages(
    tmp_path, capsys, existing, value, persist, expected_folder, expected_unchanged, expected_com, expected_saved
):
    path = tmp_path / "options.json"
    if existing:
        path.write_text('{"option_single": 1}', encoding="utf-8")
    opts = {"option_single": 1}

    com = pop_editoptions(opts, "option_single", value, persist=persist, options_path=path, gui=False)

    expected_lines = []
    if expected_folder:
        expected_lines.append(f"Using option file in directory {tmp_path}\n")
    if expected_unchanged:
        expected_lines.append("pop_editoptions: Options were not modified\n")
    assert capsys.readouterr() == ("".join(expected_lines), "")
    assert com == expected_com
    assert opts["option_single"] == value
    assert json.loads(path.read_text(encoding="utf-8"))["option_single"] == expected_saved


def test_pop_editoptions_unknown_option_prints_folder_before_error(tmp_path, capsys):
    path = tmp_path / "options.json"
    original = '{"option_single": 1}'
    path.write_text(original, encoding="utf-8")

    with pytest.raises(KeyError):
        pop_editoptions({"option_single": 1}, "option_unknown", 1, persist=True, options_path=path, gui=False)

    assert capsys.readouterr() == (f"Using option file in directory {tmp_path}\n", "")
    assert path.read_text(encoding="utf-8") == original


def test_pop_editoptions_native_dialogs_change_omits_unchanged_message(tmp_path, capsys):
    path = tmp_path / "options.json"
    path.write_text('{"option_native_dialogs": 1}', encoding="utf-8")
    opts = {"option_native_dialogs": 1}

    com = pop_editoptions(opts, "option_native_dialogs", 0, persist=True, options_path=path, gui=False)

    assert capsys.readouterr() == (f"Using option file in directory {tmp_path}\n", "")
    assert com == ""
    assert json.loads(path.read_text(encoding="utf-8"))["option_native_dialogs"] == 0


@pytest.mark.skipif(sys.platform == "win32", reason="Creating symbolic links may require extra privileges on Windows")
def test_pop_editoptions_prints_symlink_folder(tmp_path, capsys):
    store = tmp_path / "store"
    store.mkdir()
    target = store / "opt.json"
    target.write_text('{"option_single": 1}', encoding="utf-8")
    link = tmp_path / "opt.json"
    link.symlink_to(Path("store") / "opt.json")

    com = pop_editoptions({"option_single": 1}, "option_single", 0, options_path=link, persist=True, gui=False)

    assert capsys.readouterr() == (f"Using option file in directory {tmp_path}\n", "")
    assert com == "pop_editoptions('option_single', 0);"


def test_preferences_cancel_with_existing_file_prints_folder_only(options, qapp, dialogs, capsys):
    options.parent.mkdir(parents=True, exist_ok=True)
    options.write_text('{"option_single": 1}', encoding="utf-8")
    previous = dict(EEG_OPTIONS)
    window = build_main_window(include_plugins=False)
    pending, _ = dialogs
    pending.append(lambda dialog: dialog.reject())
    capsys.readouterr()
    try:
        window.dispatcher.dispatch("pop_editoptions", window.window)
        assert capsys.readouterr() == (f"Using option file in directory {options.parent}\n", "")
        assert EEG_OPTIONS == previous
        assert options.read_text(encoding="utf-8") == '{"option_single": 1}'
        assert not window.session.ALLCOM
    finally:
        window.window.close()


@pytest.mark.parametrize("long_path", [False, True])
def test_f89_default_options_are_visible_without_scrolling(qapp, options, long_path):
    values = dict(EEG_OPTIONS)
    path = options.parent / ("session-" * 30) / "options.json" if long_path else options
    _, dialog, widgets = QtDialogRenderer().build_dialog(pop_editoptions_dialog_spec(values, path))
    dialog.show()
    qapp.processEvents()
    try:
        scroll = dialog.findChild(QScrollArea)
        viewport = scroll.viewport() if scroll is not None else dialog
        cache = widgets["option_cachesize"]
        assert viewport.rect().contains(cache.rect().translated(cache.mapTo(viewport, cache.rect().topLeft())))
    finally:
        dialog.close()


def test_preferences_list_sits_on_the_eeglab_blue_background(qapp, options):
    _, dialog, _widgets = QtDialogRenderer().build_dialog(pop_editoptions_dialog_spec(dict(EEG_OPTIONS), options))
    dialog.show()
    qapp.processEvents()
    try:
        scroll = dialog.findChild(QScrollArea)
        x = scroll.x() + scroll.width() - 30 if scroll is not None else dialog.width() - 30
        y = scroll.y() + 4 if scroll is not None else 4
        inside = dialog.grab().toImage().pixelColor(x, y)
        assert inside.name() == EEGLAB_BACKGROUND
    finally:
        dialog.close()


def test_f27_native_dialog_preference_does_not_enter_matlab_history(options):
    command = pop_editoptions(option_native_dialogs=0, option_allmenus=1, persist=True)
    assert "option_native_dialogs" not in command
    assert json.loads(options.read_text())["option_native_dialogs"] == 0


@pytest.mark.parametrize(
    "key",
    [
        "option_computeica",
        "option_rememberfolder",
        "option_parallel",
        "option_checkversion",
        "option_cachesize",
    ],
)
def test_f89_unavailable_preferences_cannot_be_changed_in_gui(qapp, options, key):
    _, dialog, widgets = QtDialogRenderer().build_dialog(pop_editoptions_dialog_spec(dict(EEG_OPTIONS)))
    try:
        control = widgets[key]
        assert not control.isEnabled()
        assert control.toolTip()
        if isinstance(control, QCheckBox):
            before = control.isChecked()
            control.click()
            assert control.isChecked() == before
    finally:
        dialog.close()


def test_saveversion6_preference_is_enabled_and_updates_options(options, qapp, dialogs):
    window = build_main_window(include_plugins=False)
    pending, _ = dialogs

    def edit(dialog):
        checkbox = dialog.findChild(QCheckBox, "option_saveversion6")
        assert checkbox is not None
        assert checkbox.isEnabled()
        assert checkbox.isChecked()
        checkbox.click()
        assert not checkbox.isChecked()
        accept(dialog)

    pending.append(edit)
    try:
        window.dispatcher.dispatch("pop_editoptions", window.window)
        assert EEG_OPTIONS["option_saveversion6"] == 0
        assert json.loads(options.read_text())["option_saveversion6"] == 0
        assert window.session.ALLCOM[-1] == "pop_editoptions('option_saveversion6', 0);"
    finally:
        window.window.close()


def test_preferences_header_is_followed_by_a_blank_row_and_parallel_is_a_study_option():
    controls = pop_editoptions_dialog_spec(dict(EEG_OPTIONS)).controls
    assert controls[1].string == "The greyed options have no effect in EEGPrep; see Help for details."
    assert controls[2].style == "spacer"
    tags = [control.tag for control in controls if control.tag]
    assert tags.index("option_storedisk") < tags.index("option_parallel") < tags.index("option_computeica")
