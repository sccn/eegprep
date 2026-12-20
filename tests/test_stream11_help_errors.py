"""Preconditions, actionable errors, rendered help, and update checks."""

from io import BytesIO
import json
from urllib.error import URLError

import numpy as np
import pytest

try:
    from PySide6.QtWidgets import QDialog, QLineEdit, QTextBrowser
except ImportError:
    pytest.skip("PySide6 is required for GUI workflows", allow_module_level=True)

from eegprep.functions.guifunc.main_window import build_main_window
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.pophelp import pophelp
from eegprep.functions.guifunc.session import EEGPrepSession
from tests.fixtures import questdlg2_text
from tests.test_gui_main_window import _demo_eeg
from tests.test_stream11_datasets import accept, dialogs as dialogs
from tests.test_stream11_menus import qapp as qapp

pytestmark = [pytest.mark.gui, pytest.mark.modal_dialogs]


@pytest.mark.parametrize(
    "action",
    [
        "pop_subcomp",
        "pop_selectcomps",
        "pop_eegplot:components",
        "pop_spectopo:components",
        "pop_erpimage:components",
        "pop_newtimef:components",
        "pop_newcrossf:components",
        "pop_eegplot:reject_ica",
        "pop_rejepoch:ica",
        "pop_topoplot:components",
        "pop_headplot:components",
        "pop_envtopo",
        "pop_viewprops:components",
        "pop_iclabel",
        "pop_icflag",
    ],
)
def test_f64_f81_no_ica_is_reported_before_opening_settings(qapp, dialogs, action):
    session = EEGPrepSession()
    session.store_current(_demo_eeg(ica=False, epoched=True))
    window = build_main_window(session, include_plugins=False)
    pending, seen = dialogs

    def error(dialog):
        assert isinstance(dialog, QDialog) and dialog.objectName() == "questdlg2"
        text = questdlg2_text(dialog)
        assert action.partition(":")[0] in text
        assert "icaweights" in text
        assert "Decompose data by ICA" in text
        dialog.accept()

    pending.append(error)
    try:
        window.dispatcher.dispatch_gui(action, window.window)
        assert len(seen) == 1
        assert not session.ALLCOM
    finally:
        window.window.close()


@pytest.mark.parametrize(
    "variant,source,target",
    [("data_to_ica", "rejthresh", "icarejmanual"), ("ica_to_data", "icarejthresh", "rejmanual")],
)
def test_rejection_marks_transfer_without_ica(qapp, qt_dialogs, variant, source, target):
    eeg = _demo_eeg(ica=False, epoched=True)
    marks = np.arange(eeg["trials"]) % 2 == 0
    eeg["reject"] = {source: marks}
    session = EEGPrepSession()
    session.store_current(eeg)

    MenuActionDispatcher(session).dispatch(f"eeg_rejsuperpose:{variant}")

    assert not qt_dialogs.messages
    np.testing.assert_array_equal(session.EEG["reject"][target], marks)
    assert session.LASTCOM == f"EEG.reject.{target} = EEG.reject.rejglobal;"


def test_editset_sampling_rate_error_keeps_the_dialog_open(qapp, dialogs):
    session = EEGPrepSession()
    session.store_current(_demo_eeg(epoched=True))
    window = build_main_window(session, include_plugins=False)
    pending, seen = dialogs
    message = (
        'pop_editset: Data sampling rate must be a positive number (got "abc"). Enter the rate in Hz, for example 128.'
    )

    def enter(dialog):
        dialog.findChild(QLineEdit, "srate").setText("abc")
        accept(dialog)

    def error(dialog):
        assert isinstance(dialog, QDialog) and dialog.objectName() == "questdlg2"
        assert questdlg2_text(dialog) == message
        parent = dialog.parent()
        assert parent.findChild(QLineEdit, "srate").text() == "abc"
        dialog.accept()
        parent.reject()

    pending.extend([enter, error])
    try:
        window.dispatcher.dispatch_gui("pop_editset", window.window)
        assert not session.ALLCOM
        assert seen[0]
    finally:
        window.window.close()


@pytest.mark.parametrize(
    "action,field,value,message",
    [
        ("pop_select", "chans", "XYZ", "Channels not found: ['XYZ']"),
        ("pop_select", "trial", "99", "Wrong trial range"),
    ],
)
def test_f47_errors_name_function_and_preserve_source_message(qapp, dialogs, action, field, value, message):
    session = EEGPrepSession()
    session.store_current(_demo_eeg(epoched=True))
    window = build_main_window(session, include_plugins=False)
    pending, _ = dialogs

    def enter(dialog):
        dialog.findChild(QLineEdit, field).setText(value)
        accept(dialog)

    def error(dialog):
        assert isinstance(dialog, QDialog) and dialog.objectName() == "questdlg2"
        expected = message if message.startswith(f"{action}:") else f"{action}: {message}"
        assert questdlg2_text(dialog) == expected
        dialog.accept()

    pending.extend([enter, error])
    try:
        window.dispatcher.dispatch_gui(action, window.window)
        assert not session.ALLCOM
    finally:
        window.window.close()


@pytest.mark.parametrize("topic", ["eeg_helpmenu", "pop_editoptions", "pop_resample"])
def test_f96_help_renders_markdown(qapp, topic):
    dialog = pophelp(topic)
    try:
        browser = dialog.findChild(QTextBrowser, "help_browser")
        text = browser.toPlainText()
        assert not text.startswith("# ")
        assert "```" not in text
        assert "`EEG`" not in text
        assert browser.document().begin().blockFormat().headingLevel() == 1
    finally:
        dialog.close()


@pytest.mark.parametrize("release,expected", [("999.0.0", "available"), ("0.0.1", "latest")])
def test_f97_updates_show_version_result_in_app(qapp, dialogs, monkeypatch, release, expected):
    monkeypatch.setattr(
        "urllib.request.urlopen", lambda *_args, **_kwargs: BytesIO(json.dumps({"info": {"version": release}}).encode())
    )
    window = build_main_window(include_plugins=False)
    pending, seen = dialogs

    def message(dialog):
        assert isinstance(dialog, QDialog) and dialog.objectName() == "questdlg2"
        text = questdlg2_text(dialog)
        assert expected in text
        assert "EEGPrep" in text
        dialog.accept()

    pending.append(message)
    try:
        window.dispatcher.dispatch_gui("updates", window.window)
        assert len(seen) == 1
    finally:
        window.window.close()


def test_f97_update_network_failure_is_actionable(qapp, dialogs, monkeypatch):
    def offline(*_args, **_kwargs):
        raise URLError("offline")

    monkeypatch.setattr("urllib.request.urlopen", offline)
    window = build_main_window(include_plugins=False)
    pending, _ = dialogs

    def message(dialog):
        assert isinstance(dialog, QDialog) and dialog.objectName() == "questdlg2"
        text = questdlg2_text(dialog)
        assert "connection" in text
        assert "try again" in text
        dialog.accept()

    pending.append(message)
    try:
        window.dispatcher.dispatch_gui("updates", window.window)
    finally:
        window.window.close()
