import json
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.popfunc.pop_jointprob import pop_jointprob
from eegprep.functions.popfunc.pop_rejcont import pop_rejcont_dialog_spec
from eegprep.functions.popfunc.pop_rejkurt import pop_rejkurt
from eegprep.functions.popfunc.pop_rejmenu import pop_rejmenu, pop_rejmenu_dialog_spec
from eegprep.functions.sigprocfunc.eegplot import eegplot2trial, winrej_to_array
from eegprep.plugins.ICLabel.pop_viewprops import pop_viewprops
from tests.eeglab_tests import eeglab_test
from tests.eeglab_tests.gui import close_reference_gui
from tests.fixtures import create_test_eeg


def _epoched_ica_eeg():
    eeg = create_test_eeg(n_channels=3, n_samples=40, n_trials=3, srate=100)
    eeg["data"] = np.zeros((3, 40, 3))
    eeg["icaweights"] = np.eye(3)
    eeg["icasphere"] = np.eye(3)
    eeg["icawinv"] = np.eye(3)
    eeg["icachansind"] = np.arange(3)
    eeg["reject"] = {
        "gcompreject": np.array([0, 1, 0]),
        "rejthresh": np.array([0, 1, 0]),
        "rejthreshE": np.zeros((3, 3), dtype=bool),
    }
    return eeg


@pytest.mark.skipif(sys.platform != "linux", reason="EEGLAB's 273 px height was measured on Linux")
def test_rejcont_dialog_has_eeglab_height_and_bracketed_channel_range(qt_dialogs):
    widgets = qt_dialogs.build(pop_rejcont_dialog_spec(create_test_eeg(n_channels=32)))

    assert widgets["elecrange"].text() == "[1:32]"
    assert abs(qt_dialogs.dialogs[-1].height() - 273) <= 1


@pytest.mark.parametrize("available_height", [1040, 900])  # a 1080p screen and a MacBook, less bars and dock
def test_rejmenu_fits_the_screen_with_its_buttons_in_reach(qt_dialogs, available_height):
    """The tallest dialog scrolls its rows when the screen is shorter than they are."""
    qt = qt_dialogs.qt.QtWidgets
    spec = pop_rejmenu_dialog_spec(_epoched_ica_eeg(), 1)
    widgets = qt_dialogs.build(spec, available_height=10**6)
    full = qt_dialogs.dialogs[-1]
    assert full.findChild(qt.QScrollArea, "content_scroll") is None

    widgets = qt_dialogs.build(spec, available_height=available_height)
    dialog = qt_dialogs.dialogs[-1]
    dialog.show()
    qt.QApplication.processEvents()
    assert dialog.height() <= available_height
    scroll = dialog.findChild(qt.QScrollArea, "content_scroll")
    if full.height() > available_height:
        assert scroll.verticalScrollBar().maximum() > 0
        scroll.verticalScrollBar().setValue(scroll.verticalScrollBar().maximum())
        _assert_rows_reachable(scroll)
    else:
        assert scroll is None
    for name in ("keep", "clear", "reject"):
        button = widgets[name]
        assert dialog.rect().contains(button.mapTo(dialog, button.rect().center())), name


def test_rejmenu_supergui_geometry():
    record = json.loads((Path(__file__).parent / "fixtures" / "pop_rejmenu_geometry.json").read_text())
    for icacomp in (0, 1):
        spec = pop_rejmenu_dialog_spec(_epoched_ica_eeg(), icacomp)
        assert [list(row) for row in spec.geometry] == record["geometry"]
        assert [control.style for control in spec.controls] == record["opened_styles"]
        assert not spec.addbuttons and not spec.skipline


@pytest.mark.gui
@pytest.mark.parametrize("action,remaining,marked", [("keep", 3, 1), ("clear", 3, 0), ("reject", 2, 0)])
def test_rejection_menu_final_actions(qt_dialogs, monkeypatch, action, remaining, marked):
    box = qt_dialogs.qt.QtWidgets.QMessageBox
    monkeypatch.setattr(box, "question", lambda *_: box.StandardButton.Yes)
    eeg = _epoched_ica_eeg()

    class Renderer:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec)
            if action == "clear":
                widgets["clear"].click()
                assert widgets["threshtrial"].text() == "0"
            widgets["keep" if action == "clear" else action].click()
            assert qt_dialogs.dialogs[-1].result() == qt_dialogs.qt.QtWidgets.QDialog.Accepted
            return {tag: qt_dialogs.qt._read_widget(widget) for tag, widget in widgets.items()}

    out = pop_rejmenu(eeg, renderer=Renderer())
    assert out["trials"] == remaining
    assert np.count_nonzero(out["reject"].get("rejthresh", [])) == marked
    assert eeg["trials"] == 3
    np.testing.assert_array_equal(eeg["reject"]["rejthresh"], [0, 1, 0])


@pytest.mark.gui
def test_rejection_menu_reject_validates_marks_before_confirming(qt_dialogs, monkeypatch):
    box = qt_dialogs.qt.QtWidgets.QMessageBox
    qdialog = qt_dialogs.qt.QtWidgets.QDialog
    questions: list[str] = []

    monkeypatch.setattr(box, "question", lambda _parent, _title, text: questions.append(text) or box.StandardButton.Yes)

    zero_eeg = _epoched_ica_eeg()
    zero_eeg["reject"] = {}
    zero_widgets = qt_dialogs.build(pop_rejmenu_dialog_spec(zero_eeg, 1))
    zero_widgets["reject"].click()
    assert questions == []
    assert len(qt_dialogs.messages) == 1
    assert "No epoch selected" in qt_dialogs.messages[0][1]
    assert qt_dialogs.dialogs[-1].result() != qdialog.Accepted
    assert not qt_dialogs.qt._read_widget(zero_widgets["reject"])

    qt_dialogs.messages.clear()
    all_eeg = _epoched_ica_eeg()
    all_eeg["reject"] = {"rejjp": np.array([1, 1, 1])}
    all_widgets = qt_dialogs.build(pop_rejmenu_dialog_spec(all_eeg, 1))
    all_widgets["reject"].click()
    assert questions == []
    assert len(qt_dialogs.messages) == 1
    assert "every epoch" in qt_dialogs.messages[0][1]
    assert qt_dialogs.dialogs[-1].result() != qdialog.Accepted
    assert not qt_dialogs.qt._read_widget(all_widgets["reject"])

    monkeypatch.setattr(box, "question", lambda _parent, _title, text: questions.append(text) or box.StandardButton.No)
    eeg = _epoched_ica_eeg()

    class DeclineThenKeep:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec)
            widgets["reject"].click()
            assert questions == ["Reject the marked trials?"]
            assert qt_dialogs.dialogs[-1].result() != qdialog.Accepted
            assert not qt_dialogs.qt._read_widget(widgets["reject"])
            widgets["keep"].click()
            assert qt_dialogs.dialogs[-1].result() == qdialog.Accepted
            return {tag: qt_dialogs.qt._read_widget(widget) for tag, widget in widgets.items()}

    out = pop_rejmenu(eeg, renderer=DeclineThenKeep())
    assert out["trials"] == 3
    np.testing.assert_array_equal(out["reject"]["rejglobal"], [0, 1, 0])


@pytest.mark.gui
@pytest.mark.parametrize(
    "button,uses_newset,expected_sets,expected_trials", [("keep", False, 1, 3), ("reject", True, 2, 2)]
)
def test_rejection_menu_dispatch_commits_reject_through_pop_newset(
    qt_dialogs, monkeypatch, button, uses_newset, expected_sets, expected_trials
):
    qt_widgets = qt_dialogs.qt.QtWidgets
    monkeypatch.setattr(qt_widgets.QMessageBox, "question", lambda *_: qt_widgets.QMessageBox.StandardButton.Yes)
    seen_dialogs: list[str] = []

    def scripted_run(self, spec, initial_values=None):
        seen_dialogs.append(spec.function_name)
        widgets = qt_dialogs.build(spec, initial_values=initial_values)
        dialog = qt_dialogs.dialogs[-1]
        if spec.function_name == "pop_rejmenu":
            widgets[button].click()
        else:
            dialog.findChild(qt_widgets.QPushButton, "ok").click()
        assert dialog.result() == qt_widgets.QDialog.Accepted
        return {tag: qt_dialogs.qt._read_widget(widget) for tag, widget in widgets.items()}

    monkeypatch.setattr(qt_dialogs.qt.QtDialogRenderer, "run", scripted_run)

    headless_session = EEGPrepSession()
    headless_session.store_current(_epoched_ica_eeg(), new=True)
    headless_session.ALLCOM.clear()
    MenuActionDispatcher(headless_session).dispatch("pop_rejmenu:data")
    assert headless_session.EEG["trials"] == expected_trials
    assert ("pop_newset(" in headless_session.ALLCOM[-1]) is uses_newset

    seen_dialogs.clear()
    parent = qt_widgets.QWidget()
    qt_dialogs.dialogs.append(parent)
    gui_session = EEGPrepSession()
    gui_session.store_current(_epoched_ica_eeg(), new=True)
    gui_session.ALLCOM.clear()
    MenuActionDispatcher(gui_session).dispatch("pop_rejmenu:data", parent)
    assert seen_dialogs == (["pop_rejmenu", "pop_newset"] if uses_newset else ["pop_rejmenu"])
    assert len(gui_session.ALLEEG) == expected_sets
    assert gui_session.CURRENTSET == [expected_sets]
    assert gui_session.EEG["trials"] == expected_trials
    assert ("pop_newset(" in gui_session.ALLCOM[-1]) is uses_newset


def _assert_rows_reachable(scroll):
    """The rows are never cut: the visible part of the scroll area is as wide as they are."""
    sizes = (
        f"rows {scroll.widget().width()} (minimum {scroll.widget().minimumSizeHint().width()}), "
        f"viewport {scroll.viewport().width()}, window {scroll.window().width()}"
    )
    assert scroll.widget().width() <= scroll.viewport().width(), sizes


@pytest.mark.gui
@pytest.mark.parametrize("icacomp", [1, 0])
def test_rejmenu_buttons_are_connected_and_fit_screen(qt_dialogs, icacomp):
    spec = pop_rejmenu_dialog_spec(_epoched_ica_eeg(), icacomp)
    widgets = qt_dialogs.build(spec)
    dialog = qt_dialogs.dialogs[-1]
    dialog.show()
    qt_dialogs.qt.QtWidgets.QApplication.processEvents()

    assert dialog.height() <= 1200
    for control in spec.controls:
        if control.style == "pushbutton":
            assert control.tag, control.string
            button = widgets[control.tag]
            assert button.isEnabled(), control.tag
            assert button.receivers(qt_dialogs.qt.QtCore.SIGNAL("clicked(bool)")) > 0, control.tag


@pytest.mark.gui
@pytest.mark.parametrize("icacomp", [1, 0])
@pytest.mark.parametrize("method,field", [("ent", "rejjp"), ("kurt", "rejkurt")])
def test_rejmenu_calculate_updates_marks_counts_and_history(qt_dialogs, icacomp, method, field):
    eeg = _epoched_ica_eeg()
    eeg["data"] = np.random.default_rng(81).normal(size=(3, 40, 3))

    class Renderer:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec)
            widgets[f"{method}loc"].setText("0.1")
            widgets[f"{method}glob"].setText("0.1")
            widgets[f"calculate_{method}"].click()
            assert not qt_dialogs.messages
            assert int(widgets[f"{method}trial"].text()) > 0
            return {tag: qt_dialogs.qt._read_widget(widget) for tag, widget in widgets.items()}

    out, command = pop_rejmenu(eeg, icacomp, renderer=Renderer(), return_com=True)
    prefix = "" if icacomp else "ica"
    assert out["reject"][prefix + field].any()
    assert out["trials"] == eeg["trials"]
    assert "pop_jointprob" in command if method == "ent" else "pop_rejkurt" in command
    assert "eeg_rejsuperpose" in command
    assert prefix + field not in eeg["reject"]


@pytest.mark.gui
@pytest.mark.parametrize("icacomp", [1, 0])
@pytest.mark.parametrize("method,field", [("ent", "rejjp"), ("kurt", "rejkurt")])
def test_rejmenu_plot_opens_browser_with_calculated_marks(qt_dialogs, icacomp, method, field):
    eeg = _epoched_ica_eeg()
    eeg["data"] = np.random.default_rng(81).normal(size=(3, 40, 3))
    eeg["icaweights"] = 3 * np.eye(3)
    eeg["reject"] = {}
    widgets = qt_dialogs.build(pop_rejmenu_dialog_spec(eeg, icacomp))
    widgets[f"{method}loc"].setText("0.1")
    widgets[f"{method}glob"].setText("0.1")

    widgets[f"plot_{method}"].click()

    assert not qt_dialogs.messages
    prefix = "" if icacomp else "ica"
    marks = eeg["reject"][prefix + field]
    assert marks.any()
    assert int(widgets[f"{method}trial"].text()) == marks.sum()
    browsers = [
        window
        for window in qt_dialogs.qt.QtWidgets.QApplication.topLevelWidgets()
        if window.objectName() == "eegbrowser" and window.isVisible()
    ]
    assert len(browsers) == 1
    browser = browsers[0]
    try:
        np.testing.assert_array_equal(browser.model.data.data, eeg["data"] * (1 if icacomp else 3))
        rows = winrej_to_array(browser.model.state.winrej, eeg["nbchan"])
        trial_marks, row_marks = eegplot2trial(rows, eeg["pnts"], eeg["trials"])
        np.testing.assert_array_equal(trial_marks, marks)
        np.testing.assert_array_equal(row_marks, eeg["reject"][prefix + field + "E"])
    finally:
        browser.close()


@pytest.mark.gui
@pytest.mark.parametrize("icacomp", [1, 0])
@pytest.mark.parametrize("method,field", [("thresh", "rejthresh"), ("const", "rejconst"), ("freq", "rejfreq")])
def test_rejmenu_calc_plot_opens_browser_with_calculated_marks(qt_dialogs, icacomp, method, field):
    eeg = _epoched_ica_eeg()
    eeg["data"] = np.random.default_rng(81).normal(size=(3, 40, 3))
    widgets = qt_dialogs.build(pop_rejmenu_dialog_spec(eeg, icacomp))

    widgets[f"scroll_{method}"].click()

    assert not qt_dialogs.messages
    prefix = "" if icacomp else "ica"
    assert eeg["reject"][prefix + field].shape == (3,)
    browsers = [
        window
        for window in qt_dialogs.qt.QtWidgets.QApplication.topLevelWidgets()
        if window.objectName() == "eegbrowser" and window.isVisible()
    ]
    assert browsers
    for browser in browsers:
        browser.close()


@pytest.mark.gui
@eeglab_test("unittesting_adminfunc/pop_rejmenu/adminfunc_pop_rejmenu_wrapperTest.m", "test_test_pop_rejmenu")
def test_reference_rejection_menu_original_sample(eeglab_backend, request, eeglab_suite_root):
    """Python's modal menu requires real interaction in the deferred GUI phase.

    No acceptance/cancellation is fabricated: the original MATLAB menu is
    nonmodal, whereas the Python call returns only after its dialog is closed.
    """
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    for mode in (0.0, 1.0):
        eeglab_backend("pop_rejmenu", eeg, mode, nargout=0)
        close_reference_gui(eeglab_backend, request)


class RejectionDialogTests(unittest.TestCase):
    def test_probability_dialog_commands_include_visualization_mode(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "elecrange": "1",
                    "locthresh": "4",
                    "globthresh": "6",
                    "vistype": 2,
                    "superpose": True,
                    "reject": False,
                }

        eeg = _epoched_ica_eeg()
        _joint_out, joint_com = pop_jointprob(eeg, gui=True, renderer=Renderer(), return_com=True, show=False)
        _kurt_out, kurt_com = pop_rejkurt(eeg, gui=True, renderer=Renderer(), return_com=True, show=False)

        self.assertEqual(
            _console_python_command(joint_com),
            "EEG = pop_jointprob(EEG, icacomp=1, elecrange=[1], locthresh=[4], "
            "globthresh=[6], superpose=1, reject=0, vistype=1, topcommand=[], plotflag=0)",
        )
        self.assertEqual(
            _console_python_command(kurt_com),
            "EEG = pop_rejkurt(EEG, icacomp=1, elecrange=[1], locthresh=[4], "
            "globthresh=[6], superpose=1, reject=0, vistype=1, topcommand=[], plotflag=0)",
        )

    def test_viewprops_gui_records_options_and_classifier(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "chanorcomp": "1",
                    "spec_opt": "'freqrange', [2 40]",
                    "erp_opt": "'limits', [-100 500]",
                    "scroll_event": False,
                    "classifier_name": 2,
                }

        eeg = _epoched_ica_eeg()
        eeg["etc"] = {"ic_classification": {"Other": {}, "ICLabel": {}}}
        _figures, com = pop_viewprops(eeg, 0, gui=True, renderer=Renderer(), plot=False, return_com=True)

        self.assertEqual(
            _console_python_command(com),
            "pop_viewprops(EEG, typecomp=0, chanorcomp=[1], spec_opt=\"'freqrange', [2 40]\", "
            "erp_opt=\"'limits', [-100 500]\", scroll_event=0, classifier_name='ICLabel')",
        )

    def test_viewprops_reject_callback_stores_dashboard_component_marks(self):
        session = EEGPrepSession()
        eeg = _epoched_ica_eeg()
        eeg["reject"]["gcompreject"] = np.zeros(3, dtype=int)
        session.store_current(eeg, new=True)
        dispatcher = MenuActionDispatcher(session)
        captured = {}

        def fake_viewprops(selection, **kwargs):
            captured["selection"] = selection
            captured["reject_callback"] = kwargs["reject_callback"]
            return ["figure"], "pop_viewprops(EEG, 0, [1], [], [], 1, '')"

        with mock.patch("eegprep.plugins.ICLabel.pop_viewprops.pop_viewprops", side_effect=fake_viewprops):
            dispatcher.dispatch("pop_viewprops:components")

        captured["selection"]["reject"]["gcompreject"][1] = 1
        captured["reject_callback"](captured["selection"], {2: True})

        np.testing.assert_array_equal(session.EEG["reject"]["gcompreject"], [0, 1, 0])
        np.testing.assert_array_equal(session.ALLEEG[0]["reject"]["gcompreject"], [0, 1, 0])

    def test_reject_marked_epochs_superposes_ica_marks_before_pop_rejepoch(self):
        session = EEGPrepSession()
        eeg = _epoched_ica_eeg()
        eeg["reject"]["rejglobal"] = np.array([False, False, False])
        eeg["reject"]["icarejmanual"] = np.array([False, True, False])
        session.store_current(eeg, new=True)
        dispatcher = MenuActionDispatcher(session)

        with mock.patch(
            "eegprep.functions.popfunc.pop_rejepoch.pop_rejepoch",
            return_value=(eeg, "EEG = pop_rejepoch(EEG, [2], 1);"),
        ) as rejepoch:
            dispatcher.dispatch("pop_rejepoch:ica")

        rejepoch.assert_called_once()
        passed = rejepoch.call_args.args[0]
        np.testing.assert_array_equal(passed["reject"]["rejglobal"], [False, True, False])

    def test_rejection_dispatch_stores_multi_dataset_results_without_browser_callback(self):
        session = EEGPrepSession()
        first = _epoched_ica_eeg()
        first["setname"] = "first"
        second = _epoched_ica_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve([1, 2])
        dispatcher = MenuActionDispatcher(session)
        captured = {}
        command = "EEG = pop_jointprob(EEG, 1, [1], 4, 4, 0, 1, 1);"

        def fake_pop_jointprob(selection, icacomp, **kwargs):
            captured["selection"] = selection
            captured["icacomp"] = icacomp
            captured["kwargs"] = kwargs
            output = [dict(item, setname=f"{item['setname']}-marked") for item in selection]
            return output, command

        with mock.patch("eegprep.functions.popfunc.pop_jointprob.pop_jointprob", side_effect=fake_pop_jointprob):
            dispatcher.dispatch("pop_jointprob:data")

        self.assertEqual([item["setname"] for item in captured["selection"]], ["first", "second"])
        self.assertEqual(captured["icacomp"], 1)
        self.assertTrue(captured["kwargs"]["return_com"])
        self.assertNotIn("command_callback", captured["kwargs"])
        self.assertEqual(session.CURRENTSET, [1, 2])
        self.assertEqual([item["setname"] for item in session.ALLEEG], ["first-marked", "second-marked"])
        self.assertEqual(session.ALLCOM, [command])

    def test_rejection_browser_accept_callback_creates_dataset_without_duplicate_history(self):
        session = EEGPrepSession()
        eeg = _epoched_ica_eeg()
        session.store_current(eeg, new=True)
        dispatcher = MenuActionDispatcher(session)
        captured = {}
        command = "EEG = pop_jointprob(EEG, 1, [1], 4, 4, 0, 1, 1);"

        def fake_pop_jointprob(selection, icacomp, **kwargs):
            captured["selection"] = selection
            captured["icacomp"] = icacomp
            captured["callback"] = kwargs["command_callback"]
            return selection, command

        with mock.patch("eegprep.functions.popfunc.pop_jointprob.pop_jointprob", side_effect=fake_pop_jointprob):
            dispatcher.dispatch("pop_jointprob:data")

        self.assertEqual(session.ALLCOM, [command])
        self.assertEqual(captured["selection"]["setname"], "test_dataset")
        self.assertEqual(captured["icacomp"], 1)

        accepted = dict(eeg)
        accepted["data"] = np.asarray(eeg["data"])[:, :, :2]
        accepted["trials"] = 2
        captured["callback"](accepted, command)

        self.assertEqual(session.CURRENTSET, [2])
        self.assertEqual(session.EEG["trials"], 2)
        self.assertEqual(len(session.ALLEEG), 2)
        self.assertEqual(session.ALLCOM, [command])


if __name__ == "__main__":
    unittest.main()
