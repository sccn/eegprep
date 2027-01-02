import ast
import asyncio
import gc
import inspect
import logging
import os
import sys
import textwrap
import tempfile
from pathlib import Path
import unittest
import warnings
from unittest import mock

import numpy as np
import pytest

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.eeglab import eeglab
from eegprep.functions.guifunc.eeglab_menu import eeglab_menus
from eegprep.functions.guifunc.main_window import _summary_for_session
from eegprep.functions.guifunc.menu_actions import (
    IMPLEMENTED_ACTIONS,
    MenuActionDispatcher,
)
from eegprep.functions.guifunc.long_task import LongTaskHandle
from eegprep.functions.guifunc.menu_spec import menu_enabled
from eegprep.functions.guifunc import menu_actions as menu_actions_module
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.theme import EEGLAB_BACKGROUND, EEGLAB_TEXT
from eegprep.functions.popfunc._pop_utils import format_history_value
from tests.fixtures import gate_iclabel_backend, load_sample_ica_eeg


def _child(menu, label):
    items = menu.children if hasattr(menu, "children") else menu
    for item in items:
        if item.label == label:
            return item
    raise AssertionError(f"missing menu item {label!r}")


def _qt_actions(actions):
    collected = []
    for action in actions:
        if action.isSeparator():
            continue
        collected.append(action)
        if action.menu() is not None:
            collected.extend(_qt_actions(action.menu().actions()))
    return collected


def _fake_qt_widgets(*, open_file="", save_file="", directory="", double_value=1.0):
    class QFileDialog:
        @staticmethod
        def getOpenFileName(*_args, **_kwargs):
            return open_file, ""

        @staticmethod
        def getOpenFileNames(*_args, **_kwargs):
            return ([open_file] if open_file else []), ""

        @staticmethod
        def getSaveFileName(*_args, **_kwargs):
            return save_file, ""

        @staticmethod
        def getExistingDirectory(*_args, **_kwargs):
            return directory

    class QInputDialog:
        @staticmethod
        def getDouble(*_args, **_kwargs):
            return double_value, True

        @staticmethod
        def getInt(*_args, **_kwargs):
            return 1, True

        @staticmethod
        def getMultiLineText(*_args, **_kwargs):
            return "TaskName=eeg", True

    return type("FakeQtWidgets", (), {"QFileDialog": QFileDialog, "QInputDialog": QInputDialog})


def _demo_eeg(*, epoched=False, chanlocs=True, ica=True):
    data = np.zeros((2, 20, 2), dtype=np.float32) if epoched else np.zeros((2, 40), dtype=np.float32)
    eeg = {
        "setname": "demo",
        "filename": "demo.set",
        "filepath": "/tmp",
        "data": data,
        "nbchan": 2,
        "pnts": 20 if epoched else 40,
        "trials": 2 if epoched else 1,
        "srate": 100,
        "xmin": -0.1 if epoched else 0,
        "xmax": 0.09 if epoched else 0.39,
        "times": np.arange(20 if epoched else 40),
        "event": [{"type": "stim", "latency": 10}],
        "urevent": [],
        "epoch": [],
        "history": "",
        "chaninfo": {},
        "reject": {},
        "ref": "common",
        "icaact": np.array([]),
        "icawinv": np.eye(2) if ica else np.array([]),
        "icasphere": np.eye(2) if ica else np.array([]),
        "icaweights": np.eye(2) if ica else np.array([]),
        "icachansind": np.arange(2) if ica else np.array([]),
    }
    if chanlocs:
        eeg["chanlocs"] = [
            {"labels": "Cz", "theta": 0.0, "radius": 0.0, "ref": "common"},
            {"labels": "Pz", "theta": 180.0, "radius": 0.25, "ref": "common"},
        ]
    else:
        eeg["chanlocs"] = [{"labels": "Cz"}, {"labels": "Pz"}]
    return eeg


class MainMenuSpecTests(unittest.TestCase):
    def test_menu_enabled_matches_startup_and_dataset_rules(self):
        menus = eeglab_menus(all_menus=True)
        file_menu = _child(menus, "File")
        edit_menu = _child(menus, "Edit")
        tools_menu = _child(menus, "Tools")
        plot_menu = _child(menus, "Plot")
        channel_locations = _child(plot_menu.children, "Channel locations")

        self.assertTrue(menu_enabled(file_menu, {"startup"}))
        self.assertFalse(menu_enabled(edit_menu, {"startup"}))
        self.assertFalse(menu_enabled(tools_menu, {"startup"}))
        self.assertTrue(menu_enabled(tools_menu, {"continuous_dataset"}))
        self.assertFalse(menu_enabled(channel_locations, {"continuous_dataset", "chanloc_absent"}))

    def test_implemented_actions_registry_matches_dispatch_routing(self):
        # IMPLEMENTED_ACTIONS gates whether a menu item is shown enabled. An entry
        # with no dispatch arm would render enabled yet fall through to the
        # show_coming_soon catch-all; a dispatch arm missing from the set would be
        # classified "unknown"/placeholder. Keep the two in lockstep.
        routed = _dispatch_routed_actions()
        self.assertEqual(
            sorted(IMPLEMENTED_ACTIONS - routed),
            [],
            "IMPLEMENTED_ACTIONS entries with no dispatch handler (enabled menu items that no-op)",
        )
        self.assertEqual(
            sorted(routed - IMPLEMENTED_ACTIONS),
            [],
            "dispatch handlers missing from IMPLEMENTED_ACTIONS (classified unknown/placeholder)",
        )


def _dispatch_routed_actions():
    """Base action names routed to a real handler by ``MenuActionDispatcher.dispatch``."""
    import eegprep.functions.guifunc.menu_actions as menu_actions_module

    source = textwrap.dedent(inspect.getsource(MenuActionDispatcher.dispatch))
    module_sets = {name: value for name, value in vars(menu_actions_module).items() if isinstance(value, set)}
    routed: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Compare):
            continue
        left = node.left
        if not (isinstance(left, ast.Name) and left.id in ("base", "action")):
            continue
        operator = node.ops[0]
        comparator = node.comparators[0]
        if isinstance(operator, ast.Eq) and isinstance(comparator, ast.Constant) and isinstance(comparator.value, str):
            routed.add(comparator.value)
        elif isinstance(operator, ast.In):
            if isinstance(comparator, (ast.Set, ast.List, ast.Tuple)):
                routed.update(
                    element.value
                    for element in comparator.elts
                    if isinstance(element, ast.Constant) and isinstance(element.value, str)
                )
            elif isinstance(comparator, ast.Name) and comparator.id in module_sets:
                routed.update(module_sets[comparator.id])
    return routed


class EEGPrepSessionTests(unittest.TestCase):
    def test_session_delete_current_keeps_dataset_numbers_and_reuses_slot(self):
        session = EEGPrepSession()
        for name in ("first", "second", "third"):
            eeg = _demo_eeg()
            eeg["setname"] = name
            session.store_current(eeg, new=True)
        session.retrieve(2)

        session.delete_current()

        self.assertEqual(session.ALLEEG[1], {})
        self.assertEqual(session.ALLEEG[2]["setname"], "third")
        self.assertEqual(session.CURRENTSET, [3])
        self.assertEqual([index for index, _label, _selected in session.dataset_summaries()], [1, 3])

        fourth = _demo_eeg()
        fourth["setname"] = "fourth"
        session.store_current(fourth, new=True)

        self.assertEqual(session.CURRENTSET, [2])  # new datasets fill the lowest empty slot
        self.assertEqual(session.ALLEEG[1]["setname"], "fourth")

    def test_session_delete_of_the_last_dataset_drops_its_slot(self):
        session = EEGPrepSession()
        for name in ("first", "second", "third"):
            eeg = _demo_eeg()
            eeg["setname"] = name
            session.store_current(eeg, new=True)

        session.delete_indices([3])

        # eeglab.m:382-385 (redraw) removes the empty datasets at the end of ALLEEG.
        self.assertEqual([eeg["setname"] for eeg in session.ALLEEG], ["first", "second"])
        self.assertEqual(session.CURRENTSET, [2])

    def test_session_study_selects_all_datasets(self):
        from eegprep.functions.studyfunc.pop_study import pop_study

        session = EEGPrepSession()
        for index, name in enumerate(("first", "second", "third"), start=1):
            eeg = _demo_eeg()
            eeg["setname"] = name
            eeg["subject"] = f"S0{index}"
            session.store_current(eeg, new=True)
        session.retrieve(2)
        session.delete_current()
        self.assertEqual(session.EEG["setname"], "third")

        study, alleeg = pop_study(None, session.ALLEEG, name="Gaps")
        session.set_study(study, alleeg)

        # EEGLAB eeglab.m e_load_study: EEG = ALLEEG; CURRENTSET = [1:length(EEG)].
        self.assertEqual([eeg["setname"] for eeg in session.ALLEEG], ["first", "third"])
        self.assertEqual([eeg["setname"] for eeg in session.EEG], ["first", "third"])
        self.assertEqual(session.CURRENTSET, [1, 2])

    def test_session_study_loads_offloaded_datasets_for_multi_dataset_processing(self):
        from eegprep.functions.popfunc.pop_loadset import pop_loadset
        from eegprep.functions.popfunc.pop_resample import pop_resample
        from eegprep.functions.popfunc.pop_saveset import pop_saveset
        from eegprep.functions.studyfunc.pop_study import pop_study

        old_options = dict(EEG_OPTIONS)
        try:
            EEG_OPTIONS["option_storedisk"] = 1
            session = EEGPrepSession()
            with tempfile.TemporaryDirectory() as tmp:
                for index, name in enumerate(("first", "second"), start=1):
                    eeg = _demo_eeg()
                    eeg["setname"] = name
                    path = Path(tmp) / f"{name}.set"
                    pop_saveset(eeg, str(path), savemode="twofiles")
                    session.store_current(pop_loadset(str(path)), new=True)

                study, alleeg = pop_study(
                    None,
                    session.ALLEEG,
                    name="Offloaded",
                    commands=[["index", 1, "subject", "S01", "condition", "rest"], ["index", 2, "subject", "S02"]],
                )
                session.set_study(study, alleeg)
                resampled = pop_resample(session.EEG, 50)

            self.assertEqual(session.CURRENTSET, [1, 2])
            # STUDY edits that were not saved to disk must survive loading the offloaded data.
            self.assertEqual([eeg["subject"] for eeg in session.ALLEEG], ["S01", "S02"])
            self.assertEqual([eeg["subject"] for eeg in session.EEG], ["S01", "S02"])
            self.assertEqual(session.ALLEEG[0]["condition"], "rest")
            self.assertEqual([eeg["srate"] for eeg in resampled], [50, 50])
        finally:
            EEG_OPTIONS.clear()
            EEG_OPTIONS.update(old_options)

    def test_session_summary_handles_a_deleted_slot_in_study_mode(self):
        session = EEGPrepSession()
        for name in ("first", "second"):
            eeg = _demo_eeg()
            eeg["setname"] = name
            session.store_current(eeg, new=True)
        session.retrieve(1)
        session.delete_current()
        session.STUDY = {"name": "demo", "datasetinfo": []}
        session.CURRENTSTUDY = 1

        _title, _subtitle, rows = _summary_for_session(session)

        # The emptied slot is not a dataset, so it must not reach the summary helpers.
        self.assertEqual(dict(rows)["Channels per frame"], str(session.ALLEEG[1]["nbchan"]))

    def test_session_summary_reports_missing_study_factor_values(self):
        session = EEGPrepSession()
        datasetinfo = [
            {"subject": "S1", "group": "a", "condition": "x", "session": 1},
            {"subject": "S2", "group": "a", "condition": "y", "session": 1},
            {"subject": "S3", "group": "b", "condition": "z", "session": 2},
        ]
        for info in datasetinfo:
            eeg = _demo_eeg()
            eeg.update(info)
            session.store_current(eeg, new=True)
        session.STUDY = {
            "datasetinfo": datasetinfo,
            "subject": ["S1", "S2", "S3"],
            "group": ["a", "b"],
            "condition": ["x", "y", "z"],
            "session": [1, 2],
        }
        session.CURRENTSTUDY = 1

        _title, _subtitle, rows = _summary_for_session(session)

        summary = dict(rows)
        self.assertEqual(summary["Nb of groups"], "2 (some missing)")
        self.assertEqual(summary["Nb of conditions"], "3 per subject")
        self.assertEqual(summary["Nb of sessions"], "2 (some missing)")

    def test_session_reports_dataset_status_edges(self):
        session = EEGPrepSession()
        session.EEG = _demo_eeg(chanlocs=False, ica=False)
        self.assertEqual(session.menu_statuses(), {"continuous_dataset", "chanloc_absent", "ica_absent"})

        session.EEG = _demo_eeg(epoched=True)
        self.assertEqual(session.menu_statuses(), {"epoched_dataset"})

        session.EEG = [_demo_eeg(), _demo_eeg()]
        session.CURRENTSET = [1, 2]
        self.assertEqual(session.menu_statuses(), {"multiple_datasets"})

        session.STUDY = {"name": "study"}
        session.CURRENTSTUDY = 1
        self.assertEqual(session.menu_statuses(), {"study"})

    def test_session_treats_nonzero_xmin_single_trial_data_as_continuous(self):
        session = EEGPrepSession()
        session.EEG = _demo_eeg()
        session.EEG["xmin"] = 1.5
        session.EEG["trials"] = 1

        self.assertEqual(session.menu_statuses(), {"continuous_dataset"})

    def test_main_window_summary_handles_empty_numpy_metadata_values(self):
        from eegprep.functions.guifunc.main_window import _channel_location_state, _reference_state

        eeg = _demo_eeg()
        eeg["ref"] = np.array([])
        for chanloc in eeg["chanlocs"]:
            chanloc["ref"] = np.array([])
            chanloc["theta"] = np.array([])

        self.assertEqual(_reference_state(eeg), "unknown")
        self.assertEqual(_channel_location_state(eeg), "No (labels only)")


class MenuActionDispatcherTests(unittest.TestCase):
    def test_gui_dispatch_shows_warning_for_action_errors(self):
        dispatcher = MenuActionDispatcher(EEGPrepSession())

        with (
            mock.patch.object(dispatcher, "dispatch", side_effect=ValueError("bad input")),
            mock.patch.object(dispatcher, "_warn") as warn,
        ):
            dispatcher.dispatch_gui("pop_adjustevents", parent="window")

        warn.assert_called_once_with("window", "bad input")

    def test_merge_datasets_warns_when_only_one_dataset_survives_a_delete(self):
        session = EEGPrepSession()
        for name in ("first", "second"):
            eeg = _demo_eeg()
            eeg["setname"] = name
            session.store_current(eeg, new=True)
        session.retrieve(1)
        session.delete_current()
        dispatcher = MenuActionDispatcher(session)

        with mock.patch.object(dispatcher, "_warn") as warn:
            dispatcher._merge_datasets("window")

        # ALLEEG still has two slots, but one of them is an emptied slot, not a dataset.
        self.assertEqual(len(session.ALLEEG), 2)
        warn.assert_called_once_with("window", "Load at least two datasets before merging")

    def test_retrieve_dataset_menu_action_clears_study_mode(self):
        session = EEGPrepSession()
        first = _demo_eeg()
        second = _demo_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.STUDY = {"name": "study"}
        session.CURRENTSTUDY = 1
        echoed = []
        session.add_command_echo_listener(echoed.append)
        dispatcher = MenuActionDispatcher(session)

        dispatcher.dispatch("retrieve_dataset:2")

        self.assertEqual(
            echoed,
            ["CURRENTSTUDY = 0;[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 2, 'retrieve', 2, 'study', 1);"],
        )
        self.assertEqual(session.CURRENTSTUDY, 0)
        self.assertEqual(session.CURRENTSET, [2])
        self.assertEqual(session.EEG["setname"], "second")
        self.assertEqual(session.menu_statuses(), {"continuous_dataset"})
        self.assertIn("CURRENTSTUDY = 0;", session.ALLCOM[-1])

    def test_select_study_set_menu_action_restores_study_mode(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        session.store_current(_demo_eeg(), new=True)
        session.STUDY = {"name": "study", "datasetinfo": [], "design": []}
        session.CURRENTSTUDY = 0
        echoed = []
        session.add_command_echo_listener(echoed.append)
        notified = []
        session.add_change_listener(lambda changed: notified.append((changed.CURRENTSTUDY, list(changed.CURRENTSET))))
        dispatcher = MenuActionDispatcher(session)

        dispatcher.dispatch("select_study_set")

        command = (
            "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 2, 'retrieve', [1 2], 'study', 1);CURRENTSTUDY = 1;"
        )
        self.assertEqual(session.CURRENTSTUDY, 1)
        self.assertEqual(session.CURRENTSET, [1, 2])
        self.assertEqual(len(session.EEG), 2)
        self.assertEqual(echoed, [command])
        self.assertEqual(session.ALLCOM[-1], command)
        self.assertEqual(session.menu_statuses(), {"study"})
        self.assertEqual(notified, [(1, [1, 2])])

    def test_select_study_set_menu_action_without_loaded_datasets(self):
        session = EEGPrepSession()
        session.STUDY = {"name": "study", "datasetinfo": [], "design": []}
        echoed = []
        session.add_command_echo_listener(echoed.append)
        dispatcher = MenuActionDispatcher(session)

        dispatcher.dispatch("select_study_set")

        self.assertEqual(session.CURRENTSTUDY, 1)
        self.assertEqual(session.CURRENTSET, [])
        self.assertEqual(echoed, ["CURRENTSTUDY = 1;"])
        self.assertEqual(session.ALLCOM, ["CURRENTSTUDY = 1;"])

    def test_pop_eegplot_menu_variants_use_eeglab_parity_arguments(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(epoched=True, ica=True), new=True)
        dispatcher = MenuActionDispatcher(session)
        calls = []

        def fake_pop_eegplot(
            eeg,
            *,
            icacomp=1,
            superpose=0,
            reject=1,
            command_callback=None,
            return_com=False,
        ):
            self.assertIs(eeg, session.EEG)
            self.assertTrue(callable(command_callback))
            self.assertTrue(return_com)
            calls.append((icacomp, superpose, reject))
            return eeg, f"pop_eegplot(EEG, {icacomp}, {superpose}, {reject})"

        with mock.patch("eegprep.functions.popfunc.pop_eegplot.pop_eegplot", side_effect=fake_pop_eegplot):
            for action in (
                "pop_eegplot:data",
                "pop_eegplot:channels",
                "pop_eegplot:components",
                "pop_eegplot:reject_data",
                "pop_eegplot:reject_ica",
            ):
                dispatcher.dispatch(action)

        self.assertEqual(calls, [(1, 0, 1), (1, 1, 1), (0, 1, 1), (1, 0, 1), (0, 0, 1)])
        self.assertEqual(
            session.ALLCOM,
            [
                "pop_eegplot(EEG, 1, 0, 1)",
                "pop_eegplot(EEG, 1, 1, 1)",
                "pop_eegplot(EEG, 0, 1, 1)",
                "pop_eegplot(EEG, 1, 0, 1)",
                "pop_eegplot(EEG, 0, 0, 1)",
            ],
        )

    def test_pop_eegplot_accept_updates_original_dataset_after_selection_changes(self):
        session = EEGPrepSession()
        first = _demo_eeg()
        second = _demo_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve(1)
        dispatcher = MenuActionDispatcher(session)
        captured = {}
        command = "pop_eegplot(EEG, 1, 0, 1)"

        def fake_pop_eegplot(eeg, *, command_callback=None, return_com=False, **_kwargs):
            captured["callback"] = command_callback
            self.assertEqual(eeg["setname"], "demo")
            self.assertTrue(return_com)
            return eeg, command

        with mock.patch("eegprep.functions.popfunc.pop_eegplot.pop_eegplot", side_effect=fake_pop_eegplot):
            dispatcher.dispatch("pop_eegplot:data")

        session.retrieve(2)
        out = dict(first, setname="accepted first")
        captured["callback"](out, command)

        self.assertEqual(session.CURRENTSET, [1])
        self.assertEqual(session.EEG["setname"], "accepted first")
        self.assertEqual(session.ALLEEG[0]["setname"], "accepted first")
        self.assertEqual(session.ALLEEG[1]["setname"], "second")
        self.assertEqual(session.ALLCOM, [command])

    def test_pop_eegplot_menu_enabled_states_follow_dataset_and_ica_status(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from eegprep.functions.guifunc.main_window import build_main_window

        continuous_no_ica = EEGPrepSession()
        continuous_no_ica.store_current(_demo_eeg(ica=False), new=True)
        window = build_main_window(continuous_no_ica, all_menus=True)
        actions = {action.data(): action for action in _qt_actions(window.window.menuBar().actions()) if action.data()}

        self.assertTrue(actions["pop_eegplot:data"].isEnabled())
        self.assertTrue(actions["pop_eegplot:channels"].isEnabled())
        self.assertTrue(actions["pop_eegplot:components"].isEnabled())
        self.assertFalse(actions["pop_eegplot:reject_data"].isEnabled())
        self.assertFalse(actions["pop_eegplot:reject_ica"].isEnabled())
        window.window.close()

        epoched_no_ica = EEGPrepSession()
        epoched_no_ica.store_current(_demo_eeg(epoched=True, ica=False), new=True)
        window = build_main_window(epoched_no_ica, all_menus=True)
        actions = {action.data(): action for action in _qt_actions(window.window.menuBar().actions()) if action.data()}

        self.assertTrue(actions["pop_eegplot:reject_data"].isEnabled())
        self.assertFalse(actions["pop_eegplot:reject_ica"].isEnabled())
        window.window.close()

    @pytest.mark.usefixtures("qt_widgets")
    @pytest.mark.modal_dialogs
    def test_multiple_dataset_reref_preserves_selection(self):
        session = EEGPrepSession()
        first = _demo_eeg()
        second = _demo_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve([1, 2])
        dispatcher = MenuActionDispatcher(session)
        answers = _ModalAnswers()
        answers.answer_next()
        dispatcher.dispatch("pop_reref")

        self.assertEqual(len(answers.texts), 1)
        self.assertEqual(session.CURRENTSET, [1, 2])
        self.assertEqual([item["ref"] for item in session.EEG], ["average", "average"])
        self.assertEqual([item["ref"] for item in session.ALLEEG], ["average", "average"])

    def test_cancelled_newset_commit_does_not_pollute_dataset_history(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        original_history = session.EEG.get("history", "")
        original_allcom = list(session.ALLCOM)
        dispatcher = MenuActionDispatcher(session)
        select_command = "EEG = pop_select(EEG, 'point', [1 20]);"

        with (
            mock.patch(
                "eegprep.functions.popfunc.pop_select.pop_select",
                return_value=(session.EEG, select_command),
            ),
            # User cancels the pop_newset dialog, so no dataset is committed.
            mock.patch(
                "eegprep.functions.guifunc.menu_actions.pop_newset",
                return_value=(session.ALLEEG, session.EEG, [1], ""),
            ),
        ):
            dispatcher.dispatch("pop_select", parent=object())

        self.assertEqual(session.EEG.get("history", ""), original_history)
        self.assertNotIn(select_command, str(session.EEG.get("history", "")))
        self.assertEqual(session.ALLCOM, original_allcom)

    def test_headplot_menu_action_commits_spline_file_through_session(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        events = []
        session.add_change_listener(lambda _session: events.append("changed"))
        dispatcher = MenuActionDispatcher(session)
        headplot_command = "pop_headplot(EEG, 1, [0], '', [1 1]);"

        def fake_pop_headplot(eeg, *, typeplot, return_com):
            eeg["splinefile"] = "/tmp/demo.spl"
            return (["figure"], headplot_command)

        with mock.patch("eegprep.functions.popfunc.pop_headplot.pop_headplot", side_effect=fake_pop_headplot):
            dispatcher.dispatch("pop_headplot")

        self.assertEqual(session.EEG["splinefile"], "/tmp/demo.spl")
        self.assertEqual(session.ALLEEG[0]["splinefile"], "/tmp/demo.spl")
        self.assertEqual(session.ALLCOM[-1], headplot_command)
        self.assertTrue(events, "headplot commit must notify session listeners")
        # Committing through store_current records the edit in the dataset
        # history; a history-only path would leave the dataset .history untouched.
        self.assertIn(headplot_command, str(session.EEG["history"]))
        self.assertIn(headplot_command, str(session.ALLEEG[0]["history"]))

    def test_resave_multiple_datasets_does_not_collapse_selection(self):
        session = EEGPrepSession()
        first = _demo_eeg()
        first["setname"] = "first"
        first["filename"] = "first.set"
        second = _demo_eeg()
        second["setname"] = "second"
        second["filename"] = "second.set"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve([1, 2])
        for eeg in session.EEG:
            eeg["saved"] = "no"
        for eeg in session.ALLEEG:
            eeg["saved"] = "no"
        dispatcher = MenuActionDispatcher(session)

        with mock.patch("eegprep.functions.popfunc.pop_saveset.pop_saveset") as saveset:
            dispatcher.dispatch("pop_saveset:resave")

        self.assertEqual(
            [call.args[1] for call in saveset.call_args_list],
            [os.path.normpath("/tmp/first.set"), os.path.normpath("/tmp/second.set")],
        )
        self.assertEqual(session.CURRENTSET, [1, 2])
        self.assertEqual([item["setname"] for item in session.EEG], ["first", "second"])
        self.assertEqual([item["saved"] for item in session.EEG], ["yes", "yes"])
        self.assertEqual([item["saved"] for item in session.ALLEEG], ["yes", "yes"])

    def test_resave_of_imported_raw_file_prompts_and_does_not_overwrite_source(self):
        import tempfile
        from pathlib import Path

        session = EEGPrepSession()
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / "recording.vhdr"
            raw.write_bytes(b"raw-header")
            eeg = _demo_eeg()
            eeg["filename"] = raw.name
            eeg["filepath"] = str(raw.parent)
            eeg["saved"] = "no"
            session.store_current(eeg, new=True)
            destination = raw.with_suffix(".set")
            suggestions = []

            class QFileDialog:
                @staticmethod
                def getSaveFileName(_parent, _caption, directory, _filter, **_kwargs):
                    suggestions.append(directory)
                    return str(destination), ""

            qt_widgets = type("FakeQtWidgets", (), {"QFileDialog": QFileDialog})
            dispatcher = MenuActionDispatcher(session)
            with mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets):
                dispatcher.dispatch("pop_saveset:resave")

            self.assertEqual(suggestions, [str(destination)])
            self.assertEqual(raw.read_bytes(), b"raw-header")
            self.assertTrue(destination.is_file())
            self.assertEqual(session.EEG["filename"], "recording.set")
            self.assertEqual(session.EEG["saved"], "yes")
            self.assertNotIn("savemode", session.LASTCOM)
            self.assertIn(
                f"'filename', {format_history_value(destination.name)}, 'filepath', {format_history_value(str(destination.parent))}",
                session.LASTCOM,
            )

    def test_save_as_creates_missing_folder_and_failed_save_is_not_recorded(self):
        import tempfile
        from pathlib import Path

        session = EEGPrepSession()
        eeg = _demo_eeg()
        eeg["saved"] = "no"
        session.store_current(eeg, new=True)
        with tempfile.TemporaryDirectory() as tmp:
            destination = Path(tmp) / "nodir" / "x.set"

            class QFileDialog:
                @staticmethod
                def getSaveFileName(_parent, _caption, _directory, _filter, **_kwargs):
                    return str(destination), ""

            qt_widgets = type("FakeQtWidgets", (), {"QFileDialog": QFileDialog})
            dispatcher = MenuActionDispatcher(session)
            with mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets):
                dispatcher.dispatch("pop_saveset")
            self.assertTrue(destination.is_file())
            self.assertEqual(session.EEG["saved"], "yes")
            self.assertEqual(session.EEG["filename"], "x.set")
            self.assertIn(
                f"'filename', {format_history_value(destination.name)}, 'filepath', {format_history_value(str(destination.parent))}",
                session.LASTCOM,
            )

            blocker = Path(tmp) / "notdir"
            blocker.write_text("x", encoding="utf-8")
            blocked = blocker / "x.set"

            class BlockedDialog:
                @staticmethod
                def getSaveFileName(_parent, _caption, _directory, _filter, **_kwargs):
                    return str(blocked), ""

            blocked_widgets = type("FakeQtWidgets", (), {"QFileDialog": BlockedDialog})
            before = session.LASTCOM
            with mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=blocked_widgets):
                with self.assertRaises(ValueError) as caught:
                    dispatcher.dispatch("pop_saveset")
            self.assertIn("pop_saveset", str(caught.exception))
            self.assertIn(str(blocked), str(caught.exception))
            self.assertEqual(session.LASTCOM, before)
            self.assertEqual(session.EEG["filename"], "x.set")
            self.assertTrue(destination.is_file())
            self.assertFalse(blocked.exists())

    def test_save_as_confirms_the_set_file_that_will_be_written(self):
        import tempfile
        from pathlib import Path

        session = EEGPrepSession()
        eeg = _demo_eeg()
        eeg["saved"] = "no"
        session.store_current(eeg, new=True)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            typed = folder / "test.edf"
            written = folder / "test.set"
            typed.write_bytes(b"edf-bytes")
            dialog_options = []
            prompts = []

            class DialogOption:
                DontConfirmOverwrite = 8

            answer = {"value": "No"}

            def fake_questdlg2(prompt, title, *buttons, **_kwargs):
                prompts.append((title, prompt, buttons[:-1], buttons[-1]))
                return answer["value"]

            class QFileDialog:
                Option = DialogOption

                @staticmethod
                def getSaveFileName(_parent, _caption, _directory, _filter, **kwargs):
                    dialog_options.append(kwargs.get("options"))
                    return str(typed), ""

            qt_widgets = type("FakeQtWidgets", (), {"QFileDialog": QFileDialog})
            dispatcher = MenuActionDispatcher(session, native_file_dialogs=True)
            with (
                mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
                mock.patch("eegprep.functions.guifunc.menu_actions.questdlg2", side_effect=fake_questdlg2),
            ):
                dispatcher.dispatch("pop_saveset")

            self.assertEqual(dialog_options, [DialogOption.DontConfirmOverwrite])
            self.assertEqual(prompts, [])
            self.assertEqual(typed.read_bytes(), b"edf-bytes")
            self.assertTrue(written.is_file())
            self.assertEqual(session.EEG["filename"], "test.set")
            self.assertEqual(session.EEG["saved"], "yes")
            original = written.read_bytes()

            session.EEG["saved"] = "no"
            session.EEG["setname"] = "replaced"
            before = session.LASTCOM
            with (
                mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
                mock.patch("eegprep.functions.guifunc.menu_actions.questdlg2", side_effect=fake_questdlg2),
            ):
                dispatcher.dispatch("pop_saveset")
            self.assertEqual(len(prompts), 1)
            self.assertIn(str(written), prompts[0][1])
            self.assertNotIn("test.edf", prompts[0][1])
            self.assertEqual(prompts[0][3], "No")
            self.assertEqual(written.read_bytes(), original)
            self.assertEqual(typed.read_bytes(), b"edf-bytes")
            self.assertEqual(session.LASTCOM, before)
            self.assertEqual(session.EEG["saved"], "no")

            answer["value"] = "Yes"
            with (
                mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
                mock.patch("eegprep.functions.guifunc.menu_actions.questdlg2", side_effect=fake_questdlg2),
            ):
                dispatcher.dispatch("pop_saveset")
            self.assertIn(str(written), prompts[-1][1])
            self.assertNotEqual(written.read_bytes(), original)
            self.assertEqual(typed.read_bytes(), b"edf-bytes")
            self.assertEqual(session.EEG["saved"], "yes")
            self.assertIn(
                f"'filename', {format_history_value(written.name)}, 'filepath', {format_history_value(str(written.parent))}",
                session.LASTCOM,
            )

    def test_delete_dataset_asks_for_confirmation_and_can_cancel(self):
        session = EEGPrepSession()
        for name in ("first", "second"):
            eeg = _demo_eeg()
            eeg["setname"] = name
            session.store_current(eeg, new=True)
        session.retrieve(2)
        dispatcher = MenuActionDispatcher(session)

        with mock.patch("eegprep.functions.guifunc.inputdlg2.inputdlg2", return_value=[]) as dialog:
            dispatcher.dispatch("pop_delset")
        dialog.assert_called_once()
        prompts, title, _lines, defaults, funcname = dialog.call_args.args
        self.assertEqual(prompts, ["Dataset(s) to delete:"])
        self.assertEqual(title, "Delete dataset -- pop_delset()")
        self.assertEqual(defaults, ["2"])
        self.assertEqual(funcname, "pop_delset")
        self.assertEqual([item["setname"] for item in session.ALLEEG], ["first", "second"])
        self.assertEqual(session.LASTCOM, "")

        with mock.patch("eegprep.functions.guifunc.inputdlg2.inputdlg2", return_value=["1"]):
            dispatcher.dispatch("pop_delset")
        self.assertEqual(session.ALLEEG[0], {})
        self.assertEqual(session.ALLEEG[1]["setname"], "second")
        self.assertIn("pop_delset", session.LASTCOM)
        self.assertIn("[1]", session.LASTCOM)

    def test_delete_dataset_refuses_the_only_loaded_dataset(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        warnings = []
        dispatcher._warn = lambda _parent, message: warnings.append(message)
        with mock.patch("eegprep.functions.guifunc.inputdlg2.inputdlg2") as dialog:
            dispatcher.dispatch("pop_delset")
        dialog.assert_not_called()
        self.assertEqual(len(session.ALLEEG), 1)
        self.assertIn("pop_delset", warnings[0])
        self.assertIn("Clear study / Clear all", warnings[0])

    def test_delete_dataset_rejects_a_number_that_is_not_loaded(self):
        session = EEGPrepSession()
        for _name in ("first", "second"):
            session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        with mock.patch("eegprep.functions.guifunc.inputdlg2.inputdlg2", return_value=["9"]):
            with self.assertRaises(ValueError) as caught:
                dispatcher.dispatch("pop_delset")
        self.assertIn("pop_delset", str(caught.exception))
        self.assertIn("9", str(caught.exception))
        self.assertEqual(len(session.ALLEEG), 2)

    def test_delete_dataset_dialog_has_help_cancel_and_ok(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        try:
            from eegprep.functions.guifunc import qt as qt_module
            from eegprep.functions.guifunc.inputdlg2 import inputdlg2_dialog_spec
        except ImportError:
            self.skipTest("PySide6 Qt libraries unavailable in this environment")
        if qt_module.QtWidgets is None:
            self.skipTest("PySide6 Qt libraries unavailable in this environment")
        spec = inputdlg2_dialog_spec(
            ["Dataset(s) to delete:"],
            "Delete dataset -- pop_delset()",
            1,
            ["2"],
            "pop_delset",
        )
        _app, dialog, widgets = qt_module.QtDialogRenderer().build_dialog(spec)
        try:
            self.assertEqual(dialog.windowTitle(), "Delete dataset -- pop_delset()")
            self.assertEqual(widgets["answer0"].text(), "2")
            self.assertIsNotNone(dialog.findChild(qt_module.QtWidgets.QPushButton, "help"))
            self.assertIsNotNone(dialog.findChild(qt_module.QtWidgets.QPushButton, "cancel"))
            self.assertIsNotNone(dialog.findChild(qt_module.QtWidgets.QPushButton, "ok"))
        finally:
            dialog.close()

    def test_new_main_window_pop_actions_dispatch_to_real_wrappers(self):
        newset_actions = {
            "pop_clean_rawdata",
            "pop_eegfilt",
            "pop_eegfiltnew",
            "pop_epoch",
            "pop_firma",
            "pop_firpm",
            "pop_firws",
            "pop_resample",
            "pop_rmbase",
            "pop_rmdat",
            "pop_select",
            "pop_selectevent",
        }
        action_specs = [
            ("pop_comments", "eegprep.functions.popfunc.pop_comments.pop_comments", "commented"),
            ("pop_chanedit", "eegprep.functions.popfunc.pop_chanedit.pop_chanedit", "chanedited"),
            ("pop_editset", "eegprep.functions.popfunc.pop_editset.pop_editset", "edited"),
            ("pop_editeventfield", "eegprep.functions.popfunc.pop_editeventfield.pop_editeventfield", "eventfields"),
            ("pop_editeventvals", "eegprep.functions.popfunc.pop_editeventvals.pop_editeventvals", "eventvals"),
            ("pop_select", "eegprep.functions.popfunc.pop_select.pop_select", "selected"),
            ("pop_selectevent", "eegprep.functions.popfunc.pop_selectevent.pop_selectevent", "selectedevent"),
            ("pop_resample", "eegprep.functions.popfunc.pop_resample.pop_resample", "resampled"),
            ("pop_rmbase", "eegprep.functions.popfunc.pop_rmbase.pop_rmbase", "baseline"),
            ("pop_rmdat", "eegprep.functions.popfunc.pop_rmdat.pop_rmdat", "rmdat"),
            ("pop_epoch", "eegprep.functions.popfunc.pop_epoch.pop_epoch", "epoched"),
            ("pop_eegfilt", "eegprep.functions.popfunc.pop_eegfilt.pop_eegfilt", "legacy_filtered"),
            ("pop_eegfiltnew", "eegprep.plugins.firfilt.pop_eegfiltnew.pop_eegfiltnew", "filtered"),
            ("pop_firws", "eegprep.plugins.firfilt.pop_firws.pop_firws", "firws"),
            ("pop_firpm", "eegprep.plugins.firfilt.pop_firpm.pop_firpm", "firpm"),
            ("pop_firma", "eegprep.plugins.firfilt.pop_firma.pop_firma", "firma"),
            ("pop_clean_rawdata", "eegprep.plugins.clean_rawdata.pop_clean_rawdata.pop_clean_rawdata", "cleaned"),
            ("pop_runica", "eegprep.functions.popfunc.pop_runica.pop_runica", "ica"),
            ("pop_iclabel", "eegprep.plugins.ICLabel.pop_iclabel.pop_iclabel", "labeled"),
        ]

        for action, patch_target, setname in action_specs:
            with self.subTest(action=action):
                session = EEGPrepSession()
                session.store_current(_demo_eeg(), new=True)
                dispatcher = MenuActionDispatcher(session)
                output = dict(session.EEG, setname=setname)

                with mock.patch(patch_target, return_value=(output, f"EEG = {action}(EEG);")) as pop_func:
                    dispatcher.dispatch(action)

                if action == "pop_comments":
                    pop_func.assert_called_once_with(mock.ANY, "Comments of dataset: demo", return_com=True)
                elif action == "pop_editset":
                    pop_func.assert_called_once_with(mock.ANY, alleeg=mock.ANY, return_com=True)
                else:
                    pop_func.assert_called_once_with(mock.ANY, return_com=True)
                self.assertEqual(session.EEG["setname"], setname)
                self.assertEqual(session.ALLEEG[0]["setname"], setname)
                if action in newset_actions:
                    self.assertEqual(session.ALLCOM[-2], f"EEG = {action}(EEG);")
                    self.assertEqual(
                        session.ALLCOM[-1],
                        "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'overwrite', 'on', 'gui', 'off');",
                    )
                    self.assertIn(f"EEG = {action}(EEG);", session.EEG["history"])
                else:
                    self.assertEqual(session.ALLCOM[-1], f"EEG = {action}(EEG);")

    def test_gui_pop_runica_runs_ica_in_long_task_before_committing_result(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        refresh = mock.Mock()
        dispatcher = MenuActionDispatcher(session, refresh=refresh)
        output = dict(session.EEG, setname="ica")
        options = {
            "icatype": "runica",
            "options": {"extended": 1, "interrupt": "on"},
            "reorder": "on",
            "chanind": None,
            "dataset": None,
            "concatenate": "off",
            "concatcond": "off",
        }
        captured = {}
        handle = LongTaskHandle(thread=object(), worker=object(), dialog=object())
        events = []
        original_selection = session.EEG
        session.add_gui_action_listener(lambda event, action: events.append((event, action)))

        def fake_run_long_task(**kwargs):
            captured.update(kwargs)
            return handle

        with (
            mock.patch("eegprep.functions.popfunc.pop_runica.pop_runica_gui_options", return_value=options),
            mock.patch(
                "eegprep.functions.popfunc.pop_runica.pop_runica",
                return_value=(output, "EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'interrupt', 'on');"),
            ) as pop_func,
            mock.patch("eegprep.functions.guifunc.menu_actions.run_long_task", side_effect=fake_run_long_task),
        ):
            dispatcher.dispatch("pop_runica", parent=object())
            self.assertEqual(session.EEG["setname"], "demo")

            result = captured["task"]()
            captured["on_success"](result)
            captured["on_finished"](handle)

        pop_func.assert_called_once_with(original_selection, gui=False, return_com=True, **options)
        self.assertEqual(session.EEG["setname"], "ica")
        self.assertEqual(session.ALLEEG[0]["setname"], "ica")
        self.assertEqual(
            session.ALLCOM[-1],
            "EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'interrupt', 'on');",
        )
        refresh.assert_called_once()
        self.assertEqual(events, [("begin", "pop_runica"), ("end", "pop_runica")])
        self.assertEqual(dispatcher._long_tasks, [])

    def test_gui_transform_action_can_commit_processed_dataset_as_new_set(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        processed = dict(session.EEG, setname="resampled")
        newset_command = (
            "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, CURRENTSET, 'setname', 'resampled', 'overwrite', 'off');"
        )

        with (
            mock.patch(
                "eegprep.functions.popfunc.pop_resample.pop_resample",
                return_value=(processed, "EEG = pop_resample( EEG, 64);"),
            ),
            mock.patch(
                "eegprep.functions.guifunc.menu_actions.pop_newset",
                return_value=([session.ALLEEG[0], processed], processed, 2, newset_command),
            ) as newset,
        ):
            dispatcher.dispatch("pop_resample", parent=object())

        newset.assert_called_once()
        self.assertEqual(newset.call_args.args[:3], ([session.ALLEEG[0]], processed, 1))
        self.assertEqual(newset.call_args.kwargs, {"gui": "on", "overwrite": "off", "study": 0})
        self.assertEqual(len(session.ALLEEG), 2)
        self.assertEqual(session.CURRENTSET, [2])
        self.assertEqual(session.EEG["setname"], "resampled")
        self.assertEqual(session.ALLCOM[-2:], ["EEG = pop_resample( EEG, 64);", newset_command])

    def test_gui_transform_action_overwrites_multiple_selected_datasets(self):
        session = EEGPrepSession()
        first = _demo_eeg()
        second = _demo_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve([1, 2])
        dispatcher = MenuActionDispatcher(session)
        original_alleeg = list(session.ALLEEG)
        processed = [
            dict(original_alleeg[0], setname="first resampled"),
            dict(original_alleeg[1], setname="second resampled"),
        ]
        newset_command = "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, [1 2], 'study', 0);"

        with (
            mock.patch(
                "eegprep.functions.popfunc.pop_resample.pop_resample",
                return_value=(processed, "ALLEEG = pop_resample(ALLEEG, 64);"),
            ),
            mock.patch(
                "eegprep.functions.guifunc.menu_actions.pop_newset",
                return_value=(processed, processed, [1, 2], newset_command),
            ) as newset,
        ):
            dispatcher.dispatch("pop_resample", parent=None)

        newset.assert_called_once()
        self.assertEqual(newset.call_args.args[:3], (original_alleeg, processed, [1, 2]))
        self.assertEqual(newset.call_args.kwargs, {"study": 0})
        self.assertEqual(session.CURRENTSET, [1, 2])
        self.assertEqual(session.ALLEEG[0]["setname"], "first resampled")
        self.assertEqual(session.ALLEEG[1]["setname"], "second resampled")
        self.assertEqual(session.ALLCOM[-2:], ["ALLEEG = pop_resample(ALLEEG, 64);", newset_command])
        self.assertIn("ALLEEG = pop_resample(ALLEEG, 64);", session.ALLEEG[0]["history"])
        self.assertIn("ALLEEG = pop_resample(ALLEEG, 64);", session.ALLEEG[1]["history"])

    def test_gui_commit_processed_dataset_with_active_study_forces_overwrite_without_study_key(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        qt_widgets = pytest.importorskip("PySide6.QtWidgets")
        app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
        parent = qt_widgets.QWidget()
        session = EEGPrepSession()
        eeg = _demo_eeg(ica=False)
        eeg["saved"] = "justloaded"
        session.store_current(eeg, new=True)
        session.STUDY = {"name": "study", "datasetinfo": [{"index": 1, "setname": "demo"}], "design": []}
        dispatcher = MenuActionDispatcher(session)
        processed = dict(session.EEG, setname="filtered")
        seen = []

        def inspect_and_accept(dialog):
            seen.append(dialog.windowTitle())
            labels = [label.text() for label in dialog.findChildren(qt_widgets.QLabel)]
            self.assertIn(
                "The old dataset has not been modified since last saved. What do you want to do with it?",
                labels,
            )
            overwrite = dialog.findChild(qt_widgets.QCheckBox, "overwrite")
            self.assertIsNotNone(overwrite)
            self.assertTrue(overwrite.isChecked())
            self.assertFalse(overwrite.isEnabled())
            return qt_widgets.QDialog.Accepted

        try:
            with mock.patch.object(qt_widgets.QDialog, "exec", inspect_and_accept):
                dispatcher._commit_processed_dataset_from_gui(
                    processed,
                    command="EEG = pop_resample(EEG, 50);",
                    parent=parent,
                )

            self.assertEqual(seen, ["Dataset info -- pop_newset()"])
            self.assertEqual(len(session.ALLEEG), 1)
            self.assertEqual(session.CURRENTSET, [1])
            self.assertEqual(session.EEG["setname"], "filtered")
            self.assertEqual(
                session.ALLCOM[-1],
                "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'overwrite', 'on', 'gui', 'off');",
            )
            self.assertNotIn("'study'", session.ALLCOM[-1])
        finally:
            parent.close()
            app.processEvents()

    def test_topoplot_menu_actions_record_history_without_replacing_dataset(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        original_eeg = session.EEG

        with mock.patch(
            "eegprep.functions.popfunc.pop_topoplot.plot_channel_locations",
            return_value=("figure", "topoplot([], EEG['chanlocs'], style='blank', electrodes='labelpoint')"),
        ) as locations:
            dispatcher.dispatch("topoplot:labels")

        locations.assert_called_once_with(original_eeg, mode="labels", return_com=True)
        self.assertIs(session.EEG, original_eeg)
        self.assertIs(session.ALLEEG[0], original_eeg)
        self.assertEqual(
            session.ALLCOM[-1],
            "topoplot([], EEG['chanlocs'], style='blank', electrodes='labelpoint')",
        )

    def test_copyset_menu_updates_alleeg_eeg_currentset_and_history(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        copied = dict(session.EEG, setname="copied")

        with mock.patch(
            "eegprep.functions.popfunc.pop_copyset.pop_copyset",
            return_value=(
                [session.EEG, copied],
                copied,
                2,
                "[ALLEEG EEG CURRENTSET LASTCOM] = pop_copyset(ALLEEG, 1, 2);",
            ),
        ) as copyset:
            dispatcher.dispatch("pop_copyset")

        copyset.assert_called_once_with([session.ALLEEG[0]], 1, gui=True, return_com=True)
        self.assertEqual(session.CURRENTSET, [2])
        self.assertEqual(session.EEG["setname"], "copied")
        self.assertEqual(session.ALLEEG[1]["setname"], "copied")
        self.assertEqual(session.LASTCOM, "[ALLEEG EEG CURRENTSET LASTCOM] = pop_copyset(ALLEEG, 1, 2);")

    def test_mergeset_menu_stores_merged_dataset_as_new_dataset(self):
        session = EEGPrepSession()
        first = _demo_eeg()
        second = _demo_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve([1, 2])
        dispatcher = MenuActionDispatcher(session)
        merged = dict(first, setname="merged")

        with mock.patch(
            "eegprep.functions.popfunc.pop_mergeset.pop_mergeset",
            return_value=(merged, "EEG = pop_mergeset( ALLEEG, [1 2], 0);"),
        ) as mergeset:
            dispatcher.dispatch("pop_mergeset")

        mergeset.assert_called_once()
        self.assertEqual(len(mergeset.call_args.args[0]), 2)
        self.assertEqual(mergeset.call_args.args[1], [1, 2])
        self.assertEqual(mergeset.call_args.kwargs, {"gui": True, "return_com": True})
        self.assertEqual(session.CURRENTSET, [3])
        self.assertEqual(session.EEG["setname"], "merged")
        self.assertEqual(session.ALLEEG[2]["setname"], "merged")

    def test_file_menu_brainvision_dispatch_uses_pop_loadbv(self):
        session = EEGPrepSession()
        dispatcher = MenuActionDispatcher(session)
        imported = _demo_eeg()
        imported["setname"] = "brainvision"
        command = "EEG = pop_loadbv('/tmp', 'recording.vhdr');"
        qt_widgets = _fake_qt_widgets(open_file="/tmp/recording.vhdr")

        with (
            mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
            mock.patch(
                "eegprep.functions.popfunc.pop_loadbv.pop_loadbv",
                return_value=(imported, command),
            ) as loadbv,
        ):
            dispatcher.dispatch("pop_loadbv")

        loadbv.assert_called_once_with("/tmp/recording.vhdr", gui=True, return_com=True)
        self.assertEqual(session.EEG["setname"], "brainvision")
        self.assertEqual(session.CURRENTSET, [1])
        self.assertEqual(
            session.ALLCOM[-2:],
            [command, "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 0, 'gui', 'off');"],
        )

    def test_preferences_dialog_updates_storage_and_file_dialog_options(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtWidgets

        from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS

        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
        parent = QtWidgets.QWidget()
        original_options = dict(EEG_OPTIONS)
        session = EEGPrepSession()
        dispatcher = MenuActionDispatcher(session)

        def accept_with_both_options(dialog):
            checkboxes = {checkbox.objectName(): checkbox for checkbox in dialog.findChildren(QtWidgets.QCheckBox)}
            self.assertEqual(
                set(checkboxes) & {"option_storedisk", "option_native_dialogs"},
                {"option_storedisk", "option_native_dialogs"},
            )
            for key in ("option_storedisk", "option_native_dialogs"):
                checkboxes[key].setChecked(True)
            return QtWidgets.QDialog.Accepted

        try:
            EEG_OPTIONS["option_storedisk"] = 0
            EEG_OPTIONS["option_native_dialogs"] = 0
            with (
                tempfile.TemporaryDirectory() as directory,
                mock.patch(
                    "eegprep.functions.adminfunc.pop_editoptions.eegprep_options_path",
                    return_value=Path(directory) / "options.json",
                ),
                mock.patch(
                    "eegprep.functions.guifunc.menu_actions._require_qt_widgets",
                    return_value=QtWidgets,
                ),
                mock.patch.object(QtWidgets.QDialog, "exec", accept_with_both_options),
                mock.patch.object(dispatcher, "_info"),
            ):
                dispatcher._edit_options(parent)

            self.assertEqual(EEG_OPTIONS["option_storedisk"], 1)
            self.assertEqual(EEG_OPTIONS["option_native_dialogs"], 1)
            self.assertIn("'option_storedisk', 1", session.LASTCOM)
            self.assertNotIn("option_native_dialogs", session.LASTCOM)
        finally:
            EEG_OPTIONS.clear()
            EEG_OPTIONS.update(original_options)
            parent.close()
            app.processEvents()

    def test_file_menu_study_and_history_actions_update_session(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        qt_widgets = _fake_qt_widgets(save_file="/tmp/history.m")
        study = {"name": "study", "datasetinfo": [{"index": 1, "setname": "demo"}], "design": []}

        with (
            mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
            mock.patch(
                "eegprep.functions.studyfunc.pop_study.pop_study",
                return_value=(study, session.ALLEEG, "STUDY, ALLEEG = pop_study(STUDY, ALLEEG);"),
            ) as pop_study,
            mock.patch(
                "eegprep.functions.popfunc.pop_saveh.pop_saveh",
                return_value="pop_saveh(ALLCOM, 'history.m', '/tmp');",
            ) as saveh,
        ):
            dispatcher.dispatch("pop_study")
            dispatcher.dispatch("pop_saveh:session")

        pop_study.assert_called_once_with(None, mock.ANY, gui=True, return_com=True)
        saveh.assert_called_once()
        self.assertEqual(session.CURRENTSTUDY, 1)
        self.assertEqual(session.STUDY["datasetinfo"][0]["setname"], "demo")
        self.assertEqual(session.ALLCOM[-1], "pop_saveh(ALLCOM, 'history.m', '/tmp');")

    def test_file_menu_savestudy_uses_all_loaded_datasets(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        session.store_current(dict(_demo_eeg(), setname="second"), new=True)
        session.retrieve(1)
        session.STUDY = {
            "name": "study",
            "datasetinfo": [{"index": 1, "setname": "demo"}, {"index": 2, "setname": "second"}],
            "design": [],
        }
        dispatcher = MenuActionDispatcher(session)
        qt_widgets = _fake_qt_widgets(save_file="/tmp/study.study")
        saved = dict(session.STUDY, saved="yes")

        with (
            mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
            mock.patch(
                "eegprep.functions.studyfunc.pop_savestudy.pop_savestudy",
                return_value=(saved, [], "STUDY = pop_savestudy(STUDY, ALLEEG, filename='study.study');"),
            ) as pop_savestudy,
        ):
            dispatcher.dispatch("pop_savestudy")

        pop_savestudy.assert_called_once_with(mock.ANY, session.ALLEEG, "/tmp/study.study", savemode=None)
        self.assertEqual(session.STUDY["saved"], "yes")
        self.assertEqual(session.ALLCOM[-1], "STUDY = pop_savestudy(STUDY, ALLEEG, filename='study.study');")

    def test_file_menu_loadstudy_updates_shared_session(self):
        session = EEGPrepSession()
        dispatcher = MenuActionDispatcher(session)
        qt_widgets = _fake_qt_widgets(open_file="/tmp/study.study")
        eeg = _demo_eeg()
        study = {"name": "loaded study", "datasetinfo": [{"index": 1, "setname": "demo"}], "design": []}

        with (
            mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
            mock.patch(
                "eegprep.functions.studyfunc.pop_loadstudy.pop_loadstudy",
                return_value=(study, [eeg], "STUDY, ALLEEG = pop_loadstudy(filename='study.study');"),
            ) as pop_loadstudy,
        ):
            dispatcher.dispatch("pop_loadstudy")

        pop_loadstudy.assert_called_once_with("/tmp/study.study", return_com=True)
        self.assertEqual(session.CURRENTSTUDY, 1)
        self.assertEqual(session.STUDY["name"], "loaded study")
        self.assertEqual(session.ALLEEG[0]["setname"], "demo")
        self.assertEqual(session.ALLCOM[-1], "STUDY, ALLEEG = pop_loadstudy(filename='study.study');")

    def test_file_menu_clear_study_matches_eeglab_clear_all(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        session.STUDY = {"name": "study", "datasetinfo": [{"index": 1, "setname": "demo"}], "design": []}
        session.CURRENTSTUDY = 1
        dispatcher = MenuActionDispatcher(session)

        dispatcher.dispatch("clear_study")

        self.assertEqual(session.ALLEEG, [])
        self.assertEqual(session.CURRENTSET, [])
        self.assertIsNone(session.STUDY)
        self.assertEqual(session.CURRENTSTUDY, 0)
        self.assertEqual(session.ALLCOM[-1], "STUDY = []; CURRENTSTUDY = 0; ALLEEG = []; EEG=[]; CURRENTSET=[];")

    def test_file_menu_runscript_updates_currentset_from_namespace(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        session.store_current(dict(_demo_eeg(), setname="second"), new=True)
        session.retrieve(1)
        dispatcher = MenuActionDispatcher(session)
        qt_widgets = _fake_qt_widgets(open_file="/tmp/script.py")

        def fake_runscript(_filename, namespace):
            self.assertIn("ALLCOM", namespace)
            self.assertIn("LASTCOM", namespace)
            self.assertIn("CURRENTSTUDY", namespace)
            namespace["CURRENTSET"] = 2
            namespace["ALLCOM"].append("EEG = script_command(EEG);")
            namespace["LASTCOM"] = "EEG = script_command(EEG);"
            namespace["STUDY"] = {"name": "script study"}
            namespace["CURRENTSTUDY"] = 1
            return "LASTCOM = pop_runscript('/tmp/script.py');"

        with (
            mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
            mock.patch("eegprep.functions.popfunc.pop_runscript.pop_runscript", side_effect=fake_runscript),
        ):
            dispatcher.dispatch("pop_runscript")

        self.assertEqual(session.CURRENTSET, [2])
        self.assertEqual(session.STUDY["name"], "script study")
        self.assertEqual(session.CURRENTSTUDY, 1)
        self.assertEqual(
            session.ALLCOM,
            ["EEG = script_command(EEG);", "LASTCOM = pop_runscript('/tmp/script.py');"],
        )
        self.assertEqual(session.LASTCOM, "LASTCOM = pop_runscript('/tmp/script.py');")

    def test_file_menu_runscript_clear_currentset_resets_eeg(self):
        session = EEGPrepSession()
        session.store_current(_demo_eeg(), new=True)
        dispatcher = MenuActionDispatcher(session)
        qt_widgets = _fake_qt_widgets(open_file="/tmp/script.py")

        def fake_runscript(_filename, namespace):
            namespace["CURRENTSET"] = 0
            return "LASTCOM = pop_runscript('/tmp/script.py');"

        with (
            mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets),
            mock.patch("eegprep.functions.popfunc.pop_runscript.pop_runscript", side_effect=fake_runscript),
        ):
            dispatcher.dispatch("pop_runscript")

        self.assertEqual(session.CURRENTSET, [])
        self.assertIsInstance(session.EEG, dict)
        self.assertEqual(session.EEG.get("setname"), "")
        self.assertEqual(session.EEG["data"].size, 0)


class QtMainWindowTests(unittest.TestCase):
    def test_startup_text_fills_the_frame_height(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from eegprep.functions.guifunc.main_window import build_main_window

        window = build_main_window(include_plugins=False, native_menu_bar=False)
        try:
            window.show()
            window.app.processEvents()
            last = window.startup_labels[-1]
            bottom = last.mapTo(window.stack, last.rect().bottomLeft()).y()
            self.assertGreater(bottom, 0.9 * window.stack.height())
        finally:
            window.window.close()

    def test_gui_main_window_checks_selected_dataset_menu_item(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from eegprep.functions.guifunc.main_window import build_main_window

        session = EEGPrepSession()
        first = _demo_eeg()
        second = _demo_eeg()
        second["setname"] = "second"
        session.store_current(first, new=True)
        session.store_current(second, new=True)
        session.retrieve(2)
        window = build_main_window(session, all_menus=False)
        datasets = next(action.menu() for action in window.window.menuBar().actions() if action.text() == "Datasets")
        dataset_actions = {
            action.text(): action for action in datasets.actions() if action.text().startswith("Dataset")
        }

        self.assertFalse(dataset_actions["Dataset 1:demo"].isChecked())
        self.assertTrue(dataset_actions["Dataset 2:second"].isCheckable())
        self.assertTrue(dataset_actions["Dataset 2:second"].isChecked())
        window.window.close()

    def test_gui_main_window_checks_study_set_instead_of_dataset_in_study_mode(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from eegprep.functions.guifunc.main_window import build_main_window

        session = EEGPrepSession()
        second = _demo_eeg()
        second["setname"] = "second"
        session.set_study({"name": "study", "datasetinfo": [], "design": []}, [_demo_eeg(), second])
        window = build_main_window(session, all_menus=False)

        def datasets_menu_checks():
            window.app.processEvents()
            menu = next(action.menu() for action in window.window.menuBar().actions() if action.text() == "Datasets")
            return {action.text(): action.isChecked() for action in menu.actions() if action.text()}

        try:
            self.assertEqual(
                datasets_menu_checks(),
                {
                    "Dataset 1:demo": False,
                    "Dataset 2:second": False,
                    "Select multiple datasets": False,
                    "Select the study set": True,
                },
            )
            window.dispatcher.dispatch("retrieve_dataset:2")
            checks = datasets_menu_checks()
            self.assertTrue(checks["Dataset 2:second"])
            self.assertFalse(checks["Select the study set"])
            window.dispatcher.dispatch("select_study_set")
            checks = datasets_menu_checks()
            self.assertFalse(checks["Dataset 2:second"])
            self.assertTrue(checks["Select the study set"])
        finally:
            window.window.close()

    def test_gui_main_window_uses_native_menu_request_and_non_native_menu_roles(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6 import QtGui

        from eegprep.functions.guifunc.main_window import build_main_window

        window = build_main_window(EEGPrepSession(), all_menus=True)
        menubar = window.window.menuBar()
        actions = _qt_actions(menubar.actions())

        if sys.platform == "darwin" and os.environ.get("QT_QPA_PLATFORM") != "offscreen":
            self.assertTrue(menubar.isNativeMenuBar())
            self.assertEqual(menubar.actions()[0].menuRole(), QtGui.QAction.MenuRole.NoRole)
        else:
            self.assertFalse(menubar.isNativeMenuBar())
        self.assertTrue(actions)
        self.assertTrue(all(action.menuRole() == QtGui.QAction.MenuRole.NoRole for action in actions))
        window.window.close()

    @pytest.mark.modal_dialogs
    def test_cancel_rejection_dialog_keeps_menus_history_and_dataset(self):
        pytest.importorskip("PySide6")
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QPushButton

        from eegprep.functions.guifunc.main_window import build_main_window

        action_ids = (
            "pop_eegthresh:ica",
            "pop_eegthresh:data",
            "pop_rejtrend:ica",
            "pop_jointprob:ica",
            "pop_rejkurt:ica",
            "pop_rejspec:ica",
            "pop_rejmenu:ica",
        )
        for action_id in action_ids:
            with self.subTest(action_id=action_id):
                session = EEGPrepSession()
                eeg = _demo_eeg(epoched=True, ica=True)
                session.store_current(eeg, command="")
                session.ALLCOM.clear()
                trials = int(eeg["trials"])
                data = np.array(eeg["data"], copy=True)
                window = build_main_window(session, all_menus=True, include_plugins=False)
                try:
                    window.show()
                    window.app.processEvents()
                    before = _top_menu_state(window)
                    self.assertEqual(
                        [item[0] for item in before],
                        ["File", "Edit", "Tools", "Plot", "Study", "Datasets", "Help"],
                    )

                    window.open_menu("Tools")
                    action = _find_menu_action(window.window.menuBar(), action_id)
                    self.assertIsNotNone(action, f"menu action {action_id} is missing")

                    def cancel(app=window.app):
                        dialog = app.activeModalWidget()
                        if dialog is not None and dialog.objectName() == "pop_rejmenu":
                            gc.collect()
                            dialog.reject()
                            return
                        button = dialog.findChild(QPushButton, "cancel") if dialog is not None else None
                        if button is None:
                            QTimer.singleShot(0, cancel)
                            return
                        # Dialog construction allocates enough to collect the menu
                        # wrappers Qt created while the popup was open.
                        gc.collect()
                        button.click()

                    QTimer.singleShot(0, cancel)
                    action.trigger()
                    window.app.processEvents()

                    self.assertEqual(
                        _top_menu_state(window),
                        before,
                        f"cancelling {action_id} changed the main menu bar",
                    )
                    self.assertEqual(list(session.ALLCOM), [], f"cancelling {action_id} wrote history")
                    current = session.current_eeg()
                    self.assertEqual(int(current["trials"]), trials)
                    self.assertTrue(np.array_equal(current["data"], data))
                finally:
                    window.window.close()
                    window.app.processEvents()


ICLABEL_ASYNC_COMMAND = "EEG = await pop_iclabel_async(EEG, 'default');"
_MODAL_POLL_MS = 10
_MODAL_POLL_LIMIT = 500


@pytest.fixture
def qt_widgets():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    widgets.QApplication.instance() or widgets.QApplication([])
    return widgets


# eeglab.m (sccn/eeglab d558d701c) default menus with option_allmenus = 0, lines 769, 826-922.
EEGLAB_DEFAULT_EDIT_MENU = [
    "Dataset info",
    "Event values",
    "About this dataset",
    "Channel locations",
    "---",
    "Select data",
    "Select data using events",
    "Select epochs or events",
    "---",
    "Copy current dataset",
    "Append datasets",
    "Delete dataset(s) from memory",
]

EEGLAB_DEFAULT_TOOLS_MENU = [
    '(Expand tool choices via "File > Preferences")',
    "---",
    "Change sampling rate",
    "Filter the data",
    "Re-reference the data",
    "Interpolate electrodes",
    "---",
    "Inspect/reject data by eye",
    "---",
    "Decompose data by ICA",
    "Inspect/label components by map",
    "Remove components from data",
    "---",
    "Extract epochs",
    "Remove epoch baseline",
]

EEGLAB_DEFAULT_PLOT_MENU = [
    "Channel locations",
    "---",
    "Channel data (scroll)",
    "Channel spectra and maps",
    "Channel properties",
    "Channel ERP image",
    "Channel ERPs",
    "ERP map series",
    "Channel time-frequency",
    "---",
    "Component activations (scroll)",
    "Component spectra and maps",
    "Component maps",
    "Component properties",
    "Component ERP image",
    "Component ERPs",
    "Component time-frequency",
]


def test_default_main_window_shows_eeglab_default_menus(qt_widgets, monkeypatch):
    monkeypatch.setitem(EEG_OPTIONS, "option_allmenus", 0)
    window = eeglab(session=EEGPrepSession(), show=False, include_plugins=False)
    try:
        menus = {action.text(): action.menu() for action in window.window.menuBar().actions()}
        labels = {
            name: ["---" if action.isSeparator() else action.text() for action in menus[name].actions()]
            for name in ("Edit", "Tools", "Plot")
        }
    finally:
        window.window.close()

    assert labels["Edit"] == EEGLAB_DEFAULT_EDIT_MENU
    assert labels["Tools"] == EEGLAB_DEFAULT_TOOLS_MENU
    assert labels["Plot"] == EEGLAB_DEFAULT_PLOT_MENU


@pytest.fixture
def emscripten_iclabel_window(qt_widgets, monkeypatch):
    """Main window over the sample ICA dataset with ICLabel dispatched as under Emscripten."""
    from eegprep.functions.guifunc.main_window import build_main_window

    monkeypatch.setattr(menu_actions_module, "IS_EMSCRIPTEN", True)
    session = EEGPrepSession()
    session.store_current(load_sample_ica_eeg(), new=True)
    window = build_main_window(session, all_menus=False)
    yield window
    window.window.close()


def _iclabel_action(window):
    return next(action for action in _qt_actions(window.window.menuBar().actions()) if action.data() == "pop_iclabel")


class _ModalAnswers:
    """Answer the ICLabel version dialog from inside its Qt event loop and record its title.

    The warnings the main window raises are answered by ``qt_dialogs``, which records them.
    """

    def __init__(self):
        self.texts = []
        self.active = True

    def answer_next(self, *, accept=True):
        from PySide6 import QtCore, QtWidgets

        polls = 0

        def answer():
            nonlocal polls
            if not self.active:
                return
            dialog = QtWidgets.QApplication.activeModalWidget()
            if dialog is None:
                polls += 1
                if polls < _MODAL_POLL_LIMIT:
                    QtCore.QTimer.singleShot(_MODAL_POLL_MS, answer)
                return
            self.texts.append(dialog.windowTitle())
            if accept:
                dialog.accept()
            else:
                dialog.reject()

        QtCore.QTimer.singleShot(0, answer)


@pytest.fixture
def modal_answers(qt_widgets, qt_dialogs):
    answers = _ModalAnswers()
    yield answers
    # Stop polling so an unanswered request cannot close a later test's dialog.
    answers.active = False


def _pending_tasks():
    return asyncio.all_tasks() - {asyncio.current_task()}


def test_gui_main_window_runs_async_iclabel_menu_action_on_the_running_loop(
    emscripten_iclabel_window, modal_answers, qt_dialogs
):
    window = emscripten_iclabel_window
    session = window.session

    async def scenario():
        modal_answers.answer_next()
        _iclabel_action(window).trigger()
        assert session.ALLCOM == []
        (task,) = _pending_tasks()
        await asyncio.wait_for(task, 30)

    asyncio.run(scenario())

    assert modal_answers.texts == ["ICLabel"]
    assert qt_dialogs.messages == []
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND]
    assert session.CURRENTSET == [1]
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)


def test_gui_main_window_warns_when_async_menu_action_has_no_event_loop(
    emscripten_iclabel_window, modal_answers, qt_dialogs
):
    window = emscripten_iclabel_window
    session = window.session

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        modal_answers.answer_next()
        _iclabel_action(window).trigger()
        gc.collect()

    assert modal_answers.texts == []
    assert [text for _title, text in qt_dialogs.messages] == [
        "Cannot run pop_iclabel: it waits for an asynchronous backend, and no asyncio event loop is running."
    ]
    assert not [warning for warning in caught if "was never awaited" in str(warning.message)]
    assert session.ALLCOM == []
    assert "ic_classification" not in session.EEG["etc"]


def test_gui_main_window_shows_stale_iclabel_result_warning(
    emscripten_iclabel_window, modal_answers, qt_dialogs, monkeypatch
):
    window = emscripten_iclabel_window
    session = window.session
    backend = gate_iclabel_backend(monkeypatch)

    async def scenario():
        modal_answers.answer_next()
        _iclabel_action(window).trigger()
        (task,) = _pending_tasks()
        await backend.wait_started(task)
        session.EEG["setname"] = "edited during inference"
        backend.release.set()
        await asyncio.gather(*_pending_tasks())

    asyncio.run(scenario())

    assert modal_answers.texts == ["ICLabel"]
    (stale_message,) = [text for _title, text in qt_dialogs.messages]
    assert "ICLabel result discarded because the selected dataset was modified" in stale_message
    assert session.ALLCOM == []
    assert session.EEG["setname"] == "edited during inference"
    assert "ic_classification" not in session.EEG["etc"]


def test_gui_main_window_cancelled_async_menu_action_changes_nothing(
    emscripten_iclabel_window, modal_answers, qt_dialogs, monkeypatch, caplog
):
    window = emscripten_iclabel_window
    session = window.session
    backend = gate_iclabel_backend(monkeypatch)

    async def scenario():
        modal_answers.answer_next()
        _iclabel_action(window).trigger()
        (task,) = _pending_tasks()
        await backend.wait_started(task)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return task

    with caplog.at_level(logging.ERROR):
        task = asyncio.run(scenario())

    assert task.cancelled()
    assert not caplog.records
    assert qt_dialogs.messages == []
    assert session.ALLCOM == []
    assert "ic_classification" not in session.EEG["etc"]


def test_gui_main_window_logs_async_menu_failure_that_escapes_the_dispatcher(
    emscripten_iclabel_window, modal_answers, caplog
):
    window = emscripten_iclabel_window
    session = window.session

    def failing_listener(event, _action):
        if event == "end":
            raise RuntimeError("gui action listener failed")

    session.add_gui_action_listener(failing_listener)

    async def scenario():
        modal_answers.answer_next(accept=False)
        _iclabel_action(window).trigger()
        await asyncio.gather(*_pending_tasks(), return_exceptions=True)
        await asyncio.sleep(0)

    with caplog.at_level(logging.ERROR, logger="eegprep.functions.guifunc.main_window"):
        asyncio.run(scenario())

    (record,) = [record for record in caplog.records if record.name == "eegprep.functions.guifunc.main_window"]
    assert record.getMessage() == "Asynchronous EEGPrep GUI menu action failed: gui action listener failed"
    assert session.ALLCOM == []


def _font(widget):
    widget.ensurePolished()
    font = widget.font()
    return font.family(), font.pixelSize(), font.bold()


@pytest.mark.modal_dialogs
@pytest.mark.parametrize("box", ["update_check", "reject_epochs"])
def test_main_window_message_boxes_look_like_the_other_dialogs(qt_widgets, box):
    from PySide6 import QtCore

    from eegprep.functions.guifunc.main_window import build_main_window
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_resample import pop_resample_dialog_spec

    window = build_main_window(include_plugins=False, native_menu_bar=False)
    window.show()
    _app, other_dialog, _widgets = QtDialogRenderer().build_dialog(pop_resample_dialog_spec(250))
    label_font, button_font = [
        _font(other_dialog.findChild(kind)) for kind in (qt_widgets.QLabel, qt_widgets.QPushButton)
    ]
    bold_button_font = (button_font[0], button_font[1], True)
    colours = []
    fonts = []
    names = []
    polls = 0

    def answer():
        nonlocal polls
        dialog = qt_widgets.QApplication.activeModalWidget()
        if dialog is None:
            polls += 1
            if polls < _MODAL_POLL_LIMIT:
                QtCore.QTimer.singleShot(_MODAL_POLL_MS, answer)
            return
        names.append((isinstance(dialog, qt_widgets.QMessageBox), dialog.objectName()))
        if dialog.objectName() != "questdlg2":
            dialog.accept()
            return
        text = dialog.findChild(qt_widgets.QLabel, "questdlg2_prompt")
        default_button = dialog.findChild(qt_widgets.QPushButton, "questdlg2_default")
        colours.append((dialog.grab().toImage().pixelColor(2, 2).name(), text.palette().windowText().color().name()))
        fonts.extend([_font(text), _font(default_button)])
        default_button.click()

    QtCore.QTimer.singleShot(0, answer)
    try:
        if box == "update_check":
            MenuActionDispatcher(window.session)._info(window.window, "You are using the latest version of EEGPrep.")
        else:
            assert menu_actions_module._confirm_reject_epochs(window.window)
    finally:
        other_dialog.close()
        window.window.close()
    assert names == [(False, "questdlg2")]
    assert colours == [(EEGLAB_BACKGROUND, EEGLAB_TEXT)]
    assert fonts == [label_font, bold_button_font]


@pytest.mark.modal_dialogs
@pytest.mark.parametrize("main_window_shown", [False, True])
@pytest.mark.parametrize("box", ["questdlg2", "questdlg2_upper", "warndlg2", "errordlg2", "subcomp_erps"])
def test_questdlg2_and_parentless_boxes_look_like_the_other_dialogs(qt_widgets, main_window_shown, box):
    from PySide6 import QtCore

    from eegprep.functions.guifunc.errordlg2 import errordlg2
    from eegprep.functions.guifunc.main_window import build_main_window
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.guifunc.questdlg2 import questdlg2
    from eegprep.functions.popfunc import pop_subcomp
    from eegprep.functions.popfunc.pop_resample import pop_resample_dialog_spec

    window = None
    if main_window_shown:
        window = build_main_window(include_plugins=False, native_menu_bar=False)
        window.show()
    else:
        app = qt_widgets.QApplication.instance()
        if app is not None:
            for top in app.topLevelWidgets():
                if top.objectName() == "EEGPrep":
                    top.hide()
    _app, other_dialog, _widgets = QtDialogRenderer().build_dialog(pop_resample_dialog_spec(250))
    label_font, button_font = [
        _font(other_dialog.findChild(kind)) for kind in (qt_widgets.QLabel, qt_widgets.QPushButton)
    ]
    bold_button_font = (button_font[0], button_font[1], True)
    seen = {}
    polls = 0

    def answer():
        nonlocal polls
        dialog = qt_widgets.QApplication.activeModalWidget()
        if dialog is None:
            polls += 1
            if polls < _MODAL_POLL_LIMIT:
                QtCore.QTimer.singleShot(_MODAL_POLL_MS, answer)
            return
        try:
            is_questdlg = dialog.objectName() == "questdlg2" and not isinstance(dialog, qt_widgets.QMessageBox)
            text = dialog.findChild(qt_widgets.QLabel, "questdlg2_prompt" if is_questdlg else "qt_msgbox_label")
            buttons = dialog.findChildren(qt_widgets.QPushButton) if is_questdlg else list(dialog.buttons())
            seen["is_questdlg"] = is_questdlg
            seen["labels"] = [button.text().replace("&", "") for button in buttons]
            seen["defaults"] = [button.text().replace("&", "") for button in buttons if button.isDefault()]
            seen["colours"] = (
                dialog.grab().toImage().pixelColor(2, 2).name(),
                text.palette().windowText().color().name(),
            )
            seen["label_font"] = _font(text)
            if is_questdlg:
                default_button = dialog.findChild(qt_widgets.QPushButton, "questdlg2_default")
                seen["default_name"] = None if default_button is None else default_button.text()
                seen["default_font"] = None if default_button is None else _font(default_button)
                others = [button for button in buttons if not button.isDefault()]
                if others:
                    seen["button_font"] = _font(others[0])
                prompt_labels = dialog.findChildren(qt_widgets.QLabel)
                seen["prompt_lines"] = [item.text() for item in prompt_labels]
                seen["prompt_rects"] = [(item.x(), item.y(), item.width(), item.height()) for item in prompt_labels]
                seen["button_rects"] = [(item.x(), item.y(), item.width(), item.height()) for item in buttons]
                target = default_button or (buttons[-1] if buttons else None)
            else:
                target = dialog.defaultButton() or buttons[0]
                seen["button_font"] = _font(target)
            if target is not None:
                target.click()
            else:
                dialog.accept()
        except BaseException:
            dialog.reject()
            raise

    QtCore.QTimer.singleShot(0, answer)
    try:
        if box == "questdlg2":
            assert questdlg2("First line\nSecond line", "Confirmation", "Cancel", "Ok", "Ok") == "Ok"
        elif box == "questdlg2_upper":
            assert questdlg2("Question", "Confirmation", "NO", "YES", "YES") == "YES"
        elif box == "warndlg2":
            from eegprep.functions.guifunc.warndlg2 import warndlg2

            assert warndlg2("message") is None
        elif box == "errordlg2":
            assert errordlg2("message") is None
        else:
            pop_subcomp._plot_subcomp_erps({"trials": 1}, {})
    finally:
        other_dialog.close()
        if window is not None:
            window.window.close()

    assert seen["is_questdlg"] is True
    assert seen["colours"] == (EEGLAB_BACKGROUND, EEGLAB_TEXT)
    assert seen["label_font"] == label_font
    if box == "questdlg2":
        assert seen["labels"] == ["Cancel", "Ok"]
        assert seen["defaults"] == ["Ok"]
        assert seen["default_name"] == "Ok"
        assert seen["button_font"] == button_font
        assert seen["default_font"] == bold_button_font
        assert seen["prompt_lines"] == ["First line", "Second line"]
        (x0, y0, w0, _h0), (_x1, y1, _w1, h1) = seen["prompt_rects"]
        (bx0, by0, bw0, bh0), (bx1, by1, bw1, _bh1) = seen["button_rects"]
        assert y0 < y1
        assert by0 == by1
        assert by0 - (y1 + h1) >= bh0 // 2
        assert abs(bw0 - bw1) <= 1
        assert bx0 == x0
        assert abs((bx1 + bw1) - (x0 + w0)) <= 1
    elif box == "questdlg2_upper":
        assert seen["labels"] == ["No", "Yes"]
        assert seen["defaults"] == ["Yes"]
        assert seen["default_name"] == "Yes"
        assert seen["button_font"] == button_font
        assert seen["default_font"] == bold_button_font
    else:
        assert seen["labels"] == ["Ok"]
        assert seen["defaults"] == ["Ok"]
        assert seen["default_name"] == "Ok"
        assert seen["default_font"] == bold_button_font


@pytest.mark.parametrize("kind", ["message", "word"])
def test_questdlg2_wraps_long_lines_without_collapsing(qt_widgets, kind):
    from eegprep.functions.guifunc.questdlg2 import build_questdlg2

    if kind == "message":
        prompt = (
            "pop_loadset could not read the dataset header because the recording file ended early and "
            "cannot be parsed by the MAT reader without a complete header structure or valid metadata "
            "entries in the selected directory path during import verification today right now indeed."
        )
        assert len(prompt) >= 260
    else:
        prompt = ("sub01_task_rest_run01_eeg_" * 12)[:300]
        assert len(prompt) == 300 and " " not in prompt

    button_only = build_questdlg2("Ok", "Warning", "OK", "OK")
    box_100 = build_questdlg2("w" * 100, "Warning", "OK", "OK")
    subcomp_prompt = (
        "Please confirm your choice. Are you sure you want to remove the selected components from the data?"
    )
    subcomp_box = build_questdlg2(subcomp_prompt, "Confirmation", "Cancel", "Ok", "Ok")
    dialog = build_questdlg2(prompt, "Warning", "OK", "OK")
    try:
        assert [label.text() for label in subcomp_box.findChildren(qt_widgets.QLabel)] == [subcomp_prompt]
        labels = dialog.findChildren(qt_widgets.QLabel)
        button = dialog.findChild(qt_widgets.QPushButton, "questdlg2_default")
        texts = [label.text() for label in labels]
        assert len(texts) >= 3
        assert all(0 < len(line) <= 100 for line in texts)
        if kind == "message":
            assert " ".join(texts).split() == prompt.split()
        else:
            assert "".join(texts) == prompt
        assert dialog.width() > button.width()
        assert button_only.width() < dialog.width() < box_100.width()
    finally:
        dialog.close()
        subcomp_box.close()
        button_only.close()
        box_100.close()


@pytest.mark.modal_dialogs
@pytest.mark.parametrize("site", ["dispatcher_warn", "inputgui_invalid_ok", "confirm_reject_epochs"])
def test_call_sites_open_questdlg2_dialogs_with_eeglab_background(qt_widgets, site):
    from PySide6 import QtCore

    from eegprep.functions.guifunc.main_window import build_main_window
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_resample import pop_resample_dialog_spec

    window = build_main_window(include_plugins=False, native_menu_bar=False)
    window.show()
    form_dialog = None
    widgets = None
    if site == "inputgui_invalid_ok":
        _app, form_dialog, widgets = QtDialogRenderer().build_dialog(pop_resample_dialog_spec(250))
        widgets["freq"].setText("")
        form_dialog.show()

    seen = {}
    polls = 0

    def answer():
        nonlocal polls
        dialog = qt_widgets.QApplication.activeModalWidget()
        if dialog is None or dialog is form_dialog:
            polls += 1
            if polls < _MODAL_POLL_LIMIT:
                QtCore.QTimer.singleShot(_MODAL_POLL_MS, answer)
            return
        seen["is_qdialog"] = isinstance(dialog, qt_widgets.QDialog)
        seen["is_qmessagebox"] = isinstance(dialog, qt_widgets.QMessageBox)
        seen["name"] = dialog.objectName()
        seen["bg"] = dialog.grab().toImage().pixelColor(2, 2).name()
        default_button = dialog.findChild(qt_widgets.QPushButton, "questdlg2_default")
        if default_button is not None:
            default_button.click()
        else:
            dialog.accept()

    QtCore.QTimer.singleShot(0, answer)
    try:
        if site == "dispatcher_warn":
            MenuActionDispatcher(window.session)._warn(window.window, "No current dataset")
        elif site == "inputgui_invalid_ok":
            form_dialog.findChild(qt_widgets.QPushButton, "ok").click()
        else:
            assert menu_actions_module._confirm_reject_epochs(window.window) is True
    finally:
        if form_dialog is not None:
            form_dialog.close()
        window.window.close()

    assert seen == {
        "is_qdialog": True,
        "is_qmessagebox": False,
        "name": "questdlg2",
        "bg": EEGLAB_BACKGROUND,
    }


def test_questdlg2_rejects_default_not_in_buttons():
    from PySide6 import QtWidgets

    from eegprep.functions.guifunc.questdlg2 import questdlg2

    app = QtWidgets.QApplication.instance()
    before = set() if app is None else set(app.topLevelWidgets())
    with pytest.raises(ValueError, match="OK"):
        questdlg2("x", "t", "Cancel", "OK")
    after_app = QtWidgets.QApplication.instance()
    assert after_app is app
    if after_app is not None:
        assert set(after_app.topLevelWidgets()) == before


def _top_menu_state(window):
    menubar = window.window.menuBar()
    return [
        (
            action.text(),
            action.isEnabled(),
            menubar.actionGeometry(action).x(),
            menubar.actionGeometry(action).width(),
        )
        for action in menubar.actions()
    ]


def _find_menu_action(menu, action_id):
    for action in menu.actions():
        if action.data() == action_id:
            return action
        child = action.menu()
        if child is not None:
            found = _find_menu_action(child, action_id)
            if found is not None:
                return found
    return None
