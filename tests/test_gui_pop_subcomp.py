import copy
import importlib
import unittest

import numpy as np
import pytest

from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp, pop_subcomp_dialog_spec


def _eeg():
    return {
        "data": np.arange(24, dtype=float).reshape(3, 8),
        "nbchan": 3,
        "pnts": 8,
        "trials": 1,
        "srate": 100,
        "setname": "demo",
        "icaweights": np.eye(3),
        "icasphere": np.eye(3),
        "icawinv": np.eye(3),
        "icachansind": np.arange(3),
        "icaact": np.ones((3, 8)),
        "reject": {"gcompreject": np.array([0, 1, 0]), "rejmanual": np.array([1, 0])},
        "etc": {
            "ic_classification": {
                "ICLabel": {
                    "classifications": np.array(
                        [
                            [0.8, 0.1, 0.1, 0, 0, 0, 0],
                            [0.1, 0.8, 0.1, 0, 0, 0, 0],
                            [0.1, 0.1, 0.8, 0, 0, 0, 0],
                        ]
                    )
                }
            }
        },
    }


_NO_FLAGS_WARNING = (
    "Warning",
    "You have multiple datasets selected and no components\nflagged for rejection. Flag components first.",
)


@pytest.mark.parametrize("flags", [np.array([]), np.zeros(3, dtype=int)])
def test_unflagged_group_warns_before_component_dialog(qt_dialogs, flags):
    class FailingRenderer:
        def run(self, spec, initial_values=None):
            raise AssertionError("inputgui must not open")

    datasets = [_eeg(), _eeg()]
    for eeg in datasets:
        eeg["reject"]["gcompreject"] = flags.copy()

    out, com = pop_subcomp(datasets, gui=True, renderer=FailingRenderer(), return_com=True)

    assert qt_dialogs.messages == [_NO_FLAGS_WARNING]
    assert out is datasets
    assert com == ""


def test_unflagged_group_menu_preserves_saved_datasets_and_history(qt_dialogs):
    session = EEGPrepSession()
    for history in ("first", "second"):
        eeg = _eeg()
        eeg["history"] = history
        eeg["reject"]["gcompreject"] = np.array([])
        session.store_current(eeg, new=True, mark_saved=True)
    session.retrieve([1, 2])
    session.clear_history()

    app = qt_dialogs.qt.QtWidgets.QApplication.instance() or qt_dialogs.qt.QtWidgets.QApplication([])
    timer = qt_dialogs.qt.QtCore.QTimer()
    timer.timeout.connect(lambda: app.activeModalWidget() and app.activeModalWidget().reject())
    timer.start(10)
    try:
        MenuActionDispatcher(session).dispatch("pop_subcomp")
    finally:
        timer.stop()

    assert qt_dialogs.messages == [_NO_FLAGS_WARNING]
    assert session.ALLCOM == []
    assert [eeg["saved"] for eeg in session.ALLEEG] == ["yes", "yes"]
    assert [eeg["history"] for eeg in session.ALLEEG] == ["first", "second"]


def test_single_selection_opens_dialog(qt_dialogs):
    opened = []

    class RecordingRenderer:
        def run(self, spec, initial_values=None):
            opened.append(spec.function_name)

    datasets = [_eeg()]
    datasets[0]["reject"]["gcompreject"] = np.array([])

    pop_subcomp(datasets, gui=True, renderer=RecordingRenderer(), return_com=True)

    assert opened == ["pop_subcomp"]
    assert qt_dialogs.messages == []


@pytest.mark.parametrize("answer", ["Cancel", "", "Yes"])
@pytest.mark.parametrize("both_flagged", [False, True])
def test_flagged_group_asks_once(epochs, monkeypatch, answer, both_flagged):
    group = [copy.deepcopy(epochs), copy.deepcopy(epochs)]
    for item in group:
        item["reject"]["gcompreject"] = np.zeros(32, dtype=bool)
    group[0]["reject"]["gcompreject"][1] = both_flagged
    group[1]["reject"]["gcompreject"][0] = True

    module = importlib.import_module("eegprep.functions.popfunc.pop_subcomp")
    questions = []

    def question(*args):
        questions.append(args)
        return answer

    def unexpected_dialog(*args, **kwargs):
        pytest.fail("A flagged group should not open the component list")

    monkeypatch.setattr(module, "questdlg2", question)
    monkeypatch.setattr(module, "inputgui", unexpected_dialog)
    out, com = pop_subcomp(group, return_com=True)

    assert questions == [
        (
            "Components flagged for rejection detected in some datasets.\n"
            "Do you want to remove these components?\n\n"
            "Note: we recommend removing components in STUDY instead\n"
            "(in the STUDY channel pre-computing interface, select\n"
            '"Remove ICA artifactual components pre-tagged in each dataset")',
            "Remove components from data",
            "Cancel",
            "Yes",
            "Cancel",
        )
    ]
    if answer != "Yes":
        assert out is group
        assert com == ""
        return

    assert com == "EEG = pop_subcomp(EEG, [], 0, 0);"
    assert [item["icaweights"].shape[0] for item in out] == [31 if both_flagged else 32, 31]
    for original, result in zip(group, out, strict=True):
        expected = pop_subcomp(original, [], gui=False)
        for field in ("data", "icaweights"):
            np.testing.assert_array_equal(result[field], expected[field])


class PopSubcompGuiTests(unittest.TestCase):
    def test_dialog_spec_defaults_to_flagged_components(self):
        spec = pop_subcomp_dialog_spec(_eeg())
        controls = controls_by_tag(spec)

        self.assertEqual(spec.title, "Remove components from data -- pop_subcomp()")
        self.assertEqual(spec.function_name, "pop_subcomp")
        self.assertEqual(spec.eeglab_source, "functions/popfunc/pop_subcomp.m")
        self.assertEqual(controls["remove"].value, "2")
        self.assertEqual(controls["retain"].value, "")

    def test_gui_result_removes_components_and_returns_replayable_history(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {"remove": "1 3", "retain": ""}

        out, com = pop_subcomp(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(out["data"].shape, (3, 8))
        self.assertEqual(out["icaweights"].shape, (1, 3))
        self.assertEqual(out["icawinv"].shape, (3, 1))
        self.assertEqual(out["icaact"].size, 0)
        self.assertEqual(out["specicaact"].size, 0)
        self.assertEqual(out["specdata"].size, 0)
        self.assertEqual(out["reject"], {})
        self.assertEqual(out["etc"]["ic_classification"]["ICLabel"]["classifications"].shape, (1, 7))
        self.assertEqual(
            _console_python_command(com), "EEG = pop_subcomp(EEG, components=[1, 3], plotag=0, keepcomp=0)"
        )

    def test_keep_components_removes_the_complement(self):
        out, com = pop_subcomp(_eeg(), [2], keepcomp=1, return_com=True)

        self.assertEqual(out["icaweights"].shape, (1, 3))
        np.testing.assert_array_equal(out["icaweights"], np.eye(3)[1:2])
        self.assertEqual(_console_python_command(com), "EEG = pop_subcomp(EEG, components=[2], plotag=0, keepcomp=1)")

    def test_component_removal_projects_cached_single_activations(self):
        eeg = _eeg()
        eeg["data"] = np.arange(24, dtype=np.float64).reshape(3, 8)
        eeg["icaact"] = np.array(
            [
                [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
                [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.25],
            ],
            dtype=np.float32,
        )
        eeg["icawinv"] = np.eye(3, dtype=np.float64)

        out = pop_subcomp(eeg, [2])

        kept = eeg["icaact"][[0, 2]]
        expected = np.asfortranarray(np.eye(3, dtype=np.float32)[:, [0, 2]]) @ np.asfortranarray(kept)
        np.testing.assert_array_equal(out["data"], expected.astype(np.float64))

    def test_component_removal_preserves_eeglab_icawinv_columns(self):
        eeg = _eeg()
        eeg["icawinv"] = np.arange(9, dtype=float).reshape(3, 3)

        out = pop_subcomp(eeg, [1, 3])

        np.testing.assert_array_equal(out["icawinv"], eeg["icawinv"][:, 1:2])

    def test_component_removal_trims_dipfit_model_like_eeglab(self):
        eeg = _eeg()
        eeg["dipfit"] = {
            "model": [
                {"component": 1, "rv": 0.1},
                {"component": 2, "rv": 0.2},
                {"component": 3, "rv": 0.3},
            ]
        }

        out = pop_subcomp(eeg, [1, 3])

        self.assertEqual(out["dipfit"]["model"], [{"component": 2, "rv": 0.2}])


if __name__ == "__main__":
    unittest.main()
