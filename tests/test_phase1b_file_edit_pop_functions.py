from __future__ import annotations

import ast
import logging
import os
from copy import deepcopy
from importlib.resources import files
from pathlib import Path
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pytest

from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.storage import OffloadedData, eeg_data_shape
from eegprep.functions.guifunc.file_dialogs import native_file_dialog_override
from eegprep.functions.guifunc.select_multiple_datasets import select_multiple_datasets
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc.pop_chanedit import pop_chanedit, pop_chanedit_dialog_spec
from eegprep.functions.popfunc.pop_copyset import pop_copyset
from eegprep.functions.popfunc.pop_editeventfield import pop_editeventfield
from eegprep.functions.popfunc.pop_editeventvals import pop_editeventvals
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_mergeset import pop_mergeset
from eegprep.functions.popfunc.pop_readlocs import pop_readlocs
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_rmdat import pop_rmdat, pop_rmdat_dialog_spec
from eegprep.functions.popfunc.pop_selectevent import pop_selectevent, pop_selectevent_dialog_spec
from tests.eeglab_tests import assert_matlab_equal, eeglab_test
from tests.eeglab_tests.assertions import assert_matlab_struct_near, matlab_field_concat
from tests.eeglab_tests.backend import call_matlab, skip_without_matlab_plugin
from tests.fixtures import SAMPLE_DATASET_PATH, matlab_engine_available, opened_dialog_values


@pytest.mark.parametrize("filename", ["eeglab_data.set", "eeglab_data_epochs_ica.set"])
def test_tutorial_event_selection_descriptions(filename):
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name(filename)))

    spec = pop_selectevent_dialog_spec(eeg)

    buttons = [control for control in spec.controls if control.style == "pushbutton"]
    labels = [control.string for control in buttons]
    messages = [control.callback.params.get("message", "") for control in buttons if control.callback is not None]
    # pop_selectevent.m labels each field button with the first stored row of its description
    assert "Event type                   " in labels
    assert "Stimulus position" + " " * 46 in labels
    assert "Event type\nHere, either 'square' or 'rt'" in messages
    assert "Stimulus position\n(Here, either position 1 or 2, both in the left hemifield)." in messages
    latency_index = next(index for index, control in enumerate(spec.controls) if control.string.startswith("latency ("))
    assert spec.controls[latency_index + 1].callback.params["message"] == (
        "Event latency\nin the continuous data (seconds)."
    )
    assert not any("array(" in text for text in messages)


def _reference_selection_eeg(eeglab_backend):
    eeg = eeglab_backend("eeg_emptyset")
    eeg.update(
        setname="selection regression",
        nbchan=1.0,
        srate=1000.0,
        pnts=10.0,
        trials=4.0,
        xmin=0.0,
        xmax=0.009,
        data=np.arange(1, 41, dtype=np.float32).reshape((1, 10, 4), order="F"),
    )
    events = []
    for trial in range(1, 5):
        event_type = "target" if trial % 2 else "other"
        events.extend(
            [
                (event_type, float((trial - 1) * 10 + 3), float(trial)),
                ("distractor", float((trial - 1) * 10 + 7), float(trial)),
            ]
        )
    eeg["event"] = np.array([events], dtype=[("type", object), ("latency", object), ("epoch", object)])
    return eeglab_backend("eeg_checkset", eeg, "eventconsistency")


def _reference_dataset_row(*datasets):
    fields = list(datasets[0])
    return np.array(
        [[tuple(eeg[field] for field in fields) for eeg in datasets]], dtype=[(field, object) for field in fields]
    )


@eeglab_test("regression_tests/t_pop_selectevent.m", "testRetainsMatchingEpochs")
def test_reference_selectevent_retains_matching_epochs(eeglab_backend):
    eeg = _reference_selection_eeg(eeglab_backend)
    selected = eeglab_backend("pop_selectevent", eeg, "type", "target", "deleteepochs", "on")
    np.testing.assert_array_equal(selected["trials"], np.array([[2.0]]), strict=True)
    np.testing.assert_array_equal(selected["data"], eeg["data"][:, :, [0, 2]], strict=True)
    assert selected["event"].size == 4
    np.testing.assert_array_equal(
        matlab_field_concat(selected["event"], "epoch"), np.array([[1.0, 1.0, 2.0, 2.0]]), strict=True
    )


@eeglab_test("regression_tests/t_pop_selectevent.m", "testEmptySelectionErrorsByDefault")
def test_reference_selectevent_empty_selection_error(eeglab_backend, request):
    args = (_reference_selection_eeg(eeglab_backend), "type", "absent", "deleteepochs", "on")
    if request.config.getoption("--eeglab-backend") == "matlab":
        raised, identifier = eeglab_backend("eegprep_test_error_identifier", "pop_selectevent", *args, nargout=2)
        assert raised.item()
        assert np.asarray(identifier).size == 0
    else:
        # The source requires an error with MATLAB identifier ''. Python has no
        # identifier analogue, and the source specifies no Python exception type.
        with pytest.raises(Exception):
            eeglab_backend("pop_selectevent", *args)


@eeglab_test("regression_tests/t_pop_selectevent.m", "testEmptySelectionAllowed")
def test_reference_selectevent_empty_selection_allowed(eeglab_backend):
    selected = eeglab_backend(
        "pop_selectevent",
        _reference_selection_eeg(eeglab_backend),
        "type",
        "absent",
        "deleteepochs",
        "on",
        "erroronempty",
        "off",
    )
    assert selected["data"].size == 0
    assert selected["event"].size == 0


@eeglab_test("regression_tests/t_pop_selectevent.m", "testInverseEpochSelection")
def test_reference_selectevent_inverse_epochs(eeglab_backend):
    eeg = _reference_selection_eeg(eeglab_backend)
    selected = eeglab_backend("pop_selectevent", eeg, "type", "target", "deleteepochs", "on", "invertepochs", "on")
    np.testing.assert_array_equal(selected["data"], eeg["data"][:, :, [1, 3]], strict=True)
    np.testing.assert_array_equal(selected["trials"], np.array([[2.0]]), strict=True)


@eeglab_test("regression_tests/t_pop_selectevent.m", "testDeleteUnselectedEvents")
def test_reference_selectevent_delete_unselected_events(eeglab_backend):
    selected = eeglab_backend(
        "pop_selectevent",
        _reference_selection_eeg(eeglab_backend),
        "type",
        "target",
        "deleteepochs",
        "on",
        "deleteevents",
        "on",
    )
    assert_matlab_equal(
        selected["event"]["type"].reshape((1, -1), order="F"), np.array([["target", "target"]], dtype=object)
    )
    np.testing.assert_array_equal(matlab_field_concat(selected["event"], "epoch"), np.array([[1.0, 2.0]]), strict=True)


@eeglab_test("regression_tests/t_pop_selectevent.m", "testKeepEpochsWhenDeletingOnlyEvents")
def test_reference_selectevent_keep_epochs_delete_events(eeglab_backend):
    eeg = _reference_selection_eeg(eeglab_backend)
    selected = eeglab_backend("pop_selectevent", eeg, "type", "target", "deleteepochs", "off", "deleteevents", "on")
    np.testing.assert_array_equal(selected["data"], eeg["data"], strict=True)
    assert selected["event"].size == 2


@eeglab_test("regression_tests/t_pop_selectevent.m", "testExplicitErrorOptionWithNonemptySelection")
def test_reference_selectevent_explicit_error_nonempty_selection(eeglab_backend):
    eeg = _reference_selection_eeg(eeglab_backend)
    selected = eeglab_backend("pop_selectevent", eeg, "type", "target", "deleteepochs", "on", "erroronempty", "on")
    np.testing.assert_array_equal(selected["data"], eeg["data"][:, :, [0, 2]], strict=True)


@eeglab_test("regression_tests/t_pop_selectevent.m", "testDatasetArray")
def test_reference_selectevent_dataset_array(eeglab_backend):
    eeg = _reference_selection_eeg(eeglab_backend)
    selected = eeglab_backend(
        "pop_selectevent", _reference_dataset_row(eeg, eeg), "type", "target", "deleteepochs", "on"
    )
    assert selected.size == 2
    np.testing.assert_array_equal(matlab_field_concat(selected, "trials"), np.array([[2.0, 2.0]]), strict=True)
    np.testing.assert_array_equal(selected["data"].ravel(order="F")[0], eeg["data"][:, :, [0, 2]], strict=True)
    np.testing.assert_array_equal(selected["data"].ravel(order="F")[1], eeg["data"][:, :, [0, 2]], strict=True)


@eeglab_test("unittesting_popfunc/pop_copyset/popfunc_pop_copyset_wrapperTest.m", "test_test_pop_copyset")
def test_reference_copyset_recorded_dataset_calls(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"))
    alleeg, _, _ = eeglab_backend("pop_copyset", _reference_dataset_row(eeg, eeg), 1.0, 2.0, nargout=3)
    eeglab_backend("pop_copyset", alleeg, 1.0, 1.0, nargout=3)


@eeglab_test("unittesting_popfunc/pop_copyset/popfunc_pop_copyset_wrapperTest.m", "test_pass_set_out")
def test_reference_copyset_original_set_out(eeglab_backend, eeglab_suite_root):
    directory = eeglab_suite_root / "unittesting_popfunc/pop_copyset"
    first = eeglab_backend("pop_loadset", str(directory / "test.set"), "")
    second = eeglab_backend("pop_loadset", str(directory / "test_2.set"), "")
    alleeg, eeg, current, _ = eeglab_backend("pop_copyset", _reference_dataset_row(first, second), 2.0, 1.0, nargout=4)
    for index in range(alleeg.size):
        position = np.unravel_index(index, alleeg.shape, order="F")
        alleeg["history"][position] = ""
        alleeg["saved"][position] = ""
    eeg["history"] = eeg["saved"] = ""
    first = {field: alleeg[field].ravel(order="F")[0] for field in alleeg.dtype.names}
    second = {field: alleeg[field].ravel(order="F")[1] for field in alleeg.dtype.names}
    assert_matlab_struct_near(second, first)
    selected = {field: alleeg[field].ravel(order="F")[int(current.item()) - 1] for field in alleeg.dtype.names}
    assert_matlab_struct_near(selected, eeg)
    assert current.item() == 1


def eeglab_reference_available() -> bool:
    repo_root = Path(__file__).resolve().parents[1]
    candidates = []
    if os.environ.get("EEGPREP_EEGLAB_ROOT"):
        candidates.append(Path(os.environ["EEGPREP_EEGLAB_ROOT"]).expanduser())
    candidates.append(repo_root / "src" / "eegprep" / "eeglab")
    return any(
        (candidate / "functions" / "popfunc" / "pop_selectevent.m").exists()
        and (candidate / "functions" / "popfunc" / "pop_mergeset.m").exists()
        and (candidate / "plugins" / "clean_rawdata" / "private").is_dir()
        for candidate in candidates
    )


def _eeg(setname: str = "demo") -> dict:
    return {
        "setname": setname,
        "filename": "",
        "filepath": "",
        "subject": "",
        "condition": "",
        "group": "",
        "session": "",
        "comments": "",
        "data": np.arange(200, dtype=np.float64).reshape(2, 100),
        "nbchan": 2,
        "pnts": 100,
        "trials": 1,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": 0.99,
        "times": np.arange(100, dtype=float),
        "ref": "common",
        "chanlocs": [
            {"labels": "Cz", "theta": 0.0, "radius": 0.25, "X": 0.0, "Y": 1.0, "Z": 0.0},
            {"labels": "Pz", "theta": 180.0, "radius": 0.30, "X": 0.0, "Y": -1.0, "Z": 0.0},
        ],
        "urchanlocs": [],
        "chaninfo": {},
        "event": [
            {"type": "stim", "latency": 10.0, "duration": 0.0, "urevent": 0},
            {"type": "resp", "latency": 50.0, "duration": 0.0, "urevent": 1},
        ],
        "urevent": [
            {"type": "stim", "latency": 10.0, "duration": 0.0},
            {"type": "resp", "latency": 50.0, "duration": 0.0},
        ],
        "epoch": [],
        "eventdescription": {},
        "reject": {},
        "stats": {},
        "specdata": {},
        "specicaact": {},
        "icaweights": np.array([]),
        "icasphere": np.array([]),
        "icawinv": np.array([]),
        "icaact": np.array([]),
        "icachansind": np.array([], dtype=int),
        "history": "",
        "saved": "no",
    }


def _assert_python_echo_is_parseable(command: str) -> None:
    ast.parse(_console_python_command(command))


def test_pop_editeventfield_updates_urevent_pointed_to_by_loaded_event():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    values = [f"tag{index}" for index in range(len(eeg["event"]))]

    out = pop_editeventfield(eeg, "tag", values)

    for event in out["event"]:
        assert out["urevent"][event["urevent"]]["tag"] == event["tag"]


def test_pop_editeventvals_append_continues_zero_based_urevent_numbering():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    n_events = len(eeg["event"])
    n_urevents = len(eeg["urevent"])

    # Value list follows the dataset's field order: type, position, latency.
    out = pop_editeventvals(eeg, "append", [n_events, "new", 2, 100.0])

    assert len(out["event"]) == n_events + 1
    new_event = next(event for event in out["event"] if event["type"] == "new")
    assert new_event["urevent"] == n_urevents
    assert len(out["urevent"]) == n_urevents + 1
    assert out["urevent"][new_event["urevent"]]["type"] == "new"


def test_pop_editeventvals_insert_preserves_existing_urevent_links():
    eeg = _eeg()
    eeg["event"][0]["urevent"] = 1
    eeg["event"][1]["urevent"] = 0
    eeg["urevent"] = [
        {"type": "resp", "latency": 50.0, "duration": 0.0},
        {"type": "stim", "latency": 10.0, "duration": 0.0},
    ]

    inserted = pop_editeventvals(eeg, "insert", [2, "new", 25.0, 0.0, 99])

    assert [event["urevent"] for event in inserted["event"]] == [1, 2, 0]
    assert [event["type"] for event in inserted["urevent"]] == ["resp", "stim", "new"]


def test_pop_selectevent_matches_nonnumeric_event_types_without_selecting_every_string():
    eeg = _eeg()
    eeg["event"][0]["type"] = "target"

    out, selected = pop_selectevent(eeg, "type", "target", "deleteevents", "on")

    assert selected == [1]
    assert [event["type"] for event in out["event"]] == ["target"]


@pytest.mark.usefixtures("double_precision")
@pytest.mark.parametrize("criterion", [255, "255", ["255"], "255.0"])
def test_numeric_event_selection_records_numeric_history(criterion):
    eeg = _eeg()
    eeg["event"][0]["type"] = 255.0
    eeg["event"][1]["type"] = 254.0

    out, command = pop_selectevent(eeg, type=criterion, deleteevents="on", return_com=True)

    assert [event["type"] for event in out["event"]] == [255.0]
    assert "'255'" not in command and "'255.0'" not in command
    namespace = {"EEG": eeg, "pop_selectevent": lambda *args, **kwargs: pop_selectevent(*args, **kwargs)[0]}
    exec(_console_python_command(command), namespace)
    assert [event["type"] for event in namespace["EEG"]["event"]] == [255.0]
    np.testing.assert_array_equal(out["data"], eeg["data"])
    assert out["data"].dtype == eeg["data"].dtype


@pytest.mark.parametrize("with_boundary", [False, True])
def test_pop_selectevent_warns_when_no_events_match(with_boundary):
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    if with_boundary:
        eeg["event"] = [*eeg["event"], {"type": "boundary", "latency": 100.5, "duration": 10}]

    with pytest.warns(UserWarning, match="pop_selectevent: no events matched.*Check event type"):
        out, selected = pop_selectevent(eeg, type="absent", deleteevents="on")

    assert len(out["event"]) == int(with_boundary)
    assert len(selected) == int(with_boundary)
    np.testing.assert_array_equal(out["data"], eeg["data"])


def test_numeric_looking_string_event_types_keep_text_history():
    eeg = _eeg()
    eeg["event"][0]["type"] = "255"
    eeg["event"][1]["type"] = "254"

    out, command = pop_selectevent(eeg, type="255", deleteevents="on", return_com=True)

    assert [event["type"] for event in out["event"]] == ["255"]
    assert "'type', '255'" in command


def test_pop_selectevent_renames_selected_types_and_keeps_old_type_field():
    out, command = pop_selectevent(
        _eeg(),
        "type",
        "stim",
        "renametype",
        "target",
        "oldtypefield",
        "oldtype",
        return_com=True,
    )

    assert out["event"][0]["type"] == "target"
    assert out["event"][0]["oldtype"] == "stim"
    assert out["event"][1]["type"] == "resp"
    _assert_python_echo_is_parseable(command)


def test_pop_selectevent_renames_events_before_epoched_trial_selection():
    eeg = _eeg()
    eeg["data"] = eeg["data"].reshape(2, 50, 2)
    eeg["pnts"] = 50
    eeg["trials"] = 2
    eeg["times"] = np.arange(50, dtype=float)
    eeg["event"] = [
        {"type": "stim", "latency": 10.0, "duration": 0.0, "urevent": 0, "epoch": 1},
        {"type": "resp", "latency": 60.0, "duration": 0.0, "urevent": 1, "epoch": 2},
    ]

    out, selected = pop_selectevent(
        eeg,
        "type",
        "stim",
        "renametype",
        "target",
        "deleteepochs",
        "on",
        "deleteevents",
        "off",
    )

    assert selected == [1]
    assert out["trials"] == 1
    assert any(event["type"] == "target" for event in out["event"])


@pytest.mark.modal_dialogs
@pytest.mark.parametrize(("answer", "trials", "events"), [("Ok", 38, 76), ("Cancel", 80, 157), ("", 80, 157)])
def test_pop_selectevent_confirmation_offers_cancel_and_ok(epochs, answer, trials, events):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QLabel, QPushButton

    class TypedRenderer:
        def run(self, spec, initial_values=None):
            return {"type": "rt", "position": "1", "deleteepochs": True}

    QApplication.instance() or QApplication([])
    seen = {}

    def drive() -> None:
        dialog = QApplication.activeModalWidget()
        if dialog is None:
            QTimer.singleShot(20, drive)
            return
        buttons = dialog.findChildren(QPushButton)
        seen["title"] = dialog.windowTitle()
        seen["prompt"] = dialog.findChild(QLabel, "questdlg2_prompt").text()
        seen["labels"] = [button.text() for button in buttons]
        seen["default"] = [button.text() for button in buttons if button.isDefault()]
        chosen = next((button for button in buttons if button.text() == answer), None)
        # an empty answer closes the window without choosing
        if chosen is None:
            dialog.reject()
        else:
            chosen.click()

    QTimer.singleShot(20, drive)
    out, command = pop_selectevent(deepcopy(epochs), gui=True, renderer=TypedRenderer(), return_com=True)

    # pop_selectevent.m L533: questdlg2(..., 'Cancel', 'Ok', 'Ok')
    assert seen == {
        "title": "Confirmation",
        "prompt": "Warning: keep 38 epochs (delete 42 unreferenced epochs)",
        "labels": ["Cancel", "Ok"],
        "default": ["Ok"],
    }
    assert (out["trials"], len(out["event"])) == (trials, events)
    assert bool(command) == (answer == "Ok")


def test_pop_selectevent_keeps_boundary99_when_deleting_continuous_events():
    eeg = _eeg()
    eeg["event"].insert(1, {"type": -99, "latency": 25.0, "duration": 0.0, "urevent": 2})
    eeg["urevent"].append({"type": -99, "latency": 25.0, "duration": 0.0})
    old = EEG_OPTIONS["option_boundary99"]
    EEG_OPTIONS["option_boundary99"] = 1
    try:
        out, selected = pop_selectevent(eeg, "type", "stim", "deleteevents", "on")
    finally:
        EEG_OPTIONS["option_boundary99"] = old

    assert selected == [1, 2]
    assert [event["type"] for event in out["event"]] == ["stim", "-99"]


def test_pop_rmdat_time_limits_sit_directly_below_event_types(qt_dialogs):
    widgets = qt_dialogs.build(pop_rmdat_dialog_spec(_eeg()))
    events, limits = widgets["events"], widgets["timelims"]
    dialog = events.window()
    dialog.show()
    qt_dialogs.qt.QtWidgets.QApplication.processEvents()
    gap = limits.mapTo(dialog, limits.rect().topLeft()).y() - events.mapTo(dialog, events.rect().bottomLeft()).y() - 1
    assert 0 <= gap <= events.height() // 2


def test_pop_rmdat_removes_or_keeps_continuous_windows_around_events():
    eeg = _eeg()

    removed, command = pop_rmdat(eeg, ["stim"], [-0.01, 0.01], 1, return_com=True)
    kept = pop_rmdat(eeg, ["stim"], [-0.01, 0.01], 0)

    assert removed["pnts"] < eeg["pnts"]
    assert kept["pnts"] < eeg["pnts"]
    assert kept["pnts"] < removed["pnts"]
    _assert_python_echo_is_parseable(command)


def test_pop_rmdat_uses_numeric_boundary99_to_limit_windows():
    eeg = _eeg()
    eeg["event"].insert(1, {"type": -99, "latency": 15.0, "duration": 0.0, "urevent": 2})
    old = EEG_OPTIONS["option_boundary99"]
    try:
        EEG_OPTIONS["option_boundary99"] = 1
        limited = pop_rmdat(eeg, ["stim"], [-0.05, 0.1], 1)
        EEG_OPTIONS["option_boundary99"] = 0
        unlimited = pop_rmdat(eeg, ["stim"], [-0.05, 0.1], 1)
    finally:
        EEG_OPTIONS["option_boundary99"] = old

    assert limited["pnts"] > unlimited["pnts"]


def test_pop_rmdat_matches_sorted_event_behavior_when_events_are_unsorted():
    unsorted_eeg = _eeg()
    unsorted_eeg["event"] = [
        {"type": "stim", "latency": 50.0, "duration": 0.0, "urevent": 1},
        {"type": "stim", "latency": 10.0, "duration": 0.0, "urevent": 0},
    ]
    sorted_eeg = deepcopy(unsorted_eeg)
    sorted_eeg["event"] = list(reversed(unsorted_eeg["event"]))

    unsorted_out = pop_rmdat(unsorted_eeg, ["stim"], [-0.01, 0.01], 1)
    sorted_out = pop_rmdat(sorted_eeg, ["stim"], [-0.01, 0.01], 1)

    assert unsorted_out["pnts"] == sorted_out["pnts"]
    assert np.array_equal(unsorted_out["data"], sorted_out["data"])


def test_pop_chanedit_changes_fields_converts_coordinates_and_round_trips_files(tmp_path):
    eeg = _eeg()
    loc_file = tmp_path / "locs.ced"

    out, command = pop_chanedit(
        eeg,
        "changefield",
        [1, "labels", "Fz"],
        "convert",
        "cart2all",
        "save",
        loc_file,
        return_com=True,
    )

    assert out["chanlocs"][0]["labels"] == "Fz"
    assert out["chanlocs"][0]["sph_radius"] == pytest.approx(1.0)
    assert loc_file.exists()
    _assert_python_echo_is_parseable(command)

    loaded = pop_chanedit(eeg, "load", loc_file)
    assert loaded["chanlocs"][0]["labels"] == "Fz"


@pytest.mark.parametrize("lookup", [False, True])
def test_pop_chanedit_load_separates_sfp_fiducials_from_data_channels(tmp_path, lookup):
    eeg = _eeg()
    loc_file = tmp_path / "fiducials.sfp"
    loc_file.write_text("FidNz 0 1 0\nFidT9 -1 0 0\nFidT10 1 0 0\nCz 0 0 1\nPz 0 -1 0\n")
    options = ["load", loc_file]
    if lookup:
        options.extend(["lookup", loc_file])

    loaded = pop_chanedit(eeg, *options)

    assert loaded["nbchan"] == eeg["nbchan"] == 2
    assert [loc["labels"] for loc in loaded["chanlocs"]] == ["Cz", "Pz"]
    assert len(loaded["chaninfo"]["nodatchans"]) == 3
    assert [loc["labels"] for loc in loaded["chaninfo"]["nodatchans"]] == ["FidNz", "FidT9", "FidT10"]
    np.testing.assert_array_equal(loaded["data"], eeg["data"])


def test_pop_chanedit_list_load_separates_fiducials_into_chaninfo():
    sfp = files("eegprep") / "resources/montages/egi-gsn-hydrocell-32.sfp"

    locs, chaninfo, urchans, command = pop_chanedit([], "load", sfp, return_com=True)

    assert len(locs) == 33
    assert locs[0]["labels"] == "E1"
    assert [loc["labels"] for loc in chaninfo["nodatchans"]] == ["FidNz", "FidT9", "FidT10"]
    assert urchans == []
    assert "'load'" in command
    assert pop_chanedit([], "load", sfp) == (locs, chaninfo, urchans)


def test_pop_chanedit_list_nosedir_keeps_coordinates():
    chans = [{"labels": "Fz", "type": "EEG", "X": 80, "Y": 10, "Z": 50}]

    locs, chaninfo, _ = pop_chanedit(chans, "nosedir", "+Y")

    assert (locs[0]["X"], locs[0]["Y"], locs[0]["Z"]) == (80, 10, 50)
    assert chaninfo["nosedir"] == "+Y"


@pytest.mark.parametrize("option, value", [("changefield", [1, "type", "FID"]), ("settype", [1, "FID"])])
def test_pop_chanedit_list_type_edit_keeps_data_channels(option, value):
    chans = [{"labels": label, "type": "EEG"} for label in ("Fz", "Cz", "Oz")]

    locs, chaninfo, _ = pop_chanedit(chans, option, value)

    assert [loc["labels"] for loc in locs] == ["Fz", "Cz", "Oz"]
    assert locs[0]["type"] == "FID"
    assert chaninfo["nodatchans"] == []


def test_pop_chanedit_list_load_distinguishes_type_and_datachan_edits():
    sfp = files("eegprep") / "resources/montages/egi-gsn-hydrocell-32.sfp"

    locs, chaninfo, _ = pop_chanedit([], "load", sfp, "settype", [4, "FID"])

    assert len(locs) == 33
    assert (locs[0]["labels"], locs[0]["type"]) == ("E1", "FID")
    assert len(chaninfo["nodatchans"]) == 3

    locs, chaninfo, _ = pop_chanedit([], "load", sfp, "changefield", [4, "datachan", 0])

    assert len(locs) == 32
    assert [loc["labels"] for loc in chaninfo["nodatchans"]] == ["FidNz", "FidT9", "FidT10", "E1"]


def test_pop_chanedit_list_gui_cancel_returns_tuple():
    class CancelRenderer:
        def run(self, spec, initial_values=None):
            return None

    chans = [{"labels": "Cz"}]
    assert pop_chanedit(chans, gui=True, renderer=CancelRenderer()) == (chans, {}, [])
    assert pop_chanedit(chans, gui=True, renderer=CancelRenderer(), return_com=True) == (chans, {}, [], "")


@pytest.mark.parametrize("location_type", [" FiD ", " iGnOrE "])
def test_pop_chanedit_classifies_location_types_unless_datachan_is_explicit(location_type):
    eeg = _eeg()
    eeg["chanlocs"][0].update(type=location_type, datachan=1)
    eeg["chanlocs"].extend(
        [
            {"labels": "Landmark", "type": location_type},
            {"labels": "Reference", "type": "EEG", "datachan": 0},
        ]
    )

    edited = pop_chanedit(eeg, changefield=[1, "labels", "X"])

    assert edited["nbchan"] == 2
    assert [loc["labels"] for loc in edited["chanlocs"]] == ["X", "Pz"]
    assert [loc["labels"] for loc in edited["chaninfo"]["nodatchans"]] == ["Landmark", "Reference"]
    np.testing.assert_array_equal(edited["data"], eeg["data"])


def test_pop_chanedit_protects_reference_and_backup_index_in_gui():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data_epochs_ica.set")))
    assert eeg["chanlocs"][0]["urchan"] == 0

    edited = pop_chanedit(eeg, changefield=[1, "urchan", 7])

    # EEGLAB's window and its changefield command count urchan from 1; memory counts from 0
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    renderer = QtDialogRenderer()
    _app, dialog, widgets = renderer.build_dialog(pop_chanedit_dialog_spec(eeg))
    try:
        for field in ("field_urchan", "field_ref"):
            assert widgets[field].inherits("QLabel")
        dialog.show()
        _app.processEvents()
        assert widgets["field_ref"].y() == widgets["button_set_reference"].y()
        assert widgets["field_urchan"].text() == ""
        widgets["next1"].click()
        assert widgets["field_urchan"].text() == "2"
        widgets["back1"].click()
        assert widgets["field_urchan"].text() == "1"
    finally:
        dialog.close()
    assert edited["chanlocs"][0]["urchan"] == 6


@pytest.mark.parametrize("button", ["plot2d", "plot3d"])
def test_pop_chanedit_plot_buttons_show_a_figure_above_the_modal_editor(qt_dialogs, close_figures, button):
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data.set")))
    backend = plt.get_backend()
    plt.switch_backend("qtagg")
    _app, dialog, widgets = qt_dialogs.qt.QtDialogRenderer().build_dialog(pop_chanedit_dialog_spec(eeg))
    try:
        dialog.setWindowModality(qt_dialogs.qt.QtCore.Qt.WindowModality.ApplicationModal)
        dialog.show()
        widgets[button].click()
        window = plt.gcf().canvas.manager.window
        assert qt_dialogs.messages == []
        assert window.isVisible()
        assert window.parent() is dialog
    finally:
        dialog.close()
        plt.close("all")
        plt.switch_backend(backend)


def test_pop_chanedit_does_not_invent_a_missing_spherical_radius():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name("eeglab_data.set")))
    assert not np.size(eeg["chanlocs"][0]["sph_radius"])
    assert controls_by_tag(pop_chanedit_dialog_spec(eeg))["field_sph_radius"].value == ""


def test_pop_chanedit_lookup_keeps_urchan_zero_based(tmp_path):
    eeg = _eeg()
    eeg["urchanlocs"] = deepcopy(eeg["chanlocs"])
    loc_file = tmp_path / "locs.sfp"
    loc_file.write_text("Cz 0 0 1\nPz 0 -1 0\n")

    looked_up = pop_chanedit(eeg, "lookup", loc_file)

    assert [loc["urchan"] for loc in looked_up["chanlocs"]] == [0, 1]
    assert controls_by_tag(pop_chanedit_dialog_spec(looked_up))["field_urchan"].value == ""


def test_pop_chanedit_applies_same_edit_to_selected_datasets():
    first = _eeg("first")
    second = _eeg("second")

    outputs, command = pop_chanedit([first, second], "changefield", [1, "type", "EEG"], return_com=True)

    assert [output["chanlocs"][0]["type"] for output in outputs] == ["EEG", "EEG"]
    _assert_python_echo_is_parseable(command)


@pytest.mark.parametrize("gui", [False, True])
def test_pop_chanedit_preserves_removed_reference_as_nondata_location(gui):
    eeg = _eeg()
    eeg["data"] = np.arange(500, dtype=float).reshape(5, 100)
    eeg["nbchan"] = 5
    eeg["chanlocs"] = [{**eeg["chanlocs"][0], "labels": f"Ch{index}"} for index in range(1, 6)]
    referenced = pop_reref(eeg, 5)

    class Renderer:
        def run(self, spec, initial_values=None):
            controls = controls_by_tag(spec)
            displays = controls["next1"].callback.params["field_displays"]
            assert displays[-1]["field_labels"] == "Ch5"
            assert displays[-1]["field_datachan"] is False
            result = {tag: control.value for tag, control in controls.items()}
            result["field_labels"] = "X"
            return result

    if gui:
        edited = pop_chanedit(referenced, gui=True, renderer=Renderer())
    else:
        edited = pop_chanedit(referenced, changefield=[1, "labels", "X"])

    assert [loc["labels"] for loc in edited["chanlocs"]] == ["X", "Ch2", "Ch3", "Ch4"]
    assert edited["nbchan"] == 4
    np.testing.assert_array_equal(edited["data"], referenced["data"])
    assert edited["chaninfo"]["nodatchans"][0]["labels"] == "Ch5"
    assert edited["chaninfo"]["nodatchans"][0]["datachan"] == 0
    assert "datachan" not in referenced["chaninfo"]["nodatchans"][0]


def test_pop_chanedit_gui_unchanged_submission_does_not_emit_history():
    class UnchangedRenderer:
        def run(self, spec, initial_values=None):
            assert spec.function_name == "pop_chanedit"
            return opened_dialog_values(spec, initial_values)

    eeg = _eeg()

    output, command = pop_chanedit(eeg, gui=True, renderer=UnchangedRenderer(), return_com=True)

    assert output["chanlocs"][0]["labels"] == eeg["chanlocs"][0]["labels"]
    assert command == ""


def test_pop_chanedit_gui_submits_change_for_navigated_channel():
    class Renderer:
        def run(self, spec, initial_values=None):
            controls = controls_by_tag(spec)
            nav = controls["next1"].callback.params
            result = {tag: control.value for tag, control in controls.items()}
            result.update(nav["field_displays"][1])
            result["channel"] = "2"
            result["field_labels"] = "Oz"
            return result

    eeg = _eeg()

    output, command = pop_chanedit(eeg, gui=True, renderer=Renderer(), return_com=True)

    assert output["chanlocs"][0]["labels"] == "Cz"
    assert output["chanlocs"][1]["labels"] == "Oz"
    assert "'changefield', {2 'labels' 'Oz'}" in command


def test_qt_renderer_navigation_updates_channel_and_fields():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc import qt as qt_module

    if qt_module.QtCore is None or qt_module.QtWidgets is None:
        pytest.skip("PySide6 Qt libraries unavailable in this environment")
    QtDialogRenderer = qt_module.QtDialogRenderer

    eeg = _eeg()
    renderer = QtDialogRenderer()
    spec = pop_chanedit_dialog_spec(eeg)
    _app, dialog, widgets = renderer.build_dialog(spec)
    try:
        assert widgets["channel"].text() == "1"
        widgets["next1"].click()
        assert widgets["channel"].text() == "2"
        assert widgets["field_labels"].text() == "Pz"
        widgets["next10"].click()
        assert widgets["channel"].text() == str(len(eeg["chanlocs"]))
        widgets["back10"].click()
        assert widgets["channel"].text() == "1"
        assert widgets["field_labels"].text() == "Cz"
    finally:
        dialog.close()


def test_leaving_a_channel_keeps_the_edit_for_ok():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc import qt as qt_module

    if qt_module.QtCore is None or qt_module.QtWidgets is None:
        pytest.skip("PySide6 Qt libraries unavailable in this environment")
    eeg = _eeg()

    class Renderer:
        def run(self, spec, initial_values=None):
            renderer = qt_module.QtDialogRenderer()
            _app, dialog, widgets = renderer.build_dialog(spec)
            try:
                widgets["channel"].setText("2")
                widgets["channel"].editingFinished.emit()
                widgets["field_labels"].setText("Oz")
                widgets["back1"].click()
                assert widgets["channel"].text() == "1"
                assert widgets["field_labels"].text() == "Cz"
                widgets["next1"].click()
                assert widgets["channel"].text() == "2"
                assert widgets["field_labels"].text() == "Oz"
                dialog.findChild(qt_module.QtWidgets.QPushButton, "ok").click()
                return {tag: renderer._read_widget(widget) for tag, widget in widgets.items()}
            finally:
                dialog.close()

    edited, command = pop_chanedit(deepcopy(eeg), gui=True, renderer=Renderer(), return_com=True)
    assert edited["chanlocs"][0]["labels"] == "Cz"
    assert edited["chanlocs"][1]["labels"] == "Oz"
    assert "Oz" in command


def test_channel_number_enter_loads_that_channel_and_ok_does_not_copy_channel_1():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc import qt as qt_module

    if qt_module.QtCore is None or qt_module.QtWidgets is None:
        pytest.skip("PySide6 Qt libraries unavailable in this environment")
    eeg = _eeg()
    renderer = qt_module.QtDialogRenderer()
    _app, dialog, widgets = renderer.build_dialog(pop_chanedit_dialog_spec(eeg))
    try:
        widgets["channel"].setText("2")
        widgets["channel"].editingFinished.emit()
        assert widgets["channel"].text() == "2"
        assert widgets["field_labels"].text() == "Pz"
        widgets["field_labels"].setText("Oz")
        dialog.findChild(qt_module.QtWidgets.QPushButton, "ok").click()
        entered = {tag: renderer._read_widget(widget) for tag, widget in widgets.items()}
    finally:
        dialog.close()

    class Entered:
        def run(self, spec, initial_values=None):
            return entered

    edited = pop_chanedit(deepcopy(eeg), gui=True, renderer=Entered())
    assert edited["chanlocs"][0]["labels"] == "Cz"
    assert edited["chanlocs"][1]["labels"] == "Oz"

    class Clamped:
        def run(self, spec, initial_values=None):
            renderer = qt_module.QtDialogRenderer()
            _app, dialog, widgets = renderer.build_dialog(spec)
            try:
                widgets["field_labels"].setText("Oz")
                widgets["channel"].setText("999")
                dialog.findChild(qt_module.QtWidgets.QPushButton, "ok").click()
                assert widgets["channel"].text() == str(len(eeg["chanlocs"]))
                assert widgets["field_labels"].text() == eeg["chanlocs"][-1]["labels"]
                return {tag: renderer._read_widget(widget) for tag, widget in widgets.items()}
            finally:
                dialog.close()

    moved = pop_chanedit(deepcopy(eeg), gui=True, renderer=Clamped())
    assert moved["chanlocs"][0]["labels"] == "Oz"
    assert moved["chanlocs"][1]["labels"] == "Pz"


def test_pop_chanedit_gui_rejects_a_channel_number_outside_the_list():
    class Renderer:
        def run(self, spec, initial_values=None):
            result = {control.tag: control.value for control in spec.controls if control.tag}
            result["channel"] = "999"
            result["field_labels"] = "Oz"
            return result

    eeg = _eeg()
    with pytest.raises(ValueError, match=r"pop_chanedit: channel number 999 is outside 1 to"):
        pop_chanedit(deepcopy(eeg), gui=True, renderer=Renderer())
    assert eeg["chanlocs"][0]["labels"] == "Cz"


def test_pop_chanedit_reads_comma_delimited_ced_with_comments(tmp_path):
    loc_file = tmp_path / "locs.ced"
    loc_file.write_text("% exported by EEGLAB\nlabels,X,Y,Z\nFz,0,1,0\nCz,0,0,1\n", encoding="utf-8")

    loaded = pop_chanedit(_eeg(), "load", loc_file)

    assert [chan["labels"] for chan in loaded["chanlocs"]] == ["Fz", "Cz"]
    assert loaded["chanlocs"][0]["X"] == 0


def test_pop_copyset_uses_one_based_indices_and_preserves_source_order():
    first = _eeg("first")
    second = _eeg("second")

    alleeg, eeg, current_set, command = pop_copyset([first, second], 1, 3, return_com=True)

    assert len(alleeg) == 3
    assert current_set == 3
    assert alleeg[current_set - 1]["setname"] == "first"
    assert eeg["setname"] == "first"
    assert alleeg[0]["setname"] == "first"
    assert alleeg[2]["setname"] == "first"
    assert command == "[ALLEEG EEG CURRENTSET] = pop_copyset( ALLEEG, 1, 3);"
    _assert_python_echo_is_parseable(command)


def test_pop_copyset_keeps_a_struct_array_and_copies_the_selected_dataset():
    first, second = _eeg("first"), _eeg("second")
    first["etc"] = second["etc"] = {}
    first["roi"] = second["roi"] = {}
    fields = tuple(first)
    alleeg = np.array(
        [[tuple(first[field] for field in fields), tuple(second[field] for field in fields)]],
        dtype=[(field, object) for field in fields],
    )

    stored, copied, current, _command = pop_copyset(alleeg, 2.0, 1.0, return_com=True)

    assert stored.shape == (1, 2)
    assert current.item() == 1
    assert stored["setname"][0, 0] == stored["setname"][0, 1] == "second"
    np.testing.assert_array_equal(stored["data"][0, 0], second["data"])
    assert copied["setname"] == "second"
    assert stored["etc"][0, 0] == stored["roi"][0, 0] == {}


def test_pop_mergeset_continuous_offsets_events_and_inserts_boundary():
    first = _eeg("first")
    second = _eeg("second")
    second["event"][0]["latency"] = 5.0

    merged, command = pop_mergeset([first, second], [1, 2], return_com=True)

    assert merged["pnts"] == first["pnts"] + second["pnts"]
    assert any(event["type"] == "boundary" and event["latency"] == first["pnts"] + 0.5 for event in merged["event"])
    assert any(event["type"] == "stim" and event["latency"] == first["pnts"] + 5.0 for event in merged["event"])
    assert merged["icaweights"].size == 0
    _assert_python_echo_is_parseable(command)


def test_pop_mergeset_gui_uses_selected_indices_as_defaults():
    first = _eeg("first")
    second = _eeg("second")
    seen = {}

    class MergeRenderer:
        def run(self, spec, initial_values=None):
            controls = {control.tag: control.value for control in spec.controls if control.tag}
            seen["indices"] = controls["indices"]
            return controls

    merged, command = pop_mergeset([first, second], [2, 1], gui=True, renderer=MergeRenderer(), return_com=True)

    assert seen["indices"] == "2 1"
    assert merged["pnts"] == first["pnts"] + second["pnts"]
    assert command == "EEG = pop_mergeset( ALLEEG, [2 1], 0);"


def test_select_multiple_datasets_preserves_order_and_updates_session_history_contract():
    session = EEGPrepSession()
    session.store_current(_eeg("first"), new=True)
    session.store_current(_eeg("second"), new=True)

    eeg, command = select_multiple_datasets(session, [2, 1], return_com=True)

    assert [item["setname"] for item in eeg] == ["second", "first"]
    assert session.CURRENTSET == [2, 1]
    assert session.current_set_value() == [2, 1]
    assert "pop_newset" in command
    _assert_python_echo_is_parseable(command)


def test_select_multiple_datasets_gui_uses_pop_chansel_style_positions():
    session = EEGPrepSession()
    session.store_current(_eeg("first"), new=True)
    session.store_current(_eeg("second"), new=True)
    seen = {}

    def chooser(labels, **kwargs):
        seen["labels"] = labels
        seen["withindex"] = kwargs["withindex"]
        return [2, 1], "Dataset 2:second Dataset 1:first", labels

    eeg, command = select_multiple_datasets(session, gui=True, renderer=chooser, return_com=True)

    assert seen["labels"] == ["Dataset 1:first", "Dataset 2:second"]
    assert seen["withindex"] == [1, 2]
    assert [item["setname"] for item in eeg] == ["second", "first"]
    assert session.CURRENTSET == [2, 1]
    assert "retrieve', [2 1]" in command


def test_phase1b_pop_functions_accept_sample_data_eeglab_dataset():
    eeg = pop_loadset(SAMPLE_DATASET_PATH)
    edited = pop_editeventfield(eeg, "phase1bflag", "yes", "indices", [1])
    changed = pop_editeventvals(edited, "changefield", [1, "phase1bflag", "changed"])
    selected, selected_events = pop_selectevent(changed, "event", [1])
    channeled = pop_chanedit(selected, "changefield", [1, "type", "EEG"])
    copied_alleeg, copied, current_set, _command = pop_copyset([channeled], 1, 2, return_com=True)
    merged = pop_mergeset(copied_alleeg, [1, 2])

    assert changed["event"][0]["phase1bflag"] == "changed"
    assert selected_events == [1]
    assert channeled["chanlocs"][0]["type"] == "EEG"
    assert copied["setname"] == channeled["setname"]
    assert current_set == 2
    assert merged["nbchan"] == channeled["nbchan"]
    assert merged["pnts"] == channeled["pnts"] * 2


def test_phase1b_gui_cancel_paths_return_original_dataset_without_history():
    class CancelRenderer:
        def run(self, spec, initial_values=None):
            return None

    eeg = _eeg()
    for function in (pop_editeventfield, pop_editeventvals, pop_chanedit, pop_selectevent, pop_rmdat):
        result = function(deepcopy(eeg), gui=True, renderer=CancelRenderer(), return_com=True)
        assert result[1] == ""


@pytest.mark.matlab
@pytest.mark.skipif(
    not (matlab_engine_available() and eeglab_reference_available()),
    reason="MATLAB engine or EEGLAB reference not available",
)
def test_pop_mergeset_matches_eeglab_for_continuous_event_offsets():
    from eegprep.functions.adminfunc.eeglabcompat import get_eeglab

    first = _eeg("first")
    second = _eeg("second")
    second["event"][0]["latency"] = 5.0
    py_out = pop_mergeset(first, second)
    matlab_out = get_eeglab("MAT").pop_mergeset(first, second)

    assert py_out["pnts"] == matlab_out["pnts"]
    assert [event["type"] for event in py_out["event"]] == [event["type"] for event in matlab_out["event"]]
    assert np.allclose(
        [float(event["latency"]) for event in py_out["event"]],
        [float(event["latency"]) for event in matlab_out["event"]],
    )


def test_pop_mergeset_default_indices_skip_deleted_slots():
    from eegprep.functions.popfunc.pop_mergeset import _default_indices_text

    # Deleted datasets leave empty ALLEEG slots; the dialog must offer real dataset numbers.
    assert _default_indices_text([_eeg("first"), {}, _eeg("third")], None) == "1"
    assert _default_indices_text([{}, _eeg("second")], None) == "2"
    assert _default_indices_text([_eeg("only"), {}], None) == "1"


@pytest.mark.parametrize("extension", ["elc", "elp"])
def test_chanedit_standard_lookup_orientation_and_matching(tmp_path, extension):
    path = tmp_path / f"standard_1005.{extension}"
    if extension == "elc":
        path.write_text("NumberPositions 1\nUnitPosition mm\nPositions\n-29.44 83.92 -6.99\nLabels\nFp1\n")
        expected = [83.92, 29.44, -6.99]
    else:
        path.write_text("1\nEEG Fp1 -92.698 -72.074 85\n")
        expected = [
            85 * np.cos(np.deg2rad(2.698)) * np.cos(np.deg2rad(17.926)),
            85 * np.cos(np.deg2rad(2.698)) * np.sin(np.deg2rad(17.926)),
            -85 * np.sin(np.deg2rad(2.698)),
        ]
    eeg = _eeg()
    eeg["chanlocs"][0]["labels"] = "fp1"
    out = pop_chanedit(eeg, lookup=path)
    np.testing.assert_allclose([out["chanlocs"][0][axis] for axis in "XYZ"], expected, atol=1e-10)
    assert out["chaninfo"]["nosedir"] == "+X"


@pytest.mark.parametrize("alias", ["standard_1005.elc", "standard_1005.ced"])
def test_chanedit_bem_lookup_aliases_turn_the_nose_to_plus_x(alias):
    eeg = _eeg()
    eeg["chanlocs"][0]["labels"] = "FPz"
    out = pop_chanedit(eeg, lookup=alias)
    np.testing.assert_allclose([out["chanlocs"][0][axis] for axis in "XYZ"], [88.247, -0.1123, -1.713], atol=1e-10)
    assert out["chaninfo"]["nosedir"] == "+X"
    assert out["chaninfo"]["originalnosedir"] == "+Y"


def test_chanedit_bem_lookup_puts_o9_left_and_o10_right():
    def lookup_xyz(labels):
        eeg = _eeg()
        for chan, label in zip(eeg["chanlocs"], labels, strict=True):
            chan["labels"] = label
        out = pop_chanedit(eeg, lookup="standard_1005.elc")
        assert out["chaninfo"]["nosedir"] == "+X"
        return np.array([[chan[axis] for axis in "XYZ"] for chan in out["chanlocs"]])

    occipital = lookup_xyz(["O9", "O10"])
    # O9 and O10 are other names for I1 and I2 in this template (DIPFIT a16281cb).
    np.testing.assert_array_equal(occipital, lookup_xyz(["I1", "I2"]))
    # With the nose at +X, +Y is the left ear.
    assert occipital[0, 1] > 0 > occipital[1, 1]


# MATLAB R2025b, both aliases: max absolute difference 7.11e-14, max relative difference 2.35e-13.
@pytest.mark.parametrize("alias", ["standard_1005.elc", "standard_1005.ced"])
def test_matlab_chanedit_bem_lookup_matches_eeglab(eeglab_matlab_engine, alias):
    skip_without_matlab_plugin(eeglab_matlab_engine, "dipfitdefs", "DIPFIT")
    sample_path = str(SAMPLE_DATASET_PATH.with_name("eeglab_data.set"))
    matlab_eeg = call_matlab(eeglab_matlab_engine, "pop_loadset", sample_path)
    matlab_out = call_matlab(eeglab_matlab_engine, "pop_chanedit", matlab_eeg, "lookup", alias)
    python_out = pop_chanedit(pop_loadset(sample_path), lookup=alias)

    assert matlab_out["chaninfo"]["nosedir"] == python_out["chaninfo"]["nosedir"] == "+X"
    assert matlab_out["chaninfo"]["originalnosedir"] == python_out["chaninfo"]["originalnosedir"] == "+Y"
    matlab_locs = np.ravel(matlab_out["chanlocs"], order="F")
    python_locs = python_out["chanlocs"]
    assert [str(ch["labels"]) for ch in matlab_locs] == [ch["labels"] for ch in python_locs]

    fields = ("X", "Y", "Z", "theta", "radius", "sph_theta", "sph_phi", "sph_radius")
    unmatched = []
    python_values, matlab_values = [], []
    for ml, pl in zip(matlab_locs, python_locs, strict=True):
        if pl["labels"] in ("EOG1", "EOG2"):
            unmatched.append(pl["labels"])
            for field in fields:
                assert np.size(ml[field]) == 0
                assert field not in pl or np.size(pl[field]) == 0 or pl[field] == ""
        else:
            python_values.append([pl[field] for field in fields])
            matlab_values.append([np.asarray(ml[field]).item() for field in fields])
    assert sorted(unmatched) == ["EOG1", "EOG2"]
    assert len(python_values) == 30
    np.testing.assert_allclose(python_values, matlab_values, rtol=0, atol=1e-12)


def test_matlab_chanedit_empty_chanlocs_changefield_matches_eeglab(eeglab_matlab_engine):
    matlab_eeg = call_matlab(eeglab_matlab_engine, "eeg_emptyset")
    matlab_eeg["data"] = np.ones((1, 4), dtype=float)
    matlab_eeg["nbchan"] = 1.0
    matlab_eeg["pnts"] = 4.0
    matlab_eeg["trials"] = 1.0
    matlab_eeg["srate"] = 100.0
    matlab_eeg["chanlocs"] = np.empty((0, 0), dtype=float)
    change = np.empty((1, 3), dtype=object)
    change[0, :] = [1.0, "labels", "Cz"]
    matlab_out = call_matlab(eeglab_matlab_engine, "pop_chanedit", matlab_eeg, "changefield", change)
    python_eeg = dict(_eeg(), data=np.ones((1, 4)), nbchan=1, pnts=4, chanlocs=[])
    python_out = pop_chanedit(python_eeg, "changefield", [1, "labels", "Cz"])

    matlab_locs = (
        [matlab_out["chanlocs"]]
        if isinstance(matlab_out["chanlocs"], dict)
        else list(np.ravel(matlab_out["chanlocs"], order="F"))
    )
    python_locs = python_out["chanlocs"]
    assert len(matlab_locs) == len(python_locs) == 1
    assert [str(ch["labels"]) for ch in matlab_locs] == [ch["labels"] for ch in python_locs] == ["Cz"]


def test_chanedit_lookup_without_matches_preserves_locations(tmp_path):
    path = tmp_path / "unmatched.locs"
    path.write_text("1 0 0.5 Other\n")
    eeg = _eeg()
    out = pop_chanedit(eeg, lookup=path)
    for before, after in zip(eeg["chanlocs"], out["chanlocs"]):
        for field in ("labels", "X", "Y", "Z"):
            assert after[field] == before[field]


@pytest.mark.parametrize("field", ["theta", "radius", "X", "Y", "Z", "sph_theta", "sph_phi", "sph_radius"])
def test_chanedit_rejects_nonnumeric_coordinates(field):
    eeg = _eeg()
    with pytest.raises(ValueError, match=f"pop_chanedit:.*{field}.*numeric"):
        pop_chanedit(eeg, changefield=[1, field, "abc"])
    assert eeg["chanlocs"][0].get(field) != "abc"


def test_chanedit_history_uses_separate_matlab_cell_arguments():
    out, command = pop_chanedit(_eeg(), changefield=[[1, "labels", "C3x"], [2, "type", "EOG"]], return_com=True)
    assert command == "EEG = pop_chanedit(EEG, 'changefield', {1 'labels' 'C3x'}, 'changefield', {2 'type' 'EOG'});"
    assert out["chanlocs"][0]["labels"] == "C3x"
    _assert_python_echo_is_parseable(command)


def test_chanedit_all_actions_enabled_and_wired_offscreen():
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    spec = pop_chanedit_dialog_spec(_eeg())
    _app, dialog, widgets = QtDialogRenderer().build_dialog(spec)
    try:
        for control in spec.controls:
            if control.style == "pushbutton":
                assert widgets[control.tag].isEnabled(), control.string
                assert control.callback is not None, control.string
    finally:
        dialog.close()


def test_chanedit_head_radius_scales_cartesian_coordinates():
    eeg = _eeg()
    expected = np.array([[ch[axis] for axis in "XYZ"] for ch in eeg["chanlocs"]]) * 85
    out = pop_chanedit(eeg, convert="cart2all", headrad=85)
    np.testing.assert_allclose([[ch[axis] for axis in "XYZ"] for ch in out["chanlocs"]], expected, atol=1e-12)


def test_chanedit_transform_and_repeated_fields_replay_in_order():
    eeg = _eeg()
    out = pop_chanedit(
        eeg, "changefield", [1, "labels", "New"], "changefield", [2, "type", "EOG"], "transform", "TMP=X; X=-Y; Y=TMP"
    )
    assert out["chanlocs"][0]["labels"] == "New"
    assert out["chanlocs"][1]["type"] == "EOG"
    for before, after in zip(eeg["chanlocs"], out["chanlocs"]):
        assert after["X"] == -before["Y"]
        assert after["Y"] == before["X"]


_LOCATION_FIELDS = ("X", "Y", "Z", "theta", "radius", "sph_theta", "sph_phi", "sph_radius")


def _location_row(chan: dict) -> list[float]:
    values = [chan[field] for field in _LOCATION_FIELDS]
    return [np.nan if isinstance(value, str) or np.size(value) == 0 else float(value) for value in values]


# Expected rows: sample_data/eeglab_data.set, which stores no sph_radius, after the same
# pop_chanedit call in EEGLAB c5dfac635 (sccn/eeglab#1048 and #1049), MATLAB R2025b.
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        pytest.param(
            "TMP = X; X = -Y; Y = TMP",
            [0.30873815966700957, 0.7273415238715961, -0.6129070536529763, -67.0, 0.71, 67.0, -37.8, 1.0],
            id="cartesian",
        ),
        pytest.param(
            "theta = theta + 10",
            [56.32777900449373, -36.579687393469534, -52.09709956050299, 33.0, 0.71, -33.0, -37.8, 85.0],
            id="polar",
        ),
        pytest.param(
            "sph_radius = sph_radius*2",
            [123.64805905817134, -52.48548714339163, -104.19419912100598, 23.0, 0.71, -23.0, -37.8, 170.0],
            id="default-radius-85",
        ),
        pytest.param(
            "X = -X; theta = theta + 10",
            [-0.7273415238715961, -0.30873815966700957, -0.6129070536529763, 157.0, 0.71, -157.0, -37.8, 1.0],
            id="cartesian-conversion-first",
        ),
    ],
)
def test_chanedit_transform_without_sph_radius_matches_eeglab(expression, expected):
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))

    out = pop_chanedit(eeg, "transform", expression)

    np.testing.assert_allclose(_location_row(out["chanlocs"][1]), expected, rtol=1e-12)


def test_chanedit_transform_keeps_a_channel_without_location_empty():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    for field in _LOCATION_FIELDS:
        eeg["chanlocs"][4][field] = np.array([])

    out = pop_chanedit(eeg, "transform", "X = -X")

    assert np.isnan(_location_row(out["chanlocs"][4])).all()
    np.testing.assert_allclose(
        _location_row(out["chanlocs"][1]),
        [-0.7273415238715961, -0.30873815966700957, -0.6129070536529763, 157.0, 0.71, -157.0, -37.8, 1.0],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    ("blank_fields", "expected_channel_5"),
    [
        pytest.param(_LOCATION_FIELDS, [np.nan] * 8, id="no-location"),
        pytest.param(
            ("X", "Y", "Z", "sph_theta", "sph_phi", "sph_radius"),
            [48.34932121474327, -57.4105634484426, 39.8919834378528, 49.897, 0.3445, -49.897, 27.99, 85.0],
            id="polar-only",
        ),
    ],
)
def test_chanedit_polar_transform_keeps_each_channel_in_its_row(blank_fields, expected_channel_5):
    # EEGLAB c5dfac635 skips channel 5 in both cases and then writes theta and radius of the channels after
    # it one row off (pop_chanedit.m lines 624-633). The expected rows are those EEGLAB gives for the same
    # channels when no channel is skipped.
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    for field in blank_fields:
        eeg["chanlocs"][4][field] = np.array([])

    out = pop_chanedit(eeg, "transform", "theta = theta + 10")

    np.testing.assert_allclose(_location_row(out["chanlocs"][4]), expected_channel_5, rtol=1e-12)
    np.testing.assert_allclose(
        _location_row(out["chanlocs"][5]),
        [63.51718055315162, 41.24853934971391, -38.58919247786148, -33.0, 0.65, 33.0, -27.0, 85.0],
        rtol=1e-12,
    )


def test_chanedit_transform_keeps_stored_radii_and_gives_85_to_the_others():
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    for chan in eeg["chanlocs"][:3]:
        chan["sph_radius"] = 100.0

    out = pop_chanedit(eeg, "transform", "sph_radius = sph_radius*2")

    np.testing.assert_allclose(
        _location_row(out["chanlocs"][1]),
        [145.46830477431922, -61.74763193340191, -122.58141073059528, 23.0, 0.71, -23.0, -37.8, 200.0],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        _location_row(out["chanlocs"][4]),
        [115.16805221362105, -96.28519293690469, 79.7839668757056, 39.897, 0.3445, -39.897, 27.99, 170.0],
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "expression",
    ["__import__('os')", "X=Y.real", "X=abs(Y)", "X[0]=1", "chans(1)=1"],
    ids=["import", "attribute", "call", "python-indexed-assignment", "matlab-indexed-assignment"],
)
def test_chanedit_transform_rejects_arbitrary_code(expression):
    eeg = _eeg()
    original = deepcopy(eeg)
    with pytest.raises(
        ValueError,
        match="pop_chanedit: invalid coordinate transform.*numeric assignments.*X=-Y.*TMP=X; X=-Y; Y=TMP",
    ):
        pop_chanedit(eeg, changefield=[1, "labels", "Changed"], transform=f"X=-Y; {expression}")

    assert eeg["chanlocs"] == original["chanlocs"]
    np.testing.assert_array_equal(eeg["data"], original["data"])


@pytest.mark.parametrize(
    "expression",
    [
        pytest.param("X=9**9**9**9", id="power-tower"),
        pytest.param("X='a'*10**9", id="string-allocation"),
        pytest.param("X='boom'", id="string"),
        pytest.param("X=b'123'", id="bytes"),
        pytest.param("X=True", id="boolean"),
        pytest.param("X=None", id="none"),
        pytest.param("X=1j", id="complex"),
        pytest.param("X=1e309", id="infinite"),
        pytest.param("X=" + "9" * 400, id="huge-integer"),
        pytest.param("X=9007199254740993", id="inexact-integer"),
        pytest.param("X=2**13", id="large-exponent"),
        pytest.param("X=Y**-13", id="negative-large-exponent"),
        pytest.param("TMP=13; X=Y**TMP", id="variable-exponent"),
        pytest.param("X=((9**12)**12)**12", id="nested-power-overflow"),
    ],
)
def test_chanedit_transform_rejects_expensive_expressions(expression):
    eeg = _eeg()
    original = deepcopy(eeg)
    start = perf_counter()
    with pytest.raises(ValueError, match="pop_chanedit: invalid coordinate transform.*numeric assignments.*X=-Y"):
        pop_chanedit(eeg, changefield=[1, "labels", "Changed"], transform=f"X=-Y; {expression}")

    assert perf_counter() - start < 1.0
    assert eeg["chanlocs"] == original["chanlocs"]
    np.testing.assert_array_equal(eeg["data"], original["data"])


@pytest.mark.parametrize("exponent", ["2", "+2", "-2", "0.5", "12", "-12"])
def test_chanedit_transform_accepts_bounded_numeric_powers(exponent):
    eeg = _eeg()
    eeg["chanlocs"][0]["Y"] = 2.0
    eeg["chanlocs"][1]["Y"] = 3.0

    out = pop_chanedit(eeg, transform=f"X=Y**{exponent}")

    np.testing.assert_allclose([loc["X"] for loc in out["chanlocs"]], np.array([2.0, 3.0]) ** float(exponent))


def test_chanedit_insert_delete_and_save_actions_keep_edits_on_their_channel(tmp_path):
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    path = tmp_path / "saved.ced"

    class Renderer:
        def run(self, spec, initial_values=None):
            if spec.function_name == "chanedit_save":
                return {"filename": str(path)}
            renderer = QtDialogRenderer()
            _app, dialog, widgets = renderer.build_dialog(spec)
            try:
                widgets["next10"].click()
                widgets["field_labels"].setText("Last")
                widgets["append_button"].click()
                widgets["next1"].click()
                widgets["field_labels"].setText("M1")
                widgets["save"].click()
                widgets["delete_button"].click()
                widgets["back1"].click()
                assert widgets["channel"].text() == "1"
                assert widgets["field_labels"].text() == "Cz"
                widgets["next10"].click()
                assert widgets["field_labels"].text() == "Last"
                return {tag: renderer._read_widget(widget) for tag, widget in widgets.items()}
            finally:
                dialog.close()

    out = pop_chanedit(_eeg(), gui=True, renderer=Renderer())
    assert out["chanlocs"][-1]["labels"] == "Last"
    assert [ch["labels"] for ch in pop_readlocs(path)] == ["Cz", "Last", "M1"]


@pytest.mark.parametrize(
    "options",
    [
        {"delete": 1},
        {"changefield": [1, "labels", "Changed"], "insert": [2, {"labels": "Extra", "datachan": True}]},
    ],
)
def test_chanedit_ignores_edits_that_change_the_data_channel_count(options, caplog):
    eeg = _eeg()
    original = deepcopy(eeg)
    with caplog.at_level(logging.WARNING, logger="eegprep.functions.popfunc.pop_chanedit"):
        out, com = pop_chanedit(eeg, return_com=True, **options)

    # pop_chanedit.m lines 1110-1111
    assert caplog.messages == [
        "Channel structure size not consistent with the data so changes will be ignored",
        "Use the function pop_select(EEG, 'nochannel', [x]); if you wish the remove data channels",
    ]
    assert out["nbchan"] == original["nbchan"]
    assert out["chanlocs"] == original["chanlocs"]
    assert out["saved"] == original["saved"]
    np.testing.assert_array_equal(out["data"], original["data"])
    assert com.startswith("EEG = pop_chanedit(EEG, ")


@pytest.mark.modal_dialogs
@pytest.mark.parametrize("answer, closes", [("Yes", True), ("Cancel", False)])
def test_chanedit_ok_asks_before_ignoring_a_changed_data_channel_count(answer, closes):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPushButton

    from eegprep.functions.guifunc.qt import QtDialogRenderer

    _app, dialog, widgets = QtDialogRenderer().build_dialog(pop_chanedit_dialog_spec(_eeg()))
    seen = {}

    def drive() -> None:
        question = QApplication.activeModalWidget()
        if question is None:
            QTimer.singleShot(20, drive)
            return
        buttons = question.findChildren(QPushButton)
        seen["title"] = question.windowTitle()
        seen["prompt"] = [label.text() for label in question.findChildren(QLabel)]
        seen["labels"] = [button.text() for button in buttons]
        seen["default"] = [button.text() for button in buttons if button.isDefault()]
        next(button for button in buttons if button.text() == answer).click()

    try:
        widgets["delete_button"].click()
        QTimer.singleShot(20, drive)
        dialog.findChild(QPushButton, "ok").click()
    finally:
        dialog.close()

    # pop_chanedit.m lines 485-497 ('return') and popask, lines 1140-1146
    assert seen == {
        "title": "Confirmation",
        "prompt": [
            "The number of data channels (1) not including fiducials does not",
            "correspond to the initial number of channels (2), so for consistency purposes",
            "new channel information will be ignored if this function was called from EEGLAB",
            'If you have added a reference channel manually, check the "Data channel" checkbox is off',
        ],
        "labels": ["Cancel", "Yes"],
        "default": ["Yes"],
    }
    assert (dialog.result() == QDialog.DialogCode.Accepted) == closes


@pytest.mark.parametrize("storage", ["header only", "offloaded"])
def test_chanedit_counts_the_channels_of_data_kept_on_disk(storage, caplog):
    # pop_chanedit.m line 236: nchansori = EEG.nbchan
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH), loadmode="info")
    if storage == "offloaded":
        eeg["data"] = OffloadedData(SAMPLE_DATASET_PATH, eeg_data_shape(eeg))

    pop_chanedit_dialog_spec(eeg)
    edited = pop_chanedit(eeg, changefield=(1, "labels", "NEW"))
    with caplog.at_level(logging.WARNING, logger="eegprep.functions.popfunc.pop_chanedit"):
        ignored = pop_chanedit(eeg, delete=1)

    assert edited["chanlocs"][0]["labels"] == "NEW"
    assert "Channel structure size not consistent with the data" in caplog.text
    assert [loc["labels"] for loc in ignored["chanlocs"]] == [loc["labels"] for loc in eeg["chanlocs"]]


@pytest.mark.modal_dialogs
@pytest.mark.parametrize("with_data", [True, False])
def test_chanedit_ok_reports_an_invalid_entry_with_the_window_open(with_data):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialog, QLabel, QPushButton

    from eegprep.functions.guifunc.qt import QtDialogRenderer

    eeg = _eeg() if with_data else {"chanlocs": _eeg()["chanlocs"]}
    _app, dialog, widgets = QtDialogRenderer().build_dialog(pop_chanedit_dialog_spec(eeg))
    seen = {}

    def drive() -> None:
        warning = QApplication.activeModalWidget()
        if warning is None:
            if "closed" not in seen:
                QTimer.singleShot(20, drive)
            return
        seen["title"] = warning.windowTitle()
        seen["prompt"] = " ".join(label.text() for label in warning.findChildren(QLabel))
        warning.findChild(QPushButton).click()

    try:
        widgets["field_theta"].setText("abc")
        QTimer.singleShot(20, drive)
        dialog.findChild(QPushButton, "ok").click()
        deadline = perf_counter() + 2
        while "title" not in seen and perf_counter() < deadline:
            QApplication.processEvents()
    finally:
        seen["closed"] = True
        dialog.close()

    assert seen.get("title") == "pop_chanedit warning"
    assert "theta must be numeric" in seen["prompt"]
    assert dialog.result() != QDialog.DialogCode.Accepted


@pytest.mark.parametrize(
    "tag, result, field, expected",
    [
        ("button_set_channel_types", {"indices": "2", "text": "EOG"}, "type", "EOG"),
        ("button_set_reference", {"indices": "2", "text": "Cz"}, "ref", "Cz"),
        ("button_set_head_radius", {"radius": "85"}, "Y", -85.0),
        ("button_opt._head_center", {"center": "1 0 0"}, "X", -1.0),
        ("button_rotate_axis", {"value": "0", "axis": "Y", "labels": "Pz"}, "Z", 1.0),
        ("button_transform_axes", {"transform": "X=Y; Y=0"}, "X", -1.0),
    ],
)
def test_chanedit_action_dialog_applies_to_the_current_montage(tag, result, field, expected):
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    class Renderer:
        def run(self, spec, initial_values=None):
            if spec.function_name.startswith("chanedit_"):
                return result
            renderer = QtDialogRenderer()
            _app, dialog, widgets = renderer.build_dialog(spec)
            try:
                widgets["next1"].click()
                widgets[tag].click()
                if isinstance(expected, str):
                    assert widgets[f"field_{field}"].text() == expected
                else:
                    assert float(widgets[f"field_{field}"].text()) == pytest.approx(expected, abs=1e-12)
                return {key: renderer._read_widget(widget) for key, widget in widgets.items()}
            finally:
                dialog.close()

    out, command = pop_chanedit(_eeg(), gui=True, renderer=Renderer(), return_com=True)
    actual = out["chanlocs"][1][field]
    assert actual == expected if isinstance(expected, str) else actual == pytest.approx(expected, abs=1e-12)
    assert command


@pytest.mark.modal_dialogs
@pytest.mark.parametrize(
    ("filename", "selection", "filetype"),
    [
        ("cap.xyz", "BESA or EGI 3-D cartesian .sfp file", "sfp"),
        ("cap.sfp", "autodetect", "autodetect"),
        (None, None, None),
        ("cap.xyz", None, None),
    ],
)
def test_chanedit_read_locations_format_and_cancel(tmp_path, filename, selection, filetype):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit

    path = tmp_path / (filename or "cap.xyz")
    path.write_text("Fz 0 8 4\nPz 0 -8 4\n")
    app = QApplication.instance() or QApplication([])
    seen = []

    def choose_file():
        chooser = app.activeModalWidget()
        if not isinstance(chooser, QFileDialog):
            return
        seen.append(chooser.windowTitle())
        if filename is None:
            chooser.reject()
        else:
            chooser.findChild(QLineEdit, "fileNameEdit").setText(str(path))
            chooser.accept()

    class Renderer:
        def run(self, spec, initial_values=None):
            seen.append(spec.function_name)
            controls = controls_by_tag(spec)
            if spec.function_name == "chanedit_load":
                formats = controls["filetype"].string.split("|")
                assert formats[0] == "autodetect"
                assert controls["filetype"].value == 1
                if selection is None:
                    return None
                return {"filetype": formats.index(selection) + 1}
            values = {tag: control.value for tag, control in controls.items()}
            timer = QTimer()
            timer.timeout.connect(choose_file)
            timer.start(20)
            try:
                controls["load"].callback.params["action"](values, values.update)
            finally:
                timer.stop()
            return values

    with native_file_dialog_override(False):
        out, command = pop_chanedit(_eeg(), gui=True, renderer=Renderer(), return_com=True)

    expected = ["pop_chanedit", "Load a channel location file"]
    if filename is not None:
        expected.append("chanedit_load")
    assert seen == expected
    if selection is None:
        np.testing.assert_array_equal(out["chanlocs"], _eeg()["chanlocs"])
        assert "'load'" not in command
        return
    assert [loc["labels"] for loc in out["chanlocs"]] == ["Fz", "Pz"]
    assert out["chanlocs"][0]["X"] == 8
    assert f"'load', {{'{path.as_posix()}' 'filetype' '{filetype}'}}" in command
    replay = pop_chanedit(_eeg(), "load", [str(path), "filetype", filetype])
    np.testing.assert_array_equal(out["chanlocs"], replay["chanlocs"])


@pytest.mark.parametrize("dataset", [False, True])
@pytest.mark.parametrize("answer", ["load", "lookup", "blank", "spaces", "cancel", "cancel_editor", "short"])
def test_chanedit_empty_locations(tmp_path, dataset, answer):
    count = 14 if answer == "short" else 32
    path = tmp_path / "cap.locs"
    path.write_text("1 0 0.5 FPz\n" + "".join(f"{i} {i} 0.3 C{i}\n" for i in range(2, count + 1)))
    original = dict(_eeg(), chanlocs=[], nbchan=32, data=np.arange(3200.0).reshape(32, 100)) if dataset else []
    seen = []
    importing = answer in {"load", "short", "cancel_editor"}

    class Renderer:
        def run(self, spec, initial_values=None):
            seen.append(spec.title)
            values = opened_dialog_values(spec, initial_values)
            if spec.function_name == "chanedit_lookup":
                assert values["filename"] == ""
                assert values["template"] == 2
                assert values["import_file"]
                if answer == "cancel":
                    return None
                if importing or answer == "lookup":
                    values.update(filename=str(path), import_file=importing)
                if answer == "spaces":
                    values["filename"] = "   "
                return values
            assert values["field_labels"] == ("FPz" if importing else "E1")
            title = controls_by_tag(spec)["chaneditscantitle"].string
            assert title == f"Channel number (of {count if importing else 1})"
            return None if answer == "cancel_editor" else values

    out, *info, command = pop_chanedit(original, renderer=Renderer(), return_com=True)
    assert len(info) == (0 if dataset else 2)
    assert seen == ["Look up channel locations?", "Edit channel info -- pop_chanedit()"]
    if answer == "cancel_editor":
        assert out is original
        assert info == ([] if dataset else [{}, []])
        assert command == ""
        return
    action = "load" if importing else "lookup"
    argument = f"{{'{action}','{path}'}}" if importing or answer == "lookup" else "[]"
    assert command == f"EEG=pop_chanedit(EEG, {argument});"
    if dataset:
        assert original["chanlocs"] == []
        np.testing.assert_array_equal(out["data"], original["data"])
        if answer != "load":
            assert out is original
            return
    locs = out["chanlocs"] if dataset else out
    expected = ["FPz", *(f"C{i}" for i in range(2, count + 1))] if importing else ["E1"]
    assert [loc["labels"] for loc in locs] == expected


@pytest.mark.parametrize(("theta", "expect_prompt"), [([], True), (0, False)])
def test_chanedit_empty_locations_with_fiducial(theta, expect_prompt):
    fiducial = {"labels": "Nz", "X": 85, "theta": theta, "datachan": 0}
    eeg = dict(_eeg(), chanlocs=[], chaninfo={"nodatchans": [fiducial]})
    seen = []

    class Renderer:
        def run(self, spec, initial_values=None):
            seen.append(spec.function_name)
            values = opened_dialog_values(spec, initial_values)
            if spec.function_name == "chanedit_lookup":
                assert values["import_file"]
                return None
            assert values["field_labels"] == "E1"
            assert controls_by_tag(spec)["chaneditscantitle"].string == "Channel number (of 2)"
            return values

    out, command = pop_chanedit(eeg, renderer=Renderer(), return_com=True)
    assert seen == (["chanedit_lookup", "pop_chanedit"] if expect_prompt else ["pop_chanedit"])
    assert out is eeg
    assert command == "EEG=pop_chanedit(EEG, []);"


def test_chanedit_edit_placeholder_with_fiducial():
    fiducial = {"labels": "Nz", "X": 85, "datachan": 0}
    eeg = dict(_eeg(), data=np.ones((1, 100)), nbchan=1, chanlocs=np.array([]), chaninfo={"nodatchans": [fiducial]})

    class Renderer:
        def run(self, spec, initial_values=None):
            values = opened_dialog_values(spec, initial_values)
            if spec.function_name == "chanedit_lookup":
                assert values["import_file"]
                return None
            assert values["field_labels"] == "E1"
            return dict(values, field_labels="Cz")

    out, command = pop_chanedit(eeg, renderer=Renderer(), return_com=True)
    assert out["chanlocs"][0]["labels"] == "Cz"
    assert out["chaninfo"]["nodatchans"] == [fiducial]
    assert command == "EEG=pop_chanedit(EEG, 'changefield', {1 'labels' 'Cz'});"


@pytest.mark.parametrize(
    ("option", "value", "data_labels", "nodat_labels", "target", "field", "expected"),
    [
        ("changefield", [1, "labels", "Cz"], ["Cz"], [], "chanlocs", "labels", "Cz"),
        ("changefield", [1, "type", "EEG"], ["E1"], [], "chanlocs", "type", "EEG"),
        ("settype", [1, "EEG"], ["E1"], [], "chanlocs", "type", "EEG"),
        ("setref", [1, "Cz"], ["E1"], [], "chanlocs", "ref", "Cz"),
        ("plotrad", 0.5, ["E1"], [], "chaninfo", "plotrad", 0.5),
        ("nosedir", "+Y", ["E1"], [], "chanlocs", "labels", "E1"),
        ("insert", [1, "labels", "Cz"], ["E1"], ["Cz"], "nodatchans", "labels", "Cz"),
    ],
)
def test_chanedit_empty_locations_options_start_from_e1(
    option, value, data_labels, nodat_labels, target, field, expected
):
    eeg = dict(_eeg(), data=np.ones((1, 100)), nbchan=1, chanlocs=[])
    out = pop_chanedit(eeg, option, value)
    assert [loc["labels"] for loc in out["chanlocs"]] == data_labels
    nodatchans = out["chaninfo"]["nodatchans"]
    assert [loc["labels"] for loc in nodatchans] == nodat_labels
    record = (
        out["chanlocs"][0] if target == "chanlocs" else (nodatchans[0] if target == "nodatchans" else out["chaninfo"])
    )
    assert record[field] == expected
    if option == "changefield" and field == "labels":
        locs, info, original = pop_chanedit([], option, value)
        assert [loc["labels"] for loc in locs] == ["Cz"]
        assert not info["nodatchans"]
        assert not original
        assert [loc["labels"] for loc in pop_chanedit(eeg, [], option, value)["chanlocs"]] == ["Cz"]


def test_chanedit_empty_locations_mismatched_channel_count_warns_unchanged(caplog):
    eeg = dict(_eeg(), data=np.ones((3, 100)), nbchan=3, chanlocs=[])
    with caplog.at_level(logging.WARNING, logger="eegprep.functions.popfunc.pop_chanedit"):
        out = pop_chanedit(eeg, "changefield", [1, "labels", "Cz"])
    assert caplog.messages == [
        "Channel structure size not consistent with the data so changes will be ignored",
        "Use the function pop_select(EEG, 'nochannel', [x]); if you wish the remove data channels",
    ]
    assert out is eeg
    assert out["chanlocs"] == []
    with pytest.raises(ValueError, match=r"outside 1\.\.1"):
        pop_chanedit(eeg, "changefield", [3, "labels", "Cz"])


@pytest.mark.modal_dialogs
def test_chanedit_empty_template_and_browse(tmp_path):
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QFileDialog, QLineEdit

    from eegprep.functions.guifunc.qt import QtDialogRenderer

    path = tmp_path / "cap.locs"
    path.write_text("1 0 0.5 FPz\n")

    seen = []

    def choose():
        chooser = QApplication.activeModalWidget()
        if isinstance(chooser, QFileDialog):
            filename = next(iter(chooser.findChildren(QLineEdit, "fileNameEdit")))
            filename.setText(str(path))
            chooser.accept()

    class Renderer:
        def run(self, spec, initial_values=None):
            if spec.function_name == "pop_chanedit":
                return None
            seen.append(spec.title)
            _app, dialog, widgets = QtDialogRenderer().build_dialog(spec)
            try:
                assert not widgets["filename"].text()
                widgets["template"].setCurrentIndex(0)
                assert widgets["filename"].text().endswith("standard-10-5-cap385.elp")
                widgets["template"].setCurrentIndex(1)
                assert widgets["filename"].text().endswith("standard_1005.elc")
                QTimer.singleShot(20, choose)
                widgets["browse"].click()
                assert widgets["filename"].text() == path.as_posix()
                return dict(opened_dialog_values(spec), filename=widgets["filename"].text())
            finally:
                dialog.close()

    with native_file_dialog_override(False):
        pop_chanedit([], renderer=Renderer())
    assert seen == ["Look up channel locations?"]


@pytest.mark.parametrize("label", ["Cz", "E1"])
def test_chanedit_offers_lookup_for_labels_without_coordinates(label):
    eeg = _eeg()
    eeg["chanlocs"] = [{"labels": label}, {"labels": "Pz"}]

    class Renderer:
        def __init__(self):
            self.seen = []

        def run(self, spec, initial_values=None):
            self.seen.append(spec.function_name)
            if spec.function_name == "chanedit_lookup":
                controls = controls_by_tag(spec)
                assert spec.controls[0].string == (
                    "Only channel labels are present currently, but some of these labels have known\n"
                    "positions. Do you want to look up coordinates for these channels using the electrode\n"
                    "file below? If you have a channel location file for this dataset, press cancel, then\n"
                    'use button "Read location" in the following gui. If you do not know, just press OK.'
                )
                assert "use BESA file for 4-shell dipfit spherical model" in controls["template"].string
                assert "use MNI coordinate file for BEM dipfit model" in controls["template"].string
                assert "use BESA file and look up EOG channels" in controls["template"].string
                assert controls["template"].value == 2
                assert not controls["import_file"].value
                assert str(controls["filename"].value).endswith("standard_1005.elc")
                return {"filename": controls["filename"].value}
            return {control.tag: control.value for control in spec.controls if control.tag}

    renderer = Renderer()
    out, command = pop_chanedit(eeg, gui=True, renderer=renderer, return_com=True)
    assert renderer.seen == ["chanedit_lookup", "pop_chanedit"]
    assert np.isfinite(out["chanlocs"][1]["X"])
    assert "'lookup'" in command


@pytest.mark.parametrize(
    "theta, first_line",
    [([], "Only channel labels are present"), (0.0, "Some channel labels may have known locations.")],
)
def test_chanedit_lookup_button_checks_all_channels(theta, first_line):
    eeg = _eeg()
    eeg["chanlocs"] = [{"labels": "Cz"}, {"labels": "Pz", "theta": theta}]
    messages = []

    class Renderer:
        def run(self, spec, initial_values=None):
            messages.append(spec.controls[0].string)

    spec = pop_chanedit_dialog_spec(eeg, renderer=Renderer())
    values = opened_dialog_values(spec)
    lookup = controls_by_tag(spec)["lookup"].callback
    assert lookup is not None
    lookup.params["action"](values, values.update)
    assert len(messages) == 1
    assert messages[0].startswith(first_line)
