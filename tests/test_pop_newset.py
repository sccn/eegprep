from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_newset import pop_newset


def _eeg(*, name: str = "demo") -> dict:
    pnts = 4
    eeg = eeg_emptyset()
    eeg.update(
        {
            "setname": name,
            "data": np.zeros((1, pnts), dtype=np.float32),
            "nbchan": 1,
            "pnts": pnts,
            "trials": 1,
            "srate": 100,
            "xmin": 0.0,
            "xmax": (pnts - 1) / 100,
            "times": np.arange(pnts, dtype=float),
            "chanlocs": [{"labels": "Cz", "theta": 0.0, "radius": 0.0, "ref": "common"}],
            "event": np.array([{"type": "stim", "latency": 1}], dtype=object),
            "saved": "no",
        }
    )
    return eeg


def test_pop_newset_stores_setname_and_retrieves_dataset():
    alleeg, current, current_set, command = pop_newset([], _eeg(), 0, "setname", "renamed")

    assert current_set == 1
    assert current["setname"] == "renamed"
    assert alleeg[0]["setname"] == "renamed"
    assert command == "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 0, 'setname', 'renamed', 'gui', 'off');"

    _alleeg, retrieved, retrieved_set, retrieve_command = pop_newset(alleeg, current, current_set, "retrieve", 1)

    assert retrieved_set == 1
    assert retrieved["setname"] == "renamed"
    assert retrieve_command == "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'retrieve', 1);"


def test_pop_newset_overwrites_current_dataset_when_requested():
    alleeg, current, current_set, _command = pop_newset([], _eeg(name="original"), 0)
    updated = _eeg(name="updated")

    alleeg, current, current_set, command = pop_newset(alleeg, updated, current_set, "overwrite", "on")

    assert len(alleeg) == 1
    assert current_set == 1
    assert current["setname"] == "updated"
    assert alleeg[0]["setname"] == "updated"
    assert command == "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'overwrite', 'on', 'gui', 'off');"


@pytest.mark.gui
@pytest.mark.parametrize("old_saved, has_previous_file_row", [("no", True), ("yes", False)])
def test_newset_prompts_to_save_only_a_modified_previous_dataset(
    qt_dialogs, tmp_path, old_saved, has_previous_file_row
):
    old = _eeg(name="original")
    old.update(saved=old_saved, filename="original.set", filepath=str(tmp_path))

    class Inspect:
        def run(self, spec, initial_values=None):
            fields = qt_dialogs.build(spec)
            assert ("saveold" in fields) == has_previous_file_row
            if has_previous_file_row:
                assert fields["oldfile"].text() == str(tmp_path / "original.set")
                fields["saveold"].setChecked(True)
                assert fields["oldfile"].isEnabled()
                return {"overwrite": True, "saveold": True, "oldfile": str(tmp_path / "copy.set")}
            return None

    _, _, _, command = pop_newset([old], _eeg(name="processed"), 1, gui=True, renderer=Inspect())
    if has_previous_file_row:
        assert (tmp_path / "copy.set").is_file()
        assert "saveold" in command


@pytest.mark.gui
def test_newset_hides_saveold_row_when_currentset_selects_multiple_datasets(qt_dialogs, tmp_path):
    first = _eeg(name="first")
    first.update(saved="no", filename="first.set", filepath=str(tmp_path))
    alleeg = [first, _eeg(name="second")]
    assert alleeg[0]["saved"] == "no"

    class Inspect:
        def run(self, spec, initial_values=None):
            fields = qt_dialogs.build(spec)
            assert "overwrite" in fields
            assert "saveold" not in fields
            assert "oldfile" not in fields
            return {"overwrite": False}

    alleeg, _current, current_set, command = pop_newset(
        alleeg, _eeg(name="merged"), [1, 2], gui=True, renderer=Inspect()
    )
    assert len(alleeg) == 3
    assert current_set == 3
    assert command == "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, [1 2], 'gui', 'off');"


def test_newset_gui_saveold_with_empty_filename_raises():
    class EmptyOldFile:
        def run(self, _spec, initial_values=None):
            return {"overwrite": True, "saveold": True, "oldfile": ""}

    with pytest.raises(ValueError, match="saveold requires the existing dataset to have filename and filepath"):
        pop_newset([_eeg(name="original")], _eeg(name="processed"), 1, gui=True, renderer=EmptyOldFile())


def test_pop_newset_gui_choice_can_create_new_dataset():
    class Renderer:
        def run(self, _spec, initial_values=None):
            return {"setname": "processed", "comments": "new notes", "overwrite": 1}

    alleeg, current, current_set, _command = pop_newset([], _eeg(name="original"), 0)
    processed = _eeg(name="processed")

    alleeg, current, current_set, command = pop_newset(alleeg, processed, current_set, "gui", "on", renderer=Renderer())

    assert len(alleeg) == 2
    assert current_set == 2
    assert current["setname"] == "processed"
    assert current["comments"] == "new notes"
    assert command == ("[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'comments', 'new notes', 'gui', 'off');")


def test_pop_newset_gui_description_button_value_updates_comments():
    class Renderer:
        def run(self, _spec, initial_values=None):
            return {"setname": "processed", "editdescription": "edited notes", "overwrite": 1}

    alleeg, current, current_set, _command = pop_newset([], _eeg(name="original"), 0)

    alleeg, current, current_set, command = pop_newset(
        alleeg, _eeg(name="processed"), current_set, "gui", "on", renderer=Renderer()
    )

    assert len(alleeg) == 2
    assert current_set == 2
    assert current["comments"] == "edited notes"
    assert command == (
        "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'comments', 'edited notes', 'gui', 'off');"
    )


def test_pop_newset_gui_untouched_description_button_preserves_comments():
    class Renderer:
        def run(self, _spec, initial_values=None):
            return {"setname": "processed", "editdescription": False, "overwrite": 1}

    alleeg, current, current_set, _command = pop_newset([], _eeg(name="original"), 0)
    current["comments"] = "old notes"
    processed = _eeg(name="processed")
    processed["comments"] = "old notes"

    alleeg, current, current_set, command = pop_newset(alleeg, processed, current_set, "gui", "on", renderer=Renderer())

    assert len(alleeg) == 2
    assert current_set == 2
    assert current["comments"] == "old notes"
    assert command == ("[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'gui', 'off');")


def test_pop_newset_gui_choice_can_overwrite_current_dataset():
    class Renderer:
        def run(self, _spec, initial_values=None):
            return {"setname": "processed", "comments": "", "overwrite": 2}

    alleeg, current, current_set, _command = pop_newset([], _eeg(name="original"), 0)

    alleeg, current, current_set, command = pop_newset(
        alleeg, _eeg(name="processed"), current_set, "gui", "on", renderer=Renderer()
    )

    assert len(alleeg) == 1
    assert current_set == 1
    assert current["setname"] == "processed"
    assert command == ("[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'overwrite', 'on', 'gui', 'off');")


def test_pop_newset_gui_cancel_retrieves_original_without_history_command():
    class Renderer:
        def run(self, _spec, initial_values=None):
            return None

    alleeg, current, current_set, _command = pop_newset([], _eeg(name="original"), 0)

    alleeg, current, current_set, command = pop_newset(
        alleeg, _eeg(name="processed"), current_set, "gui", "on", renderer=Renderer()
    )

    assert len(alleeg) == 1
    assert current_set == 1
    assert current["setname"] == "original"
    assert command == ""


def test_pop_newset_saveold_and_savenew_call_pop_saveset():
    original = _eeg(name="original")
    original["filename"] = "original.set"
    original["filepath"] = "/tmp"
    processed = _eeg(name="processed")

    alleeg, current, current_set, _command = pop_newset([], original, 0)

    with mock.patch("eegprep.functions.popfunc.pop_newset.pop_saveset") as saveset:
        alleeg, current, current_set, _command = pop_newset(
            alleeg,
            processed,
            current_set,
            "overwrite",
            "on",
            "saveold",
            "on",
            "savenew",
            "/tmp/new.set",
        )

    assert [call.args[1] for call in saveset.call_args_list] == [str(Path("/tmp") / "original.set"), "/tmp/new.set"]
    assert current["saved"] == "yes"
    assert alleeg[current_set - 1]["saved"] == "yes"
