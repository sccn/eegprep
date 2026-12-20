from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.eeg_retrieve import eeg_retrieve
from eegprep.functions.adminfunc.eeg_store import eeg_store
from eegprep.functions.adminfunc.storage import OffloadedData
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc.pop_study import pop_study


@pytest.fixture(autouse=True)
def restore_eeg_options():
    old_options = dict(EEG_OPTIONS)
    try:
        yield
    finally:
        EEG_OPTIONS.clear()
        EEG_OPTIONS.update(old_options)


def _eeg(name: str, offset: float = 0.0) -> dict:
    data = np.arange(6, dtype=np.float32).reshape((2, 3)) + offset
    eeg = eeg_emptyset()
    eeg.update(
        {
            "setname": name,
            "data": data,
            "nbchan": 2,
            "pnts": 3,
            "trials": 1,
            "srate": 100.0,
            "xmin": 0.0,
            "xmax": 0.02,
            "times": np.arange(3, dtype=float),
            "chanlocs": [{"labels": "Cz"}, {"labels": "Pz"}],
            "event": [],
            "saved": "no",
        }
    )
    return eeg


def _saved_loaded_eeg(tmp_path: Path, name: str, offset: float = 0.0) -> dict:
    set_file = tmp_path / f"{name}.set"
    pop_saveset(_eeg(name, offset), set_file, savemode="twofiles")
    return pop_loadset(set_file)


def test_eeg_store_offloads_saved_non_current_and_retrieve_rehydrates(tmp_path: Path):
    # Storedisk bounds resident datasets while preserving retrieval results.
    EEG_OPTIONS["option_storedisk"] = 1
    alleeg, current, current_set = eeg_store([], _saved_loaded_eeg(tmp_path, "one"), 0)
    alleeg, current, current_set = eeg_store(alleeg, _saved_loaded_eeg(tmp_path, "two", 10), 0)

    assert current_set == 2
    assert current["setname"] == "two"
    assert isinstance(alleeg[0]["data"], OffloadedData)
    assert not isinstance(alleeg[1]["data"], OffloadedData)

    retrieved, alleeg, retrieved_set = eeg_retrieve(alleeg, 1)

    assert retrieved_set == 1
    assert retrieved["setname"] == "one"
    np.testing.assert_allclose(retrieved["data"], _eeg("one")["data"])
    assert not isinstance(alleeg[0]["data"], OffloadedData)
    assert isinstance(alleeg[1]["data"], OffloadedData)


def test_eeg_retrieve_multi_index_rehydrates_selected_storedisk_datasets(tmp_path: Path):
    EEG_OPTIONS["option_storedisk"] = 1
    alleeg, _current, _current_set = eeg_store([], _saved_loaded_eeg(tmp_path, "one"), 0)
    alleeg, _current, _current_set = eeg_store(alleeg, _saved_loaded_eeg(tmp_path, "two", 10), 0)
    alleeg, _current, _current_set = eeg_store(alleeg, _saved_loaded_eeg(tmp_path, "three", 20), 0)

    datasets, alleeg, current_set = eeg_retrieve(alleeg, [1, 2])

    assert current_set == [1, 2]
    assert [dataset["setname"] for dataset in datasets] == ["one", "two"]
    np.testing.assert_allclose(datasets[0]["data"], _eeg("one")["data"])
    np.testing.assert_allclose(datasets[1]["data"], _eeg("two", 10)["data"])
    assert not isinstance(alleeg[0]["data"], OffloadedData)
    assert not isinstance(alleeg[1]["data"], OffloadedData)
    assert isinstance(alleeg[2]["data"], OffloadedData)


def test_eeg_store_storedisk_refuses_unsaved_resident_dataset():
    EEG_OPTIONS["option_storedisk"] = 1
    alleeg = [_eeg("unsaved")]

    with pytest.raises(RuntimeError, match="Cannot offload unsaved dataset 1"):
        eeg_store(alleeg, _eeg("new"), 0)


def test_pop_savestudy_keeps_an_unmodified_dataset_offloaded(tmp_path: Path):
    EEG_OPTIONS["option_storedisk"] = 1
    alleeg, _current, _current_set = eeg_store([], _saved_loaded_eeg(tmp_path, "one"), 0)
    alleeg, _current, _current_set = eeg_store(alleeg, _saved_loaded_eeg(tmp_path, "two", 10), 0)
    study, alleeg = pop_study(None, alleeg, name="Storedisk study")

    saved, datasets, command = pop_savestudy(
        study,
        alleeg,
        tmp_path / "storedisk.study",
        resavedatasets="on",
    )

    assert saved["saved"] == "yes"
    assert isinstance(datasets[0]["data"], OffloadedData)
    assert (tmp_path / "storedisk.study").exists()
    assert command.startswith("[STUDY ALLEEG] = pop_savestudy(")


def test_eeg_store_keeps_header_only_dataset_on_disk_until_eeg_retrieve(tmp_path: Path):
    set_one = tmp_path / "one.set"
    set_two = tmp_path / "two.set"
    pop_saveset(_eeg("one"), set_one, savemode="twofiles")
    pop_saveset(_eeg("two", 10), set_two, savemode="twofiles")

    info_one = pop_loadset(set_one, loadmode="info")
    info_two = pop_loadset(set_two, loadmode="info")
    alleeg, stored_one, current_set = eeg_store([], info_one, 0)
    alleeg, stored_two, current_set = eeg_store(alleeg, info_two, 0)

    assert current_set == 2
    assert stored_one["data"] == "one.fdt"
    assert stored_two["data"] == "two.fdt"
    assert alleeg[0]["data"] == "one.fdt"
    assert alleeg[1]["data"] == "two.fdt"

    EEG_OPTIONS["option_storedisk"] = 1
    multi_storedisk, alleeg, indices = eeg_retrieve(alleeg, [1, 2])
    assert indices == [1, 2]
    assert multi_storedisk[0]["data"] == "one.fdt"
    assert multi_storedisk[1]["data"] == "two.fdt"

    EEG_OPTIONS["option_storedisk"] = 0
    retrieved, alleeg, retrieved_set = eeg_retrieve(alleeg, 1)
    assert retrieved_set == 1
    assert isinstance(retrieved["data"], np.ndarray)
    np.testing.assert_allclose(retrieved["data"], _eeg("one")["data"])
    assert alleeg[1]["data"] == "two.fdt"

    multi_loaded, alleeg, indices = eeg_retrieve(alleeg, [1, 2])
    assert indices == [1, 2]
    np.testing.assert_allclose(multi_loaded[0]["data"], _eeg("one")["data"])
    np.testing.assert_allclose(multi_loaded[1]["data"], _eeg("two", 10)["data"])
