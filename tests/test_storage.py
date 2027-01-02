from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import scipy.io

from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.storage import MemmapData
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select


@pytest.fixture(autouse=True)
def restore_eeg_options():
    old_options = dict(EEG_OPTIONS)
    try:
        yield
    finally:
        EEG_OPTIONS.clear()
        EEG_OPTIONS.update(old_options)


def _eeg(data: np.ndarray, *, name: str = "storage") -> dict:
    eeg = eeg_emptyset()
    trials = int(data.shape[2]) if data.ndim == 3 else 1
    eeg.update(
        {
            "setname": name,
            "data": data,
            "nbchan": int(data.shape[0]),
            "pnts": int(data.shape[1]),
            "trials": trials,
            "srate": 100.0,
            "xmin": 0.0,
            "xmax": (int(data.shape[1]) - 1) / 100.0,
            "times": np.arange(int(data.shape[1]), dtype=float),
            "chanlocs": [{"labels": f"Ch{index}"} for index in range(1, int(data.shape[0]) + 1)],
            "event": [],
            "saved": "no",
        }
    )
    return eeg


def test_pop_saveset_twofiles_roundtrips_epoched_data_as_memmap(tmp_path: Path):
    data = np.arange(2 * 3 * 2, dtype=np.float32).reshape((2, 3, 2))
    set_file = tmp_path / "epoched.set"

    pop_saveset(_eeg(data, name="epoched"), set_file, savemode="twofiles")
    EEG_OPTIONS["option_memmapdata"] = 1
    in_memory = pop_loadset(set_file)
    assert not isinstance(in_memory["data"], MemmapData)
    in_memory["data"][0, 0, 0] = -123.0
    loaded = pop_loadset(set_file, memmap=True)

    assert (tmp_path / "epoched.fdt").exists()
    assert isinstance(loaded["data"], MemmapData)
    assert loaded["data"].shape == data.shape
    assert loaded["data"][0, 0, 0] == data[0, 0, 0]
    assert loaded["data"][1, 2, 1] == data[1, 2, 1]
    np.testing.assert_allclose(np.asarray(loaded["data"]), data)

    loaded["data"][1, 2, 1] = -123.0
    loaded["data"].flush()
    reloaded = pop_loadset(set_file, memmap=True)

    assert isinstance(reloaded["data"], MemmapData)
    assert reloaded["data"][1, 2, 1] == -123.0


def test_zero_trial_sidecar_loads_empty_data(tmp_path: Path):
    """trials=0 is an empty epoch stack. A 0-byte sidecar is that stack, not a missing file."""
    data = np.zeros((32, 375, 0), dtype=np.float32)
    set_file = tmp_path / "empty-epochs.set"

    pop_saveset(_eeg(data, name="empty-epochs"), set_file, savemode="twofiles")
    loaded = pop_loadset(set_file)

    assert loaded["trials"] == 0
    assert loaded["data"].shape == (32, 375, 0)
    assert loaded["data"].size == 0


def test_stale_storage_options_still_save_one_file(tmp_path: Path):
    """A saved options.json with these keys on must not bring back two files (#709)."""
    EEG_OPTIONS["option_savetwofiles"] = 1
    EEG_OPTIONS["option_memmapdata"] = 1
    data = np.arange(12, dtype=np.float32).reshape((3, 4))
    set_file = tmp_path / "option.set"

    saved = pop_saveset(_eeg(data), set_file)
    loaded = pop_loadset(set_file)

    assert saved["datfile"] == ""
    assert sorted(path.name for path in tmp_path.iterdir()) == ["option.set"]
    assert not isinstance(loaded["data"], MemmapData)
    np.testing.assert_allclose(loaded["data"], data)


def test_memmap_resave_to_same_sidecar_preserves_data(tmp_path: Path):
    data = np.arange(12, dtype=np.float32).reshape((3, 4))
    set_file = tmp_path / "resave.set"
    pop_saveset(_eeg(data, name="resave"), set_file, savemode="twofiles")
    loaded = pop_loadset(set_file, memmap=True)

    loaded["data"][2, 3] = -12.5
    loaded["data"].flush()
    mapped = loaded["data"]
    pop_saveset(loaded, savemode="resave")
    assert mapped._array is None
    reloaded = pop_loadset(set_file)

    expected = data.copy()
    expected[2, 3] = -12.5
    np.testing.assert_allclose(reloaded["data"], expected)


def test_pop_loadset_missing_sidecar_fails_clearly(tmp_path: Path):
    set_file = tmp_path / "missing.set"
    pop_saveset(_eeg(np.ones((2, 3), dtype=np.float32)), set_file, savemode="twofiles")
    (tmp_path / "missing.fdt").unlink()

    with pytest.raises(FileNotFoundError, match="companion|sidecar"):
        pop_loadset(set_file)


def _legacy_dataset(folder: Path, sample: str) -> np.ndarray:
    eeg = pop_loadset(Path(__file__).parents[1] / "sample_data" / sample)
    original = np.asarray(eeg["data"], dtype="<f4")
    target = folder / "legacy.set"
    pop_saveset(eeg, target, savemode="twofiles", version="6")
    header = {k: v for k, v in scipy.io.loadmat(target).items() if not k.startswith("__")}
    header["data"] = header["datfile"] = "legacy.dat"
    scipy.io.savemat(target, header)
    original.reshape(len(original), -1, order="F").tofile(folder / "legacy.dat")
    (folder / "legacy.fdt").unlink()
    return original


@pytest.mark.parametrize("sample", ["eeglab_data.set", "eeglab_data_epochs_ica.set"])
@pytest.mark.parametrize("memmap", [False, True])
def test_legacy_dat_load_and_resave(tmp_path: Path, sample: str, memmap: bool):
    original = _legacy_dataset(tmp_path, sample)
    target = tmp_path / "legacy.set"
    eeg = pop_loadset(target, memmap=memmap)
    np.testing.assert_array_equal(np.asarray(eeg["data"]), original)
    subset = pop_loadset(target, loadmode=[2, 5], memmap=memmap)
    np.testing.assert_array_equal(subset["data"], original[[1, 4]])

    eeg["data"][:] = original * 2
    eeg["saved"] = "no"
    pop_saveset(eeg, savemode="resave")
    assert eeg["datfile"] == "legacy.dat"
    assert set(tmp_path.iterdir()) == {target, tmp_path / "legacy.dat"}
    expected = (original * 2).reshape(len(original), -1, order="F")
    assert (tmp_path / "legacy.dat").read_bytes() == expected.tobytes()
    np.testing.assert_array_equal(pop_loadset(target)["data"], original * 2)


def test_legacy_dat_resave_under_new_name_preserves_original(tmp_path: Path):
    original = _legacy_dataset(tmp_path, "eeglab_data.set")
    source = tmp_path / "legacy.set"
    sidecar = tmp_path / "legacy.dat"
    before = sidecar.read_bytes()
    eeg = pop_select(pop_loadset(source), point=[1, 1000])

    target = tmp_path / "new.set"
    pop_saveset(eeg, target, savemode="resave")

    assert sidecar.read_bytes() == before
    np.testing.assert_array_equal(pop_loadset(source)["data"], original)
    assert eeg["datfile"] == "new.fdt"
    np.testing.assert_array_equal(pop_loadset(target)["data"], original[:, :1000])


def test_legacy_dat_resave_after_mapped_reref(tmp_path: Path):
    _legacy_dataset(tmp_path, "eeglab_data.set")
    target = tmp_path / "legacy.set"
    eeg = pop_reref(pop_loadset(target, memmap=True), [])
    expected = np.asarray(eeg["data"]).copy()

    pop_saveset(eeg, target, savemode="resave")

    assert eeg["datfile"] == "legacy.dat"
    assert set(tmp_path.iterdir()) == {target, tmp_path / "legacy.dat"}
    np.testing.assert_array_equal(pop_loadset(target)["data"], expected)
