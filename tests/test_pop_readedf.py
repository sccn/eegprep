"""pop_readedf on EEGLAB's own test.bdf and test.edf.

The expected values are those of ``pop_biosig(file)`` in EEGLAB under MATLAB
R2025b (comparison of issue 865, ``tools/edf_bdf_reader_compare.m``).
"""

from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from eegprep import pop_readedf
from eegprep.functions.guifunc.eeglab_menu import eeglab_menus


_EEGLAB = Path(os.environ.get("EEGPREP_EEGLAB_ROOT") or Path(__file__).resolve().parents[1] / "src/eegprep/eeglab")


def _recording(name: str) -> Path:
    path = _EEGLAB / "sample_data" / "test_data" / name
    if not path.is_file():
        pytest.skip(f"EEGLAB sample recording {path} is not in this checkout")
    return path


def test_pop_readedf_reads_eeglab_test_bdf_as_eeglab() -> None:
    path = _recording("test.bdf")

    eeg, command = pop_readedf(path, return_com=True)

    assert eeg["data"].shape == (16, 15360)
    assert eeg["srate"] == 256
    assert "Status" not in [channel["labels"] for channel in eeg["chanlocs"]]
    np.testing.assert_array_equal(
        eeg["data"][0, :3], np.float32([-526.6094360351562, -521.9844360351562, -526.4844360351562])
    )
    np.testing.assert_array_equal(
        eeg["data"][15, -3:], np.float32([-166.35939025878906, -164.98439025878906, -166.35939025878906])
    )
    assert float(np.abs(eeg["data"].astype(np.float64)).sum()) == 96103687.04422867
    events = [(str(event["type"]), event["latency"]) for event in eeg["event"]]
    assert len(events) == 41
    assert events[:3] == [("254", 257), ("255", 415), ("255", 823)]
    assert events[-1][1] == 15305
    assert command == f"EEG = pop_readedf('{path.as_posix()}');"
    assert eeg["history"].count("pop_readedf") == 1


def test_pop_readedf_reads_eeglab_test_edf_as_eeglab() -> None:
    eeg = pop_readedf(_recording("test.edf"))

    assert eeg["data"].shape == (16, 15360)
    assert eeg["srate"] == 256
    np.testing.assert_array_equal(eeg["data"][0, :3], np.float32([5.333333492279053] * 3))
    np.testing.assert_array_equal(eeg["data"][15, -3:], np.float32([-21.33333396911621] * 3))
    assert float(np.abs(eeg["data"].astype(np.float64)).sum()) == 2084778.6675109863
    assert len(eeg["event"]) == 0


_FIXTURES = Path(__file__).resolve().parent / "fixtures" / "edf"


def test_last_channel_with_a_trigger_label_becomes_events_as_in_eeglab() -> None:
    # pop_biosig of sccn/eeglab agent/issue-1004 (b30386c05): 24 channels, 12 events of type 100.
    path = _FIXTURES / "test_edf_stim_channel.edf"

    eeg = pop_readedf(path)

    assert eeg["data"].shape == (24, 1228)
    assert "DIG DTRIG" not in [channel["labels"] for channel in eeg["chanlocs"]]
    assert [event["type"] for event in eeg["event"]] == [100] * 12
    assert [event["latency"] for event in eeg["event"]] == [122, 171, 194, 256, 308, 341, 389, 529, 559, 592, 645, 669]
    assert float(np.abs(eeg["data"].astype(np.float64)).sum()) == 5548727569.484375


def test_importevent_off_keeps_the_trigger_channel_as_data() -> None:
    path = _FIXTURES / "test_edf_stim_channel.edf"

    eeg, command = pop_readedf(path, importevent="off", return_com=True)

    assert eeg["data"].shape == (25, 1228)
    assert eeg["chanlocs"][-1]["labels"] == "DIG DTRIG"
    assert len(eeg["event"]) == 0
    assert command == f"EEG = pop_readedf('{path.as_posix()}', 'importevent', 'off');"


def test_last_channel_with_a_sine_wave_stays_a_data_channel() -> None:
    # The 50 Hz sine wave holds 3 different values at 200 Hz. EEGLAB develop turned it into 1999 events.
    eeg = pop_readedf(_FIXTURES / "test_utf8_annotations.edf")

    assert eeg["data"].shape == (11, 2000)
    assert eeg["chanlocs"][-1]["labels"] == "sine 50 Hz"
    assert len(np.unique(eeg["data"][-1])) == 3
    assert all(isinstance(event["type"], str) for event in eeg["event"])
    assert float(np.abs(eeg["data"].astype(np.float64)).sum()) == 1144146.0597626306


def test_label_decides_for_a_last_channel_with_few_values() -> None:
    # test.edf: the last channel, EEG O2, holds 48 different values and one in its first 100 samples.
    eeg = pop_readedf(_recording("test.edf"))

    assert eeg["data"].shape == (16, 15360)
    assert len(np.unique(eeg["data"][-1, :100])) == 1
    assert len(eeg["event"]) == 0


def test_bare_console_call_stores_the_dataset_and_its_command() -> None:
    from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace
    from eegprep.functions.guifunc.session import EEGPrepSession

    path = _recording("test.edf")
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)

    workspace.namespace["pop_readedf"](path)
    workspace.after_execute("pop_readedf(path)")

    assert session.EEG["data"].shape == (16, 15360)
    assert session.ALLCOM == [f"EEG = pop_readedf('{path.as_posix()}');"]


def test_pop_readedf_refuses_another_extension(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not .edf or .bdf"):
        pop_readedf(tmp_path / "recording.gdf")


def test_import_menu_has_the_native_edf_bdf_entry_without_plugins() -> None:
    file_menu = next(item for item in eeglab_menus(all_menus=True, include_plugins=False) if item.label == "File")
    imported = next(item for item in file_menu.children if item.label == "Import data")
    entries = {item.label: item.action for item in imported.children[0].children}

    assert entries["From EDF/EDF+/BDF/BDF+ files (EEGPrep reader)"] == "pop_readedf"


def test_import_menu_entry_loads_the_file_and_records_the_command() -> None:
    from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
    from eegprep.functions.guifunc.session import EEGPrepSession

    path = _recording("test.bdf")
    session = EEGPrepSession()

    class QFileDialog:
        @staticmethod
        def getOpenFileName(*_args, **_kwargs):
            return str(path), ""

    qt_widgets = type("FakeQtWidgets", (), {"QFileDialog": QFileDialog})
    with mock.patch("eegprep.functions.guifunc.menu_actions._require_qt_widgets", return_value=qt_widgets):
        MenuActionDispatcher(session).dispatch("pop_readedf")

    assert session.EEG["data"].shape == (16, 15360)
    assert any("pop_readedf" in command for command in session.ALLCOM)
    assert session.EEG["history"].count("pop_readedf") == 1
