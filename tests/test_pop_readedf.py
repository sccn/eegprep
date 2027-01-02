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

from eegprep import pop_biosig, pop_readedf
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


def test_data_start_at_the_header_length_the_file_gives_as_in_eeglab() -> None:
    # ds003343 wrote a 5376-byte header over data that start at byte 4608, the length its header gives.
    # pop_biosig of EEGLAB develop 6d63b069a (BIOSIG 3.8.4, MATLAB R2025b): 19 channels, 1000 samples, no event.
    eeg = pop_readedf(_FIXTURES / "ds003343_sub-23_run-03_first2records.bdf")

    assert eeg["data"].shape == (19, 1000)
    assert [channel["labels"] for channel in eeg["chanlocs"]][-1] == "TRIG3"
    assert eeg["data"][1, :4].tolist() == [
        -18.709962844848633,
        -15.172852516174316,
        -10.749024391174316,
        -8.477540016174316,
    ]
    assert float(np.abs(eeg["data"].astype(np.float64)).sum()) == 1325353.9753633528
    assert len(eeg["event"]) == 0


def test_label_decides_for_a_last_channel_with_few_values() -> None:
    # test.edf: the last channel, EEG O2, holds 48 different values and one in its first 100 samples.
    eeg = pop_readedf(_recording("test.edf"))

    assert eeg["data"].shape == (16, 15360)
    assert len(np.unique(eeg["data"][-1, :100])) == 1
    assert len(eeg["event"]) == 0


_GAPS = Path(__file__).resolve().parent / "data" / "edf_plus_d_gaps.edf"


def _events(eeg: dict) -> list[tuple[str, float, float]]:
    return [(str(event["type"]), float(event["latency"]), float(event["duration"])) for event in eeg["event"]]


def test_pop_readedf_places_a_boundary_at_each_gap_of_an_edf_d_file() -> None:
    """Records of 1 s at 50 Hz that start at 0, 1, 3, 4, 5.25, 6.25, 7.25 and 10.25 s.

    By hand from these time stamps: 1 s is missing before record 3 (first
    sample 101), 0.25 s before record 5 (first sample 201) and 2 s before
    record 8 (first sample 351). A boundary sits half a sample before the
    first sample after its gap and lasts the missing time in samples, not
    rounded, as ``eeg_eegrej`` writes it in EEGLAB.
    """
    from tools.write_edf_plus_d_gaps import edf_plus_d_gaps

    assert _GAPS.read_bytes() == edf_plus_d_gaps()

    eeg = pop_readedf(_GAPS)

    assert eeg["data"].shape == (3, 400)
    assert eeg["srate"] == 50
    # The records are joined: the ramp counts the recorded samples, the true time jumps at each gap.
    np.testing.assert_array_equal(eeg["data"][0], np.arange(1, 401))
    np.testing.assert_array_equal(eeg["data"][1, [99, 100, 199, 200, 349, 350]], [198, 300, 498, 525, 823, 1025])
    assert _events(eeg) == [
        ("boundary", 100.5, 50.0),
        ("stim", 126.0, 0.0),
        ("boundary", 200.5, 12.5),
        ("resp", 226.0, pytest.approx(10.0)),
        ("boundary", 350.5, 100.0),
    ]


def test_pop_readedf_places_no_boundary_before_a_file_that_starts_late(tmp_path: Path) -> None:
    from tools.write_edf_plus_d_gaps import edf_plus_d_gaps

    # Without its first two records the file starts at 3 s: that is the start of the data, not a gap.
    payload = bytearray(edf_plus_d_gaps())
    header, record = 256 * 5, (3 * 50 + 30) * 2
    assert payload[236:244] == b"8       "
    payload[236:244] = b"6       "
    path = tmp_path / "late.edf"
    path.write_bytes(payload[:header] + payload[header + 2 * record :])

    eeg = pop_readedf(path)

    np.testing.assert_array_equal(eeg["data"][0], np.arange(101, 401))
    assert _events(eeg) == [
        ("stim", 26.0, 0.0),
        ("boundary", 100.5, 12.5),
        ("resp", 126.0, pytest.approx(10.0)),
        ("boundary", 250.5, 100.0),
    ]


def test_pop_readedf_counts_a_boundary_in_the_common_rate_of_mixed_rates(tmp_path: Path) -> None:
    from tools.write_edf_plus_d_gaps import edf_plus_d_gaps

    # The ramp is announced at 100 samples per record and the two others at 25: common rate 100 Hz.
    payload = bytearray(edf_plus_d_gaps())
    samples = 256 + 4 * (16 + 80 + 8 + 8 + 8 + 8 + 8 + 80)
    assert payload[samples : samples + 32] == b"50      50      50      30      "
    payload[samples : samples + 24] = b"100     25      25      "

    eeg = pop_readedf(_write(tmp_path / "mixed.edf", payload))

    assert eeg["srate"] == 100
    assert eeg["data"].shape == (3, 800)
    boundaries = [event for event in _events(eeg) if event[0] == "boundary"]
    assert boundaries == [("boundary", 200.5, 100.0), ("boundary", 400.5, 25.0), ("boundary", 700.5, 200.0)]


def test_pop_readedf_places_the_same_boundaries_in_the_bdf_d_twin(tmp_path: Path) -> None:
    from tools.write_edf_plus_d_gaps import edf_plus_d_gaps

    # The same recording with 24-bit samples (BDF+D), where BIOSIG returns the annotation bytes from a wrong offset.
    eeg = pop_readedf(_write(tmp_path / "bdf_plus_d_gaps.bdf", edf_plus_d_gaps(bdf=True)))

    np.testing.assert_array_equal(eeg["data"][0], np.arange(1, 401))
    assert [event for event in _events(eeg) if event[0] == "boundary"] == [
        ("boundary", 100.5, 50.0),
        ("boundary", 200.5, 12.5),
        ("boundary", 350.5, 100.0),
    ]


def test_pop_readedf_boundaries_are_found_among_status_triggers(tmp_path: Path) -> None:
    from eegprep.functions.miscfunc.event_utils import boundary_event_indices
    from tools.write_edf_plus_d_gaps import edf_plus_d_gaps

    # The time channel of the BDF+D twin renamed Status: its changes become numeric triggers.
    payload = edf_plus_d_gaps(bdf=True)
    assert payload.count(b"time".ljust(16)) == 1
    eeg = pop_readedf(_write(tmp_path / "status.bdf", payload.replace(b"time".ljust(16), b"Status".ljust(16))))

    assert eeg["data"].shape == (2, 400)
    assert len(eeg["event"]) > 3
    # As eeg_checkset in EEGLAB, the trigger types become text beside the boundaries, so that these are found.
    assert all(isinstance(event["type"], str) for event in eeg["event"])
    found = [eeg["event"][index] for index in boundary_event_indices(eeg)]
    assert [(event["latency"], event["duration"]) for event in found] == [(100.5, 50.0), (200.5, 12.5), (350.5, 100.0)]


@pytest.mark.parametrize(("last_start", "last_gap"), [(b"+8.265", None), (b"+8.270", 1.0)])
def test_pop_readedf_counts_a_gap_from_one_sample_on(tmp_path: Path, last_start: bytes, last_gap: float | None) -> None:
    from tools.write_edf_plus_d_gaps import edf_plus_d_gaps

    # The last record starts 0.015 s (0.75 sample) or 0.02 s (1 sample) after the end of the one before it.
    payload = edf_plus_d_gaps()
    assert payload.count(b"+10.25") == 1

    eeg = pop_readedf(_write(tmp_path / "short_gap.edf", payload.replace(b"+10.25", last_start)))

    boundaries = [event for event in _events(eeg) if event[0] == "boundary"]
    assert boundaries[:2] == [("boundary", 100.5, 50.0), ("boundary", 200.5, 12.5)]
    assert boundaries[2:] == ([] if last_gap is None else [("boundary", 350.5, pytest.approx(last_gap))])


def test_bids_import_keeps_the_boundaries_of_an_edf_d_file() -> None:
    from eegprep.plugins.EEG_BIDS.raw import load_raw_eeg_file

    eeg, srate, report = load_raw_eeg_file(str(_GAPS), dtype=np.float64)

    assert report["ImporterUsed"] == "read_edf_bdf"
    assert srate == 50
    assert [event for event in _events(eeg) if event[0] == "boundary"] == [
        ("boundary", 100.5, 50.0),
        ("boundary", 200.5, 12.5),
        ("boundary", 350.5, 100.0),
    ]


def _write(path: Path, payload: bytes) -> Path:
    path.write_bytes(payload)
    return path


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


@pytest.mark.parametrize(
    "name,delta,count,total",
    [
        ("test.bdf", -256, 1610, 24339853167.950348),
        ("test.edf", -256, 0, 2432938.6570129395),
        ("test.bdf", 256, 41, 96103687.04422867),
        ("test.edf", 256, 0, 2084778.6675109863),
    ],
)
def test_biosig_header_length(tmp_path, caplog, name, delta, count, total):
    if delta > 0:
        pytest.importorskip("biosig")
    original = _recording(name)
    payload = bytearray(original.read_bytes())
    needed = int(payload[184:192])
    signals = int(payload[252:256])
    announced = needed + delta
    payload[184:192] = f"{announced:<8}".encode()
    if delta > 0:
        payload[needed:needed] = b" " * delta
    path = _write(tmp_path / name, payload)
    message = f"{path} may be corrupted. Its header gives a length of {announced} bytes, but its {signals} channels need {needed} bytes."
    for reader in (pop_readedf, pop_biosig):
        caplog.clear()
        eeg = reader(path)
        assert [r.message for r in caplog.records if "may be corrupted" in r.message] == [message]
        assert eeg["data"].shape == (16, 15360)
        assert len(eeg["event"]) == count
        assert np.abs(eeg["data"]).sum(dtype=np.float64) == total
    if delta > 0:
        caplog.clear()
        reference = pop_biosig(original)
        assert "may be corrupted" not in caplog.text
        np.testing.assert_array_equal(eeg["data"], reference["data"])
        assert eeg["event"] == reference["event"]
        if name == "test.bdf":
            selected = pop_biosig(path, channels=[1, 2, 3])
            assert caplog.text.count("may be corrupted") == 1
            np.testing.assert_array_equal(selected["data"], reference["data"][:3])
            assert selected["event"] == reference["event"]


def test_biosig_short_status_recording(caplog):
    eeg = pop_biosig(_FIXTURES / "ds003343_sub-23_run-03_first2records.bdf")
    assert caplog.text.count("may be corrupted") == 1
    assert eeg["data"].shape == (19, 1000)
    assert eeg["chanlocs"][-1]["labels"] == "TRIG3"
    assert np.abs(eeg["data"]).sum(dtype=np.float64) == 1325353.9753633528
    assert len(eeg["event"]) == 0


def test_biosig_last_marker_channel():
    pytest.importorskip("biosig")
    path = _FIXTURES / "test_edf_stim_channel.edf"
    eeg = pop_biosig(path)
    assert eeg["data"].shape == (24, 1228)
    assert [event["type"] for event in eeg["event"]] == [100] * 12
    kept = pop_biosig(path, importevent="off")
    assert kept["data"].shape == (25, 1228)
    assert len(kept["event"]) == 0


@pytest.mark.parametrize(
    ("low", "high", "codes"),
    [(0, 255, [1.0000152587890625, 2.000030517578125]), (-3276.7, 3276.7, [1, 2])],
)
def test_biosig_trigger_returns_to_zero(tmp_path, low, high, codes):
    pytest.importorskip("biosig")
    highlevel = pytest.importorskip("pyedflib.highlevel")
    path = tmp_path / "trigger.edf"
    headers = [
        highlevel.make_signal_header(
            label, sample_frequency=100, physical_min=lo, physical_max=hi, digital_min=-32767, digital_max=32767
        )
        for label, lo, hi in [("Cz", -100, 100), ("Trigger", low, high)]
    ]
    trigger = np.zeros(300)
    trigger[100:110], trigger[200:210] = 1, 2
    assert highlevel.write_edf(
        str(path), [np.sin(np.arange(300)), trigger], headers, highlevel.make_header(), file_type=0
    )

    eeg = pop_biosig(path)
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == list(zip(codes, [101, 201], strict=True))


def test_biosig_short_edf_annotations(tmp_path):
    highlevel = pytest.importorskip("pyedflib.highlevel")
    path = tmp_path / "annotations.edf"
    headers = highlevel.make_signal_headers([f"E{i}" for i in range(7)], sample_frequency=100)
    header = highlevel.make_header()
    header["annotations"] = [[1.25, 0.1, "cue"]]
    assert highlevel.write_edf(str(path), np.zeros((7, 300)), headers, header, file_type=1)
    payload = bytearray(path.read_bytes())
    needed = int(payload[184:192])
    payload[184:192] = f"{needed - 256:<8}".encode()
    del payload[needed - 256 : needed]
    short = _write(tmp_path / "short.edf", payload)
    eeg = pop_biosig(short)
    assert _events(eeg) == [("cue", 126, 10)]
    pytest.importorskip("biosig")
    reference = pop_biosig(path)
    np.testing.assert_array_equal(eeg["data"], reference["data"])
    assert _events(eeg) == _events(reference)
