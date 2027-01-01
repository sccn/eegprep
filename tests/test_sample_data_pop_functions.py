from __future__ import annotations

import copy
import json
from itertools import product
import warnings
from pathlib import Path

import numpy as np
import pytest
import matplotlib.pyplot as plt

from eegprep.functions.adminfunc.eeg_retrieve import eeg_retrieve
from eegprep.functions.adminfunc.eeg_store import eeg_store
from eegprep.functions.adminfunc.pop_delset import pop_delset
from eegprep.functions.adminfunc.pop_editoptions import pop_editoptions
from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.popfunc._file_io import events_to_records
from eegprep.functions.popfunc.pop_adjustevents import pop_adjustevents
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.popfunc.pop_epoch import pop_epoch
from eegprep.functions.popfunc.pop_expevents import pop_expevents
from eegprep.functions.popfunc.pop_expica import pop_expica
from eegprep.functions.popfunc.pop_export import pop_export
from eegprep.functions.popfunc.pop_fileio import _read_recording, pop_fileio
from eegprep.functions.popfunc.pop_biosig import pop_biosig
from eegprep.functions.popfunc.pop_importdata import pop_importdata
from eegprep.functions.popfunc.pop_importepoch import pop_importepoch
from eegprep.functions.popfunc.pop_importerplab import pop_importerplab
from eegprep.functions.popfunc.pop_importevent import pop_importevent
from eegprep.functions.popfunc.pop_importpres import pop_importpres
from eegprep.functions.popfunc.pop_interp import pop_interp
from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_newset import pop_newset
from eegprep.functions.popfunc.pop_resample import pop_resample
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_rmbase import pop_rmbase
from eegprep.functions.popfunc.pop_runica import pop_runica
from eegprep.functions.popfunc.pop_runscript import pop_runscript
from eegprep.functions.popfunc.pop_saveh import pop_saveh
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.functions.popfunc.pop_writeeeg import pop_writeeeg
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.functions.studyfunc.pop_chanplot import pop_chanplot
from eegprep.functions.studyfunc.pop_precomp import pop_precomp
from eegprep.functions.studyfunc.pop_savestudy import pop_savestudy
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.pop_studyerp import pop_studyerp
from eegprep.functions.studyfunc.pop_studywizard import pop_studywizard
from eegprep.plugins.EEG_BIDS.bids_tools import pop_eventinfo, pop_participantinfo, pop_taskinfo, validate_bids
from eegprep.plugins.EEG_BIDS.pop_exportbids import pop_exportbids
from eegprep.plugins.EEG_BIDS.pop_importbids import pop_importbids
from eegprep.plugins.ICLabel.pop_icflag import DEFAULT_ICFLAG_THRESHOLDS, pop_icflag
from eegprep.plugins.clean_rawdata.clean_artifacts import clean_artifacts
from eegprep.plugins.clean_rawdata.clean_asr import clean_asr
from eegprep.plugins.clean_rawdata.clean_channels import clean_channels
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import pop_clean_rawdata
from tests.eeglab_tests import assert_matlab_equal, assert_matlab_near, eeglab_test
from tests.eeglab_tests.backend import skip_without_matlab_plugin


SAMPLE_SET = Path("sample_data/eeglab_data.set")


@pytest.fixture(scope="module")
def sample_eeg_base():
    return pop_loadset(SAMPLE_SET)


@pytest.fixture
def sample_eeg(sample_eeg_base):
    return copy.deepcopy(sample_eeg_base)


@pytest.fixture(scope="module")
def sample_eeg_with_ica_base(sample_eeg_base):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        eeg, command = pop_runica(copy.deepcopy(sample_eeg_base), maxsteps=1, extended=1, return_com=True)
    assert command == "EEG = pop_runica(EEG, 'icatype', 'runica', 'extended', 1, 'maxsteps', 1);"
    return eeg


@pytest.fixture
def sample_eeg_with_ica(sample_eeg_with_ica_base):
    return copy.deepcopy(sample_eeg_with_ica_base)


def test_pop_loadset_loads_eeglab_sample_data_with_core_fields(sample_eeg_base):
    assert sample_eeg_base["data"].shape == (32, 30504)
    assert sample_eeg_base["nbchan"] == 32
    assert sample_eeg_base["pnts"] == 30504
    assert sample_eeg_base["trials"] == 1
    assert sample_eeg_base["srate"] == 128
    assert sample_eeg_base["setname"] == "Continuous EEG Data"
    assert len(sample_eeg_base["event"]) == 154
    assert sample_eeg_base["event"][0]["type"] == "square"
    assert np.issubdtype(np.asarray(sample_eeg_base["icachansind"]).dtype, np.integer)


def test_pop_loadset_current_suite_info_channel_and_eeg_modes():
    path = Path("sample_data/eeglab_data_epochs_ica.set")
    full = pop_loadset("filename", path.name, "filepath", path.parent)
    info = pop_loadset("filename", path.name, "filepath", path.parent, "loadmode", "info")
    channel = pop_loadset("filename", path.name, "filepath", path.parent, "loadmode", 10)
    from_eeg = pop_loadset("filename", "", "filepath", "", "eeg", full)

    assert full["data"].shape == (32, 384, 80)
    assert info["data"] == "eeglab_data_epochs_ica.fdt"
    assert info["nbchan"] == full["nbchan"]
    assert info["pnts"] == full["pnts"]
    assert info["trials"] == full["trials"]
    assert channel["data"].shape == (1, 384, 80)
    np.testing.assert_array_equal(channel["data"], full["data"][9:10])
    assert channel["datachannel"] == 10
    assert channel["chanlocs"][0]["labels"] == full["chanlocs"][9]["labels"]
    for field in ("icachansind", "icaact", "icaweights", "icasphere", "icawinv"):
        assert np.asarray(channel[field]).size == 0
    np.testing.assert_array_equal(from_eeg["data"], full["data"])


def test_native_import_loads_the_sample_set(sample_eeg_base):
    eeg = _read_recording(SAMPLE_SET)

    assert eeg["data"].shape == sample_eeg_base["data"].shape
    assert eeg["event"][0]["type"] == "square"


def test_recording_import_channel_sample_and_trial_ranges():
    path = Path("sample_data/eeglab_data_epochs_ica.set")
    full = _read_recording(path)
    all_selected = _read_recording(path, channels="1:32", samples=[1, 384])
    selected = _read_recording(path, channels="1:16", trials=[2, 50])

    positional = _read_recording(
        path,
        "channels",
        np.arange(1, 17, dtype=float)[None, :],
        "trials",
        np.array([[2.0, 50.0]]),
    )
    for stop in (384, 100):
        cropped = _read_recording(path, samples=[10, stop])
        np.testing.assert_array_equal(cropped["data"], full["data"][:, 9:stop, :])
        np.testing.assert_array_equal(cropped["times"], full["times"][9:stop])
        expected = [ev for ev in full["event"] if 10 <= ev["latency"] - (ev["epoch"] - 1) * 384 < stop + 1]
        assert len(cropped["event"]) == len(expected)
        np.testing.assert_array_equal(
            [ev["latency"] for ev in cropped["event"]],
            [ev["latency"] - 9 - (ev["epoch"] - 1) * (384 - cropped["pnts"]) for ev in expected],
        )

    np.testing.assert_array_equal(all_selected["data"], full["data"])
    np.testing.assert_array_equal(selected["data"], full["data"][:16, :, 1:50])
    np.testing.assert_array_equal(positional["data"], selected["data"])
    assert selected["data"].shape == (16, 384, 49)
    assert selected["nbchan"] == 16
    assert selected["trials"] == 49


def test_recording_import_rejects_samples_beyond_epoch():
    with pytest.raises(ValueError, match="Choose sample indices from 1 to 384"):
        _read_recording(Path("sample_data/eeglab_data_epochs_ica.set"), samples=[1, 385])


def test_pop_select_keeps_named_sample_channels(sample_eeg):
    original_data = sample_eeg["data"].copy()
    selected, command = pop_select(sample_eeg, channel=["FPz", "F3"], return_com=True)

    assert selected["data"].shape == (2, 30504)
    assert selected["nbchan"] == 2
    assert [chan["labels"] for chan in selected["chanlocs"]] == ["FPz", "F3"]
    np.testing.assert_allclose(selected["data"][0], original_data[0])
    np.testing.assert_allclose(selected["data"][1], original_data[2])
    assert command == "EEG = pop_select( EEG, 'channel', {'FPz' 'F3'});"


@eeglab_test("unittesting_popfunc/pop_select/popfunc_pop_select_wrapperTest.m", "test_test_pop_select")
def test_reference_select_original_time_trials_and_channel(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    eeglab_backend(
        "pop_select", eeg, "time", np.array([[0.5, 1.0]]), "notrial", np.array([[2.0, 3.0, 4.0]]), "nochannel", 31.0
    )


@eeglab_test("unittesting_popfunc/pop_select/popfunc_pop_select_wrapperTest.m", "test_pass_lastsample")
def test_reference_select_point_range_ending_one_sample_before_the_end(eeglab_backend):
    n = 10
    for srate in (100.0, 250.0, 256.0, 500.0, 1000.0):
        eeg = eeglab_backend("eeg_emptyset")
        eeg["data"] = np.arange(n, dtype=float).reshape(1, n)
        eeg["srate"] = srate
        eeg = eeglab_backend("eeg_checkset", eeg)
        for first in (1, 2, 3):
            selected = eeglab_backend("pop_select", eeg, "point", np.array([[first, n - 1]], dtype=float))
            np.testing.assert_array_equal(np.ravel(selected["data"]), np.arange(first - 1, n - 1))
        # a range that ends at the last sample keeps it
        selected = eeglab_backend("pop_select", eeg, "point", np.array([[2.0, n]]))
        np.testing.assert_array_equal(np.ravel(selected["data"]), np.arange(1, n))


def _select_event_float(value) -> float:
    if isinstance(value, np.ndarray):
        value = value.reshape(-1)[0]
    return float(value)


@eeglab_test("unittesting_popfunc/pop_select/popfunc_pop_select_wrapperTest.m", "test_pass_point2lat")
def test_pass_point2lat(eeglab_backend):
    for srate in (300.0, 1024.0, 2048.0, 30000.0):
        for n in (10, 37):
            eeg = eeglab_backend("eeg_emptyset")
            eeg["data"] = np.arange(n, dtype=float).reshape(1, n)
            eeg["srate"] = srate
            eeg = eeglab_backend("eeg_checkset", eeg)

            for first in (1, 2, 3):
                out = eeglab_backend("pop_select", eeg, "point", np.array([[float(first), float(n - 1)]]))
                assert_matlab_equal(out["data"], np.arange(first - 1, n - 1, dtype=float).reshape(1, -1))

            out = eeglab_backend("pop_select", eeg, "point", np.array([[3, n - 1]], dtype=np.int32))
            assert_matlab_equal(out["data"], np.arange(2, n - 1, dtype=float).reshape(1, -1))
            events = events_to_records(out["event"])
            assert len(events) == 2
            assert [_select_event_float(ev["latency"]) for ev in events] == [0.5, n - 2.5]
            assert [_select_event_float(ev["duration"]) for ev in events] == [2.0, 1.0]

            out = eeglab_backend("pop_select", eeg, "point", np.array([[3.0, float(n)]]))
            assert_matlab_equal(out["data"], np.arange(2, n, dtype=float).reshape(1, -1))
            events = events_to_records(out["event"])
            assert len(events) == 1
            assert _select_event_float(events[0]["latency"]) == 0.5
            assert _select_event_float(events[0]["duration"]) == 2.0

            for key in ("nopoint", "rmpoint"):
                out = eeglab_backend("pop_select", eeg, key, np.array([[float(n), float(n)]]))
                assert_matlab_equal(out["data"], np.arange(0, n - 1, dtype=float).reshape(1, -1))

            out = eeglab_backend("pop_select", eeg, "nopoint", np.array([[float(n + 1), float(n + 1)]]))
            assert_matlab_equal(out["data"], np.arange(0, n, dtype=float).reshape(1, -1))

            eeg2 = copy.deepcopy(eeg)
            eeg2["event"] = np.array([[("a", 2.0)]], dtype=[("type", object), ("latency", object)])
            eeg2 = eeglab_backend("eeg_checkset", eeg2, "eventconsistency")
            out = eeglab_backend("pop_select", eeg2, "nopoint", np.array([[2.0, 4.0]]))
            assert_matlab_equal(out["data"], np.r_[0, np.arange(4, n)].astype(float).reshape(1, -1))
            events = events_to_records(out["event"])
            assert len(events) == 1
            assert _select_event_float(events[0]["latency"]) == 1.5
            assert _select_event_float(events[0]["duration"]) == 3.0

    # Removal ranges after the end of continuous data longer than 1 s remove
    # nothing, whatever whole second follows xmax (sccn/eeglab issue 1012). The
    # upstream warning check reads MATLAB's lastwarn, so it stays in test_pop_select.py.
    eegs = {}
    for n in (1000, 1050, 2500):
        eeg = eeglab_backend("eeg_emptyset")
        eeg["data"] = np.arange(n, dtype=float).reshape(1, n)
        eeg["srate"] = 100.0
        eegs[n] = eeglab_backend("eeg_checkset", eeg)

    def _unchanged(n, *args):
        out = eeglab_backend("pop_select", eegs[n], *args)
        assert_matlab_equal(out["data"], np.arange(n, dtype=float).reshape(1, -1))
        assert len(events_to_records(out["event"])) == 0
        assert float(out["xmax"]) == float(eegs[n]["xmax"])

    def _kept(n, kept, *args):
        out = eeglab_backend("pop_select", eegs[n], *args)
        assert_matlab_equal(out["data"], np.asarray(kept, dtype=float).reshape(1, -1))

    for key in ("nopoint", "rmpoint"):
        _unchanged(1000, key, np.array([[1001.0, 1001.0]]))
    for row in ([1051, 1051], [1100, 1100], [1101, 1101]):
        _unchanged(1050, "nopoint", np.array([row], dtype=float))
    for row in ([10.495, 10.6], [10.5, 10.6], [11, 12]):
        _unchanged(1050, "notime", np.array([row], dtype=float))
    _unchanged(1050, "rmtime", np.array([[11.0, 12.0]]))
    _unchanged(1000, "notime", np.array([[10.0, 10.5]]))

    _kept(1000, np.arange(10, 1000), "nopoint", np.array([[1.0, 10.0], [1001.0, 1005.0]]))
    _kept(1000, np.arange(10, 1000), "nopoint", np.array([[1001.0, 1005.0], [1.0, 10.0]]))
    _kept(1050, np.arange(10, 1050), "nopoint", np.array([[1051.0, 1055.0], [1.0, 10.0]]))
    _kept(1050, np.arange(10, 1050), "notime", np.array([[10.5, 10.6], [0.0, 0.09]]))
    _unchanged(1050, "nopoint", np.array([[1051.0, 1055.0], [1101.0, 1105.0]]))

    _kept(1050, np.arange(0, 1039), "nopoint", np.array([[1040.0, 1060.0]]))
    _kept(1050, np.arange(10, 1039), "nopoint", np.array([[1040.0, 1200.0], [1.0, 10.0]]))
    _kept(1050, np.arange(0, 1049), "nopoint", np.array([[1050.0, 1050.0]]))
    # 2499 * (1 / 100) is one ulp above xmax = 24.99, still the last sample.
    last = 2499 * (1 / 100)
    _kept(2500, np.arange(0, 2499), "notime", np.array([[last, last]]))
    with pytest.raises(Exception, match="exceed lower data limits|does not overlap"):
        eeglab_backend("pop_select", eegs[1050], "nopoint", np.array([[-5.0, 0.0]]))

    epoched = eeglab_backend("eeg_emptyset")
    epoched["data"] = np.zeros((1, 100, 3))
    epoched["srate"] = 100.0
    epoched = eeglab_backend("eeg_checkset", epoched)
    for key, row in (("notime", [1.5, 2.0]), ("nopoint", [101.0, 110.0])):
        with pytest.raises(Exception, match="Wrong notime range|does not overlap"):
            eeglab_backend("pop_select", epoched, key, np.array([row]))


def test_pop_select_current_suite_combines_time_trial_and_channel_selection():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")

    selected = pop_select(eeg, time=[0.5, 1.0], notrial=[2, 3, 4], nochannel=[30])

    srate = float(eeg["srate"])
    time0 = int(1.0 - float(eeg["xmin"]) * srate)
    start = time0 + int(round(0.5 * srate)) - 1
    stop = time0 + int(round(srate - 1))
    keep_channels = [index for index in range(eeg["nbchan"]) if index != 30]
    keep_trials = [index for index in range(eeg["trials"]) if index not in {1, 2, 3}]
    expected = eeg["data"][keep_channels, start:stop, :][:, :, keep_trials]
    np.testing.assert_array_equal(selected["data"], expected)
    assert selected["nbchan"] == eeg["nbchan"] - 1
    assert selected["trials"] == eeg["trials"] - 3
    assert selected["xmin"] == 0.5
    assert selected["xmax"] == 127 / 128


def test_pop_resample_halves_sample_rate_and_event_latencies(sample_eeg):
    resampled, command = pop_resample(sample_eeg, 64, return_com=True)

    assert resampled["srate"] == 64
    assert resampled["pnts"] == 15252
    assert resampled["data"].shape == (32, 15252)
    assert len(resampled["event"]) == len(sample_eeg["event"])
    assert resampled["event"][0]["latency"] == pytest.approx((sample_eeg["event"][0]["latency"] - 1) * 0.5 + 1)
    assert resampled["icaact"].size == 0
    assert command == "EEG = pop_resample( EEG, 64);"


def test_pop_reref_average_references_sample_data_without_nonfinite_values(sample_eeg):
    reref, command = pop_reref(sample_eeg, [], return_com=True)

    assert reref["ref"] == "average"
    assert reref["data"].shape == sample_eeg["data"].shape
    assert np.isfinite(reref["data"]).all()
    np.testing.assert_allclose(reref["data"].mean(axis=0), 0, atol=1e-5)
    assert command == "EEG = pop_reref( EEG, []);"


def test_pop_epoch_extracts_square_locked_sample_epochs(sample_eeg):
    epoched, command = pop_epoch(sample_eeg, ["square"], [-0.1, 0.2], return_com=True)

    assert epoched["trials"] == 80
    assert epoched["pnts"] == 39
    assert epoched["data"].shape == (32, 39, 80)
    assert epoched["xmin"] == pytest.approx(-0.1, abs=1 / sample_eeg["srate"])
    assert epoched["xmax"] == pytest.approx(0.2, abs=1 / sample_eeg["srate"])
    assert len(epoched["epoch"]) == 80
    assert command == "EEG = pop_epoch( EEG, { 'square' }, [-0.1 0.2]);"


def test_pop_adjustevents_shifts_only_requested_sample_event_type(sample_eeg):
    first_square = next(event for event in sample_eeg["event"] if event["type"] == "square")
    first_rt = next(event for event in sample_eeg["event"] if event["type"] == "rt")

    adjusted, command = pop_adjustevents(sample_eeg, addms=10, eventtypes=["square"], force="on", return_com=True)
    adjusted_square = next(event for event in adjusted["event"] if event["type"] == "square")
    adjusted_rt = next(event for event in adjusted["event"] if event["type"] == "rt")

    assert adjusted_square["latency"] == pytest.approx(first_square["latency"] + 1.28)
    assert adjusted_rt["latency"] == pytest.approx(first_rt["latency"])
    assert "'eventtypes', {'square'}" in command


def test_pop_chanevent_adds_edges_from_sample_channel_without_deleting_channel(sample_eeg):
    imported, command = pop_chanevent(
        sample_eeg,
        1,
        "oper",
        "X>0",
        "edge",
        "leading",
        "delchan",
        "off",
        "delevent",
        "off",
        return_com=True,
    )

    assert imported["nbchan"] == sample_eeg["nbchan"]
    assert imported["data"].shape == sample_eeg["data"].shape
    assert len(imported["event"]) > len(sample_eeg["event"])
    assert len(imported["urevent"]) > len(sample_eeg["urevent"])
    assert "pop_chanevent" in command


def test_pop_chanevent_deleted_channel_is_removed_from_ica_fields(sample_eeg):
    eeg = copy.deepcopy(sample_eeg)
    nbchan = int(eeg["nbchan"])
    eeg["icaweights"] = np.random.default_rng(0).standard_normal((nbchan, nbchan))
    eeg["icasphere"] = np.eye(nbchan)
    eeg["icawinv"] = np.linalg.pinv(eeg["icaweights"])
    eeg["icachansind"] = np.arange(nbchan)

    imported = pop_chanevent(eeg, nbchan, "oper", "X>0", "edge", "leading", "delevent", "off")

    assert imported["nbchan"] == nbchan - 1
    assert imported["icaweights"].shape[1] == nbchan - 1
    assert np.array_equal(imported["icachansind"], np.arange(nbchan - 1))


def test_pop_chanevent_deletes_the_event_channel_of_a_dataset_with_ica(sample_eeg_with_ica):
    imported = pop_chanevent(sample_eeg_with_ica, 32, "edge", "leading", "delevent", "off")

    assert imported["nbchan"] == 31
    assert len(imported["event"]) > len(sample_eeg_with_ica["event"])


def test_pop_reref_can_drop_a_reference_channel_of_a_partial_ica(sample_eeg):
    # pop_reref.m:433-437 empties the weights and leaves icachansind as it was.
    sample_eeg["icachansind"] = np.arange(22, 32)
    sample_eeg["icaweights"] = sample_eeg["icasphere"] = sample_eeg["icawinv"] = np.eye(10)

    rereferenced = pop_reref(sample_eeg, [32])

    assert rereferenced["nbchan"] == 31
    assert rereferenced["icaweights"].size == 0


def test_pop_interp_reconstructs_selected_sample_channel_without_runtime_warnings(sample_eeg):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        interpolated = pop_interp(sample_eeg, [1], "spherical")

    assert interpolated["data"].shape == sample_eeg["data"].shape
    assert np.isfinite(interpolated["data"]).all()
    assert not np.array_equal(interpolated["data"][0], sample_eeg["data"][0])
    np.testing.assert_allclose(interpolated["data"][1:], sample_eeg["data"][1:])


def test_pop_clean_rawdata_all_criteria_off_preserves_sample_data_shape(sample_eeg):
    options = {
        "FlatlineCriterion": "off",
        "Highpass": "off",
        "ChannelCriterion": "off",
        "LineNoiseCriterion": "off",
        "BurstCriterion": "off",
        "WindowCriterion": "off",
    }

    cleaned, command = pop_clean_rawdata(sample_eeg, return_com=True, **options)

    assert cleaned["data"].shape == sample_eeg["data"].shape
    assert cleaned["nbchan"] == sample_eeg["nbchan"]
    assert cleaned["pnts"] == sample_eeg["pnts"]
    assert "'FlatlineCriterion', 'off'" in command


def test_clean_channels_removes_sample_bad_channels_without_warning_noise(sample_eeg, caplog):
    caplog.set_level("WARNING")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cleaned = clean_channels(sample_eeg)

    assert cleaned["data"].shape == (30, 30504)
    assert cleaned["nbchan"] == 30
    assert np.isfinite(cleaned["data"]).all()
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]


def test_clean_windows_removes_sample_bad_periods_without_warning_noise(sample_eeg, caplog):
    caplog.set_level("WARNING")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cleaned, sample_mask = clean_windows(sample_eeg)

    assert cleaned["data"].shape == (32, 26242)
    assert cleaned["pnts"] == int(np.count_nonzero(sample_mask))
    assert sample_mask.shape == (30504,)
    assert np.isfinite(cleaned["data"]).all()
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]


def test_clean_asr_uses_sample_calibration_windows_without_warning_noise(sample_eeg, caplog):
    caplog.set_level("WARNING")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cleaned = clean_asr(sample_eeg)

    assert cleaned["data"].shape == sample_eeg["data"].shape
    assert cleaned["nbchan"] == sample_eeg["nbchan"]
    assert np.isfinite(cleaned["data"]).all()
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]


def test_clean_artifacts_default_runs_on_sample_data_without_warning_noise(sample_eeg, caplog):
    caplog.set_level("WARNING")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cleaned, hp, bur, removed_channels = clean_artifacts(sample_eeg)

    assert cleaned["data"].shape == (30, 30504)
    assert hp["data"].shape[1] == 30504
    assert bur["data"].shape == (30, 30504)
    assert removed_channels.shape == (32,)
    assert int(np.count_nonzero(removed_channels)) == 2
    assert np.isfinite(cleaned["data"]).all()
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]


def test_pop_clean_rawdata_gui_defaults_run_on_sample_data_without_warning_noise(sample_eeg, caplog):
    class Renderer:
        def run(self, spec, initial_values=None):
            return {control.tag: control.value for control in spec.controls if control.tag is not None}

    caplog.set_level("WARNING")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cleaned, command = pop_clean_rawdata(sample_eeg, gui=True, renderer=Renderer(), return_com=True)

    assert cleaned["nbchan"] == 30
    assert cleaned["pnts"] < 30504
    assert np.isfinite(cleaned["data"]).all()
    assert "'BurstRejection', 'on'" in command
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]


def test_pop_clean_rawdata_riemannian_asr_runs_on_sample_data_without_warning_noise(sample_eeg, caplog):
    caplog.set_level("WARNING")

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        cleaned, command = pop_clean_rawdata(
            sample_eeg,
            return_com=True,
            Distance="Riemannian",
            BurstCriterion=20,
            BurstRejection="off",
            WindowCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            FlatlineCriterion="off",
        )

    assert cleaned["data"].shape == sample_eeg["data"].shape
    assert np.isfinite(cleaned["data"]).all()
    assert "'Distance', 'Riemannian'" in command
    assert not [record for record in caplog.records if record.levelname in {"WARNING", "ERROR"}]


def test_pop_clean_rawdata_rejects_unknown_distance_before_asr(sample_eeg):
    with pytest.raises(ValueError, match="Distance"):
        pop_clean_rawdata(
            sample_eeg,
            Distance="euclidiann",
            BurstCriterion=20,
            BurstRejection="off",
            WindowCriterion="off",
            Highpass="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            FlatlineCriterion="off",
        )


def test_pop_rmbase_zeroes_selected_sample_baseline_channels(sample_eeg):
    baseline = pop_rmbase(sample_eeg, pointrange=range(1, 21), chanlist=[1, 2])

    assert baseline["data"].shape == sample_eeg["data"].shape
    assert np.nanmean(baseline["data"][0, :20]) == pytest.approx(0, abs=1e-5)
    assert np.nanmean(baseline["data"][1, :20]) == pytest.approx(0, abs=1e-5)
    np.testing.assert_allclose(baseline["data"][2], sample_eeg["data"][2])


def test_pop_runica_one_step_returns_finite_sample_decomposition(sample_eeg_with_ica):
    assert sample_eeg_with_ica["icaweights"].shape == (32, 32)
    assert sample_eeg_with_ica["icasphere"].shape == (32, 32)
    assert sample_eeg_with_ica["icawinv"].shape == (32, 32)
    assert sample_eeg_with_ica["icaact"].shape == (32, 30504)
    assert np.isfinite(sample_eeg_with_ica["icaweights"]).all()
    assert np.isfinite(sample_eeg_with_ica["icasphere"]).all()
    assert np.isfinite(sample_eeg_with_ica["icawinv"]).all()
    assert np.isfinite(sample_eeg_with_ica["icaact"]).all()


def test_pop_subcomp_removes_requested_sample_component(sample_eeg_with_ica):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        out, command = pop_subcomp(sample_eeg_with_ica, [1], return_com=True)

    assert out["data"].shape == sample_eeg_with_ica["data"].shape
    assert out["icaweights"].shape == (31, 32)
    assert out["icawinv"].shape == (32, 31)
    assert np.isfinite(out["data"]).all()
    assert command == "EEG = pop_subcomp(EEG, [1], 0, 0);"


def test_pop_subcomp_empty_component_list_tolerates_an_empty_reject_array(sample_eeg_with_ica):
    eeg = copy.deepcopy(sample_eeg_with_ica)
    eeg["reject"] = np.array([])

    out = pop_subcomp(eeg, [], gui=False)

    np.testing.assert_allclose(out["data"], sample_eeg_with_ica["data"])


@pytest.mark.parametrize(
    ("components", "expected_warning"),
    [
        (list(range(1, 33)), "all components retained, no rejection performed"),
        ([], "No components specified, no rejection performed"),
    ],
)
def test_pop_subcomp_warns_when_no_components_are_removed(components, expected_warning, caplog):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    if not components:
        eeg["reject"] = {"gcompreject": []}
    data = eeg["data"].copy()
    weights = eeg["icaweights"].copy()

    with caplog.at_level("WARNING", logger=pop_subcomp.__module__):
        out, com = pop_subcomp(eeg, components, 0, 1, return_com=True)

    assert com == ""
    np.testing.assert_array_equal(out["data"], data)
    np.testing.assert_array_equal(out["icaweights"], weights)
    messages = [
        record.getMessage()
        for record in caplog.records
        if record.name == pop_subcomp.__module__ and record.levelname == "WARNING"
    ]
    assert messages == [expected_warning]


def test_pop_icflag_flags_sample_components_with_iclabel_probabilities(sample_eeg_with_ica):
    eeg = copy.deepcopy(sample_eeg_with_ica)
    classes = np.zeros((eeg["icaweights"].shape[0], 7), dtype=float)
    classes[:, 0] = 0.8
    classes[0, 1] = 0.95
    classes[1, 2] = 0.96
    eeg.setdefault("etc", {})["ic_classification"] = {
        "ICLabel": {
            "classifications": classes,
        }
    }

    out, command = pop_icflag(eeg, DEFAULT_ICFLAG_THRESHOLDS, return_com=True)

    np.testing.assert_array_equal(out["reject"]["gcompreject"][:3], [1, 1, 0])
    assert "pop_icflag" in command


@eeglab_test("unittesting_popfunc/pop_expica/popfunc_pop_expica_wrapperTest.m", "test_pass_inv_file")
@eeglab_test("unittesting_popfunc/pop_expica/popfunc_pop_expica_wrapperTest.m", "test_pass_weights_file")
def test_reference_expica_original_recording_and_ascii_outputs(
    eeglab_backend, eeglab_suite_root, eeglab_working_directory
):
    for mode, filename in (("inv", "test_inv.ica.txt"), ("weights", "test_weights.ica.txt")):
        eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "unittesting_popfunc/pop_expica/test_ica.set"), "")
        command = eeglab_backend("pop_expica", eeg, mode, filename)
        path = eeglab_working_directory / filename
        # Preserve the source's conditional oracle: a cancelled operation did
        # not verify exported values; do not claim it did by adding assertions.
        if np.asarray(command).size and command != "":
            data = np.loadtxt(path, ndmin=2)
            expected = eeg["icawinv"] if mode == "inv" else eeg["icaweights"] @ eeg["icasphere"]
            assert_matlab_near(data, expected)
        path.unlink(missing_ok=True)


def test_pop_expica_exports_sample_ica_matrices(sample_eeg_with_ica, tmp_path):
    weights_file = tmp_path / "sample_weights.tsv"
    inverse_file = tmp_path / "sample_inverse.tsv"

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        weights_command = pop_expica(sample_eeg_with_ica, "weights", weights_file)
        inverse_command = pop_expica(sample_eeg_with_ica, "inv", inverse_file)

    exported_weights = np.loadtxt(weights_file)
    exported_inverse = np.loadtxt(inverse_file)
    np.testing.assert_allclose(
        exported_weights,
        finite_matmul(sample_eeg_with_ica["icaweights"], sample_eeg_with_ica["icasphere"]),
    )
    np.testing.assert_allclose(exported_inverse, sample_eeg_with_ica["icawinv"])
    assert "pop_expica" in weights_command
    assert "'inv'" in inverse_command


def test_pop_export_writes_sample_data_table(tmp_path, sample_eeg):
    output_file = tmp_path / "sample_export.tsv"

    command = pop_export(sample_eeg, output_file, "transpose", "on")

    lines = output_file.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("Time\tFPz\tEOG1\tF3")
    assert len(lines) == sample_eeg["pnts"] + 1
    assert "pop_export" in command


def test_pop_export_applies_expression_to_sample_data(tmp_path, sample_eeg):
    output_file = tmp_path / "sample_export_expr.tsv"

    command = pop_export(
        sample_eeg, output_file, "transpose", "on", "expr", "x = np.clip(x * 2, a_min=-100, a_max=100)"
    )

    table = np.loadtxt(output_file, delimiter="\t", skiprows=1)
    assert table[0, 1] == pytest.approx(float(np.clip(sample_eeg["data"][0, 0] * 2, -100, 100)))
    assert "'expr', 'x = np.clip(x * 2, a_min=-100, a_max=100)'" in command


def test_pop_export_rejects_unsafe_expression_calls(tmp_path, sample_eeg):
    with pytest.raises(ValueError, match="keyword argument"):
        pop_export(sample_eeg, tmp_path / "keyword.tsv", "expr", "np.clip(x, a_min=0, a_max=1, out=x)")
    with pytest.raises(ValueError, match="power exponents"):
        pop_export(sample_eeg, tmp_path / "power.tsv", "expr", "x ** 999")


def test_pop_export_writes_sample_ica_activity_when_icaact_is_missing(sample_eeg_with_ica, tmp_path):
    output_file = tmp_path / "sample_ica.tsv"
    eeg = copy.deepcopy(sample_eeg_with_ica)
    eeg["icaact"] = np.array([])

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        command = pop_export(eeg, output_file, "ica", "on", "transpose", "on")

    lines = output_file.read_text(encoding="utf-8").splitlines()
    assert lines[0].startswith("Time\t")
    assert len(lines) == eeg["pnts"] + 1
    assert "pop_export" in command


def test_pop_expevents_writes_all_sample_events(tmp_path, sample_eeg):
    output_file = tmp_path / "sample_events.tsv"

    command = pop_expevents(sample_eeg, output_file)

    lines = output_file.read_text(encoding="utf-8").splitlines()
    header = lines[0].split("\t")
    assert header[0] == "number"
    assert "urevent" in header
    assert len(lines) == len(sample_eeg["event"]) + 1
    assert "square" in lines[1]
    # Exported urevent is 1-based like EEGLAB; in memory it is 0-based.
    urevent_index = header.index("urevent")
    exported_urevents = [int(float(line.split("\t")[urevent_index])) for line in lines[1:]]
    assert exported_urevents == [int(event["urevent"]) + 1 for event in sample_eeg["event"]]
    assert exported_urevents[0] == 1
    assert "pop_expevents" in command


def test_pop_importdata_loads_exported_sample_slice(tmp_path, sample_eeg):
    data_file = tmp_path / "sample_slice.tsv"
    np.savetxt(data_file, sample_eeg["data"][:2, :12], delimiter="\t")

    imported, command = pop_importdata("data", data_file, "srate", sample_eeg["srate"], return_com=True)

    assert imported["data"].shape == (2, 12)
    assert imported["srate"] == sample_eeg["srate"]
    np.testing.assert_allclose(imported["data"], sample_eeg["data"][:2, :12])
    assert "pop_importdata" in command


def test_pop_importevent_replaces_sample_events_from_table(tmp_path, sample_eeg):
    events_file = tmp_path / "events.tsv"
    events_file.write_text("type\tlatency\tduration\nnewstim\t10\t0\n", encoding="utf-8")

    imported, command = pop_importevent(
        sample_eeg, "event", events_file, "timeunit", np.nan, "append", "no", return_com=True
    )

    assert len(imported["event"]) == 1
    assert imported["event"][0]["type"] == "newstim"
    assert imported["event"][0]["latency"] == 10
    assert len(imported["urevent"]) == 1
    assert "pop_importevent" in command


def test_pop_importerplab_maps_sample_events(tmp_path, sample_eeg):
    sample_eeg['event'] = [dict(event, type=index + 1) for index, event in enumerate(sample_eeg['event'])]
    event_file = tmp_path / "erplab_events.txt"
    codes = sorted({float(event['type']) for event in sample_eeg['event']})
    event_file.write_text('\n'.join(f'{code} "Event {code}" {index}' for index, code in enumerate(codes, 1)))
    bin_file = tmp_path / 'bins.txt'
    bin_file.write_text('b1 = (1) label First\n')

    imported, command = pop_importerplab(sample_eeg, event_file, bin_file, return_com=True)

    assert len(imported['event']) == len(sample_eeg['event'])
    assert imported["event"][0]["type"] == sample_eeg['event'][0]['type']
    assert imported["event"][0]["latency"] == sample_eeg['event'][0]['latency']
    assert imported['event'][0]['newtype'] == f"Event {float(sample_eeg['event'][0]['type'])}"
    assert "pop_importerplab" in command


def test_pop_importpres_imports_sample_event_table(tmp_path, sample_eeg):
    event_file = tmp_path / "presentation.log"
    event_file.write_text("prestim 14\n", encoding="utf-8")

    imported, command = pop_importpres(sample_eeg, event_file, return_com=True)

    assert imported["event"][0]["type"] == "prestim"
    assert imported["event"][0]["latency"] == 14
    assert "pop_importpres" in command


def test_pop_importepoch_updates_sample_epoch_metadata(tmp_path, sample_eeg):
    epoched, _command = pop_epoch(sample_eeg, ["square"], [-0.1, 0.2], return_com=True)
    epoch_file = tmp_path / "epoch_metadata.tsv"
    rows = ["condition"] + [f"square_{index}" for index in range(1, int(epoched["trials"]) + 1)]
    epoch_file.write_text("\n".join(rows) + "\n", encoding="utf-8")

    imported, command = pop_importepoch(epoched, epoch_file, ['condition'], headerlines=1, return_com=True)

    assert len(imported["epoch"]) == epoched["trials"]
    assert imported["epoch"][0]["condition"] == "square_1"
    assert imported["event"].size == epoched["trials"]
    assert all(event["type"] == "TLE" for event in imported["event"])
    assert "pop_importepoch" in command


def test_pop_saveset_current_suite_onefile_and_twofiles_roundtrip(tmp_path):
    source = pop_loadset("sample_data/eeglab_data_epochs_ica.set")

    for check in ("off", "on"):
        saved = pop_saveset(
            copy.deepcopy(source),
            "filename",
            f"onefile_{check}.set",
            "filepath",
            tmp_path,
            "check",
            check,
            "savemode",
            "onefile",
        )
        loaded = pop_loadset(saved["filename"], "filepath", saved["filepath"])
        np.testing.assert_array_equal(loaded["data"], source["data"])
        assert loaded["setname"] == source["setname"]
        assert len(loaded["event"]) == len(source["event"])
        assert np.issubdtype(np.asarray(loaded["icachansind"]).dtype, np.integer)
        assert np.asarray(loaded["datfile"]).size == 0

    saved = pop_saveset(
        copy.deepcopy(source),
        "filename",
        "twofiles.set",
        "filepath",
        tmp_path,
        "check",
        "off",
        "savemode",
        "twofiles",
    )
    loaded = pop_loadset(saved["filename"], "filepath", saved["filepath"])
    np.testing.assert_array_equal(loaded["data"], source["data"])
    assert loaded["setname"] == source["setname"]
    assert len(loaded["event"]) == len(source["event"])
    assert np.issubdtype(np.asarray(loaded["icachansind"]).dtype, np.integer)
    assert loaded["datfile"] == "twofiles.fdt"
    assert (tmp_path / "twofiles.fdt").exists()


def test_pop_study_records_sample_dataset_info(sample_eeg):
    study, alleeg, command = pop_study(None, [sample_eeg], name="Sample study", return_com=True)

    assert study["name"] == "Sample study"
    assert study["datasetinfo"][0]["index"] == 1
    assert study["datasetinfo"][0]["setname"] == sample_eeg["setname"]
    assert alleeg[0]["data"].shape == sample_eeg["data"].shape
    assert command.startswith("[STUDY ALLEEG] = std_editset(")


def test_pop_studyerp_marks_sample_study_as_erp(sample_eeg):
    study, alleeg, command = pop_studyerp([sample_eeg], return_com=True)

    assert study["name"] == "Simple ERP STUDY"
    assert study["design"][0]["name"] == "ERP"
    assert alleeg[0]["data"].shape == sample_eeg["data"].shape
    assert command == "[STUDY ALLEEG] = pop_studyerp(ALLEEG);"


def test_pop_savestudy_and_pop_loadstudy_roundtrip_sample_study(tmp_path, sample_eeg):
    study, _alleeg = pop_study(None, [sample_eeg], name="Sample study")

    saved, _datasets, save_command = pop_savestudy(study, sample_eeg, tmp_path / "sample.study")
    loaded, loaded_alleeg, load_command = pop_loadstudy(tmp_path / "sample.study", return_com=True)

    assert saved["filename"] == "sample.study"
    assert loaded["name"] == "Sample study"
    assert loaded["datasetinfo"][0]["setname"] == sample_eeg["setname"]
    assert loaded_alleeg[0]["data"].shape == sample_eeg["data"].shape
    assert "pop_savestudy" in save_command
    assert "pop_loadstudy" in load_command


def test_pop_precomp_and_chanplot_work_on_sample_study(sample_eeg):
    study, alleeg = pop_study(None, [sample_eeg], name="Sample study")

    study, alleeg, precomp_command = pop_precomp(study, alleeg, "channels", spec="on", return_com=True)
    study, plot_command, figure = pop_chanplot(study, alleeg, channels=[1], measure="spec", return_com=True)

    assert study["changrp"][0]["specdata"]
    assert precomp_command.startswith("STUDY, ALLEEG = pop_precomp(")
    assert "measure='spec'" in plot_command
    plt.close(figure)


def test_pop_studywizard_builds_study_from_saved_sample_set(tmp_path, sample_eeg):
    set_file = tmp_path / "sample.set"
    pop_saveset(sample_eeg, str(set_file))

    study, alleeg, command = pop_studywizard([str(set_file)], return_com=True)

    assert study["datasetinfo"][0]["index"] == 1
    assert study["datasetinfo"][0]["setname"] == sample_eeg["setname"]
    assert alleeg[0]["data"].shape == sample_eeg["data"].shape
    assert command.startswith("[STUDY ALLEEG] = std_editset(")
    assert "'subject'" in command


@eeglab_test("unittesting_popfunc/pop_saveh/popfunc_pop_saveh_wrapperTest.m", "test_test_pop_saveh")
def test_reference_saveh_original_global_and_recording_history(
    eeglab_backend, eeglab_suite_root, eeglab_working_directory
):
    commands = np.array([[f"command {index};"] for index in range(1, 5)], dtype=object)
    filename = "eeglabhist.m"
    eeglab_backend("pop_saveh", commands, filename, str(eeglab_working_directory), nargout=0)
    (eeglab_working_directory / filename).unlink(missing_ok=True)
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    eeglab_backend("pop_saveh", eeg["history"], filename, str(eeglab_working_directory), nargout=0)
    (eeglab_working_directory / filename).unlink(missing_ok=True)


def test_pop_saveh_writes_sample_history_commands(tmp_path):
    command = pop_saveh(
        ["EEG = pop_loadset('sample_data/eeglab_data.set');", "EEG = pop_reref( EEG, []);"],
        "sample_hist.m",
        tmp_path,
    )

    lines = (tmp_path / "sample_hist.m").read_text(encoding="utf-8").splitlines()
    assert "EEG = pop_loadset('sample_data/eeglab_data.set');" in lines
    assert "EEG = pop_reref( EEG, []);" in lines
    assert lines.index("EEG = pop_loadset('sample_data/eeglab_data.set');") < lines.index("EEG = pop_reref( EEG, []);")
    assert "pop_saveh" in command


@pytest.mark.gui
@eeglab_test("unittesting_popfunc/pop_runscript/popfunc_pop_runscript_wrapperTest.m", "test_test_pop_runscript")
def test_reference_runscript_original_sample_script(eeglab_backend, eeglab_suite_root, request):
    # readcontsamplefile runs in the base workspace here and opens/redraws EEGLAB.
    eeglab_backend("pop_runscript", str(eeglab_suite_root / "readcontsamplefile.m"), nargout=0)
    if request.config.getoption("--eeglab-backend") == "matlab":
        engine = request.getfixturevalue("eeglab_matlab_engine")
        engine.close(nargout=0)
        engine.eval("clear global;", nargout=0)
    else:
        plt.close()
    eeglab_backend("pop_runscript", "notexist.mm", nargout=0)


def test_pop_runscript_can_modify_sample_workspace_namespace(sample_eeg, tmp_path):
    script_file = tmp_path / "rename_sample.py"
    namespace = {"EEG": sample_eeg}
    script_file.write_text("EEG['setname'] = 'scripted sample'\n", encoding="utf-8")

    command = pop_runscript(script_file, namespace)

    assert namespace["EEG"]["setname"] == "scripted sample"
    assert "pop_runscript" in command


def test_pop_writeeeg_current_suite_edf_bdf_and_gdf_roundtrip(tmp_path, sample_eeg):
    eeg = copy.deepcopy(sample_eeg)
    eeg["data"] = eeg["data"][:2, :256]
    eeg["nbchan"] = 2
    eeg["pnts"] = 256
    eeg["xmax"] = (eeg["pnts"] - 1) / eeg["srate"]
    eeg["times"] = np.arange(eeg["pnts"]) / eeg["srate"] * 1000
    eeg["chanlocs"] = eeg["chanlocs"][:2]
    eeg["event"] = []

    for suffix in ("edf", "bdf", "gdf"):
        output = tmp_path / f"sample.{suffix}"
        command = pop_writeeeg(eeg, output, "TYPE", suffix.upper())
        imported = pop_biosig(output)
        stored_ranges = np.ceil(np.max(eeg["data"], axis=1)) - np.floor(np.min(eeg["data"], axis=1))
        if suffix == "gdf":
            quantization = np.finfo(np.float64).eps * max(1, float(np.max(np.abs(eeg["data"]))))
        else:
            quantization = np.max(stored_ranges) / (65_535 if suffix == "edf" else 16_777_215)

        assert output.exists()
        assert imported["data"].shape == eeg["data"].shape
        assert imported["srate"] == eeg["srate"]
        np.testing.assert_allclose(imported["data"], eeg["data"], rtol=0, atol=quantization * 1.1)
        assert f"'TYPE', '{suffix.upper()}'" in command


def test_pop_exportbids_writes_valid_bids_dataset_from_sample(tmp_path, sample_eeg):
    root, command = pop_exportbids(sample_eeg, tmp_path / "bids", return_com=True)
    report = validate_bids(root)

    assert report["errors"] == []
    assert (Path(root) / "dataset_description.json").exists()
    assert list((Path(root) / "sub-01" / "eeg").glob("*_eeg.set"))
    assert "pop_exportbids" in command


def test_pop_importbids_reads_sample_bids_export(tmp_path, sample_eeg):
    root, _command = pop_exportbids(sample_eeg, tmp_path / "bids", return_com=True)

    _study, datasets, command = pop_importbids(root, return_com=True)
    imported = datasets[0]

    assert imported["data"].shape == sample_eeg["data"].shape
    assert imported["event"][0]["type"] == sample_eeg["event"][0]["type"]
    assert "pop_importbids" in command


def test_pop_importbids_sets_task_on_datasets_and_datasetinfo(tmp_path, sample_eeg):
    root = tmp_path / "bids"
    root.mkdir()
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "Multi-task study", "BIDSVersion": "1.9.0"}),
        encoding="utf-8",
    )
    expected = {"sub-01": "rest", "sub-02": "oddball", "sub-03": "007", "sub-04": "go-nogo"}
    participants = "\n".join(["participant_id", *expected]) + "\n"
    (root / "participants.tsv").write_text(participants, encoding="utf-8")
    for subject, task in expected.items():
        eeg_dir = root / subject / "eeg"
        eeg_dir.mkdir(parents=True)
        eeg = copy.deepcopy(sample_eeg)
        eeg["subject"] = subject
        eeg.pop("task", None)
        pop_saveset(eeg, str(eeg_dir / f"{subject}_task-{task}_eeg.set"))

    out = tmp_path / "out"
    study, alleeg = pop_importbids(root, outputdir=out)

    assert {eeg["subject"]: eeg.get("task") for eeg in alleeg} == expected
    assert {info["subject"]: info.get("task") for info in study["datasetinfo"]} == expected

    reloaded_study, reloaded_alleeg = pop_loadstudy(Path(study["filepath"]) / study["filename"])
    assert {eeg["subject"]: eeg.get("task") for eeg in reloaded_alleeg} == expected
    assert {info["subject"]: info.get("task") for info in reloaded_study["datasetinfo"]} == expected


def test_pop_load_frombids_reads_sample_bids_eeg_file(tmp_path, sample_eeg):
    root, _command = pop_exportbids(sample_eeg, tmp_path / "bids", return_com=True)
    eeg_file = next((Path(root) / "sub-01" / "eeg").glob("*_eeg.set"))

    imported = pop_load_frombids(str(eeg_file), verbose=False)

    assert imported["data"].shape == sample_eeg["data"].shape
    assert imported["event"][0]["type"] == sample_eeg["event"][0]["type"]


def test_eeg_store_retrieve_newset_and_delset_use_sample_dataset_indices(sample_eeg):
    alleeg, current, current_set = eeg_store(None, sample_eeg, 0)
    retrieved, alleeg, retrieved_set = eeg_retrieve(alleeg, 1)
    alleeg, current, current_set, newset_command = pop_newset(
        alleeg, retrieved, current_set, "setname", "Stored sample", "overwrite", "on"
    )
    alleeg, del_command = pop_delset(alleeg, 1)

    assert current["data"].shape == sample_eeg["data"].shape
    assert current_set == 1
    assert retrieved["data"].shape == sample_eeg["data"].shape
    assert retrieved_set == 1
    assert newset_command == (
        "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'setname', 'Stored sample', 'overwrite', 'on', 'gui', 'off');"
    )
    assert alleeg == [{}]
    assert del_command == "ALLEEG = pop_delset( ALLEEG, [1] );"


def test_pop_editoptions_and_bids_metadata_helpers_are_history_recording(sample_eeg):
    options = {"option_allmenus": 0}

    edit_command = pop_editoptions(options, option_allmenus=True)
    eeg, task_command = pop_taskinfo(sample_eeg, TaskName="sample-task")
    eeg, participant_command = pop_participantinfo(eeg, participant_id="sub-01")
    eeg, event_command = pop_eventinfo(eeg, trial_type="square")

    assert options["option_allmenus"] == 1
    assert eeg["etc"]["bids"]["task"]["TaskName"] == "sample-task"
    assert eeg["etc"]["bids"]["participant"]["participant_id"] == "sub-01"
    assert eeg["etc"]["bids"]["event"]["trial_type"] == "square"
    assert edit_command == "pop_editoptions('option_allmenus', 1);"
    assert "pop_taskinfo" in task_command
    assert "pop_participantinfo" in participant_command
    assert "pop_eventinfo" in event_command


@eeglab_test("eeglab_tests_wrapperTest.m", "test_readcontsamplefile")
def test_upstream_readcontsamplefile(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"))
    assert eeg["data"].shape == (32, 30504)
    assert np.asarray(eeg["srate"]).item() == 128


@eeglab_test("eeglab_tests_wrapperTest.m", "test_readepochsamplefile")
@eeglab_test("unittesting_popfunc/pop_loadset/popfunc_pop_loadset_wrapperTest.m", "test_test_pop_loadset")
def test_upstream_pop_loadset_four_modes(eeglab_backend, eeglab_suite_root):
    directory = str(eeglab_suite_root / "eeglab/sample_data")
    args = ("filename", "eeglab_data_epochs_ica.set", "filepath", directory)
    full = eeglab_backend("pop_loadset", *args)
    info = eeglab_backend("pop_loadset", *args, "loadmode", "info")
    channel = eeglab_backend("pop_loadset", *args, "loadmode", 10.0)
    reread = eeglab_backend("pop_loadset", "filename", "", "filepath", "", "eeg", full)
    assert full["data"].shape == (32, 384, 80)
    assert info["data"] == "eeglab_data_epochs_ica.fdt"
    np.testing.assert_array_equal(channel["data"], full["data"][9:10])
    np.testing.assert_array_equal(reread["data"], full["data"])


@eeglab_test("unittesting_popfunc/pop_saveset/popfunc_pop_saveset_wrapperTest.m", "test_test_pop_saveset")
def test_upstream_pop_saveset_four_roundtrips(eeglab_backend, eeglab_suite_root, tmp_path):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    # Preserve even the repeated third source call: it follows deletion of the
    # previous file, and must not accidentally exercise resave behavior.
    for check, mode in (("off", "onefile"), ("on", "onefile"), ("off", "onefile"), ("off", "twofiles")):
        eeglab_backend(
            "pop_saveset",
            eeg,
            "filename",
            "testsaveset.set",
            "filepath",
            str(tmp_path),
            "check",
            check,
            "savemode",
            mode,
        )
        loaded = eeglab_backend("pop_loadset", "filename", "testsaveset.set", "filepath", str(tmp_path))
        np.testing.assert_array_equal(loaded["data"], eeg["data"])
        (tmp_path / "testsaveset.set").unlink()
        if mode == "twofiles":
            (tmp_path / "testsaveset.fdt").unlink()


@pytest.mark.parametrize(
    "options",
    [None, *product(("off", "on"), ("off", "on"), ("on", "off"), ("on", "off"), ("off", "on"))],
    ids=[f"case-{number}" for number in range(1, 34)],
)
@eeglab_test("unittesting_popfunc/pop_export/popfunc_pop_export_wrapperTest.m", "test_test_pop_export")
def test_upstream_pop_export_all_33_call_forms(eeglab_backend, eeglab_suite_root, tmp_path, options):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    filename = tmp_path / "testexport.mat"
    arguments = ()
    if options is not None:
        erp, transpose, elec, time, ica = options
        arguments = (
            "ica",
            ica,
            "time",
            time,
            "timeunit",
            0.001,
            "elec",
            elec,
            "transpose",
            transpose,
            "erp",
            erp,
            "expr",
            "",
            "precision",
            4.0,
        )
    eeglab_backend("pop_export", eeg, str(filename), *arguments)
    assert filename.is_file(), "EEG dataset not successfully exported"
    filename.unlink()


@eeglab_test("unittesting_popfunc/pop_fileio/popfunc_pop_fileio_wrapperTest.m", "test_test_pop_fileio")
def test_upstream_pop_fileio_original_sample_options(eeglab_backend, request, eeglab_suite_root):
    if request.config.getoption("--eeglab-backend") == "matlab":
        engine = request.getfixturevalue("eeglab_matlab_engine")
        skip_without_matlab_plugin(engine, "ft_read_data", "Fileio")
        skip_without_matlab_plugin(engine, "ft_deleteopt", "Fieldtrip-lite")
    else:
        with pytest.raises(NotImplementedError, match="FieldTrip"):
            pop_fileio(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set")
        return
    filename = str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set")
    eeglab_backend("pop_fileio", filename)
    eeglab_backend(
        "pop_fileio",
        filename,
        "channels",
        np.arange(1, 33, dtype=float)[None, :],
        "samples",
        np.array([[1.0, 384.0]]),
    )
    eeglab_backend(
        "pop_fileio",
        filename,
        "channels",
        np.arange(1, 17, dtype=float)[None, :],
        "trials",
        np.array([[2.0, 50.0]]),
    )


@eeglab_test("unittesting_popfunc/pop_writeeeg/popfunc_pop_writeeeg_wrapperTest.m", "test_test_pop_writeeeg")
def test_upstream_pop_writeeeg_original_full_recording(eeglab_backend, request, eeglab_suite_root, tmp_path):
    if request.config.getoption("--eeglab-backend") == "matlab":
        skip_without_matlab_plugin(request.getfixturevalue("eeglab_matlab_engine"), "sopen", "Biosig")
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"))
    for suffix, options in (("edf", ()), ("gdf", ("TYPE", "GDF")), ("bdf", ("TYPE", "BDF"))):
        filename = tmp_path / f"testwriteeeg.{suffix}"
        eeglab_backend("pop_writeeeg", eeg, str(filename), *options, nargout=0)
        assert filename.is_file()
        filename.unlink()
