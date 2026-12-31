"""Release-readiness checks for rejection counts (issue 551, stream 6)."""

import logging
import os
from pathlib import Path

import numpy as np
import pytest

from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.miscfunc.matlab_num2str import _matlab_num2str
from eegprep.functions.popfunc.eeg_rejsuperpose import eeg_rejsuperpose
from eegprep.functions.popfunc.pop_autorej import pop_autorej
from eegprep.functions.popfunc._eegplot_rejection import (
    MARKED_EPOCHS_NOTICE,
    open_epoched_rejection_browser,
)
from eegprep.functions.popfunc.pop_eegthresh import pop_eegthresh, pop_eegthresh_dialog_spec
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_rejchan import pop_rejchan, pop_rejchan_dialog_spec
from eegprep.functions.popfunc.pop_rejcont import pop_rejcont, pop_rejcont_dialog_spec
from eegprep.functions.popfunc.pop_rejepoch import pop_rejepoch
from eegprep.functions.popfunc.pop_rejkurt import pop_rejkurt
from eegprep.functions.popfunc.pop_rejspec import pop_rejspec, pop_rejspec_dialog_spec
from eegprep.functions.popfunc.pop_rejtrend import pop_rejtrend, pop_rejtrend_dialog_spec
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew
from tests.eeglab_tests import eeglab_test
from tests.eeglab_tests.recordings import _records
from tests.fixtures import SAMPLE_DATASET_PATH, create_test_eeg, create_test_eeg_with_ica


EPOCH_DATASET_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.set"
REJCONT_LOW_REGIONS = [
    [1, 4832],
    [5057, 6272],
    [6401, 7008],
    [7361, 11488],
    [12513, 12832],
    [12929, 13760],
    [13857, 14848],
    [15009, 15200],
    [15329, 17280],
    [17377, 18688],
    [18817, 19296],
    [19425, 20416],
    [20513, 22272],
    [22593, 23456],
    [23649, 24608],
    [24705, 26944],
    [27105, 30496],
]
REJCONT_REGIONS = [
    [3489, 4128],
    [4257, 4608],
    [7713, 7904],
    [13505, 13664],
    [26561, 26944],
    [27201, 27360],
    [27553, 27840],
    [28033, 28640],
]
FFT_DATA_EPOCHS = [
    1,
    3,
    6,
    7,
    10,
    12,
    14,
    16,
    17,
    20,
    21,
    23,
    25,
    27,
    30,
    31,
    32,
    35,
    36,
    37,
    39,
    41,
    42,
    44,
    45,
    46,
    47,
    48,
    49,
    51,
    52,
    59,
    61,
    63,
    64,
    66,
    67,
    70,
    71,
    73,
    74,
    75,
    77,
    78,
]
FFT_ICA_EPOCHS = [
    2,
    3,
    4,
    5,
    7,
    8,
    10,
    13,
    14,
    15,
    16,
    17,
    19,
    20,
    21,
    22,
    23,
    24,
    26,
    27,
    28,
    29,
    31,
    33,
    34,
    36,
    39,
    40,
    43,
    45,
    47,
    49,
    50,
    51,
    52,
    54,
    56,
    57,
    59,
    60,
    68,
    71,
    73,
    77,
    78,
    79,
]
FFT_LOW_BAND_DATA_EPOCHS = [
    5,
    7,
    9,
    11,
    14,
    21,
    23,
    24,
    26,
    30,
    32,
    47,
    50,
    51,
    67,
    73,
    75,
]

# fft (MATLAB R2025b) on the sample epochs cast to double, in dB with the mean over the epochs
# removed, as pop_rejspec.m lines 292 to 295 compute EEG.specdata after sccn/eeglab#1052. Keys
# are the 1-based channel, FFT position and epoch.
FFT_DOUBLE_DB = {
    (1, 45, 1): 3.29404794716052,
    (12, 192, 59): -78.2886023941743,
}

# pmtm (MATLAB R2025b, EEGLAB 4ef2319ec) on the sample epochs in double precision, in dB with the mean
# over the epochs removed, as pop_rejspec.m lines 305 to 312 compute EEG.specdata. Keys are the
# 1-based channel, the frequency in Hz and the 1-based epoch.
MULTITAPER_FREQUENCY_STEP = 0.25
MULTITAPER_PMTM_DB = {
    (1, 10.0, 1): -5.108340937044065,
    (13, 30.0, 40): -1.5022912378372721,
    (22, 61.25, 5): -7.014585497764747,
    (32, 61.25, 80): 1.601978561233901,
}


def _continuous():
    return pop_loadset(str(SAMPLE_DATASET_PATH))


def _epochs():
    return pop_loadset(str(EPOCH_DATASET_PATH))


def _indices(value) -> list[int]:
    array = np.asarray(value).reshape(-1)
    return [int(item) for item in array]


def _rejcont(eeglab_backend, EEG, threshold=10.0):
    return eeglab_backend(
        "pop_rejcont",
        EEG,
        "elecrange",
        np.arange(1, 33, dtype=float)[None, :],
        "freqlimit",
        np.array([[20.0, 40.0]]),
        "threshold",
        np.asarray(threshold, dtype=float).reshape(1, -1),
        "epochlength",
        0.5,
        "contiguous",
        4.0,
        "addlength",
        0.25,
        "taper",
        "hamming",
        "overlap",
        0.25,
        "onlyreturnselection",
        "on",
        "verbose",
        "off",
        "eegplot",
        "off",
        nargout=2,
    )


def _rejspec(eeglab_backend, EEG, icacomp, method, threshold):
    rows = int(EEG["nbchan"]) if icacomp else int(np.asarray(EEG["icaweights"]).shape[0])
    return eeglab_backend(
        "pop_rejspec",
        EEG,
        float(icacomp),
        "elecrange",
        np.arange(1, rows + 1, dtype=float)[None, :],
        "method",
        method,
        "threshold",
        np.asarray(threshold, dtype=float).reshape(1, 2),
        "freqlimits",
        np.array([[15.0, 30.0]]),
        "eegplotreject",
        0.0,
        nargout=2,
    )


def _sample_rejcont(eeg, threshold, freqlimit=None):
    return pop_rejcont(
        eeg,
        "elecrange",
        list(range(1, 33)),
        "freqlimit",
        [20, 40] if freqlimit is None else freqlimit,
        "threshold",
        threshold,
        "epochlength",
        0.5,
        "contiguous",
        4,
        "addlength",
        0.25,
        "taper",
        "hamming",
    )


def test_pop_rejcont_keeps_the_sample_recording_regions(caplog):
    with caplog.at_level(logging.WARNING, logger="eegprep"):
        out, selected = _sample_rejcont(_continuous(), 10)

    assert "Field 'urevent'" not in caplog.text
    assert out["pnts"] == 27720
    assert np.asarray(selected, dtype=int).tolist() == REJCONT_REGIONS


def test_pop_rejcont_two_sided_and_cell_thresholds():
    continuous = _continuous()
    wide, wide_regions = _sample_rejcont(continuous, [-50, 10])
    narrow, narrow_regions = _sample_rejcont(continuous, [-5, 10])
    cell, cell_regions = _sample_rejcont(continuous, [[-50, 10]], freqlimit=[[20, 40]])
    dialog_text, dialog_regions = _sample_rejcont(continuous, "-50 10")
    _out, command = pop_rejcont(
        continuous,
        "elecrange",
        list(range(1, 33)),
        "freqlimit",
        [20, 40],
        "threshold",
        10,
        "epochlength",
        0.5,
        "contiguous",
        4,
        "addlength",
        0.25,
        "taper",
        "hamming",
        return_com=True,
    )

    assert wide["pnts"] == 27720
    assert np.asarray(wide_regions, dtype=int).tolist() == REJCONT_REGIONS
    assert narrow["pnts"] == 3432
    assert np.asarray(narrow_regions, dtype=int).tolist() == REJCONT_LOW_REGIONS
    assert cell["pnts"] == wide["pnts"]
    assert np.asarray(cell_regions, dtype=int).tolist() == REJCONT_REGIONS
    assert dialog_text["pnts"] == 27720
    assert np.asarray(dialog_regions, dtype=int).tolist() == REJCONT_REGIONS
    assert "eegplot" not in command
    assert command.splitlines()[1].startswith("% EEG = pop_rejcont(EEG, ")
    assert command.splitlines()[2] == (
        "EEG = pop_select( EEG, 'nopoint',[3489 4128;4257 4608;7713 7904;13505 13664;"
        "26561 26944;27201 27360;27553 27840;28033 28640]);"
    )


def test_pop_rejcont_blank_zeroes_float32_sample_columns():
    eeg = _continuous()
    eeg["data"] = np.asarray(eeg["data"], dtype=np.float32)
    original = np.array(eeg["data"], copy=True)

    out, _regions = pop_rejcont(
        eeg,
        "elecrange",
        list(range(1, 33)),
        "freqlimit",
        [20, 40],
        "threshold",
        10,
        "taper",
        "none",
        "correct",
        "blank",
        "eegplot",
        "off",
    )
    data = np.asarray(out["data"])
    zeroed = np.flatnonzero(np.all(data == 0, axis=0) & np.any(original != 0, axis=0))

    assert data.shape == original.shape
    assert zeroed.size == 1312
    assert np.all(data[:, zeroed] == 0)
    assert np.array_equal(np.asarray(eeg["data"]), original)


def test_pop_rejcont_names_a_two_number_add_trails_value():
    eeg = create_test_eeg(n_channels=2, n_samples=40, n_trials=1, srate=100)

    with pytest.raises(ValueError, match="pop_rejcont: Add trails before and after regions") as error:
        pop_rejcont(eeg, "addlength", "1 2", "eegplot", "off")

    assert "0.25" in str(error.value)
    assert "'1 2'" in str(error.value)


def test_pop_eegthresh_history_and_dialog_follow_num2str():
    eeg = create_test_eeg(n_channels=32, n_samples=4, n_trials=2, srate=128)
    eeg["xmin"] = -1.0
    eeg["xmax"] = 1.9921875
    spec = pop_eegthresh_dialog_spec(_epochs(), 1)

    _out, command = pop_eegthresh(eeg, 1, list(range(1, 33)), -75, 75, -1, 1.9921875, 0, 0, return_com=True)

    assert controls_by_tag(spec)["starttime"].value == "-1"
    assert controls_by_tag(spec)["endtime"].value == "1.9922"
    assert command == "EEG = pop_eegthresh(EEG,1,[1:32] ,-75,75,-1,1.9922,0,0);"
    assert _matlab_num2str(1.9921875) == "1.9922"
    assert _matlab_num2str(12.34567) == "12.3457"
    assert _matlab_num2str(123.456789) == "123.4568"


def test_marked_epochs_notice_closes_instead_of_staying_in_the_session_list(monkeypatch):
    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6 import QtCore, QtWidgets
    except ImportError as exc:
        pytest.skip(f"Qt is not loadable: {exc}")

    from eegprep.functions.popfunc import _eegplot_rejection as rejection

    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    window = QtWidgets.QMainWindow()
    window.show()
    app.processEvents()
    before = list(rejection._notice_boxes)

    rejection.show_marked_epochs_notice()
    app.processEvents()
    boxes = window.findChildren(QtWidgets.QDialog, "questdlg2")
    assert boxes
    assert boxes[0].parent() is window
    assert boxes[0].windowModality() == QtCore.Qt.WindowModality.NonModal
    assert rejection._notice_boxes == before
    boxes[0].close()
    app.processEvents()
    assert window.findChildren(QtWidgets.QDialog, "questdlg2") == []
    window.close()

    monkeypatch.setattr(rejection, "_notice_parent", lambda: None)
    rejection.show_marked_epochs_notice()
    app.processEvents()
    held = [box for box in rejection._notice_boxes if box not in before]
    assert len(held) == 1
    assert held[0].windowModality() == QtCore.Qt.WindowModality.NonModal
    held[0].close()
    app.processEvents()
    assert held[0] not in rejection._notice_boxes


def test_update_marks_shows_the_eeglab_notice(monkeypatch):
    notices = []
    eeg = create_test_eeg(n_channels=2, n_samples=8, n_trials=2, srate=100)

    def fake_eegplot(_data, *args, **kwargs):
        del args
        kwargs["command_callback"](np.zeros((0, 5)))
        return "window"

    monkeypatch.setattr(
        "eegprep.functions.popfunc._eegplot_rejection.eegplot",
        fake_eegplot,
    )
    monkeypatch.setattr(
        "eegprep.functions.popfunc._eegplot_rejection.show_marked_epochs_notice",
        lambda parent=None: notices.append(MARKED_EPOCHS_NOTICE),
    )

    open_epoched_rejection_browser(
        eeg,
        data=np.asarray(eeg["data"]),
        icacomp=1,
        elecrange=[1],
        kind="thresh",
        superpose=0,
        reject=0,
        command="",
        show=True,
    )
    open_epoched_rejection_browser(
        eeg,
        data=np.asarray(eeg["data"]),
        icacomp=1,
        elecrange=[1],
        kind="thresh",
        superpose=0,
        reject=1,
        command="",
        show=True,
    )

    assert notices == [MARKED_EPOCHS_NOTICE]
    assert notices[0].startswith("Epochs (=trials) marked for rejection have been noted.")


def test_pop_rejcont_keeps_the_same_regions_after_1hz_highpass():
    filtered = pop_eegfiltnew(_continuous(), 1)
    out, selected = pop_rejcont(
        filtered,
        "elecrange",
        list(range(1, 33)),
        "freqlimit",
        [20, 40],
        "threshold",
        10,
        "epochlength",
        0.5,
        "contiguous",
        4,
        "addlength",
        0.25,
        "taper",
        "hamming",
        "overlap",
        0.25,
    )

    assert out["pnts"] == 27720
    assert np.asarray(selected, dtype=int).tolist() == REJCONT_REGIONS


def test_pop_rejcont_scroll_spacing_and_dialog_have_no_help(monkeypatch):
    captured = {}

    def fake_eegplot(data, **kwargs):
        captured["spacing"] = kwargs["spacing"]
        return lambda winrej: None

    monkeypatch.setattr("eegprep.functions.popfunc.pop_rejcont.eegplot", fake_eegplot)
    out, selected = pop_rejcont(
        _continuous(),
        "elecrange",
        list(range(1, 33)),
        "threshold",
        1e9,
        "eegplot",
        "on",
    )

    assert captured["spacing"] == 80
    assert selected.size == 0
    assert out["pnts"] == 30504
    spec = pop_rejcont_dialog_spec(_continuous())
    assert spec.show_help_button is False
    assert spec.help_text is None
    labels = [control.string for control in spec.controls]
    assert "Frequency range (Hz)" in labels
    assert "Frequency threshold in dB" in labels
    assert controls_by_tag(spec)["freqlimit"].value == "20 40"
    assert controls_by_tag(spec)["threshold"].value == "10"
    assert controls_by_tag(spec)["taper"].value is True


def test_pop_rejchan_normalized_channels_match_the_sample_sets():
    continuous = _continuous()
    epoched = _epochs()
    _, kurt, _measure = pop_rejchan(
        continuous, "elec", list(range(1, 33)), "measure", "kurt", "threshold", 5, "norm", "on"
    )
    _, probability, _measure = pop_rejchan(
        continuous, "elec", list(range(1, 33)), "measure", "prob", "threshold", 5, "norm", "on"
    )
    _, epoch_kurt, _measure = pop_rejchan(
        epoched, "elec", list(range(1, 33)), "measure", "kurt", "threshold", 5, "norm", "on"
    )

    assert kurt == [1, 2, 6]
    assert probability == [1, 2]
    assert epoch_kurt == [1, 2]


def test_pop_rejchan_dialog_and_history_follow_vararg2str():
    spec = pop_rejchan_dialog_spec(_epochs())
    tags = controls_by_tag(spec)

    callback = tags["measure"].callback
    assert tags["measure"].string == "Probability|Kurtosis|Spectrum"
    assert spec.layout == "supergui"
    # num2str([1 EEG.srate/2]) pads each integer to the widest one plus two spaces
    assert tags["freqrange"].value == "1  64"
    assert tags["freqrange"].enabled is False
    assert tags["freq_label"].enabled is False
    norm = tags["norm"].callback
    assert norm is not None
    assert norm.name == "toggle_checked_text"
    assert norm.params["target"] == "normlab"
    assert tags["normlab"].string == "Z-score threshold [max] or [min max]"
    assert norm.params["unchecked"] == "Absolute threshold [max] or [min max]"
    assert callback is not None
    assert callback.params["enabled_index"] == 3
    _, command = pop_rejchan(
        _continuous(),
        "elec",
        list(range(1, 33)),
        "threshold",
        5,
        "norm",
        "on",
        "measure",
        "kurt",
        return_com=True,
    )
    assert command == "EEG = pop_rejchan(EEG, 'elec',[1:32] ,'threshold',5,'norm','on','measure','kurt');"


def test_pop_rejspec_fft_epoch_lists_stay_unchanged():
    epoched = _epochs()
    _, data_epochs = pop_rejspec(
        epoched,
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "fft",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )
    _, ica_epochs = pop_rejspec(
        epoched,
        0,
        "elecrange",
        list(range(1, 33)),
        "method",
        "fft",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )

    assert data_epochs == FFT_DATA_EPOCHS
    assert ica_epochs == FFT_ICA_EPOCHS


def test_pop_rejspec_fft_band_follows_eeglab_positions():
    _, data_epochs = pop_rejspec(
        _epochs(),
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "fft",
        "threshold",
        [-30, 30],
        "freqlimits",
        [0.5, 4],
        "eegplotreject",
        0,
    )

    assert data_epochs == FFT_LOW_BAND_DATA_EPOCHS


def test_pop_rejspec_fft_spectra_match_matlab_double():
    out, _ = pop_rejspec(
        _epochs(),
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "fft",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )

    for (channel, position, epoch), expected in FFT_DOUBLE_DB.items():
        value = out["specdata"][channel - 1, position - 1, epoch - 1]
        assert value == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize("bad_limits", [[20, 10], [0, 0.1]])
def test_pop_rejspec_fft_invalid_band_raises_value_error(bad_limits):
    with pytest.raises(ValueError, match=r"pop_rejspec: frequency limits"):
        pop_rejspec(
            _epochs(),
            1,
            "elecrange",
            [1],
            "method",
            "fft",
            "threshold",
            [-30, 30],
            "freqlimits",
            bad_limits,
            "eegplotreject",
            0,
        )


def test_pop_rejspec_multitaper_db_marks_no_tutorial_epochs():
    epoched = _epochs()
    _, data_35 = pop_rejspec(
        epoched,
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-35, 35],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )
    _, data_30 = pop_rejspec(
        epoched,
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )
    _, ica = pop_rejspec(
        epoched,
        0,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )

    assert data_35 == []
    assert data_30 == []
    assert ica == []


def test_pop_rejspec_multitaper_spectra_match_pmtm():
    out, _ = pop_rejspec(
        _epochs(),
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-35, 35],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )

    for (channel, frequency, epoch), expected in MULTITAPER_PMTM_DB.items():
        value = out["specdata"][channel - 1, round(frequency / MULTITAPER_FREQUENCY_STEP), epoch - 1]
        assert value == pytest.approx(expected, abs=1e-5)


def test_pop_autorej_channel_mode_keeps_the_kurtosis_epoch_eeglab_drops():
    # pop_autorej.m:224 reads icarejkurt in channel mode, so EEGLAB omits epoch 16.
    _out, rejected = pop_autorej(_epochs(), "eegplot", "off")

    assert 16 in rejected
    assert rejected == [1, 2, 16, 28, 46, 70]


def test_ica_trend_and_kurtosis_defaults_mark_the_audited_epochs():
    epoched = _epochs()
    trend = pop_rejtrend(epoched, 0, list(range(1, 33)), int(epoched["pnts"]), 0.5, 0.3, 0, 0)
    kurtosis, _local, _global, _count = pop_rejkurt(epoched, 0, list(range(1, 33)), 5, 5, 0, 0)

    assert int(np.asarray(trend["reject"]["icarejconst"]).sum()) == 80
    assert (np.flatnonzero(np.asarray(kurtosis["reject"]["icarejkurt"])) + 1).tolist() == [9, 10, 16, 53, 69]


def test_component_threshold_dialog_defaults_to_the_first_five_components():
    spec = pop_eegthresh_dialog_spec(_epochs(), 0)

    assert controls_by_tag(spec)["elecrange"].value == "1:5"


def test_export_marks_copies_rejglobal_onto_the_manual_field():
    session = EEGPrepSession()
    eeg = create_test_eeg(n_channels=3, n_samples=8, n_trials=3, srate=100)
    eeg["reject"]["rejthresh"] = np.array([True, False, True])
    session.store_current(eeg, new=True)

    MenuActionDispatcher(session).dispatch("eeg_rejsuperpose:data_to_ica")

    reject = session.EEG["reject"]
    assert reject["icarejmanual"].tolist() == [True, False, True]
    assert reject["rejglobal"].tolist() == [True, False, True]
    assert session.ALLCOM[-1] == "EEG.reject.icarejmanual = EEG.reject.rejglobal;"
    assert "eeg_rejsuperpose(EEG, 1, 1, 1, 1, 1, 1, 1, 1)" in session.ALLCOM[-2]


def test_export_ica_marks_copies_the_audited_kurtosis_epochs():
    session = EEGPrepSession()
    marked, *_rest = pop_rejkurt(_epochs(), 0, list(range(1, 33)), 5, 5, 0, 0)
    session.store_current(marked, new=True)

    MenuActionDispatcher(session).dispatch("eeg_rejsuperpose:ica_to_data")

    reject = session.EEG["reject"]
    assert (np.flatnonzero(np.asarray(reject["rejmanual"])) + 1).tolist() == [9, 10, 16, 53, 69]
    np.testing.assert_array_equal(reject["rejmanual"], reject["rejglobal"])
    assert session.ALLCOM[-1] == "EEG.reject.rejmanual = EEG.reject.rejglobal;"


def test_reject_marked_epochs_superposes_before_removing_trials():
    session = EEGPrepSession()
    eeg = create_test_eeg_with_ica(n_channels=3, n_samples=8, n_trials=3, srate=100)
    eeg["reject"]["icarejmanual"] = np.array([False, True, False])
    session.store_current(eeg, new=True)

    MenuActionDispatcher(session).dispatch("pop_rejepoch:ica")

    assert session.EEG["trials"] == 2
    assert "eeg_rejsuperpose(EEG, 0, 1, 1, 1, 1, 1, 1, 1)" in session.ALLCOM[-3]
    assert "EEG = pop_rejepoch( EEG, 2,0);" in session.ALLCOM
    assert any("pop_newset" in line for line in session.ALLCOM)


def test_cancelling_reject_epochs_newset_leaves_history_unchanged(monkeypatch):
    session = EEGPrepSession()
    eeg = create_test_eeg_with_ica(n_channels=3, n_samples=8, n_trials=3, srate=100)
    eeg["reject"]["icarejmanual"] = np.array([False, True, False])
    session.store_current(eeg, new=True)
    history = list(session.ALLCOM)

    def cancel_newset(alleeg, _eeg, currentset, *args, **kwargs):
        del args, kwargs
        return list(alleeg), session.EEG, currentset, ""

    monkeypatch.setattr("eegprep.functions.guifunc.menu_actions.pop_newset", cancel_newset)
    monkeypatch.setattr("eegprep.functions.guifunc.menu_actions._confirm_reject_epochs", lambda _parent: True)
    MenuActionDispatcher(session).dispatch("pop_rejepoch:ica", parent=object())

    assert session.ALLCOM == history
    assert session.EEG["trials"] == 3


def test_pop_rejspec_multitaper_returns_when_one_sample_is_nan():
    eeg = create_test_eeg(n_channels=2, n_samples=32, n_trials=2, srate=100)
    eeg["data"][0, 0, 0] = np.nan

    _out, rejected = pop_rejspec(
        eeg,
        1,
        "elecrange",
        [1, 2],
        "method",
        "multitaper",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )

    assert isinstance(rejected, list)


def test_pop_rejspec_dialog_defaults_to_fft():
    spec = pop_rejspec_dialog_spec(_epochs(), 1)
    method = controls_by_tag(spec)["method"]
    labels = [control.string for control in spec.controls]

    assert method.string == "FFT|Multitaper"
    assert method.value == 1
    assert "Minimum power rejection threshold(s) (dB)" in labels
    assert "Maximum power rejection threshold(s) (dB)" in labels
    assert "Low frequency limit(s) (Hz)" in labels
    assert "High frequency limit(s) (Hz)" in labels
    assert controls_by_tag(spec)["lowlim"].value == "-30"
    assert controls_by_tag(spec)["highlim"].value == "30"
    assert controls_by_tag(spec)["lowfreq"].value == "15"
    assert controls_by_tag(spec)["highfreq"].value == "30"


@pytest.mark.parametrize(
    ("icacomp", "row_label", "slope_label"),
    [
        (1, "Electrode (indices; Ex: 2 6:8 10):", "Maximum slope to allow (uV/epoch)"),
        (0, "Component (indices; Ex: 2 6:8 10):", "Maximum slope to allow (std. dev./epoch)"),
    ],
)
def test_pop_rejtrend_dialog_matches_eeglab_uilist(icacomp, row_label, slope_label):
    spec = pop_rejtrend_dialog_spec(_epochs(), icacomp)
    shown = [(control.style, control.string) for control in spec.controls if control.style != "edit"]

    assert spec.layout == "supergui"
    assert spec.geometry == ((1, 0.1, 0.75),) * 4 + ((1,),) + ((1, 0.22, 0.85),) * 2
    assert shown == [
        ("text", row_label),
        ("spacer", ""),
        ("text", "Slope window width (in points)"),
        ("spacer", ""),
        ("text", slope_label),
        ("spacer", ""),
        ("text", "R-square limit to allow ([0:1], Ex: 0.8)"),
        ("spacer", ""),
        ("spacer", ""),
        ("text", "Display previous rejection marks"),
        ("spacer", ""),
        ("checkbox", " "),
        ("text", "Reject marked trial(s)"),
        ("spacer", ""),
        ("checkbox", " "),
    ]


def test_threshold_75_marks_71_epochs_and_export_copies_them():
    epochs = _epochs()
    xmin = float(np.asarray(epochs["xmin"]).reshape(-1)[0])
    xmax = float(np.asarray(epochs["xmax"]).reshape(-1)[0])
    marked, rejected = pop_eegthresh(epochs, 1, list(range(1, 33)), -75, 75, xmin, xmax, 0, 0)
    session = EEGPrepSession()
    session.store_current(marked, new=True)

    MenuActionDispatcher(session).dispatch("eeg_rejsuperpose:data_to_ica")

    assert len(rejected) == 71
    assert int(np.asarray(session.EEG["reject"]["icarejmanual"]).sum()) == 71


def test_pop_rejepoch_history_compresses_ranges_and_records_confirm_zero():
    eeg = create_test_eeg(n_channels=2, n_samples=8, n_trials=10, srate=100)
    marks = np.zeros(10, dtype=bool)
    marks[:6] = True
    marks[8] = True

    _out, command = pop_rejepoch(eeg, marks, 0, return_com=True)

    assert command == "EEG = pop_rejepoch( EEG, [1:6 9] ,0);"


def test_pop_rejepoch_confirm_minus_one_keeps_an_empty_dataset():
    eeg = create_test_eeg(n_channels=2, n_samples=8, n_trials=3, srate=100)
    eeg["reject"]["rejglobal"] = np.ones(3, dtype=bool)

    empty = pop_rejepoch(eeg, confirm=-1)

    assert empty["trials"] == 0
    assert np.asarray(empty["data"]).shape[-1] == 0


def test_pop_rejepoch_names_the_empty_dataset_error():
    eeg = create_test_eeg(n_channels=2, n_samples=8, n_trials=3, srate=100)
    eeg["reject"]["rejglobal"] = np.ones(3, dtype=bool)

    with pytest.raises(ValueError, match="pop_rejepoch: rejecting every epoch"):
        pop_rejepoch(eeg)


def test_pop_autorej_names_a_non_numeric_dialog_field():
    with pytest.raises(ValueError, match="pop_autorej: Threshold limit \\(microV\\)") as error:
        pop_autorej(_epochs(), "threshold", "abc", "eegplot", "off")

    assert "1000" in str(error.value)


def test_eeg_rejsuperpose_public_typerej_still_means_data():
    eeg = create_test_eeg(n_channels=2, n_samples=8, n_trials=2, srate=100)
    eeg["reject"]["rejmanual"] = np.array([True, False])
    out, command = eeg_rejsuperpose(eeg, 1, 1, 0, 0, 0, 0, 0, 0, return_com=True)

    assert command.startswith("EEG = eeg_rejsuperpose(EEG, 1,")
    assert out["reject"]["rejglobal"].tolist() == [True, False]


@eeglab_test("functions/popfunc/pop_rejcont.m", "test_reference_pop_rejcont_sample_regions")
def test_reference_pop_rejcont_sample_regions(eeglab_backend, request):
    _python_eeg, python_regions = pop_rejcont(
        _continuous(),
        "elecrange",
        list(range(1, 33)),
        "freqlimit",
        [20, 40],
        "threshold",
        10,
        "epochlength",
        0.5,
        "contiguous",
        4,
        "addlength",
        0.25,
        "taper",
        "hamming",
        "overlap",
        0.25,
        "onlyreturnselection",
        "on",
        "verbose",
        "off",
    )

    assert python_regions.astype(int).tolist() == REJCONT_REGIONS
    if request.config.getoption("--eeglab-backend") != "matlab":
        return
    _matlab_eeg, matlab_regions = _rejcont(eeglab_backend, eeglab_backend("pop_loadset", str(SAMPLE_DATASET_PATH)))
    assert np.rint(np.asarray(matlab_regions, dtype=float)).astype(int).tolist() == REJCONT_REGIONS


@eeglab_test("functions/popfunc/pop_rejcont.m", "test_reference_pop_rejcont_two_sided_thresholds")
def test_reference_pop_rejcont_two_sided_thresholds(eeglab_backend, request):
    cases = (([-50.0, 10.0], REJCONT_REGIONS), ([-5.0, 10.0], REJCONT_LOW_REGIONS))
    continuous = _continuous()
    matlab = None
    if request.config.getoption("--eeglab-backend") == "matlab":
        matlab = eeglab_backend("pop_loadset", str(SAMPLE_DATASET_PATH))
    for threshold, expected in cases:
        _eeg, regions = _sample_rejcont(continuous, threshold)
        assert np.asarray(regions, dtype=int).tolist() == expected
        if matlab is None:
            continue
        _matlab_eeg, matlab_regions = _rejcont(eeglab_backend, matlab, threshold)
        assert np.rint(np.asarray(matlab_regions, dtype=float)).astype(int).tolist() == expected


@eeglab_test("functions/popfunc/pop_eegthresh.m", "test_reference_threshold_75_marks_71_epochs")
def test_reference_threshold_75_marks_71_epochs(eeglab_backend):
    epochs = _epochs()
    xmin = float(np.asarray(epochs["xmin"]).reshape(-1)[0])
    xmax = float(np.asarray(epochs["xmax"]).reshape(-1)[0])
    _marked, rejected = eeglab_backend(
        "pop_eegthresh",
        eeglab_backend("pop_loadset", str(EPOCH_DATASET_PATH)),
        1.0,
        np.arange(1, 33, dtype=float)[None, :],
        -75.0,
        75.0,
        xmin,
        xmax,
        0.0,
        0.0,
        nargout=2,
    )

    assert _indices(rejected) and len(_indices(rejected)) == 71


@eeglab_test("functions/popfunc/pop_autorej.m", "test_reference_pop_autorej_eeglab_omits_epoch_16")
def test_reference_pop_autorej_eeglab_omits_epoch_16(eeglab_backend, request):
    if request.config.getoption("--eeglab-backend") != "matlab":
        pytest.skip("pop_autorej.m:224 reads icarejkurt; EEGPrep's rejkurt result is asserted separately")
    _eeg, rejected = eeglab_backend(
        "pop_autorej",
        eeglab_backend("pop_loadset", str(EPOCH_DATASET_PATH)),
        "eegplot",
        "off",
        "nogui",
        "on",
        nargout=2,
    )

    assert sorted(_indices(rejected)) == [1, 2, 28, 46, 70]


@eeglab_test(
    "functions/miscfunc/eeg_regepochs.m",
    "test_reference_eeg_regepochs_keeps_events_inside_overlapping_epochs",
)
def test_reference_eeg_regepochs_keeps_events_inside_overlapping_epochs(eeglab_backend):
    expected = (
        (0.25, [0.0, 0.5], 952, 2212, 1904, 1107),
        (0.5, [0.0, 2.0], 473, 2506, 1892, 630),
    )
    for recurrence, limits, trials, events, x_events, urevents in expected:
        result = eeglab_backend(
            "eeg_regepochs",
            eeglab_backend("pop_loadset", str(SAMPLE_DATASET_PATH)),
            float(recurrence),
            np.asarray(limits, dtype=float).reshape(1, 2),
            np.nan,
        )
        assert int(np.asarray(result["trials"]).reshape(-1)[0]) == trials
        assert _record_count(result.get("event")) == events
        assert _type_count(result.get("event"), "X") == x_events
        assert _record_count(result.get("urevent")) == urevents


def test_type_count_reads_matlab_struct_event_arrays():
    events = np.array(
        [("X     ", 1.0), ("square", 2.0), ("X", 3.0)],
        dtype=[("type", "U6"), ("latency", float)],
    )
    chars = np.zeros(2, dtype=[("type", "U1", (1, 6)), ("latency", float)])
    chars["type"][0, 0] = list("X     ")
    chars["latency"][0] = 1.0
    chars["type"][1, 0] = list("square")
    chars["latency"][1] = 2.0

    assert _record_count(events) == 3
    assert _type_count(events, "X") == 2
    assert _type_count(chars, "X") == 1
    assert (
        _type_count(np.array([{"type": "X", "latency": 1.0}, {"type": "rt", "latency": 2.0}], dtype=object), "X") == 1
    )


def _record_count(value) -> int:
    if value is None:
        return 0
    if isinstance(value, np.ndarray):
        return int(value.size)
    if isinstance(value, dict):
        return 1
    return len(value)


def _type_count(value, event_type: str) -> int:
    return sum(
        _matlab_event_type(record.get("type")) == event_type for record in _records(value) if isinstance(record, dict)
    )


def _matlab_event_type(value) -> str:
    if isinstance(value, bytes):
        return value.decode("latin-1").strip()
    if isinstance(value, str):
        return value.strip()
    array = np.asarray(value)
    if array.dtype == object and array.size == 1:
        return _matlab_event_type(array.reshape(-1)[0])
    if array.dtype.kind in "SU":
        return "".join(str(item) for item in array.ravel(order="F")).strip()
    return str(value).strip()


@eeglab_test("functions/popfunc/pop_rejchan.m", "test_reference_pop_rejchan_sample_channels")
def test_reference_pop_rejchan_sample_channels(eeglab_backend):
    electrodes = np.arange(1, 33, dtype=float)[None, :]
    matlab_kurt = eeglab_backend(
        "pop_rejchan",
        eeglab_backend("pop_loadset", str(SAMPLE_DATASET_PATH)),
        "elec",
        electrodes,
        "measure",
        "kurt",
        "threshold",
        5.0,
        "norm",
        "on",
        nargout=3,
    )
    matlab_probability = eeglab_backend(
        "pop_rejchan",
        eeglab_backend("pop_loadset", str(SAMPLE_DATASET_PATH)),
        "elec",
        electrodes,
        "measure",
        "prob",
        "threshold",
        5.0,
        "norm",
        "on",
        nargout=3,
    )
    _, kurt, _measure = pop_rejchan(
        _continuous(), "elec", list(range(1, 33)), "measure", "kurt", "threshold", 5, "norm", "on"
    )
    _, probability, _measure = pop_rejchan(
        _continuous(), "elec", list(range(1, 33)), "measure", "prob", "threshold", 5, "norm", "on"
    )

    assert kurt == [1, 2, 6]
    assert probability == [1, 2]
    assert _indices(matlab_kurt[1]) == kurt
    assert _indices(matlab_probability[1]) == probability


@eeglab_test("functions/popfunc/pop_rejspec.m", "test_reference_pop_rejspec_multitaper_epochs")
def test_reference_pop_rejspec_multitaper_epochs(eeglab_backend, request):
    python = _epochs()
    _, data_35 = pop_rejspec(
        python,
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-35, 35],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )
    _, data_30 = pop_rejspec(
        python,
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )
    _, ica_epochs = pop_rejspec(
        python,
        0,
        "elecrange",
        list(range(1, 33)),
        "method",
        "multitaper",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )
    _, fft_epochs = pop_rejspec(
        python,
        1,
        "elecrange",
        list(range(1, 33)),
        "method",
        "fft",
        "threshold",
        [-30, 30],
        "freqlimits",
        [15, 30],
        "eegplotreject",
        0,
    )

    assert data_35 == []
    assert data_30 == []
    assert ica_epochs == []
    assert fft_epochs == FFT_DATA_EPOCHS
    if request.config.getoption("--eeglab-backend") != "matlab":
        return
    loaded = eeglab_backend("pop_loadset", str(EPOCH_DATASET_PATH))
    _matlab_data, matlab_35 = _rejspec(eeglab_backend, loaded, 1, "multitaper", [-35.0, 35.0])
    _matlab_30, matlab_30 = _rejspec(eeglab_backend, loaded, 1, "multitaper", [-30.0, 30.0])
    _matlab_ica, matlab_ica = _rejspec(eeglab_backend, loaded, 0, "multitaper", [-30.0, 30.0])
    _matlab_fft, matlab_fft = _rejspec(eeglab_backend, loaded, 1, "fft", [-30.0, 30.0])
    assert _indices(matlab_35) == []
    assert _indices(matlab_30) == []
    assert _indices(matlab_ica) == []
    assert _indices(matlab_fft) == FFT_DATA_EPOCHS
