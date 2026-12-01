from __future__ import annotations

import copy
import os
import unittest

import numpy as np
import pytest
from scipy.signal import filtfilt

import eegprep
from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.adminfunc.storage import MemmapData
from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.popfunc.pop_eegfilt import pop_eegfilt
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.plugins import firfilt
from eegprep.plugins.firfilt._filtering import apply_eegfilt_legacy, apply_fir_filter, design_eegfiltnew
from eegprep.plugins.firfilt.firwsord import firwsord
from eegprep.plugins.firfilt.minphaserceps import minphaserceps
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew
from eegprep.plugins.firfilt.pop_firma import pop_firma
from eegprep.plugins.firfilt.pop_firpm import pop_firpm
from eegprep.plugins.firfilt.pop_firpmord import pop_firpmord
from eegprep.plugins.firfilt.pop_firws import pop_firws
from eegprep.plugins.firfilt.pop_firwsord import pop_firwsord
from eegprep.plugins.firfilt.pop_kaiserbeta import pop_kaiserbeta
from eegprep.plugins.firfilt.pop_xfirws import pop_xfirws

try:
    from .fixtures import SAMPLE_DATASET_PATH, create_test_eeg
except (ImportError, ValueError):
    from fixtures import SAMPLE_DATASET_PATH, create_test_eeg


def test_single_precision_fir_cast_follows_firfilt_not_eegfilt():
    eeg = _continuous_eeg()
    eeg["data"] = np.asarray(eeg["data"], dtype=np.float32)
    coefficients = np.array([0.25, 0.5, 0.25])
    fir = apply_fir_filter(eeg, coefficients, causal=True)
    legacy = apply_eegfilt_legacy(eeg, coefficients, causal=True)
    assert fir["data"].dtype == np.float32
    assert legacy["data"].dtype == np.float64


@pytest.mark.parametrize("mapped", [False, True])
def test_legacy_filter_class_follows_boundary_assignment(tmp_path, mapped: bool):
    coefficients = np.array([0.25, 0.5, 0.25])
    cases = (
        ([], np.dtype(np.float64)),
        ([{"type": "boundary", "latency": 300.5}], np.dtype(np.float32)),
    )
    for events, expected in cases:
        eeg = _continuous_eeg()
        eeg["data"] = np.asarray(eeg["data"], dtype=np.float32)
        eeg["event"] = events
        if mapped:
            name = "boundary" if events else "plain"
            eeg["data"] = MemmapData.from_array(eeg["data"], filename=tmp_path / f"{name}.fdt")
        result = apply_eegfilt_legacy(eeg, coefficients, filtorder=2)["data"]
        assert result.dtype == expected
        assert isinstance(result, MemmapData) is mapped


def test_legacy_filter_matches_double_math_for_single_input():
    """EEGLAB eegfilt.m:210 runs filtfilt on single-precision input in single
    precision, so its result differs from this one by single-precision rounding.
    """
    data = np.random.default_rng(4).standard_normal((2, 80)).astype(np.float32)
    coefficients = np.array([0.25, 0.5, 0.25])
    result = apply_eegfilt_legacy(
        {
            "data": data,
            "nbchan": 2,
            "pnts": data.shape[1],
            "trials": 1,
            "event": [],
        },
        coefficients,
        filtorder=2,
    )["data"]
    expected = filtfilt(coefficients, [1.0], data.astype(np.float64), axis=1, padlen=3 * (coefficients.size - 1))
    np.testing.assert_array_equal(result, expected)


def test_pop_eegfiltnew_minphase_matches_real_cepstrum():
    """Minimum-phase filtering must use EEGLAB's real-cepstrum conversion.

    scipy.signal.minimum_phase disagrees with minphaserceps by about 5e-3 on
    the nightly fuzz crop (hicutoff 25 Hz, order 100, one channel).
    """
    source = pop_loadset(SAMPLE_DATASET_PATH)
    eeg = {
        "data": np.array(source["data"][7:8, 252:508], dtype=np.float64),
        "srate": float(source["srate"]),
        "nbchan": 1,
        "pnts": 256,
        "trials": 1,
        "event": [],
    }
    filtered = pop_eegfiltnew(eeg, hicutoff=25, filtorder=100, minphase=True, plotfreqz=False)
    linear, _metadata = design_eegfiltnew(float(source["srate"]), hicutoff=25, filtorder=100, minphase=False)
    expected = apply_fir_filter(eeg, minphaserceps(linear), causal=True)
    np.testing.assert_allclose(filtered["data"], expected["data"], atol=0, rtol=0)


def _continuous_eeg() -> dict:
    eeg = create_test_eeg(n_channels=3, n_samples=600, srate=200.0, n_trials=1)
    rng = np.random.default_rng(20)
    eeg["data"] = rng.standard_normal((3, 600))
    eeg["chanlocs"] = [
        {"labels": "Cz", "type": "EEG"},
        {"labels": "Pz", "type": "EEG"},
        {"labels": "EOG", "type": "EOG"},
    ]
    eeg["event"] = []
    eeg["urevent"] = []
    return eeg


def test_pop_eegfiltnew_sample_data_lowpass_preserves_core_metadata():
    eeg = pop_loadset(SAMPLE_DATASET_PATH)

    out, command = pop_eegfiltnew(eeg, hicutoff=40, filtorder=100, return_com=True)

    assert out["data"].shape == eeg["data"].shape
    assert out["pnts"] == eeg["pnts"]
    assert out["trials"] == eeg["trials"]
    assert out["srate"] == eeg["srate"]
    np.testing.assert_allclose(out["times"], eeg["times"])
    assert len(out.get("event", [])) == len(eeg.get("event", []))
    assert len(out.get("urevent", [])) == len(eeg.get("urevent", []))
    assert out["icaact"].size == 0
    assert out["saved"] == "no"
    assert command == "EEG = pop_eegfiltnew(EEG, 'hicutoff', 40, 'filtorder', 100);"
    assert _console_python_command(command) == "EEG = pop_eegfiltnew(EEG, hicutoff=40, filtorder=100)"


def test_pop_eegfiltnew_one_based_channel_subset_only_changes_requested_channel():
    eeg = _continuous_eeg()
    before = eeg["data"].copy()

    out, command = pop_eegfiltnew(eeg, hicutoff=30, filtorder=80, channels=[2], return_com=True)

    np.testing.assert_allclose(out["data"][0], before[0])
    assert not np.allclose(out["data"][1], before[1])
    np.testing.assert_allclose(out["data"][2], before[2])
    assert "'channels', [2]" in command


def test_pop_eegfiltnew_chantype_filters_matching_channels():
    eeg = _continuous_eeg()
    before = eeg["data"].copy()

    out = pop_eegfiltnew(eeg, hicutoff=30, filtorder=80, chantype=["EOG"])

    np.testing.assert_allclose(out["data"][:2], before[:2])
    assert not np.allclose(out["data"][2], before[2])


def test_pop_eegfiltnew_chantype_history_uses_matlab_cell_array():
    eeg = _continuous_eeg()

    _out, command = pop_eegfiltnew(eeg, hicutoff=30, filtorder=80, chantype=["EOG"], return_com=True)

    assert "'chantype', {'EOG'}" in command
    assert _console_python_command(command) == "EEG = pop_eegfiltnew(EEG, hicutoff=30, filtorder=80, chantype=['EOG'])"


def test_pop_firma_respects_continuous_boundary_events():
    eeg = create_test_eeg(n_channels=1, n_samples=80, srate=100.0, n_trials=1)
    eeg["data"] = np.zeros((1, 80), dtype=float)
    eeg["data"][0, 38] = 1.0
    eeg["event"] = [{"type": "boundary", "latency": 40.5}]

    out = pop_firma(eeg, forder=4)

    assert np.any(out["data"][0, :40])
    np.testing.assert_allclose(out["data"][0, 40:], 0, atol=1e-12)


def test_pop_firma_filters_epoched_trials_independently():
    eeg = create_test_eeg(n_channels=1, n_samples=5, srate=100.0, n_trials=2)
    eeg["data"] = np.zeros((1, 5, 2), dtype=float)
    eeg["data"][0, 4, 0] = 1.0

    out = pop_firma(eeg, forder=2)

    assert np.any(out["data"][0, :, 0])
    np.testing.assert_allclose(out["data"][0, :, 1], 0, atol=1e-12)


def test_pop_firws_and_firpm_return_replayable_history():
    eeg = _continuous_eeg()

    ws_out, ws_command = pop_firws(eeg, fcutoff=[8, 30], forder=120, ftype="bandpass", return_com=True)
    pm_out, pm_command = pop_firpm(eeg, fcutoff=[8, 30], ftrans=4, ftype="bandpass", forder=120, return_com=True)

    assert ws_out["data"].shape == eeg["data"].shape
    assert pm_out["data"].shape == eeg["data"].shape
    assert _console_python_command(ws_command) == (
        "EEG = pop_firws(EEG, fcutoff=[8, 30], forder=120, ftype='bandpass', wtype='hamming')"
    )
    assert _console_python_command(pm_command) == (
        "EEG = pop_firpm(EEG, fcutoff=[8, 30], ftrans=4, ftype='bandpass', forder=120)"
    )


def test_pop_firws_usefftfilt_matches_time_domain_filtering():
    eeg = _continuous_eeg()

    time_domain = pop_firws(eeg, fcutoff=30, forder=80, ftype="lowpass")
    fft_domain = pop_firws(eeg, fcutoff=30, forder=80, ftype="lowpass", usefftfilt=True)

    np.testing.assert_allclose(fft_domain["data"], time_domain["data"], atol=1e-10, rtol=1e-10)


def test_pop_firws_and_firpm_filter_requested_channels_only():
    eeg = _continuous_eeg()
    before = eeg["data"].copy()

    ws_out = pop_firws(eeg, fcutoff=30, forder=80, ftype="lowpass", channels=[2])
    pm_out, pm_command = pop_firpm(
        eeg, fcutoff=30, ftrans=4, ftype="lowpass", forder=80, chantype=["EOG"], return_com=True
    )

    np.testing.assert_allclose(ws_out["data"][0], before[0])
    assert not np.allclose(ws_out["data"][1], before[1])
    np.testing.assert_allclose(ws_out["data"][2], before[2])
    np.testing.assert_allclose(pm_out["data"][:2], before[:2])
    assert not np.allclose(pm_out["data"][2], before[2])
    assert "'chantype', {'EOG'}" in pm_command


def test_pop_eegfilt_legacy_history_replays_with_same_boolean_semantics():
    eeg = _continuous_eeg()

    out, command = pop_eegfilt(eeg, 1, 40, [100], [0], 0, 0, "firls", 0, return_com=True)
    replayed = eval(
        _console_python_command(command).replace("EEG = ", ""),
        {"EEG": eeg, "pop_eegfilt": pop_eegfilt},
    )

    assert out["data"].shape == eeg["data"].shape
    np.testing.assert_allclose(replayed["data"], out["data"])


def test_pop_eegfilt_legacy_firtype_changes_filter_coefficients():
    eeg = _continuous_eeg()

    firls_out = pop_eegfilt(eeg, 1, 40, 100, 0, 0, 0, "firls", 0)
    fir1_out = pop_eegfilt(eeg, 1, 40, 100, 0, 0, 0, "fir1", 0)

    assert not np.allclose(firls_out["data"], fir1_out["data"])


def test_pop_eegfilt_legacy_usefft_fails_clearly():
    with pytest.raises(ValueError, match="Legacy pop_eegfilt FFT filtering is not a standalone EEGPrep path"):
        pop_eegfilt(_continuous_eeg(), 1, 40, 100, 0, 1, 0, "firls", 0)


def test_pop_order_helpers_return_values_and_replayable_history():
    beta, beta_command = pop_kaiserbeta(0.001, return_com=True)
    order_result, order_command = pop_firwsord("kaiser", 500, 2, 0.001, return_dev=True, return_com=True)
    pm_result, pm_command = pop_firpmord([0.76, 0.84], [1, 0], [0.0057564, 0.01], return_com=True)

    assert beta == pytest.approx(5.65326, abs=1e-10)
    assert beta_command == "beta = pop_kaiserbeta(0.001);"
    assert order_result == (908, pytest.approx(0.001))
    assert order_command == "m = pop_firwsord('kaiser', 500, 2, 0.001);"
    order, wtpass, wtstop = pm_result
    assert order == 53
    assert wtpass == pytest.approx(0.01 / 0.0057564)
    assert wtstop == pytest.approx(1.0)
    assert pm_command.startswith("[m, wtpass, wtstop] = pop_firpmord(")


def _decibel_deviation(decibels: float, *, passband: bool) -> float:
    if passband:
        return (10 ** (decibels / 20) - 1) / (10 ** (decibels / 20) + 1)
    return 10 ** (-abs(decibels) / 20)


@pytest.mark.parametrize(
    ("freqs", "amps", "devs", "fs", "matlab_order"),
    [
        ([0.76, 0.84], [1, 0], [0.0057564, 0.01], None, 53),
        ([7, 9], [0, 1], [0.01, 0.0057564], 200, 210),
        ([100, 118], [0, 1], [0.001, _decibel_deviation(0.05, passband=True)], 1000, 166),
        ([6, 10, 28, 32], [0, 1, 0], [0.01, _decibel_deviation(0.2, passband=True), 0.01], 200, 95),
        ([10, 12, 20, 23], [0, 1, 0], [0.01, 0.0057564, 0.01], 200, 211),
        ([20, 23, 40, 43], [1, 0, 1], [0.0057564, 0.01, 0.0057564], 250, 174),
        (
            [40, 47, 80, 87],
            [1, 0, 1],
            [
                _decibel_deviation(0.2, passband=True),
                _decibel_deviation(50, passband=False),
                _decibel_deviation(0.2, passband=True),
            ],
            500,
            162,
        ),
        (
            [7, 9, 29, 31],
            [0, 1, 0],
            [
                _decibel_deviation(40, passband=False),
                _decibel_deviation(0.2, passband=True),
                _decibel_deviation(40, passband=False),
            ],
            200,
            191,
        ),
    ],
)
def test_pop_firpmord_matches_matlab_orders(freqs, amps, devs, fs, matlab_order):
    order = pop_firpmord(freqs, amps, devs, fs)[0] if fs is not None else pop_firpmord(freqs, amps, devs)[0]
    assert order == matlab_order


@pytest.mark.gui
@pytest.mark.parametrize(
    ("args", "initial", "sample_rate", "bandwidth", "kaiser_ripple"),
    [
        ((), "hamming", "2", "", "0.0022"),
        (("kaiser", 250, None, 0.003), "kaiser", "250", "", "0.003"),
        (("kaiser", 250, 4), "kaiser", "250", "4", ""),
    ],
)
def test_firws_order_dialog_initializes_and_updates_ripple(args, initial, sample_rate, bandwidth, kaiser_ripple):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("PySide6")
    from eegprep.functions.guifunc.qt import QtDialogRenderer

    class ChooseWindow(QtDialogRenderer):
        def run(self, spec, initial_values=None):
            app, dialog, fields = self.build_dialog(spec, initial_values=initial_values)
            try:
                menu = fields["wtype"]
                assert menu.currentText() == initial
                assert fields["fs"].text() == sample_rate
                assert fields["df"].text() == bandwidth
                for index, expected in enumerate(("0.089", "0.0063", "0.0022", "0.0002", kaiser_ripple)):
                    menu.setCurrentIndex(index)
                    assert fields["dev"].text() == expected
                    assert fields["dev"].isEnabled() == (index == 4)
                    assert fields["dev_label"].isEnabled() == (index == 4)
                return {"fs": sample_rate, "wtype": 5, "df": "2", "dev": "0.001"}
            finally:
                dialog.close()
                dialog.deleteLater()
                app.processEvents()

    assert pop_firwsord(*args, renderer=ChooseWindow(), return_dev=True) == firwsord(
        "kaiser", float(sample_rate), 2, 0.001
    )


def test_pop_order_helpers_gui_results():
    class KaiserRenderer:
        def run(self, spec, initial_values=None):
            return {"dev": "0.001"}

    class FirwsRenderer:
        def run(self, spec, initial_values=None):
            return {"fs": "500", "wtype": 5, "df": "2", "dev": "0.001"}

    beta = pop_kaiserbeta(gui=True, renderer=KaiserRenderer())
    order, dev = pop_firwsord(gui=True, renderer=FirwsRenderer(), return_dev=True)

    assert beta == pytest.approx(5.65326, abs=1e-10)
    assert order == 908
    assert dev == pytest.approx(0.001)


@pytest.mark.parametrize("srate", [128.0, 250.0])
def test_design_eegfiltnew_default_order_recomputes_transition_width(srate):
    """pop_eegfiltnew.m:238 recomputes df after the default order is ceiled even."""
    coefficients, meta = design_eegfiltnew(srate, locutoff=1.0)
    order = int(meta["filtorder"])
    expected_df = 3.3 / order * srate
    assert meta["df"] == pytest.approx(expected_df)
    explicit, explicit_meta = design_eegfiltnew(srate, locutoff=1.0, filtorder=order)
    np.testing.assert_array_equal(coefficients, explicit)
    assert explicit_meta["df"] == pytest.approx(expected_df)
    assert explicit_meta["cutoff"] == pytest.approx(meta["cutoff"])


def test_pop_eegfiltnew_records_each_applied_design():
    """Stored designs are the coefficients that produced the filtered data."""
    assert eegprep.design_eegfiltnew is firfilt.design_eegfiltnew is design_eegfiltnew

    eeg = _continuous_eeg()
    eeg["etc"]["kept"] = {"ok": True}
    original = eeg["data"].copy()
    srate = float(eeg["srate"])

    lowpass, lowpass_command = pop_eegfiltnew(eeg, hicutoff=40, filtorder=80, plotfreqz=False, return_com=True)
    notch, notch_command = pop_eegfiltnew(
        lowpass,
        locutoff=20,
        hicutoff=40,
        filtorder=100,
        revfilt=True,
        minphase=True,
        channels=[2],
        plotfreqz=False,
        return_com=True,
    )

    np.testing.assert_array_equal(eeg["data"], original)
    assert eeg["etc"] == {"kept": {"ok": True}}
    assert lowpass_command == "EEG = pop_eegfiltnew(EEG, 'hicutoff', 40, 'filtorder', 80);"
    assert notch_command == (
        "EEG = pop_eegfiltnew(EEG, 'locutoff', 20, 'hicutoff', 40, 'filtorder', 100, "
        "'revfilt', 1, 'minphase', 1, 'channels', [2]);"
    )
    assert lowpass["etc"]["kept"] == {"ok": True}
    assert notch["etc"]["kept"] == {"ok": True}
    assert len(lowpass["etc"]["eegfiltnew"]) == 1
    designs = notch["etc"]["eegfiltnew"]
    assert len(designs) == 2

    lowpass_b, lowpass_meta = eegprep.design_eegfiltnew(srate, hicutoff=40, filtorder=80)
    notch_b, notch_meta = eegprep.design_eegfiltnew(
        srate, locutoff=20, hicutoff=40, filtorder=100, revfilt=True, minphase=True
    )
    _assert_applied_design(
        lowpass["etc"]["eegfiltnew"][0],
        lowpass_b,
        lowpass_meta,
        srate=srate,
        channels=[1, 2, 3],
        phase="zerophase",
    )
    _assert_applied_design(
        designs[0],
        lowpass_b,
        lowpass_meta,
        srate=srate,
        channels=[1, 2, 3],
        phase="zerophase",
    )
    _assert_applied_design(
        designs[1],
        notch_b,
        notch_meta,
        srate=srate,
        channels=[2],
        phase="minphase",
    )
    assert designs[0]["filtorder"] != designs[1]["filtorder"]
    assert designs[0]["revfilt"] != designs[1]["revfilt"]
    assert designs[0]["phase"] != designs[1]["phase"]
    assert designs[0]["channels"] != designs[1]["channels"]
    assert list(designs[0]["cutoff"]) != list(designs[1]["cutoff"])

    replayed = eeg
    for record in designs:
        replayed = apply_fir_filter(
            replayed,
            record["coefficients"],
            channels=record["channels"],
            causal=record["phase"] == "minphase",
        )
    np.testing.assert_array_equal(replayed["data"], notch["data"])
    np.testing.assert_array_equal(lowpass["data"][0], notch["data"][0])
    np.testing.assert_array_equal(lowpass["data"][2], notch["data"][2])
    assert not np.array_equal(lowpass["data"][1], notch["data"][1])
    assert not np.array_equal(lowpass["data"], original)


def _assert_applied_design(record, coefficients, metadata, *, srate, channels, phase):
    assert record["srate"] == float(srate)
    assert record["channels"] == list(channels)
    assert record["phase"] == phase
    assert record["phase"] == ("minphase" if metadata["minphase"] else "zerophase")
    _assert_design_edge(record["locutoff"], metadata["locutoff"])
    _assert_design_edge(record["hicutoff"], metadata["hicutoff"])
    np.testing.assert_array_equal(
        np.asarray(record["cutoff"], dtype=float), np.asarray(metadata["cutoff"], dtype=float)
    )
    assert record["filtorder"] == metadata["filtorder"]
    assert record["df"] == metadata["df"]
    assert record["revfilt"] is bool(metadata["revfilt"])
    np.testing.assert_array_equal(record["coefficients"], coefficients)


def _assert_design_edge(recorded, designed):
    if designed is None:
        assert np.isnan(recorded)
        return
    assert recorded == designed


def test_pop_xfirws_designs_and_exports_filter_file(tmp_path):
    path = tmp_path / "demo.fir"

    (b, a), command = pop_xfirws(
        srate=250,
        fcutoff=[1, 40],
        ftype="bandpass",
        wtype="hamming",
        forder=100,
        filename=path.name,
        pathname=tmp_path,
        return_com=True,
    )

    assert a == 1
    assert b.shape == (101,)
    assert path.is_file()
    text = path.read_text()
    assert "[fir design]" in text
    assert "type    bandpass" in text
    assert "[fir]" in text
    assert "'filename', 'demo.fir'" in command


@unittest.skipIf(os.getenv("EEGPREP_SKIP_MATLAB") == "1", "MATLAB not available")
class TestPopFirfiltParity(unittest.TestCase):
    def setUp(self):
        try:
            self.eeglab = get_eeglab("MAT")
        except Exception as exc:
            self.skipTest(f"MATLAB not available: {exc}")
        self.eeg = pop_loadset(SAMPLE_DATASET_PATH)

    def test_parity_pop_eegfiltnew_default_order_highpass(self):
        # eeg_checkset.m casts double data to single when option_single is on.
        # Compare the default-order high-pass in double on both sides.
        self.eeglab.engine.eval(
            "if ~exist('option_single','var'), eeg_options; end; eegprep_option_single = option_single;",
            nargout=0,
        )
        self.eeglab.engine.eval("pop_editoptions('option_single', 0);", nargout=0)
        try:
            for srate in (128.0, 250.0):
                eeg = create_test_eeg(n_channels=1, n_samples=int(srate * 4), srate=srate, n_trials=1)
                rng = np.random.default_rng(0)
                eeg["data"] = rng.standard_normal((1, eeg["pnts"])).astype(np.float64)
                py_eeg = pop_eegfiltnew(copy.deepcopy(eeg), locutoff=1, plotfreqz=False)
                ml_eeg = self.eeglab.pop_eegfiltnew(copy.deepcopy(eeg), "locutoff", 1, "plotfreqz", 0)
                self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
                np.testing.assert_allclose(
                    np.asarray(py_eeg["data"], dtype=np.float64),
                    np.asarray(ml_eeg["data"], dtype=np.float64),
                    atol=1e-8,
                    rtol=1e-8,
                )
        finally:
            self.eeglab.engine.eval("pop_editoptions('option_single', eegprep_option_single);", nargout=0)

    def test_parity_pop_eegfiltnew_lowpass_sample_data(self):
        py_eeg = pop_eegfiltnew(copy.deepcopy(self.eeg), hicutoff=40, filtorder=100)
        ml_eeg = self.eeglab.pop_eegfiltnew(copy.deepcopy(self.eeg), "hicutoff", 40, "filtorder", 100, "plotfreqz", 0)

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-7, rtol=1e-7)

    def test_parity_pop_eegfiltnew_minphase_sample_data(self):
        py_eeg = pop_eegfiltnew(copy.deepcopy(self.eeg), hicutoff=40, filtorder=100, minphase=True)
        ml_eeg = self.eeglab.pop_eegfiltnew(
            copy.deepcopy(self.eeg), "hicutoff", 40, "filtorder", 100, "minphase", 1, "plotfreqz", 0
        )

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-7, rtol=1e-7)

    def test_parity_pop_eegfiltnew_boundary_split(self):
        eeg = create_test_eeg(n_channels=1, n_samples=200, srate=100.0, n_trials=1)
        eeg["data"] = np.zeros((1, 200), dtype=float)
        eeg["data"][0, 92] = 1.0
        eeg["event"] = [{"type": "boundary", "latency": 100.5}]

        py_eeg = pop_eegfiltnew(copy.deepcopy(eeg), hicutoff=20, filtorder=20)
        ml_eeg = self.eeglab.pop_eegfiltnew(copy.deepcopy(eeg), "hicutoff", 20, "filtorder", 20, "plotfreqz", 0)

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=3e-8, rtol=3e-8)

    def test_parity_pop_firws_bandpass_sample_data(self):
        py_eeg = pop_firws(copy.deepcopy(self.eeg), fcutoff=[8, 30], forder=120, ftype="bandpass", wtype="hamming")
        ml_eeg = self.eeglab.pop_firws(
            copy.deepcopy(self.eeg),
            "fcutoff",
            [8, 30],
            "forder",
            120,
            "ftype",
            "bandpass",
            "wtype",
            "hamming",
            "plotfresp",
            0,
        )

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=2e-5, rtol=2e-5)

    def test_parity_pop_eegfilt_legacy_firls_sample_data(self):
        py_eeg = pop_eegfilt(copy.deepcopy(self.eeg), 1, 40, 100, 0, 0, 0, "firls", 0)
        ml_eeg = self.eeglab.pop_eegfilt(copy.deepcopy(self.eeg), 1, 40, 100, 0, 0, 0, "firls", 0)

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=2e-4, rtol=2e-4)

    def test_parity_pop_firma_boundary_split(self):
        eeg = create_test_eeg(n_channels=1, n_samples=80, srate=100.0, n_trials=1)
        eeg["data"] = np.zeros((1, 80), dtype=float)
        eeg["data"][0, 38] = 1.0
        eeg["event"] = [{"type": "boundary", "latency": 40.5}]

        py_eeg = pop_firma(copy.deepcopy(eeg), forder=4)
        ml_eeg = self.eeglab.pop_firma(copy.deepcopy(eeg), "forder", 4)

        self.assertEqual(py_eeg["data"].shape, ml_eeg["data"].shape)
        np.testing.assert_allclose(py_eeg["data"], ml_eeg["data"], atol=1e-8, rtol=1e-8)


if __name__ == "__main__":
    unittest.main()
