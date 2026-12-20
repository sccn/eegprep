from __future__ import annotations

import math
import unittest

import numpy as np
import pytest

from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.guifunc.qt import _firpm_order_shape
from eegprep.functions.popfunc.pop_eegfilt import pop_eegfilt, pop_eegfilt_dialog_spec
from eegprep.plugins.firfilt.kaiserbeta import kaiserbeta
from eegprep.plugins.firfilt.pop_eegfiltnew import pop_eegfiltnew, pop_eegfiltnew_dialog_spec
from eegprep.plugins.firfilt.pop_firpm import pop_firpm, pop_firpm_dialog_spec
from eegprep.plugins.firfilt.pop_firpmord import pop_firpmord
from eegprep.plugins.firfilt.pop_firws import pop_firws
from eegprep.plugins.firfilt.pop_firwsord import pop_firwsord
from eegprep.plugins.firfilt.pop_xfirws import pop_xfirws_dialog_spec


def _eeg():
    rng = np.random.default_rng(10)
    return {
        "data": rng.standard_normal((3, 600)),
        "nbchan": 3,
        "pnts": 600,
        "trials": 1,
        "srate": 200,
        "xmin": 0,
        "xmax": 2.995,
        "times": np.arange(600) / 200,
        "event": [],
        "urevent": [],
        "chanlocs": [
            {"labels": "Cz", "type": "EEG"},
            {"labels": "Pz", "type": "EEG"},
            {"labels": "EOG", "type": "EOG"},
        ],
    }


@pytest.mark.gui
def test_xfirws_keeps_deviation_private_and_resets_kaiser_beta(qt_dialogs, monkeypatch):
    fields = qt_dialogs.build(pop_xfirws_dialog_spec())
    assert fields["dev"].isHidden()
    assert fields["wtype"].currentText() == "hamming"
    fields["wtype"].setCurrentIndex(4)
    assert fields["warg"].isEnabled()

    prompt_defaults = []
    responses = iter([(0.002, True), (0.0001, True)])

    def get_double(_parent, _title, _label, value=0.0, *_args, **_kwargs):
        prompt_defaults.append(value)
        return next(responses)

    monkeypatch.setattr(qt_dialogs.qt.QtWidgets.QInputDialog, "getDouble", get_double)

    fields["wargpush"].click()
    assert prompt_defaults == [pytest.approx(0.001)]
    assert fields["warg"].text() == f"{kaiserbeta(0.002):g}"
    assert fields["dev"].text() == "0.002"

    fields["wargpush"].click()
    assert prompt_defaults == [pytest.approx(0.001), pytest.approx(0.002)]
    assert fields["warg"].text() == f"{kaiserbeta(0.0001):g}"
    assert fields["dev"].text() == "0.0001"

    fields["srate"].setText("200")
    seen_order_dev = []
    timer = qt_dialogs.qt.QtCore.QTimer()

    def accept_order():
        dialog = qt_dialogs.qt.QtWidgets.QApplication.activeModalWidget()
        if dialog is None:
            return
        timer.stop()
        seen_order_dev.append(dialog.findChild(qt_dialogs.qt.QtWidgets.QLineEdit, "dev").text())
        dialog.findChild(qt_dialogs.qt.QtWidgets.QLineEdit, "df").setText("4")
        dialog.accept()

    timer.timeout.connect(accept_order)
    timer.start(10)
    fields["forderpush"].click()
    timer.stop()

    assert seen_order_dev == ["0.0001"]
    assert len(prompt_defaults) == 2
    assert fields["forder"].text() == str(pop_firwsord("kaiser", 200, 4, 0.0001))

    fields["wtype"].setCurrentIndex(2)
    assert not fields["warg"].isEnabled()
    assert fields["warg"].text() == ""


@pytest.mark.gui
@pytest.mark.parametrize("accept", [True, False])
def test_firpm_estimate_opens_ripple_attenuation_dialog(qt_dialogs, accept):
    widgets = qt_dialogs.build(pop_firpm_dialog_spec(_eeg()))
    widgets["fcutoff"].setText("8 30")
    widgets["ftrans"].setText("4")
    original = {tag: widgets[tag].text() for tag in ("forder", "wtpass", "wtstop")}
    opened = []
    timer = qt_dialogs.qt.QtCore.QTimer()

    def answer():
        dialog = qt_dialogs.qt.QtWidgets.QApplication.activeModalWidget()
        if dialog is None:
            return
        timer.stop()
        opened.append(dialog.objectName())
        if accept:
            dialog.findChild(qt_dialogs.qt.QtWidgets.QLineEdit, "rp").setText("0.2")
            dialog.findChild(qt_dialogs.qt.QtWidgets.QLineEdit, "rs").setText("40")
            dialog.accept()
        else:
            dialog.reject()

    timer.timeout.connect(answer)
    timer.start(10)
    widgets["orderpush"].click()
    timer.stop()

    assert opened == ["pop_firpmord"]
    assert not qt_dialogs.messages
    if accept:
        edges, amplitudes = _firpm_order_shape([8, 30], 4, "bandpass", 200)
        passdev = (10 ** (0.2 / 20) - 1) / (10 ** (0.2 / 20) + 1)
        expected = pop_firpmord(edges, amplitudes, [0.01, passdev, 0.01], 200)
        shown_order = math.ceil(expected[0] / 2) * 2
        assert [widgets[tag].text() for tag in original] == [
            f"{value:g}" for value in (shown_order, expected[1], expected[2])
        ]
    else:
        assert {tag: widgets[tag].text() for tag in original} == original


class PopFirfiltGuiTests(unittest.TestCase):
    def test_pop_eegfiltnew_dialog_accepts_numpy_chanlocs(self):
        eeg = _eeg()
        eeg["chanlocs"] = np.asarray(eeg["chanlocs"], dtype=object)

        controls = controls_by_tag(pop_eegfiltnew_dialog_spec(eeg))

        self.assertEqual(controls["chantype_button"].callback.params["channels"], ["EEG", "EOG"])
        self.assertEqual(controls["channels_button"].callback.params["channels"], ["Cz", "Pz", "EOG"])

    def test_pop_eegfiltnew_gui_result_filters_and_returns_history(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "locutoff": "",
                    "hicutoff": "30",
                    "filtorder": "80",
                    "revfilt": False,
                    "minphase": False,
                    "plotfreqz": False,
                    "chantype": "",
                    "channels": "2",
                    "usefftfilt": True,
                }

        out, command = pop_eegfiltnew(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(out["data"].shape, (3, 600))
        self.assertEqual(
            command,
            "EEG = pop_eegfiltnew(EEG, 'hicutoff', 30, 'filtorder', 80, 'usefftfilt', 1, 'channels', [2]);",
        )

    def test_pop_eegfiltnew_gui_accepts_channel_labels(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "locutoff": "",
                    "hicutoff": "30",
                    "filtorder": "80",
                    "revfilt": False,
                    "minphase": False,
                    "plotfreqz": False,
                    "chantype": "",
                    "channels": "Cz Pz",
                    "usefftfilt": False,
                }

        eeg = _eeg()
        before = eeg["data"].copy()
        out, command = pop_eegfiltnew(eeg, gui=True, renderer=Renderer(), return_com=True)

        self.assertFalse(np.allclose(out["data"][:2], before[:2]))
        np.testing.assert_allclose(out["data"][2], before[2])
        self.assertIn("'channels', {'Cz' 'Pz'}", command)

    def test_pop_eegfiltnew_accepts_numpy_chanlocs_for_channel_type_filtering(self):
        eeg = _eeg()
        eeg["chanlocs"] = np.asarray(eeg["chanlocs"], dtype=object)
        before = eeg["data"].copy()

        out, command = pop_eegfiltnew(
            eeg,
            "hicutoff",
            30,
            "filtorder",
            80,
            "chantype",
            ["EOG"],
            return_com=True,
        )

        np.testing.assert_allclose(out["data"][:2], before[:2])
        self.assertFalse(np.allclose(out["data"][2], before[2]))
        self.assertIn("'chantype', {'EOG'}", command)

    def test_legacy_pop_eegfilt_dialog_and_gui_result(self):
        spec = pop_eegfilt_dialog_spec(_eeg())

        self.assertEqual(spec.title, "Filter the data -- pop_eegfilt()")
        self.assertEqual(spec.function_name, "pop_eegfilt")
        self.assertEqual(spec.eeglab_source, "functions/popfunc/pop_eegfilt.m")

        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "locutoff": "1",
                    "hicutoff": "40",
                    "filtorder": "100",
                    "revfilt": False,
                    "usefft": False,
                    "plotfreqz": False,
                    "causal": False,
                    "firtype": True,
                }

        out, command = pop_eegfilt(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(out["data"].shape, (3, 600))
        self.assertEqual(command, "EEG = pop_eegfilt( EEG, 1, 40, [100], [0], 0, 0, 'fir1', 0);")

    def test_firpm_estimate_order_shape_uses_paired_edges_for_single_cutoff_filters(self):
        highpass_edges, highpass_amplitudes = _firpm_order_shape([8], 4, "highpass", 200)
        lowpass_edges, lowpass_amplitudes = _firpm_order_shape([30], 4, "lowpass", 200)

        self.assertEqual(highpass_edges, [0.0, 6.0, 10.0, 100.0])
        self.assertEqual(highpass_amplitudes, [0, 1])
        self.assertEqual(lowpass_edges, [0.0, 28.0, 32.0, 100.0])
        self.assertEqual(lowpass_amplitudes, [1, 0])
        self.assertGreater(pop_firpmord(highpass_edges[1:-1], highpass_amplitudes, [0.001, 0.01], 200)[0], 0)
        self.assertGreater(pop_firpmord(lowpass_edges[1:-1], lowpass_amplitudes, [0.01, 0.001], 200)[0], 0)

    def test_firws_gui_result_filters_and_returns_history(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "fcutoff": "8 30",
                    "ftype": 1,
                    "wtype": 3,
                    "warg": "",
                    "forder": "120",
                    "minphase": False,
                    "usefftfilt": False,
                }

        out, command = pop_firws(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(out["data"].shape, (3, 600))
        self.assertEqual(
            command, "EEG = pop_firws(EEG, 'fcutoff', [8 30], 'forder', 120, 'ftype', 'bandpass', 'wtype', 'hamming');"
        )

    def test_firpm_gui_result_filters_and_returns_history(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "fcutoff": "8 30",
                    "ftrans": "4",
                    "ftype": 1,
                    "wtpass": "",
                    "wtstop": "",
                    "forder": "120",
                }

        out, command = pop_firpm(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(out["data"].shape, (3, 600))
        self.assertEqual(
            command, "EEG = pop_firpm(EEG, 'fcutoff', [8 30], 'ftrans', 4, 'ftype', 'bandpass', 'forder', 120);"
        )


if __name__ == "__main__":
    unittest.main()
