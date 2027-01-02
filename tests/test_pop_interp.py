import os
import unittest
from unittest.mock import patch

import numpy as np
import pytest

from eegprep import eeg_interp, pop_interp, pop_select
from eegprep.functions.miscfunc.linspace import linspace
from eegprep.functions.guifunc.qt import QtDialogRenderer
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc.pop_interp import pop_interp_dialog_spec
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from tests.eeglab_tests import eeglab_test


def _eeg(n_channels=8, n_points=50, trials=1):
    data_shape = (n_channels, n_points) if trials == 1 else (n_channels, n_points, trials)
    rng = np.random.default_rng(123)
    xmin = 0.0
    xmax = (n_points - 1) / 100.0
    eeg = {
        "data": rng.normal(size=data_shape),
        "nbchan": n_channels,
        "pnts": n_points,
        "trials": trials,
        "srate": 100,
        "xmin": xmin,
        "xmax": xmax,
        "times": linspace(xmin * 1000.0, xmax * 1000.0, n_points),
        "chanlocs": [],
        "chaninfo": {},
        "epoch": [] if trials == 1 else [{} for _ in range(trials)],
    }
    for index in range(n_channels):
        angle = 2 * np.pi * index / n_channels
        x = np.cos(angle)
        y = np.sin(angle)
        theta = np.degrees(np.arctan2(x, y))
        radius = 0.5
        eeg["chanlocs"].append(
            {
                "labels": f"Ch{index + 1}",
                "X": x,
                "Y": y,
                "Z": 0.5,
                "theta": theta,
                "radius": radius,
            }
        )
    return eeg


@eeglab_test("unittesting_popfunc/pop_interp/popfunc_pop_interp_wrapperTest.m", "test_test_pop_interp")
def test_reference_pop_interp_original_locations_and_recording(eeglab_backend, eeglab_suite_root):
    sample_directory = eeglab_suite_root / "eeglab/sample_data"
    eeg = eeglab_backend("pop_loadset", str(sample_directory / "eeglab_data.set"))
    eeg["chanlocs"] = eeglab_backend(
        "pop_chanedit",
        eeg["chanlocs"],
        "load",
        np.array([[str(sample_directory / "eeglab_chan32.locs"), "filetype", ""]], dtype=object),
        "shrink",
        -0.1,
    )
    eeg["pnts"] = 1000.0
    eeg["data"] = eeg["data"][:, :1000]
    eeg = eeglab_backend("eeg_checkset", eeg)
    for method in ("spherical", "invdist"):
        eeglab_backend("pop_interp", eeg, np.arange(1.0, 17.0)[None, :], method)
        eeglab_backend("pop_interp", eeg, np.empty((0, 0)), method)


def test_pop_interp_current_suite_sample_channel_workflows():
    eeg = pop_loadset("sample_data/eeglab_data.set")
    eeg["data"] = eeg["data"][:, :1000]
    eeg["pnts"] = 1000

    for method in ("spherical", "invdist"):
        interpolated = pop_interp(eeg, list(range(1, 17)), method)
        unchanged = pop_interp(eeg, [], method)

        assert interpolated["data"].shape == eeg["data"].shape
        assert np.isfinite(interpolated["data"]).all()
        np.testing.assert_array_equal(interpolated["data"][16:], eeg["data"][16:])
        np.testing.assert_array_equal(unchanged["data"], eeg["data"])


class PopInterpTests(unittest.TestCase):
    def test_command_line_supports_planar_and_spacetime_methods_from_eeglab_doc(self):
        eeg = _eeg()

        planar = pop_interp(eeg, [1], "invdist")
        spacetime = pop_interp(eeg, [1], "spacetime")

        self.assertEqual(planar["data"].shape, eeg["data"].shape)
        self.assertEqual(spacetime["data"].shape, eeg["data"].shape)
        self.assertTrue(np.all(np.isfinite(planar["data"])))
        self.assertTrue(np.all(np.isfinite(spacetime["data"])))

    def test_interpolating_removed_chanloc_removes_it_from_removedchans(self):
        eeg = _eeg()
        removed = {
            "labels": "M1",
            "X": 0.0,
            "Y": -1.0,
            "Z": 0.5,
            "theta": 180.0,
            "radius": 0.5,
        }
        eeg["chaninfo"]["removedchans"] = [removed.copy()]

        out = pop_interp(eeg, [removed], "spherical")

        self.assertEqual(out["nbchan"], eeg["nbchan"] + 1)
        self.assertEqual(out["chanlocs"][-1]["labels"], "M1")
        self.assertEqual(out["chaninfo"]["removedchans"], [])

    def test_gui_path_uses_selection_userdata_for_history_and_processing(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                self.spec = spec
                return {"chanlist": {"chans": [0], "chanstr": "[1]"}, "method": 1, "timerange": ""}

        eeg = _eeg()
        renderer = Renderer()

        out, com = pop_interp(eeg, gui=True, renderer=renderer, return_com=True)

        self.assertEqual(renderer.spec.title, "Interpolate channel(s) -- pop_interp()")
        self.assertEqual(com, "EEG = pop_interp(EEG, [1], 'spherical');")
        self.assertFalse(np.array_equal(out["data"][0], eeg["data"][0]))

    def test_continuous_gui_second_method_matches_eeglab_planar_mapping(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {"chanlist": {"chans": [0], "chanstr": "[1]"}, "method": 2, "timerange": ""}

        _out, com = pop_interp(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(com, "EEG = pop_interp(EEG, [1], 'invdist');")

    def test_epoched_gui_second_method_matches_eeglab_kang_mapping(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {"chanlist": {"chans": [0], "chanstr": "[1]"}, "method": 2}

        _out, com = pop_interp(_eeg(trials=2), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(com, "EEG = pop_interp(EEG, [1], 'sphericalKang');")

    def test_gui_history_includes_user_entered_time_range(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {"chanlist": {"chans": [0], "chanstr": "[1]"}, "method": 1, "timerange": "0 0.2"}

        _out, com = pop_interp(_eeg(), gui=True, renderer=Renderer(), return_com=True)

        self.assertEqual(com, "EEG = pop_interp(EEG, [1], 'spherical', [0 0.2]);")


class PopInterpGuiSpecTests(unittest.TestCase):
    def test_epoched_dialog_spec_accepts_numpy_epoch_arrays(self):
        eeg = _eeg(trials=2)
        eeg["epoch"] = np.asarray([{"event": 1}], dtype=object)

        spec = pop_interp_dialog_spec(eeg)
        controls = controls_by_tag(spec)

        self.assertEqual(controls["method"].string, "Spherical|spherical(Kang et al.)|Planar (slow)")
        self.assertNotIn("timerange", controls)

    @pytest.mark.gui
    def test_dialog_rows_follow_eeglab_geometry_for_continuous_and_epoched_data(self):
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        QtWidgets = pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)
        heights = {}
        for trials in (1, 2):
            spec = pop_interp_dialog_spec(_eeg(trials=trials))
            _app, dialog, widgets = QtDialogRenderer().build_dialog(spec)
            try:
                heights[trials] = dialog.height()
                labels = dialog.findChildren(QtWidgets.QLabel)
                title = next(label for label in labels if label.text() == "What channel(s) do you want to interpolate")
                # pop_interp.m line 84 draws the first row in bold
                self.assertTrue(title.font().bold())
                if trials == 1:
                    # the method popup and the time range edit share the [1.1 1] column split
                    self.assertEqual(widgets["method"].geometry().left(), widgets["timerange"].geometry().left())
                    self.assertEqual(widgets["method"].geometry().height(), widgets["timerange"].geometry().height())
            finally:
                dialog.close()
                dialog.deleteLater()

        self.assertGreater(heights[1], heights[2])

    def test_interp_datchan_callback_keeps_zero_based_data_and_one_based_history(self):
        target = _Target()
        params = {
            "source": "datchan",
            "chanlocs": ({"labels": "Ch1"}, {"labels": "Ch2"}, {"labels": "Ch3"}),
        }

        with patch("eegprep.functions.guifunc.qt.pop_chansel", return_value=([1, 3], "Ch1 Ch3", ["Ch1", "Ch3"])):
            QtDialogRenderer._select_interp_channels(None, target, params)

        self.assertEqual(target.text, "Ch1 Ch3")
        self.assertEqual(QtDialogRenderer._read_widget(target), {"chans": [0, 2], "chanstr": "[1 3]"})


class _Target:
    def __init__(self):
        self._properties = {}

    def setText(self, text):
        self.text = text

    def setProperty(self, name, value):
        self._properties[name] = value

    def property(self, name):
        return self._properties.get(name)


if __name__ == "__main__":
    unittest.main()


@pytest.mark.parametrize("function", [pop_interp, eeg_interp])
def test_interpolation_uses_one_based_first_and_last_channels(function):
    eeg = _eeg()
    out = function(eeg, [1, eeg["nbchan"]])
    by_label = function(eeg, ["Ch1", f"Ch{eeg['nbchan']}"])
    np.testing.assert_array_equal(out["data"], by_label["data"])
    np.testing.assert_array_equal(out["data"][1:-1], eeg["data"][1:-1])


@pytest.mark.parametrize("value", [0, -1, 9, 1.5, np.nan, np.inf])
@pytest.mark.parametrize("function", [pop_interp, eeg_interp])
def test_interpolation_rejects_invalid_one_based_channels(function, value):
    with pytest.raises(ValueError, match=r"eeg_interp:.*(?:1\.\.8|1 to 8)"):
        function(_eeg(), [value])


@pytest.mark.parametrize("function", [pop_interp, eeg_interp])
def test_interpolation_sorts_only_repeated_location_lists(function, epochs):
    eeg = pop_select(epochs, channel=["Fz", "Cz", "Pz", "Oz", "C3"], trial=list(range(1, 11)))
    locations = {loc["labels"]: loc for loc in epochs["chanlocs"]}
    c4, p4 = locations["C4"], locations["P4"]
    requested = [p4, c4, {**c4, "X": c4["X"] + 10}]

    repeated = function(eeg, requested, "spherical")
    control = function(eeg, [c4, p4], "spherical")
    unique = function(eeg, [p4, c4], "spherical")

    assert repeated["nbchan"] == 7
    assert [loc["labels"] for loc in repeated["chanlocs"]] == ["Fz", "C3", "Cz", "Pz", "Oz", "C4", "P4"]
    assert repeated["chanlocs"][5]["X"] == c4["X"]
    np.testing.assert_array_equal(repeated["data"], control["data"])
    np.testing.assert_array_equal(repeated["data"][:5], eeg["data"])
    assert [loc["labels"] for loc in unique["chanlocs"][5:]] == ["P4", "C4"]
    assert [loc["labels"] for loc in requested] == ["P4", "C4", "C4"]


@pytest.mark.parametrize("function", [pop_interp, eeg_interp])
def test_interpolation_preserves_recorded_channels_with_repeated_labels(function, epochs):
    eeg = pop_select(epochs, channel=["Fz", "Cz", "Pz", "Oz", "C3"], trial=list(range(1, 11)))
    eeg["chanlocs"][1]["labels"] = "Fz"
    samples = eeg["data"].copy()
    ica_indices = np.copy(eeg["icachansind"])

    result = function(eeg, eeg["chanlocs"], "spherical")

    assert result["nbchan"] == 5
    assert [loc["labels"] for loc in result["chanlocs"]] == ["Fz", "Fz", "Cz", "Pz", "Oz"]
    np.testing.assert_array_equal(result["data"], samples)
    np.testing.assert_array_equal(result["icachansind"], ica_indices)


@pytest.mark.parametrize("as_names", [True, False], ids=["names", "indices"])
@pytest.mark.parametrize("method", ["spherical", "invdist", "spacetime"])
@pytest.mark.parametrize("function", [pop_interp, eeg_interp])
def test_interpolation_without_a_located_source_is_refused(function, method, as_names):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    if as_names:
        request = [loc["labels"] for loc in eeg["chanlocs"][::-1]]
    else:
        request = [i for i, loc in enumerate(eeg["chanlocs"], start=1) if np.size(loc["X"])]
        assert len(request) == 30

    with pytest.raises(ValueError, match="no channel with a location is left to interpolate from"):
        function(eeg, request, method)
