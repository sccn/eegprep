import unittest
from unittest import mock

import numpy as np
import pytest

from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from eegprep.plugins.clean_rawdata.pop_clean_rawdata import (
    pop_clean_rawdata,
    pop_clean_rawdata_dialog_spec,
)
from eegprep.plugins.clean_rawdata.vis_artifacts import (
    _aligned_clean_overlay,
    vis_artifacts,
    vis_artifacts_diagnostics,
)
from tests.fuzz.harness import EEGSpec, FuzzCase, freeze_params, materialize_eeg


def _eeg(*, epoched=False):
    return {
        "data": np.zeros((2, 20, 2), dtype=np.float32) if epoched else np.zeros((2, 40), dtype=np.float32),
        "nbchan": 2,
        "pnts": 20 if epoched else 40,
        "trials": 2 if epoched else 1,
        "srate": 100,
        "xmin": 0,
        "xmax": 0.19 if epoched else 0.39,
        "chanlocs": [{"labels": "Cz"}, {"labels": "Pz"}],
        "etc": {},
    }


class PopCleanRawdataGuiTests(unittest.TestCase):
    def test_gui_channel_callbacks_accept_numpy_chanlocs(self):
        eeg = _eeg()
        eeg["chanlocs"] = np.asarray(eeg["chanlocs"], dtype=object)

        controls = controls_by_tag(pop_clean_rawdata_dialog_spec(eeg))

        self.assertEqual(controls["chanuse_button"].callback.params["channels"], ("Cz", "Pz"))
        self.assertEqual(controls["chanignore_button"].callback.params["channels"], ("Cz", "Pz"))

    def test_gui_result_runs_clean_artifacts_and_returns_history(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "filter": True,
                    "filterfreqs": "0.25 0.75",
                    "chanrm": True,
                    "chanignoreflag": False,
                    "chanignore": "",
                    "chanuseflag": False,
                    "chanuse": "",
                    "rmflat": True,
                    "rmflatsec": "5",
                    "rmcorr": True,
                    "rmcorrval": "0.8",
                    "rmnoise": True,
                    "rmnoiseval": "4",
                    "asr": True,
                    "asrstdval": "20",
                    "distance": False,
                    "rejwin": True,
                    "rejwinval1": "-Inf 7",
                    "rejwinval2": "25",
                    "asrrej": True,
                    "vis": False,
                }

        eeg = _eeg()
        with mock.patch(
            "eegprep.plugins.clean_rawdata.pop_clean_rawdata.clean_artifacts",
            return_value=(dict(eeg, setname="cleaned"), eeg, eeg, np.zeros(2, dtype=bool)),
        ) as clean:
            out, com = pop_clean_rawdata(eeg, gui=True, renderer=Renderer(), return_com=True)

        clean.assert_called_once()
        self.assertEqual(out["setname"], "cleaned")
        self.assertIn("'BurstCriterion', 20", com)
        self.assertIn("'BurstRejection', 'on'", com)

    def test_gui_vis_checkbox_opens_rejected_data_browser_when_checked(self):
        class Renderer:
            def run(self, spec, initial_values=None):
                return {
                    "filter": False,
                    "filterfreqs": "",
                    "chanrm": False,
                    "chanignoreflag": False,
                    "chanignore": "",
                    "chanuseflag": False,
                    "chanuse": "",
                    "rmflat": False,
                    "rmflatsec": "5",
                    "rmcorr": False,
                    "rmcorrval": "0.8",
                    "rmnoise": False,
                    "rmnoiseval": "4",
                    "asr": False,
                    "asrstdval": "20",
                    "distance": False,
                    "rejwin": False,
                    "rejwinval1": "-Inf 7",
                    "rejwinval2": "25",
                    "asrrej": False,
                    "vis": True,
                }

        eeg = _eeg()
        with (
            mock.patch(
                "eegprep.plugins.clean_rawdata.pop_clean_rawdata.clean_artifacts",
                return_value=(
                    dict(
                        eeg,
                        setname="cleaned",
                        etc={"clean_sample_mask": np.r_[np.ones(10, dtype=bool), np.zeros(30, dtype=bool)]},
                    ),
                    eeg,
                    eeg,
                    np.zeros(2, dtype=bool),
                ),
            ) as clean,
            mock.patch("eegprep.plugins.clean_rawdata.pop_clean_rawdata.vis_artifacts") as artifacts,
        ):
            out, com = pop_clean_rawdata(eeg, gui=True, renderer=Renderer(), return_com=True)

        clean.assert_called_once()
        artifacts.assert_called_once()
        shown, original = artifacts.call_args.args
        np.testing.assert_array_equal(shown["etc"]["clean_sample_mask"][10:], np.zeros(30, dtype=bool))
        self.assertEqual(original["pnts"], eeg["pnts"])
        np.testing.assert_array_equal(original["data"], eeg["data"])
        self.assertEqual(out["setname"], "cleaned")
        self.assertNotIn("_show_vis_artifacts", com)

    def test_vis_artifacts_diagnostics_summarizes_samples_and_channels(self):
        old = _eeg()
        old["chanlocs"] = np.asarray(old["chanlocs"], dtype=object)
        new = dict(
            old,
            data=old["data"][:, :30],
            pnts=30,
            etc={
                "clean_sample_mask": np.r_[np.ones(10, dtype=bool), np.zeros(5, dtype=bool), np.ones(25, dtype=bool)],
                "clean_channel_mask": np.asarray([True, False]),
            },
        )

        diag = vis_artifacts_diagnostics(new, old)

        self.assertEqual(diag["original_samples"], 40)
        self.assertEqual(diag["clean_samples"], 30)
        self.assertEqual(diag["rejected_sample_count"], 5)
        np.testing.assert_array_equal(diag["rejected_intervals"], [[11, 15]])
        self.assertEqual(diag["removed_channel_indices"], [2])
        self.assertEqual(diag["removed_channel_labels"], ["Pz"])
        self.assertEqual(diag["winrej"].shape, (1, 7))

    def test_vis_artifacts_can_return_diagnostics_without_opening_browser(self):
        old = _eeg()
        new = dict(
            old,
            etc={"clean_sample_mask": np.r_[np.zeros(3, dtype=bool), np.ones(37, dtype=bool)]},
        )

        diag = vis_artifacts(new, old, show=False)

        np.testing.assert_array_equal(diag["rejected_intervals"], [[1, 3]])
        self.assertEqual(diag["rejected_fraction"], 3 / 40)

    def test_vis_artifacts_overlay_aligns_when_lone_edge_sample_is_dropped(self):
        params = freeze_params(
            {
                "cutoff": 3.0,
                "entry": "clean_asr",
                "ref_maxbadchannels": 0.05,
                "window_len": None,
            }
        )
        eeg = materialize_eeg(
            FuzzCase(
                "clean_asr",
                EEGSpec(
                    channels=tuple(range(4, 17)),
                    start=14934,
                    length=631,
                    decimate=2,
                    nan_channel=-1,
                    nan_start=0,
                    nan_length=0,
                    flat_channel=1,
                ),
                params,
            )
        )
        cleaned, _ = clean_windows(eeg, 0.05, (-3.5, 5.5), 1.0)

        overlay = _aligned_clean_overlay(vis_artifacts_diagnostics(cleaned, eeg))

        self.assertIsNotNone(overlay)
        assert overlay is not None
        self.assertEqual(overlay.shape, eeg["data"].shape)
        np.testing.assert_array_equal(
            np.concatenate([overlay[:, 0:44], overlay[:, 456:522]], axis=1),
            cleaned["data"],
        )
        self.assertTrue(np.all(np.isnan(overlay[:, 44:456])))
        self.assertTrue(np.all(np.isnan(overlay[:, 522:630])))
        self.assertTrue(np.all(np.isnan(overlay[:, 630])))

        raw = materialize_eeg(
            FuzzCase(
                "clean_asr",
                EEGSpec(
                    channels=tuple(range(4, 17)),
                    start=14924,
                    length=641,
                    decimate=2,
                    nan_channel=-1,
                    nan_start=0,
                    nan_length=0,
                    flat_channel=1,
                ),
                params,
            )
        )
        prior_mask = np.zeros(641, dtype=bool)
        prior_mask[5:636] = True
        stage1 = dict(eeg, etc={"clean_sample_mask": prior_mask})
        cleaned_composed, _ = clean_windows(stage1, 0.05, (-3.5, 5.5), 1.0)

        composed_overlay = _aligned_clean_overlay(vis_artifacts_diagnostics(cleaned_composed, raw))

        self.assertIsNotNone(composed_overlay)
        assert composed_overlay is not None
        np.testing.assert_array_equal(
            np.concatenate([composed_overlay[:, 5:49], composed_overlay[:, 461:527]], axis=1),
            cleaned_composed["data"],
        )
        self.assertTrue(np.all(np.isnan(composed_overlay[:, 635])))

        interior_lone_mask = np.zeros(631, dtype=bool)
        interior_lone_mask[43] = True
        interior_lone_mask[456:522] = True
        interior_lone_mask[630] = True
        interior_lone = dict(
            cleaned,
            data=cleaned["data"][:, 43:110],
            pnts=67,
            etc={"clean_sample_mask": interior_lone_mask},
        )
        interior_overlay = _aligned_clean_overlay(vis_artifacts_diagnostics(interior_lone, eeg))
        self.assertIsNotNone(interior_overlay)
        assert interior_overlay is not None
        np.testing.assert_array_equal(interior_overlay[:, 43], cleaned["data"][:, 43])
        np.testing.assert_array_equal(interior_overlay[:, 456:522], cleaned["data"][:, 44:110])
        self.assertTrue(np.all(np.isnan(interior_overlay[:, 630])))

        short = dict(cleaned, data=cleaned["data"][:, :109], pnts=109)
        self.assertIsNone(_aligned_clean_overlay(vis_artifacts_diagnostics(short, eeg)))

    def test_string_channel_lists_use_matlab_cell_history(self):
        eeg = _eeg()
        with mock.patch(
            "eegprep.plugins.clean_rawdata.pop_clean_rawdata.clean_artifacts",
            return_value=(dict(eeg, setname="cleaned"), eeg, eeg, np.zeros(2, dtype=bool)),
        ):
            _out, com = pop_clean_rawdata(
                eeg,
                gui=False,
                Channels=["Cz", "Pz"],
                Channels_ignore=["ECG"],
                return_com=True,
            )

        self.assertIn("'Channels', {'Cz' 'Pz'}", com)
        self.assertIn("'Channels_ignore', {'ECG'}", com)


@pytest.mark.gui
def test_clean_rawdata_section_checkboxes_toggle_controls(qt_dialogs):
    widgets = qt_dialogs.build(pop_clean_rawdata_dialog_spec(_eeg()))
    dialog = qt_dialogs.dialogs[-1]
    labels = dialog.findChildren(qt_dialogs.qt.QtWidgets.QLabel)
    drift_label = next(item for item in labels if item.text().startswith("Linear filter"))
    asr_label = next(item for item in labels if item.text().startswith("Max acceptable"))
    rms_label = next(item for item in labels if item.text().startswith("Acceptable [min max]"))
    oob_label = next(item for item in labels if item.text().startswith("Maximum out-of-bound"))

    assert not widgets["filter"].isChecked()
    assert not drift_label.isEnabled() and not widgets["filterfreqs"].isEnabled()
    widgets["filter"].setChecked(True)
    assert drift_label.isEnabled() and widgets["filterfreqs"].isEnabled()
    widgets["filter"].setChecked(False)
    assert not drift_label.isEnabled() and not widgets["filterfreqs"].isEnabled()

    chan_tags = (
        "chanuseflag",
        "chanuse_button",
        "chanuse",
        "chanignoreflag",
        "chanignore_button",
        "chanignore",
        "rmflat",
        "rmflatsec",
        "rmnoise",
        "rmnoiseval",
        "rmcorr",
        "rmcorrval",
    )
    chan_boxes = ("chanuseflag", "chanignoreflag", "rmflat", "rmnoise", "rmcorr")
    assert all(widgets[tag].isEnabled() for tag in chan_tags)
    widgets["chanuseflag"].setChecked(True)
    widgets["chanignoreflag"].setChecked(True)
    widgets["chanrm"].setChecked(False)
    assert all(not widgets[tag].isEnabled() for tag in chan_tags)
    assert all(not widgets[tag].isChecked() for tag in chan_boxes)
    widgets["chanrm"].setChecked(True)
    assert all(widgets[tag].isEnabled() for tag in chan_tags)

    asr_controls = (asr_label, widgets["asrstdval"], widgets["distance"], widgets["asrrej"])
    assert all(item.isEnabled() for item in asr_controls)
    widgets["asr"].setChecked(False)
    assert all(not item.isEnabled() for item in asr_controls)
    assert widgets["asrrej"].isChecked()
    widgets["asr"].setChecked(True)
    assert all(item.isEnabled() for item in asr_controls)

    rejwin_controls = (rms_label, widgets["rejwinval1"], oob_label, widgets["rejwinval2"])
    assert all(item.isEnabled() for item in rejwin_controls)
    widgets["rejwin"].setChecked(False)
    assert all(not item.isEnabled() for item in rejwin_controls)
    assert widgets["vis"].isEnabled()
    widgets["rejwin"].setChecked(True)
    assert all(item.isEnabled() for item in rejwin_controls)

    no_label_widgets = qt_dialogs.build(pop_clean_rawdata_dialog_spec({**_eeg(), "chanlocs": []}))
    assert not no_label_widgets["chanuse_button"].isEnabled()
    assert not no_label_widgets["chanignore_button"].isEnabled()
    no_label_widgets["chanrm"].setChecked(False)
    no_label_widgets["chanrm"].setChecked(True)
    assert not no_label_widgets["chanuse_button"].isEnabled()
    assert not no_label_widgets["chanignore_button"].isEnabled()


if __name__ == "__main__":
    unittest.main()
