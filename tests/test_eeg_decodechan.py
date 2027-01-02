# test_eeg_decodechan_unittest.py
import unittest
import numpy as np

# Bring in the function under test
from eegprep import eeg_decodechan
from eegprep.functions.popfunc.eeg_chaninds import eeg_chaninds
from tests.eeglab_tests import eeglab_test


@eeglab_test("unittesting_popfunc/eeg_decodechan/popfunc_eeg_decodechan_wrapperTest.m", "test_test_eeg_decodechan")
def test_reference_decodechan_original_channel_names(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data_epochs_ica.set"))
    eeglab_backend("eeg_decodechan", eeg["chanlocs"], np.array([["cz", "pz", "fz"]], dtype=object), nargout=2)
    eeglab_backend("eeg_decodechan", eeg["chanlocs"], "cz pz fz", nargout=2)


class TestEEGDecodeChan(unittest.TestCase):
    def setUp(self):
        self.chanlocs = [
            {"labels": "Fz", "type": "EEG"},
            {"labels": "Cz", "type": "EEG"},
            {"labels": "Pz", "type": "EEG"},
            {"labels": "EOG", "type": "EOG"},
        ]

    def test_mixed_numeric_and_names(self):
        inds, labs = eeg_decodechan(self.chanlocs, ["Pz", 0])
        self.assertEqual(inds, [0, 2])
        self.assertEqual(labs, ["Fz", "Pz"])

    def test_digit_labels_in_sequences_and_cells(self):
        locs = [{"labels": label} for label in ("Fz", "5", "Pz", "Cz", "05", "Oz")]
        for labels in (["5", "05"], np.array([["5", "05"]], dtype=object)):
            self.assertEqual(eeg_decodechan(locs, labels), ([1, 4], ["5", "05"]))
        self.assertEqual(eeg_decodechan(locs, ["5", np.int64(0)]), ([0, 1], ["Fz", "5"]))
        self.assertEqual(eeg_chaninds({"chanlocs": locs}, ["5"]), [1])
        self.assertEqual(eeg_decodechan(locs, "5 0"), ([0, 5], ["Fz", "Oz"]))

    def test_digit_in_mixed_text_is_a_label(self):
        for text, digit in (("Cz 1", "1"), ("Cz 5", "5"), ("[Cz 1]", "1")):
            with self.subTest(text=text):
                self.assertEqual(eeg_decodechan(self.chanlocs, text, ignoremissing=True), ([1], ["Cz"]))
                with self.assertRaisesRegex(ValueError, f"^Channel '{digit}' not found$"):
                    eeg_decodechan(self.chanlocs, text)

        locs = [{"labels": label} for label in ("Fz", "5", "Pz", "Cz", "05", "1")]
        self.assertEqual(eeg_decodechan(locs, "Cz 1"), ([3, 5], ["Cz", "1"]))
        self.assertEqual(eeg_decodechan(locs, "Cz 05"), ([3, 4], ["Cz", "05"]))
        self.assertEqual(eeg_decodechan(locs, "[0 4]"), ([0, 4], ["Fz", "05"]))
        self.assertEqual(eeg_chaninds({"chanlocs": self.chanlocs}, "Cz 1", errorifnotfound=False), [1])

    def test_missing_digit_label_is_not_an_index(self):
        locs = self.chanlocs + [{"labels": "05"}, {"labels": "Oz"}]
        with self.assertRaisesRegex(ValueError, "Channel '5' not found"):
            eeg_decodechan(locs, ["5"])
        self.assertEqual(eeg_decodechan(locs, ["5"], ignoremissing=True), ([], []))

    def test_ignoremissing_true_skips_missing(self):
        inds, labs = eeg_decodechan(self.chanlocs, ["Fpz", "cz"], ignoremissing=True)
        self.assertEqual(inds, [1])
        self.assertEqual(labs, ["Cz"])

    def test_match_on_type_field(self):
        inds, types = eeg_decodechan(self.chanlocs, ["eeg"], field="type")
        self.assertEqual(inds, [0, 1, 2])
        self.assertEqual(types, ["EEG", "EEG", "EEG"])

    def test_cell_and_space_separated_channel_labels_match(self):
        cell_indices, cell_labels = eeg_decodechan(self.chanlocs, ["cz", "pz", "fz"])
        text_indices, text_labels = eeg_decodechan(self.chanlocs, "cz pz fz")

        self.assertEqual(cell_indices, [0, 1, 2])
        self.assertEqual(cell_labels, ["Fz", "Cz", "Pz"])
        self.assertEqual(text_indices, cell_indices)
        self.assertEqual(text_labels, cell_labels)


if __name__ == "__main__":
    unittest.main()
