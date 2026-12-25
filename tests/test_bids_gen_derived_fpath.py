"""Unit tests for gen_derived_fpath path construction (no MATLAB/pybids needed)."""

import os
import unittest

from eegprep.plugins.EEG_BIDS.bids import gen_derived_fpath, resolve_outputdir, root_for_fpath


def _raw_fpath():
    # A BIDS-style raw EEG file path inside a dataset rooted at <root>.
    return os.path.join(os.sep, 'data', 'ds001', 'sub-01', 'eeg', 'sub-01_task-rest_eeg.set')


class TestGenDerivedFpath(unittest.TestCase):
    def test_relative_outputdir_under_dataset_root(self):
        expected = os.path.join(
            os.sep, 'data', 'ds001', 'derivatives', 'eegprep', 'sub-01', 'eeg', 'sub-01_task-rest_desc-cleaned_eeg.set'
        )
        for outputdir in ('eegprep', 'derivatives/eegprep'):
            with self.subTest(outputdir=outputdir):
                out = gen_derived_fpath(_raw_fpath(), outputdir=outputdir, keyword='desc-cleaned')
                self.assertEqual(out, expected)

    def test_outputdir_separators_and_dot_paths(self):
        root = os.path.join(os.sep, 'data', 'ds001')
        derivatives = os.path.join(root, 'derivatives', 'eegprep')
        for sep in {'/', os.sep}:
            for path, expected in (
                (f'eegprep{sep}', derivatives),
                (f'derivatives{sep}eegprep', derivatives),
                (f'out{sep}eegprep', os.path.join('out', 'eegprep')),
                (f'.{sep}eegprep', 'eegprep'),
                ('.', '.'),
                ('..', '..'),
            ):
                with self.subTest(outputdir=path):
                    self.assertEqual(resolve_outputdir(path, root), expected)

    def test_default_root_placeholder_substituted(self):
        """The default outputdir's {root} placeholder is replaced with the dataset root.

        Reproduces the bug where the documented default '${root}/...' left a literal
        placeholder ('$/data/...') in the output path.
        """
        out = gen_derived_fpath(_raw_fpath(), keyword='desc-cleaned')
        expected = os.path.join(
            os.sep,
            'data',
            'ds001',
            'derivatives',
            'clean_artifacts',
            'sub-01',
            'eeg',
            'sub-01_task-rest_desc-cleaned_eeg.set',
        )
        self.assertEqual(out, expected)
        self.assertNotIn('{root}', out)
        self.assertNotIn('$', out)

    def test_root_for_fpath_matches_whole_derivatives_part(self):
        study = os.path.join(os.sep, 'data', 'study')
        recording = os.path.join(study, 'derivatives', 'my_derivatives_v2', 'sub-01', 'eeg', 'sub-01_task-rest_eeg.set')
        self.assertEqual(root_for_fpath(recording), study)


if __name__ == '__main__':
    unittest.main()
