"""Unit tests for gen_derived_fpath path construction (no MATLAB/pybids needed)."""

import os
import unittest

from eegprep.plugins.EEG_BIDS.bids import gen_derived_fpath, resolve_outputdir


def _raw_fpath():
    # A BIDS-style raw EEG file path inside a dataset rooted at <root>.
    return os.path.join(os.sep, 'data', 'ds001', 'sub-01', 'eeg', 'sub-01_task-rest_eeg.set')


class TestGenDerivedFpath(unittest.TestCase):
    def test_keyword_joins_existing_entity(self):
        raw = os.path.join(os.sep, 'data', 'ds001', 'sub-01', 'eeg', 'sub-01_task-rest_desc-preproc_eeg.set')
        outputdir = '{root}/derivatives/eegprep'
        for label in ('cleaned', 'picard', 'iclabel', 'epoch', 'final'):
            with self.subTest(label=label):
                out = gen_derived_fpath(raw, outputdir=outputdir, keyword=f'desc-{label}')
                self.assertEqual(os.path.basename(out), f'sub-01_task-rest_desc-preproc{label}_eeg.set')

        report = gen_derived_fpath(raw, outputdir=outputdir, keyword='desc-report', extension='.json')
        self.assertEqual(os.path.basename(report), 'sub-01_task-rest_desc-preprocreport_eeg.json')

    def test_inputs_differing_by_desc_stay_distinct(self):
        folder = os.path.join(os.sep, 'data', 'ds001', 'sub-01', 'eeg')
        for label in ('cleaned', 'final'):
            with self.subTest(label=label):
                raw = os.path.join(folder, f'sub-01_task-rest_desc-{label}_eeg.set')
                out = gen_derived_fpath(raw, outputdir='{root}/derivatives/eegprep', keyword='desc-final')
                self.assertEqual(os.path.basename(out), f'sub-01_task-rest_desc-{label}final_eeg.set')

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


if __name__ == '__main__':
    unittest.main()
