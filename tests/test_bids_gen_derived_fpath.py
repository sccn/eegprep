"""Unit tests for gen_derived_fpath path construction (no MATLAB/pybids needed)."""

import os
import unittest

import pytest

from eegprep.plugins.EEG_BIDS.bids import gen_derived_fpath, root_for_fpath


@pytest.mark.parametrize(
    'folders, filename, expected_root',
    [
        (('eegprep_derivatives',), 'sub-01_task-rest_eeg.set', ()),
        (('prev',), 'sub-01_task-derivatives_eeg.set', ()),
        (('prev', 'derivatives', 'eegprep'), 'sub-01_task-rest_eeg.set', ('derivatives', 'prev')),
    ],
)
def test_root_for_fpath_uses_last_derivatives_directory(folders, filename, expected_root):
    path = os.path.join(os.sep, 'x', 'study', 'derivatives', *folders, 'sub-01', 'eeg', filename)
    assert root_for_fpath(path) == os.path.join(os.sep, 'x', 'study', *expected_root)


def _raw_fpath():
    # A BIDS-style raw EEG file path inside a dataset rooted at <root>.
    return os.path.join(os.sep, 'data', 'ds001', 'sub-01', 'eeg', 'sub-01_task-rest_eeg.set')


class TestGenDerivedFpath(unittest.TestCase):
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
