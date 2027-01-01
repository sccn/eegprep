"""
Test suite for pop_loadset_h5.py - HDF5 EEGLAB file loading utilities.

This module tests the pop_loadset_h5 function which loads EEGLAB datasets
from HDF5 format files.
"""

import os
import shutil
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
import pytest

# Add src to path for imports
sys.path.insert(0, 'src')
from eegprep.functions.popfunc.pop_loadset_h5 import _read_value, pop_loadset_h5
from eegprep.functions.popfunc.eeg_compare import eeg_compare
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy


# MATLAB R2025b, pop_saveset onefile v7.3. MATLAB appended string event types
# because eeg_checkset converts them to char during saving.
STRING_SET = Path(__file__).parent / 'fixtures' / 'mat73_strings.set'


def test_mat73_string_metadata():
    eeg = pop_loadset(str(STRING_SET))
    assert eeg['chaninfo']['nosedir'] == '+X'
    assert eeg['chaninfo']['topoplot'] == ['conv', 'on']
    assert [event['type'] for event in eeg['event']] == ['start', 'stop']
    etc = eeg['etc']
    assert etc['after'] == 'after'
    assert etc['blank'] == ''
    assert etc['absent'] is None
    assert etc['unicode'] == 'hello 💖'
    np.testing.assert_array_equal(etc['matrix'], [['r1c1', 'r1c2', 'r1c3'], ['r2c1', '', None]])
    assert etc['empty'].shape == (0, 2)
    assert etc['empty'].dtype == object
    np.testing.assert_array_equal(eeg['data'], np.arange(1, 17).reshape((2, 8), order='F'))


def test_mat73_study_keeps_missing_strings(tmp_path):
    path = tmp_path / 'strings.study'
    shutil.copyfile(STRING_SET, path)
    with h5py.File(path, 'r+') as file:
        file.move('etc', 'STUDY/etc')
    study, _ = pop_loadstudy(path, load_datasets=False)
    assert study['etc']['blank'] == ''
    assert study['etc']['absent'] is None


@pytest.mark.parametrize('index', [0, 2, 4], ids=['magic', 'shape', 'object_id'])
def test_invalid_string_reference(tmp_path, index):
    path = tmp_path / 'invalid.set'
    shutil.copyfile(STRING_SET, path)
    with h5py.File(path, 'r+') as file:
        node = file.get('EEG', file)['chaninfo/nosedir']
        stub = node[()]
        stub.flat[index] = 999
        node[...] = stub
        with pytest.raises(ValueError, match='nosedir'):
            _read_value(node, 'nosedir')


@pytest.mark.parametrize('damage', ['missing', 'empty', 'version', 'payload'])
def test_invalid_string_subsystem(tmp_path, damage):
    path = tmp_path / 'invalid.set'
    shutil.copyfile(STRING_SET, path)
    with h5py.File(path, 'r+') as file:
        refs = file['#subsystem#/MCOS']
        if damage == 'payload':
            words = file[refs[()].flat[2]]
            words[...] = 0
        elif damage == 'version':
            meta = file[refs[()].flat[0]]
            meta[...] = 0
        else:
            del file['#subsystem#/MCOS']
            if damage == 'empty':
                file.create_dataset('#subsystem#/MCOS', shape=(0,), dtype=h5py.ref_dtype)
        with pytest.raises(ValueError, match='MCOS'):
            _read_value(file.get('EEG', file)['chaninfo/nosedir'])


@pytest.mark.parametrize('kind', ['set', 'study'])
def test_damaged_string_names_the_file(tmp_path, kind):
    path = tmp_path / f'damaged.{kind}'
    shutil.copyfile(STRING_SET, path)
    with h5py.File(path, 'r+') as file:
        node = file['chaninfo/nosedir']
        node[...] = np.zeros_like(node[()])
        if kind == 'study':
            file.move('chaninfo', 'STUDY/chaninfo')

    with pytest.raises(ValueError, match=rf'pop_load{kind}.*damaged\.{kind}.*not a valid') as raised:
        pop_loadset(path) if kind == 'set' else pop_loadstudy(path, load_datasets=False)
    assert 'nosedir' in str(raised.value.__cause__)


@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestPopLoadsetH5Parity(unittest.TestCase):
    """Test parity between Python pop_loadset_h5 and MATLAB pop_loadset for real HDF5 files."""

    def setUp(self):
        """Set up MATLAB connection for parity testing."""
        try:
            from eegprep.functions.adminfunc.eeglabcompat import get_eeglab

            self.eeglab = get_eeglab('MAT')
            self.matlab_available = True
        except Exception as e:
            print(f"MATLAB not available for parity testing: {e}")
            self.matlab_available = False

    def test_parity_string_and_char_chaninfo(self):
        if not self.matlab_available:
            self.skipTest("MATLAB not available for parity testing")

        engine = self.eeglab.engine
        with TemporaryDirectory() as folder:
            engine.workspace['outdir'] = folder
            engine.workspace['sample'] = os.path.abspath('sample_data/eeglab_data_epochs_ica.set')
            engine.eval("E = pop_select(pop_loadset(sample), 'trial', 1:18);", nargout=0)
            datasets = []
            for kind in ('string', 'char'):
                engine.eval(
                    f"E.chaninfo.nosedir = {kind}('+X'); E.chaninfo.topoplot = {{'conv', {kind}('on')}};"
                    f"pop_saveset(E, 'filename', '{kind}.set', 'filepath', outdir, "
                    "'savemode', 'twofiles', 'version', '7.3');"
                    f"B = pop_loadset('filename', '{kind}.set', 'filepath', outdir);",
                    nargout=0,
                )
                eeg = pop_loadset(os.path.join(folder, kind + '.set'))
                info = eeg['chaninfo']
                self.assertEqual(info['nosedir'], engine.eval('char(B.chaninfo.nosedir)', nargout=1))
                self.assertEqual(info['topoplot'], ['conv', engine.eval('char(B.chaninfo.topoplot{2})', nargout=1)])
                datasets.append(eeg)
            strings, chars = datasets
            eeg_compare(strings['chaninfo'], chars['chaninfo'], trigger_error=True)
            np.testing.assert_array_equal(strings['data'], chars['data'])

    def test_parity_continuous_data(self):
        """Test parity with continuous EEG data (single trial)."""
        if not self.matlab_available:
            self.skipTest("MATLAB not available for parity testing")

        filepath = 'sample_data/eeglab_data_hdf5.set'

        py_eeg = pop_loadset_h5(filepath)

        # Load with MATLAB
        data_dir = os.path.abspath('sample_data')
        ml_eeg = self.eeglab.pop_loadset('filename', 'eeglab_data_hdf5.set', 'filepath', data_dir)

        eeg_compare(py_eeg, ml_eeg)

    def test_parity_epoched_data(self):
        """Test parity with continuous EEG data (single trial)."""
        if not self.matlab_available:
            self.skipTest("MATLAB not available for parity testing")

        filepath = 'sample_data/eeglab_data_epochs_ica_hdf5.set'

        py_eeg = pop_loadset_h5(filepath)

        # Load with MATLAB
        data_dir = os.path.abspath('sample_data')
        ml_eeg = self.eeglab.pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', data_dir)

        eeg_compare(py_eeg, ml_eeg)


class TestPopLoadsetH5RealData(unittest.TestCase):
    """Test pop_loadset_h5 with real HDF5 files without MATLAB dependency."""

    def test_compare_continuous_pop_loadset(self):
        EEG1 = pop_loadset('sample_data/eeglab_data.set')
        EEG2 = pop_loadset_h5('sample_data/eeglab_data_hdf5.set')

        eeg_compare(EEG1, EEG2)

    def test_compare_epochs_pop_loadset(self):
        EEG1 = pop_loadset('sample_data/eeglab_data_epochs_ica.set')
        EEG2 = pop_loadset_h5('sample_data/eeglab_data_epochs_ica_hdf5.set')

        eeg_compare(EEG1, EEG2)

    def test_direct_call_returns_zero_based_urevent_without_orphan_urchan(self):
        direct = pop_loadset_h5('sample_data/eeglab_data_hdf5.set')
        via_loadset = pop_loadset('sample_data/eeglab_data_hdf5.set')
        from_set = pop_loadset('sample_data/eeglab_data.set')

        urevents = [int(event['urevent']) for event in direct['event']]
        self.assertEqual(urevents, list(range(len(direct['urevent']))))
        self.assertEqual(urevents, [int(event['urevent']) for event in via_loadset['event']])
        self.assertEqual(urevents, [int(event['urevent']) for event in from_set['event']])
        for eeg in (direct, via_loadset, from_set):
            self.assertEqual(len(eeg['chanlocs']), eeg['nbchan'])
            self.assertTrue(all('urchan' not in chan for chan in eeg['chanlocs']))


if __name__ == '__main__':
    # test test_load_epoched_data only

    unittest.main()
