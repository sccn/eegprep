"""
Test suite for eeg_checkset.py - EEG structure validation and normalization.

This module tests the eeg_checkset function that validates and normalizes
EEG data structures, ensuring required fields exist and have correct types.
"""

import copy
import logging
import math
from pathlib import Path
import unittest
import sys
import numpy as np
import pytest
from scipy.io import loadmat, whosmat

# Add src to path for imports
sys.path.insert(0, 'src')
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset, strict_mode
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.miscfunc.pinv import pinv
from eegprep.functions.popfunc._matlab_fields import normalize_icachansind
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.popfunc.pop_epoch import pop_epoch
from eegprep.functions.popfunc.pop_importdata import pop_importdata
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_mergeset import pop_mergeset
from eegprep.functions.popfunc.pop_reref import pop_reref
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.sigprocfunc.ica_helpers import eeg_getica
from eegprep.utils.testing import DebuggableTestCase
from tests.eeglab_tests.backend import call_matlab


def test_ica_channel_copy_after_load_and_selection(epochs):
    for eeg in (epochs, pop_select(copy.deepcopy(epochs), nochannel=[0])):
        indices = eeg["chaninfo"]["icachansind"]
        np.testing.assert_array_equal(indices, eeg["icachansind"])
        assert not np.shares_memory(indices, eeg["icachansind"])


def test_checkset_default_ica_channels(epochs_without_ica_indices):
    eeg, expected = epochs_without_ica_indices
    checked = eeg_checkset(eeg)
    np.testing.assert_array_equal(checked["icachansind"], expected)
    np.testing.assert_array_equal(checked["chaninfo"]["icachansind"], expected)
    assert not np.shares_memory(checked["icachansind"], checked["chaninfo"]["icachansind"])


def test_ica_channel_copy_leaves_shared_chaninfo_unchanged(subset_ica):
    original = subset_ica["chaninfo"]["icachansind"].copy()
    checked = eeg_checkset(subset_ica.copy())
    np.testing.assert_array_equal(checked["chaninfo"]["icachansind"], subset_ica["icachansind"])
    np.testing.assert_array_equal(subset_ica["chaninfo"]["icachansind"], original)


def test_ica_channel_copy_preserves_structured_chaninfo(epochs):
    info = np.array([("+Y",)], dtype=[("nosedir", "U2")])
    checked = eeg_checkset(dict(epochs, chaninfo=info))
    assert checked["chaninfo"]["nosedir"] == "+Y"
    np.testing.assert_array_equal(checked["chaninfo"]["icachansind"], epochs["icachansind"])


def create_minimal_eeg():
    """Create a minimal EEG structure with only required fields."""
    return {
        'data': np.random.randn(32, 1000),  # 2D continuous data
        'srate': 250.0,
        'xmin': 0.0,
        'xmax': 4.0,
    }


@pytest.fixture(
    params=[
        ('common', ('Cz', 'Cz'), 'Cz'),
        ('common', ('EOG1', 'Cz'), 'EOG1'),
        ('common', ('average', 'average'), 'average'),
        ('common', ('02', '02'), '02'),
        ('Fz', ('Cz', 'Cz'), 'Cz'),
        ('common', ('', 'Cz'), 'common'),
        ('Fz', None, 'Fz'),
        ('averef', None, 'average'),
        ('averef', (), 'averef'),
    ]
)
def reference_case(request):
    ref, channel_refs, expected = request.param
    recording = pop_loadset('sample_data/eeglab_data.set', loadmode=[1, 2])
    data = recording['data'][:, :32]
    srate = recording['srate']
    # MATLAB linspace in eeg_checkset needs floating point time limits.
    eeg = {
        'data': data,
        'nbchan': 2.0,
        'pnts': 32.0,
        'trials': 1.0,
        'srate': srate,
        'xmin': 0.0,
        'xmax': 31 / srate,
        'ref': ref,
    }
    if channel_refs != ():
        fields = [('labels', object)]
        if channel_refs is not None:
            fields.append(('ref', object))
        channels = np.empty(2, dtype=fields)
        channels['labels'] = [loc['labels'] for loc in recording['chanlocs']]
        if channel_refs is not None:
            channels['ref'] = channel_refs
        eeg['chanlocs'] = channels
    return eeg, expected


def test_first_channel_reference(reference_case):
    eeg, expected = reference_case
    assert eeg_checkset(eeg)['ref'] == expected


def test_first_channel_reference_matches_matlab(reference_case, eeglab_matlab_engine):
    eeg, _ = reference_case
    matlab_eeg = call_matlab(eeglab_matlab_engine, 'eeg_emptyset')
    matlab_eeg.update(eeg)
    matlab = call_matlab(eeglab_matlab_engine, 'eeg_checkset', matlab_eeg)
    assert eeg_checkset(eeg)['ref'] == matlab['ref']


class TestEegChecksetTypeConversion(DebuggableTestCase):
    """Test type conversion and validation."""

    def test_xmax_converted_to_float(self):
        """Test that xmax is converted to float and EEGLAB-consistent timing."""
        eeg = create_minimal_eeg()
        eeg['xmax'] = 4  # Int

        result = eeg_checkset(eeg)

        self.assertEqual(result['xmax'], 3.996)
        self.assertIsInstance(result['xmax'], float)

    def test_epoch_latency_half_ulp_rounds_away_from_zero(self):
        eeg = {
            'data': np.zeros((1, 2, 2)),
            'nbchan': 1,
            'pnts': 2,
            'trials': 2,
            'srate': 1000.0,
            'xmin': 0.5e-11,
            'xmax': 0.5e-11 + 0.001,
            'event': [{'type': 'stim', 'latency': 1.0, 'epoch': 1}],
        }
        result = eeg_checkset(eeg)
        self.assertEqual(result['epoch'][0]['eventlatency'], [1e-8])

    def test_xmax_half_frame_uses_matlab_rounding(self):
        """100.5 frames snaps. Python round(100.5) is 100 and would keep 0.995 s."""
        eeg = {
            'data': np.zeros((1, 100)),
            'nbchan': 1,
            'pnts': 100,
            'trials': 1,
            'srate': 100.0,
            'xmin': 0.0,
            'xmax': 0.995,
        }
        result = eeg_checkset(eeg)
        self.assertAlmostEqual(result['xmax'], 0.99)

    def test_mixed_event_types_use_num2str(self):
        """65.0 next to a boundary becomes '65', the same text as num2str(65)."""
        eeg = create_minimal_eeg()
        eeg['event'] = [
            {'type': 65.0, 'latency': 10.0},
            {'type': 'boundary', 'latency': 40.0, 'duration': 1.0},
        ]
        result = eeg_checkset(eeg)
        self.assertEqual([event['type'] for event in result['event']], ['65', 'boundary'])

    def test_numeric_event_types_stay_numeric(self):
        eeg = create_minimal_eeg()
        eeg['event'] = [{'type': 65.0, 'latency': 10.0}, {'type': 2, 'latency': 20.0}]
        result = eeg_checkset(eeg)
        self.assertEqual([event['type'] for event in result['event']], [65.0, 2])

    def test_num2str_precision(self):
        cases = (
            (math.pi, '3.1416'),
            (1234.5678, '1234.5678'),
            (0.5, '0.5'),
            (1e20, '1e+20'),
        )
        for number, text in cases:
            with self.subTest(number=number):
                eeg = create_minimal_eeg()
                eeg['event'] = [
                    {'type': number, 'latency': 2.0},
                    {'type': 'boundary', 'latency': 4.0, 'duration': 1.0},
                ]
                result = eeg_checkset(eeg)
                self.assertEqual(result['event'][0]['type'], text)

    def test_eventconsistency_checks_past_the_first_100_events(self):
        eeg = create_minimal_eeg()
        eeg['event'] = [{'type': index + 1, 'latency': float(index + 1)} for index in range(100)]
        eeg['event'].append({'type': 'boundary', 'latency': 200.0, 'duration': 1.0})
        full = eeg_checkset(
            {
                'data': eeg['data'],
                'srate': eeg['srate'],
                'xmin': 0.0,
                'xmax': eeg['xmax'],
                'event': [dict(event) for event in eeg['event']],
            }
        )
        self.assertEqual(full['event'][0]['type'], 1)
        self.assertEqual(full['event'][-1]['type'], 'boundary')
        consistent = eeg_checkset(
            {
                'data': eeg['data'],
                'srate': eeg['srate'],
                'xmin': 0.0,
                'xmax': eeg['xmax'],
                'event': [dict(event) for event in eeg['event']],
            },
            'eventconsistency',
        )
        self.assertEqual(consistent['event'][0]['type'], '1')
        self.assertEqual(consistent['event'][-1]['type'], 'boundary')


class TestEegChecksetDataSqueezing(DebuggableTestCase):
    """Test 3D data squeezing behavior."""

    def test_3d_data_single_trial_squeezed(self):
        """Test that 3D data with single trial is squeezed to 2D."""
        eeg = create_minimal_eeg()
        eeg['data'] = np.random.randn(32, 1000, 1)  # 3D with single trial

        result = eeg_checkset(eeg)

        # Should be squeezed to 2D
        self.assertEqual(result['data'].ndim, 2)
        self.assertEqual(result['data'].shape, (32, 1000))

    def test_continuous_icaact_drops_trailing_trial_axis(self):
        data = np.arange(8, dtype=np.float64).reshape(1, 8)
        eeg = {
            'data': data,
            'nbchan': 1,
            'pnts': 8,
            'trials': 1,
            'srate': 128.0,
            'xmin': 0.0,
            'xmax': 7 / 128,
            'icaweights': np.array([[0.5]]),
            'icasphere': np.array([[1.0]]),
            'icawinv': np.array([[2.0]]),
            'icachansind': np.array([0]),
            'icaact': np.array([]),
        }

        result = eeg_checkset(eeg)

        self.assertEqual(result['icaact'].shape, (1, 8))

    def test_empty_icawinv_is_recomputed_from_weights_and_sphere(self):
        weights = np.array([[0.25, -0.5], [0.5, 0.25]], dtype=np.float64)
        sphere = np.array([[0.8, 0.1], [-0.2, 1.1]], dtype=np.float64)
        expected = pinv(weights @ sphere)
        for icawinv in (np.array([]), None):
            eeg = create_minimal_eeg()
            eeg.update(
                {
                    'icaweights': weights,
                    'icasphere': sphere,
                    'icawinv': icawinv,
                    'icachansind': np.arange(eeg['data'].shape[0]),
                    'icaact': np.array([]),
                }
            )
            result = eeg_checkset(eeg)
            np.testing.assert_allclose(result['icawinv'], expected)
            np.testing.assert_allclose(result['icaweights'], weights)

    def test_icaact_product_uses_the_data_dtype(self):
        weights = np.array([[0.25, -0.5, 0.125, 0.125]], dtype=np.float64)
        sphere = np.eye(4, dtype=np.float64)
        data = np.arange(1, 33, dtype=np.float32).reshape(4, 8)
        eeg = {
            'data': data,
            'nbchan': 4,
            'pnts': 8,
            'trials': 1,
            'srate': 128.0,
            'xmin': 0.0,
            'xmax': 7 / 128,
            'icaweights': weights,
            'icasphere': sphere,
            'icawinv': np.linalg.pinv(weights @ sphere),
            'icachansind': np.arange(4),
            'icaact': np.array([]),
        }

        result = eeg_checkset(eeg)

        flat = np.asfortranarray(np.asarray(result['data']).reshape(result['data'].shape[0], -1, order='F'))
        unmixing = np.asfortranarray(np.asarray(result['icaweights'])) @ np.asfortranarray(
            np.asarray(result['icasphere'])
        )
        expected = np.asfortranarray(unmixing, dtype=np.float32) @ flat
        self.assertEqual(result['icaact'].dtype, np.float32)
        np.testing.assert_array_equal(result['icaact'], expected)

    def test_rank_reduced_decomposition_keeps_its_activations(self):
        """eeg_checkset.m:997 compares icachansind with the sphere columns, so two components of four channels are valid."""
        weights = np.array([[1.0, 0.5], [-0.5, 1.0]])
        sphere = np.array([[0.5, 0.25, 0.0, -0.25], [0.0, 0.5, -0.5, 0.25]])
        data = np.arange(1, 33, dtype=np.float32).reshape(4, 8)
        eeg = {
            'data': data,
            'nbchan': 4,
            'pnts': 8,
            'trials': 1,
            'srate': 128.0,
            'xmin': 0.0,
            'xmax': 7 / 128,
            'icaweights': weights,
            'icasphere': sphere,
            'icawinv': np.linalg.pinv(weights @ sphere),
            'icachansind': np.arange(4),
            'icaact': np.array([]),
        }

        result = eeg_checkset(eeg)

        self.assertEqual(result['icaact'].shape, (2, 8))
        unmixing = np.asarray(result['icaweights']) @ np.asarray(result['icasphere'])
        # A single precision product of samples up to 32: one float32 step of 32 is 3.8e-6.
        np.testing.assert_allclose(result['icaact'], unmixing @ data, rtol=0, atol=1e-5)

    def test_single_trial_clears_epoch_and_event_epoch_field(self):
        """Like eeg_checkset.m, trials == 1 drops the epoch struct and event.epoch."""
        eeg = pop_loadset('sample_data/eeglab_data_epochs_ica.set')
        eeg['data'] = eeg['data'][:, :, :1]
        eeg['trials'] = 1
        eeg['event'] = [ev for ev in eeg['event'] if ev['epoch'] == 1]
        eeg['epoch'] = eeg['epoch'][:1]
        self.assertEqual(len(eeg['epoch']), 1)

        result = eeg_checkset(eeg)

        self.assertEqual(len(result['epoch']), 0)
        self.assertEqual(len(result['event']), 3)
        self.assertFalse(any('epoch' in ev for ev in result['event']))


class TestEegChecksetStrictMode(DebuggableTestCase):
    """Test strict mode functionality."""

    def test_strict_mode_context_manager(self):
        """Test that strict mode context manager works correctly."""
        eeg1 = create_minimal_eeg()
        eeg2 = create_minimal_eeg()

        # Add invalid ICA setup
        eeg1['icaweights'] = np.random.randn(8, 32)
        eeg1['icasphere'] = np.random.randn(16, 16)  # Wrong size

        # Should work inside strict_mode(False)
        with strict_mode(False):
            result1 = eeg_checkset(eeg1)
            self.assertIsNotNone(result1)

        # Should revert to strict mode after context
        eeg2['icaweights'] = np.random.randn(8, 32)
        eeg2['icasphere'] = np.random.randn(16, 16)  # Wrong size

        with self.assertRaises(Exception):
            eeg_checkset(eeg2)


CHECKSET_LOGGER = 'eegprep.functions.adminfunc.eeg_checkset'


@pytest.mark.parametrize(
    "latencies, kept, count",
    [
        ([500], [], "1/1"),
        ([10, 500], [10], "1/2"),
        ([np.nan, {"type": "boundary", "latency": 0.5, "duration": 0}, 10, 500], [10], "1/2"),
        ([0.3, 0.5, 50, 101, 102], [0.5, 50, 101], "2/5"),
        ([0.5, 101], [0.5, 101], None),
    ],
)
def test_eventconsistency_warns_for_out_of_bounds_events(caplog, latencies, kept, count):
    eeg = eeg_emptyset()
    eeg.update(nbchan=1, pnts=100, trials=1, srate=100, xmin=0, xmax=0.99, data=np.zeros((1, 100), np.float32))
    eeg["event"] = [item if isinstance(item, dict) else {"type": "stim", "latency": item} for item in latencies]

    with caplog.at_level(logging.WARNING, logger=CHECKSET_LOGGER):
        result = eeg_checkset(eeg, "eventconsistency")

    assert [event["latency"] for event in result["event"]] == kept
    warnings = [entry for entry in caplog.record_tuples if "out-of-bounds" in entry[2]]
    message = f"eeg_checkset warning: {count} events had out-of-bounds latencies and were removed"
    assert warnings == ([] if count is None else [(CHECKSET_LOGGER, logging.WARNING, message)])


def _field_warnings(caplog):
    return [r.getMessage() for r in caplog.records if r.getMessage().startswith("Field '")]


def test_ascii_import_store_and_round_trip_emit_no_field_warnings(caplog, tmp_path):
    samples = np.arange(10000.0).reshape(10, 1000)
    path = tmp_path / 'samples.txt'
    np.savetxt(path, samples)
    with caplog.at_level(logging.WARNING, logger=CHECKSET_LOGGER):
        eeg = pop_importdata(data=str(path), dataformat='ascii', srate=250)
        session = EEGPrepSession()
        session.store_current(eeg, new=True)
        pop_saveset(session.EEG, str(tmp_path / 'samples.set'))
        loaded = pop_loadset(str(tmp_path / 'samples.set'))
    assert _field_warnings(caplog) == []
    np.testing.assert_array_equal(loaded['data'], samples)
    stored_types = {name: kind for name, _, kind in whosmat(tmp_path / 'samples.set')}
    assert stored_types['session'] == stored_types['run'] == 'double'
    subset = pop_loadset(str(tmp_path / 'samples.set'), loadmode=[1, 2])
    assert subset['icachansind'].dtype.kind in 'iu'
    for dataset in (eeg_emptyset(), eeg, session.EEG, loaded):
        assert dataset['session'] == dataset['run'] == ''
        assert dataset['icachansind'].dtype.kind == 'i'
        for field in ('urchanlocs', 'urevent', 'eventdescription', 'epochdescription', 'specdata', 'specicaact'):
            assert isinstance(dataset[field], np.ndarray) and dataset[field].size == 0


@pytest.mark.parametrize("empty", [[], np.array([])])
def test_checkset_removes_urchan_only_from_checked_channels(empty):
    eeg = pop_loadset("sample_data/eeglab_data_with_ica_tmp.set")
    original = eeg["chanlocs"]
    eeg["urchanlocs"] = empty

    for _ in range(2):
        eeg = eeg_checkset(eeg)
        assert len(eeg["chanlocs"]) == len(original)
        assert all("urchan" not in chan for chan in eeg["chanlocs"])
    assert original[0]["urchan"] == 0
    for chan, source in zip(eeg["chanlocs"], original):
        np.testing.assert_equal(chan, {key: value for key, value in source.items() if key != "urchan"})


def test_checkset_preserves_reversed_urchan_until_originals_are_empty():
    eeg = pop_loadset("sample_data/eeglab_data_with_ica_tmp.set")
    eeg["urchanlocs"] = eeg["urchanlocs"][::-1]
    indices = list(reversed(range(eeg["nbchan"])))
    for chan, index in zip(eeg["chanlocs"], indices):
        chan["urchan"] = index

    eeg = eeg_checkset(eeg)
    assert [chan["urchan"] for chan in eeg["chanlocs"]] == indices
    assert [chan["labels"] for chan in eeg["urchanlocs"]] == [chan["labels"] for chan in eeg["chanlocs"][::-1]]

    del eeg["urchanlocs"]
    eeg = eeg_checkset(eeg)
    assert eeg["urchanlocs"].size == 0
    assert [chan["urchan"] for chan in eeg["chanlocs"]] == indices
    eeg = eeg_checkset(eeg)
    assert all("urchan" not in chan for chan in eeg["chanlocs"])


def test_populated_sequences_and_spectra_are_checked_by_content(caplog):
    eeg = create_minimal_eeg()
    eeg['event'] = [{'type': 'a', 'latency': 1, 'urevent': 0}]
    eeg['urevent'] = [{'type': 'a', 'latency': 1}]
    eeg['eventdescription'] = ['type', 'latency', 'urevent']
    eeg['specdata'] = np.zeros((32, 10))
    with caplog.at_level(logging.WARNING, logger=CHECKSET_LOGGER):
        eeg_checkset(eeg)
        assert _field_warnings(caplog) == []
        eeg['urevent'] = [1, 2]
        eeg['specdata'] = 'spectra'
        eeg_checkset(eeg)
    warnings = _field_warnings(caplog)
    assert any("'urevent'" in w and 'dictionaries' in w for w in warnings)
    assert any("'specdata'" in w for w in warnings)


def test_recheck_and_reload_populated_optional_fields(tmp_path):
    eeg = create_minimal_eeg()
    spectrum = np.arange(6, dtype=np.float32).reshape(1, 6)
    eeg.update(
        nbchan=1,
        session="01",
        run=np.int32(2),
        icachansind=[0.0, 31.0],
        urchanlocs=[{"labels": "Cz"}],
        event=[{"type": "stim", "latency": 3.0, "urevent": 0}],
        urevent=[{"type": "stim", "latency": 3.0}],
        eventdescription=[["first", "next "], "latency", "urevent"],
        epochdescription=["trial"],
        specdata=spectrum,
        specicaact=[[1.0, 2.0]],
    )
    eeg_checkset(eeg)
    assert eeg["specdata"] is spectrum
    saved_fields = {
        field: eeg[field]
        for field in (
            "icachansind",
            "urchanlocs",
            "urevent",
            "eventdescription",
            "epochdescription",
            "specdata",
            "specicaact",
        )
    }
    eeg_checkset(eeg)
    assert all(eeg[field] is original for field, original in saved_fields.items())
    path = str(tmp_path / "populated.set")
    pop_saveset(eeg, path)
    for dataset in (eeg, pop_loadset(path)):
        assert dataset["session"] == "01" and dataset["run"] == 2
        assert dataset["icachansind"].dtype.kind in "iu"
        np.testing.assert_array_equal(dataset["icachansind"], [0, 31])
        assert dataset["urchanlocs"].tolist() == [{"labels": "Cz"}]
        assert dataset["urevent"].tolist() == [{"type": "stim", "latency": 3.0}]
        assert list(dataset["eventdescription"][0]) == ["first", "next "]
        assert dataset["epochdescription"].tolist() == ["trial"]
        np.testing.assert_array_equal(dataset["specdata"], spectrum)
        assert dataset["specdata"].dtype == spectrum.dtype
        np.testing.assert_array_equal(dataset["specicaact"], [[1.0, 2.0]])


@pytest.mark.parametrize("value", [[2.5], [-1], [32], [np.inf]])
def test_checkset_rejects_invalid_channel_indices(value):
    eeg = create_minimal_eeg()
    eeg["icaweights"] = eeg["icasphere"] = np.eye(32)
    eeg["icachansind"] = value
    with pytest.raises(ValueError, match="icachansind"):
        eeg_checkset(eeg)


def test_text_arrays_of_descriptions_reload_as_separate_entries(tmp_path):
    eeg = create_minimal_eeg()
    eeg["event"] = [{"type": "a", "latency": 1}]
    eeg["eventdescription"] = np.array(["type", "latency"])
    eeg["epochdescription"] = np.array(["trial"])
    eeg_checkset(eeg)
    path = str(tmp_path / "described.set")
    pop_saveset(eeg, path)
    loaded = pop_loadset(path)
    assert loaded["eventdescription"].tolist() == ["type", "latency"]
    assert loaded["epochdescription"].tolist() == ["trial"]


def test_normalize_icachansind_rejects_fractional_indices():
    np.testing.assert_array_equal(normalize_icachansind([1.0, 3.0], matlab_one_based=True), [0, 2])
    with pytest.raises(ValueError, match='icachansind'):
        normalize_icachansind([1.0, 2.5], matlab_one_based=True)


def test_checkset_preserves_matching_gcompreject_and_resizes_mismatched():
    for flags in (
        np.array([0, 0, 1, 0], dtype=int),
        np.array([False, False, True, False], dtype=bool),
        np.array([[0.0, 0.0, 1.0, 0.0]], dtype=float),
        [0, 0, 1, 0],
    ):
        eeg = create_minimal_eeg()
        eeg.update(
            nbchan=4,
            data=np.zeros((4, 1000)),
            icaweights=np.eye(4),
            icasphere=np.eye(4),
            icawinv=np.eye(4),
            icachansind=np.arange(4),
            reject={'gcompreject': flags.copy() if isinstance(flags, np.ndarray) else list(flags)},
        )
        checked = eeg_checkset(eeg_checkset(eeg))
        stored = checked['reject']['gcompreject']
        if isinstance(flags, np.ndarray):
            assert isinstance(stored, np.ndarray)
            assert stored.shape == flags.shape
            assert stored.dtype == flags.dtype
            np.testing.assert_array_equal(stored, flags)
        else:
            assert stored == flags

    wrong_len = create_minimal_eeg()
    wrong_len.update(
        nbchan=4,
        data=np.zeros((4, 1000)),
        icaweights=np.eye(4),
        icasphere=np.eye(4),
        icawinv=np.eye(4),
        icachansind=np.arange(4),
        reject={'gcompreject': np.array([1, 0])},
    )
    resized = eeg_checkset(wrong_len)
    assert resized['reject']['gcompreject'].shape == (4,)
    np.testing.assert_array_equal(resized['reject']['gcompreject'], np.zeros(4))

    no_ica = create_minimal_eeg()
    no_ica['reject'] = {'gcompreject': np.zeros((1, 0))}
    checked_no_ica = eeg_checkset(no_ica)
    assert checked_no_ica['reject']['gcompreject'].size == 0


def test_checkset_fills_electrode_marks_preserves_custom_colors_and_copies_dicts():
    eeg = create_minimal_eeg()
    custom_col = np.array([0.1, 0.2, 0.3])
    eeg['reject'] = {
        'rejthresh': np.array([1, 0, 1, 0, 1]),
        'rejthreshE': np.array([]),
        'icarejthresh': np.array([1, 1, 0, 0, 1]),
        'rejmanualcol': custom_col,
        'rejmanualwinrej': np.ones((1, 5)),
    }
    eeg['stats'] = {'jp': np.array([1.5, 2.5])}

    shallow_copy = dict(eeg)
    checked = eeg_checkset(shallow_copy)

    assert checked['reject']['rejthreshE'].shape == (32, 5)
    np.testing.assert_array_equal(checked['reject']['rejthreshE'], np.zeros((32, 5)))
    assert checked['reject']['icarejthreshE'].shape == (32, 5)
    np.testing.assert_array_equal(checked['reject']['icarejthreshE'], np.zeros((32, 5)))
    np.testing.assert_array_equal(checked['reject']['rejmanualcol'], custom_col)
    assert 'rejmanualwinrej' in checked['reject']
    np.testing.assert_array_equal(checked['stats']['jp'], np.array([1.5, 2.5]))

    assert set(eeg['reject'].keys()) == {
        'rejthresh',
        'rejthreshE',
        'icarejthresh',
        'rejmanualcol',
        'rejmanualwinrej',
    }
    assert set(eeg['stats'].keys()) == {'jp'}


def test_second_checkset_call_keeps_ica_weights_and_rms_backup():
    eeg = pop_loadset('sample_data/eeglab_data_epochs_ica.set')
    icaweights = eeg['icaweights'].copy()
    icawinv = eeg['icawinv'].copy()
    icaweights_beforerms = eeg['etc']['icaweights_beforerms'].copy()
    icasphere_beforerms = eeg['etc']['icasphere_beforerms'].copy()
    icaact = eeg['icaact'].copy()

    checked = eeg_checkset(eeg)

    assert np.array_equal(checked['icaweights'], icaweights)
    assert np.array_equal(checked['icawinv'], icawinv)
    assert np.array_equal(checked['etc']['icaweights_beforerms'], icaweights_beforerms)
    assert np.array_equal(checked['etc']['icasphere_beforerms'], icasphere_beforerms)
    assert np.array_equal(checked['icaact'], icaact)


@pytest.mark.parametrize('mode', ['empty', 'short'])
def test_checkset_scales_again_when_activations_are_missing_or_missized(mode):
    eeg = pop_loadset('sample_data/eeglab_data_epochs_ica.set')
    n_components = eeg['icaweights'].shape[0]
    pnts = eeg['pnts']
    unscaled_weights = eeg['icaweights'] * np.linspace(0.5, 2.0, n_components)[:, np.newaxis]
    eeg['icaweights'] = unscaled_weights.copy()
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        eeg['icawinv'] = pinv(eeg['icaweights'] @ eeg['icasphere'])
    eeg['icaact'] = np.array([]) if mode == 'empty' else eeg['icaact'][:, :-1]

    checked = eeg_checkset(eeg)

    rms = np.sqrt(np.mean(checked['icawinv'] ** 2, axis=0))
    np.testing.assert_allclose(rms, np.ones(n_components), rtol=1e-12, atol=0.0)
    assert np.array_equal(checked['etc']['icaweights_beforerms'], unscaled_weights)
    assert checked['icaact'].shape[:2] == (n_components, pnts)


def test_checkset_accepts_nested_list_icaact():
    eeg = pop_loadset('sample_data/eeglab_data_epochs_ica.set')
    icaweights = eeg['icaweights'].copy()
    expected_icaact = eeg['icaact'].copy()
    eeg['icaact'] = eeg['icaact'].tolist()

    checked = eeg_checkset(eeg)

    assert np.array_equal(checked['icaweights'], icaweights)
    assert np.array_equal(checked['icaact'], expected_icaact)


_reference_defaults = pytest.mark.parametrize(
    'ref, with_locations, expected',
    [
        pytest.param(None, True, 'common', id='missing'),
        pytest.param('', True, 'common', id='empty-text'),
        pytest.param(np.array([]), True, 'common', id='empty-array'),
        pytest.param(np.array([]), False, 'common', id='no-locations'),
        pytest.param(' ', True, ' ', id='space'),
        pytest.param('Fz', True, 'Fz', id='named'),
    ],
)


def _prepare_reference(eeg, ref, with_locations):
    if ref is None:
        del eeg['ref']
    else:
        eeg['ref'] = ref
    if not with_locations:
        eeg['chanlocs'] = np.array([])


@_reference_defaults
def test_reference_default(ref, with_locations, expected):
    eeg = pop_loadset('sample_data/eeglab_data.set')
    _prepare_reference(eeg, ref, with_locations)
    samples = eeg['data'].copy()
    checked = eeg_checkset(eeg)
    assert checked['ref'] == expected
    np.testing.assert_array_equal(checked['data'], samples)


@_reference_defaults
def test_reference_default_matches_matlab(ref, with_locations, expected, eeglab_matlab_engine):
    eeg = pop_loadset('sample_data/eeglab_data.set')
    _prepare_reference(eeg, ref, with_locations)
    sample_path = str(Path('sample_data/eeglab_data.set').resolve())
    matlab_eeg = call_matlab(eeglab_matlab_engine, 'pop_loadset', sample_path)
    _prepare_reference(matlab_eeg, ref, with_locations)
    matlab = call_matlab(eeglab_matlab_engine, 'eeg_checkset', matlab_eeg)
    assert eeg_checkset(eeg)['ref'] == matlab['ref'] == expected


def test_onefile_info_mode_keeps_in_set_file_until_loaddata(tmp_path, caplog):
    eeg = pop_loadset('sample_data/eeglab_data.set')
    expected = eeg['data'].copy()
    set_path = tmp_path / 'onefile.set'
    pop_saveset(eeg, str(set_path), savemode='onefile')

    with caplog.at_level(logging.WARNING, logger=CHECKSET_LOGGER):
        info = pop_loadset(str(set_path), loadmode='info')
        assert info['data'] == 'in set file'
        checked = eeg_checkset(copy.deepcopy(info))
        assert checked['data'] == 'in set file'
        loaded = eeg_checkset(copy.deepcopy(info), 'loaddata')

    assert _field_warnings(caplog) == []
    np.testing.assert_array_equal(loaded['data'], expected)


@pytest.mark.parametrize('dataset_path', ['sample_data/eeglab_data.set', 'sample_data/eeglab_data_epochs_ica.set'])
@pytest.mark.parametrize('option_single', [0, 1])
def test_loaddata_reader_is_bit_equal_to_full_load_for_both_precisions(monkeypatch, dataset_path, option_single):
    monkeypatch.setitem(EEG_OPTIONS, 'option_single', option_single)
    full = pop_loadset(dataset_path)
    info = pop_loadset(dataset_path, loadmode='info')

    loaded = eeg_checkset(copy.deepcopy(info), 'loaddata')

    assert loaded['data'].dtype == full['data'].dtype
    np.testing.assert_array_equal(loaded['data'], full['data'])


def test_eeg_getica_on_header_only_matches_full_load():
    full = pop_loadset('sample_data/eeglab_data_epochs_ica.set')
    info = pop_loadset('sample_data/eeglab_data_epochs_ica.set', loadmode='info')

    activations = eeg_getica(info)

    np.testing.assert_array_equal(activations, eeg_getica(full))
    assert info['data'] == 'eeglab_data_epochs_ica.fdt'
    assert np.asarray(info['icaact']).size == 0


@pytest.mark.parametrize(
    'name,run_op',
    [
        (
            'pop_select',
            lambda info, full: (
                pop_select(info, channel=[0, 2], time=[0, 5]),
                pop_select(full, channel=[0, 2], time=[0, 5]),
            ),
        ),
        (
            'pop_epoch',
            lambda info, full: (pop_epoch(info, ['square'], [-1, 2])[0], pop_epoch(full, ['square'], [-1, 2])[0]),
        ),
        ('pop_reref', lambda info, full: (pop_reref(info, []), pop_reref(full, []))),
        (
            'pop_mergeset',
            lambda info, full: (
                pop_mergeset(info, info),
                pop_mergeset(full, full),
            ),
        ),
        (
            'pop_chanevent',
            lambda info, full: (
                pop_chanevent(info, 1, 'edge', 'leading'),
                pop_chanevent(full, 1, 'edge', 'leading'),
            ),
        ),
    ],
)
def test_sample_needing_pop_functions_load_header_only_copy_without_mutating_input(name, run_op):
    del name
    full = pop_loadset('sample_data/eeglab_data.set')
    info = pop_loadset('sample_data/eeglab_data.set', loadmode='info')

    out_info, out_full = run_op(info, full)

    assert info['data'] == 'eeglab_data.fdt'
    np.testing.assert_array_equal(out_info['data'], out_full['data'])
    assert out_info['nbchan'] == out_full['nbchan']
    assert out_info['pnts'] == out_full['pnts']
    assert out_info['trials'] == out_full['trials']
    assert len(out_info['event']) == len(out_full['event'])


@pytest.mark.parametrize('checks', [(), ('eventconsistency',)])
@pytest.mark.parametrize(
    'events,descriptions,expected',
    [
        ([], ['stimulus', 'time', 'trial', 'extra'], []),
        (
            [{'type': 'a', 'latency': 10, 'epoch': 1}],
            ['stimulus', 'time', 'trial', 'extra'],
            ['stimulus', 'time', 'trial'],
        ),
        ([{'type': 'a', 'latency': 10, 'epoch': 1}], ['x'], ['x', '', '']),
        ([{'type': 'a', 'latency': 10, 'epoch': 1}], {'latency': 't'}, ['', 't', '']),
    ],
)
def test_checkset_matches_eventdescription_to_event_fields(checks, events, descriptions, expected):
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=1,
        pnts=100,
        trials=2,
        srate=100,
        xmin=0,
        xmax=0.99,
        data=np.zeros((1, 100, 2), np.float32),
        event=[dict(event) for event in events],
        eventdescription=dict(descriptions) if isinstance(descriptions, dict) else list(descriptions),
    )

    checked = eeg_checkset(eeg, *checks)

    assert isinstance(checked['eventdescription'], np.ndarray)
    assert checked['eventdescription'].tolist() == expected


@pytest.mark.parametrize('checks', [(), ('eventconsistency',)])
def test_checkset_matches_eventdescription_before_dropping_single_trial_epoch(checks):
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=1,
        pnts=100,
        trials=1,
        srate=100,
        xmin=0,
        xmax=0.99,
        data=np.zeros((1, 100), np.float32),
        event=[{'type': 'a', 'latency': 10, 'epoch': 1}],
        eventdescription=['stimulus', 'time', 'trial', 'extra'],
    )

    first = eeg_checkset(eeg, *checks)
    assert first['eventdescription'].tolist() == ['stimulus', 'time', 'trial']

    second = eeg_checkset(first, *checks)
    assert second['eventdescription'].tolist() == ['stimulus', 'time']


@pytest.mark.parametrize('checks', [(), ('eventconsistency',)])
@pytest.mark.parametrize(
    'types,expected',
    [(('a', 2), ['stimulus', 'time']), (('a', 'b'), ['stimulus', 'time', ''])],
)
def test_mixed_event_types_match_eventdescription_after_dropping_epoch(checks, types, expected):
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=1,
        pnts=100,
        trials=1,
        srate=100,
        xmin=0,
        xmax=0.99,
        data=np.zeros((1, 100), np.float32),
        event=[{'type': kind, 'latency': 10 * (index + 1), 'epoch': 1} for index, kind in enumerate(types)],
        eventdescription=['stimulus', 'time'],
    )

    assert eeg_checkset(eeg, *checks)['eventdescription'].tolist() == expected


@pytest.mark.parametrize(
    'descriptions,kind',
    [(None, 'f'), (np.array([]), 'f'), ([], 'U'), (np.array([], dtype=object), 'U')],
    ids=['absent', 'numeric', 'list', 'cell'],
)
def test_missing_eventdescription_saves_the_empty_cells_of_eeglab(tmp_path, descriptions, kind):
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=1,
        pnts=100,
        trials=1,
        srate=100,
        xmin=0,
        xmax=0.99,
        data=np.zeros((1, 100), np.float32),
        event=[{'type': 'a', 'latency': 10}],
    )
    del eeg['eventdescription']
    if descriptions is not None:
        eeg['eventdescription'] = descriptions

    path = tmp_path / 'descriptions.set'
    pop_saveset(eeg_checkset(eeg), str(path))
    cells = loadmat(path)['eventdescription'].ravel()

    assert [(cell.dtype.kind, cell.size) for cell in cells] == [(kind, 0), (kind, 0)]


if __name__ == '__main__':
    unittest.main()
