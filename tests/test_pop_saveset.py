import copy
import os
import stat
import tempfile
import unittest
from pathlib import Path

import h5py
import numpy as np
import pytest
import scipy.io

from eegprep import pop_loadset, pop_saveset  # Explicitly import pop_resample
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.popfunc.eeg_compare import eeg_compare
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_editeventvals import pop_editeventvals
from eegprep.functions.popfunc.pop_loadset_h5 import _read_set_h5
from eegprep.functions.popfunc.pop_mneio import pop_mneio


@pytest.mark.parametrize("version", ["6", "7.3"])
def test_saveset_default_ica_channels(epochs_without_ica_indices, tmp_path, version):
    eeg, expected = epochs_without_ica_indices
    path = tmp_path / "default.set"
    pop_saveset(eeg, str(path), version=version)
    saved = scipy.io.loadmat(path, simplify_cells=True) if version == "6" else _read_set_h5(path)
    np.testing.assert_array_equal(saved["icachansind"].ravel(), expected + 1)
    np.testing.assert_array_equal(saved["chaninfo"]["icachansind"].ravel(), expected + 1)
    assert np.size(eeg.get("icachansind", [])) == 0


@pytest.mark.parametrize("version", ["6", "7.3"])
@pytest.mark.parametrize("chaninfo", ["structured", None, "empty"])
def test_saveset_non_dict_chaninfo(subset_ica, tmp_path, version, chaninfo):
    indices = subset_ica["icachansind"].copy()
    if chaninfo == "structured":
        info = np.array([(indices.copy(), "+Y")], dtype=[("icachansind", object), ("nosedir", object)])
    else:
        info = None if chaninfo is None else np.array([])
    subset_ica["chaninfo"] = info
    path = tmp_path / "subset.set"
    pop_saveset(subset_ica, str(path), version=version)
    saved = scipy.io.loadmat(path, simplify_cells=True) if version == "6" else _read_set_h5(path)
    np.testing.assert_array_equal(saved["icachansind"].ravel(), indices + 1)
    np.testing.assert_array_equal(saved["chaninfo"]["icachansind"].ravel(), indices + 1)
    if chaninfo == "structured":
        assert saved["chaninfo"]["nosedir"] == "+Y"
        np.testing.assert_array_equal(info["icachansind"][0], indices)


@pytest.mark.parametrize("version", ["6", "7.3"])
def test_saveset_refreshes_stale_ica_channel_copy(subset_ica, tmp_path, version):
    indices = subset_ica["icachansind"].copy()
    stale = subset_ica["chaninfo"]["icachansind"].copy()
    for i in range(2):
        path = tmp_path / f"ica{i}.set"
        pop_saveset(subset_ica, str(path), version=version)
        if version == "6":
            saved = scipy.io.loadmat(path, simplify_cells=True)
            top = saved["icachansind"]
            nested = saved["chaninfo"]["icachansind"]
        else:
            with h5py.File(path) as saved:
                top = saved["icachansind"][()]
                nested = saved["chaninfo/icachansind"][()]
        np.testing.assert_array_equal(top.ravel(), indices + 1)
        np.testing.assert_array_equal(nested.ravel(), indices + 1)
        np.testing.assert_array_equal(subset_ica["icachansind"], indices)
        np.testing.assert_array_equal(subset_ica["chaninfo"]["icachansind"], stale)


# where the test resources
local_url = os.path.join(os.path.dirname(__file__), '../sample_data/')


@pytest.mark.skipif(os.name == "nt", reason="Windows does not use POSIX permission bits")
@pytest.mark.parametrize(
    ("first", "second"),
    [("onefile", "onefile"), ("twofiles", "twofiles"), ("onefile", "twofiles")],
)
def test_saveset_preserves_private_permissions(tmp_path, first, second):
    eeg = pop_loadset(os.path.join(local_url, "eeglab_data.set"))
    samples = eeg["data"].copy()
    target = tmp_path / "private.set"
    sidecar = target.with_suffix(".fdt")
    previous = os.umask(0o022)
    try:
        pop_saveset(eeg, str(target), savemode=first)
        assert sidecar.exists() == (first == "twofiles")
        for path in tmp_path.glob("private.*"):
            assert stat.S_IMODE(path.stat().st_mode) == 0o644
            path.chmod(0o600)
        pop_saveset(eeg, str(target), savemode=second)
    finally:
        os.umask(previous)

    assert stat.S_IMODE(target.stat().st_mode) == 0o600
    if second == "twofiles":
        assert stat.S_IMODE(sidecar.stat().st_mode) == 0o600
    assert not list(tmp_path.glob("*.tmp"))
    np.testing.assert_array_equal(pop_loadset(str(target))["data"], samples)


@pytest.fixture
def linked_eeg():
    eeg = eeg_emptyset()
    eeg["data"] = np.arange(20, dtype=np.float32).reshape(2, 10)
    eeg["srate"] = 100
    eeg["setname"] = "Second"
    return eeg_checkset(eeg)


@pytest.mark.skipif(os.name == "nt", reason="Creating symbolic links may require privileges on Windows")
@pytest.mark.parametrize("version", ["6", "7.3"])
@pytest.mark.parametrize(("savemode", "link_fdt"), [("onefile", False), ("twofiles", False), ("twofiles", True)])
@pytest.mark.parametrize("target_exists", [True, False])
def test_saveset_writes_through_symbolic_links(tmp_path, linked_eeg, version, savemode, link_fdt, target_exists):
    target = tmp_path / "store" / "real.set"
    target.parent.mkdir()
    link = tmp_path / "s.set"
    sidecar = link.with_suffix(".fdt")
    link.symlink_to("store/real.set")
    if link_fdt:
        sidecar.symlink_to("store/real.fdt")
    if target_exists:
        first = dict(linked_eeg, setname="First", data=-linked_eeg["data"])
        pop_saveset(first, target, version=version, savemode="twofiles" if link_fdt else "onefile")

    saved = pop_saveset(linked_eeg, link, version=version, savemode=savemode)

    assert link.readlink() == Path("store/real.set")
    header = _read_set_h5(str(target)) if version == "7.3" else scipy.io.loadmat(target, simplify_cells=True)
    assert header["setname"] == "Second"
    for dataset in (saved, header):
        assert dataset["filename"] == "s.set"
        assert dataset["filepath"] == str(tmp_path)
        if savemode == "twofiles":
            assert dataset["datfile"] == "s.fdt"
    if link_fdt:
        assert sidecar.readlink() == Path("store/real.fdt")
        samples = np.fromfile(target.with_suffix(".fdt"), dtype="<f4")
        np.testing.assert_array_equal(samples, linked_eeg["data"].ravel(order="F"))
    else:
        assert not sidecar.is_symlink()
        assert sidecar.is_file() == (savemode == "twofiles")
        assert not target.with_suffix(".fdt").exists()
    np.testing.assert_array_equal(pop_loadset(str(link))["data"], linked_eeg["data"])
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.skipif(os.name == "nt", reason="Requires POSIX permissions and symbolic links")
@pytest.mark.parametrize("problem", ["missing_folder", "readonly_set", "readonly_fdt"])
def test_saveset_refuses_invalid_symbolic_links(tmp_path, linked_eeg, problem):
    if problem.startswith("readonly") and os.geteuid() == 0:
        pytest.skip("Root can write read-only files")
    target = tmp_path / "real.set"
    data = target.with_suffix(".fdt")
    pop_saveset(dict(linked_eeg, setname="First", data=-linked_eeg["data"]), target, savemode="twofiles")
    link = tmp_path / "s.set"
    sidecar = link.with_suffix(".fdt")
    destination = Path("old/../real.set") if problem == "missing_folder" else Path("real.set")
    link.symlink_to(destination)
    sidecar.symlink_to(data.name)
    if problem == "readonly_set":
        target.chmod(0o444)
    if problem == "readonly_fdt":
        data.chmod(0o444)
    before = target.read_bytes(), data.read_bytes()

    with pytest.raises(ValueError, match="could not write" if problem == "missing_folder" else "read-only"):
        pop_saveset(linked_eeg, link, savemode="twofiles")

    assert link.readlink() == destination
    assert sidecar.readlink() == Path(data.name)
    assert (target.read_bytes(), data.read_bytes()) == before
    assert not list(tmp_path.rglob("*.tmp"))


class TestPopSaveset(unittest.TestCase):
    def setUp(self):
        pass

    def test_saveset_does_not_mutate_caller_indices(self):
        EEG = pop_loadset(os.path.join(local_url, 'eeglab_data_with_ica_tmp.set'))

        chanlocs = EEG['chanlocs']
        events = EEG['event']
        urchan_before = [int(c['urchan']) for c in chanlocs if 'urchan' in c]
        urevent_before = [int(ev['urevent']) for ev in events if 'urevent' in ev]
        latency_before = [float(ev['latency']) for ev in events if 'latency' in ev]
        self.assertTrue(urchan_before, "Dataset must have urchan values to exercise the regression")
        self.assertTrue(urevent_before, "Dataset must have urevent values to exercise the regression")

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'roundtrip.set')
            pop_saveset(EEG, out)
            # A second save must not double-increment the caller's in-memory indices.
            pop_saveset(EEG, out)

        urchan_after = [int(c['urchan']) for c in EEG['chanlocs'] if 'urchan' in c]
        urevent_after = [int(ev['urevent']) for ev in EEG['event'] if 'urevent' in ev]
        latency_after = [float(ev['latency']) for ev in EEG['event'] if 'latency' in ev]

        self.assertEqual(urchan_after, urchan_before)  # still 0-based in memory
        self.assertEqual(urevent_after, urevent_before)
        np.testing.assert_array_equal(latency_after, latency_before)

    def test_saveset_writes_empty_icaact_and_load_recomputes(self):
        data = np.arange(20, dtype=np.float64).reshape(4, 5)
        weights = np.array([[0.25, -0.5, 0.125, 0.125], [0.1, 0.2, -0.3, 0.4]])
        sphere = np.eye(4)
        eeg = eeg_emptyset()
        eeg.update(
            {
                "setname": "ica-cache",
                "data": data,
                "nbchan": 4,
                "pnts": 5,
                "trials": 1,
                "srate": 100.0,
                "xmin": 0.0,
                "xmax": 0.04,
                "times": np.arange(5, dtype=float) * 10.0,
                "chanlocs": [{"labels": f"E{index}"} for index in range(1, 5)],
                "icaweights": weights,
                "icasphere": sphere,
                "icawinv": np.linalg.pinv(weights @ sphere),
                "icachansind": np.arange(4),
                "saved": "no",
            }
        )
        stale = np.full((2, 5), 7.0)
        eeg["icaact"] = stale

        with tempfile.TemporaryDirectory() as tmp:
            for savemode in ("onefile", "twofiles"):
                out = os.path.join(tmp, f"{savemode}.set")
                pop_saveset(eeg, out, savemode=savemode)
                np.testing.assert_array_equal(eeg["icaact"], stale)
                saved = scipy.io.loadmat(out, squeeze_me=False)
                self.assertEqual(saved["icaact"].shape, (0, 0))
                loaded = pop_loadset(out)
                reference = copy.deepcopy(eeg)
                reference["icaact"] = np.array([])
                if savemode == "twofiles":
                    reference["data"] = np.asarray(reference["data"], dtype=np.float32)
                expected = eeg_checkset(reference)["icaact"]
                np.testing.assert_array_equal(loaded["icaact"], expected)
                self.assertFalse(np.allclose(loaded["icaact"], stale))

    def test_saveset_writes_one_based_urevent_after_edit(self):
        EEG = pop_loadset(os.path.join(local_url, 'eeglab_data.set'))
        n_events = len(EEG['event'])
        # Append values follow the dataset's field order: type, position, latency.
        EEG = pop_editeventvals(EEG, "changefield", [2, "latency", 1.5], "append", [n_events, "new", 2, 100.0])
        in_memory = [int(ev['urevent']) for ev in EEG['event']]
        self.assertEqual(sorted(in_memory), list(range(n_events + 1)))  # 0-based, appended event gets 154

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'edited.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)
            on_disk = [int(ev.urevent) for ev in saved['event']]
            reloaded = pop_loadset(out)

        self.assertEqual(on_disk, [value + 1 for value in in_memory])
        self.assertEqual([int(ev['urevent']) for ev in reloaded['event']], in_memory)
        for event in reloaded['event']:
            self.assertEqual(reloaded['urevent'][int(event['urevent'])]['latency'], event['latency'])

    def test_saveset_writes_epoch_event_indices_one_based(self):
        src = os.path.join(local_url, 'eeglab_data_epochs_ica.set')
        EEG = pop_loadset(src)
        epoch_before = [(list(ep['event']), list(ep['eventurevent'])) for ep in EEG['epoch']]
        self.assertEqual(epoch_before[0], ([0, 1, 2], [0, 1, 2]))  # 0-based in memory

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'epochs.set')
            pop_saveset(EEG, out)

            raw_src = scipy.io.loadmat(src, squeeze_me=True, struct_as_record=False)['EEG'].epoch[0]
            raw_out = scipy.io.loadmat(out, squeeze_me=True, struct_as_record=False)['epoch'][0]
            np.testing.assert_array_equal(raw_src.event, [1, 2, 3])
            np.testing.assert_array_equal(raw_out.event, raw_src.event)  # 1-based on disk
            np.testing.assert_array_equal(raw_out.eventurevent, [1, 2, 3])

            reloaded = pop_loadset(out)

        epoch_after = [(list(ep['event']), list(ep['eventurevent'])) for ep in EEG['epoch']]
        self.assertEqual(epoch_after, epoch_before)  # caller's dict not mutated
        epoch_reloaded = [(list(ep['event']), list(ep['eventurevent'])) for ep in reloaded['epoch']]
        self.assertEqual(epoch_reloaded, epoch_before)  # round trip

    def test_saveset_writes_matlab_field_classes(self):
        # EEGLAB stores numeric fields as double and multi-event epoch fields as
        # cell arrays; int64/uint8 or char matrices break MATLAB arithmetic and
        # indexing code that expects those classes.
        EEG = pop_loadset(os.path.join(local_url, 'eeglab_data_epochs_ica.set'))
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'classes.set')
            pop_saveset(EEG, out)
            raw = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=False)
            reloaded = pop_loadset(out)

        ep = raw['epoch'][0, 0]
        self.assertEqual(ep.event.dtype, np.float64)
        np.testing.assert_array_equal(ep.event, [[1, 2, 3]])
        for name in ('eventtype', 'eventlatency', 'eventposition', 'eventurevent'):
            self.assertEqual(getattr(ep, name).dtype, object, name)  # MATLAB cell
            self.assertEqual(getattr(ep, name).shape, (1, 3), name)
        self.assertEqual(str(ep.eventtype[0, 0][0]), EEG['epoch'][0]['eventtype'][0])
        self.assertEqual(ep.eventlatency[0, 0].dtype, np.float64)
        self.assertEqual(ep.eventurevent[0, 0].dtype, np.float64)
        np.testing.assert_array_equal([c[0, 0] for c in ep.eventurevent[0]], [1, 2, 3])

        ev = raw['event'][0, 0]
        self.assertEqual(ev.position.dtype, np.float64)
        self.assertEqual(ev.urevent.dtype, np.float64)
        self.assertEqual(ev.epoch.dtype, np.float64)
        self.assertEqual(raw['icachansind'].dtype, np.float64)
        self.assertEqual(raw['chanlocs'][0, 0].urchan.dtype, np.float64)
        self.assertEqual(raw['urchanlocs'][0, 0].theta.dtype, np.float64)
        self.assertEqual(raw['reject'][0, 0].threshentropy.dtype, np.float64)
        self.assertEqual(raw['reject'][0, 0].gcompreject.dtype, np.float64)

        # In-memory round trip is unchanged by the on-disk classes.
        for before, after in zip(EEG['epoch'], reloaded['epoch']):
            self.assertEqual(list(before['event']), list(after['event']))
            self.assertEqual(list(before['eventtype']), list(after['eventtype']))
            np.testing.assert_allclose(before['eventlatency'], after['eventlatency'])

    def test_saveset_epoch_fields_are_scalars_with_one_event_per_epoch(self):
        # eeg_checkset.m only builds cell arrays when some epoch holds more than
        # one event; with at most one event per epoch each field is a bare value.
        EEG = pop_loadset(os.path.join(local_url, 'eeglab_data_epochs_ica.set'))
        seen = set()
        EEG['event'] = [ev for ev in EEG['event'] if not (ev['epoch'] in seen or seen.add(ev['epoch']))]
        EEG = eeg_checkset(EEG)
        self.assertTrue(all(len(ep['event']) == 1 for ep in EEG['epoch']))

        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'one_per_epoch.set')
            pop_saveset(EEG, out)
            ep = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['epoch'][0]

        self.assertEqual(float(ep.event), 1.0)
        self.assertIsInstance(ep.eventtype, str)
        self.assertEqual(np.ndim(ep.eventlatency), 0)
        self.assertEqual(np.ndim(ep.eventurevent), 0)

    def test_chanlocs_serialized_through_single_converter(self):
        # The primary EEG.chanlocs struct must be serialized through the same
        # canonical converter as chaninfo.removedchans, so a chanloc field such
        # as ``unit`` is preserved instead of being dropped by a second copy.
        chanlocs = [
            {
                'labels': 'Fz',
                'theta': 0.0,
                'radius': 0.5,
                'X': 1.0,
                'Y': 2.0,
                'Z': 3.0,
                'sph_theta': 0.0,
                'sph_phi': 0.0,
                'sph_radius': 1.0,
                'type': 'EEG',
                'urchan': 0,
                'ref': np.array([]),
                'unit': 'uV',
            },
            {
                'labels': 'Cz',
                'theta': 10.0,
                'radius': 0.6,
                'X': 1.5,
                'Y': 2.5,
                'Z': 3.5,
                'sph_theta': 1.0,
                'sph_phi': 1.0,
                'sph_radius': 1.0,
                'type': 'EEG',
                'urchan': 1,
                'ref': np.array([]),
                'unit': 'uV',
            },
        ]
        EEG = {
            'setname': 't',
            'nbchan': 2,
            'trials': 1,
            'pnts': 4,
            'srate': 100.0,
            'xmin': 0.0,
            'xmax': 0.03,
            'times': np.arange(4) / 100.0,
            'data': np.zeros((2, 4)),
            'chanlocs': chanlocs,
            'event': [],
            'icachansind': np.array([]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'unit.set')
            pop_saveset(EEG, out)
            loaded = scipy.io.loadmat(out, struct_as_record=True)
        self.assertIn('unit', loaded['chanlocs'].dtype.names)

    def test_no_location_channel_coordinates_saved_as_empty(self):
        # No-location channels (e.g. EOG) must keep empty coordinates on save, as
        # EEGLAB does. Writing 0 would place them at the head center when the .set
        # is reloaded (here or in EEGLAB), corrupting scalp maps.
        empty = np.array([])
        chanlocs = [
            {'labels': 'Cz', 'theta': 0.0, 'radius': 0.0, 'X': 0.0, 'Y': 0.0, 'Z': 1.0},
            {'labels': 'EOG', 'theta': empty, 'radius': empty, 'X': empty, 'Y': empty, 'Z': empty},
        ]
        EEG = {
            'setname': 't',
            'nbchan': 2,
            'trials': 1,
            'pnts': 4,
            'srate': 100.0,
            'xmin': 0.0,
            'xmax': 0.03,
            'times': np.arange(4) / 100.0,
            'data': np.zeros((2, 4)),
            'chanlocs': chanlocs,
            'event': [],
            'icachansind': np.array([]),
        }
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'noloc.set')
            pop_saveset(EEG, out)
            raw = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['chanlocs']
            reloaded = pop_loadset(out)['chanlocs']
        # On disk: no-location coords are empty (not 0); the located channel keeps its value.
        self.assertEqual(np.size(raw[1].theta), 0)
        self.assertEqual(np.size(raw[1].radius), 0)
        self.assertEqual(float(raw[0].radius), 0.0)
        # Round-trip through EEGPrep keeps the no-location coords empty.
        self.assertEqual(np.asarray(reloaded[0]['radius']).size, 1)
        self.assertEqual(np.asarray(reloaded[1]['theta']).size, 0)
        self.assertEqual(np.asarray(reloaded[1]['radius']).size, 0)

    def _continuous(self, events):
        return {
            'setname': 'mixed-urevent',
            'nbchan': 1,
            'trials': 1,
            'pnts': 8,
            'srate': 100.0,
            'xmin': 0.0,
            'xmax': 0.07,
            'times': np.arange(8) / 100.0,
            'data': np.zeros((1, 8)),
            'chanlocs': [{'labels': 'Cz'}],
            'event': events,
            'icachansind': np.array([]),
        }

    def test_saveset_tolerates_events_without_urevent(self):
        # The first record must not decide the field for every later event.
        events = [
            {'type': 'boundary', 'latency': 1.5, 'duration': 2.0, 'urevent': 0},
            {'type': 'stim', 'latency': 4.0},
        ]
        EEG = self._continuous(events)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'mixed.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['event']
        self.assertEqual(int(np.asarray(saved[0].urevent).reshape(-1)[0]), 1)
        self.assertEqual(np.size(saved[1].urevent), 0)
        self.assertEqual(EEG['event'][0]['urevent'], 0)
        self.assertNotIn('urevent', EEG['event'][1])

        # A leading event without the field still leaves a later index 1-based on disk.
        events = [
            {'type': 'stim', 'latency': 2.0},
            {'type': 'boundary', 'latency': 5.0, 'urevent': 2},
        ]
        EEG = self._continuous(events)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'leading-missing.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['event']
        self.assertEqual(np.size(saved[0].urevent), 0)
        self.assertEqual(int(np.asarray(saved[1].urevent).reshape(-1)[0]), 3)
        self.assertNotIn('urevent', EEG['event'][0])
        self.assertEqual(EEG['event'][1]['urevent'], 2)

    def test_saveset_increments_structured_event_urevent(self):
        events = np.array(
            [('boundary', 1.5, 0.0), ('stim', 4.0, 2.0)],
            dtype=[('type', 'U16'), ('latency', np.float64), ('urevent', np.float64)],
        )
        before = events['urevent'].copy()
        EEG = self._continuous(events)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'structured.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['event']
        self.assertEqual([int(ev.urevent) for ev in saved], [1, 3])
        np.testing.assert_array_equal(EEG['event']['urevent'], before)

    def test_saveset_treats_none_and_empty_urevent_as_absent(self):
        events = [
            {'type': 'stim', 'latency': 2.0, 'urevent': None},
            {'type': 'boundary', 'latency': 5.0, 'urevent': []},
            {'type': 'stim', 'latency': 7.0, 'urevent': 4},
        ]
        EEG = self._continuous(events)
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'empty-urevent.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['event']
        self.assertEqual(np.size(saved[0].urevent), 0)
        self.assertEqual(np.size(saved[1].urevent), 0)
        self.assertEqual(int(np.asarray(saved[2].urevent).reshape(-1)[0]), 5)
        self.assertIsNone(EEG['event'][0]['urevent'])
        self.assertEqual(EEG['event'][1]['urevent'], [])
        self.assertEqual(EEG['event'][2]['urevent'], 4)

    def test_saveset_keeps_empty_urchan_empty(self):
        EEG = self._continuous([])
        EEG['nbchan'] = 5
        EEG['data'] = np.zeros((5, EEG['pnts']))
        EEG['chanlocs'] = [
            {'labels': 'E1', 'urchan': 0},
            {'labels': 'E2', 'urchan': None},
            {'labels': 'E3', 'urchan': []},
            {'labels': 'E4'},
            {'labels': 'E5', 'urchan': 4},
        ]
        # Without original channels, loading removes urchan (eeg_checkchanlocs.m:111).
        EEG['urchanlocs'] = [{'labels': f'E{number}'} for number in range(1, 6)]
        before = copy.deepcopy(EEG['chanlocs'])
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'empty-urchan.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['chanlocs']
            reloaded = pop_loadset(out)['chanlocs']

        self.assertEqual(EEG['chanlocs'], before)
        self.assertEqual([saved[0].urchan, saved[4].urchan], [1, 5])
        self.assertEqual([reloaded[0]['urchan'], reloaded[4]['urchan']], [0, 4])
        for index in (1, 2, 3):
            self.assertEqual(np.size(saved[index].urchan), 0)
            self.assertEqual(np.size(reloaded[index]['urchan']), 0)

    def test_saveset_keeps_empty_urchan_with_original_channels(self):
        EEG = self._continuous([])
        EEG['nbchan'] = 2
        EEG['data'] = np.arange(16).reshape(2, EEG['pnts'])
        EEG['urchanlocs'] = np.array([('Cz',), ('Pz',)], dtype=[('labels', 'U2')])
        EEG['chanlocs'] = [{'labels': 'Cz'}, {'labels': 'Pz', 'urchan': []}]
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'original-channels.set')
            pop_saveset(EEG, out, version='6')
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['chanlocs']
            reloaded = pop_loadset(out)['chanlocs']

        for index in (0, 1):
            self.assertEqual(np.size(saved[index].urchan), 0)
            self.assertEqual(np.size(reloaded[index]['urchan']), 0)

    def test_saveset_preserves_structured_urchan(self):
        EEG = self._continuous([])
        EEG['nbchan'] = 2
        EEG['data'] = np.zeros((2, EEG['pnts']))
        EEG['chanlocs'] = np.array([('Cz', None), ('Pz', 1)], dtype=[('labels', 'U2'), ('urchan', object)])
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'structured-urchan.set')
            pop_saveset(EEG, out)
            saved = scipy.io.loadmat(out, struct_as_record=False, squeeze_me=True)['chanlocs']

        self.assertEqual(np.size(saved[0].urchan), 0)
        self.assertEqual(saved[1].urchan, 2)
        self.assertEqual(EEG['chanlocs'][1]['urchan'], 1)
        self.assertIsNone(EEG['chanlocs'][0]['urchan'])

    def test_saveset_round_trips_mne_import(self):
        mne = pytest.importorskip('mne')
        labels = ['Cz', 'Pz']
        info = mne.create_info(labels, 100.0, 'eeg')
        raw = mne.io.RawArray(np.arange(200).reshape(2, 100) * 1e-6, info)
        with tempfile.TemporaryDirectory() as tmp:
            source = os.path.join(tmp, 'a_raw.fif')
            out = os.path.join(tmp, 'a.set')
            raw.save(source)
            EEG = pop_mneio(source)
            samples = EEG['data'].astype(np.float32)
            pop_saveset(EEG, out, version='6')
            saved = scipy.io.loadmat(out)['chanlocs']
            self.assertNotIn('urchan', saved.dtype.names)
            reloaded = pop_loadset(out)

        np.testing.assert_array_equal(reloaded['data'].astype(np.float32), samples)
        self.assertEqual([channel['labels'] for channel in reloaded['chanlocs']], labels)

    def test_resave_refuses_to_overwrite_a_raw_source_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, 'recording.vhdr')
            with open(raw, 'wb') as stream:
                stream.write(b'raw-header')
            eeg = self._continuous([])
            eeg['filename'] = 'recording.vhdr'
            eeg['filepath'] = tmp
            eeg['saved'] = 'no'
            with self.assertRaises(ValueError) as caught:
                pop_saveset(eeg, savemode='resave')
            message = str(caught.exception)
            self.assertIn('pop_saveset', message)
            self.assertIn('.set', message)
            self.assertIn(raw, message)
            with open(raw, 'rb') as stream:
                self.assertEqual(stream.read(), b'raw-header')
            self.assertFalse(os.path.exists(os.path.join(tmp, 'recording.set')))
            self.assertEqual(eeg['saved'], 'no')
            self.assertEqual(eeg['filename'], 'recording.vhdr')

    def test_saveset_replaces_a_non_set_extension(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = os.path.join(tmp, 'recording.edf')
            with open(raw, 'wb') as stream:
                stream.write(b'edf-bytes')
            other = os.path.join(tmp, 'my.data')
            eeg = self._continuous([])
            pop_saveset(eeg, raw)
            with open(raw, 'rb') as stream:
                self.assertEqual(stream.read(), b'edf-bytes')
            self.assertTrue(os.path.isfile(os.path.join(tmp, 'recording.set')))
            self.assertEqual(eeg['filename'], 'recording.set')
            eeg = self._continuous([])
            pop_saveset(eeg, other)
            self.assertTrue(os.path.isfile(os.path.join(tmp, 'my.set')))
            self.assertFalse(os.path.exists(other))
            self.assertEqual(eeg['filename'], 'my.set')

    def test_saveset_appends_set_extension_when_the_name_has_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            requested = os.path.join(tmp, 'noext')
            eeg = self._continuous([])
            pop_saveset(eeg, requested)
            self.assertTrue(os.path.isfile(requested + '.set'))
            self.assertFalse(os.path.exists(requested))
            self.assertEqual(eeg['filename'], 'noext.set')

    def test_saveset_creates_a_missing_parent_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, 'nodir', 'x.set')
            eeg = self._continuous([])
            eeg['saved'] = 'no'
            pop_saveset(eeg, out)
            self.assertTrue(os.path.isfile(out))
            self.assertEqual(eeg['saved'], 'yes')
            self.assertEqual(eeg['filename'], 'x.set')
            self.assertEqual(eeg['filepath'], os.path.join(tmp, 'nodir'))

    def test_saveset_refuses_a_parent_that_is_not_a_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            blocker = os.path.join(tmp, 'notdir')
            with open(blocker, 'w', encoding='utf-8') as stream:
                stream.write('x')
            out = os.path.join(blocker, 'x.set')
            eeg = self._continuous([])
            eeg['saved'] = 'no'
            eeg['filename'] = 'demo.set'
            with self.assertRaises(ValueError) as caught:
                pop_saveset(eeg, out)
            message = str(caught.exception)
            self.assertIn('pop_saveset', message)
            self.assertIn(out, message)
            self.assertEqual(eeg['saved'], 'no')
            self.assertEqual(eeg['filename'], 'demo.set')
            self.assertFalse(os.path.exists(out))


def _decorated_sample_eeg(dataset_name: str) -> dict:
    eeg = pop_loadset(os.path.join(local_url, dataset_name))
    sample_count = int(eeg['pnts']) * int(eeg['trials'])
    eeg.setdefault('etc', {})['clean_sample_mask'] = (np.arange(sample_count) % 3) != 0
    eeg['chanlocs'][0]['labels'] = 'Fpé1'
    eeg['comments'] = 'first line\nFpé1 second line'
    return eeg


def _is_empty_char(value) -> bool:
    if isinstance(value, str):
        return value == ''
    return isinstance(value, np.ndarray) and value.size == 0 and value.dtype.kind in 'SU'


def _assert_value_equal(left, right, label: str) -> None:
    if _is_empty_char(left) and _is_empty_char(right):
        return
    if isinstance(left, dict) and isinstance(right, dict):
        assert set(left) == set(right), f"{label} keys differ: {set(left) ^ set(right)}"
        for key in left:
            _assert_value_equal(left[key], right[key], f"{label}.{key}")
        return
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        assert len(left) == len(right), f"{label} lengths differ: {len(left)} vs {len(right)}"
        for idx, (l_item, r_item) in enumerate(zip(left, right)):
            _assert_value_equal(l_item, r_item, f"{label}[{idx}]")
        return
    if isinstance(left, np.ndarray) or isinstance(right, np.ndarray):
        l_arr = np.asarray(left)
        r_arr = np.asarray(right)
        assert l_arr.shape == r_arr.shape, f"{label} shapes differ: {l_arr.shape} vs {r_arr.shape}"
        if l_arr.dtype.names or r_arr.dtype.names:
            assert l_arr.dtype.names == r_arr.dtype.names, f"{label} field names differ"
            for name in l_arr.dtype.names or ():
                for idx, (l_item, r_item) in enumerate(zip(l_arr[name].reshape(-1), r_arr[name].reshape(-1))):
                    _assert_value_equal(l_item, r_item, f"{label}.{name}[{idx}]")
            return
        if l_arr.dtype == object or r_arr.dtype == object:
            for idx, (l_item, r_item) in enumerate(zip(l_arr.reshape(-1), r_arr.reshape(-1))):
                _assert_value_equal(l_item, r_item, f"{label}[{idx}]")
            return
        assert np.array_equal(
            l_arr,
            r_arr,
            equal_nan=(l_arr.dtype.kind in 'fc' and r_arr.dtype.kind in 'fc'),
        ), f"{label} array values differ"
        return
    assert left == right, f"{label} differs: {left!r} vs {right!r}"


def _assert_dataset_equal(expected: dict, actual: dict) -> None:
    assert np.array_equal(actual['data'], expected['data'])
    assert actual['data'].dtype == expected['data'].dtype
    if isinstance(expected.get('etc'), dict) and 'clean_sample_mask' in expected['etc']:
        mask = actual['etc']['clean_sample_mask']
        assert mask.dtype == np.dtype(bool)
        assert np.array_equal(mask, expected['etc']['clean_sample_mask'])
    eeg_compare(expected, actual)
    ignored = {'filename', 'datfile'}
    assert set(expected) - ignored == set(actual) - ignored
    for key in sorted(set(expected) - ignored):
        _assert_value_equal(expected[key], actual[key], key)


@pytest.mark.parametrize('dataset_name', ['eeglab_data.set', 'eeglab_data_epochs_ica.set'])
@pytest.mark.parametrize('savemode', ['onefile', 'twofiles'])
def test_saveset_versions_round_trip(tmp_path, dataset_name, savemode):
    eeg = _decorated_sample_eeg(dataset_name)
    paths = {version: tmp_path / f"sample_{version.replace('.', '_')}.set" for version in ('6', '7', '7.3')}
    for version, path in paths.items():
        pop_saveset(copy.deepcopy(eeg), str(path), savemode=savemode, version=version)

    assert [h5py.is_hdf5(paths[v]) for v in ('6', '7', '7.3')] == [False, False, True]
    header = paths['7.3'].read_bytes()[:128]
    assert header.startswith(b'MATLAB 7.3 MAT-file')
    assert header[124:128] == b'\x00\x02IM'

    reloaded = {version: pop_loadset(str(path)) for version, path in paths.items()}
    assert reloaded['6']['chanlocs'][0]['labels'] == 'Fpé1'
    assert reloaded['6']['comments'] == 'first line\nFpé1 second line'
    for version in ('7', '7.3'):
        _assert_dataset_equal(reloaded['6'], reloaded[version])


def test_saveset_version_preference_and_override(tmp_path):
    eeg = pop_loadset(os.path.join(local_url, 'eeglab_data.set'))
    previous = EEG_OPTIONS['option_saveversion6']
    try:
        EEG_OPTIONS['option_saveversion6'] = 0
        pref_h5 = tmp_path / 'pref_h5.set'
        explicit_v6 = tmp_path / 'explicit_v6.set'
        pop_saveset(copy.deepcopy(eeg), str(pref_h5))
        pop_saveset(copy.deepcopy(eeg), str(explicit_v6), version='6')
        assert h5py.is_hdf5(pref_h5)
        assert not h5py.is_hdf5(explicit_v6)

        EEG_OPTIONS['option_saveversion6'] = 1
        pref_v6 = tmp_path / 'pref_v6.set'
        explicit_h5 = tmp_path / 'explicit_h5.set'
        pop_saveset(copy.deepcopy(eeg), str(pref_v6))
        pop_saveset(copy.deepcopy(eeg), str(explicit_h5), version='7.3')
        assert not h5py.is_hdf5(pref_v6)
        assert h5py.is_hdf5(explicit_h5)

        with pytest.raises(ValueError, match='version'):
            pop_saveset(copy.deepcopy(eeg), str(tmp_path / 'bad.set'), version='5')
    finally:
        EEG_OPTIONS['option_saveversion6'] = previous


@pytest.mark.parametrize(('dtype', 'expected_class'), [(np.float32, b'single'), (np.float64, b'double')])
def test_saveset_v73_matlab_contract(tmp_path, dtype, expected_class):
    eeg = pop_loadset(os.path.join(local_url, 'eeglab_data_epochs_ica.set'))
    eeg['data'] = eeg['data'].astype(dtype)
    v6_path = tmp_path / 'contract_v6.set'
    v73_path = tmp_path / 'contract_v73.set'
    pop_saveset(copy.deepcopy(eeg), str(v6_path), savemode='onefile', version='6')
    pop_saveset(copy.deepcopy(eeg), str(v73_path), savemode='onefile', version='7.3')

    v6_fields = list(scipy.io.loadmat(v6_path, struct_as_record=True)['chanlocs'].dtype.names)
    with h5py.File(v73_path, 'r') as handle:
        chanlocs = handle['chanlocs']
        assert bytes(chanlocs.attrs['MATLAB_class']) == b'struct'
        h5_fields = [b''.join(entry).decode('ascii') for entry in chanlocs.attrs['MATLAB_fields']]
        assert h5_fields == v6_fields

        data = handle['data']
        assert data.shape == eeg['data'].shape[::-1]
        assert data.dtype == np.dtype(dtype)
        assert bytes(data.attrs['MATLAB_class']) == expected_class


@pytest.mark.parametrize('version', ['6', '7.3'])
@pytest.mark.parametrize('case', ['fiducial', 'data', 'empty', 'missing_originals', 'structured'])
def test_saveset_shared_urchan(tmp_path, linked_eeg, version, case):
    eeg = linked_eeg
    eeg['urchanlocs'] = np.array([('Cz',), ('Pz',), ('Nz',)], dtype=[('labels', 'U2')])
    eeg['chanlocs'] = [{'labels': 'Cz'}, {'labels': 'Pz'}]
    nz = {'labels': 'Nz', 'type': 'FID'}
    eeg['chaninfo'] = {'nodatchans': [nz]}
    if case == 'data':
        for index, channel in enumerate(eeg['chanlocs']):
            channel['urchan'] = index
    elif case == 'structured':
        eeg['chanlocs'] = eeg['urchanlocs'][:2]
        eeg['chaninfo']['nodatchans'] = np.array([('Nz', 2.0)], dtype=[('labels', 'U2'), ('urchan', float)])
    else:
        nz['urchan'] = np.array([]) if case == 'empty' else 2
        if case == 'missing_originals':
            del eeg['urchanlocs']

    before = copy.deepcopy(eeg)
    path = tmp_path / 'shared.set'
    pop_saveset(eeg, str(path), version=version)
    for key in ('chanlocs', 'chaninfo'):
        np.testing.assert_equal(eeg[key], before[key])

    if version == '6':
        raw = scipy.io.loadmat(path)
        data = raw['chanlocs']['urchan'].ravel()
        fiducial = raw['chaninfo']['nodatchans'].item()['urchan'].item()
        empty = [fiducial] if case == 'data' else list(data)
        if case == 'empty':
            empty.append(fiducial)
        for value in empty:
            assert value.shape == (0, 0)
            assert value.dtype == np.float64
    else:
        with h5py.File(path) as handle:
            data_refs = handle['chanlocs/urchan']
            fid = handle['chaninfo/nodatchans/urchan']
            datasets = [fid] if case == 'data' else [handle[ref] for ref in data_refs[()].flat]
            if case == 'empty':
                datasets.append(fid)
            for dataset in datasets:
                assert dataset.attrs['MATLAB_class'] == b'double'
                assert dataset.attrs['MATLAB_empty'] == 1
                np.testing.assert_array_equal(dataset[()], [0, 0])

    if case == 'fiducial':
        second = tmp_path / 'second.set'
        pop_saveset(pop_loadset(str(path)), str(second), version='6')
        saved = scipy.io.loadmat(second)
        assert all(index.size == 0 for index in saved['chanlocs']['urchan'].ravel())
        assert 'urchan' in saved['chaninfo']['nodatchans'].item().dtype.names


@pytest.mark.parametrize('originals', [True, False])
def test_saveset_does_not_add_urchan(tmp_path, linked_eeg, originals):
    eeg = linked_eeg
    eeg['chanlocs'] = [{'labels': 'Cz'}, {'labels': 'Pz'}]
    eeg['urchanlocs'] = eeg['chanlocs'] if originals else []
    nz = {'labels': 'Nz', 'type': 'FID'}
    if not originals:
        nz['urchan'] = 2
    eeg['chaninfo'] = {'nodatchans': [nz]}
    path = tmp_path / 'absent.set'
    pop_saveset(eeg, str(path), version='6')
    raw = scipy.io.loadmat(path)
    assert 'urchan' not in raw['chanlocs'].dtype.names
    if originals:
        assert 'urchan' not in raw['chaninfo']['nodatchans'].item().dtype.names


@pytest.mark.parametrize('version', ['6', '7.3'])
@pytest.mark.parametrize('structured', [False, True], ids=['dicts', 'structured'])
def test_saveset_mixed_urchan(tmp_path, version, structured):
    eeg = eeg_emptyset()
    eeg.update(
        nbchan=2,
        pnts=8,
        trials=1,
        srate=100.0,
        xmin=0.0,
        xmax=0.07,
        times=np.arange(8) * 10.0,
        data=np.arange(16, dtype=np.float32).reshape(2, 8),
    )
    eeg['urchanlocs'] = np.array([('Cz',), ('Pz',)], dtype=[('labels', 'U2')])
    if structured:
        eeg['chanlocs'] = np.array([('Cz', np.array([])), ('Pz', 1)], dtype=[('labels', 'U2'), ('urchan', object)])
    else:
        eeg['chanlocs'] = [{'labels': 'Cz', 'urchan': np.array([])}, {'labels': 'Pz', 'urchan': 1}]

    for name in ('first.set', 'second.set'):
        path = tmp_path / name
        pop_saveset(eeg, str(path), savemode='onefile', version=version)
        if version == '6':
            raw = scipy.io.loadmat(path, mat_dtype=True, struct_as_record=False, squeeze_me=False)
            assert raw['chanlocs'][0, 0].urchan.size == 0
            index = raw['chanlocs'][0, 1].urchan
        else:
            with h5py.File(path, 'r') as handle:
                refs = handle['chanlocs/urchan']
                empty = handle[refs[0, 0]]
                assert empty.attrs['MATLAB_empty'] == 1
                np.testing.assert_array_equal(empty[()], [0, 0])
                populated = handle[refs[1, 0]]
                assert populated.attrs['MATLAB_class'] == b'double'
                index = populated[()]
        assert index.dtype == np.float64
        np.testing.assert_array_equal(index, [[2.0]])
        assert eeg['chanlocs'][0]['urchan'].size == 0
        assert eeg['chanlocs'][1]['urchan'] == 1


def test_saveset_v73_rejects_unsupported_values(tmp_path):
    base = pop_loadset(os.path.join(local_url, 'eeglab_data.set'))
    with_complex = copy.deepcopy(base)
    with_complex['etc'] = {'spectrum': np.array([1.5 + 2.5j])}
    with pytest.raises(ValueError, match='version="6"'):
        pop_saveset(with_complex, str(tmp_path / 'complex.set'), version='7.3')

    with_nonbmp_rows = copy.deepcopy(base)
    with_nonbmp_rows['comments'] = 'first 😀\nsecond'
    with pytest.raises(ValueError, match='version="6"'):
        pop_saveset(with_nonbmp_rows, str(tmp_path / 'nonbmp.set'), version='7.3')


@pytest.mark.skipif(os.getenv('EEGPREP_SKIP_MATLAB') == '1', reason='MATLAB not available')
def test_parity_saveset_v73_loads_in_eeglab(tmp_path):
    try:
        from eegprep.functions.adminfunc.eeglabcompat import get_eeglab

        eeglab = get_eeglab('MAT')
    except Exception as exc:
        pytest.skip(f"MATLAB not available for parity testing: {exc}")

    eeg = _decorated_sample_eeg('eeglab_data_epochs_ica.set')
    v6_path = tmp_path / 'parity_v6.set'
    v73_path = tmp_path / 'parity_v73.set'
    pop_saveset(copy.deepcopy(eeg), str(v6_path), savemode='onefile', version='6')
    pop_saveset(copy.deepcopy(eeg), str(v73_path), savemode='onefile', version='7.3')

    ml_v6 = eeglab.pop_loadset('filename', v6_path.name, 'filepath', str(tmp_path))
    ml_v73 = eeglab.pop_loadset('filename', v73_path.name, 'filepath', str(tmp_path))
    _assert_dataset_equal(ml_v6, ml_v73)


def _save_permission_dataset(target, version, savemode):
    eeg = eeg_emptyset()
    eeg["data"] = np.arange(20, dtype=np.float32).reshape(2, 10)
    eeg["srate"] = 100
    eeg["setname"] = "First"
    eeg = eeg_checkset(eeg)
    saved = pop_saveset(eeg, str(target), savemode=savemode, version=version)
    return dict(saved, setname="Second", data=-eeg["data"], saved="no")


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="Requires POSIX permissions without root privileges")
@pytest.mark.parametrize("version", ("6", "7.3"))
@pytest.mark.parametrize(
    ("savemode", "locked"),
    (("onefile", "set"), ("twofiles", "set"), ("twofiles", "fdt"), ("resave", "set"), ("resave", "fdt")),
)
def test_saveset_refuses_read_only_regular_files(tmp_path, version, savemode, locked):
    target = tmp_path / "real.set"
    sidecar = target.with_suffix(".fdt")
    updated = _save_permission_dataset(target, version, "onefile" if savemode == "onefile" else "twofiles")
    paths = [target] if savemode == "onefile" else [target, sidecar]
    original = {path: path.read_bytes() for path in paths}
    locked_path = target if locked == "set" else sidecar
    locked_path.chmod(0o444)
    try:
        with pytest.raises(ValueError, match="pop_saveset: could not write") as exc_info:
            if savemode == "resave":
                pop_saveset(updated, savemode="resave", version=version)
            else:
                pop_saveset(updated, str(target), savemode=savemode, version=version)
        assert isinstance(exc_info.value.__cause__, PermissionError)
        for path in paths:
            assert path.read_bytes() == original[path]
        assert stat.S_IMODE(locked_path.stat().st_mode) == 0o444
        assert not list(tmp_path.glob("*.tmp"))
        assert updated["saved"] == "no"
        loaded = pop_loadset(str(target))
        assert loaded["setname"] == "First"
        np.testing.assert_array_equal(loaded["data"], -updated["data"])
    finally:
        locked_path.chmod(0o644)


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="Requires POSIX permissions without root privileges")
@pytest.mark.parametrize("version", ("6", "7.3"))
@pytest.mark.parametrize("linked", [False, True])
def test_saveset_write_only_mode_200_matches_eeglab(tmp_path, version, linked):
    target = tmp_path / "real.set"
    sidecar = target.with_suffix(".fdt")
    updated = _save_permission_dataset(target, version, "twofiles")
    if linked:
        target = tmp_path / "alias.set"
        sidecar = target.with_suffix(".fdt")
        target.symlink_to("real.set")
        sidecar.symlink_to("real.fdt")
    header = target.read_bytes()
    samples = sidecar.read_bytes()
    try:
        target.chmod(0o200)
        with pytest.raises(ValueError, match="pop_saveset: could not write") as exc_info:
            pop_saveset(updated, str(target), savemode="twofiles", version=version)
        assert isinstance(exc_info.value.__cause__, PermissionError)
        assert stat.S_IMODE(target.stat().st_mode) == 0o200
        assert updated["saved"] == "no"
        assert not list(tmp_path.glob("*.tmp"))
        assert sidecar.read_bytes() == samples
        target.chmod(0o644)
        assert target.read_bytes() == header

        sidecar.chmod(0o200)
        pop_saveset(updated, str(target), savemode="twofiles", version=version)
        assert stat.S_IMODE(sidecar.stat().st_mode) == 0o200
        assert not list(tmp_path.glob("*.tmp"))
    finally:
        target.chmod(0o644)
        sidecar.chmod(0o644)
    if linked:
        assert target.readlink() == Path("real.set")
        assert sidecar.readlink() == Path("real.fdt")
    loaded = pop_loadset(str(target))
    assert loaded["setname"] == "Second"
    np.testing.assert_array_equal(loaded["data"], updated["data"])


if __name__ == '__main__':
    unittest.main()
