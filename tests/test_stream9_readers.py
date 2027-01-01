"""Importer routing regressions for F18/F23/F119."""

import struct
from eegprep.functions.popfunc.pop_biosig import _parse_header, pop_biosig
from tests.test_bids_load_frombids_helpers import _signal_headers, _write_edf_bids_dataset
import eegprep
from eegprep import pop_loadbv
from tests.test_pop_loadbv import _write_binary_brainvision

import numpy as np
import pyedflib
import pytest

from eegprep.functions.popfunc.pop_fileio import _read_recording
from eegprep.functions.sigprocfunc.writegdf import writegdf


def _write_neuroscan_eeg(path, *, dtype="short", xmin=-0.1):
    header = bytearray(900)
    header[:8] = b"VERSION3"
    struct.pack_into("<H", header, 362, 2)
    struct.pack_into("<H", header, 368, 3)
    struct.pack_into("<H", header, 370, 2)
    struct.pack_into("<H", header, 376, 250)
    struct.pack_into("<f", header, 505, xmin)
    struct.pack_into("<f", header, 509, 0.1)
    electrode_headers = bytearray()
    if dtype == "int32":
        struct.pack_into("<i", header, 12, 100)
        header[152] = 1
    for label, baseline, sensitivity, calibration in [("Fz", 100, 2.0, 1.0), ("Cz", 200, 4.0, 2.0)]:
        record = bytearray(75)
        record[: len(label)] = label.encode("ascii")
        struct.pack_into("<H", record, 47, baseline)
        struct.pack_into("<f", record, 59, sensitivity)
        struct.pack_into("<f", record, 71, calibration)
        electrode_headers.extend(record)
    first = np.asarray([[110, 120, 130], [220, 230, 240]])
    second = np.asarray([[140, 150, 160], [250, 260, 270]])
    raw_dtype = np.dtype("<i2" if dtype == "short" else "<i4")
    output = bytearray(header + electrode_headers)
    output.extend(struct.pack("<BHHfHH", 1, 11, 1, 350.0, 21, 0))
    output.extend(first.astype(raw_dtype).reshape(-1, order="F").tobytes())
    output.extend(struct.pack("<BHHfHH", 0, 12, 0, 450.0, 22, 0))
    output.extend(second.astype(raw_dtype).reshape(-1, order="F").tobytes())
    path.write_bytes(output)
    return first, second


@pytest.mark.parametrize('dtype', ['short', 'int32'])
def test_f119_neuroscan_eeg_loads_epochs_and_sweep_events(tmp_path, dtype):
    pytest.importorskip("eeglab_neuroscanio")
    path = tmp_path / 'recording.EEG'
    first, second = _write_neuroscan_eeg(path, dtype=dtype, xmin=0.0)
    eeg = _read_recording(path)
    expected = np.stack([first, second], axis=2).astype(float) - np.array([100, 200])[:, None, None]
    expected *= np.array([2 / 204.8, 8 / 204.8])[:, None, None]
    np.testing.assert_allclose(eeg['data'], expected)
    assert (eeg['nbchan'], eeg['pnts'], eeg['trials'], eeg['srate']) == (2, 3, 2, 250)
    assert [loc['labels'] for loc in eeg['chanlocs']] == ['Fz', 'Cz']
    assert [event['type'] for event in eeg['event']] == ['trial', 'accept', 'correct', 'response', 'rt'] * 2
    assert [event['value'] for event in eeg['event']] == [11, 1, 1, 21, 350, 12, 0, 0, 22, 450]
    assert [event['latency'] for event in eeg['event']] == [1] * 5 + [4] * 5


def _write_neuroscan_cnt(path, counts, *, rate, events):
    channels, samples = counts.shape
    data_offset = 900 + 75 * channels
    header = bytearray(data_offset)
    header[:12] = b"Version 3.0\x00"
    struct.pack_into("<H", header, 370, channels)
    struct.pack_into("<H", header, 376, rate)
    struct.pack_into("<I", header, 864, samples)
    struct.pack_into("<I", header, 886, data_offset + 2 * counts.size)
    struct.pack_into("<i", header, 894, 1)
    for index in range(channels):
        offset = 900 + 75 * index
        header[offset : offset + 2] = f"E{index + 1}".encode("ascii")
        struct.pack_into("<f", header, offset + 59, 1.0)
        struct.pack_into("<f", header, offset + 71, 204.8)
    records = b"".join(struct.pack("<HBBi", kind, 0, 0, data_offset + 2 * channels * at) for kind, at in events)
    table = struct.pack("<BII", 1, len(records), 0) + records
    path.write_bytes(header + counts.astype("<i2").tobytes(order="F") + table)


@pytest.mark.parametrize("dataformat", ["int16", "neuroscan-cnt"])
def test_f119_neuroscan_cnt_blockrange(tmp_path, dataformat):
    pytest.importorskip("eeglab_neuroscanio")
    path = tmp_path / "recording.cnt"
    counts = np.vstack([np.arange(400), 1000 - np.arange(400)])
    _write_neuroscan_cnt(path, counts, rate=10, events=[(7, 0), (4, 100), (5, 309), (9, 310)])
    eeg = _read_recording(path, dataformat=dataformat, blockrange=[10, 31])
    np.testing.assert_allclose(eeg["data"], counts[:, 100:310])
    assert (eeg["nbchan"], eeg["pnts"], eeg["srate"]) == (2, 210, 10)
    assert [(event["type"], event["latency"]) for event in eeg["event"]] == [(4, 1), (5, 210)]


def test_f119_neuroscan_selection_keeps_trial_metadata(tmp_path):
    pytest.importorskip("eeglab_neuroscanio")
    path = tmp_path / 'recording.eeg'
    _write_neuroscan_eeg(path)
    eeg = _read_recording(path, channels=[2], trials=[2, 2])
    assert eeg['data'].shape[:2] == (1, 3)
    assert eeg['chanlocs'][0]['labels'] == 'Cz'
    assert eeg['event'][0]['value'] == 12


def test_f10_biosig_reference_range_and_event_controls(tmp_path):

    path = _write_edf_bids_dataset(tmp_path)
    original = pop_biosig(path)
    selected, command = pop_biosig(
        path, blockrange=[0, 1], ref=[2], importevent='off', importannot='off', return_com=True
    )
    expected = original['data'][:, : int(original['srate'])] - original['data'][[1], : int(original['srate'])]
    np.testing.assert_allclose(selected['data'], expected)
    assert len(selected['event']) == 0
    assert "'ref', [2]" in command
    subsection = pop_biosig(path, blockrange=[1, 2], samples=[2, 5], trials=[1, 1])
    np.testing.assert_array_equal(subsection['data'], original['data'][:, 101:105])


def test_biosig_imports_digital_counts_and_record_epochs(tmp_path):
    path = _write_edf_bids_dataset(tmp_path)
    with pyedflib.EdfReader(str(path)) as recording:
        digital = np.stack([recording.readSignal(i, digital=True) for i in range(recording.signals_in_file)])
        points = recording.samples_in_datarecord(0)
    eeg, command = pop_biosig(path, uncalibrated='on', blockepoch='on', return_com=True)
    np.testing.assert_array_equal(eeg['data'], digital.reshape(digital.shape[0], -1, points).transpose(0, 2, 1))
    assert (eeg['pnts'], eeg['trials']) == (points, digital.shape[1] // points)
    assert [event["epoch"] for event in eeg["event"]] == [1, 2, 10]
    assert "'uncalibrated', 'on'" in command


def test_biosig_reads_edf_with_a_quoted_transducer_description(tmp_path):
    path = _write_edf_bids_dataset(tmp_path)
    with path.open("r+b") as stream:
        stream.seek(252)
        n_channels = int(stream.read(4))
        stream.seek(256 + 16 * n_channels)
        stream.write(b'Ag/AgCl "clip"'.ljust(80))
    assert pop_biosig(path)["nbchan"] == 2


def test_biosig_header_ignores_memory_read_past_a_transducer(tmp_path):
    """The Windows build of libbiosig ends a Transducer at the next NUL in memory, which can hold an earlier header."""
    biosig = pytest.importorskip("biosig")
    path = _write_edf_bids_dataset(tmp_path)
    with path.open("r+b") as stream:
        stream.seek(252)
        n_channels = int(stream.read(4))
        stream.seek(256 + 16 * n_channels)
        stream.write(b"AgCl electrode".ljust(80))
    text = biosig.jsonheader(path.as_posix(), "utf-8")
    # On Windows the raw text can already hold leftover memory, so it is not parsed as JSON here.
    expected = _parse_header(text, path)
    leftover = text.replace('"Transducer"\t: "', '"Transducer"\t: "' + text, 1)

    header = _parse_header(leftover, path)

    assert header == expected
    assert expected["EVENT"]


def test_biosig_reads_gdf_labels_padded_with_nul(tmp_path):
    """libbiosig and BioSig for MATLAB pad GDF labels with NUL bytes, not spaces."""
    path = tmp_path / "padded.gdf"
    writegdf(path, np.zeros((2, 100)), 100.0, labels=["Fz", "Cz"])
    with path.open("r+b") as stream:
        stream.seek(256)
        stream.write(b"Fz".ljust(16, b"\0"))
    assert [channel["labels"] for channel in pop_biosig(path)["chanlocs"]] == ["Fz", "Cz"]


def test_biosig_reads_bdf_annotations_alongside_status_triggers(tmp_path):
    path = tmp_path / "annotations.bdf"
    samples = np.zeros(100, dtype=np.int32)
    status = samples.copy()
    status[49:51] = 9
    with pyedflib.EdfWriter(str(path), 2, file_type=pyedflib.FILETYPE_BDFPLUS) as writer:
        writer.setSignalHeaders(_signal_headers(["Cz", "Status"], srate=100, digital_min=-8388608, digital_max=8388607))
        writer.writeSamples([samples, status], digital=True)
        writer.writeAnnotation(0.75, 0.2, "stimulus")

    for options, expected in [
        ({}, [(9, 50), ("stimulus", 76)]),
        ({"importevent": "off"}, [("stimulus", 76)]),
        ({"importannot": "off"}, [(9, 50)]),
    ]:
        assert [(e["type"], e["latency"]) for e in pop_biosig(path, **options)["event"]] == expected


def test_f23_brainvision_returns_single_precision(tmp_path):

    path = _write_binary_brainvision(tmp_path, 'test', np.arange(10).reshape(2, 5))
    eeg = pop_loadbv(path)
    assert eeg['data'].dtype == np.float32
    np.testing.assert_array_equal(eeg['data'], np.arange(10).reshape(2, 5))


def test_f10_edf_annotations_are_independent_of_marker_events(tmp_path):
    path = _write_edf_bids_dataset(tmp_path)
    original = pop_biosig(path)
    annotations = pop_biosig(path, importevent='off')
    assert len(original['event']) > 0
    assert [event['type'] for event in annotations['event']] == [event['type'] for event in original['event']]


def test_edf_import_removes_eeg_label_prefix_like_eeglab(tmp_path):
    path = tmp_path / 'labels.edf'
    labels = ['EEG Fp1', 'EEG-Fp2', 'EEG Cz']
    writer = pyedflib.EdfWriter(str(path), len(labels), file_type=pyedflib.FILETYPE_EDFPLUS)
    writer.setSignalHeaders(
        [
            {
                'label': label,
                'dimension': 'uV',
                'sample_frequency': 100,
                'physical_min': -100,
                'physical_max': 100,
                'digital_min': -32768,
                'digital_max': 32767,
                'transducer': '',
                'prefilter': '',
            }
            for label in labels
        ]
    )
    writer.writeSamples([np.zeros(200) for _ in labels])
    writer.close()
    for eeg in (_read_recording(path), pop_biosig(path)):
        assert [loc['labels'] for loc in eeg['chanlocs']] == ['Fp1', 'Fp2', 'Cz']


def test_mneio_mixed_channels_and_nonzero_first_sample(tmp_path):
    mne = pytest.importorskip('mne')
    path = tmp_path / 'mixed_raw.fif'
    types = ['eeg', 'eog', 'stim']
    raw = mne.io.RawArray(
        np.tile([[5e-6], [7e-6], [3.0]], (1, 100)),
        mne.create_info(['Cz', 'VEOG', 'STI'], 100, types),
        first_samp=100,
        verbose=False,
    )
    raw.set_annotations(mne.Annotations([0.2], [0.05], ['trial']))
    raw.save(path, verbose=False)
    eeg, command = eegprep.pop_mneio(path, 'allow_maxshield', 'yes', return_com=True)
    np.testing.assert_allclose(eeg['data'], np.tile([[5], [7], [3]], (1, 100)), rtol=1e-6)
    assert [ch['type'] for ch in eeg['chanlocs']] == ['EEG', 'EOG', 'STIM']
    assert eeg['event'][0]['latency'] == pytest.approx(21)
    assert eeg['event'][0]['duration'] == pytest.approx(5, abs=1e-5)
    assert command == eeg['history'] == f"EEG = pop_mneio('{path.as_posix()}', 'allow_maxshield', 'yes');"


def test_mne_import_keeps_montage_positions_in_eeglab_frame():
    mne = pytest.importorskip('mne')
    from eegprep.functions.miscfunc.eeg_mne2eeg import eeg_mne2eeg
    from eegprep.functions.popfunc._file_io import mne_raw_to_eeg

    labels = ['Fpz', 'T7', 'Cz', 'STI']
    info = mne.create_info(labels, 100.0, ['eeg', 'eeg', 'eeg', 'stim'])
    raw = mne.io.RawArray(np.zeros((len(labels), 200)), info, verbose=False)
    raw.set_montage('standard_1020', on_missing='ignore')
    eeg = mne_raw_to_eeg(raw)
    expected = eeg_mne2eeg(raw.copy().pick(['Fpz', 'T7', 'Cz']))['chanlocs']
    for loc, reference in zip(eeg['chanlocs'][:3], expected):
        for field in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi'):
            assert loc[field] == pytest.approx(reference[field], abs=1e-9)
    fpz, t7, cz, stim = eeg['chanlocs']
    # MNE stores metres in RAS head coordinates; EEGLAB's default nosedir +X is ALS.
    assert fpz['X'] == pytest.approx(raw.info['chs'][0]['loc'][1])
    assert fpz['X'] > 0.08 and abs(fpz['Y']) < 0.005
    assert t7['Y'] == pytest.approx(-raw.info['chs'][1]['loc'][0])
    assert t7['Y'] > 0.07 and cz['Z'] > 0.08
    assert abs(fpz['theta']) < 1 and t7['theta'] < -45
    assert stim['X'] is None
