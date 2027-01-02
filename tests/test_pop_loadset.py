import copy
import logging
from pathlib import Path
import sys

import h5py
import numpy as np
import pytest
import scipy.io

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.eeg_getdatact import eeg_getdatact
from eegprep.functions.adminfunc.eegh import eegh
from eegprep.functions.guifunc.main_window import build_main_window
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.popfunc._matlab_fields import apply_field_rules
from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_loadset_h5 import pop_loadset_h5
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.plugins.clean_rawdata.clean_drifts import clean_drifts
from eegprep.plugins.clean_rawdata.clean_flatlines import clean_flatlines
from eegprep.plugins.clean_rawdata.clean_windows import clean_windows
from tests.fixtures import SAMPLE_DATASET_PATH, dataset_open_in_another_process, zero_bytes


@pytest.mark.parametrize(
    'invalid_shape,error,match',
    [('negative', ValueError, 'negative dimensions'), ('reference', TypeError, 'int.*argument')],
)
def test_pop_loadset_preserves_hdf5_field_decode_errors(tmp_path, invalid_shape, error, match):
    path = tmp_path / 'invalid_empty_shape.set'
    with h5py.File(path, 'w') as file:
        eeg = file.create_group('EEG')
        if invalid_shape == 'negative':
            event = eeg.create_dataset('event', data=[-1, 0])
        else:
            event = eeg.create_dataset('event', shape=(1,), dtype=h5py.ref_dtype)
        event.attrs['MATLAB_empty'] = 1

    with pytest.raises(error, match=match):
        pop_loadset(path)


def _read_prefix(path, count):
    with path.open('rb') as file:
        return file.read(count)


@pytest.mark.parametrize(
    'payload',
    [
        b'',
        b'truncated MAT',
        b'\x89HDF\r\n\x1a\n' + b'\x00' * 64,
        b'/annex/objects/SHA256E-s4788508--' + b'0f3a9c1d' * 8 + b'.set\n',
        _read_prefix(SAMPLE_DATASET_PATH, 127),
        _read_prefix(SAMPLE_DATASET_PATH.with_name('eeglab_data_hdf5.set'), 400),
    ],
    ids=['empty', 'short-mat', 'broken-hdf5', 'annex-pointer', 'partial-mat-header', 'missing-hdf5-superblock'],
)
def test_pop_loadset_reports_open_and_parse_errors_with_recovery(tmp_path, payload):
    path = tmp_path / 'broken.set'
    path.write_bytes(payload)
    with pytest.raises(ValueError, match=r'pop_loadset.*broken\.set.*valid.*\.set.*Re-export'):
        pop_loadset(path)


@pytest.mark.parametrize(
    'kind,start,count',
    [('compressed', 200, None), ('hdf5', 3000, None), ('hdf5', 3639570, 4096)],
    ids=['compressed-mat', 'hdf5-zero-tail', 'hdf5-zero-block'],
)
def test_pop_loadset_reports_damage_inside_a_full_length_file(tmp_path, kind, start, count):
    source = SAMPLE_DATASET_PATH.with_name('eeglab_data_hdf5.set')
    if kind == 'compressed':
        source = tmp_path / 'intact.set'
        scipy.io.savemat(source, {'EEG': {'name': 'demo', 'notes': 'abc' * 500}}, do_compression=True)
    path = tmp_path / 'broken.set'
    zero_bytes(source, path, start, count)
    assert path.stat().st_size == source.stat().st_size
    with pytest.raises(ValueError, match=r'pop_loadset.*broken\.set.*valid.*\.set.*Re-export') as raised:
        pop_loadset(path)
    assert raised.value.__cause__ is not None


@pytest.mark.parametrize(
    "options, expected",
    [
        ((), ""),
        (("loadmode", "all"), ", 'loadmode', 'all'"),
        (("verbose", "off"), ", 'verbose', 'off'"),
        (("loadmode", "all", "verbose", "off"), ", 'loadmode', 'all', 'verbose', 'off'"),
        (("loadmode", "info"), ", 'loadmode', 'info'"),
        (("loadmode", None), ""),
        (("loadmode", ""), ""),
    ],
)
def test_pop_loadset_history_keeps_explicit_options(options, expected):
    args = ("filename", "eeglab_data.set", "filepath", "sample_data")
    _, command = pop_loadset(*args, *options, return_com=True)

    assert command == f"EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', 'sample_data'{expected});"


@pytest.mark.parametrize("option,count", [((), 1), (("verbose", "on"), 1), (("verbose", "off"), 0)])
def test_pop_loadset_names_the_file_unless_verbose_is_off(caplog, option, count):
    with caplog.at_level(logging.INFO, logger="eegprep"):
        eeg = pop_loadset("filename", "eeglab_data.set", "filepath", str(SAMPLE_DATASET_PATH.parent), *option)

    assert caplog.messages.count(f"pop_loadset(): loading file {SAMPLE_DATASET_PATH} ...") == count
    reference = pop_loadset(SAMPLE_DATASET_PATH)
    assert len(eeg["event"]) == 154
    labels = [channel["labels"] for channel in eeg["chanlocs"]]
    assert len(labels) == 32
    assert labels == [channel["labels"] for channel in reference["chanlocs"]]
    assert np.array_equal(eeg["data"], reference["data"])


def test_reloading_in_set_file_data_does_not_name_the_file(tmp_path, caplog):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    onefile = tmp_path / "ica_onefile.set"
    pop_saveset(eeg, onefile, savemode="onefile")
    info = pop_loadset(onefile, loadmode="info")
    assert info["data"] == "in set file"

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="eegprep"):
        data = eeg_getdatact(info)

    assert not any("loading file" in message for message in caplog.messages)
    assert data.shape == eeg["data"].shape


@pytest.mark.parametrize("version", ["6", "7"])
@pytest.mark.parametrize("field", ["chanlocs", "event"])
def test_pop_loadset_reports_incomplete_file_at_field_boundary(tmp_path, version, field):
    full = tmp_path / "full.set"
    eeg = _singleton_eeg(np.array([[1.0, 2.0, 3.0]]))
    pop_saveset(eeg, str(full), savemode="onefile", version=version)
    names = [name for name, _, _ in scipy.io.whosmat(full)]
    data = full.read_bytes()
    # MAT v5 stores an 8-byte tag before each variable after the 128-byte header.
    position = 128
    borders = []
    while position < len(data):
        borders.append(position)
        position += 8 + int.from_bytes(data[position + 4 : position + 8], "little")
    assert len(borders) == len(names)
    np.testing.assert_array_equal(pop_loadset(full)["data"], eeg["data"])

    cut = tmp_path / "cut.set"
    cut.write_bytes(data[: borders[names.index(field)]])
    with pytest.raises(ValueError, match=rf"pop_loadset.*cut\.set.*incomplete.*{field}"):
        pop_loadset(cut)


def test_pop_loadset_accepts_flat_eeglabio_layout_without_annotations(tmp_path):
    path = tmp_path / "unannotated.set"
    eeg = _singleton_eeg(np.array([[1.0, 2.0, 3.0]]))
    del eeg["times"], eeg["event"]
    eeg["chanlocs"] = np.array([("Cz",)], dtype=[("labels", object)])
    scipy.io.savemat(path, eeg)

    loaded = pop_loadset(path)

    assert loaded["chanlocs"][0]["labels"] == "Cz"
    assert len(loaded["event"]) == 0


def test_pop_loadset_marks_loaded_dataset_justloaded():
    eeg = pop_loadset("sample_data/eeglab_data.set")

    assert eeg["saved"] == "justloaded"


@pytest.mark.parametrize("name", ["check", "verbose"])
@pytest.mark.parametrize("value", ["maybe", "", 1, None])
def test_pop_loadset_rejects_invalid_on_off_options(name, value):
    with pytest.raises(ValueError, match=rf"{name}.*'on'.*'off'"):
        pop_loadset("filename", "eeglab_data.set", "filepath", "sample_data", name, value)


def test_pop_loadset_rejects_invalid_verbose_keyword():
    with pytest.raises(ValueError, match=r"verbose.*'on'.*'off'"):
        pop_loadset("sample_data/eeglab_data.set", verbose="maybe")


@pytest.mark.parametrize("name", ["check", "verbose"])
@pytest.mark.parametrize("value", ["on", "OFF", False])
def test_pop_loadset_accepts_valid_on_off_options(name, value):
    eeg = pop_loadset("filename", "eeglab_data.set", "filepath", "sample_data", name, value)

    assert eeg["nbchan"] == 32
    assert len(eeg["event"]) == 154


def test_pop_loadset_keeps_embedded_data_when_datfile_sidecar_is_missing(tmp_path):
    data = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    set_file = tmp_path / "embedded.set"
    scipy.io.savemat(
        set_file,
        {
            "setname": "embedded",
            "filename": set_file.name,
            "filepath": str(tmp_path),
            "nbchan": 2.0,
            "pnts": 3.0,
            "trials": 1.0,
            "srate": 100.0,
            "xmin": 0.0,
            "xmax": 0.02,
            "data": data,
            "datfile": "stale.fdt",
        },
        appendmat=False,
    )

    loaded = pop_loadset(set_file)
    info = pop_loadset(set_file, loadmode="info")

    np.testing.assert_array_equal(loaded["data"], data)
    np.testing.assert_array_equal(info["data"], data)
    assert loaded["nbchan"] == 2
    assert loaded["pnts"] == 3

    np.zeros(data.size, dtype=np.float32).tofile(tmp_path / "stale.fdt")
    reloaded = pop_loadset(set_file)
    np.testing.assert_array_equal(reloaded["data"], data)


def test_pop_loadset_empty_text_fields_load_as_empty_strings(tmp_path):
    set_file = tmp_path / "nameless.set"
    eeg = pop_loadset("sample_data/eeglab_data.set")
    eeg["setname"] = ""
    eeg["comments"] = np.zeros((0, 0))
    pop_saveset(eeg, str(set_file))

    loaded = pop_loadset(set_file)
    session = EEGPrepSession()
    session.store_current(loaded, new=True, command="EEG = pop_loadset('nameless.set');")

    for field in ("setname", "subject", "group", "condition", "comments"):
        assert loaded[field] == ""
    assert session.dataset_summaries() == [(1, "Dataset 1:(no dataset name)", True)]


def _answer_file_chooser(qt_dialogs, monkeypatch, *answers):
    """Answer each open-file dialog with the next path; ``""`` is Cancel. Returns the captions shown."""
    QtWidgets = qt_dialogs.qt.QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    pending = list(answers)
    captions = []

    def get_open_file_name(_parent, caption, *_args, **_kwargs):
        captions.append(caption)
        return pending.pop(0), ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", get_open_file_name)
    return captions


def test_pop_loadset_without_file_name_opens_the_file_chooser(qt_dialogs, monkeypatch):
    path = SAMPLE_DATASET_PATH.resolve()
    captions = _answer_file_chooser(qt_dialogs, monkeypatch, str(path), "", "")

    eeg, command = pop_loadset(return_com=True)

    # pop_loadset.m line 66: uigetfile2 with this title when nargin < 1.
    assert captions == ["Load dataset(s) -- pop_loadset()"]
    assert command == (
        f"EEG = pop_loadset('filename', {format_history_value(path.name)}, "
        f"'filepath', {format_history_value(str(path.parent))});"
    )
    replayed = pop_loadset("filename", path.name, "filepath", str(path.parent))
    np.testing.assert_array_equal(eeg["data"], replayed["data"])
    assert pop_loadset(return_com=True) == (None, "")
    assert pop_loadset() is None


def test_pop_loadset_without_file_name_or_display_raises_instead_of_aborting(monkeypatch):
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    # Qt aborts the process when QApplication cannot connect to an X11 or Wayland display.
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(QtWidgets.QApplication, "instance", staticmethod(lambda: None))

    with pytest.raises(RuntimeError, match=r"pop_loadset: no file name was given and no display"):
        pop_loadset()


def test_load_existing_dataset_menu_opens_the_pop_loadset_chooser(qt_dialogs, monkeypatch):
    path = SAMPLE_DATASET_PATH.resolve()
    captions = _answer_file_chooser(qt_dialogs, monkeypatch, str(path))
    session = EEGPrepSession()

    MenuActionDispatcher(session, native_file_dialogs=False).dispatch("pop_loadset")

    assert captions == ["Load dataset(s) -- pop_loadset()"]
    assert session.CURRENTSET == [1]
    assert session.EEG["filename"] == path.name
    assert session.ALLCOM[0] == (
        f"EEG = pop_loadset('filename', {format_history_value(path.name)}, "
        f"'filepath', {format_history_value(str(path.parent))});"
    )


def test_pop_loadset_chooser_belongs_to_the_main_window_whatever_window_is_active(qt_dialogs, monkeypatch):
    QtWidgets = qt_dialogs.qt.QtWidgets
    parents = []

    def cancel(parent, *_args, **_kwargs):
        parents.append(parent)
        return "", ""

    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", cancel)
    main = build_main_window(include_plugins=False, native_menu_bar=False, native_file_dialogs=False)
    other = QtWidgets.QDialog()
    main.show()
    try:
        menu = main.open_menu("File")
        main.dispatcher.dispatch("pop_loadset", main.window)
        menu.close()
        other.show()
        main.app.processEvents()
        main.dispatcher.dispatch("pop_loadset", main.window)
        assert parents == [main.window, main.window]

        # Called from the console, the chooser finds an open main window itself.
        pop_loadset()
        assert parents[2].objectName() == main.window.objectName()
    finally:
        other.close()
        main.window.close()


def test_pop_loadset_empty_history_appends_next_command():
    eeg = pop_loadset("sample_data/eeglab_data_with_ica_tmp.set")

    out, command = pop_chanevent(eeg, 32, "edge", "leading", return_com=True)

    assert out["history"] == ""
    out = eegh(command, out)
    assert out["history"].splitlines()[-1] == command


def test_pop_loadset_normalizes_nonempty_icachansind_to_zero_based_integers():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")

    assert np.issubdtype(eeg["icachansind"].dtype, np.integer)
    np.testing.assert_array_equal(eeg["icachansind"][:5], np.array([0, 1, 2, 3, 4]))


@pytest.mark.parametrize(
    "path", ["sample_data/eeglab_data_epochs_ica.set", "sample_data/eeglab_data_epochs_ica_hdf5.set"]
)
def test_pop_loadset_epoch_eventurevent_is_zero_based_like_event_urevent(path):
    eeg = pop_loadset(path)

    assert list(eeg["epoch"][0]["event"]) == [0, 1, 2]
    assert list(eeg["epoch"][0]["eventurevent"]) == [0, 1, 2]
    for ep in eeg["epoch"]:
        assert list(ep["eventurevent"]) == [eeg["event"][i]["urevent"] for i in ep["event"]]


def _singleton_eeg(data: np.ndarray) -> dict:
    eeg = eeg_emptyset()
    trials = int(data.shape[2]) if data.ndim == 3 else 1
    pnts = int(data.shape[1])
    eeg.update(
        {
            "setname": "singleton",
            "data": np.array(data, dtype=np.float64, copy=True),
            "nbchan": int(data.shape[0]),
            "pnts": pnts,
            "trials": trials,
            "srate": 100.0,
            "xmin": 0.0,
            "xmax": (pnts - 1) / 100.0,
            "times": np.arange(pnts, dtype=float),
            "chanlocs": [{"labels": f"Ch{index}"} for index in range(1, int(data.shape[0]) + 1)],
            "event": [],
            "saved": "no",
        }
    )
    return eeg


def _singleton_case(kind: str) -> tuple[dict, dict[str, tuple[int, ...]]]:
    if kind == "one_channel":
        data = np.arange(16, dtype=np.float64).reshape(1, 16)
        return _singleton_eeg(data), {}
    if kind == "one_channel_epochs":
        data = np.arange(5 * 3, dtype=np.float64).reshape(1, 5, 3)
        return _singleton_eeg(data), {}
    if kind == "one_sample":
        data = np.arange(6, dtype=np.float64).reshape(6, 1)
        return _singleton_eeg(data), {}
    if kind == "one_component":
        nchan = 4
        data = np.arange(nchan * 8, dtype=np.float64).reshape(nchan, 8)
        weights = np.array([[0.25, -0.5, 0.125, 0.125]], dtype=np.float64)
        sphere = np.eye(nchan, dtype=np.float64)
        eeg = _singleton_eeg(data)
        eeg["icaweights"] = weights
        eeg["icasphere"] = sphere
        eeg["icawinv"] = np.linalg.pinv(weights @ sphere)
        eeg["icachansind"] = np.arange(nchan, dtype=int)
        eeg["icaact"] = weights @ sphere @ data
        return eeg, {
            "icaweights": (1, nchan),
            "icasphere": (nchan, nchan),
            "icawinv": (nchan, 1),
        }
    if kind == "one_ica_channel":
        data = np.arange(8, dtype=np.float64).reshape(1, 8)
        weights = np.array([[0.5]], dtype=np.float64)
        sphere = np.array([[1.0]], dtype=np.float64)
        eeg = _singleton_eeg(data)
        eeg["icaweights"] = weights
        eeg["icasphere"] = sphere
        eeg["icawinv"] = np.linalg.pinv(weights @ sphere)
        eeg["icachansind"] = np.array([0])
        eeg["icaact"] = weights @ sphere @ data
        return eeg, {
            "icaweights": (1, 1),
            "icasphere": (1, 1),
            "icawinv": (1, 1),
        }
    raise AssertionError(kind)


@pytest.mark.parametrize("savemode", ["onefile", "twofiles"])
@pytest.mark.parametrize(
    "kind", ["one_channel", "one_channel_epochs", "one_sample", "one_component", "one_ica_channel"]
)
def test_pop_loadset_roundtrip_keeps_singleton_dimensions(tmp_path, savemode, kind):
    eeg, ica_shapes = _singleton_case(kind)
    expected = np.array(eeg["data"], copy=True)
    saved = pop_saveset(eeg, "filename", f"{kind}.set", "filepath", tmp_path, "savemode", savemode)

    loaded = pop_loadset(saved["filename"], "filepath", saved["filepath"])

    assert loaded["data"].shape == expected.shape
    np.testing.assert_array_equal(loaded["data"], expected)
    assert loaded["nbchan"] == expected.shape[0]
    assert loaded["pnts"] == expected.shape[1]
    for field, shape in ica_shapes.items():
        assert isinstance(loaded[field], np.ndarray)
        assert loaded[field].shape == shape
        assert loaded[field].ndim == 2


def _matlab_shape(engine, expression: str) -> tuple[int, ...]:
    values = np.array(engine.eval(f"size({expression})", nargout=1), dtype=int).reshape(-1)
    return tuple(int(value) for value in values)


_MATLAB_SINGLETON_SETUP = {
    "one_channel": """
        EEG = eeg_emptyset;
        EEG.nbchan = 1;
        EEG.pnts = 16;
        EEG.trials = 1;
        EEG.srate = 128;
        EEG.xmin = 0;
        EEG.xmax = 15/128;
        EEG.data = reshape(double(1:16), 1, 16);
        EEG.chanlocs = struct('labels', 'Cz', 'X', 1, 'Y', 0, 'Z', 0);
        EEG.event = struct('type', 'square', 'latency', 4, 'urevent', 1);
        EEG.urevent = struct('type', 'square', 'latency', 4);
    """,
    "one_channel_epochs": """
        EEG = eeg_emptyset;
        EEG.nbchan = 1;
        EEG.pnts = 5;
        EEG.trials = 3;
        EEG.srate = 128;
        EEG.xmin = 0;
        EEG.xmax = 4/128;
        EEG.data = reshape(double(1:(5*3)), 1, 5, 3);
        EEG.chanlocs = struct('labels', 'Cz', 'X', 1, 'Y', 2, 'Z', 3);
        EEG.event = struct('type', {'square','rt','square'}, 'latency', {1, 6, 11}, 'urevent', {1, 2, 3}, 'epoch', {1, 2, 3});
        EEG.urevent = struct('type', {'square','rt','square'}, 'latency', {1, 6, 11});
        EEG = eeg_checkset(EEG, 'eventconsistency');
    """,
    "one_sample": """
        EEG = eeg_emptyset;
        EEG.nbchan = 6;
        EEG.pnts = 1;
        EEG.trials = 1;
        EEG.srate = 128;
        EEG.xmin = 0;
        EEG.xmax = 0;
        EEG.data = double((1:6)');
        EEG.chanlocs = struct('labels', {'E1','E2','E3','E4','E5','E6'});
    """,
    "one_component": """
        EEG = eeg_emptyset;
        EEG.nbchan = 4;
        EEG.pnts = 8;
        EEG.trials = 1;
        EEG.srate = 128;
        EEG.xmin = 0;
        EEG.xmax = 7/128;
        EEG.data = reshape(double(1:(4*8)), 4, 8);
        EEG.icaweights = [0.25 -0.5 0.125 0.125];
        EEG.icasphere = eye(4);
        EEG.icawinv = pinv(EEG.icaweights * EEG.icasphere);
        EEG.icachansind = 1:4;
        EEG.icaact = (EEG.icaweights * EEG.icasphere) * EEG.data;
        EEG.chanlocs = struct('labels', {'E1','E2','E3','E4'});
    """,
    "one_ica_channel": """
        EEG = eeg_emptyset;
        EEG.nbchan = 1;
        EEG.pnts = 8;
        EEG.trials = 1;
        EEG.srate = 128;
        EEG.xmin = 0;
        EEG.xmax = 7/128;
        EEG.data = reshape(double(1:8), 1, 8);
        EEG.icaweights = 0.5;
        EEG.icasphere = 1;
        EEG.icawinv = pinv(EEG.icaweights * EEG.icasphere);
        EEG.icachansind = 1;
        EEG.icaact = (EEG.icaweights * EEG.icasphere) * EEG.data;
        EEG.chanlocs = struct('labels', 'Cz', 'X', 1, 'Y', 0, 'Z', 0);
        EEG.event = struct('type', 'square', 'latency', 4, 'urevent', 1);
        EEG.urevent = struct('type', 'square', 'latency', 4);
    """,
}


@pytest.mark.parametrize("savemode", ["onefile", "twofiles"])
@pytest.mark.parametrize(
    "kind", ["one_channel", "one_channel_epochs", "one_sample", "one_component", "one_ica_channel"]
)
def test_matlab_pop_loadset_singleton_shapes_match_matlab(eeglab_matlab_engine, tmp_path, savemode, kind):
    """MATLAB writes each singleton case. EEGPrep's shape matches size() and the data matches."""
    folder = tmp_path.as_posix().replace("'", "''")
    filename = f"{kind}_{savemode}.set"
    # v7 stays on scipy loadmat. pop_saveset's default v7.3 is HDF5.
    eeglab_matlab_engine.eval(
        _MATLAB_SINGLETON_SETUP[kind]
        + f"""
        EEG = pop_saveset(EEG, 'filename', '{filename}', 'filepath', '{folder}', 'savemode', '{savemode}', 'version', '7');
        ML = pop_loadset('{filename}', '{folder}');
        """,
        nargout=0,
    )
    matlab_shape = _matlab_shape(eeglab_matlab_engine, "ML.data")
    matlab_data = np.array(eeglab_matlab_engine.eval("ML.data", nargout=1))

    loaded = pop_loadset(tmp_path / filename)

    assert loaded["data"].shape == matlab_shape
    np.testing.assert_array_equal(np.asarray(loaded["data"]), matlab_data)
    # pop_saveset.m:225-226 stores icaact=[], so both sides recompute icawinv with pinv.
    ica_fields = (
        ("icaweights", "icasphere", "icaact")
        if kind == "one_component"
        else (
            "icaweights",
            "icasphere",
            "icawinv",
            "icaact",
        )
    )
    for field in ica_fields:
        _assert_ica_field(eeglab_matlab_engine, loaded, field)
    _assert_times(eeglab_matlab_engine, loaded)
    _assert_chanlocs(eeglab_matlab_engine, loaded)
    _assert_events(eeglab_matlab_engine, loaded)
    _assert_epochs(eeglab_matlab_engine, loaded)


def _assert_ica_field(engine, loaded, field: str) -> None:
    shape = _matlab_shape(engine, f"ML.{field}")
    matlab = np.array(engine.eval(f"ML.{field}", nargout=1))
    python = np.asarray(loaded[field])
    if int(np.prod(shape)) == 0:
        assert python.size == 0
        assert np.asarray(matlab).size == 0
        return
    assert isinstance(loaded[field], np.ndarray)
    assert python.shape == shape
    np.testing.assert_array_equal(python, matlab)


def _assert_times(engine, loaded) -> None:
    matlab = np.array(engine.eval("ML.times", nargout=1), dtype=np.float64).reshape(-1)
    python = np.asarray(loaded["times"], dtype=np.float64).reshape(-1)
    np.testing.assert_array_equal(python, matlab)


def _matlab_text(engine, expression: str) -> str:
    value = engine.eval(expression, nargout=1)
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if array.dtype.kind in "SU":
        return "".join(str(part) for part in array.reshape(-1))
    if array.size == 0:
        return ""
    return str(array.reshape(-1)[0])


def _matlab_count(engine, field: str) -> int:
    return int(np.array(engine.eval(f"numel(ML.{field})", nargout=1)).reshape(-1)[0])


def _assert_chanlocs(engine, loaded) -> None:
    count = _matlab_count(engine, "chanlocs")
    chanlocs = [] if loaded.get("chanlocs") is None else list(loaded["chanlocs"])
    assert len(chanlocs) == count
    for index, chanloc in enumerate(chanlocs, start=1):
        assert str(chanloc["labels"]) == _matlab_text(engine, f"ML.chanlocs({index}).labels")
        for coord in ("X", "Y", "Z"):
            present = int(np.array(engine.eval(f"isfield(ML.chanlocs, '{coord}')", nargout=1)).reshape(-1)[0])
            if not present:
                continue
            matlab = np.array(engine.eval(f"ML.chanlocs({index}).{coord}", nargout=1), dtype=np.float64).reshape(-1)
            if matlab.size == 0:
                continue
            np.testing.assert_array_equal(np.asarray(chanloc[coord], dtype=np.float64).reshape(-1), matlab)


def _record_text(value) -> str:
    if isinstance(value, str):
        return value
    array = np.asarray(value)
    if array.dtype.kind in "SU":
        return "".join(str(part) for part in array.reshape(-1))
    if array.size == 0:
        return ""
    return str(array.reshape(-1)[0])


def _assert_events(engine, loaded) -> None:
    count = _matlab_count(engine, "event")
    events = [] if loaded.get("event") is None else list(loaded["event"])
    assert len(events) == count
    for index, event in enumerate(events, start=1):
        assert _record_text(event["type"]) == _matlab_text(engine, f"ML.event({index}).type")
        matlab_latency = np.array(engine.eval(f"ML.event({index}).latency", nargout=1), dtype=np.float64).reshape(-1)
        np.testing.assert_array_equal(np.asarray(event["latency"], dtype=np.float64).reshape(-1), matlab_latency)
        matlab_urevent = np.array(engine.eval(f"ML.event({index}).urevent", nargout=1), dtype=np.float64).reshape(-1)
        np.testing.assert_array_equal(np.asarray(event["urevent"], dtype=np.float64).reshape(-1), matlab_urevent - 1)


def _assert_epochs(engine, loaded) -> None:
    count = _matlab_count(engine, "epoch")
    epochs = [] if loaded.get("epoch") is None else list(loaded["epoch"])
    assert len(epochs) == count
    for index, epoch in enumerate(epochs, start=1):
        matlab_events = np.array(engine.eval(f"ML.epoch({index}).event", nargout=1), dtype=np.float64).reshape(-1)
        np.testing.assert_array_equal(np.asarray(epoch["event"], dtype=np.float64).reshape(-1), matlab_events - 1)
        matlab_types = engine.eval(f"ML.epoch({index}).eventtype", nargout=1)
        python_types = epoch.get("eventtype", [])
        if isinstance(python_types, str):
            python_types = [python_types]
        else:
            python_types = [_record_text(item) for item in list(np.asarray(python_types, dtype=object).reshape(-1))]
        if isinstance(matlab_types, str):
            assert python_types == [matlab_types]
        else:
            matlab_list = [_record_text(item) for item in list(np.asarray(matlab_types, dtype=object).reshape(-1))]
            assert python_types == matlab_list


def test_pop_loadset_eeg_variable_keeps_one_by_one_sphere(tmp_path):
    path = tmp_path / "sphere.set"
    data = np.arange(1, 9, dtype=np.float64).reshape(1, 8)
    scipy.io.savemat(
        path,
        {
            "EEG": {
                "setname": "one",
                "filename": path.name,
                "filepath": str(tmp_path),
                "nbchan": [[1.0]],
                "pnts": [[8.0]],
                "trials": [[1.0]],
                "srate": [[128.0]],
                "xmin": [[0.0]],
                "xmax": [[7 / 128]],
                "data": data,
                "icasphere": [[1.0]],
                "icaweights": [[0.5]],
                "icawinv": [[2.0]],
                "icaact": data * 0.5,
                "icachansind": [[1.0]],
                "chanlocs": {"labels": "Cz", "X": [[1.0]], "Y": [[0.0]], "Z": [[0.0]]},
                "event": {"type": "square", "latency": [[4.0]], "urevent": [[1.0]]},
                "saved": "yes",
            }
        },
        appendmat=False,
    )

    loaded = pop_loadset(path)

    assert loaded["data"].shape == (1, 8)
    np.testing.assert_array_equal(loaded["data"], data)
    assert isinstance(loaded["icasphere"], np.ndarray)
    assert loaded["icasphere"].shape == (1, 1)
    np.testing.assert_array_equal(loaded["icasphere"], [[1.0]])
    assert loaded["icaweights"].shape == (1, 1)
    assert loaded["chanlocs"][0]["labels"] == "Cz"
    assert len(loaded["event"]) == 1
    assert loaded["event"][0]["type"] == "square"
    assert loaded["event"][0]["urevent"] == 0


def test_pop_loadset_keeps_cell_struct_and_empty_shapes(tmp_path):
    einfo = np.empty((3, 2), dtype=object)
    for index, value in enumerate(range(6)):
        einfo[np.unravel_index(index, (3, 2), order="F")] = np.array([[float(value)]])
    pinfo = np.empty((2, 5), dtype=object)
    for index, label in enumerate("abcdefghij"):
        pinfo[np.unravel_index(index, (2, 5), order="F")] = label
    structs = np.empty((2, 3), dtype=[("a", "f8"), ("b", "f8")])
    structs["a"] = np.arange(6, dtype=np.float64).reshape(2, 3, order="F")
    structs["b"] = structs["a"] + 10
    row = np.empty((1, 3), dtype=object)
    for index, value in enumerate((1.0, 2.0, 3.0)):
        row[0, index] = np.array([[value]])
    wrapped = np.empty((1, 1), dtype=object)
    wrapped[0, 0] = np.array([[7.0]])
    path = tmp_path / "shapes.set"
    scipy.io.savemat(
        path,
        {
            "EEG": {
                "setname": "shapes",
                "filename": path.name,
                "filepath": str(tmp_path),
                "nbchan": [[1.0]],
                "pnts": [[4.0]],
                "trials": [[1.0]],
                "srate": [[128.0]],
                "xmin": [[0.0]],
                "xmax": [[3 / 128]],
                "data": np.arange(4, dtype=np.float64).reshape(1, 4),
                "chaninfo": {"nodatchans": np.zeros((0, 1))},
                "BIDS": {"eInfo": einfo, "pInfo": pinfo},
                "layout": structs,
                "row": row,
                "wrapped": wrapped,
                "blank": np.zeros((0, 0)),
                "selection": np.zeros((32, 0)),
                "flag": np.array([[True, False], [False, True]]),
            }
        },
        appendmat=False,
    )

    loaded = pop_loadset(path)

    assert loaded["BIDS"]["eInfo"].shape == (3, 2)
    assert [loaded["BIDS"]["eInfo"].reshape(-1, order="F")[index] for index in range(6)] == [
        0.0,
        1.0,
        2.0,
        3.0,
        4.0,
        5.0,
    ]
    assert loaded["BIDS"]["pInfo"].shape == (2, 5)
    assert loaded["BIDS"]["pInfo"][0, 0] == "a"
    assert loaded["BIDS"]["pInfo"][1, 0] == "b"
    assert loaded["BIDS"]["pInfo"][0, 1] == "c"
    assert loaded["layout"].shape == (2, 3)
    assert loaded["layout"][0, 0]["a"] == 0.0
    assert loaded["layout"][1, 0]["a"] == 1.0
    assert loaded["layout"][0, 1]["a"] == 2.0
    assert loaded["layout"][0, 1]["b"] == 12.0
    assert loaded["row"] == [1.0, 2.0, 3.0]
    assert loaded["wrapped"] == [7.0]
    assert loaded["chaninfo"]["nodatchans"].shape == (0, 1)
    assert loaded["blank"].shape == (0, 0)
    assert loaded["selection"].shape == (32, 0)
    assert loaded["flag"].dtype == np.bool_
    assert loaded["flag"].shape == (2, 2)


@pytest.mark.parametrize("version", ["6", "7.3"])
@pytest.mark.parametrize("with_originals", [False, True])
def test_urchan_round_trip_tracks_original_channels(tmp_path, version, with_originals):
    eeg = pop_loadset("sample_data/eeglab_data.set")
    assert eeg["urchanlocs"].size == 0
    assert all("urchan" not in chan for chan in eeg["chanlocs"])
    labels = [chan["labels"] for chan in eeg["chanlocs"]]
    samples = eeg["data"].copy()
    if with_originals:
        eeg["urchanlocs"] = [dict(chan) for chan in eeg["chanlocs"][::-1]]
        for index, chan in enumerate(eeg["chanlocs"][::-1]):
            chan["urchan"] = index

    path = tmp_path / "channels.set"
    pop_saveset(eeg, str(path), savemode="onefile", version=version)
    if version == "6":
        channels = scipy.io.loadmat(path)["chanlocs"]
        assert ("urchan" in channels.dtype.names) == with_originals
        if with_originals:
            assert [value.item() for value in channels["urchan"].ravel()] == list(range(32, 0, -1))
    else:
        with h5py.File(path) as saved:
            assert ("urchan" in saved["chanlocs"]) == with_originals
            if with_originals:
                refs = saved["chanlocs/urchan"][()].ravel()
                assert [saved[ref][()].item() for ref in refs] == list(range(32, 0, -1))

    loaded = pop_loadset(path)
    assert [chan["labels"] for chan in loaded["chanlocs"]] == labels
    np.testing.assert_array_equal(loaded["data"], samples)
    if with_originals:
        assert [chan["urchan"] for chan in loaded["chanlocs"]] == list(range(31, -1, -1))
        assert [chan["labels"] for chan in loaded["urchanlocs"]] == labels[::-1]
    else:
        assert all("urchan" not in chan for chan in loaded["chanlocs"])


@pytest.mark.parametrize("loadmode", [None, "all", "info", [1, 2]])
@pytest.mark.parametrize("missing", [False, True])
def test_urchan_when_originals_are_empty_or_missing(tmp_path, loadmode, missing):
    source = scipy.io.loadmat("sample_data/eeglab_data.set")["EEG"][0, 0]
    eeg = {name: source[name] for name in source.dtype.names}
    eeg["data"] = pop_loadset("sample_data/eeglab_data.set")["data"]
    if missing:
        del eeg["urchanlocs"]
    path = tmp_path / "channels.set"
    scipy.io.savemat(path, {"EEG": eeg})

    loaded = pop_loadset(path, loadmode=loadmode)
    assert loaded["urchanlocs"].size == 0
    assert len(loaded["chanlocs"]) == (2 if loadmode == [1, 2] else 32)
    if missing and loadmode not in (None, "all"):
        assert [chan["urchan"] for chan in loaded["chanlocs"]] == list(range(loaded["nbchan"]))
    else:
        assert all("urchan" not in chan for chan in loaded["chanlocs"])


def test_pop_loadset_index_fields_and_integral_labels_are_ints(tmp_path):
    path = tmp_path / "indices.set"
    scipy.io.savemat(
        path,
        {
            "EEG": {
                "setname": "indices",
                "filename": path.name,
                "filepath": str(tmp_path),
                "nbchan": [[1.0]],
                "pnts": [[4.0]],
                "trials": [[1.0]],
                "srate": [[128.0]],
                "xmin": [[0.0]],
                "xmax": [[3 / 128]],
                "data": np.arange(4, dtype=np.float64).reshape(1, 4),
                "run": [[1.0]],
                "session": [[2.0]],
                "blank": np.array("", dtype="U"),
                "chanlocs": {"labels": "Cz", "urchan": [[2.0]], "X": [[0.0]], "Y": [[0.0]], "Z": [[0.0]]},
                "urchanlocs": np.array([("Fz",), ("Cz",)], dtype=[("labels", object)]),
                "event": {"type": "square", "latency": [[4.0]], "urevent": [[3.0]], "epoch": [[1.0]]},
                "urevent": {"type": "square", "latency": [[4.0]]},
            }
        },
        appendmat=False,
    )

    loaded = pop_loadset(path)

    assert loaded["run"] == 1
    assert isinstance(loaded["run"], int)
    assert loaded["session"] == 2
    assert isinstance(loaded["session"], int)
    assert loaded["event"][0]["urevent"] == 2
    assert isinstance(loaded["event"][0]["urevent"], int)
    assert isinstance(loaded["event"][0]["latency"], float)
    assert loaded["chanlocs"][0]["urchan"] == 1
    assert isinstance(loaded["chanlocs"][0]["urchan"], int)
    assert isinstance(loaded["chanlocs"][0]["X"], float)
    assert loaded["blank"].shape == (0, 0)
    assert apply_field_rules("epoch", np.array([[1.0]])) == 1
    assert apply_field_rules("eventurevent", np.array([[4.0]])) == 4
    indices = apply_field_rules("event", np.array([[1.0, 2.0]]))
    assert indices.dtype == int
    assert indices.tolist() == [1, 2]
    assert apply_field_rules("session", np.array([[1.5]])) == 1.5


def test_pop_loadset_single_event_and_single_channel_set(tmp_path):
    eeg = pop_loadset("sample_data/eeglab_data_with_ica_tmp.set")
    eeg = pop_select(eeg, channel=[0])
    eeg["event"] = [dict(eeg["event"][0])]
    out = str(tmp_path / "one_event_one_channel.set")
    pop_saveset(eeg, out)

    reloaded = pop_loadset(out)

    assert len(reloaded["chanlocs"]) == 1
    assert reloaded["chanlocs"][0]["urchan"] == eeg["chanlocs"][0]["urchan"]
    assert len(reloaded["event"]) == 1
    assert reloaded["event"][0]["urevent"] == eeg["event"][0]["urevent"]


def test_pop_loadset_hdf5_fallback_does_not_subtract_icachansind_twice():
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica_hdf5.set")

    assert np.issubdtype(eeg["icachansind"].dtype, np.integer)
    assert eeg["icachansind"][0] == 0


@pytest.mark.skipif(sys.platform == 'win32', reason='file locks were only checked on macOS and Linux')
def test_pop_loadset_does_not_call_a_file_in_use_damaged(tmp_path):
    path = tmp_path / 'in_use.set'
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(path), version='7.3')

    with dataset_open_in_another_process(path):
        with pytest.raises(PermissionError, match='open in another program'):
            pop_loadset(str(path))

    assert pop_loadset(str(path))['nbchan'] == 32


def test_pop_loadset_corrupt_v7_set_surfaces_real_error_not_h5py(tmp_path):
    # A corrupt non-HDF5 .set must surface the real scipy parse error, not be silently
    # rerouted to the HDF5 loader where h5py raises a cryptic "file signature not found".
    corrupt = tmp_path / "corrupt.set"
    corrupt.write_bytes(b"MATLAB 5.0 MAT-file, corrupt" + b"\x00" * 100 + b"\xff" * 50)

    with pytest.raises(Exception) as excinfo:
        pop_loadset(str(corrupt))

    message = str(excinfo.value).lower()
    assert "file signature not found" not in message
    assert "mat file" in message or "unknown mat file" in message


def test_pop_loadset_h5_unicode_decodes_via_general_path(tmp_path):
    # MATLAB stores char arrays as UTF-16 code units, including surrogate pairs.
    filepath = tmp_path / "unicode.set"
    with h5py.File(filepath, "w") as f:
        eeg_group = f.create_group("EEG")
        unicode_bytes = np.frombuffer("hello \U0001f496".encode("utf-16-le"), dtype="<u2").reshape(-1, 1)
        text = eeg_group.create_dataset("unicode_string", data=unicode_bytes)
        text.attrs["MATLAB_class"] = np.bytes_("char")
        eeg_group.create_dataset("srate", data=np.array([[500.0]]))
        eeg_group.create_dataset("nbchan", data=np.array([[4]]))
        eeg_group.create_dataset("pnts", data=np.array([[100]]))
        eeg_group.create_dataset("trials", data=np.array([[1]]))
        eeg_group.create_dataset("xmin", data=np.array([[-1.0]]))
        eeg_group.create_dataset("xmax", data=np.array([[1.0]]))
        eeg_group.create_dataset("data", data=np.zeros((100, 4), dtype=np.float32))

    eeg = pop_loadset_h5(str(filepath))

    assert eeg["unicode_string"] == "hello \U0001f496"


def test_empty_etc_round_trip_is_a_dict(tmp_path):
    checked = eeg_checkset(
        {
            "data": np.zeros((1, 8), dtype=float),
            "srate": 250.0,
            "xmin": 0.0,
            "xmax": 7 / 250.0,
            "etc": np.empty((0, 0)),
        }
    )
    # EEGLAB eeg_checkset(eeg_emptyset) returns a struct with eeglabvers
    # (d0963be9, eeg_checkset.m:1298). EEGPrep leaves that field unset.
    assert isinstance(checked["etc"], dict)
    assert checked["etc"] == {}
    assert "eeglabvers" not in checked["etc"]
    preserved = eeg_checkset({**checked, "etc": {"eeglabvers": "dev"}})
    assert preserved["etc"]["eeglabvers"] == "dev"

    eeg = eeg_emptyset()
    data = np.random.default_rng(0).standard_normal((4, 5000)).astype(np.float32)
    data[3, 100:] = 0
    eeg.update(
        data=data,
        nbchan=4,
        pnts=5000,
        trials=1,
        srate=250.0,
        xmin=0.0,
        xmax=4999 / 250.0,
        chanlocs=[{"labels": f"Ch{index + 1}"} for index in range(4)],
    )
    eeg = eeg_checkset(eeg)
    path = tmp_path / "empty_etc.set"
    pop_saveset(eeg, path)
    loaded = pop_loadset(path)
    assert isinstance(loaded["etc"], dict)
    assert loaded["etc"] == {}
    assert "eeglabvers" not in loaded["etc"]

    flat = clean_flatlines(copy.deepcopy(loaded))
    assert flat["nbchan"] == 3
    np.testing.assert_array_equal(flat["etc"]["clean_channel_mask"], [True, True, True, False])

    drifted = clean_drifts(copy.deepcopy(loaded))
    assert drifted["etc"]["clean_drifts_kernel"].ndim == 1
    assert drifted["etc"]["clean_drifts_kernel"].size > 1

    windowed, sample_mask = clean_windows(copy.deepcopy(loaded))
    assert sample_mask.shape == (loaded["pnts"],)
    np.testing.assert_array_equal(windowed["etc"]["clean_sample_mask"], sample_mask)

    saved = tmp_path / "with_kernel.set"
    pop_saveset(drifted, saved)
    again = pop_loadset(saved)
    assert isinstance(again["etc"], dict)
    np.testing.assert_allclose(again["etc"]["clean_drifts_kernel"], drifted["etc"]["clean_drifts_kernel"])


def test_pop_loadset_onefile_info_mode_leaves_icaact_as_stored(tmp_path):
    eeg = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
    onefile = tmp_path / "ica_onefile.set"
    pop_saveset(eeg, onefile, savemode="onefile")

    info = pop_loadset(onefile, loadmode="info")
    assert info["data"] == "in set file"
    assert np.asarray(info["icaact"]).size == 0

    stored_icaact = np.full((2, 4), 7.5, dtype=np.float32)
    weights = np.array([[0.5, -0.5], [0.25, 0.75]], dtype=np.float64)
    sphere = np.eye(2, dtype=np.float64)
    custom_set = tmp_path / "ica_stored_act.set"
    scipy.io.savemat(
        custom_set,
        {
            "setname": "stored_ica",
            "filename": custom_set.name,
            "filepath": str(tmp_path),
            "nbchan": 2.0,
            "pnts": 4.0,
            "trials": 1.0,
            "srate": 100.0,
            "xmin": 0.0,
            "xmax": 0.03,
            "data": np.arange(8, dtype=np.float32).reshape(2, 4),
            "icaweights": weights,
            "icasphere": sphere,
            "icawinv": np.linalg.pinv(weights @ sphere),
            "icachansind": np.array([[1.0, 2.0]]),
            "icaact": stored_icaact,
        },
        appendmat=False,
    )

    custom_info = pop_loadset(custom_set, loadmode="info")
    assert custom_info["data"] == "in set file"
    np.testing.assert_array_equal(custom_info["icaact"], stored_icaact)


_RENAME_WARNING = "Warning: the name of the dataset has changed on disk, updating EEG structure accordingly"


def _renamed_pair(folder, layout, files):
    path = folder / "subject2.set"
    if layout == "struct":
        path.write_bytes(SAMPLE_DATASET_PATH.read_bytes())
    else:
        # Preserve MATLAB doubles for pnts, srate and xmin when saving the fields separately.
        eeg = scipy.io.loadmat(SAMPLE_DATASET_PATH, mat_dtype=True)["EEG"][0, 0]
        scipy.io.savemat(path, {key: eeg[key] for key in eeg.dtype.names})
    original = SAMPLE_DATASET_PATH.with_suffix(".fdt")
    samples = np.fromfile(original, dtype="<f4")
    if files != "renamed":
        samples.tofile(folder / original.name)
    if files != "original":
        (2 * samples).tofile(path.with_suffix(".fdt"))
    return path, samples.reshape(-1, 32).T


@pytest.mark.parametrize("files", ["both", "renamed", "original"])
def test_renamed_struct(tmp_path, caplog, files):
    path, samples = _renamed_pair(tmp_path, "struct", files)
    info = pop_loadset(path, loadmode="info")
    assert info["data"] == info["datfile"] == "subject2.fdt"
    assert info["saved"] == "justloaded"
    assert caplog.messages == [_RENAME_WARNING]
    if files == "original":
        with pytest.raises(FileNotFoundError, match=r"subject2\.fdt"):
            pop_loadset(path)
        return
    for mode, expected in [("all", samples), (10, samples[9:10])]:
        caplog.clear()
        eeg = pop_loadset(path, loadmode=mode, memmap=files == "renamed")
        np.testing.assert_array_equal(eeg["data"], 2 * expected)
        assert eeg["datfile"] == "subject2.fdt"
        assert eeg["saved"] == "justloaded"
        assert caplog.messages.count(_RENAME_WARNING) == 1


@pytest.mark.parametrize("files", ["both", "renamed", "original"])
def test_renamed_fields(tmp_path, caplog, files):
    path, samples = _renamed_pair(tmp_path, "fields", files)
    eeg = pop_loadset(path, memmap=files == "renamed")
    np.testing.assert_array_equal(eeg["data"], 2 * samples if files == "renamed" else samples)
    assert eeg["datfile"] == "eeglab_data.fdt"
    assert eeg["saved"] == "justloaded"
    assert _RENAME_WARNING not in caplog.messages


@pytest.mark.parametrize("name", ["eeglab_data.fdt", "../outside.fdt"])
def test_renamed_h5_struct(tmp_path, name):
    path = tmp_path / "subject2.set"
    samples = np.fromfile(SAMPLE_DATASET_PATH.with_suffix(".fdt"), dtype="<f4")[:8]
    samples.tofile(path.with_suffix(".fdt"))
    with h5py.File(path, "w") as file:
        group = file.create_group("EEG")
        for key, value in dict(nbchan=2, pnts=4, trials=1, srate=128).items():
            group.create_dataset(key, data=[[float(value)]])
        data = group.create_dataset("data", data=np.array([ord(c) for c in name], dtype="uint16")[:, None])
        data.attrs["MATLAB_class"] = b"char"
    if name.startswith("../"):
        with pytest.raises(ValueError, match="bare filename"):
            pop_loadset(path)
    else:
        eeg = pop_loadset(path)
        assert eeg["datfile"] == "subject2.fdt"
        np.testing.assert_array_equal(eeg["data"], samples.reshape(4, 2).T)


@pytest.mark.parametrize("layout", ["struct", "fields"])
@pytest.mark.parametrize("files", ["both", "renamed", "original"])
def test_matlab_renamed_pair(eeglab_matlab_engine, tmp_path, caplog, layout, files):
    path, _ = _renamed_pair(tmp_path, layout, files)
    engine = eeglab_matlab_engine
    engine.workspace["pair_folder"] = str(tmp_path)
    previous, previous_path = engine.pwd(), engine.path()
    engine.cd(str(tmp_path), nargout=0)
    try:
        # MATLAB's fopen can find EEGLAB's bundled original even outside the test folder.
        if files == "renamed" and (original := engine.which("eeglab_data.fdt")):
            engine.rmpath(str(Path(original).parent), nargout=0)
            assert not engine.which("eeglab_data.fdt")
        modes = ["info", "all", 10] if layout == "struct" else ["all", 10]
        for mode in modes:
            engine.workspace["pair_mode"] = float(mode) if isinstance(mode, int) else mode
            call = "ML = pop_loadset('filename','subject2.set','filepath',pair_folder,'loadmode',pair_mode);"
            if layout == "struct" and files == "original" and mode != "info":
                error = engine.evalc(f"try, {call} catch err, disp(err.message); end")
                assert "subject2.fdt not found" in error
                with pytest.raises(FileNotFoundError, match=r"subject2\.fdt"):
                    pop_loadset(path, loadmode=mode)
                continue
            output = engine.evalc(call)
            caplog.clear()
            eeg = pop_loadset(path, loadmode=mode)
            assert caplog.messages.count(_RENAME_WARNING) == output.count(_RENAME_WARNING)
            for field in ("datfile", "saved"):
                assert eeg[field] == engine.eval(f"ML.{field}", nargout=1)
            np.testing.assert_array_equal(eeg["data"], np.asarray(engine.eval("ML.data", nargout=1)))
    finally:
        engine.cd(previous, nargout=0)
        engine.path(previous_path, nargout=0)
