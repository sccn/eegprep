"""Common test fixtures for eegprep tests.

This module provides common test fixtures and utilities that can be reused
across different test modules.
"""

import asyncio
from contextlib import contextmanager
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest

import numpy as np

try:
    from PySide6.QtWidgets import QLabel, QPushButton
except ImportError:
    QLabel = None
    QPushButton = None

from eegprep.functions.adminfunc.eeglabcompat import MATLAB_OPTIONS_ENV
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.plugins.ICLabel import iclabel_net_onnx


SAMPLE_DATASET_PATH = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set"
SAMPLE_ICA_DATASET_PATH = SAMPLE_DATASET_PATH.parent / "eeglab_data_with_ica_tmp.set"

DROPPED_NULL_RECONSTRUCTION_GAP = 0.5


def drive_file_dialog(qt_dialogs, monkeypatch, menu_actions, *paths):
    """Record chooser arguments and select each path in the real Qt dialog, or cancel for None."""
    qt = qt_dialogs.qt
    app = qt.QtWidgets.QApplication.instance() or qt.QtWidgets.QApplication([])
    choose_path = menu_actions.choose_path
    answers = iter(paths)
    calls = []

    def choose(widgets, parent, caption, directory, name_filter, *, mode="open", native_file_dialogs=None):
        calls.append((caption, directory, name_filter, mode, native_file_dialogs))
        assert native_file_dialogs is False
        path = next(answers)

        def respond():
            dialog = app.activeModalWidget()
            if path is None:
                dialog.reject()
                return
            dialog.findChild(widgets.QLineEdit, "fileNameEdit").setText(str(path))
            dialog.accept()

        # PySide6 6.11.0 crashes on macOS if a zero-delay callback waits when the dialog is built.
        qt.QtCore.QTimer.singleShot(10, respond)
        return choose_path(
            widgets, parent, caption, directory, name_filter, mode=mode, native_file_dialogs=native_file_dialogs
        )

    monkeypatch.setattr(menu_actions, "choose_path", choose)
    return calls


def matlab_has_display() -> bool:
    """Return whether MATLAB startup options allow visible figure windows."""
    options = os.environ.get(MATLAB_OPTIONS_ENV, "").strip()
    return frozenset({"-nodisplay", "-noFigureWindows"}).isdisjoint(shlex.split(options))


def matlab_engine_available():
    """Check if MATLAB engine is available for Python.

    Returns:
        bool: True if matlab.engine can be imported and started, False otherwise.
    """
    # Check if MATLAB tests should be skipped via environment variable
    if os.environ.get('EEGPREP_SKIP_MATLAB', '0') == '1':
        return False

    try:
        return importlib.util.find_spec("matlab.engine") is not None
    except (ImportError, ValueError):
        return False


def skip_without_matlab(test_func):
    """Decorator to skip tests that require MATLAB engine.

    Usage:
        @skip_without_matlab
        def test_matlab_function(self):
            # Test code that requires MATLAB
            pass
    """
    return unittest.skipUnless(matlab_engine_available(), "MATLAB engine not available or skipped")(test_func)


def create_test_eeg(n_channels=32, n_samples=1000, srate=250.0, n_trials=1):
    """Create a synthetic EEG structure for testing.

    Args:
        n_channels (int): Number of EEG channels. Default is 32.
        n_samples (int): Number of time samples. Default is 1000.
        srate (float): Sampling rate in Hz. Default is 250.0.
        n_trials (int): Number of trials/epochs. Default is 1.

    Returns:
        dict: EEG structure with synthetic data and metadata.
    """
    data = np.random.randn(n_channels, n_samples, n_trials) * 0.5
    if n_trials == 1:
        data = data.squeeze(axis=2)  # Remove trial dimension for continuous data

    events = []
    epochs = []
    if n_trials > 1:
        for i in range(n_trials):
            events.append(
                {
                    'type': 'epoch',
                    'latency': i * n_samples + 1,  # 1-based indexing for EEGLAB
                    'duration': 0,
                    'urevent': i + 1,
                }
            )
            epochs.append({'event': [i], 'eventtype': ['epoch'], 'eventlatency': [0], 'eventduration': [0]})

    chanlocs = []
    for i in range(n_channels):
        chanlocs.append(
            {
                'labels': f'Ch{i + 1}',
                'type': 'EEG',
                'theta': i * (360 / n_channels),
                'radius': 0.5,
                'X': 0.5 * np.cos(np.radians(i * (360 / n_channels))),
                'Y': 0.5 * np.sin(np.radians(i * (360 / n_channels))),
                'Z': 0.0,
                'sph_theta': i * (360 / n_channels),
                'sph_phi': 0.0,
                'sph_radius': 1.0,
                'urchan': i + 1,
                'ref': '',
            }
        )

    eeg = {
        'data': data,
        'srate': srate,
        'pnts': n_samples,
        'nbchan': n_channels,
        'trials': n_trials,
        'xmin': 0.0,
        'xmax': (n_samples - 1) / srate,
        'times': np.arange(n_samples) / srate,
        'event': events,
        'ref': 'unknown',
        'setname': 'test_dataset',
        'filename': '',
        'filepath': '',
        'subject': '',
        'group': '',
        'condition': '',
        'session': '',
        'comments': '',
        'icaact': None,
        'icawinv': None,
        'icasphere': None,
        'icaweights': None,
        'icachansind': None,
        'chanlocs': chanlocs,
        'urchanlocs': [],
        'chaninfo': {'filename': '', 'plotrad': [], 'shrink': [], 'nosedir': '+X', 'nodatchans': []},
        'urevent': [],
        'eventdescription': {},
        'epoch': epochs,
        'epochdescription': {},
        'reject': {},
        'stats': {},
        'specdata': [],
        'specicaact': [],
        'splinefile': '',
        'icasplinefile': '',
        'dipfit': {},
        'history': '',
        'saved': 'no',
        'etc': {},
        'datfile': '',
        'run': [],
        'roi': {},
    }

    return eeg


def create_test_eeg_with_ica(n_channels=32, n_samples=1000, srate=250.0, n_components=None, n_trials=1):
    """Create a synthetic EEG structure with ICA decomposition for testing.

    Args:
        n_channels (int): Number of EEG channels. Default is 32.
        n_samples (int): Number of time samples. Default is 1000.
        srate (float): Sampling rate in Hz. Default is 250.0.
        n_components (int): Number of ICA components. Default is n_channels.
        n_trials (int): Number of trials/epochs. Default is 1.

    Returns:
        dict: EEG structure with synthetic data, ICA decomposition, and metadata.
    """
    if n_components is None:
        n_components = n_channels

    eeg = create_test_eeg(n_channels, n_samples, srate, n_trials)

    # Add ICA decomposition
    eeg['icawinv'] = np.random.randn(n_channels, n_components) * 0.5
    eeg['icaweights'] = np.linalg.pinv(eeg['icawinv'])
    eeg['icasphere'] = np.eye(n_channels)
    eeg['icachansind'] = np.arange(n_channels)

    if n_trials == 1:
        eeg['icaact'] = np.random.randn(n_components, n_samples) * 0.5
    else:
        eeg['icaact'] = np.random.randn(n_components, n_samples, n_trials) * 0.5

    # Set reference to average (often required for ICA analysis)
    eeg['ref'] = 'averef'

    # Add basic channel locations
    eeg['chanlocs'] = []
    for i in range(n_channels):
        eeg['chanlocs'].append(
            {
                'theta': i * (360 / n_channels),  # Distribute evenly around head
                'radius': 0.3,
                'X': 0.3 * np.cos(np.radians(i * (360 / n_channels))),
                'Y': 0.3 * np.sin(np.radians(i * (360 / n_channels))),
                'Z': 0.0,
                'labels': f'Ch{i + 1}',
                'type': 'EEG',
            }
        )

    return eeg


def load_sample_ica_eeg():
    """Load the bundled 32-channel sample dataset with its 32-component ICA decomposition."""
    return pop_loadset(str(SAMPLE_ICA_DATASET_PATH))


class GatedIclabelBackend:
    """Real ICLabel ONNX backend that suspends until the test releases it.

    Installed in place of ``iclabel_net_onnx._run_iclabel_net_async``, it keeps an
    ICLabel call in flight so a test can change the session before the real network
    output is returned.
    """

    def __init__(self):
        self.calls = 0
        self.release = asyncio.Event()

    async def __call__(self, image, psdmed, autocorr):
        self.calls += 1
        await self.release.wait()
        return iclabel_net_onnx.run_iclabel_net(image, psdmed, autocorr)

    async def wait_started(self, *tasks, calls=1, timeout=30.0):
        """Wait until ``calls`` ICLabel calls are suspended in this backend.

        If one of ``tasks`` finishes first, re-raise its exception, so a
        regression before the backend fails fast with the real error instead of
        hanging the test.
        """

        async def reached():
            while self.calls < calls:
                await asyncio.sleep(0)

        waiter = asyncio.ensure_future(reached())
        done, _pending = await asyncio.wait({waiter, *tasks}, timeout=timeout, return_when=asyncio.FIRST_COMPLETED)
        waiter.cancel()
        if waiter in done:
            return
        for task in done:
            task.result()
            raise AssertionError(f"{task!r} finished before {calls} ICLabel call(s) reached the backend")
        raise AssertionError(f"{calls} ICLabel call(s) did not reach the backend within {timeout} s")


def gate_iclabel_backend(monkeypatch):
    """Install and return a :class:`GatedIclabelBackend` for the current test."""
    backend = GatedIclabelBackend()
    monkeypatch.setattr(iclabel_net_onnx, "_run_iclabel_net_async", backend)
    return backend


def create_erpimage_epochs(trials=6):
    """32-point trials (six by default) at 100 Hz with 'stim' and 'rt' events and per-event fields."""
    eeg = create_test_eeg(n_channels=3, n_samples=32, srate=100.0, n_trials=trials)
    rng = np.random.default_rng(3)
    eeg["data"] = rng.normal(size=(3, 32, trials))
    eeg["xmin"], eeg["xmax"] = -0.1, 0.21
    eeg["times"] = np.linspace(eeg["xmin"] * 1000, eeg["xmax"] * 1000, eeg["pnts"])
    rt = np.resize([120.0, 60.0, 180.0, 30.0, 150.0, 90.0], trials).tolist()
    events = []
    for trial in range(trials):
        offset = trial * 32
        events.append({"type": "stim", "latency": offset + 11, "epoch": trial + 1, "code": "x", "rt": np.nan})
        events.append(
            {
                "type": "rt",
                "latency": offset + 11 + rt[trial] / 10,
                "epoch": trial + 1,
                "code": "cab"[trial % 3],
                "rt": rt[trial],
            }
        )
    eeg["event"] = events
    eeg["chanlocs"] = [
        {"labels": label, "theta": theta, "radius": 0.3} for label, theta in (("A", -40.0), ("B", 0.0), ("C", 40.0))
    ]
    return eeg


def opened_dialog_values(spec, initial_values=None):
    """Values of a dialog accepted as it opens: control defaults, then its initial values."""
    defaults = {tag: control.value for tag, control in controls_by_tag(spec).items() if control.style != "pushbutton"}
    return {**defaults, **(initial_values or {})}


def questdlg2_text(dialog) -> str:
    """Return the prompt text of a ``questdlg2`` dialog with whitespace collapsed."""
    return " ".join(" ".join(label.text() for label in dialog.findChildren(QLabel)).split())


def questdlg2_button(dialog, label: str):
    """Return the button in a ``questdlg2`` dialog matching ``label`` (case-insensitive)."""
    target = " ".join(label.split()).lower()
    for button in dialog.findChildren(QPushButton):
        if button.text().replace("&&", "&").lower() == target:
            return button
    raise AssertionError(f"questdlg2 button {label!r} not found")


def zero_bytes(source, target, start, count=None):
    """Copy source to target with zeros from start to the end or over count bytes."""
    data = source.read_bytes()
    stop = len(data) if count is None else start + count
    target.write_bytes(data[:start] + bytes(stop - start) + data[stop:])


@contextmanager
def dataset_open_in_another_process(path):
    """Hold a MATLAB v7.3 file open for writing in a second process, which marks the file before closing it."""
    code = (
        "import sys, h5py\n"
        "with h5py.File(sys.argv[1], 'r+') as file:\n"
        "    print('open', flush=True)\n"
        "    sys.stdin.readline()\n"
        "    file.attrs['edited'] = 1\n"
    )
    command = [sys.executable, "-c", code, str(path)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as writer:
        assert writer.stdout.readline().strip() == "open"
        yield
        writer.communicate("\n")
    assert writer.returncode == 0


def shared_ica_study(path):
    eeg = pop_loadset(str(path))
    datasets = []
    for i, trials in enumerate((range(1, 18), range(18, 38)), 1):
        part = pop_select(eeg, trial=list(trials))
        part.update(setname=f"c{i}", filename=f"c{i}.set", subject="S01", session=1, condition=f"c{i}")
        datasets.append(part)
    study, alleeg = pop_study(None, datasets, name="Shared ICA")
    return std_makedesign(study, alleeg, 1, variable1="condition", values1=[["c1", "c2"]]), alleeg
