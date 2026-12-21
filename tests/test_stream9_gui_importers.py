"""Offscreen GUI regression checks for the Stream 9 import flows."""

import os
import importlib

import numpy as np

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest

pytest.importorskip('PySide6')
from PySide6 import QtCore, QtGui, QtWidgets

from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.eeglab_menu import eeglab_menus
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace
from tests.fixtures import questdlg2_text
from tests.test_pop_loadset import _singleton_eeg
from tests.test_cnt_eeglab_tests import _write_cnt
from tests.test_egi_raw_eeglab_tests import _write_egi_raw
from tests.test_legacy_signal_io_eeglab_tests import _write_neuroscan_eeg
from tests.test_pop_loadbv import _write_binary_brainvision
from tests.test_bids_load_frombids_helpers import EDF_SRATE, _write_edf_bids_dataset

pytestmark = [pytest.mark.gui, pytest.mark.modal_dialogs]


@pytest.fixture
def app():
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def dialog_deadline(app):
    timed_out = []
    timer = QtCore.QTimer()

    def abort():
        timed_out.append(True)
        for widget in app.topLevelWidgets():
            if isinstance(widget, QtWidgets.QDialog):
                widget.reject()

    timer.timeout.connect(abort)
    timer.start(5000)
    yield
    timer.stop()
    assert not timed_out, 'Qt test exceeded its five-second dialog deadline'


def test_f18_mff_picker_selects_directory(app, tmp_path, monkeypatch):
    folder = tmp_path / 'recording.mff'
    folder.mkdir()
    calls = []

    def choose_directory(parent, title, directory, **kwargs):
        calls.append((title, kwargs))
        return str(folder)

    monkeypatch.setattr(QtWidgets.QFileDialog, 'getExistingDirectory', choose_directory)
    dispatcher = MenuActionDispatcher(EEGPrepSession(), native_file_dialogs=False)
    assert dispatcher._open_import_filename('pop_mffimport', None) == str(folder)
    assert calls[0][1]['options'] & QtWidgets.QFileDialog.Option.ShowDirsOnly


@pytest.mark.parametrize(
    'name,kwargs,required',
    [
        (
            'pop_importdata',
            {},
            {
                'data',
                'dataformat',
                'setname',
                'srate',
                'pnts',
                'xmin',
                'nbchan',
                'ref',
                'subject',
                'condition',
                'session',
                'group',
                'chanlocs',
                'icaweights',
                'icasphere',
            },
        ),
        pytest.param(
            'pop_biosig',
            {'filename': 'recording.edf'},
            {
                'channels',
                'blockrange',
                'ref',
                'bdfeventmode',
                'importevent',
                'importannot',
                'uncalibrated',
                'blockepoch',
            },
        ),
        ('pop_mneio', {}, {'filename', 'file', 'folder'}),
        ('pop_loadbv', {'path': 'unused.vhdr'}, {'chans', 'srange'}),
        ('pop_loadcnt', {'filename': 'unused.cnt'}, {'dataformat', 't1', 'lddur', 'keystroke'}),
        ('pop_importerplab', {'EEG': 'continuous'}, {'file1', 'file2', 'ncbins'}),
        (
            'pop_importevent',
            {'EEG': 'continuous'},
            {'event', 'indices', 'append', 'fields', 'skipline', 'timeunit', 'align', 'optimalign'},
        ),
        (
            'pop_importepoch',
            {'EEG': 'epoched'},
            {
                'filename',
                'fieldlist',
                'latencyfields',
                'durationfields',
                'typefield',
                'timeunit',
                'headerlines',
                'clearevents',
            },
        ),
        (
            'pop_chanevent',
            {'EEG': 'continuous'},
            {'chan', 'oper', 'edge', 'edgelen', 'duration', 'delchan', 'delevent', 'nbtype'},
        ),
    ],
)
def test_f10_import_dialogs_cancel_without_reading_or_mutating(app, tmp_path, name, kwargs, required):

    arguments = dict(kwargs)
    if name == 'pop_biosig':
        # as pop_biosig.m, the function reads the header of the file to show its time span in the dialog
        pytest.importorskip('biosig')
        arguments['filename'] = str(_write_edf_bids_dataset(tmp_path))
    if 'EEG' in arguments:
        shape = (2, 10, 2) if arguments['EEG'] == 'epoched' else (2, 10)
        arguments['EEG'] = _singleton_eeg(np.zeros(shape))
    found = []

    def cancel():
        dialog = app.activeModalWidget()
        if dialog is not None:
            found.append({widget.objectName() for widget in dialog.findChildren(QtWidgets.QWidget)})
            dialog.reject()

    timer = QtCore.QTimer()
    timer.timeout.connect(cancel)
    timer.start(10)
    package = 'eegprep.plugins.neuroscanio' if name in {'pop_loadcnt', 'pop_loadeeg'} else 'eegprep.functions.popfunc'
    try:
        function = getattr(importlib.import_module(f'{package}.{name}'), name)
        out, command = function(**arguments, gui=True, return_com=True)
    finally:
        timer.stop()
    assert found and required <= found[0]
    assert command == ''
    if 'EEG' in arguments:
        np.testing.assert_array_equal(out['data'], arguments['EEG']['data'])


@pytest.mark.parametrize(
    'action,shape,values,expected',
    [
        ('pop_mneio', None, {}, 'pop_mneio'),
        ('pop_readegi', None, {'datachunks': '2:4'}, 'pop_readegi'),
        ('pop_importdata', None, {'srate': '128', 'nbchan': '2', 'setname': 'imported'}, 'pop_importdata'),
        (
            'pop_importevent',
            (2, 100),
            {'fields': 'type latency', 'skipline': '1', 'timeunit': '1', 'align': 'NaN'},
            'pop_importevent',
        ),
        ('pop_importepoch', (2, 100, 2), {'fieldlist': 'response', 'headerlines': '1'}, 'pop_importepoch'),
        ('pop_chanevent', (2, 100), {'chan': '2', 'delchan': False}, 'pop_chanevent'),
    ],
)
def test_f10_accept_menu_import_updates_shared_session(app, tmp_path, action, shape, values, expected):

    path = tmp_path / 'input.txt'
    if action == 'pop_mneio':
        pytest.importorskip('mne')
        values = {'filename': str(_write_edf_bids_dataset(tmp_path))}
    elif action == 'pop_readegi':
        path = tmp_path / 'recording.RAW'
        _write_egi_raw(path, 5, np.arange(40).reshape(2, 2, 10))
    elif action == 'pop_importdata':
        np.savetxt(path, np.arange(40).reshape(2, 20))
        values = dict(values, data=str(path))
    elif action == 'pop_importevent':
        path.write_text('type latency\nstim 0.25\n')
        values = dict(values, event=str(path))
    elif action == 'pop_importepoch':
        path.write_text('response\nleft\nright\n')
        values = dict(values, filename=str(path))
    session = EEGPrepSession()
    bridge = EEGPrepConsoleWorkspace(session)
    if shape:
        data = np.zeros(shape)
        data[1, 10:20] = 2
        session.store_current(_singleton_eeg(data), new=True)
    seen = []

    def accept():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        seen.append(dialog.objectName())
        if action == 'pop_readegi' and isinstance(dialog, QtWidgets.QFileDialog):
            # selectFile() leaves the name box alone once it has keyboard focus,
            # and accept() then returns without closing the dialog.
            dialog.findChild(QtWidgets.QLineEdit, 'fileNameEdit').setText(str(path))
        if dialog.objectName() == action:
            for tag, value in values.items():
                widget = dialog.findChild(QtWidgets.QWidget, tag)
                if isinstance(widget, QtWidgets.QCheckBox):
                    widget.setChecked(value)
                else:
                    widget.setText(value)
        dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(accept)
    timer.start(10)
    try:
        MenuActionDispatcher(session, native_file_dialogs=False).dispatch(action)
    finally:
        timer.stop()
    assert bridge.namespace['EEG'] is session.EEG
    assert bridge.namespace['LASTCOM'] == session.LASTCOM
    assert action in seen
    assert expected in '\n'.join(session.ALLCOM)
    assert session.EEG is session.ALLEEG[session.CURRENTSET[0] - 1]
    if action == 'pop_mneio':
        assert session.EEG['srate'] == EDF_SRATE
    elif action == 'pop_readegi':
        np.testing.assert_array_equal(session.EEG['data'], np.arange(40).reshape(2, 2, 10)[:, :, 1:4])
    elif action == 'pop_importdata':
        assert session.EEG['srate'] == 128
        assert session.EEG['setname'] == 'imported'
    elif action == 'pop_importevent':
        assert session.EEG['event'][0]['latency'] == 26
    elif action == 'pop_importepoch':
        assert len(session.EEG['event']) == 2
    else:
        assert [event['latency'] for event in session.EEG['event']] == [10]
    command = next(command for command in session.ALLCOM if expected + '(' in command)
    bridge.execute_history_command(command)
    assert bridge.namespace['EEG'] is session.EEG
    bridge.close()


def test_importevent_invalid_fields_keep_dialog_open_for_correction(app, tmp_path):
    path = tmp_path / 'tutorial_eventtable.txt'
    path.write_text('Latency Type Position\n0.25 square 1\n0.5 rt 2\n0.75 square 1\n')
    session = EEGPrepSession()
    session.store_current(_singleton_eeg(np.zeros((2, 100))), new=True)
    before = list(session.ALLCOM)
    reopened = []

    def interact():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        if dialog.objectName() == 'questdlg2':
            dialog.accept()
            return
        fields = dialog.findChild(QtWidgets.QLineEdit, 'fields')
        if not fields.text():
            dialog.findChild(QtWidgets.QLineEdit, 'event').setText(str(path))
            dialog.findChild(QtWidgets.QLineEdit, 'skipline').setText('1')
            dialog.findChild(QtWidgets.QLineEdit, 'align').setText('NaN')
            fields.setText('Latency Type Position')
        elif fields.text() == 'Latency Type Position':
            reopened.append(
                (
                    dialog.findChild(QtWidgets.QLineEdit, 'event').text(),
                    dialog.findChild(QtWidgets.QLineEdit, 'skipline').text(),
                )
            )
            assert session.ALLCOM == before
            fields.setText('latency type position')
        dialog.findChild(QtWidgets.QPushButton, 'ok').click()

    timer = QtCore.QTimer()
    timer.timeout.connect(interact)
    timer.start(10)
    try:
        MenuActionDispatcher(session, native_file_dialogs=False).dispatch('pop_importevent')
    finally:
        timer.stop()
    assert reopened and reopened[0] == (str(path), '1')
    assert [event['type'] for event in session.EEG['event']] == ['square', 'rt', 'square']
    assert [event['latency'] for event in session.EEG['event']] == [26, 51, 76]
    assert sum('pop_importevent(' in command for command in session.ALLCOM) == 1


def test_f31_cancel_erplab_dialog_preserves_session(app):
    session = EEGPrepSession()
    session.store_current(_singleton_eeg(np.zeros((2, 20))), new=True)
    before = list(session.ALLCOM)
    seen = []

    def cancel():
        dialog = app.activeModalWidget()
        if dialog is not None:
            seen.append(dialog.objectName())
            dialog.reject()

    timer = QtCore.QTimer()
    timer.timeout.connect(cancel)
    timer.start(10)
    try:
        MenuActionDispatcher(session, native_file_dialogs=False).dispatch('pop_importerplab')
    finally:
        timer.stop()
    assert seen == ['pop_importerplab']
    assert session.ALLCOM == before
    assert session.CURRENTSET == [1]


def test_f23_cnt_menu_uses_native_reader_and_history(app, tmp_path, monkeypatch):

    path = tmp_path / 'recording.cnt'
    _write_cnt(path, np.arange(40).reshape(2, 20), dataformat='int16', rate=100)
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(path), ''))
    session = EEGPrepSession()
    seen = []

    def accept():
        dialog = app.activeModalWidget()
        if dialog is not None:
            seen.append(dialog.objectName())
            if dialog.objectName() == 'pop_loadcnt':
                dialog.findChild(QtWidgets.QLineEdit, 't1').setText('0.02')
                dialog.findChild(QtWidgets.QLineEdit, 'lddur').setText('0.05')
            dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(accept)
    timer.start(10)
    try:
        MenuActionDispatcher(session, native_file_dialogs=False).dispatch('pop_loadcnt')
    finally:
        timer.stop()
    assert 'pop_loadcnt' in seen
    assert session.EEG['data'].shape == (2, 5)
    assert 'pop_loadcnt(' in '\n'.join(session.ALLCOM)
    command = next(command for command in session.ALLCOM if 'pop_loadcnt(' in command)
    assert "'t1', 0.02" in command
    assert "'lddur', 0.05" in command
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.execute_history_command(command)
    assert session.EEG['data'].shape == (2, 5)


def test_f32_import_picker_leaves_initial_directory_to_qt(app, monkeypatch):
    directories = []

    def cancel(parent, title, directory, filters, **kwargs):
        directories.append(directory)
        return '', ''

    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', cancel)
    dispatcher = MenuActionDispatcher(EEGPrepSession(), native_file_dialogs=False)
    assert dispatcher._open_import_filename('pop_importdata', None) == ''
    assert directories == ['']


def test_f8_import_menu_keeps_pinned_labels_and_order():
    menus = eeglab_menus(all_menus=True)
    file_menu = next(item for item in menus if item.label == 'File')
    imported = next(item for item in file_menu.children if item.label == 'Import data')
    native = imported.children[0]
    labels = [item.label for item in native.children if item.action]
    assert labels[:3] == [
        'From ASCII/float file or array',
        'From Biosemi BDF file (BIOSIG toolbox)',
        'From EDF/EDF+/GDF files (BIOSIG toolbox)',
    ]
    actions = [item.action for item in native.children]
    assert actions.index('pop_loadbv') < actions.index('pop_mffimport') < actions.index('pop_loadcnt')
    assert actions.index('pop_readegi') + 1 == actions.index('pop_loadcnt')
    assert actions.index('pop_loadcnt') + 1 == actions.index('pop_loadeeg')
    cnt_item = next(item for item in native.children if item.action == 'pop_loadcnt')
    assert cnt_item.separator is True
    assert [item.label for item in imported.children if item.action == 'pop_mneio'] == ['Using the MNE-IO interface']
    assert [item.label for item in imported.children if item.action == 'pop_biosig'] == ['Using the BIOSIG interface']
    import_event = next(item for item in file_menu.children if item.label == 'Import event info')
    assert import_event.children[0].label == 'From array or ASCII file'


def test_biosig_menu_checks_installation_before_opening_a_file_dialog(app, monkeypatch):
    prompt = []
    monkeypatch.setattr(
        'eegprep.functions.adminfunc.plugin_menu.ensure_reader_installed', lambda module, parent: prompt.append(module)
    )
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: pytest.fail('opened a file'))
    session = EEGPrepSession()
    MenuActionDispatcher(session, native_file_dialogs=False).dispatch('pop_biosig')
    assert prompt == ['biosig']
    assert session.CURRENTSET == []


def test_native_readers_are_available_without_plugins():
    file_menu = next(item for item in eeglab_menus(all_menus=True, include_plugins=False) if item.label == "File")
    imported = next(item for item in file_menu.children if item.label == "Import data")
    actions = [item.action for item in imported.children[0].children]
    assert {"pop_readegi", "pop_loadbv", "pop_mffimport", "pop_loadbva"} <= set(actions)
    assert {"pop_loadcnt", "pop_loadeeg"}.isdisjoint(actions)
    assert "pop_fileio" not in [item.action for item in imported.children]


@pytest.mark.parametrize('action', ['pop_importpres', 'pop_importerplab'])
def test_f10_presentation_and_erplab_menu_options(app, tmp_path, monkeypatch, action):
    event_file = tmp_path / 'events.log'
    event_file.write_text('Export\n\nEvent Type\tCode\tTime\tDuration\nPicture\t11\t100\t20\n')
    bins_file = tmp_path / 'bins.txt'
    bins_file.write_text('b1 = (1) label Target\n')
    if action == 'pop_importerplab':
        event_file.write_text('11 "Target" 1\n')
    monkeypatch.setattr(QtWidgets.QFileDialog, 'getOpenFileName', lambda *args, **kwargs: (str(event_file), ''))
    session = EEGPrepSession()
    eeg = _singleton_eeg(np.zeros((2, 100)))
    if action == 'pop_importerplab':
        eeg['event'] = [{'type': 11, 'latency': 2}]
    session.store_current(eeg, new=True)
    bridge = EEGPrepConsoleWorkspace(session)
    seen = []

    def accept():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        seen.append(dialog.objectName())
        if dialog.objectName() == 'pop_importerplab':
            dialog.findChild(QtWidgets.QLineEdit, 'file1').setText(str(event_file))
            dialog.findChild(QtWidgets.QLineEdit, 'file2').setText(str(bins_file))
            dialog.findChild(QtWidgets.QCheckBox, 'ncbins').setChecked(True)
        if dialog.objectName() == 'pop_importpres':
            dialog.findChild(QtWidgets.QListWidget, 'durfield').setCurrentRow(4)
        dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(accept)
    timer.start(10)
    try:
        MenuActionDispatcher(session, native_file_dialogs=False).dispatch(action)
    finally:
        timer.stop()
    assert action in seen
    assert bridge.namespace['EEG'] is session.EEG
    assert action in bridge.namespace['LASTCOM']
    event = session.EEG['event'][0]
    if action == 'pop_importpres':
        assert event['type'] == 'Picture'
        assert event['latency'] == 2
        assert event['duration'] == pytest.approx(0.2)
    else:
        assert event['newtype'] == 'Target'
        assert event['Target'] == 1
        assert event['latency'] == 2
    command = next(command for command in session.ALLCOM if action + '(' in command)
    bridge.execute_history_command(command)
    assert session.EEG['event'][0]['latency'] == 2


def test_f21_supplied_ascii_format_survives_options_dialog(app, tmp_path):
    path = tmp_path / 'input.txt'
    data = np.arange(12).reshape(2, 6)
    np.savetxt(path, data)
    module = importlib.import_module('eegprep.functions.popfunc.pop_importdata')
    selections = []

    def accept():
        dialog = app.activeModalWidget()
        if dialog is not None:
            selections.append(dialog.findChild(QtWidgets.QComboBox, 'dataformat').currentText())
            dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(accept)
    timer.start(10)
    try:
        eeg = module.pop_importdata(data=str(path), dataformat='ascii', gui=True)
    finally:
        timer.stop()
    assert selections == ['ASCII text file']
    np.testing.assert_array_equal(eeg['data'], data)


@pytest.mark.parametrize("fixed_gap", [None, 0, 11])
def test_weighted_qt_field_height_and_column_gaps(app, fixed_gap):
    from dataclasses import replace

    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_importdata import pop_importdata_dialog_spec

    spec = replace(pop_importdata_dialog_spec(), layout="qt", weighted_columns=True)
    if fixed_gap is not None:
        spec = replace(spec, column_spacing=fixed_gap)
    _, dialog, widgets = QtDialogRenderer().build_dialog(spec)
    dialog.show()
    try:
        field = widgets["srate"]
        label = next(w for w in dialog.findChildren(QtWidgets.QLabel) if w.text() == "Subject code")
        for width in (1053, 1380):
            dialog.resize(width, dialog.height())
            app.processEvents()
            assert field.height() >= field.fontMetrics().height() + 6
            row = field.parentWidget()
            # EEGLAB's default horizontal spacing is 0.02 * 5 / 4 columns.
            # Its coordinate formula leaves 1.5 times this space between controls.
            gap_share = 1.5 * 0.02 * 5 / 4
            expected = fixed_gap if fixed_gap is not None else row.width() * gap_share / (1 - gap_share)
            actual = label.x() - field.x() - field.width()
            assert actual == pytest.approx(expected, abs=1)
        initial_height = field.height()
        field.setStyleSheet("font-size: 24px")
        QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.LayoutRequest)
        app.processEvents()
        assert field.height() > initial_height
    finally:
        dialog.close()


def test_pop_importdata_enter_comments_button_opens_pop_comments(app, tmp_path):
    path = tmp_path / 'input.txt'
    np.savetxt(path, np.arange(12).reshape(2, 6))
    module = importlib.import_module('eegprep.functions.popfunc.pop_importdata')
    titles = []

    def step():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        titles.append(dialog.windowTitle())
        if dialog.windowTitle() == 'Read/Enter text -- pop_comments()':
            dialog.findChild(QtWidgets.QTextEdit, 'comments').setPlainText('line one\nline two')
            dialog.accept()
        elif len(titles) == 1:
            QtCore.QTimer.singleShot(0, dialog.findChild(QtWidgets.QPushButton, 'comments').click)
        else:
            dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(step)
    timer.start(10)
    try:
        eeg, com = module.pop_importdata(data=str(path), dataformat='ascii', gui=True, return_com=True)
    finally:
        timer.stop()
    assert 'Read/Enter text -- pop_comments()' in titles
    assert eeg['comments'] == 'line one\nline two'
    # Multi-line comments go into history as a cell of lines, on one line that replays.
    assert '\n' not in com
    assert "'comments', {'line one' 'line two'}" in com
    replayed = module.pop_importdata(data=str(path), dataformat='ascii', comments=['line one', 'line two'])
    assert replayed['comments'] == 'line one\nline two'


@pytest.mark.parametrize('name', ['pop_loadbv', 'pop_loadeeg', 'pop_readegi', 'pop_biosig'])
def test_f10_reader_options_apply_selection_and_replay(app, tmp_path, name):
    data = np.arange(40).reshape(2, 20) + 1
    if name == 'pop_loadbv':
        path = _write_binary_brainvision(tmp_path, 'recording', data)
        fields = {'chans': '2', 'srange': '2 5'}
        expected_shape = (1, 4)
    elif name == 'pop_loadeeg':
        path = tmp_path / 'recording.eeg'
        _write_neuroscan_eeg(path)
        fields = {'channels': '2', 'trials': '2'}
        expected_shape = (1, 3)
    elif name == 'pop_readegi':
        path = tmp_path / 'recording.raw'
        _write_egi_raw(path, 5, data.reshape(2, 2, 10))
        fields = {'datachunks': '2:5'}
        expected_shape = (2, 2)
    else:
        pytest.importorskip('biosig')
        path = _write_edf_bids_dataset(tmp_path)
        fields = {'channels': '2', 'blockrange': '0 1', 'importannot': False}
        expected_shape = (1, EDF_SRATE)

    def accept():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        for tag, value in fields.items():
            widget = dialog.findChild(QtWidgets.QWidget, tag)
            if isinstance(value, bool):
                widget.setChecked(value)
            else:
                widget.setText(value)
        dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(accept)
    timer.start(10)
    package = 'eegprep.plugins.neuroscanio' if name in {'pop_loadcnt', 'pop_loadeeg'} else 'eegprep.functions.popfunc'
    try:
        function = getattr(importlib.import_module(f'{package}.{name}'), name)
        eeg, command = function(path, gui=True, return_com=True)
    finally:
        timer.stop()
    assert eeg['data'].shape[:2] == expected_shape
    if name == 'pop_readegi':
        np.testing.assert_array_equal(eeg['data'], data.reshape(2, 2, 10)[:, :, 1:5])
    if name == 'pop_loadeeg':
        assert [(event['type'], event['latency']) for event in eeg['event']] == [('TLE', 1)]
    session = EEGPrepSession()
    session.store_current(eeg, new=True, command=command)
    bridge = EEGPrepConsoleWorkspace(session)
    bridge.execute_history_command(command)
    np.testing.assert_array_equal(session.EEG['data'], eeg['data'])
    bridge.close()


def test_f10_presentation_cancel_preserves_dataset(app, tmp_path):
    path = tmp_path / 'events.log'
    path.write_text('Export\n\nEvent Type\tCode\tTime\nPicture\t11\t100\n')
    eeg = _singleton_eeg(np.zeros((2, 100)))
    module = importlib.import_module('eegprep.functions.popfunc.pop_importpres')
    timer = QtCore.QTimer()
    timer.timeout.connect(lambda: app.activeModalWidget().reject() if app.activeModalWidget() else None)
    timer.start(10)
    try:
        out, command = module.pop_importpres(eeg, path, gui=True, return_com=True)
    finally:
        timer.stop()
    assert out is eeg
    assert command == ''


def test_importdata_rows_share_the_window_height_and_show_the_chanlocs_note(app):
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_importdata import pop_importdata_dialog_spec

    spec = pop_importdata_dialog_spec()
    assert any('use menu "Edit > Channel locations"' in control.string for control in spec.controls)
    _app, dialog, widgets = QtDialogRenderer().build_dialog(spec)
    dialog.show()
    app.processEvents()
    try:
        last = widgets['icasphere']
        ok = dialog.findChild(QtWidgets.QPushButton, 'ok')
        gap = ok.mapTo(dialog, ok.rect().topLeft()).y() - last.mapTo(dialog, last.rect().bottomLeft()).y()
        assert gap < dialog.height() / 8
        boxes = [widgets[tag] for tag in ('srate', 'pnts', 'xmin', 'nbchan', 'ref')]
        assert len({box.mapTo(dialog, box.rect().topLeft()).x() for box in boxes}) == 1
        tops = [widgets[tag].mapTo(dialog, widgets[tag].rect().topLeft()).y() for tag in ('setname', 'srate', 'pnts')]
        assert tops[1] - tops[0] > 1.8 * (tops[2] - tops[1])
    finally:
        dialog.close()


def test_importepoch_edit_boxes_share_one_left_edge(app):
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_importepoch import pop_importepoch_dialog_spec

    _app, dialog, widgets = QtDialogRenderer().build_dialog(pop_importepoch_dialog_spec({'event': []}))
    dialog.show()
    app.processEvents()
    try:
        tags = ('filename', 'fieldlist', 'latencyfields', 'durationfields', 'typefield', 'timeunit', 'headerlines')
        lefts = {widgets[tag].mapTo(dialog, widgets[tag].rect().topLeft()).x() for tag in (*tags, 'clearevents')}
        assert max(lefts) - min(lefts) <= 2
        # supergui.m leaves a text more than three times wider than its cell in the default figure out of the
        # figure width. Qt's fallback glyphs do that to the longest label on a machine without fonts, where
        # Qt resolves a font size of 0. With fonts, every label is as wide as its text.
        if QtGui.QFontInfo(dialog.font()).pixelSize() > 0:
            for label in dialog.findChildren(QtWidgets.QLabel):
                assert label.width() >= label.sizeHint().width(), label.text()
    finally:
        dialog.close()


def test_chanevent_transition_other_than_leading_clears_the_duration(app):
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_chanevent import pop_chanevent_dialog_spec

    _, dialog, widgets = QtDialogRenderer().build_dialog(pop_chanevent_dialog_spec())
    try:
        widgets['duration'].setChecked(True)
        widgets['edge'].setCurrentRow(1)
        # pop_chanevent.m cb_list: both controls tagged 'dur' are disabled and set to 0
        assert not widgets['duration'].isChecked()
        assert not widgets['duration'].isEnabled()
        assert not widgets['duration_label'].isEnabled()
        widgets['edge'].setCurrentRow(0)
        assert widgets['duration'].isEnabled()
        assert widgets['duration_label'].isEnabled()
    finally:
        dialog.close()


def test_importevent_numeric_edits_are_centered(app):
    from eegprep.functions.guifunc.qt import QtDialogRenderer
    from eegprep.functions.popfunc.pop_importevent import pop_importevent_dialog_spec

    _, dialog, widgets = QtDialogRenderer().build_dialog(pop_importevent_dialog_spec({'event': []}))
    try:
        for tag in ('indices', 'skipline', 'timeunit', 'align'):
            assert widgets[tag].alignment() & QtCore.Qt.AlignmentFlag.AlignHCenter
        assert not widgets['event'].alignment() & QtCore.Qt.AlignmentFlag.AlignHCenter
    finally:
        dialog.close()


@pytest.mark.parametrize('source', ['aa', 'np.zeros((10, 1000))'])
@pytest.mark.parametrize('format_index', [0, 5], ids=['array', 'auto'])
def test_import_console_array_from_menu_and_replay(app, source, format_index):
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.namespace['aa'] = np.arange(10000).reshape(10, 1000)
    expected = workspace.namespace['aa'] if source == 'aa' else np.zeros((10, 1000))
    labels = []

    def submit():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        if dialog.objectName() == 'pop_importdata':
            selector = dialog.findChild(QtWidgets.QComboBox, 'dataformat')
            labels.append(selector.itemText(0))
            selector.setCurrentIndex(format_index)
            dialog.findChild(QtWidgets.QLineEdit, 'data').setText(source)
        dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(submit)
    timer.start(10)
    try:
        MenuActionDispatcher(session).dispatch('pop_importdata')
        np.testing.assert_array_equal(workspace.namespace['EEG']['data'], expected)
        assert workspace.namespace['CURRENTSET'] == 1
        assert labels == ['Python array']
        command = next(cmd for cmd in session.ALLCOM if 'pop_importdata(' in cmd)
        assert source in command
        workspace.execute_history_command(command)
        np.testing.assert_array_equal(session.EEG['data'], expected)
    finally:
        timer.stop()
        workspace.close()


@pytest.mark.parametrize(
    'source,fields,expected_types',
    [
        ('aa', 'type latency', ['stim', 'rt']),
        ('np.array([[1, 0.25], [2, 0.5]])', 'type latency', [1.0, 2.0]),
        ("[{'type': 'stim', 'latency': 0.25}, {'type': 'rt', 'latency': 0.5}]", '', ['stim', 'rt']),
    ],
)
def test_import_console_event_array_from_menu_and_replay(app, source, fields, expected_types):
    session = EEGPrepSession()
    session.store_current(_singleton_eeg(np.zeros((2, 100))), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.namespace['aa'] = [['stim', 0.25], ['rt', 0.5]]

    errors = []

    def submit():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        if dialog.objectName() == 'questdlg2':
            errors.append(questdlg2_text(dialog))
            dialog.accept()
            return
        if errors:
            dialog.reject()
            return
        if dialog.objectName() == 'pop_importevent':
            dialog.findChild(QtWidgets.QLineEdit, 'event').setText(source)
            dialog.findChild(QtWidgets.QLineEdit, 'fields').setText(fields)
            dialog.findChild(QtWidgets.QLineEdit, 'align').setText('NaN')
            dialog.findChild(QtWidgets.QPushButton, 'ok').click()
            return
        dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(submit)
    timer.start(10)
    try:
        MenuActionDispatcher(session).dispatch('pop_importevent')
        assert not errors, errors
        events = workspace.namespace['EEG']['event']
        assert [event['type'] for event in events] == expected_types
        assert [event['latency'] for event in events] == [26, 51]
        command = next(cmd for cmd in session.ALLCOM if 'pop_importevent(' in cmd)
        assert source in command
        workspace.execute_history_command(command)
        assert [event['type'] for event in session.EEG['event']] == expected_types
        assert [event['latency'] for event in session.EEG['event']] == [26, 51]
    finally:
        timer.stop()
        workspace.close()


def test_importevent_menu_prefers_existing_file_over_console_variable(app, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / 'aa').write_text('file_stim 0.25\nfile_rt 0.5\n')
    session = EEGPrepSession()
    session.store_current(_singleton_eeg(np.zeros((2, 100))), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.namespace['aa'] = [['array_stim', 0.75]]

    def submit():
        dialog = app.activeModalWidget()
        if dialog is None:
            return
        if dialog.objectName() == 'pop_importevent':
            dialog.findChild(QtWidgets.QLineEdit, 'event').setText('aa')
            dialog.findChild(QtWidgets.QLineEdit, 'fields').setText('type latency')
            dialog.findChild(QtWidgets.QLineEdit, 'align').setText('NaN')
            dialog.findChild(QtWidgets.QPushButton, 'ok').click()
            return
        dialog.accept()

    timer = QtCore.QTimer()
    timer.timeout.connect(submit)
    timer.start(10)
    try:
        MenuActionDispatcher(session).dispatch('pop_importevent')
        assert [event['type'] for event in session.EEG['event']] == ['file_stim', 'file_rt']
        command = next(cmd for cmd in session.ALLCOM if 'pop_importevent(' in cmd)
        assert "'event', 'aa'" in command
    finally:
        timer.stop()
        workspace.close()
