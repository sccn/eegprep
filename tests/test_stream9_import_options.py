"""Numerical and options regressions for F19/F20/F21/F22."""

from types import SimpleNamespace

import numpy as np
import pytest

from eegprep import pop_chanevent, pop_importdata, pop_importepoch, pop_importevent
from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.popfunc.pop_importevent import pop_importevent_dialog_spec
from eegprep.functions.popfunc.pop_importerplab import pop_importerplab
from eegprep.functions.popfunc.pop_importpres import pop_importpres
from tests.test_pop_loadset import _singleton_eeg


@pytest.mark.parametrize('transpose', [False, True])
def test_f21_ascii_matches_matlab_import_defaults(tmp_path, transpose):
    data = np.arange(48, dtype=float).reshape(4, 12) / 7
    path = tmp_path / 'data.txt'
    np.savetxt(path, data.T if transpose else data)
    eeg, command = pop_importdata(data=path, srate=0, return_com=True)
    np.testing.assert_array_equal(eeg['data'], data.astype(np.float32))
    assert eeg['data'].dtype == np.float32
    assert eeg['srate'] == 1
    assert eeg['setname'] == ''
    assert len(eeg['chanlocs']) == 0
    assert "'srate', 1" in command


def test_f21_epoch_layout_and_imported_ica():
    data = np.arange(24).reshape(2, 12)
    eeg = pop_importdata(data=data, pnts=4, srate=100, icaweights=np.eye(2), icasphere=np.eye(2))
    np.testing.assert_array_equal(eeg['data'][:, :, 1], data[:, 4:8])
    np.testing.assert_array_equal(eeg['icaweights'], np.eye(2))


def test_f19_capitalized_event_headers_require_explicit_fields(tmp_path):
    path = tmp_path / 'events.txt'
    path.write_text('Type Latency\nstim 0.5\n')
    eeg = _singleton_eeg(np.zeros((2, 100)))
    with pytest.raises(ValueError, match=r'pop_importevent.*lowercase.*fields'):
        pop_importevent(eeg, event=path, append='no')
    out = pop_importevent(eeg, event=path, fields=['type', 'latency'], skipline=1, timeunit=1, append='no')
    assert [(event['type'], event['latency']) for event in out['event']] == [('stim', 51)]
    assert not eeg['event']


def test_f20_both_edges_keep_types_at_coincident_latencies():
    eeg = _singleton_eeg(np.array([[0.0, -3.0, -1.0, -4.0, 0.0]]))
    out = pop_chanevent(eeg, 1, edge='both', delchan='off')
    assert [event['latency'] for event in out['event']] == [1, 3, 3, 5]
    assert [event['type'] for event in out['event']] == [-3.0, -3.0, -4.0, -4.0]
    assert [event['type'] for event in out['urevent']] == [-3.0, -3.0, -4.0, -4.0]


def test_f22_epoch_import_requires_field_mapping(tmp_path):
    path = tmp_path / 'epochs.txt'
    path.write_text('response RT\nleft 0.1\nright 0.2\n')
    eeg = _singleton_eeg(np.zeros((2, 30, 2)))
    with pytest.raises(ValueError, match=r'pop_importepoch.*field.*headerlines'):
        pop_importepoch(eeg, path)
    out = pop_importepoch(eeg, path, ['response', 'RT'], headerlines=1, latencyfields=['RT'], timeunit=1)
    assert [event['type'] for event in out['event']] == ['TLE', 'RT', 'TLE', 'RT']
    assert [event['latency'] for event in out['event']] == [1, 11, 31, 51]


def test_f10_erplab_maps_event_list_and_contrast_bins(tmp_path):
    event_list = tmp_path / 'events.txt'
    event_list.write_text('11 "Left target" 1\n12 "Right target" 2\n13 "Other" 3\n')
    bins = tmp_path / 'bins.txt'
    bins.write_text('b1 = (1) label Left\nb2 = (2) label Right\nb3 = b1-b2 label Side contrast\n')
    eeg = _singleton_eeg(np.zeros((2, 100)))
    eeg['event'] = [{'type': n, 'latency': i * 10 + 1} for i, n in enumerate((11, 12, 13))]
    out, command = pop_importerplab(eeg, event_list, bins, 1, return_com=True)
    assert [event['newtype'] for event in out['event']] == ['Left target', 'Right target', 'Other']
    assert [event['Left'] for event in out['event']] == [1, 0, 0]
    assert [event['Side_contrast'] for event in out['event']] == ['Left', 'Right', 'none of these']
    assert [event['latency'] for event in out['event']] == [1, 11, 21]
    assert 'newtype' not in eeg['event'][0]
    assert str(bins) in command


def test_f10_presentation_history_retains_selected_fields(tmp_path):
    path = tmp_path / 'events.log'
    path.write_text('Presentation export\n\nEvent Type\tCode\tTime\tDuration\nPicture\tstim\t100\t20\n')
    eeg = _singleton_eeg(np.zeros((2, 100)))
    out, command = pop_importpres(
        eeg, path, typefield='Event Type', latfield='Time', durfield='Duration', return_com=True
    )
    assert out['event'][0]['type'] == 'Picture'
    assert out['event'][0]['latency'] == 2
    assert "'Event Type', 'Time', 'Duration'" in command


def test_f10_presentation_duplicate_columns_get_numbered_names(tmp_path):
    path = tmp_path / 'events.log'
    path.write_text(
        'Event Type\tTime\tUncertainty\tDuration\tUncertainty\nPicture\t100\t2\t20\t3\nPicture\t200\t4\t20\t\n'
    )
    eeg = _singleton_eeg(np.zeros((2, 100)))
    out = pop_importpres(eeg, path, typefield='Event Type', latfield='Time')
    assert (out['event'][0]['Uncertainty'], out['event'][0]['Uncertainty2']) == (2, 3)
    assert (out['event'][1]['Uncertainty'], out['event'][1]['Uncertainty2']) == (4, '')


def test_f21_channel_metadata_history_replays():
    eeg, command = pop_importdata(
        data=np.arange(12).reshape(2, 6), chanlocs=[{'labels': 'Fz'}, {'labels': 'Cz'}], return_com=True
    )
    session = EEGPrepSession()
    session.store_current(eeg, new=True, command=command)
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.execute_history_command(command)
    assert [channel['labels'] for channel in session.EEG['chanlocs']] == ['Fz', 'Cz']
    np.testing.assert_array_equal(session.EEG['data'], eeg['data'])


def test_array_import_rejects_other_function_calls():
    def renderer(spec, initial_values=None):
        return {'data': 'np.load("recording.npy")', 'dataformat': 1, 'srate': '', 'xmin': '', 'nbchan': '', 'pnts': ''}

    with pytest.raises(ValueError, match=r'pop_importdata:.*constructor'):
        pop_importdata(gui=True, renderer=SimpleNamespace(run=renderer))

    def event_renderer(spec, initial_values=None):
        return {
            'event': 'np.load("events.npy")',
            'indices': '',
            'append': False,
            'fields': 'type latency',
            'skipline': '0',
            'timeunit': '1',
            'align': 'NaN',
            'optimalign': True,
        }

    with pytest.raises(ValueError, match=r'pop_importevent:.*constructor'):
        pop_importevent(_singleton_eeg(np.zeros((2, 100))), gui=True, renderer=SimpleNamespace(run=event_renderer))

    session = EEGPrepSession()
    session.store_current(_singleton_eeg(np.zeros((2, 100))), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.namespace['aa'] = [['stim', 0.25]]
    try:
        workspace.namespace['pop_importevent'](
            workspace.namespace['EEG'],
            gui=True,
            renderer=SimpleNamespace(run=lambda spec, initial_values=None: dict(event_renderer(spec), event='aa')),
        )
        assert [(event['type'], event['latency']) for event in session.EEG['event']] == [('stim', 26)]
    finally:
        workspace.close()


def test_pop_importevent_gui_array_and_file_formats(tmp_path):
    eeg = _singleton_eeg(np.zeros((2, 100)))

    def dialog_values(**overrides):
        return {
            'event': '',
            'indices': '',
            'append': False,
            'fields': '',
            'skipline': '0',
            'timeunit': '1',
            'align': 'NaN',
            'optimalign': True,
            **overrides,
        }

    # Mixed string and numeric np.array with sample latencies keeps duration and numeric columns numeric.
    mixed = pop_importevent(
        eeg,
        gui=True,
        renderer=SimpleNamespace(
            run=lambda spec, initial_values=None: dialog_values(
                event="np.array([['stim', 25, 10, 1], ['rt', 50, 0, 2]])",
                fields='type latency duration position',
                timeunit='NaN',
            )
        ),
    )
    assert [(e['type'], e['latency'], e['duration'], e['position']) for e in mixed['event']] == [
        ('stim', 25.0, 10.0, 1),
        ('rt', 50.0, 0.0, 2),
    ]

    # Explicit Python list strings stay strings.
    explicit_str = pop_importevent(
        eeg,
        gui=True,
        renderer=SimpleNamespace(
            run=lambda spec, initial_values=None: dialog_values(
                event="[['1', 25]]", fields='type latency', timeunit='NaN'
            )
        ),
    )
    assert explicit_str['event'][0]['type'] == '1'

    # Structured NumPy arrays and (1, N) object dict arrays import without manual fields.
    workspace = {
        'struct_ev': np.array([('stim', 0.25), ('rt', 0.5)], dtype=[('type', 'U10'), ('latency', 'f8')]),
        'obj_2d_ev': np.array([[{'type': 'stim', 'latency': 0.25}, {'type': 'rt', 'latency': 0.5}]], dtype=object),
    }
    for name in ('struct_ev', 'obj_2d_ev'):
        imported = pop_importevent(
            eeg,
            gui=True,
            workspace=workspace,
            renderer=SimpleNamespace(run=lambda spec, initial_values=None, n=name: dialog_values(event=n)),
        )
        assert [(e['type'], e['latency']) for e in imported['event']] == [('stim', 26.0), ('rt', 51.0)]

    # 3D nested list literals are rejected instead of flattened.
    with pytest.raises(ValueError, match=r'pop_importevent:.*dimensions'):
        pop_importevent(
            eeg,
            gui=True,
            renderer=SimpleNamespace(
                run=lambda spec, initial_values=None: dialog_values(
                    event='[[[1, 0.25], [2, 0.5]]]', fields='type latency duration position'
                )
            ),
        )

    # Console Path/str variables resolve to files and retain the variable name in history.
    events_path = tmp_path / 'events.tsv'
    events_path.write_text('stim\t0.25\nrt\t0.5\n', encoding='utf-8')
    from_var, command = pop_importevent(
        eeg,
        gui=True,
        workspace={'events_file': events_path},
        return_com=True,
        renderer=SimpleNamespace(
            run=lambda spec, initial_values=None: dialog_values(event='events_file', fields='type latency')
        ),
    )
    assert [(e['type'], e['latency']) for e in from_var['event']] == [('stim', 26.0), ('rt', 51.0)]
    assert "'event', events_file" in command

    # Standalone GUI treats a missing bare name as a missing file, not an unknown console array.
    spec = pop_importevent_dialog_spec(eeg, workspace=None)
    with pytest.raises(ValueError, match=r'pop_importevent: cannot read missing_events'):
        spec.validate(dialog_values(event='missing_events', fields='type latency'))

    # Binary .npy/.mat files selected in the dialog report a clear UTF-8 text error.
    binary_path = tmp_path / 'events.npy'
    np.save(binary_path, np.array([[1, 0.25]]))
    with pytest.raises(ValueError, match=r'pop_importevent:.*UTF-8 text'):
        spec.validate(dialog_values(event=str(binary_path), fields='type latency'))
