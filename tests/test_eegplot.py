from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

import eegprep.functions.popfunc.pop_eegplot as pop_eegplot_module
from eegprep.functions.popfunc.pop_eegplot import pop_eegplot
from eegprep.functions.popfunc.pop_eegplot import apply_eegplot_rejections
from eegprep.functions.popfunc.pop_eegplot import eegplot_accept_creates_dataset
from eegprep.functions.popfunc.eeg_multieegplot import eeg_multieegplot
from eegprep.functions.sigprocfunc.eegplot import (
    add_winrej_region,
    build_eegplot_model,
    eegplot2event,
    eegplot2trial,
    event_latency_to_sample,
    time_to_sample,
    normalize_events,
    toggle_winrej_at_sample,
    trial2eegplot,
    visible_sample_bounds,
    winrej_to_array,
)
from tests.fixtures import create_test_eeg, matlab_engine_available
from tests.eeglab_tests import assert_matlab_near, eeglab_test
from tests.eeglab_tests.gui import close_reference_gui


SAMPLE_DATASET = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data.set"
_EEGPLOT_SOURCE = "unittesting_sigprocfunc/eegplot/sigprocfunc_eegplot_wrapperTest.m"
_EEGPLOT2EVENT_SOURCE = "unittesting_sigprocfunc/eegplot2event/sigprocfunc_eegplot2event_wrapperTest.m"
_EEGPLOT2TRIAL_SOURCE = "unittesting_sigprocfunc/eegplot2trial/sigprocfunc_eegplot2trial_wrapperTest.m"
_EVENT_DURATION_SOURCE = "regression_tests/t_eegplot_event_duration.m"
_EVENT_DURATION_WINDOWS = (0, 18, 22)
_MATLAB_EVENT_DURATION_PLOT = """
EEG = eeg_emptyset; EEG.nbchan = 2; EEG.trials = 1; EEG.srate = 500; EEG.pnts = EEG.srate*120;
EEG.xmin = 0; EEG.xmax = (EEG.pnts-1)/EEG.srate; EEG.data = zeros(2, EEG.pnts, 'single');
EEG.event = struct('type', 'long', 'latency', 20*EEG.srate+1, 'duration', 10*EEG.srate);
EEG = eeg_checkset(EEG, 'eventconsistency');
eegplot(EEG.data, 'srate', EEG.srate, 'events', EEG.event, 'ploteventdur', 'on', 'winlength', 5);
eegprep_event_duration_fig = gcf;
"""
_MATLAB_EVENT_DURATION_PATCHES = (
    "numel(findobj(findobj(eegprep_event_duration_fig, 'tag', 'backeeg'), 'type', 'patch'))"
)


def _reference_plot_eeg(backend, *, epoched=False):
    eeg = backend("eeg_emptyset")
    eeg.update(srate=1.0, xmin=0.0)
    if epoched:
        eeg.update(nbchan=2.0, pnts=3.0, trials=3.0, xmax=2.0)
        eeg["data"] = np.array([[[1, 1, 2]] * 3, [[2, 2, 2], [1, 1, 1], [1, 1, 1]]], dtype=float)
    else:
        eeg.update(nbchan=3.0, pnts=5.0, trials=1.0, xmax=3.0)
        eeg["data"] = np.arange(1.0, 16.0).reshape(3, 5)
    return eeg


@pytest.mark.gui
@eeglab_test(_EEGPLOT_SOURCE, "test_pass_general")
@eeglab_test(_EEGPLOT_SOURCE, "test_pass_one_arg")
@eeglab_test(_EEGPLOT_SOURCE, "test_pass_epochs")
@eeglab_test(_EEGPLOT_SOURCE, "test_pass_noui")
def test_reference_eegplot_original_display_calls(eeglab_backend, request, subtests):
    for source in ("general", "one_arg", "epochs", "noui"):
        with subtests.test(source=source):
            eeg = _reference_plot_eeg(eeglab_backend, epoched=source == "epochs")
            arguments = (eeg["data"],) if source == "one_arg" else (eeg["data"], "srate", eeg["srate"])
            if source == "noui":
                arguments = ("noui", *arguments)
            matlab = request.config.getoption("--eeglab-backend") == "matlab"
            window = eeglab_backend("eegplot", *arguments, nargout=0 if matlab else 1)
            close_reference_gui(eeglab_backend, request, window=window)


def _matlab_event_duration_patch_counts(engine):
    engine.eval(_MATLAB_EVENT_DURATION_PLOT, nargout=0)
    counts = []
    for seconds in _EVENT_DURATION_WINDOWS:
        if seconds:
            engine.eval(
                f"set(findobj(eegprep_event_duration_fig, 'tag', 'EPosition'), 'string', '{seconds}');"
                "set(groot, 'CurrentFigure', eegprep_event_duration_fig); eegplot('drawp', 0);",
                nargout=0,
            )
        counts.append(int(engine.eval(_MATLAB_EVENT_DURATION_PATCHES, nargout=1)))
    engine.eval("clear eegprep_event_duration_fig EEG", nargout=0)
    return counts


def _python_event_duration_patch_counts(eeglab_backend):
    region_type = pytest.importorskip("pyqtgraph").LinearRegionItem
    srate = 500
    event = {"type": "long", "latency": 20 * srate + 1, "duration": 10 * srate}
    data = np.zeros((2, srate * 120), dtype=np.float32)
    window = eeglab_backend("eegplot", data, "srate", srate, "events", [event], "ploteventdur", "on", "winlength", 5)
    counts = []
    for seconds in _EVENT_DURATION_WINDOWS:
        window.controls.position.setValue(seconds)
        # Event-duration shading is the only region layer drawn above the rejection marks (z -20).
        counts.append(sum(isinstance(item, region_type) and item.zValue() == -5 for item in window.canvas._items))
    window.close()
    return counts


@pytest.mark.gui
@eeglab_test(_EVENT_DURATION_SOURCE, "testCurrentImplementation")
def test_reference_eegplot_shades_event_duration_in_every_overlapping_window(eeglab_backend, request):
    if request.config.getoption("--eeglab-backend") == "matlab":
        counts = _matlab_event_duration_patch_counts(request.getfixturevalue("eeglab_matlab_engine"))
    else:
        counts = _python_event_duration_patch_counts(eeglab_backend)
    assert counts == [0, 1, 1]


@eeglab_test(_EEGPLOT2TRIAL_SOURCE, "test_pass_general")
@eeglab_test(_EEGPLOT2TRIAL_SOURCE, "test_pass_multiple")
@eeglab_test(_EEGPLOT2TRIAL_SOURCE, "test_pass_multiple_color")
@eeglab_test(_EEGPLOT2TRIAL_SOURCE, "test_pass_multiple_colorin")
@eeglab_test(_EEGPLOT2TRIAL_SOURCE, "test_pass_multiple_colorout")
def test_reference_eegplot2trial_original_marks(eeglab_backend, subtests):
    regions = np.array(
        [[3, 6, 0.8345, 1, 0.9560, 0, 0], [6, 9, 1, 0.8345, 0.9560, 0, 0], [0, 3, 0.8345, 0.9560, 1, 0, 0]],
        dtype=float,
    )
    same_color = regions[:2].copy()
    same_color[1, 2:5] = same_color[0, 2:5]
    for name, marks, options, expected in (
        ("general", regions[:1], (), [[0, 1, 0]]),
        ("multiple", same_color, (), [[0, 1, 1]]),
        ("multiple_color", regions, (regions[2:3, 2:5], regions[1:2, 2:5]), [[1, 0, 0]]),
        ("multiple_colorin", regions[:2], (regions[1:2, 2:5],), [[0, 0, 1]]),
        ("multiple_colorout", regions, (np.empty((0, 0)), regions[1:2, 2:5]), [[1, 1, 0]]),
    ):
        with subtests.test(source=name):
            eeg = _reference_plot_eeg(eeglab_backend, epoched=True)
            trials, electrodes = eeglab_backend("eegplot2trial", marks, eeg["pnts"], eeg["trials"], *options, nargout=2)
            assert_matlab_near(trials, np.array(expected, dtype=float))
            assert_matlab_near(electrodes, np.zeros((2, 3)))


@eeglab_test(_EEGPLOT2EVENT_SOURCE, "test_pass_general")
@eeglab_test(_EEGPLOT2EVENT_SOURCE, "test_pass_multiple_events")
@eeglab_test(_EEGPLOT2EVENT_SOURCE, "test_pass_multiple_events_colorin")
@eeglab_test(_EEGPLOT2EVENT_SOURCE, "test_pass_multiple_events_colorout")
@eeglab_test(_EEGPLOT2EVENT_SOURCE, "test_pass_multiple_events_notfound")
@eeglab_test(_EEGPLOT2EVENT_SOURCE, "test_pass_one_arg")
def test_reference_eegplot2event_original_marks(eeglab_backend, subtests):
    regions = np.array([[4.0082, 5, 0.8345, 1, 0.9560, 0, 0, 0], [2.5, 3.4, 1, 0.8345, 0.9560, 0, 0, 0]])
    events = np.array([[5, 1, 4, 5, 0.8345, 1, 0.9560], [5, 1, 3, 3, 1, 0.8345, 0.9560]])
    default = events[:1].copy()
    default[0, 0] = -1.0
    for name, marks, options, expected in (
        ("general", regions[:1], (5.0,), events[:1]),
        ("multiple_events", regions, (5.0,), events),
        ("multiple_events_colorin", regions, (5.0, regions[1:2, 2:5]), events[1:2]),
        ("multiple_events_colorout", regions, (5.0, np.empty((0, 0)), regions[1:2, 2:5]), events[:1]),
        ("multiple_events_notfound", regions, (5.0, np.array([[0.8345, 0.9560, 1.0]])), np.empty((0, 0))),
        ("one_arg", regions[:1], (), default),
    ):
        with subtests.test(source=name):
            if name in ("general", "one_arg"):
                _reference_plot_eeg(eeglab_backend)
            assert_matlab_near(eeglab_backend("eegplot2event", marks, *options), expected)


def test_epoched_data_flattens_in_eeglab_trial_order_and_clamps_window() -> None:
    data = np.zeros((1, 4, 3), dtype=float)
    data[0, :, 0] = [1, 2, 3, 4]
    data[0, :, 1] = [5, 6, 7, 8]
    data[0, :, 2] = [9, 10, 11, 12]
    model = build_eegplot_model(data, srate=4, winlength=1, time=2, spacing=1, show=False)

    np.testing.assert_array_equal(model.data.flat_data[0], np.arange(1, 13))
    assert model.data.mode == "epoched"
    assert model.state.limits == (0.0, 750.0)
    assert visible_sample_bounds(model.data, model.state) == (4, 8)


def test_visible_window_half_sample_rounds_away_from_zero() -> None:
    model = build_eegplot_model(np.zeros((1, 20)), srate=2, winlength=1, time=1.25, spacing=1, show=False)
    assert visible_sample_bounds(model.data, model.state) == (3, 5)
    assert time_to_sample(1.25, model.data, model.state) == 3


def test_numeric_event_labels_keep_latency_order():
    events = normalize_events([{"type": code, "latency": i} for i, code in enumerate((1.0, np.nan, 2.0), 1)])
    assert [event.type for event in events] == ["1", "NaN", "2"]


def test_event_latency_conversion_uses_eeglab_one_based_samples() -> None:
    model = build_eegplot_model(
        np.zeros((1, 10)), srate=10, spacing=1, events=[{"type": "a", "latency": 1}], show=False
    )

    events = normalize_events([{"type": "stim", "latency": 1}, {"type": "boundary", "latency": 10, "duration": 2}])

    assert event_latency_to_sample(1, model.data) == 0
    assert event_latency_to_sample(10, model.data) == 9
    assert events[0].type == "stim"
    assert events[1].duration == 2
    color_events = normalize_events(
        [
            {"type": "stim", "latency": 1},
            {"type": "resp", "latency": 2},
            {"type": "boundary", "latency": 3},
        ]
    )
    assert [event.color_index for event in color_events] == [2, 1, 0]


def test_trial2eegplot_converts_epoch_and_channel_marks() -> None:
    rows = trial2eegplot(
        [True, False, True],
        np.array([[True, False, False], [False, False, True]]),
        4,
        [0.1, 0.2, 0.3],
    )

    np.testing.assert_array_equal(rows[:, :5], [[0, 3, 0.1, 0.2, 0.3], [8, 11, 0.1, 0.2, 0.3]])
    np.testing.assert_array_equal(rows[:, 5:], [[1, 0], [0, 1]])


def test_eegplot2trial_filters_colors_and_handles_first_epoch_boundary() -> None:
    rows = np.array(
        [
            [1, 9, 1.0, 0.9, 0.9, 1, 0],
            [10, 19, 0.3, 0.4, 0.5, 0, 1],
            [15, 17, 1.0, 0.9, 0.9, 1, 1],
        ]
    )

    trial_marks, row_marks = eegplot2trial(rows, 10, 3, color=[[1.0, 0.9, 0.9]])
    excluded_marks, excluded_rows = eegplot2trial(rows, 10, 3, colorout=[[1.0, 0.9, 0.9]])

    np.testing.assert_array_equal(trial_marks, [True, False, False])
    np.testing.assert_array_equal(row_marks, [[True, False, False], [False, False, False]])
    np.testing.assert_array_equal(excluded_marks, [False, True, False])
    np.testing.assert_array_equal(excluded_rows, [[False, False, False], [False, True, False]])


def test_winrej_add_merge_reversed_duplicate_and_boundary_regions() -> None:
    regions = add_winrej_region([], 8, 3, n_channels=2, total_samples=10, color=[0.2, 0.3, 0.4])
    regions = add_winrej_region(regions, 7, 20, n_channels=2, total_samples=10, color=[0.2, 0.3, 0.4])
    regions = add_winrej_region(regions, 3, 10, n_channels=2, total_samples=10, color=[0.2, 0.3, 0.4])

    assert len(regions) == 1
    assert (regions[0].start, regions[0].end) == (3, 10)
    assert regions[0].channel_mask == (True, True)


def test_single_click_unmarks_or_toggles_channel_specific_marks() -> None:
    regions = add_winrej_region([], 2, 6, n_channels=3, total_samples=10, channel_index=1)
    regions = toggle_winrej_at_sample(regions, 4, n_channels=3, channel_index=1)

    assert regions == []

    regions = add_winrej_region([], 2, 6, n_channels=3, total_samples=10)
    regions = toggle_winrej_at_sample(regions, 4, n_channels=3, channel_index=0)
    regions = toggle_winrej_at_sample(regions, 4, n_channels=3)

    assert regions == []


def test_single_click_toggles_marks_at_region_boundaries() -> None:
    start_region = add_winrej_region([], 2, 6, n_channels=2, total_samples=10)
    end_region = add_winrej_region([], 2, 6, n_channels=2, total_samples=10)

    assert toggle_winrej_at_sample(start_region, 2, n_channels=2) == []
    assert toggle_winrej_at_sample(end_region, 6, n_channels=2) == []


def test_epoched_drag_marks_whole_epochs_and_merges_channel_masks() -> None:
    regions = add_winrej_region([], 15, 3, n_channels=2, total_samples=30, pnts=10)
    regions = add_winrej_region(regions, 12, 18, n_channels=2, total_samples=30, pnts=10, channel_index=1)

    np.testing.assert_array_equal(winrej_to_array(regions, 2)[:, :2], [[0, 9], [10, 19]])
    np.testing.assert_array_equal(winrej_to_array(regions, 2)[:, 5:], [[1, 1], [1, 1]])


@pytest.mark.matlab
@pytest.mark.skipif(not matlab_engine_available(), reason="MATLAB engine not available or skipped")
def test_eegplot_conversion_helpers_match_matlab() -> None:
    from eegprep.functions.adminfunc.eeglabcompat import get_eeglab

    eeglab = get_eeglab("MAT")
    rej = np.array([1, 0, 1], dtype=float)
    rej_e = np.array([[1, 0, 0], [0, 0, 1]], dtype=float)
    color = np.array([0.1, 0.2, 0.3], dtype=float)
    rows = trial2eegplot(rej, rej_e, 4, color)

    matlab_rows = np.asarray(eeglab.trial2eegplot(rej, rej_e, 4, color), dtype=float)
    matlab_events = np.asarray(eeglab.eegplot2event(rows, -1), dtype=float)
    matlab_trial, matlab_elec = eeglab.eegplot2trial(rows, 4, 3, color, [], nargout=2)

    np.testing.assert_allclose(rows, matlab_rows)
    np.testing.assert_allclose(eegplot2event(rows, -1), matlab_events)
    py_trial, py_elec = eegplot2trial(rows, 4, 3, color, None)
    np.testing.assert_array_equal(py_trial, np.asarray(matlab_trial, dtype=bool).ravel())
    np.testing.assert_array_equal(py_elec, np.asarray(matlab_elec, dtype=bool))


def test_pop_eegplot_returns_unchanged_eeg_and_history_command() -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=10, n_trials=1, srate=10)
    data_before = np.array(eeg["data"], copy=True)

    out, command = pop_eegplot(eeg, return_com=True, show=False, spacing=1)

    assert out is eeg
    np.testing.assert_array_equal(eeg["data"], data_before)
    assert command == "pop_eegplot(EEG, 1, 0, 1);"


def test_pop_eegplot_return_com_with_callback_does_not_return_stale_eeg(monkeypatch: pytest.MonkeyPatch) -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=10, n_trials=1, srate=10)
    captured: dict[str, Any] = {}

    def fake_eegplot(_eeg, *args, **kwargs):
        del args
        captured["command_callback"] = kwargs["command_callback"]
        return "window"

    monkeypatch.setattr(pop_eegplot_module, "eegplot", fake_eegplot)

    out, command = pop_eegplot(eeg, reject=1, return_com=True, command_callback=lambda _eeg, _command: None)

    assert out is None
    assert command == "pop_eegplot(EEG, 1, 0, 1);"
    assert callable(captured["command_callback"])


def test_apply_eegplot_rejections_removes_continuous_regions_and_inserts_boundary() -> None:
    eeg = create_test_eeg(n_channels=1, n_samples=10, n_trials=1, srate=10)
    eeg["data"] = np.arange(10, dtype=float).reshape(1, 10)
    eeg["xmax"] = 0.9
    eeg["event"] = [{"type": "stim", "latency": 8.0, "urevent": 1}]
    eeg["urevent"] = [{"type": "stim", "latency": 8.0}]
    rows = np.array([[3, 5, 0.7, 1.0, 0.9, 1]])

    out, command = apply_eegplot_rejections(eeg, rows, return_com=True)

    np.testing.assert_array_equal(out["data"], [[0, 1, 5, 6, 7, 8, 9]])
    assert out["event"][0]["type"] == "boundary"
    assert out["event"][0]["latency"] == 2.5
    assert out["event"][0]["duration"] == 3.0
    assert out["event"][1]["latency"] == 5.0
    assert command == "EEG = eeg_eegrej( EEG, [3 5] );"


def test_reject_zero_epoch_update_stores_marks_without_a_dialog(monkeypatch: pytest.MonkeyPatch) -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=4, n_trials=3, srate=10)
    eeg["data"] = np.arange(24, dtype=float).reshape(2, 4, 3)
    captured: dict[str, Any] = {}

    def fake_eegplot(_eeg, *args, **kwargs):
        del args
        captured["callback"] = kwargs["command_callback"]
        return "window"

    def fail_dialog(*_args, **_kwargs):
        raise AssertionError("questdlg2")

    monkeypatch.setattr(pop_eegplot_module, "eegplot", fake_eegplot)
    monkeypatch.setattr(pop_eegplot_module, "questdlg2", fail_dialog)
    stored: dict[str, Any] = {}
    pop_eegplot(
        eeg,
        reject=0,
        command_callback=lambda eeg_out, command: stored.update(eeg=eeg_out, command=command),
    )
    rows = trial2eegplot([False, True, False], np.zeros((2, 3), dtype=bool), 4, [1.0, 0.9, 0.9])
    captured["callback"](rows)

    np.testing.assert_array_equal(stored["eeg"]["reject"]["rejmanual"], [False, True, False])
    assert stored["eeg"]["trials"] == 3
    assert "pop_rejepoch" not in stored["command"]


def test_clearing_every_epoch_mark_stores_rejmanual_without_history(monkeypatch: pytest.MonkeyPatch) -> None:
    from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
    from eegprep.functions.guifunc.session import EEGPrepSession

    eeg = create_test_eeg(n_channels=2, n_samples=4, n_trials=3, srate=10)
    eeg["reject"]["rejmanual"] = np.array([True, False, True])
    session = EEGPrepSession()
    session.store_current(eeg, new=True)
    captured: dict[str, Any] = {}

    def fake_eegplot(_eeg, *args, **kwargs):
        del args
        captured["callback"] = kwargs["command_callback"]
        return "window"

    monkeypatch.setattr(pop_eegplot_module, "eegplot", fake_eegplot)
    monkeypatch.setattr(pop_eegplot_module, "pop_eegplot_epoch_options", lambda _icacomp: (0, 1))
    MenuActionDispatcher(session).dispatch("pop_eegplot:reject_data")
    captured["callback"](np.zeros((0, 7)))

    np.testing.assert_array_equal(session.EEG["reject"]["rejmanual"], [False, False, False])
    assert session.EEG["trials"] == 3
    assert session.ALLCOM == ["pop_eegplot(EEG, 1, 0, 1);"]


def test_apply_eegplot_rejections_updates_continuous_mark_only_rows() -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=10, n_trials=1, srate=10)
    rows = np.array([[2, 5, 0.7, 1.0, 0.9, 1, 0]])

    out, command = apply_eegplot_rejections(eeg, rows, reject=0, return_com=True)

    assert command == "pop_eegplot(EEG, 1, 0, 0);"
    np.testing.assert_array_equal(out["data"], eeg["data"])
    np.testing.assert_array_equal(out["reject"]["rejmanualwinrej"], rows)
    np.testing.assert_array_equal(out["reject"]["rejmanualcol"], [1.0, 0.9, 0.9])


def test_apply_eegplot_rejections_clears_continuous_mark_only_rows_after_rejecting() -> None:
    eeg = create_test_eeg(n_channels=1, n_samples=10, n_trials=1, srate=10)
    eeg["data"] = np.arange(10, dtype=float).reshape(1, 10)
    eeg["reject"]["rejmanualwinrej"] = np.array([[3, 5, 0.7, 1.0, 0.9, 1]])
    rows = np.array([[3, 5, 0.7, 1.0, 0.9, 1]])

    out = apply_eegplot_rejections(eeg, rows, reject=1)

    np.testing.assert_array_equal(out["data"], [[0, 1, 5, 6, 7, 8, 9]])
    assert out["reject"]["rejmanualwinrej"].shape == (0, 6)


def test_apply_eegplot_rejections_updates_or_rejects_epochs() -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=4, n_trials=3, srate=10)
    eeg["data"] = np.arange(24, dtype=float).reshape(2, 4, 3)
    rows = trial2eegplot([False, True, False], [[False, True, False], [False, False, False]], 4, [1.0, 0.9, 0.9])

    marked, _command = apply_eegplot_rejections(eeg, rows, reject=0, return_com=True)
    rejected = apply_eegplot_rejections(eeg, rows, reject=1)

    np.testing.assert_array_equal(marked["reject"]["rejmanual"], [False, True, False])
    np.testing.assert_array_equal(marked["reject"]["rejmanualE"], [[False, True, False], [False, False, False]])
    assert rejected["trials"] == 2


def test_apply_eegplot_rejections_empty_winrej_clears_epoch_marks() -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=4, n_trials=3, srate=10)
    eeg["reject"]["rejmanual"] = np.array([False, True, False])
    eeg["reject"]["rejmanualE"] = np.array([[False, True, False], [False, False, False]])

    out = apply_eegplot_rejections(eeg, np.zeros((0, 7)), reject=0)

    np.testing.assert_array_equal(out["reject"]["rejmanual"], [False, False, False])
    np.testing.assert_array_equal(out["reject"]["rejmanualE"], np.zeros((2, 3), dtype=bool))


def test_pop_eegplot_epoch_options_skipped_without_events(monkeypatch: pytest.MonkeyPatch) -> None:
    # pop_eegplot.m asks its two questions only when EEG.event is not empty.
    eeg = create_test_eeg(n_channels=2, n_samples=4, n_trials=3, srate=10)
    eeg["event"] = []
    asked = []
    monkeypatch.setattr(pop_eegplot_module, "pop_eegplot_epoch_options", lambda icacomp: asked.append(icacomp))
    monkeypatch.setattr(pop_eegplot_module, "eegplot", lambda _eeg, *args, **kwargs: "window")

    assert pop_eegplot(eeg, 1) == "window"
    assert asked == []


def test_pop_eegplot_superpose_two_passes_method_specific_color_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=4, n_trials=3, srate=10)
    eeg["reject"]["rejmanual"] = np.array([True, False, False])
    eeg["reject"]["rejmanualE"] = np.array([[True, False, False], [False, False, False]])
    eeg["reject"]["rejthresh"] = np.array([False, True, False])
    eeg["reject"]["rejthreshE"] = np.array([[False, False, False], [False, True, False]])
    eeg["reject"]["rejthreshcol"] = np.array([0.2, 0.8, 0.4])
    eeg["reject"]["disprej"] = ["thresh"]
    captured = {}

    def fake_eegplot(_eeg, *args, **kwargs):
        del args
        captured["winrej"] = kwargs["winrej"]
        return "window"

    monkeypatch.setattr(pop_eegplot_module, "eegplot", fake_eegplot)

    pop_eegplot(eeg, superpose=2)

    rows = captured["winrej"]
    np.testing.assert_array_equal(rows[:, :5], [[4, 7, 0.2, 0.8, 0.4], [0, 3, 1.0, 0.9, 0.9]])
    np.testing.assert_array_equal(rows[:, 5:], [[0, 1], [1, 0]])


def test_pop_eegplot_loads_continuous_mark_only_rows_when_updating_or_superposing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    eeg = create_test_eeg(n_channels=2, n_samples=10, n_trials=1, srate=10)
    stored = np.array([[2, 5, 0.7, 1.0, 0.9, 1, 0]])
    eeg["reject"]["rejmanualwinrej"] = stored
    captured = []

    def fake_eegplot(_eeg, *args, **kwargs):
        del args
        captured.append(kwargs["winrej"])
        return "window"

    monkeypatch.setattr(pop_eegplot_module, "eegplot", fake_eegplot)

    pop_eegplot(eeg, reject=0)
    pop_eegplot(eeg, reject=1, superpose=1)
    pop_eegplot(eeg, reject=1, superpose=0)
    pop_eegplot(eeg, reject=1, winrej=[])

    np.testing.assert_array_equal(captured[0], stored)
    np.testing.assert_array_equal(captured[1], stored)
    np.testing.assert_array_equal(captured[2], stored)
    assert np.asarray(captured[3]).shape == (0,)


def test_eeg_multieegplot_epoched_combines_old_and_new_rejection_colors() -> None:
    data = np.zeros((2, 4, 3), dtype=float)
    rej = np.array([False, True, False])
    rej_e = np.array([[False, True, False], [False, False, False]])
    oldrej = np.array([True, False, False])
    oldrej_e = np.array([[True, False, False], [False, False, False]])

    model = eeg_multieegplot(data, rej, rej_e, oldrej, oldrej_e, show=False)
    rows = winrej_to_array(model.state.winrej, 2)

    np.testing.assert_array_equal(rows[:, :2], [[0, 3], [4, 7]])
    np.testing.assert_allclose(rows[:, 2:5], [[0.8, 1.0, 0.8], [0.8, 0.8, 1.0]])
    np.testing.assert_array_equal(rows[:, 5:], [[1, 0], [1, 0]])


def test_eeg_multieegplot_continuous_uses_old_and_new_colors() -> None:
    model = eeg_multieegplot(
        np.zeros((2, 20), dtype=float),
        [[3, 5]],
        oldrej=[[1, 2, 8, 10]],
        show=False,
    )
    rows = winrej_to_array(model.state.winrej, 2)

    np.testing.assert_array_equal(rows[:, :2], [[8, 10], [3, 5]])
    np.testing.assert_allclose(rows[:, 2:5], [[0.8, 1.0, 0.8], [0.8, 0.8, 1.0]])


def test_eeg_multieegplot_epoched_accepts_one_based_trial_indices() -> None:
    model = eeg_multieegplot(np.zeros((1, 4, 4), dtype=float), rej=[2, 4], rejE=np.ones((1, 4)), show=False)
    rows = winrej_to_array(model.state.winrej, 1)

    np.testing.assert_array_equal(rows[:, :2], [[4, 7], [12, 15]])
    np.testing.assert_allclose(rows[:, 2:5], [[0.8, 0.8, 1.0], [0.8, 0.8, 1.0]])
    np.testing.assert_array_equal(rows[:, 5:], [[1], [1]])


def test_eegplot_accept_creates_dataset_only_when_reject_removes_data() -> None:
    continuous = create_test_eeg(n_channels=1, n_samples=10, n_trials=1, srate=10)
    continuous_out = dict(continuous, pnts=7, data=np.zeros((1, 7)))
    epoched = create_test_eeg(n_channels=1, n_samples=4, n_trials=3, srate=10)
    epoched_out = dict(epoched, trials=2, data=np.zeros((1, 4, 2)))

    assert eegplot_accept_creates_dataset(continuous, continuous_out, reject=1) is True
    assert eegplot_accept_creates_dataset(epoched, epoched_out, reject=1) is True
    assert eegplot_accept_creates_dataset(continuous, continuous_out, reject=0) is False
    assert eegplot_accept_creates_dataset(continuous, continuous, reject=1) is False
