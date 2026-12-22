import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.backend_bases import MouseEvent, NavigationToolbar2
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.collections import PathCollection
import numpy as np
import pytest

from eegprep.functions.popfunc.pop_topoplot import (
    _erp_maps,
    _latency_positions,
    _parse_items_text,
    _parse_options_text,
    plot_channel_locations,
    pop_topoplot,
    pop_topoplot_dialog_spec,
)
from eegprep.functions.sigprocfunc.topoplot import topoplot
from tests.eeglab_tests import assert_matlab_equal, eeglab_test
from tests.fixtures import create_test_eeg_with_ica


_COLORBAR_SOURCE = "regression_tests/t_pop_topoplot_colorbar.m"


@pytest.fixture
def reference_colorbar_eeg(eeglab_backend, eeglab_suite_root):
    return eeglab_backend(
        "pop_loadset",
        "filename",
        "eeglab_data_epochs_ica.set",
        "filepath",
        str(eeglab_suite_root / "eeglab/sample_data"),
    )


@pytest.fixture
def reference_colorbar_figures(eeglab_backend, request):
    if request.config.getoption("--eeglab-backend") == "matlab":
        eeglab_backend("eegprep_test_colorbar_graphics", "setup", nargout=0)
        try:
            yield
        finally:
            eeglab_backend("eegprep_test_colorbar_graphics", "teardown", nargout=0)
    else:
        previous = set(plt.get_fignums())
        plt.figure()
        try:
            yield
        finally:
            for number in set(plt.get_fignums()) - previous:
                plt.close(number)


def _reference_colorbar_properties(eeglab_backend, request):
    if request.config.getoption("--eeglab-backend") == "matlab":
        count, ticks, labels, limits = eeglab_backend("eegprep_test_colorbar_graphics", "colorbar", nargout=4)
        assert count == 1
        return ticks, labels, limits
    # The cbar axes gid corresponds to EEGLAB's Tag='cbar'.
    bars = [axis for axis in plt.gcf().axes if axis.get_gid() == "cbar"]
    assert len(bars) == 1
    bar = bars[0]
    return (
        np.asarray(bar.get_yticks())[None, :],
        np.array([[label.get_text()] for label in bar.get_yticklabels()], dtype=object),
        np.asarray(bar.get_ylim())[None, :],
    )


def _reference_check_scale(eeglab_backend, request, eeg, limits, components, signed):
    limits = np.array([limits], dtype=float)
    eeglab_backend(
        "pop_topoplot", eeg, 0.0, components, "Component", np.empty((0, 0)), 0.0, "maplimits", limits, nargout=0
    )
    ticks, labels, axis_range = _reference_colorbar_properties(eeglab_backend, request)
    assert np.all(np.isfinite(ticks)) and np.all(np.diff(ticks) > 0)
    if signed:
        assert_matlab_equal(labels, np.array([["-"], ["0"], ["+"]], dtype=object))
        mapped_zero = (
            limits[0, 0] + (ticks[0, 1] - axis_range[0, 0]) / np.diff(axis_range)[0, 0] * np.diff(limits)[0, 0]
        )
        assert abs(mapped_zero) <= 1e-12
    else:
        # str2double returns NaN for a nonnumeric tick label.
        values = np.array([[_reference_str2double(label)] for label in labels[:, 0]])
        assert np.all(np.isfinite(values))
        np.testing.assert_allclose(values[[0, -1]], limits.T, atol=1e-12, rtol=0)


def _reference_str2double(label):
    try:
        return float(label.replace("−", "-"))
    except ValueError:
        return np.nan


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testPositiveLimits")
def test_reference_colorbar_positive(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [1, 2], 2.0, False)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testNegativeLimits")
def test_reference_colorbar_negative(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [-2, -1], 2.0, False)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testSymmetricLimits")
def test_reference_colorbar_symmetric(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [-2, 2], 2.0, True)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testAsymmetricLimits")
def test_reference_colorbar_asymmetric(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [-1, 3], 2.0, True)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testZeroLowerEndpoint")
def test_reference_colorbar_zero_lower(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [0, 2], 2.0, False)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testZeroUpperEndpoint")
def test_reference_colorbar_zero_upper(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [-2, 0], 2.0, False)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testMultiplePositiveMaps")
def test_reference_colorbar_multiple_positive(
    eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures
):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [1, 2], np.array([[1.0, 2.0]]), False)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testMultipleSymmetricMaps")
def test_reference_colorbar_multiple_symmetric(
    eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures
):
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [-2, 2], np.array([[1.0, 2.0]]), True)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testDefaultLimits")
def test_reference_colorbar_default(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    eeglab_backend("pop_topoplot", reference_colorbar_eeg, 0.0, 2.0, "Component", np.empty((0, 0)), 0.0, nargout=0)
    ticks, labels, _ = _reference_colorbar_properties(eeglab_backend, request)
    assert np.all(np.diff(ticks) > 0)
    assert_matlab_equal(labels, np.array([["-"], ["0"], ["+"]], dtype=object))


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testZeroComponent")
def test_reference_colorbar_zero_component(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    reference_colorbar_eeg["icawinv"][:, 1] = 0
    eeglab_backend("pop_topoplot", reference_colorbar_eeg, 0.0, 2.0, "Zero component", np.empty((0, 0)), 0.0, nargout=0)
    ticks, _, _ = _reference_colorbar_properties(eeglab_backend, request)
    assert np.all(np.diff(ticks) > 0)


@pytest.mark.gui
@eeglab_test(_COLORBAR_SOURCE, "testUnrelatedAxesUnchanged")
def test_reference_colorbar_unrelated_axes(eeglab_backend, request, reference_colorbar_eeg, reference_colorbar_figures):
    matlab = request.config.getoption("--eeglab-backend") == "matlab"
    if matlab:
        eeglab_backend("eegprep_test_colorbar_graphics", "unrelated_axes", nargout=0)
    else:
        other = plt.gcf().add_subplot()
        other.set_yticks([10, 20, 30])
        plt.figure()
    _reference_check_scale(eeglab_backend, request, reference_colorbar_eeg, [-2, 2], 2.0, True)
    ticks = (
        eeglab_backend("eegprep_test_colorbar_graphics", "unrelated_ticks")
        if matlab
        else np.asarray(other.get_yticks())[None, :]
    )
    assert_matlab_equal(ticks, np.array([[10.0, 20.0, 30.0]]))


def test_topoplot_blank_channel_locations_by_label_and_number():
    chanlocs = [
        {"labels": "Fz", "theta": 0, "radius": 0.3},
        {"labels": "Cz", "theta": 0, "radius": 0.0},
        {"labels": "Pz", "theta": 180, "radius": 0.3},
    ]

    label_fig, *_ = topoplot([], chanlocs, style="blank", electrodes="labelpoint")
    number_fig, *_ = topoplot([], chanlocs, style="blank", electrodes="numpoint")

    footer = {"3 of 3 electrode locations shown", "Click on electrodes to toggle name/number"}
    assert [text.get_text() for text in label_fig.axes[0].texts if text.get_text() not in footer] == ["Fz", "Cz", "Pz"]
    assert [text.get_text() for text in number_fig.axes[0].texts if text.get_text() not in footer] == ["1", "2", "3"]
    plt.close(label_fig)
    plt.close(number_fig)


def test_plot_channel_locations_returns_valid_console_command():
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=20)

    figure, command = plot_channel_locations(eeg, mode="numbers", return_com=True)

    assert command == "topoplot([], EEG['chanlocs'], style='blank', electrodes='numpoint')"
    assert figure.axes[0].get_title() == "Channel locations"
    plt.close(figure)


def test_pop_topoplot_component_page_layout(epochs):
    (fig,) = pop_topoplot(epochs, 0, [1, 2], "title", [6, 6], electrodes="off", plot="off")
    FigureCanvasAgg(fig).draw()

    assert fig.canvas.get_width_height() == (1260, 1200)
    assert fig.get_facecolor()[:3] == (1.0, 1.0, 1.0)
    assert fig.axes[0].title.get_fontweight() == "normal"
    (bar,) = [axis for axis in fig.axes if axis.get_gid() == "cbar"]
    last_pos = fig.axes[1].get_position()
    bar_pos = bar.get_position()
    assert bar_pos.x0 == pytest.approx(last_pos.x1 + 0.02, abs=1e-4)
    assert bar_pos.y0 == pytest.approx(last_pos.y0, abs=1e-4)
    assert bar_pos.height == pytest.approx(last_pos.height, abs=1e-4)
    assert bar_pos.x1 < 0.5
    assert [label.get_text() for label in bar.get_yticklabels()] == ["-", "0", "+"]


def test_pop_topoplot_colorbar_skips_trailing_nan(epochs):
    (fig,) = pop_topoplot(epochs, 0, [1, 2, float("nan")], "title", [1, 3], plot="off")
    FigureCanvasAgg(fig).draw()

    (bar,) = [axis for axis in fig.axes if axis.get_gid() == "cbar"]
    assert not fig.axes[2].images
    assert bar.get_position().x0 == pytest.approx(fig.axes[1].get_position().x1 + 0.02, abs=1e-4)


@pytest.mark.parametrize(
    ("typeplot", "items", "rowcols"),
    [
        (0, [1], [1, 1]),
        (0, [*range(1, 33), 1, 2, 3, 4], [6, 6]),
        (1, [0, 50, 100, 150, 200, 250], [2, 3]),
    ],
)
def test_pop_topoplot_full_row_colorbar_fits_canvas(epochs, typeplot, items, rowcols):
    (fig,) = pop_topoplot(epochs, typeplot, items, "title", rowcols, plot="off")
    canvas = FigureCanvasAgg(fig)
    canvas.draw()

    (bar,) = [axis for axis in fig.axes if axis.get_gid() == "cbar"]
    assert bar.get_tightbbox(canvas.get_renderer()).x1 <= canvas.get_width_height()[0]


def test_pop_topoplot_component_pages_scale_each_map_to_own_absmax():
    eeg = create_test_eeg_with_ica(n_channels=6, n_samples=30, n_components=2)
    eeg["icawinv"] = np.column_stack([np.arange(1, 7) * 1.0, np.arange(1, 7) * 10.0])

    figures = pop_topoplot(
        eeg,
        typeplot=0,
        items=[1, 2],
        topotitle="component scale",
        rowcols=[1, 2],
        electrodes="off",
    )

    expected = []
    for index in range(2):
        _, zi, *_ = topoplot(eeg["icawinv"][:, index], eeg["chanlocs"], noplot="on")
        limit = float(np.nanmax(np.abs(zi))) * 1.05  # topoplot widens the color axis by EEGLAB's 5% margin
        expected.append((-limit, limit))
    clims = [axis.images[0].get_clim() for axis in figures[0].axes[:2]]
    np.testing.assert_allclose(clims[0], expected[0], rtol=1e-6)
    np.testing.assert_allclose(clims[1], expected[1], rtol=1e-6)
    assert not np.allclose(clims[0], clims[1])
    assert len(figures[0].axes) == 3
    plt.close(figures[0])


def _left_click(figure, axes):
    figure.canvas.draw()
    x, y = axes.transAxes.transform((0.5, 0.5))
    figure.canvas.callbacks.process(
        "button_press_event", MouseEvent("button_press_event", figure.canvas, x, y, button=1)
    )


@pytest.mark.parametrize("chanmatrix", [None, np.asarray([[1, 2, 0], [-3, 4, 5]])])
def test_pop_topoplot_click_enlarges_map_with_title(chanmatrix):
    eeg = create_test_eeg_with_ica(n_channels=6, n_samples=30, n_components=2)
    if chanmatrix is not None:
        eeg["chanmatrix"] = chanmatrix
    figures = pop_topoplot(eeg, typeplot=0, items=[1, 2], rowcols=[1, 3], electrodes="off")
    page = figures[0]
    map_axes, blank_axes, colorbar_axes = page.axes[1], page.axes[2], page.axes[3]
    before = set(plt.get_fignums())

    _left_click(page, blank_axes)
    _left_click(page, colorbar_axes)
    assert set(plt.get_fignums()) == before

    # A press made while the toolbar's zoom tool is on belongs to that tool.
    toolbar = NavigationToolbar2(page.canvas)
    toolbar.zoom()
    _left_click(page, map_axes)
    assert set(plt.get_fignums()) == before
    toolbar.zoom()

    _left_click(page, map_axes)
    created = set(plt.get_fignums()) - before
    assert len(created) == 1
    popup = plt.figure(next(iter(created)))
    np.testing.assert_allclose(popup.get_size_inches() * popup.dpi, [560, 420])
    assert popup.axes[0].get_title() == map_axes.get_title()
    np.testing.assert_array_equal(popup.axes[0].images[0].get_array(), map_axes.images[0].get_array())
    plt.close("all")


def test_pop_topoplot_item_text_parses_eeglab_colon_ranges():
    assert _parse_items_text("-100:50:0") == [-100.0, -50.0, 0.0]
    assert _parse_items_text("0.5:0.25:1") == [0.5, 0.75, 1.0]
    tenth_steps = _parse_items_text("0:0.1:1")
    assert len(tenth_steps) == 11
    assert tenth_steps[-1] == 1.0
    parsed = _parse_items_text("1:2 NaN 5")
    assert parsed[:2] == [1.0, 2.0]
    assert np.isnan(parsed[2])
    assert parsed[3] == 5.0


def test_pop_topoplot_latency_positions_use_matlab_rounding():
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=4)
    eeg["xmin"] = 0.0
    eeg["xmax"] = 3.0
    eeg["pnts"] = 4

    assert _latency_positions(eeg, np.array([500.0, 2500.0])).tolist() == [1, 3]


def test_parse_options_text_reads_matlab_literals():
    assert _parse_options_text("'plotchans', [1, 2, 3]")["plotchans"] == [1.0, 2.0, 3.0]
    assert _parse_options_text("'plotchans', [1; 2; 3]")["plotchans"] == [1.0, 2.0, 3.0]
    assert _parse_options_text("'title', 'a b, [1]'")["title"] == "a b, [1]"
    assert _parse_options_text("'emarker', {'.', 5, 'k'}")["emarker"] == [".", 5.0, "k"]
    emarker2 = _parse_options_text("'emarker2', {[1 2 3], 'o', 'r', 10, 1}")
    assert emarker2 == {"emarker2": [[1.0, 2.0, 3.0], "o", "r", 10.0, 1.0]}
    assert _parse_options_text("'plotchans', [1 2 [3 4]]")["plotchans"] == [1.0, 2.0, 3.0, 4.0]
    assert _parse_options_text("'title', 'it''s on'")["title"] == "it's on"
    assert _parse_options_text("'plotchans', []")["plotchans"] == []
    assert _parse_options_text("'electrodes', 'off', 'colorbar', 'off'") == {
        "electrodes": "off",
        "colorbar": "off",
    }


def test_parse_options_text_matches_matlab_eval_edges():
    assert _parse_options_text("'electrodes', 'off',") == {"electrodes": "off"}
    assert _parse_options_text("'plotchans', [1, 2, 3,]")["plotchans"] == [1.0, 2.0, 3.0]
    assert _parse_options_text("'emarker', {'.', 5,},")["emarker"] == [".", 5.0]
    assert _parse_options_text("'title', '100% done'")["title"] == "100% done"
    for bad in ("'plotchans', [1 2 {3 4}]", "'electrodes', 'off' % hide"):
        with pytest.raises(ValueError, match=r"pop_topoplot:.*'electrodes', 'off'") as caught:
            _parse_options_text(bad)
        assert bad in str(caught.value)


def test_pop_topoplot_option_text_forwards_emarker_and_rejects_unknown_options():
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=8, n_trials=1)

    figs = pop_topoplot(eeg, typeplot=1, items=[0], plot="off", **_parse_options_text("'emarker', {'s', 'b', 8, 2}"))
    try:
        ax = figs[0].axes[0]
        marker_col = next(c for c in ax.collections if isinstance(c, PathCollection))
        assert len(marker_col.get_offsets()) == 4
        assert np.asarray(marker_col.get_facecolor()).size == 0
        np.testing.assert_allclose(marker_col.get_edgecolor()[0], [0.0, 0.0, 1.0, 1.0])
        np.testing.assert_allclose(marker_col.get_sizes(), [64.0])
        np.testing.assert_allclose(marker_col.get_linewidth(), [2.0])
    finally:
        for fig in figs:
            plt.close(fig)

    figs = pop_topoplot(
        eeg,
        typeplot=1,
        items=[0],
        plot="off",
        **_parse_options_text("'emarker2', {[1 3], 'o', 'r', 12, 2}"),
    )
    try:
        ax = figs[0].axes[0]
        pcs = sorted((c for c in ax.collections if isinstance(c, PathCollection)), key=lambda c: c.get_zorder())
        assert len(pcs) == 2
        assert len(pcs[0].get_offsets()) == 2
        assert len(pcs[1].get_offsets()) == 2
        np.testing.assert_allclose(pcs[1].get_facecolor()[0], [1.0, 0.0, 0.0, 1.0])
        np.testing.assert_allclose(pcs[1].get_sizes(), [144.0])
        np.testing.assert_allclose(pcs[1].get_linewidth(), [2.0])
    finally:
        for fig in figs:
            plt.close(fig)

    with pytest.raises(ValueError, match=r"topoplot: Unknown input parameter 'foobar'"):
        pop_topoplot(eeg, typeplot=1, items=[0], plot="off", **_parse_options_text("'foobar', 1"))


def test_parse_options_text_names_unparsed_text():
    for bad in ("'emarker', {'.'", "'emarker2', {[1 2 3], 'o', 'r', 10, 1", "'plotchans', ???"):
        with pytest.raises(ValueError, match=r"pop_topoplot:.*'electrodes', 'off'") as caught:
            _parse_options_text(bad)
        assert bad in str(caught.value)


def test_pop_topoplot_option_text_plotchans_selects_those_channels():
    eeg = create_test_eeg_with_ica(n_channels=6, n_samples=8, n_trials=1)
    options = _parse_options_text("'plotchans', [1 2 3]")
    assert options["plotchans"] == [1.0, 2.0, 3.0]
    figures = pop_topoplot(eeg, typeplot=1, items=[0], plot="off", colorbar="off", **options)
    values = np.asarray(eeg["data"])[:, 0]
    _handle, expected, _plotrad, _xi, _yi = topoplot(
        values[:3],
        eeg["chanlocs"][:3],
        noplot="on",
        electrodes="off",
    )
    actual = np.asarray(figures[0].axes[0].images[0].get_array())
    np.testing.assert_allclose(actual, expected, equal_nan=True)
    plt.close(figures[0])


def test_pop_topoplot_gui_parses_eeglab_style_options():
    eeg = create_test_eeg_with_ica(n_channels=4, n_samples=20, n_components=4)

    class Renderer:
        def run(self, spec, initial_values=None):
            assert pop_topoplot_dialog_spec(eeg, typeplot=0).title == spec.title
            return {
                "items": "1:2",
                "topotitle": "components",
                "rowcols": "[1 2]",
                "plotdip": False,
                "options": "'electrodes', 'off', 'colorbar', 'off'",
            }

    figures, command = pop_topoplot(eeg, typeplot=0, renderer=Renderer(), return_com=True)

    assert len(figures) == 1
    assert "'typeplot', 0" in command
    assert "'items', [1 2]" in command
    assert "'colorbar', 'off'" in command
    plt.close(figures[0])


def test_topoplot_dialog_and_latency_label_round_halves_away_from_zero():
    eeg = {"xmin": 0.0005, "xmax": 1.0005, "nbchan": 1, "pnts": 4, "data": np.zeros((1, 4, 1))}
    texts = [control.string for control in pop_topoplot_dialog_spec(eeg).controls]
    assert any("1 to 1001 ms" in text for text in texts)
    _maps, labels = _erp_maps(eeg, np.array([2.5]))
    assert labels == ["3 ms"]
