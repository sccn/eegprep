"""Grouped STUDY measure plots.

The test_reference_* cases use eeglab_backend with a writable copy of the
suite STUDY. The Python statistics and grouping checks use generated data.
See tests/eeglab_tests/__init__.py for the EEGLAB and suite pins.
"""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from matplotlib import pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import pytest
from scipy.fft import fft
from scipy.signal import detrend
from scipy.stats import f, ttest_rel

from eegprep import (
    pop_erspparams,
    pop_statparams,
    pop_study,
    std_erpplot,
    std_erspplot,
    std_itcplot,
    std_precomp,
    std_specplot,
    std_stat,
)
from eegprep.functions.studyfunc._std_measureplot import _plot_grouped_images
from eegprep.functions.studyfunc._study_measure_cells import GroupedMeasure
from eegprep.functions.studyfunc.std_stat import StudyStatistics
from tests.eeglab_tests import assert_matlab_equal, eeglab_test, load_matlab_test_fixture
from tests.eeglab_tests.gui import close_reference_gui


STUDYFUNC_ROOT = "unittesting_studyfunc"


def _reference(wrapper: str, test: str):
    source = f"{STUDYFUNC_ROOT}/{wrapper}/studyfunc_{wrapper}_wrapperTest.m"
    return eeglab_test(source, test)


def _records(value):
    if isinstance(value, dict):
        return [value]
    if isinstance(value, list):
        return value
    return [{field: record[field] for field in value.dtype.names} for record in value.ravel(order="F")]


def _cell_row(*values):
    cells = np.empty((1, len(values)), dtype=object)
    for index, value in enumerate(values):
        cells[0, index] = value
    return cells


def _read_measure_study(backend, directory, filename="n400clustedit.study"):
    study, alleeg = backend("pop_loadstudy", filename=filename, filepath=str(directory), nargout=2)
    study = backend("std_checkset", study, alleeg)
    assert Path(study["filepath"]).is_relative_to(directory)
    assert all(Path(eeg["filepath"]).is_relative_to(directory) for eeg in _records(alleeg))
    return study, alleeg


def _close_measure_plot(backend, request):
    if request.config.getoption("--eeglab-backend") == "matlab":
        backend("close", nargout=0)
    else:
        plt.close()


def _assert_measure(actual, expected, tolerance=1e-4, sign_tolerance=None):
    # These source tests define their own strict absolute assertions, not near.m.
    difference = np.all(np.abs(np.asarray(actual) - expected) < tolerance)
    if sign_tolerance is not None:
        difference = difference or np.all(np.abs(np.asarray(actual) + expected) < sign_tolerance)
    assert difference, (
        f"Maximum absolute difference {np.max(np.abs(np.asarray(actual) - expected))}; "
        f"tolerance {tolerance}; shapes {np.shape(actual)}, {np.shape(expected)}"
    )


def _text(value):
    return str(np.asarray(value).item())


def _strmatch(value, cells):
    return np.array(
        [index for index, cell in enumerate(np.asarray(cells, dtype=object).ravel(order="F")) if _text(cell) == value],
        dtype=int,
    )


def _measure_channels(backend, alleeg):
    locations = backend("eeg_mergelocs", *(eeg["chanlocs"] for eeg in _records(alleeg)))
    channels = _records(locations)
    selected = np.random.default_rng(1).integers(len(channels))
    return locations, channels[selected]["labels"]


def _channel_oracle_eeg(backend, alleeg, locations):
    # The pinned reference selects EEGLAB's modern (>14) source branch:
    # datInds is 1, with all trials of ALLEEG(1), not a random legacy cell.
    eeg = _records(alleeg)[0].copy()
    trials = np.arange(1.0, np.asarray(eeg["trials"]).item() + 1)[None, :]
    eeg["data"] = backend("eeg_getdatact", eeg, "trialindices", trials)
    eeg["trials"] = float(eeg["data"].shape[2] if eeg["data"].ndim > 2 else 1)
    eeg["epoch"] = np.empty((0, 0))
    if np.asarray(eeg["nbchan"]).item() < len(_records(locations)):
        eeg = backend("eeg_interp", eeg, locations)
    return eeg


def _channel_case(study, design_index):
    first = _records(study["datasetinfo"])[0]
    cases = _records(_records(study["design"])[design_index]["cases"])[0]["value"]
    indices = _strmatch(first["subject"], cases)
    return indices, Path(first["filepath"]) / first["subject"]


def _component_case(study, alleeg, design_index, component_index, condition_index):
    cluster = _records(study["cluster"])[2]
    dataset_index = int(cluster["sets"][condition_index, component_index]) - 1
    component = np.asarray(cluster["comps"]).ravel(order="F")[component_index]
    info = _records(study["datasetinfo"])[dataset_index]
    variable = _records(_records(study["design"])[design_index]["variable"])[0]
    condition_positions = _strmatch(info["condition"], variable["value"])
    eeg = _records(alleeg)[dataset_index].copy()
    return eeg, component, info["condition"], int(condition_positions.item()), Path(info["filepath"]) / info["subject"]


def _cached_trials(cache, condition):
    return np.array(
        [index for index, trial in enumerate(_records(cache["trialinfo"])) if _text(trial["condition"]) == condition],
        dtype=int,
    )


def _spectral_oracle(backend, request, data, srate):
    # test_stdspecplot3/4: per-trial detrend, symmetric hamming2, FFT,
    # remove DC, then mean the single-trial log powers (not log mean power).
    # MATLAB's single-precision FFT and SciPy's differ beyond the source's
    # strict 1e-4 assertion. Validate the MATLAB lane with its own primitives.
    native = request.config.getoption("--eeglab-backend") == "matlab"
    detrended = backend("eegprep_test_detrend_trials", data) if native else detrend(data, axis=1)
    points = data.shape[1]
    window = 0.54 - 0.46 * np.cos(2 * np.pi * np.arange(points) / (points - 1))
    # MATLAB rounds the mixed single/double product, not the double window.
    windowed = (detrended * window.reshape((1, points) + (1,) * (data.ndim - 2))).astype(data.dtype)
    transformed = backend("fft", windowed, np.empty((0, 0)), 2.0) if native else fft(windowed, axis=1)
    frequencies = np.linspace(0, srate / 2, points // 2)[None, 1:]
    power = 10 * np.log10(np.abs(transformed[:, 1 : points // 2]) ** 2)
    return power.mean(axis=2) if power.ndim > 2 else power, frequencies


def _timef_cache_options(cache):
    entries = cache["parameters"].ravel(order="F")
    parameters = {_text(entries[index]): entries[index + 1] for index in range(0, len(entries), 2)}
    cycles = parameters.pop("cycles")
    return cycles, tuple(value for pair in parameters.items() for value in pair)


def _time_limits(eeg):
    return np.array([[np.asarray(eeg["xmin"]).item(), np.asarray(eeg["xmax"]).item()]]) * 1000


def _legacy_ersp_version_guard(backend, maximum):
    version = backend("eeg_getversion")
    try:
        number = float(version[:2])
    except ValueError:
        number = np.nan  # MATLAB str2double returns NaN for nonnumeric text.
    newer = number > maximum
    # The source checks isnan on the comparison result, not on number.
    if np.isnan(newer) or version[0] == "d":
        newer = True
    return newer


def _legacy_ersp_skip_design(version, design):
    if version[0] != "9":
        return False
    variables = _records(design["variable"])
    skip = False
    for variable in (variables[1], variables[0]):
        values = variable["value"].ravel(order="F")
        if any(np.asarray(value).dtype == object for value in values):
            skip = True
    for variable in variables[:2]:
        values = variable["value"].ravel(order="F")
        if values.size and np.asarray(values[0]).dtype.kind in "iufc":
            if any(max(np.asarray(value).shape, default=1) > 1 for value in values):
                skip = True
    if any(np.asarray(cell["trials"].flat[0]).size == 0 for cell in _records(design["cell"])):
        skip = True
    return skip


def _legacy_isequal(first, second):
    try:
        assert_matlab_equal(first, second)
    except AssertionError:
        return False
    return True


def _legacy_variable_position(value, variable):
    if np.asarray(value).size == 0 or isinstance(value, str) and not value:
        return 0
    if isinstance(value, str) or np.asarray(value).dtype.kind in "US":
        return int(_strmatch(_text(value), variable["value"]).item())
    return int(
        np.flatnonzero([_legacy_isequal(candidate, value) for candidate in variable["value"].ravel(order="F")]).item()
    )


def _legacy_index_last(value, index, dimensions):
    # MATLAB supplies implicit trailing singleton axes, collapses any further
    # axes into the last subscript, and omits trailing singleton output axes.
    shape = (*value.shape, *((1,) * max(0, dimensions - value.ndim)))
    indexed = np.take(value.reshape((*shape[: dimensions - 1], -1), order="F"), index, axis=dimensions - 1)
    while indexed.ndim > 2 and indexed.shape[-1] == 1:
        indexed = indexed[..., 0]
    return indexed


def _legacy_ersp_merge_trials(backend, alleeg, datasets, trials, *, locations=None, component=None):
    merged = None
    for position, dataset in enumerate(np.asarray(datasets).ravel(order="F")):
        eeg = deepcopy(_records(alleeg)[int(dataset) - 1])
        options = () if component is None else ("component", component)
        eeg["data"] = backend("eeg_getdatact", eeg, *options, "trialindices", trials.ravel(order="F")[position])
        eeg["trials"] = float(eeg["data"].shape[2] if eeg["data"].ndim > 2 else 1)
        eeg["epoch"] = np.empty((0, 0))
        if locations is not None and np.asarray(eeg["nbchan"]).item() < len(_records(locations)):
            eeg = backend("eeg_interp", eeg, locations)
        merged = eeg if merged is None else backend("pop_mergeset", merged, eeg)
    return merged


def _assert_legacy_component_measure(first, second):
    first, second = np.asarray(first).ravel(order="F"), np.asarray(second).ravel(order="F")
    # Preserve division by zero/NaN behavior in the source's relative assertion.
    with np.errstate(divide="ignore", invalid="ignore"):
        assert np.max(np.abs(first - second) / np.abs(first)) < 1e-3


@pytest.mark.slow
@pytest.mark.gui
@pytest.mark.parametrize("eeglab_writable_study", ["teststudy2"], indirect=True)
@_reference("std_erspplot", "test_test_std_erspplot2")
def test_reference_std_erspplot_legacy_channel_cache(eeglab_backend, eeglab_writable_study, request):
    excluded_version = _legacy_ersp_version_guard(eeglab_backend, 13)
    request.node.user_properties.append(("eeglab_source_body_entered", not excluded_version))
    if excluded_version:
        return
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study, "stern2s.study")
    locations = eeglab_backend("eeg_mergelocs", *(eeg["chanlocs"] for eeg in _records(alleeg)))
    rng = np.random.default_rng()
    channel = _records(locations)[int(np.ceil(rng.random() * len(_records(locations)))) - 1]["labels"]
    version = eeglab_backend("eeg_getversion")
    cycles = np.array([[3.0, 0.8]])
    for design_index in range(len(_records(study["design"]))):
        design = _records(study["design"])[design_index]
        if _legacy_ersp_skip_design(version, design):
            continue
        cell_index = int(np.ceil(rng.random() * len(_records(design["cell"])))) - 1
        cell = _records(design["cell"])[cell_index]
        datasets, trials = cell["dataset"], cell["trials"]
        variables = _records(design["variable"])
        positions = tuple(
            _legacy_variable_position(value, variable)
            for value, variable in zip(cell["value"].ravel(order="F")[:2], variables[:2], strict=True)
        )
        cases = _strmatch(_text(cell["case"]), design["cases"]["value"])
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "channels",
            "recompute",
            "on",
            "interp",
            "on",
            "ersp",
            "on",
            "erspparams",
            _cell_row("cycles", cycles, "nfreqs", 10.0, "ntimesout", 10.0, "baseline", np.nan),
            nargout=2,
        )
        study, cells, times, frequencies = eeglab_backend(
            "std_erspplot",
            study,
            alleeg,
            "channels",
            _cell_row(channel),
            "freqrange",
            np.empty((0, 0)),
            "timerange",
            np.empty((0, 0)),
            "subbaseline",
            "off",
            "topotime",
            np.empty((0, 0)),
            "topofreq",
            np.empty((0, 0)),
            nargout=4,
        )
        _close_measure_plot(eeglab_backend, request)
        values = cells[positions]
        if values.size and cases.size and np.all(cases < values.shape[1]):
            cell = _records(_records(study["design"])[design_index]["cell"])[cell_index]
            cache = load_matlab_test_fixture(_text(cell["filebase"]) + ".datersp")
            channel_index = int(_strmatch(_text(channel), cache["chanlabels"]).item())
            cached = cache[f"chan{channel_index + 1}_ersp"]
            plotted = _legacy_index_last(values, cases, 4)
            eeg = _legacy_ersp_merge_trials(eeglab_backend, alleeg, datasets, trials, locations=locations)
            channel_indices = _strmatch(
                _text(channel), _cell_row(*(loc["labels"] for loc in _records(eeg["chanlocs"])))
            )
            recomputed, _itc, _base, oracle_times, oracle_frequencies, _eboot, _iboot, _coefficients = eeglab_backend(
                "newtimef",
                eeg["data"][channel_indices],
                eeg["pnts"],
                _time_limits(eeg),
                eeg["srate"],
                cycles,
                "freqscale",
                "log",
                "nfreqs",
                10.0,
                "ntimesout",
                10.0,
                "baseline",
                np.nan,
                "freqs",
                np.array([[3.0, np.asarray(eeg["srate"]).item() / 2]]),
                nargout=8,
            )
            _close_measure_plot(eeglab_backend, request)
            _assert_measure(times, oracle_times, tolerance=1e-3)
            _assert_measure(frequencies, oracle_frequencies, tolerance=1e-3)
            _assert_measure(cached, plotted, tolerance=1e-3)
            _assert_measure(cached, recomputed, tolerance=1e-3)


@pytest.mark.slow
@pytest.mark.gui
@pytest.mark.parametrize("eeglab_writable_study", ["teststudy2"], indirect=True)
@_reference("std_erspplot", "test_test_std_erspplot3")
def test_reference_std_erspplot_legacy_component_cache(eeglab_backend, eeglab_writable_study, request):
    excluded_version = _legacy_ersp_version_guard(eeglab_backend, 14)
    request.node.user_properties.append(("eeglab_source_body_entered", not excluded_version))
    if excluded_version:
        return
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study, "stern2s.study")
    eeglab_backend("eeg_mergelocs", *(eeg["chanlocs"] for eeg in _records(alleeg)))
    rng = np.random.default_rng()
    cluster_index = int(np.ceil(rng.random() * len(_records(study["cluster"])))) - 1
    version = eeglab_backend("eeg_getversion")
    cycles = np.array([[3.0, 0.8]])
    for design_index in range(len(_records(study["design"]))):
        if _legacy_ersp_skip_design(version, _records(study["design"])[design_index]):
            continue
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        design = _records(study["design"])[design_index]
        cell_index = int(np.ceil(rng.random() * len(_records(design["cell"])))) - 1
        cell = _records(design["cell"])[cell_index]
        cluster = _records(study["cluster"])[cluster_index]
        dataset = np.asarray(cell["dataset"]).ravel(order="F")[0]
        if not np.flatnonzero(cluster["sets"].ravel(order="F") == dataset).size:
            continue
        values = cell["value"].ravel(order="F")[:2]
        component_offset = 0
        for current_cell in _records(design["cell"])[: cell_index + 1]:
            current_values = current_cell["value"].ravel(order="F")[:2]
            if all(_legacy_isequal(a, b) for a, b in zip(current_values, values, strict=True)):
                dataset = np.asarray(current_cell["dataset"]).ravel(order="F")[0]
                set_indices = np.flatnonzero(cluster["sets"].T.ravel(order="F") == dataset)
                set_indices = set_indices % cluster["sets"].shape[1]
                if set_indices.size:
                    component_offset += set_indices.size
                    sets = np.full((1, set_indices.size), float(cell_index + 1))
                    components = cluster["comps"].ravel(order="F")[set_indices][None, :]
        positions = tuple(
            _legacy_variable_position(value, variable)
            for value, variable in zip(values, _records(design["variable"])[:2], strict=True)
        )
        all_indices, set_indices = cluster["allinds"][positions], cluster["setinds"][positions]
        selection = slice(component_offset - components.size, component_offset)
        _assert_legacy_component_measure(all_indices.ravel(order="F")[selection], components)
        _assert_legacy_component_measure(set_indices.ravel(order="F")[selection], sets)
        component_index = int(np.ceil(rng.random() * all_indices.size)) - 1
        component = all_indices.ravel(order="F")[component_index]
        selected_cell = int(set_indices.ravel(order="F")[component_index]) - 1
        cell = _records(design["cell"])[selected_cell]
        datasets, trials = cell["dataset"], cell["trials"]
        if all(np.asarray(trial).size == 0 for trial in trials.ravel(order="F")):
            continue
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "components",
            "recompute",
            "on",
            "ersp",
            "on",
            "erspparams",
            _cell_row("cycles", cycles, "nfreqs", 10.0, "ntimesout", 10.0, "baseline", np.nan),
            nargout=2,
        )
        study, cells, times, frequencies = eeglab_backend(
            "std_erspplot",
            study,
            alleeg,
            "clusters",
            float(cluster_index + 1),
            "timerange",
            np.empty((0, 0)),
            "freqrange",
            np.empty((0, 0)),
            "subbaseline",
            "off",
            "topotime",
            np.empty((0, 0)),
            "topofreq",
            np.empty((0, 0)),
            nargout=4,
        )
        _close_measure_plot(eeglab_backend, request)
        plotted = _legacy_index_last(cells[positions], component_index, 3)
        cell = _records(_records(study["design"])[design_index]["cell"])[selected_cell]
        cache = load_matlab_test_fixture(_text(cell["filebase"]) + ".icaersp")
        cached = cache[f"comp{int(component)}_ersp"]
        eeg = _legacy_ersp_merge_trials(eeglab_backend, alleeg, datasets, trials, component=component)
        recomputed, _itc, _base, oracle_times, oracle_frequencies, _eboot, _iboot, _coefficients = eeglab_backend(
            "newtimef",
            eeg["data"],
            eeg["pnts"],
            _time_limits(eeg),
            eeg["srate"],
            cycles,
            "freqscale",
            "log",
            "nfreqs",
            10.0,
            "ntimesout",
            10.0,
            "baseline",
            np.nan,
            "freqs",
            np.array([[3.0, np.asarray(eeg["srate"]).item() / 2]]),
            nargout=8,
        )
        _close_measure_plot(eeglab_backend, request)
        _assert_legacy_component_measure(times, oracle_times)
        _assert_legacy_component_measure(frequencies, oracle_frequencies)
        _assert_legacy_component_measure(cached, plotted)
        _assert_legacy_component_measure(cached, recomputed)


@pytest.mark.slow
@_reference("std_erspplot", "test_test_std_erspplot2_2")
@pytest.mark.gui
def test_reference_std_erspplot_channel_cache(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    locations, channel = _measure_channels(eeglab_backend, alleeg)
    cycles = np.array([[3.0, 0.8]])
    for design_index in range(len(_records(study["design"]))):
        cases, filebase = _channel_case(study, design_index)
        trials = int(np.asarray(_records(alleeg)[0]["trials"]).item())
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        parameters = _cell_row(
            "cycles", cycles, "nfreqs", 10.0, "ntimesout", 10.0, "baseline", np.nan, "verbose", "off"
        )
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "channels",
            "savetrials",
            "on",
            "recompute",
            "on",
            "interp",
            "on",
            "ersp",
            "on",
            "erspparams",
            parameters,
            nargout=2,
        )
        study, cells, times, frequencies = eeglab_backend(
            "std_erspplot", study, alleeg, "channels", _cell_row(channel), nargout=4
        )
        _close_measure_plot(eeglab_backend, request)
        values = cells[1, 0]
        if values.size and cases.size and np.all(cases < values.shape[1]):
            plotted = values[:, :, 0, int(cases.item())]
            cache = load_matlab_test_fixture(str(filebase) + ".dattimef")
            channel_index = int(_strmatch(channel, cache["labels"]).item())
            cached_cycles, cached_options = _timef_cache_options(cache)
            precomputed = {
                "tfdata": cache[f"chan{channel_index + 1}"][:, :, :trials],
                "times": times,
                "freqs": frequencies,
                "recompute": "ersp",
            }
            first = _records(alleeg)[0]
            cached = eeglab_backend(
                "newtimef",
                np.empty((0, 0)),
                first["pnts"],
                _time_limits(first),
                1.0,
                cached_cycles,
                "precomputed",
                precomputed,
                "verbose",
                "off",
                *cached_options,
            )
            eeg = _channel_oracle_eeg(eeglab_backend, alleeg, locations)
            labels = _cell_row(*(location["labels"] for location in _records(eeg["chanlocs"])))
            channel_index = int(_strmatch(channel, labels).item())
            frequencies_arg = np.array([[3.0, np.asarray(eeg["srate"]).item() / 2]])
            options = (
                "freqscale",
                "log",
                "nfreqs",
                10.0,
                "ntimesout",
                10.0,
                "baseline",
                np.nan,
                "freqs",
                frequencies_arg,
            )
            recomputed, _itc, _base, oracle_times, oracle_frequencies, _eboot, _iboot, coefficients = eeglab_backend(
                "newtimef",
                eeg["data"][channel_index : channel_index + 1],
                eeg["pnts"],
                _time_limits(eeg),
                eeg["srate"],
                cycles,
                *options,
                nargout=8,
            )
            _close_measure_plot(eeglab_backend, request)
            precomputed = {
                "tfdata": coefficients,
                "times": oracle_times,
                "freqs": oracle_frequencies,
                "recompute": "ersp",
            }
            cached_recomputed, _itc, _base, oracle_times, oracle_frequencies, _eboot, _iboot, _coefficients = (
                eeglab_backend(
                    "newtimef",
                    np.empty((0, 0)),
                    eeg["pnts"],
                    _time_limits(eeg),
                    eeg["srate"],
                    cycles,
                    "precomputed",
                    precomputed,
                    "plotersp",
                    "off",
                    "plotitc",
                    "off",
                    *options,
                    nargout=8,
                )
            )
            _close_measure_plot(eeglab_backend, request)
            _assert_measure(times, oracle_times, tolerance=1e-3)
            _assert_measure(frequencies, oracle_frequencies, tolerance=1e-3)
            _assert_measure(cached, plotted, tolerance=1e-3)
            _assert_measure(cached, recomputed, tolerance=1e-3)
            _assert_measure(cached, cached_recomputed, tolerance=1e-3)


@pytest.mark.slow
@_reference("std_erspplot", "test_test_std_erspplot3_2")
@pytest.mark.gui
def test_reference_std_erspplot_component_cache(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    _measure_channels(eeglab_backend, alleeg)
    cycles = np.array([[3.0, 0.8]])
    for design_index in range(len(_records(study["design"]))):
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        parameters = _cell_row(
            "cycles", cycles, "nfreqs", 10.0, "ntimesout", 10.0, "baseline", np.nan, "verbose", "off"
        )
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "components",
            "savetrials",
            "on",
            "recompute",
            "on",
            "interp",
            "on",
            "ersp",
            "on",
            "erspparams",
            parameters,
            nargout=2,
        )
        study, cells, times, frequencies = eeglab_backend("std_erspplot", study, alleeg, "clusters", 3.0, nargout=4)
        _close_measure_plot(eeglab_backend, request)
        eeg, component, condition, condition_index, filebase = _component_case(study, alleeg, design_index, 1, 1)
        plotted = cells.ravel(order="F")[condition_index][:, :, 1]
        cache = load_matlab_test_fixture(str(filebase) + ".icatimef")
        cached_cycles, cached_options = _timef_cache_options(cache)
        precomputed = {
            "tfdata": cache[f"comp{int(component)}"][:, :, _cached_trials(cache, condition)],
            "times": times,
            "freqs": frequencies,
            "recompute": "ersp",
        }
        cached = eeglab_backend(
            "newtimef",
            np.empty((0, 0)),
            eeg["pnts"],
            _time_limits(eeg),
            1.0,
            cached_cycles,
            "precomputed",
            precomputed,
            "verbose",
            "off",
            *cached_options,
        )
        trials = np.arange(1.0, np.asarray(eeg["trials"]).item() + 1)[None, :]
        data = eeglab_backend("eeg_getdatact", eeg, "component", component, "trialindices", trials)
        recomputed, _itc, _base, oracle_times, _oracle_frequencies, _eboot, _iboot, _coefficients = eeglab_backend(
            "newtimef",
            data,
            eeg["pnts"],
            _time_limits(eeg),
            eeg["srate"],
            cycles,
            "freqscale",
            "log",
            "nfreqs",
            10.0,
            "ntimesout",
            10.0,
            "baseline",
            np.nan,
            "freqs",
            np.array([[3.0, np.asarray(eeg["srate"]).item() / 2]]),
            nargout=8,
        )
        _close_measure_plot(eeglab_backend, request)
        if np.sign(plotted.flat[0]) != np.sign(cached.flat[0]):
            plotted = -plotted
        _assert_measure(times, oracle_times, sign_tolerance=1e-4)
        _assert_measure(cached, plotted, sign_tolerance=1e-4)
        _assert_measure(cached, recomputed, sign_tolerance=1e-4)


@pytest.mark.slow
@_reference("std_erpplot", "test_test_stderpplot2")
@pytest.mark.gui
def test_reference_std_erpplot_channel_cache(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    locations, channel = _measure_channels(eeglab_backend, alleeg)
    for design_index in range(len(_records(study["design"]))):
        cases, filebase = _channel_case(study, design_index)
        trials = int(np.asarray(_records(alleeg)[0]["trials"]).item())
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "channels",
            "savetrials",
            "on",
            "recompute",
            "on",
            "interp",
            "on",
            "erp",
            "on",
            "erpparams",
            _cell_row("rmbase", np.empty((0, 0))),
            nargout=2,
        )
        study, cells, times = eeglab_backend("std_erpplot", study, alleeg, "channels", _cell_row(channel), nargout=3)
        _close_measure_plot(eeglab_backend, request)
        values = cells[1, 0]
        if values.size and cases.size and np.all(cases < values.shape[1]):
            cache = load_matlab_test_fixture(str(filebase) + ".daterp")
            channel_index = int(_strmatch(channel, cache["labels"]).item())
            cached = cache[f"chan{channel_index + 1}"][:, :trials].mean(axis=1, keepdims=True).T
            plotted = values[:, cases].T
            eeg = _channel_oracle_eeg(eeglab_backend, alleeg, locations)
            labels = _cell_row(*(location["labels"] for location in _records(eeg["chanlocs"])))
            channel_index = int(_strmatch(channel, labels).item())
            recomputed = eeg["data"].mean(axis=2)[channel_index : channel_index + 1]
            _assert_measure(times, eeg["times"])
            _assert_measure(cached, plotted)
            _assert_measure(cached, recomputed)


@pytest.mark.slow
@_reference("std_erpplot", "test_test_stderpplot3")
@pytest.mark.gui
def test_reference_std_erpplot_component_cache(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    _measure_channels(eeglab_backend, alleeg)  # Source also merges/selects a channel here.
    for design_index in range(len(_records(study["design"]))):
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "components",
            "savetrials",
            "on",
            "recompute",
            "on",
            "interp",
            "on",
            "scalp",
            "on",
            "erp",
            "on",
            "erpparams",
            _cell_row("rmbase", np.empty((0, 0))),
            nargout=2,
        )
        study, cells, times = eeglab_backend("std_erpplot", study, alleeg, "clusters", 3.0, nargout=3)
        _close_measure_plot(eeglab_backend, request)
        eeg, component, condition, condition_index, filebase = _component_case(study, alleeg, design_index, 1, 1)
        plotted = cells.ravel(order="F")[condition_index][:, 1:2].T
        cache = load_matlab_test_fixture(str(filebase) + ".icaerp")
        cached = cache[f"comp{int(component)}"][:, _cached_trials(cache, condition)].mean(axis=1, keepdims=True).T
        trials = np.arange(1.0, np.asarray(eeg["trials"]).item() + 1)[None, :]
        data = eeglab_backend("eeg_getdatact", eeg, "component", component, "trialindices", trials)
        recomputed = data.mean(axis=2)
        if np.sign(plotted.flat[0]) != np.sign(cached.flat[0]):
            plotted = -plotted
        _assert_measure(times, eeg["times"], sign_tolerance=1e-4)
        _assert_measure(cached, plotted, sign_tolerance=1e-4)
        _assert_measure(cached, recomputed, sign_tolerance=1e-4)


@pytest.mark.slow
@_reference("std_specplot", "test_test_stdspecplot3")
@pytest.mark.gui
def test_reference_std_specplot_channel_cache(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    locations, channel = _measure_channels(eeglab_backend, alleeg)
    for design_index in range(len(_records(study["design"]))):
        cases, filebase = _channel_case(study, design_index)
        trials = int(np.asarray(_records(alleeg)[0]["trials"]).item())
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "channels",
            "savetrials",
            "on",
            "recompute",
            "on",
            "interp",
            "on",
            "spec",
            "on",
            "specparams",
            _cell_row("specmode", "fft"),
            nargout=2,
        )
        study, cells, frequencies = eeglab_backend(
            "std_specplot", study, alleeg, "channels", _cell_row(channel), nargout=3
        )
        _close_measure_plot(eeglab_backend, request)
        values = cells[1, 0]
        if values.size and cases.size and np.all(cases < values.shape[1]):
            cache = load_matlab_test_fixture(str(filebase) + ".datspec")
            channel_index = int(_strmatch(channel, cache["labels"]).item())
            cached = cache[f"chan{channel_index + 1}"][:, :trials].mean(axis=1, keepdims=True).T
            plotted = values[:, cases].T
            eeg = _channel_oracle_eeg(eeglab_backend, alleeg, locations)
            recomputed, oracle_frequencies = _spectral_oracle(
                eeglab_backend, request, eeg["data"], np.asarray(eeg["srate"]).item()
            )
            labels = _cell_row(*(location["labels"] for location in _records(eeg["chanlocs"])))
            channel_index = int(_strmatch(channel, labels).item())
            _assert_measure(frequencies, oracle_frequencies)
            _assert_measure(cached, plotted)
            _assert_measure(cached, recomputed[channel_index : channel_index + 1])


@pytest.mark.slow
@_reference("std_specplot", "test_test_stdspecplot4")
@pytest.mark.gui
def test_reference_std_specplot_component_cache(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    eeglab_backend("eeg_mergelocs", *(eeg["chanlocs"] for eeg in _records(alleeg)))
    for design_index in range(len(_records(study["design"]))):
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            "components",
            "savetrials",
            "on",
            "recompute",
            "on",
            "spec",
            "on",
            "specparams",
            _cell_row("specmode", "fft"),
            nargout=2,
        )
        study, cells, frequencies = eeglab_backend("std_specplot", study, alleeg, "clusters", 3.0, nargout=3)
        _close_measure_plot(eeglab_backend, request)
        eeg, component, condition, condition_index, filebase = _component_case(study, alleeg, design_index, 4, 0)
        plotted = cells.ravel(order="F")[condition_index][:, 4:5].T
        cache = load_matlab_test_fixture(str(filebase) + ".icaspec")
        cached = cache[f"comp{int(component)}"][:, _cached_trials(cache, condition)].mean(axis=1, keepdims=True).T
        trials = np.arange(1.0, np.asarray(eeg["trials"]).item() + 1)[None, :]
        data = eeglab_backend("eeg_getdatact", eeg, "component", component, "trialindices", trials)
        recomputed, oracle_frequencies = _spectral_oracle(
            eeglab_backend, request, data, np.asarray(eeg["srate"]).item()
        )
        _assert_measure(frequencies, oracle_frequencies, tolerance=1e-3, sign_tolerance=1e-4)
        _assert_measure(cached, plotted, tolerance=1e-3, sign_tolerance=1e-4)
        _assert_measure(cached, recomputed, tolerance=1e-3, sign_tolerance=1e-4)


@pytest.mark.slow
@pytest.mark.parametrize("eeglab_writable_study", ["teststudy2"], indirect=True)
@_reference("std_erpplot", "test_test_std_erpplot")
@pytest.mark.gui
def test_reference_std_erpplot_design_sweep(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study, "stern2s.study")
    locations = _records(_records(alleeg)[0]["chanlocs"])[2:9]
    channels = (_cell_row(*(location["labels"] for location in locations)), _cell_row("AF3"))
    together = ("apart", "together")
    stats = ("on", "off")
    effects = ("main", "marginal")
    for design_index in range(7, len(_records(study["design"]))):
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        variables = _records(_records(study["design"])[design_index]["variable"])
        if len(variables) < 2:
            continue  # The original source explicitly omits single-variable designs.
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            _cell_row(),
            "interp",
            "on",
            "allcomps",
            "on",
            "recompute",
            "on",
            "erp",
            "on",
            nargout=2,
        )
        count = 2 if np.asarray(variables[1]["value"]).size > 1 else 1
        for channel in channels:
            for subjects in ("off", "on"):
                for group_layout in together[:count]:
                    for condition_layout in together[:count]:
                        for condition_stats in stats[:count]:
                            for _source_s2 in range(2):
                                # The source has two nested loops both named s2.
                                for group_index in range(count):
                                    options = (
                                        "channels",
                                        channel,
                                        "plotsubjects",
                                        subjects,
                                        "condstats",
                                        condition_stats,
                                        "groupstats",
                                        stats[group_index],
                                        "plotgroups",
                                        group_layout,
                                        "plotconditions",
                                        condition_layout,
                                    )
                                    study = eeglab_backend("std_erpplot", study, alleeg, *options, "threshold", np.nan)
                                    if condition_stats == "on" or stats[group_index] == "on":
                                        study = eeglab_backend(
                                            "std_erpplot",
                                            study,
                                            alleeg,
                                            "effect",
                                            effects[group_index],
                                            *options,
                                            "threshold",
                                            0.05,
                                        )
                                    _close_measure_plot(eeglab_backend, request)
                                    _close_measure_plot(eeglab_backend, request)


@pytest.mark.slow
@pytest.mark.parametrize("eeglab_writable_study", ["teststudy2"], indirect=True)
@_reference("std_specplot", "test_test_std_specplot2")
@pytest.mark.gui
def test_reference_std_specplot_design_sweep(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study, "stern2s.study")
    locations = _records(_records(alleeg)[0]["chanlocs"])[2:9]
    channels = (_cell_row(*(location["labels"] for location in locations)), _cell_row("AF3"))
    together = ("apart", "together")
    stats = ("off", "on")
    for design_index in range(7, len(_records(study["design"]))):
        study = eeglab_backend("std_selectdesign", study, alleeg, float(design_index + 1))
        study, alleeg = eeglab_backend(
            "std_precomp",
            study,
            alleeg,
            _cell_row(),
            "interp",
            "on",
            "allcomps",
            "on",
            "recompute",
            "on",
            "spec",
            "on",
            "specparams",
            _cell_row("specmode", "fft"),
            nargout=2,
        )
        variables = _records(_records(study["design"])[design_index]["variable"])
        count = 2 if np.asarray(variables[1]["value"]).size > 1 else 1
        for channel in channels:
            for subjects in ("off", "on"):
                for group_layout in together[:count]:
                    for condition_layout in together[:count]:
                        for condition_stats in stats[:count]:
                            for group_stats in stats[:count]:
                                options = (
                                    "channels",
                                    channel,
                                    "plotsubjects",
                                    subjects,
                                    "condstats",
                                    condition_stats,
                                    "groupstats",
                                    group_stats,
                                    "plotgroups",
                                    group_layout,
                                    "plotconditions",
                                    condition_layout,
                                )
                                study = eeglab_backend("std_specplot", study, alleeg, *options, "threshold", np.nan)
                                if condition_stats == "on" or group_stats == "on":
                                    study = eeglab_backend("std_specplot", study, alleeg, *options, "threshold", 0.05)
                                _close_measure_plot(eeglab_backend, request)
                                _close_measure_plot(eeglab_backend, request)


def _factorial_study(*, n_channels: int = 6, n_components: int = 2) -> tuple[dict, list[dict]]:
    datasets = []
    srate = 64.0
    pnts = 64
    trials = 4
    seconds = np.arange(pnts, dtype=float) / srate
    for group_index, group in enumerate(("control", "patient")):
        for subject_index in range(2):
            subject = f"{group[0].upper()}{subject_index + 1:02d}"
            subject_shift = 0.025 * (subject_index + 1)
            for condition_index, condition in enumerate(("standard", "target")):
                condition_shift = condition_index * (0.35 + 0.04 * subject_index)
                amplitude = 1.0 + 0.2 * group_index + 0.1 * condition_index + subject_shift
                data = np.empty((n_channels, pnts, trials), dtype=float)
                activations = np.empty((n_components, pnts, trials), dtype=float)
                for trial in range(trials):
                    phase = trial * np.pi / 12
                    for channel in range(n_channels):
                        data[channel, :, trial] = (
                            amplitude * np.sin(2 * np.pi * (6 + channel) * seconds + phase)
                            + condition_shift
                            + 0.15 * group_index
                        )
                    for component in range(n_components):
                        activations[component, :, trial] = (amplitude + 0.1 * component) * np.sin(
                            2 * np.pi * (8 + 2 * component) * seconds + phase
                        ) + condition_shift
                mixing = np.zeros((n_channels, n_components), dtype=float)
                mixing[:n_components] = np.eye(n_components)
                if group_index == 1 and subject_index == 1 and condition_index == 1:
                    mixing[:, 0] *= -1
                weights = np.zeros((n_components, n_channels), dtype=float)
                weights[:, :n_components] = np.eye(n_components)
                chanlocs = []
                for channel in range(n_channels):
                    angle = 2 * np.pi * channel / n_channels
                    chanlocs.append(
                        {
                            "labels": f"Ch{channel + 1}",
                            "theta": float(np.degrees(angle)),
                            "radius": 0.4,
                            "X": float(np.cos(angle)),
                            "Y": float(np.sin(angle)),
                            "Z": 0.0,
                        }
                    )
                datasets.append(
                    {
                        "setname": f"{subject}_{condition}",
                        "subject": subject,
                        "condition": condition,
                        "group": group,
                        "session": 1,
                        "run": 1,
                        "data": data,
                        "nbchan": n_channels,
                        "pnts": pnts,
                        "trials": trials,
                        "srate": srate,
                        "xmin": 0.0,
                        "xmax": float(seconds[-1]),
                        "times": seconds * 1000.0,
                        "chanlocs": chanlocs,
                        "icaact": activations,
                        "icawinv": mixing,
                        "icaweights": weights,
                        "icasphere": np.eye(n_channels),
                        "icachansind": list(range(n_channels)),
                        "event": [],
                        "urevent": [],
                        "epoch": [{} for _trial in range(trials)],
                        "etc": {},
                    }
                )
    return pop_study(None, datasets, name="Deterministic 2 x 2 study")


@pytest.fixture(scope="module")
def component_measures():
    grid = {"cycles": 0, "padratio": 4, "freqs": [8, 28], "nfreqs": 6, "freqscale": "linear", "timesout": 10}
    study, alleeg = std_precomp(
        *_factorial_study(), "components", erp="on", spec="on", ersp="on", itc="on", erspparams=grid
    )
    return pop_statparams(study, condstats="on", method="param"), alleeg


_SELECTED = "No statistics for single subject/component"
_LINE_SELECTED = _SELECTED + ", to get statistics compute single-trial measures"
_SINGLE = "Statistics cannot be computed for single component"


@pytest.mark.parametrize("plot", [std_erspplot, std_itcplot, std_erpplot, std_specplot])
@pytest.mark.parametrize(
    "selection, tf_messages, line_messages",
    [
        ({"components": [1]}, [_SELECTED, _SINGLE], [_LINE_SELECTED]),
        ({"components": [1, 2]}, [_SELECTED], [_LINE_SELECTED]),
        ({"components": [1], "singletrials": "on"}, [_SINGLE], []),
        ({"components": [1, 2], "singletrials": "on"}, [], []),
        ({"subject": "C01"}, [_SELECTED], [_LINE_SELECTED]),
        ({"clusters": [1, 1]}, [], []),
        ({}, [], []),
        ({"components": "all"}, [], []),
    ],
)
def test_component_statistics(component_measures, caplog, plot, selection, tf_messages, line_messages):
    study, alleeg = component_measures
    stored = deepcopy(study["etc"]["statistics"])
    options = {"clusters": [1], "noplot": "on", "return_stats": True, **selection}
    caplog.clear()
    result = plot(study, alleeg, condstats="on", **options)
    messages = tf_messages if plot in (std_erspplot, std_itcplot) else line_messages
    disabled = messages or "clusters" in selection
    assert tuple(map(len, result[-4:-1])) == ((0, 0, 0) if disabled else (0, 2, 3))
    assert caplog.messages == messages
    np.testing.assert_equal(study["etc"]["statistics"], stored)
    if selection == {"components": [1]}:
        without_stats = plot(study, alleeg, condstats="off", **options)
        np.testing.assert_equal(result[1], without_stats[1])


@pytest.mark.gui
@pytest.mark.parametrize("datatype, peak", [("ersp", 5.9205845018010743), ("itc", 0.89205845018010732)])
@pytest.mark.parametrize("subjects", [False, True])
def test_shared_clim(datatype, peak, subjects):
    # Unmasked std_plottf CLim from EEGLAB a34ef4e4b, MATLAB R2025b.
    fixture = load_matlab_test_fixture(Path(__file__).parent / "matlab" / "std_plottf_maskdata_reference.mat")
    cells = fixture[datatype].tolist()
    cases = [["S1", "S2", "S3"], ["S4", "S5", "S6"]]
    grouped = GroupedMeasure(cells, ["C1", "C2"], ["G1", "G2"], [cases, cases])
    figure = _plot_grouped_images(
        grouped,
        datatype,
        fixture["times"].ravel(),
        fixture["freqs"].ravel(),
        std_stat(cells, {}, return_result=True),
        title="Cz",
        caxis=None,
        plotsubjects=subjects,
        averagemode="ave",
        maskdata=False,
    )
    try:
        labels = [
            f"{condition} / {group}" + (f" — {case}" if subjects else "")
            for condition in grouped.conditions
            for index, group in enumerate(grouped.groups)
            for case in (cases[index] if subjects else [""])
        ]
        axes = [axis for axis in figure.axes if axis.get_title()]
        assert [axis.get_title() for axis in axes] == labels
        for axis in axes:
            np.testing.assert_allclose(axis.collections[0].get_clim(), (-peak, peak), rtol=0, atol=1e-12)
    finally:
        plt.close(figure)


@pytest.mark.gui
@pytest.mark.parametrize(
    "values, components, averagemode, peak",
    [
        ([-8, 2], False, "ave", 8),
        ([0, 0], False, "ave", 1),
        ([[2], [6]], False, "ave", 4),
        ([[2], [6]], False, "rms", np.sqrt(20)),
        ([2, 6], True, "ave", 4),
    ],
)
def test_shared_clim_reductions(values, components, averagemode, peak):
    cell = np.broadcast_to(np.array(values, dtype=float), (2, 2, *np.shape(values)))
    grouped = GroupedMeasure([[cell]], ["All"], ["All"], [])
    figure = _plot_grouped_images(
        grouped,
        "ersp",
        np.arange(2),
        np.arange(2),
        std_stat(grouped.cells, {}, return_result=True),
        title="All",
        caxis=None,
        plotsubjects=False,
        averagemode=averagemode,
        components=components,
    )
    try:
        np.testing.assert_allclose(figure.axes[0].collections[0].get_clim(), (-peak, peak), rtol=0, atol=1e-12)
    finally:
        plt.close(figure)


@pytest.mark.gui
@pytest.mark.parametrize(
    "plot, options, expected",
    [(std_erspplot, {"ersplim": [-2, 5]}, (-2, 5)), (std_itcplot, {"itclim": [0, 0.5]}, (-0.5, 0.5))],
)
def test_shared_clim_public_overrides(plot, options, expected):
    study, alleeg = _factorial_study()
    grid = {"freqs": [8, 30], "nfreqs": 4, "timesout": 10, "cycles": 0}
    study, alleeg = std_precomp(study, alleeg, [1], ersp="on", itc="on", erspparams=grid)

    def draw(**kwargs):
        _, cells, times, freqs, cond, group, inter, figure = plot(
            study, alleeg, channels=[1], groupstats="on", return_stats=True, **kwargs
        )
        try:
            meshes = [axis.collections[0] for axis in figure.axes[:4]]
            return [mesh.get_clim() for mesh in meshes], (
                cells,
                times,
                freqs,
                cond,
                group,
                inter,
                np.stack([mesh.get_array() for mesh in meshes]),
            )
        finally:
            plt.close(figure)

    limits, reference = draw()
    peak = np.max(np.abs(reference[0]))
    np.testing.assert_allclose(limits, [(-peak, peak)] * 4)
    for (actual, result), pair in ((draw(**options), expected), (draw(**options, caxis=[-1, 3]), (-1, 3))):
        assert actual == [pair] * 4
        for before, after in zip(reference, result, strict=True):
            np.testing.assert_array_equal(before, after)


@pytest.mark.gui
@pytest.mark.parametrize(
    "case, datatype, cond, group, effect, alpha, limits",
    [
        ("ersp_group", "ersp", "off", "on", "marginal", 0.05, [-6, 6]),
        ("ersp_group_main", "ersp", "off", "on", "main", 0.05, None),
        ("ersp_condition", "ersp", "on", "off", "marginal", 0.05, None),
        ("ersp_condition_main", "ersp", "on", "off", "main", 0.05, None),
        ("ersp_empty", "ersp", "off", "on", "marginal", 1e-12, None),
        ("itc_group", "itc", "off", "on", "marginal", 0.05, [0, 1]),
        ("itc_condition", "itc", "on", "off", "marginal", 0.05, None),
        ("ersp_both", "ersp", "on", "on", "main", 0.05, [-6, 6]),
        ("ersp_rms", "ersp", "on", "off", "main", 0.05, None),
        ("ersp_component", "ersp", "on", "off", "main", 0.05, None),
    ],
)
def test_maskdata_matches_std_plottf(case, datatype, cond, group, effect, alpha, limits, caplog):
    # EEGLAB fa04ed5e585f848e818a349c29d9fd87b9479bbe includes PR 1267, absent from the suite pin.
    fixture = load_matlab_test_fixture(Path(__file__).parent / "matlab" / "std_plottf_maskdata_reference.mat")
    ref = fixture[case][0, 0]
    cells = fixture[datatype].tolist()
    grouped = GroupedMeasure(cells, ["C1", "C2"], ["G1", "G2"], [])
    config = {
        "condstats": cond,
        "groupstats": group,
        "paired": ["on", "off"],
        "effect": effect,
        "eeglab": {"alpha": alpha, "method": "param"},
    }
    stats = std_stat(cells, config, return_result=True)
    for masks, field in zip(stats.output(), ("condmask", "groupmask", "intermask"), strict=True):
        np.testing.assert_array_equal(masks, ref[field].ravel().tolist())

    figure = _plot_grouped_images(
        grouped,
        datatype,
        fixture["times"].ravel(),
        fixture["freqs"].ravel(),
        stats,
        title="Cz",
        caxis=limits,
        plotsubjects=False,
        averagemode="rms" if case == "ersp_rms" else "ave",
        components=case == "ersp_component",
        maskdata=True,
        effect=effect,
    )
    try:
        if case == "ersp_both":
            assert "Cannot use 'maskdata' option with both condition stat. and group stat. on" in caplog.text
        assert figure.eegprep_plot_metadata["statistics"] is stats
        for index, expected in np.ndenumerate(ref["images"]):
            axis = figure.axes[2 * index[0] + index[1]]
            mesh = axis.collections[0]
            image = mesh.get_array().reshape(expected.shape)
            np.testing.assert_array_equal(image == 0, expected == 0)
            np.testing.assert_allclose(image, expected, rtol=0, atol=1e-12)
            assert not any(isinstance(item, LineCollection) for item in axis.collections)
            np.testing.assert_allclose(mesh.get_clim(), ref["clim"][index].ravel(), rtol=0, atol=1e-12)
            if case == "ersp_empty":
                assert mesh.get_clim() == (-1, 1)
            if case == "ersp_both":
                np.testing.assert_array_equal(image, fixture[datatype][index].mean(axis=-1))
    finally:
        plt.close(figure)


_SINGLE_SUBJECT_MESSAGE = "No statistics possible for single subject STUDY"


def _tf_study(*, single_subject=True):
    study, alleeg = _factorial_study()
    if single_subject:
        study, alleeg = pop_study(None, [eeg for eeg in alleeg if eeg["subject"] == "C01"])
    params = {"cycles": 0, "padratio": 4, "freqs": [8, 28], "nfreqs": 6, "freqscale": "linear", "timesout": 10}
    return std_precomp(study, alleeg, [1], ersp="on", itc="on", erspparams=params)


@pytest.mark.parametrize("plot", [std_erspplot, std_itcplot])
@pytest.mark.parametrize("maskdata", ["on", "off"])
@pytest.mark.parametrize("display", [{}, {"plotsubjects": "on"}, {"mode": "apart"}])
def test_single_subject_tf_keeps_cells_and_axes_without_statistics(plot, maskdata, display, caplog):
    study, alleeg = _tf_study()
    options = dict(channels=[1], maskdata=maskdata, threshold=0.05, return_stats=True, noplot="on", **display)
    expected = plot(study, alleeg, condstats="off", **options)
    caplog.clear()
    _, cells, times, freqs, pgroup, pcond, pinter, _, command = plot(
        study, alleeg, condstats="on", return_com=True, **options
    )
    assert caplog.messages == [_SINGLE_SUBJECT_MESSAGE]
    assert caplog.records[0].levelname == "WARNING"
    assert "condstats='on'" in command
    assert (pgroup, pcond, pinter) == ([], [], [])
    assert len(cells) == 2
    np.testing.assert_array_equal(cells, expected[1])
    np.testing.assert_array_equal(times, expected[2])
    np.testing.assert_array_equal(freqs, expected[3])


@pytest.mark.parametrize("plot", [std_erspplot, std_itcplot])
@pytest.mark.parametrize("subject", ["C01", ["C01"]])
@pytest.mark.parametrize("single_subject", [True, False])
def test_single_subject_tf_warns_for_selected_subject(plot, subject, single_subject, caplog):
    study, alleeg = _tf_study(single_subject=single_subject)
    options = dict(channels=[1], subject=subject, return_stats=True, noplot="on")
    caplog.clear()
    expected = plot(study, alleeg, condstats="off", **options)
    assert not caplog.messages
    result = plot(study, alleeg, condstats="on", **options)
    assert caplog.messages == ["No statistics for single subject/component"]
    assert result[4:7] == ([], [], [])
    np.testing.assert_equal(result[1:4], expected[1:4])


def test_single_subject_tf_respects_stored_statistics_and_explicit_override(caplog):
    study, alleeg = _tf_study()
    study = pop_statparams(study, condstats="on", threshold=0.05)
    options = dict(channels=[1], return_stats=True, noplot="on")
    caplog.clear()
    result = std_erspplot(study, alleeg, **options)
    assert caplog.messages == [_SINGLE_SUBJECT_MESSAGE]
    assert result[4:7] == ([], [], [])
    caplog.clear()
    quiet = std_erspplot(result[0], alleeg, condstats="off", **options)
    assert not caplog.messages
    assert quiet[0]["etc"]["statistics"]["condstats"] == "on"
    assert quiet[4:7] == ([], [], [])


@pytest.mark.parametrize("plot", [std_erspplot, std_itcplot])
def test_single_subject_tf_per_group_preserves_full_design_statistics(plot, caplog):
    study, alleeg = _tf_study(single_subject=False)
    options = dict(channels=[1], groupstats="on", return_stats=True, noplot="on")
    original = plot(study, alleeg, condstats="on", **options)
    for condstats in ("off", "on"):
        caplog.clear()
        result = plot(study, alleeg, subject=["C01", "P01"], condstats=condstats, **options)
        assert caplog.messages == [_SINGLE_SUBJECT_MESSAGE]
        assert result[4:7] == ([], [], [])
        study = result[0]
    caplog.clear()
    full = plot(study, alleeg, condstats="on", **options)
    assert [len(effect) for effect in full[4:7]] == [2, 2, 3]
    for actual, expected in zip(full[4:7], original[4:7]):
        np.testing.assert_array_equal(actual, expected)
    first = full[3][0]
    narrow = plot(study, alleeg, condstats="on", freqrange=[first, first], **options)
    assert len(narrow[3]) == 1
    assert [len(effect) for effect in narrow[4:7]] == [2, 2, 3]
    assert not caplog.messages


@pytest.mark.gui
@pytest.mark.parametrize("plot", [std_erspplot, std_itcplot])
def test_maskdata_keyword_and_stored_option_only_change_display(plot):
    study, alleeg = _factorial_study()
    # The pure sinusoids have identical phase locking across subjects.
    for index, eeg in enumerate(alleeg):
        eeg["data"][0] += 0.1 * np.random.default_rng(index).standard_normal(eeg["data"][0].shape)
    grid = {"freqs": [8, 30], "nfreqs": 4, "timesout": 10, "cycles": 0}
    study, alleeg = std_precomp(study, alleeg, [1], ersp="on", itc="on", erspparams=grid)
    options = dict(channels=[1], groupstats="on", threshold=0.05, return_stats=True)

    def images(study, **kwargs):
        _, cells, times, freqs, _, _, inter, figure = plot(study, alleeg, **options, **kwargs)
        try:
            panels = [axis.collections[0].get_array().reshape(len(freqs), len(times)) for axis in figure.axes[:4]]
            return cells, inter[1], np.stack(panels)
        finally:
            plt.close(figure)

    cells, mask, plain = images(study, maskdata="off")
    assert np.any(mask) and np.any(mask == 0)
    expected = np.where(mask != 0, plain, 0)
    assert np.any(plain != expected)
    for returned, actual_mask, drawn in (
        images(study, maskdata="on"),
        images(pop_erspparams(study, maskdata="on")),
    ):
        np.testing.assert_array_equal(actual_mask, mask)
        np.testing.assert_array_equal(returned, cells)
        np.testing.assert_array_equal(drawn, expected)


@pytest.mark.gui
@pytest.mark.parametrize("effect, row", [("main", 1), ("marginal", 2)])
def test_significance_outline_follows_effect(effect, row):
    freqs = np.arange(1, 5)
    times = np.arange(5)
    cells = [[np.ones((4, 5, 3)) for _ in range(2)] for _ in range(2)]
    grouped = GroupedMeasure(cells, ["C1", "C2"], ["G1", "G2"], [])
    main = np.zeros((4, 5), dtype=bool)
    marginal = np.zeros_like(main)
    main[1] = True
    marginal[2] = True
    stats = StudyStatistics([], [], [], [], [marginal, marginal], [marginal, main, marginal], 0.05, "param", "none")
    figure = _plot_grouped_images(
        grouped,
        "ersp",
        times,
        freqs,
        stats,
        title="Cz",
        caxis=None,
        plotsubjects=False,
        averagemode="ave",
        effect=effect,
    )
    try:
        mesh, outline = figure.axes[0].collections
        edges = mesh.get_coordinates()[:, 0, 1]
        drawn = np.unique(np.concatenate([path.vertices[:, 1] for path in outline.get_paths()]))
        np.testing.assert_array_equal(drawn, edges[row : row + 2])
    finally:
        plt.close(figure)


@pytest.mark.gui
def test_maskdata_applies_graded_masks_before_channel_average():
    cell = np.broadcast_to(np.array([2.0, 6.0])[None, None, :, None], (2, 2, 2, 3))
    grouped = GroupedMeasure([[cell, cell]], ["All"], ["G1", "G2"], [])
    mask = np.array([[[2, 0], [0, 1]], [[1, 1], [0, 0]]])
    stats = StudyStatistics([], [], [], [], [mask], [], (0.01, 0.05), "param", "none")
    figure = _plot_grouped_images(
        grouped,
        "ersp",
        np.arange(2),
        np.arange(2),
        stats,
        title="Cz, Pz",
        caxis=None,
        plotsubjects=False,
        averagemode="rms",
        maskdata=True,
        effect="main",
    )
    try:
        mesh = figure.axes[0].collections[0]
        np.testing.assert_allclose(mesh.get_array().reshape(2, 2), np.sqrt([[2, 18], [20, 0]]))
        assert mesh.get_clim() == (-6, 6)
    finally:
        plt.close(figure)


@pytest.mark.gui
@pytest.mark.parametrize("plot", [std_erspplot, std_itcplot])
@pytest.mark.parametrize("maskdata", ["on", "off"])
@pytest.mark.parametrize("plotsubjects", ["off", "on"])
def test_single_subject_tf_draws_both_unmasked_images(plot, maskdata, plotsubjects):
    study, alleeg = _tf_study()
    options = dict(channels=[1], maskdata=maskdata, threshold=0.05, plotsubjects=plotsubjects)
    reference = plot(study, alleeg, condstats="off", **options)[-1]
    try:
        figure = plot(study, alleeg, condstats="on", **options)[-1]
        try:
            figure.canvas.draw()
            reference.canvas.draw()
            stats = figure.eegprep_plot_metadata["statistics"]
            assert (stats.pgroup, stats.pcond, stats.pinter) == ([], [], [])
            assert (stats.groupmask, stats.condmask, stats.intermask) == ([], [], [])
            panels = [ax for ax in figure.axes if ax.get_label() != "<colorbar>"]
            expected = [ax for ax in reference.axes if ax.get_label() != "<colorbar>"]
            assert len(panels) == len(expected) == 2
            for axis, baseline in zip(panels, expected):
                assert axis.get_title() == baseline.get_title()
                (mesh,) = axis.collections
                assert not axis.lines
                assert not np.ma.is_masked(mesh.get_array())
                np.testing.assert_array_equal(mesh.get_array(), baseline.collections[0].get_array())
        finally:
            plt.close(figure)
    finally:
        plt.close(reference)


def test_std_stat_fdr_preserves_undefined_samples_and_graded_thresholds():
    condition_a = np.asarray([[1.0, 1.0, 1.0], [1.0, 2.0, 3.0]])
    condition_b = np.asarray([[1.0, 1.0, 1.0], [2.0, 4.0, 8.0]])

    pcond, _pgroup, _pinter = std_stat(
        [condition_a, condition_b],
        condstats="on",
        paired=["on", "off"],
        method="param",
        mcorrect="fdr",
    )
    assert np.isnan(pcond[0][0])
    assert np.isfinite(pcond[0][1])

    pvalue = float(pcond[0][1])
    masks, _group_masks, _interaction_masks = std_stat(
        [condition_a, condition_b],
        condstats="on",
        paired=["on", "off"],
        method="param",
        mcorrect="fdr",
        threshold=[pvalue / 2, min(pvalue * 2, 1.0)],
    )
    np.testing.assert_array_equal(masks[0], [0.0, 1.0])


@pytest.mark.parametrize(
    ("target", "correction", "adjusted", "mask"),
    [
        ([0.2, 0.022, 0.02, 0.012, 0.001], "bonferoni", [1, 0.11, 0.1, 0.06, 0.005], [0, 0, 0, 0, 1]),
        ([0.2, 0.022, 0.02, 0.012, 0.001], "holms", [0.2, 0.06, 0.06, 0.048, 0.005], [0, 0, 0, 1, 1]),
        ([0.03, np.nan, 0.01], "bonferoni", [0.09, np.nan, 0.03], [0, 0, 1]),
        ([0.03, np.nan, 0.01], "holms", [0.06, np.nan, 0.03], [0, 0, 1]),
        ([0.8, 0.6], "bonferoni", [1.6, 1.2], [0, 0]),
        ([0.8, 0.6], "holms", [1, 1], [0, 0]),
    ],
)
def test_std_stat_corrected_values_and_masks(target, correction, adjusted, mask):
    residual = np.arange(12, dtype=float)
    residual = (residual - residual.mean()) / residual.std(ddof=1)
    # A squared paired t statistic follows F(1, 11) for 12 pairs.
    offsets = np.sqrt(f.isf(target, 1, 11) / 12)
    second = residual + offsets[:, None]
    second[np.isnan(target)] = 0
    data = [np.zeros_like(second), second]
    options = dict(condstats="on", paired=["on", "off"], method="param", mcorrect=correction)

    pcond, _, _ = std_stat(data, **options)
    np.testing.assert_allclose(pcond[0], adjusted, rtol=1e-10)
    masks, _, _ = std_stat(data, alpha=0.05, **options)
    np.testing.assert_array_equal(masks[0], mask)


@pytest.mark.parametrize(
    ("method", "correction", "naccu", "alpha", "warns"),
    [
        ("perm", "bonferoni", 199, 0.05, True),
        ("perm", "holms", 199, 0.05, True),
        ("bootstrap", "holms", 100, 0.05, True),
        ("perm", "bonferoni", 200, 0.05, False),
        ("perm", "holms", 200, 0.05, False),
        ("perm", "bonferoni", [], 0.05, False),
        ("perm", "fdr", 100, 0.05, False),
        ("parametric", "bonferoni", 100, 0.05, False),
        ("perm", "bonferoni", 100, np.nan, False),
        ("permutation", "holms", 199, [0.1, 0.05], True),
    ],
)
def test_std_stat_warns_for_too_few_permutations(epochs, caplog, method, correction, naccu, alpha, warns):
    data = epochs["data"][:5, 0, :20]
    std_stat(
        [data[:, :10], data[:, 10:]],
        condstats="on",
        method=method,
        mcorrect=correction,
        naccu=naccu,
        alpha=alpha,
    )
    assert ("too few permutations" in caplog.text) == warns
    if warns:
        assert "at least 200 permutations" in caplog.text


def test_std_stat_rejects_unknown_correction(epochs):
    data = epochs["data"][:5, 0, :20]
    with pytest.raises(ValueError, match="none.*fdr.*bonferoni.*holms"):
        std_stat([data[:, :10], data[:, 10:]], condstats="on", mcorrect="unknown")


@pytest.mark.gui
def test_std_erpplot_groups_design_cells_and_returns_statistics_and_masks():
    study, alleeg = _factorial_study()
    study, alleeg = std_precomp(study, alleeg, [1], erp="on", recompute="on")
    study = pop_statparams(study, condstats="on", groupstats="on", threshold=np.nan, method="param")

    result = std_erpplot(study, alleeg, channels=[1], return_stats=True, plotstderr="on")
    _study, cells, times, pgroup, pcond, pinter, figure = result

    assert [[cell.shape for cell in row] for row in cells] == [[(64, 2), (64, 2)], [(64, 2), (64, 2)]]
    expected = ttest_rel(cells[0][0], cells[1][0], axis=-1).pvalue
    np.testing.assert_allclose(pcond[0], expected)
    assert len(pgroup) == 2
    assert len(pinter) == 3
    assert len(figure.axes) == 4
    assert figure.eegprep_plot_metadata["statistics"].condmask == []
    plt.close(figure)

    mask_result = std_erpplot(study, alleeg, channels=[1], threshold=0.05, return_stats=True)
    _study, _cells, _times, _pgroup, condition_masks, _pinter, mask_figure = mask_result
    assert set(np.unique(condition_masks[0])) <= {0.0, 1.0}
    np.testing.assert_array_equal(condition_masks, mask_figure.eegprep_plot_metadata["statistics"].condmask)
    plt.close(mask_figure)

    _study, _cells, _times, together = std_erpplot(
        study,
        alleeg,
        channels=[1],
        condstats="off",
        groupstats="off",
        plotconditions="together",
        plotgroups="together",
        plotsubjects="on",
    )
    assert len(together.axes) == 1
    assert len(together.axes[0].lines) == 12
    plt.close(together)


@_reference("std_topoplot", "test_test_std_topoplot")
@pytest.mark.gui
def test_reference_std_topoplot(eeglab_backend, eeglab_writable_study, request):
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    # The source suite's earlier std_precomp workflow produces these files;
    # they are not checked-in fixtures. Recreate the real scalp cache in scratch
    # so this original plotting sequence also runs independently of test order.
    eeglab_backend("std_precomp", study, alleeg, "components", "scalp", "on", nargout=2)
    study, alleeg = _read_measure_study(eeglab_backend, eeglab_writable_study)
    for options in (
        {"clusters": "all", "mode": "centroid"},
        {"clusters": 3.0, "mode": "centroid"},
        {"clusters": 3.0, "mode": "comps"},
        {"clusters": 3.0, "comps": 4.0},
    ):
        eeglab_backend("std_topoplot", study, alleeg, **options, nargout=0)
        close_reference_gui(eeglab_backend, request)
