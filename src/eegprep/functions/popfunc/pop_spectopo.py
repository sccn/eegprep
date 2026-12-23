"""EEGLAB-style wrapper for channel/component spectra and maps."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.miscfunc.misc import finite_matmul, round_mat
from eegprep.functions.popfunc._chanutils import chanlocs_as_list, channel_has_coordinates
from eegprep.functions.popfunc._event_utils import events_as_list
from eegprep.functions.popfunc._pop_utils import parse_key_value_args
from eegprep.functions.popfunc.eeg_findboundaries import eeg_findboundaries
from eegprep.functions.popfunc.plot_utils import (
    component_activations,
    component_channel_indices,
    component_map_data,
    dialog_time_range,
    eeg_epoch_data,
    eeg_times_ms,
    history_command,
    numeric_vector,
    parse_plot_options_text,
    selected_indices,
    show_figures,
)
from eegprep.functions.sigprocfunc.spectopo import plot_component_spectra, spectopo

logger = logging.getLogger(__name__)


def pop_spectopo(
    EEG: dict[str, Any] | None = None,
    dataflag: int = 1,
    timerange: Any = None,
    process: str = "EEG",
    *args: Any,
    gui: bool | None = None,
    renderer: Any | None = None,
    plot: str | bool = "on",
    return_com: bool = False,
    **kwargs: Any,
):
    """Plot channel or component spectra and scalp maps.

    Pass ``plot='off'`` to build and return the figure without opening a window.
    """
    if EEG is None:
        return (None, "") if return_com else None
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    dataflag = int(dataflag)
    if gui is None:
        gui = timerange is None and not options
    if gui:
        result = _run_gui(EEG, dataflag=dataflag, renderer=renderer)
        if result is None:
            return (None, "") if return_com else None
        timerange = result["timerange"]
        process = result["process"]
        options.update(result["options"])

    # Guard only: drop a stray EEGLAB-style ('plot', ...) pair so it can't reach
    # the core spectopo(plot=...) and skip drawing. The display flag is the
    # keyword-only "plot" parameter, consistent with the other wrappers.
    options.pop("plot", None)

    points = _point_range(EEG, timerange)
    data, times = eeg_epoch_data(EEG), eeg_times_ms(EEG)
    if points is not None:
        data, times = data[:, points, :], times[points]
    boundaries = continuous_portion_limits(EEG, points)
    history_options = {key: value for key, value in options.items() if key not in {"plotchan", "icamode"}}
    srate = float(EEG.get("srate", 1) or 1)
    freqs = numeric_vector(options.pop("freqs", options.pop("freq", []))).tolist()
    freqrange = numeric_vector(options.pop("freqrange", [])).tolist()
    percent = float(options.pop("percent", 100))
    title = str(options.pop("title", "") or "")

    if dataflag:
        nicamaps = np.asarray([], dtype=int)
        icamaps = np.asarray([], dtype=int)
        spectral_options, plot_options, topoplot_options = _split_spectopo_options(options)
        plot_data = _channel_spectral_data(data, process, getattr(EEG["data"], "dtype", data.dtype))
        channel_locations = chanlocs_as_list(EEG.get("chanlocs", []))
        if freqs and not any(channel_has_coordinates(loc) for loc in channel_locations):
            logger.info(
                "pop_spectopo: topographic plot options ignored. Import a channel location file to draw scalp maps."
            )
            channel_locations = []
        spectra, frequency_values, speccomp, contrib, specstd, figure = spectopo(
            plot_data,
            int(plot_data.shape[1]),
            srate,
            percent=percent,
            freqs=freqs,
            freqrange=freqrange,
            chanlocs=channel_locations,
            topoplot_options=topoplot_options,
            title=title,  # EEGLAB spectopo adds no default suptitle unless requested
            boundaries=boundaries,
            **spectral_options,
            **plot_options,
        )
    else:
        _raise_for_unsupported_component_options(options)
        # pop_spectopo.m: for components the data are those of the channels of the decomposition
        channel_data = _channel_spectral_data(
            data[component_channel_indices(EEG, data.shape[0])], process, getattr(EEG["data"], "dtype", data.dtype)
        )
        comp_data, component_numbers = _component_spectral_data(
            EEG, points, options.get("icacomps"), channel_data if process.upper() == "ERP" else None
        )
        icawinv, chanlocs = component_map_data(EEG)
        nicamaps = numeric_vector(options.pop("nicamaps", []), dtype=int)
        icamaps = numeric_vector(options.pop("icamaps", []), dtype=int)
        spectral_options, plot_options, topoplot_options = _split_spectopo_options(options)
        # Component mode computes spectra from activations directly; reref/mapnorm/plotchans are channel-only.
        comp_spectral = {k: v for k, v in spectral_options.items() if k not in {"reref", "mapnorm", "plotchans"}}
        chan_spectral = {k: v for k, v in spectral_options.items() if k not in {"mapnorm", "plotchans"}}
        # EEGLAB rescales each component's whole-scalp spectrum by its projection
        # strength: add 10*log10(sqrt(mean(icawinv_col^4))) (spectopo 'normal' icamode).
        comp_spectra, frequency_values, *_ = spectopo(
            comp_data,
            int(comp_data.shape[1]),
            srate,
            percent=percent,
            plot="off",
            boundaries=boundaries,
            **comp_spectral,
        )
        projection = np.asarray(icawinv, dtype=float)[:, component_numbers - 1]
        comp_spectra = comp_spectra + (10.0 * np.log10(np.sqrt(np.nanmean(projection**4, axis=0))))[:, None]
        # Channel-data spectra drive the bold black RMS curve and the composite freq map.
        channel_spectra, _, _, _, specstd, _ = spectopo(
            channel_data,
            int(data.shape[1]),
            srate,
            percent=percent,
            plot="off",
            boundaries=boundaries,
            **chan_spectral,
        )
        figure = plot_component_spectra(
            comp_spectra,
            frequency_values,
            component_numbers=component_numbers,
            icawinv=np.asarray(icawinv, dtype=float),
            chanlocs=chanlocs,
            channel_spectra=channel_spectra,
            channel_chanlocs=chanlocs,
            freq=freqs,
            freqrange=freqrange,
            limits=plot_options.get("limits"),
            nicamaps=int(nicamaps[0]) if nicamaps.size else 5,
            icamaps=icamaps.tolist() if icamaps.size else None,
            topoplot_options=topoplot_options,
            title=title,
        )
        # spectopo.m returns the channel spectra first and the component spectra third, with one row
        # per component of the decomposition and zeros for those left out (lines 833-839)
        spectra = channel_spectra
        speccomp = np.zeros((np.asarray(icawinv).shape[1], comp_spectra.shape[1]))
        speccomp[component_numbers - 1] = comp_spectra
        contrib = _component_contributions(channel_spectra, comp_spectra, frequency_values, freqs)

    result = {
        "spectra": spectra,
        "freqs": frequency_values,
        "speccomp": speccomp,
        "contrib": contrib,
        "specstd": specstd,
        "figure": figure,
        "times": times,
    }
    if "freqs" in history_options:
        history_options["freq"] = history_options.pop("freqs")
    history_range = timerange
    if history_range is None or history_range == []:
        history_range = [float(times[0]), float(times[-1])] if len(times) else []
    command = history_command(
        "pop_spectopo",
        int(dataflag),
        history_range,
        process,
        leading_figure=True,
        **history_options,
    )
    show_figures(figure, plot=plot)
    return (result, command) if return_com else result


def pop_spectopo_dialog_spec(EEG: dict[str, Any], *, dataflag: int = 1) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_spectopo``."""
    continuous = int(EEG.get("trials", 1) or 1) == 1
    has_locations = any(channel_has_coordinates(loc) for loc in chanlocs_as_list(EEG.get("chanlocs", [])))
    controls = [
        ControlSpec("text", "Epoch time range to analyze [min_ms max_ms]:"),
        ControlSpec("edit", tag="timerange", value=dialog_time_range(EEG)),
    ]
    if dataflag:
        controls.extend(
            [
                ControlSpec("text", "Percent data to sample (1 to 100):"),
                ControlSpec("edit", tag="percent", value="100"),
                ControlSpec("text", "Frequencies to plot as scalp maps (Hz):"),
                ControlSpec(
                    "edit",
                    tag="freqs",
                    value="6 10 22" if has_locations else "",
                    enabled=has_locations,
                ),
            ]
        )
        if not continuous:
            controls.extend(
                [
                    ControlSpec("text", "Apply to EEG|ERP|BOTH:"),
                    ControlSpec("edit", tag="process", value="EEG"),
                ]
            )
    else:
        n_components = np.asarray(EEG.get("icaweights", [])).shape[0]
        controls.extend(
            [
                ControlSpec("text", "Frequency (Hz) to analyze:"),
                ControlSpec("edit", tag="freqs", value="10"),
                ControlSpec("text", "Electrode number to analyze ([]=elec with max power; 0=whole scalp):"),
                ControlSpec("edit", tag="plotchan", value="0"),
                ControlSpec("text", "Percent data to sample (1 to 100):"),
                ControlSpec("edit", tag="percent", value="20"),
                ControlSpec("text", "Components to include in the analysis:"),
                ControlSpec("edit", tag="icacomps", value=f"1:{n_components}" if n_components else ""),
                ControlSpec("text", "Number of largest-contributing components to map:"),
                ControlSpec("edit", tag="nicamaps", value="5"),
                ControlSpec("text", "     Else, map only these component numbers:"),
                ControlSpec("edit", tag="icamaps", value=""),
                ControlSpec("text", "[Checked] Compute comp spectra; [Unchecked] (data-comp) spectra:"),
                ControlSpec("checkbox", tag="icamode", value=True),
            ]
        )
    controls.extend(
        [
            ControlSpec("text", "Plotting frequency range [lo_Hz hi_Hz]:"),
            ControlSpec("edit", tag="freqrange", value="2 25"),
            ControlSpec("text", "Spectral and scalp map options (see topoplot):"),
            ControlSpec("edit", tag="options", value="'electrodes','off'"),
        ]
    )
    return DialogSpec(
        title=("Channel" if dataflag else "Component") + " spectra and maps -- pop_spectopo()",
        controls=tuple(controls),
        geometry=tuple((2, 1) for _ in range(len(controls) // 2)),
        function_name="pop_spectopo",
        eeglab_source="functions/popfunc/pop_spectopo.m",
        help_text="pophelp('pop_spectopo')",
        layout="supergui",
    )


def _run_gui(EEG: dict[str, Any], *, dataflag: int, renderer: Any | None = None) -> dict[str, Any] | None:
    spec = pop_spectopo_dialog_spec(EEG, dataflag=dataflag)
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    options = parse_plot_options_text(result.get("options", ""))
    gui_options = {
        **options,
        "percent": float(result.get("percent", 100) or 100),
        "freqs": numeric_vector(result.get("freqs", [])).tolist(),
        "freqrange": numeric_vector(result.get("freqrange", [])).tolist(),
    }
    if not dataflag:
        gui_options.update(
            {
                "plotchan": numeric_vector(result.get("plotchan", [])).tolist(),
                "icacomps": numeric_vector(result.get("icacomps", []), dtype=int).tolist(),
                "nicamaps": numeric_vector(result.get("nicamaps", []), dtype=int).tolist(),
                "icamaps": numeric_vector(result.get("icamaps", []), dtype=int).tolist(),
                "icamode": bool(result.get("icamode", True)),
            }
        )
    return {
        "timerange": numeric_vector(result.get("timerange", [])).tolist(),
        "process": str(result.get("process", "EEG") or "EEG"),
        "options": gui_options,
    }


def _point_range(EEG: dict[str, Any], timerange: Any) -> slice | None:
    """Return the samples of a time range in ms, or None for the whole data (pop_spectopo.m lines 287-293)."""
    bounds = numeric_vector([] if timerange is None else timerange)
    xmin = float(EEG.get("xmin", 0) or 0)
    if bounds.size == 0:
        return None
    if bounds.size != 2:
        raise ValueError("timerange must contain [min max] in milliseconds")
    if bounds[0] / 1000 == xmin and bounds[1] / 1000 == float(EEG.get("xmax", 0) or 0):
        return None
    # EEGLAB counts the samples from xmin at the sampling rate, whatever xmax and EEG.times say
    srate = float(EEG.get("srate", 1) or 1)
    first = int(round_mat((bounds[0] / 1000 - xmin) * srate))
    stop = min(int(round_mat((bounds[1] / 1000 - xmin) * srate)) + 1, int(EEG["pnts"]))
    if first < 0 or stop - first < 2:
        raise ValueError("timerange does not contain any samples")
    return slice(first, stop)


def continuous_portion_limits(EEG: dict[str, Any], points: slice | None = None) -> list[float] | None:
    """Return the limits of the continuous portions in samples, as pop_spectopo.m lines 304-316."""
    events = events_as_list(EEG.get("event"))
    if int(EEG.get("trials", 1) or 1) != 1 or not events:
        return None
    latencies = np.asarray([float(events[index]["latency"]) for index in eeg_findboundaries(EEG=events)])
    if latencies.size == 0:
        return None
    if points is None:
        return [0, *(latencies - 0.5), int(EEG["pnts"])]
    last = points.stop - points.start - 1
    inside = latencies - 0.5 - points.start
    return [0, *inside[(inside >= 1) & (inside < last)], last]


def _component_contributions(
    channel_spectra: np.ndarray, comp_spectra: np.ndarray, frequency_values: np.ndarray, freqs: list[float]
) -> np.ndarray | None:
    """Return the percent relative variance of each component at the analysed frequency."""
    if not freqs:
        return None
    # spectopo.m lines 398 and 618-623: the components are compared with the RMS power of the channels
    index = int(np.argmin(np.abs(frequency_values - min(freqs))))
    rms_power = np.sqrt(np.mean(10.0 ** (channel_spectra[:, index] / 5.0)))
    return 100.0 * 10.0 ** (comp_spectra[:, index] / 10.0) / rms_power


def _channel_spectral_data(data: np.ndarray, process: str, dtype: Any) -> np.ndarray:
    if data.ndim == 2:
        return data
    mode = process.upper()
    if mode == "ERP":
        # pop_spectopo.m line 337 averages the epochs in the precision of the data in memory
        return np.nanmean(data.astype(dtype), axis=2)
    # Keep 3-D so ``spectopo`` runs per-epoch pwelch and averages linear power,
    # as EEGLAB does. Flattening here with numpy's C-order would interleave trials
    # of Fortran-contiguous EEG data.
    return data


def _component_spectral_data(
    EEG: dict[str, Any], points: slice | None, components: Any, erp: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    if erp is None:
        acts = component_activations(EEG)
        if points is not None:
            acts = acts[:, points, :]
    else:
        weights, sphere = (
            np.asarray([] if EEG.get(field) is None else EEG[field], dtype=float)
            for field in ("icaweights", "icasphere")
        )
        if weights.size == 0 or sphere.size == 0:
            raise ValueError("pop_spectopo: no ICA weights for this dataset")
        # spectopo.m line 424: the weights are applied to the average of the epochs, in its precision
        unmixing = finite_matmul(weights, sphere)
        acts = finite_matmul(unmixing.astype(erp.dtype), erp)[:, :, np.newaxis]
    indices = selected_indices(components, acts.shape[0])
    return acts[indices, :, :], indices + 1


def _raise_for_unsupported_component_options(options: dict[str, Any]) -> None:
    """Fail loudly when component controls EEGPrep does not implement are set to non-default values.

    EEGLAB's component dialog offers ``plotchan`` (``0`` = whole scalp) and ``icamode``
    (checked = component spectra). EEGPrep only computes whole-scalp component spectra, so a
    non-default ``plotchan`` (a specific electrode or ``[]`` = max-power electrode) or an unchecked
    ``icamode`` ((data-comp) spectra) is rejected instead of being silently ignored.
    """
    if "plotchan" in options:
        plotchan = numeric_vector(options["plotchan"])
        if plotchan.size != 1 or int(plotchan[0]) != 0:
            raise ValueError(
                "pop_spectopo only supports whole-scalp component spectra (plotchan=0); "
                "per-electrode or max-power projection is not available in EEGPrep"
            )
    if "icamode" in options:
        mode = options["icamode"]
        supported = (
            str(mode).strip().lower() in {"normal", "on", "yes", "true", "1"} if isinstance(mode, str) else bool(mode)
        )
        if not supported:
            raise ValueError(
                "pop_spectopo only supports component spectra (icamode normal); "
                "(data-comp) spectra is not available in EEGPrep"
            )


# EEGLAB spectopo.m options (lines 179-211) not yet implemented in EEGPrep;
# reject them here instead of leaking them into topoplot().
_UNIMPLEMENTED_SPECTOPO_OPTIONS = frozenset(
    {
        "boundaries",
        "chanlocs",
        "freqdata",
        "icachansind",
        "icawinv",
        "mapchans",
        "mapframes",
        "specdata",
        "weights",
    }
)


def _split_spectopo_options(options: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    for key in options:
        if key in _UNIMPLEMENTED_SPECTOPO_OPTIONS:
            raise ValueError(f"pop_spectopo: '{key}' is an EEGLAB spectopo option that EEGPrep does not implement yet.")
    if "memory" in options and str(options["memory"]).strip().lower() not in {"low", "high"}:
        raise ValueError(f"pop_spectopo: 'memory' must be 'low' or 'high', got {options['memory']!r}")
    spectral_keys = {
        "winsize",
        "overlap",
        "nfft",
        "wintype",
        "blckhn",
        "freqfac",
        "mapnorm",
        "reref",
        "rmdc",
        "plotchans",
    }
    plot_keys = {"limits", "plotmean"}
    consumed_keys = (
        spectral_keys | plot_keys | {"memory", "verbose", "icacomps", "icamaps", "nicamaps", "plotchan", "icamode"}
    )
    spectral = {key: options[key] for key in spectral_keys if key in options}
    for int_key in ("winsize", "overlap", "nfft", "blckhn", "freqfac"):
        if int_key in spectral:
            vec = numeric_vector(spectral[int_key])
            if vec.size == 0:
                spectral.pop(int_key)
            else:
                spectral[int_key] = int(vec[0])
    if "wintype" in spectral:
        spectral["wintype"] = str(spectral["wintype"])
    if "reref" in spectral:
        spectral["reref"] = str(spectral["reref"])
    if "mapnorm" in spectral and numeric_vector(spectral["mapnorm"]).size == 0:
        spectral.pop("mapnorm")
    plot_options = {key: options[key] for key in plot_keys if key in options}
    topoplot = {key: value for key, value in options.items() if key not in consumed_keys}
    return spectral, plot_options, topoplot


__all__ = ["pop_spectopo", "pop_spectopo_dialog_spec"]
