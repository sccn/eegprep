"""Compute EEGPrep-owned STUDY PAC caches."""

from __future__ import annotations

from copy import deepcopy
import json
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_getdatact import eeg_getdatact
from eegprep.functions.miscfunc.value_parsing import is_empty_value
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc.eeg_interp import eeg_interp
from eegprep.functions.popfunc.eeg_mergelocs import eeg_mergelocs
from eegprep.functions.popfunc.plot_utils import (
    channel_labels,
    component_activations,
    eeg_epoch_data,
    numeric_vector,
)
from eegprep.functions.popfunc._file_io import json_safe
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args
from eegprep.functions.studyfunc._study_utils import (
    STUDY_DATA_FIELDS,
    as_alleeg_list,
    build_python_call,
    channel_row_lookups,
    dataset_identities,
    ensure_study,
    pac_dataset_identities,
    pac_request,
    range_mask,
)
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_savedat import std_savedat
from eegprep.functions.timefreqfunc.pac import pac

PAC_FIELDS = ("pacdata", "pactimes", "pacfreqs", "pacphasefreqs", "pacchannels2")


def std_pac(
    EEG_or_STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None = None,
    *args: Any,
    components1: Any = None,
    components2: Any = None,
    channels1: Any = None,
    channels2: Any = None,
    outputfile: str = "",
    plot: str | bool = "off",
    recompute: str | bool = "off",
    getparams: str | bool = "off",
    timerange: Any = None,
    freqrange: Any = None,
    padratio: Any = 1,
    freqs: Any = None,
    cycles: Any = None,
    freqphase: Any = None,
    cyclephase: Any = None,
    interp: Any = None,
    rmcomps: Any = None,
    freqscale: str = "log",
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Compute phase-amplitude coupling for an EEG dataset or STUDY.

    For channels in one dataset, ``rmcomps`` removes ICA components before
    ``interp`` restores missing channels from a list of channel locations.
    Component signals ignore both options. STUDY calls reject them.

    Single-dataset calls return ``(pacdata, times, freqs, parameters)``. STUDY
    calls return ``(STUDY, ALLEEG)`` and store the computed cache under
    ``STUDY.changrp[*].pacdata`` using EEGPrep's in-memory measure contract.
    On a STUDY, amplitude and phase channels are matched across datasets by
    label, and numeric selections start at 1 in the merged montage from
    ``eeg_mergelocs``. Missing selected channels or duplicate channel labels in
    a dataset raise ``ValueError`` naming the channel and datasets.
    A stored STUDY PAC is reused only for the same datasets in the same order.
    Use ``recompute="on"`` after changing data in memory under the same names.
    It is also reused only for the same options, phase channels and ranges.
    Run ``std_pac`` again on a STUDY saved earlier with PAC from differing
    montages. Until then, ``std_readpac`` still returns the old rows.
    """
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    components1 = options.pop("components1", components1)
    components2 = options.pop("components2", components2)
    channels1 = options.pop("channels1", channels1)
    channels2 = options.pop("channels2", channels2)
    outputfile = str(options.pop("outputfile", outputfile) or "")
    plot = options.pop("plot", plot)
    recompute = options.pop("recompute", recompute)
    getparams = options.pop("getparams", getparams)
    timerange = options.pop("timerange", options.pop("timewindow", timerange))
    freqrange = options.pop("freqrange", freqrange)
    padratio = options.pop("padratio", padratio)
    freqs = options.pop("freqs", freqs)
    cycles = options.pop("cycles", cycles)
    freqphase = options.pop("freqphase", freqphase)
    cyclephase = options.pop("cyclephase", cyclephase)
    interp = options.pop("interp", interp)
    rmcomps = options.pop("rmcomps", rmcomps)
    freqscale = str(options.pop("freqscale", freqscale) or "log")
    if is_on(plot):
        options.setdefault("newfig", "on")

    if _looks_like_study(EEG_or_STUDY):
        return _std_pac_study(
            EEG_or_STUDY,
            ALLEEG,
            components1=components1,
            components2=components2,
            channels1=channels1,
            channels2=channels2,
            recompute=recompute,
            getparams=getparams,
            timerange=timerange,
            freqrange=freqrange,
            padratio=padratio,
            freqs=freqs,
            cycles=cycles,
            freqphase=freqphase,
            cyclephase=cyclephase,
            interp=interp,
            rmcomps=rmcomps,
            freqscale=freqscale,
            return_com=return_com,
            pac_options=options,
        )

    pacdata, times, pacfreqs, parameters = _std_pac_dataset(
        EEG_or_STUDY,
        components1=components1,
        components2=components2,
        channels1=channels1,
        channels2=channels2,
        timerange=timerange,
        freqrange=freqrange,
        padratio=padratio,
        freqs=freqs,
        cycles=cycles,
        freqphase=freqphase,
        cyclephase=cyclephase,
        interp=interp,
        rmcomps=rmcomps,
        freqscale=freqscale,
        pac_options=options,
    )
    if outputfile:
        std_savedat(
            Path(outputfile),
            {"pacdata": pacdata, "pactimes": times, "pacfreqs": pacfreqs, "parameters": parameters},
        )
    if not return_com:
        return pacdata, times, pacfreqs, parameters
    command = _dataset_history_command(
        components1=components1,
        components2=components2,
        channels1=channels1,
        channels2=channels2,
        outputfile=outputfile,
        timerange=timerange,
        freqrange=freqrange,
        padratio=padratio,
        freqs=freqs,
        cycles=cycles,
        freqphase=freqphase,
        cyclephase=cyclephase,
        interp=interp,
        rmcomps=rmcomps,
        freqscale=freqscale,
        pac_options=options,
    )
    return pacdata, times, pacfreqs, parameters, command


def _std_pac_study(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    *,
    components1: Any,
    components2: Any,
    channels1: Any,
    channels2: Any,
    recompute: Any,
    getparams: Any,
    timerange: Any,
    freqrange: Any,
    padratio: Any,
    freqs: Any,
    cycles: Any,
    freqphase: Any,
    cyclephase: Any,
    interp: Any,
    rmcomps: Any,
    freqscale: str,
    return_com: bool,
    pac_options: dict[str, Any],
) -> Any:
    if components1 is not None or components2 is not None:
        raise NotImplementedError("STUDY component PAC caches require a component-clustering contract")
    if interp not in (None, "", [], ()):
        raise NotImplementedError("std_pac STUDY interpolation should be run explicitly with std_interp first")
    if rmcomps not in (None, "", [], ()):
        raise NotImplementedError("std_pac STUDY ICA-component removal is not silently applied")
    datasets = as_alleeg_list(ALLEEG)
    if not datasets:
        raise ValueError("std_pac STUDY mode requires ALLEEG datasets")
    study, datasets = std_checkset(ensure_study(STUDY), ALLEEG)
    dataset_ids = dataset_identities(study)
    params = _parameters(datasets[0], freqs, cycles, freqphase, cyclephase, padratio, freqscale, pac_options)
    if is_on(getparams):
        return (
            ({}, np.asarray([]), np.asarray([]), params)
            if not return_com
            else ({}, np.asarray([]), np.asarray([]), params, "")
        )
    phase_freqs = numeric_vector(params["freqphase"], dtype=float)
    if phase_freqs.size != 1:
        raise ValueError("std_pac STUDY caches require one freqphase value")

    dataset_labels = [channel_labels(eeg) for eeg in datasets]
    lookups = channel_row_lookups(dataset_labels)
    merged_locs, _ = eeg_mergelocs(*[[{"labels": label} for label in labels] for labels in dataset_labels])
    merged_labels = [str(loc["labels"]) for loc in merged_locs]
    selected1 = _channel_indices(channels1, merged_labels)
    selected2 = _channel_indices(channels2, merged_labels)
    missing: list[str] = []
    for channel_index in dict.fromkeys([*selected1.tolist(), *selected2.tolist()]):
        label = merged_labels[channel_index]
        key = label.lower()
        missing_sets = [str(idx) for idx, lookup in enumerate(lookups, start=1) if key not in lookup]
        if missing_sets:
            noun = "dataset" if len(missing_sets) == 1 else "datasets"
            missing.append(f"{label} ({noun} {', '.join(missing_sets)})")
    if missing:
        raise ValueError(
            f"Channel(s) missing from STUDY datasets: {', '.join(missing)}. "
            "Run std_interp first or select channels common to all datasets."
        )
    phase_keys = [merged_labels[int(index)].lower() for index in selected2]
    request = _pac_request(params, phase_keys, timerange, freqrange)
    groups = _ensure_channel_groups(study, merged_labels, selected1)
    for channel_index, group in zip(selected1, groups, strict=True):
        if (
            "pacdata" in group
            and not is_on(recompute)
            and _pac_is_current(group, dataset_ids)
            and pac_request(group) == request
        ):
            continue
        amp_channel = int(channel_index) + 1
        amp_key = merged_labels[int(channel_index)].lower()
        cache_rows = []
        for eeg, lookup in zip(datasets, lookups, strict=True):
            dataset_pairs = []
            for phase_key in phase_keys:
                pacdata, times, pacfreqs, _parameters_dict = _std_pac_dataset(
                    eeg,
                    components1=None,
                    components2=None,
                    channels1=[lookup[amp_key] + 1],
                    channels2=[lookup[phase_key] + 1],
                    timerange=timerange,
                    freqrange=freqrange,
                    padratio=padratio,
                    freqs=freqs,
                    cycles=cycles,
                    freqphase=freqphase,
                    cyclephase=cyclephase,
                    interp=None,
                    rmcomps=None,
                    freqscale=freqscale,
                    pac_options=pac_options,
                )
                dataset_pairs.append(np.squeeze(pacdata, axis=(0, 1)))
            cache_rows.append(np.asarray(dataset_pairs, dtype=float))
        cache = np.asarray(cache_rows, dtype=float)
        if cache.shape[1] == 1:
            cache = cache[:, 0, :, :]
        group["pacdata"] = cache.tolist()
        group["pactimes"] = np.asarray(times, dtype=float).tolist()
        group["pacfreqs"] = np.asarray(pacfreqs, dtype=float).tolist()
        group["pacphasefreqs"] = phase_freqs.tolist()
        group["pacchannels2"] = (selected2 + 1).astype(int).tolist()
        no_other_measures = group.keys().isdisjoint(STUDY_DATA_FIELDS)
        if no_other_measures:
            group["sets"] = list(range(1, len(datasets) + 1))
        measureinfo = group.setdefault("measureinfo", {})
        computed = list(measureinfo.get("computed") or [])
        if "pac" not in computed:
            computed.append("pac")
        measureinfo["kind"] = "channels"
        if no_other_measures:
            measureinfo["datasets"] = list(range(1, len(datasets) + 1))
        measureinfo["computed"] = computed
        measureinfo["pac"] = {
            "channels1": [amp_channel],
            "channels2": (selected2 + 1).astype(int).tolist(),
            "parameters": params,
            "storage": "STUDY.changrp in-memory pacdata",
            "dataset_ids": list(dataset_ids),
            "request": request,
        }
    _drop_stale_pac(study, dataset_ids)
    study["changrp"] = _replace_channel_groups(study, groups)
    study.setdefault("etc", {}).setdefault("eegprep", {})["study_pac"] = {
        "channels1": (selected1 + 1).astype(int).tolist(),
        "channels2": (selected2 + 1).astype(int).tolist(),
        "parameters": params,
        "storage": "STUDY.changrp in-memory pacdata",
    }
    study["saved"] = "no"
    command = build_python_call(
        ("STUDY", "ALLEEG"),
        "std_pac",
        "STUDY",
        "ALLEEG",
        channels1=(selected1 + 1).astype(int).tolist(),
        channels2=(selected2 + 1).astype(int).tolist(),
        recompute=recompute,
        timerange=timerange,
        freqrange=freqrange,
        padratio=padratio,
        freqs=freqs,
        cycles=cycles,
        freqphase=freqphase,
        cyclephase=cyclephase,
        freqscale=freqscale,
        **pac_options,
    )
    return (study, datasets, command) if return_com else (study, datasets)


def _std_pac_dataset(
    EEG: dict[str, Any],
    *,
    components1: Any,
    components2: Any,
    channels1: Any,
    channels2: Any,
    timerange: Any,
    freqrange: Any,
    padratio: Any,
    freqs: Any,
    cycles: Any,
    freqphase: Any,
    cyclephase: Any,
    interp: Any,
    rmcomps: Any,
    freqscale: str,
    pac_options: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    params = _parameters(EEG, freqs, cycles, freqphase, cyclephase, padratio, freqscale, pac_options)
    if _has_ica(EEG):
        if channels1 is None and components1 is None:
            components1 = "components"
        if channels2 is None and components2 is None:
            components2 = "components"
    channel_eeg = EEG
    if components1 is None or components2 is None:
        channel_eeg = _channel_dataset(EEG, rmcomps, interp)
    amp_sources, _amp_ids = _source_data(EEG, channel_eeg, channels1, components1)
    phase_sources, _phase_ids = _source_data(EEG, channel_eeg, channels2, components2)
    phase_freqs = numeric_vector(params["freqphase"], dtype=float)
    if phase_freqs.size != 1:
        raise ValueError("std_pac requires one freqphase value; use pac() directly for phase-frequency grids")
    pair_values = []
    times = None
    pacfreqs = None
    for amp_signal in amp_sources:
        phase_values = []
        for phase_signal in phase_sources:
            result = pac(
                amp_signal,
                phase_signal,
                float(EEG.get("srate", 1.0) or 1.0),
                freqs=params["freqs"],
                freqs2=params["freqphase"],
                wavelet=params["cycles"],
                wavelet2=params["cyclephase"],
                padratio=params["padratio"],
                freqscale=params["freqscale"],
                tlimits=_eeg_tlimits(EEG),
                **pac_options,
            )
            values = np.abs(np.squeeze(result.pac, axis=1))
            values, result_times, result_freqs = _apply_ranges(
                values, result.times, result.freqs1, timerange, freqrange
            )
            times = _check_axis(times, result_times, "PAC times")
            pacfreqs = _check_axis(pacfreqs, result_freqs, "PAC frequencies")
            phase_values.append(values)
        pair_values.append(np.asarray(phase_values, dtype=float))
    return (
        np.asarray(pair_values, dtype=float),
        np.asarray(times, dtype=float),
        np.asarray(pacfreqs, dtype=float),
        params,
    )


def _channel_dataset(EEG: dict[str, Any], rmcomps: Any, interp: Any) -> dict[str, Any]:
    dataset = EEG
    if not is_empty_value(rmcomps):
        dataset = {**EEG, "data": eeg_getdatact(EEG, rmcomps=rmcomps)}
    if is_empty_value(interp):
        return dataset

    locations = chanlocs_as_list(interp)
    if not all(isinstance(loc, dict) and "labels" in loc for loc in locations):
        raise TypeError("interp must be a list of channel locations")
    # As in eeg_interp.m, a partial montage retains unlisted recorded channels.
    labels = {loc["labels"] for loc in locations}
    recorded = chanlocs_as_list(EEG.get("chanlocs"))
    target = [loc for loc in recorded if loc["labels"] not in labels] + locations
    return eeg_interp(dataset, target, "spherical")


def _source_data(
    EEG: dict[str, Any], channel_eeg: dict[str, Any], channels: Any, components: Any
) -> tuple[list[np.ndarray], list[int]]:
    if channels is not None and components is not None:
        raise ValueError("std_pac cannot mix channel and component selectors for one input side")
    if components is not None:
        activations = component_activations(EEG)
        indices = _component_indices(components, activations.shape[0])
        return [activations[int(index), :, :] for index in indices], (indices + 1).astype(int).tolist()
    labels = channel_labels(channel_eeg)
    original_labels = channel_labels(EEG) if channel_eeg is not EEG else labels
    indices = _channel_indices(channels, labels, original_labels)
    data = eeg_epoch_data(channel_eeg)
    return [data[int(index), :, :] for index in indices], (indices + 1).astype(int).tolist()


def _has_ica(EEG: dict[str, Any]) -> bool:
    weights = np.asarray(EEG.get("icaweights", []), dtype=float)
    return weights.size > 0 and weights.ndim == 2


def _channel_indices(value: Any, labels: list[str], original_labels: list[str] | None = None) -> np.ndarray:
    if value is None or value == "" or (isinstance(value, str) and value.lower() == "channels"):
        return np.arange(len(labels), dtype=int)
    if isinstance(value, str):
        requested = [value]
    elif isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value):
        requested = list(value)
    else:
        indices = numeric_vector(value, dtype=int)
        if indices.size == 0:
            return np.arange(len(labels), dtype=int)
        # Channel numbers refer to the input montage even if interpolation moved rows.
        source = original_labels if original_labels is not None else labels
        if np.any(indices < 1) or np.any(indices > len(source)):
            raise ValueError(f"channels must be 1-based and within 1..{len(source)}")
        if source == labels:
            return indices.astype(int) - 1
        positions = {label: index for index, label in enumerate(labels)}
        return np.asarray([positions[source[index - 1]] for index in indices], dtype=int)
    lookup = {label.lower(): index for index, label in enumerate(labels)}
    if original_labels is not None and original_labels != labels:
        # A template can add FZ alongside recorded Fz. Prefer the recorded spelling.
        recorded = set(original_labels)
        lookup.update((label.lower(), index) for index, label in enumerate(labels) if label in recorded)
    missing = [label for label in requested if label.lower() not in lookup]
    if missing:
        raise ValueError(f"Unknown channel label(s): {', '.join(missing)}")
    return np.asarray([lookup[label.lower()] for label in requested], dtype=int)


def _component_indices(value: Any, count: int) -> np.ndarray:
    if value is None or value == "" or (isinstance(value, str) and value.lower() in {"components", "all"}):
        return np.arange(count, dtype=int)
    indices = numeric_vector(value, dtype=int)
    if indices.size == 0:
        return np.arange(count, dtype=int)
    if np.any(indices < 1) or np.any(indices > count):
        raise ValueError(f"components must be 1-based and within 1..{count}")
    return indices.astype(int) - 1


def _parameters(
    EEG: dict[str, Any],
    freqs: Any,
    cycles: Any,
    freqphase: Any,
    cyclephase: Any,
    padratio: Any,
    freqscale: str,
    pac_options: dict[str, Any],
) -> dict[str, Any]:
    srate = float(EEG.get("srate", 1.0) or 1.0)
    return {
        "cycles": _vector_or_default(cycles, [8.0]),
        "padratio": int(numeric_vector(padratio, dtype=int)[0]) if numeric_vector(padratio, dtype=int).size else 1,
        "freqphase": _vector_or_default(freqphase, [5.0]),
        "cyclephase": _vector_or_default(cyclephase, [3.0]),
        "freqscale": str(freqscale or "log"),
        "freqs": _vector_or_default(freqs, [12.0, srate / 2.0]),
        "pac_options": deepcopy(pac_options),
    }


def _pac_request(params: dict[str, Any], channels2: list[str], timerange: Any, freqrange: Any) -> str:
    # One JSON text, since the separate fields change type after a .study save and reload.
    parameters = deepcopy(params)
    parameters["pac_options"].pop("newfig", None)
    request = {
        "parameters": parameters,
        "channels2": [label.lower() for label in channels2],
        "timerange": numeric_vector(timerange, dtype=float).tolist(),
        "freqrange": numeric_vector(freqrange, dtype=float).tolist(),
    }
    return json.dumps(json_safe(request), sort_keys=True)


def _vector_or_default(value: Any, default: list[float]) -> list[float]:
    values = numeric_vector(value, dtype=float)
    if values.size == 0:
        values = np.asarray(default, dtype=float)
    return values.astype(float).tolist()


def _apply_ranges(
    values: np.ndarray, times: np.ndarray, freqs: np.ndarray, timerange: Any, freqrange: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    time_mask = _range_mask(times, timerange, "timerange")
    freq_mask = _range_mask(freqs, freqrange, "freqrange")
    return values[freq_mask, :][:, time_mask], np.asarray(times)[time_mask], np.asarray(freqs)[freq_mask]


def _range_mask(axis: np.ndarray, bounds: Any, name: str) -> np.ndarray:
    return range_mask(axis, bounds, name=name, empty_message=f"{name} does not include any PAC samples")


def _check_axis(existing: Any, candidate: np.ndarray, name: str) -> np.ndarray:
    candidate = np.asarray(candidate, dtype=float).ravel()
    if existing is None:
        return candidate
    if candidate.shape != np.asarray(existing).shape or not np.allclose(candidate, existing, equal_nan=True):
        raise ValueError(f"datasets do not share compatible {name}")
    return np.asarray(existing, dtype=float)


def _ensure_channel_groups(study: dict[str, Any], labels: list[str], selected: np.ndarray) -> list[dict[str, Any]]:
    existing = [group for group in study.get("changrp") or [] if isinstance(group, dict)]
    by_name: dict[str, dict[str, Any]] = {}
    for group in existing:
        key = str(group.get("name") or "").lower()
        if key and key not in by_name:
            by_name[key] = group
    dataset_numbers = list(range(1, len(study.get("datasetinfo") or []) + 1))
    groups = []
    for channel_index in selected:
        eeglab_index = int(channel_index + 1)
        label = labels[int(channel_index)]
        existing_group = by_name.get(label.lower())
        if existing_group is None:
            group = {
                "name": label,
                "channels": [label],
                "sets": list(dataset_numbers),
                "inds": [eeglab_index],
                "measureinfo": {
                    "kind": "channels",
                    "datasets": list(dataset_numbers),
                    "channels": [label],
                    "computed": [],
                },
            }
        else:
            group = deepcopy(existing_group)
            group["inds"] = [eeglab_index]
        groups.append(group)
    return groups


def _pac_is_current(group: dict[str, Any], dataset_ids: list[str]) -> bool:
    recorded = pac_dataset_identities(group)
    return recorded is not None and list(recorded) == dataset_ids


def _drop_stale_pac(study: dict[str, Any], dataset_ids: list[str]) -> None:
    for group in study.get("changrp") or []:
        if not isinstance(group, dict) or pac_dataset_identities(group) is None or _pac_is_current(group, dataset_ids):
            continue
        for field in PAC_FIELDS:
            group.pop(field, None)
        measureinfo = group["measureinfo"]
        measureinfo.pop("pac")
        measureinfo["computed"] = [name for name in measureinfo.get("computed") or [] if name != "pac"]


def _replace_channel_groups(study: dict[str, Any], updated: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups = [deepcopy(group) for group in study.get("changrp") or [] if isinstance(group, dict)]
    lookup: dict[str, int] = {}
    for index, group in enumerate(groups):
        key = str(group.get("name") or "").lower()
        if key and key not in lookup:
            lookup[key] = index
    for group in updated:
        key = str(group.get("name") or "").lower()
        if key and key in lookup:
            groups[lookup[key]] = group
        else:
            if key:
                lookup[key] = len(groups)
            groups.append(group)
    return groups


def _eeg_tlimits(EEG: dict[str, Any]) -> list[float]:
    return [float(EEG.get("xmin", 0.0) or 0.0) * 1000.0, float(EEG.get("xmax", 0.0) or 0.0) * 1000.0]


def _looks_like_study(value: dict[str, Any]) -> bool:
    return isinstance(value, dict) and ("datasetinfo" in value or "design" in value or "changrp" in value)


def _dataset_history_command(**kwargs: Any) -> str:
    if not is_empty_value(kwargs["interp"]):
        # A MATLAB 1-by-0 coordinate would otherwise replay as [[]], a nonempty list.
        kwargs["interp"] = [
            {key: [] if isinstance(v, np.ndarray) and not v.size else v for key, v in loc.items()}
            for loc in chanlocs_as_list(kwargs["interp"])
        ]
    pac_options = kwargs.pop("pac_options")
    kwargs.update(pac_options)
    return build_python_call(
        ("PACDATA", "PACTIMES", "PACFREQS", "PARAMETERS"),
        "std_pac",
        "EEG",
        **kwargs,
    )


__all__ = ["std_pac"]
