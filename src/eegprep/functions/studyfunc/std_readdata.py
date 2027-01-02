"""Read cached STUDY measure arrays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import scipy.io

from eegprep.functions.popfunc._pop_utils import is_on
from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.popfunc.pop_loadset_h5 import _read_value
from eegprep.functions.studyfunc._cluster_utils import cluster_list, sets_array
from eegprep.functions.studyfunc._study_utils import (
    MEASURE_DATA_FIELDS,
    MEASURE_X_AXIS_FIELDS,
    MEASURE_Y_AXIS_FIELDS,
    align_component_cache,
    all_channels_requested,
    axis_position,
    channel_groups_holding,
    component_dataset_axis as _shared_component_dataset_axis,
    component_measure_axis as _shared_component_measure_axis,
    dataset_identities,
    ensure_study,
    pac_dataset_identities,
    pac_request,
    range_mask,
    stored_dataset_positions,
)


def std_readdata(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None = None,
    *,
    datatype: str = "erp",
    channels: Any = None,
    clusters: Any = None,
    components: Any = None,
    design: int | None = None,
    timerange: Any = None,
    freqrange: Any = None,
    subject: Any = None,
    infotype: str | None = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray, np.ndarray]:
    """Read precomputed STUDY measures from EEGPrep's in-memory cache.

    For ``datatype='erpim'``, the axes are times in ms and image line numbers.
    Smoothed sort values remain in the channel or cluster's ``erpimevents``.
    Stored rows follow the current ``STUDY.datasetinfo`` order; uncached
    datasets raise until ``std_precomp`` runs again.
    """
    study = ensure_study(STUDY)
    _ = design, ALLEEG, kwargs
    measure = _datatype(infotype or datatype)
    if channels is not None:
        field = MEASURE_DATA_FIELDS[measure]
        if all_channels_requested(channels):
            groups = channel_groups_holding(study, field)
            if not groups:
                if not study.get("changrp"):
                    raise ValueError("No channel measures are stored in STUDY.changrp")
                raise ValueError(f"{measure.upper()} measures have not been precomputed")
        else:
            groups = _channel_groups(study, channels)
            missing = [group["name"] for group in groups if field not in group]
            if missing:
                raise ValueError(
                    f"{measure.upper()} measures have not been precomputed for channel(s): {', '.join(missing)}"
                )
        data = []
        for group in groups:
            raw = _data_array(group, measure)
            positions = stored_dataset_positions(study, group, measure.upper(), expected_rows=raw.shape[0])
            data.append(
                _slice_measure_data(
                    _subject_filter(raw[positions, ...], study, subject), group, measure, timerange, freqrange
                )
            )
        _, x_axis, y_axis = data[0]
        for group, (_, x, y) in zip(groups[1:], data[1:], strict=True):
            if not np.array_equal(x, x_axis) or not np.array_equal(y, y_axis):
                raise ValueError(
                    f"{measure.upper()} axes differ for channels {groups[0]['name']} and {group['name']}. "
                    "Recompute them in one call or read them separately."
                )
        return study, [item[0] for item in data], x_axis, y_axis
    if clusters is not None or components is not None:
        cluster_index = _component_cluster_index(study, clusters)
        clusters_list = cluster_list(study)
        cluster = clusters_list[cluster_index - 1]
        source = clusters_list[0] if cluster_index > 1 else cluster
        aligned = align_component_cache(study, source, _data_array(source, measure), measure.upper())
        data = aligned.data
        if cluster_index > 1 and _subject_values(subject):
            raise ValueError("subject filter requires a parent component cache with a dataset axis")
        if cluster_index > 1:
            dataset_axis = np.arange(1, len(aligned.dataset_positions) + 1, dtype=int)
            data = _cluster_component_data(cluster, data, components, dataset_axis, aligned.component_axis)
        elif components is not None:
            selected = component_measure_selection(components, aligned.component_axis)
            data = data[:, selected, ...]
        data, x_axis, y_axis = _slice_measure_data(data, source, measure, timerange, freqrange)
        if cluster_index == 1:
            data = _subject_filter(data, study, subject)
        return study, [data], x_axis, y_axis
    raise ValueError("std_readdata requires channels or clusters/components")


def std_readerp(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None = None, **kwargs: Any):
    """Read cached STUDY ERP measures."""
    return std_readdata(STUDY, ALLEEG, datatype="erp", **kwargs)


def std_readspec(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None = None, **kwargs: Any):
    """Read cached STUDY spectrum measures."""
    return std_readdata(STUDY, ALLEEG, datatype="spec", **kwargs)


def std_readersp(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None = None, **kwargs: Any):
    """Read cached STUDY ERSP measures."""
    return std_readdata(STUDY, ALLEEG, datatype="ersp", **kwargs)


def std_readitc(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None = None, **kwargs: Any):
    """Read cached STUDY ITC measures."""
    return std_readdata(STUDY, ALLEEG, datatype="itc", **kwargs)


def std_readtopo(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None = None,
    *,
    clusters: Any = None,
    components: Any = None,
    **_kwargs: Any,
) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray]:
    """Read cached STUDY component scalp topographies."""
    _ = ALLEEG
    study = ensure_study(STUDY)
    clusters_list = cluster_list(study)
    cluster_index = _component_cluster_index(study, clusters)
    cluster = clusters_list[cluster_index - 1]
    source = clusters_list[0] if cluster_index > 1 else cluster
    if "topodata" not in source:
        raise ValueError("component scalp topographies have not been precomputed")
    aligned = align_component_cache(study, source, np.asarray(source["topodata"], dtype=float), "scalp topography")
    data = aligned.data
    if cluster_index > 1:
        dataset_axis = np.arange(1, len(aligned.dataset_positions) + 1, dtype=int)
        data = _cluster_component_data(cluster, data, components, dataset_axis, aligned.component_axis)
    elif components is not None:
        selected = component_measure_selection(components, aligned.component_axis)
        data = data[:, selected, :]
    channel_axis = np.arange(1, data.shape[-1] + 1, dtype=int) if data.ndim else np.asarray([], dtype=int)
    return study, [data], channel_axis


def std_readpac(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None = None,
    *,
    channels: Any = None,
    channels1: Any = None,
    channels2: Any = None,
    clusters: Any = None,
    clusters1: Any = None,
    clusters2: Any = None,
    components: Any = None,
    design: int | None = None,
    timerange: Any = None,
    freqrange: Any = None,
    condition: Any = None,
    onepersubj: Any = None,
    forceread: Any = None,
    recompute: Any = None,
    **kwargs: Any,
) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray, np.ndarray]:
    """Read cached STUDY PAC or saved cluster pairs as (pairs, frequencies, times)."""
    _ = design, condition
    if kwargs:
        unsupported = ", ".join(sorted(kwargs))
        raise ValueError(f"Unknown std_readpac option(s): {unsupported}")
    if components is not None:
        raise ValueError("std_readpac does not yet support component selection for PAC caches")
    study = ensure_study(STUDY)
    if channels is None:
        channels = channels1
    if clusters is None:
        clusters = clusters1
    if channels is not None:
        groups = _channel_groups(study, channels)
        if all_channels_requested(channels):
            groups = [group for group in groups if "pacdata" in group] or groups
        secondary = channels2
    else:
        cluster_index = _component_cluster_index(study, clusters)
        groups = cluster_list(study)
        first = groups[cluster_index - 1]
        if (
            channels2 is None
            and clusters1 is not None
            and clusters2 is not None
            and (is_on(forceread) or not _has_cluster_pac_cache(first.get("pacdata")))
        ):
            if is_on(recompute):
                raise NotImplementedError("EEGPrep cannot recompute PAC in .icapac files")
            second = groups[_component_cluster_index(study, clusters2) - 1]
            return _read_cluster_pac(study, ALLEEG, first, second, timerange, freqrange, onepersubj)
        groups = [first]
        secondary = clusters2
    missing = [group for group in groups if "pacdata" not in group]
    if missing:
        raise NotImplementedError(
            "STUDY PAC reading requires EEGPrep-owned pacdata caches; external LIMO/PAC toolbox output is not "
            "silently emulated"
        )
    recorded = [(group, pac_dataset_identities(group)) for group in groups]
    if any(ids is not None for _group, ids in recorded):
        current = dataset_identities(study)
        for group, ids in recorded:
            if ids is not None and list(ids) != current:
                raise ValueError(
                    f"The PAC of {group.get('name', 'this channel')} was computed from other datasets; "
                    "run std_pac again"
                )
    if len({pac_request(group) for group in groups}) > 1:
        raise ValueError(
            "The PAC of these channels was computed with different parameters; "
            "read them separately or run std_pac again on all of them"
        )
    # Groups computed with the same request share the first group's axes.
    first = groups[0]
    times = np.asarray(first.get("pactimes", []), dtype=float)
    freqs = np.asarray(first.get("pacfreqs", []), dtype=float)
    time_mask = _range_mask(times, timerange)
    freq_mask = _range_mask(freqs, freqrange)
    return (
        study,
        [_slice_pac_cache(group, freq_mask, time_mask, secondary) for group in groups],
        times[time_mask],
        freqs[freq_mask],
    )


def _datatype(value: str) -> str:
    text = str(value or "erp").lower()
    if text == "timef":
        text = "ersp"
    if text not in MEASURE_DATA_FIELDS:
        raise ValueError("datatype must be 'erp', 'spec', 'ersp', 'itc', or 'erpim'")
    return text


def _channel_groups(study: dict[str, Any], channels: Any) -> list[dict[str, Any]]:
    groups = [group for group in study.get("changrp") or [] if isinstance(group, dict)]
    if not groups:
        raise ValueError("No channel measures are stored in STUDY.changrp")
    if all_channels_requested(channels):
        return groups
    if isinstance(channels, str):
        requested = [channels]
    elif isinstance(channels, (list, tuple)) and all(isinstance(item, str) for item in channels):
        requested = list(channels)
    else:
        indices = numeric_vector(channels, dtype=int)
        if np.any(indices < 1) or np.any(indices > len(groups)):
            raise ValueError(f"channels must be 1-based and within 1..{len(groups)}")
        return [groups[int(index) - 1] for index in indices]
    lookup = {str(group.get("name") or "").lower(): group for group in groups}
    missing = [label for label in requested if label.lower() not in lookup]
    if missing:
        raise ValueError(f"Unknown precomputed channel group(s): {', '.join(missing)}")
    return [lookup[label.lower()] for label in requested]


def _component_cluster_index(study: dict[str, Any], clusters: Any) -> int:
    cluster_list = [group for group in study.get("cluster") or [] if isinstance(group, dict)]
    if not cluster_list:
        raise ValueError("No component measures are stored in STUDY.cluster")
    if _parent_cluster_requested(clusters):
        return 1
    indices = numeric_vector(clusters, dtype=int)
    if indices.size != 1:
        raise ValueError("Only one component cluster can be read at a time")
    index = int(indices[0])
    if index < 1 or index > len(cluster_list):
        raise ValueError(f"clusters must be 1-based and within 1..{len(cluster_list)}")
    return index


def component_measure_axis(group: dict[str, Any], count: int) -> np.ndarray:
    """Return cached component IDs for a STUDY component-measure axis."""
    return _shared_component_measure_axis(group, count)


def component_dataset_axis(group: dict[str, Any], count: int) -> np.ndarray:
    """Return cached STUDY dataset IDs for a component-measure axis."""
    return _shared_component_dataset_axis(group, count)


def component_measure_selection(components: Any, axis: np.ndarray) -> np.ndarray:
    """Map EEGLAB-facing component IDs to cached component-axis positions."""
    axis = np.asarray(axis, dtype=int).ravel()
    if isinstance(components, str) and components.lower() == "all":
        return np.arange(axis.size, dtype=int)
    indices = numeric_vector(components, dtype=int)
    if indices.size == 0:
        return np.arange(axis.size, dtype=int)
    selected = []
    missing = []
    for value in indices.tolist():
        matches = np.where(axis == int(value))[0]
        if matches.size == 0:
            missing.append(int(value))
        else:
            selected.append(int(matches[0]))
    if missing:
        available = ", ".join(str(value) for value in axis.tolist()) or "none"
        requested = ", ".join(str(value) for value in missing)
        raise ValueError(f"components {requested} are not cached; available component IDs: {available}")
    return np.asarray(selected, dtype=int)


def _cluster_component_data(
    cluster: dict[str, Any],
    data: np.ndarray,
    components: Any,
    dataset_axis: np.ndarray,
    component_axis: np.ndarray,
) -> np.ndarray:
    if data.ndim < 2:
        raise ValueError("Component measure cache must have dataset and component axes")
    sets = sets_array(cluster.get("sets")).astype(int)
    comps = np.asarray(cluster.get("comps") or [], dtype=int).ravel()
    if sets.shape[1] != comps.size:
        raise ValueError("STUDY.cluster sets and comps lengths do not match")
    if comps.size == 0:
        raise ValueError("Selected STUDY cluster contains no components")
    if components is not None:
        requested = numeric_vector(components, dtype=int)
        if requested.size:
            keep = np.isin(comps, requested)
            sets = sets[:, keep]
            comps = comps[keep]
    if comps.size == 0:
        raise ValueError("Selected STUDY cluster contains no cached components")
    rows = []
    for study_set, component in zip(sets[0].tolist(), comps.tolist()):
        dataset_position = _axis_position(dataset_axis, int(study_set), f"dataset {study_set}")
        component_position = _axis_position(component_axis, int(component), f"component {component}")
        rows.append(data[dataset_position, component_position, ...])
    return np.asarray(rows, dtype=float)


def _axis_position(axis: np.ndarray, value: int, label: str) -> int:
    return axis_position(axis, value, label)


def _parent_cluster_requested(clusters: Any) -> bool:
    return clusters is None or (isinstance(clusters, str) and clusters in {"", "components"})


def _data_array(group: dict[str, Any], measure: str) -> np.ndarray:
    field = MEASURE_DATA_FIELDS[measure]
    if field not in group:
        raise ValueError(f"{measure.upper()} measures have not been precomputed")
    return np.asarray(group[field], dtype=float)


def _slice_measure_data(
    data: np.ndarray, group: dict[str, Any], measure: str, timerange: Any, freqrange: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_axis = _x_axis(group, measure)
    y_axis = _y_axis(group, measure)
    values = np.asarray(data, dtype=float)
    # std_readfile.m lines 406 and 417 cut the ERP image and the ERP in time only.
    if measure in ("erp", "erpim"):
        mask = _range_mask(x_axis, timerange)
        return values[..., mask], x_axis[mask], y_axis
    if measure == "spec":
        mask = _range_mask(x_axis, freqrange)
        return values[..., mask], x_axis[mask], y_axis
    time_mask = _range_mask(x_axis, timerange)
    freq_mask = _range_mask(y_axis, freqrange)
    return values[..., freq_mask, :][..., time_mask], x_axis[time_mask], y_axis[freq_mask]


def _has_cluster_pac_cache(data: Any) -> bool:
    if isinstance(data, (list, tuple)) and data:
        # EEGLAB pacdata{phase}{condition, group} loads as nested lists of
        # matrices. Even one filled slot can look like a numeric 4-D cache.
        first = data[0]
        if isinstance(first, list) and first and isinstance(first[0], np.ndarray):
            return False
        data = np.asarray(first)
    return isinstance(data, np.ndarray) and data.size > 0 and np.issubdtype(data.dtype, np.number)


def _read_icapac(eeg: dict[str, Any], components1: np.ndarray, components2: np.ndarray):
    path = Path(eeg["filepath"]) / (eeg["filename"][:-3] + "icapac")
    # MATLAB reshapes the amplitude dimension first in std_readpac.
    pairs = [f"comp{amp}_{phase}_pac" for phase in components2 for amp in components1]
    names = ["times", "freqs", "parameters", *pairs]
    with path.open("rb") as stream:
        is_hdf5 = stream.read(128).startswith(b"MATLAB 7.3")
    if is_hdf5:
        with h5py.File(path, "r") as handle:
            # The data field keeps singleton matrix axes in the v7.3 decoder.
            saved = {name: _read_value(handle[name], "data") for name in names if name in handle}
    else:
        saved = scipy.io.loadmat(path, variable_names=names, appendmat=False)
    for name in names:
        if name not in saved:
            raise ValueError(f"{path} does not contain {name}")

    # loadmat keeps the unsigned integers that MATLAB stores for whole numbers, and their differences wrap.
    times = np.ravel(saved["times"]).astype(float)
    freqs = np.ravel(saved["freqs"]).astype(float)
    cells = np.asarray(saved["parameters"], dtype=object).ravel()
    parameters = {
        str(np.asarray(key).item()): np.ravel(value).tolist()
        for key, value in zip(cells[::2], cells[1::2], strict=True)
    }
    values = []
    for name in pairs:
        matrix = np.asarray(saved[name])
        # EEGLAB std_pac squeezes a single amplitude frequency into a time column.
        if freqs.size == 1 and matrix.shape == (times.size, 1):
            matrix = matrix.T
        if matrix.shape != (freqs.size, times.size):
            raise ValueError(f"{path}: {name} does not match the frequency and time axes")
        if matrix.dtype.names == ("real", "imag"):
            matrix = matrix["real"] + 1j * matrix["imag"]
        values.append(matrix)
    return np.stack(values, dtype=np.result_type(np.float64, *values)), times, freqs, parameters


def _pac_cluster_indices(cluster: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    if "setinds" not in cluster or "allinds" not in cluster:
        raise ValueError("Reading cluster PAC requires setinds and allinds in both clusters")
    sets = np.asarray(cluster["setinds"], dtype=int).ravel()
    components = np.asarray(cluster["allinds"], dtype=int).ravel()
    if sets.size != components.size:
        raise ValueError("Cluster setinds and allinds must have equal length")
    return sets, components


def _read_cluster_pac(study, alleeg, cluster1, cluster2, timerange, freqrange, onepersubj):
    if not alleeg:
        raise ValueError("Reading cluster PAC requires ALLEEG")
    if len(study["condition"]) > 1 or len(study["group"]) > 1:
        raise NotImplementedError("Cluster PAC supports only one condition and group")
    sets1, comps1 = _pac_cluster_indices(cluster1)
    sets2, comps2 = _pac_cluster_indices(cluster2)
    data = []
    for subject in study["subject"]:
        datasets = [i for i, info in enumerate(study["datasetinfo"], 1) if info["subject"] == subject]
        shared1 = np.intersect1d(sets1, datasets)
        shared2 = np.intersect1d(sets2, datasets)
        if shared1.size > 1 or shared2.size > 1:
            raise ValueError(f"Cluster PAC does not support multiple sessions for subject {subject}")
        if not shared1.size or not shared2.size:
            continue
        index = int(shared1[0])
        if index != shared2[0]:
            raise ValueError(f"The two clusters use different datasets for subject {subject}")
        if index > len(alleeg) or alleeg[index - 1].get("subject") != subject:
            raise ValueError(f"ALLEEG dataset {index} does not match subject {subject}")
        eeg = alleeg[index - 1]
        values, times, freqs, params = _read_icapac(eeg, comps1[sets1 == index], comps2[sets2 == index])
        if not data:
            first_times, first_freqs, first_params = times, freqs, params
        elif params != first_params or not np.array_equal(freqs, first_freqs):
            raise ValueError(f"PAC parameters or frequencies differ for subject {subject}")
        elif times.size != first_times.size or not np.all(np.abs(times - first_times) < 1000 / eeg["srate"]):
            raise ValueError(f"PAC times differ for subject {subject}")
        data.append(values.mean(axis=0, keepdims=True) if is_on(onepersubj) else values)

    if not data:
        raise ValueError("The two PAC clusters have no subject in common")
    time_mask = _range_mask(first_times, timerange)
    freq_mask = _range_mask(first_freqs, freqrange)
    result = np.concatenate(data)[:, freq_mask, :][:, :, time_mask]
    return study, [result], first_times[time_mask], first_freqs[freq_mask]


def _slice_pac_cache(
    group: dict[str, Any], freq_mask: np.ndarray, time_mask: np.ndarray, secondary: Any = None
) -> np.ndarray:
    values = np.asarray(group["pacdata"], dtype=float)
    if values.ndim < 2:
        raise ValueError("PAC cache must have frequency and time axes")
    if values.shape[-2] != freq_mask.size or values.shape[-1] != time_mask.size:
        raise ValueError("PAC cache shape must end with pacfreqs and pactimes axes")
    sliced = values[..., freq_mask, :][..., time_mask]
    positions = _pac_secondary_positions(group, secondary)
    if positions is None:
        return sliced
    if sliced.ndim < 4:
        if positions.size == 1:
            return sliced
        raise ValueError("PAC cache does not have a secondary channel/component axis")
    return np.take(sliced, positions, axis=-3)


def _pac_secondary_positions(group: dict[str, Any], secondary: Any) -> np.ndarray | None:
    if secondary is None or (isinstance(secondary, str) and secondary.lower() in {"all", "channels"}):
        return None
    requested = numeric_vector(secondary, dtype=int)
    if requested.size == 0:
        return None
    axis = numeric_vector(group.get("pacchannels2"), dtype=int)
    if axis.size == 0:
        axis = np.arange(1, requested.size + 1, dtype=int)
    positions = []
    missing = []
    for value in requested.astype(int).tolist():
        matches = np.where(axis == value)[0]
        if matches.size:
            positions.append(int(matches[0]))
        else:
            missing.append(value)
    if missing:
        available = ", ".join(str(value) for value in axis.tolist()) or "none"
        requested_text = ", ".join(str(value) for value in missing)
        raise ValueError(f"PAC secondary channels/components {requested_text} are not cached; available: {available}")
    return np.asarray(positions, dtype=int)


def _range_mask(axis: np.ndarray, bounds: Any) -> np.ndarray:
    return range_mask(
        axis,
        bounds,
        name="range filters",
        empty_message="range filter does not include any cached measure samples",
    )


def _subject_filter(data: np.ndarray, study: dict[str, Any], subject: Any) -> np.ndarray:
    subjects = _subject_values(subject)
    if not subjects:
        return data
    datasetinfo = study.get("datasetinfo") or []
    if data.ndim == 0 or data.shape[0] != len(datasetinfo):
        raise ValueError("subject filter requires a dataset-axis cache")
    keep = [index for index, info in enumerate(datasetinfo) if str(info.get("subject") or "") in subjects]
    if not keep:
        raise ValueError("subject filter did not match any STUDY datasets")
    return data[np.asarray(keep, dtype=int), ...]


def _subject_values(subject: Any) -> set[str]:
    if subject is None or subject == "":
        return set()
    if isinstance(subject, str):
        return {subject}
    if isinstance(subject, np.ndarray):
        subject = subject.tolist()
    if isinstance(subject, (list, tuple, set)):
        return {str(item) for item in subject}
    return {str(subject)}


def _x_axis(group: dict[str, Any], measure: str) -> np.ndarray:
    return np.asarray(group.get(MEASURE_X_AXIS_FIELDS[measure], []), dtype=float)


def _y_axis(group: dict[str, Any], measure: str) -> np.ndarray:
    field = MEASURE_Y_AXIS_FIELDS.get(measure)
    if field is None:
        return np.asarray([], dtype=float)
    return np.asarray(group.get(field, []), dtype=float)


__all__ = [
    "component_dataset_axis",
    "component_measure_axis",
    "component_measure_selection",
    "std_readdata",
    "std_readerp",
    "std_readitc",
    "std_readpac",
    "std_readspec",
    "std_readersp",
    "std_readtopo",
]
