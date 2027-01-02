"""Read cached STUDY measure arrays."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.popfunc._pop_utils import is_on
from eegprep.functions.studyfunc.std_precomp import restore_measure
from eegprep.functions.studyfunc._study_measure_cells import design_needs_trials
from eegprep.functions.popfunc.plot_utils import numeric_vector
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
    singletrials: str | bool = "off",
    plot_db: bool = False,
    **kwargs: Any,
) -> tuple[dict[str, Any], list[np.ndarray], np.ndarray, np.ndarray]:
    """Read STUDY measures from memory or the files beside the datasets.

    Rows follow STUDY.datasetinfo. ERSP uses linear power. Plotting uses
    baseline corrected decibels. For files, ``singletrials="on"`` returns
    trials on the last axis, with spectra in dB and complex ITC inputs.
    ERP images use milliseconds and image line numbers.
    """
    study = ensure_study(STUDY)
    trial_design = design is not None and design_needs_trials(study, design)
    measure = _datatype(infotype or datatype)
    single = is_on(singletrials)
    field = MEASURE_DATA_FIELDS[measure]
    targets = None
    if channels is not None:
        cached = channel_groups_holding(study, field)
        if not all_channels_requested(channels):
            if isinstance(channels, str):
                targets = [channels]
            elif all(isinstance(item, str) for item in np.atleast_1d(channels)):
                targets = list(channels)
            elif study.get("changrp"):
                targets = [group["name"] for group in _channel_groups(study, channels)]
        if trial_design:
            cached = [group for group in cached if measure + "datatrials" in group]
        if targets:
            names = {group["name"].lower() for group in cached}
            missing = any(label.lower() not in names for label in targets)
        else:
            missing = not cached or any(
                group.get("measureinfo", {}).get("file_rows", {}).get(measure, 0) > len(cached) for group in cached
            )
    else:
        parent = (study.get("cluster") or [{}])[0]
        missing = field not in parent or (trial_design and measure + "datatrials" not in parent)
    records = None
    if missing or single:
        records = restore_measure(
            study, ALLEEG, measure, channels is None, targets, savetrials=trial_design, singletrials=single
        )
    if single and not records:
        raise ValueError("Single trials require the precomputed measure files")
    if channels is not None:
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
            raw = _read_values(group, measure, plot_db, records if single else None, [group["name"]])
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
        return study, [_trial_last(item[0], measure, single) for item in data], x_axis, y_axis
    if clusters is not None or components is not None:
        cluster_index = _component_cluster_index(study, clusters)
        clusters_list = cluster_list(study)
        cluster = clusters_list[cluster_index - 1]
        source = clusters_list[0] if cluster_index > 1 else cluster
        raw = _read_values(source, measure, plot_db, records if single else None)
        aligned = align_component_cache(study, source, raw, measure.upper())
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
        return study, [_trial_last(data, measure, single)], x_axis, y_axis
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
    grid: bool = False,
    **_kwargs: Any,
) -> (
    tuple[dict[str, Any], list[np.ndarray], np.ndarray]
    | tuple[dict[str, Any], list[np.ndarray], np.ndarray, np.ndarray]
):
    """Read electrode maps or, with grid=True, saved grids and both coordinate axes."""
    study = ensure_study(STUDY)
    field = "topogrid" if grid else "topodata"
    if field not in (study.get("cluster") or [{}])[0]:
        restore_measure(study, ALLEEG, "scalp", True)
    clusters_list = cluster_list(study)
    cluster_index = _component_cluster_index(study, clusters)
    cluster = clusters_list[cluster_index - 1]
    source = clusters_list[0] if cluster_index > 1 else cluster
    if field not in source:
        raise ValueError("component scalp topographies have not been precomputed")
    aligned = align_component_cache(study, source, np.asarray(source[field], dtype=float), "scalp topography")
    data = aligned.data
    if cluster_index > 1:
        dataset_axis = np.arange(1, len(aligned.dataset_positions) + 1, dtype=int)
        data = _cluster_component_data(cluster, data, components, dataset_axis, aligned.component_axis)
    elif components is not None:
        selected = component_measure_selection(components, aligned.component_axis)
        data = data[:, selected, :]
    if grid:
        return study, [data], np.asarray(source["topox"]), np.asarray(source["topoy"])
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
    """Read EEGPrep-owned cached STUDY PAC data when present."""
    _ = ALLEEG, design, condition, onepersubj, forceread, recompute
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
        groups = [cluster_list(study)[cluster_index - 1]]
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
    return np.asarray(rows)


def _axis_position(axis: np.ndarray, value: int, label: str) -> int:
    return axis_position(axis, value, label)


def _parent_cluster_requested(clusters: Any) -> bool:
    return clusters is None or (isinstance(clusters, str) and clusters in {"", "components"})


def _trial_last(data, measure, single):
    if single:
        return np.moveaxis(data, -3 if measure in ("ersp", "itc") else -2, -1)
    return data


def _read_values(group, measure, plot_db, records, labels=None):
    if records:
        if measure == "erpim":
            raise ValueError("ERP images have no single-trial output")
        keys = labels or group["measureinfo"]["components"]
        rows = []
        for record in records:
            columns = []
            for key in keys:
                values = record.values[key]
                if measure == "spec":
                    values = 10 * np.log10(values.astype(float))
                if measure == "ersp":
                    values = (values * values.conj()).real
                columns.append(np.moveaxis(values, -1, 0))
            rows.append(columns[0] if labels else columns)
        return np.asarray(rows)
    if measure == "ersp" and not plot_db and "ersppower" in group:
        return np.asarray(group["ersppower"])

    field = MEASURE_DATA_FIELDS[measure]
    if field not in group:
        raise ValueError(f"{measure.upper()} measures have not been precomputed")
    return np.asarray(group[field], dtype=float)


def _slice_measure_data(
    data: np.ndarray, group: dict[str, Any], measure: str, timerange: Any, freqrange: Any
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_axis = _x_axis(group, measure)
    y_axis = _y_axis(group, measure)
    values = np.asarray(data)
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
