"""Arrange dataset/component measure caches into STUDY design cells."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eegprep.functions.popfunc._chanutils import channel_has_coordinates
from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.studyfunc._cluster_utils import cluster_list, dataset_for_study_set, sets_array
from eegprep.functions.studyfunc._study_utils import (
    AlignedComponentCache,
    align_component_cache,
    stored_dataset_positions,
)
from eegprep.functions.studyfunc.std_findsameica import std_findsameica
from eegprep.functions.studyfunc.std_precomp import (
    _ersp_scale,
    _power_to_db,
    _raw_power,
    _session_key,
    _trial_average_db,
    ersp_average,
    needs_ersp_mean,
)
from eegprep.functions.studyfunc.std_topoplot import _ica_locations, _map_polarity
from eegprep.functions.timefreqfunc.newtimef import _power_to_output
from eegprep.functions.timefreqfunc.newtimefbaseln import newtimefbaseln

_POOLING_ERROR = 'Pooling datasets requires current channel measures. Rerun std_precomp with recompute="on".'


@dataclass(frozen=True)
class GroupedMeasure:
    """A condition-by-group measure grid with case metadata."""

    cells: list[list[np.ndarray]]
    conditions: list[str]
    groups: list[str]
    cases: list[list[list[str]]]

    def output(self) -> list[np.ndarray] | list[list[np.ndarray]]:
        """Use a flat condition list for one-factor designs."""
        if len(self.groups) == 1:
            return [row[0] for row in self.cells]
        return self.cells


def group_channel_measures(
    study: dict[str, Any],
    data: list[np.ndarray],
    datatype: str,
    *,
    design: int,
    subject: Any = None,
    caches: list[dict[str, Any]] | None = None,
) -> GroupedMeasure:
    """Combine selected channel caches and split their dataset axis by design."""
    arrays = [np.asarray(values) for values in data]
    if not arrays:
        raise ValueError("No channel measure data were selected")
    expected = arrays[0].shape
    if any(array.shape != expected for array in arrays):
        raise ValueError("selected channel caches must have matching shapes")
    raw = np.stack(arrays, axis=1)
    if len(arrays) == 1:
        raw = raw[:, 0, ...]
    dataset_ids = np.arange(1, raw.shape[0] + 1, dtype=int)
    trial_values, trialinfo = _channel_trial_cases(study, caches or [], datatype, raw.shape[0])
    return _group_cases(
        study,
        raw,
        dataset_ids,
        datatype,
        design=design,
        subject=subject,
        component_cases=False,
        caches=caches or [],
        trial_values=trial_values,
        trialinfo=trialinfo,
    )


def group_component_measures(
    study: dict[str, Any],
    data: np.ndarray,
    datatype: str,
    *,
    alleeg: list[dict[str, Any]] | None,
    cluster_index: int,
    components: Any,
    design: int,
    subject: Any = None,
    source_cache: dict[str, Any] | None = None,
) -> GroupedMeasure:
    """Split parent or child component measures by STUDY design cells."""
    clusters = cluster_list(study)
    source = clusters[0]
    cache = source_cache or source
    aligned = align_component_cache(
        study, cache, np.asarray(cache.get(_data_field(datatype)), dtype=float), datatype.upper()
    )
    dataset_axis = np.arange(1, len(aligned.dataset_positions) + 1, dtype=int)
    component_axis = aligned.component_axis
    values = np.asarray(data)
    pairs = list(zip(aligned.pair_sets, aligned.pair_comps, strict=True))
    present = set(pairs)
    pool = datatype in {"erp", "ersp", "itc"}
    ica = cache["measureinfo"].get("ica_groups", [])

    def case_key(dataset: int, comp: int) -> tuple[str, str, int | None, int]:
        info = study["datasetinfo"][dataset - 1]
        stored = aligned.dataset_positions[dataset - 1]
        return (
            info.get("subject") or f"S{dataset}",
            _session_key(info),
            ica[stored] if stored < len(ica) else None,
            comp,
        )

    if cluster_index == 1:
        selection = _component_positions(components, component_axis)
        selected = [
            (dataset, int(component_axis[col]))
            for dataset in dataset_axis.tolist()
            for col in selection
            if (dataset, int(component_axis[col])) in present
            and (datatype == "erp" or not np.isnan(values[dataset - 1, col]).all())
        ]
    else:
        cluster = clusters[cluster_index - 1]
        sets = sets_array(cluster.get("sets"))
        comps = cluster["comps"]
        if sets.shape[1] != len(comps):
            raise ValueError("STUDY.cluster sets and comps lengths do not match")
        selection = _cluster_member_positions(components, len(comps))
        if pool:
            columns = [
                [(int(dataset), comp) for dataset in column if np.isfinite(dataset)]
                for column, comp in zip(sets.T, comps, strict=True)
            ]
            pairs = [pair for column in columns for pair in column]
            for dataset, comp in pairs:
                if not 1 <= dataset <= len(dataset_axis):
                    raise ValueError(f"Component measure cache is missing dataset {dataset}")
                if (dataset, comp) not in present:
                    raise ValueError(f"Component measure cache is missing component {comp} for dataset {dataset}")
            selected = [pair for index in selection for pair in columns[index]]
        else:
            selected = [(int(sets[0, index]), comps[index]) for index in selection]

    erp_members = _erp_members(study, alleeg, cache, aligned, pairs) if datatype == "erp" else {}
    case_keys = None
    if pool:
        keys = {pair: erp_members[pair].case if erp_members else case_key(*pair) for pair in dict.fromkeys(pairs)}
        if cluster_index == 1:
            selected = list(dict.fromkeys(selected))
        else:
            # A flat child can list the same IC once per run. Select cases in
            # requested order, then keep all their rows for design filtering.
            cases = {keys[pair]: [] for pair in selected}
            for pair, key in keys.items():
                if key in cases:
                    cases[key].append(pair)
            selected = [pair for members in cases.values() for pair in members]
        case_keys = [keys[pair] for pair in selected]
    rows = []
    dataset_ids = []
    case_labels = []
    trial_values = []
    trialinfo = []
    positions = []
    for index, (dataset, comp) in enumerate(selected):
        col = _axis_position(component_axis, comp, "component")
        row = _axis_position(dataset_axis, dataset, "dataset")
        rows.append(values[row, col] if cluster_index == 1 or pool else values[selection[index]])
        dataset_ids.append(dataset)
        case_labels.append(_component_label(study, dataset, comp))
        position = (int(aligned.dataset_positions[row]), int(aligned.comp_positions[col]))
        positions.append(position)
        trial_value, trial_rows = _component_trial_case(cache, datatype, *position)
        trial_values.append(trial_value)
        trialinfo.append(trial_rows)
    if not rows:
        raise ValueError("Selected STUDY cluster contains no cached components")
    return _group_cases(
        study,
        np.asarray(rows),
        np.asarray(dataset_ids, dtype=int),
        datatype,
        design=design,
        subject=subject,
        component_cases=True,
        caches=[cache],
        case_labels=case_labels,
        erp_rows=[erp_members[pair] for pair in selected] if erp_members else None,
        positions=positions,
        case_keys=case_keys,
        trial_values=trial_values,
        trialinfo=trialinfo,
    )


@dataclass(frozen=True)
class _ERPRow:
    case: int
    sign: int
    ntrials: int


def _erp_members(
    study: dict[str, Any],
    alleeg: list[dict[str, Any]] | None,
    cache: dict[str, Any],
    aligned: AlignedComponentCache,
    pairs: list[tuple[int, int]],
) -> dict[tuple[int, int], _ERPRow]:
    info = cache["measureinfo"]
    counts = info.get("ntrials", {}).get("erp", [])
    groups = info.get("ica_groups")
    if groups is None and alleeg:
        datasets = [dataset_for_study_set(study, alleeg, i + 1) for i in range(len(aligned.dataset_positions))]
        groups = std_findsameica(datasets)[1]
    elif groups is not None:
        groups = [groups[i] for i in aligned.dataset_positions]

    cases = {}
    for dataset, comp in dict.fromkeys(pairs):
        subject = study["datasetinfo"][dataset - 1].get("subject") or f"S{dataset}"
        group = groups[dataset - 1] if groups is not None else None
        cases.setdefault((subject, group, comp), []).append((dataset, comp))

    # std_readtopoclust determines signs on the whole cluster, before IC selection.
    representatives = [members[0] for members in cases.values()]
    signs = _erp_polarity(study, alleeg, representatives)
    rows = {}
    for case, members in enumerate(cases.values()):
        for dataset, comp in members:
            stored = aligned.dataset_positions[dataset - 1]
            rows[dataset, comp] = _ERPRow(case, int(signs[case]), counts[stored] if stored < len(counts) else 0)
    return rows


def _erp_polarity(
    study: dict[str, Any], alleeg: list[dict[str, Any]] | None, representatives: list[tuple[int, int]]
) -> np.ndarray:
    unsigned = np.ones(len(representatives), dtype=int)
    if not alleeg or len(representatives) < 2:
        return unsigned
    maps = []
    locations = []
    for dataset, comp in representatives:
        eeg = dataset_for_study_set(study, alleeg, dataset)
        inverse = np.asarray(eeg.get("icawinv", []), dtype=float)
        if inverse.ndim != 2 or comp > inverse.shape[1] or not np.size(eeg.get("chanlocs", [])):
            return unsigned
        locs = _ica_locations(eeg)
        if len(locs) != inverse.shape[0] or sum(map(channel_has_coordinates, locs)) < 2:
            return unsigned
        locations.append(locs)
        maps.append(inverse[:, comp - 1])
    return _map_polarity(maps, locations)


def _group_cases(
    study: dict[str, Any],
    raw: np.ndarray,
    dataset_ids: np.ndarray,
    datatype: str,
    *,
    design: int,
    subject: Any,
    component_cases: bool,
    caches: list[dict[str, Any]],
    case_labels: list[str] | None = None,
    erp_rows: list[_ERPRow] | None = None,
    positions: list[tuple[int, int]] | None = None,
    case_keys: list[Any] | None = None,
    trial_values: list[np.ndarray | None] | None = None,
    trialinfo: list[list[dict[str, Any]]] | None = None,
) -> GroupedMeasure:
    design_info = _design(study, design)
    variables = [item for item in design_info.get("variable") or [] if isinstance(item, dict)]
    if len(variables) > 2:
        raise NotImplementedError("STUDY measure plots support at most two design variables")
    conditions = _levels(variables[0]) if variables else [("All conditions", None)]
    groups = _levels(variables[1]) if len(variables) > 1 else [("All groups", None)]
    datasetinfo = study.get("datasetinfo") or []
    selected_subjects = _subject_values(subject)
    allowed_cases = {str(value) for value in (design_info.get("cases") or {}).get("value", [])}
    aligned: dict[int, np.ndarray] = {}

    cells: list[list[np.ndarray]] = []
    labels: list[list[list[str]]] = []
    for condition_label, condition_value in conditions:
        row = []
        row_labels = []
        for group_label, group_value in groups:
            pooled: dict[Any, list[tuple[int, np.ndarray | None]]] = {}
            by_subject: dict[str, list[tuple[int, np.ndarray | None]]] = {}
            selected_values = []
            labels_for_cell = []
            for position, dataset_id in enumerate(dataset_ids.tolist()):
                info = datasetinfo[dataset_id - 1]
                subject_name = str(info.get("subject") or f"S{dataset_id}")
                if selected_subjects and subject_name not in selected_subjects:
                    continue
                if allowed_cases and subject_name not in allowed_cases:
                    continue
                levels = [condition_value, group_value]
                trial_value = trial_values[position] if trial_values else None
                trial_rows = trialinfo[position] if trialinfo else []
                if not trial_rows:
                    trial_rows = [row for row in info.get("trialinfo") or [] if isinstance(row, dict)]
                matches, trial_mask = _case_selection(info, variables, levels, trial_rows, trial_value)
                if not matches:
                    continue
                if case_keys is not None:
                    key = case_keys[position]
                    if key not in pooled:
                        pooled[key] = []
                        labels_for_cell.append(case_labels[position])
                    pooled[key].append((position, trial_mask))
                elif component_cases:
                    value = raw[position]
                    if trial_mask is not None:
                        value = _aggregate_trials(trial_value[..., trial_mask], datatype, caches)
                    selected_values.append(value)
                    labels_for_cell.append(case_labels[position])
                else:
                    by_subject.setdefault(subject_name, []).append((position, trial_mask))
            for name, selections in by_subject.items():
                selected_values.append(_subject_mean(study, raw, selections, datatype, trial_values, caches, aligned))
                labels_for_cell.append(name)
            for members in pooled.values():
                if erp_rows:
                    selected_values.append(_component_erp_mean(raw, erp_rows, members, trial_values, caches))
                else:
                    selected_values.append(
                        _component_tf_mean(caches[0], datatype, raw, positions, members, trial_values)
                    )
            selected = np.asarray(selected_values) if selected_values else raw[:0, ...]
            row.append(_case_last(selected, datatype))
            row_labels.append(labels_for_cell)
        cells.append(row)
        labels.append(row_labels)
    return GroupedMeasure(
        cells,
        [label for label, _value in conditions],
        [label for label, _value in groups],
        labels,
    )


def _component_erp_mean(
    raw: np.ndarray,
    erp_rows: list[_ERPRow],
    members: list[tuple[int, np.ndarray | None]],
    trials: list[np.ndarray | None],
    caches: list[dict[str, Any]],
) -> np.ndarray:
    means = [raw[i] if mask is None else _aggregate_trials(trials[i][..., mask], "erp", caches) for i, mask in members]
    weights = [erp_rows[i].ntrials if mask is None else int(mask.sum()) for i, mask in members]
    if len(means) > 1 and not all(weights):
        raise ValueError('Pooling component ERPs requires trial counts. Rerun std_precomp with recompute="on".')
    mean = means[0] if len(means) == 1 else _weighted_mean(np.asarray(means), weights)
    return erp_rows[members[0][0]].sign * mean


def _component_tf_mean(
    cache: dict[str, Any],
    datatype: str,
    raw: np.ndarray,
    positions: list[tuple[int, int]],
    members: list[tuple[int, np.ndarray | None]],
    trials: list[np.ndarray | None],
) -> np.ndarray:
    masked = any(mask is not None for _, mask in members)
    if len(members) == 1 and not masked:
        return raw[members[0][0]]
    info = cache["measureinfo"]
    counts = info.get("ntrials", {}).get(datatype, [])
    missing = 'Pooling component measures requires current metadata. Rerun std_precomp with recompute="on".'
    params = info.get("erspparams")
    if datatype == "ersp":
        if params is None:
            raise ValueError(missing)
        for key, default in (("scale", "log"), ("basenorm", "off")):
            if str(params.get(key, default)).lower() != default:
                raise ValueError(f'Pooling ERSP requires {key}="{default}". Rerun std_precomp with recompute="on".')
        trialbase = str(params.get("trialbase", "off")).lower()
        if trialbase != "off" and not (masked and trialbase == "on"):
            raise ValueError('Pooling ERSP requires trialbase="off". Rerun std_precomp with recompute="on".')
        baseline = params.get("baseline", 0)
        limits = np.asarray(baseline, dtype=float).ravel()
        # With trialbase on, each cached trial already has its own baseline correction.
        normalize = trialbase == "off" and not (limits.size and np.isnan(limits[0]))

    values = []
    weights = []
    references = []
    for pos, mask in members:
        row, col = positions[pos]
        if row >= len(info.get("ica_groups", [])) or row >= len(counts) or not counts[row]:
            raise ValueError(missing)
        if masked:
            block = trials[pos]
            if block is None:
                raise ValueError("Pooling trial cells requires std_precomp with savetrials='on'")
            selected = block if mask is None else block[..., mask]
            weights.append(selected.shape[-1])
            value = np.mean(np.exp(1j * selected), axis=-1) if datatype == "itc" else np.nanmean(selected, axis=-1)
        else:
            weights.append(counts[row])
            if datatype == "itc":
                if row >= len(cache.get("itcangle", [])):
                    raise ValueError(missing)
                value = raw[pos] * np.exp(1j * np.asarray(cache["itcangle"][row][col]))
            else:
                value = 10.0 ** (raw[pos] / 10.0)
        if datatype == "ersp" and normalize:
            if row >= len(cache.get("erspbase", [])):
                raise ValueError(missing)
            # Undo each dataset's divisor before computing the cell baseline.
            base = np.asarray(cache["erspbase"][row][col]).reshape(-1, 1)
            reference = np.maximum(10.0 ** (base / 10.0), np.finfo(float).tiny)
            value = value * reference
            references.append(reference)
        values.append(value)
    mean = np.average(values, axis=0, weights=weights)
    if datatype == "itc":
        return np.abs(mean)
    if references:
        if masked:
            corrected, _, _ = newtimefbaseln(mean[..., None], cache["ersptimes"], baseline=baseline, singletrials="off")
            mean = corrected[..., 0]
        else:
            mean /= np.average(references, axis=0, weights=weights)
    return _power_to_db(mean)


def _case_selection(
    info: dict[str, Any],
    variables: list[dict[str, Any]],
    levels: list[Any],
    trialinfo: list[dict[str, Any]],
    trial_values: np.ndarray | None,
) -> tuple[bool, np.ndarray | None]:
    trial_mask = None
    for variable, level in zip(variables, levels):
        label = str(variable.get("label") or "")
        if label in info and _has_dataset_value(info[label]):
            if not _matches(info[label], level):
                return False, None
            continue
        if not any(label in row for row in trialinfo):
            return False, None
        if trial_values is None:
            raise ValueError(f"design variable {label!r} is trial-level; rerun std_precomp with savetrials='on'")
        if len(trialinfo) != trial_values.shape[-1]:
            raise ValueError("single-trial measure cache and trialinfo lengths do not match")
        current = np.asarray([_matches(row.get(label), level) for row in trialinfo], dtype=bool)
        trial_mask = current if trial_mask is None else trial_mask & current
    if trial_mask is not None and not np.any(trial_mask):
        return False, None
    return True, trial_mask


def _has_dataset_value(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and value == "")


def _aggregate_trials(values: np.ndarray, datatype: str, caches: list[dict[str, Any]]) -> np.ndarray:
    if datatype == "spec":
        logtrials = {cache.get("speclogtrials") for cache in caches}
        if None in logtrials:
            raise ValueError(
                "Spectrum trials lack logtrials, rerun std_precomp with savetrials='on' and recompute='on'."
            )
        if len(logtrials) != 1:
            raise ValueError("selected channel caches must have matching logtrials settings")
        return _trial_average_db(values, {"logtrials": next(iter(logtrials))})
    if datatype == "itc":
        return np.abs(np.nanmean(np.exp(1j * values), axis=-1))
    mean = np.nanmean(values, axis=-1)
    if datatype == "ersp":
        scales = [_ersp_scale(cache["measureinfo"].get("erspparams", {})) for cache in caches]
        if len(scales) == 1:
            return _power_to_output(mean, scales[0])
        return np.stack([_power_to_output(row, scale) for row, scale in zip(mean, scales, strict=True)])
    return mean


def _subject_mean(
    study: dict[str, Any],
    raw: np.ndarray,
    selections: list[tuple[int, np.ndarray | None]],
    datatype: str,
    trial_values: list[np.ndarray | None] | None,
    caches: list[dict[str, Any]],
    aligned: dict[int, np.ndarray],
) -> np.ndarray:
    if any(mask is not None for _, mask in selections):
        selected_trials = []
        for position, mask in selections:
            trials = trial_values[position] if trial_values else None
            if trials is None:
                raise ValueError("Pooling a trial-level design requires std_precomp with savetrials='on'")
            selected_trials.append(trials if mask is None else trials[..., mask])
        pooled = selected_trials[0] if len(selected_trials) == 1 else np.concatenate(selected_trials, axis=-1)
        return _aggregate_trials(pooled, datatype, caches)

    if len(selections) == 1:
        return raw[selections[0][0]]
    positions = [position for position, _ in selections]
    if len(caches) <= 1:
        return _pool_stored(study, raw[positions], positions, datatype, caches[0] if caches else {}, aligned)
    return np.stack(
        [
            _pool_stored(study, raw[positions, channel], positions, datatype, cache, aligned)
            for channel, cache in enumerate(caches)
        ]
    )


def _pool_stored(
    study: dict[str, Any],
    values: np.ndarray,
    positions: list[int],
    datatype: str,
    cache: dict[str, Any],
    aligned: dict[int, np.ndarray],
) -> np.ndarray:
    # std_readdata averages trials before taking the magnitude or converting power to dB.
    info = cache.get("measureinfo", {})
    if isinstance(info, dict) and "dataset_ids" in info and len(study.get("datasetinfo") or []) > max(positions):
        # Matching all datasets is slow, so each channel cache is matched once for all subjects and cells.
        if id(cache) not in aligned:
            aligned[id(cache)] = stored_dataset_positions(study, cache, datatype.upper())
        stored_positions = [int(aligned[id(cache)][i]) for i in positions]
    else:
        stored_positions = positions
    counts = info.get("ntrials", {}).get(datatype, [])
    if any(i >= len(counts) or not counts[i] for i in stored_positions):
        raise ValueError(_POOLING_ERROR)
    weights = [counts[i] for i in stored_positions]
    if datatype == "ersp":
        return _pool_ersp(values, stored_positions, weights, cache)
    if datatype == "spec":
        if "logtrials" not in info:
            raise ValueError(_POOLING_ERROR)
        if info["logtrials"]:
            return _weighted_mean(values, weights)
        return _power_to_output(_weighted_mean(10.0 ** (values / 10.0), weights), "log")
    if datatype == "itc":
        angles = cache.get("itcangle", [])
        if max(stored_positions) >= len(angles):
            raise ValueError(_POOLING_ERROR)
        vectors = values * np.exp(1j * np.asarray([angles[i] for i in stored_positions]))
        return np.abs(_weighted_mean(vectors, weights))
    return _weighted_mean(values, weights)


def _pool_ersp(values: np.ndarray, stored: list[int], weights: list[int], cache: dict[str, Any]) -> np.ndarray:
    params = cache["measureinfo"].get("erspparams")
    if not params or not {"baseline", "scale", "basenorm", "trialbase"}.issubset(params):
        raise ValueError(_POOLING_ERROR)
    if needs_ersp_mean(params):
        if max(stored) >= len(cache.get("erspmean", [])):
            raise ValueError(_POOLING_ERROR)
        power = np.asarray([cache["erspmean"][i] for i in stored])
        power[np.isnan(values)] = np.nan
        return ersp_average(_weighted_mean(power, weights), cache["ersptimes"], params)

    # Recover default power and omit each missing bin from its baseline as well.
    if max(stored) >= len(cache.get("erspbase", [])):
        raise ValueError(_POOLING_ERROR)
    if _raw_power(params):
        return _power_to_output(_weighted_mean(10.0 ** (values / 10.0), weights), "log")
    base = np.asarray([cache["erspbase"][i] for i in stored]).reshape(len(stored), -1, 1)
    base = np.maximum(base, 10.0 * np.log10(np.finfo(float).tiny))
    power = 10.0 ** ((values + base) / 10.0)
    reference = np.where(np.isnan(power), np.nan, 10.0 ** (base / 10.0))
    return _power_to_output(_weighted_mean(power, weights) / _weighted_mean(reference, weights), "log")


def _weighted_mean(values: np.ndarray, weights: list[int]) -> np.ndarray:
    masked = np.ma.array(values, mask=np.isnan(values))
    return np.ma.average(masked, axis=0, weights=weights).filled(np.nan)


def _channel_trial_cases(
    study: dict[str, Any], caches: list[dict[str, Any]], datatype: str, dataset_count: int
) -> tuple[list[np.ndarray | None], list[list[dict[str, Any]]]]:
    field = _trial_field(datatype)
    info_field = _trialinfo_field(datatype)
    cache_positions = [
        stored_dataset_positions(study, cache, datatype.upper(), expected_rows=len(stored))
        if isinstance((stored := cache.get(field)), list)
        else None
        for cache in caches
    ]
    values: list[np.ndarray | None] = []
    all_trialinfo: list[list[dict[str, Any]]] = []
    for current_position in range(dataset_count):
        channel_trials = []
        rows: list[dict[str, Any]] = []
        for cache, positions in zip(caches, cache_positions, strict=True):
            stored = cache.get(field)
            if positions is None or not isinstance(stored, list) or current_position >= positions.size:
                channel_trials = []
                break
            stored_position = int(positions[current_position])
            channel_trials.append(np.asarray(stored[stored_position], dtype=float))
            cached_rows = cache.get(info_field)
            if isinstance(cached_rows, list) and stored_position < len(cached_rows):
                rows = [row for row in cached_rows[stored_position] if isinstance(row, dict)]
        if channel_trials:
            shape = channel_trials[0].shape
            if any(item.shape != shape for item in channel_trials):
                raise ValueError("selected channel single-trial caches must have matching shapes")
            values.append(channel_trials[0] if len(channel_trials) == 1 else np.stack(channel_trials, axis=0))
        else:
            values.append(None)
        all_trialinfo.append(rows)
    return values, all_trialinfo


def _component_trial_case(
    source: dict[str, Any], datatype: str, dataset_position: int, component_position: int
) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    stored = source.get(_trial_field(datatype))
    value = None
    if isinstance(stored, list) and dataset_position < len(stored):
        dataset = stored[dataset_position]
        if isinstance(dataset, list) and component_position < len(dataset) and dataset[component_position] is not None:
            value = np.asarray(dataset[component_position], dtype=float)
    stored_rows = source.get(_trialinfo_field(datatype))
    rows = []
    if isinstance(stored_rows, list) and dataset_position < len(stored_rows):
        rows = [row for row in stored_rows[dataset_position] if isinstance(row, dict)]
    return value, rows


def _trial_field(datatype: str) -> str:
    return f"{datatype}datatrials"


def _trialinfo_field(datatype: str) -> str:
    return f"{datatype}trialinfo"


def _data_field(datatype: str) -> str:
    return f"{datatype}data"


def _axis_position(axis: np.ndarray, value: int, label: str) -> int:
    found = np.where(axis == value)[0]
    if not found.size:
        raise ValueError(f"{label} {value} is not present in the parent cluster cache")
    return int(found[0])


def _design(study: dict[str, Any], design: int) -> dict[str, Any]:
    designs = study.get("design") or []
    if not designs:
        return {"variable": [], "cases": {"value": []}}
    if design < 1 or design > len(designs):
        raise ValueError(f"design must be 1-based and within 1..{len(designs)}")
    return designs[design - 1]


def _levels(variable: dict[str, Any]) -> list[tuple[str, Any]]:
    values = list(variable.get("value") or [])
    if not values:
        return [(str(variable.get("label") or "All"), None)]
    return [(_level_label(value), value) for value in values]


def _level_label(value: Any) -> str:
    if isinstance(value, (list, tuple)):
        return " + ".join(str(item) for item in value)
    return str(value)


def _matches(actual: Any, level: Any) -> bool:
    if level is None:
        return True
    if isinstance(level, (list, tuple)):
        return any(_matches(actual, item) for item in level)
    return _equal(actual, level)


def _equal(left: Any, right: Any) -> bool:
    try:
        return bool(float(left) == float(right))
    except (TypeError, ValueError):
        return str(left) == str(right)


def _case_last(values: np.ndarray, datatype: str) -> np.ndarray:
    if datatype in {"erp", "spec"}:
        if values.ndim not in {2, 3}:
            raise ValueError("line-measure caches must have case, sample, and optional channel axes")
        order = (values.ndim - 1,) if values.ndim == 2 else (2, 1)
        return np.transpose(values, (*order, 0))
    if values.ndim not in {3, 4}:
        raise ValueError("time-frequency caches must have case, frequency, time, and optional channel axes")
    order = (1, 2) if values.ndim == 3 else (2, 3, 1)
    return np.transpose(values, (*order, 0))


def _component_positions(components: Any, axis: np.ndarray) -> np.ndarray:
    if components is None or (isinstance(components, str) and components.lower() == "all"):
        return np.arange(axis.size, dtype=int)
    requested = numeric_vector(components, dtype=int)
    positions = []
    for component in requested.tolist():
        found = np.where(axis == int(component))[0]
        if not found.size:
            raise ValueError(f"component {component} is not present in the parent cluster cache")
        positions.append(int(found[0]))
    return np.asarray(positions, dtype=int)


def _cluster_member_positions(components: Any, count: int) -> np.ndarray:
    if components is None or (isinstance(components, str) and components.lower() == "all"):
        return np.arange(count, dtype=int)
    requested = numeric_vector(components, dtype=int)
    if np.any(requested < 1) or np.any(requested > count):
        raise ValueError(f"comps must be 1-based cluster member positions within 1..{count}")
    return requested - 1


def _component_label(study: dict[str, Any], dataset_id: int, component_id: int) -> str:
    info = (study.get("datasetinfo") or [{}])[dataset_id - 1]
    return f"{info.get('subject') or f'S{dataset_id}'}/IC{component_id}"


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


__all__ = ["GroupedMeasure", "group_channel_measures", "group_component_measures"]
