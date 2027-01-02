"""Arrange dataset/component measure caches into STUDY design cells."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from eegprep.functions.popfunc.plot_utils import numeric_vector
from eegprep.functions.studyfunc._cluster_utils import cluster_list, sets_array
from eegprep.functions.studyfunc._study_utils import align_component_cache, stored_dataset_positions
from eegprep.functions.studyfunc.std_precomp import (
    _ersp_scale,
    _power_to_db,
    _raw_power,
    _session_key,
    _trial_average_db,
    ersp_average,
    needs_ersp_mean,
)
from eegprep.functions.timefreqfunc.newtimef import _power_to_output
from eegprep.functions.timefreqfunc.newtimefbaseln import _newtimefbaseln_list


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
    singletrials: bool = False,
    common_baseline: bool = False,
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
    trial_values, trialinfo = _channel_trial_cases(study, caches or [], datatype, raw.shape[0], singletrials)
    return _group_cases(
        study,
        raw,
        dataset_ids,
        datatype,
        design=design,
        subject=subject,
        component_ids=None,
        caches=caches or [],
        singletrials=singletrials,
        common_baseline=common_baseline,
        trial_values=trial_values,
        trialinfo=trialinfo,
    )


def group_component_measures(
    study: dict[str, Any],
    data: np.ndarray,
    datatype: str,
    *,
    cluster_index: int,
    components: Any,
    design: int,
    subject: Any = None,
    singletrials: bool = False,
    common_baseline: bool = False,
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
    pool = not singletrials and datatype in {"ersp", "itc"}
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

    member_columns = None
    if cluster_index == 1:
        selection = _component_positions(components, component_axis)
        pairs = [
            (int(dataset), int(component_axis[col]))
            for dataset in dataset_axis
            for col in selection
            if not np.isnan(values[dataset - 1, col]).all()
        ]
    else:
        cluster = clusters[cluster_index - 1]
        sets = sets_array(cluster.get("sets"))
        comps = cluster["comps"]
        selection = _cluster_member_positions(components, len(comps))
        if singletrials:
            # std_readdata builds compList in cluster column order, even for unsorted IC numbers.
            member_columns = []
            pairs = []
            for index in selection:
                for dataset in dict.fromkeys(sets[:, index]):
                    if np.isfinite(dataset):
                        member_columns.append(int(index))
                        pairs.append((int(dataset), comps[index]))
        elif pool:
            present = set(zip(aligned.pair_sets, aligned.pair_comps, strict=True))
            columns = [
                [(int(dataset), comp) for dataset in column if np.isfinite(dataset)]
                for column, comp in zip(sets.T, comps, strict=True)
            ]
            if any(pair not in present for column in columns for pair in column):
                raise ValueError("Component measure cache is missing a cluster member. Rerun std_precomp.")
            # A flat child can list the same IC once per run. Select cases in
            # requested order, then keep all their rows for design filtering.
            cases = {case_key(*pair): [] for index in selection for pair in columns[index]}
            for pair in dict.fromkeys(pair for column in columns for pair in column):
                key = case_key(*pair)
                if key in cases:
                    cases[key].append(pair)
            pairs = [pair for members in cases.values() for pair in members]
        else:
            pairs = [(int(sets[0, index]), comps[index]) for index in selection]
    rows = []
    dataset_ids = []
    trial_values = []
    trialinfo = []
    positions = []
    for index, (dataset, comp) in enumerate(pairs):
        col = _axis_position(component_axis, comp, "component")
        row = _axis_position(dataset_axis, dataset, "dataset")
        rows.append(values[row, col] if cluster_index == 1 or singletrials or pool else values[selection[index]])
        dataset_ids.append(dataset)
        position = (int(aligned.dataset_positions[row]), int(aligned.comp_positions[col]))
        positions.append(position)
        trial_value, trial_rows = _component_trial_case(cache, datatype, *position, singletrials)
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
        component_ids=[comp for _, comp in pairs],
        caches=[cache],
        singletrials=singletrials,
        common_baseline=common_baseline,
        member_columns=member_columns,
        cache_positions=positions,
        case_keys=[case_key(*pair) for pair in pairs] if pool else None,
        trial_values=trial_values,
        trialinfo=trialinfo,
    )


def _group_cases(
    study: dict[str, Any],
    raw: np.ndarray,
    dataset_ids: np.ndarray,
    datatype: str,
    *,
    design: int,
    subject: Any,
    component_ids: list[int] | None,
    caches: list[dict[str, Any]],
    singletrials: bool,
    common_baseline: bool,
    trial_values: list[np.ndarray | None],
    trialinfo: list[list[dict[str, Any]]],
    member_columns: list[int] | None = None,
    cache_positions: list[tuple[int, int]] | None = None,
    case_keys: list[tuple[str, str, int | None, int]] | None = None,
) -> GroupedMeasure:
    design_info = _design(study, design)
    variables = [item for item in design_info.get("variable") or [] if isinstance(item, dict)]
    if len(variables) > 2:
        raise NotImplementedError("STUDY measure plots support at most two design variables")
    conditions = _levels(variables[0]) if variables else [("All conditions", None)]
    groups = _levels(variables[1]) if len(variables) > 1 else [("All groups", None)]
    datasetinfo = study.get("datasetinfo") or []
    selected_subjects = _subject_values(subject)
    allowed_cases = {str(value): i for i, value in enumerate((design_info.get("cases") or {}).get("value", []))}
    positions = list(enumerate(dataset_ids.tolist()))
    if singletrials:

        def trial_order(item):
            pos, dataset = item
            name = str(datasetinfo[dataset - 1].get("subject") or f"S{dataset}")
            order = member_columns if member_columns is not None else component_ids
            return allowed_cases.get(name, 0), order[pos] if order else 0, dataset

        positions.sort(key=trial_order)

    cells: list[list[np.ndarray]] = []
    labels: list[list[list[str]]] = []
    shared: dict[str | int | tuple[str, str, int | None, int], list[np.ndarray]] = {}
    for condition_label, condition_value in conditions:
        row = []
        row_labels = []
        for group_label, group_value in groups:
            selections: dict[str | int | tuple[str, str, int | None, int], list[tuple[int, np.ndarray | None]]] = {}
            selected_values = []
            labels_for_cell = []
            for position, dataset_id in positions:
                info = datasetinfo[dataset_id - 1]
                subject_name = str(info.get("subject") or f"S{dataset_id}")
                if selected_subjects and subject_name not in selected_subjects:
                    continue
                if allowed_cases and subject_name not in allowed_cases:
                    continue
                levels = [condition_value, group_value]
                trial_value = trial_values[position]
                trial_rows = trialinfo[position]
                if not trial_rows:
                    trial_rows = [row for row in info.get("trialinfo") or [] if isinstance(row, dict)]
                matches, trial_mask = _case_selection(info, variables, levels, trial_rows, trial_value)
                if not matches:
                    continue
                label = _component_label(study, dataset_id, component_ids[position]) if component_ids else subject_name
                if singletrials:
                    if trial_value is None:
                        raise ValueError("Missing trials. Rerun std_precomp with savetrials='on' and recompute='on'.")
                    indices = np.arange(trial_value.shape[-1]) if trial_mask is None else np.flatnonzero(trial_mask)
                    labels_for_cell.extend(f"{label}/trial {i + 1}" for i in indices)
                    selected_values.append(np.moveaxis(trial_value[..., indices], -1, 0))
                    continue
                key = position if component_ids else subject_name
                if case_keys is not None:
                    key = case_keys[position]
                if key not in selections:
                    labels_for_cell.append(label)
                selections.setdefault(key, []).append((position, trial_mask))
            shared_indices = {}
            for key, cases in selections.items():
                if datatype == "ersp" and any(mask is not None for _, mask in cases):
                    value = _ersp_cell(cases, trial_values, caches, common_baseline)
                    if common_baseline:
                        shared_indices[key] = len(selected_values)
                elif case_keys is not None:
                    value = _component_tf_mean(caches[0], datatype, raw, cache_positions, cases, trial_values)
                else:
                    value = _subject_mean(study, raw, cases, datatype, trial_values, caches)
                selected_values.append(value)
            if singletrials and selected_values:
                selected = np.concatenate(selected_values)
                if datatype == "spec":
                    selected = _power_to_db(selected)
                elif datatype == "ersp":
                    _check_ersp_units(caches)
            else:
                selected = np.asarray(selected_values) if selected_values else raw[:0, ...]
            # Keep views into the cell so each case can share its baseline across conditions.
            for key, index in shared_indices.items():
                shared.setdefault(key, []).append(selected[index])
            row.append(_case_last(selected, datatype))
            row_labels.append(labels_for_cell)
        cells.append(row)
        labels.append(row_labels)
    for means in shared.values():
        _ersp_common_baseline(means, caches)
    return GroupedMeasure(
        cells,
        [label for label, _value in conditions],
        [label for label, _value in groups],
        labels,
    )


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
        if trialbase != "off":
            raise ValueError('Pooling ERSP requires trialbase="off". Rerun std_precomp with recompute="on".')
        baseline = params.get("baseline", 0)
        limits = np.asarray(baseline, dtype=float).ravel()
        normalize = not (limits.size and np.isnan(limits[0]))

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
            value = np.mean(np.exp(1j * selected), axis=-1)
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
            raise ValueError(
                f"design variable {label!r} is trial-level; rerun std_precomp with savetrials='on' and recompute='on'"
            )
        if len(trialinfo) != trial_values.shape[-1]:
            raise ValueError("single-trial measure cache and trialinfo lengths do not match")
        current = np.asarray([_matches(row.get(label), level) for row in trialinfo], dtype=bool)
        trial_mask = current if trial_mask is None else trial_mask & current
    if trial_mask is not None and not np.any(trial_mask):
        return False, None
    return True, trial_mask


def _has_dataset_value(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and value == "")


def _check_ersp_units(caches: list[dict[str, Any]]) -> None:
    output_units = set()
    for cache in caches:
        info = cache.get("measureinfo", {})
        params = info.get("erspparams")
        unit = info.get("trial_cache", {}).get("erspdatatrials")
        if not isinstance(params, dict) or unit in (None, "linear baseline-corrected power"):
            raise ValueError('Outdated ERSP trials. Rerun std_precomp with recompute="on" and savetrials="on".')
        raw = _raw_power(params)
        output_units.add((_ersp_scale(params), raw, not raw and params["basenorm"] == "on"))
    if len(output_units) > 1:
        raise ValueError(
            'Mixed ERSP units. Rerun std_precomp for these channels together with recompute="on" and savetrials="on".'
        )


def _ersp_cell(
    cases: list[tuple[int, np.ndarray | None]],
    trial_values: list[np.ndarray | None],
    caches: list[dict[str, Any]],
    common_baseline: bool,
) -> np.ndarray:
    selected = []
    for position, mask in cases:
        trials = trial_values[position]
        if trials is None:
            raise ValueError("Trial-level ERSP requires std_precomp with savetrials='on'")
        selected.append(trials if mask is None else trials[..., mask])
    _check_ersp_units(caches)
    mean = np.nanmean(np.concatenate(selected, axis=-1), axis=-1)
    if not common_baseline:
        channels = mean[None] if len(caches) == 1 else mean
        for channel, cache in zip(channels, caches, strict=True):
            channel[:] = ersp_average(channel, cache["ersptimes"], cache["measureinfo"]["erspparams"])
    return mean


def _ersp_common_baseline(means: list[np.ndarray], caches: list[dict[str, Any]]) -> None:
    """Apply a shared baseline in place to one case's trial cells."""
    for index, cache in enumerate(caches):
        params = cache["measureinfo"]["erspparams"]
        channels = means if len(caches) == 1 else [mean[index] for mean in means]
        corrected, _, _ = _newtimefbaseln_list(
            [channel[..., None] for channel in channels],
            cache["ersptimes"],
            commonbase="on",
            singletrials="off",
            powbase=None,
            baseline=params["baseline"],
            basenorm=params["basenorm"],
            trialbase=params["trialbase"],
        )
        for channel, values in zip(channels, corrected, strict=True):
            channel[:] = _power_to_output(values[..., 0], _ersp_scale(params))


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
    return np.nanmean(values, axis=-1)


def _subject_mean(
    study: dict[str, Any],
    raw: np.ndarray,
    selections: list[tuple[int, np.ndarray | None]],
    datatype: str,
    trial_values: list[np.ndarray | None],
    caches: list[dict[str, Any]],
) -> np.ndarray:
    if datatype != "ersp":
        values = [
            raw[position] if mask is None else _aggregate_trials(trial_values[position][..., mask], datatype, caches)
            for position, mask in selections
        ]
        return values[0] if len(values) == 1 else np.nanmean(values, axis=0)
    if len(selections) == 1:
        return raw[selections[0][0]]
    positions = [position for position, _ in selections]
    if not caches:
        raise ValueError('Pooling ERSP requires current channel measures. Rerun std_precomp with recompute="on".')
    if len(caches) == 1:
        return _pool_stored(study, raw[positions], positions, caches[0])
    return np.stack(
        [_pool_stored(study, raw[positions, channel], positions, cache) for channel, cache in enumerate(caches)]
    )


def _pool_stored(study: dict[str, Any], values: np.ndarray, positions: list[int], cache: dict[str, Any]) -> np.ndarray:
    info = cache["measureinfo"]
    counts = info.get("ntrials", {}).get("ersp", [])
    params = info.get("erspparams")
    stored = stored_dataset_positions(study, cache, "ERSP")[positions]
    error = 'Pooling ERSP requires current channel measures. Rerun std_precomp with recompute="on".'
    if not params or not {"baseline", "scale", "basenorm", "trialbase"}.issubset(params):
        raise ValueError(error)
    if any(i >= len(counts) or not counts[i] for i in stored):
        raise ValueError(error)
    weights = [counts[i] for i in stored]
    if needs_ersp_mean(params):
        if max(stored) >= len(cache.get("erspmean", [])):
            raise ValueError(error)
        power = np.asarray([cache["erspmean"][i] for i in stored])
        power[np.isnan(values)] = np.nan
        return ersp_average(_weighted_mean(power, weights), cache["ersptimes"], params)

    # Recover default power and omit each missing bin from its baseline as well.
    if max(stored) >= len(cache.get("erspbase", [])):
        raise ValueError(error)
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
    study: dict[str, Any], caches: list[dict[str, Any]], datatype: str, dataset_count: int, singletrials: bool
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
            trials = _trial_array(cache, datatype, stored_position, None, singletrials)
            if trials is None:
                channel_trials = []
                break
            channel_trials.append(trials)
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


def _trial_array(
    cache: dict[str, Any], datatype: str, dataset: int, component: int | None, singletrials: bool
) -> np.ndarray | None:
    def read(field):
        stored = cache.get(field)
        if not isinstance(stored, list) or dataset >= len(stored):
            return None
        values = stored[dataset]
        if component is not None:
            if not isinstance(values, list) or component >= len(values):
                return None
            values = values[component]
        return None if values is None else np.asarray(values, dtype=float)

    trials = read(_trial_field(datatype))
    if singletrials and datatype == "itc" and trials is not None:
        amplitude = read("itcamptrials")
        return None if amplitude is None else amplitude * np.exp(1j * trials)
    return trials


def _component_trial_case(
    source: dict[str, Any], datatype: str, dataset_position: int, component_position: int, singletrials: bool
) -> tuple[np.ndarray | None, list[dict[str, Any]]]:
    value = _trial_array(source, datatype, dataset_position, component_position, singletrials)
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
