"""Build EEGLAB-style STUDY component preclustering arrays."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.popfunc.plot_utils import component_maps, python_literal
from eegprep.functions.popfunc._pop_utils import parse_numeric_sequence
from eegprep.functions.studyfunc.std_precomp import ersp_average, needs_ersp_mean
from eegprep.functions.studyfunc._study_utils import (
    axis_position,
    component_measure_axis,
    range_mask,
    stored_dataset_positions,
    within_bounds,
)
from eegprep.functions.studyfunc._cluster_utils import (
    checked_study_and_datasets,
    cluster_command,
    dataset_for_study_set,
    ensure_parent_cluster,
    first_cluster_set,
    preclust_components,
    rows_for_cluster,
)


DEFAULT_PRECLUST = ({"measure": "scalp", "npca": 3, "norm": 1, "weight": 1, "abso": 1},)
COMPONENT_MEASURE_FIELDS = {
    "erp": ("erpdata", "erptimes", None),
    "spec": ("specdata", None, "specfreqs"),
    "ersp": ("erspdata", "ersptimes", "erspfreqs"),
    "itc": ("itcdata", "itctimes", "itcfreqs"),
}


def std_preclust(
    STUDY: dict[str, Any] | None,
    ALLEEG: Any,
    cluster_ind: int | None = 1,
    *preproc: Any,
    return_com: bool = False,
) -> Any:
    """Build the PCA-reduced matrix used by ``pop_clust``.

    Component ERP, spectrum, ERSP, and ITC inputs are read from the Phase 5b
    cached component measure fields on ``STUDY.cluster[0]``. Scalp maps and
    dipoles can be read directly from loaded ICA and DIPFIT fields.
    """
    study, datasets = checked_study_and_datasets(STUDY, ALLEEG)
    cluster_index = int(cluster_ind or 1)
    study = ensure_parent_cluster(study, datasets)
    sets, comps = rows_for_cluster(study, datasets, cluster_index)
    if cluster_index == 1:
        missing = np.setdiff1d(np.arange(1, len(datasets) + 1), sets)
        if missing.size:
            numbers = "  ".join(map(str, missing))
            raise ValueError(
                f"Dataset(s) {numbers} have no ICA components in the parent cluster.\n"
                "Run ICA on them. If ICA was run after the STUDY was created, rebuild the clusters with\n"
                "STUDY.cluster = []; [STUDY, ALLEEG] = std_checkset(STUDY, ALLEEG);\n"
                "(this removes the existing clusters)."
            )
    specs = normalize_preclust_specs(preproc)
    clustdata = np.empty((comps.size, 0), dtype=float)
    stored_specs: list[dict[str, Any]] = []
    finaldim: int | None = None

    for spec in specs:
        measure = str(spec["measure"]).lower()
        if measure == "finaldim":
            finaldim = int(spec.get("npca") or spec.get("dims") or 0) or None
            stored_specs.append(spec)
            continue
        raw = _measure_matrix(study, datasets, sets, comps, measure, spec)
        npca = _bounded_npca(spec.get("npca"), raw)
        reduced = _reduce_measure(raw, measure, npca)
        if measure != "dipoles" and int(spec.get("norm", 1)):
            reduced = _normalize_first_pc(reduced)
        weight = float(spec.get("weight", 1) or 1)
        clustdata = np.concatenate([clustdata, reduced * weight], axis=1)
        stored_specs.append(spec)

    if clustdata.size == 0:
        raise ValueError("std_preclust requires at least one component measure")
    if finaldim is not None and finaldim > 0 and clustdata.shape[1] > finaldim:
        clustdata = _pca_scores(clustdata, finaldim)

    study.setdefault("etc", {}).setdefault("eegprep", {})
    preclust = {
        "preclustdata": clustdata.tolist(),
        "preclustparams": stored_specs,
        "sets": sets.tolist(),
        "preclustcomps": preclust_components(sets, comps),
        "clustlevel": cluster_index,
    }
    study["etc"]["preclust"] = preclust
    study["etc"]["eegprep"]["preclust_contract"] = {
        "component_measure_root": "STUDY.cluster[0]",
        "component_measure_fields": {measure: fields[0] for measure, fields in COMPONENT_MEASURE_FIELDS.items()},
        "rows": "STUDY.etc.preclust.preclustcomps",
    }
    study["cluster"][cluster_index - 1]["preclust"] = {
        "preclustparams": stored_specs,
        "preclustdata": clustdata.tolist(),
    }
    study["saved"] = "no"
    command = cluster_command(
        "std_preclust",
        ("STUDY", "ALLEEG"),
        "STUDY",
        "ALLEEG",
        python_literal(cluster_index),
        python_literal(stored_specs),
    )
    return (study, datasets, command) if return_com else (study, datasets)


def normalize_preclust_specs(preproc: tuple[Any, ...] | list[Any] | None) -> list[dict[str, Any]]:
    """Normalize EEGLAB cell-like measure specs into dictionaries."""
    items = list(preproc or [])
    if len(items) == 1 and isinstance(items[0], (list, tuple)) and not _looks_like_one_spec(items[0]):
        items = list(items[0])
    if not items:
        items = list(DEFAULT_PRECLUST)
    return [_normalize_one_spec(item) for item in items]


def _normalize_one_spec(item: Any) -> dict[str, Any]:
    if isinstance(item, str):
        return {"measure": item.lower(), "npca": 5, "norm": 1, "weight": 1}
    if isinstance(item, dict):
        spec = {str(key).lower(): value for key, value in item.items()}
        command = spec.pop("command", None)
        spec["measure"] = str(command or spec.get("measure") or "").lower()
    elif isinstance(item, (list, tuple)) and item:
        spec = {"measure": str(item[0]).lower()}
        if len(item[1:]) % 2:
            raise ValueError("preclust measure options must be key/value pairs")
        for index in range(1, len(item), 2):
            spec[str(item[index]).lower()] = item[index + 1]
    else:
        raise ValueError("preclust measures must be strings, dicts, or key/value sequences")
    if not spec.get("measure"):
        raise ValueError("preclust measure spec requires a measure name")
    if spec["measure"] != "finaldim":
        spec.setdefault("npca", 5)
        spec.setdefault("norm", 1)
        spec.setdefault("weight", 1)
    return spec


def _looks_like_one_spec(value: Any) -> bool:
    return bool(value) and isinstance(value[0], str)


def _measure_matrix(
    study: dict[str, Any],
    datasets: list[dict[str, Any]],
    sets: np.ndarray,
    comps: np.ndarray,
    measure: str,
    spec: dict[str, Any],
) -> np.ndarray:
    dataset_positions = np.empty(0, dtype=int)
    cached_data: np.ndarray | None = None
    if measure in COMPONENT_MEASURE_FIELDS:
        parent = (study.get("cluster") or [{}])[0]
        data_field = COMPONENT_MEASURE_FIELDS[measure][0]
        if data_field not in parent:
            raise ValueError(
                f"Precomputed component measure '{measure}' is missing; "
                f"run pop_precomp(STUDY, ALLEEG, 'components', {measure}='on') before std_preclust"
            )
        cached_data = np.asarray(parent[data_field], dtype=float)
        if cached_data.ndim < 3:
            raise ValueError(f"Component measure '{measure}' requires dataset x component data")
        dataset_positions = stored_dataset_positions(
            study, parent, f"component {measure.upper()}", expected_rows=cached_data.shape[0]
        )
    rows = []
    for row, comp in enumerate(comps):
        study_set = first_cluster_set(sets, row)
        eeg = dataset_for_study_set(study, datasets, study_set)
        if measure == "scalp":
            maps = component_maps(eeg)
            if comp < 1 or comp > maps.shape[1]:
                raise ValueError(f"Dataset {study_set} does not contain ICA component {comp}")
            values = maps[:, comp - 1]
            if int(spec.get("abso", 1)):
                values = np.abs(values)
        elif measure == "dipoles":
            values = _dipole_position(eeg, int(comp), study_set)
        elif measure == "moments":
            values = _dipole_moment(eeg, int(comp), study_set)
        else:
            members = sets[:, row]
            positions = dataset_positions[members[np.isfinite(members)].astype(int) - 1]
            values = _component_measure_values(study, positions, int(comp), measure, spec, data=cached_data)
        rows.append(np.asarray(values, dtype=float).ravel())
    width = {row.size for row in rows}
    if len(width) != 1:
        raise ValueError(f"Precomputed component measure '{measure}' has inconsistent feature lengths")
    return np.vstack(rows)


def _component_measure_values(
    study: dict[str, Any],
    positions: np.ndarray,
    component: int,
    measure: str,
    spec: dict[str, Any],
    *,
    data: np.ndarray | None = None,
) -> np.ndarray:
    fields = COMPONENT_MEASURE_FIELDS.get(measure)
    if fields is None:
        raise ValueError(f"Unsupported preclustering measure '{measure}'")
    parent = (study.get("cluster") or [{}])[0]
    data_field, time_field, freq_field = fields
    array = np.asarray(parent[data_field], dtype=float) if data is None else data
    if array.ndim < 3:
        raise ValueError(f"Component measure '{measure}' requires dataset x component data")
    component_axis = component_measure_axis(parent, array.shape[1])
    component_index = _axis_position(
        component_axis, component, f"component {component}. Please recompute component measures.", measure
    )
    values = _pool_component(parent, array, positions, component_index, measure)
    source = {"times": parent.get(time_field, []) if time_field is not None else []}
    if freq_field is not None:
        source["freqs"] = parent.get(freq_field, [])
    return _slice_measure_axes(values, source, measure, spec)


def _pool_component(
    parent: dict[str, Any], data: np.ndarray, rows: np.ndarray, column: int, measure: str
) -> np.ndarray:
    """Combine cached means over trials before selecting time and frequency bins."""
    values = data[rows, column]
    error = f"Missing component {measure} data for shared ICA. Please recompute component measures."
    if np.isnan(values).reshape(len(rows), -1).all(axis=1).any():
        raise ValueError(error)
    if len(rows) == 1:
        return values[0]
    counts = parent["measureinfo"].get("ntrials", {}).get(measure)
    if counts is None:
        raise ValueError(error)
    weights = np.asarray(counts)[rows]
    if measure == "itc":
        if "itcangle" not in parent:
            raise ValueError(error)
        angles = np.asarray(parent["itcangle"])[rows, column]
        return np.abs(np.average(values * np.exp(1j * angles), axis=0, weights=weights))
    if measure == "erp" or (measure == "spec" and parent["speclogtrials"] == "on"):
        return np.average(values, axis=0, weights=weights)
    if measure == "ersp":
        params = parent["measureinfo"]["erspparams"]
        if needs_ersp_mean(params):
            if "erspmean" not in parent:
                raise ValueError(error)
            # Ratios and z scores cannot be pooled across recording-specific baselines.
            means = [parent["erspmean"][row][column] for row in rows]
            return ersp_average(np.average(means, axis=0, weights=weights), parent["ersptimes"], params)
    power = 10 ** (values / 10)
    if measure == "ersp" and parent["erspbaseline"]:
        # Undo each recording's baseline division before pooling linear power.
        base = 10 ** (np.asarray(parent["erspbase"])[rows, column].reshape(len(rows), -1, 1) / 10)
        power = power * base / np.average(base, axis=0, weights=weights)
    return 10 * np.log10(np.average(power, axis=0, weights=weights))


def _axis_position(axis: np.ndarray, value: int, label: str, measure: str) -> int:
    return axis_position(axis, value, label, context=f"Component measure '{measure}'")


def _slice_measure_axes(values: np.ndarray, source: dict[str, Any], measure: str, spec: dict[str, Any]) -> np.ndarray:
    if measure == "erp":
        return _slice_one_axis(values, source.get("times"), spec.get("timewindow"))
    if measure == "spec":
        return _slice_one_axis(values, source.get("freqs"), spec.get("freqrange"))
    if measure in {"ersp", "itc"} and values.ndim >= 2:
        freqs = np.asarray(source.get("freqs") or [], dtype=float).ravel()
        times = np.asarray(source.get("times") or [], dtype=float).ravel()
        out = values
        freqrange = _bounds(spec.get("freqrange"))
        timewindow = _bounds(spec.get("timewindow"))
        if freqrange.size and freqs.size == out.shape[0]:
            out = out[within_bounds(freqs, freqrange[0], freqrange[1]), :]
        if timewindow.size and times.size == out.shape[1]:
            out = out[:, within_bounds(times, timewindow[0], timewindow[1])]
        return out.ravel()
    return values.ravel()


def _slice_one_axis(values: np.ndarray, axis_values: Any, bounds: Any) -> np.ndarray:
    parsed = _bounds(bounds)
    axis = np.asarray(axis_values or [], dtype=float).ravel()
    flat = values.ravel()
    if parsed.size == 0 or axis.size != flat.size:
        return flat
    return flat[
        range_mask(
            axis, parsed, name="preclust ranges", empty_message="preclust measure range does not contain any samples"
        )
    ]


def _bounds(value: Any) -> np.ndarray:
    parsed = np.asarray(parse_numeric_sequence(value, dtype=float), dtype=float)
    if parsed.size == 0:
        return parsed
    if parsed.size != 2:
        raise ValueError("preclust ranges must contain [min max]")
    return parsed


def _dipole_position(eeg: dict[str, Any], component: int, study_set: int) -> np.ndarray:
    model = _dipole_model(eeg, component, study_set)
    pos = np.asarray(model.get("posxyz", []), dtype=float)
    if pos.ndim == 1 and pos.size == 3:
        return pos
    if pos.ndim == 2 and pos.shape[1] == 3:
        return pos[_leftmost_dipole(pos)]
    raise ValueError(f"Some dipole information is missing for component {component} of dataset {study_set}")


def _dipole_moment(eeg: dict[str, Any], component: int, study_set: int) -> np.ndarray:
    model = _dipole_model(eeg, component, study_set)
    pos = np.asarray(model.get("posxyz", []), dtype=float)
    mom = np.asarray(model.get("momxyz", []), dtype=float)
    if pos.ndim == 1:
        pos = pos.reshape(1, -1)
    if mom.ndim == 1:
        mom = mom.reshape(1, -1)
    if pos.shape[1:] != (3,) or mom.shape[1:] != (3,):
        raise ValueError(f"Some dipole moment information is missing for component {component} of dataset {study_set}")
    index = _leftmost_dipole(pos)
    values = mom[index]
    return -values if float(np.sum(pos[index] * values)) < 0 else values


def _dipole_model(eeg: dict[str, Any], component: int, study_set: int) -> dict[str, Any]:
    models = eeg.get("dipfit", {}).get("model", [])
    if isinstance(models, dict):
        models = [models]
    if component < 1 or component > len(models) or not isinstance(models[component - 1], dict):
        raise ValueError(f"Some dipole information is missing for component {component} of dataset {study_set}")
    return models[component - 1]


def _leftmost_dipole(pos: np.ndarray) -> int:
    nonzero = np.where(np.any(pos != 0, axis=1))[0]
    if nonzero.size == 0:
        return 0
    return int(nonzero[np.argmax(pos[nonzero, 1])])


def _bounded_npca(value: Any, data: np.ndarray) -> int:
    npca = 5 if value is None else int(value)
    return max(1, min(npca, data.shape[0], data.shape[1]))


def _reduce_measure(data: np.ndarray, measure: str, npca: int) -> np.ndarray:
    if measure == "dipoles":
        radius = np.sqrt(np.sum(data[:, :3] ** 2, axis=1))
        scale = (float(np.std(radius, ddof=1)) if radius.size > 1 else 0.0) or 1.0
        return data[:, :3] / scale
    scores = _pca_scores(data, npca)
    return np.abs(scores) if measure == "erp" else scores


def _pca_scores(data: np.ndarray, npca: int) -> np.ndarray:
    centered = np.nan_to_num(data - np.nanmean(data, axis=0, keepdims=True))
    u_mat, singular, _vh = np.linalg.svd(centered, full_matrices=False)
    return u_mat[:, :npca] * singular[:npca]


def _normalize_first_pc(data: np.ndarray) -> np.ndarray:
    scale = float(np.std(data[:, 0])) if data.size else 0.0
    if scale == 0:
        return data
    return data / scale


__all__ = ["DEFAULT_PRECLUST", "normalize_preclust_specs", "std_preclust"]
