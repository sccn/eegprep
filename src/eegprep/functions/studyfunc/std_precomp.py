"""Precompute STUDY channel and component measures."""

from __future__ import annotations

from copy import deepcopy
import logging
from typing import Any
import warnings

import numpy as np
from scipy.signal import detrend

from eegprep.functions.adminfunc.eeg_getdatact import eeg_getdatact
from eegprep.functions.miscfunc.event_utils import boundary_event_indices
from eegprep.functions.miscfunc.matlab_inputs import matlab_ints
from eegprep.functions.miscfunc.value_parsing import is_empty_value
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._rejection import component_rejection_flags
from eegprep.functions.popfunc._event_utils import events_as_list
from eegprep.functions.popfunc.eeg_emptyset import eeg_emptyset
from eegprep.functions.popfunc.eeg_getepochevent import eeg_getepochevent
from eegprep.functions.popfunc.eeg_mergelocs import eeg_mergelocs
from eegprep.functions.popfunc.eeg_regepochs import eeg_regepochs
from eegprep.functions.popfunc.plot_utils import (
    channel_labels,
    component_activations,
    eeg_epoch_data,
    eeg_times_ms,
    numeric_vector,
    python_literal,
)
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args, parse_text_tokens
from eegprep.functions.sigprocfunc.erpimage_engine import compute_erpimage
from eegprep.functions.sigprocfunc.spectra import compute_spectra
from eegprep.functions.studyfunc._cluster_utils import _parent_component_cache_array, cluster_at, sets_array
from eegprep.functions.studyfunc._study_utils import (
    MEASURE_DATA_FIELDS,
    MEASURE_X_AXIS_FIELDS,
    MEASURE_Y_AXIS_FIELDS,
    STUDY_DATA_FIELDS,
    SUMMARY_FIELDS,
    _normalize_optional_number,
    align_component_cache,
    as_alleeg_list,
    build_python_call,
    channel_row_lookups,
    dataset_identities,
    ensure_study,
    measures_match_datasets,
    stored_dataset_positions,
    trialinfo_from_eeg,
)
from eegprep.functions.studyfunc.pop_erpimparams import ERPIMAGE_FIELDS
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_findsameica import std_findsameica
from eegprep.functions.timefreqfunc.newtimef import TimeFrequencyResult, _power_to_output, newtimef
from eegprep.functions.timefreqfunc.newtimefbaseln import newtimefbaseln
from eegprep.functions.timefreqfunc.newtimeftrialbaseln import newtimeftrialbaseln
from eegprep.functions.timefreqfunc.timefreq import _padratio


MEASURE_NAMES = ("erp", "spec", "ersp", "itc", "erpim")
logger = logging.getLogger(__name__)

_EPOCH_LIMIT_ATOL_S = 1e-9
# std_ersp.m lines 186-194 and 255, applied before calling newtimef.
_ERSP_CYCLES = [3, 0.5]
_ERSP_PADRATIO = 1
_ERSP_FREQSCALE = "log"
_ERSP_LOWFREQ = 3.0
_TRIAL_FIELDS = {
    "erp": ("erpdatatrials", "erptrialinfo"),
    "spec": ("specdatatrials", "spectrialinfo", "speclogtrials"),
    "ersp": ("erspmean", "erspdatatrials", "erspsubjinds", "ersptrialinfo"),
    "itc": ("itcdatatrials", "itcsubjinds", "itctrialinfo"),
    "erpim": (),
}

_DATA_FIELDS = {**MEASURE_DATA_FIELDS, "scalp": "topodata"}
# One setting for the whole spectrum, not one row per dataset.
_SETTING_FIELDS = {"speclogtrials"}
_TRIAL_ROW_FIELDS = {field for fields in _TRIAL_FIELDS.values() for field in fields} - _SETTING_FIELDS
_COMPONENT_FIELDS = {
    *_DATA_FIELDS.values(),
    "erspbase",
    "itcangle",
    *(field for field in _TRIAL_ROW_FIELDS if not field.endswith("trialinfo")),
}
_ROW_FIELDS = {*_COMPONENT_FIELDS, "erpimevents", *_TRIAL_ROW_FIELDS}
# Entries of measureinfo with one value per dataset.
_ROW_INFO = ("ntrials", "ica_groups")
_CACHE_FIELDS = (
    _ROW_FIELDS | _SETTING_FIELDS | set(MEASURE_X_AXIS_FIELDS.values()) | set(MEASURE_Y_AXIS_FIELDS.values())
)

# std_spec.m defaults of 'epochrecur' and 'epochlim', in seconds.
_SPEC_EPOCH_RECURRENCE = 0.5
_SPEC_EPOCH_LIMITS = [0, 1]
_NO_SPEC_EPOCH_ERROR = (
    "std_precomp: a continuous dataset holds no 1 s epoch without a boundary event, cannot compute its spectrum"
)
# std_ersp.m lines 285 to 287.
_NO_TRIALS_ERSP_ERROR = (
    "The data is continuous for one of the dataset. ERSP can only be computed when data trials are present"
)


def std_precomp(
    STUDY: dict[str, Any],
    ALLEEG: list[dict[str, Any]] | None,
    chanorcomp: Any = "channels",
    *args: Any,
    erp: str | bool = "off",
    erpim: str | bool = "off",
    spec: str | bool = "off",
    ersp: str | bool = "off",
    itc: str | bool = "off",
    scalp: str | bool = "off",
    savetrials: str | bool = "off",
    allcomps: str | bool = "off",
    recompute: str | bool = "off",
    interp: str | bool = "off",
    rmicacomps: str = "off",
    rmclust: Any = None,
    design: int | None = None,
    erpparams: Any = None,
    erpimparams: Any = None,
    specparams: Any = None,
    erspparams: Any = None,
    return_com: bool = False,
    **kwargs: Any,
) -> Any:
    """Precompute ERP, ERP image, spectrum, ERSP, and ITC measures for a STUDY.

    Measures are stored directly in ``STUDY.changrp`` for channels and in the
    parent ``STUDY.cluster`` entry for components. A change in dataset identity
    or order recomputes the requested measures. After removal, renaming or
    reordering, other measures and channels follow uniquely matched datasets
    if the component selection is unchanged. Use ``recompute="on"`` for each
    affected measure after changing data under the same names.
    With ``erpim="on", recompute="on"``, include every channel whose ERP
    image you want to keep. This removes earlier images for omitted channels
    but keeps their other measures.
    Channels are matched across datasets by label in the merged montage order
    from ``eeg_mergelocs``. Numeric selections start at 1 in that merged list.
    ``erpim="on"`` computes one image per dataset. Set ``nlines`` and
    ``smoothing`` (both default to 10) in ``erpimparams``. Use ``sorttype``
    to sort trials by event latency or a numeric ``sortfield`` within ``sortwin``.
    ``rmicacomps='on'`` removes flagged ICA components and ``'processica'``
    removes the unflagged ones. ``rmclust`` also removes components from the
    listed 1-based STUDY clusters, counting each component once.
    ``interp='on'`` fills missing selected channels by spherical interpolation
    after removal. These options have no effect on component measures.

    In ``specparams``, ``specmode`` selects the spectrum: ``'psd'`` (default,
    Welch) or ``'fft'`` (the Hamming-tapered FFT of each detrended epoch).
    ``logtrials`` averages the decibels of the trials (``'on'``, default for
    ``'fft'``) or their power (``'off'``). A dataset with one trial (continuous
    data) is cut into 1 s epochs, one every 0.5 s, before its spectrum is
    computed, and these epochs are its trials. ``savetrials='on'`` also
    retains baseline-corrected ERP trials, linear spectra, ERSP trial values,
    and ITC phase. Field names follow EEGLAB's cached-measure names without
    runtime sidecar dependencies.

    Omitted ``erspparams`` keys default to ``cycles=[3, 0.5]``, ``padratio=1``,
    logarithmic spacing from 3 Hz to Nyquist and 200 time points. On epochs
    shorter than the nominal 3 Hz window (``cycles[0] / 3`` s), ``newtimef``
    chooses the lower limit. The wavelet is about 11% longer than that window:
    epochs between the two lengths raise ``ValueError`` until ``freqs`` sets a
    higher lower limit. ``newtimef`` also chooses the frequency count unless
    ``nfreqs`` is set.
    Component ERSP and ITC can pool a leading single epoch with later
    epochs from the same subject and session with matching timing, ICA
    and selected components. A lone or trailing single epoch raises
    ``ValueError``. Channel ERSP and ITC require multiple epochs per dataset.

    ERSPs default to dB. In ``erspparams``, ``scale="abs"`` keeps linear power
    ratios and ``basenorm="on"`` gives signed z scores. ``trialbase="on"``
    corrects each trial first. With ``"full"`` the whole trial is normalized
    before correcting the average. With ``baseline=np.nan`` and trialbase off,
    raw power keeps the requested scale. Set ``recompute="on"`` after changes.
    """
    datasets = as_alleeg_list(ALLEEG)
    if not datasets:
        raise ValueError("std_precomp requires ALLEEG datasets")
    study, datasets = std_checkset(ensure_study(STUDY), ALLEEG)
    dataset_ids = dataset_identities(study)
    options = parse_key_value_args(args, kwargs, lowercase_kwargs=True)
    erp = options.pop("erp", erp)
    erpim = options.pop("erpim", erpim)
    spec = options.pop("spec", spec)
    ersp = options.pop("ersp", ersp)
    itc = options.pop("itc", itc)
    scalp = options.pop("scalp", scalp)
    savetrials = options.pop("savetrials", savetrials)
    allcomps = options.pop("allcomps", allcomps)
    recompute = options.pop("recompute", recompute)
    design = options.pop("design", design if design is not None else study.get("currentdesign") or 1)
    erpparams = options.pop("erpparams", erpparams)
    specparams = options.pop("specparams", specparams)
    erspparams = options.pop("erspparams", erspparams)
    erpimparams = options.pop("erpimparams", erpimparams)
    interp = is_on(options.pop("interp", interp))
    rmicacomps = str(options.pop("rmicacomps", rmicacomps)).lower()
    if rmicacomps not in {"on", "off", "processica"}:
        raise ValueError("rmicacomps must be 'on', 'off' or 'processica'")
    indices = numeric_vector(options.pop("rmclust", rmclust))
    if not all(i.is_integer() and 1 <= i <= len(study["cluster"]) for i in indices):
        raise ValueError(f"rmclust indices must be 1-based and within 1..{len(study['cluster'])}")
    rmclust = indices.astype(int).tolist()
    ignored = {"cell"}
    ignored_present = sorted(key for key in options if key in ignored)
    if ignored_present:
        logger.warning("std_precomp: ignoring EEGLAB-only option(s): %s", ", ".join(ignored_present))
    unsupported = sorted(key for key in options if key not in ignored)
    if unsupported:
        raise ValueError(f"Unknown std_precomp option(s): {', '.join(unsupported)}")

    kind = _measure_kind(chanorcomp)
    computed = _selected_measures(erp=erp, spec=spec, ersp=ersp, itc=itc, erpim=erpim)
    if kind == "components" and is_on(scalp):
        computed.append("scalp")
    if not computed:
        raise ValueError("std_precomp requires at least one measure enabled")
    force = is_on(recompute)
    image_params = _erpimage_params(datasets, erpimparams) if "erpim" in computed else {}
    epoch_limits = {}
    if "ersp" in computed or "itc" in computed:
        epoch_limits = _validate_ersp_trials(
            study, datasets, is_components=kind == "components", allcomps=is_on(allcomps)
        )
    if kind == "channels":
        original = _cached_by_name(study.get("changrp"))
        cached = {name: _current_measures(group, dataset_ids) for name, group in original.items()}
        groups = _precompute_channels(
            datasets,
            chanorcomp,
            computed,
            int(design),
            interp=interp,
            rmcomps=_removed_components(study, datasets, rmicacomps, rmclust),
            cached=cached,
            force=force,
            erpparams=_params_dict(erpparams),
            erpimparams=image_params,
            specparams=_params_dict(specparams),
            erspparams=_params_dict(erspparams),
            savetrials=is_on(savetrials),
        )
        for group in groups:
            group["measureinfo"]["dataset_ids"] = list(dataset_ids)
        numbers = _channel_numbers(datasets)
        for name, group in original.items():
            if not measures_match_datasets(group, dataset_ids):
                cached[name] = _align_measures(study, datasets, group, dataset_ids, numbers) or cached[name]
        study["changrp"] = _merge_channel_groups(cached, groups, computed, force=force)
    else:
        original_parent = _first_cluster(study.get("cluster"))
        parent = _current_measures(original_parent, dataset_ids)
        cluster = _precompute_components(
            study,
            datasets,
            computed,
            int(design),
            cached=parent,
            epoch_limits=epoch_limits,
            force=force,
            allcomps=is_on(allcomps),
            scalp=is_on(scalp),
            erpparams=_params_dict(erpparams),
            erpimparams=image_params,
            specparams=_params_dict(specparams),
            erspparams=_params_dict(erspparams),
            savetrials=is_on(savetrials),
        )
        cluster["measureinfo"]["dataset_ids"] = list(dataset_ids)
        if not measures_match_datasets(original_parent, dataset_ids):
            parent = _align_measures(study, datasets, original_parent, dataset_ids, {}) or parent
        if not _has_component_pairs(parent, cluster["sets"][0], cluster["comps"]):
            parent = _without_measures(parent)
        clusters = list(study.get("cluster") or [parent])
        clusters[0] = _merge_measures(parent, cluster)
        study["cluster"] = clusters
    study.setdefault("etc", {}).setdefault("eegprep", {})["study_measures"] = {
        "kind": kind,
        "design": int(design),
        "computed": computed,
        "storage": "STUDY in-memory JSON-safe arrays",
        "interp": "on" if interp else "off",
        "rmicacomps": rmicacomps,
        "rmclust": rmclust,
        "recompute": "on" if is_on(recompute) else "off",
    }
    study["saved"] = "no"
    logger.info("std_precomp: done (%s)", ", ".join(computed))
    command = _history_command(
        chanorcomp,
        computed,
        interp=interp,
        rmicacomps=rmicacomps,
        rmclust=rmclust,
        allcomps=allcomps,
        scalp=scalp,
        recompute=recompute,
        design=int(design),
        erpparams=erpparams,
        erpimparams=erpimparams,
        specparams=specparams,
        erspparams=erspparams,
        savetrials=savetrials,
    )
    return (study, datasets, command) if return_com else (study, datasets)


def _session_key(info: dict[str, Any]) -> str:
    session = 1 if is_empty_value(info.get("session")) else info["session"]
    numbers = matlab_ints(session)
    return str(numbers[0] if numbers and len(numbers) == 1 else session)


def _validate_ersp_trials(
    study: dict[str, Any], datasets: list[dict[str, Any]], *, is_components: bool, allcomps: bool
) -> dict[int, tuple[float, float]]:
    """Return the epoch limits to use for leading single trials reset by eeg_checkset."""
    if not any(eeg["trials"] == 1 for eeg in datasets):
        return {}
    if not is_components:
        raise ValueError(_NO_TRIALS_ERSP_ERROR)

    # std_precomp.m pools in ALLEEG order across conditions and runs within each subject and session.
    groups: dict[tuple[str, str], list[int]] = {}
    for index, info in enumerate(study["datasetinfo"]):
        key = (info["subject"], _session_key(info))
        groups.setdefault(key, []).append(index)

    limits = {}
    for group in groups.values():
        if all(datasets[i]["trials"] == 1 for i in group):
            raise ValueError(_NO_TRIALS_ERSP_ERROR)
        # eeg_getdatact.m treats a singleton appended to epochs as continuous.
        if any(datasets[i]["trials"] == 1 for i in group[1:]):
            raise ValueError("Trying to concatenate continuous and epoched datasets")
        first = datasets[group[0]]
        if first["trials"] != 1:
            continue
        following = [datasets[i] for i in group[1:]]
        if any(eeg["pnts"] != first["pnts"] or eeg["srate"] != first["srate"] for eeg in following):
            raise ValueError("Trying to concatenate continuous and epoched datasets")

        if len(std_findsameica([datasets[i] for i in group])[0]) != 1:
            raise ValueError("Component ERSP/ITC requires a shared ICA decomposition")
        if not allcomps:
            count = len(first["icaweights"])
            selected = _dataset_component_values(study, group[0] + 1, count)
            if any(not np.array_equal(selected, _dataset_component_values(study, i + 1, count)) for i in group[1:]):
                raise ValueError("Component ERSP/ITC requires matching selected components")

        xmin, xmax = first["xmin"], first["xmax"]
        # eeg_checkset resets a lone epoch to zero. Adding the offset back can round differently from pop_epoch.
        if xmin == 0:
            reference = following[0]
            durations = ((first["pnts"] - 1) / first["srate"], reference["xmax"] - reference["xmin"])
            if np.allclose(durations, xmax, rtol=0, atol=_EPOCH_LIMIT_ATOL_S):
                xmin, xmax = reference["xmin"], reference["xmax"]
                limits[group[0]] = (xmin, xmax)
        for eeg in following:
            if not np.allclose((eeg["xmin"], eeg["xmax"]), (xmin, xmax), rtol=0, atol=_EPOCH_LIMIT_ATOL_S):
                raise ValueError("Component ERSP/ITC requires matching epoch limits")
    return limits


def _removed_components(
    study: dict[str, Any], datasets: list[dict[str, Any]], rmicacomps: str, rmclust: list[int]
) -> list[list[int]]:
    removed: list[set[int]] = [set() for _ in datasets]
    for index in rmclust:
        cluster = cluster_at(study, index)
        sets = sets_array(cluster["sets"])
        for dataset, components in enumerate(removed, start=1):
            # A column can link a component to multiple conditions of one subject.
            for column in np.flatnonzero(np.any(sets == dataset, axis=0)):
                components.add(cluster["comps"][column])
    if rmicacomps != "off":
        for eeg, components in zip(datasets, removed):
            weights = np.asarray(eeg.get("icaweights", []))
            if weights.ndim == 2 and weights.size:
                flags = component_rejection_flags(eeg, weights.shape[0])
                components.update((np.flatnonzero(flags if rmicacomps == "on" else ~flags) + 1).tolist())
    return [sorted(components) for components in removed]


def _merge_channel_groups(
    cached: dict[str, dict[str, Any]], groups: list[dict[str, Any]], computed: list[str], *, force: bool
) -> list[dict[str, Any]]:
    if not cached:
        return groups
    if force and "erpim" in computed:
        # std_erpimage.m replaces the entire channel image file on recompute.
        selected = {group["name"] for group in groups}
        for name in cached.keys() - selected:
            group = cached[name]
            for field in ERPIMAGE_FIELDS:
                group.pop(field, None)
            info = group.get("measureinfo", {})
            if "computed" in info:
                info["computed"] = [measure for measure in info["computed"] if measure != "erpim"]
    # Keep stored positions, ignoring empty groups from EEGLAB.
    merged = {
        name: group
        for name, group in cached.items()
        if "pacdata" in group or not group.keys().isdisjoint(STUDY_DATA_FIELDS)
    }
    for group in groups:
        name = group["name"]
        merged[name] = _merge_measures(cached.get(name, {}), group)
    return list(merged.values())


def _merge_measures(old: dict[str, Any], new: dict[str, Any]) -> dict[str, Any]:
    prior = old.get("measureinfo", {})
    current = new["measureinfo"]
    # std_ersp.m lines 338-362 rewrite trials with their axes.
    stale = {field for measure in current["computed"] for field in _TRIAL_FIELDS.get(measure, ())}
    entry = {key: value for key, value in old.items() if key not in stale}
    entry.update(new)
    info = {**prior, **current}
    counts = {**prior.get("ntrials", {}), **current.get("ntrials", {})}
    if counts:
        info["ntrials"] = counts
    names = _unique_preserving_order([*prior.get("computed", []), *current["computed"]])
    info["computed"] = [name for name in names if name not in _DATA_FIELDS or _DATA_FIELDS[name] in entry]
    trials = {**prior.get("trial_cache", {}), **current.get("trial_cache", {})}
    info["trial_cache"] = {key: value for key, value in trials.items() if key in entry}
    if not info["trial_cache"]:
        del info["trial_cache"]
    entry["measureinfo"] = info
    return entry


def _precompute_channels(
    datasets: list[dict[str, Any]],
    chanorcomp: Any,
    computed: list[str],
    design: int,
    *,
    interp: bool,
    rmcomps: list[list[int]],
    cached: dict[str, dict[str, Any]],
    force: bool,
    erpparams: dict[str, Any],
    erpimparams: dict[str, Any],
    specparams: dict[str, Any],
    erspparams: dict[str, Any],
    savetrials: bool,
) -> list[dict[str, Any]]:
    dataset_labels = [channel_labels(eeg) for eeg in datasets]
    lookups = channel_row_lookups(dataset_labels)
    montages = []
    for eeg, ds_labels in zip(datasets, dataset_labels):
        locs = chanlocs_as_list(eeg.get("chanlocs")) if interp else []
        montages.append([{**(locs[i] if i < len(locs) else {}), "labels": label} for i, label in enumerate(ds_labels)])
    merged_locs, _ = eeg_mergelocs(*montages)
    labels = [str(loc["labels"]) for loc in merged_locs]
    selected = _channel_indices(chanorcomp, labels)
    requested = {labels[i].lower() for i in selected}
    datasets = datasets.copy()
    for index, (eeg, lookup, components) in enumerate(zip(datasets, lookups, rmcomps)):
        target = None
        if interp and not requested.issubset(lookup):
            target = []
            for loc in merged_locs:
                key = loc["labels"].lower()
                if key in requested:
                    if key not in lookup and any(
                        is_empty_value(loc.get(axis)) or not np.isfinite(np.asarray(loc[axis], dtype=float)).all()
                        for axis in ("X", "Y", "Z")
                    ):
                        raise RuntimeError("Channel locations required for interpolation")
                    # eeg_interp matches case exactly. Keep the spelling of existing channels.
                    label = dataset_labels[index][lookup[key]] if key in lookup else loc["labels"]
                    target.append({**loc, "labels": label})
                elif key in lookup:
                    target.append(montages[index][lookup[key]])
        if target is None and not components:
            continue
        data = eeg_getdatact(eeg, rmcomps=components or None, interp=target)
        datasets[index] = {**eeg, "data": data, "nbchan": data.shape[0]}
        if target is not None:
            datasets[index]["chanlocs"] = target
            lookups[index] = {loc["labels"].lower(): row for row, loc in enumerate(target)}

    rows_by_channel: list[list[int]] = []
    missing: list[str] = []
    for channel_index in selected:
        label = labels[channel_index]
        key = label.lower()
        missing_sets = [str(idx) for idx, lookup in enumerate(lookups, start=1) if key not in lookup]
        if missing_sets:
            noun = "dataset" if len(missing_sets) == 1 else "datasets"
            missing.append(f"{label} ({noun} {', '.join(missing_sets)})")
        else:
            rows_by_channel.append([lookup[key] for lookup in lookups])
    if missing:
        raise ValueError(
            f"Channel(s) missing from STUDY datasets: {', '.join(missing)}. "
            "Run std_interp first or pass a channel list common to all datasets."
        )
    groups = []
    for position, (channel_index, channel_rows) in enumerate(zip(selected, rows_by_channel), start=1):
        label = labels[channel_index]
        logger.info("std_precomp: channel %d/%d (%s)", position, len(selected), label)
        prior = cached.get(label, {})
        entry: dict[str, Any] = {
            "name": label,
            "channels": [label],
            "sets": list(range(1, len(datasets) + 1)),
            "inds": [int(channel_index + 1)],
            "measureinfo": {
                "kind": "channels",
                "design": design,
                "computed": list(computed),
                "datasets": list(range(1, len(datasets) + 1)),
                "channels": [label],
            },
        }
        if "erpim" in computed:
            if _keep_cached(prior, "erpimdata", force):
                _carry(entry, prior, ERPIMAGE_FIELDS)
            else:
                entry.update(_channel_erpimage(datasets, channel_rows, erpimparams))
        if "erp" in computed:
            erp_cached = _keep_cached(prior, "erpdata", force) and (not savetrials or "erpdatatrials" in prior)
            if erp_cached:
                _carry(entry, prior, ("erpdata", "erptimes", "erpdatatrials", "erptrialinfo"))
            else:
                erpdata, erptimes, erptrials = _channel_erp(datasets, channel_rows, erpparams)
                entry["erpdata"], entry["erptimes"] = erpdata, erptimes
                if savetrials:
                    entry["erpdatatrials"] = erptrials
                    entry["erptrialinfo"] = _trialinfo_metadata(datasets, erptrials)
        if "spec" in computed:
            spec_cached = _keep_cached(prior, "specdata", force) and (not savetrials or "specdatatrials" in prior)
            if spec_cached:
                _carry(entry, prior, ("specdata", "specfreqs", *_TRIAL_FIELDS["spec"]))
            else:
                specdata, specfreqs, spectrials = _channel_spec(datasets, channel_rows, specparams)
                entry["specdata"], entry["specfreqs"] = specdata, specfreqs
                if savetrials:
                    entry["specdatatrials"] = spectrials
                    entry["spectrialinfo"] = _trialinfo_metadata(datasets, spectrials)
                    entry["speclogtrials"] = _spec_logtrials(specparams)
        ersp_cached = (
            _keep_cached(prior, "erspdata", force) and (not savetrials or "erspdatatrials" in prior)
            if "ersp" in computed
            else True
        )
        itc_cached = (
            _keep_cached(prior, "itcdata", force) and (not savetrials or "itcdatatrials" in prior)
            if "itc" in computed
            else True
        )
        if ("ersp" in computed and not ersp_cached) or ("itc" in computed and not itc_cached):
            tf = _channel_time_frequency(datasets, channel_rows, erspparams, savetrials=savetrials)
        else:
            tf = None
        if "ersp" in computed:
            if ersp_cached:
                _carry(
                    entry,
                    prior,
                    (
                        "erspdata",
                        "ersptimes",
                        "erspfreqs",
                        "erspbase",
                        "erspmean",
                        "erspdatatrials",
                        "erspsubjinds",
                        "ersptrialinfo",
                    ),
                )
            else:
                entry["erspdata"] = tf["erspdata"]
                entry["ersptimes"] = tf["times"]
                entry["erspfreqs"] = tf["freqs"]
                entry["erspbase"] = tf["powbase"]
                entry["measureinfo"]["erspparams"] = tf["erspparams"]
                entry["measureinfo"]["ntrials"] = {"ersp": tf["ntrials"]}
                if "erspmean" in tf:
                    entry["erspmean"] = tf["erspmean"]
                if savetrials:
                    entry["erspdatatrials"] = tf["erspdatatrials"]
                    entry["erspsubjinds"] = tf["subjinds"]
                    entry["ersptrialinfo"] = tf["trialinfo"]
        if "itc" in computed:
            if itc_cached:
                _carry(
                    entry,
                    prior,
                    ("itcdata", "itctimes", "itcfreqs", "itcdatatrials", "itcsubjinds", "itctrialinfo"),
                )
            else:
                entry["itcdata"] = tf["itcdata"]
                entry["itctimes"] = tf["times"]
                entry["itcfreqs"] = tf["freqs"]
                if savetrials:
                    entry["itcdatatrials"] = tf["itcdatatrials"]
                    entry["itcsubjinds"] = tf["subjinds"]
                    entry["itctrialinfo"] = tf["trialinfo"]
        if savetrials:
            trial_cache = {}
            if "erp" in computed:
                trial_cache["erpdatatrials"] = "baseline-corrected amplitude"
            if "spec" in computed:
                trial_cache["specdatatrials"] = _spec_trial_unit(specparams)
            if "ersp" in computed and not ersp_cached:
                trial_cache["erspdatatrials"] = ersp_trial_unit(entry["measureinfo"]["erspparams"])
            if "itc" in computed:
                trial_cache["itcdatatrials"] = "phase radians"
            entry["measureinfo"]["trial_cache"] = trial_cache
        groups.append(entry)
    return groups


def _precompute_components(
    study: dict[str, Any],
    datasets: list[dict[str, Any]],
    computed: list[str],
    design: int,
    *,
    cached: dict[str, Any],
    force: bool,
    epoch_limits: dict[int, tuple[float, float]],
    allcomps: bool,
    scalp: bool,
    erpparams: dict[str, Any],
    erpimparams: dict[str, Any],
    specparams: dict[str, Any],
    erspparams: dict[str, Any],
    savetrials: bool,
) -> dict[str, Any]:
    try:
        activations = [component_activations(eeg) for eeg in datasets]
    except ValueError as exc:
        raise ValueError("component precompute requires ICA activations or weights for every dataset") from exc
    selected, selection_mask, pair_sets, pair_comps = _component_selection(study, activations, allcomps=allcomps)
    cluster: dict[str, Any] = {
        "name": "ParentCluster",
        "sets": [pair_sets],
        "comps": pair_comps,
        "child": [],
        "measureinfo": {
            "kind": "components",
            "design": design,
            "computed": list(computed),
            "datasets": list(range(1, len(datasets) + 1)),
            "components": (selected + 1).tolist(),
        },
    }
    logger.info(
        "std_precomp: computing %s for %d components in %d datasets",
        ", ".join(computed),
        len(selected),
        len(datasets),
    )
    same_components = _has_component_pairs(cached, pair_sets, pair_comps)
    info = cluster["measureinfo"]
    prior = cached.get("measureinfo", {}) if same_components else {}
    counts = dict(prior.get("ntrials", {}))
    trial_cache = dict(prior.get("trial_cache", {}))
    _carry(info, prior, ("ica_groups", "erspparams"))
    if scalp:
        cluster["topodata"] = _component_topographies(datasets, selected, selection_mask)
    if "erpim" in computed:
        if same_components and _keep_cached(cached, "erpimdata", force):
            _carry(cluster, cached, ERPIMAGE_FIELDS)
        else:
            cluster.update(_component_erpimage(datasets, activations, selected, selection_mask, erpimparams))
    if "erp" in computed:
        erp_cached = (
            same_components and _keep_cached(cached, "erpdata", force) and (not savetrials or "erpdatatrials" in cached)
        )
        if erp_cached:
            _carry(cluster, cached, ("erpdata", "erptimes", "erpdatatrials", "erptrialinfo"))
        else:
            erpdata, erptimes, erptrials = _component_erp(datasets, activations, selected, selection_mask, erpparams)
            cluster["erpdata"], cluster["erptimes"] = erpdata, erptimes
            if savetrials:
                cluster["erpdatatrials"] = erptrials
                cluster["erptrialinfo"] = _component_trialinfo_metadata(datasets, erptrials)
    if "spec" in computed:
        spec_cached = (
            same_components
            and _keep_cached(cached, "specdata", force)
            and (not savetrials or "specdatatrials" in cached)
        )
        if spec_cached:
            _carry(cluster, cached, ("specdata", "specfreqs", *_TRIAL_FIELDS["spec"]))
        else:
            specdata, specfreqs, spectrials = _component_spec(
                datasets, activations, selected, selection_mask, specparams
            )
            cluster["specdata"], cluster["specfreqs"] = specdata, specfreqs
            if savetrials:
                cluster["specdatatrials"] = spectrials
                cluster["spectrialinfo"] = _component_trialinfo_metadata(datasets, spectrials)
                cluster["speclogtrials"] = _spec_logtrials(specparams)
    ersp_cached = (
        same_components and _keep_cached(cached, "erspdata", force) and (not savetrials or "erspdatatrials" in cached)
        if "ersp" in computed
        else True
    )
    itc_cached = (
        same_components and _keep_cached(cached, "itcdata", force) and (not savetrials or "itcdatatrials" in cached)
        if "itc" in computed
        else True
    )
    if ("ersp" in computed and not ersp_cached) or ("itc" in computed and not itc_cached):
        tf_datasets = list(datasets)
        for index, (xmin, xmax) in epoch_limits.items():
            tf_datasets[index] = {**datasets[index], "xmin": xmin, "xmax": xmax}
        tf = _component_time_frequency(
            tf_datasets, activations, selected, selection_mask, erspparams, savetrials=savetrials
        )
        info["ica_groups"] = std_findsameica(datasets)[1]
        if not ersp_cached:
            counts["ersp"] = tf["ntrials"]
        if not itc_cached:
            counts["itc"] = tf["ntrials"]
    else:
        tf = None
    if "ersp" in computed:
        if ersp_cached:
            _carry(
                cluster,
                cached,
                ("erspdata", "ersptimes", "erspfreqs", "erspbase", "erspdatatrials", "erspsubjinds", "ersptrialinfo"),
            )
        else:
            cluster["erspdata"] = tf["erspdata"]
            cluster["ersptimes"] = tf["times"]
            cluster["erspfreqs"] = tf["freqs"]
            cluster["erspbase"] = tf["powbase"]
            info["erspparams"] = tf["erspparams"]
            if savetrials:
                cluster["erspdatatrials"] = tf["erspdatatrials"]
                cluster["erspsubjinds"] = tf["subjinds"]
                cluster["ersptrialinfo"] = tf["trialinfo"]
    if "itc" in computed:
        if itc_cached:
            _carry(
                cluster,
                cached,
                ("itcdata", "itcangle", "itctimes", "itcfreqs", "itcdatatrials", "itcsubjinds", "itctrialinfo"),
            )
        else:
            cluster["itcdata"] = tf["itcdata"]
            cluster["itcangle"] = tf["itcangle"]
            cluster["itctimes"] = tf["times"]
            cluster["itcfreqs"] = tf["freqs"]
            if savetrials:
                cluster["itcdatatrials"] = tf["itcdatatrials"]
                cluster["itcsubjinds"] = tf["subjinds"]
                cluster["itctrialinfo"] = tf["trialinfo"]
    if counts:
        info["ntrials"] = counts
    for measure in computed:
        field = f"{measure}datatrials"
        if field not in cluster:
            trial_cache.pop(field, None)
    if savetrials:
        if "erp" in computed:
            trial_cache["erpdatatrials"] = "baseline-corrected amplitude"
        if "spec" in computed:
            trial_cache["specdatatrials"] = _spec_trial_unit(specparams)
        if "ersp" in computed:
            trial_cache["erspdatatrials"] = ersp_trial_unit(info.get("erspparams", {}))
        if "itc" in computed:
            trial_cache["itcdatatrials"] = "phase radians"
    if trial_cache:
        info["trial_cache"] = trial_cache
    return cluster


def _erpimage_params(datasets: list[dict[str, Any]], value: Any) -> dict[str, Any]:
    params = {"nlines": 10, "smoothing": 10, "sorttype": "", "sortwin": [], "sortfield": "latency", "concatenate": "on"}
    supplied = _params_dict(value)
    unknown = sorted(supplied.keys() - params.keys())
    if unknown:
        raise ValueError(f"Unknown erpimparams option(s): {', '.join(unknown)}")
    params.update(supplied)
    if str(params["concatenate"]).lower() != "on":
        raise ValueError("erpimparams concatenate must be 'on'")
    for name in ("nlines", "smoothing"):
        number = float(params[name])
        if not number.is_integer() or number < 1:
            raise ValueError(f"erpimparams {name} must be a positive integer")
        params[name] = int(number)
    # std_erpimage.m lines 243 to 248 sort whenever sorttype is not empty, event code 0 included.
    params["sorted"] = not is_empty_value(params["sorttype"])
    sortvars = []
    for index, eeg in enumerate(datasets, start=1):
        if eeg["trials"] == 1:
            raise ValueError(f"dataset {index} has only one trial, cannot compute ERPimages")
        sortvar = None
        if params["sorted"]:
            sortvar, _ = eeg_getepochevent(
                eeg, type=params["sorttype"], timewin=params["sortwin"], fieldname=params["sortfield"]
            )
        sortvars.append(sortvar)
    params["times"] = _shared_times(datasets)
    params["sortvars"] = sortvars
    return params


def _erpimage(data: np.ndarray, index: int, params: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    sortvar = params["sortvars"][index]
    lastx = data.shape[1] if sortvar is None else np.count_nonzero(~np.isnan(sortvar))
    if lastx == 0:
        raise ValueError(f"Cannot sort trials for dataset {index + 1}")
    nlines, smoothing = params["nlines"], params["smoothing"]
    if lastx < nlines + (smoothing - 1) // 2 + 3 or lastx <= smoothing:
        raise ValueError(f"The default number of ERPimage lines is too large for dataset {index + 1}")
    # std_readdata.m processerpim requests an exact advance, even above sqrt(trials).
    advance = (lastx - smoothing) / (nlines - 0.5)
    result = compute_erpimage(data, sortvar, params["times"], smoothing, 1j * advance, plotted=False)
    return result.outdata.T, result.outvar


def _channel_erpimage(
    datasets: list[dict[str, Any]], channel_rows: list[int], params: dict[str, Any]
) -> dict[str, Any]:
    images, events = [], []
    for index, (eeg, row) in enumerate(zip(datasets, channel_rows)):
        # Select first so the engine only converts this channel to double.
        image, values = _erpimage(np.asarray(eeg["data"])[row], index, params)
        images.append(image.tolist())
        if params["sorted"]:
            events.append(values.tolist())
    return {
        "erpimdata": images,
        "erpimtimes": params["times"].tolist(),
        "erpimtrials": list(range(1, params["nlines"] + 1)),
        "erpimevents": events,
    }


def _component_erpimage(
    datasets: list[dict[str, Any]],
    activations: list[np.ndarray],
    selected: np.ndarray,
    selection_mask: np.ndarray,
    params: dict[str, Any],
) -> dict[str, Any]:
    nlines = params["nlines"]
    images = np.full((len(datasets), len(selected), nlines, len(params["times"])), np.nan)
    events = np.full((len(datasets), nlines), np.nan)
    for index, acts in enumerate(activations):
        _log_component_dataset("erpim", index, datasets)
        for position in np.flatnonzero(selection_mask[index]):
            images[index, position], events[index] = _erpimage(acts[selected[position]], index, params)
    return {
        "erpimdata": images.tolist(),
        "erpimtimes": params["times"].tolist(),
        "erpimtrials": list(range(1, nlines + 1)),
        "erpimevents": events.tolist() if params["sorted"] else [],
    }


def _channel_erp(
    datasets: list[dict[str, Any]], channel_rows: list[int], params: dict[str, Any]
) -> tuple[list[list[float]], list[float], list[Any]]:
    times = _shared_times(datasets)
    baseline = params.get("rmbase")
    values = []
    trials = []
    for eeg, row in zip(datasets, channel_rows):
        data = eeg_epoch_data(eeg)[row, :, :]
        data = _remove_baseline(data, times, baseline)
        values.append(np.nanmean(data, axis=1))
        trials.append(data)
    return np.asarray(values, dtype=float).tolist(), times.tolist(), [item.tolist() for item in trials]


def _component_erp(
    datasets: list[dict[str, Any]],
    activations: list[np.ndarray],
    selected: np.ndarray,
    selection_mask: np.ndarray,
    params: dict[str, Any],
) -> tuple[list[Any], list[float], list[Any]]:
    times = _shared_times(datasets)
    baseline = params.get("rmbase")
    values = []
    trials = []
    for dataset_index, (eeg, acts) in enumerate(zip(datasets, activations)):
        _log_component_dataset("erp", dataset_index, datasets)
        maps = np.asarray(eeg.get("icawinv", []), dtype=float)
        dataset_values = []
        dataset_trials = []
        for component_position, component_index in enumerate(selected):
            if not selection_mask[dataset_index, component_position]:
                dataset_values.append(np.full(times.shape, np.nan))
                dataset_trials.append(None)
                continue
            scale = _component_scale(maps, int(component_index))
            data = _remove_baseline(acts[component_index, :, :], times, baseline)
            dataset_values.append(np.nanmean(data, axis=1) * scale)
            dataset_trials.append(data * scale)
        values.append(np.asarray(dataset_values, dtype=float))
        trials.append(dataset_trials)
    return (
        np.asarray(values, dtype=float).tolist(),
        times.tolist(),
        [[None if item is None else item.tolist() for item in dataset] for dataset in trials],
    )


def _channel_spec(
    datasets: list[dict[str, Any]], channel_rows: list[int], params: dict[str, Any]
) -> tuple[list[list[float]], list[float], list[Any]]:
    spectra = []
    trials = []
    freqs = None
    for eeg, row in zip(datasets, channel_rows):
        data = eeg_epoch_data(eeg)[row : row + 1, :, :]
        trial_power, frequency_values = _single_trial_spectra(data, eeg, params)
        freqs = _check_axis(freqs, frequency_values, "spectrum frequencies")
        spectra.append(_trial_average_db(trial_power, params)[0])
        trials.append(trial_power[0])
    return (
        np.asarray(spectra, dtype=float).tolist(),
        np.asarray(freqs, dtype=float).tolist(),
        [item.tolist() for item in trials],
    )


def _component_spec(
    datasets: list[dict[str, Any]],
    activations: list[np.ndarray],
    selected: np.ndarray,
    selection_mask: np.ndarray,
    params: dict[str, Any],
) -> tuple[list[Any], list[float], list[Any]]:
    spectra: list[list[np.ndarray | None]] = []
    trials: list[list[np.ndarray | None]] = []
    freqs = None
    for dataset_index, (eeg, acts) in enumerate(zip(datasets, activations)):
        _log_component_dataset("spec", dataset_index, datasets)
        dataset_values = []
        dataset_trials = []
        for component_position, component_index in enumerate(selected):
            if not selection_mask[dataset_index, component_position]:
                dataset_values.append(None)
                dataset_trials.append(None)
                continue
            trial_power, frequency_values = _single_trial_spectra(
                acts[component_index : component_index + 1, :, :],
                eeg,
                params,
            )
            freqs = _check_axis(freqs, frequency_values, "spectrum frequencies")
            dataset_values.append(_trial_average_db(trial_power, params)[0])
            dataset_trials.append(trial_power[0])
        spectra.append(dataset_values)
        trials.append(dataset_trials)
    if freqs is None:
        raise ValueError("component spectrum precompute has no selected components")
    return (
        _fill_missing_component_rows(spectra, len(freqs)).tolist(),
        np.asarray(freqs, dtype=float).tolist(),
        [[None if item is None else item.tolist() for item in dataset] for dataset in trials],
    )


def _single_trial_spectra(
    data: np.ndarray, eeg: dict[str, Any], params: dict[str, Any]
) -> tuple[np.ndarray, np.ndarray]:
    specmode = _specmode(params)
    if specmode not in {"fft", "psd"}:
        raise ValueError(f"std_precomp: the spectral method '{specmode}' is not available, use 'fft' or 'psd'")
    if data.shape[-1] == 1:
        data = _one_second_epochs(data, eeg)
    if specmode == "fft":
        return _fft_trial_power(data, float(eeg.get("srate", 1.0) or 1.0), _optional_int(params.get("nfft")))
    powers = []
    freqs = None
    for trial_index in range(data.shape[-1]):
        spectrum, frequency_values, _specstd = compute_spectra(
            data[:, :, trial_index : trial_index + 1],
            int(eeg.get("pnts", data.shape[1]) or data.shape[1]),
            float(eeg.get("srate", 1.0) or 1.0),
            winsize=_optional_int(params.get("winsize")),
            overlap=_optional_int(params.get("overlap"), default=0),
            nfft=_optional_int(params.get("nfft")),
        )
        freqs = _check_axis(freqs, frequency_values, "spectrum frequencies")
        powers.append(10.0 ** (np.asarray(spectrum, dtype=float) / 10.0))
    return np.stack(powers, axis=-1), np.asarray(freqs, dtype=float)


def _one_second_epochs(data: np.ndarray, eeg: dict[str, Any]) -> np.ndarray:
    """Cut a dataset with one trial into the 1 s epochs of std_spec.m (lines 265 to 304).

    One epoch starts every 0.5 s. As in EEGLAB, only the boundary events are kept
    for the epoching, which drops the epochs that contain one or run past the end.
    When no epoch is left, EEGLAB stops with an error that depends on the recording
    (eeg_regepochs.m line 106, pop_select.m line 278, std_spec.m lines 444 and 486).
    """
    events = events_as_list(eeg.get("event"))
    continuous = eeg_emptyset()
    continuous.update(
        data=data[:, :, 0],
        nbchan=data.shape[0],
        pnts=data.shape[1],
        trials=1,
        srate=float(eeg["srate"]),
        xmin=0.0,
        xmax=(data.shape[1] - 1) / float(eeg["srate"]),
        event=[{"type": "boundary", "latency": events[index]["latency"]} for index in boundary_event_indices(events)],
    )
    try:
        epochs = eeg_epoch_data(eeg_regepochs(continuous, _SPEC_EPOCH_RECURRENCE, _SPEC_EPOCH_LIMITS))
    except ValueError as error:
        raise ValueError(_NO_SPEC_EPOCH_ERROR) from error
    if epochs.shape[-1] == 0:
        raise ValueError(_NO_SPEC_EPOCH_ERROR)
    return epochs


def _specmode(params: dict[str, Any]) -> str:
    return str(params.get("specmode", "psd")).lower()


def _spec_trial_unit(params: dict[str, Any]) -> str:
    return "linear power" if _specmode(params) == "fft" else "linear power spectral density"


def _fft_trial_power(data: np.ndarray, srate: float, nfft: int | None) -> tuple[np.ndarray, np.ndarray]:
    """Return the single-trial power of the 'fft' mode of std_spec.m (lines 436 to 467).

    Each epoch is detrended, tapered with a Hamming window over its whole length
    and transformed. The power is the squared magnitude, without normalization,
    at ``(1:floor(nfft/2)-1) * srate / nfft``: no DC and no Nyquist bin.
    """
    tapered = detrend(data, axis=1) * np.hamming(data.shape[1])[:, np.newaxis]
    spectrum = np.fft.fft(tapered, n=nfft, axis=1)
    count = spectrum.shape[1]
    kept = spectrum[:, 1 : count // 2, :]
    return kept.real**2 + kept.imag**2, np.arange(1, count // 2) * srate / count


def _spec_logtrials(params: dict[str, Any]) -> str:
    logtrials = params.get("logtrials", "notset")
    if isinstance(logtrials, str) and logtrials.lower() == "notset":
        logtrials = _specmode(params) == "fft"
    return "on" if is_on(logtrials) else "off"


def _trial_average_db(power: np.ndarray, params: dict[str, Any]) -> np.ndarray:
    """Average single-trial power into decibels as std_readdata.m (lines 277 to 283) does.

    With ``logtrials`` on, the default of the 'fft' mode (std_spec.m line 308),
    the decibels of each trial are averaged. Otherwise the power is averaged first.
    """
    if _spec_logtrials(params) == "on":
        return np.nanmean(_power_to_db(power), axis=-1)
    return _power_to_db(np.nanmean(power, axis=-1))


def _power_to_db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, np.finfo(float).tiny))


def _channel_time_frequency(
    datasets: list[dict[str, Any]], channel_rows: list[int], params: dict[str, Any], *, savetrials: bool
) -> dict[str, Any]:
    settings = _ersp_settings(params)
    means = []
    counts = []
    values = []
    itc_values = []
    powbase_values = []
    times = None
    freqs = None
    trial_power = []
    trial_phase = []
    for eeg, row in zip(datasets, channel_rows):
        result = _newtimef(eeg_epoch_data(eeg)[row, :, :], eeg, params, settings)
        average, mean, trials = _ersp_power(result, settings, savetrials)
        if mean is not None:
            means.append(mean)
        counts.append(result.tfdata.shape[-1])
        times = _check_axis(times, result.times, "time-frequency times")
        freqs = _check_axis(freqs, result.freqs, "time-frequency frequencies")
        values.append(average)
        itc_values.append(np.abs(result.itc))
        powbase_values.append(result.powbase)
        if savetrials:
            trial_power.append(trials)
            trial_phase.append(np.angle(result.tfdata))
    output = {
        "erspdata": np.asarray(values, dtype=float).tolist(),
        "erspparams": settings,
        "ntrials": counts,
        "itcdata": np.asarray(itc_values, dtype=float).tolist(),
        "powbase": np.asarray(powbase_values, dtype=float).tolist(),
        "times": np.asarray(times, dtype=float).tolist(),
        "freqs": np.asarray(freqs, dtype=float).tolist(),
    }
    if means:
        output["erspmean"] = np.asarray(means).tolist()
    if savetrials:
        output.update(_trial_cache_metadata(datasets, trial_power, trial_phase))
    return output


def _component_time_frequency(
    datasets: list[dict[str, Any]],
    activations: list[np.ndarray],
    selected: np.ndarray,
    selection_mask: np.ndarray,
    params: dict[str, Any],
    *,
    savetrials: bool,
) -> dict[str, Any]:
    settings = _ersp_settings(params)
    values: list[list[np.ndarray | None]] = []
    itc_values: list[list[np.ndarray | None]] = []
    angles: list[list[np.ndarray | None]] = []
    powbase_values: list[list[np.ndarray | None]] = []
    times = None
    freqs = None
    trial_power: list[list[np.ndarray | None]] = []
    trial_phase: list[list[np.ndarray | None]] = []
    for dataset_index, (eeg, acts) in enumerate(zip(datasets, activations)):
        _log_component_dataset("ersp/itc", dataset_index, datasets)
        dataset_ersp = []
        dataset_itc = []
        dataset_angles = []
        dataset_powbase = []
        dataset_trial_power = []
        dataset_trial_phase = []
        for component_position, component_index in enumerate(selected):
            if not selection_mask[dataset_index, component_position]:
                dataset_ersp.append(None)
                dataset_itc.append(None)
                dataset_angles.append(None)
                dataset_powbase.append(None)
                dataset_trial_power.append(None)
                dataset_trial_phase.append(None)
                continue
            result = _newtimef(acts[component_index, :, :], eeg, params, settings)
            average, _, trials = _ersp_power(result, settings, savetrials)
            times = _check_axis(times, result.times, "time-frequency times")
            freqs = _check_axis(freqs, result.freqs, "time-frequency frequencies")
            dataset_ersp.append(average)
            dataset_itc.append(np.abs(result.itc))
            dataset_angles.append(np.angle(result.itc))
            dataset_powbase.append(result.powbase)
            if savetrials:
                dataset_trial_power.append(trials)
                dataset_trial_phase.append(np.angle(result.tfdata))
        values.append(dataset_ersp)
        itc_values.append(dataset_itc)
        angles.append(dataset_angles)
        powbase_values.append(dataset_powbase)
        if savetrials:
            trial_power.append(dataset_trial_power)
            trial_phase.append(dataset_trial_phase)
    if times is None or freqs is None:
        raise ValueError("component time-frequency precompute has no selected components")
    tf_shape = (len(freqs), len(times))
    output = {
        "erspparams": settings,
        "erspdata": _fill_missing_component_rows(values, tf_shape).tolist(),
        "ntrials": [acts.shape[-1] for acts in activations],
        "itcangle": _fill_missing_component_rows(angles, tf_shape).tolist(),
        "itcdata": _fill_missing_component_rows(itc_values, tf_shape).tolist(),
        "powbase": _fill_missing_component_rows(powbase_values, (1, len(freqs))).tolist(),
        "times": np.asarray(times, dtype=float).tolist(),
        "freqs": np.asarray(freqs, dtype=float).tolist(),
    }
    if savetrials:
        output.update(_component_trial_cache_metadata(datasets, trial_power, trial_phase))
    return output


def _ersp_settings(params: dict[str, Any]) -> dict[str, Any]:
    return {
        "baseline": params.get("baseline", 0),
        "scale": str(params.get("scale", "log")).lower(),
        "basenorm": str(params.get("basenorm", "off")).lower(),
        "trialbase": str(params.get("trialbase", "off")).lower(),
    }


def _raw_power(params: dict[str, Any]) -> bool:
    # std_erspplot.m zscorescale leaves raw power in the requested units.
    baseline = np.asarray(params.get("baseline", 0), dtype=float).ravel()
    disabled = baseline.size and np.isnan(baseline[0])
    return bool(disabled and params.get("trialbase", "off") == "off")


def ersp_trial_unit(params: dict[str, Any]) -> str:
    """Report the units of saved trials before any logarithmic conversion."""
    if _raw_power(params):
        return "linear power"
    return "signed z scores" if params.get("basenorm") == "on" else "linear baseline-corrected power"


def _ersp_scale(params: dict[str, Any]) -> str:
    if params.get("basenorm") == "on" and not _raw_power(params):
        return "abs"
    return params.get("scale", "log")


def ersp_average(power: np.ndarray, times: Any, params: dict[str, Any]) -> np.ndarray:
    """Apply the STUDY baseline to a frequency by time mean, then convert units."""
    corrected, _, _ = newtimefbaseln(
        power[..., None],
        times,
        singletrials="off",
        baseline=params["baseline"],
        basenorm=params["basenorm"],
        trialbase=params["trialbase"],
    )
    return _power_to_output(corrected[..., 0], _ersp_scale(params))


def needs_ersp_mean(params: dict[str, Any]) -> bool:
    """Keep power before cell correction for nondefault channel ERSPs."""
    return params["scale"] != "log" or params["basenorm"] != "off" or params["trialbase"] != "off"


def _ersp_power(
    result: TimeFrequencyResult, settings: dict[str, Any], savetrials: bool
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    keep_mean = needs_ersp_mean(settings)
    if not savetrials and not keep_mean:
        return result.ersp, None, None

    # std_readdata.m processtf averages after the trial baseline but before the cell baseline.
    baseline = settings["baseline"]
    basenorm = settings["basenorm"]
    trialbase = settings["trialbase"]
    trials = newtimeftrialbaseln(
        np.abs(result.tfdata) ** 2, result.times, baseline=baseline, basenorm=basenorm, trialbase=trialbase
    )
    mean = np.nanmean(trials, axis=-1) if keep_mean else None
    average = result.ersp if mean is None else ersp_average(mean, result.times, settings)
    if savetrials and trialbase != "on":
        # Even for full, the second baseline is shared by all trials in this recording.
        trials, _, _ = newtimefbaseln(trials, result.times, baseline=baseline, basenorm=basenorm, singletrials="on")
    return average, mean, trials


def _trial_cache_metadata(
    datasets: list[dict[str, Any]], trial_power: list[np.ndarray], trial_phase: list[np.ndarray]
) -> dict[str, Any]:
    return {
        "erspdatatrials": [values.tolist() for values in trial_power],
        "itcdatatrials": [values.tolist() for values in trial_phase],
        "subjinds": [list(range(1, values.shape[-1] + 1)) for values in trial_power],
        "trialinfo": [_dataset_trialinfo(eeg, values.shape[-1]) for eeg, values in zip(datasets, trial_power)],
    }


def _trialinfo_metadata(datasets: list[dict[str, Any]], trial_values: list[Any]) -> list[list[dict[str, Any]]]:
    return [_dataset_trialinfo(eeg, np.asarray(values).shape[-1]) for eeg, values in zip(datasets, trial_values)]


def _component_trialinfo_metadata(
    datasets: list[dict[str, Any]], trial_values: list[list[Any | None]]
) -> list[list[dict[str, Any]]]:
    return [
        _dataset_trialinfo(eeg, _first_serialized_trial_count(dataset)) for eeg, dataset in zip(datasets, trial_values)
    ]


def _first_serialized_trial_count(dataset: list[Any | None]) -> int:
    return next((np.asarray(values).shape[-1] for values in dataset if values is not None), 0)


def _component_trial_cache_metadata(
    datasets: list[dict[str, Any]],
    trial_power: list[list[np.ndarray | None]],
    trial_phase: list[list[np.ndarray | None]],
) -> dict[str, Any]:
    return {
        "erspdatatrials": [
            [None if values is None else values.tolist() for values in dataset] for dataset in trial_power
        ],
        "itcdatatrials": [
            [None if values is None else values.tolist() for values in dataset] for dataset in trial_phase
        ],
        "subjinds": [
            [None if values is None else list(range(1, values.shape[-1] + 1)) for values in dataset]
            for dataset in trial_power
        ],
        "trialinfo": [
            _dataset_trialinfo(eeg, _first_trial_count(dataset)) for eeg, dataset in zip(datasets, trial_power)
        ],
    }


def _first_trial_count(dataset: list[np.ndarray | None]) -> int:
    return next((values.shape[-1] for values in dataset if values is not None), 0)


def _dataset_trialinfo(eeg: dict[str, Any], count: int) -> list[dict[str, Any]]:
    rows = eeg.get("trialinfo")
    if not isinstance(rows, list) or not rows:
        rows = trialinfo_from_eeg(eeg)
    return [
        deepcopy(rows[index]) if index < len(rows) and isinstance(rows[index], dict) else {} for index in range(count)
    ]


def _component_scale(maps: np.ndarray, component_index: int) -> float:
    if maps.size == 0:
        return 1.0
    if component_index >= maps.shape[1]:
        raise ValueError("requested components exceed EEG.icawinv columns")
    return float(np.sqrt(np.nanmean(maps[:, component_index] ** 2)))


def _fill_missing_component_rows(values: list[list[np.ndarray | None]], shape: int | tuple[int, ...]) -> np.ndarray:
    fill_shape = (shape,) if isinstance(shape, int) else shape
    return np.asarray(
        [
            [np.full(fill_shape, np.nan) if item is None else item for item in dataset_values]
            for dataset_values in values
        ],
        dtype=float,
    )


def _ersp_freqs(freqs: Any, cycles: Any, padratio: float, srate: float, limits: list[float]) -> np.ndarray:
    """Apply the 3 Hz lower limit of std_ersp.m when the nominal window of compute_ersp_times.m fits."""
    freqs = np.array([0, srate / 2]) if freqs is None else numeric_vector(freqs)
    cycles = numeric_vector(cycles)
    # In compute_ersp_times.m, MATLAB's `if cycles == 0` requires all elements to be zero.
    window = 1 / (_ERSP_LOWFREQ * padratio) if np.all(cycles == 0) else cycles[0] / _ERSP_LOWFREQ
    half_window_ms = 500 * window
    if freqs.size and freqs[0] == 0 and limits[0] + half_window_ms < limits[1] - half_window_ms:
        freqs[0] = _ERSP_LOWFREQ
    return freqs


def _newtimef(data: np.ndarray, eeg: dict[str, Any], params: dict[str, Any], settings: dict[str, Any]):
    limits = [float(eeg.get("xmin", 0) or 0) * 1000.0, float(eeg.get("xmax", 0) or 0) * 1000.0]
    srate = float(eeg.get("srate", 1.0) or 1.0)
    cycles = _ERSP_CYCLES if params.get("cycles") is None else params["cycles"]
    padratio = _padratio(_ERSP_PADRATIO if params.get("padratio") is None else params["padratio"])
    return newtimef(
        data,
        int(eeg.get("pnts", data.shape[0]) or data.shape[0]),
        limits,
        srate,
        cycles,
        winsize=params.get("winsize"),
        freqs=_ersp_freqs(params.get("freqs"), cycles, padratio, srate, limits),
        nfreqs=params.get("nfreqs"),
        freqscale=_ERSP_FREQSCALE if params.get("freqscale") is None else params["freqscale"],
        timesout=params.get("timesout"),
        ntimesout=params.get("ntimesout"),
        padratio=padratio,
        plot="off",
        **settings,
    )


def _component_topographies(
    datasets: list[dict[str, Any]], selected: np.ndarray, selection_mask: np.ndarray
) -> list[Any]:
    topographies = []
    for dataset_index, eeg in enumerate(datasets):
        _log_component_dataset("scalp", dataset_index, datasets)
        maps = np.asarray(eeg.get("icawinv", []), dtype=float)
        if maps.size == 0:
            raise ValueError("scalp component precompute requires EEG.icawinv")
        dataset_maps = []
        for component_position, component_index in enumerate(selected):
            if not selection_mask[dataset_index, component_position]:
                dataset_maps.append(np.full(maps.shape[0], np.nan))
                continue
            if component_index >= maps.shape[1]:
                raise ValueError("requested components exceed EEG.icawinv columns")
            dataset_maps.append(maps[:, component_index])
        topographies.append(np.asarray(dataset_maps, dtype=float))
    return np.asarray(topographies, dtype=float).tolist()


def _log_component_dataset(measure: str, dataset_index: int, datasets: list[dict[str, Any]]) -> None:
    logger.info(
        "std_precomp: component %s dataset %d/%d (%s)",
        measure,
        dataset_index + 1,
        len(datasets),
        datasets[dataset_index].get("setname") or "",
    )


def _current_measures(entry: dict[str, Any], dataset_ids: list[str]) -> dict[str, Any]:
    if measures_match_datasets(entry, dataset_ids):
        return entry
    return _without_measures(entry)


def _without_measures(entry: dict[str, Any]) -> dict[str, Any]:
    kept = {key: value for key, value in entry.items() if key not in STUDY_DATA_FIELDS}
    info = kept.pop("measureinfo", None)
    if isinstance(info, dict):
        computed = [name for name in info.get("computed", []) if name not in _DATA_FIELDS]
        kept["measureinfo"] = {**info, "computed": computed}
        for key in ("trial_cache", *_ROW_INFO):
            kept["measureinfo"].pop(key, None)
    return kept


def _channel_numbers(datasets: list[dict[str, Any]]) -> dict[str, int]:
    """Number the channels from 1 in the merged montage, as _precompute_channels does."""
    montages = [[{"labels": label} for label in channel_labels(eeg)] for eeg in datasets]
    with warnings.catch_warnings():
        # _precompute_channels already warns about montages in a different order.
        warnings.simplefilter("ignore", RuntimeWarning)
        merged, _ = eeg_mergelocs(*montages)
    numbers: dict[str, int] = {}
    for number, loc in enumerate(merged, start=1):
        numbers.setdefault(loc["labels"].lower(), number)
    return numbers


def _align_measures(
    study: dict[str, Any],
    datasets: list[dict[str, Any]],
    entry: dict[str, Any],
    dataset_ids: list[str],
    channel_numbers: dict[str, int],
) -> dict[str, Any] | None:
    info = entry.get("measureinfo")
    if not isinstance(info, dict) or info.get("kind") not in {"channels", "components"}:
        return None
    if info["kind"] == "channels" and entry["name"].lower() not in channel_numbers:
        return None
    aligned = None
    try:
        if info["kind"] == "components":
            data = _parent_component_cache_array(entry)
            if data is None or data.shape[1] != len(info.get("components", [])):
                return None
            aligned = align_component_cache(study, entry, data, "component")
            rows = aligned.dataset_positions
        else:
            first = next((entry[key] for key in MEASURE_DATA_FIELDS.values() if key in entry), [])
            rows = stored_dataset_positions(study, entry, "channel", expected_rows=len(first))
        leading = (len(info["dataset_ids"]),)
        if aligned is not None:
            leading += (len(info["components"]),)
        if not _valid_measure_shapes(entry, leading):
            return None
    except (TypeError, ValueError):
        return None
    stored = info["dataset_ids"]
    if len(set(stored)) != len(stored) or len(set(dataset_ids)) != len(dataset_ids):
        return None
    # std_checkset can carry a previous subject's metadata over to a replacement file.
    for idx, row in enumerate(rows):
        if stored[row] == dataset_ids[idx]:
            continue
        eeg, record = datasets[idx], study["datasetinfo"][idx]
        for key in SUMMARY_FIELDS:
            if not is_empty_value(eeg.get(key)) and str(_normalize_optional_number(eeg[key])) != str(
                _normalize_optional_number(record.get(key))
            ):
                return None

    numbers = list(range(1, len(rows) + 1))
    result = {key: value for key, value in entry.items() if key not in STUDY_DATA_FIELDS or key in _CACHE_FIELDS}
    result["measureinfo"] = {**info, "dataset_ids": dataset_ids, "datasets": numbers}
    if "ntrials" in info:
        # The trial counts follow the rows of their measure.
        counts = {key: np.atleast_1d(values).tolist() for key, values in info["ntrials"].items()}
        if any(len(values) != len(stored) for values in counts.values()):
            return None
        result["measureinfo"]["ntrials"] = {key: [values[row] for row in rows] for key, values in counts.items()}
    if "ica_groups" in info:
        groups = np.atleast_1d(info["ica_groups"]).tolist()
        if len(groups) != len(stored):
            return None
        result["measureinfo"]["ica_groups"] = [groups[row] for row in rows]
    result["sets"] = numbers
    if aligned is not None:
        result["sets"] = [aligned.pair_sets]
        result["comps"] = aligned.pair_comps
        result["measureinfo"]["components"] = aligned.component_axis.tolist()
    else:
        result["inds"] = [channel_numbers[entry["name"].lower()]]
    for key in _ROW_FIELDS.intersection(entry):
        values = entry[key]
        if isinstance(values, np.ndarray):
            values = values.tolist()
        if key == "erpimevents" and is_empty_value(values):
            continue
        if not isinstance(values, list) or len(values) != len(stored):
            return None
        selected = [values[row] for row in rows]
        if aligned is not None and key in _COMPONENT_FIELDS:
            if any(not isinstance(row, list) or len(row) != len(info["components"]) for row in selected):
                return None
            selected = [[row[col] for col in aligned.comp_positions] for row in selected]
        result[key] = selected
    return result


def _valid_measure_shapes(entry: dict[str, Any], leading: tuple[int, ...]) -> bool:
    for measure, key in MEASURE_DATA_FIELDS.items():
        if key not in entry:
            continue
        axes = [MEASURE_X_AXIS_FIELDS[measure]]
        if measure in MEASURE_Y_AXIS_FIELDS:
            axes.insert(0, MEASURE_Y_AXIS_FIELDS[measure])
        expected = leading + tuple(len(entry.get(axis, [])) for axis in axes)
        if np.shape(entry[key]) != expected:
            return False
    return True


def _restore_removed_dataset_measures(
    original: dict[str, Any], study: dict[str, Any], datasets: list[dict[str, Any]]
) -> None:
    """Keep the original cache identities until the next precompute realigns them."""
    if not datasets:
        return
    dataset_ids = dataset_identities(study)
    numbers = _channel_numbers(datasets)
    groups = _cached_by_name(study.get("changrp"))
    for name, group in _cached_by_name(original.get("changrp")).items():
        aligned = _align_measures(study, datasets, group, dataset_ids, numbers)
        if aligned is None:
            continue
        target = groups.get(name)
        if target is None:
            target = {key: group[key] for key in ("name", "channels") if key in group}
            study["changrp"].append(target)
        target["sets"] = aligned["sets"]
        target["measureinfo"] = group["measureinfo"]
        _carry(target, group, tuple(_CACHE_FIELDS))
    # std_pac finds a group by its channel number, so groups without measures need the new number too.
    named = _cached_by_name(study.get("changrp"))
    study["changrp"] = [group for name, group in named.items() if name.lower() in numbers]
    for group in study["changrp"]:
        group["inds"] = [numbers[group["name"].lower()]]
    parent = _first_cluster(original.get("cluster"))
    if _align_measures(study, datasets, parent, dataset_ids, {}) is not None:
        target = study["cluster"][0]
        target["measureinfo"] = parent["measureinfo"]
        _carry(target, parent, tuple(_CACHE_FIELDS))


def _keep_cached(prior: dict[str, Any], data_field: str, force: bool) -> bool:
    return not force and data_field in prior


def _carry(target: dict[str, Any], prior: dict[str, Any], fields: tuple[str, ...]) -> None:
    for field in fields:
        if field in prior:
            target[field] = prior[field]


def _cached_by_name(changrp: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(changrp, list):
        return {}
    return {entry["name"]: entry for entry in changrp if isinstance(entry, dict) and entry.get("name")}


def _has_component_pairs(cluster: dict[str, Any], pair_sets: list[int], pair_comps: list[int]) -> bool:
    return np.array_equal(sets_array(cluster.get("sets")), [pair_sets]) and np.array_equal(
        sets_array(cluster.get("comps")), [pair_comps]
    )


def _first_cluster(cluster: Any) -> dict[str, Any]:
    if isinstance(cluster, list) and cluster and isinstance(cluster[0], dict):
        return cluster[0]
    return {}


def _measure_kind(chanorcomp: Any) -> str:
    if isinstance(chanorcomp, str) and chanorcomp.lower() == "components":
        return "components"
    return "channels"


def _selected_measures(**kwargs: Any) -> list[str]:
    return [name for name in MEASURE_NAMES if is_on(kwargs[name])]


def _channel_indices(chanorcomp: Any, labels: list[str]) -> np.ndarray:
    if isinstance(chanorcomp, str) and chanorcomp.lower() == "channels":
        return np.arange(len(labels), dtype=int)
    if isinstance(chanorcomp, str):
        requested = parse_text_tokens(chanorcomp, parse_ints=True)
    elif isinstance(chanorcomp, np.ndarray):
        requested = chanorcomp.ravel().tolist()
    elif isinstance(chanorcomp, (int, np.integer, float, np.floating)):
        requested = [chanorcomp]
    else:
        requested = list(chanorcomp or [])
    if not requested:
        return np.arange(len(labels), dtype=int)
    if all(isinstance(item, (int, np.integer, float, np.floating)) for item in requested):
        values = numeric_vector(requested, dtype=int)
        if np.any(values < 1) or np.any(values > len(labels)):
            raise ValueError(f"channels must be 1-based and within 1..{len(labels)}")
        return values - 1
    lookup = {label.lower(): index for index, label in enumerate(labels)}
    missing = [str(label) for label in requested if str(label).lower() not in lookup]
    if missing:
        raise ValueError(f"Unknown channel label(s): {', '.join(missing)}")
    return np.asarray([lookup[str(label).lower()] for label in requested], dtype=int)


def _component_selection(
    study: dict[str, Any],
    activations: list[np.ndarray],
    *,
    allcomps: bool,
) -> tuple[np.ndarray, np.ndarray, list[int], list[int]]:
    if not activations or min(acts.shape[0] for acts in activations) <= 0:
        raise ValueError("component precompute requires ICA activations or weights")

    pair_sets = []
    pair_comps = []
    for study_set, acts in enumerate(activations, start=1):
        # std_precomp.m lines 188 to 193: allcomps takes every component of each dataset.
        selected = (
            np.arange(1, acts.shape[0] + 1) if allcomps else _dataset_component_values(study, study_set, acts.shape[0])
        )
        for component in selected:
            pair_sets.append(study_set)
            pair_comps.append(int(component))
    component_axis = np.asarray(_unique_preserving_order(pair_comps), dtype=int)
    mask = np.zeros((len(activations), component_axis.size), dtype=bool)
    for study_set, component in zip(pair_sets, pair_comps):
        mask[study_set - 1, int(np.where(component_axis == component)[0][0])] = True
    return component_axis - 1, mask, pair_sets, pair_comps


def _dataset_component_values(study: dict[str, Any], study_set: int, count: int) -> np.ndarray:
    info = (study.get("datasetinfo") or [{}])[study_set - 1]
    values = (
        numeric_vector(info.get("comps"), dtype=int) if isinstance(info, dict) and info.get("comps") else np.asarray([])
    )
    if values.size == 0:
        values = np.arange(1, count + 1, dtype=int)
    if np.any(values < 1) or np.any(values > count):
        raise ValueError(f"dataset {study_set} components must be 1-based and within 1..{count}")
    return np.unique(values.astype(int))


def _unique_preserving_order[T](values: list[T]) -> list[T]:
    output = []
    for value in values:
        if value not in output:
            output.append(value)
    return output


def _shared_times(datasets: list[dict[str, Any]]) -> np.ndarray:
    times = None
    for eeg in datasets:
        times = _check_axis(times, eeg_times_ms(eeg), "ERP times")
    return np.asarray(times, dtype=float)


def _check_axis(existing: Any, candidate: Any, name: str) -> np.ndarray:
    candidate = np.asarray(candidate, dtype=float).ravel()
    if existing is None:
        return candidate
    existing = np.asarray(existing, dtype=float).ravel()
    if existing.shape != candidate.shape or not np.allclose(existing, candidate, equal_nan=True):
        raise ValueError(f"datasets do not share compatible {name}")
    return existing


def _remove_baseline(data: np.ndarray, times: np.ndarray, baseline: Any) -> np.ndarray:
    values = np.asarray(data, dtype=float)
    bounds = numeric_vector(baseline) if baseline is not None else np.asarray([])
    if bounds.size == 0:
        return values
    if bounds.size != 2:
        raise ValueError("rmbase must contain [min max] in milliseconds")
    mask = (times >= bounds[0]) & (times <= bounds[1])
    if not np.any(mask):
        raise ValueError("rmbase does not include any samples")
    return values - np.nanmean(values[mask, :], axis=0, keepdims=True)


def _params_dict(value: Any) -> dict[str, Any]:
    if value is None or value == "":
        return {}
    if isinstance(value, dict):
        return deepcopy(value)
    if not isinstance(value, (list, tuple)):
        raise ValueError("measure parameters must be dictionaries or key/value sequences")
    if len(value) % 2:
        raise ValueError("measure parameters must contain key/value pairs")
    return {str(value[index]).lower(): value[index + 1] for index in range(0, len(value), 2)}


def _optional_int(value: Any, default: int | None = None) -> int | None:
    if value is None or value == "":
        return default
    vector = numeric_vector(value, dtype=int)
    if vector.size == 0:
        return default
    return int(vector[0])


def _history_command(
    chanorcomp: Any,
    computed: list[str],
    *,
    interp: bool,
    rmicacomps: str,
    rmclust: list[int],
    allcomps: Any,
    scalp: Any,
    recompute: Any,
    design: int,
    erpparams: Any,
    erpimparams: Any,
    specparams: Any,
    erspparams: Any,
    savetrials: Any,
) -> str:
    kwargs: dict[str, Any] = {
        name: "on" if name in computed else "off" for name in MEASURE_NAMES if name != "erpim" or name in computed
    }
    kwargs["design"] = design
    if interp:
        kwargs["interp"] = "on"
    if rmicacomps != "off":
        kwargs["rmicacomps"] = rmicacomps
    if rmclust:
        kwargs["rmclust"] = rmclust
    if is_on(allcomps):
        kwargs["allcomps"] = "on"
    if is_on(scalp):
        kwargs["scalp"] = "on"
    if is_on(recompute):
        kwargs["recompute"] = "on"
    if is_on(savetrials):
        kwargs["savetrials"] = "on"
    if "erpim" in computed and erpimparams:
        kwargs["erpimparams"] = erpimparams
    if erpparams:
        kwargs["erpparams"] = erpparams
    if specparams:
        kwargs["specparams"] = specparams
    if erspparams:
        kwargs["erspparams"] = erspparams
    chan_repr = python_literal(chanorcomp)
    return build_python_call(("STUDY", "ALLEEG"), "std_precomp", "STUDY", "ALLEEG", chan_repr, **kwargs)


__all__ = ["std_precomp"]
