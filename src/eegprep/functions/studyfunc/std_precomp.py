"""Precompute STUDY channel and component measures."""

from __future__ import annotations

from copy import deepcopy
import json
import logging
from typing import Any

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
    component_channel_indices,
    eeg_epoch_data,
    eeg_times_ms,
    numeric_vector,
    python_literal,
)
from eegprep.functions.popfunc._pop_utils import is_on, parse_key_value_args, parse_text_tokens
from eegprep.functions.sigprocfunc.erpimage_engine import compute_erpimage
from eegprep.functions.sigprocfunc.movav import movav
from eegprep.functions.sigprocfunc.spectra import compute_spectra
from eegprep.functions.studyfunc._cluster_utils import cluster_at, sets_array
from eegprep.functions.studyfunc._study_utils import (
    STUDY_DATA_FIELDS,
    as_alleeg_list,
    build_python_call,
    channel_row_lookups,
    dataset_identities,
    ensure_study,
    measures_match_datasets,
    trialinfo_from_eeg,
)
from eegprep.functions.popfunc._file_io import json_safe
from eegprep.functions.sigprocfunc.topoplot import topoplot
from eegprep.functions.studyfunc.pop_erpimparams import ERPIMAGE_FIELDS
from eegprep.functions.studyfunc.std_readfile import Measure, measure_paths, read_measures, save_measures
from eegprep.functions.timefreqfunc.newtimefitc import newtimefitc
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_findsameica import std_findsameica
from eegprep.functions.timefreqfunc.newtimef import _power_to_output, newtimef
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
    "ersp": ("erspdatatrials", "erspsubjinds", "ersptrialinfo"),
    "itc": ("itcdatatrials", "itcsubjinds", "itctrialinfo"),
    "erpim": (),
}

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

    For saved datasets, write trial measures beside the first dataset of each
    subject and session. ERSP and ITC share a complex TIMEF file. Use
    ``bids="on"`` to append the STUDY task to the subject and session.
    Keep averages in channel groups or the parent cluster. Unsaved datasets
    use only memory. Use ``recompute="on"`` after editing samples in place.
    Recomputing ERP images removes images for omitted channels and keeps
    their other measures.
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
    and ITC phase in memory. Files retain trials regardless of this option.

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
    raw power keeps the requested scale.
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
    bids = options.pop("bids", False)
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
    epoch_limits = {}
    if "ersp" in computed or "itc" in computed:
        epoch_limits = _validate_ersp_trials(
            study, datasets, is_components=kind == "components", allcomps=is_on(allcomps)
        )
    force = is_on(recompute)
    components = kind == "components"
    bids = is_on(bids)
    study["etc"]["eegprep"]["measure_bids"] = bids
    removed = _removed_components(study, datasets, rmicacomps, rmclust) if not components else [[] for _ in datasets]
    if components:
        selected = _component_ids(study, datasets, is_on(allcomps))
        montage = []
    else:
        montage, labels = _channel_selection(datasets, chanorcomp, interp)
        selected = [labels for _ in datasets]
        for position, label in enumerate(labels, 1):
            logger.info("std_precomp: channel %d/%d (%s)", position, len(labels), label)
    params = {
        "erp": _params_dict(erpparams),
        "spec": _params_dict(specparams),
        "timef": _params_dict(erspparams),
        "erpim": _params_dict(erpimparams),
        "topo": {},
    }
    image_params = _erpimage_params(datasets, erpimparams) if "erpim" in computed else {}
    sources = {}
    filetypes = list(dict.fromkeys(_filetype(name) for name in computed))
    for filetype in filetypes:
        measures = [name for name in computed if _filetype(name) == filetype]
        options = []
        for i, eeg in enumerate(datasets):
            request = dict(params[filetype])
            if not components and interp:
                request["interp"] = [loc for loc in montage if loc["labels"] in selected[i]]
            if removed[i]:
                request["rmcomps"] = removed[i]
            options.append(_effective_options(filetype, request, eeg))
        paths = measure_paths(study, filetype, components, bids=bids)
        if (
            not force
            and all(path is None or path.is_file() for path, _ in paths)
            and _memory_hit(
                study, components, selected, measures, _signature(options, datasets), dataset_ids, is_on(savetrials)
            )
        ):
            continue
        if filetype == "timef" and len(measures) == 1 and any(path for path, _ in paths):
            # Both averages describe the same complex trials, even if only one was requested.
            sibling = "itc" if measures[0] == "ersp" else "ersp"
            cached = study["cluster"][:1] if components else study["changrp"]
            if any(sibling + "data" in entry for entry in cached):
                measures.append(sibling)
        records = {}
        for path, indices in paths:
            batch = []
            infos = [study["datasetinfo"][i] for i in indices]
            if path is not None and path.is_file() and not force:
                try:
                    batch = read_measures(
                        path, infos, [datasets[i] for i in indices], filetype, components, selected[indices[0]]
                    )
                    if not all(
                        _compatible(record, options[i], datasets[i], filetype, selected[i])
                        for i, record in zip(indices, batch, strict=True)
                    ):
                        batch = []
                except (KeyError, ValueError, OSError) as exc:
                    batch = []
                    logger.info("std_precomp: recomputing %s (%s)", path, exc)
            if not batch:
                for i in indices:
                    eeg = datasets[i]
                    if filetype == "timef" and i in epoch_limits:
                        xmin, xmax = epoch_limits[i]
                        eeg = {**eeg, "xmin": xmin, "xmax": xmax}
                    if components:
                        _log_component_dataset(measures[0], i, datasets)
                    if filetype != "topo" and i not in sources:
                        if components:
                            sources[i] = component_activations(eeg)
                        else:
                            sources[i] = _channel_data(eeg, montage, selected[i], interp, removed[i])
                    batch.append(
                        _compute_record(
                            eeg,
                            study["datasetinfo"][i],
                            filetype,
                            selected[i],
                            components,
                            sources.get(i),
                            options[i],
                            image_params,
                            i,
                            save_grid=path is not None,
                        )
                    )
                if path is not None:
                    save_measures(path, infos, batch, filetype, components)
            for i, record in zip(indices, batch, strict=True):
                records[i] = _reduce_record(record, measures, i, datasets[i], is_on(savetrials))
                if filetype == filetypes[-1]:
                    sources.pop(i, None)
            del record, batch
        _store_records(
            study,
            datasets,
            [records[i] for i in range(len(datasets))],
            measures,
            components,
            int(design),
            is_on(savetrials),
            options,
            replace_images=force and filetype == "erpim",
        )
    study.setdefault("etc", {}).setdefault("eegprep", {})["study_measures"] = {
        "kind": kind,
        "design": int(design),
        "computed": computed,
        "storage": "STUDY memory and measure files for saved datasets",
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
        bids=bids,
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


def _filetype(name):
    return {"ersp": "timef", "itc": "timef", "scalp": "topo"}.get(name, name)


def _component_ids(study, datasets, allcomps):
    selected = []
    for position, eeg in enumerate(datasets, 1):
        weights = np.asarray(eeg.get("icaweights", []))
        count = len(weights) if weights.size else len(np.asarray(eeg.get("icaact", [])))
        if not count:
            raise ValueError("component precompute requires ICA activations or weights for every dataset")
        selected.append(
            list(range(1, count + 1)) if allcomps else _dataset_component_values(study, position, count).tolist()
        )
    return selected


def _effective_options(measure, parameters, eeg):
    params = {
        key: value
        for key, value in parameters.items()
        if key
        not in {
            "channels",
            "components",
            "recompute",
            "fileout",
            "savetrials",
            "trialinfo",
            "trialindices",
            "events",
            "plotersp",
            "plotitc",
            "plotphase",
            "verbose",
            "alpha",
        }
        and not is_empty_value(value)
    }
    if isinstance(params.get("interp"), dict):
        params["interp"] = [params["interp"]]
    if measure == "spec":
        params["specmode"] = _specmode(params)
        if str(params.get("logtrials", "notset")).lower() == "notset":
            params["logtrials"] = "on" if params["specmode"] == "fft" else "off"
        if params.get("overlap") == 0:
            params.pop("overlap")
    if measure == "timef":
        if "ntimesout" in params:
            params["timesout"] = params.pop("ntimesout")
        params.setdefault("cycles", _ERSP_CYCLES)
        params["padratio"] = _padratio(params.get("padratio", _ERSP_PADRATIO))
        params.setdefault("freqscale", _ERSP_FREQSCALE)
        params.setdefault("baseline", 0)
        params.setdefault("timesout", 200)
        params["freqs"] = _ersp_freqs(
            params.get("freqs"),
            params["cycles"],
            params["padratio"],
            eeg["srate"],
            [eeg["xmin"] * 1000, eeg["xmax"] * 1000],
        ).tolist()
    if measure == "erpim":
        params.setdefault("smoothing", 10)
        params.setdefault("nlines", 10)
        params.setdefault("sortfield", "latency")
        params.setdefault("concatenate", "on")
    return json_safe(params)


def _signature(options, datasets):
    layout = [(eeg["trials"], eeg["pnts"], eeg["srate"], eeg.get("xmin", 0)) for eeg in datasets]
    return json.dumps(json_safe([layout, options]), sort_keys=True)


def _compatible(record, desired, eeg, measure, selection):
    if set(record.values) != set(selection):
        return False
    trials = record.params.get("trialindices", [])
    if len(trials) and not np.array_equal(trials, np.arange(1, int(eeg["trials"]) + 1)):
        return False
    actual = _effective_options(measure, record.params, eeg)
    if measure == "timef":
        if not np.array_equal(actual.pop("baseline"), desired["baseline"], equal_nan=True):
            return False
        return actual == {key: value for key, value in desired.items() if key != "baseline"}
    return actual == desired


def _memory_hit(study, components, selected, measures, signature, ids, savetrials):
    if components:
        groups = [_first_cluster(study["cluster"])]
        sets, comps = _pairs(selected)
        if not _has_component_pairs(groups[0], sets, comps):
            return False
    else:
        lookup = _cached_by_name(study["changrp"])
        groups = [lookup.get(label, {}) for label in selected[0]]
    for group in groups:
        if not measures_match_datasets(group, ids):
            return False
        for name in measures:
            if ("topodata" if name == "scalp" else name + "data") not in group:
                return False
            if group["measureinfo"].get("options", {}).get(name) != signature:
                return False
            if savetrials and _TRIAL_FIELDS.get(name) and name + "datatrials" not in group:
                return False
    return True


def _pairs(selected):
    return [i for i, keys in enumerate(selected, 1) for _ in keys], [key for keys in selected for key in keys]


def _channel_data(eeg, montage, labels, interp, removed):
    originals = channel_labels(eeg)
    lookup = {label.lower(): label for label in originals}
    requested = {label.lower() for label in labels}
    target = None
    if interp and not requested.issubset(lookup):
        target = []
        for loc in montage:
            key = loc["labels"].lower()
            if (
                key in requested
                and key not in lookup
                and any(
                    is_empty_value(loc.get(axis)) or not np.isfinite(np.asarray(loc[axis], dtype=float)).all()
                    for axis in ("X", "Y", "Z")
                )
            ):
                raise RuntimeError("Channel locations required for interpolation")
            if key in requested or key in lookup:
                target.append({**loc, "labels": lookup.get(key, loc["labels"])})
    if target is not None or removed:
        data = eeg_getdatact(eeg, rmcomps=removed or None, interp=target)
        if target is not None:
            originals = [loc["labels"] for loc in target]
    else:
        data = eeg_epoch_data(eeg)
    return {label.lower(): data[row] for row, label in enumerate(originals)}


def _channel_erp(data, times, params):
    return _remove_baseline(data, times, params.get("rmbase"))


def _compute_record(eeg, info, measure, keys, components, source, params, image_params, index, *, save_grid):
    values = {}
    axes = {}
    params = dict(params)
    if measure == "topo":
        maps = np.asarray(eeg.get("icawinv", []), dtype=float)
        if not maps.size:
            raise ValueError("scalp component precompute requires EEG.icawinv")
        if save_grid:
            locs = chanlocs_as_list(eeg["chanlocs"])
            locs = [locs[i] for i in component_channel_indices(eeg, len(locs))]
        for key in keys:
            if key > maps.shape[1]:
                raise ValueError("requested components exceed EEG.icawinv columns")
            if save_grid:
                _, grid, _, x, y = topoplot(maps[:, key - 1], locs, noplot="on", plotrad=0.55, intrad=0.55)
                values[key] = grid
                axes = {"x": y[:, 0], "y": x[:, 0]}
            else:
                values[key] = maps[:, key - 1]
        return Measure(values, axes, params, [])
    for key in keys:
        data = source[key - 1] if components else source[key.lower()]
        if measure == "erp":
            axes["times"] = eeg_times_ms(eeg)
            value = _channel_erp(data, axes["times"], params)
            if components:
                value = value * _component_scale(np.asarray(eeg.get("icawinv", [])), key - 1)
        elif measure == "spec":
            power, axes["freqs"] = _single_trial_spectra(data[None, ...], eeg, params)
            value = power[0]
        elif measure == "timef":
            result = _newtimef(data, eeg, params)
            value = result.tfdata
            axes = {"times": result.times, "freqs": result.freqs}
        else:
            value = data
            axes["times"] = image_params["times"]
            if image_params["sorted"]:
                params["events"] = image_params["sortvars"][index]
        values[key] = value
    count = next(iter(values.values())).shape[-1]
    rows = eeg.get("trialinfo", info.get("trialinfo"))
    if not isinstance(rows, list) or len(rows) != count:
        rows = _dataset_trialinfo(eeg, count)
    fields = {
        key: val
        for key, val in info.items()
        if key not in {"filepath", "filename", "comps", "trialinfo"} and not is_empty_value(val)
    }
    return Measure(values, axes, params, [{**row, **fields} for row in rows])


def _reduce(record, key, measure, index, eeg, savetrials):
    data = record.values[key]
    # std_readfile.m allocates double fieldData for multiple rows, but retains single for one.
    if len(record.values) > 1 and data.dtype in (np.float32, np.complex64):
        data = data.astype(complex if np.iscomplexobj(data) else float)
    params = record.params
    fields = {}
    if measure == "scalp":
        fields["topodata"] = np.asarray(eeg["icawinv"])[:, key - 1]
        if record.axes:
            fields["topogrid"] = data
        return fields
    if measure == "erp":
        average = np.nanmean(data, axis=-1)
        trials = data
    elif measure == "spec":
        average = _trial_average_db(data, params)
        trials = data
    elif measure == "erpim":
        events = params.get("events")
        image, order = _erpimage(
            data,
            index,
            {
                "times": record.axes["times"],
                "sortvars": {index: events},
                "smoothing": int(params.get("smoothing", 10)),
                "nlines": int(params.get("nlines", 10)),
            },
        )
        fields["erpimdata"] = image
        if events is not None:
            fields["erpimevents"] = order
        return fields
    elif measure == "itc":
        if data.dtype == np.complex64:
            itc = np.mean(data / np.maximum(np.abs(data), np.finfo(np.float32).tiny), axis=-1)
        else:
            itc = newtimefitc(data)
        average = np.abs(itc)
        if isinstance(key, int):
            fields["itcangle"] = np.angle(itc)
        trials = np.angle(data)
    else:
        power = (data * data.conj()).real
        fields["ersppower"] = np.mean(power, axis=-1)
        times = record.axes["times"]
        settings = _ersp_settings(params)
        baseline = settings["baseline"]
        corrected = newtimeftrialbaseln(
            np.abs(data) ** 2,
            times,
            baseline=baseline,
            trialbase=settings["trialbase"],
            basenorm=settings["basenorm"],
        )
        trials, _, base = newtimefbaseln(
            corrected, times, baseline=baseline, basenorm=settings["basenorm"], singletrials="on"
        )
        if settings["trialbase"] == "on":
            trials = corrected
        if needs_ersp_mean(settings):
            mean = np.nanmean(corrected, axis=-1)
            average = ersp_average(mean, times, settings)
            if isinstance(key, str):
                fields["erspmean"] = mean
        else:
            average = _power_to_db(np.nanmean(trials, axis=-1))
        if _ersp_scale(settings) == "log" and settings["trialbase"] == "off" and not _raw_power(settings):
            base = _power_to_db(base)
        fields["erspbase"] = np.asarray(base).reshape(1, -1)
    fields[measure + "data"] = average
    if savetrials:
        fields[measure + "datatrials"] = trials
        if measure in ("ersp", "itc"):
            fields[measure + "subjinds"] = np.arange(1, data.shape[-1] + 1)
    return fields


def _reduce_record(record, measures, index, eeg, savetrials):
    # Reduce both TIMEF measures before releasing this subject/session's complex trials.
    values = {
        key: {name: _reduce(record, key, name, index, eeg, savetrials) for name in measures} for key in record.values
    }
    return Measure(values, record.axes, record.params, record.trialinfo if savetrials else [], record.labels)


def _store_records(
    study, datasets, records, measures, components, design, savetrials, options, *, replace_images=False
):
    ids = dataset_identities(study)
    selected = [list(record.values) for record in records]
    signature = _signature(options, datasets)
    groups: list[dict[str, Any]]
    axis = _unique_preserving_order([key for keys in selected for key in keys])
    if components:
        sets, comps = _pairs(selected)
        parent = _current_measures(_first_cluster(study.get("cluster")), ids)
        if not _has_component_pairs(parent, sets, comps):
            parent = {key: value for key, value in parent.items() if key not in STUDY_DATA_FIELDS}
        groups = [{**parent, "name": parent.get("name", "ParentCluster"), "sets": [sets], "comps": comps}]
    else:
        cached = {name: _current_measures(entry, ids) for name, entry in _cached_by_name(study.get("changrp")).items()}
        if replace_images:
            # std_erpimage.m replaces the entire channel image file on recompute.
            for name in cached.keys() - set(axis):
                group = cached[name]
                for field in ERPIMAGE_FIELDS:
                    group.pop(field, None)
                info = group.get("measureinfo", {})
                if "computed" in info:
                    info["computed"] = [item for item in info["computed"] if item != "erpim"]
                for field in ("options", "file_rows"):
                    info.get(field, {}).pop("erpim", None)
        groups = []
        for key in axis:
            labels = channel_labels(datasets[0])
            groups.append(
                {
                    **cached.get(key, {}),
                    "name": key,
                    "channels": [key],
                    "sets": list(range(1, len(datasets) + 1)),
                    "inds": [labels.index(key) + 1 if key in labels else axis.index(key) + 1],
                }
            )
    for group in groups:
        keys = axis if components else [group["name"]]
        info = group.setdefault("measureinfo", {})
        info.update(
            kind="components" if components else "channels",
            design=design,
            datasets=list(range(1, len(records) + 1)),
            dataset_ids=ids,
            computed=_unique_preserving_order([*info.get("computed", []), *measures]),
        )
        info[info["kind"]] = keys
        if components and ("ersp" in measures or "itc" in measures):
            info["ica_groups"] = std_findsameica(datasets)[1]
        if "ersp" in measures:
            info["erspparams"] = _ersp_settings(records[0].params)
            group.pop("erspmean", None)
        for measure in measures:
            info.setdefault("options", {})[measure] = signature
            if measure in ("ersp", "itc"):
                info.setdefault("ntrials", {})[measure] = [eeg["trials"] for eeg in datasets]
            if not components:
                info.setdefault("file_rows", {})[measure] = len(records[0].labels)
            for field in _TRIAL_FIELDS.get(measure, ()):
                group.pop(field, None)
            for name, values in records[0].axes.items():
                for record in records[1:]:
                    _check_axis(values, record.axes[name], measure + " " + name)
                group[("topo" if measure == "scalp" else measure) + name] = values.tolist()
            cells = [[record.values.get(key, {}).get(measure, {}) for key in keys] for record in records]
            prototype = next(cell for row in cells for cell in row if cell)
            for field, example in prototype.items():
                if field == "erpimevents":
                    group[field] = [next(cell[field].tolist() for cell in row if cell) for row in cells]
                    continue
                missing = None if field in _TRIAL_FIELDS.get(measure, ()) else np.full(example.shape, np.nan).tolist()
                group[field] = [
                    [cell[field].tolist() if cell else missing for cell in row]
                    if components
                    else row[0][field].tolist()
                    for row in cells
                ]
            if measure == "erpim":
                group["erpimtrials"] = list(range(1, prototype["erpimdata"].shape[0] + 1))
                if "erpimevents" not in prototype:
                    group["erpimevents"] = []
            if savetrials and _TRIAL_FIELDS.get(measure):
                group[measure + "trialinfo"] = [record.trialinfo for record in records]
                if measure == "spec":
                    group["speclogtrials"] = _spec_logtrials(records[0].params)
                units = {
                    "erp": "baseline-corrected amplitude",
                    "spec": _spec_trial_unit(records[0].params),
                    "ersp": ersp_trial_unit(info.get("erspparams", {})),
                    "itc": "phase radians",
                }
                info.setdefault("trial_cache", {})[measure + "datatrials"] = units[measure]
            elif "trial_cache" in info:
                info["trial_cache"].pop(measure + "datatrials", None)
    if components:
        clusters = list(study["cluster"] or [{}])
        clusters[0] = groups[0]
        study["cluster"] = clusters
    else:
        merged = {
            name: group
            for name, group in cached.items()
            if "pacdata" in group or not group.keys().isdisjoint(STUDY_DATA_FIELDS)
        }
        merged.update({group["name"]: group for group in groups})
        # Loading one named channel first must not change subsequent 1-based selections.
        if records[0].labels:
            merged = {**{name: {"name": name, "channels": [name]} for name in records[0].labels}, **merged}
        study["changrp"] = list(merged.values())


def _channel_selection(datasets, chanorcomp, interp):
    dataset_labels = [channel_labels(eeg) for eeg in datasets]
    lookups = channel_row_lookups(dataset_labels)
    montages = []
    for eeg, ds_labels in zip(datasets, dataset_labels):
        locs = chanlocs_as_list(eeg.get("chanlocs")) if interp else []
        montages.append([{**(locs[i] if i < len(locs) else {}), "labels": label} for i, label in enumerate(ds_labels)])
    merged_locs, _ = eeg_mergelocs(*montages)
    labels = [str(loc["labels"]) for loc in merged_locs]
    selected = _channel_indices(chanorcomp, labels)
    missing: list[str] = []
    for channel_index in selected:
        label = labels[channel_index]
        missing_sets = [str(idx) for idx, lookup in enumerate(lookups, start=1) if label.lower() not in lookup]
        if missing_sets and not interp:
            noun = "dataset" if len(missing_sets) == 1 else "datasets"
            missing.append(f"{label} ({noun} {', '.join(missing_sets)})")
    if missing:
        raise ValueError(
            f"Channel(s) missing from STUDY datasets: {', '.join(missing)}. "
            "Run std_interp first or pass a channel list common to all datasets."
        )
    return merged_locs, [labels[i] for i in selected]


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
    if data.dtype == np.float32 and sortvar is None:
        # movav.m multiplies each single sample by its boxcar weight before the sum.
        image, order = movav(data * np.float32(1 / smoothing), xwidth=smoothing, xadv=advance, nonorm=True)
        return image.T, order
    result = compute_erpimage(data, sortvar, params["times"], smoothing, 1j * advance, plotted=False)
    return result.outdata.T, result.outvar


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
    return _power_to_db(np.asarray(np.nanmean(power, axis=-1), dtype=float))


def _power_to_db(power: np.ndarray) -> np.ndarray:
    return 10.0 * np.log10(np.maximum(power, np.finfo(float).tiny))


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


def _newtimef(data: np.ndarray, eeg: dict[str, Any], params: dict[str, Any]):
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
        **_ersp_settings(params),
    )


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
    # A partial update must not label an old, unrequested measure with the new dataset IDs.
    kept = {key: value for key, value in entry.items() if key not in STUDY_DATA_FIELDS}
    info = entry.get("measureinfo")
    if isinstance(info, dict):
        computed = [name for name in info.get("computed", []) if name not in MEASURE_NAMES]
        kept["measureinfo"] = {**info, "computed": computed}
    return kept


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


def _dataset_component_values(study: dict[str, Any], study_set: int, count: int) -> np.ndarray:
    info = (study.get("datasetinfo") or [{}])[study_set - 1]
    values = (
        numeric_vector(info.get("comps"), dtype=int)
        if isinstance(info, dict) and not is_empty_value(info.get("comps"))
        else np.asarray([])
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
    bids: bool,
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
    if bids:
        kwargs["bids"] = "on"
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


def restore_measure(study, datasets, measure, components, requested=None, *, savetrials=False, singletrials=False):
    """Fill a missing cache from verified files only. Never run a transform on a miss."""
    if not datasets or len(study["datasetinfo"]) != len(datasets):
        return None
    filetype = _filetype(measure)
    bids = study["etc"]["eegprep"].get("measure_bids")
    paths = measure_paths(study, filetype, components, bids=bids)
    if not any(path and path.is_file() for path, _ in paths):
        return None
    records = {}
    trials = {}
    for path, indices in paths:
        if path is None or not path.is_file():
            raise ValueError(f"Missing {measure} file for dataset {indices[0] + 1}. Run std_precomp again.")
        infos = [study["datasetinfo"][i] for i in indices]
        for i, info in zip(indices, infos, strict=True):
            if datasets[i]["filename"] != info["filename"] or datasets[i]["filepath"] != info["filepath"]:
                raise ValueError("STUDY and ALLEEG do not identify the same datasets")
        selection = requested
        if components:
            selection = numeric_vector(infos[0].get("comps"), dtype=int).tolist() or None
        try:
            loaded = read_measures(path, infos, [datasets[i] for i in indices], filetype, components, selection)
        except (KeyError, OSError, ValueError) as exc:
            raise ValueError(f"Cannot read {measure} from {path}: {exc}. Run std_precomp again.") from exc
        for i, record in zip(indices, loaded, strict=True):
            records[i] = _reduce_record(record, [measure], i, datasets[i], savetrials)
            if singletrials:
                trials[i] = record
        del record, loaded
    ordered = [records[i] for i in range(len(datasets))]
    if not components and any(record.values.keys() != ordered[0].values.keys() for record in ordered):
        raise ValueError("Channel measure files do not cover the same labels")
    options = [_effective_options(filetype, record.params, eeg) for record, eeg in zip(ordered, datasets, strict=True)]
    _store_records(study, datasets, ordered, [measure], components, study["currentdesign"], savetrials, options)
    return [trials[i] for i in range(len(datasets))] if singletrials else None


__all__ = ["std_precomp"]
