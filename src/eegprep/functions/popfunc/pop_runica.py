"""EEGLAB-style pop wrapper for ICA decomposition."""

from __future__ import annotations

import copy
import logging
import re
from pathlib import Path
from typing import Any, NoReturn

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import _refresh_icaact
from eegprep.functions.adminfunc.eeg_options import apply_option_single
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.functions.popfunc._ica_utils import flatten_ica_data, scale_ica_to_rms_microvolt
from eegprep.functions.popfunc._pop_utils import format_history_value, is_empty_value, is_on, parse_key_value_args
from eegprep.functions.popfunc.eeg_amica import eeg_amica
from eegprep.functions.popfunc.eeg_decodechan import eeg_decodechan
from eegprep.functions.popfunc.eeg_pamica import eeg_pamica
from eegprep.functions.popfunc.eeg_picard import eeg_picard
from eegprep.functions.popfunc.eeg_runica import _pca_option_key, apply_runica_data_rank, eeg_runica
from eegprep.functions.sigprocfunc.jader import jader
from eegprep.functions.sigprocfunc.sobi import sobi


_ALGORITHMS = (
    ("runica", "Extended Infomax (runica.m; default)", "'extended', 1"),
    ("runica", "Robust Extended Infomax (runica.m; slow)", "'extended', 1, 'lrate', 1e-5, 'maxsteps', 2000"),
    ("runamica15", "AMICA (slowest; best)", "'maxiter', 2000"),
    ("picard", "Infomax picard.m", "'maxiter', 500, 'mode', 'standard'"),
    ("picard", "FastICA picard.m (fastest)", "'maxiter', 500"),
    ("sobi", "SOBI (sobi.m function)", ""),
    ("jader", "Jade (jader.m function)", ""),
)
logger = logging.getLogger(__name__)


def pop_runica(
    EEG,
    *args,
    icatype: str = "runica",
    options: Any = None,
    reorder: str | bool = "on",
    chanind: Any = None,
    gui: bool | None = None,
    renderer: Any | None = None,
    return_com: bool = False,
    **kwargs,
):
    """Run ICA decomposition with EEGLAB ``pop_runica`` calling semantics.

    When ``icatype`` is ``runica`` and ``pca`` is omitted, a data rank below
    the selected channel count is passed as ``pca`` and recorded in the history
    command. An explicit ``pca`` value is left unchanged.

    SOBI and Jade options are positional counts. EEGLAB accepts ``{'p', 100}``
    because ``sobi.m`` ignores ``n`` and reads ``p`` as the lag count. EEGPrep
    rejects that named form in text, lists, and tuples. Pass ``{32 100}`` or
    ``p=100``.
    """
    selectamica = _selectamica_mode(args)
    parsed = _parse_runica_args(args, kwargs)
    has_programmatic_options = bool(parsed)
    icatype = _normalise_icatype(parsed.pop("icatype", icatype))
    has_programmatic_options = has_programmatic_options or icatype != "runica"
    options = parsed.pop("options", options)
    reorder = parsed.pop("reorder", reorder)
    chanind = parsed.pop("chanind", chanind)
    dataset = parsed.pop("dataset", None)
    concatenate = parsed.pop("concatenate", "off")
    concatcond = parsed.pop("concatcond", "off")

    if selectamica is not None:
        gui = True
    elif gui is None:
        gui = options is None and not has_programmatic_options and chanind is None and dataset is None
    if gui:
        gui_result = pop_runica_gui_options(EEG, renderer=renderer, selectamica=selectamica)
        if gui_result is None:
            return (EEG, "") if return_com else EEG
        icatype = gui_result["icatype"]
        options = gui_result["options"]
        reorder = gui_result["reorder"]
        chanind = gui_result["chanind"]
        dataset = gui_result["dataset"]
        concatenate = gui_result["concatenate"]
        concatcond = gui_result["concatcond"]

    ica_options = _normalise_ica_options(icatype, options, parsed)
    if isinstance(EEG, list):
        output, history_options = _runica_on_datasets(
            EEG,
            dataset=dataset,
            icatype=icatype,
            options=ica_options,
            reorder=reorder,
            chanind=chanind,
            concatenate=concatenate,
            concatcond=concatcond,
        )
        command = _history_command(
            icatype,
            history_options,
            reorder,
            chanind,
            dataset=dataset,
            concatenate=concatenate,
            concatcond=concatcond,
            channel_count=_channel_count(EEG),
        )
        return (output, command) if return_com else output

    output, ica_options = _runica_on_dataset(EEG, icatype, ica_options, reorder=reorder, chanind=chanind)
    command = _history_command(icatype, ica_options, reorder, chanind, channel_count=_channel_count(EEG))
    return (output, command) if return_com else output


def pop_runica_dialog_spec(EEG) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_runica``."""
    dataset_count = len(EEG) if isinstance(EEG, list) else 1
    first_eeg = EEG[0] if isinstance(EEG, list) else EEG
    chanlocs = _as_list(first_eeg.get("chanlocs", []))
    labels = _channel_field_values(chanlocs, "labels")
    types = _channel_field_values(chanlocs, "type", unique=True)
    algorithm_labels = "|".join(description for _name, description, _options in _ALGORITHMS)
    controls = [
        ControlSpec("text", "ICA algorithm to use (click to select)\n"),
        ControlSpec(
            "listbox",
            algorithm_labels,
            tag="icatype",
            value=1,
            callback=CallbackSpec(
                "set_algorithm_options",
                params={"target": "params", "options": tuple(item[2] for item in _ALGORITHMS)},
            ),
        ),
        ControlSpec("text", "Commandline options (See help messages)"),
        ControlSpec("edit", tag="params", value=_ALGORITHMS[0][2]),
        ControlSpec(
            "checkbox", "Reorder components by variance (if that's not already the case)", tag="reorder", value=True
        ),
        ControlSpec("text", "Use only channel type(s) or indices"),
        ControlSpec("edit", tag="chantype", value=""),
        ControlSpec(
            "pushbutton",
            "... types",
            tag="type_button",
            callback=CallbackSpec(
                "select_channels",
                params={
                    "button": "type_button",
                    "target": "chantype",
                    "channels": types,
                    "no_channels_message": "No channel types are defined for this dataset.",
                },
                matlab_callback="pop_chansel({tmpchanlocs.type}, 'withindex', 'off')",
            ),
        ),
        ControlSpec(
            "pushbutton",
            "... channels",
            tag="chan_button",
            enabled=bool(labels),
            callback=CallbackSpec(
                "select_channels",
                params={"button": "chan_button", "target": "chantype", "channels": labels},
                matlab_callback="pop_chansel({tmpchanlocs.labels}, 'withindex', 'on')",
            ),
        ),
    ]
    geometry = [(2, 1.5), (2, 1.5), (1,), (2, 1, 1, 1)]
    geomvert = [3, 1, 1, 1]
    if dataset_count > 1:
        dataset_values = list(range(1, dataset_count + 1))
        controls.extend(
            [
                ControlSpec("text", "Datasets to use for ICA decomposition"),
                ControlSpec("listbox", "|".join(_dataset_labels(EEG)), tag="dataset", value=dataset_values),
            ]
        )
        controls.extend(
            [
                ControlSpec("text", "Concatenate all datasets (check=yes; uncheck=run ICA on each dataset)?"),
                ControlSpec("checkbox", tag="concatenate", value=False),
                ControlSpec("text", "Concatenate datasets for the same subject and session (check=yes)?"),
                ControlSpec("checkbox", tag="concatcond", value=True),
            ]
        )
        geometry.extend([(2, 1.5), (2, 0.2), (2, 0.2)])
        geomvert.extend([2, 1, 1])
    return DialogSpec(
        title="Run ICA decomposition -- pop_runica()",
        function_name="pop_runica",
        eeglab_source="functions/popfunc/pop_runica.m",
        geometry=tuple(geometry),
        geomvert=tuple(geomvert),
        layout="supergui",
        help_text="pophelp('pop_runica')",
        controls=tuple(controls),
    )


def _run_gui(EEG, renderer=None, initial_values=None):
    spec = pop_runica_dialog_spec(EEG)
    result = inputgui(spec, initial_values=initial_values, renderer=renderer)
    if result is None:
        return None
    algorithm_index = int(result.get("icatype", 1)) - 1
    algorithm_index = max(0, min(algorithm_index, len(_ALGORITHMS) - 1))
    chan_text = str(result.get("chantype", "") or "").strip()
    return {
        "icatype": _ALGORITHMS[algorithm_index][0],
        "options": _parse_algorithm_options(_ALGORITHMS[algorithm_index][0], str(result.get("params", "") or "")),
        "reorder": "on" if result.get("reorder") else "off",
        "chanind": _parse_channel_text(chan_text) if chan_text else None,
        "dataset": result.get("dataset"),
        "concatenate": "on" if result.get("concatenate") else "off",
        "concatcond": "on" if result.get("concatcond") else "off",
    }


def pop_runica_gui_options(EEG, *, renderer=None, selectamica: str | None = None) -> dict[str, Any] | None:
    """Collect ``pop_runica`` GUI options without running the ICA backend."""
    gui_result = _run_gui(EEG, renderer=renderer, initial_values=_selectamica_initial_values(selectamica))
    if gui_result is None:
        return None
    if gui_result["icatype"] == "runica":
        options = dict(gui_result["options"])
        options.setdefault("interrupt", "on")
        gui_result["options"] = options
    return gui_result


def _runica_on_dataset(EEG, icatype, options, *, reorder, chanind):
    logger.info("Attempting to convert data matrix to double precision...")
    prepared = _prepare_ica_dataset(EEG)
    chanind = _resolve_chanind(prepared, chanind)
    if chanind is None:
        options = _options_for_ica_backend(prepared, icatype, options)
        return _finalize_ica_dataset(_run_ica_backend(prepared, icatype, options, reorder=reorder), prepared), options

    subset = copy.deepcopy(prepared)
    subset["data"] = np.asarray(subset["data"])[chanind, ...]
    subset["nbchan"] = len(chanind)
    chanlocs = _as_list(subset.get("chanlocs", []))
    if chanlocs:
        subset["chanlocs"] = [chanlocs[index] for index in chanind]
    options = _options_for_ica_backend(subset, icatype, options)
    subset = _run_ica_backend(subset, icatype, options, reorder=reorder)
    output = copy.deepcopy(prepared)
    output["icasphere"] = subset["icasphere"]
    output["icaweights"] = subset["icaweights"]
    output["icawinv"] = subset["icawinv"]
    output["icaact"] = subset["icaact"]
    output["icachansind"] = np.asarray(chanind)
    # pop_runica.m:655 ends with eeg_checkset, which rounds every channel.
    apply_option_single(output)
    return _finalize_ica_dataset(output, prepared), options


def _options_for_ica_backend(EEG, icatype, options):
    if icatype != "runica":
        return options
    return apply_runica_data_rank(EEG["data"], options, pca_requested=_pca_option_key(options) is not None)


def _runica_on_datasets(EEG, *, dataset, icatype, options, reorder, chanind, concatenate, concatcond):
    output = list(EEG)
    indices = _dataset_indices(output, dataset)
    selected = [output[index] for index in indices]
    logger.info("NOW RUNNING ALL DECOMPOSITIONS")
    history_options = options
    if is_on(concatcond):
        logger.info("Concatenating datasets by subject and session.")
        updated = _runica_by_subject_session(selected, icatype, options, reorder=reorder, chanind=chanind)
    elif is_on(concatenate):
        logger.info("Concatenating datasets...")
        updated, history_options = _runica_concatenated(selected, icatype, options, reorder=reorder, chanind=chanind)
    else:
        updated = []
        for offset, item in enumerate(selected, start=1):
            logger.info("Processing group dataset %s of %s.", offset, len(selected))
            item_output, _item_options = _runica_on_dataset(
                item, icatype, dict(options), reorder=reorder, chanind=chanind
            )
            updated.append(item_output)
    for index, item in zip(indices, updated):
        output[index] = item
    return output, history_options


def _runica_concatenated(datasets, icatype, options, *, reorder, chanind):
    merged = copy.deepcopy(datasets[0])
    arrays = [_flatten_dataset_data(item) for item in datasets]
    nbchan = arrays[0].shape[0]
    if any(array.shape[0] != nbchan for array in arrays):
        raise ValueError("Cannot concatenate datasets with different channel counts")
    merged["data"] = np.concatenate(arrays, axis=1)
    merged["nbchan"] = nbchan
    merged["pnts"] = merged["data"].shape[1]
    merged["trials"] = 1
    merged["event"] = []
    merged["urevent"] = []
    merged, used_options = _runica_on_dataset(merged, icatype, dict(options), reorder=reorder, chanind=chanind)
    return [_copy_ica_fields(item, merged) for item in datasets], used_options


def _runica_by_subject_session(datasets, icatype, options, *, reorder, chanind):
    groups: dict[tuple[str, Any], list[int]] = {}
    for index, eeg in enumerate(datasets):
        groups.setdefault(_subject_session_key(eeg), []).append(index)
    output = list(datasets)
    for indices in groups.values():
        logger.info("Found %s dataset(s) for one subject/session group.", len(indices))
        updated, _used_options = _runica_concatenated(
            [datasets[index] for index in indices], icatype, options, reorder=reorder, chanind=chanind
        )
        for index, item in zip(indices, updated):
            output[index] = item
    return output


def _subject_session_key(EEG):
    subject = EEG.get("subject")
    session = EEG.get("session")
    return (_metadata_group_value(subject, text=True), _metadata_group_value(session))


def _metadata_group_value(value, *, text=False):
    if is_empty_value(value):
        return ""
    if isinstance(value, np.ndarray):
        value = value.item() if value.size == 1 else tuple(value.ravel().tolist())
    elif isinstance(value, list):
        value = tuple(value)
    return str(value) if text else value


def _flatten_dataset_data(EEG):
    return flatten_ica_data(EEG["data"])


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, dict):
        return [value]
    return list(value)


def _channel_field_values(chanlocs, field, *, unique=False):
    values = []
    seen = set()
    for chan in chanlocs:
        if not isinstance(chan, dict):
            continue
        text = _channel_field_text(chan.get(field, ""))
        if not text:
            continue
        if unique:
            if text in seen:
                continue
            seen.add(text)
        values.append(text)
    return tuple(values)


def _channel_field_text(value):
    if value is None:
        return ""
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        flattened = value.reshape(-1)
        if flattened.size == 1:
            return _channel_field_text(flattened[0])
        if value.dtype.kind in {"S", "U"}:
            return "".join(str(item) for item in flattened).strip()
        return str(value.tolist()).strip()
    if isinstance(value, (list, tuple)):
        if not value:
            return ""
        if len(value) == 1:
            return _channel_field_text(value[0])
        parts = []
        for item in value:
            text = _channel_field_text(item)
            if text:
                parts.append(text)
        return " ".join(parts).strip()
    return str(value).strip()


def _copy_ica_fields(EEG, source):
    output = _prepare_ica_dataset(EEG)
    for key in ["icaweights", "icasphere", "icawinv"]:
        output[key] = copy.deepcopy(source[key])
    output["icachansind"] = copy.deepcopy(source.get("icachansind", np.arange(int(output.get("nbchan", 0)))))
    _sync_chaninfo(output)
    # pop_runica.m:653 ends with eeg_checkset, which rounds the data and computes the activations.
    apply_option_single(output)
    _refresh_icaact(output)
    return output


def _prepare_ica_dataset(EEG):
    output = copy.deepcopy(EEG)
    _save_old_ica(output)
    for key in ["icaweights", "icasphere", "icawinv", "icaact"]:
        output[key] = np.array([])
    if isinstance(output.get("etc"), dict):
        output["etc"].pop("ic_classification", None)
    return output


def _save_old_ica(EEG):
    weights = np.asarray(EEG.get("icaweights", []))
    sphere = np.asarray(EEG.get("icasphere", []))
    if not weights.size or not sphere.size:
        return
    logger.info("Saving old ICA decomposition.")
    etc = EEG.setdefault("etc", {})
    if not isinstance(etc, dict):
        return
    etc.setdefault("oldicaweights", []).insert(0, copy.deepcopy(EEG.get("icaweights")))
    etc.setdefault("oldicasphere", []).insert(0, copy.deepcopy(EEG.get("icasphere")))
    etc.setdefault("oldicachansind", []).insert(0, copy.deepcopy(EEG.get("icachansind", [])))


def _finalize_ica_dataset(output, prepared):
    prepared_etc = prepared.get("etc")
    if isinstance(prepared_etc, dict):
        output_etc = output.setdefault("etc", {})
        if isinstance(output_etc, dict):
            for key in ["oldicaweights", "oldicasphere", "oldicachansind"]:
                if key in prepared_etc and key not in output_etc:
                    output_etc[key] = copy.deepcopy(prepared_etc[key])
            output_etc.pop("ic_classification", None)
    _sync_chaninfo(output)
    return output


def _sync_chaninfo(EEG):
    # pop_runica.m ends with eeg_checkset.m:1171, which copies the ICA channels into chaninfo.
    (chaninfo,) = struct_records(EEG.get("chaninfo")) or [{}]
    EEG["chaninfo"] = {**chaninfo, "icachansind": np.array(EEG.get("icachansind", []), dtype=int)}


def _run_ica_backend(EEG, icatype, options, *, reorder):
    if icatype == "runica":
        return eeg_runica(EEG, sortcomps=reorder, **options)
    if icatype == "picard":
        return eeg_picard(
            EEG,
            sortcomps=reorder,
            feature="pop_runica",
            **_picard_options(options, channel_count=int(EEG.get("nbchan", 0) or 0)),
        )
    if icatype == "runamica15":
        return eeg_amica(EEG, sortcomps=reorder, **_amica_options(options))
    if icatype == "pamica":
        return eeg_pamica(EEG, sortcomps=reorder, **_pamica_options(options))
    if icatype == "sobi":
        data = _flatten_dataset_data(EEG)
        mixing = sobi(data, n=_optional_count(options.get("n"), data.shape[0]), p=_optional_count(options.get("p")))
        return _dataset_from_ica(EEG, np.linalg.pinv(mixing), reorder=reorder)
    if icatype == "jader":
        data = _flatten_dataset_data(EEG)
        weights = jader(data, m=_optional_count(options.get("m")))
        return _dataset_from_ica(EEG, weights, reorder=reorder)
    raise NotImplementedError(
        "EEGPrep pop_runica supports runica, picard, runamica15/amica, pamica, sobi, and jader. "
        f"The '{icatype}' ICA algorithm is not ported yet."
    )


def _optional_count(value, default=None):
    if value is None or value == "":
        return default
    return int(value)


def _dataset_from_ica(EEG, weights, *, reorder):
    output = copy.deepcopy(EEG)
    unmixing = np.asarray(weights, dtype=float)
    data = _flatten_dataset_data(output)
    sphere = np.eye(unmixing.shape[1])
    if is_on(reorder):
        mixing = np.linalg.pinv(unmixing @ sphere)
        activations = unmixing @ sphere @ data
        variance = np.sum(mixing**2, axis=0) * np.sum(activations.T**2, axis=0)
        variance /= data.shape[0] * data.shape[1] - 1
        unmixing = unmixing[np.argsort(variance)[::-1]]
    output["icaweights"] = unmixing
    output["icasphere"] = sphere
    output["icawinv"] = np.linalg.pinv(unmixing @ sphere)
    output["icaact"] = np.array([])
    output["icachansind"] = np.arange(data.shape[0])
    return scale_ica_to_rms_microvolt(output)


def _picard_options(options, *, channel_count):
    mapped = {}
    for key, value in options.items():
        lower_key = str(key).lower()
        if lower_key == "maxiter":
            mapped["max_iter"] = value
        elif lower_key == "pca":
            component_count = int(value)
            if component_count < 0:
                component_count += channel_count
            if component_count < 1 or component_count > channel_count:
                raise ValueError(f"Picard PCA dimension must be within 1..{channel_count}")
            mapped["n_components"] = component_count
        elif lower_key == "seed":
            mapped["random_state"] = int(value)
        elif lower_key == "mode":
            if str(value).lower() == "standard":
                mapped["ortho"] = False
            elif str(value).lower() in {"ortho", "picardo"}:
                mapped["ortho"] = True
            else:
                raise ValueError("Picard mode must be 'standard' or 'ortho'")
        else:
            mapped[lower_key] = value
    return mapped


def _amica_options(options):
    mapped = {}
    for key, value in options.items():
        lower_key = str(key).lower()
        mapped["max_iter" if lower_key == "maxiter" else lower_key] = value
    return mapped


_PAMICA_OPTION_NAMES = {
    "maxiter": "max_iter",
    "num_models": "n_models",
    "num_mix_comps": "n_mix",
    "max_decs": "maxdecs",
    "min_grad_norm": "min_nd",
}


def _pamica_options(options):
    return {_PAMICA_OPTION_NAMES.get(str(key).lower(), str(key).lower()): value for key, value in options.items()}


def _dataset_indices(EEG, dataset):
    if dataset is None:
        return list(range(len(EEG)))
    values = np.asarray(dataset).tolist() if isinstance(dataset, np.ndarray) else dataset
    if isinstance(values, (int, np.integer)):
        values = [int(values)]
    if not values:
        raise ValueError("dataset must contain at least one index")
    indices = [int(value) - 1 for value in values]
    if any(index < 0 or index >= len(EEG) for index in indices):
        raise ValueError("dataset indices must be 1-based and within the ALLEEG list")
    return indices


def _resolve_chanind(EEG, chanind):
    if chanind is None:
        return None
    if isinstance(chanind, str):
        if chanind == "":
            return None
        chanind = _parse_channel_text(chanind)
    if isinstance(chanind, np.ndarray):
        chanind = chanind.tolist()
    values = list(chanind)
    if not values:
        return None
    if all(isinstance(value, str) and not _is_int_text(value) for value in values):
        indices, _labels = eeg_decodechan(EEG, values, "labels", True)
        if len(indices) != len(values):
            indices, _labels = eeg_decodechan(EEG, values, "type", True)
        return list(indices)
    indices = [int(value) - 1 for value in values]
    if any(index < 0 or index >= int(EEG.get("nbchan", 0)) for index in indices):
        raise ValueError("chanind values must be 1-based and within EEG.nbchan")
    return indices


def _parse_runica_args(args, kwargs):
    if _selectamica_mode(args) is not None:
        return {}
    if args and len(args) % 2:
        return parse_key_value_args(("icatype", *args), kwargs, lowercase_kwargs=True)
    return parse_key_value_args(args, kwargs, lowercase_kwargs=True)


def _selectamica_mode(args):
    if not args:
        return None
    first = str(args[0]).lower()
    return first if first in {"selectamica", "selectamicaloc"} else None


def _selectamica_initial_values(mode):
    if mode is None:
        return None
    params = f"'outdir', {format_history_value(str(Path.cwd() / 'amicaout'))}"
    if mode == "selectamicaloc":
        params = f"{params}, 'qsub', 'off'"
    return {"icatype": _algorithm_index("runamica15"), "params": params}


def _algorithm_index(icatype):
    for index, (name, _description, _options) in enumerate(_ALGORITHMS, start=1):
        if name == icatype:
            return index
    raise ValueError(f"Unsupported ICA algorithm: {icatype}")


def _normalise_icatype(icatype):
    value = str(icatype).lower()
    if value == "amica":
        return "runamica15"
    if value == "jade":
        return "jader"
    return value


def _normalise_ica_options(icatype, options, extra):
    parsed = dict(extra)
    if options is None:
        defaults = _default_options(icatype)
        defaults.update(parsed)
        return defaults
    if isinstance(options, dict):
        parsed.update(options)
        return parsed
    if isinstance(options, str):
        if icatype in {"sobi", "jader"}:
            parsed.update(_parse_count_text(icatype, options))
        else:
            parsed.update(_parse_option_text(options))
        return parsed
    if isinstance(options, (list, tuple)):
        if icatype in {"sobi", "jader"}:
            parsed.update(_counts_from_sequence(icatype, options))
        else:
            parsed.update(_pairs_to_dict(options))
        return parsed
    raise TypeError("options must be a string, dict, list, tuple, or None")


def _default_options(icatype):
    if icatype == "runica":
        return {"extended": 1}
    if icatype == "picard":
        return {"maxiter": 500, "mode": "standard"}
    if icatype == "runamica15":
        return {"maxiter": 2000}
    return {}


def _parse_algorithm_options(icatype, text):
    if icatype in {"sobi", "jader"}:
        return _parse_count_text(icatype, text)
    return _parse_option_text(text)


def _parse_count_text(icatype, text):
    tokens = [part for part in re.split(r"[\s,]+", str(text).strip()) if part]
    if not tokens:
        return {}
    numbers = []
    for token in tokens:
        number = _positional_count(token)
        if number is None:
            _reject_named_counts(icatype, str(text).strip())
        numbers.append(number)
    return _counts_from_sequence(icatype, numbers)


def _positional_count(token):
    cleaned = token.strip().strip("'\"")
    if _is_int_text(cleaned):
        return int(cleaned)
    try:
        value = float(cleaned)
    except ValueError:
        return None
    if value.is_integer():
        return int(value)
    return None


def _reject_named_counts(icatype, shown) -> NoReturn:
    example = "{32 100} or p=100" if icatype == "sobi" else "{32} or m=32"
    raise ValueError(
        f"pop_runica: {icatype} options must be positional counts such as {example}. "
        f"Use that form instead of {shown!r}."
    )


def _counts_from_sequence(icatype, values):
    try:
        numbers = [int(value) for value in values]
    except (TypeError, ValueError):
        _reject_named_counts(icatype, values)
    if icatype == "jader":
        return {"m": numbers[0]} if numbers else {}
    if not numbers:
        return {}
    mapped = {"n": numbers[0]}
    if len(numbers) > 1:
        mapped["p"] = numbers[1]
    return mapped


def _parse_option_text(text):
    text = text.strip()
    if not text:
        return {}
    tokens = re.findall(r"'([^']*)'|\"([^\"]*)\"|([^,\s]+)", text)
    return _pairs_to_dict([_parse_scalar(next(part for part in token if part)) for token in tokens])


def _pairs_to_dict(values):
    if len(values) % 2:
        raise ValueError("ICA options must be key/value pairs")
    return {str(values[index]).lower(): values[index + 1] for index in range(0, len(values), 2)}


def _parse_channel_text(text):
    return [_parse_scalar(value) for value in re.split(r"[\s,]+", text.strip().strip("[]")) if value]


def _parse_scalar(value):
    value = str(value).strip()
    if _is_int_text(value):
        return int(value)
    try:
        return float(value)
    except ValueError:
        return value


def _is_int_text(value):
    return bool(re.fullmatch(r"[+-]?\d+", str(value).strip()))


def _dataset_labels(ALLEEG):
    labels = []
    for index, eeg in enumerate(ALLEEG, start=1):
        setname = str(eeg.get("setname") or f"Dataset {index}")
        labels.append(f"{index}: {setname}")
    return tuple(labels)


def _channel_count(EEG):
    dataset = EEG[0] if isinstance(EEG, list) and EEG else EEG
    if not isinstance(dataset, dict):
        return 0
    data = np.asarray(dataset.get("data", []))
    if data.ndim >= 1 and data.shape:
        return int(data.shape[0])
    return int(dataset.get("nbchan", 0) or 0)


def _positional_counts(icatype, options, channel_count):
    if icatype == "jader":
        value = options.get("m")
        return [] if value in (None, "") else [int(value)]
    source_count = options.get("n")
    lags = options.get("p")
    if source_count in (None, "") and lags in (None, ""):
        return []
    if source_count in (None, ""):
        if not channel_count:
            return []
        source_count = channel_count
    counts = [int(source_count)]
    if lags not in (None, ""):
        counts.append(int(lags))
    return counts


def _history_command(
    icatype,
    options,
    reorder,
    chanind,
    *,
    dataset=None,
    concatenate="off",
    concatcond="off",
    channel_count=None,
):
    parts = ["'icatype'", _runica_history_value(str(icatype).lower())]
    if dataset is not None:
        parts.extend(["'dataset'", _runica_history_value(dataset)])
    name = str(icatype).lower()
    if name in {"sobi", "jader"}:
        counts = _positional_counts(name, options, channel_count)
        if counts:
            parts.extend(["'options'", "{" + " ".join(str(value) for value in counts) + "}"])
    else:
        for key, value in options.items():
            parts.extend([_runica_history_value(key), _runica_history_value(value)])
    if str(reorder).lower() != "on":
        parts.extend(["'reorder'", _runica_history_value(reorder)])
    if chanind is not None:
        parts.extend(["'chanind'", _runica_history_value(chanind)])
    if is_on(concatenate):
        parts.extend(["'concatenate'", "'on'"])
    if is_on(concatcond):
        parts.extend(["'concatcond'", "'on'"])
    return f"EEG = pop_runica(EEG, {', '.join(parts)});"


def _runica_history_value(value):
    return format_history_value(value, cell_for_sequence=None)
