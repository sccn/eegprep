"""FieldTrip File-IO availability and internal recording import."""

from __future__ import annotations

import logging
from pathlib import Path
import struct
from typing import Any

import numpy as np
import scipy.io

from eegprep.extras import import_optional_dependency

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.miscfunc.value_parsing import is_empty_value
from eegprep.functions.popfunc._event_utils import events_as_list
from eegprep.functions.popfunc._file_io import eeg_from_data, mne_raw_to_eeg
from eegprep.functions.popfunc._pop_utils import parse_key_value_args, parse_numeric_sequence
from eegprep.functions.popfunc.pop_importdata import pop_importdata
from eegprep.functions.popfunc.pop_loadbv import pop_loadbv
from eegprep.functions.popfunc.pop_loadcnt import pop_loadcnt
from eegprep.functions.popfunc.pop_loadset import _is_hdf5_file, pop_loadset
from eegprep.functions.popfunc.pop_mffimport import pop_mffimport
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_readegi import pop_readegi
from eegprep.functions.sigprocfunc.loadeeg import _detect_format, loadeeg

logger = logging.getLogger(__name__)

# Fields that mark a .mat as a saved EEGLAB dataset rather than a raw data array.
_EEGLAB_STRUCT_MARKERS = frozenset({"nbchan", "srate", "pnts", "trials", "chanlocs", "setname", "xmin", "xmax"})
_POPUP_FORMATS = frozenset(
    {"eeglab", "brainvision", "biosig", "neuroscan-cnt", "neuroscan-eeg", "egi-mff", "matlab-array"}
)


def pop_fileio(*args: Any, **kwargs: Any) -> None:
    """Report the native alternatives to the MATLAB FieldTrip File-IO toolbox."""
    raise NotImplementedError(
        "FieldTrip File-IO is unavailable in EEGPrep. Use pop_loadbv or pop_loadbva for BrainVision, "
        "pop_loadcnt or pop_loadeeg for Neuroscan, pop_readegi or pop_mffimport for EGI, "
        "pop_loadset for EEGLAB, pop_biosig for EDF/BDF/GDF, pop_importdata for arrays, "
        "or pop_mneio for continuous recordings supported by MNE."
    )


def _read_recording(filename: str | Path, *args: Any, feature: str = "bids_exporter", **kwargs: Any) -> dict[str, Any]:
    path = Path(filename)
    suffix = path.suffix.lower()
    options = parse_key_value_args(args, kwargs, lowercase_keys=True, lowercase_kwargs=True)
    blockrange = options.pop("blockrange", None)
    channels = options.pop("channels", None)
    samples = options.pop("samples", None)
    trials = options.pop("trials", None)
    dataformat = str(options.pop("dataformat", "") or "")
    if suffix == '.eeg':
        for header_suffix in ('.vhdr', '.ahdr'):
            header = path.with_suffix(header_suffix)
            if header.is_file():
                path, suffix = header, header_suffix
                break
    if dataformat and dataformat not in _POPUP_FORMATS:
        options["dataformat"] = dataformat
    if dataformat in _POPUP_FORMATS:
        eeg, channels = _read_requested_format(dataformat, path, options, channels, blockrange, feature)
    elif suffix == ".set":
        eeg = pop_loadset(str(path))
    elif suffix == ".mat" and options.get("dataformat") != "matlab-array":
        if _mat_is_eeglab_dataset(path):
            logger.info("loading %s as an EEGLAB dataset", path)
            eeg = pop_loadset(str(path))
        else:
            logger.info("importing %s as a raw MATLAB data array", path)
            eeg = pop_importdata("data", str(path), "setname", path.stem, "dataformat", "matlab", **options)
    elif suffix in {".csv", ".txt", ".tsv", ".npy", ".npz"}:
        eeg = pop_importdata("data", str(path), "setname", path.stem, **options)
    elif suffix == ".cnt":
        if blockrange is not None:
            start, stop = _blockrange_values(blockrange)
            options["t1"] = start
            options["lddur"] = stop - start
        eeg = pop_loadcnt(path, **options)
    elif suffix == ".eeg":
        eeg = _read_neuroscan_epochs(path, **options)
    elif suffix == ".raw":
        eeg = pop_readegi(path, **options)
    elif suffix in {".vhdr", ".ahdr"}:
        srange = samples
        if blockrange is not None:
            start, stop = _blockrange_values(blockrange)
            metadata = pop_loadbv(path, metadata=True)
            srate = metadata["srate"]
            point_count = metadata["pnts"] * metadata["trials"]
            first = round(start * srate)
            last = min(round(stop * srate), point_count)
            if first >= last:
                raise ValueError("blockrange contains no samples. Choose a time range within the recording.")
            srange = [first + 1, last]
            if samples is not None:
                sample_first, sample_last = _inclusive_bounds(samples, "samples")
                if sample_last > last - first:
                    raise ValueError("samples exceed the blockrange. Choose sample indices within the time window.")
                srange = [first + sample_first, first + sample_last]
        eeg = pop_loadbv(path, srange=srange, chans=channels)
        channels = None
        samples = None
    elif suffix == ".mff":
        eeg = _read_mff(path, blockrange)
    else:
        reader = _reader_for_suffix(suffix, feature)
        raw = reader(str(path), preload=True, verbose=False)
        if blockrange is not None:
            _crop_raw_to_blockrange(raw, blockrange)
        eeg = mne_raw_to_eeg(raw, setname=path.stem, filename=str(path))
    return _select_imported_data(eeg, channels=channels, samples=samples, trials=trials)


def _read_requested_format(
    dataformat: str,
    path: Path,
    options: dict[str, Any],
    channels: Any,
    blockrange: Any,
    feature: str,
) -> tuple[dict[str, Any], Any]:
    if dataformat == "eeglab":
        return pop_loadset(str(path)), channels
    if dataformat == "matlab-array":
        return pop_importdata("data", str(path), "setname", path.stem, "dataformat", "matlab", **options), channels
    if dataformat == "brainvision":
        return pop_loadbv(path, chans=channels), None
    if dataformat == "neuroscan-cnt":
        if blockrange is not None:
            start, stop = _blockrange_values(blockrange)
            options["t1"] = start
            options["lddur"] = stop - start
        return pop_loadcnt(path, **options), channels
    if dataformat == "neuroscan-eeg":
        return _read_neuroscan_epochs(path, **options), channels
    if dataformat == "biosig":
        reader = _reader_for_suffix(
            path.suffix.lower() if path.suffix.lower() in {".edf", ".bdf", ".gdf"} else ".edf", feature
        )
        raw = reader(str(path), preload=True, verbose=False)
        return mne_raw_to_eeg(raw, setname=path.stem, filename=str(path)), channels
    if dataformat == "egi-mff":
        return _read_mff(path, blockrange), channels
    raise ValueError(
        f"dataformat {dataformat!r} is not a File-IO format. "
        "Choose auto, eeglab, brainvision, biosig, neuroscan-cnt, neuroscan-eeg, egi-mff, or matlab-array "
        "in the data-format popup, then import again."
    )


def _read_mff(path: Path, blockrange: Any) -> dict[str, Any]:
    eeg = pop_mffimport(path)
    if blockrange is None:
        return eeg
    start, stop = _blockrange_values(blockrange)
    if eeg["trials"] > 1:
        eeg = _join_epochs(eeg)
    srate = eeg["srate"]
    first = round(start * srate)
    last = min(round(stop * srate), eeg["pnts"])
    if first >= last:
        raise ValueError("blockrange contains no samples. Choose a time range within the recording.")
    return pop_select(eeg, gui=False, point=[first + 1, last])


def _join_epochs(EEG: dict[str, Any]) -> dict[str, Any]:
    out = EEG.copy()
    data = np.asarray(EEG["data"])
    nbchan, old_pnts, trials = data.shape
    joined = data.transpose(0, 2, 1).reshape(nbchan, -1)
    pnts = int(joined.shape[1])
    srate = float(EEG["srate"])
    events = [
        {key: value for key, value in event.items() if key != "epoch"} for event in events_as_list(EEG.get("event"))
    ]
    # eeg_epoch2continuous.m places joins at i * pnts - 0.5, one sample early.
    # Place them at i * pnts + 0.5 to match the cut position used by eeg_eegrej.
    for index in range(1, trials):
        events.append({"type": "boundary", "latency": index * old_pnts + 0.5, "duration": 0.0})
    events.sort(key=lambda event: float(event["latency"]))
    out["data"] = joined
    out["trials"] = 1
    out["pnts"] = pnts
    out["xmin"] = 0.0
    out["xmax"] = (pnts - 1) / srate
    out["times"] = np.arange(pnts) / srate * 1000.0
    out["epoch"] = []
    out["event"] = events
    return eeg_checkset(out, "eventconsistency")


def _mat_is_eeglab_dataset(path: Path) -> bool:
    """Return True when a .mat file holds an EEGLAB dataset rather than a raw data array.

    A dataset is recognized by an ``EEG`` struct variable or by top-level EEGLAB marker
    fields (a .set saved with ``-struct``). MAT v7.3 files are HDF5 and always EEGLAB sets.
    """
    if _is_hdf5_file(path):
        return True
    names = {name for name, _shape, _cls in scipy.io.whosmat(str(path))}
    return "EEG" in names or bool(names & _EEGLAB_STRUCT_MARKERS)


def _reader_for_suffix(suffix: str, feature: str):
    mne = import_optional_dependency("mne", feature=feature)
    if suffix == ".edf":
        return mne.io.read_raw_edf
    if suffix == ".bdf":
        return mne.io.read_raw_bdf
    if suffix == ".gdf":
        return mne.io.read_raw_gdf
    if suffix == ".cnt":
        return mne.io.read_raw_cnt
    raise ValueError(f"Unsupported File-IO import format: {suffix or '<none>'}")


def _crop_raw_to_blockrange(raw: Any, blockrange: Any) -> None:
    start, stop = _blockrange_values(blockrange)
    recording_stop = raw.n_times / float(raw.info["sfreq"])
    if start >= recording_stop:
        raise ValueError("blockrange starts after the end of the recording")
    raw.crop(tmin=start, tmax=min(stop, recording_stop), include_tmax=False)


def _blockrange_values(blockrange: Any) -> tuple[float, float]:
    values = np.asarray(blockrange, dtype=float).reshape(-1)
    if values.size != 2 or not np.all(np.isfinite(values)):
        raise ValueError("blockrange must contain two finite times in seconds")
    start, stop = (float(value) for value in values)
    if start < 0 or stop <= start:
        raise ValueError("blockrange must satisfy 0 <= start < stop")
    return start, stop


def _select_imported_data(EEG: dict[str, Any], *, channels: Any, samples: Any, trials: Any) -> dict[str, Any]:
    options: dict[str, Any] = {}
    if channels is not None:
        selected = parse_numeric_sequence(channels, dtype=int)
        if not selected or any(index < 1 for index in selected):
            raise ValueError("channels must contain positive 1-based indices")
        options["channel"] = [index - 1 for index in selected]
    if samples is not None:
        bounds = _inclusive_bounds(samples, "samples")
        if EEG["trials"] > 1:
            EEG = _crop_imported_epochs(EEG, *bounds)
        else:
            options["point"] = bounds
    if trials is not None:
        start, stop = _inclusive_bounds(trials, "trials")
        options["trial"] = list(range(start, stop + 1))
    if not options and samples is None:
        return EEG
    return pop_select(EEG, gui=False, **options)


def _crop_imported_epochs(EEG: dict[str, Any], start: int, stop: int) -> dict[str, Any]:
    """Import both endpoints, including the final sample that pop_select excludes."""
    if stop > EEG["pnts"]:
        raise ValueError(
            f"samples exceed the epoch length of {EEG['pnts']} points. Choose sample indices from 1 to {EEG['pnts']}."
        )
    out = EEG.copy()
    out["data"] = EEG["data"][:, start - 1 : stop, :]
    if not is_empty_value(EEG.get("icaact")):
        out["icaact"] = EEG["icaact"][:, start - 1 : stop, :]
    out["pnts"] = stop - start + 1
    out["xmin"] = EEG["xmin"] + (start - 1) / EEG["srate"]
    out["xmax"] = EEG["xmin"] + (stop - 1) / EEG["srate"]
    out["event"] = []
    for event in events_as_list(EEG.get("event")):
        if "epoch" not in event or "latency" not in event:
            continue
        trial = int(event["epoch"]) - 1
        point = event["latency"] - trial * EEG["pnts"]
        if start <= point < stop + 1:
            event["latency"] = point - start + 1 + trial * out["pnts"]
            out["event"].append(event)
    out["epoch"] = [{k: v for k, v in ep.items() if not k.startswith("event")} for ep in EEG["epoch"]]
    return out


def _inclusive_bounds(value: Any, name: str) -> list[int]:
    bounds = parse_numeric_sequence(value, dtype=int)
    if len(bounds) != 2 or bounds[0] < 1 or bounds[1] < bounds[0]:
        raise ValueError(f"{name} must be a positive 1-based [start, stop] range")
    return bounds


def _read_neuroscan_epochs(path: Path, *, format="auto"):
    signal, accepts, types, reaction_times, responses, labels, points, trials, rate, xmin, _ = loadeeg(
        path,
        format=format,
    )
    if not trials:
        raise ValueError(f"{path} has no complete Neuroscan sweeps. Restore an intact .EEG file.")
    data = signal.reshape(len(labels), trials, points).transpose(0, 2, 1).astype(np.float32)
    eeg = eeg_from_data(
        data,
        nbchan=len(labels),
        srate=rate,
        xmin=round(xmin * rate) / rate,
        setname=path.stem,
        filename=path.name,
        filepath=str(path.parent),
        chanlocs=[{"labels": label} for label in labels],
    )
    events = []
    with path.open('rb') as stream:
        data_format = _detect_format(stream) if format == "auto" else format
        sample_size = 4 if data_format == "int32" else 2
        for trial in range(trials):
            stream.seek(900 + 75 * len(labels) + trial * (13 + points * len(labels) * sample_size) + 3)
            correct = struct.unpack('<H', stream.read(2))[0]
            values = (types[trial], accepts[trial], correct, responses[trial], reaction_times[trial])
            for kind, value in zip(("trial", "accept", "correct", "response", "rt"), values):
                events.append(
                    {
                        "type": kind,
                        "value": float(value),
                        "latency": trial * points + 1,
                        "duration": points,
                        "epoch": trial + 1,
                        "offset": round(xmin * rate),
                        "urevent": len(events),
                    }
                )
    eeg['event'] = events
    eeg['urevent'] = [{key: value for key, value in event.items() if key != 'urevent'} for event in events]
    return eeg_checkset(eeg)
