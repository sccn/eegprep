"""Import an EGI Simple Binary RAW file into an EEG dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import ControlSpec, DialogSpec
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset, strict_mode
from eegprep.functions.popfunc._file_io import eeg_from_data
from eegprep.functions.popfunc._pop_utils import format_history_value, parse_numeric_sequence
from eegprep.functions.popfunc.pop_chanevent import pop_chanevent
from eegprep.functions.sigprocfunc.readegi import readegi
from eegprep.functions.sigprocfunc.readegihdr import readegihdr
from eegprep.functions.sigprocfunc.readegilocs import readegilocs


def pop_readegi(
    filename: str | Path,
    datachunks: int | Sequence[int] | np.ndarray | None = None,
    forceversion: int | None = None,
    fileloc: str | Path | None = "auto",
    *,
    return_com: bool = False,
    gui: bool = False,
    renderer: Any = None,
) -> dict[str, Any] | tuple[dict[str, Any], str]:
    """Import an EGI Simple Binary file.

    ``datachunks`` uses EEGLAB-facing 1-based frame or segment numbers. EGI
    integer A/D values are converted to microvolts by :func:`readegi`, event
    channels become dataset events, and segmented recordings are returned as
    channel-by-point-by-trial arrays. An ``epoc`` event with no ``tim0`` event
    is stored as ``boundary``. When both codes are present, the sample count
    divides evenly into one more trial than there are ``epoc`` events, and each
    ``epoc`` latency is the last sample of one of those trials, the pauses
    become the trial boundaries and the ``epoc`` events are removed.
    """
    if forceversion is not None and np.size(forceversion) == 0:
        forceversion = None
    path = Path(filename)
    if gui:
        head = readegihdr(path, forceversion)
        if head["segments"]:
            montage_options = _montage_options(head["nchan"])
            result = inputgui(pop_readegi_dialog_spec(head["segments"], montage_options), renderer=renderer)
            if result is None:
                return ({}, "") if return_com else {}
            datachunks = parse_numeric_sequence(result["datachunks"], dtype=int) or None
            fileloc = montage_options[int(result["fileloc"]) - 1] or None
    header, trial_data, event_data, categories = readegi(path, datachunks, forceversion)
    command = _history_command(path, datachunks, forceversion, fileloc)
    eeg = _egi_to_eeg(
        header,
        trial_data,
        event_data,
        categories,
        filename=path,
        fileloc=fileloc,
        comments=f"Original file: {path}",
    )
    eeg["history"] = command
    return (eeg, command) if return_com else eeg


def _egi_to_eeg(
    header: dict[str, Any],
    trial_data: np.ndarray,
    event_data: np.ndarray,
    categories: np.ndarray,
    *,
    filename: Path,
    fileloc: str | Path | None,
    comments: str,
) -> dict[str, Any]:
    signal_channels = int(header["nchan"])
    channel_locations = [{"labels": f"E{index}"} for index in range(1, signal_channels + 1)]
    eeg = eeg_from_data(
        trial_data,
        nbchan=signal_channels,
        srate=float(header["samp_rate"]),
        setname="EGI file",
        comments=comments,
        filename=filename.name,
        filepath=str(filename.parent),
        chanlocs=channel_locations,
    )

    eeg = _import_event_channels(eeg, event_data, list(header["eventcode"]))
    if _has_empty_reference(eeg["data"]):
        eeg["data"] = np.asarray(eeg["data"][:-1, :])
        eeg["nbchan"] = int(eeg["data"].shape[0])
        eeg["chanlocs"] = np.asarray(eeg["chanlocs"][:-1], dtype=object)

    split_epochs = False
    if not header["segmented"]:
        split_epochs = _split_continuous_epochs(eeg)
    if not split_epochs:
        _rename_epoc_pauses(eeg)
        points, trials = _dataset_dimensions(header, int(np.asarray(eeg["data"]).shape[1]))
        eeg["pnts"] = points
        eeg["trials"] = trials
        eeg["xmax"] = (points - 1) / float(header["samp_rate"]) if points else 0.0
        eeg["times"] = np.arange(points, dtype=float) / float(header["samp_rate"]) * 1000.0
        if trials > 1:
            flat = np.asarray(eeg["data"])
            eeg["data"] = flat.reshape(flat.shape[0], trials, points).transpose(0, 2, 1)
    _apply_segment_categories(eeg, header, categories)
    _rebuild_urevents(eeg)
    with strict_mode(False):
        eeg = eeg_checkset(eeg, "eventconsistency")
    if fileloc:
        eeg = readegilocs(eeg, None if str(fileloc).lower() == "auto" else str(fileloc))
    eeg["saved"] = "no"
    return eeg


def _import_event_channels(eeg: dict[str, Any], event_data: np.ndarray, event_codes: list[str]) -> dict[str, Any]:
    """Import EGI event channels with EEGLAB's ``pop_chanevent`` call.

    Channels are scanned from last to first on the concatenated 2-D recording.
    Each call keeps existing events, names the event from the channel code, and
    deletes the channel. A leading edge is the sample before the new level.
    """
    if event_data.shape[0] == 0 or event_data.size == 0:
        return eeg
    for index in range(event_data.shape[0] - 1, -1, -1):
        data = np.asarray(eeg["data"])
        eeg["data"] = np.vstack((data, event_data[index]))
        eeg["nbchan"] = int(eeg["data"].shape[0])
        eeg = pop_chanevent(
            eeg,
            int(eeg["nbchan"]),
            "edge",
            "leading",
            "delevent",
            "off",
            "typename",
            event_codes[index],
            "nbtype",
            1,
            "delchan",
            "on",
        )
    return eeg


def _event_name(event: dict[str, Any]) -> str:
    return str(event.get("type", "")).strip().lower()


def _event_dicts(eeg: dict[str, Any]) -> list[dict[str, Any]]:
    events = eeg.get("event", [])
    if events is None:
        return []
    return [dict(event) for event in events]


def _rename_epoc_pauses(eeg: dict[str, Any]) -> None:
    """Store every ``epoc`` event as ``boundary`` when ``tim0`` is absent."""
    events = _event_dicts(eeg)
    if any(_event_name(event) == "tim0" for event in events):
        return
    if not any(_event_name(event) == "epoc" for event in events):
        return
    for event in events:
        if _event_name(event) == "epoc":
            event["type"] = "boundary"
    eeg["event"] = np.asarray(events, dtype=object)


def _epoc_latencies_mark_boundaries(events: list[dict[str, Any]], points: int, epoc_count: int) -> bool:
    """Return whether each ``epoc`` latency is the last sample of epoch ``k``.

    Epoch ``k`` ends at latency ``k * points`` for ``k = 1 .. epoc_count``.
    """
    latencies = []
    for event in events:
        if _event_name(event) != "epoc":
            continue
        latency = float(event["latency"])
        if not latency.is_integer():
            return False
        latencies.append(int(latency))
    return set(latencies) == {points * index for index in range(1, epoc_count + 1)}


def _split_continuous_epochs(eeg: dict[str, Any]) -> bool:
    """Reshape a continuous ``epoc`` plus ``tim0`` recording into equal trials.

    The trial count is the number of ``epoc`` events plus one. Returns False
    unless every ``epoc`` latency is ``k * pnts`` for a distinct ``k`` from 1
    through that count. The ``epoc`` events are removed after the split.
    """
    events = _event_dicts(eeg)
    epoc_count = sum(_event_name(event) == "epoc" for event in events)
    if epoc_count == 0 or not any(_event_name(event) == "tim0" for event in events):
        return False
    data = np.asarray(eeg["data"])
    epoch_count = epoc_count + 1
    if data.ndim != 2 or data.shape[1] % epoch_count:
        return False
    points = data.shape[1] // epoch_count
    if not _epoc_latencies_mark_boundaries(events, points, epoc_count):
        return False
    eeg["data"] = data.reshape(data.shape[0], epoch_count, points).transpose(0, 2, 1)
    eeg["pnts"] = points
    eeg["trials"] = epoch_count
    srate = float(eeg["srate"])
    eeg["xmax"] = (points - 1) / srate if points else 0.0
    eeg["times"] = np.arange(points, dtype=float) / srate * 1000.0
    kept = []
    for event in events:
        if _event_name(event) == "epoc":
            continue
        event["epoch"] = 1 + int((float(event["latency"]) - 1) // points)
        kept.append(event)
    eeg["event"] = np.asarray(kept, dtype=object)
    return True


def _dataset_dimensions(header: dict[str, Any], loaded_samples: int) -> tuple[int, int]:
    if not header["segmented"]:
        return loaded_samples, 1
    points = int(header["segsamps"])
    if points <= 0 or loaded_samples % points:
        raise ValueError("Segmented EGI data do not contain complete equal-length trials")
    return points, loaded_samples // points


def _has_empty_reference(data: np.ndarray) -> bool:
    values = np.asarray(data)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        return False
    return bool(np.all(values[-1] == 0))


def _apply_segment_categories(
    eeg: dict[str, Any],
    header: dict[str, Any],
    categories: np.ndarray,
) -> None:
    if eeg["trials"] <= 1 or categories.size == 0:
        return
    events = [dict(event) for event in eeg.get("event", [])]
    if not events:
        events = [
            {
                "epoch": trial + 1,
                "type": "TLE",
                "latency": 1 + trial * int(eeg["pnts"]),
            }
            for trial in range(int(eeg["trials"]))
        ]
    else:
        points = int(eeg["pnts"])
        for event in events:
            event.setdefault("epoch", 1 + int((float(event["latency"]) - 1) // points))
    names = list(header["catname"])
    for event in events:
        epoch = int(event.get("epoch", 0))
        if not 1 <= epoch <= categories.size:
            continue
        category_index = int(categories[epoch - 1])
        if 1 <= category_index <= len(names):
            event["category"] = names[category_index - 1]
    eeg["event"] = np.asarray(events, dtype=object)


def _rebuild_urevents(eeg: dict[str, Any]) -> None:
    events = [dict(event) for event in eeg.get("event", [])]
    urevents = []
    for index, event in enumerate(events):
        urevent = dict(event)
        urevent.pop("urevent", None)
        event["urevent"] = index
        urevents.append(urevent)
    eeg["event"] = np.asarray(events, dtype=object)
    eeg["urevent"] = np.asarray(urevents, dtype=object)


def _history_command(
    filename: Path,
    datachunks: int | Sequence[int] | np.ndarray | None,
    forceversion: int | None,
    fileloc: str | Path | None,
) -> str:
    arguments = [format_history_value(filename)]
    if datachunks is not None or forceversion is not None or fileloc != "auto":
        arguments.append(format_history_value([] if datachunks is None else datachunks))
    if forceversion is not None or fileloc != "auto":
        arguments.append(format_history_value(forceversion, none_as_empty=True))
    if fileloc != "auto":
        arguments.append(format_history_value(fileloc, none_as_empty=True))
    return f"EEG = pop_readegi({', '.join(arguments)});"


__all__ = ["pop_readegi"]


def _montage_options(channels: int) -> tuple[str, ...]:
    montages = ("GSN-HydroCel-32.sfp", "GSN65v2_0.sfp", "GSN129.sfp", "GSN-HydroCel-257.sfp")
    for index, count in enumerate((32, 64, 128, 256)):
        if channels in (count, count + 1):
            return montages[index:] + montages[:index]
    return ("",)


def pop_readegi_dialog_spec(segments: int, montages: tuple[str, ...]) -> DialogSpec:
    """Select frames and an electrode montage for a segmented EGI RAW recording."""
    return DialogSpec(
        title="Import EGI file -- pop_readegi()",
        function_name="pop_readegi",
        eeglab_source="functions/popfunc/pop_readegi.m",
        layout="supergui",
        geometry=((2, 1), (2, 1), (1,), (1,)),
        geomvert=(1, 1, 1.5, 3),
        controls=(
            ControlSpec("text", f"Segment/frame number (default: 1:{segments})"),
            ControlSpec("edit", tag="datachunks"),
            ControlSpec("text", "Channel location file"),
            ControlSpec("popupmenu", "|".join(montages) or "None", tag="fileloc", value=1),
            ControlSpec("spacer"),
            ControlSpec(
                "text",
                "Note: Choosing the correct electrode location file for your data is critical.\n"
                "Note that in some cases none of the channel location files listed will correspond\n"
                "to your montage as EGI has different versions of caps and is creating new ones\n"
                "constantly. Remember to check your montage in the channel editor after importing.\n"
                "The listed channel location files are included with EEGPrep.",
            ),
        ),
    )
