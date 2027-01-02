"""EEG data rejection functions."""

import logging
from typing import List, Dict, Optional, Tuple
import numpy as np
from copy import deepcopy
from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.storage import mapped_output_like
from eegprep.functions.miscfunc.event_utils import boundary_event_indices
from eegprep.functions.miscfunc.event_utils import is_boundary_event as _is_boundary_event
from eegprep.functions.popfunc._event_utils import event_field_names
from eegprep.functions.popfunc.eeg_boundarytype import eeg_boundarytype
from ..miscfunc.linspace import linspace
from ..miscfunc.misc import round_mat


logger = logging.getLogger(__name__)


def _events_as_dicts(events):
    """Return event records as dicts.

    A structured array is one record per element, in C order. An empty array is
    an empty list. Any other value raises instead of being discarded.
    """
    if events is None:
        return []
    if isinstance(events, dict):
        return [dict(events)]
    if isinstance(events, np.ndarray):
        if events.size == 0:
            return []
        if events.dtype.names:
            return [{name: record[name] for name in events.dtype.names} for record in events.reshape(-1)]
        records = list(events.reshape(-1))
    elif isinstance(events, (list, tuple)):
        records = list(events)
    else:
        raise TypeError("EEG.event must be a list of event dicts or a structured array")
    converted = []
    for record in records:
        if isinstance(record, dict):
            converted.append(dict(record))
            continue
        if isinstance(record, np.void) and record.dtype.names:
            converted.append({name: record[name] for name in record.dtype.names})
            continue
        raise TypeError("EEG.event must be a list of event dicts or a structured array")
    return converted


def _eegrej(
    indata, regions, timelength, events: Optional[List[Dict]] = None
) -> Tuple[np.ndarray, float, List[Dict], np.ndarray]:
    """Remove [beg end] sample ranges (1-based, inclusive) from continuous data and update events.

    Parameters
    ----------
    indata : array-like
        2D array shaped (channels, frames)
    regions : array-like
        Shape (n_regions, 2), 1-based [beg end] per row
    timelength : float
        Total duration of the original data in seconds
    events : list of dict, optional
        List of dicts with at least key 'latency'; optional keys include 'type' and 'duration'.
        If None or empty, boundary events will still be inserted based on regions.

    Returns
    -------
    outdata : ndarray
        Data with columns removed
    newt : float
        New total time in seconds
    events_out : list of dict
        Updated events list of dictionaries (with inserted boundaries)
    boundevents : ndarray
        Boundary latencies (float, 1-based, with +0.5 convention)
    """
    x = np.asarray(indata)
    if x.ndim != 2:
        raise ValueError("indata must be 2D (channels, frames)")
    n = x.shape[1]

    raw_regions = np.asarray(regions, dtype=float)
    if raw_regions.size == 0:
        # nothing to remove; still ensure events sorted and valid
        events_out = [] if events is None else [dict(ev) for ev in events]
        if events_out and all("latency" in ev for ev in events_out):
            events_out.sort(key=lambda ev: ev.get("latency", float("inf")))
        boundevents = np.array([], dtype=float)
        return x, float(timelength), events_out, boundevents

    if raw_regions.ndim != 2 or raw_regions.shape[1] != 2:
        raise ValueError("regions must be of shape (n_regions, 2)")

    # Round half away from zero, clamp to [1, n], sort each row then sort rows.
    rounded_regions = np.clip(np.asarray(round_mat(raw_regions), dtype=int), 1, n)
    r = np.sort(rounded_regions, axis=1)
    r = r[np.lexsort((r[:, 1], r[:, 0]))]

    # Enforce non-overlap by shifting starts forward (like MATLAB)
    for i in range(1, r.shape[0]):
        if r[i - 1, 1] >= r[i, 0]:
            r[i, 0] = r[i - 1, 1] + 1
    r = r[r[:, 0] <= r[:, 1]]
    if r.size == 0:
        events_out = [] if events is None else [dict(ev) for ev in events]
        if events_out and all("latency" in ev for ev in events_out):
            events_out.sort(key=lambda ev: ev.get("latency", float("inf")))
        boundevents = np.array([], dtype=float)
        return x, float(timelength), events_out, boundevents

    # Build reject mask (convert 1-based to 0-based slices)
    # MATLAB: reject(beg:end) = 1  (includes both beg and end, 1-based)
    # Python: reject[beg-1:end] = True  (includes beg-1 to end-1, since end is exclusive in Python slicing)
    # To match MATLAB's inclusive end, we need reject[beg-1:end] where end is inclusive
    reject = np.zeros(n, dtype=bool)
    for beg, end in r:
        reject[beg - 1 : end] = True  # This matches MATLAB reject(beg:end) when end is already the inclusive end

    ori_events: List[Dict] = [] if events is None else [dict(ev) for ev in events]
    events_out: List[Dict] = [dict(ev) for ev in ori_events]

    # Recompute event latencies and remove events inside regions.
    if events_out and all("latency" in ev for ev in events_out):
        ori_lat = np.array([float(ev.get("latency", float("nan"))) for ev in events_out], dtype=float)
        lat = ori_lat.copy()
        # eeg_eegrej.m (27c1af4c, lines 113-119) tests both sets of bounds
        # before shifting overlaps, which can leave gaps at fractional latencies.
        rejected = np.zeros(ori_lat.size, dtype=bool)
        for bounds in (raw_regions, rounded_regions):
            for beg, end in bounds:
                rejected |= (ori_lat >= beg) & (ori_lat <= end)

        nested = np.zeros(ori_lat.size, dtype=bool)
        for beg, end in r:
            span = int(end - beg + 1)
            lat[ori_lat > beg] -= span
            nested |= (ori_lat > beg) & (ori_lat < end)

        for i, ev in enumerate(events_out):
            ev["latency"] = float(lat[i])

        # eeg_insertbound.m chooses the boundary type before removing findnested's indices.
        kept = [i for i, ev in enumerate(events_out) if not rejected[i] or _is_boundary_event(ev)]
        bound_type = eeg_boundarytype([events_out[i] for i in kept])
        events_out = [events_out[i] for i in kept if not nested[i]]
    else:
        bound_type = eeg_boundarytype(events_out)

    # Boundary latencies: start-1, then subtract cumulative prior durations, then +0.5
    base_durations = (r[:, 1] - r[:, 0] + 1).astype(int)

    # Find nested boundary events inside regions and accumulate their durations.
    durations = base_durations.astype(float).copy()
    if ori_events and all("latency" in ev for ev in ori_events):
        ori_lat = np.array([float(ev.get("latency", float("nan"))) for ev in ori_events], dtype=float)
        for i_region, (beg, end) in enumerate(r):
            inside_mask = (ori_lat > beg) & (ori_lat < end)
            extra = 0.0
            for i_ev, m in enumerate(inside_mask):
                if m and _is_boundary_event(ori_events[i_ev]):
                    extra += float(ori_events[i_ev].get("duration", 0.0) or 0.0)
            durations[i_region] += extra

    # Compute boundevents considering prior removals.
    # Use base_durations (raw region widths) for latency subtraction, matching
    # MATLAB eeg_insertbound which uses lengths = regions(:,2)-regions(:,1)+1.
    # The durations array (which includes nested boundary durations) is only
    # used for the .duration field of each inserted boundary event.
    boundevents = r[:, 0].astype(float) - 1.0
    if len(base_durations) > 1:
        cums = np.concatenate([[0.0], np.cumsum(base_durations[:-1].astype(float))])
        boundevents = boundevents - cums
    boundevents = boundevents + 0.5
    boundevents = boundevents[boundevents >= 0]

    # Excise samples
    newx = x[:, ~reject]
    newn = int(newx.shape[1])

    newt = float(timelength) * (newn / float(n))

    # Remove boundary events that would fall exactly after the last sample + 0.5
    boundevents = boundevents[boundevents < (newn + 1)]

    if boundevents.size:
        rounded = round_mat(boundevents, 12)
        merged_be: List[float] = []
        merged_du: List[float] = []
        for i, be in enumerate(rounded):
            if not merged_be:
                merged_be.append(be)
                merged_du.append(float(durations[i]))
            else:
                if be == merged_be[-1]:
                    merged_du[-1] += float(durations[i])
                else:
                    merged_be.append(be)
                    merged_du.append(float(durations[i]))
        boundevents = np.asarray(merged_be, dtype=float)
        durations = np.asarray(merged_du, dtype=float)
    else:
        durations = np.asarray([], dtype=float)

    # Insert boundary events (always, even if no original events)
    if True:
        for i in range(len(boundevents)):
            be = float(boundevents[i])
            if be > 0 and be < (newn + 1):
                events_out.append(
                    {
                        "type": bound_type,
                        "latency": be,
                        "duration": float(
                            durations[i]
                            if i < len(durations)
                            else (base_durations[i] if i < len(base_durations) else 0.0)
                        ),
                    }
                )

    filtered: List[Dict] = []
    for ev in events_out:
        latv = float(ev.get("latency", float("inf")))
        if latv <= (newn + 1):
            filtered.append(ev)
    events_out = filtered

    events_out.sort(key=lambda ev: ev.get("latency", float("inf")))

    # Handle contiguous boundary events with same latency: merge durations
    if events_out:
        merged_events: List[Dict] = []
        for ev in events_out:
            if (
                merged_events
                and _is_boundary_event(ev)
                and _is_boundary_event(merged_events[-1])
                and float(ev.get("latency", 0.0)) == float(merged_events[-1].get("latency", 0.0))
            ):
                prev_dur = float(merged_events[-1].get("duration", 0.0) or 0.0)
                cur_dur = float(ev.get("duration", 0.0) or 0.0)
                merged_events[-1]["duration"] = prev_dur + cur_dur
            else:
                merged_events.append(ev)
        events_out = merged_events

    return newx, newt, events_out, boundevents


def eeg_eegrej(EEG, regions, *, return_regions: bool = False):
    """Reject EEG data segments specified by regions.

    Parameters
    ----------
    EEG : dict
        EEG data structure
    regions : array-like
        Regions to reject, shape (n_regions, 2) or wider eegplot rows.
        Columns 3 and 4 of a wider row are the sample bounds.
    return_regions : bool
        Also return the reduced two-column bounds that were removed.

    Returns
    -------
    EEG : dict
        Updated EEG data structure with rejected segments removed.
        With ``return_regions``, a tuple of that dataset and the reduced bounds.
    """
    source_data = EEG.get("data")
    EEG = deepcopy(EEG)
    if regions is None or len(regions) == 0:
        reduced = np.zeros((0, 2), dtype=float)
        return (EEG, reduced) if return_regions else EEG

    # Sort, then merge fractional bounds the way combineregions does. Rounding
    # happens in _eegrej, after overlaps have been collapsed.
    regions = _reduced_regions(regions)

    # Use original events; backend will handle pruning, shifting, and boundary insertion
    events = _events_as_dicts(EEG.get("event", []))

    xdur = float(EEG["xmax"] - EEG["xmin"])
    data_out, xmax_rel, event2, boundevents = _eegrej(EEG["data"], regions, xdur, events)

    # finalize core fields
    EEG["data"] = mapped_output_like(source_data, data_out)
    EEG["pnts"] = int(data_out.shape[1])
    EEG["xmax"] = float(EEG["xmin"] + xmax_rel)
    if EEG["pnts"] == 0:
        # eeg_checkset: xmax = (pnts-1)/srate + xmin, which is xmin - 1/srate.
        EEG["xmax"] = float(EEG["xmin"]) - 1.0 / float(EEG["srate"])
    EEG['times'] = linspace(EEG['xmin'] * 1000, EEG['xmax'] * 1000, EEG['pnts'])

    # Use backend-generated events list (boundary insertion already done by _eegrej)
    EEG["event"] = _events_as_dicts(event2)
    EEG["event"].sort(key=lambda e: e.get("latency", float("inf")))

    # A MATLAB struct array keeps its fields in order after the last original event is removed.
    fields = event_field_names(events + EEG["event"], include_urevent=True)
    EEG["event"] = [
        {field: ev.get(field, np.array([])) for field in fields} if _is_boundary_event(ev) else ev
        for ev in EEG["event"]
    ]

    # eeg_checkset.m:440-449 removes events with latency > pnts*trials+1
    # before lines 821-826 replace a stale trials value. A stored 0 would
    # drop every event past sample 1. Set trials from the data shape first.
    # eeg_eegrej.m:144 then runs that check, which also snaps xmax.
    # Lines 145-147 drop the event that is now past the last kept sample.
    data = EEG["data"]
    EEG["trials"] = int(data.shape[2]) if np.ndim(data) == 3 else 1
    eeg_checkset(EEG, "eventconsistency")
    EEG["event"] = _events_as_dicts(EEG.get("event"))
    if len(EEG["event"]) > 1 and EEG["event"][-1].get("latency", 0) - 0.5 > EEG["pnts"] and EEG.get("trials", 1) == 1:
        EEG["event"].pop()
    return (EEG, regions) if return_regions else EEG


def _reduced_regions(regions):
    regions = np.asarray(regions, dtype=float)
    if regions.ndim == 1:
        regions = regions.reshape(1, -1)
    if regions.shape[1] > 2:
        regions = regions[np.argsort(regions[:, 2], kind="mergesort")]
    else:
        regions = regions[np.argsort(regions[:, 0], kind="mergesort")]
    if regions.shape[1] > 2:
        regions = regions[:, 2:4]
    return _combine_regions(regions)


def _combine_regions(regs):
    """Merge regions with EEGLAB combineregions (cumsum of starts and ends).

    A shared endpoint merges because the stable sort keeps the +1 start before
    the -1 end. A one-sample gap stays two regions.
    """
    regs = np.asarray(regs, dtype=float)
    if regs.size == 0:
        return regs.reshape(0, 2)
    regs = np.sort(regs, axis=1)
    regs = regs[np.argsort(regs[:, 0], kind="mergesort")]
    values = np.concatenate([regs[:, 0], regs[:, 1]])
    signs = np.concatenate([np.ones(regs.shape[0]), -np.ones(regs.shape[0])])
    order = np.argsort(values, kind="mergesort")
    values = values[order]
    boundary = np.cumsum(signs[order])
    merged = []
    index = 0
    n_bounds = values.size
    while index != n_bounds:
        start = values[index]
        offset = int(np.argmin(np.abs(boundary[index:])))
        merged.append([start, values[index + offset]])
        index = index + offset + 1
    newregs = np.asarray(merged, dtype=float)
    if newregs.shape[0] != regs.shape[0]:
        logger.warning("Overlapping regions detected and fixed in eeg_eegrej")
    return newregs


def _find_boundary_event_indices(events):
    return np.asarray(boundary_event_indices(events), dtype=int)


def _insert_boundaries(events, old_pnts, regions):
    # Build kept segments in 1-based indices
    kept = []
    cursor = 1
    for beg, end in regions:
        if cursor <= beg - 1:
            kept.append([cursor, beg - 1])
        cursor = end + 1
    if cursor <= old_pnts:
        kept.append([cursor, old_pnts])

    out = [dict(ev) for ev in events]
    run_len = 0
    for i in range(len(kept) - 1):
        seg_len = kept[i][1] - kept[i][0] + 1
        run_len += seg_len
        rem_beg, rem_end = regions[i]
        rem_len = int(rem_end - rem_beg + 1)
        out.append(
            {
                "type": "boundary",
                "latency": float(run_len + 1),
                "duration": float(rem_len),
            }
        )
    return out
