import copy
import logging
import math
import re
from typing import Any

import numpy as np

from eegprep.functions.adminfunc.eeg_checkset import eeg_checkset
from eegprep.functions.adminfunc.storage import mapped_output_like
from eegprep.functions.miscfunc.misc import finite_pinv
from eegprep.functions.guifunc.inputgui import inputgui
from eegprep.functions.guifunc.spec import CallbackSpec, ControlSpec, DialogSpec
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.popfunc._event_utils import events_as_list
from eegprep.functions.popfunc._pop_utils import (
    format_history_value,
    parse_key_value_args,
    parse_text_tokens,
)
from eegprep.functions.popfunc.eeg_lat2point import eeg_lat2point
from eegprep.functions.popfunc.eeg_point2lat import eeg_point2lat
from eegprep.functions.popfunc.eeg_decodechan import eeg_decodechan
from eegprep.functions.popfunc.eeg_eegrej import eeg_eegrej


logger = logging.getLogger(__name__)


def _matlab_round(value: float) -> int:
    """Round half away from zero, matching MATLAB ``round``."""
    return math.floor(value + 0.5) if value >= 0 else math.ceil(value - 0.5)


def _reject_disjoint_time(mat: np.ndarray, xmin: float, xmax: float) -> None:
    """Refuse a time window that does not overlap the data.

    EEGLAB clips such a window and continues. EEGPrep leaves the caller's
    dataset unchanged and names the range that fits.
    """
    if mat.size == 0:
        return
    for t0, t1 in mat:
        lo, hi = (float(t0), float(t1)) if t0 <= t1 else (float(t1), float(t0))
        if hi < xmin or lo > xmax:
            raise ValueError(
                f"pop_select: time range [{lo:g} {hi:g}] s does not overlap the data "
                f"[{xmin:g} {xmax:g}] s. Enter a range inside that interval. The dataset was not changed."
            )


def _reject_disjoint_point(mat: np.ndarray, pnts: int) -> None:
    """Refuse a point window that does not overlap the data."""
    if mat.size == 0:
        return
    for p0, p1 in mat:
        lo, hi = (float(p0), float(p1)) if p0 <= p1 else (float(p1), float(p0))
        if pnts < 1 or hi < 1 or lo > pnts:
            raise ValueError(
                f"pop_select: point range [{lo:g} {hi:g}] does not overlap the data "
                f"[1 {pnts}]. Enter a range inside that interval. The dataset was not changed."
            )


def _drop_removal_ranges_after_end(mat: np.ndarray, after: np.ndarray, end: float, unit: str) -> np.ndarray:
    """Drop the continuous-data removal ranges flagged as starting after the last sample.

    Matches EEGLAB after sccn/eeglab#1012, which replaced the whole-second
    upper check of pop_select.m with a test on the start of each range.
    """
    if mat.size == 0:
        return mat
    for start, stop in mat[after]:
        logger.warning(
            "pop_select: removal range [%g %g]%s starts after the end of the data (%g%s), nothing removed for it",
            start,
            stop,
            unit,
            end,
            unit,
        )
    return mat[~after]


def _clip_time_matrix(mat: np.ndarray, xmin: float, xmax: float) -> np.ndarray:
    if mat.size == 0:
        return mat
    mat = mat.copy()
    mat[mat > xmax] = xmax
    mat[mat < xmin] = xmin
    return mat


def _epoch_item(value: Any) -> Any:
    names = getattr(getattr(value, "dtype", None), "names", None)
    if names:
        return {name: value[name] for name in names}
    return value


def pop_select(EEG, *args, gui=None, renderer=None, return_com=False, **kwargs):
    """Select EEG data using EEGLAB ``pop_select`` semantics.

    The input dataset is deep-copied and is not modified. The returned
    dataset keeps the input sample dtype.

    On epoched data, ``point`` excludes the last sample of the range, as in
    EEGLAB. On continuous data, ``point`` includes both endpoints.

    Numeric ``channel``, ``nochannel``, and ``rmchannel`` arguments use
    zero-based Python indices. For example, ``channel=[5]`` selects the sixth
    channel. Strings match labels, so ``channel=["5"]`` selects the channel
    labeled ``"5"``. The GUI uses one-based channel numbers.

    With ``sorttrial='off'``, a repeated trial is kept at its first position.
    ``trial=[5, 4, 3, 2, 1, 5]`` stays ``[5, 4, 3, 2, 1]``. EEGLAB
    ``pop_select.m`` lines 282-286 call ``unique_bc``
    (``unique(..., 'legacy')``), which keeps the last copy, so the same
    input becomes ``[4, 3, 2, 1, 5]``.
    """
    options = parse_key_value_args(args, kwargs)
    if not isinstance(EEG, list) and EEG.get("data") is None:
        raise ValueError('EEG["data"] is required')
    if gui is None:
        gui = not bool(options)
    if gui:
        gui_options = _run_gui(EEG[0] if isinstance(EEG, list) else EEG, renderer=renderer)
        if gui_options is None:
            return (EEG, "") if return_com else EEG
        options.update(gui_options)
        apply_options = _gui_options_for_apply(options)
    else:
        apply_options = options
    pairs = list(options.items())
    multiple = isinstance(EEG, list) and len(EEG) > 1
    if isinstance(EEG, list):
        if multiple and options:
            # eeg_eval records both pairs when the caller overrides the default.
            pairs.insert(0, ("erroronempty", "off"))
            apply_options = {"erroronempty": "off", **apply_options}
        output = [pop_select(item, gui=False, **apply_options) for item in EEG]
    else:
        output = _pop_select_apply(EEG, **apply_options)
    return (output, _history_command(pairs, multiple=multiple)) if return_com else output


def _pop_select_apply(EEG, **kwargs):
    """Python port of EEGLAB's pop_select for dict-based EEG.

    Assumptions:
      - EEG is a dict (e.g., EEG['chanlocs'][0]['X'] for channel coordinates).
      - eeg_decodechan(EEG, query, mode, labels=True/type=True) exists and returns int indices (0-based).
      - eeg_eegrej(EEG, bad_point_ranges) exists and returns an updated EEG after removing samples
        from continuous data. bad_point_ranges is an (N,2) array of [start,end] sample indices (1-based like EEGLAB).

    Returns
    -------
    EEG_out, com
    """
    source_data = EEG.get("data")
    EEG = copy.deepcopy(EEG)
    if isinstance(EEG.get("data"), str):
        EEG = eeg_checkset(EEG, "loaddata")
    # shallow options with MATLAB-compatible aliases
    g = {
        'time': kwargs.get('time', []),  # seconds; can be Nx2 for continuous
        'notime': kwargs.get('notime', []),  # seconds; legacy alias of rmtime
        'rmtime': kwargs.get('rmtime', []),  # seconds; removed
        'trial': kwargs.get('trial', None),  # 1-based indices in MATLAB; we will accept 1-based and convert
        'notrial': kwargs.get('notrial', []),
        'rmtrial': kwargs.get('rmtrial', []),
        'point': kwargs.get('point', []),  # samples; accepts vectors or Nx2
        'nopoint': kwargs.get('nopoint', []),
        'rmpoint': kwargs.get('rmpoint', []),
        'channel': kwargs.get('channel', []),  # indices or names
        'nochannel': kwargs.get('nochannel', []),
        'rmchannel': kwargs.get('rmchannel', []),
        'chantype': kwargs.get('chantype', []),  # names
        'rmchantype': kwargs.get('rmchantype', []),
        'sort': kwargs.get('sort', None),
        'sorttrial': kwargs.get('sorttrial', 'on'),
        'checkchans': kwargs.get('checkchans', 'on'),
        'erroronempty': kwargs.get('erroronempty', 'on'),
    }

    # alias normalization
    def _has_content(x):
        """Check if parameter has content (not None, not empty list/array)."""
        if x is None:
            return False
        if isinstance(x, (list, tuple)) and len(x) == 0:
            return False
        if isinstance(x, np.ndarray) and x.size == 0:
            return False
        return True

    if _has_content(g['rmtrial']):
        g['notrial'] = g['rmtrial']
    if _has_content(g['rmtime']):
        g['notime'] = g['rmtime']
    if _has_content(g['rmpoint']):
        g['nopoint'] = g['rmpoint']
    if _has_content(g['rmchannel']):
        g['nochannel'] = g['rmchannel']

    # Core EEG fields with basic checks
    def _get(key, default=None):
        return EEG.get(key, default)

    trials = int(_get('trials', 1))
    pnts = int(_get('pnts'))
    nbchan = int(_get('nbchan'))
    xmin = float(_get('xmin'))
    xmax = float(_get('xmax'))
    srate = float(_get('srate'))
    data = _get('data')  # expected shape (nbchan, pnts, trials) if epoched; (nbchan, pnts) if continuous

    # if g['channel'] is a string, convert to list
    if isinstance(g['channel'], str):
        g['channel'] = [g['channel']]
    if isinstance(g['nochannel'], str):
        g['nochannel'] = [g['nochannel']]

    if data is None:
        raise ValueError('EEG["data"] is required')

    epoched = trials > 1
    if not epoched and data.ndim == 3:
        # normalize continuous to (nbchan, pnts)
        data = data[:, :, 0]
        EEG['data'] = data

    # 1) Trial selection and sorting
    if g['trial'] is None:
        g['trial'] = list(range(1, trials + 1))  # 1-based like EEGLAB
    if g['sort'] is not None:
        g['sorttrial'] = 'on' if g['sort'] else 'off'

    trial_set = np.array(g['trial'], dtype=int)
    notrial = g['notrial']
    has_notrial = notrial.size > 0 if isinstance(notrial, np.ndarray) else bool(notrial)
    notrial_set = np.array(notrial, dtype=int) if has_notrial else np.array([], dtype=int)

    if g['sorttrial'].lower() == 'on':
        keep = np.setdiff1d(trial_set, notrial_set, assume_unique=False)
        keep.sort()
        g['trial'] = keep.tolist()
        if len(g['trial']) == 0 and str(g['erroronempty']).lower() == 'on':
            fname = _get('filename', '<EEG>')
            raise ValueError(f'Error: dataset {fname} is empty')
    else:
        # preserve order; drop any listed in notrial and duplicates
        mask = ~np.isin(trial_set, notrial_set)
        trial_seq = trial_set[mask]
        # unique while preserving order
        _, idx = np.unique(trial_seq, return_index=True)
        g['trial'] = trial_seq[np.sort(idx)].tolist()

    if np.size(g['trial']) and (np.min(g['trial']) < 1 or np.max(g['trial']) > trials):
        raise ValueError('Wrong trial range')

    # 2) Channel selection by name or type, with mutual exclusion
    def _decode_list(x):
        if x is None:
            return []
        if isinstance(x, np.ndarray):
            return [] if x.size == 0 else list(x.ravel())
        if isinstance(x, (list, tuple)):
            return list(x)
        if x == []:
            return []
        return [x]

    def _is_channel_index(value):
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, np.integer)):
            return True
        return isinstance(value, (float, np.floating)) and float(value).is_integer()

    def _numeric_channel_indices(values):
        inds = [int(value) for value in values]
        invalid = [index for index in inds if index < 0 or index >= nbchan]
        if invalid:
            raise ValueError(
                f"pop_select: channel indices {invalid} are out of range for nbchan={nbchan}. "
                f"Use Python 0-based indices 0..{nbchan - 1}; EEGLAB/GUI uses 1-based 1..{nbchan} "
                "(subtract 1 before calling Python), or pass channel labels."
            )
        return inds

    chan_selected_flag = np.ones(nbchan, dtype=bool)  # default keep all

    # names win over types if provided
    if _decode_list(g['channel']) or _decode_list(g['nochannel']):
        if _decode_list(g['chantype']) or _decode_list(g['rmchantype']):
            raise ValueError('Select channels by name OR by type, not both')

        if _decode_list(g['channel']):
            ch_list = _decode_list(g['channel'])
            if ch_list and all(_is_channel_index(c) for c in ch_list):
                inds = _numeric_channel_indices(ch_list)
            else:
                inds, _ = eeg_decodechan(EEG, g['channel'], 'labels', True)
            # show warning if not all channels are found and error if no channels are found
            if len(inds) != len(ch_list):
                logger.warning("%s channels not found", len(g['channel']) - len(inds))
            if len(inds) == 0:
                raise ValueError(f"Channels not found: {g['channel']}")
            chan_selected_flag[:] = False
            chan_selected_flag[np.array(inds, dtype=int)] = True

        if _decode_list(g['nochannel']):
            nc_list = _decode_list(g['nochannel'])
            if nc_list and all(_is_channel_index(c) for c in nc_list):
                inds = _numeric_channel_indices(nc_list)
            else:
                inds, _ = eeg_decodechan(EEG, g['nochannel'], 'labels', True)
            chan_selected_flag[np.array(inds, dtype=int)] = False
            # show warning if not all channels are found and error if no channels are found
            if len(inds) != len(nc_list):
                logger.warning("%s channels not found", len(g['nochannel']) - len(inds))

    else:
        # by type
        if _decode_list(g['chantype']):
            inds, _ = eeg_decodechan(EEG, g['chantype'], 'type', True)
            chan_selected_flag[:] = False
            chan_selected_flag[np.array(inds, dtype=int)] = True

        if _decode_list(g['rmchantype']):
            inds, _ = eeg_decodechan(EEG, g['rmchantype'], 'type', True)
            chan_selected_flag[np.array(inds, dtype=int)] = False

    g['channel'] = np.where(chan_selected_flag)[0].tolist()

    def _normalize_range_matrix(x):
        x = np.asarray(x) if isinstance(x, (list, tuple, np.ndarray)) else np.array([])
        if x.size == 0:
            return x.reshape(0, 2)
        x = x.astype(float)
        if x.ndim == 1 or x.shape[1] > 2:
            flat = x.reshape(-1, order="F")
            if flat.size <= 2 and x.ndim == 1:
                return np.array(flat).reshape(1, 2)
            logger.warning("Vector format for point/time range is deprecated")
            return np.array([flat[0], flat[-1]], dtype=float).reshape(1, 2)
        if x.shape[1] != 2:
            raise ValueError('Time/point range must contain exactly 2 columns')
        return x

    # points → time overrides time (as in MATLAB code)
    point_mat = _normalize_range_matrix(g['point'])
    nopoint_mat = _normalize_range_matrix(g['nopoint'])

    if point_mat.size:
        points_flat = point_mat.reshape(-1)
        epochs_flat = np.ones(points_flat.shape, dtype=float)
        tflat = eeg_point2lat(points_flat, epochs_flat, srate, [xmin, xmax])
        g['time'] = np.asarray(tflat, dtype=float).reshape(point_mat.shape)
        g['notime'] = np.array([]).reshape(0, 2)

    if nopoint_mat.size:
        points_flat = nopoint_mat.reshape(-1)
        epochs_flat = np.ones(points_flat.shape, dtype=float)
        tflat = eeg_point2lat(points_flat, epochs_flat, srate, [xmin, xmax])
        g['notime'] = np.asarray(tflat, dtype=float).reshape(nopoint_mat.shape)
        g['time'] = np.array([]).reshape(0, 2)

    time_mat = _normalize_range_matrix(g['time'])
    notime_mat = _normalize_range_matrix(g['notime'])

    if not epoched and (point_mat.size or nopoint_mat.size):
        # A range given in points stays in points on continuous data: the times
        # computed above with eeg_point2lat are rounded to 1e-9 s, so that at
        # some sampling rates (300, 1024, 2048, 30000 Hz...) a limit converted
        # back with eeg_lat2point fell 1e-7 sample after the end of the data,
        # and the last sample was kept (pop_select.m, same branch).
        if nopoint_mat.size:
            point_mat = np.empty((0, 2))
            if pnts >= 1:
                nopoint_mat = _drop_removal_ranges_after_end(nopoint_mat, nopoint_mat[:, 0] > pnts, float(pnts), "")
        _reject_disjoint_point(point_mat, pnts)
        _reject_disjoint_point(nopoint_mat, pnts)
        point_mat = _clip_time_matrix(point_mat, 1.0, float(pnts))
        nopoint_mat = _clip_time_matrix(nopoint_mat, 1.0, float(pnts))
        time_mat = np.empty((0, 2))
        notime_mat = np.empty((0, 2))

    if not epoched and pnts >= 1 and notime_mat.size:
        # Same round-off tolerance as eeg_lat2point (pop_select.m after
        # sccn/eeglab#1012): 2499 * (1 / 100) is one ulp above xmax = 24.99 but
        # still starts on the last sample, which it removes once clamped to xmax.
        tol = min(16.0 * float(np.spacing(max(float(pnts), abs(xmin) * srate, abs(xmax) * srate))), 0.5)
        after = (notime_mat[:, 0] - xmin) * srate + 1.0 > pnts + tol
        notime_mat = np.minimum(_drop_removal_ranges_after_end(notime_mat, after, xmax, " s"), xmax)
    _reject_disjoint_time(time_mat, xmin, xmax)
    _reject_disjoint_time(notime_mat, xmin, xmax)
    time_mat = _clip_time_matrix(time_mat, xmin, xmax)
    notime_mat = _clip_time_matrix(notime_mat, xmin, xmax)

    # notime → equivalent keep time for epoched only when boundary aligned
    if notime_mat.size:
        if not epoched:
            # continuous: we will pass notime to eeg_eegrej below
            pass
        else:
            # must touch epoch boundary
            if not (np.any(np.isclose(notime_mat[:, 0], xmin)) or np.any(np.isclose(notime_mat[:, 1], xmax))):
                raise ValueError(
                    "pop_select: notime on epoched data must include the epoch start "
                    f"({xmin}) or the epoch end ({xmax}). A span in the middle of an "
                    "epoch cannot be removed; include one of those edges, or remove trials."
                )

            # convert notime to keep time when aligned to boundaries
            if np.any(np.isclose(notime_mat[:, 1], xmax)) and np.any(np.isclose(notime_mat[:, 0], xmin)):
                # removing whole epoch is handled via trial selection; here we keep as-is
                pass
            else:
                if np.any(np.isclose(notime_mat[:, 1], xmax)):
                    time_mat = np.array([[xmin, float(notime_mat[0, 0])]], dtype=float)
                elif np.any(np.isclose(notime_mat[:, 0], xmin)):
                    time_mat = np.array([[float(notime_mat[0, 1]), xmax]], dtype=float)
                else:
                    raise ValueError(
                        "pop_select: notime on epoched data must include the epoch start "
                        f"({xmin}) or the epoch end ({xmax}). A span in the middle of an "
                        "epoch cannot be removed; include one of those edges, or remove trials."
                    )

    # 4) Informational prints (optional)
    if len(g['trial']) != trials:
        logger.info("Removing %s trial(s)...", trials - len(g['trial']))
    if len(g['channel']) != nbchan:
        logger.info("Removing %s channel(s)...", nbchan - len(g['channel']))

    if len(g['trial']) != trials and (EEG.get('event') is not None and len(EEG.get('event', [])) > 0):
        EEG['event'] = events_as_list(EEG.get('event'))
        if not any('epoch' in ev for ev in EEG['event']):
            logger.warning("Bad event format with epoch dataset, removing events")
            EEG['event'] = []
        else:
            keepevent = []
            for k, ev in enumerate(EEG['event']):
                if 'epoch' in ev:
                    # old epoch number → new index within kept list
                    try:
                        newindex = np.where(np.array(g['trial']) == int(ev['epoch']))[0]
                    except Exception:
                        newindex = np.array([], dtype=int)
                    if newindex.size:
                        keepevent.append(k)
                        if 'latency' in ev:
                            # adjust latency to new epoch position
                            ev['latency'] = (
                                float(ev['latency']) - (int(ev['epoch']) - 1) * pnts + (int(newindex[0])) * pnts
                            )
                        ev['epoch'] = int(newindex[0] + 1)  # back to 1-based for consistency
            diffevent = np.setdiff1d(np.arange(len(EEG['event'])), np.array(keepevent, dtype=int))
            if diffevent.size:
                logger.info("Removing %s unreferenced events", diffevent.size)
                EEG['event'] = [EEG['event'][i] for i in range(len(EEG['event'])) if i in keepevent]

    if time_mat.size or notime_mat.size or point_mat.size or nopoint_mat.size:
        if epoched:
            if time_mat.size == 0:
                # convert notime → keep time (already validated above)
                # if both edges present, nothing to crop
                if notime_mat.size:
                    if np.any(np.isclose(notime_mat[:, 0], xmin)) and np.any(np.isclose(notime_mat[:, 1], xmax)):
                        time_mat = np.array([[xmin, xmax]], dtype=float)
                    elif np.any(np.isclose(notime_mat[:, 1], xmax)):
                        time_mat = np.array([[xmin, float(notime_mat[0, 0])]], dtype=float)
                    elif np.any(np.isclose(notime_mat[:, 0], xmin)):
                        time_mat = np.array([[float(notime_mat[0, 1]), xmax]], dtype=float)
            # enforce single [tmin,tmax] for epoched
            if time_mat.shape[0] != 1:
                raise ValueError('Epoched data requires a single [tmin tmax] window')
            tmin, tmax = float(time_mat[0, 0]), float(time_mat[0, 1])
            time0 = 1.0 - xmin * srate
            reallim1 = _matlab_round(tmin * srate)
            reallim2 = _matlab_round(tmax * srate - 1.0)
            # epoch.m floors the absolute time zero before converting to a trial offset.
            # Adding a trial length can round a value just below an integer up to it.
            offsets = np.arange(trials) * pnts
            starts = np.floor(time0 + offsets).astype(int) - offsets + reallim1 - 1
            length = reallim2 - reallim1 + 1
            invalid = np.flatnonzero((starts < 0) | (starts + length > pnts) | (length < 0))
            if invalid.size:
                start = starts[invalid[0]]
                raise ValueError(
                    f"pop_select: time range [{tmin:g} {tmax:g}] s maps to samples {start + 1}:{start + length} "
                    f"which is outside this epoch of {pnts} points ({xmin:g} to {xmax:g} s). "
                    "Enter a range inside that interval."
                )
            if np.all(starts == starts[0]):
                crop = (slice(None), slice(starts[0], starts[0] + length))
            else:
                crop = (slice(None), starts + np.arange(length)[:, None], np.arange(trials))
            data = data[crop]
            EEG['data'] = data
            EEG['xmin'] = reallim1 / srate
            EEG['xmax'] = reallim2 / srate
            old_pnts = pnts
            EEG['pnts'] = data.shape[1]
            pnts = EEG['pnts']
            if _has_content(EEG.get('icaact')):
                EEG['icaact'] = EEG['icaact'][crop]

            if _has_content(EEG.get('event')):
                lim1 = tmin * srate
                lim2 = tmax * srate
                newevents = []
                for ev in EEG['event']:
                    if 'epoch' not in ev or 'latency' not in ev:
                        continue
                    epoch_index = int(ev['epoch']) - 1
                    locking = time0 + epoch_index * old_pnts
                    pos0 = math.floor(locking)
                    latency = float(ev['latency'])
                    if latency < pos0 + lim1 or latency >= pos0 + lim2:
                        continue
                    ev['latency'] = latency - locking - reallim1 + 1 + pnts * epoch_index
                    newevents.append(ev)
                EEG['event'] = newevents

            # erase epoch-level event fields
            if _has_content(EEG.get('epoch')):
                new_epoch = []
                for ep in EEG['epoch']:
                    new_ep = {k: v for k, v in ep.items() if not k.startswith('event')}
                    new_epoch.append(new_ep)
                EEG['epoch'] = new_epoch

        elif point_mat.size or nopoint_mat.size:
            # continuous, range given in points: the regions to reject are built
            # as for the times below, with sample 1, sample pnts and a step of
            # one sample
            pts = nopoint_mat
            if point_mat.size:
                bounds = []
                p_sorted = point_mat[np.argsort(point_mat[:, 0])]
                cur = 1.0
                for row in p_sorted:
                    p0, p1 = float(row[0]), float(row[1])
                    if p0 > cur:
                        bounds.append([cur, p0])
                    cur = max(cur, p1)
                if cur < pnts:
                    bounds.append([cur, float(pnts)])
                pts = np.array(bounds, dtype=float) if bounds else np.empty((0, 2))
                for i in range(pts.shape[0]):
                    if pts[i, 0] != 1.0:
                        pts[i, 0] += 1.0
                    if pts[i, 1] != pnts:
                        pts[i, 1] -= 1.0
            if pts.size:
                EEG = eeg_eegrej(EEG, pts)
                data = EEG['data']
                pnts = EEG['pnts']
                xmin = EEG['xmin']
                xmax = EEG['xmax']

        else:
            # continuous: build notime segments to reject if only keep time was provided
            if time_mat.size and not notime_mat.size:
                # compose sequence along [xmin, xmax]
                bounds = []
                t_sorted = time_mat[np.argsort(time_mat[:, 0])]
                cur = xmin
                for row in t_sorted:
                    t0, t1 = float(row[0]), float(row[1])
                    if t0 > cur:
                        bounds.append([cur, t0])
                    cur = max(cur, t1)
                if cur < xmax:
                    bounds.append([cur, xmax])
                notime_mat = np.array(bounds, dtype=float) if bounds else np.empty((0, 2))
                # EEGLAB shifts the interior edges of the derived complement by one
                # sample so the kept samples are exactly [t0, t1]. User-supplied
                # notime/nopoint/rmtime/rmpoint ranges are passed through unchanged.
                for i in range(notime_mat.shape[0]):
                    if notime_mat[i, 0] != xmin:
                        notime_mat[i, 0] += 1.0 / srate
                    if notime_mat[i, 1] != xmax:
                        notime_mat[i, 1] -= 1.0 / srate

            if notime_mat.size:
                # map to 1-based sample indices
                nbtimes = notime_mat.size
                pts, flag = eeg_lat2point(notime_mat.reshape(-1), np.ones(nbtimes), srate, [xmin, xmax])
                pts = pts.reshape((-1, 2))
                # pop_select.m:592-594: a last region clamped to zero length is not a rejection.
                if flag and pts[-1, 0] == pts[-1, 1]:
                    pts = pts[:-1]
                if pts.size:
                    EEG = eeg_eegrej(EEG, pts)
                    data = EEG['data']
                    pnts = EEG['pnts']
                    xmin = EEG['xmin']
                    xmax = EEG['xmax']

    # respect memory-mapped constraints lightly: we subset in place
    chan_idx = np.array(g['channel'], dtype=int)
    trial_idx_0 = np.array(g['trial'], dtype=int) - 1  # to 0-based

    # erase dipfit if channels removed
    if len(chan_idx) != nbchan and _has_content(EEG.get('dipfit')):
        logger.warning("Erasing dipole information since channels have been removed")
        EEG['dipfit'] = np.array([])
        EEG['roi'] = {}

    # data slicing
    data = EEG['data']
    if trials > 1 or data.ndim == 3:
        # epoched array expected
        EEG['data'] = data[chan_idx, :, :][:, :, trial_idx_0]
    else:
        EEG['data'] = data[chan_idx, :]

    # icaact
    ia = EEG.get('icaact')
    if _has_content(ia):
        if isinstance(ia, np.ndarray) and ia.ndim == 3:
            EEG['icaact'] = ia[:, :, trial_idx_0]

    # chanlocs bookkeeping
    chanlocs = chanlocs_as_list(EEG.get('chanlocs'))
    if chanlocs:
        chaninfo = EEG.get("chaninfo")
        if not isinstance(chaninfo, dict):
            chaninfo = {}
        removedchans = chaninfo.get("removedchans", [])
        if isinstance(removedchans, np.ndarray) and removedchans.size == 0:
            removedchans = []
        elif isinstance(removedchans, dict):
            removedchans = [removedchans]
        elif isinstance(removedchans, np.ndarray):
            removedchans = list(removedchans)
        else:
            removedchans = list(removedchans) if removedchans else []
        removed = np.setdiff1d(np.arange(nbchan), chan_idx)
        # pop_select.m lines 648-658 stop storing removed channels at the first one
        # without a location, as with EGI event rows appended after the chanlocs
        if removed.size and removed[-1] >= len(chanlocs):
            logger.info("There was an issue storing removed channels in pop_select")
        removedchans.extend(copy.deepcopy(chanlocs[int(index)]) for index in removed.tolist() if index < len(chanlocs))
        chaninfo["removedchans"] = removedchans
        EEG["chaninfo"] = chaninfo
        EEG['chanlocs'] = [chanlocs[i] for i in chan_idx.tolist()]

    EEG['trials'] = len(trial_idx_0)
    # pnts already updated if time selection on epoched; keep consistent otherwise
    EEG['pnts'] = EEG['data'].shape[1]
    EEG['nbchan'] = len(chan_idx)

    # epoch metadata
    epoch = EEG.get('epoch')
    if isinstance(epoch, np.ndarray) and epoch.ndim >= 2 and epoch.shape[0] == 1:
        flat = epoch.ravel(order="F")
        EEG['epoch'] = [_epoch_item(flat[int(i)]) for i in np.asarray(trial_idx_0).reshape(-1)]
    elif _has_content(epoch):
        EEG['epoch'] = [epoch[i] for i in trial_idx_0.tolist()]

    # ICA channel bookkeeping
    icachansind = EEG.get('icachansind')
    if _has_content(icachansind):
        rmch = np.setdiff1d(np.array(icachansind, dtype=int), chan_idx)
        icachans = list(range(len(icachansind)))
        for rc in rmch[::-1]:
            try:
                idx = int(np.where(np.array(icachansind) == rc)[0][0])
                icachans.pop(idx)
            except Exception:
                pass

        # new mapping of icachansind to kept channel positions
        newinds = []
        chan_idx_list = chan_idx.tolist()
        for ch in icachansind:
            if ch in chan_idx_list:
                newinds.append(chan_idx_list.index(ch))
        EEG['icachansind'] = np.asarray(newinds, dtype=int)
    else:
        icasphere = EEG.get('icasphere')
        if _has_content(icasphere):
            icachans = range(icasphere.shape[1])
        else:
            icachans = 0

    # icawinv/icaweights/icasphere coherence if channels removed
    icawinv = EEG.get('icawinv')
    if _has_content(icawinv):
        if isinstance(icawinv, np.ndarray) and icawinv.size:
            flag_rmchan = len(icachans) != icawinv.shape[0]
            if EEG.get('icaweights') is None or flag_rmchan:
                EEG['icawinv'] = icawinv[np.array(icachans, dtype=int), :]
                # recompute weights/sphere as in MATLAB
                iw = EEG['icawinv']
                EEG['icaweights'] = finite_pinv(iw)
                EEG['icasphere'] = np.eye(EEG['icaweights'].shape[1])

    if _has_content(EEG.get('specicaact')):
        EEG['specicaact'] = np.array([])
    # specdata/specicaact handling
    if _has_content(EEG.get('specdata')):
        EEG['specdata'] = np.array([])
    # single epoch → drop event.epoch and clear epoch list
    if EEG['trials'] == 1:
        if _has_content(EEG.get('event')):
            for ev in EEG['event']:
                if 'epoch' in ev:
                    ev.pop('epoch', None)
        EEG['epoch'] = np.array([], dtype=object)

    # reject, stats clean-up
    if (
        EEG.get('reject') is not None
        and isinstance(EEG.get('reject'), dict)
        and 'gcompreject' in EEG['reject']
        and len(g['channel']) == nbchan
    ):
        tmp = EEG['reject']['gcompreject']
        EEG['reject'] = {}
        EEG['reject']['gcompreject'] = tmp
    else:
        EEG['reject'] = {}
    EEG['stats'] = {}
    EEG['reject']['rejmanual'] = []
    EEG['stats']['jp'] = []

    EEG = eeg_checkset(EEG, 'eventconsistency')
    EEG["data"] = mapped_output_like(source_data, EEG["data"])

    return EEG


def pop_select_dialog_spec(EEG) -> DialogSpec:
    """Return the EEGLAB-like dialog spec for ``pop_select``."""
    # eeg_checkset stores EEG['chanlocs'] as a numpy object array, so use the
    # shared helper instead of `or []`, which raises on ndarray truth checks.
    chanlocs = chanlocs_as_list(EEG.get("chanlocs"))
    channel_labels = tuple(str(chan.get("labels", "")) for chan in chanlocs if isinstance(chan, dict))
    channel_types = tuple(
        dict.fromkeys(
            value for chan in chanlocs if isinstance(chan, dict) and (value := _channel_type_text(chan.get("type")))
        )
    )
    type_enabled = bool(channel_types)
    return DialogSpec(
        title="Select data -- pop_select()",
        function_name="pop_select",
        eeglab_source="functions/popfunc/pop_select.m",
        geometry=(
            (1, 1, 1),
            (1, 1, 0.25, 0.23, 0.51),
            (1, 1, 0.25, 0.23, 0.51),
            (1, 1, 0.25, 0.23, 0.51),
            (1, 1, 0.25, 0.23, 0.51),
            (1, 1, 0.25, 0.23, 0.51),
            (1,),
            (1, 1, 1),
        ),
        layout="supergui",
        geomvert=(1, 1, 1, 1, 1, 1, 1, 1),
        help_text="pophelp('pop_select')",
        controls=(
            ControlSpec("text", "Select data in:", font_weight="bold"),
            ControlSpec("text", "Input desired range", font_weight="bold"),
            ControlSpec("text", "on->remove these", font_weight="bold"),
            ControlSpec("text", "Time range [min max] (s)"),
            ControlSpec("edit", tag="time", value=""),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "    ", tag="rmtime", value=False),
            ControlSpec("spacer"),
            ControlSpec("text", "Point range (ex: [1 10])"),
            ControlSpec("edit", tag="point", value=""),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "    ", tag="rmpoint", value=False),
            ControlSpec("spacer"),
            ControlSpec("text", "Epoch range (ex: 3:2:10)"),
            ControlSpec("edit", tag="trial", value=""),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "    ", tag="rmtrial", value=False),
            ControlSpec("spacer"),
            ControlSpec("text", "Channel(s)"),
            ControlSpec("edit", tag="chans", value=""),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "    ", tag="rmchannel", value=False),
            ControlSpec(
                "pushbutton",
                "...",
                tag="chans_button",
                enabled=bool(channel_labels),
                callback=CallbackSpec(
                    "select_channels",
                    params={
                        "button": "chans_button",
                        "target": "chans",
                        "channels": channel_labels,
                    },
                    matlab_callback="pop_chansel(get(gcbf, 'userdata'), 'field', 'labels')",
                ),
            ),
            ControlSpec("text", "Channel type(s)"),
            ControlSpec("edit", tag="chantype", value=""),
            ControlSpec("spacer"),
            ControlSpec("checkbox", "    ", tag="rmchantype", value=False),
            ControlSpec(
                "pushbutton",
                "...",
                tag="chantype_button",
                enabled=type_enabled,
                callback=CallbackSpec(
                    "select_channels",
                    params={
                        "button": "chantype_button",
                        "target": "chantype",
                        "channels": channel_types,
                    },
                    matlab_callback="pop_chansel(get(gcbf, 'userdata'), 'field', 'type')",
                ),
            ),
            ControlSpec("spacer"),
            ControlSpec("spacer"),
            ControlSpec(
                "pushbutton",
                "Scroll dataset",
                tag="scroll",
                enabled=_scroll_dataset_enabled(EEG),
                callback=CallbackSpec(
                    "open_eegplot",
                    params={"button": "scroll", "eeg": EEG},
                    matlab_callback="eegplot(EEG.data,'srate',EEG.srate,'winlength',5)",
                ),
            ),
            ControlSpec("spacer"),
        ),
    )


def _channel_type_text(value) -> str:
    return "".join(str(part) for part in np.asarray(value).reshape(-1) if part is not None).strip()


def _scroll_dataset_enabled(EEG) -> bool:
    data = EEG.get("data") if isinstance(EEG, dict) else None
    return data is not None and np.asarray(data).size > 0


def _run_gui(EEG, renderer=None):
    spec = pop_select_dialog_spec(EEG)
    result = inputgui(spec, renderer=renderer)
    if result is None:
        return None
    options: dict[str, Any] = {}
    _add_range_option(options, result, "time", "rmtime")
    _add_range_option(options, result, "point", "rmpoint")
    _add_range_option(options, result, "trial", "rmtrial")
    _add_text_option(options, result, "chans", "rmchannel", keep_key="channel", remove_key="rmchannel")
    _add_text_option(options, result, "chantype", "rmchantype", keep_key="chantype", remove_key="rmchantype")
    nbchan = int(EEG["nbchan"])
    channels = options.get("channel", options.get("rmchannel", []))
    invalid = [number for number in channels if isinstance(number, int) and not 1 <= number <= nbchan]
    if invalid:
        raise ValueError(
            f"pop_select: channel numbers {invalid} are out of range for nbchan={nbchan}. "
            f"Use GUI/EEGLAB 1-based numbers 1..{nbchan}, or pass channel labels."
        )
    return options or None


def _add_range_option(options, result, tag, remove_tag):
    text = str(result.get(tag, "") or "").strip()
    if not text:
        return
    key = remove_tag if result.get(remove_tag) else tag
    options[key] = _parse_numeric_text(text)


def _add_text_option(options, result, tag, remove_tag, *, keep_key, remove_key):
    text = str(result.get(tag, "") or "").strip()
    if not text:
        return
    key = remove_key if result.get(remove_tag) else keep_key
    options[key] = parse_text_tokens(text, parse_ints=True)


def _gui_options_for_apply(options):
    apply_options = dict(options)
    for key in ("channel", "rmchannel"):
        values = apply_options.get(key)
        if values is None:
            continue
        if isinstance(values, (list, tuple)):
            apply_options[key] = [value - 1 if isinstance(value, int) else value for value in values]
        elif isinstance(values, int):
            apply_options[key] = values - 1
    return apply_options


def _parse_numeric_text(text):
    values = []
    for value in re.split(r"[\s,]+", text.strip().strip("[]")):
        if not value:
            continue
        values.extend(_parse_numeric_token(value))
    if len(values) == 1:
        return values
    if all(value.is_integer() for value in values):
        return [int(value) for value in values]
    return values


def _parse_numeric_token(value):
    if ":" not in value:
        return [float(value)]
    parts = [float(part) for part in value.split(":") if part]
    if len(parts) == 2:
        start, stop = parts
        step = 1.0 if stop >= start else -1.0
    elif len(parts) == 3:
        start, step, stop = parts
        if step == 0:
            raise ValueError("Colon range step cannot be zero")
    else:
        raise ValueError("Colon ranges must use start:stop or start:step:stop")
    values = []
    current = start
    if step > 0:
        while current <= stop + np.finfo(float).eps:
            values.append(current)
            current += step
    else:
        while current >= stop - np.finfo(float).eps:
            values.append(current)
            current += step
    return values


def _history_command(pairs, *, multiple=False):
    if not pairs:
        return ""
    parts = []
    for key, value in pairs:
        literal = format_history_value(value, empty_sequence="{}")
        # eeg_eval uses vararg2str, which leaves a space after row vectors.
        if multiple and literal.startswith("[") and ";" not in literal:
            literal += " "
        parts.extend([f"'{key}'", literal])
    return f"EEG = pop_select( EEG, {', '.join(parts)});"
