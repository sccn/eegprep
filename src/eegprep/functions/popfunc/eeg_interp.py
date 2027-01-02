"""EEG channel interpolation utilities.

This module provides functions for interpolating bad channels in EEG data using various
methods including spherical spline interpolation.
"""

import logging

import numpy as np
from scipy.linalg import pinv
from scipy.interpolate import griddata
from scipy.special import lpmv
from copy import deepcopy

from eegprep.functions.miscfunc.misc import finite_matmul
from eegprep.functions.miscfunc.value_parsing import is_empty_value
from eegprep.functions.popfunc._ica_utils import clear_ica
from eegprep.functions.popfunc._chanutils import chanlocs_as_list
from eegprep.functions.sigprocfunc.electrode_geometry import (
    validate_electrode_positions,
    validate_interpolation_sources,
)


logger = logging.getLogger(__name__)


def eeg_interp(EEG, bad_chans, method='spherical', t_range=None, params=None, dtype='float64'):
    """Interpolate missing or bad EEG channels.

    Changing samples of an ICA input removes the decomposition and its
    component results with one warning. Subtract components before
    interpolating, or compute ICA again afterward.

    Parameters
    ----------
    EEG : dict
        EEG data structure with 'data', 'chanlocs', 'nbchan', etc.
    bad_chans : list, array-like, or list of dicts
        Channel names, 1-based channel indices, or channel-location dictionaries.
        Channel 1 is the first channel, as in ``pop_interp`` and EEGLAB.
        If the list contains every dataset label exactly once and no others,
        its order determines the output order. Each channel keeps its recorded
        position and samples. If the list also includes missing channels, the
        supplied positions are used to restore them. A list with no matching
        labels appends new channels.
    method : str, optional
        Interpolation method ('spherical', 'sphericalKang', 'sphericalCRD',
        'sphericalfast', 'invdist'/'v4', or 'spacetime'). 'invdist' (or 'v4',
        named inverse distance in EEGLAB) computes the biharmonic spline of
        MATLAB ``griddata`` ``'v4'`` on the 2-D scalp positions.
    t_range : tuple, optional
        Time range for interpolation
    params : tuple, optional
        Spherical spline parameters ``(lambda, m, n)``. Defaults are
        ``(0, 4, 7)`` for 'spherical' and 'sphericalfast', ``(1e-8, 3, 50)``
        for 'sphericalKang', and ``(1e-5, 4, 500)`` for 'sphericalCRD'.
        Supplying ``params`` selects spherical interpolation with these
        values and ignores ``method``.
    dtype : str or dtype, optional
        Precision for the spherical-spline computation. The default is
        ``float64`` whatever the dtype of ``EEG['data']``; the interpolated
        channels are then stored in the dtype of the data. Pass ``"float32"``
        for the lower-memory path. Identical or collinear electrode positions raise
        ``ValueError``. Planar positions warn. With three or more channels
        left to interpolate from, those source positions are checked on
        their own, so a collinear strip raises even when the filled-in
        channels sit off the strip. Two distinct source channels are not
        rejected for collinearity alone; the whole located montage is
        still classified and can raise or warn. Two identical source
        channels raise. For ``'invdist'`` (``'v4'``), two source channels
        at the same 2-D position also raise ``ValueError`` (EEGLAB averages
        them). ``'invdist'`` and ``'spacetime'`` stay quiet on a planar
        layout and raise when the flat coordinates are identical or
        collinear.

    Returns
    -------
    EEG : dict
        Updated EEG structure with interpolated channels

    Raises
    ------
    ValueError
        If channels need interpolation and no other channel with a location remains.
    """
    bad_chans = _zero_based_channels(bad_chans, int(EEG["nbchan"]))
    EEG = deepcopy(EEG)
    # set defaults
    method = _normalise_method(method)
    if method not in ('spherical', 'sphericalKang', 'sphericalCRD', 'sphericalfast', 'invdist', 'v4', 'spacetime'):
        raise ValueError(f"Unknown method {method}")
    if t_range is None or np.size(t_range) == 0:
        t_range = (float(EEG['xmin']), float(EEG['xmax']))
    else:
        t_values = np.asarray(t_range, dtype=float).reshape(-1)
        if t_values.size != 2:
            raise ValueError(
                "eeg_interp: t_range must be [start, end] in seconds. "
                "Pass two numbers, or omit t_range to interpolate the whole recording."
            )
        t_range = (float(t_values[0]), float(t_values[1]))
    if params is None:
        if method in ('spherical', 'sphericalfast'):
            params = (0, 4, 7)
        elif method == 'sphericalKang':
            params = (1e-8, 3, 50)
        elif method == 'sphericalCRD':
            params = (1e-5, 4, 500)
    else:
        if len(params) != 3:
            raise ValueError("params must be length-3 tuple")
        method = 'spherical'

    original_data_shape = EEG['data'].shape

    locs = chanlocs_as_list(EEG['chanlocs'])
    EEG['chanlocs'] = locs
    if locs is None or len(locs) == 0:
        raise RuntimeError("Channel locations required for interpolation")
    if 'X' not in locs[0] or 'Y' not in locs[0] or 'Z' not in locs[0]:
        raise RuntimeError("Channel locations required for interpolation")
    # eeg_interp.m lines 106-108: isempty([tmplocs.X]) is an error before the request is read
    if all(_is_empty_coordinate(loc['X']) for loc in locs):
        raise RuntimeError("Channel locations required for interpolation")

    # MATLAB-loaded channel-location structures are commonly object arrays.
    # Normalize them before distinguishing structures from numeric indices.
    candidate_chanlocs = chanlocs_as_list(bad_chans) if isinstance(bad_chans, (dict, list, tuple, np.ndarray)) else []
    if candidate_chanlocs and isinstance(candidate_chanlocs[0], dict):
        bad_chans = candidate_chanlocs

    location_channels = False
    if isinstance(bad_chans, list) and len(bad_chans) == 0:
        bad_idx = []
    elif (
        isinstance(bad_chans, list)
        and len(bad_chans) > 0
        and isinstance(bad_chans[0], dict)
        and 'labels' in bad_chans[0]
        and 'X' in bad_chans[0]
        and 'Y' in bad_chans[0]
        and 'Z' in bad_chans[0]
    ):
        location_channels = True
        EEG, bad_idx = _handle_chanloc_interpolation(EEG, bad_chans)
        locs = EEG['chanlocs']
    elif isinstance(bad_chans, list) and len(bad_chans) > 0 and isinstance(bad_chans[0], str):
        labels = [ch['labels'] for ch in locs]
        bad_idx = [labels.index(lbl) for lbl in bad_chans]
    else:
        bad_idx = sorted(set(bad_chans))

    # If no channels to interpolate, return as-is
    if len(bad_idx) == 0:
        return EEG

    good_idx = [i for i in range(EEG['nbchan']) if i not in bad_idx]
    empty_idx = [i for i in range(EEG['nbchan']) if _is_empty_coordinate(locs[i]['X'])]
    good_idx = [i for i in good_idx if i not in empty_idx]
    bad_idx = [i for i in bad_idx if i not in empty_idx]
    if not bad_idx:
        # eeg_interp.m also stops here (isempty(badchans)), but after it has removed the requested channels
        return EEG

    if not good_idx:
        raise ValueError(
            "eeg_interp: no channel with a location is left to interpolate from. "
            "Leave at least one located channel out of the request. To reorder the "
            "channels, pass the complete list of channel locations instead."
        )

    # drop bad channels
    # data = EEG['data'].copy()
    # data = np.delete(data, bad_idx, axis=0)
    # EEG['data'] = data
    # EEG['nbchan'] = data.shape[0]

    def _norm(ch_ids):
        """Normalize channel coordinates to unit sphere.

        Parameters
        ----------
        ch_ids : list
            List of channel indices.

        Returns
        -------
        ndarray
            Normalized XYZ coordinates (3, n_channels).
        """
        xyz = np.vstack([[locs[i][c] for i in ch_ids] for c in ('X', 'Y', 'Z')])
        rad = np.linalg.norm(xyz, axis=0)
        return xyz / rad

    located = good_idx + bad_idx
    if located and method in ('spherical', 'sphericalKang', 'sphericalCRD', 'sphericalfast'):
        raw = np.vstack([[locs[i][c] for i in located] for c in ('X', 'Y', 'Z')]).astype(float).T
        validate_interpolation_sources(raw, raw[: len(good_idx)], operation='eeg_interp')
    elif located and method in ('invdist', 'v4', 'spacetime'):
        flat = _planar_points(locs, located)
        validate_interpolation_sources(flat, flat[: len(good_idx)], operation='eeg_interp')

    xyz_good = _norm(good_idx)
    xyz_bad = _norm(bad_idx)

    # reshape data to (n_chan, n_timepoints)
    d = EEG['data'].reshape(EEG['nbchan'], -1)

    original_bad_data = d[bad_idx, :].copy()

    if method in ('spherical', 'sphericalKang', 'sphericalCRD', 'sphericalfast'):
        bad_data = _spheric_spline(
            xelec=xyz_good[0],
            yelec=xyz_good[1],
            zelec=xyz_good[2],
            xbad=xyz_bad[0],
            ybad=xyz_bad[1],
            zbad=xyz_bad[2],
            values=d[good_idx, :],
            params=params,
            dtype=dtype,
        )
    elif method in ('invdist', 'v4'):
        bad_data = _planar_v4_interpolate(locs, good_idx, bad_idx, d[good_idx, :])
    else:
        bad_data = _spacetime_interpolate(locs, good_idx, bad_idx, d[good_idx, :])

    bad_data = _restore_outside_time_range(bad_data, original_bad_data, EEG, t_range, location_channels)

    # assemble full data array
    full = np.zeros_like(d)
    full[good_idx, :] = d[good_idx, :]
    full[empty_idx, :] = d[empty_idx, :]
    full[bad_idx, :] = bad_data

    # Restore original data shape (2D for continuous, 3D for epoched)
    if len(original_data_shape) == 2:
        # Original was 2D continuous data
        EEG['data'] = full
    else:
        # Original was 3D epoched data or needs to be 3D
        EEG['data'] = full.reshape(EEG['nbchan'], EEG['pnts'], EEG['trials'])
    if not is_empty_value(EEG.get("icaweights")):
        inputs = EEG.get("icachansind")
        inputs = range(EEG["nbchan"]) if is_empty_value(inputs) else np.asarray(inputs).ravel()
        changed = {
            i
            for i, original in zip(bad_idx, original_bad_data, strict=True)
            if i in inputs and not np.array_equal(full[i], original)
        }
        if changed:
            labels = " ".join(str(locs[i].get("labels") or i + 1) for i in sorted(changed))
            clear_ica(EEG)
            logger.warning(
                "eeg_interp: ICA decomposition removed because interpolated channel(s) were used to compute it: %s. "
                "Subtract components before interpolating, or compute the ICA again.",
                labels,
            )
    return EEG


def _sample_times_ms(EEG: dict, pnts: int) -> np.ndarray:
    if "times" not in EEG or EEG["times"] is None:
        raise ValueError(
            "eeg_interp: EEG.times is missing, so the time range cannot be applied. "
            "Run eeg_checkset so the dataset has one time value per sample."
        )
    values = np.asarray(EEG["times"], dtype=float).reshape(-1)
    if values.size != pnts:
        raise ValueError(
            f"eeg_interp: EEG.times has {values.size} values but EEG.pnts is {pnts}. "
            "Run eeg_checkset so times has one value per sample."
        )
    return values


def _restore_outside_time_range(bad_data, original_bad_data, EEG, t_range, location_channels):
    if location_channels:
        return bad_data
    start = float(t_range[0])
    end = float(t_range[1])
    if start == float(EEG["xmin"]) and end == float(EEG["xmax"]):
        return bad_data
    pnts = int(EEG["pnts"])
    times_ms = _sample_times_ms(EEG, pnts)
    outside = (times_ms < start * 1000.0) | (times_ms > end * 1000.0)
    if not np.any(outside):
        return bad_data
    restored = np.array(bad_data, dtype=float, copy=True).reshape(len(bad_data), pnts, -1)
    original = np.asarray(original_bad_data, dtype=float).reshape(len(bad_data), pnts, -1)
    restored[:, outside, :] = original[:, outside, :]
    return restored.reshape(len(bad_data), -1)


def _normalise_method(method):
    if not isinstance(method, str):
        return method
    method_lookup = {
        'spherical': 'spherical',
        'sphericalkang': 'sphericalKang',
        'sphericalcrd': 'sphericalCRD',
        'sphericalfast': 'sphericalfast',
        'invdist': 'invdist',
        'v4': 'v4',
        'spacetime': 'spacetime',
    }
    return method_lookup.get(method.lower(), method)


def _planar_v4_interpolate(locs, good_idx, bad_idx, values):
    """Biharmonic spline of MATLAB ``griddata(..., 'v4')`` on the 2-D positions (eeg_interp.m lines 289-308)."""
    good_points = _planar_points(locs, good_idx)
    bad_points = _planar_points(locs, bad_idx)
    _reject_merged_sources(locs, good_idx, good_points)
    # eeg_interp.m solves this system once per sample; the matrix is the same for all of them
    weights = np.linalg.solve(_v4_green(good_points, good_points), np.asarray(values, dtype=float))
    return finite_matmul(_v4_green(bad_points, good_points), weights)


def _v4_green(first, second):
    # MATLAB gdatav4: g = d.^2 .* (log(d) - 1), with g = 0 where d == 0
    d = np.hypot(first[:, None, 0] - second[None, :, 0], first[:, None, 1] - second[None, :, 1])
    with np.errstate(divide='ignore', invalid='ignore'):
        g = d**2 * (np.log(d) - 1)
    g[d == 0] = 0
    return g


def _reject_merged_sources(locs, good_idx, good_points):
    if len(good_points) < 2:
        return
    # MATLAB griddata (mergepoints2D) averages source pairs strictly within this per-axis tolerance
    tolerance = np.spacing(0.5 * np.ptp(good_points, axis=0)) ** (1.0 / 3.0)
    close = np.all(np.abs(good_points[:, None, :] - good_points[None, :, :]) < tolerance, axis=2)
    np.fill_diagonal(close, False)
    if not np.any(close):
        return
    first, second = np.argwhere(close)[0]
    first_label = locs[good_idx[first]].get('labels') or str(good_idx[first] + 1)
    second_label = locs[good_idx[second]].get('labels') or str(good_idx[second] + 1)
    raise ValueError(
        f"eeg_interp: channels '{first_label}' and '{second_label}' have the same 2-D position, "
        "so the method 'invdist' has no unique solution. "
        "Remove one of them, correct its location, or use the method 'spherical'."
    )


def _spacetime_interpolate(locs, good_idx, bad_idx, values):
    """Match EEGLAB's nearest-neighbor space/time interpolation path."""
    good_points_2d = _planar_points(locs, good_idx)
    bad_points_2d = _planar_points(locs, bad_idx)
    n_time = values.shape[1]
    times = np.arange(1, n_time + 1)

    good_points = np.column_stack(
        [
            np.tile(good_points_2d[:, 0], n_time),
            np.tile(good_points_2d[:, 1], n_time),
            np.repeat(times, len(good_idx)),
        ]
    )
    bad_points = np.column_stack(
        [
            np.tile(bad_points_2d[:, 0], n_time),
            np.tile(bad_points_2d[:, 1], n_time),
            np.repeat(times, len(bad_idx)),
        ]
    )
    flattened = values.reshape(-1, order='F')
    interpolated = griddata(good_points, flattened, bad_points, method='nearest')
    return interpolated.reshape(len(bad_idx), n_time, order='F')


def _planar_points(locs, indices):
    points = []
    for index in indices:
        theta, radius = _theta_radius(locs[index])
        points.append((radius * np.sin(theta), radius * np.cos(theta)))
    return np.asarray(points, dtype=float)


def _theta_radius(chanloc):
    theta = chanloc.get('theta')
    radius = chanloc.get('radius')
    if not _is_empty_coordinate(theta) and not _is_empty_coordinate(radius):
        return float(np.deg2rad(float(theta))), float(radius)

    x = float(chanloc.get('X', np.nan))
    y = float(chanloc.get('Y', np.nan))
    if np.isnan(x) or np.isnan(y):
        raise RuntimeError("Channel theta/radius or X/Y locations required for planar interpolation")
    return float(np.arctan2(y, x)), float(np.sqrt(x * x + y * y))


def _is_empty_coordinate(value):
    if value is None:
        return True
    if isinstance(value, np.ndarray):
        return value.size == 0 or np.isnan(value).all()
    if isinstance(value, list):
        return len(value) == 0
    try:
        return bool(np.isnan(value))
    except TypeError:
        return False


def _handle_chanloc_interpolation(EEG, new_chanlocs):
    """Handle interpolation when bad_chans is provided as a list of chanloc.

    structures.

    Returns
    -------
    EEG : potentially modified EEG structure

    bad_idx : list of indices to interpolate
    """
    current_locs = EEG['chanlocs']
    current_labels = [ch['labels'] for ch in current_locs]
    # New channels keep the precision of the data: single precision samples stay single precision.
    data_dtype = np.asarray(EEG['data']).dtype
    if not np.issubdtype(data_dtype, np.floating):
        data_dtype = np.dtype('float64')
    new_labels = [ch['labels'] for ch in new_chanlocs]

    if current_labels == new_labels:
        return EEG, []

    current_set = set(current_labels)
    new_set = set(new_labels)
    # eeg_interp.m keeps the recorded locations when only the channel order changes.
    if current_set == new_set and len(current_labels) == len(new_labels) == len(current_set):
        by_label = {loc['labels']: loc for loc in current_locs}
        new_chanlocs = [by_label[label] for label in new_labels]

    overlap = current_set.intersection(new_set)

    # Empty ICA indices mean all original channels, before any additions or reordering.
    if not is_empty_value(EEG.get('icaweights')) and is_empty_value(EEG.get('icachansind')):
        EEG['icachansind'] = np.arange(EEG['nbchan'])
        if isinstance(EEG.get('chaninfo'), dict):
            EEG['chaninfo']['icachansind'] = EEG['icachansind']

    # No overlap - append new channels
    if len(overlap) == 0:
        # Add new channels to data array (initialize with zeros)
        original_shape = EEG['data'].shape
        if len(original_shape) == 3:  # epoched data
            new_data = np.zeros(
                (EEG['nbchan'] + len(new_chanlocs), original_shape[1], original_shape[2]), dtype=data_dtype
            )
            new_data[: EEG['nbchan'], :, :] = EEG['data']
        else:  # continuous data
            new_data = np.zeros((EEG['nbchan'] + len(new_chanlocs), original_shape[1]), dtype=data_dtype)
            new_data[: EEG['nbchan'], :] = EEG['data']

        EEG['data'] = new_data
        EEG['chanlocs'].extend(new_chanlocs)

        # The bad indices are the newly added channels
        bad_idx = list(range(EEG['nbchan'], EEG['nbchan'] + len(new_chanlocs)))
        EEG['nbchan'] = len(EEG['chanlocs'])

        return EEG, bad_idx

    # Reorder recorded channels and fill any missing channels.
    elif current_set.issubset(new_set):
        old_to_new_idx = {}
        for i, label in enumerate(current_labels):
            new_idx = new_labels.index(label)
            old_to_new_idx[i] = new_idx

        original_shape = EEG['data'].shape
        if len(original_shape) == 3:  # epoched data
            new_data = np.zeros((len(new_chanlocs), original_shape[1], original_shape[2]), dtype=data_dtype)
            for old_idx, new_idx in old_to_new_idx.items():
                new_data[new_idx, :, :] = EEG['data'][old_idx, :, :]
        else:  # continuous data
            new_data = np.zeros((len(new_chanlocs), original_shape[1]), dtype=data_dtype)
            for old_idx, new_idx in old_to_new_idx.items():
                new_data[new_idx, :] = EEG['data'][old_idx, :]

        EEG['data'] = new_data
        EEG['chanlocs'] = new_chanlocs.copy()
        EEG['nbchan'] = len(new_chanlocs)

        # Handle ICA channel indices update (equivalent to MATLAB lines 174-189)
        if EEG.get('icasphere') is not None and hasattr(EEG['icasphere'], '__len__') and len(EEG['icasphere']) > 0:
            if (
                EEG.get('icachansind') is not None
                and hasattr(EEG['icachansind'], '__len__')
                and len(EEG['icachansind']) > 0
            ):
                if hasattr(EEG['icachansind'], 'tolist'):
                    icachansind = EEG['icachansind'].tolist()
                else:
                    icachansind = list(EEG['icachansind'])

                # Create sort index equivalent to MATLAB's [~, sorti] = sort(neworder)
                # This maps from old position to new position in the sorted order
                updated_icachansind = []
                for old_ica_idx in icachansind:
                    if old_ica_idx in old_to_new_idx:
                        new_pos = old_to_new_idx[old_ica_idx]
                        updated_icachansind.append(new_pos)

                EEG['icachansind'] = np.asarray(updated_icachansind, dtype=int)
                EEG.setdefault('chaninfo', {})['icachansind'] = EEG['icachansind'].copy()

        # Bad indices are all positions that don't have existing data
        existing_new_indices = set(old_to_new_idx.values())
        bad_idx = [i for i in range(len(new_chanlocs)) if i not in existing_new_indices]

        # EEGLAB remaps one-based DIPFIT indices only for a complete reorder.
        dipfit = EEG.get('dipfit')
        if not bad_idx and len(current_labels) == len(new_labels) and isinstance(dipfit, dict):
            selection = dipfit.get('chansel')
            chansel = np.asarray(selection)
            if chansel.size and np.issubdtype(chansel.dtype, np.number):
                remapped = np.array([old_to_new_idx[c - 1] + 1 for c in chansel.flat]).reshape(chansel.shape)
                dipfit['chansel'] = remapped if isinstance(selection, np.ndarray) else remapped.tolist()

        return EEG, bad_idx

    else:
        # Partial overlap case - not clearly specified in requirements
        # Default to treating new_chanlocs as the channels to interpolate
        bad_idx = []
        for i, new_ch in enumerate(new_chanlocs):
            if new_ch['labels'] in current_labels:
                bad_idx.append(current_labels.index(new_ch['labels']))

        return EEG, bad_idx


def spheric_spline(xelec, yelec, zelec, xbad, ybad, zbad, values, params, dtype='float32'):
    """Perform spherical spline interpolation.

    Parameters
    ----------
    xelec, yelec, zelec : array-like
        Coordinates of good electrodes. Identical or collinear positions
        raise ``ValueError``. Planar positions warn.
    xbad, ybad, zbad : array-like
        Coordinates of bad electrodes to interpolate.
    values : ndarray
        Data values at good electrodes.
    params : tuple
        Interpolation parameters (lambda, m, maxn).
    dtype : str or dtype, optional
        Data type for computation.

    Returns
    -------
    ndarray
        Interpolated values at bad electrode positions.
    """
    validate_electrode_positions(
        np.column_stack((np.ravel(xelec), np.ravel(yelec), np.ravel(zelec))),
        operation='spheric_spline',
    )
    return _spheric_spline(xelec, yelec, zelec, xbad, ybad, zbad, values, params, dtype)


def _spheric_spline(xelec, yelec, zelec, xbad, ybad, zbad, values, params, dtype='float32'):
    dtype = np.dtype(dtype)
    # values: (n_good, n_points)
    Gelec = computeg(xelec, yelec, zelec, xelec, yelec, zelec, params)
    Gsph = computeg(xbad, ybad, zbad, xelec, yelec, zelec, params)

    # Match MATLAB: mean across all values (not just axis=1)
    # mean across the first dimension
    meanvalues = values.mean(axis=0, dtype=dtype)  # scalar mean across all dimensions
    values = values.astype(dtype)
    values = values - meanvalues  # subtract scalar mean

    # Add zero row like MATLAB
    values = np.vstack([values, np.zeros((1, values.shape[1]))])

    lam = params[0]
    A = np.vstack([Gelec + np.eye(Gelec.shape[0]) * lam, np.ones((1, Gelec.shape[0]))])
    with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
        # Matches MATLAB numerically; NumPy may warn inside finite pseudo-inverse matmuls.
        C = pinv(A) @ values
        allres = Gsph @ C
    # Add mean back like MATLAB: repmat(meanvalues, [size(allres,1) 1])
    allres = allres + meanvalues
    return allres


def computeg(x, y, z, xelec, yelec, zelec, params):
    """Compute spherical spline basis functions.

    Parameters
    ----------
    x, y, z : array-like
        Coordinates of points to evaluate.
    xelec, yelec, zelec : array-like
        Coordinates of electrode positions.
    params : tuple
        Parameters (lambda, m, maxn).

    Returns
    -------
    ndarray
        Basis function values.
    """
    # x,y,z are points to interpolate; xelec,... electrode locations
    X = x.ravel()[:, None]
    Y = y.ravel()[:, None]
    Z = z.ravel()[:, None]
    E = 1 - np.sqrt((X - xelec[None, :]) ** 2 + (Y - yelec[None, :]) ** 2 + (Z - zelec[None, :]) ** 2)

    m, maxn = params[1], int(params[2])
    g = np.zeros((E.shape[0], E.shape[1]))
    for n in range(1, maxn + 1):
        Pn = lpmv(0, n, E)  # shape (E.shape)
        g += ((2 * n + 1) / (n**m * (n + 1) ** m)) * Pn

    return g / (4 * np.pi)


def _zero_based_channels(bad_elec, nbchan):
    if isinstance(bad_elec, dict):
        return bad_elec
    if isinstance(bad_elec, np.ndarray) and bad_elec.dtype == object:
        bad_elec = bad_elec.reshape(-1).tolist()
    if isinstance(bad_elec, (list, tuple)) and bad_elec and isinstance(bad_elec[0], (dict, str)):
        return list(bad_elec) if isinstance(bad_elec, tuple) else bad_elec
    values = np.asarray([] if bad_elec is None else bad_elec)
    if values.size == 0:
        return []
    if values.dtype.kind not in {"i", "u", "f"}:
        return bad_elec
    flat = values.astype(float, copy=False).reshape(-1)
    if np.any(~np.isfinite(flat)) or np.any(flat != np.trunc(flat)):
        raise ValueError(
            f"eeg_interp: channel indices must be whole numbers from 1 to {nbchan}. Channel 1 is the first channel."
        )
    indices = flat.astype(int)
    outside = indices[(indices < 1) | (indices > nbchan)]
    if outside.size:
        raise ValueError(
            f"eeg_interp: channel index {int(outside[0])} is outside 1..{nbchan}. Channel 1 is the first channel."
        )
    return (indices - 1).tolist()
