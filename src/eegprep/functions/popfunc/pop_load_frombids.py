"""Module for loading EEG data from BIDS datasets."""

import os
import copy
from typing import Dict, Any, Tuple, Union, Optional
import logging
import warnings
from eegprep.plugins.EEG_BIDS.bids import (
    layout_for_fpath,
    layout_get_lenient,
    metadata_for_bids_file,
    query_for_adjacent_fpath,
    root_for_fpath,
)
from eegprep.plugins.EEG_BIDS.coords import (
    bids_coordsystem_orientation,
    chanloc_has_coords,
    chanlocs_to_coords,
    clear_chanloc,
    coords_ALS_to_angular,
    coords_RAS_to_ALS,
    coords_to_mm,
)
from eegprep.plugins.EEG_BIDS.montage import apply_montage_inference
from eegprep.plugins.EEG_BIDS.raw import load_raw_eeg_file
from eegprep.plugins.EEG_BIDS.sidecar import read_bids_json, read_bids_table
from eegprep.extras import import_optional_dependency
from eegprep.functions.adminfunc.eeg_checkset import _matlab_num2str, eeg_checkset
from eegprep.functions.miscfunc.matlab_inputs import is_matlab_empty
from eegprep.functions.miscfunc.misc import ExceptionUnlessDebug
from eegprep.plugins.dipfit._utils import packaged_dipfit_file

import numpy as np
from scipy.io import loadmat

logger = logging.getLogger(__name__)


# bids_importeventfile.m:14 and pop_importbids.m:181 default the type column to value.
event_type_columns = ['value', 'trial_type', 'type', 'event_type', 'HED', 'code']


def _label_column_as_trial_type(events):
    for name in ("trial_type", "type"):
        matches = [column for column in events.columns if column.lower() == name]
        if matches:
            source = name if name in matches else matches[0]
            # A spare type field would overwrite the selected labels when extra fields are added.
            if source != "type":
                events = events.drop(columns="type", errors="ignore")
            return events.rename(columns={source: "trial_type"})
    return events


def _event_type_text(value: Any) -> Any:
    if value is None:
        return ""
    if isinstance(value, (str, np.str_)):
        return "" if str(value).strip().lower() == "nan" else value
    try:
        if np.isnan(value):
            return ""
    except TypeError:
        return value
    return value


# a list of column names that we interpret to contain event timing information
event_timing_columns = ['onset', 'duration', 'sample']

_MERGE_TOLERANCE_SAMPLES = 0.5
_MISSING_COORD_FIELDS = ('theta', 'radius', 'X', 'Y', 'Z', 'sph_theta', 'sph_phi', 'sph_radius')


def _blank_numeric(numeric_null: Any) -> Any:
    if isinstance(numeric_null, np.ndarray):
        return np.array(numeric_null, copy=True)
    return numeric_null


def _fill_missing_coordinates(chanlocs: Any, numeric_null: Any) -> None:
    if chanlocs is None:
        return
    for record in chanlocs:
        if not isinstance(record, dict):
            continue
        for field in _MISSING_COORD_FIELDS:
            if record.get(field) is None:
                record[field] = _blank_numeric(numeric_null)


def pop_load_frombids(
    filename: str,
    *,
    bidsmetadata: bool = True,
    bidschanloc: bool = True,
    bidsevent: Union[bool, str] = 'replace',
    eventtype: Optional[str] = None,
    infer_locations: Union[bool, str, None] = None,
    dtype: np.dtype = np.float32,
    numeric_null: Any = np.array([]),
    return_report: bool = False,
    verbose: bool = True,
) -> Dict[str, Any] | Tuple[Dict[str, Any], Dict[str, Any]]:
    """Load an EEG data file of a supported format from a BIDS dataset.

    Supported formats are EDF, BDF, BrainVision, and EEGLAB SET. EDF and BDF
    are decoded without an optional library, with the calibration and events
    of ``pop_biosig``. BrainVision headers, including vectorized
    data, are read with ``pop_loadbv``. The dataset reference stays
    ``common``; a BIDS ``EEGReference`` value is stored with the rest of the
    sidecar in ``EEG["etc"]["BIDS"]``.

    Parameters
    ----------
    filename : str
        Path to the EEG data file in a BIDS dataset.
    bidsmetadata : bool
        Whether to override any metadata in the EEG file with
        metadata from BIDS.
    bidschanloc : bool
        Whether to override any channel information (incl. locations)
        in the EEG file with channel information from BIDS.
    bidsevent : bool or str
        Whether to load in and override any event data in the EEG file with
        event data from BIDS. Can be one of the following:

        * ``"replace"``/``True``: replace events from EEG file with those from
          the BIDS event file. A file with no usable rows leaves no events.
        * ``"merge"``: keep file events and add BIDS events that do not
          match an existing event by type and latency within 0.5 sample.
        * ``"append"``: append events from the BIDS event file to those from
          the EEG file. This mode can result in duplicate events; use with
          caution.
        * ``False``/``None``: do not load events from BIDS; keep those from the
          EEG file.
    eventtype : str or None
        Optionally the column name in the BIDS events file to use for event
        types. With ``eventtype="trial_type"``, each file uses ``trial_type``
        first, then ``type`` if absent, ignoring header case. If no column
        is specified, the importer infers it.
    infer_locations : bool or str or None
        Whether to infer channel locations if necessary from the
        channel labels (if 10-20 labeling system).

        * ``True``: infer locations from channel labels and override existing
          locations if any.
        * ``False``: leave locations as-is, even if missing.
        * ``None``: infer only if no channels have locations.
        * ``str``: filename of a locations file to infer locations from. See
          files in ``resources/montages``; this can disambiguate alternative
          montages that use the same naming system.

        If lookup runs with no existing positions, labels lose the first
        hyphen and everything after it (e.g., ``Cz-REF`` becomes ``Cz``).
        The suffix stays for EGI recordings identified by the loaded
        metadata and when overriding existing positions.
    dtype : np.dtype
        The data type to use for the EEG data. With ``option_single`` set (the
        default), the returned data are single precision whatever this
        argument is; call ``pop_editoptions(option_single=0)`` first to get
        ``float64``.
    numeric_null : Any
        The value to use for empty numeric fields in the EEG data.

        The default is ``np.array([])`` for MATLAB/pop_loadset compatibility.
    return_report : bool
        whether to return an import report dictionary as a second output
    verbose : bool
        whether to log verbose output

    Returns
    -------
    EEG : dict
        A dictionary containing the EEG data and metadata.
        After an event import, ``EEG["urevent"]`` keeps the rows in
        ``events.tsv`` order, after the recording's events in ``"merge"``
        and ``"append"`` modes. ``EEG["event"]`` is sorted by latency, with
        ties in their original order. Each ``event["urevent"]`` points to the
        original row, counting from 0 in EEGPrep and 1 in EEGLAB.
    Report : dict, optional
        optionally the import report to return, if desired.
    """
    report = {
        'Warnings': [],
        'Errors': [],
    }

    def warning(msg: str):
        logger.warning(msg)
        report['Warnings'].append(msg)

    def error(msg: str):
        logger.error(msg)
        report['Errors'].append(msg)

    _path, ext = os.path.splitext(filename)
    ext = ext.lower()

    root = root_for_fpath(filename)

    if verbose:
        logger.info(f"Loading EEG data from {filename}...")
    basename = os.path.basename(filename)
    EEG, Fs, raw_report = load_raw_eeg_file(filename, dtype=dtype)
    if not isinstance(EEG.get("etc"), dict):
        EEG["etc"] = {}
    report.update(raw_report)

    # EEGLAB checks SET labels before bids_importchanlocs reads the channel table.
    repaired_labels = []
    if ext == ".set":
        empty_label = False
        for i, channel in enumerate(EEG["chanlocs"]):
            label = channel["labels"]
            if is_matlab_empty(label):
                channel["labels"] = f"E{i + 1}"
                empty_label = True
            elif isinstance(label, (int, float, np.integer, np.floating)):
                channel["labels"] = "E" + _matlab_num2str(label)
            else:
                continue
            repaired_labels.append(i)
        if empty_label:
            warning("channel labels should not be empty, creating unique labels")

    report['EEGFileHadLocations'] = sum(chanloc_has_coords(ch) for ch in EEG['chanlocs'])
    report['ChanlocsFrom'] = os.path.relpath(filename, root)
    report['EEGFileHadEvents'] = len(EEG['event'])
    report['EventsFrom'] = os.path.relpath(filename, root)

    metadata: Dict[str, Any] = {}
    if bidsmetadata:
        if verbose:
            logger.info("  applying BIDS metadata...")
        bids = import_optional_dependency("bids", feature="pop_load_frombids")
        layout: bids.BIDSLayout = layout_for_fpath(filename)
        metadata = metadata_for_bids_file(layout, filename, include_entities=True)

        # pop_importbids.m:735 stores the participants.tsv text, which has the sub- prefix.
        subject = metadata.get('subject')
        EEG['subject'] = f'sub-{subject}' if subject else ''
        if EEG['ref'] == 'unknown':
            EEG['ref'] = metadata.get('EEGReference', 'unknown')
        EEG['etc']['BIDS'] = metadata

    if bidschanloc:
        bids = import_optional_dependency("bids", feature="pop_load_frombids")
        layout: bids.BIDSLayout = layout_for_fpath(filename)

        query_entities = query_for_adjacent_fpath(filename, suffix='channels', extension='.tsv')
        # retrieve the list of all such files
        channel_file_list = layout_get_lenient(
            layout,
            **query_entities,
            return_type='object',
            tolerate_missing=('desc', 'task', 'run'),
            expect_one=True,
        )
        if len(channel_file_list) > 1:
            warning(
                f"Found multiple BIDS channel files for {filename}: "
                f"{', '.join([fo.filename for fo in channel_file_list])}. "
                f"Using the first one only."
            )
        orig_labels = [cl['labels'] for cl in EEG['chanlocs']]
        for fo in channel_file_list:
            if verbose:
                logger.info(f"  applying BIDS channel locations from {fo.filename}...")
            report['ChanlocsFrom'] = os.path.relpath(fo.path, root)
            chans = read_bids_table(fo.path, text_columns=('name', 'reference'))

            # Only repaired labels need the table name by row before matching metadata by name.
            for i in repaired_labels:
                if i < len(chans):
                    orig_labels[i] = EEG["chanlocs"][i]["labels"] = chans.iloc[i]["name"]

            # this is used to override the type (e.g. 'EEG', 'EOG', 'ECG', etc.) and the ref (if present)
            notfound = []
            notype = False
            has_ref = 'reference' in chans.columns
            for ch in chans.iloc:
                lab = ch['name']
                if lab not in orig_labels:
                    notfound.append(lab)
                    continue
                idx = orig_labels.index(lab)

                try:
                    typ = ch['type']
                except KeyError:
                    notype = True
                else:
                    EEG['chanlocs'][idx]['type'] = typ

                if has_ref:
                    ref = ch['reference']
                    # A missing reference can be NaN or the literal text 'n/a'.
                    if isinstance(ref, str) and ref.strip() not in ('', 'n/a'):
                        EEG['chanlocs'][idx]['ref'] = ref.strip()
            if notfound:
                nf = [str(n) for n in notfound]
                warning(
                    f"Channels {','.join(nf)} from BIDS file {fo.filename} not found in EEG data structure; skipping."
                )
            if notype:
                warning(f"Channels in BIDS file {fo.filename} do not have a 'type' column; not overriding.")

            break

        query_entities = query_for_adjacent_fpath(filename, suffix='electrodes', extension='.tsv')
        # retrieve the list of all such files
        elec_file_list = layout_get_lenient(
            layout,
            **query_entities,
            return_type='object',
            tolerate_missing=('desc', 'task', 'run'),
            expect_one=True,
        )
        if len(elec_file_list) > 1:
            warning(
                f"Found multiple BIDS electrode files for {filename}: "
                f"{', '.join([fo.filename for fo in elec_file_list])}. "
                f"Using the first one only."
            )
            elec_file_list = elec_file_list[:1]
        for elec_fo in elec_file_list:
            if verbose:
                logger.info(f"  applying BIDS electrode locations from {elec_fo.filename}...")
            report['ElectrodesFrom'] = os.path.relpath(elec_fo.path, root)
            elecs = read_bids_table(elec_fo.path, text_columns=('name',))

            query_entities = query_for_adjacent_fpath(elec_fo.path, suffix='coordsystem', extension='.json')
            coordsystem_file_list = layout_get_lenient(
                layout,
                **query_entities,
                return_type='object',
                tolerate_missing=('desc', 'task', 'run', 'space'),
                expect_one=True,
            )
            if len(coordsystem_file_list) > 1:
                warning(
                    f"Found multiple BIDS coordsystem files for {elec_fo.filename}: "
                    f"{', '.join([fo.filename for fo in coordsystem_file_list])}. "
                    f"Using the first one only."
                )
                coordsystem_file_list = coordsystem_file_list[:1]
            if not coordsystem_file_list:
                # if it's a .set study, then we assume ALS for the chanlocs, otherwise RAS
                coord_system = 'ALS' if ext == '.set' else 'RAS'
                coord_units = 'guess'
                warning(
                    f"Found no BIDS coordsystem files for {elec_fo.filename}; your "
                    f"dataset is not fully BIDS-compliant. Assuming coordinate "
                    f"system {coord_system!r} and guessing units from the data."
                )
            else:
                for coordsystem_fo in coordsystem_file_list:
                    if verbose:
                        logger.info(f"  applying BIDS coordsystem from {coordsystem_fo.filename}...")
                    report['CoordsystemFrom'] = os.path.relpath(coordsystem_fo.path, root)
                    content = read_bids_json(coordsystem_fo.path)
                    EEG['etc']['BIDSCoordsystem'] = content
                    coord_system_name = content.get('EEGCoordinateSystem')
                    coord_system = bids_coordsystem_orientation(content)  # None: no orientation to read
                    coord_units = content.get(
                        'EEGCoordinateUnits', 'guess'
                    ).lower()  # default to 'guess' if not specified
                    if coord_units == 'n/a':
                        coord_units = 'guess'
                    break

            # guess the coordinate units if not specified
            coords = np.stack((elecs['x'].to_numpy(), elecs['y'].to_numpy(), elecs['z'].to_numpy()), axis=1)

            guess_units = coord_units == 'guess'

            if guess_units:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    max_coord = np.nanmax(np.abs(coords))
                if not np.isnan(max_coord):
                    # All three limits represent the same length of 0.2 m.
                    if max_coord < 0.2:
                        coord_units = 'm'
                    elif max_coord < 20:
                        coord_units = 'cm'
                    elif max_coord < 200:
                        coord_units = 'mm'
                    else:
                        coord_units = ''
                else:
                    coord_units = ''
                if verbose:
                    logger.info(f"  inferred coordinate units to be in {coord_units!r}...")

            report['OriginalCoordUnits'] = coord_units
            report['CoordUnitsWereGuessed'] = guess_units

            if coord_units == '':
                warning(
                    f"Coordinate units for {elec_fo.filename} could not be inferred "
                    f"or were invalid; not overriding channel locations."
                )
            elif coord_system is None:
                warning(
                    f"Coordinate system {coord_system_name!r} in {report['CoordsystemFrom']} has no "
                    f"orientation in the BIDS coordinate-systems appendix; not "
                    f"overriding channel locations."
                )
            else:
                chaninfo = EEG.get("chaninfo")
                if not isinstance(chaninfo, dict):
                    chaninfo = {}
                    EEG["chaninfo"] = chaninfo
                # eeg_checkchanlocs.m default nose direction is +X.
                if chaninfo.get("nosedir", "+X") != "+X":
                    warning(
                        f"Converting to the coordinate system {coord_system} of "
                        f"the EEG data file is not supported by this importer. "
                        f"Setting to +X and clearing existing coordinates."
                    )
                    # override nosedir and wipe existing chanlocs, if any
                    EEG['chaninfo']['nosedir'] = '+X'  # set to +X for AJS coordinate system
                    for ch in EEG['chanlocs']:
                        clear_chanloc(ch, numeric_null)

                # convert to mm (EEGLAB's internal unit)
                coords = coords_to_mm(coords, coord_units)
                if coord_system == 'RAS':
                    coords = coords_RAS_to_ALS(coords)

                sph_theta, sph_phi, sph_radius, polar_theta, polar_radius = coords_ALS_to_angular(coords)

                notfound = []
                num_updated = 0
                for k, ch in enumerate(elecs.iloc):
                    lab = ch['name']
                    if lab not in orig_labels:
                        notfound.append(lab)
                        continue
                    idx = orig_labels.index(lab)

                    # assign the coordinates (note we always assume AJS)
                    xyz = coords[k]

                    rec = EEG['chanlocs'][idx]
                    if np.any(np.isnan(xyz)):
                        continue  # invalid, nothing to do
                    num_updated += 1
                    rec['X'] = xyz[0]
                    rec['Y'] = xyz[1]
                    rec['Z'] = xyz[2]
                    # also regenerate the angular coordinates
                    rec['sph_theta'] = sph_theta[k]
                    rec['sph_phi'] = sph_phi[k]
                    rec['sph_radius'] = sph_radius[k]
                    rec['theta'] = polar_theta[k]
                    rec['radius'] = polar_radius[k]
                if notfound:
                    warning(
                        f"Electrodes {','.join(notfound)} from BIDS file {elec_fo.filename} "
                        f"not found in EEG data structure; skipping."
                    )
                if num_updated:
                    logger.info(
                        f"Updated {num_updated} channel locations from BIDS file {elec_fo.filename} "
                        f"into the EEG data structure."
                    )
                    report['NumUpdatedChanlocs'] = num_updated
                    report['NotfoundChanlocs'] = notfound

    if bidsevent:
        bids = import_optional_dependency("bids", feature="pop_load_frombids")
        layout: bids.BIDSLayout = layout_for_fpath(filename)

        query_entities = query_for_adjacent_fpath(filename, suffix='events', extension='.tsv')
        try:
            # retrieve the list of all such files
            events_file_list = layout_get_lenient(
                layout, **query_entities, return_type='object', tolerate_missing=('desc',)
            )
            for fo in events_file_list:
                if verbose:
                    logger.info(f"  applying BIDS events from {fo.filename}...")
                report['EventsFrom'] = os.path.relpath(fo.path, root)
                # Parsing onset text directly avoids rounding below a sample boundary before epoching.
                events = read_bids_table(fo.path, dtype={'onset': str})
                if eventtype == 'trial_type':
                    events = _label_column_as_trial_type(events)

                try:
                    # opportunistically look for the 'sample' column, which may be present in some files
                    # seen in the wild
                    ev_lats = np.asarray(events['sample'].to_numpy(), dtype=float)
                    if ev_lats.size == 0 or np.all(np.isnan(ev_lats)):
                        raise ValueError(f"sample column in {fo.filename} is all NaN; falling back to onsets.")
                    # bids_importeventfile.m keeps the fraction of sample; rows without a sample are unchanged (#1494).
                    match_lats = ev_lats + 1
                    whole_lats = ev_lats.astype(int)
                    ev_lats = np.where(np.isnan(ev_lats), whole_lats, ev_lats)
                    report['EventTimingSource'] = 'sample'
                except (KeyError, ValueError):
                    # otherwise get it from the onsets, which is expected to be always present
                    try:
                        # eeg_checkset.m eventconsistency removes events with missing latencies.
                        events = events.dropna(subset=['onset'])
                        onsets = events['onset'].to_numpy(dtype=float)
                    except (KeyError, ValueError):
                        raise ValueError(
                            f"Your BIDS file {fo.filename} does not contain "
                            f"the required 'onset' column for events and therefore "
                            f"does not conform to the BIDS standard; to fall back "
                            f"to the events present in the EEG file itself (if any), "
                            f"pass the bidsevent=False option "
                            f"when using pop_load_frombids, or equivalently "
                            f"ApplyEvents=False when using  bids_preproc()."
                        )
                    report['EventTimingSource'] = 'onset'
                    # bids_importeventfile.m:64 keeps fractional samples before the shared +1.
                    ev_lats = onsets * Fs
                    match_lats = ev_lats + 1
                # convert to 1-based indexes for MATLAB compat
                ev_lats = ev_lats + 1

                try:
                    durations = events['duration'].to_numpy(dtype=float)
                except KeyError:
                    # fall back to zero duration
                    durations = np.zeros(len(ev_lats), dtype=float)
                # bids_importeventfile.m:68 stores duration*srate, including 0 and NaN.
                ev_durs = Fs * durations

                # set of column names that we've already carried over into the
                # event data structure
                used_columns = list(event_timing_columns)

                if eventtype:
                    # restrict to the specified event type only
                    probe_columns = [eventtype]
                    # bids_importeventfile.m:55 renames a lone type column before it looks for eventtype.
                    if eventtype != 'type' and 'type' in events and 'trial_type' not in events:
                        events = events.rename(columns={'type': 'trial_type'})
                else:
                    probe_columns = event_type_columns

                for candidate_column in probe_columns:
                    try:
                        # preferred column for the event type
                        ev_types = events[candidate_column].to_numpy()
                        report['EventSourceColumn'] = candidate_column
                        EEG['etc']['event_column'] = candidate_column
                        used_columns.append(candidate_column)
                        break
                    except KeyError:
                        # not found
                        continue
                else:
                    warning(
                        f"Your BIDS file {fo.filename} does not appear to contain "
                        f"a column coding for the event type ({','.join(probe_columns)}), "
                        f"so no event label is read from it. To avoid importing these dummy events and use only "
                        f"the events in the EEG file itself (if any), pass the "
                        f"bidsevent=False option when using pop_load_frombids, "
                        f"or equivalently ApplyEvents=False when using bids_preproc()."
                    )
                    ev_types = np.full_like(ev_lats, '', dtype=object)

                ev_types = [_event_type_text(typ) for typ in ev_types]

                # this does not in
                extra_columns = sorted(set(events.columns) - set(used_columns))
                ev_extra = {col: events[col].to_numpy() for col in extra_columns}

                for col in list(ev_extra):
                    try:
                        if np.all(np.isnan(ev_extra[col])):
                            del ev_extra[col]
                    except Exception:
                        pass

                if report['EventTimingSource'] == 'sample':
                    # bids_importeventfile.m:70-78 keeps one-based samples and leaves missing values empty.
                    ev_extra['sample'] = [
                        _blank_numeric(numeric_null) if np.isnan(value) else value + 1
                        for value in events['sample'].to_numpy(dtype=float)
                    ]

                # filter out any events that are already in the EEG data structure itself
                # noinspection PyBroadException
                try:
                    if bidsevent in ('replace', True):
                        if len(events) == 0 and (num_cleared := len(EEG['event'])):
                            warning(
                                f"{fo.filename} has no usable event; removed the {num_cleared} events "
                                f"stored in {basename}."
                            )
                        EEG['event'] = np.array([], dtype=object)  # clear existing events
                        keep = np.ones_like(ev_types, dtype=bool)
                    elif bidsevent == 'merge':
                        if len(EEG['event']):
                            orig_events = np.asarray(EEG['event'], dtype=object).reshape(-1)
                            # A recording can store its events out of order.
                            orig_events = orig_events[np.argsort([event['latency'] for event in orig_events])]
                            orig_lats = [event['latency'] for event in orig_events]
                            # Converting seconds back to samples can put a duplicate on either side of its latency.
                            starts = np.searchsorted(orig_lats, match_lats - _MERGE_TOLERANCE_SAMPLES)
                            stops = np.searchsorted(orig_lats, match_lats + _MERGE_TOLERANCE_SAMPLES, side='right')
                            keep = [
                                not any(event['type'] == kind for event in orig_events[start:stop])
                                for start, stop, kind in zip(starts, stops, ev_types)
                            ]
                        else:
                            keep = np.ones_like(ev_types, dtype=bool)
                    elif bidsevent == 'append':
                        keep = np.ones_like(ev_types, dtype=bool)
                    else:
                        raise ValueError(
                            f"Invalid value for bidsevent: {bidsevent}. "
                            f"Expected one of 'replace', 'merge', 'append', or False/None."
                        )

                    report["NumEventsFromBids"] = int(np.sum(keep))

                    if count := np.sum(keep):
                        events_soa = {
                            'latency': ev_lats,
                            'duration': ev_durs,
                            'type': ev_types,
                            'urevent': np.zeros_like(ev_lats),
                        }
                        events_soa.update(ev_extra)

                        new_events = [
                            {key: values[i] for key, values in events_soa.items()} for i, kp in enumerate(keep) if kp
                        ]

                        EEG_events = np.asarray(EEG['event'], dtype=object).tolist()

                        for col in ev_extra:
                            for ev in EEG_events:
                                if col not in ev:
                                    ev[col] = numeric_null

                        EEG_events = np.asarray(EEG['event'], dtype=object).tolist() + new_events
                        EEG['event'] = np.array(EEG_events, dtype=object)

                        # bids_importeventfile.m calls makeur before eventconsistency sorts by latency.
                        EEG['urevent'] = copy.deepcopy(EEG['event'])
                        for i, original in enumerate(EEG['urevent']):
                            original.pop('urevent', None)
                            EEG['event'][i]['urevent'] = i

                        lats = [ev['latency'] for ev in EEG['event']]
                        EEG['event'] = EEG['event'][np.argsort(lats, kind='stable')]

                        logger.info(
                            f"Merged {count} events from the BIDS events file {fo.filename} "
                            f"into the EEG file {basename}."
                        )

                    report["NumEventsFromEEGFile"] = len(EEG['event']) - int(np.sum(keep))

                except ExceptionUnlessDebug:
                    logger.exception(
                        f"Failed to deduplicate events between the EEG file {basename} "
                        f"and the BIDS events file {fo.filename}; keeping all events."
                    )
        except ExceptionUnlessDebug:
            logger.exception(
                f"Failed to load BIDS events file for {filename}. Only the events "
                f"in the EEG file itself will be retained."
            )

    coords = chanlocs_to_coords(EEG['chanlocs'])
    have_coords = not np.all(np.isnan(coords))
    manufacturer = str(metadata.get("Manufacturer", "")).lower()
    model = str(metadata.get("ManufacturersModelName", "")).lower()
    is_egi = "egi" in manufacturer or "ges" in model
    # Generated E numbers do not identify an EGI cap. EEG-BIDS uses the DIPFIT template here.
    standard_lookup = bool(repaired_labels) and infer_locations is None and not have_coords and not is_egi
    if infer_locations is None:
        infer_locations = not have_coords  # only if no coordinates are present

    apply_montage_inference(
        EEG,
        False if standard_lookup else infer_locations,
        numeric_null=numeric_null,
        report=report,
        warning=warning,
        error=error,
    )

    EEG = eeg_checkset(EEG)
    try:
        from eegprep import eeg_checkchanlocs

        EEG = eeg_checkchanlocs(EEG)
        chaninfo = EEG.get("chaninfo")
        if isinstance(chaninfo, dict):
            for key in ("plotrad", "shrink"):
                if chaninfo.get(key) is None:
                    chaninfo[key] = np.array([])
            nodatchans = chaninfo.get("nodatchans")
            if isinstance(nodatchans, list):
                _fill_missing_coordinates(nodatchans, numeric_null)
        _fill_missing_coordinates(EEG.get("chanlocs"), numeric_null)
    except ImportError:
        logger.info("eeg_checkchanlocs not available, skipping channel location check.")

    # EEG-BIDS runs cleanlabels after eeg_checkchanlocs, except for EGI recordings.
    if infer_locations and not have_coords and not is_egi:
        for channel in EEG["chanlocs"]:
            channel["labels"] = channel["labels"].split("-", 1)[0]
        if standard_lookup:
            template = packaged_dipfit_file("standard_BEM/elec/standard_1005_als.mat")
            locations = loadmat(template, simplify_cells=True)["locs"]
            by_label = {loc["labels"].casefold(): loc for loc in locations}
            for channel in EEG["chanlocs"]:
                location = by_label.get(channel["labels"].casefold())
                if location is not None:
                    channel.update({field: location[field] for field in _MISSING_COORD_FIELDS})
                    report["ChanlocsFrom"] = "standard_1005.elc"

    # Assign channel types based on channel labels (matching MATLAB's eeg_getchantype behavior)
    # Standard 10-20 channel names that should be classified as EEG
    # From EEGLAB's Standard-10-20-Cap81.locs (exact copy)
    standard_eeg_channels = [
        'Fp1',
        'Fpz',
        'Fp2',
        'Nz',
        'AF9',
        'AF7',
        'AF3',
        'AFz',
        'AF4',
        'AF8',
        'AF10',
        'F9',
        'F7',
        'F5',
        'F3',
        'F1',
        'Fz',
        'F2',
        'F4',
        'F6',
        'F8',
        'F10',
        'FT9',
        'FT7',
        'FC5',
        'FC3',
        'FC1',
        'FCz',
        'FC2',
        'FC4',
        'FC6',
        'FT8',
        'FT10',
        'T9',
        'T7',
        'C5',
        'C3',
        'C1',
        'Cz',
        'C2',
        'C4',
        'C6',
        'T8',
        'T10',
        'TP9',
        'TP7',
        'CP5',
        'CP3',
        'CP1',
        'CPz',
        'CP2',
        'CP4',
        'CP6',
        'TP8',
        'TP10',
        'P9',
        'P7',
        'P5',
        'P3',
        'P1',
        'Pz',
        'P2',
        'P4',
        'P6',
        'P8',
        'P10',
        'PO9',
        'PO7',
        'PO3',
        'POz',
        'PO4',
        'PO8',
        'PO10',
        'O1',
        'Oz',
        'O2',
        'O9',
        'O10',
        'CB1',
        'CB2',
        'Iz',
    ]
    standard_eeg_channels_upper = [ch.upper() for ch in standard_eeg_channels]

    # Channel type keywords (from BIDS specification)
    type_keywords = ['EEG', 'MEG', 'MEGREF', 'SEEG', 'EMG', 'EOG', 'ECG', 'EKG', 'TRIG', 'GSR', 'PPG', 'MISC']

    for i, ch in enumerate(EEG['chanlocs']):
        label = ch.get('labels', '')
        current_type = ch.get('type')

        # Skip if type is already properly assigned (not nan, not 'n/a', not empty)
        if isinstance(current_type, str) and current_type and current_type.lower() not in ['n/a', 'nan']:
            continue

        assigned = False
        for keyword in type_keywords:
            if keyword.lower() in label.lower():
                EEG['chanlocs'][i]['type'] = keyword
                assigned = True
                break

        # If no keyword match, check if it's a standard 10-20 channel name
        if not assigned and label.upper() in standard_eeg_channels_upper:
            EEG['chanlocs'][i]['type'] = 'EEG'

    if return_report:
        return EEG, report
    else:
        return EEG
