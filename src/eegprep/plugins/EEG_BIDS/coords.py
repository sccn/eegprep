"""Coordinate system utilities."""

import logging
import os
from typing import Dict, Any, Optional, Sequence
import numpy as np

from .bids import (
    _desc_label,
    _filename_entity_count,
    layout_for_fpath,
    layout_get_lenient,
    query_for_adjacent_fpath,
)
from .sidecar import read_bids_json

logger = logging.getLogger(__name__)

__all__ = [
    'coords_to_mm',
    'coords_any_to_RAS',
    'coords_RAS_to_ALS',
    'coords_ALS_to_angular',
    'clear_chanloc',
    'chanloc_has_coords',
    'chanlocs_to_coords',
    'BIDS_ALS_SYSTEMS',
    'BIDS_RAS_SYSTEMS',
    'bids_coordsystem_orientation',
    'coordsystem_fields',
    'gives_frame',
    'coordsystem_applies',
    'recording_coordsystem',
]

# The BIDS coordinate-systems appendix, as in eegprep_lean.locations: frames that are
# ALS already (EEGLAB's own), and frames that are RAS. The appendix gives no orientation
# to Pixels, ACPC, ScanRAS, Other, individual, study or scanner, so they are in neither.
BIDS_ALS_SYSTEMS = frozenset({'EEGLAB', 'EEGLAB-HJ', 'CTF', '4DBti', 'KitYokogawa'})
BIDS_RAS_SYSTEMS = frozenset(
    {
        'CapTrak',
        'NeuromagElektaMEGIN',
        'ElektaNeuromag',
        'ChietiItab',
        'ICBM452AirSpace',
        'ICBM452Warp5Space',
        'IXI549Space',
        'fsaverage',
        'fsaverageSym',
        'fsLR',
        'MNIColin27',
        'MNI152Lin',
        'MNI152NLin6Sym',
        # The appendix's table prints MNI152NLin6ASym; the schema's value is that up to BIDS
        # 1.10.1 and MNI152NLin6Asym from 1.11.0.
        'MNI152NLin6ASym',
        'MNI152NLin6Asym',
        'MNI305',
        'NIHPD',
        'OASIS30AntsOASISAnts',
        'OASIS30Atropos',
        'Talairach',
        'UNCInfant',
        'fsaverage3',
        'fsaverage4',
        'fsaverage5',
        'fsaverage6',
        'fsaveragesym',
        *(f'MNI152NLin2009{version}{symmetry}' for version in 'abc' for symmetry in ('Sym', 'Asym')),
        *(f'UNCInfant{age}V{volume}' for age in '012' for volume in ('21', '22', '23')),
    }
)

# Names are looked up without regard to case or surrounding spaces; no two frames above differ
# only in case.
_ORIENTATION_BY_SYSTEM = {
    **{system.lower(): 'RAS' for system in BIDS_RAS_SYSTEMS},
    **{system.lower(): 'ALS' for system in BIDS_ALS_SYSTEMS},
}


def bids_coordsystem_orientation(coordsystem: Dict[str, Any]) -> Optional[str]:
    """Return ``'ALS'`` or ``'RAS'`` for the EEG frame a BIDS ``coordsystem.json`` names.

    An ``EEGCoordinateSystemDescription`` of ``EEGLAB``, or a system with ``EEGLAB`` in its
    name, is ALS. Any other system is looked up in the BIDS coordinate-systems appendix.
    Returns ``None`` for ``Other``, a name the appendix does not list, or no name at all.
    """
    if coordsystem.get('EEGCoordinateSystemDescription') == 'EEGLAB':
        return 'ALS'
    system = coordsystem.get('EEGCoordinateSystem')
    if not isinstance(system, str):
        return None
    if 'EEGLAB' in system.upper():
        return 'ALS'
    return _ORIENTATION_BY_SYSTEM.get(system.strip().lower())


# prefixes of the fields that give the frame of a modality, and of the landmarks they can apply to
_MODALITIES = ('EEG', 'MEG', 'iEEG', 'EMG', 'NIRS')
_LANDMARKS = ('AnatomicalLandmark', 'Fiducials')


def coordsystem_fields(fpath: str) -> Dict[str, Any]:
    """Return the fields of a ``coordsystem.json`` file, or none if it is unreadable."""
    try:
        return read_bids_json(fpath)
    except (OSError, ValueError) as e:
        logger.warning(f"Cannot read {fpath}: {e}. Its coordinate fields are not used.")
        return {}


def gives_frame(fields: Dict[str, Any], modality: str) -> bool:
    """Return whether ``coordsystem.json`` fields describe the coordinates of a modality, such as ``EEG``."""
    return any(field.startswith(f'{modality}Coordinate') for field in fields)


def coordsystem_applies(file: Any, recording: str, entities: Dict[str, Any]) -> bool:
    """Return whether a recording inherits a ``coordsystem.json`` layout file.

    A recording without a ``space`` label can use the files of any space.
    """
    return (
        recording.startswith(os.path.join(os.path.dirname(file.path), ''))
        and _desc_label(file.path) in (None, _desc_label(recording))
        and all(
            entities.get(key) == value
            for key, value in file.entities.items()
            if key not in ('suffix', 'extension', 'desc') and (key != 'space' or key in entities)
        )
    )


def _overlay(fields: Dict[str, Any], closer: Dict[str, Any]) -> Dict[str, Any]:
    """Return the fields updated with those of a closer file. A description only stays with its own system."""
    outdated = {
        f'{field}Description'
        for field, system in closer.items()
        if field.endswith('CoordinateSystem') and field in fields and fields[field] != system
    }
    return {field: value for field, value in fields.items() if field not in outdated} | closer


def _merge_coordsystems(files: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Merge the fields of ``coordsystem.json`` files, closest last, with an explicit frame for the landmarks."""
    merged: Dict[str, Any] = {}
    given_in: Dict[str, tuple] = {}
    for fields in files:
        merged = _overlay(merged, fields)
        given_in.update({kind: (fields, dict(merged)) for kind in _LANDMARKS if f'{kind}Coordinates' in fields})
    declared = set(merged)
    result = dict(merged)
    for kind, (fields, known) in given_in.items():
        # Landmarks without their own frame are in the frame of the file that gives them, else in the inherited one.
        candidates = ((fields, known), (known, known), (merged, merged))
        frames = (
            (modality, values)
            for given, values in candidates
            for modality in _MODALITIES
            if gives_frame(given, modality)
        )
        modality, values = next(frames, ('EEG', {}))
        for name in ('CoordinateSystem', 'CoordinateSystemDescription', 'CoordinateUnits'):
            field, value = kind + name, values.get(modality + name)
            # a description belongs to the system it was given with
            if value is not None and not declared & {field, field.removesuffix('Description')}:
                result[field] = value
    return result


def _complete_frame(frame: Dict[str, Any], others: Sequence[Dict[str, Any]], prefix: str) -> Dict[str, Any]:
    """Fill the gaps of a frame, first match first, only from frames that agree with the system and units it has."""
    for other in others:
        added = {field: value for field, value in other.items() if field.startswith(prefix)}
        if all(
            frame.get(field, value) == value for field, value in added.items() if field.endswith(('System', 'Units'))
        ):
            frame = added | frame
    return frame


def _fill_in(fields: Dict[str, Any], added: Dict[str, Any]) -> Dict[str, Any]:
    """Add the fields that are missing. A frame, and landmarks with their frame, always come from the same side."""
    own = tuple(kind for kind in _LANDMARKS if f'{kind}Coordinates' in fields)
    own += tuple(f'{modality}Coordinate' for modality in _MODALITIES if gives_frame(fields, modality))
    new = tuple(f'{kind}Coordinate' for kind in _LANDMARKS if f'{kind}Coordinates' in added and kind not in own)
    kept = {field: value for field, value in fields.items() if not field.startswith(new)}
    return _overlay({field: value for field, value in added.items() if not field.startswith(own)}, kept)


def _space(files: Sequence[Any]) -> str:
    """Return the ``space`` label of the first of some layout files, or an empty text."""
    return files[0].entities.get('space', '') if files else ''


def recording_coordsystem(recording: str, loaded: Dict[str, Any], apply_chanlocs: bool) -> Dict[str, Any]:
    """Return the ``coordsystem.json`` fields of a raw recording, with an explicit frame for its landmarks.

    The files that the recording inherits are merged, closest last. Files with a
    ``space`` label are used for one space only: that of the recording, else of its
    electrodes file, else of the file that ``pop_load_frombids`` applied. If none of
    these names a space, the closest labelled file only adds fields that the files
    without a label do not give. ``loaded``, the fields of the applied file, also only
    adds fields, since that file can belong to another task or run. Without
    ``apply_chanlocs``, no electrodes file is in use, so none can name the space.
    """
    layout = layout_for_fpath(recording)
    recording = os.path.abspath(recording)
    entities = layout.parse_file_entities(recording)
    inherited = [
        (file, fields)
        for file in layout.get(suffix='coordsystem', extension='.json', return_type='object')
        if coordsystem_applies(file, recording, entities) and (fields := coordsystem_fields(file.path))
    ]
    inherited.sort(key=lambda item: (item[0].path.count(os.sep), _filename_entity_count(item[0].path), item[0].path))

    def merge(label: str) -> Dict[str, Any]:
        """Merge the files of a space and those without a label. Landmarks of the space keep the frame stated there."""
        files = [(_space([file]), fields) for file, fields in inherited if _space([file]) in ('', label)]
        merged = _merge_coordsystems([fields for _, fields in files])
        labelled = _merge_coordsystems([fields for name, fields in files if name == label])
        for kind in _LANDMARKS:
            frame = f'{kind}Coordinate'
            giver = max((i for i, (_, fields) in enumerate(files) if f'{frame}s' in fields), default=None)
            own = {field: value for field, value in labelled.items() if field.startswith(frame)}
            if giver is None or files[giver][0] != label or not own.keys() & {f'{frame}System', f'{frame}Units'}:
                continue
            at_giver = _merge_coordsystems([fields for _, fields in files[: giver + 1]])
            others = {field: value for field, value in merged.items() if not field.startswith(frame)}
            closest = _merge_coordsystems([others | {f'{frame}s': own[f'{frame}s']}])
            merged = others | _complete_frame(own, (merged, at_giver, closest), frame)
        return merged

    def describes_eeg(file: Any, fields: Dict[str, Any]) -> bool:
        """Return whether a file gives an EEG frame, or inherits that of its space and gives no other frame."""
        if file.entities.get('datatype') == 'eeg' or gives_frame(fields, 'EEG'):
            return True
        if any(gives_frame(fields, modality) for modality in _MODALITIES):
            return False
        return gives_frame(merge(_space([file])), 'EEG')

    # the same lookups as pop_load_frombids, which uses the first match
    lenient: Dict[str, Any] = {'return_type': 'object', 'expect_one': True}
    tolerated = ('desc', 'task', 'run')
    electrodes, applied = [], []
    if apply_chanlocs:
        query = query_for_adjacent_fpath(recording, suffix='electrodes', extension='.tsv')
        electrodes = layout_get_lenient(layout, **query, **lenient, tolerate_missing=tolerated)[:1]
    if electrodes:
        query = query_for_adjacent_fpath(electrodes[0].path, suffix='coordsystem', extension='.json')
        applied = layout_get_lenient(layout, **query, **lenient, tolerate_missing=(*tolerated, 'space'))[:1]

    space = entities.get('space') or _space(electrodes)
    if not space and applied and applied[0].path in [file.path for file, _ in inherited]:
        space = _space(applied)
    labelled = [
        (-file.path.count(os.sep), _space([file]))
        for file, fields in inherited
        if _space([file]) and describes_eeg(file, fields)
    ]
    other = space or (min(labelled)[1] if labelled else _space(applied))

    if loaded and applied:
        if _desc_label(applied[0].path) in (None, _desc_label(recording)) and _space(applied) in ('', other):
            # From a saved stage, loaded comes from a .set file, which alters lists of texts and empty values.
            loaded = coordsystem_fields(applied[0].path) or loaded
        else:
            loaded = {}
    return _fill_in(_fill_in(merge(space), merge(other)), _merge_coordsystems([loaded]))


def coords_to_mm(coords: np.ndarray, unit: str) -> np.ndarray:
    """Convert the given coordinates array from the specified unit to millimeters."""
    if unit in ('mm', 'millimeters'):
        return np.array(coords, copy=True)
    elif unit in ('cm', 'centimeters'):
        return coords * 10.0
    elif unit in ('m', 'meters'):
        return coords * 1000.0
    else:
        raise ValueError(f"Unsupported coordinate unit: {unit}. Supported units are 'mm', 'cm', 'm'.")


def coords_RAS_to_ALS(coords: np.ndarray) -> np.ndarray:
    """Convert coordinates from RAS (Right-Anterior-Superior) to ALS (Anterior-Left-Superior) convention."""
    if coords.ndim == 1:
        coords = coords[np.newaxis, :]  # Ensure 2D array for consistent processing
    if coords.shape[1] != 3:
        raise ValueError("Coordinates must have three dimensions (x, y, z).")
    coords = coords[:, [1, 0, 2]]  # Swap x and y coordinates
    coords[:, 1] = -coords[:, 1]  # Invert the y coordinate
    return coords


def coords_any_to_RAS(coords: np.ndarray, x: str, y: str, z: str) -> np.ndarray:
    """Convert the given coordinates (Nx3 array) to the RAS (Right-Anterior-Superior) system.

    Parameters
    ----------
    coords : np.ndarray
        Nx3 array of coordinates to convert.
    x : str
        Orientation of the X axis relative to the head in coords, e.g., 'front'.
    y : str
        Orientation of the Y axis relative to the head in coords, e.g., 'left'.
    z : str
        Orientation of the Z axis relative to the head in coords, e.g., 'up'.

    Returns
    -------
    coords : np.ndarray
        The transformed coordinates.
    """
    coords = np.array(coords, copy=False, dtype=float)
    if x == 'front' and y == 'left' and z == 'up':
        # +X nose direction
        # rotate 90 degrees clockwise (looking down on head)
        coords = np.dot(coords, np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]]))
    elif x == 'back' and y == 'right' and z == 'up':
        # -X nose direction
        coords = np.dot(coords, np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]]))
    elif not (x == 'right' and y == 'front' and z == 'up'):
        # not +Y nose direction
        raise RuntimeError("Unsupported input coordinate system (%s,%s,%s)" % (x, y, z))
    return coords


def coords_ALS_to_angular(coords: np.ndarray) -> np.ndarray:
    """Convert Cartesian coordinates to spherical coordinates (sph_theta, sph_phi, sph_radius) and 2d polar coordinates (polar_theta, polar_radius).

    Parameters
    ----------
    coords : np.ndarray
        Nx3 array of Cartesian coordinates (x, y, z).

    Returns
    -------
    sph_theta : np.ndarray
        Nx1 arrays of spherical coordinates.
    sph_phi : np.ndarray
        Nx1 arrays of spherical coordinates.
    sph_radius : np.ndarray
        Nx1 arrays of spherical coordinates.
    polar_theta : np.ndarray
        2d polar coordinates.
    polar_radius : np.ndarray
        2d polar coordinates.
    """
    x, y, z = coords.T
    hypotxy = np.hypot(x, y)
    theta = np.arctan2(y, x)
    phi = np.arctan2(z, hypotxy)
    sph_radius = np.hypot(hypotxy, z)
    sph_theta = theta / np.pi * 180
    sph_phi = phi / np.pi * 180

    polar_theta = -sph_theta
    polar_radius = 0.5 - sph_phi / 180

    return sph_theta, sph_phi, sph_radius, polar_theta, polar_radius


def clear_chanloc(ch: Dict[str, Any], numeric_null: Any) -> None:
    """Clear a channel-location record for a single channel in-place."""
    ch['sph_radius'] = numeric_null
    ch['sph_theta'] = numeric_null
    ch['sph_phi'] = numeric_null
    ch['theta'] = numeric_null
    ch['radius'] = numeric_null
    ch['X'] = numeric_null
    ch['Y'] = numeric_null
    ch['Z'] = numeric_null


def chanloc_has_coords(ch: Dict[str, Any]) -> bool:
    """Check if a given channel location record has valid (Cartesian) coordinates."""
    if ch.get('X') is None or ch.get('Y') is None or ch.get('Z') is None:
        return False
    elif isinstance(ch['X'], np.ndarray) and ch['X'].size == 0:
        return False
    elif isinstance(ch['Y'], np.ndarray) and ch['Y'].size == 0:
        return False
    elif isinstance(ch['Z'], np.ndarray) and ch['Z'].size == 0:
        return False
    elif np.isnan(ch['X']) or np.isnan(ch['Y']) or np.isnan(ch['Z']):
        return False
    return True


def chanlocs_to_coords(chanlocs: Sequence[Dict[str, Any]]) -> np.ndarray:
    """Convert an EEGLAB chanlocs data structure to a Nx3 coordinates array."""
    coords = np.array(
        [[cl['X'], cl['Y'], cl['Z']] if chanloc_has_coords(cl) else [np.nan, np.nan, np.nan] for cl in chanlocs]
    )
    return coords
