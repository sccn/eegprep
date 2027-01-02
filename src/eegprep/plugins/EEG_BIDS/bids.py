"""BIDS utilities."""

from __future__ import annotations

import json
import os
import re
from typing import TYPE_CHECKING, Sequence, Dict, Any, Optional

from eegprep.extras import import_optional_dependency

if TYPE_CHECKING:
    import bids

from .sidecar import read_bids_json


__all__ = [
    'root_for_fpath',
    'gen_derived_fpath',
    'layout_for_fpath',
    'layout_get_lenient',
    'coordsystem_for_electrodes',
    'metadata_for_bids_file',
    'query_for_adjacent_fpath',
]


# cache of BIDS layout objects, by root path
layout_cache = {}

# incomplete list of bids suffixes that may occur in an EEG/multimodal study
# (should not be used for verification; authoritative list at:
# https://github.com/bids-standard/bids-specification/blob/master/src/schema/objects/suffixes.yaml)
bids_suffixes = (
    'beh',
    'channels',
    'coordsystem',
    'descriptions',
    'desc',
    'eeg',
    'events',
    'electrodes',
    'headshape',
    'markers',
    'meg',
    'motion',
    'nirs',
    'optodes',
    'physio',
    'sessions',
    'stim',
)


def root_for_fpath(fn: str) -> str:
    """Return the absolute path of the dataset folder containing dataset_description.json.

    Without that file, paths under derivatives/ resolve to the folder above the last derivatives/ directory.
    """
    normpath = os.path.abspath(fn)
    pathparts = normpath.split(os.sep)
    # strip off the filename portion, if any
    if not os.path.isdir(normpath):
        pathparts = pathparts[:-1]
    folder = os.sep.join(pathparts)
    # strip modality
    if pathparts[-1] == 'eeg':
        pathparts = pathparts[:-1]
    # strip session, if present
    if pathparts[-1].startswith('ses-'):
        pathparts = pathparts[:-1]
    # strip subject, if present
    if pathparts[-1].startswith('sub-'):
        pathparts = pathparts[:-1]
    candidate = os.sep.join(pathparts)
    # the folder comes first: a dataset can itself be named like a modality, session or subject
    for root in (folder, candidate):
        if os.path.isfile(os.path.join(root, 'dataset_description.json')):
            return root
    if 'derivatives' in pathparts:
        last = len(pathparts) - 1 - pathparts[::-1].index('derivatives')
        return os.sep.join(pathparts[:last])
    return candidate


def checked_root_for_fpath(path: str) -> str:
    """Return the dataset root of path, or raise ValueError if path is in an undescribed derivative folder."""
    path = os.path.abspath(path)
    dataset_root = root_for_fpath(path)
    if os.path.relpath(path, dataset_root).split(os.sep)[0] == 'derivatives':
        raise ValueError(
            f"{path} is in the derivatives tree of the dataset {dataset_root}, and no "
            "dataset_description.json marks it as a dataset of its own. Add a "
            "dataset_description.json to the root folder of the derivative dataset."
        )
    return dataset_root


def query_for_adjacent_fpath(fn: str, **overrides) -> Dict[str, Any]:
    """Generate a query dictionary (of entities) for a given file path in a BIDS dataset."""
    layout = layout_for_fpath(fn, feature="query_for_adjacent_fpath")
    query_entities = layout.parse_file_entities(os.path.abspath(fn)).copy()
    query_entities.update(overrides)
    return query_entities


def resolve_outputdir(outputdir: str, root: str) -> str:
    """Resolve an output directory against the BIDS dataset root."""
    if os.path.isabs(outputdir):
        return os.path.normpath(outputdir)
    # Classify before normpath removes an explicit current directory prefix.
    if os.altsep:
        outputdir = outputdir.replace(os.altsep, os.sep)
    if '{root}' in outputdir:
        outputdir = outputdir.replace('{root}', root)
    elif outputdir.startswith('derivatives' + os.sep):
        outputdir = os.path.join(root, outputdir)
    else:
        name = outputdir.rstrip(os.sep)
        if os.sep not in name and name not in ('.', '..'):
            outputdir = os.path.join(root, 'derivatives', name)
    return os.path.normpath(outputdir)


def gen_derived_fpath(
    raw_fn: str,
    *,
    outputdir: str = '{root}/derivatives/clean_artifacts',
    keyword: str = '',
    suffix: Optional[str] = None,
    extension: str = '.set',
) -> str:
    """Generate a file path for a derived EEG file in a BIDS dataset.

    Parameters
    ----------
    raw_fn : str
        Original raw filename.
    outputdir : str
        A single name goes under '{root}/derivatives/'. Paths starting with
        'derivatives/' are relative to the dataset root, which replaces '{root}'.
    keyword : str
        Optional keyword tag to splice into the filename (e.g., 'desc-cleaned').
    suffix : str, optional
        Optionally an override for the suffix (or '' to drop the existing suffix,
        if any and if it's recognized as such).
    extension : str
        File extension for the newly generated file.

    Returns
    -------
    str
        Absolute path to the derived file when using the default output directory.
    """
    fn = os.path.abspath(raw_fn)
    root = root_for_fpath(fn)
    basedir = os.path.dirname(fn)
    root_relative = os.path.relpath(basedir, root)
    raw_fname, old_fext = os.path.splitext(os.path.basename(fn))
    raw_fname_parts = raw_fname.split('_')
    if keyword:
        raw_fname_parts.insert(-1, keyword)
    if suffix is not None and raw_fname_parts[-1] in bids_suffixes:
        if not suffix:
            raw_fname_parts.pop(-1)
        else:
            raw_fname_parts[-1] = suffix
    new_fprefix = '_'.join(raw_fname_parts)
    if not extension.startswith('.'):
        extension = '.' + extension
    new_fext = extension  # derived data is always in .set format
    outputdir = resolve_outputdir(outputdir, root)
    out_path = os.path.join(outputdir, root_relative, new_fprefix + new_fext)
    return out_path


def _root_anchored_config(config_path: str, root: str) -> dict:
    """Return a pybids configuration with entity patterns that start below root."""
    with open(config_path) as f:
        config = json.load(f)
    # pybids searches each pattern in the absolute path and keeps the first match,
    # so a folder named sub-* or ses-* above the dataset would set the entity.
    prefix = '^' + re.escape(root) + r'(?=[/\\]).*?'
    for entity in config['entities']:
        # the scans pattern captures the whole path, so no parent folder can change it
        if entity['name'] != 'scans':
            entity['pattern'] = prefix + entity['pattern']
    return config


def layout_for_fpath(filepath: str, *, feature: str = "layout_for_fpath") -> bids.BIDSLayout:
    """Get the applicable BIDS layout object for a given file path."""
    bids = import_optional_dependency("bids", feature=feature)
    bids_root = os.path.abspath(root_for_fpath(filepath))
    try:
        return layout_cache[bids_root]
    except KeyError:
        _, description = bids.layout.validation.validate_root(bids_root, validate=False)
        names = ['bids']
        if description and description.get('DatasetType') == 'derivative':
            names.append('derivatives')
        config_paths = bids.config.get_option('config_paths')
        layout = bids.BIDSLayout(
            bids_root,
            validate=False,
            config=[_root_anchored_config(config_paths[name], bids_root) for name in names],
            indexer=bids.BIDSLayoutIndexer(index_metadata=False),
        )
        layout_cache[bids_root] = layout
        return layout


def _filename_entity_count(path: str) -> int:
    """Count key-value entities written in the file name."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return sum("-" in part for part in stem.split("_"))


def _inherited_bids_files(
    layout: bids.BIDSLayout,
    filename: str,
    *,
    suffix: str,
    extension: str,
    recording_entities: Dict[str, Any] | None = None,
) -> list[tuple[int, int, str, Any]]:
    target = os.path.abspath(filename)
    data_entities = layout.parse_file_entities(target)
    # Shared electrode tables can omit recording labels.
    if recording_entities is not None:
        for key in ('task', 'run', 'acquisition'):
            if key in recording_entities:
                data_entities.setdefault(key, recording_entities[key])
    data_dir = os.path.dirname(target)
    root = os.path.abspath(str(layout.root))
    recording_label = _desc_label(target)
    ranked: list[tuple[int, int, str, Any]] = []
    local_fallback = []
    tolerated = {'space'} if 'acquisition' in data_entities else {'space', 'acquisition'}
    for candidate in layout.get(extension=extension, suffix=suffix, return_type='object'):
        path = os.path.abspath(candidate.path)
        directory = os.path.dirname(path)
        if os.path.commonpath([directory, data_dir]) != directory:
            continue
        if _desc_label(path) not in (None, recording_label):
            continue
        unmatched = {
            key
            for key, value in candidate.entities.items()
            if key not in ('suffix', 'extension', 'desc') and data_entities.get(key) != value
        }
        if suffix == 'coordsystem' and 'space' not in data_entities:
            unmatched.discard('space')
        # EEG-BIDS accepts an unknown acquisition only when neither file specifies one.
        if unmatched and not (suffix == 'coordsystem' and directory == data_dir and unmatched <= tolerated):
            continue
        matches = local_fallback if unmatched else ranked
        relative = os.path.relpath(directory, root)
        depth = 0 if relative == '.' else len(relative.split(os.sep))
        matches.append((depth, _filename_entity_count(path), path, candidate))
    if suffix == 'coordsystem' and 'space' not in data_entities:
        # A space label is a fallback only within folders lacking a plain match.
        plain_depths = {depth for depth, _, _, candidate in ranked if 'space' not in candidate.entities}
        ranked = [item for item in ranked if item[0] not in plain_depths or 'space' not in item[3].entities]
    return sorted(ranked or local_fallback, key=lambda item: item[:3])


def coordsystem_for_electrodes(
    layout: bids.BIDSLayout, filename: str, recording_entities: Dict[str, Any]
) -> tuple[list, Dict[str, Any]]:
    """Return the closest coordinate files and inherited metadata for the first match."""
    ranked = _inherited_bids_files(
        layout, filename, suffix='coordsystem', extension='.json', recording_entities=recording_entities
    )
    if not ranked:
        return [], {}
    best = ranked[-1][:2]
    closest = [candidate for depth, count, _path, candidate in ranked if (depth, count) == best]
    metadata = {}
    for depth, count, path, _ in ranked:
        metadata.update(read_bids_json(path))
        if (depth, count) == best:
            break
    return closest, metadata


def metadata_for_bids_file(
    layout: bids.BIDSLayout,
    filename: str,
    *,
    include_entities: bool = False,
) -> Dict[str, Any]:
    """Return JSON sidecar metadata for one BIDS data file.

    A sidecar applies when it shares the data file's suffix and is in that
    file's directory or a parent. Every entity in the sidecar's name must
    match the data file: the sidecar's entities are a subset of the file's.
    A sidecar applies only when it has no ``desc-`` label or matches the data
    file's full ``desc-`` label, hash included.
    Values load from the dataset root downward, so a lower directory overrides
    the same key. In one directory, the sidecar with more entities overrides
    a more general one. With ``include_entities``,
    :meth:`parse_file_entities` is merged in as well.
    """
    data_entities = layout.parse_file_entities(os.path.abspath(filename))
    metadata: Dict[str, Any] = {}
    suffix = data_entities.get('suffix')
    if suffix:
        for _, _, path, _ in _inherited_bids_files(layout, filename, suffix=suffix, extension='.json'):
            metadata.update(read_bids_json(path))
    if include_entities:
        metadata.update(data_entities)
    return metadata


def _desc_label(filename: str) -> str | None:
    # PyBIDS can omit desc or truncate it at the hash in desc-final#<hash>.
    return next((part for part in os.path.basename(filename).split('_') if part.startswith('desc-')), None)


def layout_get_lenient(
    layout: bids.BIDSLayout,
    *,
    return_type: str = 'filename',
    tolerate_missing: Sequence[str] = ('task', 'run'),
    expect_one: bool = False,
    **filters,
) -> list:
    """Wrap layout.get() to tolerate specific missing entities in the specified order of succession.

    Parameters
    ----------
    layout : bids.BIDSLayout
        BIDSLayout object to query.
    return_type : str
        Type of return value, e.g., 'filename', 'object', etc. Defaults to 'filename'.
    tolerate_missing : Sequence[str]
        Sequence of entity names that can be missing in the query.
        The method will progressively strip these entities from the query until
        a match is found or there are no more candidates to strip.
    expect_one : bool
        If True, expect exactly one result; if multiple are found,
        this will try to winnow the list down using a few heuristics but when those
        fail, it will still return all results.
    **filters
        Query parameters for the layout.get() method.

    Returns
    -------
    list
        List of return values matching the query.
    """
    results = []
    query_entities = filters.copy()
    for candidate in (None,) + tuple(tolerate_missing):
        if candidate is not None and candidate in query_entities:
            del query_entities[candidate]
        results = layout.get(**query_entities, return_type=return_type)
        if results:
            break
    if expect_one and len(results) > 1:
        if 'run' in query_entities:
            # (this helps disambiguate 001 vs 1 etc)
            # rule: try to use the run as a verbatim string to disambiguate 001 vs 1 etc
            run = str(query_entities['run'])
            if return_type == 'filename':
                alt_results = [r for r in results if f"_run-{run}_" in r or r.endswith(f"_run-{run}")]
            elif return_type == 'object':
                alt_results = [r for r in results if str(r.entities.get('run')) == run]
            else:
                # don't try to filter
                alt_results = results
            if len(alt_results) == 1:
                return alt_results

    return results or []
