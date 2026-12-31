"""BIDS EEG file listing utilities."""

import logging
import os
from typing import List, Sequence

import numpy as np

from .bids import layout_for_fpath, root_for_fpath

logger = logging.getLogger(__name__)


# list of valid file extensions for raw EEG data files in BIDS format
eeg_extensions = ('.vhdr', '.edf', '.bdf', '.set')


def _query_values(values):
    # The filter loop checks for Python strings and integers, including zero indices.
    if isinstance(values, (np.ndarray, np.generic)):
        values = values.tolist()
    return [values] if isinstance(values, (str, int)) else values


def bids_list_eeg_files(
    root: str,
    subjects: Sequence[str | int] | str | int | np.ndarray = (),
    sessions: Sequence[str | int] | str | int | np.ndarray = (),
    runs: Sequence[str | int] | str | int | np.ndarray = (),
    tasks: Sequence[str | int] | str | int | np.ndarray = (),
    recordings: Sequence[str | int] | str | int | np.ndarray = (),
    *,
    ignore_missing_entities: bool = True,
    match_task_in_filename: bool = False,
) -> List[str]:
    """Return a list of all EEG raw-data files in a BIDS dataset.

    Parameters
    ----------
    root : str
        The root directory containing BIDS data.
    subjects : Sequence[str | int] | str | int | np.ndarray, optional
        Subject labels or zero-based indices. A NumPy array selects the same
        files as a list. If empty, all subjects are included.
    sessions : Sequence[str | int] | str | int | np.ndarray, optional
        Session labels or zero-based indices. A NumPy array selects the same
        files as a list. If empty, all sessions are included.
    runs : Sequence[str | int] | str | int | np.ndarray, optional
        Run labels or actual run numbers. A NumPy array selects the same
        files as a list. If empty, all runs are included.
    tasks : Sequence[str | int] | str | int | np.ndarray, optional
        Task names or zero-based indices. A NumPy array selects the same
        files as a list. If empty, all tasks are included.
    recordings : Sequence[str | int] | str | int | np.ndarray, optional
        Recording labels or zero-based indices. A NumPy array selects the same
        files as a list. If empty, all recordings are included.
    ignore_missing_entities : bool, optional
        By default, ignore a filter if none of the remaining EEG files has
        that entity. Set to False to select no files in that case.
    match_task_in_filename : bool, optional
        Match text tasks anywhere in the file name, ignoring case with a
        warning if needed. By default, match complete task labels exactly.
        Numeric task indices always select complete labels.

    Returns
    -------
    List[str]
        A list of file paths to EEG files in the BIDS dataset.

    Raises
    ------
    ValueError
        If ``root`` lies under ``derivatives/`` of the dataset it resolves to
        without its own ``dataset_description.json``, or if query values are
        invalid.
    """
    path = os.path.abspath(root)
    dataset_root = root_for_fpath(path)
    # pybids does not index derivatives/, so the index of dataset_root holds no recording of path
    if os.path.relpath(path, dataset_root).split(os.sep)[0] == 'derivatives':
        raise ValueError(
            f"{path} is in the derivatives tree of the dataset {dataset_root}, and no "
            "dataset_description.json marks it as a dataset of its own. Add a dataset_description.json "
            f"to the root folder of the derivative dataset, or pass {dataset_root} to list the parent dataset."
        )
    layout = layout_for_fpath(root, feature="bids_list_eeg_files")

    filters = {
        'subject': _query_values(subjects),
        'session': _query_values(sessions),
        'run': _query_values(runs),
        'task': _query_values(tasks),
        'recording': _query_values(recordings),
    }
    filters = {k: v for k, v in filters.items() if v}  # remove empty filters

    # first get all EEG files
    eeg_files = layout.get(suffix='eeg', return_type='filename' if not filters else 'object')

    if filters:
        for key, query_values in filters.items():
            if key == 'task' and match_task_in_filename and all(isinstance(v, str) for v in query_values):
                matches = []
                for f in eeg_files:
                    if any(label in f.filename for label in query_values):
                        matches.append(f)
                    elif any(label.casefold() in f.filename.casefold() for label in query_values):
                        logger.warning("matching task ignore case")
                        matches.append(f)
                eeg_files = matches
                continue
            for v in query_values:
                if isinstance(v, str) and '-' in v and v.split('-')[0] in ('sub', 'ses', 'run', 'task'):
                    raise ValueError(
                        "Query values should not be formatted with 'sub-', 'ses-', "
                        "'run-', or 'task-' prefixes. Use the raw identifiers instead."
                    )
            data_values = [f.entities.get(key, None) for f in eeg_files]
            if not ignore_missing_entities and all(v is None for v in data_values):
                # Like pop_importbids.m, exclude files that lack the requested entity.
                eeg_files = []
                continue
            if all(v is None for v in data_values):
                logger.info(f"Dataset at {root} does not contain any files with the key '{key}'; ignoring the filter.")
            elif all(isinstance(v, int) for v in data_values if v is not None):
                # numeric entity (missing values ignored), compare query values as integers
                if any(isinstance(v, str) for v in query_values):
                    # uniformize query values to integer
                    try:
                        query_values = [int(v) for v in query_values]
                    except Exception as e:
                        raise ValueError(f"When filtering by {key}, use integers for the query ({e})")
                eeg_files = [f for f in eeg_files if f.entities.get(key) in query_values]
            else:
                # data values might be some sort of mix of ints, strings, or None
                # querying those strings by index (with integers)
                if all(isinstance(v, int) for v in query_values):
                    # index the applicable values (eg subjects) with integers, alphabetically
                    # strip any missing candidates
                    data_values = [dv for dv in data_values if dv is not None and dv != '']
                    data_values = [str(dv) for dv in data_values]
                    uq_values = sorted(set(data_values))
                    # rewrite the query values into the first k sorted unique strings
                    query_values = [uq_values[i] for i in query_values if i < len(uq_values)]
                if all(isinstance(v, str) for v in query_values):
                    # all query values are strings now, can do a direct lookup
                    eeg_files = [f for f in eeg_files if str(f.entities.get(key)) in query_values]
                else:
                    raise ValueError(
                        f"query values for {key} must either all be strings or all integers, but were: {query_values}"
                    )
        # reduce to file paths
        eeg_files = [eeg_file.path for eeg_file in eeg_files]

    # have to filter by extension since the layout will also return the sidecar files
    # (e.g., .fdt and .vmrk) and other files that are not raw EEG data files
    filelist = [fn for fn in eeg_files if fn.endswith(eeg_extensions)]
    return filelist
