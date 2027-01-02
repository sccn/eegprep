"""Module for BIDS preprocessing of EEG."""

from __future__ import annotations

import errno
import os
import hashlib
import json
from copy import deepcopy
import contextlib
import multiprocessing
import time
from time import time as now
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Union, Tuple, Optional, Sequence, List, Dict, Any

import h5py
import numpy as np

from eegprep.extras import import_optional_dependency

if TYPE_CHECKING:
    from bids import BIDSLayout
    from bids.layout import BIDSFile

from ...functions.adminfunc.eeg_checkset import strict_mode as eeg_checkset_strict_mode
from ...functions.adminfunc.git import get_git_commit_id
from ...functions.miscfunc.misc import (
    ExceptionUnlessDebug,
    humanize_seconds,
    is_debug,
    num_cpus_from_reservation,
    num_jobs_from_reservation,
)
from ...functions.popfunc._file_io import json_safe
from ...functions.popfunc.pop_loadset import _is_numeric_data, pop_loadset
from ...functions.popfunc.pop_saveset import _save_two_files
from .bids import layout_for_fpath, metadata_for_bids_file, resolve_outputdir, root_for_fpath
from .sidecar import read_bids_json
from .coords import chanloc_has_coords

# EpochBaseline is seconds; pop_rmbase timerange uses EEG["times"] milliseconds.
pop_rmbase_in_ms = True

logger = logging.getLogger(__name__)

_MAT_HEADER_BYTES = 128
_CACHED_STEPS_KEY = 'bids_preproc_steps'

# list of valid file extensions for raw EEG data files in BIDS format
eeg_extensions = ('.vhdr', '.edf', '.bdf', '.set')

# list of all possible processing stages, in the order in which they apply
all_stages = [
    'Import',
    'ChannelSelection',
    'Resample',
    'CleanArtifacts',
    'ICA',
    'ICLabel',
    'ChannelInterp',
    'Epoching',
    'CommonAverageReference',
]

EXCLUDED_REASON = "No data left after clean_artifacts"
_POST_CLEAN_STAGES = tuple(all_stages[all_stages.index('CleanArtifacts') + 1 :])


def _has_no_data(EEG: dict) -> bool:
    return EEG['pnts'] == 0 or np.size(EEG['data']) == 0


def _clear_exclusion(report: dict) -> None:
    """Drop the ``Excluded`` entry of an earlier run and the stage entries of that run."""
    for entry in ("Excluded", *all_stages):
        report.pop(entry, None)


def _remove_replaced_file(fpath: str, source: str) -> None:
    """Remove the derivative that this run would have overwritten, but never the source recording."""
    if os.path.exists(fpath) and not os.path.samefile(fpath, source):
        Path(fpath).unlink()
        Path(fpath).with_suffix('.fdt').unlink(missing_ok=True)


def _dataset_relpath(fpath: str) -> str:
    return os.path.relpath(fpath, root_for_fpath(fpath)).replace(os.sep, '/')


def _update_excluded_recordings(report_dir: str, all_files: Sequence[str], excluded_files: Sequence[str]) -> None:
    fpath = os.path.join(report_dir, 'excluded_recordings.json')
    file_exists = os.path.exists(fpath)
    data = None
    if file_exists:
        try:
            with open(fpath, 'r') as f:
                data = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning(f"Failed to parse existing excluded recordings file {fpath}: {e}; regenerating.")
    existing: list[dict[str, str]] = []
    if isinstance(data, dict) and isinstance(data.get("Excluded"), list):
        existing = [e for e in data["Excluded"] if isinstance(e, dict) and "File" in e]

    called = {_dataset_relpath(fn) for fn in all_files}
    merged = [e for e in existing if e["File"] not in called]
    merged.extend({"File": _dataset_relpath(fn), "Reason": EXCLUDED_REASON} for fn in excluded_files)
    merged.sort(key=lambda e: e["File"])

    if data == {"Excluded": merged} or not (merged or file_exists):
        return
    try:
        os.makedirs(report_dir, exist_ok=True)
        with open(fpath, 'w', newline='\n') as f:
            json.dump({"Excluded": merged}, f, indent=4)
    except OSError as e:
        logger.error(f"Failed to write excluded recordings file {fpath}: {e}")


def _stage_file_complete(fpath: str) -> bool:
    """Check that a stage has embedded samples or an available sample file."""
    try:
        # SciPy can raise IndexError or TypeError on a partial MAT header.
        if os.path.getsize(fpath) < _MAT_HEADER_BYTES:
            raise ValueError("Incomplete MAT header")
        with eeg_checkset_strict_mode(False):
            info = pop_loadset(fpath, loadmode="info")
    except FileNotFoundError:
        return False
    except ValueError as e:
        # Rebuilding a damaged header would also replace its companion samples.
        _check_read_access(fpath)
        logger.warning(f"Cannot read {fpath}: {e}. Recomputing.")
        return False

    # Embedded samples can leave datfile as an empty MATLAB array.
    datfile = info.get("datfile")
    if not isinstance(datfile, str) or not datfile:
        return True
    if os.path.isfile(os.path.join(os.path.dirname(fpath), datfile)):
        return True
    # EEGLAB can leave the old datfile name when resaving with embedded samples.
    data = info["data"]
    if _is_numeric_data(data) and data.size:
        return True
    logger.warning(f"{fpath} names the sample file {datfile}, which is missing. Recomputing.")
    return False


def _checked_outputdir(outputdir: str, root: str) -> str:
    # An absolute path keeps gen_derived_fpath from treating './eegprep' as a bare name.
    destination = os.path.abspath(resolve_outputdir(outputdir, root))
    if not os.path.isdir(destination):
        return destination
    dataset = Path(root)
    derivatives = Path(destination) / 'derivatives'
    # A symlink can place the input under a different study from its physical location.
    parent_dataset = derivatives.is_dir() and any(
        folder.samefile(derivatives) for folder in {dataset, *dataset.parents, *dataset.resolve().parents}
    )
    if dataset.samefile(destination) or parent_dataset:
        raise ValueError(
            f"bids_preproc: OutputDir resolves to the input or a parent dataset root ({destination}). "
            "Pass OutputDir='eegprep' or another separate folder."
        )
    return destination


def _eeg_files_in(folder: str) -> list[str]:
    with os.scandir(folder) as entries:
        return sorted(entry.path for entry in entries if entry.name.endswith(eeg_extensions) and entry.is_file())


def _applies_to_eeg(file: BIDSFile, root: str) -> bool:
    """Return whether a BIDS file is in an eeg folder or at a level that EEG recordings inherit from."""
    datatype = file.entities.get('datatype')
    if datatype is not None:
        return datatype == 'eeg'
    # pybids gives no datatype to root, subject and session files, nor to folders it does not know (emg)
    folder = os.path.dirname(file.path)
    return folder == os.path.abspath(root) or os.path.basename(folder).startswith(('sub-', 'ses-'))


def _copy_misc_root_files(root: str, dst: str, exclude: List[str]) -> None:
    """Move miscellaneous description files from the study root to the target directory."""
    from bids.layout.models import BIDSJSONFile

    layout: BIDSLayout = layout_for_fpath(root)
    files = layout.get()
    # 1. none of the excluded files
    exclude = set(exclude)
    files = [f for f in files if f.path not in exclude]
    # 2. no files that are in a disallowed path relative to root
    no_files = {
        os.path.join(root, 'derivatives'),
        os.path.join(root, 'sourcedata'),
        os.path.join(root, 'dataset_description.json'),
    }
    files = [f for f in files if f.path not in no_files]
    # 3. no (other) files for the eeg modality except if they're json
    files = [f for f in files if f.entities.get('suffix') != 'eeg' or isinstance(f, BIDSJSONFile)]
    # 4. no events, electrodes or channels files that apply to EEG recordings (since we'll rewrite those)
    no_suffixes = {'channels', 'events', 'electrodes'}
    files = [f for f in files if f.entities.get('suffix') not in no_suffixes or not _applies_to_eeg(f, root)]
    filepaths = [f.path for f in files]
    for srcpath in filepaths:
        relpath = os.path.relpath(srcpath, root)
        dstpath = os.path.join(dst, relpath)
        from shutil import copyfile

        os.makedirs(os.path.dirname(dstpath), exist_ok=True)
        try:
            if not os.path.exists(dstpath):
                copyfile(srcpath, dstpath)
                logger.info(f"Copied {srcpath} to {dstpath}")
        except OSError as e:
            logger.error(f"Failed to copy {srcpath} to {dstpath}: {e}")


def _derived_description(root: str, *, epoched: bool) -> dict:
    dataset_desc_path = os.path.join(root, 'dataset_description.json')
    if os.path.exists(dataset_desc_path):
        logger.info(f"Updating derived dataset_description.json from {dataset_desc_path}")
        desc = read_bids_json(dataset_desc_path)
        if not isinstance(desc, dict):
            raise ValueError(f"Expected {dataset_desc_path} to contain a JSON object")
    else:
        logger.info("Creating new derived dataset_description.json")
        desc = {
            # these must be present
            "Name": os.path.basename(root),
            "BIDSVersion": "1.1.1",
        }
    desc["DatasetType"] = "derivative"
    generated_by = desc.setdefault("GeneratedBy", [])
    if not isinstance(generated_by, list):
        generated_by = []
        desc["GeneratedBy"] = generated_by

    repo_root = os.path.dirname(os.path.abspath(__file__))
    commit = get_git_commit_id(repo_root)
    generated_by.append(
        {
            "Name": "eegprep",
            "Description": "The EEGPrep data pipeline",
            "Version": commit or "",
            "CodeURL": "https://github.com/sccn/eegprep",
        }
    )

    orig_doi = desc.get("DatasetDOI") or ""

    # determine the dataset URL: prefer existing SourceDatasets URL, then infer
    existing_url = ""
    source_datasets = desc.get("SourceDatasets", [])
    if not isinstance(source_datasets, list):
        source_datasets = []
    for src in source_datasets:
        if isinstance(src, dict) and src.get("URL"):
            existing_url = src["URL"]
            break
    if existing_url:
        dataset_url = existing_url
    elif '/openneuro.ds' in orig_doi:
        ds_name = orig_doi.split('/openneuro.', 1)[1].split('.')[0]
        dataset_url = f"https://openneuro.org/datasets/{ds_name}"
    else:
        folder_name = os.path.basename(root)
        if folder_name.startswith('ds') and folder_name[2:8].isdigit():
            dataset_url = f"https://openneuro.org/datasets/{folder_name[:8]}"
        else:
            dataset_url = ""
    source_entry = {}
    if dataset_url:
        source_entry["URL"] = dataset_url
    if orig_doi:
        source_entry["DOI"] = orig_doi
    desc["SourceDatasets"] = [source_entry] if source_entry else []
    # note that the actual epoched data *can* be absent if there were no matching
    # event markers in any study file, which we can't determine at this point
    desc['IsEpoched'] = epoched
    return desc


def _check_read_access(fpath: str, EEG: Optional[dict] = None) -> None:
    """Raise PermissionError if a stored .set file or its .fdt file cannot be opened.

    With EEG, the .fdt file matters only if saving EEG would replace it, or replace the .set file that describes it.
    """
    paths = [fpath]
    if EEG is None or _save_two_files(EEG, ''):
        paths.append(os.path.splitext(fpath)[0] + '.fdt')
    else:
        _check_removable(fpath)
    for path in paths:
        if os.path.exists(path):
            with open(path, 'rb'):
                pass


def _check_not_open_for_writing(fpath: str) -> None:
    """Raise PermissionError if another program has a MATLAB v7.3 .set file open for writing."""
    try:
        with h5py.File(fpath, 'r'):
            pass
    except BlockingIOError as e:
        raise PermissionError(f"{fpath} is open in another program. Close it there, then run again.") from e
    except OSError:
        # Missing, damaged and non-HDF5 files can still be replaced.
        pass


def _access_denied(path: str) -> bool:
    """Return whether opening an existing file is refused. On Windows, os.access does not show this."""
    if os.path.isdir(path):
        return False
    try:
        with open(path, 'rb'):
            return False
    except PermissionError:
        return True


def _check_removable(fpath: str) -> None:
    """Raise PermissionError if a stored .set file cannot be opened, or may need an .fdt file that cannot be opened."""
    fpath_fdt = os.path.splitext(fpath)[0] + '.fdt'
    if not os.path.exists(fpath):
        return
    if _access_denied(fpath):
        raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), fpath)
    if os.path.exists(fpath_fdt) and _access_denied(fpath_fdt):
        try:
            # a .set file that loads now holds its own samples
            with eeg_checkset_strict_mode(False):
                pop_loadset(fpath)
        except (OSError, ValueError) as e:
            raise PermissionError(errno.EACCES, os.strerror(errno.EACCES), fpath_fdt) from e


def _write_events_tsv(EEG: dict, fpath: str) -> None:
    """Write EEG['event'] to a BIDS events.tsv (onset/duration in seconds).

    Event latencies are 1-based samples (latency 1 = first sample) and may be
    fractional; durations are in samples. For epoched data, latencies are
    concatenated across epochs, so onsets are relative to the start of the
    concatenated epoched array.
    """
    have_hed_column = EEG['etc'].get('event_column', None) == 'HED'
    columns = ['onset', 'duration', 'trial_type'] + (['HED'] if have_hed_column else [])
    srate = EEG['srate']
    with open(fpath, 'w', newline='\n') as fp:
        print('\t'.join(columns), file=fp)
        for e in EEG['event']:
            ev_type = e['type']
            ev_time = (e['latency'] - 1) / srate
            ev_dur = (e.get('duration') or 0.0) / srate
            if np.isnan(ev_dur):
                ev_dur = 0.0
            row = [ev_time, ev_dur, ev_type] + ([ev_type] if have_hed_column else [])
            print('\t'.join(str(r) for r in row), file=fp)


def _plain_hash_value(value: Any) -> Any:
    """Convert NumPy values for hashing while preserving Python container types."""
    if isinstance(value, (np.generic, np.ndarray)) and value.ndim == 0:
        return value.item()
    if isinstance(value, (np.ndarray, tuple)):
        return tuple(_plain_hash_value(v) for v in value)
    if isinstance(value, list):
        return [_plain_hash_value(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain_hash_value(v) for k, v in value.items()}
    return value


def _recorded_steps(EEG: dict) -> dict:
    return json.loads(EEG['etc'].get(_CACHED_STEPS_KEY, '{}'))


def _record_steps(EEG: dict, report: dict, stages: tuple[str, ...]) -> None:
    # A JSON string preserves nulls and numeric types through the .set round trip.
    steps = _recorded_steps(EEG)
    steps.update({stage: report[stage] for stage in stages})
    EEG['etc'][_CACHED_STEPS_KEY] = json.dumps(_json_safe(json_safe(steps)), allow_nan=False)


def _restore_recorded_steps(EEG: dict, report: dict, skipped: list) -> None:
    # A stage recorded in a loaded file is part of the data, whatever the current options ask for.
    steps = _recorded_steps(EEG)
    report.update(steps)
    skipped[:] = [stage for stage in skipped if stage not in steps]


def _legacy_override(new_and_name: Tuple[Any, str], old_and_name: Tuple[Any, str], default: Any):
    """Handle overrides with values from legacy parameters and a default if both the new and legacy parameter are None."""
    new, new_name = new_and_name
    old, old_name = old_and_name
    if old is not None:
        assert new is None, f"Only one of {new_name} and f{old_name} can be specified, but neither were set to None."
        new = old
    if new is None:
        new = default
    return new


def _json_safe(obj):
    """Replace non-finite floats with strings for JSON compliance."""
    if isinstance(obj, float) and not np.isfinite(obj):
        return str(obj)  # "-inf" / "inf" / "nan"
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    return obj


def bids_preproc(
    root: str,
    *,
    # BIDS loader parameters
    ApplyChanlocs: Optional[bool] = None,
    ApplyEvents: Optional[bool] = None,
    ApplyMetadata: Optional[bool] = None,
    EventColumn: Optional[str] = None,
    Subjects: Sequence[str | int] | str | int | None = None,
    Sessions: Sequence[str | int] | str | int | None = None,
    Runs: Sequence[str | int] | str | int | None = None,
    Tasks: Sequence[str | int] | str | int | None = None,
    # Overall run configuration
    SkipIfPresent: bool = True,
    NumJobs: Optional[int] = None,
    ReservePerJob: str = '',
    UseHashes: bool = False,
    ReturnData: bool = False,
    OutputDir: Optional[str] = None,
    # Overall processing parameters
    SamplingRate: Optional[float] = None,
    OnlyChannelsWithPosition: bool = True,
    OnlyModalities: Union[str, Sequence[str]] = (),
    WithInterp: bool = False,
    WithICA: bool = False,
    WithPicard: bool = False,
    ICAAlgorithm: str = 'runica',
    AmicaArgs: dict | None = None,
    WithICLabel: bool = False,
    WithReport: bool = True,
    CommonAverageReference: bool = True,
    # Core cleaning parameters
    ChannelCriterion: Union[float, str] = 0.8,
    LineNoiseCriterion: Union[float, str] = 4.0,
    BurstCriterion: Union[float, str] = 5.0,
    WindowCriterion: Union[float, str] = 0.25,
    Highpass: Union[str, Tuple[float, float]] = (0.25, 0.75),
    # Detail cleaning parameters
    ChannelCriterionMaxBadTime: float = 0.5,
    BurstCriterionRefMaxBadChns: Union[float, str] = 0.075,
    BurstCriterionRefTolerances: Union[Tuple[float, float], str] = (-np.inf, 5.5),
    BurstRejection: str = 'off',
    WindowCriterionTolerances: Union[Tuple[float, float], str] = (-np.inf, 7),
    FlatlineCriterion: Union[float, str] = 5.0,
    NumSamples: int = 50,
    NoLocsChannelCriterion: float = 0.45,
    NoLocsChannelCriterionExcluded: float = 0.1,
    MaxMem: int = 64,
    Distance: str = 'euclidian',
    # Misc cleaning config
    Channels: Optional[Sequence[str]] = None,
    Channels_ignore: Optional[Sequence[str]] = None,
    availableRAM_GB: Optional[float] = None,
    # Optional epoching stage
    EpochEvents: Optional[Union[str, Sequence[str]]] = None,
    EpochLimits: Sequence[float] = (-1, 2),
    EpochBaseline: Optional[Sequence[float]] = None,
    # Derived data parameters
    StageNames: Sequence[str] = ('desc-cleaned', 'desc-picard', 'desc-iclabel', 'desc-epoch'),
    FinalDesc: Optional[str] = None,
    ReportDir: Optional[str] = None,
    MinimizeDiskUsage: bool = True,
    SaveIntermediateStages: bool = False,
    IntermediateDir: Optional[str] = None,
    # Legacy parameter names for compatibility with EEGLAB
    bidschanloc: Optional[bool] = None,
    bidsevent: Optional[bool] = None,
    bidsmetadata: Optional[bool] = None,
    eventtype: Optional[str] = None,
    subjects: Sequence[str | int] | str | int | None = None,
    sessions: Sequence[str | int] | str | int | None = None,
    runs: Sequence[str | int] | str | int | None = None,
    tasks: Sequence[str | int] | str | int | None = None,
    outputdir: Optional[str] = None,
    # Reserved parameters
    _lock: Optional[multiprocessing.Lock] = contextlib.nullcontext(),
    _n_skipped: Optional[multiprocessing.Value] = None,
    _excluded: Optional[list] = None,
    _k: int = 0,
    _n_total: int = 1,
    _n_jobs: int = 1,
    _t0: float = now(),
) -> Dict[str, Any] | List[Dict[str, Any]] | None:
    """Apply data cleaning to EEG files in a BIDS dataset.

    Parameters
    ----------
    root : str
        The root directory containing BIDS data or a single EEG file path. A path
        inside another dataset's ``derivatives/`` tree must belong to a derivative
        dataset with its own ``dataset_description.json``.

    ApplyMetadata : bool
        Whether to apply metadata from BIDS sidecar files when loading raw EEG data.
        (default True)
    ApplyEvents : bool
        Whether to apply events from BIDS sidecar files when loading raw EEG data.
        (default False)
    ApplyChanlocs : bool
        Whether to apply channel locations from BIDS sidecar files when loading raw EEG data.
        (default True)
    EventColumn : str
        Optionally the column name in the BIDS events file to use for event types; if not
        set, will be inferred heuristically.
    Subjects : Sequence[str | int], optional
        A sequence of subject identifiers or (zero-based) indices to filter the files by.
        If empty, all subjects are included.
    Sessions : Sequence[str | int], optional
        A sequence of session identifiers or (zero-based) indices to filter the files by.
        If empty, all sessions are included.
    Runs : Sequence[str | int], optional
        A sequence of run numbers or identifiers to filter the files by. If empty, all runs
        are included. Note that zero-based indexing does not apply to runs, unlike
        subjects and sessions since runs are already integers.
    Tasks : Sequence[str] | str, optional
        A sequence of task names or single task to filter the files by. If empty, all
        tasks are included (default is an empty sequence).
    OutputDir : str
        Destination for derivative files. The default is '{root}/derivatives/eegprep',
        where '{root}' is the dataset root. A single folder name with or without
        a trailing separator goes under '{root}/derivatives/'. Paths starting with
        'derivatives/' start at the dataset root. Other relative paths, including
        '.' and '..', start in the current working directory. Absolute paths are
        used as given. The destination cannot be the input dataset root or
        a folder whose 'derivatives/' directory is or contains the input dataset.

    SkipIfPresent : bool
        Reuse existing stage files. When cleaning, ICA or ICLabel runs again for
        a recording, its matching later files are removed and the requested
        stages are rebuilt. If one of these .set files or its .fdt file cannot be
        read, none is removed and the recording stops with an error. An unreadable
        .fdt file that no .set file uses is kept while the others are removed. The
        recording then stops only if a requested stage would replace that .fdt
        file. A stage with a damaged header or a missing sample file is rebuilt
        too. The samples of the last output are read, and checked for damage, only
        with ReturnData=True. Regardless of SkipIfPresent, a write lock on a later
        MATLAB v7.3 .set file stops removal and fails the recording.
    NumJobs : int, optional
        The number of jobs to run in parallel. If set to -1, this will default to the
        number of logical cores on the system. If the ReservePerJob clause is also
        specified, this will be treated as a maximum, otherwise as the *total*. If neither
        of the two parameters is specified, a single job will run.
        Note: as usual when running multiple processes in Python, you need to use the
        if __name__ == "__main__": guard pattern in your main processing script.
    ReservePerJob : str
        Optionally the resource amount and type to reserve per job, e.g. '4GB' or '2CPU';
        the run will then use as many jobs as fit within the system resources of the specified type.
        You can add a margin after a colon, as in '4GB:10GB' or '2CPU:10%'.
        You can also specify a total or maximum number of jobs, such as
        '10total' or '10max'. Multiple criteria can be provided as a
        comma-separated list, for example '4GB:20%, 2CPU, 5max'. If neither
        ReservePerJob nor NumJobs is specified, a single job will run. The
        system also runs serially in debug mode and on platforms that do not
        cleanly support multiprocessing.
        Tip: a good way to size this is to perform a serial run and to monitor how much
        peak RAM a single job takes, and then setting this to <PeakUsage>GB:<YourMargin>GB
        where YourMargin is however much you want to leave to other programs, e.g., 5GB
        (this will depend on what else you expect to be running on the machine).
    UseHashes : bool
        Whether to bake hashes into intermediate file names; if you experiment
        with alternative preprocessing settings, it is recommended to enable this or disable
        the SkipIfPresent option since otherwise the routine may pick up a stale result.
        The hash of the cleaned file leaves out WithICA, WithICLabel, ICAAlgorithm,
        AmicaArgs, and the options of the later stages, so changing them reuses the
        cleaned file.
    ReturnData : bool
        Whether to return the final EEG data objects as a list. Note that this can use
        quite a lot of memory for large studies and it may be better to iterate over
        the preprocessed files in downstream analyses.

    OnlyChannelsWithPosition : bool
        Whether to retain only channels for which positions were recorded or could be
        inferred. If this is not set, then OnlyModalities should be set so as to retain
        only modalities that should be preprocessed together.
    OnlyModalities : str or Sequence[str], optional
        If set, retain only channels that have the associated modalities. A single
        name can be given as a plain string. If enabled, this is typically set to
        ['EEG'] but may also include other ExG modalities such as EOG or EMG that
        have the same unit and scale as EEG. If non-electrophysiological modalities
        are included, some artifact removal steps may not function correctly.
        If no channel meets the selection criteria, bids_preproc keeps all channels,
        logs a warning and records the reason in the report.
    SamplingRate : float
        Desired sampling rate for the preprocessed data. If not specified, will retain
        the original sampling rate.
    WithInterp : bool
        Restore dropped channels by interpolation. If original labels repeat or a
        cleaned channel label is absent from the original recording, skip
        interpolation and record the reason. Set SkipIfPresent=False to rebuild
        cleaned files saved with older labels.
    WithICA : bool
        Whether to apply PICARD ICA decomposition after cleaning.
    AmicaArgs : dict or None
        Additional keyword arguments for AMICA when ICAAlgorithm='amica',
        e.g. {'num_models': 2, 'max_iter': 500}.
    WithICLabel : bool
        Classify components after ICA and remove those with a Muscle or Eye
        probability above 0.9 without prompting. Enables WithICA automatically.
    CommonAverageReference : bool
        Whether to transform the EEG data to a common average referencing scheme;
        recommended for cross-study processing.

    ChannelCriterion : float or 'off'
        Minimum channel correlation threshold for channel cleaning; channels below
        this value are considered bad. Pass 'off' to skip channel criterion. Default 0.8.
    LineNoiseCriterion : float or 'off'
        Z-score threshold for line-noise contamination; channels exceeding this are
        considered bad. 'off' disables line-noise check. Default 4.0.
    BurstCriterion : float or 'off'
        ASR standard-deviation cutoff for high-amplitude bursts; values above this
        relative to calibration data are repaired (or removed if BurstRejection='on').
        'off' skips ASR. Default 5.0.
    WindowCriterion : float or 'off'
        Fraction (0-1) or count of channels allowed to be bad per window; windows with
        more bad channels are removed. 'off' disables final window removal. Default 0.25.
    Highpass : tuple(float, float) or 'off'
        Transition band [low, high] in Hz for initial high-pass filtering. 'off' skips
        drift removal. Default (0.25, 0.75).
    ChannelCriterionMaxBadTime : float
        Maximum tolerated time (seconds or fraction of recording) a channel may be flagged
        bad before being removed. Default 0.5.
    BurstCriterionRefMaxBadChns : float or 'off'
        Maximum fraction of bad channels tolerated when selecting calibration data for ASR.
        'off' uses all data for calibration. Default 0.075.
    BurstCriterionRefTolerances : tuple(float, float) or 'off'
        Power Z-score tolerances for selecting calibration windows in ASR. 'off' uses
        all data. Default (-inf, 5.5).
    BurstRejection : str
        'on' to reject (drop) burst segments instead of reconstructing with ASR,
        'off' to apply ASR repair. Default 'off'.
    WindowCriterionTolerances : tuple(float, float) or 'off'
        Power Z-score bounds for final window removal. 'off' disables this stage.
        Default (-inf, 7).
    FlatlineCriterion : float or 'off'
        Maximum flatline duration in seconds; channels exceeding this are removed.
        'off' disables flatline removal. Default 5.0.
    NumSamples : int
        Number of RANSAC samples for channel cleaning. Default 50.
    NoLocsChannelCriterion : float
        Correlation threshold for fallback channel cleaning when no channel locations.
        Default 0.45.
    NoLocsChannelCriterionExcluded : float
        Fraction of channels excluded when assessing correlation in nolocs cleaning.
        Default 0.1.
    MaxMem : int
        Maximum memory in MB for ASR processing. Default 64.
    Distance : str
        Distance metric for ASR processing ('euclidian'). Default 'euclidian'.
    Channels : Sequence[str] or None
        Clean only these labels. Other channels keep their original values
        at the retained samples. Default None.
    Channels_ignore : Sequence[str] or None
        Skip these labels during cleaning. The skipped channels remain in
        the data passed to ICA. Default None.
    availableRAM_GB : float or None
        Available system RAM in GB to adjust MaxMem. Default None.

    EpochEvents : str or Sequence[str] or None
        Optionally a list of event types or regular expression matching event types
        at which to time-lock epochs. If None (default), no epoching is done. If [],
        will time-lock to every event in the data (warning, this can amplify the data
        if epochs overlap!)
    EpochLimits : Sequence[float]
        The time limits in seconds relative to the event markers for epoching. Default (-1, 2).
    EpochBaseline : Sequence[float] or None
        Optionally a time range in seconds relative to the event markers for baseline
        correction. If None (default), no baseline correction is applied. The special
        value None can be used to refer to the respective end of the epoch limits,
        as in (None, 0).

    StageNames : Sequence[str]
        list of file name parts for the preprocessing stages, in the order of cleaning,ica,iclabel;
        these can be adjusted when working with different preprocessed versions (e.g., using
        different parameters for cleaning). It is recommended that these start with 'desc-'.
        With UseHashes=True, StageNames and FinalDesc are not part of the hash.
    FinalDesc : str or None
        Optional desc- label for the final output file. If None (default), uses the last
        stage name from StageNames. An empty string '' adds no desc- label
        (e.g., sub-01_task-rest_eeg.set instead of sub-01_task-rest_desc-cleaned_eeg.set).
        If the input already has a desc- entity, the new label is appended to it
        (e.g., desc-preproc and desc-final give desc-preprocfinal).
    ReportDir : str or None
        Optional directory for report JSON files. If None (default), reports are saved
        alongside the data files. If set (e.g., 'code/reports'), reports are saved there
        relative to the output directory.
    MinimizeDiskUsage : bool
        When WithICLabel=True, the default (True) skips saving the separate
        ICA file (desc-picard). Set MinimizeDiskUsage=False to keep that file
        and rebuild it on reruns if it is missing.
    SaveIntermediateStages : bool
        Also save the data after each stage computed in this call as
        <recording>_stage<NN>_<name>_py.set in IntermediateDir. Default False.
        Stages loaded from existing files are not saved again. Set SkipIfPresent=False
        to save all stages. If another program has a MATLAB v7.3 stage file
        open for writing, bids_preproc keeps it and logs its path as an error.
        It also keeps the stage and logs the path as an error if it cannot
        read the .set or .fdt file.
    IntermediateDir : str or None
        Directory for the extra stage files. If None (default), no extra files are saved.

    bidsmetadata : bool
        alias for ApplyMetadata
    bidsevent : bool
        alias for ApplyEvents
    bidschanloc : bool
        alias for ApplyChanlocs
    eventtype : str
        alias for EventColumn
    subjects : Sequence[str | int], optional
        alias for Subjects
    sessions : Sequence[str | int], optional
        alias for Sessions
    runs : Sequence[str | int], optional
        alias for RUns
    tasks : Sequence[str] | str, optional
        alias for Tasks
    outputdir : str
        alias for OutputDir

    Returns
    -------
    result : Dict[str,Any] | List[Dict[str, Any]] | None
        Depending on ReturnData, either a list of EEG objects (if BIDS root folder was
        specified) or a single EEG object (if a single file was specified), otherwise None.
        A recording with no data left after cleaning is left out of the returned list
        (a single file call returns None). When WithReport is True on a BIDS root folder,
        excluded recordings are written to ``excluded_recordings.json`` in OutputDir
        (or ``os.path.join(OutputDir, ReportDir)`` when ReportDir is set). An existing
        recording report with ``Excluded`` keeps that recording out while
        ``SkipIfPresent=True``, unless a later run saved a cleaned file with data.
        When a run with ``SkipIfPresent=False`` leaves a recording out, the cleaned, ICA,
        ICLabel, epoch and final files of an earlier run are removed. Its ``.tsv`` and
        ``.json`` files stay. If the input name has a ``desc-`` label, only those of
        the cleaned file stay.
    """
    import_optional_dependency("bids", feature="bids_preproc")
    if isinstance(OnlyModalities, str) and OnlyModalities:
        OnlyModalities = [OnlyModalities]
    if isinstance(EpochEvents, np.ndarray):
        EpochEvents = EpochEvents.tolist()
    if isinstance(OnlyModalities, np.ndarray):
        OnlyModalities = np.atleast_1d(OnlyModalities).tolist()
    kwargs = {k: v for k, v in locals().items() if not k.startswith('_')}
    del kwargs['root']  # we don't need the root here, only in the function body
    from eegprep import (
        bids_list_eeg_files,
        clean_artifacts,
        pop_load_frombids,
        eeg_checkset,
        pop_saveset,
        eeg_runica,
        eeg_picard,
        iclabel,
        pop_resample,
        eeg_interp,
        pop_select,
        pop_reref,
        eeg_icflag,
        pop_subcomp,
    )
    from eegprep.functions.popfunc.eeg_amica import eeg_amica
    from .bids import checked_root_for_fpath, gen_derived_fpath

    def hash_suffix(ignore: Optional[set] = None, *, prefix='#') -> str:
        """Get a hash for all options that affect results minus the ones listed in ignore.

        Unless UseHashes is False (in which case an empty string is returned).
        """
        if not UseHashes:
            return ''
        # set of options in hash_options that do NOT influence the processing result; all others
        # are used to calc an options hash
        non_proc_options = {
            'root',
            # both only set the label in front of the hash
            'StageNames',
            'FinalDesc',
            'Subjects',
            'Sessions',
            'Runs',
            'Tasks',
            'SkipIfPresent',
            'NumJobs',
            'ReservePerJob',
            'ReturnData',
            'OutputDir',
            'MinimizeDiskUsage',
            'WithReport',
            'ReportDir',
            'SaveIntermediateStages',
            'IntermediateDir',
            'UseHashes',
            'subjects',
            'sessions',
            'runs',
            'tasks',
            'outputdir',
            'bidschanloc',
            'bidsevent',
            'bidsmetadata',
            'eventtype',
            'WithPicard',
        }
        if ignore is not None:
            non_proc_options = non_proc_options | ignore
        # and collection of options that DO influence results
        proc_options = {
            k: _plain_hash_value(hash_options[k]) for k in sorted(hash_options) if k not in non_proc_options
        }
        options_str = ','.join([f'{k}:{v!r}' for k, v in proc_options.items()])
        # get an abbreviated options hash (note: this is only used to uniquely identify
        # the final result, but we're not currently using that for preproc options)
        hasher = hashlib.sha256()
        hasher.update(options_str.encode('utf-8'))
        options_hash = hasher.hexdigest()[:8]
        return prefix + options_hash

    # handle support for legacy parameters and defaults
    ApplyChanlocs = _legacy_override((ApplyChanlocs, 'ApplyChanlocs'), (bidschanloc, 'bidschanloc'), True)
    ApplyEvents = _legacy_override((ApplyEvents, 'ApplyEvents'), (bidsevent, 'bidsevent'), False)
    ApplyMetadata = _legacy_override((ApplyMetadata, 'ApplyMetadata'), (bidsmetadata, 'bidsmetadata'), True)
    EventColumn = _legacy_override((EventColumn, 'EventColumn'), (eventtype, 'eventtype'), '')
    OutputDir = _legacy_override((OutputDir, 'OutputDir'), (outputdir, 'outputdir'), '{root}/derivatives/eegprep')
    Subjects = _legacy_override((Subjects, 'Subjects'), (subjects, 'subjects'), ())
    Sessions = _legacy_override((Sessions, 'Sessions'), (sessions, 'sessions'), ())
    Runs = _legacy_override((Runs, 'Runs'), (runs, 'runs'), ())
    Tasks = _legacy_override((Tasks, 'Tasks'), (tasks, 'tasks'), ())

    # account for the NumJobs parameter
    if NumJobs == -1:
        NumJobs = os.cpu_count()
    if NumJobs is not None:
        if ReservePerJob:
            ReservePerJob = f"{ReservePerJob},{NumJobs}max"
        else:
            ReservePerJob = f"{NumJobs}total"

    # other sanity checks
    if len(StageNames) != 4:
        raise ValueError(
            "StageNames, if given, must be a list of 4 strings, as in: "
            "['desc-cleaned', 'desc-picard', 'desc-iclabel', 'desc-epoch']."
        )
    if WithPicard:
        ICAAlgorithm = 'picard'
        WithICA = True
    if FinalDesc is not None:
        StageNames = list(StageNames)
        if EpochEvents is not None:
            StageNames[3] = FinalDesc
        elif WithICLabel:
            StageNames[2] = FinalDesc
        elif WithICA:
            StageNames[1] = FinalDesc
        else:
            StageNames[0] = FinalDesc
    if WithICLabel and not WithICA:
        logger.warning("WithICLabel=True implies WithICA=True; setting WithICA=True.")
        WithICA = True
    # the hash reads the options as resolved above; kwargs stays as typed for the folder run
    hash_options = {
        **kwargs,
        'ApplyChanlocs': ApplyChanlocs,
        'ApplyEvents': ApplyEvents,
        'ApplyMetadata': ApplyMetadata,
        'EventColumn': EventColumn,
        'WithICA': WithICA,
        'ICAAlgorithm': ICAAlgorithm,
    }

    late_opts = {'WithInterp', 'EpochLimits', 'EpochEvents', 'EpochBaseline', 'CommonAverageReference'}
    ica_opts = {'WithICA', 'WithICLabel', 'ICAAlgorithm', 'AmicaArgs'}
    keywords = {
        'cleaned': StageNames[0] + hash_suffix(ignore=ica_opts | late_opts),
        'ica': StageNames[1] + hash_suffix(ignore={'WithICLabel'} | late_opts),
        'iclabel': StageNames[2] + hash_suffix(ignore=late_opts),
        'epoch': StageNames[3] + hash_suffix(ignore={'CommonAverageReference'}),
        'final': 'desc-final' + hash_suffix(),
    }
    report_keyword = 'desc-report' + hash_suffix()

    def output_paths(recording, destination):
        paths = {
            stage: gen_derived_fpath(recording, outputdir=destination, keyword=keyword)
            for stage, keyword in keywords.items()
        }
        report = gen_derived_fpath(recording, outputdir=destination, keyword=report_keyword, extension='.json')
        if ReportDir is not None:
            report = os.path.join(destination, ReportDir, os.path.basename(report))
        paths['report'] = report
        return {name: os.path.normpath(path) for name, path in paths.items()}

    def joins_label(path, *stages):
        # gen_derived_fpath joins a stage label to an entity that the name already has.
        keys = tuple(keywords[stage].partition('-')[0] + '-' for stage in stages)
        return any(part.startswith(keys) for part in os.path.basename(path).split('_'))

    def sidecar_paths(recording, destination, stage):
        joined = joins_label(recording, stage)
        return {
            suffix: os.path.normpath(
                gen_derived_fpath(
                    recording,
                    outputdir=destination,
                    keyword=keywords[stage] if joined else '',
                    suffix=suffix,
                    extension='.json' if suffix in ('coordsystem', 'eeg') else '.tsv',
                )
            )
            for suffix in ('events', 'channels', 'electrodes', 'coordsystem', 'eeg')
        }

    def check_collisions(selected, destination):
        # A disabled stage can still have cached files from a previous run.
        # Names that differ only by case are one file on most macOS and Windows disks.
        # The extension is ignored: a saved recording reads the _eeg.json of the same name.
        def folded_stem(path):
            return os.path.splitext(os.path.abspath(path))[0].casefold()

        # Outputs of unselected recordings can be there from another call.
        # Two unselected recordings may share a path, since this call writes neither.
        neighbors = [
            path for folder in sorted({os.path.dirname(fn) for fn in selected}) for path in _eeg_files_in(folder)
        ]
        owners = {}
        for recordings, find_owner in ((selected, owners.setdefault), (neighbors, owners.get)):
            for recording in recordings:
                paths = output_paths(recording, destination)
                sidecars = {sidecar_paths(recording, destination, stage)['eeg'] for stage in keywords}
                if WithReport and folded_stem(paths['report']) in map(folded_stem, sidecars):
                    raise ValueError(
                        f"bids_preproc: the report and the EEG sidecar of {recording} share output path "
                        f"{paths['report']}. Choose another stage label or set ReportDir."
                    )
                for path in (*paths.values(), *sorted(sidecars)):
                    owner = find_owner(folded_stem(path), recording)
                    if folded_stem(owner) != folded_stem(recording):
                        raise ValueError(f"bids_preproc: {owner} and {recording} share output path {path}")

    if not os.path.isdir(root) and root.endswith(eeg_extensions):
        fn = os.path.abspath(root)  # process a single file
        source_root = checked_root_for_fpath(fn)
        OutputDir = _checked_outputdir(OutputDir, source_root)
        if _n_skipped is None:
            # Folder calls already checked every selected recording before starting workers.
            check_collisions([fn], OutputDir)
            _n_skipped = multiprocessing.Value('i', 0)

        paths = output_paths(fn, OutputDir)
        fpath_cln = paths['cleaned']
        fpath_picard = paths['ica']
        fpath_iclabel = paths['iclabel']
        fpath_epoch = paths['epoch']
        fpath_final = paths['final']
        fpath_report = paths['report']
        # Without such a label, one set of sidecars applies to all stages by BIDS inheritance.
        own_sidecars = joins_label(fn, *keywords)

        desc_path = os.path.join(OutputDir, 'dataset_description.json')
        output_path = Path(OutputDir).resolve()
        # A description between source_root and fn would change root_for_fpath(fn) on the next call.
        if not os.path.exists(desc_path) and not (
            Path(fn).parent.resolve().is_relative_to(output_path)
            and not Path(source_root).resolve().is_relative_to(output_path)
        ):
            desc_text = json.dumps(_derived_description(source_root, epoched=EpochEvents is not None), indent=4)
            try:
                os.makedirs(OutputDir, exist_ok=True)
                with open(desc_path, 'x', newline='\n') as f:
                    f.write(desc_text)
            except FileExistsError as e:
                if e.filename != desc_path:
                    raise
            except OSError as e:
                if not isinstance(e, PermissionError) and e.errno != errno.EROFS:
                    raise
                logger.error(f"Failed to write {desc_path}: {e}")

        # JSON report file
        if os.path.exists(fpath_report):
            logger.info(f"Found existing report file: {fpath_report}; extending.")
            with open(fpath_report, 'r') as f:
                try:
                    report = json.load(f)
                except json.JSONDecodeError as e:
                    logger.warning(f"Failed to parse existing report file {fpath_report}, overwriting.")
                    report = {
                        "Errors": [
                            f"Failed to parse existing report file: {e}. Prior report was overridden/regenerated."
                        ],
                    }
        else:
            report = {}
        report["LastUpdated"] = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
        if "Errors" not in report:
            report["Errors"] = []

        # stages for reporting purposes
        needed_files = []
        # whether we need to generate/load a _final.set file
        need_final = False

        StagesToGo = ['Import']
        need_final = True

        if OnlyModalities or OnlyChannelsWithPosition:
            StagesToGo += ['ChannelSelection']
            need_final = True
        if SamplingRate:
            StagesToGo += ['Resample']
            need_final = True

        StagesToGo += ['CleanArtifacts']

        if WithICLabel:
            needed_files += [fpath_cln]
            if not MinimizeDiskUsage:
                needed_files += [fpath_picard]
            needed_files += [fpath_iclabel]
            StagesToGo += ['ICA', 'ICLabel']
        elif WithICA:
            needed_files += [fpath_cln, fpath_picard]
            StagesToGo += ['ICA']
        else:
            needed_files += [fpath_cln]
        need_final = False

        if WithInterp:
            StagesToGo += ['ChannelInterp']
            need_final = True

        if EpochEvents is not None:
            needed_files += [fpath_epoch]
            StagesToGo += ['Epoching']
            need_final = False

        if CommonAverageReference:
            StagesToGo += ['CommonAverageReference']
            need_final = True

        if need_final:
            needed_files += [fpath_final]
        SkippedStages = [s for s in all_stages if s not in StagesToGo]

        def exclude_recording() -> None:
            logger.warning(f"Leaving out {fn}: {EXCLUDED_REASON}")
            report["Excluded"] = {"Reason": EXCLUDED_REASON}
            for stage in _POST_CLEAN_STAGES:
                if stage in StagesToGo:
                    report[stage] = {"Applied": "Skipped", "Reason": EXCLUDED_REASON}
            if _excluded is not None:
                _excluded.append(fn)

        def cleaned_file_has_data() -> bool:
            if not os.path.exists(fpath_cln):
                return False
            try:
                if _stage_file_complete(fpath_cln):
                    with eeg_checkset_strict_mode(False):
                        return pop_loadset(fpath_cln, loadmode='info')['pnts'] > 0
            except OSError as e:
                logger.warning(f"Cannot read {fpath_cln}: {e}")
            # a damaged or protected file gets the usual handling below
            return True

        restore_report = False
        if "Excluded" in report:
            # a later run, possibly one without a report, may have saved a cleaned file with data
            if SkipIfPresent and not cleaned_file_has_data():
                excluded_info = report["Excluded"]
                reason = (
                    excluded_info.get("Reason", EXCLUDED_REASON) if isinstance(excluded_info, dict) else EXCLUDED_REASON
                )
                logger.warning(f"Leaving out {fn}: {reason}")
                if _excluded is not None:
                    _excluded.append(fn)
                with _lock:
                    _n_skipped.value += 1
                return None
            _clear_exclusion(report)
            restore_report = WithReport
        for st in SkippedStages:
            report[st] = {"Applied": False}

        EEG = None
        last_file = needed_files[-1]
        last_file_readable = True
        if SkipIfPresent and ReturnData and all(os.path.exists(fn) for fn in needed_files):
            try:
                with eeg_checkset_strict_mode(False):
                    EEG = pop_loadset(last_file)
            except PermissionError:
                # the files may be intact, so do not overwrite them
                raise
            except (OSError, ValueError) as e:
                _check_read_access(last_file)
                logger.error(f"Failed to load existing file {last_file}: {e}. Recomputing.")
                last_file_readable = False

        try:
            reuse_cleaned = SkipIfPresent and _stage_file_complete(fpath_cln)
            others_complete = reuse_cleaned and all(
                _stage_file_complete(fn) for fn in needed_files[:-1] if fn != fpath_cln
            )
            if others_complete and last_file_readable and (last_file == fpath_cln or _stage_file_complete(last_file)):
                logger.info(f"*** Skipping {fn} as preprocessed file(s) already exists: {', '.join(needed_files)} ***")
                # Keep the original report when skipping the recording, unless it names a superseded exclusion.
                WithReport = restore_report
                if restore_report:
                    with eeg_checkset_strict_mode(False):
                        report.update(_recorded_steps(pop_loadset(last_file, loadmode='info')))
                # an empty last file can also come from a later stage, such as epoching with no complete epoch
                if EEG is not None and _has_no_data(EEG) and not cleaned_file_has_data():
                    logger.warning(f"Leaving out {fn}: {EXCLUDED_REASON}")
                    if _excluded is not None:
                        _excluded.append(fn)
                    EEG = None
                with _lock:
                    _n_skipped.value += 1
                    return EEG
            # whether only the _final.set file has to be written again
            repair_final = others_complete and need_final and os.path.exists(fpath_final)

            # if we get here we need to process at least one stage
            EEG = None

            # calc new ETA
            elapsed = now() - _t0
            with _lock:
                n_processed = max(0, _k - _n_skipped.value)
            n_remaining = _n_total - _k
            if n_processed >= _n_jobs:
                time_per_job = elapsed / n_processed
                eta = time_per_job * n_remaining
                ETA = humanize_seconds(eta)
            else:
                ETA = 'estimating...'

            logger.info(f"*** Processing [{_k + 1}/{_n_total} | ETA {ETA}] {fn} ***")

            try:
                # noinspection PyUnresolvedReferences
                from threadpoolctl import threadpool_limits

                limit = num_cpus_from_reservation(ReservePerJob, default=4)
                thread_ctx = threadpool_limits(limits=limit, user_api='blas')
            except ImportError:
                logger.warning("threadpoolctl not installed, using default thread limits.")
                thread_ctx = contextlib.nullcontext()

            old_chanlocs = None
            with thread_ctx:

                def save_stage(EEG, stage_num, stage_name):
                    """Save intermediate stage if requested."""
                    if SaveIntermediateStages and IntermediateDir:
                        os.makedirs(IntermediateDir, exist_ok=True)
                        base = (
                            os.path.basename(fn)
                            .replace('.set', '')
                            .replace('.vhdr', '')
                            .replace('.edf', '')
                            .replace('.bdf', '')
                        )
                        stage_file = f'{base}_stage{stage_num:02d}_{stage_name}_py.set'
                        stage_path = os.path.join(IntermediateDir, stage_file)
                        try:
                            _check_not_open_for_writing(stage_path)
                            _check_read_access(stage_path)
                            pop_saveset(EEG, stage_path)
                            logger.info(f"Saved stage {stage_num} ({stage_name}) to {stage_path}")
                        except Exception as e:
                            logger.error(f"Failed to save stage {stage_num} ({stage_name}): {e}")

                def write_sidecars(EEG, stage):
                    sidecars = sidecar_paths(fn, OutputDir, stage)

                    # rewrite the events file
                    fpath_events = sidecars['events']
                    if len(EEG['event']):
                        _write_events_tsv(EEG, fpath_events)
                    elif os.path.exists(fpath_events):
                        logger.info(f"Removing {fpath_events} because the new data have no events.")
                        os.remove(fpath_events)

                    # rewrite the channels file
                    fpath_channels = sidecars['channels']
                    with open(fpath_channels, 'w', newline='\n') as fp:
                        print('name\ttype\tunits', file=fp)
                        for ch in EEG['chanlocs']:
                            ch_type = ch.get('type', 'EEG')
                            ch_unit = 'uV' if ch_type == 'EEG' else 'n/a'
                            print(f"{ch['labels']}\t{ch_type}\t{ch_unit}", file=fp)

                    # rewrite the electrodes file
                    fpath_elecs = sidecars['electrodes']
                    with open(fpath_elecs, 'w', newline='\n') as fp:
                        print('name\tx\ty\tz', file=fp)
                        for ch in EEG['chanlocs']:
                            if chanloc_has_coords(ch):
                                print(f"{ch['labels']}\t{ch['X']}\t{ch['Y']}\t{ch['Z']}", file=fp)

                    # rewrite/update the coordsystem file
                    fpath_coordsystem = sidecars['coordsystem']
                    coordsystem = dict(EEG['etc'].get('BIDSCoordsystem', {}))
                    coordsystem.update(
                        {
                            "EEGCoordinateSystem": "EEGLAB",
                            "EEGCoordinateUnits": "mm",
                            "EEGCoordinateSystemDescription": "ALS | +x is front, +y is left, +z is up",
                        }
                    )
                    with open(fpath_coordsystem, 'w', newline='\n') as fp:
                        json.dump(coordsystem, fp, indent=4)

                    # rewrite/update the _eeg.json file
                    fpath_eeg = sidecars['eeg']
                    if own_sidecars:
                        content = metadata_for_bids_file(layout_for_fpath(fn), fn)
                    elif os.path.exists(fpath_eeg):
                        content = read_bids_json(fpath_eeg)
                    else:
                        content = {}

                    # rewrite mandatory fields
                    if (ref := EEG.get('ref', 'unknown')) != 'unknown' or 'EEGReference' not in content:
                        content['EEGReference'] = ref
                    if content.get('PowerLineFrequency', 'n/a') == 'n/a':
                        inherited = metadata_for_bids_file(layout_for_fpath(fn), fn)
                        content['PowerLineFrequency'] = inherited.get('PowerLineFrequency', 'n/a')
                    content['SamplingFrequency'] = EEG['srate']

                    labels = [
                        str(lab['type']).lower() if isinstance(lab['type'], str) else repr(lab['type'])
                        for lab in EEG['chanlocs']
                    ]
                    content['EEGChannelCount'] = n_eeg = sum(lab == 'eeg' for lab in labels)
                    content['ECGChannelCount'] = n_ecg = sum(lab == 'ecg' for lab in labels)
                    content['EMGChannelCount'] = n_emg = sum(lab == 'emg' for lab in labels)
                    content['EOGChannelCount'] = n_eog = sum(lab == 'eog' for lab in labels)
                    n_trig = sum(lab == 'trig' for lab in labels)
                    content['MiscChannelCount'] = len(EEG['chanlocs']) - (n_eeg + n_ecg + n_emg + n_eog + n_trig)

                    if 'MISCChannelCount' in content:
                        del content['MISCChannelCount']
                    if 'TriggerChannelCount' in content:
                        del content['TriggerChannelCount']

                    # other things that likely changed as a result of preprocessing
                    is_epoched = EEG['data'].ndim == 3
                    if not is_epoched:
                        content.pop('EpochLength', None)
                        content['RecordingDuration'] = EEG['xmax'] - EEG['xmin']
                    else:
                        content['EpochLength'] = EEG['xmax'] - EEG['xmin']
                        content['RecordingDuration'] = (EEG['xmax'] - EEG['xmin']) * EEG['data'].shape[-1]
                    if is_epoched:
                        content['RecordingType'] = 'epoched'
                    elif any(ev['type'] == 'boundary' for ev in EEG['event']):
                        content['RecordingType'] = 'discontinuous'
                    else:
                        content['RecordingType'] = 'continuous'

                    # complete a few fields that may be missing
                    # Note: EEGPlacementScheme is not in the BIDS schema but is
                    # commonly used; only add it if already present in source sidecar
                    if 'EEGPlacementScheme' not in content:
                        labelscheme = EEG['etc'].get('labelscheme')
                        if labelscheme and labelscheme != 'unknown':
                            content['EEGPlacementScheme'] = labelscheme

                    if ('SoftwareFilters' not in content) or not isinstance(content['SoftwareFilters'], dict):
                        content['SoftwareFilters'] = sw_filts = {}
                    else:
                        sw_filts = content['SoftwareFilters']

                    filter_report = deepcopy(report)
                    # mapping from the name in the report to the name in the _eeg file
                    filter_names = {
                        'Resample': 'pop_resample',
                        'CleanArtifacts': 'clean_artifacts',
                        'ICA': 'eeg_runica',
                        'ChannelInterp': 'eeg_interp',
                        'Epoching': 'pop_epoch+pop_rmbase' if EpochBaseline is not None else 'pop_epoch',
                        'CommonAverageReference': 'pop_reref',
                    }
                    # An extended report can hold later steps of a previous run.
                    done = {'cleaned': 'CleanArtifacts', 'ica': 'ICA', 'iclabel': 'ICA', 'epoch': 'Epoching'}
                    if stage in done:
                        steps = list(filter_names)
                        filter_names = {step: filter_names[step] for step in steps[: steps.index(done[stage]) + 1]}
                    # Interpolation and epoching are never loaded from cache when this writer runs.
                    reset_filters = {'eeg_interp', 'pop_epoch', 'pop_epoch+pop_rmbase'}
                    for in_report, in_filters in filter_names.items():
                        flt = filter_report.get(in_report)
                        # Cached steps may have no usable report. Keep their existing sidecar entries.
                        applied = flt.pop('Applied', None) if isinstance(flt, dict) else None
                        if in_report in SkippedStages or applied is False:
                            reset_filters.add(in_filters)
                        elif applied is True:
                            reset_filters.discard(in_filters)
                            sw_filts[in_filters] = flt

                    # Own sidecars start from the input metadata, so they hold no entry of an earlier run.
                    if not own_sidecars:
                        # A disabled step can still be part of the input recording's history.
                        source_path = os.path.splitext(fn)[0] + '.json'
                        source = read_bids_json(source_path) if os.path.isfile(source_path) else {}
                        source_filters = source.get('SoftwareFilters')
                        for name in sorted(reset_filters):
                            if isinstance(source_filters, dict) and name in source_filters:
                                sw_filts[name] = source_filters[name]
                            else:
                                sw_filts.pop(name, None)

                    with open(fpath_eeg, 'w', newline='\n') as fp:
                        json.dump(_json_safe(json_safe(content)), fp, indent=4, allow_nan=False)

                def save_output(EEG, stage):
                    pop_saveset(EEG, paths[stage])
                    if own_sidecars:
                        write_sidecars(EEG, stage)

                def drop_stale(*stages):
                    def remove(path):
                        if os.path.exists(path):
                            logger.info(f"Removing {path} because an earlier stage was recomputed.")
                            os.remove(path)

                    # Check every file before the first removal so a lock leaves all later files intact.
                    for stage in stages:
                        _check_not_open_for_writing(paths[stage])
                    if SkipIfPresent:
                        # Refuse before the first removal, so a protected dataset stays complete.
                        for stage in stages:
                            _check_removable(paths[stage])
                    for stage in stages:
                        # The .fdt can be left alone if an earlier removal failed halfway.
                        for path in (paths[stage], os.path.splitext(paths[stage])[0] + '.fdt'):
                            if SkipIfPresent and os.path.exists(path) and _access_denied(path):
                                # No .set file needs this .fdt. The stage that would replace it checks it.
                                logger.warning(f"Keeping {path}, which cannot be read and is not used by a .set file.")
                                continue
                            remove(path)

                    sidecars = {stage: set(sidecar_paths(fn, OutputDir, stage).values()) for stage in keywords}
                    kept = set().union(*(sidecars[stage] for stage in keywords if stage not in stages))
                    for path in sorted(set().union(*(sidecars[stage] for stage in stages)) - kept):
                        if not os.path.exists(path):
                            continue
                        folder, name = os.path.split(path)
                        stem = name.rpartition('_')[0] + '_'
                        # A file saved under another label can still inherit from this sidecar.
                        if not any(f.startswith(stem) and f.endswith('_eeg.set') for f in os.listdir(folder)):
                            remove(path)

                def select_channels(EEG, report=None):
                    """Apply channel selection, optionally update the provided report in-place."""
                    if report is None:
                        report = {}
                    keep = np.ones_like(EEG['chanlocs'], dtype=bool)
                    if OnlyChannelsWithPosition:
                        keep &= [chanloc_has_coords(ch) for ch in EEG['chanlocs']]
                    if OnlyModalities:
                        OM = [m.upper() for m in OnlyModalities]

                        def get_chan_type(ch):
                            """Get channel type, handling nan and non-string types."""
                            typ = ch.get('type')
                            # Return None for nan, None, or other non-string types (will be excluded)
                            if typ is None:
                                return None
                            if isinstance(typ, float) and np.isnan(typ):
                                return None
                            if not isinstance(typ, str):
                                return None
                            return typ.upper()

                        keep &= [get_chan_type(ch) in OM for ch in EEG['chanlocs']]
                    retain = np.flatnonzero(keep).tolist()
                    if 0 < len(retain) < len(EEG['chanlocs']):
                        EEG = pop_select(EEG, channel=retain)
                        EEG = eeg_checkset(EEG)
                        report["ChannelSelection"] = {
                            "Applied": True,
                            "Retain": [ch['labels'] for ch in EEG['chanlocs']],
                        }
                    elif OnlyModalities and not retain:
                        types = sorted({typ for ch in EEG['chanlocs'] if (typ := get_chan_type(ch))})
                        reason = (
                            f"No channel selection applied: OnlyModalities={OnlyModalities!r} with "
                            f"OnlyChannelsWithPosition={OnlyChannelsWithPosition} retains no channel, so all "
                            f"{len(EEG['chanlocs'])} channels are kept. "
                            f"Channel types present: {', '.join(types) or 'none'}."
                        )
                        logger.warning(reason)
                        report["ChannelSelection"] = {"Applied": False, "Reason": reason}
                    else:
                        detail = 'no' if not retain else 'all'
                        logger.info(f"No channel selection applied: {detail} channels retained")
                        report["ChannelSelection"] = {"Applied": False}
                    return EEG

                if reuse_cleaned:
                    logger.info(f"Found {fpath_cln}, skipping clean_artifacts stage.")
                    try:
                        with eeg_checkset_strict_mode(False):
                            EEG = pop_loadset(fpath_cln)
                    except PermissionError:
                        # the files may be intact, so do not overwrite them
                        raise
                    except (OSError, ValueError) as e:
                        _check_read_access(fpath_cln)
                        # this can happen if a previous export was truncated eg due to
                        # file-write error
                        logger.error(f"Failed to load existing cleaned file {fpath_cln}: {e}. Recomputing.")
                if EEG is not None:
                    _restore_recorded_steps(EEG, report, SkippedStages)
                    # The cached file already went through every stage up to CleanArtifacts.
                    del StagesToGo[: StagesToGo.index('CleanArtifacts') + 1]
                else:
                    EEG, import_report = pop_load_frombids(
                        fn,
                        bidsmetadata=ApplyMetadata,
                        bidschanloc=ApplyChanlocs,
                        bidsevent=ApplyEvents,
                        eventtype=EventColumn,
                        return_report=True,
                    )

                    # Clear any pre-existing ICA if we're going to compute fresh ICA with PICARD
                    # This avoids shape mismatches after channel interpolation
                    if WithICA and 'icaweights' in EEG and EEG['icaweights'].size > 0:
                        logger.info(f"Clearing pre-existing ICA from {fn} (will recompute with PICARD)")
                        EEG['icaweights'] = np.array([])
                        EEG['icasphere'] = np.array([])
                        EEG['icawinv'] = np.array([])
                        EEG['icaact'] = np.array([])

                    StagesToGo.remove('Import')
                    save_stage(EEG, 1, 'import')

                    report["Import"] = {
                        "ApplyMetadata": ApplyMetadata,
                        "ApplyChanlocs": ApplyChanlocs,
                        "ApplyEvents": ApplyEvents,
                        "EventColumn": EventColumn,
                        "InputFile": {
                            "Filename": os.path.basename(fn),
                            "Relpath": _dataset_relpath(fn),
                            "Filesize": os.path.getsize(fn),
                        },
                        # these are kept for back compat with previously generated reports
                        "bidsmetadata": ApplyMetadata,
                        "bidschanloc": ApplyChanlocs,
                        "bidsevent": ApplyEvents,
                        "eventtype": EventColumn,
                        **import_report,
                    }

                    if OnlyChannelsWithPosition or OnlyModalities:
                        EEG = select_channels(EEG, report)
                        StagesToGo.remove('ChannelSelection')
                        save_stage(EEG, 2, 'chansel')
                    else:
                        report["ChannelSelection"] = {"Applied": False}

                    if SamplingRate:
                        EEG = pop_resample(EEG, SamplingRate)
                        report["Resample"] = {
                            "Applied": True,
                            "SamplingRate": SamplingRate,
                        }
                        StagesToGo.remove('Resample')
                        save_stage(EEG, 3, 'resample')
                    else:
                        logger.info("No resampling requested, keeping original sampling rate.")
                        report["Resample"] = {"Applied": False}

                    old_events = EEG['event']
                    old_chanlocs = EEG['chanlocs']

                    needs_recalc = True
                    if reuse_cleaned:
                        logger.info(f"Found {fpath_cln}, skipping cleaning stage.")
                        try:
                            EEG = pop_loadset(fpath_cln)
                            _restore_recorded_steps(EEG, report, SkippedStages)
                            needs_recalc = False
                        except (OSError, ValueError):
                            logger.warning(
                                f"Encountered read error trying to look up "
                                f"cached derivative data {fpath_cln}. Recomputing."
                            )
                    if needs_recalc:
                        if SkipIfPresent:
                            # with FinalDesc='desc-final', this .fdt can hold the final samples
                            _check_read_access(fpath_cln, EEG)
                        EEG, *_ = clean_artifacts(
                            EEG,
                            ChannelCriterion=ChannelCriterion,
                            LineNoiseCriterion=LineNoiseCriterion,
                            BurstCriterion=BurstCriterion,
                            WindowCriterion=WindowCriterion,
                            Highpass=Highpass,
                            ChannelCriterionMaxBadTime=ChannelCriterionMaxBadTime,
                            BurstCriterionRefMaxBadChns=BurstCriterionRefMaxBadChns,
                            BurstCriterionRefTolerances=BurstCriterionRefTolerances,
                            BurstRejection=BurstRejection,
                            WindowCriterionTolerances=WindowCriterionTolerances,
                            FlatlineCriterion=FlatlineCriterion,
                            NumSamples=NumSamples,
                            NoLocsChannelCriterion=NoLocsChannelCriterion,
                            NoLocsChannelCriterionExcluded=NoLocsChannelCriterionExcluded,
                            MaxMem=MaxMem,
                            Distance=Distance,
                            Channels=Channels,
                            Channels_ignore=Channels_ignore,
                            availableRAM_GB=availableRAM_GB,
                        )
                        report["CleanArtifacts"] = {
                            "Applied": True,
                            "ChannelCriterion": ChannelCriterion,
                            "LineNoiseCriterion": LineNoiseCriterion,
                            "BurstCriterion": BurstCriterion,
                            "WindowCriterion": WindowCriterion,
                            "Highpass": Highpass,
                            "ChannelCriterionMaxBadTime": ChannelCriterionMaxBadTime,
                            "BurstCriterionRefMaxBadChns": BurstCriterionRefMaxBadChns,
                            "BurstCriterionRefTolerances": BurstCriterionRefTolerances,
                            "BurstRejection": BurstRejection,
                            "WindowCriterionTolerances": WindowCriterionTolerances,
                            "FlatlineCriterion": FlatlineCriterion,
                            "NumSamples": NumSamples,
                            "NoLocsChannelCriterion": NoLocsChannelCriterion,
                            "NoLocsChannelCriterionExcluded": NoLocsChannelCriterionExcluded,
                            "MaxMem": MaxMem,
                            "Distance": Distance,
                        }

                        no_data = _has_no_data(EEG)
                        if no_data:
                            # the cleaned file is removed below, so a lock on it must stop the first removal too
                            _check_not_open_for_writing(fpath_cln)
                        # Remove stale outputs before saving so an interrupted run can resume safely.
                        drop_stale('ica', 'iclabel', 'epoch', 'final')
                        if no_data:
                            # left in place, the next cached run would return its rejected samples
                            _remove_replaced_file(fpath_cln, fn)
                        else:
                            _record_steps(EEG, report, ('Import', 'ChannelSelection', 'Resample', 'CleanArtifacts'))
                            save_output(EEG, 'cleaned')
                            StagesToGo.remove('CleanArtifacts')
                            save_stage(EEG, 8, 'window')

                if _has_no_data(EEG):
                    exclude_recording()
                    return None

                if WithICA:
                    ica_loaded = False
                    if SkipIfPresent and _stage_file_complete(fpath_picard):
                        logger.info(f"Found {fpath_picard}, skipping PICARD stage.")
                        try:
                            EEG = pop_loadset(fpath_picard)
                            _restore_recorded_steps(EEG, report, SkippedStages)
                            ica_loaded = True
                        except PermissionError:
                            # the files may be intact, so do not overwrite them
                            raise
                        except (OSError, ValueError) as e:
                            _check_read_access(fpath_picard)
                            logger.warning(f"Failed to load existing ICA file {fpath_picard}: {e}. Recomputing.")
                    elif WithICLabel and MinimizeDiskUsage and SkipIfPresent and _stage_file_complete(fpath_iclabel):
                        try:
                            EEG = pop_loadset(fpath_iclabel)
                            logger.info(f"Skipping ICA because {fpath_iclabel} already contains the ICA result.")
                            ica_loaded = True
                        except PermissionError:
                            # the files may be intact, so do not overwrite them
                            raise
                        except (OSError, ValueError) as e:
                            _check_read_access(fpath_iclabel)
                            logger.warning(
                                f"Failed to load existing ICLabel file {fpath_iclabel}: {e}. Recomputing ICA."
                            )
                    if not ica_loaded:
                        save_ica = not WithICLabel or not MinimizeDiskUsage
                        if SkipIfPresent and save_ica:
                            # an .fdt left without its .set may hold the only copy of the samples
                            _check_read_access(fpath_picard, EEG)
                        if ICAAlgorithm == 'picard':
                            EEG = eeg_picard(EEG)
                        elif ICAAlgorithm == 'amica':
                            EEG = eeg_amica(EEG, posact=True, sortcomps=True, **(AmicaArgs or {}))
                        else:
                            EEG = eeg_runica(EEG, posact=True, sortcomps=True, rndreset='off')
                        EEG = eeg_checkset(EEG)
                        report["ICA"] = {
                            "Type": ICAAlgorithm.upper(),
                            "Applied": True,
                        }
                        _record_steps(EEG, report, ('ICA',))
                        drop_stale('iclabel', 'epoch', 'final')
                        if save_ica:
                            save_output(EEG, 'ica')
                        save_stage(EEG, 9, 'ica')
                    StagesToGo.remove('ICA')
                else:
                    report["ICA"] = {
                        "Applied": False,
                    }

                if WithICLabel:
                    iclabel_loaded = False
                    if SkipIfPresent and _stage_file_complete(fpath_iclabel):
                        logger.info(f"Found {fpath_iclabel}, skipping ICLabel stage.")
                        try:
                            EEG = pop_loadset(fpath_iclabel)
                            _restore_recorded_steps(EEG, report, SkippedStages)
                            iclabel_loaded = True
                        except PermissionError:
                            # the files may be intact, so do not overwrite them
                            raise
                        except (OSError, ValueError) as e:
                            _check_read_access(fpath_iclabel)
                            logger.warning(f"Failed to load existing ICLabel file {fpath_iclabel}: {e}. Recomputing.")
                    if not iclabel_loaded:
                        if SkipIfPresent:
                            _check_read_access(fpath_iclabel, EEG)
                        EEG = iclabel(EEG)

                        # Flag components based on ICLabel classifications
                        # Match MATLAB: pop_icflag([NaN NaN;0.9 1;0.9 1;NaN NaN;NaN NaN;NaN NaN;NaN NaN])
                        # This flags Muscle > 0.9 OR Eye > 0.9
                        thresholds = np.array(
                            [
                                [np.nan, np.nan],  # Brain
                                [0.9, 1.0],  # Muscle
                                [0.9, 1.0],  # Eye
                                [np.nan, np.nan],  # Heart
                                [np.nan, np.nan],  # Line Noise
                                [np.nan, np.nan],  # Channel Noise
                                [np.nan, np.nan],  # Other
                            ]
                        )
                        EEG = eeg_icflag(EEG, thresholds)

                        # Save stage 10 BEFORE component removal (for comparison)
                        save_stage(EEG, 10, 'iclabel')

                        EEG = pop_subcomp(EEG, [], gui=False)

                        drop_stale('epoch', 'final')
                        report["ICLabel"] = {
                            "Applied": True,
                        }
                        _record_steps(EEG, report, ('ICLabel',))
                        save_output(EEG, 'iclabel')
                    else:
                        report["ICLabel"] = {
                            "Applied": True,
                        }
                    StagesToGo.remove('ICLabel')
                else:
                    report["ICLabel"] = {
                        "Applied": False,
                    }

                # reinterpolate to original channel set if any channels were removed
                if WithInterp:
                    if SkipIfPresent and need_final and not CommonAverageReference:
                        _check_read_access(fpath_final, EEG)
                    if old_chanlocs is None:
                        tmp, import_report = pop_load_frombids(
                            fn,
                            bidsmetadata=ApplyMetadata,
                            bidschanloc=ApplyChanlocs,
                            bidsevent=ApplyEvents,
                            eventtype=EventColumn,
                            return_report=True,
                        )
                        if OnlyChannelsWithPosition or OnlyModalities:
                            tmp = select_channels(tmp)
                        old_chanlocs = tmp['chanlocs']
                        del tmp
                    original_labels = {ch['labels'] for ch in old_chanlocs}
                    nDropped = len(old_chanlocs) - len(EEG['chanlocs'])
                    if not nDropped:
                        report["ChannelInterp"] = {"Applied": False, "Reason": "No channels were removed"}
                    elif len(original_labels) < len(old_chanlocs):
                        # eeg_interp matches recorded rows to the original channels by label.
                        logger.warning("Duplicate channel labels prevent interpolation of dropped channels.")
                        report["ChannelInterp"] = {"Applied": False, "Reason": "Duplicate channel labels"}
                    elif any(ch['labels'] not in original_labels for ch in EEG['chanlocs']):
                        reason = "Channel labels do not match the original recording"
                        logger.warning("%s. Skipping interpolation. Run again with SkipIfPresent=False.", reason)
                        report["ChannelInterp"] = {"Applied": False, "Reason": reason}
                    else:
                        logger.info(f"Reinterpolating {nDropped} dropped channels.")
                        # note: this assumes that no non-ExG channels were dropped by
                        # the above preproc, since those can't really be restored by
                        # interpolation (although in the worst case they will contain
                        # low-amplitude noise afterwards)
                        try:
                            EEG = eeg_interp(EEG, list(old_chanlocs))

                            # fewer channels and is now incompatible with interpolated data
                            if 'icaweights' in EEG and EEG['icaweights'].size > 0:
                                if EEG['icaweights'].shape[1] != EEG['nbchan']:
                                    logger.warning(
                                        f"Clearing ICA after interpolation: ICA was done on "
                                        f"{EEG['icaweights'].shape[1]} channels but data now has "
                                        f"{EEG['nbchan']} channels"
                                    )
                                    EEG['icaweights'] = np.array([])
                                    EEG['icasphere'] = np.array([])
                                    EEG['icawinv'] = np.array([])
                                    EEG['icaact'] = np.array([])

                            report["ChannelInterp"] = {"Applied": True, "NumInterpolated": nDropped}
                        except RuntimeError as e:
                            if 'locations required' in str(e):
                                logger.warning(
                                    "Cannot reinterpolate dropped channels as original "
                                    "channel locations are missing and could not be "
                                    "inferred."
                                )
                                report["ChannelInterp"] = {
                                    "Applied": False,
                                    "Reason": "Original channel locations missing",
                                }
                            else:
                                raise
                        save_stage(EEG, 11, 'interp')
                    StagesToGo.remove('ChannelInterp')
                else:
                    report["ChannelInterp"] = {
                        "Applied": False,
                    }

                if EpochEvents is not None:
                    from eegprep.functions.popfunc.pop_epoch import pop_epoch

                    assert len(EpochLimits) == 2, "EpochLimits must be a tuple of (min, max) times in seconds."
                    events = EpochEvents
                    if (
                        EpochEvents == []
                        and len(EEG['event']) == 0
                        or all([e['type'] == 'boundary' for e in EEG['event']])
                    ):
                        # trying to epoch around any marker but got no events at all, or only boundary events
                        logger.info(f"Dataset {fn!r} has no (non-boundary) events, nothing to epoch")
                        report["Epoching"] = {"Applied": False, "Reason": "No (non-boundary) events in data"}
                    else:
                        # A final repair keeps the saved epoch file, unless an earlier
                        # stage ran again and removed it.
                        save_epoch = not repair_final or not os.path.exists(fpath_epoch)
                        try:
                            with eeg_checkset_strict_mode(False):
                                EEG, *_ = pop_epoch(EEG, types=EpochEvents, lim=EpochLimits)
                                if EpochBaseline is not None:
                                    from eegprep.functions.popfunc.pop_rmbase import pop_rmbase

                                    assert len(EpochBaseline) == 2, (
                                        "EpochBaseline must be a tuple of (min, max) times in seconds or None."
                                    )
                                    timerange = EpochBaseline
                                    if timerange[0] is None:
                                        timerange = (EEG['times'][0] / 1000, timerange[1])
                                    if timerange[1] is None:
                                        timerange = (timerange[0], EEG['times'][-1] / 1000)
                                    if pop_rmbase_in_ms:
                                        timerange = [timerange[0] * 1000, timerange[1] * 1000]
                                    EEG = pop_rmbase(EEG, timerange=timerange)

                                if SkipIfPresent and save_epoch:
                                    _check_read_access(fpath_epoch, EEG)
                                    if need_final:
                                        # a retry would otherwise reuse the old final file next to the new epochs
                                        _check_read_access(fpath_final, EEG)
                                report["Epoching"] = {
                                    "Applied": True,
                                    "TimeLimits": EpochLimits,
                                    "EventTypes": EpochEvents,
                                    "Baseline": EpochBaseline,
                                }
                                _record_steps(EEG, report, ('ChannelInterp', 'Epoching'))
                                if save_epoch:
                                    save_output(EEG, 'epoch')
                                if EpochBaseline is None:
                                    save_stage(EEG, 12, 'epoch')
                                else:
                                    save_stage(EEG, 13, 'baseline')

                        except ValueError as e:
                            if 'is empty' in str(e) or 'of an empty dataset' in str(e):
                                report["Epoching"] = {
                                    "Applied": False,
                                    "Reason": "No events retained (possibly all crossing boundaries)",
                                }
                            else:
                                raise

                    StagesToGo.remove('Epoching')
                else:
                    report["Epoching"] = {
                        "Applied": False,
                    }

                if SkipIfPresent and need_final:
                    _check_read_access(fpath_final, EEG)

                if CommonAverageReference:
                    EEG = pop_reref(EEG, [])
                    StagesToGo.remove('CommonAverageReference')
                    report["CommonAverageReference"] = {"Applied": True}
                    save_stage(EEG, 14, 'reref')

                # optionally write out the final preprocessed file
                if need_final:
                    _record_steps(EEG, report, ('ChannelInterp', 'Epoching', 'CommonAverageReference'))
                    save_output(EEG, 'final')

                if not own_sidecars:
                    write_sidecars(EEG, 'final')

            return EEG if ReturnData else None
        except ExceptionUnlessDebug as e:
            logger.exception(f"Error processing {fn}: {e}")
            if StagesToGo:
                errorStage = StagesToGo.pop(0)
                report[errorStage] = {"Applied": 'Error', "Error": {"Message": str(e)}}
                for remaining in StagesToGo:
                    report[remaining] = {"Applied": 'Skipped', "Reason": "Previous stage failed"}
            report["Errors"].append({"Message": str(e)})
            with _lock:
                _n_skipped.value += 1
            return None
        finally:
            # rewrite report
            if WithReport:
                logger.info(f"Writing report to {fpath_report}")
                try:
                    os.makedirs(os.path.dirname(fpath_report), exist_ok=True)
                    with open(fpath_report, 'w', newline='\n') as f:
                        json.dump(_json_safe(json_safe(report)), f, indent=4, allow_nan=False)
                except OSError as e:
                    logger.error(f"Failed to write report file {fpath_report}: {e}")

    elif os.path.isdir(root):
        root = os.path.abspath(root)
        OutputDir = _checked_outputdir(OutputDir, root)
        all_files = bids_list_eeg_files(root, subjects=Subjects, sessions=Sessions, runs=Runs, tasks=Tasks)
        check_collisions(all_files, OutputDir)
        n_jobs = 1 if is_debug() else num_jobs_from_reservation(ReservePerJob)
        n_total = len(all_files)
        t0 = now()

        # The copy of a source sidecar could take the name of another recording's new sidecar.
        renamed_sidecars = [
            path
            for path in layout_for_fpath(root).get(
                suffix=['eeg', 'coordsystem'], extension='.json', return_type='filename'
            )
            if joins_label(path, *keywords)
        ]
        _copy_misc_root_files(root, OutputDir, exclude=[*all_files, *renamed_sidecars])

        # rewrite the dataset_description.json file
        dataset_desc_path = os.path.join(root, 'dataset_description.json')
        desc = _derived_description(root, epoched=EpochEvents is not None)
        fpath_dataset_desc = gen_derived_fpath(dataset_desc_path, outputdir=OutputDir, keyword='', extension='.json')
        os.makedirs(os.path.dirname(fpath_dataset_desc), exist_ok=True)
        with open(fpath_dataset_desc, 'w', newline='\n') as f:
            json.dump(desc, f, indent=4)

        with multiprocessing.Manager() as manager:
            n_skipped = manager.Value('i', 0)
            lock = manager.Lock()
            excluded = manager.list()

            if n_jobs == 1:
                # run sequentially
                results = []
                for k, fn in enumerate(all_files):
                    results.append(
                        bids_preproc(
                            fn,
                            **kwargs,
                            # reserved parameters
                            _lock=lock,
                            _n_skipped=n_skipped,
                            _excluded=excluded,
                            _k=k,
                            _n_total=n_total,
                            _n_jobs=n_jobs,
                            _t0=t0,
                        )
                    )

            else:
                # run in parallel
                logger.info(f"Running {n_jobs} parallel jobs to process {n_total} files...")
                from multiprocessing import Pool

                with Pool(n_jobs) as pool:
                    results = [
                        pool.apply_async(
                            bids_preproc,
                            args=(fn,),
                            kwds={
                                **kwargs,
                                '_lock': lock,
                                '_n_skipped': n_skipped,
                                '_excluded': excluded,
                                '_k': k,
                                '_n_total': n_total,
                                '_n_jobs': n_jobs,
                                '_t0': t0,
                            },
                        )
                        for k, fn in enumerate(all_files)
                    ]
                    # wait for all jobs to finish
                    results = [result.get() for result in results]

            excluded_set = set(list(excluded))
            excluded_files = [f for f in all_files if f in excluded_set]
            if excluded_files:
                rel_excluded = [_dataset_relpath(f) for f in excluded_files]
                logger.warning(
                    f"Left out {len(excluded_files)} recording(s) with no data after cleaning: "
                    f"{', '.join(rel_excluded)}"
                )

            results = [r for f, r in zip(all_files, results) if f not in excluded_set]

            if WithReport:
                report_dir = os.path.join(OutputDir, ReportDir) if ReportDir else OutputDir
                _update_excluded_recordings(report_dir, all_files, excluded_files)

            logger.info(
                f"Processed {n_total - n_skipped.value} files, "
                f"skipped {n_skipped.value} files, "
                f"left out {len(excluded_files)} files; total time: "
                f"{humanize_seconds(now() - t0)}."
            )

            return results if ReturnData else None
    else:
        raise ValueError(f"root must be a BIDS root folder or a supported EEG file type, got {root}")
