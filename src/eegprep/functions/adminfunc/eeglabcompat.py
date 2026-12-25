"""EEGLAB compatibility utilities."""

import importlib
import logging
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io

from eegprep.extras import import_optional_dependency, missing_matlab_message
from eegprep.functions.adminfunc.pymat import py2mat
from eegprep.plugins.clean_rawdata.private.options import burst_rejection_is_on
from ..popfunc.pop_loadset import pop_loadset
from ..popfunc.pop_saveset import pop_saveset

logger = logging.getLogger(__name__)
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
REPO_ROOT = PACKAGE_ROOT.parent.parent
EEGLAB_ROOT_ENV = "EEGPREP_EEGLAB_ROOT"
MATLAB_OPTIONS_ENV = "EEGPREP_MATLAB_OPTIONS"

# can be either 'OCT' (for Oct2Py) or 'MAT' (MATLAB engine)
default_runtime = 'MAT'


def _temp_dir() -> str:
    """Return the directory for temporary .set files used by MATLAB roundtrips.

    Resolved lazily so that importing this module has no filesystem side
    effect; the fallback ``temp/`` directory is created only when a MATLAB
    roundtrip actually runs.
    """
    if 'TEMP_DIR' in os.environ:
        return os.environ['TEMP_DIR']
    if 'TMPDIR' in os.environ:
        return os.environ['TMPDIR']
    temp_dir = str(REPO_ROOT / 'temp')
    os.makedirs(temp_dir, exist_ok=True)
    return temp_dir


def _stash_double_eeg_data(engine, varname: str, path: str) -> None:
    """Save double ``data`` and ``icaact`` as MATLAB holds them before ``pop_saveset``.

    ``pop_saveset.m:225-226`` stores ``icaact`` as ``[]``. ``eeg_checkset.m:1000``
    recomputes activations only when that field is empty or the wrong size.
    """
    engine.eval(
        (
            f"if isstruct({varname}) && isfield({varname}, 'data') && isnumeric({varname}.data), "
            f"eegprep_roundtrip_data = double({varname}.data); "
            f"if isfield({varname}, 'icaact'), eegprep_roundtrip_icaact = {varname}.icaact; "
            "else, eegprep_roundtrip_icaact = []; end; "
            f"save('{path}', 'eegprep_roundtrip_data', 'eegprep_roundtrip_icaact', '-v7'); "
            "clear eegprep_roundtrip_data eegprep_roundtrip_icaact; "
            "end"
        ),
        nargout=0,
    )


def _restore_double_eeg_data(eeg, path: str) -> None:
    """Replace loaded single data and file activations with the MATLAB copies."""
    if not os.path.exists(path) or not isinstance(eeg, dict) or "data" not in eeg:
        return
    saved = scipy.io.loadmat(path, squeeze_me=False, mat_dtype=True)
    stashed = np.asarray(saved["eegprep_roundtrip_data"])
    current = np.asarray(eeg["data"])
    if stashed.size != current.size:
        return
    # A two-file save rebuilds the shape from the header. After eeg_eegrej,
    # stale trials=0 can turn MATLAB's (20, 0) into (20, 0, 0) on reload.
    eeg["data"] = stashed if stashed.size == 0 else np.reshape(stashed, current.shape, order="F")
    if "eegprep_roundtrip_icaact" in saved:
        eeg["icaact"] = np.asarray(saved["eegprep_roundtrip_icaact"])


def _matlab_quote(path: str) -> str:
    return str(path).replace("'", "''")


def _saved_two_files(eeg: dict) -> bool:
    datfile = eeg.get("datfile")
    if isinstance(datfile, str):
        return datfile != ""
    if isinstance(datfile, np.ndarray):
        return datfile.size > 0
    return False


def _stale_continuous_trials(eeg: dict) -> bool:
    """True when ``trials`` is 0 but ``data`` is still a 2-D continuous array.

    An empty epoch stack is ``(nbchan, pnts, 0)``. A stored 0 on a 2-D array is
    the count ``eeg_checkset.m`` lines 440-449 read before lines 821-826
    replace it from ``size(data, 3)``.
    """
    data = np.asarray(eeg["data"])
    return eeg["trials"] == 0 and data.ndim == 2 and data.size > 0


def matlab_held_data(data, eeg: dict | None = None) -> np.ndarray:
    """Return ``data`` as ``pop_loadset`` leaves ``EEG.data``.

    A two-file set is ``fread([nbchan Inf])`` then ``reshape`` to
    ``(nbchan, pnts, trials)`` (``eeg_getdatact.m``). That ``reshape`` drops a
    trailing singleton, so one trial is ``(nbchan, pnts)``. A one-file set
    keeps the stored array, and ``eeg_checkset.m`` then reshapes a 2-D array
    whose column count is a multiple of ``pnts`` into that 3-D shape.
    """
    values = np.array(np.asarray(data), dtype=np.float64, copy=True)
    if eeg is None or values.ndim < 2 or values.size == 0 or values.shape[0] == 0:
        return values
    nbchan = int(eeg.get("nbchan") or values.shape[0])
    pnts = int(eeg.get("pnts") or values.shape[1])
    trials = int(eeg.get("trials") or 1)
    if nbchan < 1 or pnts < 1 or trials < 1 or values.shape[0] != nbchan:
        return values
    target = (nbchan, pnts) if trials == 1 else (nbchan, pnts, trials)
    if values.shape == target:
        return values
    if int(np.prod(target, dtype=np.int64)) != values.size:
        return values
    if _saved_two_files(eeg) and trials == 1 and values.shape == (nbchan, pnts, 1):
        return np.reshape(values, target, order="F")
    flat_epoch = values.ndim == 2 and trials > 1 and values.shape == (nbchan, pnts * trials)
    if flat_epoch:
        return np.reshape(values, target, order="F")
    return values


def save_double_input(data, path: str, eeg: dict | None = None) -> None:
    """Write ``data`` as the double array MATLAB holds after ``pop_loadset``."""
    array = matlab_held_data(data, eeg)
    scipy.io.savemat(path, {"eegprep_input_data": np.asfortranarray(array)}, do_compression=False)


def matlab_restore_input(path: str) -> str:
    """Assign the saved double array onto ``EEG.data`` after ``pop_loadset``.

    ``pop_saveset`` may have written a float32 ``.fdt``. The shape check fails
    the call instead of continuing with that quantized array.
    """
    quoted = _matlab_quote(path)
    return (
        f"eegprep_input = load('{quoted}'); "
        "if ~(isfield(eegprep_input, 'eegprep_input_data') && isnumeric(eegprep_input.eegprep_input_data) "
        "&& isequal(size(eegprep_input.eegprep_input_data), size(EEG.data))), "
        "error('eegprep:InputTransport', 'double input does not match EEG.data'); "
        "end; "
        "EEG.data = eegprep_input.eegprep_input_data; "
        "clear eegprep_input"
    )


def _matlab_args_cell(values) -> np.ndarray:
    """Return ``values`` as a 1-by-n object array for ``savemat``.

    Building the array in one call stacks equal-shaped empty numerics into a
    2-D matrix. MATLAB then calls the target with no extra arguments.
    """
    row = np.empty(len(values), dtype=object)
    for index, value in enumerate(values):
        row[index] = value
    return row.reshape(1, -1)


def _prepare_matlab_arg(arg: Any) -> Any:
    """Return one Python value in the shape expected by MATLAB ``savemat``."""
    if isinstance(arg, (list, tuple)) and len(arg) == 0:
        return np.array([], dtype=np.float64)
    if isinstance(arg, (list, tuple)) and all(isinstance(x, str) for x in arg):
        return np.array(arg, dtype=object).reshape(1, -1)
    if isinstance(arg, (list, tuple)) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in arg):
        return np.array(arg, dtype=np.float64)
    if isinstance(arg, np.ndarray) and all(isinstance(x, (int, float, np.integer, np.floating)) for x in np.ravel(arg)):
        return np.array(arg, dtype=np.float64)
    if isinstance(arg, (int, float, np.integer, np.floating)):
        return np.array(arg, dtype=np.float64)
    if isinstance(arg, str):
        return arg
    return py2mat(arg)


def _matching_dir(parent: str | Path, *names: str) -> str | None:
    """Return the first existing directory ``parent/name``."""
    root = Path(parent)
    for name in names:
        candidate = root / name
        if candidate.is_dir():
            return str(candidate)
    return None


def _picard_plugin_paths(eeglab_root: str) -> list[str]:
    """Return the installed Picard plugin directory and its ``matlab_octave`` sources."""
    plugin = _matching_dir(Path(eeglab_root) / "plugins", "PICARD", "picard")
    if plugin is None:
        return []
    paths = [plugin]
    sources = _matching_dir(plugin, "matlab_octave")
    if sources is not None:
        paths.append(sources)
    return paths


def _resolve_eeglab_root() -> Path:
    """Return an external EEGLAB checkout for MATLAB/Octave parity calls."""
    candidates = []
    env_root = os.environ.get(EEGLAB_ROOT_ENV)
    if env_root:
        candidates.append(Path(env_root).expanduser())
    candidates.append(REPO_ROOT.parent / 'eeglab')

    for candidate in candidates:
        if (candidate / 'eeglab.m').is_file():
            return candidate

    raise ImportError(
        "EEGLAB reference checkout not found. Set EEGPREP_EEGLAB_ROOT to an "
        "EEGLAB checkout, or place one alongside the repository, when running "
        "MATLAB/Octave parity helpers."
    )


class MatlabWrapper:
    """MATLAB engine wrapper that round-trips calls involving the EEGLAB data structure through files."""

    def __init__(self, engine):
        """Initialize the MatlabWrapper.

        Parameters
        ----------
        engine : object
            The MATLAB or Octave engine.
        """
        self.engine = engine

    @staticmethod
    def marshal(a: Any) -> str:
        """Marshal a value to string representation.

        Parameters
        ----------
        a : Any
            Value to marshal.

        Returns
        -------
        str
            String representation.
        """
        if a is True:
            return 'true'
        elif a is False:
            return 'false'
        else:
            return repr(a)

    def __getattr__(self, name):
        """Get attribute, returning a wrapper for MATLAB functions.

        Parameters
        ----------
        name : str
            Name of the attribute.

        Returns
        -------
        callable
            Wrapper function.
        """

        def wrapper(*args, **kwargs):
            nargout = kwargs.pop("nargout", None)
            # arg list
            new_args = list(args)
            kwargs_list = []
            for key, value in kwargs.items():
                kwargs_list.append(f'{key}')
                kwargs_list.append(value)
            new_args.extend(kwargs_list)

            needs_roundtrip = False

            # Special case for functions that return multiple outputs
            if nargout is not None and int(nargout) > 1:
                output_names = ",".join(f"OUT{i}" for i in range(1, int(nargout) + 1))
                output_cell = ",".join(f"OUT{i}" for i in range(1, int(nargout) + 1))
                eval_str = f"if iscell(args.args), [{output_names}] = {name}(args.args{{:}}); else, [{output_names}] = {name}(args.args); end; OUT = {{{output_cell}}};"
            elif name == 'epoch':
                eval_str = f"if iscell(args.args), [OUT1,OUT2,OUT3,OUT4,OUT5,OUT6] = {name}(args.args{{:}}); else, [OUT1,OUT2,OUT3,OUT4,OUT5,OUT6] = {name}(args.args); end; OUT = {{OUT1,OUT2,OUT3,OUT4,OUT5,OUT6}};"
            elif name == 'spheric_spline':
                eval_str = f"if iscell(args.args), [OUT1,OUT2,OUT3,OUT4] = {name}(args.args{{:}}); else, [OUT1,OUT2,OUT3,OUT4] = {name}(args.args); end; OUT = {{OUT1,OUT2,OUT3,OUT4}};"
            else:
                eval_str = f"if iscell(args.args), OUT = {name}(args.args{{:}}); else, OUT = {name}(args.args); end;"

            if len(args) > 0:
                if isinstance(args[0], dict) and args[0].get('trials') is not None:
                    needs_roundtrip = True
                    new_args = new_args[1:]
                    if nargout is not None and int(nargout) > 1:
                        output_names = ",".join(f"OUT{i}" for i in range(1, int(nargout) + 1))
                        output_cell = ",".join(f"OUT{i}" for i in range(1, int(nargout) + 1))
                        eval_str = f"if iscell(args.args), [{output_names}] = {name}(EEG,args.args{{:}}); else, [{output_names}] = {name}(EEG,args.args); end; OUT = {{{output_cell}}};"
                    elif name == 'epoch':
                        eval_str = f"if iscell(args.args), [OUT1,OUT2,OUT3,OUT4,OUT5,OUT6] = {name}(EEG,args.args{{:}}); else, [OUT1,OUT2,OUT3,OUT4,OUT5,OUT6] = {name}(EEG,args.args); end; OUT = {{OUT1,OUT2,OUT3,OUT4,OUT5,OUT6}};"
                    elif name == 'spheric_spline':
                        eval_str = f"if iscell(args.args), [OUT1,OUT2,OUT3,OUT4] = {name}(EEG,args.args{{:}}); else, [OUT1,OUT2,OUT3,OUT4] = {name}(EEG,args.args); end; OUT = {{OUT1,OUT2,OUT3,OUT4}};"
                    else:
                        eval_str = f"if iscell(args.args), OUT = {name}(EEG,args.args{{:}}); else, OUT = {name}(EEG,args.args); end;"

            # convert numerical list arguments to numpy arrays
            for i, arg in enumerate(new_args):
                new_args[i] = _prepare_matlab_arg(arg)

            temp_dir = _temp_dir()
            try:
                # temporary files
                with tempfile.NamedTemporaryFile(dir=temp_dir, suffix='.set', delete=False) as temp_file1:
                    temp_filename1 = temp_file1.name
                with tempfile.NamedTemporaryFile(dir=temp_dir, suffix='.mat', delete=False) as temp_file2:
                    temp_filename2 = temp_file2.name
                result_filename = temp_filename1 + '.result.set'
                result_extra_filename = temp_filename1 + '.result.mat'
                double_data_filename = temp_filename1 + '.double.mat'
                input_double_filename = temp_filename1 + '.input.mat'
                logger.debug("MATLAB roundtrip input set path: %s", temp_filename1)
                logger.debug("MATLAB roundtrip args path: %s", temp_filename2)
                logger.debug("MATLAB roundtrip result set path: %s", result_filename)

                if len(new_args) > 0:
                    if len(new_args) > 1:
                        scipy.io.savemat(temp_filename2, {'args': _matlab_args_cell(new_args)})
                    else:
                        scipy.io.savemat(
                            temp_filename2, {'args': new_args[0]}
                        )  # [0] because other increase dim of array by 1
                    self.engine.eval(f"args = load('{temp_filename2}');", nargout=0)
                else:
                    self.engine.eval("args.args = {};", nargout=0)

                roundtrip_eeg = args[0] if args else None
                restore_stale_trials = False
                if needs_roundtrip and _stale_continuous_trials(args[0]):
                    # Two-file save reads trials 0 as an empty epoch stack.
                    # pop_loadset's eeg_checkset then drops events and replaces
                    # the count, so write 1 and put 0 back after the load.
                    roundtrip_eeg = dict(args[0])
                    roundtrip_eeg["trials"] = 1
                    restore_stale_trials = True
                if needs_roundtrip:
                    pop_saveset(roundtrip_eeg, temp_filename1, version="6")
                    save_double_input(roundtrip_eeg["data"], input_double_filename, roundtrip_eeg)
                    self.engine.eval(f"EEG = pop_loadset('{temp_filename1}');", nargout=0)
                    self.engine.eval(matlab_restore_input(input_double_filename), nargout=0)
                    if restore_stale_trials:
                        self.engine.eval("EEG.trials = 0;", nargout=0)

                logger.debug("Running in MATLAB/Octave: %s", eval_str)
                self.engine.eval(eval_str, nargout=0)

                # output
                # Functions that return numeric arrays instead of EEG structures
                numeric_output_functions = ['eeg_autocorr', 'eeg_autocorr_fftw', 'eeg_autocorr_welch']

                if (
                    needs_roundtrip
                    and nargout is not None
                    and int(nargout) > 1
                    and name not in numeric_output_functions
                ):
                    _stash_double_eeg_data(self.engine, "OUT1", double_data_filename)
                    self.engine.eval(f"pop_saveset(OUT1, '{result_filename}');", nargout=0)
                    OUT = pop_loadset(result_filename)
                    _restore_double_eeg_data(OUT, double_data_filename)
                    extra_names = ",".join(f"'OUT{i}'" for i in range(2, int(nargout) + 1))
                    self.engine.eval(f"save('-mat', '{result_extra_filename}', {extra_names});", nargout=0)
                    extra_data = scipy.io.loadmat(result_extra_filename, squeeze_me=True)
                    extras = tuple(extra_data[f"OUT{i}"] for i in range(2, int(nargout) + 1))
                    return (OUT, *extras)
                elif (needs_roundtrip or name == 'pop_loadset') and name not in numeric_output_functions:
                    # Always round-trip OUT for pop_loadset to get a proper Python EEG dict
                    _stash_double_eeg_data(self.engine, "OUT", double_data_filename)
                    self.engine.eval(f"pop_saveset(OUT, '{result_filename}');", nargout=0)
                    OUT = pop_loadset(result_filename)
                    _restore_double_eeg_data(OUT, double_data_filename)
                    return OUT
                else:
                    self.engine.eval(f"save('-mat', '{result_filename}', 'OUT');", nargout=0)
                    OUT = scipy.io.loadmat(result_filename)['OUT']

                    # Special handling for functions that return multiple outputs
                    if (
                        nargout is not None
                        and int(nargout) > 1
                        and isinstance(OUT, np.ndarray)
                        and OUT.dtype == 'object'
                    ):
                        return tuple(OUT.flatten())
                    elif name == 'epoch' and isinstance(OUT, np.ndarray) and OUT.dtype == 'object':
                        # Convert MATLAB cell array to Python tuple
                        return tuple(OUT.flatten())
                    elif name == 'spheric_spline' and isinstance(OUT, np.ndarray) and OUT.dtype == 'object':
                        # Convert MATLAB cell array to Python tuple
                        return tuple(OUT.flatten())
                    else:
                        return OUT

            finally:
                # delete temporary file
                try:
                    # noinspection PyUnboundLocalVariable
                    if os.path.exists(temp_filename1):
                        os.remove(temp_filename1)
                    if os.path.exists(temp_filename2):
                        os.remove(temp_filename2)
                    # noinspection PyUnboundLocalVariable
                    if os.path.exists(result_filename):
                        os.remove(result_filename)
                    if os.path.exists(result_filename.replace('result.set', 'result.fdt')):
                        os.remove(result_filename.replace('result.set', 'result.fdt'))
                    if os.path.exists(result_extra_filename):
                        os.remove(result_extra_filename)
                    if os.path.exists(double_data_filename):
                        os.remove(double_data_filename)
                    if os.path.exists(input_double_filename):
                        os.remove(input_double_filename)
                except OSError as e:
                    logger.warning(f"Error deleting temporary file(s) in temp dir {temp_dir}: {e}")

        return wrapper


def _matlab_startup_args() -> tuple[str, ...]:
    options = os.environ.get(MATLAB_OPTIONS_ENV, "").strip()
    # Passing an empty string would override the Engine's default startup options.
    return (options,) if options else ()


def start_matlab_engine(feature: str = "get_eeglab"):
    """Start MATLAB with EEGPREP_MATLAB_OPTIONS or the Engine defaults."""
    try:
        matlab_engine = importlib.import_module("matlab.engine")
    except ImportError as exc:
        raise ImportError(missing_matlab_message(feature)) from exc
    return matlab_engine.start_matlab(*_matlab_startup_args())


# noinspection PyDefaultArgument
def get_eeglab(
    runtime: str = default_runtime,
    *,
    auto_file_roundtrip: bool = True,
    feature: str = "get_eeglab",
    _cache={},
):
    """Get a reference to an EEGLAB namespace that is powered by the specified runtime (Octave or MATLAB).

    Args
    ----
    runtime : name of the runtime to use ('MAT' or 'OCT')
    auto_file_roundtrip : if set to True (default), EEGLAB data structures
      can be passed as arguments and returned by the engine. This is enabled
      by implicitly performing pop_saveset/pop_loadset with a temporary file
      whenever such a data structure is encountered.
    feature : name of the function the caller asked for, used when Octave is
      not installed.
    _cache : reserved for internal use
    """
    rt = runtime.lower()[:3]

    try:
        engine = _cache[rt]
    except KeyError:
        logger.info("Loading %s runtime...", runtime)
        # On the command line, type "octave-8.4.0" OCTAVE_EXECUTABLE or OCTAVE var
        path2eeglab = str(_resolve_eeglab_root())
        matlab_test_dir = REPO_ROOT / 'tests' / 'matlab'
        scripts_dir = str(REPO_ROOT / 'scripts')
        logger.debug("EEGLAB reference path: %s", path2eeglab)

        # not yet loaded, do so now
        if rt == 'oct':
            oct2py = import_optional_dependency("oct2py", feature=feature)
            get_log = oct2py.get_log
            engine = oct2py.Oct2Py(logger=get_log())
            engine.logger = get_log("new_log")
            engine.logger.setLevel(logging.WARNING)
            engine.warning('off', 'backtrace')
        elif rt == 'mat':
            engine = start_matlab_engine(feature=feature)
        else:
            raise ValueError(f"Unsupported runtime: {runtime}. Should be 'OCT' or 'MAT'")

        engine.addpath(path2eeglab + '/functions/guifunc')
        engine.addpath(path2eeglab + '/functions/popfunc')
        engine.addpath(path2eeglab + '/functions/adminfunc')
        engine.addpath(path2eeglab + '/functions/studyfunc')
        engine.addpath(path2eeglab + '/plugins/firfilt')
        engine.addpath(path2eeglab + '/functions/sigprocfunc')
        engine.addpath(path2eeglab + '/functions/miscfunc')
        engine.addpath(path2eeglab + '/plugins/dipfit')
        engine.addpath(path2eeglab + '/plugins/ICLabel')
        engine.addpath(path2eeglab + '/plugins/EEG-BIDS')
        for plugin_path in _picard_plugin_paths(path2eeglab):
            engine.addpath(plugin_path)
        engine.addpath(path2eeglab + '/plugins/clean_rawdata')
        # eegplugin_clean_rawdata adds these so rasr_nonlinear_eigenspace can call Manopt.
        manopt_root = path2eeglab + '/plugins/clean_rawdata/manopt'
        for relative in (
            '',
            '/manopt/manifolds/grassmann',
            '/manopt/tools',
            '/manopt/core',
            '/manopt/solvers/trustregions',
        ):
            manopt_path = manopt_root + relative
            if os.path.isdir(manopt_path):
                engine.addpath(manopt_path, nargout=0)
        amica_path = path2eeglab + '/plugins/amica'
        if os.path.isdir(amica_path):
            engine.addpath(amica_path, nargout=0)
        if matlab_test_dir.is_dir():
            engine.addpath(str(matlab_test_dir))
        engine.addpath(scripts_dir)
        engine.cd(path2eeglab + '/plugins/clean_rawdata/private')  # to grant access to util funcs for unit testing

        if rt == 'oct':
            engine.logger.setLevel(logging.INFO)

        _cache[rt] = engine
        logger.info("Loaded %s runtime.", runtime)

    # optionally wrap the engine in a file-roundtripping wrapper
    if auto_file_roundtrip:
        if rt == 'oct':
            engine = MatlabWrapper(engine)
        elif rt == 'mat':
            engine = MatlabWrapper(engine)
        else:
            raise ValueError(f"Unsupported runtime: {runtime}. Should be 'OCT' or 'MAT'")

    return engine


def eeg_checkset(EEG, eeglab=None):
    """Check the EEG dataset."""
    if eeglab is None:
        eeglab = get_eeglab(feature="eeg_checkset")
    return eeglab.eeg_checkset(EEG)


def clean_drifts(EEG, Transition, Attenuation, eeglab=None):
    """Remove drifts from EEG data."""
    if eeglab is None:
        eeglab = get_eeglab(feature="clean_drifts")
    return eeglab.clean_drifts(EEG, Transition, Attenuation)


def pop_eegfiltnew(EEG, locutoff=None, hicutoff=None, revfilt=False, plotfreqz=False):
    """Filter EEG data using EEGLAB's pop_eegfiltnew.

    Parameters
    ----------
    EEG : dict
        EEG data structure.
    locutoff : float, optional
        Low cutoff frequency.
    hicutoff : float, optional
        High cutoff frequency.
    revfilt : bool, optional
        Reverse filter.
    plotfreqz : bool, optional
        Plot frequency response.

    Returns
    -------
    dict
        Filtered EEG data.
    """
    if locutoff is None and hicutoff is None:
        raise ValueError('Cannot have low cutoff and high cutoff not defined')

    # Convert None to empty array for MATLAB
    if locutoff is None:
        locutoff = []
    if hicutoff is None:
        hicutoff = []

    # Use wrapper which handles EEG struct conversion via file roundtrip
    eeglab = get_eeglab(auto_file_roundtrip=True, feature="pop_eegfiltnew")
    return eeglab.pop_eegfiltnew(
        EEG, 'locutoff', locutoff, 'hicutoff', hicutoff, 'revfilt', revfilt, 'plotfreqz', plotfreqz
    )


def _matlab_false_or_off(value: Any) -> bool:
    if isinstance(value, str):
        return value == 'off'
    if value is False:
        return True
    if isinstance(value, (int, float, np.integer, np.floating)):
        return value == 0
    return False


def clean_artifacts(
    EEG,
    ChannelCriterion=False,
    LineNoiseCriterion=False,
    FlatlineCriterion=False,
    BurstCriterion=False,
    BurstRejection=False,
    WindowCriterion=0,
    Highpass=[0.25, 0.75],
    WindowCriterionTolerances=[float('-inf'), 8],
):
    """Clean artifacts from EEG data using EEGLAB's clean_artifacts.

    Parameters
    ----------
    EEG : dict
        EEG data structure.
    ChannelCriterion : bool or str, optional
        Channel criterion.
    LineNoiseCriterion : bool or str, optional
        Line noise criterion.
    FlatlineCriterion : bool or str, optional
        Flatline criterion.
    BurstCriterion : bool or str, optional
        Burst criterion.
    BurstRejection : bool or 'on'/'off' or None, optional
        True or 'on' rejects burst segments. False (default), 'off' or None
        repairs them with ASR. Other values raise ValueError.
    WindowCriterion : float, optional
        Window criterion.
    Highpass : list or str, optional
        Highpass filter.
    WindowCriterionTolerances : list, optional
        Window criterion tolerances.

    Returns
    -------
    dict
        Cleaned EEG data.
    """
    BurstRejection = 'on' if burst_rejection_is_on(BurstRejection) else 'off'
    eeglab = get_eeglab(auto_file_roundtrip=False, feature="eeglab_clean_artifacts")

    if _matlab_false_or_off(ChannelCriterion):
        ChannelCriterion = 'off'

    if _matlab_false_or_off(LineNoiseCriterion):
        LineNoiseCriterion = 'off'

    if _matlab_false_or_off(FlatlineCriterion):
        FlatlineCriterion = 'off'

    if _matlab_false_or_off(BurstCriterion):
        BurstCriterion = 'off'

    if _matlab_false_or_off(Highpass):
        Highpass = 'off'

    with tempfile.TemporaryDirectory(prefix="eegprep_clean_artifacts_") as workdir:
        input_path = Path(workdir) / "input.set"
        output_path = Path(workdir) / "output.set"
        pop_saveset(EEG, input_path, version="6")
        EEG2 = eeglab.pop_loadset(str(input_path))
        EEG3 = eeglab.clean_artifacts(
            EEG2,
            'ChannelCriterion',
            ChannelCriterion,
            'LineNoiseCriterion',
            LineNoiseCriterion,
            'FlatlineCriterion',
            FlatlineCriterion,
            'BurstCriterion',
            BurstCriterion,
            'BurstRejection',
            BurstRejection,
            'WindowCriterion',
            WindowCriterion,
            'Highpass',
            Highpass,
            'WindowCriterionTolerances',
            WindowCriterionTolerances,
        )
        eeglab.pop_saveset(EEG3, str(output_path))
        return pop_loadset(output_path)
