"""Perform ICA decomposition using pAMICA, the PyTorch implementation of AMICA."""

import copy
from contextlib import contextmanager

import numpy as np
import scipy.linalg
from threadpoolctl import ThreadpoolController, threadpool_info, threadpool_limits

from eegprep.extras import install_command
from ..miscfunc.misc import finite_matmul
from ..sigprocfunc.runamica import _AMICA_DEFAULTS
from ._ica_utils import (
    finalize_ica_fields,
    flatten_ica_data,
    reshape_ica_activations,
    scale_ica_to_rms_microvolt,
)

#: eegprep ``runamica15`` parameter, as ``_AMICA_DEFAULTS`` spells it, to pAMICA's name for it.
_PAMICA_NAMES = {
    'lrate': 'lrate',
    'minlrate': 'minlrate',
    'rho0': 'rho0',
    'do_newton': 'do_newton',
    'newt_start': 'newt_start',
    'use_min_dll': 'use_min_dll',
    'use_grad_norm': 'use_grad_norm',
    'do_mean': 'do_mean',
    'do_sphere': 'do_sphere',
    'max_decs': 'maxdecs',
    'newtrate': 'newtrate',
    'rholratefact': 'rholratefact',
    'invsigmin': 'invsigmin',
    'invsigmax': 'invsigmax',
    'do_reject': 'do_reject',
    'numrej': 'maxrej',
    'rejsig': 'rejsig',
    'rejstart': 'rejstart',
    'rejint': 'rejint',
}
_PAMICA_FLAGS = {'do_newton', 'use_min_dll', 'use_grad_norm', 'do_mean', 'do_sphere', 'do_reject'}
_EEGLAB_DEFAULTS = {
    _PAMICA_NAMES[name]: bool(_AMICA_DEFAULTS[name]) if _PAMICA_NAMES[name] in _PAMICA_FLAGS else _AMICA_DEFAULTS[name]
    for name in _PAMICA_NAMES
}
#: pAMICA's ``fit`` takes these as named arguments; every other setting is a backend keyword.
_FIT_ARGUMENTS = ('lrate', 'do_mean', 'do_sphere', 'do_newton')
#: pAMICA's in-fit sample rejection settings, recorded as the backend ran them.
_REJECTION_SETTINGS = ('do_reject', 'rejsig', 'rejstart', 'rejint', 'maxrej')
_REJECTION_INTEGERS = frozenset(_REJECTION_SETTINGS) - {'do_reject', 'rejsig'}


class PamicaFitError(RuntimeError):
    """pAMICA stopped on a degenerate reason, so the model holds non-finite parameters."""


def eeg_pamica(
    EEG,
    *,
    posact='off',
    sortcomps='off',
    n_models=1,
    n_mix=3,
    max_iter=2000,
    block_size=131072,
    seed=5489,
    device='cpu',
    threads=1,
    pcakeep=None,
    **amica_options,
):
    """Perform ICA decomposition using pAMICA's PyTorch engine, in float64.

    pAMICA is a Python implementation of AMICA (Adaptive Mixture ICA). Install it with
    ``pip install "eegprep[pamica]"``. Standard ICA fields are populated from model 0, and the
    run is recorded in ``EEG['etc']['pamica']``.

    The decomposition is computed by the ``pamica`` package, version ``EEG['etc']['pamica']['version']``,
    through its ``pamica.AMICA(backend='torch').fit`` pipeline (the ``AMICATorchNG`` class), and not by
    EEGLAB's AMICA binary. Reproducibility is pamica's promise: the same seed, data, settings and
    pamica and torch versions give bit-identical weights in float64 on the CPU with one thread, on one
    machine. The tests of this function check that on one host, by repeating a run and by replaying it
    from its record. Another platform, torch version, device or thread count is not covered. The
    settings that reproduce a run are the ones recorded in ``EEG['etc']['pamica']``: ``seed``,
    ``n_models``, ``n_mix``, ``max_iter``, ``block_size``, ``pcakeep`` and the settings below, with
    ``backend`` and ``pipeline`` naming what produced it. A comparison with EEGLAB's ``runamica15`` is
    informational, because that binary starts from a random initialization seeded by the clock.

    A setting not passed takes eegprep's ``runamica15`` default, as ``runamica._AMICA_DEFAULTS``
    states it, for ``lrate``, ``minlrate``, ``rho0``, ``do_newton``, ``newt_start``, ``use_min_dll``,
    ``use_grad_norm``, ``do_mean``, ``do_sphere``, ``newtrate``, ``rholratefact``, ``invsigmin``,
    ``invsigmax``, and the rejection settings ``do_reject``, ``numrej``, ``rejsig``, ``rejstart`` and
    ``rejint``. These follow eegprep's own table, which differs from EEGLAB's ``runamica15.m`` in
    places. eegprep's ``max_decs`` is pAMICA's ``maxdecs``, and eegprep's ``numrej`` is pAMICA's
    ``maxrej`` (3; pAMICA's own default is 1). ``do_reject`` is a flag. pAMICA's own value stands for
    every other setting: ``lratefact``, ``rholrate``, ``minrho``, ``maxrho`` and ``newt_ramp`` are not
    mapped because pAMICA's values equal eegprep's, ``pcadb`` and ``blk_min``, ``blk_step`` and
    ``blk_max`` are not mapped and differ, and ``decwindow`` and 26 other names of ``_AMICA_DEFAULTS``
    (among them the ``write``, ``update_`` and ``load_`` settings) have no pAMICA argument.
    ``block_size`` is pAMICA's 131072: the 128 of ``runamica15`` is the Fortran program's block per
    thread and does not mean the same thing. ``rejstart`` and ``rejint`` count iterations from 1, as
    Fortran AMICA does: the first pass follows iteration ``rejstart``, then every ``rejint``
    iterations, and ``maxrej`` is the most passes allowed.

    On the returned dataset, ``EEG['etc']['icaweights_beforerms'] @ EEG['icasphere']`` gives the
    pAMICA unmixing in the selected component order and sign convention. pAMICA centers each channel
    before applying the unmixing. EEGPrep applies it to uncentered data and scales the activations
    to RMS microvolts. After saving and reloading, ``eeg_checkset`` can replace the backup with the
    scaled weights. To recover the original fit, replay it from ``EEG['etc']['pamica']``. Restore the
    integer and Boolean settings to their Python types and an empty ``pcakeep`` to ``None``.
    ``icasphere`` is the identity when ``do_sphere=False``. Components stay in pAMICA's order unless
    ``sortcomps`` asks for descending activation variance.

    The record stores the rejection settings that ran (``do_reject``, ``rejsig``, ``rejstart``,
    ``rejint``, ``maxrej``). EEGLAB's ``numrej`` is ``maxrej`` here, the number of passes allowed,
    not the number that ran. Pass ``numrej`` or ``maxrej``; if both are passed and they differ, this
    function raises. The outcome is three counts and no per-sample mask, so every value stays a
    scalar: ``rejection_passes``, ``n_good_samples`` and ``n_rejected_samples``. Their sum is every
    sample of every trial. With ``do_reject`` on, pAMICA leaves its best-iterate restore unused,
    because each pass changes which samples the likelihood is averaged over, and returns the last
    iterate. The record names that iterate ``returned_iter`` (a 0-based index into the likelihood
    history, the same indexing ``best_iter`` uses when rejection is off) and omits ``best_iter`` and
    ``best_ll``, which would otherwise name the maximum of likelihoods that are not comparable.
    ``ll_history`` holds the log-likelihood of every iteration, one float64 per iteration, so the
    gain per iteration at the end of a fit that stopped on ``max_iter`` can be read without refitting.

    Parameters
    ----------
    EEG : dict
        EEGLAB-like data structure.
    posact : str | bool, optional
        If 'on' or True, normalize component signs so max(abs(activations)) is positive.
    sortcomps : str | bool, optional
        If 'on' or True, sort components by descending activation variance.
    n_models : int
        Number of ICA models to fit.
    n_mix : int
        Number of mixture components per source.
    max_iter : int
        Maximum number of training iterations.
    block_size : int
        Samples per block of pAMICA's iterations. Memory grows with it.
    seed : int | None
        Seed of pAMICA's initialization. The same seed, data and settings give identical
        weights in float64 on the CPU with one thread.
    device : str
        Torch device. Only ``'cpu'`` is covered by the reproducibility statement above.
    threads : int
        Threads for torch intra-op and the NumPy and SciPy BLAS and OpenMP pools
        during the run, restored afterwards. The record stores the count those
        pools actually ran with. A larger count is reproducible only on the host
        where it was measured.
    pcakeep : int | None
        Number of principal components to keep. Default: every channel pAMICA finds full rank.
        pAMICA ignores it when ``do_sphere=False``. The record keeps the value requested in
        ``pcakeep`` and the number of components that ran in ``rank``.
    amica_options : dict
        Further pAMICA settings, which replace the defaults above, for example ``lrate=0.1``.
        ``numrej`` is EEGLAB's name for ``maxrej``.

    Returns
    -------
    dict
        The updated EEG structure with ICA fields.

    Raises
    ------
    ImportError
        If ``pamica`` or ``torch`` is not installed.
    PamicaFitError
        If pAMICA stops on a degenerate reason. No ICA field is set.
    ValueError
        If ``numrej`` and ``maxrej`` are both passed and they differ. Pass only one of them.
    """
    amica_options = _apply_numrej_alias(amica_options)
    pamica, torch, degenerate_stops = _import_pamica()
    EEG = copy.deepcopy(EEG)
    data = flatten_ica_data(np.asarray(EEG['data'], dtype=np.float64))

    settings = {**_EEGLAB_DEFAULTS, **amica_options}
    fit_arguments = {name: settings[name] for name in _FIT_ARGUMENTS}
    backend_options = {name: value for name, value in settings.items() if name not in _FIT_ARGUMENTS}
    with _limited_threads(torch, threads) as threads_used:
        model = pamica.AMICA(n_models=n_models, n_mix=n_mix, device=device, verbose=False)
        model.fit(
            data,
            max_iter=max_iter,
            dtype=torch.float64,
            block_size=block_size,
            seed=seed,
            pcakeep=pcakeep,
            **fit_arguments,
            **backend_options,
        )

    stop_reason = model.stop_reason_
    history = np.asarray(model.ll_history_, dtype=np.float64)
    if stop_reason in degenerate_stops:
        raise PamicaFitError(
            f"pAMICA stopped on {stop_reason!r} after {len(history)} iterations and holds non-finite "
            "parameters. Lower lrate, disable do_newton, or check the data, then run it again."
        )

    EEG['icaweights'] = model.get_unmixing_matrix()
    EEG['icasphere'] = model.get_sphere()
    unmixing = finite_matmul(EEG['icaweights'], EEG['icasphere'])
    EEG['icaact'] = reshape_ica_activations(finite_matmul(unmixing, data), EEG['pnts'], EEG['trials'])
    EEG['icachansind'] = np.arange(EEG['nbchan'])

    backend = model.model_
    n_samples = data.shape[1]
    n_good_samples = n_samples if backend.good_idx is None else int(backend.good_idx.numel())
    do_reject = bool(backend.do_reject)
    if not isinstance(EEG.get('etc'), dict):
        EEG['etc'] = {}
    record = {
        'version': pamica.__version__,
        'torch': torch.__version__,
        'device': str(model.model_.device),
        'dtype': 'float64',
        'seed': seed,
        'n_models': n_models,
        'n_mix': n_mix,
        'max_iter': max_iter,
        'block_size': block_size,
        'threads': threads_used,
        'pcakeep': pcakeep,
        'rank': EEG['icaweights'].shape[0],
        'backend': type(model.model_).__name__,
        'pipeline': f"pamica.AMICA(backend='{model.backend}').fit",
        **settings,
        **{name: _recorded_rejection_setting(name, getattr(backend, name)) for name in _REJECTION_SETTINGS},
        'iterations': len(history),
        'stop_reason': stop_reason,
        'did_converge': stop_reason != 'max_iter',
        'final_ll': float(model.final_ll_),
        'll_history': history,
        'rejection_passes': int(backend.numrej),
        'n_good_samples': n_good_samples,
        'n_rejected_samples': n_samples - n_good_samples,
    }
    if do_reject:
        record['returned_iter'] = len(history) - 1
    else:
        best_iter = int(np.argmax(history))
        record['best_ll'] = float(history[best_iter])
        record['best_iter'] = best_iter
    EEG['etc']['pamica'] = record

    return scale_ica_to_rms_microvolt(finalize_ica_fields(EEG, sortcomps=sortcomps, posact=posact))


def _apply_numrej_alias(options):
    if 'numrej' not in options:
        return options
    numrej = options['numrej']
    if 'maxrej' in options and options['maxrej'] != numrej:
        raise ValueError(
            f"eeg_pamica received numrej={numrej!r} and maxrej={options['maxrej']!r}, which disagree. "
            "numrej is EEGLAB's name for maxrej. Pass only one of them."
        )
    resolved = {key: value for key, value in options.items() if key != 'numrej'}
    resolved['maxrej'] = options.get('maxrej', numrej)
    return resolved


def _recorded_rejection_setting(name, value):
    if name == 'do_reject':
        return bool(value)
    if name in _REJECTION_INTEGERS:
        return int(value)
    return float(value)


def _import_pamica():
    """Import pAMICA and torch, and return pAMICA's degenerate stop reasons with them."""
    try:
        import pamica
        import torch
        from pamica.torch_impl import AMICATorchNG
    except ImportError as exc:
        missing = (exc.name or '').split('.', 1)[0]
        if missing not in ('pamica', 'torch'):
            raise
        raise ImportError(
            f"eeg_pamica needs {missing}, and it is not installed. "
            f"Install it with {install_command('pamica')}, which installs pamica and torch."
        ) from exc
    # pAMICA names its degenerate stops in this class attribute. Reading it keeps the list from drifting.
    return pamica, torch, AMICATorchNG._DEGENERATE_STOP_REASONS


def _exercise_blas():
    """Initialize the NumPy and SciPy OpenBLAS copies."""
    matrix = np.ones((32, 32), dtype=np.float64)
    np.linalg.svd(matrix, full_matrices=False)
    scipy.linalg.svd(matrix, full_matrices=False)


def _openmp_library_filename(lib):
    return str(lib.filepath).replace("\\", "/").rsplit("/", 1)[-1]


def _openmp_library_is_stub(lib):
    """Return whether ``lib`` is Torch's ``libiompstubs`` library.

    That file exports the OpenMP entry points and the getter stays at 1.
    """
    return "libiompstubs" in _openmp_library_filename(lib).lower()


def _require_thread_count(torch, threads):
    """Return ``threads`` when torch intra-op, every BLAS pool, and every live OpenMP pool use it."""
    intra = int(torch.get_num_threads())
    mismatches = []
    if intra != threads:
        mismatches.append(f"torch intra-op is {intra}")
    for pool in threadpool_info():
        if pool["user_api"] != "blas":
            continue
        count = pool["num_threads"]
        if count is None or int(count) == threads:
            continue
        mismatches.append(f"blas/{pool['internal_api']} is {int(count)}")
    for lib in ThreadpoolController().select(user_api="openmp").lib_controllers:
        count = lib.get_num_threads()
        if count is None or int(count) == threads or _openmp_library_is_stub(lib):
            continue
        mismatches.append(f"openmp/{_openmp_library_filename(lib)} is {int(count)}")
    if mismatches:
        raise RuntimeError(f"requested {threads} threads but " + "; ".join(mismatches))
    return threads


@contextmanager
def _limited_threads(torch, threads):
    """Run the block at ``threads`` intra-op and BLAS/OpenMP threads, then restore them.

    The BLAS copies are initialized first, so their first call cannot put the
    environment count back.
    """
    threads = int(threads)
    _exercise_blas()
    previous = torch.get_num_threads()
    torch.set_num_threads(threads)
    try:
        with threadpool_limits(limits=threads):
            _exercise_blas()
            running = _require_thread_count(torch, threads)
            yield running
            _require_thread_count(torch, threads)
    finally:
        torch.set_num_threads(previous)
