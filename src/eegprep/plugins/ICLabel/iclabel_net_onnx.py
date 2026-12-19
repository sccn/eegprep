"""ONNX Runtime backend for the packaged ICLabel default network.

This is the runtime counterpart to :mod:`iclabel_net`, the PyTorch definition
used only to export the network. It runs ``iclabel.onnx``, the
full-precision network built by ``tools/iclabel/export_iclabel_onnx.py``,
through onnxruntime, so ICLabel classification does not need PyTorch. Under
Emscripten (Pyodide) the backend is chosen when this module is first
imported, and inference goes through the host's ONNX Runtime Web bridge in
:mod:`iclabel_net_onnx_web` instead; the host loads ``iclabel_int8.onnx``, the
8-bit weight-only network built by ``tools/iclabel/quantize_iclabel_onnx.py``.
"""

import functools
import numbers
import os
import sys

import numpy as np

from eegprep.extras import missing_onnxruntime_message
from eegprep.plugins.ICLabel.iclabel_net_onnx_web import MODEL_FILE as BROWSER_MODEL_FILE

INPUT_NAMES = ('image', 'psdmed', 'autocorr')
OUTPUT_NAME = 'output'
# The full-precision network the native backend loads. The browser host loads iclabel_int8.onnx instead.
MODEL_FILE = 'iclabel.onnx'
# True in Pyodide, where only the asynchronous ONNX Runtime Web backend exists.
IS_EMSCRIPTEN = sys.platform == 'emscripten'
# The packaged network this platform runs, recorded in the classification as ``network``.
NETWORK_FILE = BROWSER_MODEL_FILE if IS_EMSCRIPTEN else MODEL_FILE


def require_onnxruntime(feature='iclabel'):
    """Import onnxruntime, or raise ``ImportError`` naming the ``iclabel`` extra.

    Args:
        feature: Name of the calling function, used in the error message.

    Returns:
        The ``onnxruntime`` module.
    """
    try:
        import onnxruntime
    except ImportError as e:
        raise ImportError(missing_onnxruntime_message(feature)) from e
    return onnxruntime


def check_num_threads(num_threads):
    """Raise ``ValueError`` unless ``num_threads`` is ``None`` or a positive integer."""
    if num_threads is not None and (
        isinstance(num_threads, bool) or not isinstance(num_threads, numbers.Integral) or num_threads < 1
    ):
        raise ValueError(
            f"ICLabel: num_threads must be a positive integer, or None for onnxruntime's default; got {num_threads!r}."
        )


def get_session(num_threads=None):
    """Return the onnxruntime session that runs the packaged ICLabel network.

    onnxruntime starts its own thread pools, which ``OMP_NUM_THREADS`` and
    ``threadpoolctl`` do not reach. Each thread count has its own session,
    built on first use and then reused.

    Args:
        num_threads: ``None`` lets onnxruntime choose its thread pools, which
            can start one thread per core. A positive integer sets both the
            intra-op and the inter-op thread count.

    Returns:
        onnxruntime.InferenceSession: Its ``get_session_options()`` report the
        thread counts it was built with; 0 means onnxruntime's default.

    Raises:
        ValueError: If ``num_threads`` is not ``None`` or a positive integer.
        ImportError: If onnxruntime is not installed; the message names the
            ``eegprep[iclabel]`` extra.
    """
    check_num_threads(num_threads)
    return _cached_session(None if num_threads is None else int(num_threads))


@functools.cache
def _cached_session(num_threads):
    ort = require_onnxruntime()
    options = ort.SessionOptions()
    if num_threads is not None:
        options.intra_op_num_threads = num_threads
        options.inter_op_num_threads = num_threads
    model_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), MODEL_FILE)
    return ort.InferenceSession(model_path, sess_options=options, providers=['CPUExecutionProvider'])


def run_iclabel_net(image, psdmed, autocorr, *, num_threads=None):
    """Run the packaged ICLabel network through onnxruntime.

    Args:
        image: NCHW float32 topography array, ``(N, 1, 32, 32)``.
        psdmed: NCHW float32 spectrum array, ``(N, 1, 1, 100)``.
        autocorr: NCHW float32 autocorrelation array, ``(N, 1, 1, 100)``.
        num_threads: onnxruntime thread count; see :func:`get_session`.

    Returns:
        numpy.ndarray: Network output ``(N, 7, 1, 1)``, shaped like the torch
        model's output.

    Raises:
        RuntimeError: Under Emscripten, where only the asynchronous backend exists.
        ValueError: If ``num_threads`` is not ``None`` or a positive integer.
        ImportError: If onnxruntime is not installed; the message names the
            ``eegprep[iclabel]`` extra.
    """
    if IS_EMSCRIPTEN:
        raise RuntimeError(
            "ICLabel synchronous ONNX execution is unavailable under Emscripten; use await run_iclabel_net_async(...)."
        )
    session = get_session(num_threads)
    inputs = {
        INPUT_NAMES[0]: np.asarray(image, dtype=np.float32),
        INPUT_NAMES[1]: np.asarray(psdmed, dtype=np.float32),
        INPUT_NAMES[2]: np.asarray(autocorr, dtype=np.float32),
    }
    (output,) = session.run([OUTPUT_NAME], inputs)
    return output


if IS_EMSCRIPTEN:
    from eegprep.plugins.ICLabel.iclabel_net_onnx_web import run_iclabel_net_async as _run_iclabel_net_async
else:

    async def _run_iclabel_net_async(image, psdmed, autocorr):
        return run_iclabel_net(image, psdmed, autocorr)


async def run_iclabel_net_async(image, psdmed, autocorr):
    """Run the platform-selected ICLabel backend asynchronously."""
    return await _run_iclabel_net_async(image, psdmed, autocorr)
