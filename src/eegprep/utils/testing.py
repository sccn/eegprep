"""Testing utilities."""

import importlib.util
import sys
import unittest

import numpy as np

__all__ = [
    'compare_eeg',
    'DebuggableTestCase',
    'has_optional_dependency',
    'is_debug',
    'matlab_function_exists',
]


# default to True since the round-tripping through file can force data to
# 32-bit precision depending on user settings etc
default_32_bit = True

# works around an issue where pop_loadset can at times read back a 2d array@
# as 3d
flatten_to_2d = True


def compare_eeg(a, b, rtol=0, atol=1e-7, use_32_bit=default_32_bit, err_msg=''):
    """Compare EEG time series data, with optional 32-bit precision.

    Returns:
        str: Summary of differences between a and b
    """
    if use_32_bit:
        a = a.astype(np.float32)
        b = b.astype(np.float32)
    if flatten_to_2d:
        if a.ndim >= 3:
            a = a.reshape(a.shape[:2])
        if b.ndim >= 3:
            b = b.reshape(b.shape[:2])

    if a.shape != b.shape:
        raise ValueError(f"a and b have different shapes: {a.shape} != {b.shape}")

    original_shape = a.shape

    a_flat = a.flatten()
    b_flat = b.flatten()

    diff = a_flat - b_flat
    abs_diff = np.abs(diff)

    max_abs_diff = np.max(abs_diff)
    mean_abs_diff = np.mean(abs_diff)
    rms_diff = np.sqrt(np.mean(diff**2))

    # Compute relative differences (avoid division by zero)
    with np.errstate(divide='ignore', invalid='ignore'):
        rel_diff = abs_diff / (np.abs(a_flat) + np.abs(b_flat) + 1e-10)
    max_rel_diff = np.max(rel_diff)
    mean_rel_diff = np.mean(rel_diff)

    # Count mismatched elements
    mismatched = np.sum(abs_diff > atol)
    total_elements = diff.size
    mismatch_pct = 100.0 * mismatched / total_elements if total_elements > 0 else 0.0

    summary_lines = [
        "Comparison Summary:",
        f"  Shape: {original_shape}",
        f"  Total elements: {total_elements:,}",
        f"  Mismatched elements (> {atol}): {mismatched:,} ({mismatch_pct:.2f}%)",
        f"  Max absolute difference: {max_abs_diff:.6e}",
        f"  Mean absolute difference: {mean_abs_diff:.6e}",
        f"  RMS difference: {rms_diff:.6e}",
        f"  Max relative difference: {max_rel_diff:.6e}",
        f"  Mean relative difference: {mean_rel_diff:.6e}",
        f"  Tolerance: rtol={rtol}, atol={atol}",
    ]

    summary = "\n".join(summary_lines)
    print(f"Actual differences: rtol: {max_rel_diff}, atol: {max_abs_diff}")

    # Perform the assertion
    try:
        np.testing.assert_allclose(a_flat, b_flat, rtol=rtol, atol=atol, err_msg=err_msg)
        summary += "\n  Status: PASSED"
    except AssertionError as e:
        summary += f"\n  Status: FAILED\n  Error: {str(e)}"
        raise

    return summary


class DebuggableTestCase(unittest.TestCase):
    """Base class for test cases where exceptions can be caught in the debugger.

    This is used as follows: add a if __name__ == '__main__' block to your test
    module, and for each test case, add a line like MyTestCase.debugTestCase()
    there. Then run the module not as a unit test (Python tests in ...) but
    instead create a launch configuration that runs the module as a regular Python
    module, and run that in the debugger.
    """

    @classmethod
    def debugTestCase(cls):
        """Debug the test case."""
        loader = unittest.defaultTestLoader
        testSuite = loader.loadTestsFromTestCase(cls)
        testSuite.debug()


def is_debug():
    """Determine whether Python is running in debug mode."""
    return sys.gettrace() is not None


def has_optional_dependency(name: str) -> bool:
    """Return whether an optional Python dependency can be imported."""
    return importlib.util.find_spec(name) is not None


def matlab_function_exists(eeglab, name: str) -> bool:
    """Return whether a MATLAB/Octave function is available on the engine path."""
    engine = getattr(eeglab, 'engine', eeglab)
    try:
        return int(engine.exist(name, 'file', nargout=1)) != 0
    except Exception:
        return False
