"""Surrogate empirical p-value helper."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.statistics._shared import as_numeric_array

_TIE_TOLERANCE = 100 * np.finfo(np.float32).eps


def stat_surrogate_pvals(distribution: Any, observed: Any, tail: str = "both") -> np.ndarray:
    """Compute empirical p-values against a surrogate distribution.

    The observed statistic counts as one draw (Phipson and Smyth, 2010,
    https://doi.org/10.2202/1544-6115.1585). Near ties count in both tails.
    A NaN statistic gives NaN. NaN surrogates count only in the denominator.

    Args:
        distribution: Surrogate statistic array whose last axis stores
            surrogate replications.
        observed: Observed statistic array matching ``distribution.shape[:-1]``.
        tail: ``"right"``/``"upper"``/``"one"``, ``"left"``/``"lower"``, or
            ``"both"``.
    """

    surrogates = as_numeric_array(distribution, "distribution", require_finite=False)
    observed_values = as_numeric_array(observed, "observed", require_axis=False, require_finite=False)
    if surrogates.ndim < 1:
        raise ValueError("distribution must have a surrogate axis")
    if observed_values.shape != surrogates.shape[:-1]:
        raise ValueError("observed shape must match distribution without its last axis")

    n_samples = surrogates.shape[-1]
    expanded = observed_values[..., None]
    # MATLAB's eps('single') rounds the tolerance and each bound, even for double observations.
    bound_dtype = np.complex64 if np.iscomplexobj(expanded) else np.float32
    with np.errstate(over="ignore"):
        tolerance = (_TIE_TOLERANCE * np.abs(expanded)).astype(np.float32)
        tolerance[np.isinf(tolerance)] = 0
        lower = (expanded - tolerance).astype(bound_dtype)
        upper = (expanded + tolerance).astype(bound_dtype)
    p_right = (1 + np.sum(surrogates >= lower, axis=-1)) / (n_samples + 1)
    p_left = (1 + np.sum(surrogates <= upper, axis=-1)) / (n_samples + 1)

    tail_name = tail.lower()
    if tail_name in {"right", "upper", "one"}:
        pvalue = p_right
    elif tail_name in {"left", "lower"}:
        pvalue = p_left
    elif tail_name == "both":
        pvalue = np.minimum(2 * np.minimum(p_right, p_left), 1.0)
    else:
        raise ValueError("tail must be 'right', 'upper', 'left', 'lower', 'one', or 'both'")
    return np.where(np.isnan(observed_values), np.nan, pvalue)


__all__ = ["stat_surrogate_pvals"]
