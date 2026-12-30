"""One-way unpaired ANOVA helper."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.statistics._shared import one_way_arrays, stat_mean, sum_square_residuals


def anova1_cell(data: Any, *, axis: int = -1) -> tuple[np.ndarray, tuple[int, int]]:
    """Compute one-way unpaired ANOVA F-statistics across condition arrays."""

    arrays = one_way_arrays(data, axis=axis, paired=False)
    if len(arrays) < 2:
        raise ValueError("anova1_cell requires at least two conditions")
    feature_shape = arrays[0].shape[:-1]
    for index, array in enumerate(arrays):
        if array.shape[:-1] != feature_shape:
            raise ValueError(f"condition {index} has feature shape {array.shape[:-1]}, expected {feature_shape}")

    counts = np.array([array.shape[-1] for array in arrays], dtype=float)
    total_n = int(np.sum(counts))
    if total_n <= len(arrays):
        raise ValueError("anova1_cell requires more observations than conditions")
    if np.any(counts != counts[0]):
        ss_between, ss_within = _unequal_sums_of_squares(arrays, counts)
    else:
        means = np.stack([stat_mean(array, axis=-1) for array in arrays], axis=-1)
        grand_mean = np.sum(means * counts, axis=-1) / total_n
        ss_between = np.sum(counts * (means - np.expand_dims(grand_mean, -1)) ** 2, axis=-1)
        ss_within = np.zeros(feature_shape, dtype=float)
        for array, mean in zip(arrays, np.moveaxis(means, -1, 0), strict=True):
            ss_within = ss_within + sum_square_residuals(array, mean, axis=-1)

    if np.any(counts != counts[0]):
        # Identical observations can round to different means for unequal group sizes.
        reference = arrays[0][..., :1]
        identical = np.ones(feature_shape, dtype=bool)
        for array in arrays:
            identical &= np.all(array == reference, axis=-1)
        ss_between = np.where(identical, 0.0, ss_between)
        ss_within = np.where(identical, 0.0, ss_within)

    df_between = len(arrays) - 1
    df_within = total_n - len(arrays)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_values = (ss_between / df_between) / (ss_within / df_within)
    return f_values, (df_between, df_within)


def _unequal_sums_of_squares(arrays, counts):
    """Sums of squares from differences, so that nearly constant data keep their digits."""
    parts = []
    ss_within = np.zeros(arrays[0].shape[:-1])
    for array in arrays:
        first, error, mean, residual_ss = _cell_parts(array)
        ss_within = ss_within + residual_ss
        parts.append((first, error, mean))
    origin, origin_error, _ = parts[0]
    deviations = np.stack([(first - origin) + ((error - origin_error) + mean) for first, error, mean in parts], axis=-1)
    grand_mean = np.sum(deviations * counts, axis=-1) / np.sum(counts)
    ss_between = np.sum(counts * (deviations - grand_mean[..., None]) ** 2, axis=-1)
    return ss_between, ss_within


def _cell_parts(array):
    """First observation, its rounding error and the mean difference from it, then the residual sum of squares."""
    first = array[..., 0]
    centered = array - first[..., None]
    mean = np.mean(centered, axis=-1)
    error = 0.0
    if np.iscomplexobj(array):
        centered = _abs_difference(centered, first[..., None])
        mean = _abs_difference(mean, first)
        first, error = _abs_with_error(first)
    return first, error, mean, np.sum((centered - mean[..., None]) ** 2, axis=-1)


def _abs_difference(difference, reference):
    """abs(reference + difference) - abs(reference), as absdiff in EEGLAB anova2_cell.m."""
    numerator = 2 * (reference.real * difference.real + reference.imag * difference.imag) + np.abs(difference) ** 2
    denominator = np.abs(reference + difference) + np.abs(reference)
    return np.divide(numerator, denominator, out=np.zeros(np.shape(numerator)), where=difference != 0)


def _abs_with_error(values):
    """abs(values) and its rounding error, as exactabs in EEGLAB anova2_cell.m."""
    magnitude = np.abs(values)
    exponent = np.frexp(magnitude)[1]
    scaled = np.ldexp(np.stack((values.real, values.imag, magnitude)), -exponent)
    # Products of a single precision part have no rounding error in double precision.
    high = scaled.astype(np.float32).astype(np.float64)
    low = scaled - high
    total = correction = np.zeros(np.shape(magnitude))
    for product in (high**2, 2 * high * low, low**2):
        for term in (product[0], product[1], -product[2]):
            # Compensated sum, Ogita et al. 2005, doi 10.1137/030601818.
            updated = total + term
            shift = updated - total
            correction = correction + (total - (updated - shift)) + (term - shift)
            total = updated
    denominator = 2 * np.ldexp(magnitude, -exponent)
    error = np.divide(total + correction, denominator, out=np.zeros(np.shape(magnitude)), where=magnitude != 0)
    return magnitude, np.ldexp(error, exponent)


__all__ = ["anova1_cell"]
