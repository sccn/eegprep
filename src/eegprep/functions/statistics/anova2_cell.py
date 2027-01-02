"""Two-way unpaired ANOVA helper."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from eegprep.functions.statistics._shared import (
    TwoWayAnovaResult,
    anova_values,
    condition_grid,
    stat_mean,
    two_way_stack,
)
from eegprep.functions.statistics.anova1_cell import _cell_parts


def anova2_cell(data: Any, *, axis: int = -1) -> TwoWayAnovaResult:
    """Compute Type III two-way ANOVA for independent cells of equal or unequal size.

    The returned effects are consistently named ``rows``, ``columns``, and
    ``interaction``. This avoids relying on the positional output order of the
    corresponding MATLAB helper.
    """

    grid = condition_grid(data, axis=axis, min_cases=1)
    n_rows = len(grid)
    if n_rows < 2 or len(grid[0]) < 2:
        raise ValueError("anova2_cell requires at least two rows and two columns")
    n_columns = len(grid[0])
    feature_shape = grid[0][0].shape[:-1]
    if any(cell.shape[:-1] != feature_shape for row in grid for cell in row):
        raise ValueError("anova2_cell requires identical feature shapes across cells")

    counts = np.array([[cell.shape[-1] for cell in row] for row in grid])
    if np.all(counts == counts[0, 0]):
        stacked = two_way_stack(grid, axis=-1, name="anova2_cell")
        values = anova_values(stacked)
        n_cases = stacked.shape[-1]
        means = stat_mean(stacked, axis=-1)
        residual_ss = np.sum((values - np.expand_dims(means, -1)) ** 2, axis=-1)
        error_ss = np.sum(residual_ss, axis=(-2, -1))
        grand = np.mean(means, axis=(-2, -1))
        row_means = np.mean(means, axis=-1)
        column_means = np.mean(means, axis=-2)

        row_ss = n_columns * n_cases * np.sum((row_means - np.expand_dims(grand, -1)) ** 2, axis=-1)
        column_ss = n_rows * n_cases * np.sum((column_means - np.expand_dims(grand, -1)) ** 2, axis=-1)
        interaction_terms = (
            means
            - np.expand_dims(row_means, -1)
            - np.expand_dims(column_means, -2)
            + np.expand_dims(np.expand_dims(grand, -1), -1)
        )
        interaction_ss = n_cases * np.sum(interaction_terms**2, axis=(-2, -1))
    else:
        row_ss, column_ss, interaction_ss, error_ss = _unequal_sums_of_squares(grid, counts)

    df_error = int(counts.sum()) - n_rows * n_columns
    df_rows = (n_rows - 1, df_error)
    df_columns = (n_columns - 1, df_error)
    df_interaction = ((n_rows - 1) * (n_columns - 1), df_error)
    with np.errstate(divide="ignore", invalid="ignore"):
        row_f = (row_ss / df_rows[0]) / (error_ss / df_error)
        column_f = (column_ss / df_columns[0]) / (error_ss / df_error)
        interaction_f = (interaction_ss / df_interaction[0]) / (error_ss / df_error)
    return TwoWayAnovaResult(row_f, column_f, interaction_f, df_rows, df_columns, df_interaction)


def _unequal_sums_of_squares(grid: tuple[tuple[np.ndarray, ...], ...], counts: np.ndarray):
    """Type III sums of squares from contrasts of the cell means, as anova2_unequal in EEGLAB anova2_cell.m."""
    n_rows, n_columns = counts.shape
    feature_shape = grid[0][0].shape[:-1]
    # Column by column, as in MATLAB.
    cells = [row[column] for column in range(n_columns) for row in grid]
    parts = np.zeros((math.prod(feature_shape), 3, len(cells)))
    error_ss = np.zeros(feature_shape)
    for index, cell in enumerate(cells):
        first, error, mean, residual_ss = _cell_parts(cell)
        # Kept apart so that no digit is lost when the data hardly vary.
        for part, value in enumerate((first, mean, error)):
            parts[:, part, index] = np.ravel(value)
        error_ss = error_ss + residual_ss

    rows = np.column_stack((np.eye(n_rows - 1), -np.ones(n_rows - 1)))
    columns = np.column_stack((np.eye(n_columns - 1), -np.ones(n_columns - 1)))
    contrasts = (
        np.kron(np.ones(n_columns), rows),
        np.kron(columns, np.ones(n_rows)),
        np.kron(columns, rows),
    )
    cell_counts = counts.ravel(order="F")
    sums = [_contrast_sum_of_squares(parts, cell_counts, contrast).reshape(feature_shape) for contrast in contrasts]
    return *sums, error_ss


def _contrast_sum_of_squares(parts, counts, contrasts):
    # These weights make the contrasts orthonormal.
    weights = np.linalg.inv(np.linalg.cholesky((contrasts / counts) @ contrasts.T))
    values = []
    total = np.zeros(len(parts))
    for contrast, row_weights in zip(contrasts, weights, strict=True):
        used = np.flatnonzero(contrast)
        values.append(_exact_sum((parts[:, :, used] * contrast[used]).reshape(len(parts), -1)))
        total += sum(weight * value for weight, value in zip(row_weights, values)) ** 2
    return total


def _exact_sum(terms):
    """Sum of each row, repeated with its rounding errors where the terms cancel.

    Ogita et al. 2005, doi 10.1137/030601818, as exactsum in EEGLAB anova2_cell.m.
    """
    # Column by column, because the rounding of np.sum depends on the memory layout.
    result = sum(terms.T)
    magnitude = sum(np.abs(terms.T))
    rows = np.flatnonzero(np.abs(result) < 0.001 * magnitude)
    terms = terms[rows]
    for _ in range(terms.shape[1]):
        if not rows.size:
            break
        errors = 0
        for index in range(1, terms.shape[1]):
            previous, current = terms[:, index - 1], terms[:, index]
            updated = previous + current
            shift = updated - previous
            terms[:, index - 1] = (previous - (updated - shift)) + (current - shift)
            terms[:, index] = updated
            errors = errors + terms[:, index - 1]
        result[rows] = errors + terms[:, -1]
        again = np.abs(result[rows]) < np.finfo(float).eps * magnitude[rows]
        rows, terms = rows[again], terms[again]
    return result


__all__ = ["TwoWayAnovaResult", "anova2_cell"]
