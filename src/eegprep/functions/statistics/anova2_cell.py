"""Two-way unpaired ANOVA helper."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.statistics._shared import (
    TwoWayAnovaResult,
    anova_values,
    condition_grid,
    stat_mean,
    sum_square_residuals,
    two_way_stack,
)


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
    n_rows, n_columns = counts.shape
    feature_shape = grid[0][0].shape[:-1]
    means = np.empty((*feature_shape, n_rows, n_columns))
    error_ss = np.zeros(feature_shape)
    for i, row in enumerate(grid):
        for j, cell in enumerate(row):
            mean = stat_mean(cell, axis=-1)
            means[..., i, j] = mean
            error_ss += sum_square_residuals(cell, mean, axis=-1)

    # NumPy flattens columns first, so the Kronecker factors reverse EEGLAB's order.
    rows = np.column_stack((np.eye(n_rows - 1), -np.ones(n_rows - 1)))
    columns = np.column_stack((np.eye(n_columns - 1), -np.ones(n_columns - 1)))
    contrasts = (
        np.kron(rows, np.ones(n_columns)),
        np.kron(np.ones(n_rows), columns),
        np.kron(rows, columns),
    )
    cell_means = means.reshape(*feature_shape, counts.size)
    sums = []
    for contrast in contrasts:
        q = cell_means @ contrast.T
        covariance = (contrast / counts.ravel()) @ contrast.T
        weights = np.linalg.solve(covariance, q[..., None])[..., 0]
        sums.append(np.sum(q * weights, axis=-1))
    return *sums, error_ss


__all__ = ["TwoWayAnovaResult", "anova2_cell"]
