"""Electrode image placement for STUDY time and frequency plots."""

import numpy as np


def metaplottopo(
    positions: np.ndarray, condition: int, group: int, n_conditions: int, n_groups: int
) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """Return normalized parent and channel rectangles for a zero-based STUDY cell."""
    # std_plottf places the longer dimension across columns, favoring conditions on ties.
    if n_conditions >= n_groups:
        column, row, columns, rows = condition, group, n_conditions, n_groups
    else:
        column, row, columns, rows = group, condition, n_groups, n_conditions
    left, bottom = (column + 0.2) / columns, (rows - row - 0.8) / rows
    width, height = 0.6 / columns, 0.6 / rows
    x, y = positions.T
    # metaplottopo.m normalizes only the horizontal extent of the selected electrodes.
    span = np.ptp(x)
    x = (x - (x.max() + x.min()) / 2) / span if span else np.zeros_like(x)
    rectangles = np.empty((len(x), 4))
    rectangles[:, 2:] = 0.065 * width, 0.10 * height
    rectangles[:, 0] = left + width * (0.5 + 0.95 * x) - rectangles[:, 2] / 2
    rectangles[:, 1] = bottom + height * (0.5 + 0.88 * y) - rectangles[:, 3] / 2
    return (left, bottom, width, height), rectangles
