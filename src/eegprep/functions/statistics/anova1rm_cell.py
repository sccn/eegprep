"""One-way repeated-measures ANOVA helper."""

from __future__ import annotations

from typing import Any

import numpy as np

from eegprep.functions.statistics._shared import anova_values, one_way_arrays, paired_effect_f, require_same_shapes


def anova1rm_cell(data: Any, *, axis: int = -1) -> tuple[np.ndarray, tuple[int, int]]:
    """Compute one-way repeated-measures ANOVA F-statistics."""

    arrays = one_way_arrays(data, axis=axis, paired=True)
    if len(arrays) < 2:
        raise ValueError("anova1rm_cell requires at least two conditions")
    require_same_shapes(arrays, "anova1rm_cell")
    n_cases = arrays[0].shape[-1]
    if n_cases < 2:
        raise ValueError("anova1rm_cell requires at least two repeated cases")

    stacked = np.stack(arrays, axis=-2)
    values = anova_values(stacked)
    scores = values - values[..., :1, :]
    scores -= scores.mean(axis=-2, keepdims=True)
    return paired_effect_f(scores, len(arrays) - 1)


__all__ = ["anova1rm_cell"]
