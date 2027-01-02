"""Two-way repeated-measures ANOVA helper."""

from __future__ import annotations

from typing import Any


from eegprep.functions.statistics._shared import TwoWayAnovaResult, anova_values, paired_effect_f, two_way_stack


def anova2rm_cell(data: Any, *, axis: int = -1) -> TwoWayAnovaResult:
    """Compute two-way repeated-measures ANOVA F-statistics."""

    stacked = two_way_stack(data, axis=axis, name="anova2rm_cell")
    values = anova_values(stacked)
    n_rows = stacked.shape[-3]
    n_columns = stacked.shape[-2]
    n_subjects = stacked.shape[-1]
    if n_rows < 2 or n_columns < 2:
        raise ValueError("anova2rm_cell requires at least two rows and two columns")
    if n_subjects < 2:
        raise ValueError("anova2rm_cell requires at least two repeated cases")

    rows = values - values[..., :1, :, :]
    rows -= rows.mean(axis=-3, keepdims=True)
    row_f, row_df = paired_effect_f(rows.mean(axis=-2), n_rows - 1)

    columns = values - values[..., :1, :]
    columns -= columns.mean(axis=-2, keepdims=True)
    column_f, column_df = paired_effect_f(columns.mean(axis=-3), n_columns - 1)

    interaction = rows - rows[..., :1, :]
    interaction -= interaction.mean(axis=-2, keepdims=True)
    scores = interaction.reshape(*values.shape[:-3], n_rows * n_columns, n_subjects)
    interaction_f, interaction_df = paired_effect_f(scores, (n_rows - 1) * (n_columns - 1))
    return TwoWayAnovaResult(row_f, column_f, interaction_f, row_df, column_df, interaction_df)


__all__ = ["TwoWayAnovaResult", "anova2rm_cell"]
