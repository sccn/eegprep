"""Split-plot ANOVA for repeated conditions across independent groups."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np

from eegprep.functions.statistics._shared import TwoWayEffects, condition_grid, normalize_method, rng_from_seed
from eegprep.functions.statistics.statcond import _f_tail_probability


class MixedDesignError(ValueError):
    """The joint test is unavailable but marginal tests may still be used."""


def _subject_positions(ids, count):
    if isinstance(ids, str) or np.ndim(ids) != 1 or len(ids) != count:
        raise MixedDesignError("incomplete profiles: expected one subject ID per observation")
    seen = Counter()
    positions = {}
    for index, name in enumerate(ids):
        if not isinstance(name, str):
            raise MixedDesignError("incomplete profiles: subject IDs must be strings")
        seen[name] += 1
        positions[name, seen[name]] = index
    return positions


def _profiles(grid, subjects):
    k, g = len(grid), len(grid[0])
    if k < 2 or g < 2:
        raise ValueError("Mixed ANOVA requires at least two conditions and two groups")
    if subjects is not None and len(subjects) == 0:
        subjects = None
    if subjects is not None and (len(subjects) != k or any(len(row) != g for row in subjects)):
        raise MixedDesignError("incomplete profiles: subjects must match the condition by group grid")

    feature_shape = grid[0][0].shape[:-1]
    groups = []
    used = set()
    for j in range(g):
        cells = [row[j] for row in grid]
        if any(cell.shape[:-1] != feature_shape for cell in cells):
            raise ValueError("Mixed ANOVA requires matching feature shapes")
        if not cells[0].size or any(cell.shape != cells[0].shape for cell in cells):
            raise MixedDesignError(f"incomplete subject profiles in group {j + 1}")
        if subjects is not None:
            positions = [_subject_positions(subjects[i][j], cell.shape[-1]) for i, cell in enumerate(cells)]
            names = {name for mapping in positions for name, _ in mapping}
            shared = names & used
            if shared:
                raise MixedDesignError(
                    f"ambiguous subject IDs in multiple groups: {sorted(shared)}. Check design pairing."
                )
            used.update(names)
            for i, mapping in enumerate(positions[1:], 1):
                if mapping.keys() != positions[0].keys():
                    raise MixedDesignError(f"incomplete subject profiles in group {j + 1}, condition {i + 1}")
                cells[i] = cells[i][..., [mapping[key] for key in positions[0]]]
        groups.append(np.stack(cells, axis=-1))
    sizes = np.array([group.shape[-2] for group in groups])
    if sizes.sum() <= g:
        raise ValueError("Mixed ANOVA requires more total subjects than groups")
    return np.concatenate(groups, axis=-2), sizes


def _group_fit(values, sizes):
    starts = np.cumsum(sizes) - sizes
    means = np.add.reduceat(values, starts, axis=-2) / sizes[:, None]
    residuals = values - np.repeat(means, sizes, axis=-2)
    return means, residuals, np.sum(residuals**2, axis=(-2, -1))


def _f_ratio(ss, error, df):
    with np.errstate(divide="ignore", invalid="ignore"):
        return (ss / df[0]) / (error / df[1])


def _between_f(values, means, error, sizes, df):
    deviations = means - values.mean(axis=-2, keepdims=True)
    ss = np.sum(deviations**2 * sizes[:, None], axis=(-2, -1))
    return _f_ratio(ss, error, df)


def _condition_f(means, error, sizes, df):
    # Type III contrasts weight groups equally, with variance proportional to sum(1/n).
    ss = np.sum(means.sum(axis=-2) ** 2, axis=-1) / np.sum(1 / sizes)
    return _f_ratio(ss, error, df)


def _permutation_pvalues(means, contrasts, reduced, sizes, observed, df, naccu, rng):
    n, k = contrasts.shape[-2:]
    counts = np.zeros((3, *means.shape[:-2]), dtype=int)
    thresholds = [value * (1 - 1e-10) for value in observed]
    # Bound the largest shuffled array, sharing each draw across all features.
    batch_size = max(1, min(64, 8_000_000 // contrasts.size))
    for start in range(0, naccu, batch_size):
        batch = min(batch_size, naccu - start)
        for index, values, degrees in ((1, means, df.columns), (2, contrasts, df.interaction)):
            order = rng.permuted(np.broadcast_to(np.arange(n), (batch, n)), axis=-1)
            shuffled = values[..., order, :]
            grouped, _, error = _group_fit(shuffled, sizes)
            draws = _between_f(shuffled, grouped, error, sizes, degrees)
            counts[index] += (draws >= thresholds[index][..., None]).sum(axis=-1)

        # Only the reduced-model residuals are exchangeable within each person.
        shape = (1,) * (contrasts.ndim - 2) + (batch, n, k)
        order = rng.permuted(np.broadcast_to(np.arange(k), shape), axis=-1)
        shuffled = np.take_along_axis(reduced[..., None, :, :], order, axis=-1)
        grouped, _, error = _group_fit(shuffled, sizes)
        draws = _condition_f(grouped, error, sizes, df.rows)
        counts[0] += (draws >= thresholds[0][..., None]).sum(axis=-1)

    probabilities = (counts + 1) / (naccu + 1)
    probabilities[np.isnan(list(observed))] = np.nan
    return TwoWayEffects(*probabilities)


def statcondmixed(
    data: Any,
    *,
    subjects: Any = None,
    method: str = "param",
    naccu: int = 200,
    sphericity: str = "assumed",
    rng: np.random.Generator | int | None = None,
) -> tuple[TwoWayEffects, TwoWayEffects, TwoWayEffects, np.ndarray]:
    """Test repeated conditions (rows) across independent groups (columns).

    The last axis of each cell lists subjects. Match them by position or by
    occurrence of each ID in the corresponding cell of subjects. Use
    method="perm" for subject-preserving permutations or sphericity="gg"
    to correct parametric condition and interaction probabilities.

    Return F, unadjusted degrees of freedom, p values and Greenhouse-Geisser
    epsilon. Effects are ordered by condition, group and interaction.
    """
    method = normalize_method(method)
    if method == "bootstrap":
        raise MixedDesignError("bootstrap is unavailable for mixed designs. Use 'param' or 'perm'.")
    if sphericity.lower() not in {"assumed", "gg"}:
        raise ValueError("sphericity must be 'assumed' or 'gg'")
    if naccu < 1 or int(naccu) != naccu:
        raise ValueError("naccu must be a positive integer")
    values, sizes = _profiles(condition_grid(data, min_cases=0), subjects)
    n, k = values.shape[-2:]
    g = len(sizes)
    df = TwoWayEffects((k - 1, (k - 1) * (n - g)), (g - 1, n - g), ((g - 1) * (k - 1), (k - 1) * (n - g)))

    means = values.mean(axis=-1, keepdims=True)
    contrasts = values - means
    group_means, _, between = _group_fit(means, sizes)
    group_contrasts, residuals, within = _group_fit(contrasts, sizes)
    observed = TwoWayEffects(
        _condition_f(group_contrasts, within, sizes, df.rows),
        _between_f(means, group_means, between, sizes, df.columns),
        _between_f(contrasts, group_contrasts, within, sizes, df.interaction),
    )

    epsilon = np.ones_like(within)
    if k > 2:
        scatter = residuals.swapaxes(-1, -2) @ residuals
        norm = np.sum(scatter**2, axis=(-2, -1))
        np.divide(within**2, (k - 1) * norm, out=epsilon, where=norm > 0)
        np.clip(epsilon, 1 / (k - 1), 1, out=epsilon)

    if method == "perm":
        adjustment = group_contrasts.sum(axis=-2, keepdims=True) / (sizes[:, None] * np.sum(1 / sizes))
        reduced = residuals + np.repeat(adjustment, sizes, axis=-2)
        p = _permutation_pvalues(means, contrasts, reduced, sizes, observed, df, int(naccu), rng_from_seed(rng))
    else:
        scale = epsilon if sphericity.lower() == "gg" else 1
        p = TwoWayEffects(
            _f_tail_probability(observed.rows, df.rows[0] * scale, df.rows[1] * scale),
            _f_tail_probability(observed.columns, *df.columns),
            _f_tail_probability(observed.interaction, df.interaction[0] * scale, df.interaction[1] * scale),
        )
    return observed, df, p, epsilon
