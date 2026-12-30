"""Condition-level statistical comparison helper."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
import logging
from typing import Any

import numpy as np
from scipy import special
from scipy import stats as scipy_stats

from eegprep.functions.miscfunc.value_parsing import parse_key_value_args
from eegprep.functions.statistics._matlab_surrogate import matlab_resampling_cells
from eegprep.functions.statistics._shared import (
    TwoWayEffects,
    condition_grid,
    effect_map,
    flatten_grid,
    normalize_method,
    paired_flag,
    rng_from_seed,
)
from eegprep.functions.statistics.anova1_cell import anova1_cell
from eegprep.functions.statistics.anova1rm_cell import anova1rm_cell
from eegprep.functions.statistics.anova2_cell import anova2_cell
from eegprep.functions.statistics.anova2rm_cell import anova2rm_cell
from eegprep.functions.statistics.stat_surrogate_ci import stat_surrogate_ci
from eegprep.functions.statistics.stat_surrogate_pvals import stat_surrogate_pvals
from eegprep.functions.statistics.surrogdistrib import SurrogateDistribution, surrogdistrib
from eegprep.functions.statistics.ttest2_cell import ttest2_cell
from eegprep.functions.statistics.ttest_cell import ttest_cell

logger = logging.getLogger(__name__)

_STATCOND_OPTIONS = frozenset(
    {
        "method",
        "mode",
        "paired",
        "naccu",
        "verbose",
        "variance",
        "surrog",
        "stats",
        "structoutput",
        "forceanova",
        "arraycomp",
        "cluster",
        "alpha",
        "threshold",
        "tail",
        "returnresamplingarray",
        "return_resampling_array",
        "rng",
        "axis",
    }
)


@dataclass(frozen=True)
class StatcondResult:
    """Result returned by :func:`statcond`.

    For a two-way design computed from condition arrays, the ``stat``, ``df``,
    and ``pvalue`` fields are :class:`TwoWayEffects` in row, column, and
    interaction order. Effect-valued nonparametric outputs follow the same
    order.
    """

    stat: Any
    df: Any
    pvalue: Any
    surrogate: Any
    method: str
    paired: bool
    ci: Any = None
    mask: Any = None
    matlab_stat: Any = None
    matlab_df: Any = None
    matlab_pvalue: Any = None
    matlab_surrogate: Any = None
    matlab_primary: Any = None
    # Field order used when a caller asks for more than one MATLAB output.
    matlab_outputs = ("matlab_stat", "matlab_df", "matlab_pvalue", "matlab_surrogate")

    def __iter__(self) -> Iterator[Any]:
        yield self.stat
        yield self.df
        yield self.pvalue
        yield self.surrogate


def statcond(
    data: Any,
    *args: Any,
    **kwargs: Any,
) -> StatcondResult | SurrogateDistribution:
    """Compare condition arrays using EEGLAB-style t-tests or ANOVAs.

    Python callers pass keywords. Positional name/value pairs are accepted
    through :func:`parse_key_value_args`, including EEGLAB names such as
    ``mode``, ``verbose``, ``returnresamplingarray``, and ``structoutput``.

    Args:
        data: One- or two-dimensional sequence of condition arrays with matching
            feature shapes. The case dimension is the last axis by default.
        paired: ``"auto"``, ``"on"``/``True``, or ``"off"``/``False``.
        method: ``"param"``, ``"perm"``, or ``"bootstrap"``. ``mode`` is the
            legacy alias and wins when it is non-empty.
        naccu: Number of surrogate samples for nonparametric methods.
        variance: ``"homogenous"`` or ``"inhomogenous"`` for unpaired t-tests.
            The default is Welch's inhomogenous variance, matching EEGLAB
            ``finputcheck`` in ``statcond.m:187``. ``ttest2_cell`` still
            defaults to equal variance, matching ``ttest2_cell.m:79``.
        forceanova: Use one-way ANOVA instead of a two-condition t-test.
        tail: Empirical-tail mode for supplied or computed surrogates.
        axis: Axis in each condition array that stores cases.
        rng: Optional NumPy generator or seed for the Python resampling stream.
        alpha: Significance threshold. The ``mask`` is true where p-values are
            below ``alpha``. Parametric tests omit the confidence interval
            (``ci``). Resampling or supplied surrogates provide both ``mask``
            and ``ci``. ``threshold`` is the legacy alias. ``NaN`` means unset.
        surrog: Draws shaped ``(*features, draws)`` or ``(points, draws)`` in
            column order. The draw count overrides ``naccu``. Empty input uses
            the selected method and ignores ``stats``. For two factors, supply
            one effect or three as ``TwoWayEffects``, a sequence of arrays or
            object cells in the MATLAB output order described below.
        stats: Matching observed statistics shaped like the features or
            ``(points, 1)``. One feature axis also accepts a row or vector.
        return_resampling_array: Return surrogate condition grids instead of
            computing statistics. ``returnresamplingarray`` is the EEGLAB name.
        arraycomp: ``True``/``"on"`` batches all resamples. ``False``/``"off"``
            computes one resample at a time and, with
            ``return_resampling_array=True``, returns one grid as in EEGLAB.
        verbose: ``"on"`` (default) prints the design and test name to standard
            output. Set ``"off"`` to silence these messages.
        structoutput: Accepted for EEGLAB calls. The Python return is still a
            :class:`StatcondResult`; a single MATLAB output is the struct.
        cluster: For one-way tests or a single supplied effect on a paired
            two-way grid, ``"on"`` groups consecutive absolute statistics above
            a fixed t or F cutoff. Three effects use pointwise tests. For k conditions,
            F has k - 1 numerator degrees of freedom. The denominator uses
            ``(k - 1) * (cases per condition - 1)`` for paired data and total
            cases minus k for unpaired data. The t cutoff is the square root
            of the two-condition F cutoff, even for Welch's test. If b surrogates
            have a run at least as long as the observed cluster, its p-value
            is ``(1 + b) / (1 + naccu)``. Significance requires a p-value below
            ``alpha``, so use at least ``1 / alpha`` surrogates (20 at 0.05).

    Returns:
        A :class:`StatcondResult`, or a :class:`SurrogateDistribution` when
        ``return_resampling_array`` is true. Computed two-way result fields use
        named ``rows``, ``columns``, and ``interaction`` effects in that order
        for both paired and unpaired designs. MATLAB-shaped copies live on
        ``matlab_stat``, ``matlab_df``, ``matlab_pvalue``, and
        ``matlab_surrogate``. Unpaired two-way MATLAB cells are stored in
        column, row, interaction order.
    """

    options = _statcond_options(args, kwargs)
    paired = options["paired"]
    method_name = options["method"]
    naccu = options["naccu"]
    variance = options["variance"]
    forceanova = options["forceanova"]
    tail = options["tail"]
    axis = options["axis"]
    rng = options["rng"]
    alpha = options["alpha"]
    surrog = options["surrog"]
    stats = options["stats"]
    return_resampling_array = options["return_resampling_array"]
    arraycomp_flag_value = options["arraycomp"]
    verbose = options["verbose"]
    structoutput = options["structoutput"]
    cluster = options["cluster"]

    grid = condition_grid(data, axis=axis, min_cases=2)
    paired_flag_value = paired_flag(grid, paired)
    if return_resampling_array:
        if method_name == "param":
            raise ValueError("return_resampling_array requires 'perm' or 'bootstrap'")
        distribution = surrogdistrib(
            grid,
            method=method_name,
            pairing="on" if paired_flag_value else "off",
            naccu=naccu if arraycomp_flag_value else 1,
            rng=rng,
        )
        cells = matlab_resampling_cells(
            data,
            method=method_name,
            paired=paired_flag_value,
            naccu=naccu,
            arraycomp=arraycomp_flag_value,
        )
        return SurrogateDistribution(distribution.samples, matlab_primary=cells)

    feature_shape = grid[0][0].shape[:-1]
    statistic_kind = None
    pvalue_tail = tail
    empty = (isinstance(surrog, (list, tuple)) and not surrog) or (isinstance(surrog, np.ndarray) and not surrog.size)
    if surrog is not None and not empty:
        for condition in flatten_grid(grid):
            if condition.shape[:-1] != feature_shape:
                raise ValueError(
                    f"statcond received feature shapes {feature_shape} and {condition.shape[:-1]}. "
                    "Match all condition dimensions except the case axis."
                )
        surrogate_stat, observed_stat = _normalize_supplied(
            surrog, stats, feature_shape, two_way=len(grid) > 1, paired=paired_flag_value
        )
        observed_df = None
        pvalue = _surrogate_pvalues(surrogate_stat, observed_stat, tail)
    else:
        if verbose:
            print(
                _design_text(
                    len(grid),
                    len(grid[0]),
                    paired=paired_flag_value,
                    forceanova=forceanova,
                    method=method_name,
                    naccu=naccu,
                )
            )
        observed_stat, observed_df, statistic_kind = _compute_statistic(
            grid,
            paired=paired_flag_value,
            variance=variance,
            forceanova=forceanova,
        )
        surrogate_stat = None
        if method_name == "param":
            pvalue = _parametric_pvalues(observed_stat, observed_df, statistic_kind)
        else:
            surrogate_stat = _compute_surrogate_statistics(
                grid,
                paired=paired_flag_value,
                method=method_name,
                naccu=naccu,
                variance=variance,
                forceanova=forceanova,
                rng=rng,
                arraycomp=arraycomp_flag_value,
            )
            pvalue_tail = "one" if statistic_kind.startswith("f") else tail
            pvalue = _surrogate_pvalues(surrogate_stat, observed_stat, pvalue_tail)

    if cluster and method_name != "param" and not isinstance(surrogate_stat, TwoWayEffects):
        if alpha is None:
            alpha = 0.05
            logger.warning("Alpha value set to 0.05 automatically")
        # statcond.m uses the column count for one supplied effect. With unpaired
        # rows, sum(nCases) gives a vector and the cutoff calculation fails.
        if len(grid) > 1 and not paired_flag_value:
            raise ValueError("MATLAB:innerdim: Cannot cluster a single supplied effect on an unpaired two-way grid.")
        cutoff = _cluster_cutoff(grid[0], paired=paired_flag_value, forceanova=forceanova, alpha=alpha)
        pvalue = _cluster_pvalues(observed_stat, surrogate_stat, cutoff)

    ci = None
    mask = None
    if alpha is not None:
        if surrogate_stat is not None:
            ci = _surrogate_ci(surrogate_stat, alpha, _ci_tail(pvalue_tail), supplied=statistic_kind is None)
        mask = effect_map(pvalue, lambda value: value < alpha)

    n_conditions = sum(len(row) for row in grid)
    return _package_result(
        observed_stat,
        observed_df,
        pvalue,
        surrogate_stat,
        method_name,
        paired_flag_value,
        ci=ci,
        mask=mask,
        statistic_kind=statistic_kind,
        feature_shape=feature_shape,
        structoutput=structoutput,
        n_conditions=n_conditions,
        forceanova=forceanova,
        arraycomp=arraycomp_flag_value,
    )


def _design_text(rows: int, columns: int, *, paired: bool, forceanova: bool, method: str, naccu: int) -> str:
    # statcond.m:300-328, but report the ANOVA actually run when forceanova is on.
    pairing = "paired" if paired else "unpaired"
    statistic = "F"
    if rows > 1:
        test = (
            "2-way repeated measure ANOVA"
            if paired
            else "2-way ANOVA for independent groups (Type III, equivalent to Matlab anovan)"
        )
    elif columns > 2 or forceanova:
        test = "1-way repeated measure ANOVA" if paired else "1-way ANOVA (equivalent to Matlab anova1)"
    else:
        statistic = "T"
        test = f"{pairing} t-test"

    text = f"{rows} x {columns}, {pairing} data, computing {statistic} values\nUsing {test}"
    if method != "param":
        label = "Bootstraps" if method == "bootstrap" else "Permutations"
        text += f"\n{label} (of {naccu}):"
    return text


def _compute_statistic(
    grid: tuple[tuple[np.ndarray, ...], ...],
    *,
    paired: bool,
    variance: str,
    forceanova: bool,
) -> tuple[Any, Any, str]:
    rows = len(grid)
    columns = len(grid[0])
    if rows == 1:
        if columns == 2 and not forceanova:
            if paired:
                stat, df = ttest_cell(grid[0][0], grid[0][1])
            else:
                stat, df = ttest2_cell(grid[0][0], grid[0][1], variance=variance)
            return stat, df, "t"
        if paired:
            stat, df = anova1rm_cell(grid[0])
        else:
            stat, df = anova1_cell(grid[0])
        return stat, df, "f_one_way"

    anova = anova2rm_cell(grid) if paired else anova2_cell(grid)
    return anova.as_effects(), anova.df_effects(), "f_two_way"


def _parametric_pvalues(stat: Any, df: Any, statistic_kind: str) -> Any:
    if statistic_kind == "t":
        return 2 * scipy_stats.t.sf(np.abs(stat), df)
    if isinstance(stat, TwoWayEffects):
        return TwoWayEffects(
            _f_tail_probability(stat.rows, df.rows[0], df.rows[1]),
            _f_tail_probability(stat.columns, df.columns[0], df.columns[1]),
            _f_tail_probability(stat.interaction, df.interaction[0], df.interaction[1]),
        )
    return _f_tail_probability(stat, df[0], df[1])


def _f_tail_probability(f_values: Any, df1: Any, df2: Any) -> np.ndarray:
    """Return the F upper tail using the incomplete-beta choice in ``myfpval``.

    ``myfpval.m`` lines 11-19 use the complement ``betainc(..., 'upper')`` when
    ``F < df2/df1``. Otherwise they use the upper tail in its symmetric form,
    ``betainc(df2/(df2+df1*F), df2/2, df1/2)``. The branch matches that choice.
    """

    f_values = np.asarray(f_values, dtype=np.float64)
    df1 = np.asarray(df1, dtype=np.float64)
    df2 = np.asarray(df2, dtype=np.float64)
    probability = np.ones(np.broadcast_shapes(f_values.shape, df1.shape, df2.shape), dtype=np.float64)
    f_values = np.broadcast_to(f_values, probability.shape)
    df1 = np.broadcast_to(df1, probability.shape)
    df2 = np.broadcast_to(df2, probability.shape)
    probability[np.isnan(f_values)] = np.nan
    usable = f_values > 0
    if not np.any(usable):
        return probability
    observed = f_values[usable]
    numerator_df = df1[usable]
    denominator_df = df2[usable]
    complement = observed < (denominator_df / numerator_df)
    tail = np.empty(observed.shape, dtype=np.float64)
    symmetric = ~complement
    if np.any(symmetric):
        statistic = observed[symmetric]
        d1 = numerator_df[symmetric]
        d2 = denominator_df[symmetric]
        tail[symmetric] = special.betainc(d2 / 2.0, d1 / 2.0, d2 / (d2 + d1 * statistic))
    if np.any(complement):
        statistic = observed[complement]
        d1 = numerator_df[complement]
        d2 = denominator_df[complement]
        tail[complement] = special.betaincc(d1 / 2.0, d2 / 2.0, (d1 * statistic) / (d2 + d1 * statistic))
    probability[usable] = tail
    return probability


def _compute_surrogate_statistics(
    grid: tuple[tuple[np.ndarray, ...], ...],
    *,
    paired: bool,
    method: str,
    naccu: int,
    variance: str,
    forceanova: bool,
    rng: np.random.Generator | int | None,
    arraycomp: bool,
) -> Any:
    pairing = "on" if paired else "off"
    if arraycomp:
        distribution: Iterable[Any] = surrogdistrib(
            grid,
            method=method,
            pairing=pairing,
            naccu=naccu,
            rng=rng,
        ).samples
    else:
        generator = rng_from_seed(rng)
        distribution = (
            surrogdistrib(grid, method=method, pairing=pairing, naccu=1, rng=generator).samples[0] for _ in range(naccu)
        )
    stats = []
    for sample in distribution:
        sample_stat, _sample_df, _kind = _compute_statistic(
            sample,
            paired=paired,
            variance=variance,
            forceanova=forceanova,
        )
        stats.append(sample_stat)
    return _stack_effects(stats)


def _stack_effects(values: Sequence[Any]) -> Any:
    first = values[0]
    if isinstance(first, TwoWayEffects):
        return TwoWayEffects(
            np.stack([value.rows for value in values], axis=-1),
            np.stack([value.columns for value in values], axis=-1),
            np.stack([value.interaction for value in values], axis=-1),
        )
    return np.stack(values, axis=-1)


def _shape_without_trailing_ones(shape: tuple[int, ...]) -> tuple[int, ...]:
    end = len(shape)
    while end > 0 and shape[end - 1] == 1:
        end -= 1
    return shape[:end]


def _supplied_effects(value: Any, paired: bool) -> tuple | None:
    if isinstance(value, TwoWayEffects):
        return tuple(value)
    if isinstance(value, np.ndarray) and value.dtype == object:
        cells = tuple(value.ravel(order="F"))
    elif isinstance(value, (list, tuple)) and any(isinstance(item, np.ndarray) for item in value):
        cells = tuple(value)
    else:
        return None
    # Invert the positional order used by _effect_cells.
    if len(cells) == 3 and not paired:
        return cells[1], cells[0], cells[2]
    return cells


def _normalize_supplied(surrog: Any, stats: Any, feature_shape: tuple[int, ...], two_way: bool, paired: bool):
    draws = _supplied_effects(surrog, paired)
    observed = _supplied_effects(stats, paired)
    if draws is not None and (not two_way or len(draws) != 3):
        raise ValueError(
            "statcond:surrogSize: Supply a single array or three cells for all effects of a two-way ANOVA."
        )
    if (draws is None) != (observed is None) or (observed is not None and len(observed) != 3):
        raise ValueError("statcond:statsSize: Supply one statistics array for each surrogate array.")
    if draws is None or observed is None:
        return _normalize_supplied_pair(surrog, stats, feature_shape)
    pairs = [_normalize_supplied_pair(s, t, feature_shape) for s, t in zip(draws, observed, strict=True)]
    if len({s.shape[-1] for s, _ in pairs}) != 1:
        raise ValueError("statcond:surrogSize: All ANOVA effects must have the same number of draws.")
    return TwoWayEffects(*(s for s, _ in pairs)), TwoWayEffects(*(t for _, t in pairs))


def _normalize_supplied_pair(surrog: Any, stats: Any, feature_shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    points = int(np.prod(feature_shape))
    distribution = np.asarray(surrog)
    shape = _shape_without_trailing_ones(distribution.shape)
    # MATLAB omits trailing singleton dimensions, including a single draw.
    flat = distribution.ndim >= 2 and distribution.shape[0] == points and len(shape) <= 2
    shaped = shape[:-1] == feature_shape and len(shape) == len(feature_shape) + 1
    single = shape == _shape_without_trailing_ones(feature_shape)
    if not distribution.size or not np.issubdtype(distribution.dtype, np.number) or not (flat or shaped or single):
        raise ValueError(f"statcond:surrogSize: Surrogates must match the data or have {points} rows, with draws last.")

    observed = np.asarray(stats)
    shape = _shape_without_trailing_ones(observed.shape)
    column = observed.ndim >= 2 and observed.shape[0] == points and observed.size == points
    row = len(feature_shape) == 1 and shape == (1, points)
    aligned = shape == _shape_without_trailing_ones(feature_shape) and (observed.ndim != 1 or len(feature_shape) <= 1)
    if not observed.size or not np.issubdtype(observed.dtype, np.number) or not (column or row or aligned):
        raise ValueError(f"statcond:statsSize: Statistics must match the data or be a column of {points} values.")
    return distribution.reshape((*feature_shape, -1), order="F"), observed.reshape(feature_shape, order="F")


def _surrogate_pvalues(surrogate: Any, observed: Any, tail: str) -> Any:
    if isinstance(surrogate, TwoWayEffects):
        return TwoWayEffects(
            stat_surrogate_pvals(surrogate.rows, observed.rows, tail),
            stat_surrogate_pvals(surrogate.columns, observed.columns, tail),
            stat_surrogate_pvals(surrogate.interaction, observed.interaction, tail),
        )
    return stat_surrogate_pvals(surrogate, observed, tail)


def _surrogate_ci(surrogate: Any, alpha: float, tail: str, *, supplied: bool) -> Any:
    def interval(draws):
        bounds = stat_surrogate_ci(draws, alpha, tail)
        return bounds.astype(draws.dtype, copy=False) if supplied else bounds

    return effect_map(surrogate, interval)


def _ci_tail(tail: str) -> str:
    tail_name = tail.lower()
    if tail_name == "right":
        return "upper"
    if tail_name == "left":
        return "lower"
    return tail_name


def _arraycomp_flag(value: str | bool) -> bool:
    if isinstance(value, str):
        normalized = value.lower()
        if normalized not in {"on", "off"}:
            raise ValueError("arraycomp must be 'on', 'off', True, or False")
        return normalized == "on"
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    raise ValueError("arraycomp must be 'on', 'off', True, or False")


def _on_off(value: Any, name: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, str):
        normalized = value.lower()
        if normalized in {"on", "off"}:
            return normalized == "on"
    raise ValueError(f"{name} must be 'on', 'off', True, or False")


def _matlab_round(value: Any) -> int:
    number = float(np.asarray(value).reshape(-1)[0])
    if not np.isfinite(number):
        raise ValueError("naccu must be a finite number")
    sign = 1 if number >= 0 else -1
    return int(np.floor(np.abs(number) + 0.5) * sign)


def _statcond_alpha(options: Mapping[str, Any]) -> float | None:
    if "alpha" in options:
        raw = options["alpha"]
    elif "threshold" in options:
        raw = options["threshold"]
    else:
        return None
    if raw is None:
        return None
    values = np.asarray(raw, dtype=float)
    if values.size == 0 or bool(np.all(np.isnan(values))):
        return None
    return float(values.ravel()[0])


def _statcond_options(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> dict[str, Any]:
    options = parse_key_value_args(args, dict(kwargs), lowercase_keys=True, lowercase_kwargs=True)
    unknown = sorted(set(options) - _STATCOND_OPTIONS)
    if unknown:
        raise ValueError(f"statcond: unsupported option(s): {', '.join(unknown)}")
    method = options.get("method", "param")
    mode = options.get("mode", "")
    if mode not in (None, ""):
        method = mode
    naccu = _matlab_round(options.get("naccu", 200))
    if naccu < 1:
        raise ValueError("naccu must be at least 1")
    variance = str(options.get("variance", "inhomogenous")).replace("homogeneous", "homogenous")
    if variance not in {"homogenous", "inhomogenous"}:
        raise ValueError("variance must be 'homogenous' or 'inhomogenous'")
    if "returnresamplingarray" in options:
        return_resampling = _on_off(options["returnresamplingarray"], "returnresamplingarray")
    else:
        return_resampling = _on_off(options.get("return_resampling_array", False), "return_resampling_array")
    return {
        "paired": options.get("paired", "auto"),
        "method": normalize_method(str(method)),
        "naccu": naccu,
        "variance": variance,
        "forceanova": _on_off(options.get("forceanova", False), "forceanova"),
        "tail": str(options.get("tail", "both")),
        "axis": options.get("axis", -1),
        "rng": options.get("rng"),
        "alpha": _statcond_alpha(options),
        "surrog": options.get("surrog"),
        "stats": options.get("stats"),
        "return_resampling_array": return_resampling,
        "arraycomp": _arraycomp_flag(options.get("arraycomp", True)),
        "verbose": _on_off(options.get("verbose", True), "verbose"),
        "structoutput": _on_off(options.get("structoutput", False), "structoutput"),
        "cluster": _on_off(options.get("cluster", False), "cluster"),
    }


def _matlab_feature_shape(feature_shape: tuple[int, ...]) -> tuple[int, ...]:
    if len(feature_shape) <= 1:
        width = 1 if len(feature_shape) == 0 else int(feature_shape[0])
        return (width, 1)
    return tuple(int(dim) for dim in feature_shape)


def _matlab_array(value: Any, feature_shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    array = np.asarray(value)
    if dtype is not None:
        array = np.asarray(array, dtype=dtype)
    if array.size == 0:
        return np.empty((0, 0), dtype=array.dtype)
    return np.reshape(array, _matlab_feature_shape(feature_shape), order="F")


def _effect_cells(effects: TwoWayEffects, convert: Any, paired: bool) -> np.ndarray:
    ordered = (
        (effects.rows, effects.columns, effects.interaction)
        if paired
        else (effects.columns, effects.rows, effects.interaction)
    )
    cells = np.empty((1, 3), dtype=object)
    for index, value in enumerate(ordered):
        cells[0, index] = convert(value)
    return cells


def _matlab_df_value(df: Any, paired: bool) -> np.ndarray:
    if df is None:
        return np.empty((0, 0), dtype=np.float64)
    if isinstance(df, TwoWayEffects):
        return _effect_cells(df, lambda item: _matlab_df_value(item, True), paired)
    if isinstance(df, tuple):
        return np.asarray(df, dtype=np.float64).reshape(1, -1)
    return np.asarray([[df]], dtype=np.float64)


def _matlab_surrogate_value(
    value: Any, feature_shape: tuple[int, ...], paired: bool, dtype: np.dtype | None
) -> np.ndarray:
    if value is None:
        return np.empty((0, 0), dtype=np.float64)
    if isinstance(value, TwoWayEffects):
        return _effect_cells(value, lambda item: _matlab_surrogate_value(item, feature_shape, True, dtype), paired)
    array = np.asarray(value, dtype=dtype)
    if len(feature_shape) <= 1:
        n_features = 1 if len(feature_shape) == 0 else int(feature_shape[0])
        return np.reshape(array, (n_features, array.shape[-1]), order="F")
    return array


def _matlab_statistic_value(value: Any, feature_shape: tuple[int, ...], dtype: Any, paired: bool) -> np.ndarray:
    if isinstance(value, TwoWayEffects):
        return _effect_cells(value, lambda item: _matlab_array(item, feature_shape, dtype), paired)
    return _matlab_array(value, feature_shape, dtype)


def _output_kind(statistic_kind: str | None, n_conditions: int, forceanova: bool) -> str:
    if statistic_kind is not None:
        return statistic_kind
    if n_conditions == 2 and not forceanova:
        return "t"
    return "f_one_way"


def _package_result(
    observed_stat: Any,
    observed_df: Any,
    pvalue: Any,
    surrogate_stat: Any,
    method_name: str,
    paired_flag_value: bool,
    *,
    ci: Any,
    mask: Any,
    statistic_kind: str | None,
    feature_shape: tuple[int, ...],
    structoutput: bool,
    n_conditions: int,
    forceanova: bool,
    arraycomp: bool,
) -> StatcondResult:
    kind = _output_kind(statistic_kind, n_conditions, forceanova)
    stat_dtype = np.float64
    pvalue_dtype = np.float64
    # statcond.m:261 preallocates single. concatdata.m stores the draws as
    # single, and ttest_cell keeps that class (statcond.m:352, :366-367).
    # ANOVA arraycomp on replaces the array with double anova*_cell output
    # (statcond.m:384, :421); arraycomp off assigns into the single array
    # (statcond.m:398-399, :435-436). A supplied array keeps its own class
    # (statcond.m:444-445). stat_surrogate_ci preserves that class (:512).
    f_statistic = statistic_kind is not None and statistic_kind.startswith("f")
    surrogate_dtype = np.dtype(np.float64 if f_statistic and arraycomp else np.float32)
    if statistic_kind is None:
        stat_dtype = None
        surrogate_dtype = None
    ci_dtype = surrogate_dtype
    matlab_stat = _matlab_statistic_value(observed_stat, feature_shape, stat_dtype, paired_flag_value)
    matlab_df = _matlab_df_value(observed_df, paired_flag_value)
    matlab_pvalue = _matlab_statistic_value(pvalue, feature_shape, pvalue_dtype, paired_flag_value)
    matlab_surrogate = _matlab_surrogate_value(surrogate_stat, feature_shape, paired_flag_value, surrogate_dtype)
    matlab_primary = None
    if structoutput:
        payload: dict[str, Any] = {
            "method": method_name,
            "pval": matlab_pvalue,
            "df": matlab_df,
            "surrog": matlab_surrogate,
            "stat": matlab_stat,
        }
        payload["t" if kind == "t" else "f"] = matlab_stat
        if ci is not None:
            payload["ci"] = _matlab_ci(ci, feature_shape, paired_flag_value, ci_dtype)
        if mask is not None:
            payload["mask"] = _matlab_statistic_value(mask, feature_shape, bool, paired_flag_value)
        matlab_stat = payload
        matlab_primary = payload
    return StatcondResult(
        observed_stat,
        observed_df,
        pvalue,
        surrogate_stat,
        method_name,
        paired_flag_value,
        ci=ci,
        mask=mask,
        matlab_stat=matlab_stat,
        matlab_df=matlab_df,
        matlab_pvalue=matlab_pvalue,
        matlab_surrogate=matlab_surrogate,
        matlab_primary=matlab_primary,
    )


def _matlab_ci(ci: Any, feature_shape: tuple[int, ...], paired: bool, dtype: np.dtype | None) -> np.ndarray:
    if isinstance(ci, TwoWayEffects):
        return _effect_cells(ci, lambda item: _matlab_ci(item, feature_shape, True, dtype), paired)
    array = np.asarray(ci)
    bounds = [_matlab_array(array[index], feature_shape, dtype) for index in range(array.shape[0])]
    return np.stack(bounds, axis=0)


def _cluster_cutoff(conditions: Sequence[np.ndarray], *, paired: bool, forceanova: bool, alpha: float) -> float:
    if alpha == 0:
        return np.inf
    df1 = len(conditions) - 1
    # EEGLAB uses a single design cutoff even when Welch's test returns a df per point.
    if paired:
        df2 = df1 * (conditions[0].shape[-1] - 1)
    else:
        df2 = sum(condition.shape[-1] for condition in conditions) - len(conditions)
    x = special.betaincinv(df2 / 2, df1 / 2, alpha)
    cutoff = df2 * (1 - x) / (df1 * x)
    return np.sqrt(cutoff) if df1 == 1 and not forceanova else cutoff


def _find_runs(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    edges = np.diff(mask, prepend=0, append=0)
    starts = np.flatnonzero(edges == 1)
    return starts, np.flatnonzero(edges == -1) - starts


def _cluster_pvalues(observed: Any, surrogate: Any, cutoff: float) -> np.ndarray:
    observed_array = np.asarray(observed, dtype=float)
    surrogate_array = np.asarray(surrogate, dtype=float)
    naccu = surrogate_array.shape[-1]
    flat_replicates = surrogate_array.reshape(-1, naccu, order="F")
    longest = np.empty(naccu, dtype=int)
    for index, replicate in enumerate(flat_replicates.T):
        _, lengths = _find_runs(np.abs(replicate) > cutoff)
        longest[index] = lengths.max(initial=0)

    starts, lengths = _find_runs(np.abs(observed_array.ravel(order="F")) > cutoff)
    pvalues = np.ones(observed_array.size)
    for start, length in zip(starts, lengths, strict=True):
        pvalues[start : start + length] = (1 + np.count_nonzero(longest >= length)) / (1 + naccu)
    return pvalues.reshape(observed_array.shape, order="F")


__all__ = ["StatcondResult", "TwoWayEffects", "statcond"]
