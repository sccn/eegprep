from __future__ import annotations

import itertools
import math
import os
from itertools import permutations
from pathlib import Path
from typing import Any

import numpy as np
import numpy.testing as npt
import pytest
from scipy import io as scipy_io
from scipy import stats as scipy_stats

import eegprep
from tests.eeglab_tests import assert_matlab_near, eeglab_test
from tests.test_statcond_eeglab_tests import _assert_derived_p
from eegprep.functions.adminfunc.eeglabcompat import start_matlab_engine
from eegprep.functions.statistics import (
    TwoWayEffects,
    anova1_cell,
    anova2_cell,
    anova2rm_cell,
    concatdata,
    corrcoef_cell,
    fdr,
    stat_surrogate_ci,
    stat_surrogate_pvals,
    statcond,
    statcondfieldtrip,
    surrogdistrib,
    ttest2_cell,
    ttest_cell,
)
from tests.fixtures import matlab_engine_available


ANOVA_PARITY_RTOL = 1e-4
ANOVA_PARITY_ATOL = 1e-5
UNEQUAL_GROUP_SIZES = tuple(permutations((7, 12, 17)))


def test_fdr_matches_bh_and_by_thresholds():
    pvals = np.array([0.001, 0.01, 0.03, 0.2])

    bh = fdr(pvals, 0.05)
    by = fdr(pvals, 0.05, fdr_type="nonParametric")

    assert bh.threshold == pytest.approx(0.03)
    npt.assert_array_equal(bh.mask, [True, True, True, False])
    assert by.threshold == pytest.approx(0.01)
    npt.assert_array_equal(by.mask, [True, True, False, False])


@eeglab_test(
    "unittesting_sigprocfunc/fdr/sigprocfunc_fdr_wrapperTest.m",
    "test_test_fdr",
)
def test_reference_fdr_original_correlated_random_data(eeglab_backend, request):
    data = np.random.default_rng().standard_normal((30, 4))
    data[:, 3] = data.sum(axis=1)
    if request.config.getoption("--eeglab-backend") == "matlab":
        _, probabilities = eeglab_backend("corrcoef", data, nargout=2)
    else:
        probabilities = scipy_stats.pearsonr(data.T[:, None, :], data.T[None, :, :], axis=-1).pvalue
    for options in ((), (0.8,), (0.05,), (0.5,), (0.5, "nonParametric")):
        eeglab_backend("fdr", probabilities, *options, nargout=2)


def test_fdr_uses_finite_pvalues_for_threshold_denominator():
    pvals = np.array([0.01, 0.03, np.nan, np.inf])

    result = fdr(pvals, 0.05)

    assert result.threshold == pytest.approx(0.03)
    npt.assert_array_equal(result.mask, [True, True, False, False])


def test_surrogate_pvals_and_ci_use_last_axis():
    distribution = np.array([[1, 2, 3, 4], [4, 5, 6, 7]], dtype=float)
    observed = np.array([3, 5], dtype=float)
    tied_distribution = np.array([[1, 2, 2, 3]], dtype=float)
    tied_observed = np.array([2], dtype=float)

    npt.assert_allclose(stat_surrogate_pvals(distribution, observed, "right"), [0.6, 0.8])
    npt.assert_allclose(stat_surrogate_pvals(distribution, observed, "left"), [0.8, 0.6])
    npt.assert_allclose(stat_surrogate_pvals(distribution, observed, "both"), [1.0, 1.0])
    npt.assert_allclose(stat_surrogate_pvals(tied_distribution, tied_observed, "both"), [1.0])

    ci = stat_surrogate_ci(np.arange(1, 11, dtype=float), alpha=0.2, tail="both")
    npt.assert_allclose(ci, [2, 9])
    upper = stat_surrogate_ci(np.arange(1, 11, dtype=float), alpha=0.2, tail="upper")
    npt.assert_allclose(upper, [5.5, 8])


@pytest.mark.parametrize(
    ("distribution", "observed", "tail", "expected"),
    [
        ([1, 2, 3, 4], 5, "right", 0.2),
        ([1, 2, 3, 4], 5, "both", 0.4),
        ([np.inf, 0, 0, 0], np.inf, "one", 0.4),
        (np.array([np.pi, 0, 0, 0], dtype=np.float32), np.pi + 1e-6, "one", 0.4),
        ([3.2999606370925902, 0, 0, 0], 3.3, "right", 0.4),
        ([-4.0999512, 0, 0, 0], -4.1, "left", 0.2),
        (np.array([1.37498355] + [0] * 39, dtype=np.float32), np.float32(1.375), "both", 4 / 41),
        ([1, 2, 3, 4], np.nan, "both", np.nan),
        ([np.nan, 1, 2, 3], 2, "one", 0.6),
    ],
)
def test_surrogate_pvals_count_observation_and_near_ties(distribution, observed, tail, expected):
    npt.assert_allclose(stat_surrogate_pvals(distribution, observed, tail), expected)


@pytest.mark.parametrize("alpha", [None, 0.05])
def test_statcond_undefined_paired_statistic_is_local(alpha):
    first = np.array([[1, 2, 3, 4], [2, 3, 5, 7], [1, 4, 2, 8]])
    second = np.array([[1, 2, 3, 4], [1, 1, 2, 3], [2, 1, 4, 3]])

    result = statcond([first, second], method="perm", paired="on", naccu=100, rng=42, alpha=alpha)

    assert np.isnan(result.pvalue[0])
    assert np.all(np.isfinite(result.pvalue[1:]) & (result.pvalue[1:] > 0))
    if alpha is not None:
        assert not result.mask[0]


def test_ttest_helpers_match_scipy_statistics():
    rng = np.random.default_rng(1)
    first = rng.normal(size=(4, 12))
    second = first + rng.normal(loc=0.25, scale=0.5, size=(4, 12))
    third = rng.normal(loc=0.1, scale=1.2, size=(4, 9))

    paired_t, paired_df = ttest_cell(first, second)
    scipy_paired = scipy_stats.ttest_rel(first, second, axis=-1).statistic
    unequal_t, unequal_df = ttest2_cell(first, third, variance="inhomogenous")
    scipy_unequal = scipy_stats.ttest_ind(first, third, axis=-1, equal_var=False)
    pooled_t, pooled_df = ttest2_cell(first, third)
    scipy_pooled = scipy_stats.ttest_ind(first, third, axis=-1, equal_var=True)

    npt.assert_allclose(paired_t, scipy_paired)
    assert paired_df == 11
    npt.assert_allclose(unequal_t, scipy_unequal.statistic)
    npt.assert_allclose(unequal_df, scipy_unequal.df)
    npt.assert_allclose(pooled_t, scipy_pooled.statistic)
    assert pooled_df == 19


@eeglab_test("unittesting_sigprocfunc/concatdata/sigprocfunc_concatdata_wrapperTest.m", "test_test_concatdata")
def test_reference_concatdata_original_arrays(eeglab_backend):
    rng = np.random.default_rng()
    first, second = rng.random((32, 100)), rng.random((32, 1000))
    data = np.empty((1, 2), dtype=object)
    data[0, 0], data[0, 1] = first, second
    result, lengths, _dimensions = eeglab_backend("concatdata", data, nargout=3)
    assert_matlab_near([result.shape], [[32.0, 1100.0]])
    assert_matlab_near(result[:, :100], first)
    assert_matlab_near(result[:, 100:1100], second)
    assert_matlab_near(lengths, [[0.0, 100.0, 1100.0]])


def test_corrcoef_and_concatdata_contracts():
    first = np.array([[1, 2, 3, 4], [1, 3, 5, 7]], dtype=float)
    second = np.array([[4, 3, 2, 1], [2, 4, 6, 8]], dtype=float)

    npt.assert_allclose(corrcoef_cell(first, second), [-1, 1])
    concatenated = concatdata([first, second[:, :2]])

    assert concatenated.data.shape == (2, 6)
    npt.assert_array_equal(concatenated.lengths, [0, 4, 6])
    assert concatenated.grid_shape == (1, 2)


def _unpaired_statcond_sample() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1)
    return rng.normal(size=(3, 12)), rng.normal(loc=0.2, scale=1.4, size=(3, 9))


def test_statcond_unpaired_default_matches_explicit_inhomogenous_variance():
    first, second = _unpaired_statcond_sample()
    default = statcond([first, second], paired="off")
    explicit = statcond([first, second], paired="off", variance="inhomogenous")
    pooled = statcond([first, second], paired="off", variance="homogenous")

    npt.assert_array_equal(default.stat, explicit.stat)
    npt.assert_array_equal(np.asarray(default.df), np.asarray(explicit.df))
    npt.assert_array_equal(default.pvalue, explicit.pvalue)
    assert not np.allclose(default.stat, pooled.stat)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
@pytest.mark.parametrize("offset", [False, True])
def test_statcond_unpaired_unequal_groups_preserve_f_across_orders(order, offset):
    x = [np.array([v], dtype=float) for v in ([-1, 1], [1, 3] * 2, [1, 3] * 3)]
    groups = [1 + math.ulp(1.0) * x[k] if offset else x[k] for k in order]

    f_values, df = anova1_cell(groups)
    result = statcond(groups, paired="off")

    assert df == result.df == (2, 9)
    npt.assert_allclose(f_values, 2.5, rtol=1e-12)
    npt.assert_allclose(result.stat, 2.5, rtol=1e-12)
    npt.assert_allclose(result.pvalue, 0.13693520992717229, rtol=1e-12)


def _nearly_constant_complex_cases() -> list[tuple[str, list[np.ndarray]]]:
    x = [np.array([v], dtype=float) for v in ([-2, 2], [2, 6] * 2, [-2, 2] * 3)]
    eps = np.finfo(float).eps
    same_phase = [phase * (1 + eps * v) for phase, v in zip((1 + 1j,) * 3, x, strict=True)]
    mixed_phases = [phase * (1 + eps * v) for phase, v in zip((1 + 1j, 1 - 1j, -1 + 1j), x, strict=True)]
    cases = [
        ("same_phase_forward", same_phase),
        ("same_phase_reversed", [v[:, ::-1] for v in same_phase]),
    ]
    for order in itertools.permutations(range(3)):
        cases.append((f"mixed_phases_{''.join(map(str, order))}", [mixed_phases[i] for i in order]))
    return cases


@pytest.mark.parametrize(
    ("case_id", "groups"), _nearly_constant_complex_cases(), ids=lambda item: item if isinstance(item, str) else None
)
def test_unpaired_anova_preserves_nearly_constant_complex_precision(case_id, groups):
    f_values, df = anova1_cell(groups)
    scalar_f, scalar_df = anova1_cell([group[0] for group in groups])
    result = statcond(groups, paired="off", verbose="off")

    assert df == (2, 9)
    assert scalar_df == (2, 9)
    assert isinstance(scalar_f, np.float64)
    assert scalar_f.shape == ()
    assert result.df == (2, 9)
    npt.assert_allclose(f_values, [4.0], rtol=1e-12, atol=0)
    npt.assert_allclose(scalar_f, 4.0, rtol=1e-12, atol=0)
    npt.assert_allclose(result.stat, [4.0], rtol=1e-12, atol=0)
    npt.assert_allclose(result.pvalue, [0.05715722641719018], rtol=1e-12, atol=0)


@pytest.mark.parametrize("counts", [((6, 8, 11), (13, 12, 10)), ((8, 11, 6), (12, 10, 13)), ((13, 12, 10), (6, 8, 11))])
def test_statcond_unpaired_unequal_cells_type_iii(counts):
    grid = [[np.arange(1, n + 1, dtype=np.float32) for n in row] for row in counts]
    result = statcond(grid, paired="off")

    # EEGLAB PR 1270, in Python effect order.
    expected_f = [3.63965613215129, 0.108241252550884, 1.80493631942544]
    npt.assert_allclose(list(result.stat), expected_f, rtol=1e-12)
    assert list(result.df) == [(1, 54), (2, 54), (2, 54)]
    npt.assert_allclose(list(result.pvalue), [0.0617420323677914, 0.897605277562519, 0.174266860500352], rtol=1e-12)
    npt.assert_allclose([cell.item() for cell in result.matlab_stat.flat], expected_f, rtol=1e-12)


def test_anova2_unequal_cells_preserve_feature_axes():
    rng = np.random.default_rng(1650)
    grid = [[rng.normal(size=(3 + 4 * i + j, 4, 5)) for j in range(4)] for i in range(3)]
    result = anova2_cell(grid, axis=0)
    for i, j in np.ndindex(4, 5):
        point = anova2_cell([[cell[:, i, j] for cell in row] for row in grid])
        npt.assert_allclose([effect[i, j] for effect in result.as_effects()], list(point.as_effects()), rtol=1e-12)

    grid[0][0] = grid[0][0][:, :1, :]
    with pytest.raises(ValueError, match="feature shape"):
        anova2_cell(grid, axis=0)


@pytest.mark.parametrize("order", list(itertools.permutations(range(3))))
def test_unequal_two_way_anova_keeps_the_digits_of_nearly_constant_cells(order):
    # Adapted from check_statcond_unequal_groups.m in EEGLAB.
    eps = np.finfo(float).eps
    levels = [-9.0, 0, 9], [-6.0, 3, 3, 3, 12], [-2.0, 6, 6, 6, 6, 6, 14]
    integers = [[np.array(levels[i]) for i in order]] * 2
    expected = statcond(integers, paired="off", verbose="off")
    for phase in (1, 1j):
        near = [[phase * (1 + eps * cell) for cell in row] for row in integers]
        result = statcond(near, paired="off", verbose="off")
        npt.assert_allclose(list(result.stat), list(expected.stat), rtol=1e-12, atol=1e-12)

    # Both rows hold the same three means, so only the row effect is null.
    first = [np.full(6, 0.1), np.full(8, 0.4), np.full(11, 1e-17)]
    second = [np.full(13, 0.4), np.full(12, 1e-17), np.full(10, 0.1)]
    second[1][1:3] += np.array([-1, 1]) * np.spacing(1e-17)
    result = statcond([[row[i] for i in order] for row in (first, second)], paired="off", alpha=0.05, verbose="off")
    assert (result.stat.rows, result.pvalue.rows) == (0, 1)
    assert list(result.mask) == [False, True, True]


def test_statcond_unpaired_single_observation():
    groups = [np.array([3]), np.arange(1, 13), np.arange(1, 18)]
    result = statcond(groups, paired="off")
    assert result.df == (2, 27)
    npt.assert_allclose(result.stat, 1.66116152450091, rtol=1e-12)

    grid = [groups[:2], [groups[2], np.arange(1, 6)]]
    perm = statcond(grid, paired="off", method="perm", naccu=12, rng=1650)
    assert np.isfinite(list(perm.stat)).all()
    assert np.isfinite(list(perm.pvalue)).all()

    single = groups[0]
    with pytest.raises(ValueError):
        statcond(groups[:2], paired="off")
    with pytest.raises(ValueError):
        statcond([single] * 3, paired="off")
    with pytest.raises(ValueError):
        statcond([[single, single], [single, single]], paired="off")
    with pytest.raises(ValueError):
        statcond([[np.array([]), groups[1]], grid[1]], paired="off")


def test_statcond_arraycomp_off_streams_the_same_seeded_statistics():
    rng = np.random.default_rng(30)
    data = [rng.normal(size=(3, 8)), rng.normal(size=(3, 8))]

    batched = statcond(data, method="perm", paired="on", naccu=12, rng=42, arraycomp="on")
    iterative = statcond(data, method="perm", paired="on", naccu=12, rng=42, arraycomp="off")

    npt.assert_array_equal(iterative.surrogate, batched.surrogate)
    npt.assert_array_equal(iterative.pvalue, batched.pvalue)


def test_matlab_twister_matches_rng_default_draws():
    from eegprep.functions.statistics._matlab_rand import MatlabTwister

    stream = MatlabTwister()
    expected = np.array(
        [
            0.8147236863931789,
            0.9057919370756192,
            0.12698681629350606,
            0.9133758561390194,
            0.6323592462254095,
        ]
    )
    npt.assert_array_equal(np.array([stream.rand() for _ in range(5)]), expected)


def _statcond_cell(n):
    return np.arange(n, n + 3, dtype=float).reshape(1, -1)


@pytest.mark.parametrize("options", [{}, {"verbose": "on"}])
@pytest.mark.parametrize(
    "shape, pairing, test_name",
    [
        ("2 x 2", "paired", "2-way repeated measure ANOVA"),
        ("2 x 2", "unpaired", "2-way ANOVA for independent groups (Type III, equivalent to Matlab anovan)"),
        ("1 x 3", "paired", "1-way repeated measure ANOVA"),
        ("1 x 3", "unpaired", "1-way ANOVA (equivalent to Matlab anova1)"),
        ("1 x 2", "paired", "paired t-test"),
        ("1 x 2", "unpaired", "unpaired t-test"),
    ],
)
def test_statcond_names_test(capsys, shape, pairing, test_name, options):
    paired = pairing == "paired"
    first = _statcond_cell(1)
    second = _statcond_cell(2) ** 2 if paired else _statcond_cell(2)
    if shape == "2 x 2":
        data = [[first, second], [_statcond_cell(3), _statcond_cell(6)]]
    elif shape == "1 x 3":
        data = [first, second, _statcond_cell(3)]
    else:
        data = [first, second]

    result = statcond(data, paired=paired, **options)
    statistic = "T" if shape == "1 x 2" else "F"
    assert capsys.readouterr().out == f"{shape}, {pairing} data, computing {statistic} values\nUsing {test_name}\n"
    if not paired and shape == "2 x 2":
        npt.assert_allclose([result.stat.rows, result.stat.columns, result.stat.interaction], [[27], [12], [3]])
        assert result.df == TwoWayEffects((1, 8), (1, 8), (1, 8))
    if not paired and shape == "1 x 3":
        npt.assert_allclose(result.stat, [3])
        assert result.df == (2, 6)


def test_statcond_names_forced_anova(capsys):
    statcond([_statcond_cell(1), _statcond_cell(2)], paired="off", forceanova="on")
    assert capsys.readouterr().out == (
        "1 x 2, unpaired data, computing F values\nUsing 1-way ANOVA (equivalent to Matlab anova1)\n"
    )


@pytest.mark.parametrize("method, label", [("perm", "Permutations"), ("bootstrap", "Bootstraps")])
def test_statcond_reports_resampling_count(capsys, method, label):
    data = [_statcond_cell(1), _statcond_cell(2), _statcond_cell(3)]
    statcond(data, paired="off", method=method, naccu=20, rng=42)
    assert capsys.readouterr().out == (
        f"1 x 3, unpaired data, computing F values\nUsing 1-way ANOVA (equivalent to Matlab anova1)\n{label} (of 20):\n"
    )


def test_statcond_silent_calls(capsys):
    data = [_statcond_cell(1), _statcond_cell(2) ** 2]
    result = statcond(data, method="perm", naccu=20, rng=42, verbose="off")
    statcond(data, surrog=result.surrogate, stats=result.stat)
    statcond(data, method="perm", naccu=20, rng=42, return_resampling_array=True)
    statcondfieldtrip(data, method="montecarlo", naccu="all")
    assert capsys.readouterr().out == ""


def test_statcond_accepts_matlab_name_value_pairs():
    first = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    second = first + 1.0
    keyword = statcond([first, second], mode="param", verbose="off", paired="on")
    positional = statcond([first, second], "mode", "param", "verbose", "off", "paired", "on")

    npt.assert_array_equal(keyword.stat, positional.stat)
    npt.assert_array_equal(keyword.pvalue, positional.pvalue)
    assert keyword.df == positional.df
    with pytest.raises(ValueError, match="unsupported option"):
        statcond([first, second], "notanoption", 1)


@pytest.mark.parametrize("sizes", UNEQUAL_GROUP_SIZES)
@pytest.mark.parametrize("flat", [False, True])
def test_unequal_anova_identical_observations(sizes, flat):
    groups = [np.full(n if flat else (1, n), 0.1) for n in sizes]
    f_values, df = anova1_cell(groups)
    result = statcond(groups, "paired", "off", "verbose", "off")

    assert df == result.df == (2, 33)
    for value in (f_values, result.stat, result.pvalue):
        assert np.shape(value) == (() if flat else (1,))
        assert np.isnan(value).all()


@pytest.mark.parametrize("sizes", UNEQUAL_GROUP_SIZES)
def test_unequal_anova_only_undefined_at_identical_points(sizes):
    groups = []
    for n in sizes:
        sequence = np.arange(1.0, n + 1)
        constants = [np.full(n, value) for value in (1, 0.1, 100000 / 3)]
        groups.append(np.vstack((*constants, sequence, sequence * 2**-50, np.full(n, n))).T)

    f_values, df = anova1_cell(groups, axis=0)
    result = statcond(groups, paired="off", axis=0)
    assert df == result.df == (2, 33)
    npt.assert_array_equal(f_values, result.stat)
    assert np.isnan(result.stat[:3]).all()
    assert np.isnan(result.pvalue[:3]).all()
    for column in (3, 4):
        alone = statcond([group[:, column] for group in groups], paired="off")
        assert result.stat[column] == alone.stat
        assert result.pvalue[column] == alone.pvalue
    assert np.isposinf(result.stat[5])
    assert result.pvalue[5] == 0


def test_statcond_unpaired_matlab_cells_list_rows_first():
    grid = (
        (np.array([1.0, 2, 3, 4, 6]), np.array([2.0, 4, 5, 7, 9]), np.array([1.0, 3, 3, 5, 8])),
        (np.array([4.0, 5, 7, 8, 9]), np.array([6.0, 7, 9, 12, 13]), np.array([2.0, 5, 6, 9, 9])),
    )
    result = statcond(grid, method="param", paired="off")

    # MATLAB R2025b, EEGLAB 6afa13a65, statcond(grid, 'paired', 'off').
    expected_f = (11.434243176178654, 2.8734491315136488, 0.31265508684863513)
    expected_p = (0.0024674688627113047, 0.076073718108708208, 0.73443672787393954)
    for cells, effects in (
        (result.matlab_stat, result.stat),
        (result.matlab_df, result.df),
        (result.matlab_pvalue, result.pvalue),
    ):
        assert cells.shape == (1, 3)
        for index, value in enumerate((effects.rows, effects.columns, effects.interaction)):
            assert cells[0, index].dtype == np.float64
            npt.assert_array_equal(cells[0, index], np.asarray(value).reshape(1, -1))
    npt.assert_array_equal(result.matlab_df[0, 0], [[1, 24]])
    npt.assert_array_equal(result.matlab_df[0, 1], [[2, 24]])
    npt.assert_allclose([cell.item() for cell in result.matlab_stat.flat], expected_f, rtol=1e-12)
    npt.assert_allclose([cell.item() for cell in result.matlab_pvalue.flat], expected_p, rtol=1e-12)

    result = statcond(grid, paired="off", method="perm", naccu=20, alpha=0.05, structoutput="on", rng=1)
    for key, effects in (("surrog", result.surrogate), ("ci", result.ci), ("mask", result.mask)):
        cells = result.matlab_primary[key]
        assert cells.shape == (1, 3)
        for index, value in enumerate((effects.rows, effects.columns, effects.interaction)):
            npt.assert_array_equal(cells[0, index].squeeze(), value)


@pytest.fixture
def paired_epochs():
    path = Path(__file__).resolve().parents[1] / "sample_data" / "eeglab_data_epochs_ica.fdt"
    data = np.fromfile(path, dtype="<f4").reshape((32, 384, 80), order="F")
    return data[:8, :64, :11].astype(float)


@pytest.mark.parametrize(
    ("method", "naccu", "arraycomp"), [("param", 73, "on"), ("perm", 73, "on"), ("perm", 3, "off")]
)
def test_paired_anova_identical_conditions(paired_epochs, method, naccu, arraycomp):
    options = dict(paired="on", method=method, naccu=naccu, arraycomp=arraycomp, rng=613)
    row = [paired_epochs] * 3
    one = statcond(row, **options)
    two = statcond([row, row], **options)
    assert [one.df, *two.df] == [(2, 20), (1, 10), (2, 20), (2, 20)]
    for values in (one.stat, *two.stat, one.pvalue, *two.pvalue):
        assert values.shape == (8, 64)
        assert np.isnan(values).all()
    if method == "perm":
        for draws in (one.surrogate, *two.surrogate):
            assert draws.shape == (8, 64, naccu)
            assert np.isnan(draws).all()


def test_paired_anova_identical_bootstrap_draw(paired_epochs):
    row = np.split(paired_epochs[..., :9], 3, axis=-1)
    options = dict(method="bootstrap", rng=424, naccu=86)
    a, b, c = surrogdistrib(row, pairing="on", **options).samples[85][0]
    npt.assert_array_equal(a, b)
    npt.assert_array_equal(a, c)
    result = statcond(row, paired="on", **options)
    assert np.isfinite(result.stat).all()
    assert np.isnan(result.surrogate[..., 85]).all()


def test_paired_anova_duplicate_rows(paired_epochs):
    row = np.split(paired_epochs[..., :9], 3, axis=-1)
    one = statcond(row, paired="on", method="param")
    two = statcond([row, row], paired="on", method="param")
    assert np.isfinite(one.stat).all()
    for effects, expected in ((two.stat, one.stat), (two.pvalue, one.pvalue)):
        assert np.isnan(effects.rows).all()
        assert np.isnan(effects.interaction).all()
        npt.assert_allclose(effects.columns, expected, atol=1e-12, rtol=0)


@pytest.mark.parametrize("transform", ["original", "offset", "tiny"])
def test_paired_anova_ranova_reference(transform):
    # EEGLAB check_statcond_rm.m, fitrm and ranova reference values.
    grid = np.array(
        [
            [[1, 2, 4, 3, 5], [2, 2, 3, 5, 4], [3, 4, 2, 5, 6]],
            [[2, 3, 1, 4, 5], [4, 2, 5, 3, 6], [5, 6, 3, 7, 4]],
        ],
        dtype=float,
    )
    if transform == "offset":
        grid += np.arange(1, 6) * 2**30
    elif transform == "tiny":
        grid *= 2**-40
    cells = [list(row) for row in grid]
    one = statcond(cells[0], paired="on", method="param")
    two = statcond(cells, paired="on", method="param")
    assert [one.df, *two.df] == [(2, 8), (1, 4), (2, 8), (2, 8)]
    npt.assert_allclose([one.stat, *two.stat], [21 / 16, 162 / 47, 684 / 229, 84 / 229], atol=1e-12, rtol=0)
    npt.assert_allclose(
        [one.pvalue, *two.pvalue],
        [0.321398757198788, 0.136945123345787, 0.107424159414063, 0.704014971136],
        atol=1e-12,
        rtol=0,
    )


@pytest.fixture
def paired_mixed_points():
    a = np.tile(np.arange(1, 12, dtype=float), (3, 1))
    b = a.copy()
    b[1, :2] += [1, -1]
    b[2] += 1
    return [a, b, a]


def test_paired_anova_zero_effect_and_error(paired_mixed_points):
    row = paired_mixed_points
    one = statcond(row, paired="on", method="param")
    two = statcond([row, row], paired="on", method="param")
    for stat, pvalue in ((one.stat, one.pvalue), (two.stat.columns, two.pvalue.columns)):
        npt.assert_array_equal(stat, [np.nan, 0, np.inf])
        npt.assert_array_equal(pvalue, [np.nan, 1, 0])


@pytest.mark.parametrize("count", [3, 2])
def test_paired_anova_cluster_undefined_point(paired_mixed_points, count):
    result = statcond(
        paired_mixed_points[:count],
        paired="on",
        method="perm",
        naccu=19,
        rng=613,
        cluster="on",
        alpha=0.05,
        forceanova="on" if count == 2 else "off",
    )
    npt.assert_array_equal(result.pvalue[:2], [np.nan, 1])
    npt.assert_array_equal(result.mask[:2], [False, False])


def test_statcond_cluster_uses_test_degrees_of_freedom():
    n_features = 4
    n_cases = 11
    alpha = 0.25
    data = [np.zeros((n_features, n_cases)), np.zeros((n_features, n_cases))]
    real_critical = scipy_stats.t.ppf(1 - alpha / 2, n_cases - 1)
    feature_count_critical = scipy_stats.t.ppf(1 - alpha / 2, n_features)
    statistic = (real_critical + feature_count_critical) / 2
    surrogate = np.zeros((n_features, 4))
    surrogate[0, 1] = statistic
    surrogate[:2, 2] = statistic
    surrogate[:, 3] = statistic

    clustered = statcond(
        data,
        method="perm",
        paired="on",
        cluster="on",
        alpha=alpha,
        surrog=surrogate,
        stats=np.array([0.0, statistic, statistic, 0.0]),
    )
    isolated = statcond(
        data,
        method="perm",
        paired="on",
        cluster="on",
        alpha=alpha,
        surrog=surrogate,
        stats=np.array([statistic, 0.0, 0.0, 0.0]),
    )

    npt.assert_allclose(clustered.pvalue, [1, 0.6, 0.6, 1], rtol=0, atol=1e-12)
    npt.assert_allclose(isolated.pvalue, [0.8, 1, 1, 1], rtol=0, atol=1e-12)


@pytest.mark.parametrize(
    "cases, paired, forceanova, observed, expected, mask",
    [
        ((9, 9, 9), True, False, [np.nan, 10, 0, 0], [np.nan, 0.51, 1, 1], [False] * 4),
        ((9, 9), True, True, [np.nan, 10, 0, 0], [np.nan, 0.51, 1, 1], [False] * 4),
        ((9, 9), True, False, [np.nan, 10, 0, 0], [1, 0.51, 1, 1], [False] * 4),
        ((17, 17), True, False, [0, 10, 0, 0], [1, 0.51, 1, 1], [False] * 4),
        ((17, 17), True, False, [10, 10, 0, 0], [0.11, 0.11, 1, 1], [False] * 4),
        ((17, 17), True, False, [10, 10, 10, 0], [0.01, 0.01, 0.01, 1], [True, True, True, False]),
        ((17, 17), True, False, [0, 0, 2.13, -2.11], [1, 1, 0.51, 1], [False] * 4),
        ((9, 9, 9), False, False, [0, 3.5, 0, 3.3], [1, 0.51, 1, 1], [False] * 4),
        ((9, 12), False, False, [2.10, 2.08, 0, -2.10], [0.51, 1, 1, 0.51], [False] * 4),
        ((9, 12), False, True, [4.4, 4.36, 0, 0], [0.51, 1, 1, 1], [False] * 4),
    ],
)
def test_statcond_cluster_permutation_pvalues(cases, paired, forceanova, observed, expected, mask):
    # EEGLAB check_statcond_cluster.m: longest runs of 2, 1 and 0 in 10, 40 and 49 permutations.
    surrogate = np.zeros((4, 99))
    surrogate[:2, :10] = 10
    surrogate[2, 10:50] = 10
    result = statcond(
        [np.zeros((4, count)) for count in cases],
        paired=paired,
        forceanova=forceanova,
        method="perm",
        naccu=99,
        alpha=0.05,
        surrog=surrogate,
        stats=np.array(observed),
        cluster="on",
    )

    npt.assert_allclose(result.pvalue, expected, rtol=0, atol=1e-12)
    npt.assert_array_equal(result.mask, mask)


def test_statcond_cluster_welch_with_generated_permutations():
    rng = np.random.default_rng(1)
    first = rng.normal(size=(6, 12))
    second = rng.normal(size=(6, 9))
    second[1:4] += 3

    result = statcond([first, second], paired="off", method="perm", naccu=199, alpha=0.05, cluster="on", rng=2)

    npt.assert_allclose(result.pvalue, [1, 0.01, 0.01, 0.01, 1, 1], rtol=0, atol=1e-12)


@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("cluster", ["on", "off"])
def test_statcond_supplied_surrogates_reject_mismatched_features(paired, cluster):
    with pytest.raises(ValueError, match=r"statcond.*\(4,\).*\(5,\)"):
        statcond(
            [np.zeros((4, 17)), np.zeros((5, 17))],
            paired=paired,
            method="perm",
            cluster=cluster,
            alpha=0.05,
            naccu=99,
            surrog=np.zeros((4, 99)),
            stats=np.array([10, 10, 10, 0]),
        )


# Masks from EEGLAB develop 5217af56 (it contains sccn/eeglab#1286), MATLAB R2025b.
_PRODUCTS = np.arange(1, 5)[:, None] * np.arange(1, 11)[None, :]
_BASE = np.sin(_PRODUCTS)
_MIXED = np.cos(_PRODUCTS) + 2
_MIXED[2:] -= 2
_PARAM_ALPHA_DESIGNS = {
    "t": [[_BASE, _MIXED]],
    "one-way": [[_BASE, _MIXED, _BASE**2]],
    "two-way": [[_BASE, _MIXED, _BASE**2], [_MIXED, _BASE, _BASE**3]],
}


@pytest.mark.parametrize(
    ("design", "paired", "expected"),
    [
        ("t", "on", [1, 1, 0, 0]),
        ("t", "off", [1, 1, 0, 0]),
        ("one-way", "on", [1, 1, 0, 0]),
        ("one-way", "off", [1, 1, 0, 0]),
        ("two-way", "on", TwoWayEffects([0, 1, 1, 1], [1, 1, 1, 1], [1, 1, 0, 0])),
        ("two-way", "off", TwoWayEffects([0, 0, 0, 0], [1, 1, 0, 0], [1, 1, 0, 0])),
    ],
)
def test_statcond_parametric_alpha_returns_mask_without_ci(design, paired, expected):
    result = statcond(
        _PARAM_ALPHA_DESIGNS[design], paired=paired, method="param", alpha=0.05, structoutput="on", verbose="off"
    )
    output = result.matlab_primary

    assert result.ci is None
    assert "ci" not in output
    if design == "two-way":
        for mask, reference in zip(result.mask, expected, strict=True):
            npt.assert_array_equal(mask, np.array(reference, dtype=bool))
        for mask, pval in zip(output["mask"].ravel(), output["pval"].ravel(), strict=True):
            assert mask.dtype == bool
            npt.assert_array_equal(mask, pval < 0.05)
    else:
        npt.assert_array_equal(result.mask, np.array(expected, dtype=bool))
        assert output["mask"].dtype == bool
        npt.assert_array_equal(output["mask"], output["pval"] < 0.05)


def test_statcond_supplied_surrogates_return_alpha_ci_and_mask():
    surrogate = np.array([[1.0, 2.0, 3.0, 4.0], [4.0, 5.0, 6.0, 7.0]])
    observed = np.array([3.5, 7.5])

    result = statcond([np.ones((2, 4)), np.ones((2, 4))], surrog=surrogate, stats=observed, alpha=0.25, tail="right")

    npt.assert_allclose(result.pvalue, stat_surrogate_pvals(surrogate, observed, "right"))
    npt.assert_allclose(result.ci, stat_surrogate_ci(surrogate, alpha=0.25, tail="upper"))
    npt.assert_array_equal(result.mask, result.pvalue < 0.25)


def test_nonparametric_two_way_statcond_matches_manual_surrogate_assembly():
    rng = np.random.default_rng(4)
    grid = (
        (rng.normal(size=(2, 7)), rng.normal(loc=0.2, size=(2, 7))),
        (rng.normal(loc=0.4, size=(2, 7)), rng.normal(loc=0.6, size=(2, 7))),
    )

    result = statcond(grid, paired="on", method="perm", naccu=8, rng=24)
    assert isinstance(result.stat, TwoWayEffects)
    assert isinstance(result.surrogate, TwoWayEffects)
    assert isinstance(result.pvalue, TwoWayEffects)

    manual_rows = []
    manual_columns = []
    manual_interactions = []
    for sample in surrogdistrib(grid, method="perm", pairing="on", naccu=8, rng=24):
        effects = anova2rm_cell(sample).as_effects()
        manual_rows.append(effects.rows)
        manual_columns.append(effects.columns)
        manual_interactions.append(effects.interaction)

    expected_surrogates = TwoWayEffects(
        np.stack(manual_rows, axis=-1),
        np.stack(manual_columns, axis=-1),
        np.stack(manual_interactions, axis=-1),
    )

    npt.assert_allclose(result.surrogate.rows, expected_surrogates.rows)
    npt.assert_allclose(result.surrogate.columns, expected_surrogates.columns)
    npt.assert_allclose(result.surrogate.interaction, expected_surrogates.interaction)
    npt.assert_allclose(
        result.pvalue.interaction,
        stat_surrogate_pvals(expected_surrogates.interaction, result.stat.interaction, "one"),
    )


@pytest.fixture(scope="module")
def matlab_statistics_engine():
    stats_dir = _eeglab_statistics_reference_dir()
    if stats_dir is None:
        pytest.skip("EEGLAB statistics reference checkout not available; set EEGPREP_EEGLAB_ROOT")
    if not matlab_engine_available():
        pytest.skip("MATLAB engine not available or skipped")
    try:
        engine = start_matlab_engine()
    except Exception as exc:  # pragma: no cover - depends on local MATLAB setup
        pytest.skip(f"MATLAB engine not available: {exc}")

    engine.addpath(str(stats_dir), nargout=0)
    try:
        yield engine
    finally:
        engine.quit()


def _eeglab_statistics_reference_dir() -> Path | None:
    repo_root = Path(__file__).resolve().parents[1]
    candidates: list[Path] = []
    if os.environ.get("EEGPREP_EEGLAB_ROOT"):
        candidates.append(Path(os.environ["EEGPREP_EEGLAB_ROOT"]).expanduser() / "functions" / "statistics")
    candidates.extend(
        [
            repo_root / "src" / "eegprep" / "eeglab" / "functions" / "statistics",
            repo_root.parent / "eeglab" / "functions" / "statistics",
        ]
    )
    for candidate in candidates:
        if (candidate / "fdr.m").is_file() and (candidate / "ttest_cell.m").is_file():
            return candidate
    return None


def _run_matlab_statistics(
    engine: Any,
    tmp_path: Path,
    inputs: dict[str, Any],
    body: str,
    outputs: list[str],
) -> dict[str, Any]:
    input_path = tmp_path / "matlab_statistics_input.mat"
    output_path = tmp_path / "matlab_statistics_output.mat"
    scipy_io.savemat(input_path, inputs)
    save_outputs = ", ".join(f"'{output}'" for output in outputs)
    engine.eval(
        f"load('{input_path.as_posix()}'); {body}; save('-mat', '{output_path.as_posix()}', {save_outputs});",
        nargout=0,
    )
    return scipy_io.loadmat(output_path, squeeze_me=True)


@pytest.mark.matlab
@pytest.mark.parametrize(
    ("distribution", "observed"),
    [
        (
            np.array([[1, 2, 3, 4], [4, 5, 6, 7], [1, 2, 3, 4], [np.pi, 0, 0, 0]], dtype=np.float32),
            np.array([[3], [5], [np.nan], [np.pi + 1e-6]]),
        ),
        (
            np.array([[3.2999606370925902, 0, 0, 0], [-4.0999512, 0, 0, 0]]),
            np.array([[3.3], [-4.1]]),
        ),
        (
            np.array([[1.37498355] + [0] * 39, [-1.37498355] + [0] * 39], dtype=np.float32),
            np.array([[1.375], [-1.375]], dtype=np.float32),
        ),
    ],
)
def test_matlab_parity_for_fdr_and_surrogate_helpers(matlab_statistics_engine, tmp_path, distribution, observed):
    pvals = np.array([0.001, 0.01, 0.03, 0.2], dtype=float)

    reference = Path(__file__).resolve().parent / "matlab" / "eeglab_b40e93c9"
    matlab_statistics_engine.addpath(str(reference), nargout=0)
    try:
        assert Path(matlab_statistics_engine.which("stat_surrogate_pvals")) == reference / "stat_surrogate_pvals.m"
        matlab = _run_matlab_statistics(
            matlab_statistics_engine,
            tmp_path,
            {"pvals": pvals, "distribution": distribution, "observed": observed},
            (
                "[pID, pMask] = fdr(pvals, 0.05); "
                "pRight = stat_surrogate_pvals(distribution, observed, 'right'); "
                "pLeft = stat_surrogate_pvals(distribution, observed, 'left'); "
                "pBoth = stat_surrogate_pvals(distribution, observed, 'both'); "
                "ciBoth = stat_surrogate_ci(distribution, 0.2, 'both');"
            ),
            ["pID", "pMask", "pRight", "pLeft", "pBoth", "ciBoth"],
        )
    finally:
        matlab_statistics_engine.rmpath(str(reference), nargout=0)

    python_fdr = fdr(pvals, 0.05)
    npt.assert_allclose(python_fdr.threshold, matlab["pID"])
    npt.assert_array_equal(python_fdr.mask, matlab["pMask"].astype(bool).reshape(pvals.shape))
    npt.assert_allclose(stat_surrogate_pvals(distribution, observed[:, 0], "right"), matlab["pRight"])
    npt.assert_allclose(stat_surrogate_pvals(distribution, observed[:, 0], "left"), matlab["pLeft"])
    npt.assert_allclose(stat_surrogate_pvals(distribution, observed[:, 0], "both"), matlab["pBoth"])
    npt.assert_allclose(stat_surrogate_ci(distribution, 0.2, "both"), matlab["ciBoth"])


@pytest.mark.matlab
def test_matlab_parity_for_ttests_corrcoef_and_anova(matlab_statistics_engine, tmp_path):
    first = np.array([[1, 2, 3, 4, 5], [2, 3, 5, 7, 11]], dtype=float)
    second = np.array([[2, 2, 4, 4, 6], [1, 4, 4, 8, 10]], dtype=float)
    third = np.array([[0, 1, 1, 2, 3], [2, 2, 3, 3, 4]], dtype=float)
    fourth = np.array([[3, 4, 5, 7, 8], [4, 4, 6, 8, 9]], dtype=float)

    matlab = _run_matlab_statistics(
        matlab_statistics_engine,
        tmp_path,
        {"first": first, "second": second, "third": third, "fourth": fourth},
        (
            "[pairedT, pairedDf] = ttest_cell(first, second); "
            "[welchT, welchDf] = ttest2_cell(first, third, 'inhomogenous'); "
            "corrVals = corrcoef_cell(first, second); "
            "oneway = {first, second, fourth}; "
            "[anovaF, anovaDf] = anova1_cell(oneway); "
            "[rmF, rmDf] = anova1rm_cell(oneway); "
            "twoway = {first, second; third(:,1:5), fourth}; "
            "[fC, fR, fI, dfC, dfR, dfI] = anova2_cell(twoway); "
            "[rmR, rmC, rmI, rmDfR, rmDfC, rmDfI] = anova2rm_cell(twoway);"
        ),
        [
            "pairedT",
            "pairedDf",
            "welchT",
            "welchDf",
            "corrVals",
            "anovaF",
            "anovaDf",
            "rmF",
            "rmDf",
            "fC",
            "fR",
            "fI",
            "dfC",
            "dfR",
            "dfI",
            "rmR",
            "rmC",
            "rmI",
            "rmDfR",
            "rmDfC",
            "rmDfI",
        ],
    )

    paired_t, paired_df = ttest_cell(first, second)
    welch_t, welch_df = ttest2_cell(first, third, variance="inhomogenous")
    one_way_f, one_way_df = anova1_cell([first, second, fourth])
    rm_f, rm_df = eegprep.anova1rm_cell([first, second, fourth])
    two_way = anova2_cell(((first, second), (third[:, :5], fourth)))
    repeated = anova2rm_cell(((first, second), (third[:, :5], fourth)))

    npt.assert_allclose(paired_t, matlab["pairedT"])
    npt.assert_allclose(paired_df, matlab["pairedDf"])
    npt.assert_allclose(welch_t, matlab["welchT"])
    npt.assert_allclose(welch_df, matlab["welchDf"])
    npt.assert_allclose(corrcoef_cell(first, second), matlab["corrVals"])
    npt.assert_allclose(one_way_f, matlab["anovaF"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(one_way_df, matlab["anovaDf"])
    npt.assert_allclose(rm_f, matlab["rmF"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(rm_df, matlab["rmDf"])
    npt.assert_allclose(two_way.columns, matlab["fC"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(two_way.rows, matlab["fR"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(two_way.interaction, matlab["fI"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(two_way.df_columns, matlab["dfC"])
    npt.assert_allclose(two_way.df_rows, matlab["dfR"])
    npt.assert_allclose(two_way.df_interaction, matlab["dfI"])
    npt.assert_allclose(repeated.rows, matlab["rmR"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(repeated.columns, matlab["rmC"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(repeated.interaction, matlab["rmI"], rtol=ANOVA_PARITY_RTOL, atol=ANOVA_PARITY_ATOL)
    npt.assert_allclose(repeated.df_rows, matlab["rmDfR"])
    npt.assert_allclose(repeated.df_columns, matlab["rmDfC"])
    npt.assert_allclose(repeated.df_interaction, matlab["rmDfI"])


@pytest.mark.matlab
def test_matlab_statcond_unpaired_default_matches_eeglab(matlab_statistics_engine, tmp_path):
    stats_dir = _eeglab_statistics_reference_dir()
    assert stats_dir is not None
    guifunc = stats_dir.parent / "guifunc"
    if not (guifunc / "finputcheck.m").is_file():
        pytest.fail(f"statcond default parity needs {guifunc / 'finputcheck.m'}")
    matlab_statistics_engine.addpath(str(guifunc), nargout=0)

    first, second = _unpaired_statcond_sample()
    matlab = _run_matlab_statistics(
        matlab_statistics_engine,
        tmp_path,
        {"first": first, "second": second},
        (
            "if exist('finputcheck','file') ~= 2, "
            "error('finputcheck must be on the path so statcond defaults to inhomogenous'); "
            "end; "
            "[defaultT, defaultDf, defaultP] = statcond({first, second}, 'paired', 'off'); "
            "[pooledT, pooledDf, pooledP] = statcond({first, second}, 'paired', 'off', "
            "'variance', 'homogenous');"
        ),
        ["defaultT", "defaultDf", "defaultP", "pooledT", "pooledDf", "pooledP"],
    )
    default = statcond([first, second], paired="off")
    pooled = statcond([first, second], paired="off", variance="homogenous")
    # Both samples enter the means and the variance, so t and df use
    # (n1 + n2) * float64 eps. p uses that times the two-tailed condition
    # number on the MATLAB reference.
    stat_rtol = (first.shape[-1] + second.shape[-1]) * float(np.finfo(np.float64).eps)
    for actual, prefix in ((default, "default"), (pooled, "pooled")):
        npt.assert_allclose(np.ravel(actual.stat), np.ravel(matlab[f"{prefix}T"]), rtol=stat_rtol, atol=0)
        npt.assert_allclose(np.ravel(actual.df), np.ravel(matlab[f"{prefix}Df"]), rtol=stat_rtol, atol=0)
        _assert_derived_p(
            np.ravel(actual.pvalue),
            np.ravel(matlab[f"{prefix}T"]),
            np.ravel(matlab[f"{prefix}Df"]),
            np.ravel(matlab[f"{prefix}P"]),
            stat_rtol=stat_rtol,
        )


def test_anova1rm_cell_repeated_cases():
    first = np.arange(1, 13, dtype=float).reshape(6, 2).T
    second = first + [[1, 0, 3, 2, 1, 1], [2, 1, 2, 0, 3, 2]]
    f_values, df = eegprep.anova1rm_cell([first, second, first + 2])
    npt.assert_allclose(f_values, [17.5, 19.375])
    assert df == (2, 10)
    with pytest.raises(ValueError, match="two conditions"):
        eegprep.anova1rm_cell([first])
    with pytest.raises(ValueError, match="at least 2 cases"):
        eegprep.anova1rm_cell([first[:, :1], second[:, :1]])


def test_teststat_reproduces_finite_statistics(capsys):
    result = eegprep.teststat(seed=0)
    assert result.keys() == {"paired_t_mean", "one_way_f_mean", "two_way_interaction_mean"}
    assert all(np.isfinite(value) for value in result.values())
    assert result == eegprep.teststat(seed=0)
    assert capsys.readouterr().out == ""
