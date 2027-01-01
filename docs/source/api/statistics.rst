.. _api_statistics:

==========
Statistics
==========

EEGPrep statistics helpers mirror the useful parts of EEGLAB's
``functions/statistics`` package while using explicit NumPy contracts. Unless
noted otherwise, condition arrays use their final axis for cases, subjects, or
surrogate replications.

Condition Tests
===============

In a one-way unpaired ANOVA with unequal group sizes, the F statistic is
undefined at any point where all observations across all groups are identical.
Both ``anova1_cell`` and ``statcond`` return ``NaN`` for F at that point.
The parametric p-value from ``statcond`` is also ``NaN``. Other points in the
same arrays are unaffected.

In ``statcond`` and ``statcondfieldtrip``, ``paired="auto"`` pairs conditions
only when all have the same number of cases. If counts differ and you
request ``paired="on"`` or ``paired=True``, the function logs one warning
and runs the unpaired test with all cases. The result reports
``paired=False``. If your design requires matched observations, align the
cases across conditions before calling either function.

``statcond(..., return_resampling_array=True)`` returns a
``SurrogateDistribution``. With ``arraycomp="on"`` (the default), it contains
``naccu`` condition grids; every condition keeps its original feature and case
shape. ``arraycomp="off"`` returns one grid and is compatible with EEGLAB's
incremental resampling contract. For ordinary statistical results, the off
mode still computes all ``naccu`` statistics while holding one resampled grid
at a time.

.. autosummary::
   :toctree: generated/

   eegprep.statcond
   eegprep.statcondfieldtrip
   eegprep.ttest_cell
   eegprep.ttest2_cell
   eegprep.anova1_cell
   eegprep.anova1rm_cell
   eegprep.anova2_cell
   eegprep.anova2rm_cell

Two-way factor order
--------------------

``statcond`` represents every two-way result computed from condition arrays as
``TwoWayEffects(rows, columns, interaction)``. Attribute access and iteration
use that order for paired and unpaired designs, including statistics, degrees
of freedom, p-values, and nonparametric outputs.

The MATLAB cells in ``matlab_stat``, ``matlab_df``, ``matlab_pvalue``, and
``matlab_surrogate`` also list rows, columns, and interaction for both designs,
matching EEGLAB since `sccn/eeglab#1098 <https://github.com/sccn/eeglab/pull/1098>`_.
For example, ``matlab_stat[0, 0]`` holds the row effect.
When comparing unpaired results with older EEGLAB versions, swap cells 1
and 2 of the older output because it lists columns first.

To replay a test, supply ``surrog`` with the feature dimensions followed by
the draw count, or a matrix of shape ``(points, draws)``. Here ``points`` is
the product of the dimensions left after removing the case axis. Supply
``stats`` with those feature dimensions or as a ``(points, 1)`` column.
Flatten both arrays in column order (``order="F"``). A single feature axis
also accepts a row or vector of statistics. The draw count overrides
``naccu``. Empty ``surrog`` uses the selected method and ignores ``stats``.

For two factors, replay one effect at a time or supply all three with equal
draw counts. Use ``TwoWayEffects`` for named effects. Lists, tuples of arrays
and NumPy object cells follow the MATLAB output order above for both
``surrog`` and ``stats``. Replay returns no degrees of freedom.

With ``cluster="on"``, replaying one effect on a paired two-factor grid
uses the number of columns as the condition count for the cutoff.
An unpaired grid rejects this call. Replaying all three effects together
always gives pointwise p values.

``statcond`` accepts the same options as keywords or as positional name/value
pairs. ``mode`` selects the method when it is non-empty.

By default (``verbose="on"``), ``statcond`` prints the design, pairing and
statistic (T or F) on the first line of standard output. The second line
names the test. Permutation and bootstrap tests add the resampling count
on a third line. Set ``verbose="off"`` to silence these messages. Supplying
``surrog`` or requesting ``return_resampling_array=True`` also skips them.

Unpaired ``variance`` defaults to Welch's inhomogenous formula,
matching EEGLAB ``statcond`` ``finputcheck``. ``ttest2_cell`` itself still
defaults to equal variance.

Conditions must match along every axis except the case axis, even when
you supply ``stats`` and ``surrog``. Unpaired groups may have different
numbers of cases.

For one-way resampling tests, ``cluster="on"`` groups consecutive points
whose absolute statistic exceeds a fixed cutoff. Observed and surrogate
data use the same cutoff. For k conditions, the critical F value uses
``k - 1`` numerator degrees of freedom. The denominator degrees of freedom
are ``(k - 1) * (cases per condition - 1)`` for paired data and the total
number of cases minus k for unpaired data. The t cutoff is the square root
of the critical F for two conditions. Welch's test keeps its pointwise
degrees of freedom in the result.

If b surrogates have a longest run at least as long as an observed cluster,
each point in that cluster gets ``p = (1 + b) / (1 + naccu)``. Other points
get 1. With supplied surrogates, ``naccu`` is the length of their last axis.
The mask selects ``p < alpha``, so use at least ``1 / alpha`` surrogates
(20 at the default ``alpha=0.05``) for a cluster to reach significance.

``returnresamplingarray`` is the name/value form of
``return_resampling_array``. Those cells are drawn from a MATLAB
``rng('default')`` Twister. The Python ``samples`` stream is the ``rng``
argument. ``structoutput="on"`` puts the EEGLAB struct in the single MATLAB
output; the Python return value remains a ``StatcondResult``.
With ``alpha`` set, parametric tests return a significance ``mask`` where
``pval < alpha``, and resampling or supplied surrogates also give a confidence
interval (``ci``). For two factors, the ``mask`` cells follow the order of
the ``pval`` cells.

FieldTrip-style inference
-------------------------

``statcondfieldtrip`` is a standalone Python backend for the scientifically
active behavior in EEGLAB's FieldTrip wrapper. It accepts condition arrays
directly and does not require MATLAB, EEGLAB, or FieldTrip at runtime. Cases
occupy the final axis by default; all preceding feature axes are preserved in
the statistic, p-value, and mask.

Supported designs are paired or equal-variance unpaired two-condition t-tests
and unpaired one-way ANOVA. Analytic inference and seeded Monte Carlo
permutation inference are available. Multiple-comparison options are ``none``,
``bonferroni``, ``holm``, ``fdr``, and Monte Carlo ``max`` or ``cluster``
correction; ``bonferoni`` and ``holms`` remain accepted migration spellings.

As in FieldTrip, Bonferroni, Holm, and FDR leave the reported pointwise
``pvalue`` unchanged and apply their correction to ``mask``.

For two-condition Monte Carlo tests, count ties in both tails and double the
smaller tail probability, capped at 1. With ``N`` random draws, each tail uses
``(count + 1) / (N + 1)``, so the smallest possible p-value is ``2 / (N + 1)``.
With all permutations, each tail uses ``count / N`` and the minimum is ``2 / N``.
For example, groups of three and four cases give 35 permutations, so no exact
two-sided p-value can reach 0.05.

The ``max`` correction compares each observed t value with the largest t value
in each draw for the right tail and the smallest for the left. Undefined
tests are ignored when finding these extremes and retain a NaN p-value.
The corrected p-values are compared directly with ``alpha`` to form ``mask``.

With ``mcorrect="fdr"``, ``statcondfieldtrip`` uses FieldTrip's Benjamini-Yekutieli
correction. It is stricter than the default Benjamini-Hochberg correction in
``eegprep.fdr``. Undefined tests count toward the number of comparisons but
are never marked significant.

For one-way ANOVA with ``mcorrect="max"``, each permutation's maximum
ignores undefined F values. A feature with an undefined observed F value
keeps a ``NaN`` p-value and a ``False`` mask.

Paired one-way and two-way ANOVA are rejected because the maintained EEGLAB
test disables those FieldTrip paths. Use ``statcond`` for the supported paired
and two-way ANOVA designs without FieldTrip correction.

Cluster correction requires ``method="montecarlo"`` and an explicit
``neighbours`` adjacency matrix. The matrix is square and symmetric over every
feature in C-order-flattened result space; it may be a dense NumPy array or a
SciPy sparse matrix. Its diagonal is ignored. EEGPrep does not infer sensor,
time, or frequency neighbours because bare condition arrays contain no axis
metadata. Construct the complete adjacency graph before calling the function.
For channel-only statistics, ``std_prepare_neighbors`` already returns the
usable matrix as ``limostruct["channeighbstructmat"]``. Add time/frequency
connectivity explicitly when those dimensions are present.

The supported cluster policy is a parametric cluster-forming threshold and
FieldTrip's default ``clusterstatistic="maxsum"``. Set ``clusteralpha`` to
derive the critical t or F value, or provide a positive ``clustercritval``
directly. Positive and negative t-value clusters are formed separately. Each
cluster's mass is compared with the largest mass of its own sign in each
draw, using zero when no cluster of that sign forms. The resulting tail
probability is doubled and capped at 1. The reported ``cluster_null`` keeps
the largest mass across both signs per draw, so it cannot reproduce these
p-values on its own. F tests use only the right tail.

Paired two-condition permutations swap labels independently within each case;
unpaired permutations pool case labels and split them back into the original
group sizes. Integer ``naccu`` values use a seedable Monte Carlo sample and the
plus-one probability estimate. ``naccu="all"`` enumerates the complete null
space for designs requiring at most 100,000 assignments and reports exact
frequencies. Cluster-corrected ``pvalue`` is constant within each observed
cluster and one outside clusters. ``cluster_labels``, ``clusters``,
``cluster_null``, and ``cluster_critical_value`` expose the inference details.
Automatic channel geometry, nonparametric cluster-forming thresholds,
max-size/weighted cluster statistics, minimum-neighbour pruning, and TFCE are
explicitly unsupported.

Multiple Comparisons and Surrogates
===================================

``stat_surrogate_pvals`` counts the observation and near ties in each tail,
giving ``(count + 1) / (n + 1)`` for ``n`` surrogates and doubling the smaller
tail probability up to a maximum of 1 for a two sided test.
A NaN observation gives NaN for that test alone, while a NaN surrogate
stays in the denominator and counts in neither tail.

.. autosummary::
   :toctree: generated/

   eegprep.fdr
   eegprep.stat_surrogate_pvals
   eegprep.stat_surrogate_ci
   eegprep.surrogdistrib

Data Helpers
============

.. autosummary::
   :toctree: generated/

   eegprep.concatdata
   eegprep.corrcoef_cell
   eegprep.teststat

Clustering
==========

``kmeans_st`` partitions rows with a UPGMA start and single-point moves.
Labels are zero-based indices of those centroid rows. Restarts use a NumPy
permutation, not MATLAB ``randperm``. ``kmeanscluster`` initializes from the
first rows and keeps that numbering.

.. autosummary::
   :toctree: generated/

   eegprep.kmeans_st
   eegprep.kmeanscluster

Effective Dimensionality
========================

``numdim`` evaluates zero eigenvalue entropy terms by their analytic limit,
so exactly rank-deficient inputs return a finite effective dimension.

.. autosummary::
   :toctree: generated/

   eegprep.numdim
