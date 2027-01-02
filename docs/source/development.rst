.. _development:

==================
Development Setup
==================

This guide covers setting up a development environment for EEGPrep and contributing to the project.

Prerequisites
=============

System Requirements
-------------------

- **Python**: 3.12 or higher
- **Git**: For version control
- **uv**: Default package and environment manager

Check your Python version:

.. code-block:: bash

    python --version

Required Tools
--------------

- **Git**: `https://git-scm.com/ <https://git-scm.com/>`_
- **Python**: `https://www.python.org/ <https://www.python.org/>`_
- **uv**: `https://docs.astral.sh/uv/ <https://docs.astral.sh/uv/>`_

Optional Tools
--------------

- **Conda**: For environment management (`https://conda.io/ <https://conda.io/>`_)
- **Docker**: For containerized development
- **Make**: For running build commands

Installation from Source
========================

Clone the Repository
--------------------

.. code-block:: bash

    git clone https://github.com/sccn/eegprep.git
    cd eegprep

Create the uv Environment
-------------------------

Install the default development environment:

.. code-block:: bash

    uv python install 3.12
    uv sync --group dev

``uv sync`` creates ``.venv/`` and installs EEGPrep in editable mode from the
locked dependency set. The development environment includes the GUI and
``eegprep-console`` runtime dependencies so ``uv run eegprep-console``
works from a fresh checkout, and Open Neural Network Exchange (ONNX) Runtime (the ``dev`` group
includes it) because the gallery examples and tests run ICLabel. Use ``uv run`` for commands so they
execute inside this environment. On an Intel Mac with Python 3.12 or 3.13 the lock
installs ONNX Runtime 1.23.2, the last release with a macOS x86_64 wheel; that
release has none for Python 3.14.

Pytest skips ``tests/test_pop_runica_pamica.py`` unless you install the
``pamica`` extra with ``uv sync --group dev --extra pamica``, which also
installs PyTorch.

Install Documentation Dependencies
----------------------------------

.. code-block:: bash

    uv sync --group dev --extra docs

This installs:

- The eegprep package in editable mode
- Development dependencies used by repo tooling
- Documentation dependencies
- ONNX Runtime (the ``dev`` group includes it), because the gallery examples run ICLabel

Running Tests
=============

Porting The Current EEGLAB Tests
--------------------------------

Ports of the upstream MATLAB tests use only the current
`sccn/eeglab_tests <https://github.com/sccn/eeglab_tests>`_ repository. The
older ``sccn/eeglab-testcases`` repository is stale and must not be used.
EEGPrep currently pins ``eeglab_tests`` commit
``0cd5ed4e615baac94aded2113eaf8fd0701b3e61`` and the EEGLAB submodule commit
``7620314bc9d44ae56881d2ab2fcc0485b10bb24f``.
That suite commit is the head of ``master`` on December 8, 2026, and holds the tests
that are ported. The EEGLAB pin follows the latest EEGLAB ``develop``, here its head on
December 17, 2026, and can be ahead of the commit the suite records for its own ``eeglab``
submodule. The workflows check out the EEGLAB pin inside the suite checkout.
The vendored ``src/eegprep/eeglab`` submodule is pinned to the same EEGLAB commit.
The reference workflow runs MATLAB on that submodule, and ``tests/conftest.py`` refuses a MATLAB-backed run on any other commit.
A repin therefore moves the submodule together with the pins in ``tests/eeglab_tests/__init__.py`` and ``tools/eeglab_test_port_audit.py``.

The current deliverable is faithful ports of these existing tests, validated
against MATLAB. It does not include newly authored MATLAB scientific cases,
implementation-coverage targets, or EEGPrep capability fixes. Reuse unchanged
verified results; obtain fresh evidence for changed or previously unverified
paths. Passing the translated tests on MATLAB validates their translation, not
whether EEGPrep itself implements every tested workflow.

Translate the behavior and assertions of each MATLAB scenario into the closest
existing pytest module. Decorate the Python test with its upstream path and
test name so coverage remains traceable without a separate conversion matrix:

.. code-block:: python

    from tests.eeglab_tests import eeglab_test

    @eeglab_test("regression_tests/t_pop_selectevent.m", "testRetainsMatchingEpochs")
    def test_pop_selectevent_retains_matching_epochs():
        ...

One Python test may carry more than one decorator when it genuinely covers
multiple equivalent upstream scenarios. Do not combine tests merely to reduce
the number of ports. Preserve input shapes, dtypes, empty values, indexing,
warnings, errors, and all scientifically relevant output fields. Use a live
MATLAB comparison when practical or small expected data generated from the
pinned suite when ordinary CI must run without MATLAB.

When a faithful port exposes missing behavior or a defect, keep the failing
scenario visible and record it in Beads without changing runtime capabilities
as part of the test port. Excluding pure MATLAB runtime behavior requires an
explicitly agreed scope decision and a concrete technical rationale.
Never replace an applicable assertion with a no-crash smoke test or broaden a
numerical tolerance simply to make the port pass.

Before declaring the port complete, clone the current suite at its pinned
commit and run the source-driven audit:

.. code-block:: bash

    git clone https://github.com/sccn/eeglab_tests.git /tmp/eeglab_tests
    git -C /tmp/eeglab_tests checkout 0cd5ed4e615baac94aded2113eaf8fd0701b3e61
    git -C /tmp/eeglab_tests submodule update --init eeglab
    git -C /tmp/eeglab_tests/eeglab fetch origin 7620314bc9d44ae56881d2ab2fcc0485b10bb24f
    git -C /tmp/eeglab_tests/eeglab checkout 7620314bc9d44ae56881d2ab2fcc0485b10bb24f
    uv run python -m tools.eeglab_test_port_audit /tmp/eeglab_tests

The command discovers wrapper and regression methods directly from MATLAB,
collects ``eeglab_test`` metadata through pytest, and prints every missing or
stale reference. It leaves out the three ``regression_tests`` files that test
the suite's own MATLAB harness (``SUITE_HARNESS_TESTS``), because they call no
EEGLAB function. Pass ``--json`` for automation. It deliberately rejects the
old ``eeglab-testcases`` repository, a checkout at another commit, and
provenance that does not exist in the pinned suite.

Source fidelity and graphical validation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Source-reference counts are not execution results or scientific coverage.
Backend-dispatched contracts must still be checked against the actual source
body and executed against the pinned MATLAB reference. Keep generated-data
Python regression tests as separate supplements; they are not substitutes for
the source recording, workload, call sequence, or assertions. A source wrapper
whose body is entirely commented out or immediately returns is inactive, not a
successful behavioral test. Such definitions remain visible in the inventory
without attaching misleading provenance to a different Python scenario.

The pinned inventory contains 813 definitions: 709 have Python source
references, and 104 remain unmatched. Inspection classifies the unmatched
definitions as 60 comment-only leaves, 27 empty functions, one commented
tutorial body, five help-only calls, eight no-argument helper returns, two
disabled early-return cases, and one TODO-status-only leaf. Meaningful
interpolation and memory-mapped-object helper calls remain inside their
parent workflow ports. The raw audit still reports the 104 unmatched entries;
do not create dummy ports or describe this as 813 passing tests. This source
accounting is distinct from assertion fidelity and execution evidence.

Mark every contract that creates plots, windows, dialogs, or graphical
callbacks with ``gui``, even when MATLAB figures would be invisible. This
includes progress bars in numerical helpers such as ``eeg_context`` and
browser-opening paths in either backend, even if the other backend is non-GUI.
The marker allows explicitly deferred graphical validation to remain excluded using
``-m "not gui"``. Collecting those contracts or checking their syntax does not
validate their runtime behavior. Modal Python dialogs may require interaction;
do not substitute a mock renderer or invent accept/cancel actions to make an
original interactive workflow automatic.

MATLAB-specific graphics objects, caller workspaces, and object arrays sometimes
require small test-only native boundaries. Keep the workflow and assertions in
Python and dispatch actual EEGLAB processing functions. Translate ordinary
language operations such as file deletion or closing a figure using real
Python APIs, not nonexistent EEGPrep counterparts to MATLAB builtins. Do not
replace a missing operation with a fabricated failure or a passing assertion
that the feature is absent.

Preserve the limitations of the source oracle too: a no-assertion smoke test
does not establish numerical correctness, and a legacy wrapper that ignores a
returned failure status does not establish that its operation succeeded.
Record source failures and unresolved language-specific observables separately
instead of weakening comparisons or counting a native-only diagnostic as a
completed Python port.

MATLAB tables nested in reference outputs, such as FieldTrip ``trialinfo``,
cross the test bridge as MATLAB-written MAT bytes and are restored to native
tables before the next call. This preserves variable classes, dimensions and
table properties; it does not replace a table with a lossy struct or omit its
metadata. The transport regression compares the real FieldTrip preprocessing
chain with direct native execution using the original epoched sample dataset.

Large outputs retain their complete arrays. When the aggregate output container
approaches MAT v7's 2 GB variable limit, the test bridge writes numerical leaves
to per-call sidecars and reassembles their original classes and dimensions
before deleting the temporary directory. The slow transport regression sends
more than 2 GiB through the bridge and back to MATLAB for exact comparison.
Large Python inputs use the same sidecars before SciPy's MAT5 writer reaches
its container or individual-matrix size limit. Buffered Fortran-order chunks
preserve complete values, classes and dimensions without another full-array
copy. Separate slow checks exercise both a nested aggregate and a single
matrix larger than 4 GiB against native MATLAB assertions.
This is test transport, not subject selection, downsampling or a production
dataset serializer.

A user-approved Python-only exception applies to MATLAB caller-workspace and
copy-count introspection in ``checkmmo`` and the nested helpers of ``checkmmo2``.
Actual construction, copying, writes, data-integrity checks and debug-output
assertions remain in scope. MATLAB retains the original count assertions.
Because ``checkmmo``'s source oracle consists entirely of count assertions, its
Python result records execution only, not count or scientific parity. The
audit reports these exceptions separately without removing source definitions
or treating unresolved diagnostic failures as passes.

Explicit MATLAB support paths
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

EEGPrep passes ``EEGPREP_MATLAB_OPTIONS`` to each new MATLAB Engine session.
An unset or blank value keeps the Engine defaults. For headless runs, set
``EEGPREP_MATLAB_OPTIONS=-nodisplay``. Both ``-nodisplay`` and ``-noFigureWindows``
disable tests that need a visible figure for ``getframe``.

Backend-neutral contracts run with ``--eeglab-backend=matlab`` and an explicit
``--eeglab-root``. The automatically assigned ``eeglab_contract`` marker selects
tests using the backend fixture, excluding ordinary direct-Python regressions
and transport-only harness checks. For a non-graphical, non-slow contract run:

.. code-block:: bash

    uv run --no-sync pytest tests --eeglab-backend=matlab \
      --eeglab-root=/absolute/path/to/eeglab_tests/eeglab \
      -m "eeglab_contract and not gui and not slow" --junitxml=contracts.xml

This is a selected run, not full acceptance: graphical and slow contracts are
not validated by this selection, and original prerequisite guards may return
without exercising their scientific branches. Report those limits separately
from pass counts.
The guarded statistical and legacy ERSP contracts record
``eeglab_source_body_entered`` in each JUnit test case's ``properties``; a
``False`` value means the original prerequisite/version guard returned before
the scientific body. The clustering contract separately records
``eeglab_optional_kmeans_branch_entered``, since its first clustering operation
still runs when the optional branch is unavailable. These properties do not
change the source guards, assertions, or pytest outcomes. A passing case with a
false guard property is not evidence that the guarded behavior was validated.

For the binary recording comparisons, check out
``sccn/neuroscanio`` at ``5915f10abac2db12f07876b9cf994371973f6c49`` and
``sccn/erpssimport`` at ``0d92fbf7fe8d28975bdb681514b82b1d729d00a3``
under the reference EEGLAB's ``plugins`` directory. Install Fileio or
FieldTrip-lite for the BDF helpers and Biosig for GDF. The reference setup
copies the private BDF readers to a temporary directory. If the ERPSS
decoder cannot run on your platform, setup builds it there with MATLAB's
C compiler. Configure the compiler with ``mex -setup C`` if needed.

Fetch the recordings with ``git lfs pull`` in the pinned ``eeglab_tests``
checkout. Install the Python ``biosig`` extra for the GDF comparisons.

For the full contract selection, omit the ``not gui`` and ``not slow`` filters.
MATLAB windows, progress dialogs, video rendering, full-recording ICA and
multi-subject bootstraps can run for substantially longer than the numerical
subset. Run deliberately on a machine where graphical interaction is allowed:

.. code-block:: bash

    uv run --no-sync pytest tests --eeglab-backend=matlab \
      --eeglab-root=/absolute/path/to/eeglab_tests/eeglab \
      -m eeglab_contract --junitxml=all-contracts.xml

For long or concurrent runs, supply a distinct ``--basetemp`` directory for
each run if generated datasets and model files must be retained. Pytest's
default temporary-directory retention can remove earlier runs while another
process is still using their evidence. Use a new directory: pytest clears an
existing ``--basetemp`` before running.

Known reference findings must stay visible in that report. In the pinned
suite, the three legacy ``erpimage`` leaves ``pass_general``, ``pass_many_args``
and ``pass_times`` return ``tc_notpassed`` on MATLAB R2026a: they compare a
numeric handle vector with modern cell outputs. Their original wrappers
discard the returned status. A green wrapper therefore does not validate
those predicates. The Python contracts retain the comparisons and fail;
the graphics transport only removes handles the source never compares.

The original ``statcond`` cases 9, 10, 13 and 14 also fail directly in native
MATLAB R2026a with their stored zero absolute/relative tolerances. Their
maximum p-value residuals are approximately ``6.07e-18``, ``2.78e-17``,
``7.81e-18`` and ``1.73e-17``; the direct fixture run passed 74 of 78 cases,
matching the hybrid failures. These are retained reference fixture/platform
discrepancies, not established EEGPrep defects. The original tolerances and
failing assertions remain unchanged. The Python backend now runs the same
fixtures. Cases 6 and 27 to 30 predate `sccn/eeglab#1098 <https://github.com/sccn/eeglab/pull/1098>`_,
so the Python backend puts the row effect first when comparing them until
the new recording tracked in `sccn/eeglab_tests#25 <https://github.com/sccn/eeglab_tests/issues/25>`_
is pinned. Cases 31-78 match, including the seeded resampling arrays. Every
fixture input is double. Cases 1, 2, and 7-14 are t-tests. On the Python
backend their statistic tolerance is ``n * eps``, where ``eps`` is float64
machine epsilon and ``n`` is the accumulation length: the case count of the
paired difference, or the sum of both case counts for an unpaired test,
because both samples enter the means and the pooled variance. On these
fixtures that tolerance is about ``2.2e-15`` to ``4.4e-15``. The two-tailed
p-value is ``2 * sf(|t|, df)``. Its relative condition number in ``t`` is
``|t| * 2 * pdf(|t|, df) / |p|``. The p-value tolerance is the statistic
tolerance times the maximum of that factor on the stored reference, one
bound for the whole array, about ``1e-13`` here. A per-element bound is
tighter than the last-bit ``tcdf`` difference on some elements whose ``t``
already matches. The statistic matches bit for bit in 9 of these 10 cases,
so the p-value bound covers ``tcdf`` implementation differences. Zero and
subnormal reference probabilities stay exact: they are left out of the
maximum, and a non-finite bound fails the comparison. Degrees of freedom
and the empty parametric surrogate stay exact. The stored fixture
tolerances remain zero, and the MATLAB backend still uses them. The worst
residuals inside this bound are a statistic relative error of ``8.8e-16``
and a p-value relative error of ``1.9e-14``.

The ANOVA cases (3-6 and 15-30) are parametric F tests. EEGLAB accumulates
those sums of squares in double (``anova1_cell.m`` returns the column effect
of ``anova2_cell.m``; ``anova1rm_cell.m`` lines 67-68 and 97-112;
``anova2_cell.m`` lines 87-106; ``anova2rm_cell.m`` lines 83-194) and evaluates
the tail in ``myfpval.m`` lines 11-19. The stored tolerances remain zero. On
the Python backend each sum of squares over the ``N`` observations of one
feature uses the same accumulation rule as the t-test, ``N * eps = 2 * N * u``
with ``u = 2^{-53}``. An F ratio adds the numerator and the denominator.
Repeated-measures brackets multiply each side by ``κ = Σ|term| / |sum|``,
applied per element, because ``anova1rm_cell.m`` and ``anova2rm_cell.m``
subtract those terms (the interaction residual has eight). The unpaired
factor is 1 because ``anova1_cell`` delegates to the two-pass ``anova2_cell``,
so that tolerance is ``4 * N * u``. The p-value limit is also per element.
Its derived part is the F tolerance times ``|F| * pdf(F; df1, df2)``. Its
measured part is ``C_beta * u * |p|`` with ``C_beta = 2048``, an allowance for
``betainc`` evaluation error between MATLAB and SciPy rather than an operation
count. That one constant covers the full tail down to ``p = 1e-300``: a
measured MATLAB sweep reaches 1966.5u and SciPy reaches about 70u. Zero and
subnormal reference probabilities stay exact. Degrees of
freedom and the empty parametric surrogate stay exact. The MATLAB backend
still uses the stored zero tolerance. F resampling arrays are float64 when
``arraycomp`` is on, because ``statcond.m`` lines 384 and 421 replace the
single preallocation at line 261 with the double ANOVA output, and float32
when ``arraycomp`` is off. ``concatdata.m`` stores surrogate draws as single
and ``ttest_cell`` keeps that class, so a t-test resampling array and its
confidence interval stay float32 for both ``arraycomp`` modes. A confidence
interval follows the surrogate class. Supplied stats and resampling arrays
keep the class they were given when ``naccu`` matches the supplied length.
A supplied statistic is accepted when its shape matches the resampling array
without the last axis after trailing length-1 dimensions are removed. A
transpose or a flattened column is rejected. p-values stay float64. Cases
31-78 are ``returnresamplingarray`` condition grids and stay float32. On
these fixtures the largest measured-to-limit ratio is about 0.030 for F and
about 0.16 for p.

Some graphical wrappers also discard failure statuses. The two ``gradplot``
center cases and two ``headmovie`` cases returned ``tc_notpassed`` in retained
native-backed runs, despite their wrapper-level pytest passes. The headmovie
failure is a nonscalar logical condition on the pinned R2026a runtime. These
recorded statuses are source-oracle limitations, not successful scientific
validation; do not change the original predicates to make the report green.

The original ``std_topoplot`` workflow requires ``.icatopo`` files generated
by the suite's earlier ``std_precomp`` workflow. A fresh source data checkout
does not contain them. Its independent port creates the real scalp cache in
a writable copy of the original STUDY, then reloads the original STUDY before
the unchanged four plotting calls. No synthetic cache or reference-tree write
is used.

The test session initializes the pinned EEGLAB checkout and
its already installed plugins without installing anything. Optional upstream
dependency files can live outside that checkout: pass their directory using
``--eeglab-support-path PATH``. The directory must exist. This option is
repeatable; each directory is added at the beginning of the session's MATLAB
path after EEGLAB plugin initialization, so the last directory takes precedence
over earlier support directories and installed plugins. Subdirectories are not
added recursively. The session quits its engine on teardown; it never calls
``savepath`` or changes the package runtime, reference source, or user options.

Two upstream packaging gaps encountered with the pinned suite have been
validated using source-exact files in an ignored local directory:

* JSONio bundled with ``bids-matlab-tools8.0``/``EEG-BIDS`` lacks an Apple
  Silicon MEX. Official JSONio commit
  ``e6c5b3ea16142e8e428aa254fc042dfad6011c30`` adds
  ``jsonread.mexmaca64`` (Git blob
  ``396b1d429c4887446c1c0a20b4e6f457942abe1b``). The bundled ``jsonread.c``
  has blob ``fa7902c4a5bbb74ddd02e76ed423a781602b33b6``, identical to the
  preceding official revision ``82d835d17348b0d060e8af881da308b897a627ff``.
  The Apple Silicon commit changes only that C file's header comment, not
  parser logic; ``jsmn.c`` and ``jsmn.h`` are unchanged. This binary is for
  native Apple Silicon MATLAB only.
* ``Fileio260210/private/ft_datatype_sens.m`` calls the absent
  ``ft_deleteopt``. That caller's blob
  ``c66bdfebf2528518981ef75dc257d5b15c9da403`` exactly matches official
  FieldTrip revision ``efdd7db8bf5623e580c8f12f81bb57b325662e29``.
  The matching revision's ``utilities/ft_deleteopt.m`` has blob
  ``2eebd35ca862eac7001bb3d01e49250501e849ff``. Use that original helper,
  not a replacement implementation. Its ``removefields`` dependency is
  already supplied by the installed FieldTrip utilities.

For that Apple Silicon setup, download the two pinned files explicitly from
their official repositories. From the main EEGPrep checkout (not a temporary
worktree), run:

.. code-block:: bash

    mkdir -p .notes/reference/matlab-test-dependencies
    curl --fail --location https://raw.githubusercontent.com/gllmflndn/JSONio/e6c5b3ea16142e8e428aa254fc042dfad6011c30/jsonread.mexmaca64 \
      --output .notes/reference/matlab-test-dependencies/jsonread.mexmaca64
    curl --fail --location https://raw.githubusercontent.com/fieldtrip/fieldtrip/efdd7db8bf5623e580c8f12f81bb57b325662e29/utilities/ft_deleteopt.m \
      --output .notes/reference/matlab-test-dependencies/ft_deleteopt.m
    git hash-object .notes/reference/matlab-test-dependencies/jsonread.mexmaca64
    git hash-object .notes/reference/matlab-test-dependencies/ft_deleteopt.m

Check that the two printed hashes match the blobs above before execution.
The legacy BIDS importer prepends its own ``JSONio`` folder during import,
and starting EEGLAB again also reorders plugin paths. For full BIDS/LIMO
workflows on Apple Silicon, install that same verified binary alongside
``jsonread.m`` in each active BIDS plugin's ``JSONio`` directory (both
``EEG-BIDS`` and ``bids-matlab-tools8.0`` if both are present). A symlink to
the verified support file is sufficient. This is an explicit local native
dependency installation, not a MATLAB-source correction; do not overwrite
source files or change the pinned revision. The standalone support path alone
is insufficient once the importer changes path precedence.

The STUDY-statistics and advanced source-reconstruction tutorials require the
full FieldTrip distribution. Fileio also bundles a partial FieldTrip whose
``ft_defaults`` can shadow the full plugin and look for ``statfun``/``preproc``
modules in the wrong directory. These two contracts temporarily prioritize
the full plugin owning ``ft_freqstatistics`` after EEGLAB startup, clear its
cached initialization and invoke its actual ``ft_defaults``. They restore the
previous path afterward; no scientific function or option is substituted.

Full LIMO validation also requires Parallel Computing Toolbox (the reference
calls ``gcp`` during cleanup) and Image Processing Toolbox for ``bwlabeln`` in
cluster analysis, or the reference's supported SPM alternative. A license
entitlement alone does not install either toolbox. Record installed versions
alongside the reference revisions; do not patch LIMO to ignore missing tools.

No downloads occur automatically in pytest. Run the non-GUI parser/BIDS
metadata smoke and the original Fileio contract with normal test selection:

.. code-block:: bash

    uv run --no-sync pytest \
      tests/test_eeglab_hybrid.py::test_matlab_bids_metadata_loaders \
      tests/test_sample_data_pop_functions.py::test_upstream_pop_fileio_original_sample_options \
      --eeglab-backend=matlab \
      --eeglab-root=/absolute/path/to/eeglab_tests/eeglab \
      --eeglab-suite-root=/absolute/path/to/eeglab_tests \
      --eeglab-support-path=/absolute/path/to/eegprep/.notes/reference/matlab-test-dependencies

The metadata smoke calls the actual JSONio parser and original BIDS loaders on
``ds002718`` metadata. The Fileio source contract only requires its three
original calls to complete; it does not establish numerical or channel-location
correctness, and existing import warnings remain visible. These checks do not
validate LIMO preprocessing, bootstraps, or GUI workflows.

Tutorial-wrapper provenance
~~~~~~~~~~~~~~~~~~~~~~~~~~~

The tutorial-wrapper ports additionally pin
``sccn/eeglab-tutorial-scripts`` commit
``58bf12dd53e894dd3ee1285946563cd94999db16``. The four tutorial references
``plot_study_erp``, ``source_reconstruction_advanced``,
``source_reconstruction_eeg``, and ``time_freq_all_elec`` are MATLAB Live
Scripts (``.mlx``) in that commit; they are not missing source files. MATLAB
can execute them, while Octave cannot execute the Live Script format.

The ten active wrapper contracts in ``tests/test_tutorial_eeglab_tests.py``
retain the original scripts' executable operation sequences, arguments, and
full inputs: the continuous and ICA-epoched sample recordings, five-subject N400 study,
and P300 BIDS tree (with the original subjects 1--2 selection). Workflows that
write datasets, measure caches, spline files, or videos use isolated working
directories and complete copies of the source input trees when needed. The
original FieldTrip, DIPFIT, PICARD, and ICLabel dependencies remain required;
missing Python capabilities are not converted into successful skips or
expected failures. Python owns the workflow sequence, with small test-only
boundaries for native caller workspaces, function handles, and video objects.

All ten active tutorials start the EEGLAB GUI or create figures and are
marked ``gui``. They require explicit graphical validation; ordinary
generated-data regression results do not validate these source contracts.
Future Python video-export runs also require ``ffmpeg`` for the equivalent
30-fps MPEG-4 or uncompressed AVI writer.

``tutorial2_wrapperTest.test_bids_process_face_experiment`` is inactive because
its entire wrapper body is commented out. It carries no source provenance and
is not represented by a no-op passing test. The existing face-recognition and
other generated-data workflows remain supplemental Python regressions, without
claims that their synthetic recordings are the original source inputs.

The original ``event_processing_study`` script leaves ``EEG`` unchanged after
editing and reloading ``ALLEEG``. On the pinned reference, its final
``eeglab redraw`` therefore opens ``pop_newset``'s dataset-change dialog.
The source specifies no answer. A manual run that selects Cancel exercises
that cancellation path but does not prove an unattended workflow or assert
the resulting STUDY contents. Do not silently overwrite a dataset, synchronize
the variables, or invent a dialog response inside the port.
The test-only redraw boundary returns the actual post-dialog workspace or
session state so subsequent source operations use the user's real choice.
This state transport does not select an answer or add a Cancel-only scientific
expectation. Interactive acceptance remains a separate required check.

The source also includes a manual follow-up at
``tutorial_scripts/event_processing_study.m:39-41``: open
``STUDY > Select/Edit study design(s)``, press the lower ``New`` button under
``Edit the independent variables for this design``, and check that ``rt`` is
available in ``Add variable``. The Python wrapper currently stops at redraw;
its passing result does not include this follow-up. A generated-data
``std_makedesign`` test is not a substitute for the original menu workflow.
Native manual validation on September 29, 2026 observed ``rt`` selectable as
a continuous variable after explicitly canceling the stale-EEG overwrite.
The retained dataset has 157 events with 75 numeric ``rt`` values and 82 empty
fields; the 80 STUDY trial records contain the same 75 numeric values and
five empty fields. The workspace was unchanged by opening and closing the
design dialogs, and no additional design was saved. EEGPrep's
``pop_studydesign`` dialog now runs the visible EEGLAB controls: subject
selection, design New/Rename/Delete, variable New/Edit/Delete, List factors,
resave, Help, OK, and Cancel. New opens Add variable, lists a continuous
trial factor such as ``rt``, and on OK writes ``STUDY.design`` and rebuilds
``trialinfo`` when that factor is not already available. Canceling still
leaves the workspace unchanged. Paired-statistics checkboxes are commented
out of the current EEGLAB dialog, so EEGPrep does not show them; pairing is
stored by ``std_makedesign``. GitHub Actions replays the dialog command
history in EEGLAB and compares ``STUDY.design`` for New, Rename, Delete, a
combined categorical value, a continuous variable, and an empty design.
The September 29 observation remains the
manual MATLAB acceptance record for the original dialog. The Python tutorial
wrapper still stops at redraw, so a passing wrapper does not exercise this
follow-up.
Keep this original manual instruction as a separate manual acceptance case.
Automating it with a new cross-backend GUI driver is not required to preserve
the original test, and its manual result must not be added to automated pass
counts. The Python test's fixture closes the window during teardown, so perform
the check while paused immediately after ``_tutorial_redraw`` returns, before
allowing teardown to proceed.

The movie tutorial requires visible MATLAB figures for native frame capture.
On R2026a, the original 2-D section produces inconsistent frame dimensions
under the harness's hidden-figure default, but completes with 91 equal-sized
frames using the original visible default. Its port temporarily enables
visible figures for this capture workflow and restores the previous setting;
it does not resize frames, change plotting options or patch the source.
Native tutorial figure creation also finishes pending GUI activation and
restores the created figure as MATLAB's current target before the next Engine
call. Otherwise R2026a can reactivate an older docked figure between calls,
causing later plots to reuse its colorbar axes. This test-only boundary keeps
the source's figure selection without changing docking or plotting options.

LIMO reference tests
~~~~~~~~~~~~~~~~~~~~

``test_reference_limo_preprocessing_and_statistics`` and
``test_reference_limo_integration`` in ``tests.test_limo_eeglab_tests`` replay
``limo_preproc_stats_hw.m``, ``limo_test_integration.m`` and
``limo_test_second_level.m`` call by call, with all 18 subjects of
``ds002718`` and the original options and bootstrap counts. Completion of
every call is the oracle, as in the MATLAB scripts. Like those scripts since
suite pull request 13, the ports:

* write every product to a new folder next to the copied dataset, never into
  it, and refuse a folder that exists;
* seed MATLAB's generator with ``rng(0)`` and restore it afterwards;
* pass ``'verbose','noGUI'`` to ``pop_limo``;
* pass ``STUDY`` to ``limo_batch`` where the script does, and keep the one
  three-argument call that tests LIMO's own lookup;
* build every text list from the file references that ``pop_limo`` and
  ``limo_batch`` return (``_limo_test_lists`` mirrors ``limo_test_lists.m``)
  and read channel locations from ``STUDY.limo.chanloc``.

The suite sources are used unchanged. The earlier path and workspace
corrections for these two scripts were removed because the suite now resolves
the same paths itself.

``test_limo_ported_sources_match_the_pinned_suite`` compares the five ported
suite files with ``LIMO_SOURCE_SHA256``. It runs in the EEGLAB reference
workflow, which skips the two heavy tests. When a new suite pin changes one of
these files it fails: read the upstream change, update the ports, rerun the
heavy tests, then update the hashes.

The heavy tests run by hand, on the MATLAB backend only. On the Python backend
both are expected failures (``LIMO_PYTHON_WAITING``): EEGPrep has no ``limo_*``
functions, and work on LIMO in Python is delayed by a decision of December 16,
2026 (issue 1130). The tests are kept for the day that work resumes.

.. code-block:: bash

    uv run --no-sync pytest \
      tests/test_limo_eeglab_tests.py::test_reference_limo_preprocessing_and_statistics \
      tests/test_limo_eeglab_tests.py::test_reference_limo_integration \
      --run-heavy-reference --timeout=0 \
      --eeglab-backend=matlab \
      --eeglab-root=/absolute/path/to/reference/eeglab \
      --eeglab-suite-root=/absolute/path/to/eeglab_tests

The reference EEGLAB needs the EEG-BIDS, ICLabel, clean_rawdata, dipfit and
firfilt plugins, Fieldtrip-lite (without ``ft_prepare_neighbours``,
``std_limo`` leaves ``STUDY.limo.chanloc`` empty and every second-level call
fails), and LIMO at or after commit ``0b312a7c`` (limo_tools pull request 239)
in ``plugins/limo_tools``. Older LIMO revisions overwrite a
supplied ``STUDY`` from the base workspace, guess list file names and ask for
an extra file in ``limo_add_plots``; the ports no longer work around that.
The eight LIMO 4.1.2 corrections once recorded in
``tests/matlab/limo_isolated_reference_fixes.patch`` are part of LIMO at this
revision, each in LIMO's own form, so that record was removed.

LIMO's ``limo_tfce_handling`` reads the file type from the whole path, so an
output path that contains ``con`` sends the regression and ANOVA files down the
contrast branch and four second-level sections fail. Choose ``--basetemp``
accordingly. ``--timeout=0`` lifts the 300 second limit of ``pyproject.toml``.
Each test copies ``ds002718`` (3.9 GB) and writes 10 to 16 GB of products next
to the copy, so give ``--basetemp`` a disk with room for them. The test
transport cannot carry memory mapped data: run with EEGLAB's default options
(``option_memmapdata = 0``), as the reference workflow does.

Recorded run of December 16, 2026, on macOS (Apple silicon, 18 cores) with
MATLAB R2025b Update 2, EEGLAB ``f958b876``, eeglab_tests ``0cd5ed4e``, LIMO
``82314d71`` unpatched (the head of its default branch ``v4.2.1``),
Fieldtrip-lite 20250523 and default EEGLAB options, one test at a time:
``test_reference_limo_preprocessing_and_statistics`` passed in 2494.68 seconds
(41 min 34 s) and ``test_reference_limo_integration`` passed, all nine
sections, in 1059.04 seconds (17 min 39 s). Completion is the only oracle, so
this run shows that every call still works, not that the numbers are unchanged.
``test_reference_limo_irls_validation`` was not rerun (see below for its last
recorded run).

Standalone IRLS source correction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The standalone IRLS contract translates ``limo_zIRLS_validation_4_Arno.m``
and its full ``limo_test_glmboot`` helper into Python-owned workflows and
bootstrap-analysis loops. It retains all subjects, cleaning/PICARD/ICLabel/ASR,
ERP/spectrum/ERSP/ITC precomputation, 2,500 null bootstraps per subject, the
1,000-test/1,500-null split, 300-step convergence analysis, six result fields,
``results.mat`` and native ``.fig`` exports. Collection and ordinary helper
tests do not establish live validation of this full workflow.

The approved corrections are retained separately in
``tests/matlab/limo_zIRLS_validation_4_Arno.source-corrections.patch``. It assigns the
otherwise undefined ``chanlocs`` variable to
``fullfile(STUDY.filepath, 'derivatives', 'limo_gp_level_chanlocs.mat')``,
which the reference ``std_limo`` generates. It does not invent adjacency data.
It also captures ``pop_limo``'s third output, loads each model from
``LIMOfiles.mat{s}``, and derives its ``H0`` directory from that returned path.
This uses the generated model paths without duplicating version-dependent
directory names. Scientific options, subjects and bootstrap counts are unchanged.
The third approved correction changes only the validation helper's discovery
pattern from ``H0_*.mat`` to ``*H0.mat``, matching LIMO 4.1.2's generated
``sub-*_desc-Condition_effect_1H0.mat`` files. Existing ``Betas``, ``tfce`` and
``R2`` exclusions, variable selection and statistical calculations are unchanged.
``prepare_irls_source_overlay`` in ``tests.eeglab_tests.limo_irls`` verifies
the original script/helper hashes and applies the patch only to a scratch
copy. Its regression reverses all approved edits to recover both pinned files
byte-for-byte. A corrected native run needs a writable ``ds002718`` copy beside the
returned ``unittesting_limo`` directory. The Python contract never executes
the complete native test script or its helper.

Other source behavior remains unchanged. On September 30, 2026, the user
stopped exhaustive IRLS execution and accepted an explicitly incomplete
execution result for this test-porting deliverable. The full 18-subject,
2,500-bootstrap test remains intact; it was not replaced with a smaller test.

The retained-model tail ran for 48,428.80 seconds before the requested
interruption. Channels 1--23 of the first subject completed their bootstrap
loops; channel 24 was interrupted. This is partial execution evidence, not
23 independently validated channel results or a passed IRLS workflow. No
subject completed the full bootstrap stage, no H0 checkpoint was saved, and
the subsequent error-rate analysis, confidence intervals, final six result
fields, ``results.mat`` and figure exports were not validated by this run.
The JUnit result records one ``InterruptedError`` failure, not a scientific
assertion failure. The manifest records ``failed-or-interrupted``, no completed
subjects and unchanged retained inputs; six native computation source hashes
were also verified unchanged. The log, manifest and JUnit XML are retained
under ``.notes/irls-retained-full.XFjjLX`` in the validation workspace.

All owned runner, MATLAB and worker processes exited, and the scheduled
monitor was removed. Full IRLS execution remains an acknowledged validation
gap, not a requirement to rerun during this closeout. Source-test fidelity,
classified execution evidence and this approved execution exception must not
be summarized as an all-tests-passed result or proof of EEGPrep capability.
Missing Python LIMO primitives remain visible failures, not replacement
algorithms. ``savefig`` writes MATLAB ``.fig`` files for the IRLS
``saveas(..., 'fig')`` export; that full workflow is still not a completed run.

Test Discovery
--------------

Tests are located in the ``tests/`` directory. Run all tests:

.. code-block:: bash

    uv run pytest tests

Run specific test file:

.. code-block:: bash

    uv run pytest tests/test_clean_artifacts.py

Run specific test function:

.. code-block:: bash

    uv run pytest tests/test_clean_artifacts.py::TestClassName::test_method_name

Run a marker subset:

.. code-block:: bash

    uv run pytest -m "not slow"

Markers include ``slow``, ``matlab``, ``octave``, ``gui``, ``visual``, and
``parity``. Legacy ``unittest`` tests are categorized during collection in
``tests/conftest.py`` so marker expressions work without rewriting the tests.

Continuous Integration
----------------------

The Tests workflow runs these checks for pull requests into ``develop``
or ``master`` from an ``agent/`` branch in this repository:

* Pre-commit, Ruff and ty, the base install and the EEGLAB Python backend
* Python 3.12 on Ubuntu with MATLAB and Python 3.12 on Windows

Other pull requests, including forks, also run the long checks. These cover
Python 3.13 on Ubuntu, Python 3.12 on macOS and Pyodide.
Pushes to ``develop`` and ``master`` and the nightly run on ``develop``
at 09:17 UTC run both sets except pre-commit.

To run the long checks and lint on a branch, use
``gh workflow run test.yml --ref <branch>``. The separate EEGLAB reference
workflow runs on request with up to three shards at once.

The AMICA comparison runs separately on macOS. It compares pAMICA with
AMICA on pull requests and pushes to ``develop`` or ``master`` that change
paths listed in ``.github/workflows/amica-comparison.yml``.

Tests, documentation, EEGLAB reference, AMICA comparison, lean wheel and
synced release dry runs start with a **CI turn** job. For agent branches
in this repository, it uses the ``agent-ci`` environment. Before adding a
reviewer, include ``amica-comparison.yml`` in the orchestrator's ``[ci]``
workflows list so it can release the comparison. Once protection is enabled,
the orchestrator releases checks for at most two agent pull requests at
a time. Without that protection the gate passes immediately. Forks and
other branches bypass the queue.

Fonts for the GUI geometry tests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The GUI tests build each dialog with Qt's offscreen platform and assert its
geometry in pixels: row heights, column edges, and dialog sizes. Those numbers
depend on the font Qt measures the text with. On Windows the offscreen platform
reads fonts only from the folder named by ``QT_QPA_FONTDIR`` (or Qt's own
``lib/fonts``), never from ``C:\Windows\Fonts``. With no folder, Qt draws its
fallback box glyphs and reports a font size of 0, so a geometry test measures a
layout that no Windows user sees (issue 863).

The Windows job of ``.github/workflows/test.yml`` therefore copies the four
Segoe UI files to a temporary folder and sets ``QT_QPA_FONTDIR`` to it. The
copy is needed because offscreen Qt asks for a family named "Sans Serif", which
Windows does not have, and then takes the first family of the folder: Arial
when the folder is the whole ``C:\Windows\Fonts``. With only Segoe UI in the
folder, dialogs resolve to Segoe UI at 16 pixels, the size the dialog style
sheet sets on every system.
``test_windows_ci_measures_dialogs_with_segoe_ui`` in
``tests/test_guifunc_primitives.py`` runs only on that job and fails if this
stops being true. Width assertions that are guarded by
``QFontInfo(font).pixelSize() > 0`` run on the job as well.

Two limits remain. The offscreen platform offers only the Fusion style, so
control sizes still differ from the native Windows 11 style. The tests of
``tests/test_gui_geometry.py`` that compare with MATLAB positions stay skipped
on Windows, because those references were measured on Linux.

To measure dialogs the same way on a Windows machine, run this in PowerShell
from the repository root. ``GITHUB_ACTIONS`` is set because the font test is
skipped without it.

.. code-block:: powershell

    $fonts = Join-Path $env:TEMP "eegprep-fonts"
    New-Item -ItemType Directory -Force $fonts | Out-Null
    $names = "segoeui.ttf", "segoeuib.ttf", "segoeuii.ttf", "segoeuiz.ttf"
    $names | ForEach-Object { Copy-Item "C:\Windows\Fonts\$_" $fonts }
    $env:QT_QPA_PLATFORM = "offscreen"
    $env:QT_QPA_FONTDIR = $fonts
    $env:GITHUB_ACTIONS = "true"
    uv run pytest tests/test_guifunc_primitives.py tests/test_gui_geometry.py

Set ``QT_QPA_FONTDIR`` to ``C:\Windows\Fonts`` instead to see the Arial
fallback: the font test then fails with ``('Arial', 16)``.

Nightly differential fuzzing
----------------------------

``.github/workflows/fuzz-nightly.yml`` compares EEGPrep with EEGLAB on
generated EEG inputs. EEGLAB, reached through the matlab-batch shim, is the
oracle. The job runs at 10:23 UTC on MATLAB R2024b and can be started
manually with ``workflow_dispatch``. The bridge restores ``EEG.data`` from a
float64 MAT variable after ``pop_loadset`` and checks that MATLAB saw the
same shape, dtype, NaN, +Inf, -Inf, and values before any numeric comparison.
For empty results, the bridge keeps the dimensions MATLAB held in memory,
even when a two-file save records a different shape in the dataset header.
An identity transfer of values float32 cannot represent runs before the
other sanity cases. If that check fails, the job fails and does not open an
issue. A MATLAB exception, and a cleaning wrapper that returns its input
unchanged, are oracle failures. The known EEGLAB ASR defects (a zero
fit width on the reference that was actually selected, and ``sort(wz)``
across time on one channel) are not filed. Samples below the oracle RMS,
including an all-zero channel, are not filed when the difference stays
inside the tolerance below. Other mismatches are shrunk on
the failure mechanism, saved under the ``fuzz-repros`` artifact with the
oracle identifier and stack, and filed (at most three new issues a night)
with the labels ``fuzz`` and ``fuzz-unconfirmed``. Repeated findings group
by diagnosed cause. NaN, +Inf, and -Inf are compared as separate masks.

The nightly targets are ``pop_eegfiltnew``, ``pop_reref``, ``pop_resample``,
``clean_asr``, ``pop_clean_rawdata``, ``eeg_eegrej``, ``pop_select``,
``pop_epoch``, ``pop_rmbase``, ``clean_windows``, ``clean_channels``,
``clean_flatlines``, and a ``pipeline`` chain. The original five targets
compare data only. The event-aware targets also compare events in returned
order (type, latency, duration, epoch, urevent), channel labels, ``nbchan``,
``pnts``, ``trials``, ``xmin``, ``xmax``, ``clean_channel_mask``,
``clean_sample_mask``, and extra outputs such as ``pop_epoch`` indices. A
missing event duration is not treated as zero. A NaN event field matches a
NaN on the other side. The pipeline runs a realistic
sequence (filter or ``clean_rawdata``, re-reference, epoch or select,
baseline) and compares after every step. The first mismatch names that step.

About 70% of the new draws use parameter values from EEGLAB defaults, the
EEGPrep dialogs, ``bids_preproc``, and the tutorial / ds003061 stage
settings. The rest walk edge cases. Crops come from the committed tutorial
recordings and, when those trees are present, from the ds003061 and ds003194
files the parity tests already load (``EEGPREP_EEGLAB_SUITE_ROOT`` and
``EEGPREP_OPENNEURO_ROOT``). The event-aware strategies draw those external
recordings along with the tutorial sets. A pipeline crop is 30 seconds, or
the whole prefix when the recording is shorter, so ``clean_rawdata`` sees a
real window. Each pipeline step is compared on the same input; the next step
starts from the oracle EEG. A known-divergence predicate runs after that
comparison and does not file the step: continuous ``pop_rmbase`` with a
boundary and a baseline that starts after sample 1, and only when the two
outputs actually differ. The chain then continues from the oracle EEG. That
difference is listed under "Known Differences from EEGLAB". ``pop_rmbase``
is also a match when EEGLAB took the ``mean()`` branch (epoched data, no
events, or a non-text first event) and the oracle matches that mean of the
baseline. One baseline NaN then fills the channel on the MATLAB side. The
next step starts from the Python EEG. Explicit
``pop_reref`` is the same kind of match, including inside the pipeline,
when EEGLAB's reference matrix spreads a NaN through ``0*NaN`` and
EEGPrep's subtraction keeps that NaN on its channel. A 12 by 36 crop at
64 Hz that keeps both reference channels, with one channel flat and a
4-sample NaN on a different non-reference channel, is that match: 4 NaNs
against 48, a 44-sample mask gap. The flat channel does not create it.
``test_keepref_on_two_reference_nan_spread_is_not_filed`` locks that draw.
Finite samples still have to match the subtraction and the matrix product.
The next pipeline step then starts from that subtraction, so later steps
are not compared on the NaN-filled matrix product. ``eeg_eegrej`` with a
stored ``trials`` of 0 is a match when the data agree and MATLAB's events
are exactly the Python events whose latency is at most 1. It is also a
match when the events agree and the only metadata gap is ``trials`` 1
against that stored 0. Rejecting every sample leaves ``EEG.data`` empty,
and ``eeg_checkset.m`` lines 792-827 skip the ``size(data,3)`` correction
in that case, so the stored 0 remains. A missing
``trials`` value does not count. The next pipeline step then starts from
the Python EEG. An edge draw sets that stored 0 on about half of the
non-user ``eeg_eegrej`` cases. ``pop_select`` with ``sorttrial='off'`` and a repeated trial is a
match when EEGPrep kept the first copy and EEGLAB's ``unique_bc`` kept the
last (``pop_select.m`` lines 282-286); the next step starts from the
first-copy dataset. An epoched ``pop_select`` ``notime`` that misses both
epoch edges, and a ``pop_epoch`` ``eventindices`` past the last event, are
the same failure on both sides. ``pop_epoch`` checks ``eventindices``
against ``1..len(EEG.event)`` before it filters by type. ``pop_epoch.m``
first keeps the indices of matching events (lines 274-283). When there is a
type filter and every index is past the end, EEGLAB reports an empty epoch
range, and the harness counts that as the same failure. If any index is
valid, EEGLAB may still return epochs, so the mismatch is reported. Numeric event types compare as numbers,
so ``np.int64(65)`` matches the double ``65.0``. Text types stay exact.
Both sides
raising on a ``clean_windows`` input whose fit width rounds to 1 or less is
a match. The MATLAB copy replaces ``None`` ``chaninfo`` fields, including
``plotrad`` and ``shrink``, with ``[]`` before ``savemat``.

Channel selections in fuzz cases use EEGLAB's one-based indices. The
Python ``pop_select`` adapter subtracts 1 from numeric ``channel``,
``nochannel``, and ``rmchannel`` values; labels and trial numbers are
unchanged. Duplicate-channel draws use the cropped channel count.
`Finding #543 <https://github.com/sccn/eegprep/issues/543>`_ used the
original count of 32 on a 26-channel crop and omitted that conversion.
Both implementations rejected the saved selection. The harness now matches
their channel-index range errors by semantic markers while preserving
EEGPrep's corrective error message.

Per-function absolute and relative tolerances live in
``tests/fuzz/tolerances.toml``. They are changed only by reviewed human pull
requests. A finite sample matches when
``abs(python - oracle) <= abs + rel * max(abs(oracle), scale)``.
``scale`` is the RMS of the finite oracle array being compared, and ``rel``
stays the configured value. Samples with ``abs(oracle)`` below that RMS are
judged against ``rel * scale`` instead of ``rel * abs(oracle)``. Float64
roundoff in channel-mixing operations scales with the recording, not with
the individual sample, and a per-sample relative error is undefined near
zero crossings and on flat channels. With ``rel`` of 1e-6 the allowance is
still about 1e-6 of the signal scale, far below any real processing
divergence. Whole-array RMS is used because a flat channel's own RMS is
near zero and would reproduce
`#652 <https://github.com/sccn/eegprep/issues/652>`_.
Samples at or above the RMS stay limited by ``rel * abs(oracle)``. An
all-zero oracle has scale 0 and is gated by ``abs`` alone. The reported
maximum relative error uses the same denominator. ``tests/eeglab_tests``,
``eeg_compare``, and the parity harness do not call this comparison.
Sections for the event-aware
targets are proposals until that review. CI stays on MATLAB R2024b. Replay
against a MATLAB session that is
already serving ``tests/matlab/eegprep_batch_engine_serve.m``:

.. code-block:: bash

    export EEGPREP_MATLAB_BATCH_DIR=/tmp/eegprep-matlab-batch
    export EEGPREP_EEGLAB_ROOT=src/eegprep/eeglab
    uv run python -m tests.fuzz run --output fuzz-out --examples 4

Without MATLAB, the fake oracle checks the harness itself:

.. code-block:: bash

    uv run python -m tests.fuzz run --oracle fake --fake-mode match --examples 2 --output fuzz-out

Replay a saved failure after downloading the artifact:

.. code-block:: bash

    uv run python -m tests.fuzz reproduce fuzz-out/repros/pop_reref-numeric-1e-3.json

The JSON records the seed, the parameters, and a hash of the input crop from
``sample_data/eeglab_data.set``. The same directory stores that crop as
``<stem>.npy``. When both sides returned arrays, it also stores the compared
outputs as ``<stem>.python.npy`` and ``<stem>.oracle.npy``, and the JSON
names those files. Replay reruns both sides from the spec. The saved arrays
are the outputs from the run that wrote the repro, so a numeric gap can be
inspected without another MATLAB session. To turn that file into a regression test,
copy it into the tree and assert the two sides agree. Skip the test when
MATLAB is not configured:

.. code-block:: python

    import os

    import pytest

    from tests.fuzz.harness import run_repro

    @pytest.mark.matlab
    def test_pop_reref_fuzz_repro():
        if os.getenv("EEGPREP_SKIP_MATLAB") == "1":
            pytest.skip("MATLAB not available")
        outcome = run_repro("tests/fuzz/repros/pop_reref-numeric-1e-3.json")
        assert not outcome.diverged

Baseline summation-order roundoff (#542)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

`Finding #542 <https://github.com/sccn/eegprep/issues/542>`_ was settled as
platform-specific baseline-mean summation roundoff in the
`MATLAB capture and acceptance decision
<https://github.com/sccn/eegprep/issues/542#issuecomment-6700428397>`_.
EEGPrep keeps its existing ``rmbase`` and ``pop_rmbase`` reductions;
the fuzz harness accepts only tightly bounded numeric differences for this
target. The stored ``pop_rmbase`` absolute and relative tolerances remain
zero, and other targets retain their existing comparisons.

On jamming's MATLAB R2025b Update 1 / MKL 2024.1 / AVX2 CNR build,
EEGLAB ``d0963be9d81acc5b66e84f8d3d7c89e3ce127cc4``
``pop_rmbase.m:201-203`` computes and subtracts per-channel means.
The oracle-advanced input was bit-identical on both sides, with shape
``(30, 192, 13)`` and baseline samples 1–65 (−500 through 0 ms).
The first mean was ``-7.421567849802465`` in Python and
``-7.421567849802467`` in MATLAB, a 2-ULP gap. Substituting MATLAB's
means made all 74,880 corrected samples bit-identical.

The observed MATLAB reduction was sequential below 44 samples and used four
interleaved accumulators from 44 samples onward. That rule reproduced all
390 captured means and 16,560 probe means across 276 lengths and 1/2/4/8
threads. It is not a portable reduction contract, so EEGPrep does not copy
this implementation detail. The capture reproduced maximum absolute error
``7.105427357601002e-15`` at finite index 3821. Maximum relative error was
``9.479199342225629e-12`` versus the nightly report's
``4.739599671157742e-12``; the nightly intermediate input was not saved.

After the ordinary comparison reports a numeric difference, the shared
success comparator uses ``_rmbase_roundoff_is_known`` for ``pop_rmbase``
only. Let ``M`` be the larger finite absolute output magnitude across both
sides, with a floor of 1. The classifier accepts when
``max_abs <= 4 * np.finfo(np.float64).eps * M``. The captured gap was
less than ``eps * M``; a factor of four allows a few rounding steps without
a fixed absolute allowance. On the capture, ``M = 65.51950259320964``
and the bound is ``5.819300827277519e-14``.

Both calls must succeed, shapes and finite masks must match, and non-finite
values must agree (including NaN placement and infinity signs).
Sampling rate, events, metadata, and any selected mask/extra comparisons
still run. Accepted results retain their measured errors and identify
platform-specific baseline-mean roundoff with ``#542`` in the detail.
Standalone and pipeline comparisons share this rule; pipelines continue
from the oracle EEG as usual.

``test_rmbase_542_roundoff_acceptance`` accepts the captured-size gap and
rejects ``1e-12`` on the same fixture in both paths. Bound tests cover
below, exactly at, and above the threshold at multiple magnitudes, and
verify that other targets still report the difference. Additional checks
preserve structural, non-finite, metadata, event, sampling-rate, and
exception findings. The existing
``test_rmbase_542_double_mean_and_inclusive_baseline`` continues to check
exact means, inclusive endpoints, float32/float64 output, and channel
selection without changing the processing implementation.

Full-Pipeline Parity Harness
----------------------------

The ``tests/`` suite covers parity function by function. End-to-end parity — does
a complete preprocessing pipeline in EEGPrep reproduce EEGLAB numerically, step
by step, on real data? — lives in a **separate repository**:
`sccn/eegprep_parity_test <https://github.com/sccn/eegprep_parity_test>`_.

It runs the same seven-step pipeline twice, once in EEGPrep and once in
MATLAB/EEGLAB through the ``eeglabcompat`` MATLAB Engine bridge, then reports the
per-step difference for every subject:

1. Import (BIDS to EEG, select EEG channels)
2. Average re-reference
3. ``clean_rawdata`` (ASR)
4. Picard ICA (identity init, deterministic)
5. ICLabel and component removal
6. Spherical-spline interpolation
7. Epoch and baseline

For each step it records ``max_abs_diff`` and ``rms_diff`` in microvolts on the
common channels and minimum length, plus ICA decomposition parity (AMARI
distance, component correlation) and ICLabel rejection counts. Reference
summaries are committed in the harness so a run can be checked against a known
good result with its ``verify.py``.

Why it is not part of ``tests/``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

- **Data size.** The input is a 13-subject, 64-channel BIDS P300 dataset of about
  790 MB, tracked with Git LFS. That is far too large to vendor into this
  repository.
- **Runtime.** A full run over all subjects and steps takes roughly 45 to 60
  minutes.
- **MATLAB requirement.** The oracle side needs a licensed MATLAB plus the MATLAB
  Engine for Python, with the interpreter architecture matching MATLAB's, and an
  EEGLAB checkout pointed to by ``EEGPREP_EEGLAB_ROOT``.

Folding a reduced version into ``tests/`` — one subject, a few steps, behind the
existing ``matlab`` and ``slow`` markers — would be a worthwhile future
improvement. It is not wired up today.

Bit-level agreement also depends on the NumPy and MATLAB stacks sharing a BLAS
accumulation order, so results are reproducible per platform pair rather than
universally. The harness documents the validated combinations.

Python stack of the run
~~~~~~~~~~~~~~~~~~~~~~~

The 12-recording reference results for Apple silicon and MATLAB R2025b were
validated in a separate harness environment with Python 3.12, NumPy 2.5.5,
SciPy 1.18.1 and python-picard 0.8.3. If one recording first fails at ICA,
check these versions before looking for a regression in EEGPrep.

.. code-block:: bash

    python -c "import numpy, scipy, picard; print(numpy.__version__, scipy.__version__, picard.__version__)"

In the EEGPrep checkout, ``uv sync`` applies the ``constraint-dependencies``
in ``pyproject.toml`` (NumPy < 2.3 and SciPy < 1.17). We compared this
environment (NumPy 2.2.6, SciPy 1.16.3 and python-picard 0.8.2) with the
harness environment on ``sub-013``. The first difference appeared in
``clean_drifts`` (maximum absolute difference of 1.28 × 10⁻¹⁰ µV in double
precision). Both runs kept the same channels and samples. After saving in
single precision, 94 of 9,875,100 values differed between the two Python
environments. The largest difference was 9.54 × 10⁻⁷ µV. Of the 94 values,
89 differed by one single precision step.

Compared with MATLAB at step 3, the harness environment differed in 122
values and the checkout environment in 96. Despite the smaller count, the
checkout environment had a larger relative ICA error against MATLAB
(0.47 versus 1.93 × 10⁻⁵). When we swapped the cleaned inputs, both
environments passed the ICA check with the harness input and
failed with the checkout input. In the checkout environment, the maximum
difference from MATLAB at steps 5 to 7 reached 1.23 µV. The other 11
recordings passed.

Running it
~~~~~~~~~~

Run ``uv pip install`` from the harness directory **outside the EEGPrep
checkout** so that uv does not apply EEGPrep's development constraints.

.. code-block:: bash

    git clone https://github.com/sccn/eegprep_parity_test
    cd eegprep_parity_test
    uv venv --python 3.12 .venv && source .venv/bin/activate
    uv pip install -r requirements.txt numpy==2.5.5 scipy==1.18.1 python-picard==0.8.3
    uv pip install "$MATLABROOT/extern/engines/python"
    export EEGPREP_EEGLAB_ROOT=/path/to/eeglab

    python run_parity.py                 # all subjects, all steps
    python verify.py summary_new.md expected_results/summary_arm_R2025b.md

To rerun part of the test, name a recording and its steps. This rebuilds
``summary_new.md`` with only those steps for that recording, and ``verify.py``
then fails on the missing ones. Run the check only after all steps of every
recording have run.

.. code-block:: bash

    python run_parity.py sub-005 --steps 1 2 3

Point the harness at the EEGPrep you want to test by installing it into that
environment, for example ``uv pip install -e /path/to/eegprep`` for a working tree.
See the harness's own ``README.md`` and ``docs/SETUP.md`` for the validated
platform combinations and the required EEGLAB patches.

EEG And Session Contracts
=========================

The EEG dictionary, session-selection, and history contracts that feature code
must honor are documented for users and extension authors in
:ref:`contracts`.

EEGLAB Core Parity Matrix
=========================

The Phase 1 core parity epic uses a committed machine-readable matrix at
``docs/parity/eeglab_core_parity_matrix.json``. The matrix classifies the
EEGLAB public and semi-public functions in the scope categories recorded in
its metadata and source issue. It is a work contract for later phase agents,
not package runtime data.

Rows use these statuses:

- ``implemented``: EEGPrep already covers the behavior.
- ``partial``: EEGPrep has an implementation, but important EEGLAB behavior,
  options, or workflow paths remain.
- ``port``: the row should be ported or wrapped during the responsible phase.
- ``consolidated``: EEGPrep covers the behavior through another module or
  helper, and a duplicate same-name file is not needed.
- ``stale_skip``: the function is obsolete or stale enough to skip.
- ``matlab_runtime_skip``: the function is MATLAB-specific runtime, GUI shim,
  path, deployment, or compatibility behavior that should not exist in
  standalone EEGPrep package code.
- ``external_dependency_skip``: the function depends on external MATLAB
  toolboxes/plugins or web/path integration outside this epic.

``status`` records the implementation decision. ``test_notes`` name the tests
and what each test asserts. A status of ``implemented`` or ``consolidated``
records that an EEGPrep path exists. A ``test_notes`` string is not
unconditional proof of MATLAB parity. Keep four kinds of evidence distinct: a
provenance-linked smoke call, a Python behavioral test, a live MATLAB
comparison, and a selected strict expected failure. An ``@eeglab_test`` source
link, a pinned suite SHA, or a filename containing ``eeglab_tests`` does not
by itself establish a live MATLAB comparison. A ``gui``-marked contract
excluded by ``-m "not gui"`` stays outside the normal non-GUI CI lane.

Use ``tests/test_*_eeglab_tests.py`` for modules with upstream contracts.
Name new contracts ``test_reference_*`` or ``test_upstream_*`` and request
``eeglab_backend``. In mixed modules, describe which checks use that fixture
and which run only in Python. Refer to ``tests/eeglab_tests/__init__.py``
for the EEGLAB and eeglab_tests pins. Keep EEGLAB and eeglab_tests commit
hashes out of module docstrings. Put new Python-only tests in
``tests/test_<module>.py``.

Use ``stale_skip`` only when every stale-policy field in the matrix is false:
the function is not menu-reachable, not a documented user API, not called by an
in-scope workflow, not required by parity tests, not needed as a helper for the
remaining phases, and not a likely compatibility alias users type. When in
doubt, leave the row as ``port`` or ``partial`` and add notes for the
responsible phase.

When a later phase implements or intentionally skips a row:

1. Update ``status``, ``eegprep_equivalent``, ``rationale``,
   ``responsible_phase``, ``user_facing_surface``, and ``test_notes`` in the
   JSON row.
2. For a new ``stale_skip`` row, include the complete ``stale_policy`` object
   with all fields set to ``false`` and explain the evidence in ``rationale``.
3. For ``partial`` rows, keep the row ``partial`` until unsupported behavior is
   implemented or explicitly reclassified with a defensible limitation.
   Any row left as ``port`` or ``partial`` after a phase closes must cite a
   concrete follow-up issue in ``follow_up_issue`` or, when needed for prose
   context, in ``rationale`` or ``test_notes``.
4. Run the validator:

   .. code-block:: bash

      uv run --no-sync python -m tools.eeglab_parity_matrix

5. Run the focused matrix tests:

   .. code-block:: bash

      uv run --no-sync pytest tests/test_eeglab_parity_matrix.py

The validator may read ``src/eegprep/eeglab`` because it is development
tooling. Installed package code under ``src/eegprep`` must not read, import
from, or shell out to ``src/eegprep/eeglab``. If EEGLAB-like help text,
examples, options, or resources are needed at runtime, convert them into
EEGPrep-owned packaged resources instead of reaching into the vendored
reference tree.

EEGLAB Final Standalone Parity Matrix
=====================================

The final standalone parity epic uses a second machine-readable matrix at
``docs/parity/eeglab_final_parity_matrix.json``. It extends the core matrix into
the remaining product surfaces that are not simple core-function parity rows:
bundled plugin depth, MATLAB object/storage semantics, optional-toolbox
workflows, and documentation/tutorial coverage. Final-matrix ``test_notes``
follow the core-matrix evidence rule above.

Rows group source files into user workflows, but every discovered final-epic
EEGLAB reference path must be covered exactly once. The validator discovers:

- ``plugins/clean_rawdata``, ``plugins/firfilt``, ``plugins/ICLabel``, and
  ``plugins/dipfit`` files, excluding vendored third-party MatConvNet and
  Manopt internals, examples, and tests;
- ``functions/@eegobj``, ``functions/@memmapdata``, and ``functions/@mmo``;
- EEGLAB tutorial scripts under ``tutorial_scripts``;
- selected optional-toolbox workflow rows that point back to the core matrix.

Final matrix statuses are ``implemented``, ``partial``, ``port``,
``consolidated``, ``stale_skip``, ``matlab_runtime_skip``,
``optional_dependency``, ``external_plugin``, and ``docs_gap``. Non-skip rows
must name a responsible Phase 2-8 issue. Skip rows must use
``responsible_phase: "none"``. ``optional_dependency`` rows must name the
backend decision, fallback behavior, user-facing message, and phase contract so
later agents do not silently fake external-toolbox behavior.

Validate the final matrix with:

.. code-block:: bash

   uv run --no-sync python -m tools.eeglab_final_parity_matrix --json

The docs architecture for the final epic is recorded directly in the matrix
metadata and its source issue. It should be useful to EEG researchers first:
describe EEGPrep's standalone Python package, Qt GUI, and ``eegprep-console``
behavior accurately, and use EEGLAB comparisons only where they help users
migrate or understand familiar concepts.

Building Documentation
======================

Build HTML Documentation
------------------------

Sync the docs extra, then build with the same command used by the Phase 7
acceptance criteria:

.. code-block:: bash

    uv sync --group dev --extra docs
    uv run --no-sync sphinx-build -b html docs/source docs/_build/html

The ``docs/Makefile`` target remains available for local iteration:

.. code-block:: bash

    uv run make -C docs html

The direct Sphinx command writes to ``docs/_build/html/``. The Makefile target
writes to ``docs/build/html/``.

View Documentation Locally
---------------------------

Open the built documentation in your browser:

.. code-block:: bash

    open docs/build/html/index.html  # macOS
    xdg-open docs/build/html/index.html  # Linux
    start docs/build/html/index.html  # Windows

Or use a local server:

.. code-block:: bash

    cd docs/build/html
    uv run python -m http.server 8000

Then visit ``http://localhost:8000`` in your browser.

Clean Build
-----------

Remove old build files and rebuild:

.. code-block:: bash

    uv run make -C docs clean
    uv run make -C docs html

Build Options
-------------

Build PDF documentation (requires LaTeX):

.. code-block:: bash

    uv run make -C docs latexpdf

Build EPUB documentation:

.. code-block:: bash

    uv run make -C docs epub

Debugging Tips
==============

Logging
-------

Enable debug logging in your code:

.. code-block:: python

    import logging

    # Set up logging
    logging.basicConfig(level=logging.DEBUG)
    logger = logging.getLogger(__name__)

    # Use logging in your code
    logger.debug("Debug message")
    logger.info("Info message")
    logger.warning("Warning message")
    logger.error("Error message")

Breakpoints
-----------

Use Python's built-in debugger:

.. code-block:: python

    import pdb

    def my_function():
        x = 10
        pdb.set_trace()  # Execution pauses here
        y = x + 5
        return y

Or use the newer breakpoint() function (Python 3.7+):

.. code-block:: python

    def my_function():
        x = 10
        breakpoint()  # Execution pauses here
        y = x + 5
        return y

Profiling
---------

Profile code performance:

.. code-block:: python

    import cProfile
    import pstats

    # Profile a function
    profiler = cProfile.Profile()
    profiler.enable()

    # Your code here
    my_function()

    profiler.disable()
    stats = pstats.Stats(profiler)
    stats.sort_stats('cumulative')
    stats.print_stats(10)  # Print top 10 functions

Memory Profiling
----------------

Install memory profiler:

.. code-block:: bash

    uv add --dev memory-profiler

Use it in your code:

.. code-block:: python

    from memory_profiler import profile

    @profile
    def my_function():
        large_list = [i for i in range(1000000)]
        return sum(large_list)

Run with:

.. code-block:: bash

    uv run python -m memory_profiler script.py

Release Process
===============

Releases are published by ``.github/workflows/release.yml`` when a ``v*`` tag is
pushed. See :ref:`releasing` for the full procedure, including the dry run and the
separate Docker image step.

EEGPrep uses `Semantic Versioning <https://semver.org/>`_: **MAJOR** for
incompatible API changes, **MINOR** for backward-compatible functionality, and
**PATCH** for backward-compatible bug fixes.

The version lives only in ``src/eegprep/__init__.py``; ``pyproject.toml`` reads it
via ``dynamic = ["version"]``.

Common Issues
=============

Import Errors
-------------

**Problem**: ``ModuleNotFoundError: No module named 'eegprep'``

**Solution**: Install the package in editable mode:

.. code-block:: bash

    uv sync --group dev

Test Failures
-------------

**Problem**: Tests fail with import errors

**Solution**: Ensure you're in the virtual environment and dependencies are installed:

.. code-block:: bash

    uv sync --group dev
    uv run pytest tests

Documentation Build Errors
---------------------------

**Problem**: Sphinx build fails with missing modules

**Solution**: Install documentation dependencies:

.. code-block:: bash

    uv sync --group dev --extra docs

Git Conflicts
-------------

**Problem**: Merge conflicts when pulling upstream changes

**Solution**: Resolve conflicts manually:

.. code-block:: bash

    git fetch upstream
    git rebase upstream/develop
    # Resolve conflicts in your editor
    git add .
    git rebase --continue

Virtual Environment Issues
---------------------------

**Problem**: Virtual environment not activating

**Solution**: Recreate the virtual environment:

.. code-block:: bash

    rm -rf .venv
    uv sync --group dev

Dependency Conflicts
--------------------

**Problem**: Dependency version conflicts

**Solution**: Refresh the locked environment:

.. code-block:: bash

    uv lock
    uv sync --group dev

Getting Help
============

- Check the :doc:`contributing` guide
- Review existing `GitHub Issues <https://github.com/sccn/eegprep/issues>`_
- Ask in GitHub Discussions
- Contact the maintainers

Happy developing!
