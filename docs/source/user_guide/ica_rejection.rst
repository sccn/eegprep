.. _ica_rejection:

=================================================
ICA, ICLabel, Rejection, and Visual Diagnostics
=================================================

EEGPrep follows the EEGLAB component-review workflow: compute ICA, label
components, inspect labels and diagnostic displays, flag likely artifacts, then
remove flagged components when review is complete.

Use the Sample ICA Dataset
==========================

The fastest way to learn the workflow is to load the ICA tutorial data:

.. code-block:: python

   from pathlib import Path
   from eegprep import pop_loadset

   EEG = pop_loadset(Path("sample_data") / "eeglab_data_epochs_ica.set")

The GUI equivalent is ``File > Load existing dataset``.

Run ICA When Needed
===================

For datasets without ICA fields, use ``Tools > Decompose data by ICA`` or call:

.. code-block:: python

   from eegprep import pop_runica

   EEG, com = pop_runica(EEG, icatype="picard", gui=False, return_com=True)

The default GUI offers runica, robust runica, AMICA, and Picard choices.
Standalone AMICA requires an AMICA executable configured outside the Python
package.

AMICA input uses a channels-by-frames matrix. EEGPrep writes its binary input
as little-endian float32 values, with all channels of each frame together,
matching MATLAB's ``runamica15``. Versions affected by `issue #435
<https://github.com/sccn/eegprep/issues/435>`_ wrote entire channels consecutively,
scrambling the samples read by AMICA. Recompute affected AMICA decompositions
and downstream component labels and rejection decisions from the original data.

pAMICA runs AMICA in Python with PyTorch, so it needs no executable.
Install it with ``pip install "eegprep[pamica]"``, then call:

.. code-block:: python

   EEG = pop_runica(EEG, icatype="pamica", gui=False, max_iter=2000)

The decomposition is computed by the ``pamica`` package, through its ``pamica.AMICA(backend='torch').fit`` pipeline, and not by EEGLAB's AMICA binary.
It runs in float64 on the CPU with one thread and ``seed=5489``.
That thread count is torch intra-op parallelism and the NumPy and SciPy BLAS and OpenMP pools, and ``EEG["etc"]["pamica"]["threads"]`` records the count those pools actually used.
Reproducibility is pamica's promise: the same seed, data, settings, and pamica and torch versions give bit-identical weights in float64 on the CPU with one thread, on one machine.
EEGPrep's tests check this on one host, by repeating a run and by replaying a run from its record.
Another platform, another torch version, a GPU, or more threads is not covered by that check.
The settings that reproduce a run are the ones recorded in ``EEG["etc"]["pamica"]``.
A setting you do not pass takes eegprep's ``runamica15`` default, such as ``lrate=0.05``, ``do_newton=True``, and ``maxrej=3`` (EEGLAB's ``numrej``).
These defaults follow eegprep's own table (``_AMICA_DEFAULTS``), which differs from EEGLAB's ``runamica15.m`` in places.
The exception is ``block_size``, which is pAMICA's own 131072, because the 128 of ``runamica15`` is the block each thread of the Fortran program processes.
Pass ``pcakeep`` to keep fewer components than channels.
On the returned dataset, ``EEG['etc']['icaweights_beforerms'] @ EEG['icasphere']`` gives pAMICA's unmixing in the selected component order and sign convention.
After ``pop_saveset`` and ``pop_loadset``, ``eeg_checkset`` can replace the backup with the already scaled weights. To recover the original fit, replay it using the input data and the settings in ``EEG['etc']['pamica']``.
When reading settings from a saved file, convert integer settings such as ``newt_start`` to ``int``, flags to ``bool``, and an empty ``pcakeep`` to ``None`` before passing them to pAMICA.
``pop_runica`` sorts components by variance by default, as it does for the other engines; ``reorder="off"`` keeps pAMICA's order, which ``eeg_pamica`` called directly keeps by default.
``EEG["etc"]["pamica"]`` records the pamica and torch versions, the pamica ``backend`` class and ``pipeline`` that produced the decomposition, the device, the seed, the settings used, the rank that ran, the iteration count, the stop reason, and ``did_converge``.
``did_converge`` is false when pAMICA used all ``max_iter`` iterations without meeting a convergence check.
``ll_history`` is the log-likelihood of every iteration, indexed from 0, so you can check whether a fit that ended on ``max_iter`` was still improving, for example with ``np.diff(ll_history[-100:]).mean()``, without refitting.
``do_reject`` stays off unless you turn it on. Turning it on uses ``maxrej=3``, ``rejsig=3.0``, ``rejstart=2`` and ``rejint=3``.
EEGLAB calls the pass limit ``numrej``; pass that name or ``maxrej``. If both are passed and the values differ, ``eeg_pamica`` raises and tells you to pass only one.
``rejstart`` and ``rejint`` count iterations from 1, as Fortran AMICA does: the first pass follows iteration ``rejstart``, then every ``rejint`` iterations, and ``maxrej`` is the most passes allowed.
pAMICA uses that same test. Its loop index starts at 0, and it adds one before comparing with ``rejstart`` and ``rejint``.
With rejection on, pAMICA drops low-likelihood samples during the fit.
The record keeps the settings that ran (``do_reject``, ``rejsig``, ``rejstart``, ``rejint``, ``maxrej``) and three counts, ``rejection_passes``, ``n_good_samples`` and ``n_rejected_samples``.
It does not keep a per-sample mask, so these values stay scalars, including after ``pop_saveset`` and ``pop_loadset``.
``n_good_samples + n_rejected_samples`` is every sample of every trial.
Under rejection the weights are the last iterate: each pass changes which samples the likelihood is averaged over, and pAMICA does not restore an earlier one.
``returned_iter`` is that iterate's index into the likelihood history, starting at 0.
``best_iter`` and ``best_ll`` are omitted. They would name the maximum of likelihoods that are not comparable, which is not the iterate the weights come from.
If pAMICA ends on a non-finite value, ``pop_runica`` raises ``PamicaFitError`` (from ``eegprep.functions.popfunc.eeg_pamica``) and leaves the ICA fields unset.
The ICA dialog does not list pAMICA yet, so choose it from the command line or the console.

EEGPrep's test suite also compares a pAMICA decomposition of ``sample_data/eeglab_data.set`` with one from EEGLAB's ``runamica15`` binary, and prints the Hungarian-matched correlations of the unmixing rows and their Amari distance.
That comparison is informational.
The binary seeds its random start from the clock, so the numbers depend on that start: two runs of the same code gave a minimum matched correlation of 0.9966 and of 0.5339.

Picard accepts EEGLAB's PCA option through ``options``. A positive value is the
requested component count; a negative value subtracts dimensions from the
selected channel count. For example, ``options={"pca": -1}`` computes one
fewer component than channels, which is useful after average referencing. The
initial unmixing matrix is sized to the reduced decomposition while remaining
deterministic.

``runica`` estimates that rank when ``pca`` is omitted. Average referencing
leaves one near-null direction, so a 32-channel recording is decomposed into
31 components. The estimate uses the first 3000 frames and keeps the smaller
of the matrix rank and the number of covariance eigenvalues above ``1e-7``.
The history command records the ``pca`` value. Pass ``pca`` to choose a
different count; a negative value subtracts from the channel count and is not
replaced by the estimate. The decomposition dialog applies the estimate on
the same path as the console. ``eeg_runica`` applies the same estimate when
``pca`` is omitted. ``bids_preproc`` calls ``eeg_runica`` for its runica
stage, so that stage reduces rank the same way. A direct ``runica(data)``
call does not reduce rank. Its sphering matrix is
``2 * inv(sqrtm(cov(data)))``, which is not meaningful along the
average-reference direction.

For both explicit and automatic PCA, ``runica`` orients each principal
axis before training so its first entry of largest magnitude is positive.
This makes the training bias and the interpretation of starting weights
independent of the signs chosen by the eigensolver. With ``posact='on'``,
``runica`` still orients the final maps, weights and activations so each
component's largest absolute activation is positive. This last step leaves
the training bias unchanged.

With ``posact='off'``, the default, ``runica`` then orients each component
map ``w`` after training. When the absolute channel sum exceeds 0.3 times
``sum(abs(w))``, the map is mostly one sign and is flipped if needed so its
sum is positive. Any other map gets a positive first entry of largest
magnitude. This is a display convention that favors positive maps for
mostly one-signed components. It does not establish the direction of a
dipole, because the channel sum depends on the EEG reference. When ICA
uses all the channels of an average reference and PCA removes the null
direction, each map sums to about zero, so its largest entry decides. With
a subset of those channels (``chanind``), the sum rule can still apply.
The component's weights row, activation and nonzero bias change sign with
its map, so channel projections do not change.

On the double precision tutorial recording with ``pca=16``, EEGPrep and
the ``runica`` of sccn/eeglab#1072 with ``'pythoncompat', 'on'`` give all
16 components the same sign. After matching component order,
``weights * sphere`` agrees to 1e-15 and the maps, its pseudo-inverse, to
3.3e-13.

EEGLAB versions before sccn/eeglab#1072 keep the eigenvector signs chosen
by the eigensolver. With the default starting weights, a map and its
activity can both have the opposite sign there while projecting back to the
same channel signals. With custom starting weights, different PCA signs can
change the ICA solution.

The rank-31 reconstruction is the PCA projection of the recording. On the
average-referenced tutorial data, EEGPrep stays on that projection to
5.4e-13. EEGLAB's projectors agree with EEGPrep's to 2.3e-13 before scaling.
After EEGLAB scales components to RMS microvolt and recomputes the
activations, ``icawinv * icaweights * icasphere * data`` leaves EEGLAB's own
projection by 5.7e-8, which is 7.1e-10 of the data root-mean-square. The
mixing maps still agree after accounting for sign and order.

Picard starts from an identity matrix by default. To choose a reproducible
random starting point, call ``eeg_picard(EEG, random_state=42)`` or pass
``options={"seed": 42}`` to ``pop_runica`` with ``icatype="picard"``.
An explicit ``w_init`` matrix takes precedence over the seed. Passing
``random_state=None`` explicitly uses NumPy's global random state, as in
Python Picard. Different starts can converge to equivalent ICA solutions.

``eeg_picard``, ``eeg_runica``, ``eeg_amica``, and ``eeg_pamica`` then scale each component so the RMS of its
mixing column is 1, matching EEGLAB ``eeg_checkset`` with
``option_scaleicarms`` on. On the returned dataset, the unscaled weights and sphere are stored in
``EEG["etc"]["icaweights_beforerms"]`` and
``EEG["etc"]["icasphere_beforerms"]``. ICLabel uses those scaled activations
and topographies, so label probabilities change if the scale is skipped.

ICLabel Workflow
================

Run ICLabel after ICA. ICLabel runs on Open Neural Network Exchange (ONNX) Runtime, which the ``iclabel`` extra
installs (``uv add "eegprep[iclabel]"``):

.. code-block:: python

   from eegprep import eeg_icalabelstat, pop_icflag, pop_iclabel, pop_subcomp, pop_viewprops

   EEG, label_com = pop_iclabel(EEG, "default", return_com=True)
   stats = eeg_icalabelstat(EEG, threshold=0.9, verbose=False)
   figures = pop_viewprops(EEG, typecomp=0, chanorcomp=[1, 2, 3])
   EEG, flag_com = pop_icflag(EEG, return_com=True)
   EEG, remove_com = pop_subcomp(EEG, [], return_com=True)

``pop_subcomp(EEG, [])`` leaves the dataset unchanged if ``gcompreject`` is
missing or empty. If every flag is false, it rebuilds the data from all
components, appends " pruned with ICA" to the set name and clears all
rejection marks. With full rank ICA, only rounding changes the data
(about 0.000061 µV at most on the cleaned sample ``eeglab_data.set``).
With fewer components than channels, reconstruction removes any signal the
components cannot represent, just as it does when a component is flagged.

On one dataset, if you list every component with ``keepcomp=1``, ``pop_subcomp``
warns that all components were retained, leaves the data unchanged, and returns
an empty history command when ``return_com=True``. The development version of
EEGLAB does the same since December 27, 2026. Earlier versions raise an error.

If you select several datasets and none has a flagged component,
``pop_subcomp(EEG)`` warns you to flag components first and returns without
opening the component dialog.

In both cases, and when ``[]`` finds a missing or empty flag vector on one
dataset, the console preserves the saved status and adds no command to
``ALLCOM``. The function returns the original input, so editing the result in
place also changes the input.

``pop_iclabel`` stores class probabilities in
``EEG["etc"]["ic_classification"]["ICLabel"]["classifications"]``. The class
order is Brain, Muscle, Eye, Heart, Line Noise, Channel Noise, and Other.

GUI Review
==========

.. raw:: html

   <div class="eegprep-path">
     <p>Choose <strong>Tools > Classify components using ICLabel</strong>.</p>
     <p>Choose <strong>Plot > Component properties</strong>.</p>
     <p>Review scalp maps, activity, spectra, ICLabel probabilities, and any
     stored DIPFIT projection.</p>
     <p>Toggle component rejection marks and press OK.</p>
     <p>Inspect <code>EEG["reject"]["gcompreject"]</code>,
     <code>LASTCOM</code>, and <code>ALLCOM[-1]</code> from
     <code>eegprep-console</code>.</p>
     <p>Choose <strong>Tools > Remove components from data</strong> only after
     review.</p>
   </div>

If you select several datasets and at least one component is flagged,
EEGPrep asks whether to remove the flagged components. **Cancel** changes
nothing. **Yes** removes each dataset's flagged components. If a dataset's
flags are all false, EEGPrep rebuilds its data from all its components.

Dashboard reject toggles write pending marks to ``EEG.reject.gcompreject`` only
when the user presses OK, so GUI review and ``eegprep-console`` history remain
synchronized.

Label Statistics
================

``eeg_icalabelstat`` mirrors EEGLAB's threshold-count summary and returns the
same information in a Python dictionary:

.. code-block:: python

   stats = eeg_icalabelstat(EEG, threshold=0.9, verbose=False)
   print(stats["counts"])
   print(stats["component_indices"])

Returned values include per-class counts above threshold, one-based component
indices, mean probabilities, dominant-class counts, and rejected/kept tallies
from ``EEG.reject.gcompreject``.

Flagging Rules
==============

Use ``pop_icflag`` defaults for an EEGLAB-like first pass, or pass a 7-by-2
threshold matrix in ICLabel class order:

.. code-block:: python

   import numpy as np
   from eegprep import pop_icflag

   EEG, com = pop_icflag(
       EEG,
       threshold=np.array(
           [
               [0, 0],
               [0.8, 1.0],
               [0.8, 1.0],
               [0, 0],
               [0, 0],
               [0, 0],
               [0, 0],
           ]
       ),
       return_com=True,
   )

Review flags visually before removing components. Automatic labels are a guide,
not a replacement for expert inspection.

Visual Diagnostics
==================

``pop_viewprops(EEG, typecomp=0)`` shows the component topography grid and the
``pop_prop_extended`` dashboard. The dashboard contains the scalp map,
activity browser, ERP/image summary, spectrum, class probabilities when a
classifier matches the current ICA, component accept/reject controls, and
DIPFIT projections when localized dipoles are already stored in ``EEG.dipfit``.
Clicking a map opens that component's dashboard. Channel mode,
``pop_viewprops(EEG, typecomp=1)``, shows the same dashboard for channels.
A component request with no ICA asks for ``pop_runica``. Labels left behind
after the decomposition was removed are not used.

The activity browser uses EEGLAB-facing one-based component indices and
preserves event display state through the ``scroll_event`` option.

Network Availability
====================

The standalone Python engine ships one ICLabel network, the EEGLAB ``default``
network, in two files, and classifies components with ``onnxruntime``. Install
the ``iclabel`` extra (``eegprep[iclabel]``) to run it. Feature extraction, the
cast to float32, four-way augmentation, and the output softmax are the same for
both files.

.. list-table::
   :header-rows: 1
   :widths: 24 16 60

   * - File
     - Size
     - What loads it
   * - ``iclabel.onnx``
     - 11.6 MB
     - ``iclabel``, ``pop_iclabel``, and ``pop_iclabel_async`` on every native
       platform. The weights are full-precision float32, so probabilities match
       the PyTorch network of earlier releases to about 1e-6.
   * - ``iclabel_int8.onnx``
     - 2.9 MB
     - The browser. The host page gives these bytes to ONNX Runtime Web, which
       ``iclabel_async`` awaits under Pyodide. Only the convolution weights are
       stored as 8-bit integers (weight-only quantization) to keep the download
       small.

EEGLAB ``lite`` and ``beta`` network artifacts are not bundled in the Python
package; requesting them with ``engine=None`` raises a clear limitation. They
can still be requested through ``engine="matlab"`` or ``engine="octave"``
when that runtime has an EEGLAB ICLabel checkout with those artifacts.

.. _iclabel_measured_agreement:

Measured Agreement of the Two Files
-----------------------------------

The browser uses the 8-bit network. Native runs use the full-precision
network. To measure the effect of quantization, we compared both files on
2,526 independent components from 45 recordings. The full-precision network
provided the reference probabilities. Agreement measures how closely the files
match. It does not measure classification accuracy against human labels.

Each subject contributed one recording. We kept all components from 14
recordings of OpenNeuro ds002680 and 13 of ds003061. For the 18 recordings of
ds002718 we used the first 600 seconds of each and kept all resulting
components. The recording list and ICA settings are in
``tools/iclabel/evaluation_manifest.json``. The reference probabilities are in
``tools/iclabel/evaluation_teacher_probabilities.npy``.

.. list-table::
   :header-rows: 1
   :widths: 46 18 18 18

   * - Criterion
     - Required
     - Measured
     - Passed
   * - Components whose top-1 class matches
     - at least 0.95
     - 0.99881 (2,523 of 2,526)
     - yes
   * - Components with the same keep-or-reject decision under the default
       ``pop_icflag`` thresholds
     - at least 0.99
     - 0.99960 (2,525 of 2,526)
     - yes
   * - Largest absolute difference in any class probability
     - at most 0.015
     - 0.01346
     - yes

The mean absolute probability difference was 0.00067. "Keep-or-reject" asks
whether ``pop_icflag`` would flag the component for removal. A variant that
also quantized the activations (calibrated int8) was evaluated during development
and exceeded the 0.015 probability criterion, so it was not shipped.

The complete report is ``tools/iclabel/parity_report.json``. It records the
SHA-256 of ``iclabel_int8.onnx``, which the release workflow checks against the
packaged file. Continuous integration also rebuilds both networks from
``netICL.mat``, requires the full-precision export to match the shipped
``iclabel.onnx`` to 1e-5 and the 8-bit file to produce network outputs
identical to the shipped ``iclabel_int8.onnx`` on the evaluation components.

A class is verified when the full-precision network assigns it at least
20 components and both the top-1 and default keep-or-reject agreement for
that class reach 0.95. The results by class were
Brain (588, verified), Muscle (311, verified), Eye (92, verified),
Heart (2, unverified), Line Noise (176, verified),
Channel Noise (295, verified), and Other (1062, verified).

The two Heart components came from two subjects. Both networks agreed on
both components, but this is too little evidence to verify Heart. The
component count is a minimum for this check. Several components can come
from the same subject.

The three top-1 disagreements involved one Brain, one Muscle and one
Channel Noise component. Only one rejection decision changed. For subject
sub-006 of ds002718, the Eye probability rose from 0.89884 to 0.90046
with the 8-bit network. This crossed the default 0.90 threshold, so
``pop_icflag`` flagged the component for removal. The largest probability
difference was on a Brain component.

Developers who change ``netICL.mat`` or the quantization rebuild the packaged
networks with the ``torch`` extra; the procedure is in :ref:`releasing`.
