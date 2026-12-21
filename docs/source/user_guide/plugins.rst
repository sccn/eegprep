.. _plugins:

===============================
Bundled Plugins and Extensions
===============================

EEGPrep ships Python ports of several EEGLAB plugin workflows. They are bundled
with the package, exposed in the GUI, available from ``eegprep-console``, and
documented in the API reference. External extensions use a separate Python
package registry described in :ref:`extensions`.

Bundled Plugin Inventory
========================

.. list-table::
   :header-rows: 1

   * - Plugin
     - Main entry points
     - Implemented workflow
   * - clean_rawdata
     - ``pop_clean_rawdata``, ``clean_artifacts``, ``clean_asr``,
       ``vis_artifacts``
     - Drift, flatline, noisy-channel, ASR, window cleaning, and visual artifact
       review for continuous data.
   * - FIRFilt
     - ``pop_eegfiltnew``, ``pop_firws``, ``pop_firpm``, ``pop_firma``,
       ``pop_xfirws``
     - FIR filtering, filter-order helpers, response reports, and
       boundary-aware filtering.
   * - ICLabel
     - ``pop_iclabel``, ``pop_icflag``, ``eeg_icalabelstat``,
       ``pop_viewprops``, ``pop_prop_extended``
     - Default ICLabel network classification, threshold flagging, component
       dashboards, and label statistics.
   * - DIPFIT
     - ``pop_dipfit_settings``, ``pop_dipfit_gridsearch``,
       ``pop_dipfit_nonlinear``, ``pop_multifit``, ``pop_dipplot``,
       ``pop_leadfield``
     - Standalone spherical source-localization workflows for ICA components
       and explicit limits for unavailable external backends.
   * - EEG-BIDS
     - ``pop_importbids``, ``pop_exportbids``, ``pop_load_frombids``,
       ``bids_preproc``, ``bids_list_eeg_files``
     - BIDS import/export, metadata loading, and batch preprocessing helpers.
   * - neuroscanio
     - ``pop_loadcnt``, ``pop_loadeeg``, ``loadcnt``, ``loadeeg``
     - Continuous Neuroscan ``.cnt`` and epoched ``.eeg`` binary recording
       import.

Inspect Installed Plugin Metadata
=================================

From normal Python or ``eegprep-console``:

.. code-block:: python

   import eegprep

   for plugin in eegprep.bundled_plugins():
       print(plugin["plugin"], plugin["funcname"], plugin["menu"])

   status, names, records = eegprep.plugin_status("ICLabel", exactmatch=True)
   print(status, names)

   inventory = eegprep.plugin_menu(show=False)
   print(eegprep.format_plugin_menu())

The Extension Manager dialog uses the same metadata and adds the plugins of the
plugin server (see :ref:`plugin_manager`).

clean_rawdata and ASR
=====================

Use the ``pop_*`` wrapper when you want GUI behavior or command history:

.. code-block:: python

   from eegprep import pop_clean_rawdata

   EEG, com = pop_clean_rawdata(
       EEG,
       FlatlineCriterion=5,
       ChannelCriterion=0.8,
       LineNoiseCriterion=4,
       Highpass=(0.25, 0.75),
       BurstCriterion=20,
       WindowCriterion=0.25,
       return_com=True,
   )

Use ``clean_artifacts`` when you need lower-level tuple outputs:

.. code-block:: python

   from eegprep import clean_artifacts

   clean_eeg, highpass_state, burst_state, removed_channels = clean_artifacts(EEG)

Channel correlation cleaning uses the spatial reconstruction method when the
dataset has usable ``X``, ``Y``, and ``Z`` channel coordinates. If channel
locations are empty, ``pop_clean_rawdata`` automatically uses the bundled
location-free correlation method instead. The RANSAC subset size is
``round(subset_size * nbchan)`` channels, and a larger count raises
``ValueError``. The line-noise filter is a short FIR, so a NaN stays in a
neighborhood of that channel instead of removing the channel from every
correlation.

``clean_windows`` keeps the removal duration from ``eeg_eegrej`` and sets
``xmax`` to ``xmin + (pnts - 1) / srate`` only when that duration is off the
sample grid. A recording whose fit widths round to 1 or less raises
``ValueError``, and ``clean_asr`` calibrates on the whole recording instead.
Eleven to twenty-two windows still fit. A channel whose window RMS values are
all equal has scale 0 and is the highest score in every window, so it uses a
high-amplitude bad-channel slot.

.. _cleaning_inputs:

Copies, dtypes, and measured criteria
--------------------------------------

Copy a dataset with ``copy.deepcopy`` before calling a function that
replaces its samples when the original recording must be preserved.

.. list-table::
   :header-rows: 1
   :widths: 24 22 28 26

   * - Function
     - Same object when nothing is removed
     - Caller's ``data``
     - Caller's ``etc``
   * - ``clean_drifts``
     - yes
     - replaced; float32 becomes float64
     - gains ``clean_drifts_kernel``
   * - ``clean_flatlines``
     - yes
     - unchanged
     - unchanged
   * - ``clean_channels``
     - yes
     - replaced; float32 becomes float64
     - unchanged
   * - ``clean_channels_nolocs``
     - yes, the dataset inside the returned pair
     - replaced; float32 becomes float64
     - unchanged
   * - ``clean_windows``
     - no; the result is always a new dataset
     - unchanged
     - unchanged
   * - ``pop_eegfiltnew``
     - no
     - unchanged
     - unchanged
   * - ``pop_select``
     - no
     - unchanged
     - unchanged

Removing one flat channel returns a new dataset. The dataset passed in keeps
its channel count and its previous ``etc``. The result stores
``etc['clean_channel_mask']``, true for each original channel that remains.
``clean_channels`` and ``clean_channels_nolocs`` also return a new dataset
when they delete channels. They replace the caller's samples with float64
before that copy, so the caller keeps the original channel count and its
previous ``etc`` while holding those float64 samples.

``clean_windows`` processes the copy in float64 and writes the returned
samples in the input floating-point dtype. Its
``etc['clean_sample_mask']`` marks retained samples. ``pop_eegfiltnew``
filters in float64 and restores float32 when the input samples were float32.
``pop_select`` keeps the input dtype unless ``option_single`` rounds it (see
:ref:`data_precision`). ``clean_drifts``, ``clean_channels``,
``clean_channels_nolocs`` and ``clean_asr`` compute in float64 and return
float32 samples when the input samples were float32. ``etc`` must already be a
dict; ``eeg_checkset`` provides one.

``clean_channel_mask`` records original channels that remain in the dataset.
Pass ``return_diagnostics=True`` to ``clean_channels``,
``clean_channels_nolocs``, ``clean_flatlines``, or ``clean_windows`` for the
measurements already computed during that call. Omitting
``return_diagnostics`` keeps the current return value. Channel indices and
sample offsets in the report are 0-based positions in the input array.

``clean_channels`` reports noise scores, noise z-scores, noise flags, the
correlation of each usable channel with its RANSAC estimate in each window,
and those windows' sample offsets. The RANSAC subsets come from
``numpy.random.RandomState(seed)``. ``seed`` defaults to 5489, which is the
value previously fixed in the function, and the draws stay in the same
order. The report's ``seed`` is the value used.

``clean_channels_nolocs`` reports the sorted absolute pairwise correlations
and the row indices kept after dropping the most-correlated fraction. A
channel is flagged when every retained row is below ``min_corr``. The
boolean array returned beside the dataset is that detection result. It is
all true when every channel is flagged and then kept.

``clean_windows`` reports ``window_offsets`` and ``window_length``, the sample
count of each window, and the RMS z-score of each channel in each window.
``clean_channels`` and ``clean_channels_nolocs`` use that same
``window_length``. ``clean_flatlines`` reports which channels exceeded the
flat-line duration.

``detected_channels`` is the criterion. ``removed_channels`` in the report is
what the call deleted. When every channel is flagged and none is removed,
``clean_channels_nolocs`` and ``clean_flatlines`` set ``removal_suppressed``
to the reason and leave ``clean_channel_mask`` as it was, including staying
absent. ``clean_channels`` raises ``ValueError`` when more than 75% of
channels are flagged. A prior mask is returned as
``prior_clean_channel_mask`` or ``prior_clean_sample_mask``.

.. code-block:: python

   import copy

   from eegprep import clean_channels

   original = copy.deepcopy(EEG)
   cleaned, diagnostics = clean_channels(EEG, seed=5489, return_diagnostics=True)
   diagnostics["noise_zscores"]
   diagnostics["correlations"]
   diagnostics["seed"]

FIRFilt
=======

``pop_eegfiltnew`` is the usual filtering entry point. When the filter order
is left at its default, the transition width is recomputed from that even
order (``3.3 / order * srate``) so the reported cutoff matches the coefficients:

.. code-block:: python

   EEG, com = pop_eegfiltnew(EEG, locutoff=1, hicutoff=40, plotfreqz=False, return_com=True)

Each call appends the applied design to ``EEG["etc"]["eegfiltnew"]``. A later
filter appends another record, so the two stay distinguishable. A record
contains the sampling rate, the 1-based channels that were filtered,
``phase`` (``zerophase`` or ``minphase``), the passband edges, the -6 dB
cutoffs, the order, the transition width, ``revfilt``, and the coefficients
passed to the filter. A missing passband edge is NaN. A highpass is stored
as the reversed lowpass that was designed: ``locutoff`` is NaN, ``hicutoff``
is the passband edge, and ``revfilt`` is true. ``return_com=True``
still returns the filtered dataset and the history command for the requested
options.

``design_eegfiltnew`` is that same designer:

.. code-block:: python

   from eegprep import design_eegfiltnew

   coefficients, design = design_eegfiltnew(EEG["srate"], locutoff=1, hicutoff=40)

Use the lower-level FIRFilt helpers for custom order/window work:

.. code-block:: python

   beta = pop_kaiserbeta(0.001)
   order = pop_firwsord("kaiser", EEG["srate"], 2, 0.001)
   EEG, com = pop_firws(
       EEG,
       fcutoff=[1, 40],
       ftype="bandpass",
       wtype="kaiser",
       warg=beta,
       forder=order,
       return_com=True,
   )

ICLabel
=======

The standalone Python engine ships the default ICLabel network as Open Neural Network Exchange (ONNX)
artifacts and classifies through ``onnxruntime`` (``eegprep[iclabel]``): the
full-precision ``iclabel.onnx`` on native platforms and the 8-bit
``iclabel_int8.onnx`` in the browser. ``lite``
and ``beta`` network requests require MATLAB or Octave with an EEGLAB
ICLabel checkout that provides those artifacts. How closely each packaged
network matches the PyTorch one is in :ref:`iclabel_measured_agreement`.

.. code-block:: python

   EEG, com = pop_iclabel(EEG, "default", return_com=True)
   stats = eeg_icalabelstat(EEG, threshold=0.9, verbose=False)
   EEG, com = pop_icflag(EEG, return_com=True)

The result holds ``classes``, ``classifications`` and ``version`` under
``EEG["etc"]["ic_classification"]["ICLabel"]``, as in EEGLAB, and also
``network``: the name of the packaged file that ran, ``iclabel.onnx`` natively
and ``iclabel_int8.onnx`` in the browser. The two networks differ by up to
0.01346 per probability on the frozen evaluation set (the quantization gate
allows 0.015), so a component near a ``pop_icflag`` threshold can be
kept by one and rejected by the other, and ``network`` is the only record of
which one classified. A saved ``.set`` file carries it. MATLAB EEGLAB ignores
the field and neither writes nor clears it; with ``engine="matlab"`` or
``engine="octave"`` EEGPrep removes a stale ``network`` because EEGLAB's own
network ran.

In a Pyodide/Emscripten browser runtime, use the asynchronous entry point and
await the ONNX Runtime Web-backed operation:

.. code-block:: python

   EEG, com = await pop_iclabel_async(EEG, "default", return_com=True)

The synchronous ``iclabel`` and ``pop_iclabel`` entry points raise
``RuntimeError`` in that runtime; native Python behavior is unchanged.

The browser host supplies the ONNX Runtime Web bridge by setting
``globalThis.eegprep_iclabel_web`` before the first call. It is an object with
one method and one property:

.. code-block:: javascript

   run(imageData, imageShape, psdmedData, psdmedShape, autocorrData, autocorrShape)
   modelBytes  // the Uint8Array of the model that run(...) uses

Each ``*Data`` argument is a flat ``Float32Array`` and each ``*Shape`` argument
is an integer array: ``[N, 1, 32, 32]`` for ``image`` and ``[N, 1, 1, 100]`` for
``psdmed`` and ``autocorr``, where ``N`` is four times the number of components
(ICLabel classifies four augmented copies of each). ``run`` returns a ``Promise``
that resolves to the flat ``Float32Array`` of the network output, seven class
scores for each of the ``N`` rows. Before every call EEGPrep compares the
SHA-256 digest of ``modelBytes`` with the packaged ``iclabel_int8.onnx`` and
raises a ``RuntimeError`` naming both digests when they differ, so a stale or
wrong model cannot classify silently. It also raises a ``RuntimeError`` when
``run`` returns a NaN or infinite value. The reference implementation is
``createIcLabelWebBridge`` in ``tools/pyodide/iclabel_web_bridge.mjs`` in the
source repository; it creates one ``onnxruntime-web`` session from the bytes of
the packaged ``iclabel_int8.onnx``, the 8-bit network meant for the browser.
It runs on one thread unless the host passes ``numThreads`` in its options
argument or has already set ``ort.env.wasm.numThreads`` itself, which the
bridge then leaves alone. ONNX Runtime Web reads that count once, when its
WebAssembly backend starts, so a host that already created another session
decides it.

Review components visually with ``pop_viewprops`` before removing them.

DIPFIT
======

DIPFIT fits ICA topographies using the four-shell ``standardBESA`` model or the
packaged MNI ``standardBEM`` dipoli model. It stores
model fields under ``EEG["dipfit"]["model"]`` and keep command strings replayable:

.. code-block:: python

   EEG, com = pop_dipfit_settings(EEG, model="standardBESA", return_com=True)
   EEG, com = pop_multifit(EEG, [1, 2, 3], threshold=40, return_com=True)

The solver uses plain dictionaries and works without MATLAB or an EEGLAB
checkout. ``dipfit_gridsearch`` and ``dipfit_nonlinear`` both call the single
``plugins/dipfit/ft_dipolefitting.py`` module. Its ``prepare_headmodel_sens``,
``inside_brain_grid``, and ``compute_dipole_leadfield`` functions expose sensor
projection, brain masks, and average-referenced leadfields in millimeters.
Symmetric pairs mirror the y coordinate for BESA or x coordinate for MNI.
``threshold`` is an RV percentage. ``rmout="on"`` removes positions beyond
85 mm for spherical models, matching DIPFIT's behavior.

``pop_leadfield`` stores a leadfield for explicit source points or the
LORETA-KEY in-head grid, using the same BESA and MNI solvers as
``pop_multifit``. ``pop_dipfit_loreta`` checks that leadfield and then reports
that FieldTrip source analysis is not bundled. MRI headmodel construction and
STUDY-level source statistics raise explicit errors. ``pop_dipfit_headmodel``
keeps its dialog and reports that MRI head-model construction is not
implemented.

EEG-BIDS
========

Use ``pop_load_frombids`` for one EEG recording inside a BIDS dataset and
``bids_preproc`` for batch workflows:

.. code-block:: python

   EEG, report = pop_load_frombids(
       "sub-01/eeg/sub-01_task-rest_eeg.set",
       return_report=True,
   )

See :ref:`bids_workflow` for BIDS dataset layout and batch notes.

neuroscanio
===========

Use ``pop_loadcnt`` for continuous Neuroscan ``.cnt`` recordings and
``pop_loadeeg`` for epoched ``.eeg`` files:

.. code-block:: python

   from eegprep import pop_loadcnt, pop_loadeeg

   EEG, com = pop_loadcnt("recording.cnt", dataformat="auto", return_com=True)
   epochs = pop_loadeeg("epochs.eeg")

The plugin registers **From Neuroscan .CNT file** and **From Neuroscan .EEG
file** under **File > Import data > Using EEGPrep functions and plugins**.
Import ``pop_loadcnt``, ``pop_loadeeg``, ``loadcnt``, and ``loadeeg`` from the
top level of ``eegprep`` (for example ``from eegprep import loadcnt``) or from
their full module paths such as ``eegprep.plugins.neuroscanio.loadcnt``.

External Extensions
===================

External EEGPrep extensions are Python packages, not MATLAB plugin folders.
They declare an ``eegprep.extensions`` entry point and return an
``ExtensionSpec``. The Extension Manager lists the installed ones. It also
installs, updates and removes the plugins of the plugin server.

Continue with :ref:`extensions` for package authoring and :ref:`plugin_manager`
for finding and installing plugins.
