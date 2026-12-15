.. _eegbrowser:

====================
EEGBrowser Workflows
====================

EEGPrep includes a scrolling browser for inspecting continuous, epoched,
component, spectral, and overlay data. The browser is available from the Plot
menu, rejection workflows, Python APIs, and ``eegprep-console``.

Opening The Browser
===================

From the GUI, load or select a dataset and use the Plot menu entries for
channel data, component activity, or visual rejection. The rejection dialogs can
also open browser-backed review windows before updating marks or removing data.

With the tutorial data:

.. raw:: html

   <div class="eegprep-path">
     <p>Load <code>sample_data/eeglab_data.set</code>.</p>
     <p>Choose <strong>Plot > Channel data (scroll)</strong>.</p>
     <p>Use the browser to review channels, events, scaling, and visible time
     ranges before making rejection decisions.</p>
     <p>Run <code>LASTCOM</code> in <code>eegprep-console</code> to confirm
     which browser action was recorded.</p>
   </div>

From Python or ``eegprep-console``:

.. code-block:: python

   from eegprep import eegplot, pop_eegplot

   window = eegplot(EEG)
   EEG, com = pop_eegplot(EEG, return_com=True)

Use ``show=False`` when testing or scripting normalization without opening Qt:

.. code-block:: python

   model = eegplot(EEG, winlength=5, dispchans=16, show=False)

Browser Modes
=============

.. list-table::
   :header-rows: 1

   * - Workflow
     - GUI entry
     - Programmatic entry
   * - Inspect/reject data by eye
     - ``Tools > Inspect/reject data by eye``
     - ``pop_eegplot(EEG)`` (instruction dialog on continuous data)
   * - Channel inspection
     - ``Plot > Channel data (scroll)``
     - ``pop_eegplot(EEG, 1, 1, 1)``
   * - Component inspection
     - ``Plot > Component activations (scroll)``
     - ``pop_eegplot(EEG, icacomp=0, reject=0)``
   * - Epoched data rejection
     - ``Tools > Reject data epochs > Reject by inspection``
     - ``pop_eegplot(EEG, 1)`` (options dialog first)
   * - ICA rejection marks
     - ``Tools > Reject data using ICA > Reject by inspection``
     - ``pop_eegplot(EEG, 0)`` (options dialog first)

``Tools > Reject data epochs > Reject by inspection`` and
``Tools > Reject data using ICA > Reject by inspection`` are legacy menu items
that appear when EEGPrep is started with ``--full`` or when
``option_allmenus = 1``.

Marks And Rejection
===================

Dragging across continuous data marks a time range. A click on a marked
stretch clears it. On epoched data, a click marks or clears that whole epoch;
dragging does not add further epochs. ``Tools > Inspect/reject data by eye``
explains this and waits for Continue before the browser opens. Cancel, or
closing that dialog, leaves the dataset untouched. Plot scroll commands skip
the dialog.

Both ``Reject by inspection`` entries, and ``pop_eegplot(EEG, icacomp)`` typed
on epoched data without ``superpose`` and ``reject``, first ask two questions. "Add to
previously marked rejections?" (checked by default) shows earlier marks and
keeps them when you accept (``superpose=1``); unchecked, accepted marks replace
them. "Reject marked trials?" (unchecked by default) chooses between Update
Marks (``reject=0``) and removing the marked epochs (``reject=1``). Cancel
opens no browser.

On continuous data, accepted marks can be stored in
``EEG.reject.rejmanualwinrej`` for later review or converted through
``eeg_eegrej`` to remove samples. Overlapping or reversed intervals are merged
before event latencies move, and a one-sample gap stays two intervals.
Removing every sample sets ``xmax`` to ``-1/srate``. On epoched data, accepted
marks update ``EEG.reject.rejmanual`` and ``EEG.reject.rejmanualE`` or remove
marked epochs through ``pop_rejepoch``. Reject asks for confirmation before
removing epochs. NO leaves the epochs in place.

Component mode uses ICA activations and writes ICA-prefixed rejection fields
where applicable. Event overlays use EEGLAB one-based event latencies; Python
array indexing remains zero-based internally.

``Display > Plot event duration`` (the ``ploteventdur`` option) shades the time
covered by each event that has a duration. The shading appears in every window
the event overlaps, even when the event starts before the window. It then
begins at the left edge of the window, as in EEGLAB.

Accepting Browser Results
=========================

In ``eegprep-console``, browser accept callbacks keep GUI state, ``EEG``,
``ALLEEG``, and history synchronized. Rejecting marked data from the GUI menu
records ``eeg_eegrej`` or ``pop_rejepoch`` and then opens the dataset dialog
(``pop_newset``). The dialog defaults to a new dataset unless a ``STUDY`` is
active or ``option_storedisk`` is enabled with unsaved changes, where
overwriting in memory is checked. Cancel discards the rejection. A console
``pop_eegplot`` call stores the returned dataset directly.

In normal Python, call the lower-level rejection helpers explicitly after
reviewing the browser model or marks.

Performance
===========

The browser draws only the visible time range and applies min/max decimation to
large traces, preserving endpoints and extrema while keeping UI redraw work
bounded by the displayed pixel width.
