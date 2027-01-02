.. _concepts:

==============
Concepts Guide
==============

EEGPrep uses plain Python objects while keeping the EEG workflow vocabulary many
researchers already know. The main objects, command names, history behavior,
and menu flow are designed to be predictable for EEG researchers, including
people coming from EEGLAB.

Workspace Names
===============

``eegprep-console`` opens a Qt GUI and an IPython console against one
shared ``EEGPrepSession``. The console starts with familiar workspace names:

.. list-table::
   :header-rows: 1

   * - Name
     - Meaning in EEGPrep
   * - ``EEG``
     - The current EEG dataset dictionary.
   * - ``ALLEEG``
     - List of loaded EEG dataset dictionaries.
   * - ``CURRENTSET``
     - Current dataset selection, exposed as ``0`` when empty, a scalar for one
       selected dataset, or a list for multi-dataset selection.
   * - ``LASTCOM``
     - Last replayable command string returned by a GUI or ``pop_*`` action.
   * - ``ALLCOM``
     - Ordered command history for the interactive session.
   * - ``STUDY``
     - Current group-level STUDY dictionary.
   * - ``CURRENTSTUDY``
     - ``1`` when a STUDY is active, otherwise ``0``.

These are normal Python names in the console namespace, not hidden globals.
GUI actions update them through the shared session. Console calls update the GUI
when they go through ``eegprep-console`` wrappers.

The EEG Dataset Dictionary
==========================

EEGPrep datasets are plain dictionaries with EEGLAB field names. Continuous data
is channel-major, usually ``(nbchan, pnts)``. Epoched data is usually
``(nbchan, pnts, trials)``.

Core fields include:

.. list-table::
   :header-rows: 1

   * - Field
     - Purpose
   * - ``data``
     - NumPy array, memory-mapped array, or retrieved in-memory data.
   * - ``nbchan``, ``pnts``, ``trials``
     - Channel count, points per trial, and trial count.
   * - ``srate``, ``xmin``, ``xmax``, ``times``
     - Sampling rate, time limits in seconds, and time vector in milliseconds.
   * - ``chanlocs``
     - Channel metadata such as labels, types, and locations.
   * - ``event`` and ``urevent``
     - Event records and original event references.
   * - ``epoch``
     - Per-epoch metadata for epoched datasets.
   * - ``icaweights``, ``icasphere``, ``icawinv``, ``icaact``
     - ICA decomposition fields and activations.
   * - ``icachansind``
     - Channels used for ICA. Stored internally as Python zero-based indices.
   * - ``reject``
     - Manual, automatic, and component rejection marks.
   * - ``history``
     - Dataset-level command history.
   * - ``etc``
     - Structured extension metadata, including ICLabel classifications.
       A missing ``etc``, or an empty array loaded from a ``.set`` file, is
       ``{}``. ``eeglabvers`` stays unset unless the file already stores it.

Events, Epochs, and Indexing
============================

EEGLAB event latencies are user-facing sample positions. EEGPrep preserves that
public convention in command strings and event records. Python array slicing is
still zero-based internally.

Practical rules:

* Use event ``latency`` values as EEGLAB-facing sample positions when reading
  or writing event metadata.
* ``eeg_checkset(EEG, "eventconsistency")`` warns once if it removes events
  with latencies below 0.5 or above ``pnts * trials + 1``. A count of ``1/2``
  means it removed one of the two events that reached this check. The count
  excludes events already removed for a NaN latency or a leading boundary
  with a duration shorter than one sample.
* Use Python zero-based indexing when slicing ``EEG["data"]``.
* Most ``pop_*`` command strings print user-facing values so history can be
  read and reused later.
* ``icachansind`` is normalized to zero-based integer indices after loading a
  MATLAB ``.set`` file, then converted back to one-based values when saving.
* ``chanlocs[i]["urchan"]``, ``event[i]["urevent"]``, ``epoch[k]["event"]``, and
  ``epoch[k]["eventurevent"]`` follow the same rule: zero-based in memory,
  one-based on disk. An event whose ``urevent`` is missing, ``None``, or
  empty is saved without one. The same rule applies to a channel whose
  ``urchan`` is missing, ``None``, or empty. If ``urchanlocs`` contains the
  original channels, an existing ``urchan`` field stays in the file even
  when every index is empty. The other indices are saved as MATLAB doubles.
* With one trial, ``eeg_checkset(EEG, "eventconsistency")`` removes events
  whose ``epoch`` is nonempty text, including ``"1"``. It keeps events with
  numeric 1, NaN, or an empty or missing epoch.
* If events remain after checking and none has a ``urevent`` field,
  ``eeg_checkset`` warns and clears any records in ``EEG["urevent"]``.
  An empty event list leaves the original records unchanged.
* In data with multiple trials, ``eeg_checkset(EEG, "eventconsistency")``
  keeps events whose ``epoch`` is NaN. It sorts them by latency after events
  with numbered epochs and leaves them out of every trial's event list.
  In **Edit event values**, pressing **OK** without edits preserves the
  dataset and adds no history. Editing another event leaves the NaN epoch
  and its sample position unchanged. A direct call to ``pop_editeventvals``
  preserves ``saved``. Storing the edit in the session marks the dataset as
  unsaved.
  When you crop the time range, ``pop_select`` uses the event latency to
  assign a trial. ``eeg_eeg2mne`` also uses latency to assign the trial on
  export. The original event keeps its NaN, but the event imported back
  from MNE has the inferred trial number.
  ``pop_mergeset`` shifts the latency and keeps the NaN.
  With ``clearevents="off"``, ``pop_importepoch`` keeps the event when you
  import only latencies. Copying trial metadata to the event requires a
  valid epoch number.
  ``pop_resample`` drops events with a NaN epoch and updates each trial's
  event list to refer to the remaining events.
  ``eeg_checkset`` removes events with an epoch below 1 or above ``EEG["trials"]``.
* When ``eeg_checkset(EEG, "eventconsistency")`` removes the last event, it
  clears ``eventdescription`` and removes epoch fields whose names start with
  ``event``. It keeps other fields, such as condition labels, when there is
  one epoch record per trial. Otherwise, or if no fields remain, it clears
  ``epoch``. The original ``urevent`` records are preserved. This cleanup
  does not run if the event list was already empty.
* Single-trial datasets have no ``epoch`` structure: ``eeg_checkset`` empties
  it and removes ``event[i]["epoch"]``, as EEGLAB does.
  The optional ``eeg_checkset(EEG, "eventconsistency")`` check first
  removes events whose epoch is below or above 1. Events with epoch 1,
  a missing epoch or NaN pass this check.
  It then sorts the events by ``epoch``, with NaN after numbered epochs, and by
  ``latency``.
* Deleting a dataset empties its ``ALLEEG`` slot (an empty ``{}`` entry) instead
  of shifting later datasets down, so the numbers in the Datasets menu,
  ``CURRENTSET``, and the history stay valid, as in EEGLAB. New datasets fill the
  lowest empty slot. ``pop_delset`` returns a list of the same length, even when
  the last dataset is deleted; the main window and ``eegprep-console`` then drop
  the empty slots at the end of ``ALLEEG``, as EEGLAB's redraw does. Selecting an
  empty slot is not possible: the selection falls back to a remaining dataset, as
  EEGLAB's redraw does.
* Building a STUDY needs contiguous dataset numbers, so creating or editing one
  compacts the empty slots away and renumbers the remaining datasets. EEGLAB's
  ``std_editset`` does the same. Each dataset keeps its own STUDY metadata, and
  your selection follows the dataset it was on rather than the number. Editing a STUDY design, precomputing measures, and
  preclustering leave ``ALLEEG`` untouched, as in EEGLAB.

Deliberate differences from EEGLAB:

* After a delete, EEGPrep selects the nearest remaining dataset at or above the
  deleted number, while EEGLAB always falls back to the lowest-numbered dataset.
  Staying near the deleted dataset is friendlier when you delete from a long list.
* EEGLAB refuses to delete when only one dataset is loaded and tells you to clear
  all datasets instead. EEGPrep deletes it and leaves an empty ``ALLEEG``.
* When you delete a dataset from memory, EEGPrep keeps the current STUDY and
  clears the dataset's row in ``STUDY["datasetinfo"]``. If another dataset
  follows it, the empty row stays in place as ``{}``. Skip empty rows when
  reading ``row["subject"]``. The STUDY returned by ``std_checkset`` omits empty
  rows. If you delete all datasets, EEGPrep keeps the STUDY with no rows.
  The file on disk stays unchanged until you save the STUDY again.

  EEGLAB clears the STUDY if an empty slot remains before another dataset.
  It first offers to save any unsaved changes to the STUDY. If you delete all
  datasets, EEGLAB restores the selected datasets from ``EEG`` when it redraws
  the main window and keeps the STUDY.
* ``pop_saveset`` writes the MATLAB classes EEGLAB expects: integer fields
  become ``double``, boolean masks stay ``logical``, and ``epoch`` event fields
  are cell arrays when any epoch holds more than one event.

For epoched data, ``EEG["data"][:, :, trial_index]`` is zero-based Python
indexing. User-facing epoch and component selectors in GUI dialogs use
one-based values.

Channel Locations
=================

``chanlocs`` is a list-like channel table. Common keys are ``labels``, ``type``,
``theta``, ``radius``, ``X``, ``Y``, ``Z``, ``sph_theta``, ``sph_phi``, and
``sph_radius``. Channel location readers and editors keep the EEGLAB field
names so topographic plotting, interpolation, DIPFIT, ICLabel features, and
STUDY channel measures can share the same metadata.

Use ``pop_chanedit`` or ``pop_readlocs`` when working through interactive
channel-location dialogs. Use ``readlocs`` or direct dictionary updates only
when scripting and you already know the channel table shape you need.

In **Edit > Channel locations**, choose **Read locations** and select a file.
The **File format** list defaults to ``autodetect``, which uses the extension.
For an EGI Cartesian file named ``cap.xyz``, choose the BESA or EGI ``.sfp``
entry. The editor records the format in history so you can repeat the import
with ``pop_chanedit(EEG, "load", ["cap.xyz", "filetype", "sfp"])``.

In Python, pass an empty list to load locations without a dataset. Use
``locs, chaninfo, urchans = pop_chanedit([], "load", "cap.sfp")``.
In ``eegprep-console``, the history command is included automatically, so use
``locs, chaninfo, urchans, command = pop_chanedit([], "load", "cap.sfp")``.
In Python, add ``return_com=True`` for the same four outputs.

Data channels are in ``locs`` and fiducials are in ``chaninfo["nodatchans"]``.
Only ``rplurchanloc`` fills ``urchans`` (``urchanlocs``).

ICA and ICLabel Fields
======================

ICA workflows write the core fields used throughout EEGPrep:

* ``icaweights`` and ``icasphere`` store the unmixing transform.
* ``icawinv`` stores scalp maps.
* ``icaact`` can be cached or recomputed from the decomposition.
* ``reject.gcompreject`` stores component rejection flags.
* ``etc.ic_classification.ICLabel.classifications`` stores ICLabel class
  probabilities in the order Brain, Muscle, Eye, Heart, Line Noise, Channel
  Noise, Other.

Run ``pop_runica`` before ``pop_iclabel``. Use ``pop_viewprops`` or
``pop_prop_extended`` to review component properties, labels, and DIPFIT
projections when available.

STUDY Structure
===============

EEGPrep STUDY dictionaries cover the implemented standalone group-analysis
surface:

* ``datasetinfo`` records dataset membership and metadata.
* ``design`` records independent variables and selected designs.
* ``changrp`` stores channel measure caches such as ERP, spectrum, ERSP, ITC,
  and PAC.
* ``cluster`` stores component measure caches and clustering metadata.

The current implementation keeps measure caches in EEGPrep-owned JSON-safe
structures unless a workflow explicitly writes sidecar data. MATLAB-only LIMO
result files and external FieldTrip STUDY source statistics are explicit
backend boundaries; they are not silently emulated.

History and Replay
==================

The most important EEGLAB workflow is still available: run something from the
GUI, inspect the command, then reuse it in a script.

.. code-block:: python

   EEG, LASTCOM = pop_resample(EEG, 64, return_com=True)
   print(LASTCOM)
   ALLCOM.append(LASTCOM)

Inside ``eegprep-console``, bare calls such as ``pop_resample(EEG, 64)`` can
auto-store the returned dataset in the shared session. Normal Python scripts do
not do that; assign returned values explicitly.

Standalone Runtime Boundary
===========================

The installed EEGPrep package must work without ``src/eegprep/eeglab``. The
vendored EEGLAB tree is a development reference for parity work, not a runtime
dependency. Packaged help, bundled plugin data, montages, ICLabel assets, and
Sphinx documentation are EEGPrep-owned resources.

EEGLAB References Used
======================

The manual structure follows the EEGLAB tutorial site's emphasis on quickstart,
concepts, importing, preprocessing, plotting, STUDY, scripting, and data
structures, while rewriting the content for EEGPrep's Python, Qt GUI, and
``eegprep-console`` behavior.
