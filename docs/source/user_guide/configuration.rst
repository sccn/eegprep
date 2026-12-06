.. _configuration:

=============
Configuration
=============

EEGPrep keeps global options intentionally small. Use explicit function
arguments for preprocessing choices, and use ``EEG_OPTIONS`` only for session,
storage, compatibility, and GUI behavior that really is global.

``EEG_OPTIONS`` is a dictionary, not a configuration object:

.. code-block:: python

   from eegprep import EEG_OPTIONS

   print(dict(EEG_OPTIONS))
   EEG_OPTIONS["option_allmenus"] = 1
   EEG_OPTIONS["option_boundary99"] = 1

Save the previous values when a script changes global options:

.. code-block:: python

   from eegprep import EEG_OPTIONS

   old_options = dict(EEG_OPTIONS)
   try:
       EEG_OPTIONS["option_storedisk"] = 1
       # Load or save datasets here.
   finally:
       EEG_OPTIONS.clear()
       EEG_OPTIONS.update(old_options)

Common Global Options
=====================

.. list-table::
   :header-rows: 1

   * - Key
     - Effect
   * - ``option_allmenus``
     - Show advanced and legacy menu entries in the main GUI.
   * - ``option_storedisk``
     - Keep saved non-current ``ALLEEG`` datasets on disk to reduce memory use.
   * - ``option_saveversion6``
     - Write ``.set`` files in MATLAB v6 format (``1``, the default) or MATLAB
       v7.3 HDF5 format (``0``) when ``pop_saveset`` is called without an
       explicit ``version`` argument.
   * - ``option_boundary99``
     - Treat numeric ``-99`` events as boundary events for ERPLAB-style data.
   * - ``option_computeica``
     - Precompute ICA activations where supported.
   * - ``option_native_dialogs``
     - Use native OS file panels (``1``, the default) or Qt file dialogs
       (``0``) for the current process. ``eegprep-console`` overrides this with
       Qt dialogs unless launched with ``--native-file-dialogs``. On macOS the
       native panel opens as a sheet attached to the requesting window.
   * - ``option_scaleicarms``
     - Scale ICA component activations to RMS microvolt during checkset paths.
   * - ``option_cachesize``
     - STUDY cache size in MB for implemented STUDY measure workflows.

For storage details, see :ref:`large_dataset_storage`.

Set Options From GUI or Console
===============================

Use File > Preferences in the GUI, or call ``pop_editoptions`` from
``eegprep-console``:

.. code-block:: python

   from eegprep import EEG_OPTIONS, pop_editoptions

   com = pop_editoptions(option_allmenus=1, option_boundary99=1)
   pop_editoptions("option_storedisk", 1)
   print(com)
   print(EEG_OPTIONS["option_allmenus"])

In a shared GUI/console session, the menu refresh uses the same
``EEG_OPTIONS`` dictionary.

Pass ``native_file_dialogs=True`` or ``False`` to ``eeglab()`` or ``gui()`` to
override the global option for that window. The override also applies to file
panels opened from nested GUI callbacks. GUI preferences are saved to
``~/.eegprep/options.json`` and loaded on the next GUI/console launch. This is
an EEGPrep file; it does not modify MATLAB's ``eeg_options.m``. Cancel leaves
both the current options and the file unchanged. Scripted changes stay in the
current process unless you pass ``persist=True`` to ``pop_editoptions``.
Importing ``pop_editoptions`` does not load preferences or change
``EEG_OPTIONS``. A fresh ``eeglab()``/``gui()`` launch or ``eegprep-console``
loads the file. Constructing windows or workspaces directly, or opening a GUI
with an existing session, preserves scripted in-process options. The console's
``gui()`` and ``eeglab()`` commands automatically use its existing session.

The dialog follows the memory-options layout and exposes working controls for
storing inactive datasets on disk, writing files in MATLAB v6.5 format,
boundary events, and native file dialogs.

Preferences leaves out the EEGLAB options that have no meaning in Python:
two-file saving (EEGPrep saves a dataset in one file), the switch for saving
fields as individual variables (always on), memory-mapped arrays, single
precision, the EEG object, RMS scaling of ICA activities (always on), Show
advanced options, plugins pending approval, HTML in graphics, the MATLAB
toolbox switch, and Show all menu items from previous EEGLAB versions. Set
``option_allmenus`` from a script to show the legacy menu entries.
Their keys stay in ``EEG_OPTIONS`` with their defaults, so EEGLAB scripts and
saved option files still load, but ``pop_saveset`` and ``pop_loadset`` no
longer read ``option_savetwofiles`` or ``option_memmapdata``. To write a
``.set`` header plus ``.fdt`` sidecar, pass ``savemode="twofiles"``. To
memory-map a sidecar, pass ``memmap=True`` to ``pop_loadset``.

Some preferences are visible but disabled because their global switches are
not connected to EEGPrep workflows: STUDY parallel processing (off by default,
as EEGPrep would use Python multithreading rather than MATLAB's parallel
toolbox), ICA precomputation, remembered folders, startup update checks, and
STUDY cache size. Their registry values are retained for scripts,
but changing those values does not change runtime behavior. Use explicit
processing arguments where available and Help > Check for EEGPrep updates for
a manual update check.

Preprocessing Parameters
========================

Most analysis choices are ordinary function arguments. This keeps scripts
readable and prevents hidden global state from changing scientific results.

.. code-block:: python

   from pathlib import Path

   from eegprep import pop_clean_rawdata, pop_eegfiltnew, pop_loadset, pop_resample

   EEG = pop_loadset(Path("sample_data") / "eeglab_data.set")

   EEG, filter_com = pop_eegfiltnew(
       EEG,
       locutoff=1,
       hicutoff=40,
       plotfreqz=False,
       return_com=True,
   )
   EEG, resample_com = pop_resample(EEG, 64, return_com=True)
   EEG, clean_com = pop_clean_rawdata(
       EEG,
       FlatlineCriterion=5,
       ChannelCriterion=0.8,
       LineNoiseCriterion=4,
       Highpass=(0.25, 0.75),
       BurstCriterion=20,
       WindowCriterion=0.25,
       return_com=True,
   )

   history = [filter_com, resample_com, clean_com]

The same rule applies to ICA, ICLabel, and BIDS preprocessing. ICLabel needs the
``iclabel`` extra (``uv add "eegprep[iclabel]"``):

.. code-block:: python

   from eegprep import bids_preproc, pop_iclabel, pop_runica

   EEG, ica_com = pop_runica(EEG, icatype="picard", gui=False, return_com=True)
   EEG, label_com = pop_iclabel(EEG, "default", return_com=True)

   bids_preproc(
       "/path/to/bids-root",
       OutputDir="/path/to/bids-root/derivatives/eegprep",
       Subjects=["01"],
       Tasks=["rest"],
       WithInterp=True,
       WithICA=False,
       NumJobs=1,
   )

Reusable Presets
================

Represent lab presets as plain dictionaries and pass them explicitly:

.. code-block:: python

   CLEANING_PRESETS = {
       "resting": {
           "FlatlineCriterion": 5,
           "ChannelCriterion": 0.8,
           "LineNoiseCriterion": 4,
           "Highpass": (0.25, 0.75),
           "BurstCriterion": 20,
           "WindowCriterion": 0.25,
       },
       "erp": {
           "FlatlineCriterion": 5,
           "ChannelCriterion": 0.85,
           "LineNoiseCriterion": 4,
           "Highpass": (0.1, 0.5),
           "BurstCriterion": 20,
           "WindowCriterion": 0.25,
       },
   }

   EEG, com = pop_clean_rawdata(EEG, **CLEANING_PRESETS["resting"], return_com=True)

Keep these preset dictionaries in your lab package, notebook, or analysis repo
so parameter changes are version-controlled with the study.

When to Use Which Surface
=========================

.. list-table::
   :header-rows: 1

   * - Need
     - Use
   * - Change menu visibility or storage behavior
     - ``EEG_OPTIONS`` or ``pop_editoptions``.
   * - Change filtering, cleaning, resampling, ICA, ICLabel, or BIDS behavior
     - Explicit function arguments.
   * - Record replayable commands
     - ``return_com=True`` and keep the returned command strings.
   * - Share settings across scripts
     - A normal Python dictionary or module constant in your analysis code.
   * - Use the same state model as the GUI
     - ``EEGPrepSession``; see :ref:`gui_console_session`.

Troubleshooting
===============

Option Did Not Affect a Processing Step
---------------------------------------

Check whether the function actually reads ``EEG_OPTIONS``. Most processing
functions are configured through explicit keyword arguments.

Memory-Mapped Loading Did Not Happen
------------------------------------

Memory mapping applies to two-file ``.set``/``.fdt`` datasets and is asked for
with ``pop_loadset(..., memmap=True)``; ``option_memmapdata`` is not read. Save
with ``savemode="twofiles"`` first, then load with ``memmap=True``.

Menu Entries Did Not Change
---------------------------

``option_allmenus`` is not in Preferences. Scripted changes apply on the next
GUI refresh. A saved menu choice is restored on restart.
