.. _bids_workflow:

=============
BIDS Workflow
=============

EEGPrep can load BIDS EEG files, export EEGPrep datasets into a small
BIDS-style folder, and run the bundled BIDS preprocessing helper across a BIDS
root. This page uses the checked-in ``sample_data`` files where EEGPrep can
create a tutorial folder locally, and it uses ``/path/to/bids-root`` whenever
you must provide a real lab BIDS dataset.

The repository does not ship a complete BIDS study. For a real analysis, start
with a BIDS-valid dataset from your lab and validate it with the BIDS Validator
before batch preprocessing.

BIDS EEG Layout
===============

A typical EEG BIDS dataset stores one raw data file plus sidecars for each
recording:

.. code-block:: text

   dataset/
   |-- dataset_description.json
   |-- participants.tsv
   `-- sub-01/
       `-- eeg/
           |-- sub-01_task-rest_run-01_eeg.set
           |-- sub-01_task-rest_run-01_eeg.fdt
           |-- sub-01_task-rest_run-01_channels.tsv
           |-- sub-01_task-rest_run-01_events.tsv
           |-- sub-01_run-01_electrodes.tsv
           |-- sub-01_run-01_coordsystem.json
           `-- sub-01_task-rest_run-01_eeg.json

EEGPrep's BIDS loader supports EEGLAB ``.set``/``.fdt``, BrainVision
``.vhdr``, EDF, and BDF EEG files. Sidecars can replace or merge metadata,
events, and channel information into the returned EEG dictionary.

BrainVision headers, including multiplexed and vectorized binary data, are
read with ``pop_loadbv``. Each channel uses the text in the ``reference`` column
of ``channels.tsv`` unless the column is absent or the cell is blank or ``n/a``,
in which case it keeps the reference from the file. The dataset uses the first
channel's reference or ``common`` if that channel has none. The sidecar
``EEGReference`` value is kept
in ``EEG["etc"]["BIDS"]``. ``report["ImporterUsed"]`` is ``"pop_loadbv"`` for
these files.

EDF and BDF recordings are decoded by EEGPrep itself, with the calibration and
events of ``pop_biosig``, and need no optional library.
``report["ImporterUsed"]`` is ``"read_edf_bdf"`` for these files. The
records of an EDF+D or BDF+D recording with gaps are joined as in EEGLAB,
with a ``boundary`` event at each gap (kept unless ``events.tsv`` replaces
the events of the file, the default), and channels at different sampling
rates are repeated up to their common rate. The dataset uses the first
channel's reference or ``common`` if that channel has none. The sidecar
``EEGReference`` value is kept in ``EEG["etc"]["BIDS"]``.

BIDS sidecars are decoded as UTF-8, and a leading UTF-8 BOM is removed. A TSV
that is not valid UTF-8 is decoded as Latin-1, so each byte keeps its Unicode
code point. The byte ``0xB5`` in a ``channels.tsv`` units field stays µ. JSON
that is not UTF-8 is rejected.

Create a Small Tutorial Export
==============================

Use ``pop_exportbids`` when you want a local folder to inspect the path layout
without downloading a public BIDS dataset:

.. code-block:: python

   from pathlib import Path

   from eegprep import bids_list_eeg_files, pop_exportbids, pop_load_frombids, pop_loadset

   EEG = pop_loadset(Path("sample_data") / "eeglab_data.set")
   export_root = Path("tutorial_outputs") / "bids_demo"
   export_root.mkdir(parents=True, exist_ok=True)

   bids_root = pop_exportbids(EEG, export_root, subject="01", task="tutorial")
   eeg_files = bids_list_eeg_files(bids_root)
   print(eeg_files)

   EEG = pop_load_frombids(eeg_files[0])
   print(EEG["setname"], EEG["nbchan"], EEG["pnts"], EEG["srate"])

The export writes ``dataset_description.json``, ``README``, ``participants.tsv``,
an EEGLAB ``.set``, ``*_channels.tsv``, ``*_events.tsv``, ``*_electrodes.tsv``,
``*_coordsystem.json``, and ``*_eeg.json``. ``events.tsv`` uses ``onset``,
``duration``, ``sample``, and ``value``. ``sample`` is ``latency - 1`` (zero
based) and keeps decimals the way MATLAB ``num2str`` writes them, so latency
``129.00875`` is written ``128.0087``. ``value`` is the event type, written
the way MATLAB ``num2str`` does, so a numeric type ``1`` stays ``1``. A
``trial_type`` column is added only when the dataset events already have that
field. The electrodes and coordinate-system file names omit ``task-`` and
``desc-``.

A direct ``pop_exportbids(EEG, folder)`` call writes that one dataset from
memory. The File menu imports BIDS but does not export it. From a script or
``eegprep-console``, ``pop_exportbids(EEG, gui=True)`` opens the output-folder
dialog. ``pop_exportbids(ALLEEG, gui=True, require_study=True, study=STUDY)``
exports every dataset of a loaded study and refuses to run without one, as
EEGLAB's menu does. Each dataset is written under ``EEG.subject``, or the
study's ``datasetinfo`` subject when the dataset subject is empty. One dataset with neither set uses
the ``subject`` argument. ``createids=True`` replaces the unique subjects
with ``sub-001``, ``sub-002``, and so on, and ``participants.tsv`` has one
row per subject. Numeric session and run values are written without padding
(``ses-1``, ``run-2``), while text labels such as ``"01"`` are kept as they
are. The export dialog records a command you can run again in
``eegprep-console``. EEGLAB leaves that history command empty. Importing a
BIDS folder copies each dataset into ``derivatives/eeglab`` and returns
``(STUDY, ALLEEG)``. A single file still returns that dataset.
With BIDS metadata enabled, ``EEG["subject"]`` holds the BIDS folder name,
such as ``sub-02``, and ``EEG["etc"]["BIDS"]["subject"]`` holds the label ``02``.
The import field "Import only the following participant indices" takes 1-based positions in
``participants.tsv`` (or in the sorted ``sub-*`` folders when that file is
missing), such as ``2`` or ``1 2``. ``pop_importbids(..., subjects=[1, 2])``
uses that same list, including when the dialog's history command is run again.
For subjects, sessions, runs, tasks and recordings, a NumPy array selects
the same files as a list with the same values.
The event type menu lists columns from visible event tables, with ``value``
first. The menu shows one ``trial_type`` choice for ``trial_type`` and ``type``
in any letter case. Choosing it reads ``trial_type`` from each file or
``type`` if that file has no ``trial_type`` column.
Quoted column names appear as the importer reads them.
EEGLAB filters timing and stimulus metadata when it returns from scanning
a subdirectory. EEGPrep applies the same filter at the dataset root, so
``onset`` and ``duration`` stay out of the menu at every level. With no event
type column, BIDS event import starts unchecked and the menu shows ``n/a``.
A folder import records ``[STUDY ALLEEG] = pop_importbids(...)`` and does not
pass ``return_study``. Options given as arguments are recorded too, except
``dtype``, ``numeric_null``, ``verbose``, and ``return_report``. A session,
task, or recording chosen by number is recorded by name, as EEGLAB needs.
Running that command again rebuilds the same study.
``bidstask`` accepts one task name or a list of task names. The study task is
that name, or those names joined by a comma and a space. ``tasks`` is another
name for ``bidstask`` that selects the same files and sets the same study task,
and ``bidstask`` is used when both are given.

To import a session, use ``pop_importbids(root, sessions="ses-pre")``.
The short label ``"pre"`` also works. To select several sessions, pass a
list such as ``sessions=["ses-pre", "ses-post"]``. Both script and dialog
history use the folder names, even for one session (``'sessions', {'ses-pre'}``).
This lets EEGLAB replay the selection.

``pop_importbids`` sets ``EEG["session"]`` to the position of the session
folder among all of the participant's ``ses-*`` folders, sorted by name
and numbered from 1. It reads ``EEG["run"]`` from the filename. Both
numbers appear in ``STUDY["datasetinfo"]``. The original session label
stays in ``EEG["etc"]["BIDS"]["session"]``. Derivatives keep the source
layout, either ``sub-XX/ses-YY/eeg`` or ``sub-XX/eeg``.

With ``ses-post`` and ``ses-pre``, selecting only ``sessions=["pre"]`` still
gives session 2. EEGLAB numbers sessions after filtering, so it gives
session 1.

Like EEGLAB, EEGPrep assigns session 1 when there is no session folder
and run 1 when there is no run label. These defaults replace any values
stored in the file.

``pop_exportbids`` writes the ``ses-`` folder and label only if at least one
subject has multiple sessions. It writes the ``run-`` label only if at
least one subject has multiple runs. Each rule applies to the whole study.
For example, if every subject has only ``ses-02`` and ``run-03``, the export
omits both labels.

A blank session becomes the position of the dataset among those of its
subject, numbered from 1, and a blank run becomes 1.

This export is useful for learning EEGPrep's BIDS file handling. It is not a
replacement for a curated experimental BIDS dataset with full study metadata.

List Files in a Real BIDS Root
==============================

Use ``bids_list_eeg_files`` to discover supported EEG recordings:

.. code-block:: python

   from eegprep import bids_list_eeg_files

   files = bids_list_eeg_files(
       "/path/to/bids-root",
       subjects=["01", "02"],
       tasks=["rest"],
   )

   for filename in files:
       print(filename)

The function returns file paths as strings. Query values use raw BIDS
identifiers such as ``"01"`` and ``"rest"``, not prefixed values such as
``"sub-01"`` or ``"task-rest"``. A NumPy array of labels or indices selects
the same files as a list.

By default, ``bids_list_eeg_files`` ignores a filter if none of the remaining
EEG files has that entity. For example, ``runs=["1"]`` returns both files
in a dataset with two recordings and no run labels. Set
``ignore_missing_entities=False`` to return an empty list in that case.
``pop_importbids`` uses this setting and raises an error before writing any
files if the filters match no recording.

Load One BIDS EEG File
======================

``pop_load_frombids`` takes a concrete EEG data-file path, not a root/query
combination:

.. code-block:: python

   from eegprep import pop_load_frombids

   EEG, report = pop_load_frombids(
       "/path/to/bids-root/sub-01/eeg/sub-01_task-rest_run-01_eeg.set",
       bidsmetadata=True,
       bidschanloc=True,
       bidsevent="replace",
       return_report=True,
   )

   print(report["ImporterUsed"])
   print(EEG["nbchan"], EEG["pnts"], EEG["srate"])

Common loading options:

.. list-table::
   :header-rows: 1

   * - Option
     - Use
   * - ``bidsmetadata=True``
     - Apply metadata from BIDS sidecars to the EEG dictionary. An
       ``_eeg.json`` file applies when it has the recording's full ``desc-``
       label, hash included, or no ``desc-`` label.
   * - ``bidschanloc=True``
     - Apply BIDS channel metadata and coordinates when available. Coordinates
       from ``*_electrodes.tsv`` also fill in a ``.set`` file that has channel
       labels but empty positions.
   * - ``bidsevent="replace"``
     - Replace file events with events from the BIDS sidecar. Use ``"merge"``,
       ``"append"``, or ``False`` when your dataset needs a different policy.
   * - ``eventtype="value"``
     - Choose the column in ``events.tsv`` that supplies event labels.
       If you omit ``eventtype``, the importer looks for ``value`` first,
       then ``trial_type``. If you request a column other than ``type``
       and the table lacks ``trial_type``, the importer first renames
       ``type`` to ``trial_type``. This lets ``eventtype="trial_type"`` use
       those values as labels. If the requested column is still missing,
       labels come from ``type`` when the table contains both ``type`` and
       ``trial_type``. Otherwise the labels are empty.
   * - ``infer_locations=None``
     - Infer locations only when no channel locations are present. Pass
       ``True``, ``False``, or a montage filename for explicit behavior.

A channel with no electrode coordinates, including a channel missing from
``electrodes.tsv``, keeps empty numeric location fields. ``chaninfo``
``plotrad`` and ``shrink`` are empty arrays when the file does not set them.
Saving the dataset and loading it again keeps those empty values.

A recognized type name in a channel label overrides the type in
``channels.tsv``, regardless of case. For example, ``EOG1`` is imported as
``EOG`` even when listed as ``EEG``. This means that ``bids_preproc`` with
``OnlyModalities=["EEG"]`` excludes it. A standard electrode label such as
``Cz`` keeps its assigned type and defaults to ``EEG`` only if the type is missing.
When the loader looks up missing positions, it searches the shortened label
described below, so ``Fp1-EOG1`` stays ``EEG``. With existing positions, with lookup
disabled, or for EGI recordings, the full label counts and ``Fp1-EOG1`` becomes ``EOG``.

Electrode positions end in EEGLAB's ALS frame (``+X`` nose, ``+Y`` left, ``+Z`` up).
When no unit is given, EEGPrep uses the largest absolute coordinate to guess
the unit (m below 0.2, cm from 0.2 to below 20, mm from 20 to below 200)
and warns without changing existing locations at 200 or above.
``EEGCoordinateSystem`` is read by the orientation the BIDS coordinate-systems appendix gives it:
``EEGLAB``, ``EEGLAB-HJ``, ``CTF``, ``4DBti`` and ``KitYokogawa`` are already ALS,
and ``CapTrak`` and the template spaces such as ``MNI305`` are RAS and are rotated.
Names match without regard to case, any name with ``EEGLAB`` in it is ALS,
and an ``EEGCoordinateSystemDescription`` of ``EEGLAB`` is read as ALS whatever the system says.
``Other``, a name the appendix does not list, or no name leaves the locations unset and adds a warning to the import report;
with ``infer_locations=None``, locations are then inferred from the channel labels when no channel has one.

When no channel has a position and location lookup runs, the loader removes
the first hyphen and everything after it from each channel label, even if
the channel has no montage match. Select ``Cz-REF`` as ``Cz`` after lookup.
The suffix stays when lookup is disabled or positions already exist, even
if you request a new montage. It also stays when the loaded BIDS metadata
contains ``EGI`` in ``Manufacturer`` or ``GES`` in ``ManufacturersModelName``,
regardless of case.

``pop_load_frombids`` converts each event ``onset`` in seconds to a latency
of ``onset × sampling rate + 1``. An onset between samples keeps its fractional
latency. For example, 0.015 seconds at 100 Hz gives a latency of 2.5.
If the events file provides a ``sample`` column, the loader uses it instead and
stores each event's ``latency`` as ``sample + 1``, keeping decimals so
``128.0087`` loads as ``129.0087``.
When timing comes from ``onset``, the loader skips rows with a missing onset.
If the table has only a header or no usable rows, the default
``"replace"`` mode removes the recording's events and warns if it removes
any. The original events in ``urevent`` remain available.
In ``"merge"`` and ``"append"`` modes the table adds nothing.
Use ``bidsevent=False`` to ignore the table and keep the recording's events.

With ``bidsevent="merge"``, the loader keeps the recording's events. It adds
a table event unless an existing event has the same type and a latency
within 0.5 sample. This absorbs rounded ``onset`` values in seconds without
rounding the stored latencies, though millisecond onsets above 1000 Hz can
exceed 0.5 sample and still be doubled.

When you import BIDS events, ``EEG["urevent"]`` keeps the imported rows in
``events.tsv`` order, after the recording's events in ``"merge"`` and
``"append"`` modes. ``EEG["event"]`` is sorted by latency, with ties in their
original order. Each ``event["urevent"]`` points to the original row, counting
from 0 in EEGPrep and 1 in EEGLAB.

BIDS event ``duration`` is in seconds. ``pop_load_frombids`` stores each
event's ``duration`` as that value times the sampling rate, including zero
and fractional sample counts. A missing duration stays missing.

If ``events.tsv`` contains at least one ``sample`` value, each event keeps a
``sample`` field. The loader adds one to each value so that samples count
from 1, like ``latency``. An ``n/a`` row has an empty ``sample`` field. If the
column is absent or contains only ``n/a``, events have no ``sample`` field.

On a dataset whose ``dataset_description.json`` sets ``DatasetType`` to
``"derivative"``, ``pop_load_frombids`` stores derivative entities such as
``desc`` in ``EEG["etc"]["BIDS"]`` and prefers sidecars with the same ``desc``
before falling back to shared sidecars.

Preprocess a BIDS Dataset
=========================

``bids_preproc`` can process one EEG file or every supported file under a BIDS
root.

The dataset root is the folder that holds ``dataset_description.json``.
``bids_preproc`` treats a dataset stored under another dataset's ``derivatives/``
folder as a separate dataset. That dataset needs its own
``dataset_description.json``. Without it, ``bids_preproc`` stops with an error
when you pass one of its recordings.

Use capitalized option names for the current EEGPrep API:

.. code-block:: python

   from eegprep import bids_preproc

   bids_preproc(
       "/path/to/bids-root",
       OutputDir="/path/to/bids-root/derivatives/eegprep",
       Subjects=["01", "02"],
       Tasks=["rest"],
       SamplingRate=128,
       Highpass=(0.25, 0.75),
       ChannelCriterion=0.8,
       LineNoiseCriterion=4.0,
       BurstCriterion=20,
       WindowCriterion=0.25,
       WithInterp=True,
       WithICA=False,
       WithICLabel=False,
       SkipIfPresent=True,
       NumJobs=1,
   )

Important processing options:

.. list-table::
   :header-rows: 1

   * - Option
     - Use
   * - ``OutputDir``
     - Destination for derivative files. The default is ``{root}/derivatives/eegprep``,
       where ``{root}`` is the dataset root. A single folder name, with or without a
       trailing separator, goes under ``{root}/derivatives/``. Paths starting with
       ``derivatives/`` start at the dataset root. Other relative paths, including
       ``.``, ``..`` and ``./eegprep``, start in the current working directory.
       Windows accepts both slash styles. Absolute paths are used as given.
       To protect raw files, EEGPrep rejects the input dataset root as a
       destination. It also rejects a folder if its ``derivatives/`` directory
       is or contains the input dataset, even without a
       ``dataset_description.json``.
   * - ``Subjects`` / ``Sessions`` / ``Runs`` / ``Tasks``
     - Filter which BIDS files are processed.
   * - ``SamplingRate``
     - Resample final data when set.
   * - ``Highpass``
     - Initial drift-removal transition band, or ``"off"``.
   * - ``FlatlineCriterion``, ``ChannelCriterion``, ``LineNoiseCriterion``
     - Channel cleaning criteria.
   * - ``BurstCriterion`` and ``WindowCriterion``
     - ASR repair/rejection and final window rejection criteria.
   * - ``OnlyModalities``
     - Filter each row by its own channel type even when labels repeat.
   * - ``WithInterp``
     - Restore removed channels after cleaning. EEGPrep skips interpolation
       if labels repeat before cleaning (for example, ``Fp1-F7`` and
       ``Fp1-F3`` both become ``Fp1``) or if a cleaned channel label is
       missing from the original recording. It keeps the remaining channels,
       warns and records the reason in the report. If a saved file still
       uses older labels such as ``Cz-REF``, rerun with ``SkipIfPresent=False``
       to rebuild it.
   * - ``WithICA`` / ``ICAAlgorithm`` / ``WithPicard``
     - Run ICA after cleaning. Use this only when the data length and runtime
       budget are appropriate.
   * - ``WithICLabel``
     - Classify components after ICA and remove those with a Muscle or Eye
       probability above 0.9 without prompting. Needs the ``iclabel`` extra
       (``uv add "eegprep[iclabel]"``).
   * - ``ReturnData``
     - Return final EEG dictionaries instead of only writing derivatives. This
       can use substantial memory for large studies.
   * - ``MinimizeDiskUsage``
     - When ``WithICLabel=True``, the default (``True``) omits the separate ICA
       file (``desc-picard``). Set ``MinimizeDiskUsage=False`` to keep it.
       On a rerun, EEGPrep repeats ICA for each recording missing that file.
   * - ``NumJobs`` / ``ReservePerJob``
     - Control multiprocessing. Use an ``if __name__ == "__main__":`` guard in
       scripts that launch multiple processes.

By default, each stage uses one ``desc-`` entity, such as ``desc-cleaned`` or
``desc-final``. If the input already has a ``desc-`` entity, ``bids_preproc``
appends the stage label to it. For example, ``desc-preproc`` becomes
``desc-preprocfinal`` in the final output. The events, channels, electrodes,
coordinate system and EEG sidecars of such an input carry the same label as the
data file, and each saved stage has its own. Without a ``desc-`` entity in the
input, one set of sidecars, written for the last stage, applies to all stages.

If two recordings would share an output path, ``bids_preproc`` raises a
``ValueError`` naming both inputs and the path before processing them.
Paths that differ only by case count as shared, because most macOS and
Windows disks store them as one file.
The check also covers EEG recordings in the same folder that you did not
select, even when stage names use another key such as ``acq-``. It includes
disabled stages because earlier runs may have saved their outputs.

For example, with ``FinalDesc="desc-rawfinal"``, the final output for
``desc-preproc`` has the same name as the output of ``desc-preprocraw`` with the
default label ``desc-final``. In these cases, choose distinct stage labels.

A stage label of ``desc-report`` can also give the processing report the name of
the recording's own EEG sidecar. ``bids_preproc`` then stops too. Choose another
label or set ``ReportDir``.

Both folder calls and single recording calls write a derived
``dataset_description.json`` to ``OutputDir``. A folder call replaces any
existing ``dataset_description.json``, while a single recording call keeps an
existing file unchanged so ``IsEpoched`` and ``GeneratedBy`` reflect the call
that wrote it. A single recording call skips this file when ``OutputDir``
contains the recording but not the dataset root. This includes a subject
folder reached through a symbolic link. If the output folder is read only,
EEGPrep logs the permission error and can still load saved results.

With ``UseHashes=True``, ``FinalDesc`` and ``StageNames`` are not part of the
hash. A new label for a later stage reuses the saved files of the earlier
stages, and the renamed stage is written under its new label. With ICLabel, the
ICA file is saved only when ``MinimizeDiskUsage=False``. Without it, the ICA can
run again.

For exploratory runs, start with one subject, ``NumJobs=1``, and
``ReturnData=False``. Then inspect the derivative files and reports before
expanding to the full dataset.

When preprocessing a dataset folder that also contains other modalities (such
as ``ieeg``, ``meg``, or ``beh``), their ``channels``, ``events``, and
``electrodes`` files are copied unchanged into the derivatives. Shared EEG
``channels``, ``events``, and ``electrodes`` files are not copied because each
processed EEG recording gets its own rewritten files.

With ``UseHashes=True``, the hash covers processing options. It ignores recording
selection (``Subjects``, ``Sessions``, ``Runs``, ``Tasks``), file locations
(``OutputDir``, ``ReportDir``, ``IntermediateDir``), extra file settings
(``WithReport``, ``SaveIntermediateStages``, ``MinimizeDiskUsage``) and run settings
(``NumJobs``, ``ReservePerJob``, ``SkipIfPresent``, ``ReturnData``). By default,
``bids_preproc`` skips completed recordings without writing new reports or stage
files. Set ``SkipIfPresent=False`` to recompute them and write the requested files.

When cleaning leaves a recording with no samples, ``bids_preproc`` omits that
recording from the derivative ``.set`` outputs and from the returned list
instead of stopping in later stages such as ICA or epoching. Its report JSON
records an ``Excluded`` entry with the reason and marks the remaining stages as
``Skipped``. When ``WithReport=True`` on a BIDS root folder, ``bids_preproc``
also writes the omitted relative paths to ``excluded_recordings.json`` inside
``OutputDir`` (or ``OutputDir/ReportDir`` when ``ReportDir`` is set). With
``WithReport=False``, neither file is written or updated.

Later runs with ``SkipIfPresent=True`` leave out a recording whose report
contains ``Excluded``, unless a run in between saved a cleaned file with data.
Pass ``SkipIfPresent=False`` to force a new try, for example after changing the
cleaning options.

When such a forced run leaves out a recording that an earlier run had kept, it
removes the earlier ``desc-cleaned``, ``desc-picard``, ``desc-iclabel``,
``desc-epoch`` and ``desc-final`` files, so that its rejected samples are not used
again. The ``.tsv`` and ``.json`` files of that earlier run stay in the output
folder. If the input name has a ``desc-`` label, those of the ICA, ICLabel, epoch
and final files are removed with them. Check ``excluded_recordings.json`` before
you load derivative files for a group analysis.

Batch Script Pattern
====================

Keep paths and options explicit in lab scripts:

.. code-block:: python

   from pathlib import Path

   from eegprep import bids_list_eeg_files, bids_preproc

   bids_root = Path("/path/to/bids-root")
   output_root = bids_root / "derivatives" / "eegprep"

   files = bids_list_eeg_files(str(bids_root), subjects=["01"], tasks=["rest"])
   if not files:
       raise RuntimeError("No matching BIDS EEG files were found.")

   bids_preproc(
       str(bids_root),
       OutputDir=str(output_root),
       Subjects=["01"],
       Tasks=["rest"],
       WithInterp=True,
       WithICA=False,
       SkipIfPresent=True,
   )

Load Derivatives
================

Derivative files written as EEGLAB ``.set`` files can be loaded directly with
``pop_loadset``. To load the derivative folder's BIDS sidecars, the folder
needs its own ``dataset_description.json``, which ``bids_preproc`` writes.
Use ``bids_list_eeg_files`` plus ``pop_load_frombids``:

.. code-block:: python

   from eegprep import bids_list_eeg_files, pop_load_frombids

   derivative_files = bids_list_eeg_files("/path/to/bids-root/derivatives/eegprep")
   EEG = pop_load_frombids(derivative_files[0])

Each processed recording's ``*_eeg.json`` sidecar takes ``PowerLineFrequency``
from the input dataset, including shared JSON files above the recording, and
writes ``"n/a"`` only when the dataset does not give a value. To update
derivatives written by an older version, run ``bids_preproc`` again with
``SkipIfPresent=False``.

GUI and Console Workflow
========================

To import a BIDS folder into a shared GUI and console session, start EEGPrep with:

.. code-block:: bash

   uv run eegprep-console

Choose **File > Import BIDS folder to STUDY**, select the folder, and confirm
the import options, including which events column supplies the EEG event type.
The resulting STUDY, datasets, selection, and command history are available
in the console.

To export BIDS data, call ``pop_exportbids`` from Python or the console.
For metadata editing and validation, import ``pop_taskinfo``, ``pop_participantinfo``,
``pop_eventinfo``, or ``validate_bids`` from ``eegprep.plugins.EEG_BIDS.bids_tools``.
The three editors open their dialog when called with ``gui=True``, for example
``pop_taskinfo(EEG, gui=True)``.

Troubleshooting
===============

No Files Found
--------------

If ``bids_list_eeg_files`` returns an empty list:

* pass the BIDS root or a path inside that BIDS tree;
* use raw identifiers such as ``"01"`` rather than ``"sub-01"``;
* check that EEG data files end in ``.set``, ``.vhdr``, ``.edf``, or ``.bdf``;
* confirm that files use the BIDS ``suffix-eeg`` naming pattern.

Derivative Folder Rejected
--------------------------

``bids_list_eeg_files`` and a folder call of ``bids_preproc`` raise
``ValueError`` when you pass a path inside another dataset's ``derivatives/``
tree that is not marked as its own dataset. Add a ``dataset_description.json``
file to the root of that derivative folder so EEGPrep treats it as a dataset of
its own. ``bids_preproc`` normally writes this file to ``OutputDir``.

Wrong Events or Labels
----------------------

Use ``return_report=True`` with ``pop_load_frombids`` and inspect the report.
Then adjust ``bidsevent`` or ``eventtype``. For example, set
``bidsevent=False`` to keep events stored in the raw EEG file, or set
``eventtype="trial_type"`` when the condition label lives in ``trial_type``
and the file also has a ``value`` column. The default column is ``value``.

Batch Job Uses Too Much Memory
------------------------------

Start with ``NumJobs=1`` and ``ReturnData=False``. Add ``ReservePerJob`` only
after a serial run shows the peak RAM needed for one dataset. Avoid enabling ICA
or ICLabel until the cleaning-only derivative workflow is correct.

Damaged Final Files
-------------------

With ``ReturnData=True``, if ``bids_preproc`` cannot read a ``desc-final`` file
after an interrupted write, it rebuilds the file from earlier results and
continues with the next recording. This repair keeps the existing
``desc-epoch`` file, unless cleaning, ICA or ICLabel has to run again too: the
``desc-epoch`` file is then rebuilt as described in the next section. The
repair does not replace a file that it has no permission to read, or a MATLAB
v7.3 file that another program is writing. With ``ReturnData=False``,
``bids_preproc`` checks the header and that the sample file exists, and repairs
the ``desc-final`` file in the same way. It does not read the samples, so it
cannot detect damaged ones.

Stale Derivative Results
------------------------

``SkipIfPresent=True`` skips files that already have matching derivatives. When
changing preprocessing parameters, either remove the old derivative folder, set
``SkipIfPresent=False``, or enable ``UseHashes=True`` so parameter changes are
reflected in intermediate file names.

The next run rebuilds a stage if its header is truncated or its external
samples are missing. If a ``.set`` file stores its own samples, the pipeline
reuses it even when the header still names an old ``.fdt`` file.

When cleaning, ICA or ICLabel runs again for a recording, ``bids_preproc``
removes its matching files for later stages and rebuilds the stages you
requested. For example, if you delete the ``desc-cleaned`` files, the next run
repeats cleaning and removes the old ICA and ICLabel files, even if you do not
request those stages. Deleting other stage files does not always start a
rebuild. To repeat everything, set ``SkipIfPresent=False``.

If one of these later ``.set`` files or its ``.fdt`` file cannot be read, for
example because of its access rights, ``bids_preproc`` removes none of the later
files and stops that recording with an error in its report. An unreadable
``.fdt`` file is also kept when no ``.set`` file uses it, but the other later
files are removed. The recording then stops only if a stage you requested would
replace that ``.fdt`` file.

With either setting, if another program holds a write lock on a later
MATLAB v7.3 ``.set`` file, ``bids_preproc`` keeps all later files and reports
the recording as failed. Close the file in the other program and run again.
Other ``.set`` formats do not carry this lock.

If another program holds a write lock on an optional MATLAB v7.3 stage file
in ``IntermediateDir``, ``bids_preproc`` keeps the file, logs its path as an
error and continues processing the recording. To save that stage, close the
file and run again with ``SkipIfPresent=False``.

If ``bids_preproc`` cannot read an optional stage's ``.set`` or ``.fdt`` file,
it keeps the stage files, logs the unreadable path as an error and continues
processing for either value of ``SkipIfPresent``. To save that stage, restore
read access and run again with ``SkipIfPresent=False``.
