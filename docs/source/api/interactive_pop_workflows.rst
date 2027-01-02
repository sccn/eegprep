.. _api_interactive_pop_workflows:

Interactive Pop Workflows
=========================

Dialog height follows the number of rows, the platform font, and the controls
in each row. Long forms scroll within the available screen height, keeping
the confirmation buttons visible. Multiline editors expand to fit longer notes.
Fifteen dialogs (``pop_resample``, ``pop_rmbase``, ``pop_reref``, ``pop_autorej``,
``pop_eegthresh``, ``pop_rejspec``, ``pop_plottopo``, ``pop_firws``,
``pop_dipfit_gridsearch``, the version choice of ``pop_iclabel``, ``pop_select``,
``pop_editeventfield``, ``pop_selectevent``, ``pop_chanedit`` and ``pop_editeventvals``) place every
control where EEGLAB places it. The text of an edit box is centered, as in EEGLAB.

User-facing ``pop_*`` wrappers. Each accepts ``return_com=True`` and returns a replayable history command.

Loading and Saving
------------------

File > Load existing dataset opens a file chooser for a ``.set`` dataset. In
``eegprep-console``, ``EEG = pop_loadset()`` opens the same chooser, stores the
dataset as a new one, and records the same history command as the menu.
Cancel leaves ``EEG`` as it was. Without a display, for example over SSH,
pass the file name instead: ``EEG = pop_loadset("data.set")``.

If a version 6 or 7 ``.set`` file stores each field separately and includes
``times``, ``pop_loadset`` raises ``ValueError`` if ``chanlocs`` or ``event`` is
missing. Empty fields are valid. If the file is incomplete, restore an intact
copy or save it again from the source.

``pop_loadset`` records ``loadmode`` and ``verbose`` in history when you supply
them, even if you choose the defaults ``loadmode="all"`` and ``verbose="on"``.
If you pass only a file name, history contains just the file name and path.

File > Import data > Using the MNE-IO interface opens ``pop_mneio`` for
continuous recordings. Choose the file or recording folder. MNE detects its
format. In scripts, pass options for the underlying MNE reader to
``pop_mneio``, for example ``pop_mneio("recording.edf", exclude=["ECG"])``.

File > Import data > Using the BIOSIG interface opens ``pop_biosig`` for EDF,
BDF, and GDF recordings with the optional BioSig Python binding. In scripts,
``pop_biosig`` accepts its options as keywords or positional
name/value pairs. ``blockrange=[start, stop]`` selects a time interval in seconds
that excludes its endpoint. BioSig reads the recording before selecting this
interval. Short recordings and windows keep their channels on the first axis. BioSemi BDF import decodes ``Status`` with ``bdfeventmode`` (default
4, rising edges of the lower 16 bits), stores those triggers when
``importevent`` is ``on`` (also when ``channels`` leaves ``Status`` out),
and removes ``Status`` when ``rmeventchan`` is ``on``. The trigger decoder only
reads the BDF records needed for that window.

Under File > Import data > Using EEGPrep functions and plugins, choose the
recording format. Use ``pop_readedf`` for EDF, EDF+, BDF and BDF+ files (EEGPrep's
own reader, nothing to install), ``pop_loadbv`` for BrainVision headers, ``pop_loadbva`` for
Analyzer MATLAB exports, ``pop_loadcnt`` or ``pop_loadeeg`` for Neuroscan,
and ``pop_readegi`` or ``pop_mffimport`` for EGI. For an EEGLAB ``.set`` file
use ``pop_loadset``, which supports metadata-only and 1-based channel loading
through ``loadmode``. ``pop_fileio`` reports that FieldTrip File-IO is unavailable.

The :ref:`binary_recording_validation` compare BrainVision, EGI, CNT, ERPSS
and BDF readers and the GDF writer with MATLAB on recorded data (#484 and
#1324). Default tests of these readers and writers use generated files.

``pop_importpres`` recognizes tab-delimited Presentation headers and also
accepts EEGLAB's positional event-type, time, and duration field names.
``pop_read_erpss`` imports uncompressed and delta-compressed ERPSS ``.RAW``
and ``.RDF`` recordings. Pass a sampling rate only when timing is absent from
the recording header.
``pop_readegi`` imports continuous or equal-length segmented EGI Simple Binary
RAW files, including event channels and segment categories. An ``epoc`` event
with no ``tim0`` event is stored as ``boundary``. When both codes are present,
every ``epoc`` latency is the last sample of a trial, and the sample count
divides evenly into one more trial than there are ``epoc`` events, the pauses
become the trial boundaries and the ``epoc`` events are removed.
``pop_readsegegi``
joins a numbered continuous series ending in ``001.RAW``, ``002.RAW``, and so
on, and validates that acquisition headers agree before concatenating samples.
``pop_importegimat`` reads EGI Net Station MATLAB exports. Segment variables
named ``<condition>_Segment<number>`` become trials with one condition event
per trial; continuous exports are read from the ``Session`` variable by
default. An embedded ``samplingRate`` takes precedence over the supplied rate,
and ``latpoint0`` is expressed in milliseconds.

Edit > Channel locations and ``pop_chanedit(EEG)`` offer to import a file
when the dataset has no channel locations. If a stored fiducial has a
theta value, even zero, the editor opens directly on E1 instead.
``pop_chanedit([])`` always offers to import a file.

Choose **...** and a file, then click **Ok** to
load the channels in file order. Clear **Import file instead and erase all
channels** to look up coordinates by label instead.

Leave the file blank or cancel the prompt to start with one editable
channel, E1. Cancel the editor to discard the changes. If the location
count differs from the number of data channels, choose **Cancel** in the
confirmation to keep editing or **Yes** to leave the dataset unchanged.

If the channels have labels but no coordinates, click **Ok** to look up
the labels in the selected template. To use your own file, click **Cancel**
and then **Read locations** in the editor.

In ``eegprep-console``, replaying the history entry with ``eegh(1)`` applies
the file before any edits. A history entry with only ``[]`` after ``EEG``
reopens the same dialog you would see with ``pop_chanedit(EEG)``.

.. autosummary::
   :toctree: generated/

   eegprep.pop_biosig
   eegprep.pop_mneio
   eegprep.pop_chanedit
   eegprep.pop_editset
   eegprep.pop_expevents
   eegprep.pop_export
   eegprep.pop_exportbids
   eegprep.importevent
   eegprep.pop_importdata
   eegprep.pop_importegimat
   eegprep.pop_importepoch
   eegprep.pop_importevent
   eegprep.pop_load_frombids
   eegprep.pop_loadset
   eegprep.pop_loadset_h5
   eegprep.pop_read_erpss
   eegprep.pop_readlocs
   eegprep.pop_readedf
   eegprep.pop_readegi
   eegprep.pop_readsegegi
   eegprep.pop_saveh
   eegprep.pop_saveset
   eegprep.pop_writeeeg

In the channel editor, **Set reference** changes the reference. The reference
and original channel index are display fields. Moving between channels shows
the original channel index using one-based numbering.

Text entry dialogs put a single answer below its prompt. Multiple short prompts
share rows with their answers. If a prompt spans several lines, every answer
moves below its prompt so the instructions remain visible.

The channel and component statistics dialogs align the signal index and trimming percentage in one column.

Event statistics shows each answer underneath its prompt so the multi-line field and event-type instructions stay visible.

The 2-D scalp map dialog sizes itself to the requested channel or component controls. Component maps also show the dipole option.

The channel and component property dialogs start with the spectral frequency range set to 2 through 50 Hz.

The channel and component rectangular ERP array dialogs prompt for the indices, plot title, and vertical limits beside their fields, starting with ``1:N``, ``<setname> ERP`` (or ``ERP``), and ``0 0``.

The time-frequency dialog sizes its rows to the displayed options. The ERSP and ITC plots can be turned on or off independently, and *Plot curve at each frequency* draws them as curves instead of images.

The cross-coherence dialog includes a Help button next to the optional arguments. Use it to check options before submitting the form.

The ERP image dialog displays the full epoch time limits in milliseconds and places all controls on content-sized rows.

The spectra and scalp maps dialog displays the dataset time limits in milliseconds and leaves electrode markers off by default.

The component envelope dialog requires an ICA decomposition for a single dataset. Its initial time limits reflect the epoch boundaries in milliseconds.

The ERP and scalp map dialog fills the time limits from the dataset and includes the set name in the suggested plot title when available.

When a montage has no spline file, the 3-D head plot dialog first explains
how to create one. Acknowledge the notice to choose the mesh, check
co-registration and set the latencies or components to plot.

The ERP comparison dialog aligns the mean, standard deviation and individual
ERP choices across the three dataset groups. The Help button beside plot
options describes the channel trace display.

Event and Epoch Tables
----------------------

In **Edit > Dataset info**, enter the ICA sphere array in its field or copy it
from another dataset. The ICA weights field also accepts a file through **Browse**.

**Edit > Append datasets** opens with the first available dataset index when called
without a selection. Enter the indices of the datasets to append in their desired order.

**Edit > Select data using events** aligns the event types and time limits in one column.
Choose whether to keep or remove the selected intervals.

**Edit > Copy current dataset** shows the new dataset index directly below its label.
The initial value is one above the current index.

In the legacy menu item **Edit > Adjust event latencies** (shown with ``--full`` or
``option_allmenus = 1``), the time and sample offsets share a column.
Choose event types with the button next to the first field.

``importevent`` converts standalone event tables into event dictionaries using
the same field, delimiter, time-unit, alignment, and append rules as
``pop_importevent``. ``pop_importevent`` accepts text files or record sequences
and stores the result on an EEG dataset. Imported latencies
use seconds by default, ``timeunit=1e-3`` selects milliseconds, and
``timeunit=numpy.nan`` selects sample positions. Existing events are appended
unless ``append="no"`` is supplied. Alignment can anchor imported rows to the
existing event stream and optionally compensate for small clock-rate drift;
``indices`` uses 1-based event numbers when updating selected rows.
Field names follow the file column order, and the reserved ``latency`` and
``type`` fields must be lowercase. In the dialog, an import error such as
``Latency Type Position`` shows a warning and keeps the form open with the file
and settings so you can correct them; the dataset and history change only after
a successful import.

``pop_importepoch`` accepts one row per epoch. Text files require ``fieldlist``
in column order and ``headerlines=1`` when the first row contains column names.
For example, a one-column TSV headed ``condition`` uses
``pop_importepoch(EEG, "epochs.tsv", fieldlist=["condition"], headerlines=1)``.
It preserves the row metadata in
``EEG["epoch"]`` and creates time-locking and latency-field events in
``EEG["event"]``. Event latencies are stored as 1-based absolute samples, and
durations are stored as sample counts. The form has EEGLAB's labels and hints: hover the field labels or the two ``NOTE`` hints to read
what a latency, a duration and a time-locking type field are.

Preprocessing
-------------

``pop_reref`` uses 1-based channel numbers for ``ref`` and ``exclude``;
``interpchan`` numbers index ``urchanlocs`` and ``refloc`` numbers index the
non-fiducial reference locations. ``pop_interp`` and ``eeg_interp`` also use
1-based channel numbers. Channel labels and location dictionaries remain
available where documented. When starting with NumPy row indices, add 1 at
these API boundaries. The low-level ``reref`` function still uses zero-based
array indices. An average reference with every channel excluded leaves the
dataset unchanged and logs a warning; EEGLAB instead relabels the legacy
``EEG.ref`` as average and removes ICA without changing the samples.

For numeric references such as ``pop_reref(EEG, [2, 1])``, each channel's
``ref`` field lists channel 2 before channel 1. When you reopen the dialog,
the current reference line shows the labels in that order (``EOG1 FPz`` for
``eeglab_data.set``). Removed references appear in ``chaninfo["nodatchans"]``
in the same order. Labels and text selections use channel number order.
Typing ``2 1`` in the dialog records ``[1 2]`` in history so replay restores
the same reference labels and removed channels.
Changing the order does not change the samples.

When a location list contains exactly the dataset's channel labels, once each,
``pop_interp`` and ``eeg_interp`` follow the list order and keep each channel's
recorded position and samples. If the list also contains channels missing from
the dataset, both functions use the supplied positions for the full montage
and interpolate only the missing channels.

When two or more channels supply the reference, ``pop_reref`` stores a space
after each label in the channel's ``ref`` field, including the last label.
``EEG['ref']`` holds the same text.
For example, FPz and EOG1 give ``'FPz EOG1 '``. A single reference channel
gives just its label, such as ``'EOG1'``.

.. autosummary::
   :toctree: generated/

   eegprep.pop_autorej
   eegprep.pop_clean_rawdata
   eegprep.pop_eegfilt
   eegprep.pop_eegfiltnew
   eegprep.pop_eegthresh
   eegprep.pop_epoch
   eegprep.pop_firws
   eegprep.pop_firwsord
   eegprep.pop_interp
   eegprep.pop_jointprob
   eegprep.pop_rejchan
   eegprep.pop_rejchanspec
   eegprep.pop_rejcont
   eegprep.pop_rejepoch
   eegprep.pop_rejkurt
   eegprep.pop_rejspec
   eegprep.pop_rejtrend
   eegprep.pop_reref
   eegprep.pop_resample
   eegprep.pop_rmbase
   eegprep.pop_select
   eegprep.pop_selectcomps
   eegprep.pop_selectevent
   eegprep.pop_xfirws
   eegprep.pop_zapline_plus

The trend dialog shows the slope window in samples and gives an example of the R-squared limit.

The joint probability dialog keeps the individual and group thresholds on separate rows.

The kurtosis dialog shows separate limits for a single channel or component and for the group.

ICA and Components
------------------

.. autosummary::
   :toctree: generated/

   eegprep.pop_expica
   eegprep.pop_icathresh
   eegprep.pop_iclabel
   eegprep.pop_iclabel_async
   eegprep.pop_prop
   eegprep.pop_prop_extended
   eegprep.pop_runica
   eegprep.pop_subcomp
   eegprep.pop_viewprops

Plotting and Review
-------------------

.. autosummary::
   :toctree: generated/

   eegprep.pop_chanplot
   eegprep.pop_compareerps
   eegprep.pop_crossf
   eegprep.pop_dipplot
   eegprep.pop_eegplot
   eegprep.pop_envtopo
   eegprep.pop_erpimage
   eegprep.pop_headplot
   eegprep.pop_newcrossf
   eegprep.pop_newtimef
   eegprep.pop_plotdata
   eegprep.pop_plottopo
   eegprep.pop_spectopo
   eegprep.pop_timtopo
   eegprep.pop_topochansel
   eegprep.pop_topoplot

``pop_erpimage`` follows EEGLAB's ``pop_erpimage`` arguments
(``typeplot, channel, projchan, titleplot, smooth, decimate, sortingtype, sortingwin, sortingeventfield``
and then any ``erpimage`` option),
sorts the trials by event values with ``eeg_getepochevent``,
and returns the ``erpimage`` result described under :ref:`erpimage_api`.
Within each epoch, ``eeg_getepochevent`` checks types in the order you list them,
keeps recording order within each type, and uses the first matching latency
or the last matching value of another field.
Unlike ``erpimage``, it draws the ERP trace, a colorbar and a scalp map by default.
Its ``lastcom=`` keyword reopens the dialog with an earlier history command,
as the ``Plot`` menu does.

``newtimef`` accepts EEGLAB's default ``outputformat='plot'`` option; other
output layouts are not yet implemented.

STUDY
-----

.. autosummary::
   :toctree: generated/

   eegprep.pop_clust
   eegprep.pop_clustedit
   eegprep.pop_loadstudy
   eegprep.pop_preclust
   eegprep.pop_precomp
   eegprep.pop_savestudy
   eegprep.pop_study
   eegprep.pop_studydesign
   eegprep.pop_studyerp
   eegprep.pop_studywizard

Other
-----

In the coarse dipole fit dialog, CTF coordinates and MEG channels use centimeters.
EEGPrep converts the submitted grid to the head model's declared length unit.
Explicit grid arguments and the command saved in history use head model coordinates.

The Parks–McClellan filter’s **Estimate** button opens two aligned fields for
peak-to-peak passband ripple and stopband attenuation, both in decibels.

.. autosummary::
   :toctree: generated/

   eegprep.pop_addindepvar
   eegprep.pop_adjustevents
   eegprep.pop_averef
   eegprep.pop_chancenter
   eegprep.pop_chancoresp
   eegprep.pop_chanevent
   eegprep.pop_chansel
   eegprep.pop_comments
   eegprep.pop_comperp
   eegprep.pop_copyset
   eegprep.pop_delset
   eegprep.pop_dipfit_gridsearch
   eegprep.pop_dipfit_headmodel
   eegprep.pop_dipfit_loreta
   eegprep.pop_dipfit_nonlinear
   eegprep.pop_dipfit_settings
   eegprep.pop_editeventfield
   eegprep.pop_editeventvals
   eegprep.pop_editoptions
   eegprep.pop_eventstat
   eegprep.pop_fileio
   eegprep.pop_fileio_brainvision_mat
   eegprep.pop_findmatchingcomps
   eegprep.pop_firma
   eegprep.pop_firpm
   eegprep.pop_firpmord
   eegprep.pop_fusechanrej
   eegprep.pop_icflag
   eegprep.pop_importbids
   eegprep.pop_importerplab
   eegprep.pop_importgroupvar
   eegprep.pop_importpres
   eegprep.pop_kaiserbeta
   eegprep.pop_leadfield
   eegprep.pop_limo
   eegprep.pop_limoresults
   eegprep.pop_listfactors
   eegprep.pop_loadbci
   eegprep.pop_loadbva
   eegprep.pop_loadeeg
   eegprep.pop_mergeset
   eegprep.pop_mffimport
   eegprep.pop_multifit
   eegprep.pop_newset
   eegprep.pop_read_erpss
   eegprep.pop_rejmenu
   eegprep.pop_rmdat
   eegprep.pop_runscript
   eegprep.pop_signalstat
   eegprep.pop_snapread
   eegprep.pop_timef
   eegprep.pop_writelocs

**File > History scripts > Run script** (``pop_runscript``) replays ``.py``, ``.m``, and ``.txt`` history scripts in the shared GUI and console session. In ``.m`` and ``.txt`` scripts, ``[ALLEEG EEG CURRENTSET ALLCOM] = eeglab;`` resets the workspace and restores ``ALLCOM``, and ``eeglab redraw;`` refreshes the main window. If a script leaves ``ALLEEG`` empty after loading ``EEG``, the dataset is stored as dataset 1. Syntax, translation, and runtime errors report the script filename, line number, and failing command.

BioSig import settings show the time span from the recording header. Leave the range empty to read every sample.

The text export dialog has the rows and the column widths of the EEGLAB form.

The epoch information form fits the file, event-field and epoch options to the dialog contents.

The event import form has EEGLAB's labels and hints. Hover the field names row to read which
column names are recognized.

The data import form fits the dataset, channel and ICA rows using the GUI font and screen metrics.

Select leading, trailing or both edges in the channel-event transition list. The duration option follows the selected transition.

To export EDF, GDF or BDF, select an output filename followed by the file format.
For epoched data, first confirm that the epochs should be concatenated.

The ERPLAB event and bin import form fits its two file rows and bin selection checkbox.

The Presentation import dialog shows the LOG column names beside the event type, latency and duration labels.

BrainVision import accepts inclusive sample ranges and one-based channel selections after choosing the header file.

For Neuroscan EEG data, enter Auto, 16 or 32 for precision, followed by any trial, type, electrode or response subsets.

BIDS import sizes the options window for the tasks, sessions, runs and recordings found in the selected folder.

STUDY BIDS export uses the saved task name. If the STUDY lacks a task name, enter it after selecting the export options. The CHANGES box accepts multiple lines.

EGI RAW import reads the header first. Continuous data opens directly. For segmented data, select frames and check the suggested electrode montage against the cap used for the recording.

MFF import lists the event metadata fields present in the recording. Selecting several fields joins their values with underscores to form each event type.

In a simple ERP STUDY, enter each condition name above its dataset column. Use a separate row for each subject and select the corresponding dataset for each condition.

File > Preferences groups settings by function. The window fits the visible groups and uses grey text for settings that currently have no effect.

BIDS task information groups experiment metadata beside the EEG acquisition fields. The README, task description and participant instructions each accept multiple lines.

Use the BIDS event table to map EEG event fields and edit their descriptions, units, levels and term URLs. Enter a unit and its prefix separately. For example, unit ``s`` with prefix ``m`` exports as ``ms`` in ``events.json``. Add a custom row with **Add BIDS field**, or select a custom row to remove it.

BIDS participant information shows one row per participant. All recordings for the same participant receive the submitted metadata. Add a field in the column editor or import a TSV or CSV with a matching participant_id column.

In **Create study > Browse for datasets**, use the arrows below the ten file rows to move through additional datasets. Each page keeps its filenames and subject, condition, session, run, group and task entries.

Loaded STUDY datasets appear ten at a time. Use the arrow buttons to change pages. Edits on every page are applied when you select Ok. Cancel discards edits from all pages.

The **Edit > About this dataset** window shows dataset comments in a
monospaced editor. Resize the window to enlarge the editor. **SAVE** applies
the edited text. **CANCEL** preserves the original comments. Long paragraphs
wrap for display; opening and saving without edits preserves their stored
line breaks.
