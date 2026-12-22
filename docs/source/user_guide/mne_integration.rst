.. _mne_integration:

======================
MNE-Python Integration
======================

Use EEGPrep for preprocessing, command history and GUI review. You can then
pass a recording to MNE for further analysis, or bring an MNE recording into
EEGPrep. Both conversions run in memory.

Install
=======

For MNE conversions, install the optional MNE dependency:

.. code-block:: bash

   uv add "eegprep[mne]"

Keep MNE and EEGPrep in the same environment. The converters create no
temporary dataset files. If you loaded only the header with
``pop_loadset(..., loadmode="info")``, keep the original data file available.
Conversion reads its samples and leaves the original EEG dictionary unchanged.

Import an MNE recording
=======================

Choose File > Import data > Using the MNE-IO interface. Select a recording
file or directory. The extension manager can install MNE and its optional
readers. From a terminal, run ``pip install "eegprep[mne-io]"``.

.. code-block:: python

   from eegprep import pop_mneio

   EEG = pop_mneio("participant_raw.fif")

The file name selects the underlying ``mne.io.read_raw`` reader. EEGPrep stores
bioelectric channels in microvolts and keeps other channels in
MNE's units. Annotations become EEG events. BioSemi trigger codes stay in
the Status channel. Use ``pop_biosig`` to decode the triggers into events.
Channel labels and types are preserved.

EEGPrep to MNE Raw
==================

Continuous EEGPrep data converts to an MNE ``Raw`` object:

.. code-block:: python

   from pathlib import Path

   from eegprep import eeg_eeg2mne, pop_loadset

   EEG = pop_loadset(Path("sample_data") / "eeglab_data.set")
   raw = eeg_eeg2mne(EEG)

   print(raw)
   print(raw.info["sfreq"])

Use this path when you want to inspect, plot, or analyze an EEGPrep-processed
dataset with MNE functions.

MNE Raw to EEGPrep
==================

You can also start from an MNE object and move into EEGPrep:

.. code-block:: python

   import numpy as np
   import mne

   from eegprep import eeg_mne2eeg, pop_eegfiltnew

   sfreq = 128.0
   data = 1e-6 * np.random.default_rng(0).normal(size=(4, int(sfreq * 10)))
   info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], sfreq=sfreq, ch_types="eeg")
   raw = mne.io.RawArray(data, info)
   raw.set_annotations(mne.Annotations(onset=[1.0, 5.0], duration=[0.0, 0.0], description=["stim", "stim"]))

   EEG = eeg_mne2eeg(raw)
   EEG, com = pop_eegfiltnew(EEG, locutoff=1, hicutoff=40, plotfreqz=False, return_com=True)

   print(EEG["data"].shape)
   print(EEG["event"])
   print(com)

Annotation onsets become sample positions starting at 1 in the imported
recording, including after cropping. The conversion keeps fractional sample
positions and scalar event fields such as ``position`` in annotation extras.
The new dataset is unsaved and its file paths are empty.

MNE Epochs to EEGPrep
=====================

When you pass MNE ``Epochs`` to ``eeg_mne2eeg``, each
epoch keeps its time-locking event at time 0 and any other event whose onset
falls in the half-open window ``[xmin, xmax + 1/srate)``. Annotation
durations are stored as ``event['duration']`` in samples. When any duration
is nonzero, every event has that field, and a zero duration is 0. An integer
event type is restored only when ``str(int(text))`` reproduces the text, so
``001`` stays ``001``. A float is restored only when ``str(float(text))``
reproduces the text, so ``2.50`` stays ``2.50``. ``eeg_checkset`` then
builds ``EEG['epoch']`` from those events.

.. code-block:: python

   import numpy as np
   import mne

   from eegprep import eeg_mne2eeg

   sfreq = 128.0
   info = mne.create_info(["Fz", "Cz", "Pz", "Oz"], sfreq=sfreq, ch_types="eeg")
   data = 1e-6 * np.random.default_rng(1).normal(size=(3, 4, 128))
   events = np.array([[0, 0, 1], [128, 0, 1], [256, 0, 2]])
   epochs = mne.EpochsArray(data, info, events=events, event_id={"target": 1, "standard": 2}, tmin=-0.2)

   EEG = eeg_mne2eeg(epochs)
   print(EEG["data"].shape)
   print(EEG["trials"])

ICA and recording metadata
==========================

Use ``return_ica=True`` to get an MNE ICA object alongside either ``Raw`` or
``Epochs``. The second result is ``None`` when the dataset has no decomposition.

.. code-block:: python

   from eegprep import eeg_eeg2mne, eeg_mne2eeg, pop_loadset

   EEG = pop_loadset("sample_data/eeglab_data_epochs_ica.set")
   epochs, ica = eeg_eeg2mne(EEG, return_ica=True)
   restored = eeg_mne2eeg(epochs)
   imported = eeg_mne2eeg(epochs, ica=ica)

``restored`` uses the original weights, sphere and inverse and recomputes
activations from the current samples. Channel order can change. Removing
or renaming an ICA channel prevents automatic restoration. Pass a fitted
MNE decomposition explicitly as in ``imported`` to use it instead.

For ICA fitted in MNE, EEGPrep converts the weights for voltage channels
to match samples in microvolts. Other channels keep their original units.
ICA imported from EEGLAB already uses microvolts. EEGPrep then applies
its ``option_scaleicarms`` preference. When comparing activations with
MNE, account for the channel means that MNE subtracts during ICA.
EEGPrep applies the weights directly to the stored samples.

For joint EEG and MEG fits, the large difference in channel scales can
reduce the accuracy of the inverse matrix. Check the reconstructed sensor
signals before using ``icawinv`` for backprojection.

The dataset name maps to the MNE description. EEGPrep keeps additional
subject details in ``etc["mne_subject_info"]`` and stores the measurement date,
line frequency, experimenter, project name, device information and bad
channels in ``etc["mne_info"]``. In a ``.set`` file, MATLAB cell arrays preserve
bad channel and skin conductance channel names of different lengths.
EEGPrep stores the measurement timestamp and
date of birth as ISO 8601 text so they survive saving and reopening a
``.set`` file. Conversion back to MNE restores the date types. Check these
fields before sharing a recording.

Group, condition, session, run, comments, reference, history, event and
epoch descriptions, ``etc`` and the original ICA matrices travel in
``info["temp"]["eegprep"]``. This information is for an in memory round trip.
Save the EEGPrep dataset separately if you need it after reopening an MNE file.

Round-Trip Pattern
==================

A practical workflow is:

.. raw:: html

   <div class="eegprep-path">
     <p>Use MNE to read a hardware-specific file format when MNE has the best
     reader for your data.</p>
     <p>Convert the MNE object to EEGPrep with <code>eeg_mne2eeg</code>.</p>
     <p>Run EEGPrep preprocessing, GUI review, ICLabel, or STUDY setup in
     EEGPrep.</p>
     <p>Convert back with <code>eeg_eeg2mne</code> for MNE source analysis,
     statistics, reports, or pipelines that require MNE objects.</p>
   </div>

Boundary Notes
==============

* EEGPrep stores data in EEG dictionaries. MNE stores data in ``Raw`` and
  ``Epochs`` objects with an ``Info`` structure.
* EEG, EOG, ECG, EMG, sEEG, ECoG, DBS and bio channels use microvolts in
  EEGPrep and volts in MNE. Other channels, including triggers, keep their
  values. EEGPrep applies its ``option_single`` precision setting on import.
* MNE uses standard channel types. For example, HEOG and VEOG become EOG,
  EKG becomes ECG and TRIG becomes stim. Unknown types become misc.
  EEGPrep restores the original label for the type unless you change it in MNE.
* EEGPrep event latencies are EEGLAB-facing sample positions. MNE annotations
  are onset times in seconds and events arrays are sample-index rows.
* Electrode positions from an MNE montage become ``chanlocs`` ``X``, ``Y``
  and ``Z`` in metres, with +X toward the nose and +Y toward the left ear.
  The nasion, both ear landmarks and reference electrodes in
  ``chaninfo["nodatchans"]`` use the same frame and units. Channels without a
  position keep empty coordinates. On export EEGPrep uses ``chaninfo.nosedir``
  and estimates the distance unit from the mean sensor radius. A channel
  position alone cannot supply the separate source and detector locations
  required for an fNIRS montage.
* ``EEG['subject']`` is stored in ``info['subject_info']['his_id']`` and
  restored from that field.
* The urevent table and ``event['urevent']`` are dropped. Boolean, non-finite,
  and non-scalar event fields are dropped. Recordings with no durations omit
  ``event['duration']``. ``onset``, ``description``, ``ch_names``, and
  ``hed_string`` cannot be stored as extra event fields.
* For BIDS projects, use :ref:`bids_workflow` when you want EEGPrep's BIDS
  metadata handling and use MNE-BIDS/MNE when your downstream analysis is
  MNE-native.
