.. _api_data_loading_and_saving:

Data Loading and Saving
=======================

Readers and writers for EEG datasets, channel locations, and MNE interchange.
``getchanlist`` returns 1-based channel numbers.

If an EDF or BDF header gives a length that disagrees with the number of
signals, ``pop_biosig`` warns that the file may be corrupted. It reads data
from the offset in the file. Check the signals and event times before analysis.

Without a BioSemi Status channel, ``pop_biosig`` converts the last channel
to events if its label and values indicate triggers. Set ``importevent="off"``
to keep that channel as data.

.. _binary_recording_validation:

Real recording checks
---------------------

The MATLAB comparisons in ``tests/test_binary_recording_reference.py``
(`#484 <https://github.com/sccn/eegprep/pull/484>`_ and
`#1324 <https://github.com/sccn/eegprep/pull/1324>`_) cover real recordings
for ``pop_loadbv``, ``readegi``, ``pop_readegi``, ``pop_readsegegi``,
``pop_importegimat``, BDF through ``pop_biosig``, ``loadcnt``,
``pop_loadcnt``, ``read_erpss``, ``pop_read_erpss``, ``openbdf`` and
``readbdf``. They also write GDF files with ``pop_writeeeg`` and ``writegdf``
and read them back in both directions. Default Python tests use generated
files, so an ordinary test run needs neither MATLAB nor the Git LFS
recordings.

Functions
---------

.. autosummary::
   :toctree: generated/

   eegprep.biosig2eeglabevent
   eegprep.cart2topo
   eegprep.chancenter
   eegprep.convertlocs
   eegprep.coregister
   eegprep.decodechan
   eegprep.eeg2mne
   eegprep.eeg_chaninds
   eegprep.eeg_decodechan
   eegprep.eeg_eeg2mne
   eegprep.eeg_mne2eeg
   eegprep.eeg_mne2eeg_epochs
   eegprep.eeg_matchchans
   eegprep.eeg_mergechan
   eegprep.eeg_mergelocs
   eegprep.floatread
   eegprep.floatwrite
   eegprep.loadcnt
   eegprep.loadeeg
   eegprep.loadtxt
   eegprep.loadset
   eegprep.MemmapData
   eegprep.mmo
   eegprep.getchanlist
   eegprep.mne2eeg
   eegprep.mne2eeg_epochs
   eegprep.openbdf
   eegprep.parsetxt
   eegprep.pop_loadbv
   eegprep.pop_loadcnt
   eegprep.readbdf
   eegprep.read_erpss
   eegprep.readegi
   eegprep.readegihdr
   eegprep.readeetraklocs
   eegprep.readegilocs
   eegprep.readelp
   eegprep.readlocs
   eegprep.readneurodat
   eegprep.readtxtfile
   eegprep.saveset
   eegprep.snapread
   eegprep.shortread
   eegprep.writelocs
   eegprep.writegdf

``readegilocs`` includes packaged EGI montages for 32/33, 64/65, 128/129,
and 256/257-channel nets.

``loadcnt`` and ``pop_loadcnt`` read Neuroscan CNT data without an EEGLAB
checkout. They support 16- and 32-bit recordings, channel-blocked storage,
microvolt calibration, partial reads, event tables, and ``.fdt``-backed data.
ANT Neuro CNT is a separate format and is not accepted by this reader.

BrainVision recordings
----------------------

Load a BrainVision Data Exchange recording through its header. The companion
data and marker files are resolved from the header and must remain beside it.

.. code-block:: python

   from eegprep import pop_loadbv

   EEG = pop_loadbv("subject01.vhdr")
   EEG = pop_loadbv("/data/session", "subject01.vhdr", [1001, 5000], [1, 2, 8])

``srange`` and ``chans`` use EEGLAB-compatible 1-based indexing; a two-value
sample range is inclusive. Binary and ASCII, multiplexed and vectorized data
are supported. Voltage data is normalized to microvolts while the original
unit and resolution remain in each channel's ``bvunit`` and ``bvresolution``
fields. Use ``metadata=True`` to inspect dimensions, channels, and events
without loading samples. ``setname`` is the header filename without its
extension; EEGLAB leaves it empty. Every event has a ``visible`` field, an
empty string when the marker omits its seventh field, matching EEGLAB.
Uniform marker-based or fixed-time segments are
returned as trials rather than a flattened continuous array. BIDS import uses
this same reader for ``.vhdr`` files.

Choose the BrainVision Analyzer MATLAB entry under File > Import data to run
``pop_loadbva``. It reads a BrainVision Analyzer MATLAB export.
The file has one variable per channel plus ``Channels``, ``SampleRate``,
``t`` (milliseconds), ``SegmentCount``, and ``Markers``. A segmented channel
matrix is segments by time. A marker with an empty ``Description`` is not an
event, matching bva-io ``pop_loadbva.m`` lines 112-113. A MATLAB v7.3 file,
or a ``.mat`` that is not this export, raises an error instead of returning
a guessed array. This reader does not need the ``mne`` extra.

``read_erpss`` reads uncompressed and delta-compressed ERPSS ``.RAW`` and
``.RDF`` recordings without a compiled MEX extension. It preserves channel
labels and 1-based event sample offsets, and supports both little- and
big-endian files.

``readegi`` reads EGI Simple Binary RAW versions 2 through 7 without an
EEGLAB installation. Frame and segment selections are 1-based, while returned
sample arrays are channel-major. ``readegihdr`` reads the same acquisition and
event-code metadata without loading signal samples.
