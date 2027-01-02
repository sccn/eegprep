.. _api_core_and_session:

Core and Session
================

Dataset containers, validation, and the shared session that the GUI and ``eegprep-console`` both use.

While a console is attached, ``session.console_namespace`` refers to its live
namespace. The data and event import dialogs use it to resolve array names when
the user submits the form. A standalone GUI can import an array literal or
constructor without a console namespace.

When ICA weights are present and ``icachansind`` is missing or empty,
``eeg_checkset`` and ``pop_saveset`` assume ICA used all channels. If ICA
used a subset, supply its channel indices in decomposition order, starting
at 0. Both functions copy the list to ``chaninfo``. Saved files count from 1.

.. autosummary::
   :toctree: generated/

   eegprep.EEGPrepSession
   eegprep.EEG_OPTIONS
   eegprep.eeg_readoptions
   eegprep.disp
   eegprep.eeg_helphelp
   eegprep.eeg_hist
   eegprep.gethelpvar
   eegprep.getkeyval
   eegprep.helpforexe
   eegprep.is_sccn
   eegprep.iseeglabdeployed
   eegprep.vararg2str
   eegprep.EEGobj
   eegprep.checkset
   eegprep.compare
   eegprep.eeg_checkset
   eegprep.eeg_checkchanlocs
   eegprep.eeg_checkset_strict_mode
   eegprep.eeg_compare
   eegprep.eeg_context
   eegprep.eeg_emptyset
   eegprep.eeg_eventhist
   eegprep.eeg_eventtypes
   eegprep.eeg_getepochevent
   eegprep.eeg_getdatact
   eegprep.eeg_getversion
   eegprep.eeg_insertbound
   eegprep.eeg_urlatency
   eegprep.eeg_retrieve
   eegprep.eeg_store
   eegprep.eeg_time2prev
   eegprep.eegh
   eegprep.eeglab
   eegprep.eeglab_execmenu
   eegprep.options
   eegprep.unique_cell_string
