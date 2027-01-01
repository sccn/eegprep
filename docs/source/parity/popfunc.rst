.. _parity-popfunc:

=============
Pop functions
=============

The functions of ``functions/popfunc``: the ``pop_`` functions, which open a window
when they are called without options, and the ``eeg_`` functions, which work on a
dataset. Each function that has a counterpart in EEGLAB gets one page and one row in
the table below. How a comparison is made and what the colours mean is explained in
:doc:`index`.

.. parity-summary

Functions without an EEGLAB counterpart
=======================================

A function has a counterpart when EEGLAB, at the commit EEGPrep is tested against,
has a function of the same name with the same purpose. The modules below have none,
so they have no page.

- ICA and file functions that exist only in EEGPrep: ``eeg_amica``, ``eeg_mir``,
  ``eeg_pamica``, ``eeg_picard``, ``eeg_runica``, ``pop_fileio_brainvision_mat``,
  ``pop_load_frombids``, ``pop_loadset_h5``, ``pop_mneio``, ``pop_readedf``.

- Helpers shared by the plotting functions: ``plot_utils``.

Three functions have their counterpart in an EEGLAB plugin and get a page as well:
``pop_loadbv`` (bva-io), ``pop_mffimport`` (MFFMatlabIO) and ``pop_read_erpss`` (erpssimport).

For the Neuroscan import functions ``pop_loadcnt`` and ``pop_loadeeg``,
run ``pip install eeglab_neuroscanio``.

The ``pop_`` functions of the EEGLAB plugins that EEGPrep ports are listed in this
section too. ``pop_eegfiltnew``, of the firfilt plugin in both programs, is the first.
