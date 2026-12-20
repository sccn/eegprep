.. _parity-miscfunc:

=======================
Miscellaneous functions
=======================

The functions of ``functions/miscfunc``: conversions between formats and small
numerical tools. Each function that has a counterpart in EEGLAB gets one page and
one row in the table below. How a comparison is made and what the colours mean is
explained in :doc:`index`.

.. parity-summary

Functions without an EEGLAB counterpart
=======================================

A function has a counterpart when EEGLAB, at the commit EEGPrep is tested against,
has a function of the same name with the same purpose. The modules below have none,
so they have no page.

- Conversions to and from MNE-Python and HDF5: ``eeg_eeg2mne``, ``eeg_mne2eeg``,
  ``eeg_mne2eeg_epochs``, ``save_struct_as_hdf5``.

- MATLAB functions and MATLAB conventions that EEGPrep provides: ``fminunc``,
  ``linspace``, ``matlab_colon``, ``matlab_inputs``, ``matlab_outputs``, ``pinv``.

- Helpers shared by other functions: ``event_utils``, ``ieee754``, ``misc``,
  ``value_parsing``.
