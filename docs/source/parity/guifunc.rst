.. _parity-guifunc:

=============
GUI functions
=============

The functions of ``functions/guifunc``: the functions that build a window from a
list of controls. Each function that has a counterpart in EEGLAB gets one page and
one row in the table below. How a comparison is made and what the colours mean is
explained in :doc:`index`.

.. parity-summary

Functions without an EEGLAB counterpart
=======================================

A function has a counterpart when EEGLAB, at the commit EEGPrep is tested against,
has a function of the same name with the same purpose. The modules below have none,
so they have no page.

- The Qt windows, menus and session of EEGPrep, which EEGLAB builds with MATLAB
  figures: ``eegbrowser``, ``eeglab_menu``, ``file_dialogs``, ``long_task``,
  ``macos``, ``main_window``, ``menu_actions``, ``menu_placeholders``, ``menu_spec``,
  ``qt``, ``qt_comments``, ``select_multiple_datasets``, ``session``, ``spec``,
  ``tf_cycle_calc_dialog``, ``theme``.

``spec`` describes the controls of a window. It is not the EEGLAB function ``spec``,
which computes a power spectrum.

``coregister`` is in two folders of EEGPrep: its window is here and its computation is
in ``functions/sigprocfunc``. Both port the one EEGLAB function ``coregister``, so it
has one page, in :doc:`sigprocfunc`.
