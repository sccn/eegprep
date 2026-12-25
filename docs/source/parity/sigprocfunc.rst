.. _parity-sigprocfunc:

===========================
Signal processing functions
===========================

The functions of ``functions/sigprocfunc``: the functions that compute on arrays
without a dataset, such as ICA, spectra, scalp maps and file readers. Each function
that has a counterpart in EEGLAB gets one page and one row in the table below. How a
comparison is made and what the colours mean is explained in :doc:`index`.

.. parity-summary

Functions without an EEGLAB counterpart
=======================================

A function has a counterpart when EEGLAB, at the commit EEGPrep is tested against,
has a function of the same name with the same purpose. The modules below have none,
so they have no page.

- Functions that EEGLAB no longer has: ``openbdf``, ``quantile``, ``readbdf``.

- Functions that EEGLAB or its AMICA plugin has under other names: ``ica_helpers``,
  ``runamica``.

- Functions that exist only in EEGPrep: ``electrode_geometry``, ``erpimage_engine``,
  ``runica_matmul``, ``spectra``, ``writegdf``.

- A MATLAB function that EEGPrep provides: ``savefig``.

One function, ``read_erpss``, has its counterpart in the EEGLAB plugin
``erpssimport`` and gets a page as well.

For the Neuroscan readers ``loadcnt`` and ``loadeeg``, run ``pip install eeglab_neuroscanio``.
