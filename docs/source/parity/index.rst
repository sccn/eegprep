.. _parity:

==================
Parity with EEGLAB
==================

EEGPrep is a Python port of EEGLAB. This section shows, function by function, how
close the two programs are today. Each page puts the EEGLAB window next to the
EEGPrep window, the EEGLAB figure next to the EEGPrep figure, and gives the
numbers that both programs compute from the same file.

.. toctree::
   :maxdepth: 1

   pop_runica

What parity means
=================

Two things are compared for each function.

**The window.** The dialog a user sees when the function is called without
options: its title, its controls, their order, their default values, and its size.

**The result.** The values the function returns and the figure it draws when both
programs get the same input file and the same parameters.

A function has parity when an EEGLAB user finds the same controls in the same
place and gets the same numbers within a stated bound. A difference that remains
is listed on the page of the function, under *Known differences*, with a link to
its issue. A comparison that fails is published as failing.

How a comparison is made
========================

1. EEGLAB and EEGPrep are cloned again from GitHub on each system, at the newest
   commit of their default branch. The same two commits run on every system.
2. Both programs get the same input files, the sample datasets of EEGLAB. Their
   SHA-256 digests are checked on every system.
3. The real function is called in both programs with the same parameters. The
   calls are printed on the page.
4. Each window is captured as the operating system draws it, with its title bar,
   at its default size, before any control is changed. Captures are never cropped
   or edited.
5. The returned values are compared in double precision. Both programs use one
   computing thread, so that the result does not depend on the number of cores.

The aim is three systems: macOS, Linux and Windows. A system that is not captured
yet keeps its row in the tables, and the row says so. In each table EEGLAB
(MATLAB) is on the left and EEGPrep (Python) is on the right. All captures of one
table are shown at one common scale.

The tools that take the captures during development are described in
:doc:`../user_guide/visual_parity`.

Which bounds decide that a comparison passes
============================================

For each test case, a set of parameters or a file, one distance is computed:

.. math::

   d = \frac{\max |x_{\mathrm{EEGLAB}} - x_{\mathrm{EEGPrep}}|}{\max |x_{\mathrm{EEGLAB}}|}

where :math:`x` is the compared output, for example the unmixing matrix of an ICA
decomposition. A distance of 0 means that the two outputs are identical. Around
:math:`10^{-16}` is the rounding of double precision numbers.

A test case passes when its distance is at or below the bound of the function.
The bound is stated on each page.

.. list-table::
   :header-rows: 1

   * - Output
     - Bound on the distance
   * - ICA matrices (weights, sphere, unmixing matrix)
     - :math:`10^{-3}`

The ICA bound is wide on purpose. ICA is an iterative algorithm: a difference of
one rounding step in an early iteration grows over hundreds of iterations, and the
number of computing threads alone can move the result of some algorithms by
several :math:`10^{-5}`.

Summary
=======

.. list-table::
   :header-rows: 1

   * - Function
     - Window
     - Largest numerical difference
     - Date
     - EEGLAB commit
     - EEGPrep commit
   * - :doc:`pop_runica`
     - Same controls, order and default values on macOS and Linux. The list of
       algorithms and the size on macOS differ. Windows not captured yet.
     - 0.90: **fails** for 1 of 7 test cases (component signs with PCA). 2.0e-04 at
       most for the 6 others, within the bound of 1e-03.
     - 2026-12-18
     - `115e63f5d <https://github.com/sccn/eeglab/commit/115e63f5dac284645d3af13f060f09cf181c75a1>`__
     - `ac279a2ee <https://github.com/sccn/eegprep/commit/ac279a2eee8a69d0b5e362ea3098c64bafefc02e>`__
