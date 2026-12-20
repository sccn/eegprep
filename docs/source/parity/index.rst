.. _parity:

==================
Parity with EEGLAB
==================

EEGPrep is a Python port of EEGLAB. This section shows, function by function, how
close the two programs are today. Each page puts the EEGLAB window next to the
EEGPrep window, the EEGLAB figure next to the EEGPrep figure, and gives the
numbers that both programs compute from the same file.

The functions are grouped in six sections, one per folder of EEGLAB functions.
Each section has its summary table and the list of its pages.

.. toctree::
   :maxdepth: 1

   popfunc
   adminfunc
   sigprocfunc
   guifunc
   miscfunc
   statistics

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
   commit of their default branch. The same two commits run on every system of
   one run. When a system is added by a later run, the page names the commits of
   each system.
2. Both programs get the same input files, the sample datasets of EEGLAB. Their
   SHA-256 digests are checked on every system. The files are read from the Git
   repository as they were committed, because Git on Windows rewrites the line
   endings of a text file in a working copy.
3. The real function is called in both programs with the same parameters. The
   calls are printed on the page.
4. Each window is captured as the operating system draws it, with its title bar,
   at its default size, before any control is changed. Captures are never cropped
   or edited. On macOS the title bar of a window is grey when the window is not
   the active one at the moment of the capture. This is the state of the desktop,
   not a difference between the two programs.
5. The returned values are compared in double precision. Both programs use one
   computing thread, so that the result does not depend on the number of cores.

The aim is three systems: macOS, Linux and Windows. A system that is not captured
yet keeps its row in the tables, and the row says so. In each table EEGLAB
(MATLAB) is on the left and EEGPrep (Python) is on the right. All captures of one
table are shown at one common scale.

The Windows captures come from a Windows 11 virtual machine on an ARM processor.
MATLAB is release R2024b there, against R2025b on macOS and Linux, and both
programs run as Intel code under emulation. A number that differs on Windows only
may come from either of these two causes.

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

A test case passes when its distance is at or below the bound of the compared
output. The bound is stated on each page.

.. list-table::
   :header-rows: 1

   * - Output
     - Bound on the distance
   * - ICA matrices (weights, sphere, unmixing matrix)
     - :math:`10^{-3}`
   * - Channel locations and event latencies
     - :math:`10^{-9}`
   * - Every other output (the data of a dataset, a time-frequency decomposition,
       an ERP image)
     - :math:`10^{-5}`

The ICA bound is wide on purpose. ICA is an iterative algorithm: a difference of
one rounding step in an early iteration grows over hundreds of iterations, and the
number of computing threads alone can move the result of some algorithms by
several :math:`10^{-5}`.

The bound of channel locations and event latencies is strict because both programs
keep them in double precision. For latencies a wider bound would also miss the
error that matters most: the distance is relative to the largest latency, so a
shift of one sample in a recording of 100 000 samples is a distance of
:math:`10^{-5}` only.

The last bound allows for single precision. EEGLAB keeps the data of a dataset in
single precision by default, and one rounding step of a single precision number is
a distance of about :math:`10^{-7}`. The bound is one hundred times wider because rounding
steps add up along a computation: a time-frequency decomposition, which sums many
products, reaches a distance of a few :math:`10^{-6}`.

Summary
=======

Each section has a summary table with one row per function: :doc:`popfunc`,
:doc:`adminfunc`, :doc:`sigprocfunc`, :doc:`guifunc`, :doc:`miscfunc` and
:doc:`statistics`.

A row is green when every test case of the function is within its bound. It is
red when at least one test case fails. The result is also written at the start of
the third column, *Passes* or *Fails*, for readers who do not see the colours. A
row that fails links the issue that follows it.

A function of EEGPrep that has no counterpart in EEGLAB has no page. Each section
lists these functions at its end.
