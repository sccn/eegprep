:html_theme.sidebar_secondary.remove: true

pop_loadset
===========

``pop_loadset`` loads a dataset saved by EEGLAB or EEGPrep (menu **File > Load
existing dataset**). This page compares the spectrum of a loaded dataset and the
values that both programs read from the same files. How a comparison is made and
what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - None to compare. Both programs open a standard file chooser, not a window
       of their own.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background
       of the figure differ.
   * - Numbers
     - 8 of 9 test cases are identical to EEGLAB, bit for bit, on macOS and on
       Windows, and 7 of 9 on Linux. The others are at 3.7e-07 or below, within the bound.
   * - Windows
     - Captured in a Windows 11 virtual machine on an ARM processor. MATLAB is
       release R2024b there, where macOS and Linux have R2025b, and MATLAB and
       Python both run as Intel code under emulation.

Window
------

``pop_loadset`` has no window of its own. The menu **File > Load existing
dataset** opens a standard file chooser in both programs: the one that MATLAB
provides in EEGLAB, and the one of the operating system in EEGPrep (its default).
There is no window designed by EEGLAB or EEGPrep to capture here.

One difference is in the call. In EEGLAB, ``pop_loadset`` called without a file
name opens the file chooser. In EEGPrep the menu opens it, and ``pop_loadset()``
called without a file name raises an error that asks for the file (see *Known
differences*).

Output
------

.. list-table::
   :header-rows: 1
   :stub-columns: 1
   :widths: 12 44 44
   :class: parity-figures

   * -
     - EEGLAB (MATLAB)
     - EEGPrep (Python)
   * - macOS
     - .. image:: ../_static/parity/pop_loadset/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_loadset output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_loadset/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_loadset output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_loadset/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_loadset output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_loadset/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_loadset output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_loadset/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_loadset output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_loadset/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_loadset output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the values of the loaded dataset: its data (EEG.data), or the field that the name of the test case says: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

A test case on event latencies is judged against the stricter bound of 1.0e-09 (see :doc:`index`): at the bound of the data, a shift of one sample would pass in a long recording.

macOS
~~~~~

Largest distance 3.5e-16, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``continuous_data``
     - 0
     - 534.521
     - identical
     - yes
   * - ``continuous_event_latencies``
     - 0
     - 30305.485
     - identical
     - yes
   * - ``continuous_channel_positions``
     - 0
     - 1.000
     - identical
     - yes
   * - ``continuous_old_call``
     - 0
     - 534.521
     - identical
     - yes
   * - ``continuous_information_only``
     - 0
     - 30504.000
     - identical
     - yes
   * - ``epochs_data``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epochs_times``
     - 0
     - 1992.188
     - identical
     - yes
   * - ``epochs_ica_weights``
     - 4.4e-16
     - 1.270
     - 3.5e-16
     - yes
   * - ``epochs_ica_activations``
     - 0
     - 128.272
     - identical
     - yes

.. image:: ../_static/parity/pop_loadset/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_loadset test case on macOS

Linux
~~~~~

Largest distance 3.7e-07, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``continuous_data``
     - 0
     - 534.521
     - identical
     - yes
   * - ``continuous_event_latencies``
     - 0
     - 30305.485
     - identical
     - yes
   * - ``continuous_channel_positions``
     - 0
     - 1.000
     - identical
     - yes
   * - ``continuous_old_call``
     - 0
     - 534.521
     - identical
     - yes
   * - ``continuous_information_only``
     - 0
     - 30504.000
     - identical
     - yes
   * - ``epochs_data``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epochs_times``
     - 0
     - 1992.188
     - identical
     - yes
   * - ``epochs_ica_weights``
     - 4.4e-16
     - 1.270
     - 3.5e-16
     - yes
   * - ``epochs_ica_activations``
     - 4.7e-05
     - 128.272
     - 3.7e-07
     - yes

.. image:: ../_static/parity/pop_loadset/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_loadset test case on Linux

Windows
~~~~~~~

Largest distance 3.5e-16, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``continuous_data``
     - 0
     - 534.521
     - identical
     - yes
   * - ``continuous_event_latencies``
     - 0
     - 30305.485
     - identical
     - yes
   * - ``continuous_channel_positions``
     - 0
     - 1.000
     - identical
     - yes
   * - ``continuous_old_call``
     - 0
     - 534.521
     - identical
     - yes
   * - ``continuous_information_only``
     - 0
     - 30504.000
     - identical
     - yes
   * - ``epochs_data``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epochs_times``
     - 0
     - 1992.188
     - identical
     - yes
   * - ``epochs_ica_weights``
     - 4.4e-16
     - 1.270
     - 3.5e-16
     - yes
   * - ``epochs_ica_activations``
     - 0
     - 128.272
     - identical
     - yes

.. image:: ../_static/parity/pop_loadset/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_loadset test case on Windows

How it was made
---------------

- **Date:** 2026-12-19 (UTC).
- **EEGLAB:** commit `7620314bc <https://github.com/sccn/eeglab/commit/7620314bc9d44ae56881d2ab2fcc0485b10bb24f>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `e7558a9a6 <https://github.com/sccn/eegprep/commit/e7558a9a63811e27ce5891bb1055d0c231d548c7>`__ on macOS and Linux, commit `a5e57027f <https://github.com/sccn/eegprep/commit/a5e57027f3abc11a673ebab3138d43dfe6fea2b2>`__ on Windows, each of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data.set`` and ``sample_data/eeglab_data_epochs_ica.set`` of that EEGLAB commit, with their ``.fdt`` files. Their SHA-256 digests are the same on every system.
- **Threads:** one computing thread in both programs.
- **EEGLAB options:** ``option_single`` is 1 (1 is the default of EEGLAB: data in single precision).

.. list-table::
   :header-rows: 1

   * - System
     - Operating system
     - MATLAB
     - Python, NumPy, SciPy, Matplotlib, Qt
   * - macOS
     - macOS-14.6.1-arm64-arm-64bit (arm64)
     - 25.2.0.3055257 (R2025b) Update 2 (MACA64)
     - 3.12.13, 2.5.5, 1.18.1, 3.11.2, 6.12.1
   * - Linux
     - Linux-6.8.0-149-generic-x86_64-with-glibc2.35 (x86_64)
     - 25.2.0.3360999 (R2025b) Update 7 (GLNXA64)
     - 3.12.13, 2.5.5, 1.18.1, 3.11.2, 6.12.0
   * - Windows
     - Windows-11-10.0.26100-SP0 (ARM64)
     - 24.2.0.2923080 (R2024b) Update 6 (PCWIN64)
     - 3.12.16, 2.5.5, 1.18.1, 3.11.2, 6.12.0

The calls in EEGLAB, where ``fixtures`` is the folder of the input files:

.. code-block:: matlab

   % continuous_data
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   value = EEG.data;

   % continuous_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   value = [EEG.event.latency];

   % continuous_channel_positions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   value = [[EEG.chanlocs.X]; [EEG.chanlocs.Y]; [EEG.chanlocs.Z]];

   % continuous_old_call
   EEG = pop_loadset('eeglab_data.set', fixtures);
   value = EEG.data;

   % continuous_information_only
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures, 'loadmode', 'info');
   value = [EEG.nbchan EEG.pnts EEG.trials EEG.srate EEG.xmin EEG.xmax];

   % epochs_data
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   value = EEG.data;

   % epochs_times
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   value = EEG.times;

   % epochs_ica_weights
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   value = EEG.icaweights*EEG.icasphere;

   % epochs_ica_activations
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   value = EEG.icaact;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # continuous_data
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', str(fixtures))
   value = EEG['data']

   # continuous_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', str(fixtures))
   value = [event['latency'] for event in EEG['event']]

   # continuous_channel_positions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', str(fixtures))
   value = [[c[k] for c in EEG['chanlocs'] if np.size(c[k])] for k in ('X', 'Y', 'Z')]

   # continuous_old_call
   EEG = pop_loadset('eeglab_data.set', str(fixtures))
   value = EEG['data']

   # continuous_information_only
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', str(fixtures), 'loadmode', 'info')
   value = [EEG[k] for k in ('nbchan', 'pnts', 'trials', 'srate', 'xmin', 'xmax')]

   # epochs_data
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', str(fixtures))
   value = EEG['data']

   # epochs_times
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', str(fixtures))
   value = EEG['times']

   # epochs_ica_weights
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', str(fixtures))
   value = EEG['icaweights'] @ EEG['icasphere']

   # epochs_ica_activations
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', str(fixtures))
   value = EEG['icaact']

   # output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', str(fixtures))
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``output_eeglab_mac.png``
        - ``5bd2f7b55363db9267c2168ff608dba641df3bb853be8a0030f1c8a06669e945``
      * - ``output_eegprep_mac.png``
        - ``6502d1f9f69735514dc4a0782dc790b71c531bf8c7b630dc2789f694f74e685f``
      * - ``output_eeglab_linux.png``
        - ``25a1791124242d74711edae067065cd2344817c4ab5c1b400d2d1b04de55235c``
      * - ``output_eegprep_linux.png``
        - ``f3338dd5743a4fc0d43a6dcd528f0858ebca327d3c30de03d9b2847f0ea40777``
      * - ``output_eeglab_windows.png``
        - ``3c49aae54ffc056a064da1f13f5f01df394489adfc9293f72b4b2cfdad4775cf``
      * - ``output_eegprep_windows.png``
        - ``3ab0f207199099f727810138642c14028f5ab58a3e644090035a47e4afa53219``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

- **On Linux, the ICA activations differ by single precision rounding.** In the
  test case ``epochs_ica_activations`` the distance is 3.7e-07 on Linux and 0 on
  macOS and on Windows. Both programs compute the activations when the file is loaded, as the
  unmixing matrix times the data, in single precision. The likely cause is the
  linear algebra library that computes this product: it is not the same in
  MATLAB and in NumPy on Linux, and two libraries may add the terms in a
  different order. This was not tested by giving both programs the same library.
  No issue: the test case passes.
- **The product of the ICA matrices differs by rounding.** In the test case
  ``epochs_ica_weights`` (``icaweights`` times ``icasphere``, computed after the
  load) the distance is 3.5e-16 on the three systems, the rounding of double precision
  numbers. The two matrices themselves are read from the file. No issue: the test
  case passes.
- The seven other test cases are identical in the two programs on the three systems:
  the data, the event latencies and the channel positions of the continuous file,
  the old calling format, the load of the information without the data, and the
  data and the time axis of the epoched file.

**Window**

- **Without a file name, the function does not behave the same.** ``pop_loadset()``
  opens the file chooser in EEGLAB. In EEGPrep it raises ``ValueError: file_path
  argument is required``, and only the menu opens the file chooser. Issue
  `#1234 <https://github.com/sccn/eegprep/issues/1234>`__.

**Output**

The figure is the spectrum of ``eeglab_data.set`` as loaded, drawn by
``pop_spectopo``.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB, which is wider than tall: 1111 × 725 points on macOS and
  1404 × 902 pixels on Linux. EEGPrep opens a nearly square figure: 760 × 692
  points on macOS and 770 × 693 pixels on Linux.
- **The background is white in EEGPrep** and light blue in EEGLAB.
- **The scalp maps are larger in EEGPrep** compared with the spectrum, their
  head outline is thicker, and the colour bar is thinner.
- **The scalp maps are not at the same place.** EEGLAB spreads them over the
  width of the spectrum, and EEGPrep groups them on the left. The line that
  joins the 22 Hz map to the spectrum is nearly vertical in EEGLAB and slanted
  in EEGPrep.
- **The text of the axes is smaller in EEGPrep** and in another font, and the
  tick marks are shorter and point outward. In EEGLAB they point inward.
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1524
  × 1372 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself. In
  the EEGLAB capture the label of the frequency axis is not visible and the label
  of the power axis is cut by the edge of the window. The EEGPrep figure shows
  both.
- Windows: the EEGPrep figure is as tall as the desktop of the test machine, 1372
  pixels, which may limit its height.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1223 <https://github.com/sccn/eegprep/issues/1223>`__.
