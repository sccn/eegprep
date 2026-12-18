:html_theme.sidebar_secondary.remove: true

pop_rmbase
==========

``pop_rmbase`` removes the baseline of each epoch (menu **Tools > Remove epoch
baseline**). This page compares its window, the ERP after the baseline is
removed, and the corrected data themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS and Linux. The colour
       of the text and the size of the window differ.
   * - Output
     - The ERP traces and the scalp map show the same data. The layout and the
       colours of the figure differ.
   * - Numbers
     - 6 of 6 test cases are identical to EEGLAB, bit for bit, on macOS and on
       Linux.
   * - Windows
     - Not captured yet. The Windows machine used for these comparisons was out of
       memory on December 17, 2026.

Window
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
     - .. image:: ../_static/parity/pop_rmbase/window_eeglab_mac.png
          :width: 94.7%
          :alt: pop_rmbase window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rmbase/window_eegprep_mac.png
          :width: 96.7%
          :alt: pop_rmbase window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rmbase/window_eeglab_linux.png
          :width: 98.7%
          :alt: pop_rmbase window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rmbase/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_rmbase window in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. The Windows machine was out of memory on December 17, 2026.
     - No capture yet. The Windows machine was out of memory on December 17, 2026.

All captures of this table are shown at one common scale. Click one to open the original.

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
     - .. image:: ../_static/parity/pop_rmbase/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rmbase output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rmbase/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_rmbase output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rmbase/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rmbase output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rmbase/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_rmbase output in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. The Windows machine was out of memory on December 17, 2026.
     - No capture yet. The Windows machine was out of memory on December 17, 2026.

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the data of the dataset after the call
(EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided
by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 0, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``prestimulus``
     - 0
     - 530.375
     - identical
     - yes
   * - ``whole_epoch``
     - 0
     - 568.906
     - identical
     - yes
   * - ``m500_to_m100_ms``
     - 0
     - 594.176
     - identical
     - yes
   * - ``first_128_points``
     - 0
     - 529.736
     - identical
     - yes
   * - ``prestimulus_10_channels``
     - 0
     - 530.375
     - identical
     - yes
   * - ``continuous_whole_recording``
     - 0
     - 538.230
     - identical
     - yes

.. image:: ../_static/parity/pop_rmbase/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rmbase test case on macOS

Linux
~~~~~

Largest distance 0, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``prestimulus``
     - 0
     - 530.375
     - identical
     - yes
   * - ``whole_epoch``
     - 0
     - 568.906
     - identical
     - yes
   * - ``m500_to_m100_ms``
     - 0
     - 594.176
     - identical
     - yes
   * - ``first_128_points``
     - 0
     - 529.736
     - identical
     - yes
   * - ``prestimulus_10_channels``
     - 0
     - 530.375
     - identical
     - yes
   * - ``continuous_whole_recording``
     - 0
     - 538.230
     - identical
     - yes

.. image:: ../_static/parity/pop_rmbase/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rmbase test case on Linux

Windows
~~~~~~~

No numbers yet. The Windows machine was out of memory on December 17, 2026.

How it was made
---------------

- **Date:** 2026-12-18 (UTC).
- **EEGLAB:** commit `7620314bc <https://github.com/sccn/eeglab/commit/7620314bc9d44ae56881d2ab2fcc0485b10bb24f>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `d8cc1ad93 <https://github.com/sccn/eegprep/commit/d8cc1ad93d647330b8bf26fad230b638f74bea87>`__ of the default branch, a clean clone on each system.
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

The calls in EEGLAB, where ``fixtures`` is the folder of the input files:

.. code-block:: matlab

   % prestimulus
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, [-1000 0]);
   value = EEG.data;

   % whole_epoch
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, []);
   value = EEG.data;

   % m500_to_m100_ms
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, [-500 -100]);
   value = EEG.data;

   % first_128_points
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, [], 1:128);
   value = EEG.data;

   % prestimulus_10_channels
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, [-1000 0], [], 1:10);
   value = EEG.data;

   % continuous_whole_recording
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, []);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rmbase(EEG, [-1000 0]);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # prestimulus
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rmbase(EEG, [-1000, 0])
   value = EEG['data']

   # whole_epoch
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rmbase(EEG, [])
   value = EEG['data']

   # m500_to_m100_ms
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rmbase(EEG, [-500, -100])
   value = EEG['data']

   # first_128_points
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rmbase(EEG, [], list(range(1, 129)))
   value = EEG['data']

   # prestimulus_10_channels
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rmbase(EEG, [-1000, 0], [], list(range(1, 11)))
   value = EEG['data']

   # continuous_whole_recording
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmbase(EEG, [])
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rmbase(EEG, [-1000, 0])
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``95b8b891b87c069c7ebc8e1a012040f366cf16fefafac424e87760fef5b4027a``
      * - ``output_eeglab_mac.png``
        - ``8c66b90f0360285ea207657a447bc22a293a445719943fe3b44bc0b4e4bedd07``
      * - ``window_eegprep_mac.png``
        - ``e3c2a7534193178aac127c839d592aa27461aff224d67617f1db54ea3ccba5b3``
      * - ``output_eegprep_mac.png``
        - ``aede9d15c6ac685d6a266f19b728f0e29859d61b68b1dd2995bbcde031b7be7e``
      * - ``window_eeglab_linux.png``
        - ``5183b1f95cc8fd2bb464feb2fcf0450a2aeeea66c7a33a8a1dbe2a0d0ce6403e``
      * - ``output_eeglab_linux.png``
        - ``e003a67d4f1b6c7433d60749bf8f5be22b5197f3cca5692dbebffdadf7ff2e00``
      * - ``window_eegprep_linux.png``
        - ``e48056f19152288a2ac0ee8a03c20c03a63caf7ba1d16d4602ce1de86283652a``
      * - ``output_eegprep_linux.png``
        - ``bf1897b1a6db684bf8ad3e00a7184040c683e201503be4352a3fdf1af250aca8``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The data after the baseline is removed are identical in the two programs
for the six test cases, on macOS and on Linux.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  both systems.
- **macOS: the EEGPrep window is 33 points taller** and 15 points wider, 731 × 360 points
  against 716 × 327. The height of the EEGPrep windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the edit boxes and the buttons are taller in EEGPrep**, 68 pixels
  against 61 in the captures, which is 3.5 points. This is part of the extra
  height of the window.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close.
- **Linux: the EEGPrep window is 10 pixels wider** (756 × 255 against 746 × 255).

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The differences of this window are followed in issue
`#1227 <https://github.com/sccn/eegprep/issues/1227>`__.

**Output**

The figure is the ERP of the 80 epochs of ``eeglab_data_epochs_ica.set`` after
the baseline from -1000 to 0 ms is removed, drawn by ``pop_timtopo``.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB: 1111 × 725 points on macOS and 1404 × 902 pixels on Linux.
  EEGPrep opens a smaller figure: 800 × 672 points on macOS and 810 × 673
  pixels on Linux.
- **The title is not at the same place.** EEGLAB centres it at the top of the
  figure. EEGPrep writes it at the left, above the traces. The title bar reads
  ``Figure 1: timtopo()`` in EEGLAB and ``Figure 1`` in EEGPrep.
- **The traces do not have the same colours**, and EEGPrep adds dotted
  horizontal grid lines.
- **The colour bar is not at the same place**: just above the right end of the
  traces in EEGLAB, higher and beside the map in EEGPrep, where it is also
  taller. Its ``+`` and ``-`` are on its left in EEGLAB and on its right in
  EEGPrep.
- **The line that joins the map to the traces does not end at the same place.**
  It reaches into the head in EEGLAB. In EEGPrep it stops below the head and
  leaves a gap. This line is thicker in EEGLAB. The vertical blue line under it
  spans the same range of the data in both programs and is thicker in EEGPrep.
- **The y axis does not have the same ticks**: one every 5 µV in EEGLAB, one
  every 10 µV in EEGPrep. EEGLAB also draws tick marks on the top and right
  sides of the plot. The tick marks point into the plot in EEGLAB and out of it
  in EEGPrep.
- **The text is not the same**: the font differs, the axis labels are larger in
  EEGLAB, and the latency above the map (``430``) is bold in EEGPrep and regular
  in EEGLAB. Negative tick labels have a hyphen in EEGLAB (``-1000``) and the
  longer minus sign in EEGPrep (``−1000``).
- **The scalp map does not have the same size.** Its outline is 138 points across
  in EEGLAB against 118 in EEGPrep on macOS, and 171 pixels against 118 on
  Linux. The EEGLAB figure is larger too: the map takes 12 % of its width,
  against 15 % in EEGPrep.
- **The background is white in EEGPrep** and light blue in EEGLAB.
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
