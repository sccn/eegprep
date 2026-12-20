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
     - Same title, labels, order and default values on macOS, Linux and Windows. The colour
       of the text and the size of the window differ.
   * - Output
     - The ERP traces and the scalp map show the same data. The layout and the
       colours of the figure differ.
   * - Numbers
     - 6 of 6 test cases are identical to EEGLAB, bit for bit, on macOS, on
       Linux and on Windows.
   * - Windows
     - Captured in a Windows 11 virtual machine on an ARM processor. MATLAB is
       release R2024b there, where macOS and Linux have R2025b, and MATLAB and
       Python both run as Intel code under emulation.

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
     - .. image:: ../_static/parity/pop_rmbase/window_eeglab_windows.png
          :width: 93.4%
          :alt: pop_rmbase window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rmbase/window_eegprep_windows.png
          :width: 97.8%
          :alt: pop_rmbase window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rmbase/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rmbase output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rmbase/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_rmbase output in EEGPrep (Python) on Windows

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

.. image:: ../_static/parity/pop_rmbase/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rmbase test case on Windows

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
        - ``e202576688db72e7c921251c811397a5a36f58967d36e00922dba2816232af18``
      * - ``output_eeglab_mac.png``
        - ``b3145aa7ef8b04e617625aa6d56015307b785d038a0c6143021e11863f340a6c``
      * - ``window_eegprep_mac.png``
        - ``3677916921c924aeca4d1174ac4b058295455a0a407c318e1c5d348387385023``
      * - ``output_eegprep_mac.png``
        - ``cf677ce6ab203e4776521f0bc15dca5e5d877a5330430d828b014992fe836825``
      * - ``window_eeglab_linux.png``
        - ``5183b1f95cc8fd2bb464feb2fcf0450a2aeeea66c7a33a8a1dbe2a0d0ce6403e``
      * - ``output_eeglab_linux.png``
        - ``e003a67d4f1b6c7433d60749bf8f5be22b5197f3cca5692dbebffdadf7ff2e00``
      * - ``window_eegprep_linux.png``
        - ``e48056f19152288a2ac0ee8a03c20c03a63caf7ba1d16d4602ce1de86283652a``
      * - ``output_eegprep_linux.png``
        - ``bf1897b1a6db684bf8ad3e00a7184040c683e201503be4352a3fdf1af250aca8``
      * - ``window_eeglab_windows.png``
        - ``6252d030b63a3e7cf362c365bd63b4de8e86d22a936efce90d5c9e32cf9eab79``
      * - ``output_eeglab_windows.png``
        - ``ff5cdd3e5495f2897d07724cf396a9818f11a834f6451921c8e2c5a01a588826``
      * - ``window_eegprep_windows.png``
        - ``34535e7e7ecafcd565487c09d9d7b56fbca2fef4949fbd150cb7afd11cf468cc``
      * - ``output_eegprep_windows.png``
        - ``4a04003081302a6ed24823084a503554d2395040e68c3bbead78b420bbf3ca55``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The data after the baseline is removed are identical in the two programs
for the six test cases, on macOS, on Linux and on Windows.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 78 points shorter** and 15 points wider, 731 ×
  249 points against 716 × 327. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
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
- **Windows: the EEGPrep window is 47 pixels taller** and 66 pixels wider, 1478 ×
  502 pixels against 1412 × 455, at a display scale of 200 %. Its rows are further
  apart. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.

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
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1604
  × 1332 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
