:html_theme.sidebar_secondary.remove: true

pop_rmdat
=========

``pop_rmdat`` keeps or removes the continuous data around the events of chosen
types (menu **Edit > Select data using events**). This page compares its window,
the spectrum of the data kept around one type of event, and the selected data
themselves, in EEGLAB and in EEGPrep. How a comparison is made and what its bound
means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows.
       The colour of the text, the style of the buttons and of the menu, and the
       size of the window differ. On macOS the text of the menu is cut in EEGLAB.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background
       of the figure differ.
   * - Numbers
     - 9 of 9 test cases are identical to EEGLAB, bit for bit, on macOS, on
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
     - .. image:: ../_static/parity/pop_rmdat/window_eeglab_mac.png
          :width: 94.3%
          :alt: pop_rmdat window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rmdat/window_eegprep_mac.png
          :width: 96.7%
          :alt: pop_rmdat window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rmdat/window_eeglab_linux.png
          :width: 98.3%
          :alt: pop_rmdat window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rmdat/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_rmdat window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rmdat/window_eeglab_windows.png
          :width: 92.8%
          :alt: pop_rmdat window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rmdat/window_eegprep_windows.png
          :width: 97.3%
          :alt: pop_rmdat window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rmdat/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rmdat output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rmdat/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_rmdat output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rmdat/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rmdat output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rmdat/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_rmdat output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rmdat/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rmdat output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rmdat/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_rmdat output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the data of the dataset after the call (EEG.data), or its event latencies where the name of the test case says so: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

A test case on event latencies is judged against the stricter bound of 1.0e-09 (see :doc:`index`): at the bound of the data, a shift of one sample would pass in a long recording.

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
   * - ``keep_square_m1_to_1_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``keep_square_m1_to_1_s_event_latencies``
     - 0
     - 20391.500
     - identical
     - yes
   * - ``keep_square_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``remove_square_m0p5_to_0p5_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``remove_square_m0p5_to_0p5_s_event_latencies``
     - 0
     - 20032.500
     - identical
     - yes
   * - ``keep_rt_m0p5_to_0p5_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``remove_rt_m0p2_to_0p2_s_default_flag``
     - 0
     - 534.521
     - identical
     - yes
   * - ``keep_square_and_rt_m0p3_to_0p6_s``
     - 0
     - 332.466
     - identical
     - yes
   * - ``remove_square_and_rt_m0p3_to_0p6_s_event_latencies``
     - 0
     - 17190.500
     - identical
     - yes

.. image:: ../_static/parity/pop_rmdat/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rmdat test case on macOS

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
   * - ``keep_square_m1_to_1_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``keep_square_m1_to_1_s_event_latencies``
     - 0
     - 20391.500
     - identical
     - yes
   * - ``keep_square_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``remove_square_m0p5_to_0p5_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``remove_square_m0p5_to_0p5_s_event_latencies``
     - 0
     - 20032.500
     - identical
     - yes
   * - ``keep_rt_m0p5_to_0p5_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``remove_rt_m0p2_to_0p2_s_default_flag``
     - 0
     - 534.521
     - identical
     - yes
   * - ``keep_square_and_rt_m0p3_to_0p6_s``
     - 0
     - 332.466
     - identical
     - yes
   * - ``remove_square_and_rt_m0p3_to_0p6_s_event_latencies``
     - 0
     - 17190.500
     - identical
     - yes

.. image:: ../_static/parity/pop_rmdat/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rmdat test case on Linux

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
   * - ``keep_square_m1_to_1_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``keep_square_m1_to_1_s_event_latencies``
     - 0
     - 20391.500
     - identical
     - yes
   * - ``keep_square_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``remove_square_m0p5_to_0p5_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``remove_square_m0p5_to_0p5_s_event_latencies``
     - 0
     - 20032.500
     - identical
     - yes
   * - ``keep_rt_m0p5_to_0p5_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``remove_rt_m0p2_to_0p2_s_default_flag``
     - 0
     - 534.521
     - identical
     - yes
   * - ``keep_square_and_rt_m0p3_to_0p6_s``
     - 0
     - 332.466
     - identical
     - yes
   * - ``remove_square_and_rt_m0p3_to_0p6_s_event_latencies``
     - 0
     - 17190.500
     - identical
     - yes

.. image:: ../_static/parity/pop_rmdat/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rmdat test case on Windows

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `522b54294 <https://github.com/sccn/eeglab/commit/522b542946229bf77a0907da3b1cfe1eb5eaea5d>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `125200891 <https://github.com/sccn/eegprep/commit/125200891ecb0fa1103426a2864ce4cb9a6b6093>`__ of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data.set`` of that EEGLAB commit, with the ``.fdt`` data file of each dataset. Their SHA-256 digests are the same on every system.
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

   % keep_square_m1_to_1_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square'}, [-1 1], 0);
   value = EEG.data;

   % keep_square_m1_to_1_s_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square'}, [-1 1], 0);
   value = [EEG.event.latency];

   % keep_square_m1_to_2_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square'}, [-1 2], 0);
   value = EEG.data;

   % remove_square_m0p5_to_0p5_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square'}, [-0.5 0.5], 1);
   value = EEG.data;

   % remove_square_m0p5_to_0p5_s_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square'}, [-0.5 0.5], 1);
   value = [EEG.event.latency];

   % keep_rt_m0p5_to_0p5_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'rt'}, [-0.5 0.5], 0);
   value = EEG.data;

   % remove_rt_m0p2_to_0p2_s_default_flag
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'rt'}, [-0.2 0.2]);
   value = EEG.data;

   % keep_square_and_rt_m0p3_to_0p6_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square' 'rt'}, [-0.3 0.6], 0);
   value = EEG.data;

   % remove_square_and_rt_m0p3_to_0p6_s_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square' 'rt'}, [-0.3 0.6], 1);
   value = [EEG.event.latency];

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_rmdat(EEG, {'square'}, [-1 1], 0);
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # keep_square_m1_to_1_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square'], [-1, 1], 0)
   value = EEG['data']

   # keep_square_m1_to_1_s_event_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square'], [-1, 1], 0)
   value = [event['latency'] for event in EEG['event']]

   # keep_square_m1_to_2_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square'], [-1, 2], 0)
   value = EEG['data']

   # remove_square_m0p5_to_0p5_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square'], [-0.5, 0.5], 1)
   value = EEG['data']

   # remove_square_m0p5_to_0p5_s_event_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square'], [-0.5, 0.5], 1)
   value = [event['latency'] for event in EEG['event']]

   # keep_rt_m0p5_to_0p5_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['rt'], [-0.5, 0.5], 0)
   value = EEG['data']

   # remove_rt_m0p2_to_0p2_s_default_flag
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['rt'], [-0.2, 0.2])
   value = EEG['data']

   # keep_square_and_rt_m0p3_to_0p6_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square', 'rt'], [-0.3, 0.6], 0)
   value = EEG['data']

   # remove_square_and_rt_m0p3_to_0p6_s_event_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square', 'rt'], [-0.3, 0.6], 1)
   value = [event['latency'] for event in EEG['event']]

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_rmdat(EEG, ['square'], [-1, 1], 0)
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``77617a06054f87ef7843505407cd55d1ee7e5bb8fe5cd2eb0ef914ddc8225011``
      * - ``output_eeglab_mac.png``
        - ``61451a630d2362ac38d90d902395fc8ae5ef89874f24191dc22f41e4eac1aa15``
      * - ``window_eegprep_mac.png``
        - ``56ddd138acec617d772849aab734fe95d967fcc45934b0d62f2d038b9c01c5df``
      * - ``output_eegprep_mac.png``
        - ``f4c6d93c5853eb4ceeb4110df8b9ceeea89faf3a0dc9589751827151a84faeb5``
      * - ``window_eeglab_linux.png``
        - ``9b1bf9402f459630ee52fa3947f7e71e006167eb69aa65258555593c80d4c4ec``
      * - ``output_eeglab_linux.png``
        - ``5a292c067950aed711fbcd2434a340265b22a1692053f38d6f0072e81e0c8804``
      * - ``window_eegprep_linux.png``
        - ``59a39d1b68fad635ed2e6ddc2e91f9de9fd2b1f8bd25e7b531744d7eb4b2a435``
      * - ``output_eegprep_linux.png``
        - ``ea74f951421b43f8d3ea9193f6a712943afeea7f5b0462cf545fb335e2c53392``
      * - ``window_eeglab_windows.png``
        - ``bc55b9d7f33dc9e9fe0998a3090e6f55dcf5f53dcc5eb76dcb6dcc35847ebff2``
      * - ``output_eeglab_windows.png``
        - ``874cbe25d5678a7f23682b73726df35ebaed922ac893bca89b025860d4ebebed``
      * - ``window_eegprep_windows.png``
        - ``b67a84a5180780bf295caa964a719775039eecf6dd1067bea9caa79160278f26``
      * - ``output_eegprep_windows.png``
        - ``732aaa959992da9e0dfdd71aeddb772248828667f452bb706627b8521576c254``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The selected data and the event latencies are identical in the two
programs for the nine test cases, on macOS, on Linux and on Windows. The size of
the result is the same too, for example 20391 points when 1 s is kept on each
side of the ``square`` events and 26622 points when 0.2 s is removed on each side
of the ``rt`` events.

One difference is not covered by the test cases. Called with an empty list of
event types, EEGLAB prints ``No event found`` and returns the data unchanged
(``pop_rmdat.m``, lines 160 to 168), although the label of its window says
``Event type(s) ([]=all)``. The same happens when the edit box of the window is
left empty or holds ``[]``. EEGPrep selects every event in that case (function
``_apply_rmdat_one`` of ``pop_rmdat.py``). This is read in the code of the two
programs. It is not a test case, because EEGLAB does not do what its window
says.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **The menu** ``Keep selected`` **is a white box with a dark border in
  EEGPrep**, on the three systems. In EEGLAB it is light blue, with rounded
  corners on macOS and Linux. Its arrow is a triangle in EEGLAB on macOS and
  Linux, where EEGPrep draws a V on macOS and a smaller triangle on a raised
  square on Linux.
- **macOS: the text of the menu is cut in EEGLAB.** It reads ``Keep select…``.
  EEGPrep shows ``Keep selected`` in full, as both programs do on Linux and on
  Windows. The menu is 132 points wide in EEGLAB and 135 in EEGPrep.
- **macOS: the EEGPrep window is 52 points shorter** and 14 points wider, 581 ×
  175 points against 567 × 227. Its rows are closer together, 27 points apart
  against 36, and its edit boxes are 22 points high against 30. A label sits 4
  points above the middle of its edit box, against 2 points below in EEGLAB.
  EEGPrep gives a window the same height on every system, the one EEGLAB gives
  it on Linux, while EEGLAB makes its own windows 1.5 times taller on macOS. This
  difference is intended and was decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones. This holds for the
  ``...`` button too.
- **macOS: the space in the default value** ``-1 1`` **is narrower in EEGPrep**,
  6 points against 9. The two digits are close to each other there.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close.
- **Linux: the EEGPrep window is 10 pixels wider** (601 × 181 against 591 × 181).
  A label is 2 pixels lower in EEGPrep, and the edit boxes are at the same
  height in both programs.
- **Windows: the EEGPrep window is 32 pixels taller** and 54 pixels wider, 1170 ×
  354 pixels against 1116 × 322, at a display scale of 200 %. Its rows are
  further apart, 54 pixels against 48, and its edit boxes are 44 pixels high
  against 40. This is the reverse of macOS: EEGPrep gives a window the same
  height on every system, and on Windows that height is larger than the one of
  EEGLAB. The height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button. The arrow of the menu is a thin V in EEGLAB and a thicker one
  in EEGPrep.
- **Windows: the text is not in the same font.** The letters of the labels, of
  the buttons and of the menu are thinner in EEGPrep.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the spectrum of the 32 channels of the data kept from 1 s before
to 1 s after each ``square`` event, drawn by ``pop_spectopo``.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB, which is wider than tall: 1111 × 725 points on macOS and
  1404 × 902 pixels on Linux. EEGPrep opens a nearly square figure: 760 × 692
  points on macOS and 770 × 693 pixels on Linux.
- **The background is white in EEGPrep** and light blue in EEGLAB.
- **The scalp maps are larger in EEGPrep** compared with the spectrum. The head
  outline is 93 points across in EEGPrep against 74 in EEGLAB on macOS, and 93
  pixels against 92 on Linux, in a narrower figure: it takes 12 % of the width
  of the figure in EEGPrep against 7 % in EEGLAB. The outline is a little
  thicker in EEGPrep on macOS, and the colour bar is thinner.
- **The scalp maps are not at the same place.** EEGLAB spreads them over the
  width of the spectrum, and EEGPrep groups them on the left. The line that
  joins the 22 Hz map to the spectrum is nearly vertical in EEGLAB and slanted
  in EEGPrep.
- **The text of the axes is smaller in EEGPrep** and in another font, and the
  tick marks are shorter and point outward. In EEGLAB they point inward.
  Negative tick labels have a hyphen in EEGLAB (``-5``) and the longer minus
  sign in EEGPrep (``−5``).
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
