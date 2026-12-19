:html_theme.sidebar_secondary.remove: true

pop_epoch
=========

``pop_epoch`` cuts a continuous dataset into epochs around events (menu **Tools >
Extract epochs**). This page compares its window, the ERP of the extracted epochs,
and the epoched data themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows. The colour
       of the text and the size of the window differ.
   * - Output
     - The ERP traces and the scalp map show the same data. The layout and the colours of the figure differ.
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
     - .. image:: ../_static/parity/pop_epoch/window_eeglab_mac.png
          :width: 94.6%
          :alt: pop_epoch window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_epoch/window_eegprep_mac.png
          :width: 97.2%
          :alt: pop_epoch window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_epoch/window_eeglab_linux.png
          :width: 99.0%
          :alt: pop_epoch window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_epoch/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_epoch window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_epoch/window_eeglab_windows.png
          :width: 93.6%
          :alt: pop_epoch window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_epoch/window_eegprep_windows.png
          :width: 98.7%
          :alt: pop_epoch window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_epoch/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_epoch output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_epoch/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_epoch output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_epoch/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_epoch output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_epoch/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_epoch output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_epoch/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_epoch output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_epoch/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_epoch output in EEGPrep (Python) on Windows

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
   * - ``square_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``square_m1_to_2_s_event_latencies``
     - 0
     - 30522.476
     - identical
     - yes
   * - ``rt_m0p5_to_0p5_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``all_events_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``square_m0p2_to_0p8_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``square_within_100_microvolts``
     - 0
     - 99.407
     - identical
     - yes

.. image:: ../_static/parity/pop_epoch/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_epoch test case on macOS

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
   * - ``square_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``square_m1_to_2_s_event_latencies``
     - 0
     - 30522.476
     - identical
     - yes
   * - ``rt_m0p5_to_0p5_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``all_events_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``square_m0p2_to_0p8_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``square_within_100_microvolts``
     - 0
     - 99.407
     - identical
     - yes

.. image:: ../_static/parity/pop_epoch/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_epoch test case on Linux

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
   * - ``square_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``square_m1_to_2_s_event_latencies``
     - 0
     - 30522.476
     - identical
     - yes
   * - ``rt_m0p5_to_0p5_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``all_events_m1_to_2_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``square_m0p2_to_0p8_s``
     - 0
     - 285.909
     - identical
     - yes
   * - ``square_within_100_microvolts``
     - 0
     - 99.407
     - identical
     - yes

.. image:: ../_static/parity/pop_epoch/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_epoch test case on Windows

How it was made
---------------

- **Date:** 2026-12-19 (UTC).
- **EEGLAB:** commit `7620314bc <https://github.com/sccn/eeglab/commit/7620314bc9d44ae56881d2ab2fcc0485b10bb24f>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `e7558a9a6 <https://github.com/sccn/eegprep/commit/e7558a9a63811e27ce5891bb1055d0c231d548c7>`__ on macOS and Linux, commit `a5e57027f <https://github.com/sccn/eegprep/commit/a5e57027f3abc11a673ebab3138d43dfe6fea2b2>`__ on Windows, each of the default branch, a clean clone on each system.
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

   % square_m1_to_2_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {'square'}, [-1 2]);
   value = EEG.data;

   % square_m1_to_2_s_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {'square'}, [-1 2]);
   value = [EEG.event.latency];

   % rt_m0p5_to_0p5_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {'rt'}, [-0.5 0.5]);
   value = EEG.data;

   % all_events_m1_to_2_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {}, [-1 2]);
   value = EEG.data;

   % square_m0p2_to_0p8_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {'square'}, [-0.2 0.8]);
   value = EEG.data;

   % square_within_100_microvolts
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {'square'}, [-1 2], 'valuelim', [-100 100]);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_epoch(EEG, {'square'}, [-1 2]);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # square_m1_to_2_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, ['square'], [-1, 2])
   value = EEG['data']

   # square_m1_to_2_s_event_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, ['square'], [-1, 2])
   value = [event['latency'] for event in EEG['event']]

   # rt_m0p5_to_0p5_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, ['rt'], [-0.5, 0.5])
   value = EEG['data']

   # all_events_m1_to_2_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, [], [-1, 2])
   value = EEG['data']

   # square_m0p2_to_0p8_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, ['square'], [-0.2, 0.8])
   value = EEG['data']

   # square_within_100_microvolts
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, ['square'], [-1, 2], valuelim=[-100, 100])
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_epoch(EEG, ['square'], [-1, 2])
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``23f383d8ff7baef7bfc1315a8936680b9067dd2916603de0df956ea784196b96``
      * - ``output_eeglab_mac.png``
        - ``b9d1f1d5f8cfd5183cb84d629e920e098a93fa5d1e6952689913cf3c5069e857``
      * - ``window_eegprep_mac.png``
        - ``f2bb0709b86ea4d6d159ed02e93c1d40a3471f57b870de4568fc828b5fee4c5d``
      * - ``output_eegprep_mac.png``
        - ``6656613ac72a464c9b62584050ca0c78f0d9acf4425301a43b0586239293c60b``
      * - ``window_eeglab_linux.png``
        - ``8b78df823a41f214ca93318958248fafd68c358e09e1d7031940f8ae027b8792``
      * - ``output_eeglab_linux.png``
        - ``f4b47054ad9f6ca62b507e27a85e51e99f5f4eb591005614710922aa59c221a0``
      * - ``window_eegprep_linux.png``
        - ``d04057e3a50b508fedfedc7fd886f6b4988c175a5e863895928dff34eedc82cf``
      * - ``output_eegprep_linux.png``
        - ``2cd74b3aead3ed86ba111cbce46e2c737630d0769125d8aee5eaad57c229e04f``
      * - ``window_eeglab_windows.png``
        - ``1a4ef7d8f8718854e3e8d8ea273e6caca5bb7e52ab3f0edb540255b16eb24ee9``
      * - ``output_eeglab_windows.png``
        - ``a72f14795af87af52a66fd356cb84c1cfb1c1b68e227dca846ade917d0737fc7``
      * - ``window_eegprep_windows.png``
        - ``33c74a5195ac8093b60c6d5303a6e8ce00739373a97282ffd60f35e32e23e365``
      * - ``output_eegprep_windows.png``
        - ``8bff8e0b6715db703b3b62601dad660d358b1746083234b6c3c4ee7d65e3314b``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The epoched data and the event latencies are identical in the two programs
for the six test cases, on macOS, on Linux and on Windows. The number of epochs kept is the
same too: 80 for the ``square`` events, 74 for ``rt``, 153 for all events, and 48
when epochs beyond 100 µV are rejected.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 68 points shorter** and 18 points wider, 683 ×
  224 points against 665 × 292. Its rows are closer together and its edit boxes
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
  rounded corners in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.
  The EEGPrep window is 7 pixels wider (703 × 230 against 696 × 230).
- **Windows: the EEGPrep window is 43 pixels taller** and 72 pixels wider, 1388 ×
  452 pixels against 1316 × 409, at a display scale of 200 %. Its rows are further
  apart. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The earlier differences of this window were closed in issue
`#795 <https://github.com/sccn/eegprep/issues/795>`__.

**Output**

The figure is the ERP of the 80 epochs around the ``square`` events, with the
scalp map at the latency of the largest variance, drawn by ``pop_timtopo``.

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
  It reaches the head in EEGLAB. In EEGPrep it stops below the head and leaves
  a gap. The vertical blue line under it spans the same range of the data in
  both programs and is thicker in EEGPrep.
- **EEGLAB draws tick marks on the four sides of the plot**, EEGPrep on the left
  and bottom sides only. The tick marks point into the plot in EEGLAB and out of
  it in EEGPrep.
- **The text is not the same**: the font differs, the axis labels are larger in
  EEGLAB, and the latency above the map (``430``) is bold in EEGPrep and regular
  in EEGLAB. Negative tick labels have a hyphen in EEGLAB (``-1000``) and the
  longer minus sign in EEGPrep (``−1000``).
- **The scalp map does not have the same size.** It is 111 points across in
  EEGLAB against 120 in EEGPrep on macOS, and 140 pixels against 120 on Linux.
  The EEGLAB figure is larger: the map takes 10 % of its width, against 15 % in
  EEGPrep.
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
