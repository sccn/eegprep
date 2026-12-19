:html_theme.sidebar_secondary.remove: true

pop_select
==========

``pop_select`` keeps or removes a part of a dataset: a time range, points,
epochs or channels (menu **Edit > Select data**). This page compares its window,
the spectrum of the data after two channels are removed, and the selected data
themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, columns, rows, order and disabled controls on macOS, Linux and Windows.
       The style of the buttons and the size of the window differ.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background of the figure differ.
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
     - .. image:: ../_static/parity/pop_select/window_eeglab_mac.png
          :width: 94.7%
          :alt: pop_select window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_select/window_eegprep_mac.png
          :width: 96.6%
          :alt: pop_select window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_select/window_eeglab_linux.png
          :width: 98.8%
          :alt: pop_select window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_select/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_select window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_select/window_eeglab_windows.png
          :width: 92.5%
          :alt: pop_select window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_select/window_eegprep_windows.png
          :width: 97.3%
          :alt: pop_select window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_select/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_select output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_select/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_select output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_select/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_select output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_select/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_select output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_select/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_select output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_select/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_select output in EEGPrep (Python) on Windows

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
   * - ``time_10_to_60_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``time_10_to_60_s_event_latencies``
     - 0
     - 6401.500
     - identical
     - yes
   * - ``without_10_to_20_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``points_1_to_1000``
     - 0
     - 402.307
     - identical
     - yes
   * - ``three_channels``
     - 0
     - 534.521
     - identical
     - yes
   * - ``without_eog_channels``
     - 0
     - 534.521
     - identical
     - yes
   * - ``trials_1_to_10``
     - 0
     - 350.252
     - identical
     - yes
   * - ``without_trials_1_to_3``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epoch_time_m0p5_to_1_s``
     - 0
     - 289.999
     - identical
     - yes

.. image:: ../_static/parity/pop_select/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_select test case on macOS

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
   * - ``time_10_to_60_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``time_10_to_60_s_event_latencies``
     - 0
     - 6401.500
     - identical
     - yes
   * - ``without_10_to_20_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``points_1_to_1000``
     - 0
     - 402.307
     - identical
     - yes
   * - ``three_channels``
     - 0
     - 534.521
     - identical
     - yes
   * - ``without_eog_channels``
     - 0
     - 534.521
     - identical
     - yes
   * - ``trials_1_to_10``
     - 0
     - 350.252
     - identical
     - yes
   * - ``without_trials_1_to_3``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epoch_time_m0p5_to_1_s``
     - 0
     - 289.999
     - identical
     - yes

.. image:: ../_static/parity/pop_select/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_select test case on Linux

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
   * - ``time_10_to_60_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``time_10_to_60_s_event_latencies``
     - 0
     - 6401.500
     - identical
     - yes
   * - ``without_10_to_20_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``points_1_to_1000``
     - 0
     - 402.307
     - identical
     - yes
   * - ``three_channels``
     - 0
     - 534.521
     - identical
     - yes
   * - ``without_eog_channels``
     - 0
     - 534.521
     - identical
     - yes
   * - ``trials_1_to_10``
     - 0
     - 350.252
     - identical
     - yes
   * - ``without_trials_1_to_3``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epoch_time_m0p5_to_1_s``
     - 0
     - 289.999
     - identical
     - yes

.. image:: ../_static/parity/pop_select/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_select test case on Windows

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

   % time_10_to_60_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'time', [10 60]);
   value = EEG.data;

   % time_10_to_60_s_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'time', [10 60]);
   value = [EEG.event.latency];

   % without_10_to_20_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'rmtime', [10 20]);
   value = EEG.data;

   % points_1_to_1000
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'point', [1 1000]);
   value = EEG.data;

   % three_channels
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'channel', {'FPz' 'Cz' 'Pz'});
   value = EEG.data;

   % without_eog_channels
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'rmchannel', {'EOG1' 'EOG2'});
   value = EEG.data;

   % trials_1_to_10
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'trial', 1:10);
   value = EEG.data;

   % without_trials_1_to_3
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'rmtrial', [1 2 3]);
   value = EEG.data;

   % epoch_time_m0p5_to_1_s
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'time', [-0.5 1]);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_select(EEG, 'rmchannel', {'EOG1' 'EOG2'});
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # time_10_to_60_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, time=[10, 60])
   value = EEG['data']

   # time_10_to_60_s_event_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, time=[10, 60])
   value = [event['latency'] for event in EEG['event']]

   # without_10_to_20_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, rmtime=[10, 20])
   value = EEG['data']

   # points_1_to_1000
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, point=[1, 1000])
   value = EEG['data']

   # three_channels
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, channel=['FPz', 'Cz', 'Pz'])
   value = EEG['data']

   # without_eog_channels
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, rmchannel=['EOG1', 'EOG2'])
   value = EEG['data']

   # trials_1_to_10
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_select(EEG, trial=list(range(1, 11)))
   value = EEG['data']

   # without_trials_1_to_3
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_select(EEG, rmtrial=[1, 2, 3])
   value = EEG['data']

   # epoch_time_m0p5_to_1_s
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_select(EEG, time=[-0.5, 1])
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_select(EEG, rmchannel=['EOG1', 'EOG2'])
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``6a34109e9c54a397902a0a689d43b4ea3aba3ddfbb859d9921f324337a1f23b7``
      * - ``output_eeglab_mac.png``
        - ``0c159472423c7cfe126a35d5f1deff7aa5164f941d3387eb2902faa429c1a79b``
      * - ``window_eegprep_mac.png``
        - ``7893884145712221f4753b65076ccfc6fc83c92322eaf53eb2b56ab2dd5d761b``
      * - ``output_eegprep_mac.png``
        - ``af575a10c55f3fe8cee6efaa2d84827f08d2285d2db272e6a5e2fcb94da7d7c1``
      * - ``window_eeglab_linux.png``
        - ``9dd28254a681efbe2200e2e4db26526b64eb81af4b21213fb1b681a1cc9a7e63``
      * - ``output_eeglab_linux.png``
        - ``2451b5ed87686064c323476fb4bd3c082904c224a10c159041510bf8ce921fc3``
      * - ``window_eegprep_linux.png``
        - ``e3fd379670156b00947221d54ad68a88fbdd0b37bf47ef0c6429a44f8cdf211e``
      * - ``output_eegprep_linux.png``
        - ``a4ca638ef9ef2a7968cc7efb78dadcd44a8953fa2856eb6ad34262ac39327c40``
      * - ``window_eeglab_windows.png``
        - ``b3f9f2e470e0f64ffc4d71d507c5c707f18d78d319ae1ebf76f855a2054b9700``
      * - ``output_eeglab_windows.png``
        - ``4389c471ab833e546e3df56c9c9dd754267b144a7832be61dc990b69a8afcf68``
      * - ``window_eegprep_windows.png``
        - ``84b7a423ebcdbf5ab1723172bbabf78705c15cbb3947fe86b8664ff4bc2ff1c0``
      * - ``output_eegprep_windows.png``
        - ``8fecb029901175f62e39405a4038f031ec4a19fb709e52e001d1d82a947bbeca``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The selected data and the event latencies are identical in the two
programs for the nine test cases, on macOS, on Linux and on Windows. The size of the result is
the same too, for example 6401 points for 10 to 60 s and 29223 points when 10 to
20 s are removed.

**Window**

- **macOS: the EEGPrep window is 104 points shorter** and 14 points wider, 709 ×
  328 points against 695 × 432. Its rows are closer together and its edit boxes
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
  The EEGPrep window is 9 pixels wider (734 × 334 against 725 × 334).
- **Linux: the first edit box has a dark border in EEGLAB**, because it holds the
  keyboard focus when the window opens. No edit box shows the focus in EEGPrep.
- **Windows: the EEGPrep window is 66 pixels taller** and 70 pixels wider, 1428 ×
  660 pixels against 1358 × 594, at a display scale of 200 %. Its rows are further
  apart. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button. An empty check box is larger and square in EEGPrep, smaller
  with rounded corners in EEGLAB.
- **Windows: three dots follow each check box in EEGLAB**, in the column
  ``on->remove these``. EEGPrep shows no dots, and the macOS and Linux captures of
  EEGLAB show none either.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The differences of this window are followed in issue
`#729 <https://github.com/sccn/eegprep/issues/729>`__.

**Output**

The figure is the spectrum of the 30 channels left when the two EOG channels are
removed, drawn by ``pop_spectopo``.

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
