:html_theme.sidebar_secondary.remove: true

pop_eegfiltnew
==============

``pop_eegfiltnew`` filters a dataset with a windowed sinc FIR filter (menu **Tools >
Filter the data > Basic FIR filter (new, default)**). This page compares its
window, the spectrum of the data after a 1 to 30 Hz band-pass filter, and the
filtered data themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, controls, order and default values on macOS, Linux and
       Windows. The style of the buttons and the height of the window differ.
   * - Output
     - The spectra and the scalp maps look the same, with the same drop above 30 Hz. The shape and the background of the figure differ.
   * - Numbers
     - 7 of 8 test cases are identical to EEGLAB, bit for bit, on macOS and on
       Linux, and 6 of 8 on Windows. The others are at 2.6e-11 or below, within the
       bound.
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
     - .. image:: ../_static/parity/pop_eegfiltnew/window_eeglab_mac.png
          :width: 94.5%
          :alt: pop_eegfiltnew window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_eegfiltnew/window_eegprep_mac.png
          :width: 95.4%
          :alt: pop_eegfiltnew window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_eegfiltnew/window_eeglab_linux.png
          :width: 99.1%
          :alt: pop_eegfiltnew window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_eegfiltnew/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_eegfiltnew window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_eegfiltnew/window_eeglab_windows.png
          :width: 93.4%
          :alt: pop_eegfiltnew window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_eegfiltnew/window_eegprep_windows.png
          :width: 97.8%
          :alt: pop_eegfiltnew window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_eegfiltnew/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_eegfiltnew output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_eegfiltnew/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_eegfiltnew output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_eegfiltnew/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_eegfiltnew output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_eegfiltnew/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_eegfiltnew output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_eegfiltnew/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_eegfiltnew output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_eegfiltnew/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_eegfiltnew output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the data of the dataset after the call (EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 7.1e-18, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``highpass_1_hz``
     - 0
     - 508.914
     - identical
     - yes
   * - ``lowpass_30_hz``
     - 0
     - 526.811
     - identical
     - yes
   * - ``bandpass_1_30_hz``
     - 0
     - 507.358
     - identical
     - yes
   * - ``bandstop_8_12_hz``
     - 3.6e-15
     - 503.380
     - 7.1e-18
     - yes
   * - ``highpass_1_hz_order_212``
     - 0
     - 502.665
     - identical
     - yes
   * - ``lowpass_30_hz_minimum_phase``
     - 0
     - 563.440
     - identical
     - yes
   * - ``highpass_1_hz_two_channels``
     - 0
     - 508.914
     - identical
     - yes
   * - ``lowpass_30_hz_epochs``
     - 0
     - 534.657
     - identical
     - yes

.. image:: ../_static/parity/pop_eegfiltnew/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_eegfiltnew test case on macOS

Linux
~~~~~

Largest distance 7.1e-18, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``highpass_1_hz``
     - 0
     - 508.914
     - identical
     - yes
   * - ``lowpass_30_hz``
     - 0
     - 526.811
     - identical
     - yes
   * - ``bandpass_1_30_hz``
     - 0
     - 507.358
     - identical
     - yes
   * - ``bandstop_8_12_hz``
     - 3.6e-15
     - 503.380
     - 7.1e-18
     - yes
   * - ``highpass_1_hz_order_212``
     - 0
     - 502.665
     - identical
     - yes
   * - ``lowpass_30_hz_minimum_phase``
     - 0
     - 563.440
     - identical
     - yes
   * - ``highpass_1_hz_two_channels``
     - 0
     - 508.914
     - identical
     - yes
   * - ``lowpass_30_hz_epochs``
     - 0
     - 534.657
     - identical
     - yes

.. image:: ../_static/parity/pop_eegfiltnew/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_eegfiltnew test case on Linux

Windows
~~~~~~~

Largest distance 2.6e-11, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``highpass_1_hz``
     - 0
     - 508.914
     - identical
     - yes
   * - ``lowpass_30_hz``
     - 0
     - 526.811
     - identical
     - yes
   * - ``bandpass_1_30_hz``
     - 0
     - 507.358
     - identical
     - yes
   * - ``bandstop_8_12_hz``
     - 3.6e-15
     - 503.380
     - 7.1e-18
     - yes
   * - ``highpass_1_hz_order_212``
     - 0
     - 502.665
     - identical
     - yes
   * - ``lowpass_30_hz_minimum_phase``
     - 1.5e-08
     - 563.440
     - 2.6e-11
     - yes
   * - ``highpass_1_hz_two_channels``
     - 0
     - 508.914
     - identical
     - yes
   * - ``lowpass_30_hz_epochs``
     - 0
     - 534.657
     - identical
     - yes

.. image:: ../_static/parity/pop_eegfiltnew/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_eegfiltnew test case on Windows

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

   % highpass_1_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'locutoff', 1);
   value = EEG.data;

   % lowpass_30_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'hicutoff', 30);
   value = EEG.data;

   % bandpass_1_30_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'locutoff', 1, 'hicutoff', 30);
   value = EEG.data;

   % bandstop_8_12_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'locutoff', 8, 'hicutoff', 12, 'revfilt', 1);
   value = EEG.data;

   % highpass_1_hz_order_212
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'locutoff', 1, 'filtorder', 212);
   value = EEG.data;

   % lowpass_30_hz_minimum_phase
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'hicutoff', 30, 'minphase', true);
   value = EEG.data;

   % highpass_1_hz_two_channels
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'locutoff', 1, 'channels', {'FPz' 'Cz'});
   value = EEG.data;

   % lowpass_30_hz_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'hicutoff', 30);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_eegfiltnew(EEG, 'locutoff', 1, 'hicutoff', 30);
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [1 60], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # highpass_1_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, locutoff=1)
   value = EEG['data']

   # lowpass_30_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, hicutoff=30)
   value = EEG['data']

   # bandpass_1_30_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, locutoff=1, hicutoff=30)
   value = EEG['data']

   # bandstop_8_12_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, locutoff=8, hicutoff=12, revfilt=1)
   value = EEG['data']

   # highpass_1_hz_order_212
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, locutoff=1, filtorder=212)
   value = EEG['data']

   # lowpass_30_hz_minimum_phase
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, hicutoff=30, minphase=True)
   value = EEG['data']

   # highpass_1_hz_two_channels
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, locutoff=1, channels=['FPz', 'Cz'])
   value = EEG['data']

   # lowpass_30_hz_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_eegfiltnew(EEG, hicutoff=30)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_eegfiltnew(EEG, locutoff=1, hicutoff=30)
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[1, 60], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``c1e83b4fbcf48ad3a66aa726b1ce555828ae21f494e2f06af76768fbe04e35d2``
      * - ``output_eeglab_mac.png``
        - ``fa0438103e73074757f5c06435dae807415bf521504858faae4f087faed566a8``
      * - ``window_eegprep_mac.png``
        - ``dec06204167160c41366e4509fc03279578cf8f33e96d9cdc7b5bc13f70c8277``
      * - ``output_eegprep_mac.png``
        - ``98d9c7dd7787c0823de56d43b56997a1e5ca9ad353b4fb7dd222f05f1b340728``
      * - ``window_eeglab_linux.png``
        - ``17f448bc5a372715cae18f7a901164421fe10f2e1245d7f908d5f46bfd29c8d7``
      * - ``output_eeglab_linux.png``
        - ``8aa2c1b0a1703ba029a5ea8622955edbc0692c396a8ed7544c41f97e89e6a65a``
      * - ``window_eegprep_linux.png``
        - ``491acd51e28ccc0a12c5d20f32127187c866ea926b9697ae9fc279487eb8c15b``
      * - ``output_eegprep_linux.png``
        - ``92459a16726c2750f9f8672df0529e0dd02935280c421e39583c5276885ebb0a``
      * - ``window_eeglab_windows.png``
        - ``4a31990f72eb5b78926ca6ad29d07788bf491e2708028cfd4f1e345c7a1608f2``
      * - ``output_eeglab_windows.png``
        - ``6da72801b122d6f359d16e522df48fd593ea87d04d442672ceaca1bd0b55243f``
      * - ``window_eegprep_windows.png``
        - ``914b0a95d668f3b8e5e26f9b822b31db48dd9dcaac3eb731556aa95910774683``
      * - ``output_eegprep_windows.png``
        - ``d335284f7e170853d9fe3b63dfd65ec0613b2b0bd09f46e57c600401396a5f81``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

- **The band-stop case differs by 3.6e-15 µV, at one sample.** In the test case
  ``bandstop_8_12_hz``, one sample out of 976,128 differs: channel 32 (O2),
  sample 26062 counted from 1, at 203.6 s. EEGLAB returns -3.4199878e-08 µV and
  EEGPrep -3.4199875e-08 µV. The difference of 3.6e-15 µV is one single precision
  step for a value this close to zero. The next smallest value of the output is
  3.5e-05 µV, a thousand times larger, and every other sample is identical in
  the two programs. The sample and the two values are the same on macOS and on
  Linux, and the distance is the same on Windows. For data that reach 503 µV this is a distance of 7.1e-18. No issue:
  the test case passes.
- **Windows: the minimum-phase case differs by 1.5e-08 µV.** In the test case
  ``lowpass_30_hz_minimum_phase`` the distance is 2.6e-11 on Windows, for values
  up to 563 µV. This test case is identical in the two programs on macOS and on
  Linux. The Windows machine has MATLAB R2024b, against R2025b on the two other
  systems, and runs both programs as Intel code under emulation. Which of these
  explains the difference was not tested. No issue: the test case passes.
- The seven other test cases are identical in the two programs on macOS and on
  Linux, and six of them on Windows: high-pass,
  low-pass, band-pass, a filter order given by hand, a minimum-phase filter, a
  filter on two channels only, and a filter on epoched data.

**Window**

- **macOS: the EEGPrep window is 132 points shorter** and 6 points wider, 660 ×
  407 points against 654 × 539. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the title bar of the EEGPrep window is grey.** The window was not the
  active one when it was captured. This is the state of the desktop, not a
  difference between the two programs.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
  A checked box is drawn smaller in EEGPrep.
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.
  A checked box is drawn smaller in EEGPrep.
  The EEGPrep window is 6 pixels wider (692 × 413 against 686 × 413).
- **Windows: the EEGPrep window is 83 pixels taller** and 62 pixels wider, 1354 ×
  818 pixels against 1292 × 735, at a display scale of 200 %. Its rows are further
  apart. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button. An empty check box is larger and square in EEGPrep, smaller
  with rounded corners in EEGLAB.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The differences of this window are followed in issue
`#1228 <https://github.com/sccn/eegprep/issues/1228>`__.

**Output**

The figure is the spectrum from 1 to 60 Hz of the data after the 1 to 30 Hz
band-pass filter, drawn by ``pop_spectopo``. Both programs show the same drop of
about 30 dB above 30 Hz. The frequency axis has a tick every 5 Hz in EEGLAB and
every 10 Hz in EEGPrep.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB, which is wider than tall: 1111 × 725 points on macOS and
  1404 × 902 pixels on Linux. EEGPrep opens a nearly square figure: 760 × 692
  points on macOS and 770 × 693 pixels on Linux.
- **The background is white in EEGPrep** and light blue in EEGLAB.
- **The scalp maps are larger in EEGPrep** compared with the spectrum, and the
  colour bar is thinner.
- **The head outline is thicker in EEGPrep** and larger compared with its map.
- **The scalp maps are not at the same place.** EEGLAB spreads them over the
  width of the spectrum. EEGPrep places them closer together, so the third map
  stops further from the right edge.
- **The text of the axes is smaller in EEGPrep** and in another font, and the
  tick marks point outwards. In EEGLAB they point inwards.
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
