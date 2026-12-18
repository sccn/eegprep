:html_theme.sidebar_secondary.remove: true

pop_resample
============

``pop_resample`` changes the sampling rate of a dataset (menu **Tools > Change
sampling rate**). This page compares its window, the spectrum of the resampled
data, and the resampled data themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, label, default value and buttons on macOS and Linux. The colour
       of the text and the height of the window on macOS differ.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background
       of the figure differ.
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
     - .. image:: ../_static/parity/pop_resample/window_eeglab_mac.png
          :width: 96.5%
          :alt: pop_resample window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_resample/window_eegprep_mac.png
          :width: 96.2%
          :alt: pop_resample window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_resample/window_eeglab_linux.png
          :width: 100.0%
          :alt: pop_resample window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_resample/window_eegprep_linux.png
          :width: 99.7%
          :alt: pop_resample window in EEGPrep (Python) on Linux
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
     - .. image:: ../_static/parity/pop_resample/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_resample output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_resample/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_resample output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_resample/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_resample output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_resample/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_resample output in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. The Windows machine was out of memory on December 17, 2026.
     - No capture yet. The Windows machine was out of memory on December 17, 2026.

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
   * - ``to_100_hz``
     - 0
     - 531.038
     - identical
     - yes
   * - ``to_100_hz_event_latencies``
     - 0
     - 23676.379
     - identical
     - yes
   * - ``to_64_hz``
     - 0
     - 538.346
     - identical
     - yes
   * - ``to_256_hz``
     - 0
     - 537.644
     - identical
     - yes
   * - ``to_100_hz_cutoff_0p8``
     - 0
     - 527.711
     - identical
     - yes
   * - ``to_100_hz_epochs``
     - 0
     - 524.614
     - identical
     - yes

.. image:: ../_static/parity/pop_resample/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_resample test case on macOS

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
   * - ``to_100_hz``
     - 0
     - 531.038
     - identical
     - yes
   * - ``to_100_hz_event_latencies``
     - 0
     - 23676.379
     - identical
     - yes
   * - ``to_64_hz``
     - 0
     - 538.346
     - identical
     - yes
   * - ``to_256_hz``
     - 0
     - 537.644
     - identical
     - yes
   * - ``to_100_hz_cutoff_0p8``
     - 0
     - 527.711
     - identical
     - yes
   * - ``to_100_hz_epochs``
     - 0
     - 524.614
     - identical
     - yes

.. image:: ../_static/parity/pop_resample/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_resample test case on Linux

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

   % to_100_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 100);
   value = EEG.data;

   % to_100_hz_event_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 100);
   value = [EEG.event.latency];

   % to_64_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 64);
   value = EEG.data;

   % to_256_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 256);
   value = EEG.data;

   % to_100_hz_cutoff_0p8
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 100, 0.8, 0.4);
   value = EEG.data;

   % to_100_hz_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 100);
   value = EEG.data;

   % output figure, drawn from the first test case
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_resample(EEG, 100);
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # to_100_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_resample(EEG, 100)
   value = EEG['data']

   # to_100_hz_event_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_resample(EEG, 100)
   value = [event['latency'] for event in EEG['event']]

   # to_64_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_resample(EEG, 64)
   value = EEG['data']

   # to_256_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_resample(EEG, 256)
   value = EEG['data']

   # to_100_hz_cutoff_0p8
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_resample(EEG, 100, fc=0.8, df=0.4)
   value = EEG['data']

   # to_100_hz_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_resample(EEG, 100)
   value = EEG['data']

   # output figure, drawn from the first test case
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_resample(EEG, 100)
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``fb910da2aa41d78bc23928ce4d3531876f666217a622b1619fa4edff97ecab3d``
      * - ``output_eeglab_mac.png``
        - ``2492412fbc7f6544455547ffdac0bd46f79f8cd8d03c5c1124f8671a570f6bfc``
      * - ``window_eegprep_mac.png``
        - ``23d8eccc5c33f05f99d52f978a5855557b520e202d6946264b7a6bbaa7a328d4``
      * - ``output_eegprep_mac.png``
        - ``712382bb2655cb177915abbb8d76d3c40543a4265a03125d0b13e233c22adbac``
      * - ``window_eeglab_linux.png``
        - ``4c0ea444492784e0904e05d7e09b755e97520c9bd8743e86cedfc9c6a1aaf496``
      * - ``output_eeglab_linux.png``
        - ``fe9cb8d149af7e63f9a494e59f0a63c102eaf0e9373d14815dbf5a511cd5df08``
      * - ``window_eegprep_linux.png``
        - ``d5a20ec4bd739f7f289ca4d2ff70994b4857ad6889be50d1a3e64a6c049f645b``
      * - ``output_eegprep_linux.png``
        - ``745c8624428f32c7b6178af59af96ed1df07c41d9d3d3161d25d594db9d4f32c``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The resampled data and the event latencies are identical in the two
programs for the six test cases, on macOS and on Linux.

**Window**

- **The number in the edit box is dark blue in EEGPrep** and black in EEGLAB, on
  both systems.
- **macOS: the EEGPrep window is taller**, 276 × 249 points against 277 × 227. The
  height of the EEGPrep windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button. Both windows have the same size within one pixel (286 × 181
  against 287 × 181).

The window differences are followed in issue
`#1224 <https://github.com/sccn/eegprep/issues/1224>`__.

**Output**

The figure is the spectrum of the data resampled to 100 Hz, drawn by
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

The figure differences are followed in issue
`#1223 <https://github.com/sccn/eegprep/issues/1223>`__.
