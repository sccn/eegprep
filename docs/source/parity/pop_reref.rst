:html_theme.sidebar_secondary.remove: true

pop_reref
=========

``pop_reref`` changes the reference of a dataset (menu **Tools > Re-reference the
data**). This page compares its window, the spectrum of the data after an average
reference, and the re-referenced data themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, controls, order, default values and disabled controls on macOS,
       Linux and Windows. The colour of the text and the height of the window
       differ.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background of the figure differ.
   * - Numbers
     - 5 of 6 test cases are identical to EEGLAB, bit for bit, on macOS, on
       Linux and on Windows. The sixth is at 6.2e-08, within the bound.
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
     - .. image:: ../_static/parity/pop_reref/window_eeglab_mac.png
          :width: 94.7%
          :alt: pop_reref window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_reref/window_eegprep_mac.png
          :width: 93.6%
          :alt: pop_reref window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_reref/window_eeglab_linux.png
          :width: 99.7%
          :alt: pop_reref window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_reref/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_reref window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_reref/window_eeglab_windows.png
          :width: 92.9%
          :alt: pop_reref window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_reref/window_eegprep_windows.png
          :width: 93.3%
          :alt: pop_reref window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_reref/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_reref output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_reref/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_reref output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_reref/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_reref output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_reref/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_reref output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_reref/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_reref output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_reref/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_reref output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the data of the dataset after the call (EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 6.2e-08, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``average``
     - 0
     - 461.818
     - identical
     - yes
   * - ``channel_cz``
     - 0
     - 469.994
     - identical
     - yes
   * - ``channels_t7_t8``
     - 3.1e-05
     - 493.268
     - 6.2e-08
     - yes
   * - ``channel_cz_kept``
     - 0
     - 469.994
     - identical
     - yes
   * - ``average_without_eog``
     - 0
     - 445.387
     - identical
     - yes
   * - ``average_epochs``
     - 0
     - 460.983
     - identical
     - yes

.. image:: ../_static/parity/pop_reref/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_reref test case on macOS

Linux
~~~~~

Largest distance 6.2e-08, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``average``
     - 0
     - 461.818
     - identical
     - yes
   * - ``channel_cz``
     - 0
     - 469.994
     - identical
     - yes
   * - ``channels_t7_t8``
     - 3.1e-05
     - 493.268
     - 6.2e-08
     - yes
   * - ``channel_cz_kept``
     - 0
     - 469.994
     - identical
     - yes
   * - ``average_without_eog``
     - 0
     - 445.387
     - identical
     - yes
   * - ``average_epochs``
     - 0
     - 460.983
     - identical
     - yes

.. image:: ../_static/parity/pop_reref/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_reref test case on Linux

Windows
~~~~~~~

Largest distance 6.2e-08, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``average``
     - 0
     - 461.818
     - identical
     - yes
   * - ``channel_cz``
     - 0
     - 469.994
     - identical
     - yes
   * - ``channels_t7_t8``
     - 3.1e-05
     - 493.268
     - 6.2e-08
     - yes
   * - ``channel_cz_kept``
     - 0
     - 469.994
     - identical
     - yes
   * - ``average_without_eog``
     - 0
     - 445.387
     - identical
     - yes
   * - ``average_epochs``
     - 0
     - 460.983
     - identical
     - yes

.. image:: ../_static/parity/pop_reref/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_reref test case on Windows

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

   % average
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, []);
   value = EEG.data;

   % channel_cz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, 14);
   value = EEG.data;

   % channels_t7_t8
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, [11 15]);
   value = EEG.data;

   % channel_cz_kept
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, 14, 'keepref', 'on');
   value = EEG.data;

   % average_without_eog
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, [], 'exclude', [2 6]);
   value = EEG.data;

   % average_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, []);
   value = EEG.data;

   % output figure, drawn from the first test case
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_reref(EEG, []);
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # average
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_reref(EEG, [])
   value = EEG['data']

   # channel_cz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_reref(EEG, 14)
   value = EEG['data']

   # channels_t7_t8
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_reref(EEG, [11, 15])
   value = EEG['data']

   # channel_cz_kept
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_reref(EEG, 14, keepref='on')
   value = EEG['data']

   # average_without_eog
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_reref(EEG, [], exclude=[2, 6])
   value = EEG['data']

   # average_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_reref(EEG, [])
   value = EEG['data']

   # output figure, drawn from the first test case
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_reref(EEG, [])
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``d9313eb36db71c48070ea250b89dc593e54dfea486cb684a97f41dc2d9ecb351``
      * - ``output_eeglab_mac.png``
        - ``dcc4e0263774f99fcd56dc1490ac7f44c10dfafd3383fa2a05ba74dc0ca6b9a9``
      * - ``window_eegprep_mac.png``
        - ``4300180b1651c37720eede637556953548885f29c40181d02d9677f6f0656a7c``
      * - ``output_eegprep_mac.png``
        - ``7d31ea0951cbcb3f6bb5e220c959f74c749b3b8559c857910246691a9a7ded2b``
      * - ``window_eeglab_linux.png``
        - ``6121e8f94b69a3d96629c84b4b1442081e479666ed5bd68991e039f8cb9a899d``
      * - ``output_eeglab_linux.png``
        - ``18816e2f480bcf5dec6353cb68d176359e74aeb119192a5be6630fa8f0d86575``
      * - ``window_eegprep_linux.png``
        - ``b2921ed3426bc58bae0400ab77276898b0a9d93d3ff454ccf5d43ede302268ac``
      * - ``output_eegprep_linux.png``
        - ``f40294f8fbfc4ed16558554174547d006f8645d2f4dac9206b5a28e5debab511``
      * - ``window_eeglab_windows.png``
        - ``7710a01ffd5525b7b725c9900523b17c1b0b26ae84f71b1b69a860c592a5f047``
      * - ``output_eeglab_windows.png``
        - ``6c45b7d7146dd96d90cc482a6b9cd27a675522af1a7cf4f34af969338404f09b``
      * - ``window_eegprep_windows.png``
        - ``c06046ac854dc36db82d0167636f302d0ab3590f1be8e18ff0fdd81bb1fcdf5b``
      * - ``output_eegprep_windows.png``
        - ``fa379a1aa0663aa96005664cf6147e05a013fe9b511d9637b24a8ff1b56428fc``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

- **With two reference channels, some values differ by one rounding step.** In
  the test case ``channels_t7_t8`` (reference = mean of T7 and T8) the distance
  is 6.2e-08 on the three systems. The largest difference is 3.1e-05 µV for values up
  to 493 µV, which is exactly one rounding step of a single precision number of
  that size. EEGLAB applies a re-referencing matrix to its single precision
  data (``reref.m``, line 236). With two reference channels each value is a sum
  of three terms (the channel, minus half of T7, minus half of T8) computed in
  single precision, so an intermediate result is rounded before the final one.
  EEGPrep computes the mean and the subtraction in double precision and rounds
  once at the end. This cause is read in the code of the two programs, not
  measured. No issue: the test case passes.
- The five other test cases are identical in the two programs. With one
  reference channel there is one subtraction and one rounding in both programs.
  For the average reference EEGLAB converts the data to double precision first,
  as EEGPrep does.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 114 points shorter** and 7 points narrower, 583 ×
  354 points against 590 × 468. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
  A checked box is drawn smaller in EEGPrep.
- **macOS: the label** ``uV`` **sits higher than the middle of its edit box in
  EEGPrep.** It is centred on the edit box in EEGLAB. On Linux the label is at
  the same height in both programs.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.
  A checked box is drawn smaller in EEGPrep.
  Both windows have the same size within 2 pixels (623 × 360 against 621 × 360).
- **Windows: the EEGPrep window is 71 pixels taller**, 1162 × 712 pixels against
  1158 × 641, at a display scale of 200 %. Its rows are further apart. This is the
  reverse of macOS: EEGPrep gives a window the same height on every system, and on
  Windows that height is larger than the one of EEGLAB. The height on Windows is
  followed in issue `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button. An empty check box is larger and square in EEGPrep, smaller
  with rounded corners in EEGLAB.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The earlier differences of this window were closed in issue
`#794 <https://github.com/sccn/eegprep/issues/794>`__.

**Output**

The figure is the spectrum of the data after an average reference, drawn by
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
