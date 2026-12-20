:html_theme.sidebar_secondary.remove: true

pop_eegthresh
=============

``pop_eegthresh`` marks or rejects the epochs whose values go below a lower limit
or above an upper limit (menu **Tools > Reject data epochs > Reject extreme
values**). This page compares its window, the ERP after the marked epochs are
rejected, and the rejection flags and the data themselves, in EEGLAB and in
EEGPrep. How a comparison is made and what its bound means is explained in
:doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows.
       The colour of the text and the size of the window differ.
   * - Output
     - The ERP traces and the scalp map show the same data. The layout and the
       colours of the figure differ.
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
     - .. image:: ../_static/parity/pop_eegthresh/window_eeglab_mac.png
          :width: 94.8%
          :alt: pop_eegthresh window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_eegthresh/window_eegprep_mac.png
          :width: 96.3%
          :alt: pop_eegthresh window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_eegthresh/window_eeglab_linux.png
          :width: 98.9%
          :alt: pop_eegthresh window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_eegthresh/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_eegthresh window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_eegthresh/window_eeglab_windows.png
          :width: 94.4%
          :alt: pop_eegthresh window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_eegthresh/window_eegprep_windows.png
          :width: 98.1%
          :alt: pop_eegthresh window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_eegthresh/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_eegthresh output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_eegthresh/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_eegthresh output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_eegthresh/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_eegthresh output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_eegthresh/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_eegthresh output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_eegthresh/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_eegthresh output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_eegthresh/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_eegthresh output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the rejection flags of the epochs after the call (EEG.reject.rejthresh for channel data, EEG.reject.icarejthresh for components, one 0 or 1 per epoch), the flags of each channel in each epoch (EEG.reject.rejthreshE) or the returned list of marked epochs written as one 0 or 1 per epoch, where the name of the test case says so, and the data of the dataset (EEG.data) in the test cases that reject the marked epochs: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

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
   * - ``all_channels_100_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_100_microvolts_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_100_microvolts_returned_trials``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_75_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``three_channels_three_thresholds``
     - 0
     - 1.000
     - identical
     - yes
   * - ``window_0_to_500_ms_75_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_limit_30``
     - 0
     - 1.000
     - identical
     - yes
   * - ``reject_all_channels_100_microvolts``
     - 0
     - 98.969
     - identical
     - yes
   * - ``reject_components_1_to_5_limit_30``
     - 0
     - 135.002
     - identical
     - yes

.. image:: ../_static/parity/pop_eegthresh/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_eegthresh test case on macOS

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
   * - ``all_channels_100_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_100_microvolts_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_100_microvolts_returned_trials``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_75_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``three_channels_three_thresholds``
     - 0
     - 1.000
     - identical
     - yes
   * - ``window_0_to_500_ms_75_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_limit_30``
     - 0
     - 1.000
     - identical
     - yes
   * - ``reject_all_channels_100_microvolts``
     - 0
     - 98.969
     - identical
     - yes
   * - ``reject_components_1_to_5_limit_30``
     - 0
     - 135.002
     - identical
     - yes

.. image:: ../_static/parity/pop_eegthresh/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_eegthresh test case on Linux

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
   * - ``all_channels_100_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_100_microvolts_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_100_microvolts_returned_trials``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_75_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``three_channels_three_thresholds``
     - 0
     - 1.000
     - identical
     - yes
   * - ``window_0_to_500_ms_75_microvolts``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_limit_30``
     - 0
     - 1.000
     - identical
     - yes
   * - ``reject_all_channels_100_microvolts``
     - 0
     - 98.969
     - identical
     - yes
   * - ``reject_components_1_to_5_limit_30``
     - 0
     - 135.002
     - identical
     - yes

.. image:: ../_static/parity/pop_eegthresh/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_eegthresh test case on Windows

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `522b54294 <https://github.com/sccn/eeglab/commit/522b542946229bf77a0907da3b1cfe1eb5eaea5d>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `125200891 <https://github.com/sccn/eegprep/commit/125200891ecb0fa1103426a2864ce4cb9a6b6093>`__ of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data_epochs_ica.set`` of that EEGLAB commit, with the ``.fdt`` data file of each dataset. Their SHA-256 digests are the same on every system.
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

   % all_channels_100_microvolts
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:32, -100, 100, EEG.xmin, EEG.xmax, 0, 0);
   value = EEG.reject.rejthresh;

   % all_channels_100_microvolts_channel_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:32, -100, 100, EEG.xmin, EEG.xmax, 0, 0);
   value = EEG.reject.rejthreshE;

   % all_channels_100_microvolts_returned_trials
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:32, -100, 100, EEG.xmin, EEG.xmax, 0, 0);
   value = ismember(1:EEG.trials, Irej);

   % ten_channels_75_microvolts
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:10, -75, 75, EEG.xmin, EEG.xmax, 0, 0);
   value = EEG.reject.rejthresh;

   % three_channels_three_thresholds
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, [2 6 13], [-150 -150 -50], [150 150 50], EEG.xmin, EEG.xmax, 0, 0);
   value = EEG.reject.rejthresh;

   % window_0_to_500_ms_75_microvolts
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:32, -75, 75, 0, 0.5, 0, 0);
   value = EEG.reject.rejthresh;

   % components_1_to_5_limit_30
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 0, 1:5, -30, 30, EEG.xmin, EEG.xmax, 0, 0);
   value = EEG.reject.icarejthresh;

   % reject_all_channels_100_microvolts
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:32, -100, 100, EEG.xmin, EEG.xmax, 0, 1);
   value = EEG.data;

   % reject_components_1_to_5_limit_30
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 0, 1:5, -30, 30, EEG.xmin, EEG.xmax, 0, 1);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_eegthresh(EEG, 1, 1:32, -100, 100, EEG.xmin, EEG.xmax, 0, 1);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # all_channels_100_microvolts
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 33)), -100, 100, EEG['xmin'], EEG['xmax'], 0, 0)
   value = EEG['reject']['rejthresh']

   # all_channels_100_microvolts_channel_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 33)), -100, 100, EEG['xmin'], EEG['xmax'], 0, 0)
   value = EEG['reject']['rejthreshE']

   # all_channels_100_microvolts_returned_trials
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 33)), -100, 100, EEG['xmin'], EEG['xmax'], 0, 0)
   value = np.isin(np.arange(1, EEG['trials'] + 1), Irej)

   # ten_channels_75_microvolts
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 11)), -75, 75, EEG['xmin'], EEG['xmax'], 0, 0)
   value = EEG['reject']['rejthresh']

   # three_channels_three_thresholds
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, [2, 6, 13], [-150, -150, -50], [150, 150, 50], EEG['xmin'], EEG['xmax'], 0, 0)
   value = EEG['reject']['rejthresh']

   # window_0_to_500_ms_75_microvolts
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 33)), -75, 75, 0, 0.5, 0, 0)
   value = EEG['reject']['rejthresh']

   # components_1_to_5_limit_30
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 0, list(range(1, 6)), -30, 30, EEG['xmin'], EEG['xmax'], 0, 0)
   value = EEG['reject']['icarejthresh']

   # reject_all_channels_100_microvolts
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 33)), -100, 100, EEG['xmin'], EEG['xmax'], 0, 1)
   value = EEG['data']

   # reject_components_1_to_5_limit_30
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 0, list(range(1, 6)), -30, 30, EEG['xmin'], EEG['xmax'], 0, 1)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_eegthresh(EEG, 1, list(range(1, 33)), -100, 100, EEG['xmin'], EEG['xmax'], 0, 1)
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``6982d7995584f7f9267ddd39efe729820768fd034a71ec8a2acc2c63575baff5``
      * - ``output_eeglab_mac.png``
        - ``52e2aa998e44172d518bf9b9b7699db4a45e2dbf24666bbdcbb731f75b20ccd5``
      * - ``window_eegprep_mac.png``
        - ``b20b7afdc396eef484bf9b2a5734f5dcb1dc9a8ed06e271b5b5068995b3adaef``
      * - ``output_eegprep_mac.png``
        - ``4cab446549a9c375422bb2132b07215d117bd07e4c4285924a7c32b526773cb9``
      * - ``window_eeglab_linux.png``
        - ``a5c03470c9a1164975bf71bb8277f3031ed7704e63285c7316b04f6c3603efa4``
      * - ``output_eeglab_linux.png``
        - ``7e511a642a1cd99145913b6bd5fdde82bd74cdf9df3d7d25781d7f824bb7cbee``
      * - ``window_eegprep_linux.png``
        - ``ab17f128a6aa677016fa314d5a242021e91f831974eb27754e2cec796c5e48c9``
      * - ``output_eegprep_linux.png``
        - ``d78e5d84800f8aa44f8ff078238d94919f0a2848545f39e6655726d78f523914``
      * - ``window_eeglab_windows.png``
        - ``14ceb1a5bf37749c80d251b4babfa6371e171509cfe1e210830446857dd5d61c``
      * - ``output_eeglab_windows.png``
        - ``0743c98d0c0c12c17ee1de248fc42086e67a1da3940b103e8f7e98df4e505a76``
      * - ``window_eegprep_windows.png``
        - ``b89831272e50bab1a1c664532ddab9d53f47746fe3b3445def4373c40b8115ad``
      * - ``output_eegprep_windows.png``
        - ``5ea9e4a85d6a8a639821869cf9a2bc06f4be5973712749f215eb16ad467454a3``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

None. The rejection flags of the epochs, the flags of each channel in each
epoch, the returned list of marked epochs and the data after the rejection are
identical in the two programs for the nine test cases, on macOS, on Linux and on
Windows. The size of the result is the same too: 51 of the 80 epochs are left
when all channels are tested at 100 µV, and 40 are left when components 1 to 5
are tested at a limit of 30.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 104 points shorter** and 14 points wider, 882 ×
  328 points against 868 × 432. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 points above the middle of its
  edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The label of the minimum threshold is 356 points wide against 363 in EEGLAB.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close.
- **Linux: the EEGPrep window is 10 pixels wider** (916 × 334 against 906 × 334).
  The edit boxes and the buttons are at the same height in both windows, and the
  text of the labels sits 2 pixels lower in EEGPrep.
- **Windows: the EEGPrep window is 66 pixels taller** and 68 pixels wider, 1798 ×
  660 pixels against 1730 × 594, at a display scale of 200 %. Its rows are further
  apart and its edit boxes are 44 pixels high against 40. This is the reverse of
  macOS: EEGPrep gives a window the same height on every system, and on Windows
  that height is larger than the one of EEGLAB. The height on Windows is followed
  in issue `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The edit boxes have a thicker and darker border
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button. An
  empty check box is larger and square in EEGPrep, smaller with rounded corners
  in EEGLAB.
- **Windows: the text of the window is not in the same font** in the two
  programs. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the ERP of the 51 epochs of ``eeglab_data_epochs_ica.set`` that are
left when the epochs with a value below -100 µV or above 100 µV in one of the 32
channels are rejected, drawn by ``pop_timtopo``.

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
  leaves a gap. This line is thicker in EEGLAB. It leans to the right in EEGLAB
  and to the left in EEGPrep. The vertical blue line under it spans the same
  range of the data in both programs and is thicker in EEGPrep.
- **The y axis does not have the same ticks** on macOS and Linux: one every 5 µV
  in EEGLAB, one every 10 µV in EEGPrep. EEGLAB also draws tick marks on the top
  and right sides of the plot. The tick marks point into the plot in EEGLAB and
  out of it in EEGPrep.
- **The text is not the same**: the font differs, the axis labels are larger in
  EEGLAB, and the latency above the map (``430``) is bold in EEGPrep and regular
  in EEGLAB. The ``µ`` of the y axis label is slanted in EEGLAB and upright in
  EEGPrep. Negative tick labels have a hyphen in EEGLAB (``-1000``) and the
  longer minus sign in EEGPrep (``−1000``).
- **The scalp map does not have the same size.** Its outline is 137 points across
  in EEGLAB against 118 in EEGPrep on macOS, and 170 pixels against 118 on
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
  where R2025b has a toolstrip, and it opens as a separate window by itself. In
  this smaller figure the y axis has one tick every 10 µV, as in EEGPrep, the
  title sits just above the latency of the map, and the ``+`` is drawn over the
  edge of the colour bar. The map is 173 pixels across against 237 in EEGPrep,
  15 % of the width of the figure in both programs.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
