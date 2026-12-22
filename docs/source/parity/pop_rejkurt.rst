:html_theme.sidebar_secondary.remove: true

pop_rejkurt
===========

``pop_rejkurt`` marks or rejects the epochs whose kurtosis is too far from that of
the other epochs, in one channel or over all the channels (menu **Tools > Reject
data epochs > Reject by kurtosis**). This page compares its window, the ERP after
the marked epochs are rejected, and the rejection flags, the kurtosis and the
data themselves, in EEGLAB and in EEGPrep. How a comparison is made and what its
bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows.
       The colour of the text, the shape of the menu and the size of the window
       differ.
   * - Output
     - The ERP traces and the scalp map show the same data. The layout and the
       colours of the figure differ.
   * - Numbers
     - The 9 test cases are within the bound on macOS, Linux and Windows. Five
       are identical to EEGLAB. The largest distance is 2.0e-06.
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
     - .. image:: ../_static/parity/pop_rejkurt/window_eeglab_mac.png
          :width: 94.7%
          :alt: pop_rejkurt window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejkurt/window_eegprep_mac.png
          :width: 96.4%
          :alt: pop_rejkurt window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejkurt/window_eeglab_linux.png
          :width: 98.7%
          :alt: pop_rejkurt window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejkurt/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_rejkurt window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejkurt/window_eeglab_windows.png
          :width: 93.9%
          :alt: pop_rejkurt window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejkurt/window_eegprep_windows.png
          :width: 95.1%
          :alt: pop_rejkurt window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rejkurt/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rejkurt output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejkurt/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_rejkurt output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejkurt/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rejkurt output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejkurt/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_rejkurt output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejkurt/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rejkurt output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejkurt/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_rejkurt output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the quantity that the name of the test case says: the rejection flag of each of the 80 epochs (1 marked, 0 kept), the normalized kurtosis the flags come from (EEG.stats), or the data of the dataset once the marked epochs are removed (EEG.data). One bound for all of them: the flags, which are 0 or 1, pass only when identical: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 2.0e-06, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``channels_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``channels_mark_single_channel_kurtosis``
     - 4.3e-06
     - 6.445
     - 6.6e-07
     - yes
   * - ``channels_mark_all_channel_kurtosis``
     - 1.2e-05
     - 5.996
     - 2.0e-06
     - yes
   * - ``channels_reject_data``
     - 0
     - 242.552
     - identical
     - yes
   * - ``ten_channels_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_mark_all_channel_kurtosis``
     - 1.2e-05
     - 5.996
     - 2.0e-06
     - yes
   * - ``lower_and_upper_limits_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_mark_single_component_kurtosis``
     - 4.8e-06
     - 8.254
     - 5.8e-07
     - yes
   * - ``components_reject_data``
     - 0
     - 440.878
     - identical
     - yes

.. image:: ../_static/parity/pop_rejkurt/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejkurt test case on macOS

Linux
~~~~~

Largest distance 2.0e-06, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``channels_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``channels_mark_single_channel_kurtosis``
     - 4.3e-06
     - 6.445
     - 6.6e-07
     - yes
   * - ``channels_mark_all_channel_kurtosis``
     - 1.2e-05
     - 5.996
     - 2.0e-06
     - yes
   * - ``channels_reject_data``
     - 0
     - 242.552
     - identical
     - yes
   * - ``ten_channels_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_mark_all_channel_kurtosis``
     - 1.2e-05
     - 5.996
     - 2.0e-06
     - yes
   * - ``lower_and_upper_limits_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_mark_single_component_kurtosis``
     - 4.7e-06
     - 8.254
     - 5.7e-07
     - yes
   * - ``components_reject_data``
     - 0
     - 440.878
     - identical
     - yes

.. image:: ../_static/parity/pop_rejkurt/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejkurt test case on Linux

Windows
~~~~~~~

Largest distance 2.0e-06, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``channels_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``channels_mark_single_channel_kurtosis``
     - 4.3e-06
     - 6.445
     - 6.6e-07
     - yes
   * - ``channels_mark_all_channel_kurtosis``
     - 1.2e-05
     - 5.996
     - 2.0e-06
     - yes
   * - ``channels_reject_data``
     - 0
     - 242.552
     - identical
     - yes
   * - ``ten_channels_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_mark_all_channel_kurtosis``
     - 1.2e-05
     - 5.996
     - 2.0e-06
     - yes
   * - ``lower_and_upper_limits_mark_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_mark_single_component_kurtosis``
     - 4.3e-06
     - 8.254
     - 5.2e-07
     - yes
   * - ``components_reject_data``
     - 0
     - 440.878
     - identical
     - yes

.. image:: ../_static/parity/pop_rejkurt/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejkurt test case on Windows

How it was made
---------------

- **Date:** 2026-12-21 (UTC).
- **EEGLAB:** commit `c801707b8 <https://github.com/sccn/eeglab/commit/c801707b805991d5ed2f8c2dc94b72bdc2c02551>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `557438aee <https://github.com/sccn/eegprep/commit/557438aee938f1c0d711dacbcf39084142c16a8e>`__ of the default branch, a clean clone on each system.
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

   % channels_mark_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:32, 3, 3, 0, 0);
   value = EEG.reject.rejkurt;

   % channels_mark_single_channel_kurtosis
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:32, 3, 3, 0, 0);
   value = EEG.stats.kurtE;

   % channels_mark_all_channel_kurtosis
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:32, 3, 3, 0, 0);
   value = EEG.stats.kurt';

   % channels_reject_data
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:32, 3, 3, 0, 1);
   value = EEG.data;

   % ten_channels_mark_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:10, 3, 3, 0, 0);
   value = EEG.reject.rejkurt;

   % ten_channels_mark_all_channel_kurtosis
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:10, 3, 3, 0, 0);
   value = EEG.stats.kurt';

   % lower_and_upper_limits_mark_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:32, [-2 3], [-2.5 4], 0, 0);
   value = EEG.reject.rejkurt;

   % components_mark_single_component_kurtosis
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 0, 1:32, 5, 5, 0, 0);
   value = EEG.stats.icakurtE;

   % components_reject_data
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 0, 1:32, 4, 4, 0, 1);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_rejkurt(EEG, 1, 1:32, 3, 3, 0, 1);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # channels_mark_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 33)), 3, 3, 0, 0)
   value = EEG['reject']['rejkurt']

   # channels_mark_single_channel_kurtosis
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 33)), 3, 3, 0, 0)
   value = EEG['stats']['kurtE']

   # channels_mark_all_channel_kurtosis
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 33)), 3, 3, 0, 0)
   value = EEG['stats']['kurt']

   # channels_reject_data
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 33)), 3, 3, 0, 1)
   value = EEG['data']

   # ten_channels_mark_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 11)), 3, 3, 0, 0)
   value = EEG['reject']['rejkurt']

   # ten_channels_mark_all_channel_kurtosis
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 11)), 3, 3, 0, 0)
   value = EEG['stats']['kurt']

   # lower_and_upper_limits_mark_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 33)), [-2, 3], [-2.5, 4], 0, 0)
   value = EEG['reject']['rejkurt']

   # components_mark_single_component_kurtosis
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 0, list(range(1, 33)), 5, 5, 0, 0)
   value = EEG['stats']['icakurtE']

   # components_reject_data
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 0, list(range(1, 33)), 4, 4, 0, 1)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_rejkurt(EEG, 1, list(range(1, 33)), 3, 3, 0, 1)
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``6a492a134e33fe717a877380476afeae99017877063aeb9f1b28608c4792cad9``
      * - ``output_eeglab_mac.png``
        - ``f5eb42e426fac9bfe3d8c6fe915b9878935ecfd02aca6799cee5cb77611e47c4``
      * - ``window_eegprep_mac.png``
        - ``5d9ceb50a5f9bd36719911f8895259b42534d4bb874c513d22c529e65ae7f35b``
      * - ``output_eegprep_mac.png``
        - ``ac5a9e01910443af4c842aedf2f3d5d9f635e84e7aa859dcdb93b7c328f59c05``
      * - ``window_eeglab_linux.png``
        - ``bc458047a636ad8e558b1f84e698d629ddfafcefdaed4180ea7d9f02ccc0dca9``
      * - ``output_eeglab_linux.png``
        - ``ff7cdd1aebc37f143f9cc15e487c7a0b43a6eb4aa33ddf36758ff4c1754be77e``
      * - ``window_eegprep_linux.png``
        - ``fc87acbcc3e0914dbf47a4ec8438e4151f1e489a4405b82ecf56bb51aab09d1b``
      * - ``output_eegprep_linux.png``
        - ``2823b10ed93080b971d7b6bb5334a27cdf2d481a925abda161dcc7476e4150c9``
      * - ``window_eeglab_windows.png``
        - ``26f2f942c78d59c278a0760b066e6883fadc44ed21b50391163ca11ed7903eec``
      * - ``output_eeglab_windows.png``
        - ``937705a9cda9a7e97fdb48fc3cbe65ff607253c1ec4ebafdf2a701e86dc505d6``
      * - ``window_eegprep_windows.png``
        - ``3ddb681450d4dc74147c5dd759881c8938a966a6623f20555cf48416d6f3e14d``
      * - ``output_eegprep_windows.png``
        - ``36695818e5c61992eef7541197cc0757083ee8f2a218da52f4310f7da4720d2f``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-05. The same epochs are marked in the two programs in
every test case, on the three systems. Three of the four nonzero distances are the
same on all three systems. The distance for component kurtosis varies in its
last digits from one system to another.

Until pull request `#1278 <https://github.com/sccn/eegprep/pull/1278>`__, EEGPrep
computed the kurtosis statistics from the selected channels only, and the
distance for ``ten_channels_mark_all_channel_kurtosis`` was 0.35. It is now
2.0e-06, the same as with all 32 channels.

- All nine test cases are within the bound. The flags are identical. At 3
  standard deviations, both programs mark 17 of the 80 epochs with all 32
  channels and 8 with channels 1 to 10. With a lower and an upper limit, both
  mark 19 epochs. The data after rejection are identical too. There are 63
  epochs left with the channels and 69 with the components. The four test
  cases that compare kurtosis itself have distances of at most 2.0e-06.
  EEGLAB computes kurtosis on single precision data. EEGPrep converts the data
  to double precision before computing kurtosis. This possible cause of the
  small differences is read in the code, not measured.
- The distance for component kurtosis is 5.8e-07 on macOS, 5.7e-07 on Linux
  and 5.2e-07 on Windows. The EEGLAB values are identical on macOS and Linux.
  On Windows they differ from those on macOS by at most 4.9e-06. The EEGPrep
  values differ from those on macOS by at most 1.8e-06 on Linux and 2.4e-06
  on Windows. Since pull request
  `#1281 <https://github.com/sccn/eegprep/pull/1281>`__, EEGPrep computes
  component activations with a single precision matrix product, as EEGLAB
  does. Rounding in this product can vary across systems. This possible cause
  is read in the code, not measured.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 96 points shorter** and 15 points wider, 842 ×
  301 points against 827 × 397. Its rows are closer together, its edit boxes are
  22 points high against 30 and its buttons 24 against 32. A label sits 4 to 5
  points above the middle of its edit box, against 2 points below in EEGLAB.
  EEGPrep gives a window the same height on every system, the one EEGLAB gives it
  on Linux, while EEGLAB makes its own windows 1.5 times taller on macOS. This
  difference is intended and was decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the menu** ``EEGPLOT`` **does not have the same shape.** EEGLAB
  draws it with rounded corners and a triangle, EEGPrep with square corners and a
  chevron.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the check boxes do not have the same size.** Both are 14 points wide
  in EEGLAB. In EEGPrep the checked box is drawn smaller (11 × 13 points) and
  without a border, and the empty box is 15 points wide.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The label of the first row is 221 points wide against 227 in EEGLAB.
- On macOS, the title bars of both windows and both figures are grey in these
  captures. This reflects the state of the desktop (see :doc:`index`).
- **Linux: the buttons and the menu are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close. The icon at
  its left end is the MATLAB logo in EEGLAB and an empty window in EEGPrep.
- **Linux: the EEGPrep window is 11 pixels wider** (873 × 307 against 862 × 307).
  The edit boxes and the buttons are at the same height in both windows, and the
  text of the labels sits 2 pixels lower in EEGPrep.
- **Linux: the checked box is drawn smaller in EEGPrep**, 13 pixels against 14,
  and its check mark is dark blue and thinner. It is black in EEGLAB. The empty
  box is 15 pixels wide against 14.
- **Windows: the EEGPrep window is 59 pixels taller** and 20 pixels wider, 1660 ×
  606 pixels against 1640 × 547, at a display scale of 200 %. Its rows are further
  apart, its edit boxes are 44 pixels high against 40 and its buttons 48 against
  42. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons and the menu are grey or white with a dark border in
  EEGPrep**, nearly white with a thin border in EEGLAB. The edit boxes have a
  thicker and darker border in EEGPrep, and the chevron of the menu is larger.
  The EEGPrep title bar has no minimize and no maximize button. The empty check
  box is larger and square in EEGPrep, 30 pixels against 26, and has rounded
  corners in EEGLAB.
- **Windows: the text of the window is not in the same font** in the two
  programs. The label of the first row is 432 pixels wide in EEGPrep against 452
  in EEGLAB. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the ERP of the 63 epochs of ``eeglab_data_epochs_ica.set`` that are
left when the 17 epochs marked at 3 standard deviations in the 32 channels are
rejected, drawn by ``pop_timtopo``.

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
- **The scalp map does not have the same size.** Its outline is 136 points across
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
  edge of the colour bar. The map is 173 pixels across against 236 in EEGPrep,
  15 % of the width of the figure in both programs.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
