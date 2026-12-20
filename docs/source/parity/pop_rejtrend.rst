:html_theme.sidebar_secondary.remove: true

pop_rejtrend
============

``pop_rejtrend`` marks or rejects the epochs that hold a linear trend: a straight
line fitted to the data of a channel has a slope above a limit and fits the data
closely enough (menu **Tools > Reject data epochs > Reject by linear
trend/variance**). This page compares its window, the ERP after the marked epochs
are rejected, and the rejection flags and the data themselves, in EEGLAB and in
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
     - **1 of 9 test cases fails**, on macOS, on Linux and on Windows: for five
       components out of 32, the table of flags of each component has 5 rows in
       EEGLAB and 32 in EEGPrep. The flags themselves are the same. The 8 others
       are identical to EEGLAB, bit for bit.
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
     - .. image:: ../_static/parity/pop_rejtrend/window_eeglab_mac.png
          :width: 94.8%
          :alt: pop_rejtrend window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejtrend/window_eegprep_mac.png
          :width: 95.8%
          :alt: pop_rejtrend window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejtrend/window_eeglab_linux.png
          :width: 99.5%
          :alt: pop_rejtrend window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejtrend/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_rejtrend window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejtrend/window_eeglab_windows.png
          :width: 93.2%
          :alt: pop_rejtrend window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejtrend/window_eegprep_windows.png
          :width: 97.3%
          :alt: pop_rejtrend window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rejtrend/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rejtrend output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejtrend/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_rejtrend output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejtrend/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rejtrend output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejtrend/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_rejtrend output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejtrend/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rejtrend output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejtrend/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_rejtrend output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the quantity that the name of the test case says: the rejection flag of each of the 80 epochs (EEG.reject.rejconst for channel data, EEG.reject.icarejconst for components, 1 marked, 0 kept), the flags of each channel or component in each epoch (EEG.reject.rejconstE, EEG.reject.icarejconstE), or the data of the dataset once the marked epochs are removed (EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 0, bound 1.0e-05: **fails for 1 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``default_limits_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``default_limits_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``slope_60_r_square_05_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``window_100_points_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_component_flags``
     -
     -
     - shapes differ: EEGLAB (5, 80), EEGPrep (32, 80)
     - no
   * - ``reject_slope_60_r_square_05``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_rejtrend/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejtrend test case on macOS

Linux
~~~~~

Largest distance 0, bound 1.0e-05: **fails for 1 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``default_limits_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``default_limits_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``slope_60_r_square_05_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``window_100_points_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_component_flags``
     -
     -
     - shapes differ: EEGLAB (5, 80), EEGPrep (32, 80)
     - no
   * - ``reject_slope_60_r_square_05``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_rejtrend/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejtrend test case on Linux

Windows
~~~~~~~

Largest distance 0, bound 1.0e-05: **fails for 1 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``default_limits_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``default_limits_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``slope_60_r_square_05_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``window_100_points_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_1_to_5_component_flags``
     -
     -
     - shapes differ: EEGLAB (5, 80), EEGPrep (32, 80)
     - no
   * - ``reject_slope_60_r_square_05``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_rejtrend/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejtrend test case on Windows

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `522b54294 <https://github.com/sccn/eeglab/commit/522b542946229bf77a0907da3b1cfe1eb5eaea5d>`__ on macOS and Linux, commit `4ef2319ec <https://github.com/sccn/eeglab/commit/4ef2319ecebb95e3cba11da2c6062f8e1ba56fe3>`__ on Windows, each of the default branch, a clean clone on each system.
- **EEGPrep:** commit `125200891 <https://github.com/sccn/eegprep/commit/125200891ecb0fa1103426a2864ce4cb9a6b6093>`__ on macOS and Linux, commit `3b1b9bc16 <https://github.com/sccn/eegprep/commit/3b1b9bc16a3dc2aefadd84b509cef7535a6d05ae>`__ on Windows, each of the default branch, a clean clone on each system.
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

   % default_limits_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:32, 384, 0.5, 0.3, 0, 0);
   value = EEG.reject.rejconst;

   % default_limits_channel_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:32, 384, 0.5, 0.3, 0, 0);
   value = EEG.reject.rejconstE;

   % slope_60_r_square_05_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:32, 384, 60, 0.5, 0, 0);
   value = EEG.reject.rejconst;

   % window_100_points_channel_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:32, 100, 40, 0.5, 0, 0);
   value = EEG.reject.rejconstE;

   % ten_channels_channel_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:10, 384, 40, 0.3, 0, 0);
   value = EEG.reject.rejconstE;

   % components_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 0, 1:32, 384, 8, 0.8, 0, 0);
   value = EEG.reject.icarejconst;

   % components_1_to_5_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 0, 1:5, 384, 5, 0.5, 0, 0);
   value = EEG.reject.icarejconst;

   % components_1_to_5_component_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 0, 1:5, 384, 5, 0.5, 0, 0);
   value = EEG.reject.icarejconstE;

   % reject_slope_60_r_square_05
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:32, 384, 60, 0.5, 0, 1);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_rejtrend(EEG, 1, 1:32, 384, 60, 0.5, 0, 1);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # default_limits_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 33)), 384, 0.5, 0.3, 0, 0)
   value = EEG['reject']['rejconst']

   # default_limits_channel_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 33)), 384, 0.5, 0.3, 0, 0)
   value = EEG['reject']['rejconstE']

   # slope_60_r_square_05_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 33)), 384, 60, 0.5, 0, 0)
   value = EEG['reject']['rejconst']

   # window_100_points_channel_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 33)), 100, 40, 0.5, 0, 0)
   value = EEG['reject']['rejconstE']

   # ten_channels_channel_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 11)), 384, 40, 0.3, 0, 0)
   value = EEG['reject']['rejconstE']

   # components_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 0, list(range(1, 33)), 384, 8, 0.8, 0, 0)
   value = EEG['reject']['icarejconst']

   # components_1_to_5_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 0, list(range(1, 6)), 384, 5, 0.5, 0, 0)
   value = EEG['reject']['icarejconst']

   # components_1_to_5_component_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 0, list(range(1, 6)), 384, 5, 0.5, 0, 0)
   value = EEG['reject']['icarejconstE']

   # reject_slope_60_r_square_05
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 33)), 384, 60, 0.5, 0, 1)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_rejtrend(EEG, 1, list(range(1, 33)), 384, 60, 0.5, 0, 1)
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``620b6785850cde2c7a62f6ca09f4fd3f241c816cc819e052bf9ec78a2c456c0c``
      * - ``output_eeglab_mac.png``
        - ``34b754a44e668908d811623a7347a0e46c9d3ebf571a5360b9fa4d10562128a3``
      * - ``window_eegprep_mac.png``
        - ``23a8a7ea0e0c258fdf3d5421b39bb7b5c7a986cfd2747b84c21f2e18d927e6d8``
      * - ``output_eegprep_mac.png``
        - ``aa9b47005cee11b1932498b04f35c0da9741b5e80d56cf5bb5787c64d30ceba3``
      * - ``window_eeglab_linux.png``
        - ``bb59f3e6644e764f61d492306523fa9cdfe4d902cedd6440d5ab18c7f243708b``
      * - ``output_eeglab_linux.png``
        - ``6a89f47cd83de06f42d941c7349a267b1e0cc2c192bc6de0d0e73ec2482e6f34``
      * - ``window_eegprep_linux.png``
        - ``b5c8f78f49c839c2f29d03c391512577b553e20ecca14c1ff6c81709ed333745``
      * - ``output_eegprep_linux.png``
        - ``9ec540040d06a07278d12e4ef76f73341792f09ac93c8b774f035f2bf5680682``
      * - ``window_eeglab_windows.png``
        - ``6cb8ad3ac2cbaf60a162bc68f29ccf52721dae24d385dc309fd8ae9e11755243``
      * - ``output_eeglab_windows.png``
        - ``59d59a45906d28a436ffa39517bd77aaacf4709b8c3a4f0dd547cb50fca267cc``
      * - ``window_eegprep_windows.png``
        - ``cb3a11678d55c3e99aa9954002d2afa5cebe7f789bee458f561f79615372bd49``
      * - ``output_eegprep_windows.png``
        - ``f154b81f0b5dc5d269428ebd8b8673f3e4f098975fbe8b84f9b566508853cac3``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-05. Eight of the nine test cases are within the
bound, on macOS, on Linux and on Windows: they are identical to EEGLAB, bit for
bit. One fails on the three systems.

- ``components_1_to_5_component_flags`` **fails: the table of flags does not
  have the same number of rows.** The call tests components 1 to 5 of the 32
  components. ``EEG.reject.icarejconstE`` has 5 rows and 80 columns in EEGLAB,
  and 32 rows and 80 columns in EEGPrep. The two results do not have the same
  size, so no distance is computed. For components, EEGLAB reads the
  activations of the selected components only (``pop_rejtrend.m``, line 183) and
  gives the table as many rows as it read (line 185). For channels it gives the
  table one row per channel of the dataset (line 178), and the test case
  ``ten_channels_channel_flags`` passes with 32 rows for 10 channels. EEGPrep
  gives one row per channel or per component of the dataset in both cases
  (``trend_marks`` in ``functions/popfunc/_rejection.py``, line 209). The
  difference starts in EEGLAB, so EEGLAB is looked at first and nothing is
  changed in EEGPrep before that.
- The values saved by this page fit that cause, on the three systems. The 5 rows
  of EEGLAB are the first 5 rows of EEGPrep, flag for flag: 35 flags, 2, 11, 13,
  7 and 2 for components 1 to 5. Rows 6 to 32 of EEGPrep hold only zeros. The
  flags of the epochs of the same call are identical (test case
  ``components_1_to_5_flags``, 33 epochs marked).
- Not covered by a test case, not tested: line 186 of ``pop_rejtrend.m`` writes
  the flags at the rows of the selected components. For components that do not
  start at 1, for example 3 and 7, MATLAB then grows the table to 7 rows. The
  number of rows of EEGLAB would follow the selection, not the dataset.
- The eight other test cases are identical. The same epochs are marked in the
  two programs: 50 of 80 with the default limits, 9 with a slope of 60 µV per
  epoch and an R-square of 0.5, and 23 with the 32 components. The flags of each
  channel are identical too, with one window of 384 points and with three
  windows of 100 points, and so are the data of the 71 epochs that are left.

The failing test case is followed in issue
`#1275 <https://github.com/sccn/eegprep/issues/1275>`__.

**Window**

The window is opened on the epoched dataset ``eeglab_data_epochs_ica.set``. In
both programs and on the three systems the four edit boxes hold ``1:32``, ``384``,
``0.5`` and ``0.3``, and the two check boxes are empty.

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **The first edit box is a little less high than the three others in EEGPrep**:
  21 points or pixels against 22 on macOS and Linux, and 42 pixels against 44 on
  Windows. Its text is whole. In EEGLAB the four boxes have the same height.
- **macOS: the EEGPrep window is 96 points shorter** and 6 points wider, 631 ×
  301 points against 625 × 397. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The longest label, ``R-square limit to allow ([0:1], Ex: 0.8)``, is 252 points
  wide against 259 in EEGLAB. On Linux it is 258 pixels wide against 260.
- **The empty check boxes are a little larger in EEGPrep**, 13 points or pixels
  across against 12, with a paler border, on macOS and Linux.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close. The icon at
  the left of the title bar is the MATLAB logo in EEGLAB and a plain window icon
  in EEGPrep.
- **Linux: the EEGPrep window is 3 pixels wider** (659 × 307 against 656 × 307).
  The edit boxes and the buttons are at the same height in both windows, and the
  text of the labels sits 2 pixels lower in EEGPrep.
- **Windows: the EEGPrep window is 59 pixels taller** and 54 pixels wider, 1282 ×
  606 pixels against 1228 × 547, at a display scale of 200 %. Its rows are further
  apart and its edit boxes are 44 pixels high against 40. This is the reverse of
  macOS: EEGPrep gives a window the same height on every system, and on Windows
  that height is larger than the one of EEGLAB. The height on Windows is followed
  in issue `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The edit boxes have a thicker and darker border
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button. An
  empty check box is larger and square in EEGPrep, 26 pixels across, smaller
  with rounded corners in EEGLAB.
- **Windows: the text of the window is not in the same font** in the two
  programs. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the ERP of the 71 epochs of ``eeglab_data_epochs_ica.set`` that are
left when the epochs with a trend are rejected: a slope of 60 µV per epoch or
more and an R-square above 0.5, in one of the 32 channels. It is drawn by
``pop_timtopo``. The same 9 epochs are rejected in the two programs, and the map
is at 430 ms in both, on the three systems.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB: 1111 × 725 points on macOS and 1404 × 902 pixels on Linux.
  EEGPrep opens a smaller figure: 800 × 672 points on macOS and 810 × 673
  pixels on Linux.
- **The title is not at the same place.** EEGLAB centres it at the top of the
  figure. EEGPrep writes it at the left, above the traces. The title bar reads
  ``Figure 1: timtopo()`` in EEGLAB and ``Figure 1`` in EEGPrep.
- **The traces do not have the same colours.** They are thicker in EEGPrep, and
  EEGPrep adds dotted horizontal grid lines.
- **The colour bar is not at the same place**: just above the right end of the
  traces in EEGLAB, higher and beside the map in EEGPrep, where it is also
  taller. Its ``+`` and ``-`` are on its left in EEGLAB and on its right in
  EEGPrep.
- **The line that joins the map to the traces does not end at the same place.**
  It reaches into the head in EEGLAB. In EEGPrep it stops below the head and
  leaves a gap. It leans to the right in EEGLAB and to the left in EEGPrep. The
  vertical blue line under it is thin in EEGLAB and thicker in EEGPrep.
- **The y axis does not have the same ticks**: one every 5 µV in EEGLAB, one
  every 10 µV in EEGPrep. EEGLAB also draws tick marks on the top and right
  sides of the plot. The tick marks point into the plot in EEGLAB and out of it
  in EEGPrep.
- **The text is not the same**: the font differs, the axis labels are larger in
  EEGLAB, and the latency above the map (``430``) is bold in EEGPrep and regular
  in EEGLAB. The ``µ`` of the y axis label is slanted in EEGLAB and upright in
  EEGPrep. Negative tick labels have a hyphen in EEGLAB (``-1000``) and the
  longer minus sign in EEGPrep (``−1000``).
- **macOS: the two words of the y axis label are further apart in EEGLAB** than
  in EEGPrep. On Linux they are not.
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
  edge of the colour bar. The map is 173 pixels across against 237 in EEGPrep,
  15 % of the width of the figure in both programs.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
