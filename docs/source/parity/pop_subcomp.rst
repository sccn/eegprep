:html_theme.sidebar_secondary.remove: true

pop_subcomp
===========

``pop_subcomp`` removes independent components from the data of a dataset (menu
**Tools > Remove components from data**). This page compares its window, the ERP
after three components are removed, and the data and the ICA matrices after the
call, in EEGLAB and in EEGPrep. How a comparison is made and what its bound means
is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and empty edit boxes on macOS, Linux and Windows.
       The style of the buttons differs, and so does the size of the window on
       macOS and Windows.
   * - Output
     - The ERP traces and the scalp map show the same data. The layout and the
       colours of the figure differ.
   * - Numbers
     - 9 of 9 test cases are within the bound on macOS, on Linux and on Windows. 7
       are identical to EEGLAB, bit for bit, on macOS, 6 on Windows and none on
       Linux. The largest distance is 5.9e-07, on Linux.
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
     - .. image:: ../_static/parity/pop_subcomp/window_eeglab_mac.png
          :width: 94.6%
          :alt: pop_subcomp window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_subcomp/window_eegprep_mac.png
          :width: 94.7%
          :alt: pop_subcomp window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_subcomp/window_eeglab_linux.png
          :width: 100.0%
          :alt: pop_subcomp window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_subcomp/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_subcomp window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_subcomp/window_eeglab_windows.png
          :width: 92.6%
          :alt: pop_subcomp window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_subcomp/window_eegprep_windows.png
          :width: 97.0%
          :alt: pop_subcomp window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_subcomp/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_subcomp output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_subcomp/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_subcomp output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_subcomp/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_subcomp output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_subcomp/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_subcomp output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_subcomp/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_subcomp output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_subcomp/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_subcomp output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the data of the dataset after the call (EEG.data), or its ICA weight matrix (EEG.icaweights) or inverse weight matrix (EEG.icawinv) where the name of the test case says so: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 1.6e-15, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``remove_component_1``
     - 0
     - 536.908
     - identical
     - yes
   * - ``remove_components_1_3_6``
     - 0
     - 145.280
     - identical
     - yes
   * - ``remove_components_1_3_6_icaweights``
     - 4.4e-16
     - 1.720
     - 2.6e-16
     - yes
   * - ``remove_components_1_3_6_icawinv``
     - 8.3e-15
     - 5.280
     - 1.6e-15
     - yes
   * - ``remove_components_2_5_no_plot_flag``
     - 0
     - 525.565
     - identical
     - yes
   * - ``keep_components_1_to_10``
     - 0
     - 510.076
     - identical
     - yes
   * - ``keep_component_4``
     - 0
     - 52.958
     - identical
     - yes
   * - ``remove_flagged_components``
     - 0
     - 145.280
     - identical
     - yes
   * - ``remove_twice``
     - 0
     - 142.269
     - identical
     - yes

.. image:: ../_static/parity/pop_subcomp/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_subcomp test case on macOS

Linux
~~~~~

Largest distance 5.9e-07, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``remove_component_1``
     - 1.5e-04
     - 536.908
     - 2.8e-07
     - yes
   * - ``remove_components_1_3_6``
     - 6.1e-05
     - 145.280
     - 4.2e-07
     - yes
   * - ``remove_components_1_3_6_icaweights``
     - 4.4e-16
     - 1.720
     - 2.6e-16
     - yes
   * - ``remove_components_1_3_6_icawinv``
     - 1.2e-14
     - 5.280
     - 2.2e-15
     - yes
   * - ``remove_components_2_5_no_plot_flag``
     - 1.2e-04
     - 525.565
     - 2.3e-07
     - yes
   * - ``keep_components_1_to_10``
     - 1.5e-04
     - 510.076
     - 3.0e-07
     - yes
   * - ``keep_component_4``
     - 1.7e-05
     - 52.958
     - 3.2e-07
     - yes
   * - ``remove_flagged_components``
     - 6.1e-05
     - 145.280
     - 4.2e-07
     - yes
   * - ``remove_twice``
     - 8.4e-05
     - 142.269
     - 5.9e-07
     - yes

.. image:: ../_static/parity/pop_subcomp/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_subcomp test case on Linux

Windows
~~~~~~~

Largest distance 5.4e-08, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``remove_component_1``
     - 0
     - 536.908
     - identical
     - yes
   * - ``remove_components_1_3_6``
     - 0
     - 145.280
     - identical
     - yes
   * - ``remove_components_1_3_6_icaweights``
     - 4.4e-16
     - 1.720
     - 2.6e-16
     - yes
   * - ``remove_components_1_3_6_icawinv``
     - 1.0e-14
     - 5.280
     - 1.9e-15
     - yes
   * - ``remove_components_2_5_no_plot_flag``
     - 0
     - 525.565
     - identical
     - yes
   * - ``keep_components_1_to_10``
     - 0
     - 510.076
     - identical
     - yes
   * - ``keep_component_4``
     - 0
     - 52.958
     - identical
     - yes
   * - ``remove_flagged_components``
     - 0
     - 145.280
     - identical
     - yes
   * - ``remove_twice``
     - 7.6e-06
     - 142.269
     - 5.4e-08
     - yes

.. image:: ../_static/parity/pop_subcomp/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_subcomp test case on Windows

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `c5dfac635 <https://github.com/sccn/eeglab/commit/c5dfac635b4efc25789af53311f98fc58f686fb4>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `3b1b9bc16 <https://github.com/sccn/eegprep/commit/3b1b9bc16a3dc2aefadd84b509cef7535a6d05ae>`__ of the default branch, a clean clone on each system.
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

   % remove_component_1
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, 1, 0);
   value = EEG.data;

   % remove_components_1_3_6
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, [1 3 6], 0);
   value = EEG.data;

   % remove_components_1_3_6_icaweights
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, [1 3 6], 0);
   value = EEG.icaweights;

   % remove_components_1_3_6_icawinv
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, [1 3 6], 0);
   value = EEG.icawinv;

   % remove_components_2_5_no_plot_flag
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, [2 5]);
   value = EEG.data;

   % keep_components_1_to_10
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, 1:10, 0, 1);
   value = EEG.data;

   % keep_component_4
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, 4, 0, 1);
   value = EEG.data;

   % remove_flagged_components
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG.reject.gcompreject([1 3 6]) = 1;
   EEG = pop_subcomp(EEG, [], 0);
   value = EEG.data;

   % remove_twice
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, [1 3], 0);
   EEG = pop_subcomp(EEG, 2, 0);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_subcomp(EEG, [1 3 6], 0);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # remove_component_1
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, 1, 0)
   value = EEG['data']

   # remove_components_1_3_6
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, [1, 3, 6], 0)
   value = EEG['data']

   # remove_components_1_3_6_icaweights
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, [1, 3, 6], 0)
   value = EEG['icaweights']

   # remove_components_1_3_6_icawinv
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, [1, 3, 6], 0)
   value = EEG['icawinv']

   # remove_components_2_5_no_plot_flag
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, [2, 5])
   value = EEG['data']

   # keep_components_1_to_10
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, list(range(1, 11)), 0, 1)
   value = EEG['data']

   # keep_component_4
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, 4, 0, 1)
   value = EEG['data']

   # remove_flagged_components
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG['reject']['gcompreject'][[0, 2, 5]] = 1
   EEG = pop_subcomp(EEG, [], 0)
   value = EEG['data']

   # remove_twice
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, [1, 3], 0)
   EEG = pop_subcomp(EEG, 2, 0)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_subcomp(EEG, [1, 3, 6], 0)
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``cdaf475d2ce658791fb505ea55ff081ea8285ea1164311c79e27d771bcc870a7``
      * - ``output_eeglab_mac.png``
        - ``7318dcaf097e1df81ea3fdd91221a7690b028e9426fecd108283b3fc60ba35ec``
      * - ``window_eegprep_mac.png``
        - ``7a17af04e95e206d2eb3e3fb0f4214be96bb73b700a6a2426ce5098118646a86``
      * - ``output_eegprep_mac.png``
        - ``4674bf2e36b49d711df0e14aee5ef0d9592f354fe0b6b41c4abf801546dc1bc7``
      * - ``window_eeglab_linux.png``
        - ``6f21c826ab0d1dae01133cfd4f1a004004de4e944a413bb2ba686b17fed77072``
      * - ``output_eeglab_linux.png``
        - ``2a995e5d1df0cb4a32739928f87f20e20668f8d97c4b1ea82f2aa8da4cb8d3bb``
      * - ``window_eegprep_linux.png``
        - ``269d88a711eefc2d86613004f286b30486be8f5ab80c171b134390ac8f154b52``
      * - ``output_eegprep_linux.png``
        - ``f57be594de7d954068cf7052a52ff87d89cad1d324f50a4e947af0eb3c3022b8``
      * - ``window_eeglab_windows.png``
        - ``2d17ceed1e6f34ecaa0115c6193aa21172b4d079223774f5e5041c0912cd3fb4``
      * - ``output_eeglab_windows.png``
        - ``4ef6dd2c7c67111319a67001475dd2e14e0aed94803e71eaa22de7a9a481c3ac``
      * - ``window_eegprep_windows.png``
        - ``92b45d0378653f3d09077ac05a7996c15ee32ec25420c932c690c2a15a96de80``
      * - ``output_eegprep_windows.png``
        - ``a9f49e3e38d35edcc4c2fc27b2da9b9d6d7061276d93ed3334cc9790b879f9e6``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The nine test cases are within the bound of 1e-05 on macOS, on Linux and on
Windows. The largest distance is 5.9e-07.

- **On Linux, the data differ by single precision rounding.** The seven test
  cases that compare the data are identical in the two programs on macOS. On
  Linux they are at 2.3e-07 to 5.9e-07: ``remove_components_2_5_no_plot_flag``
  (2.3e-07), ``remove_component_1`` (2.8e-07), ``keep_components_1_to_10``
  (3.0e-07), ``keep_component_4`` (3.2e-07), ``remove_components_1_3_6`` and
  ``remove_flagged_components`` (4.2e-07 both) and ``remove_twice`` (5.9e-07).
  The largest difference is 1.5e-04 µV, in data that reach 537 µV, where one
  rounding step of a single precision number is 6.1e-05 µV. Both programs
  compute the cleaned data as the inverse weight matrix of the kept components
  times their activations, in single precision (``pop_subcomp.m``, line 175).
  In the values saved for this page, EEGLAB gives the same data on macOS and on
  Linux, bit for bit. EEGPrep gives these data on macOS, and data that differ
  from them by the distances above on Linux. The likely cause is the linear
  algebra library that computes the product in NumPy: it is not the same on
  macOS and on Linux, and two libraries may add the terms in a different order.
  This was not tested by giving NumPy the same library on both systems. No
  issue: the test cases pass.
- **On Windows, one test case differs by one rounding step.** ``remove_twice``
  (components 1 and 3 removed, then component 2 of the result) is at 5.4e-08 on
  Windows. The largest difference is 7.6e-06 µV for values up to 142 µV, which
  is one rounding step of a single precision number between 64 and 128 µV. The
  six other test cases that compare the data are identical on Windows. No
  issue: the test case passes.
- **The data depend on the machine in both programs.** On Windows the data of
  EEGLAB differ from its data on macOS by 1.8e-07 to 6.4e-07 in the seven test
  cases. The data of EEGPrep differ in the same way, so the two programs agree
  with each other there. For example the largest value of
  ``remove_components_1_3_6`` is 145.280075 µV on macOS and 145.280060 µV on
  Windows, in both programs.
- **The two ICA matrices differ at the rounding of double precision numbers.**
  ``remove_components_1_3_6_icaweights`` is at 2.6e-16 on the three systems.
  ``remove_components_1_3_6_icawinv`` is at 1.6e-15 on macOS, 2.2e-15 on Linux
  and 1.9e-15 on Windows. ``pop_subcomp`` computes neither matrix: it keeps
  rows of the first and columns of the second (``pop_subcomp.m``, lines 212 and
  213). The difference is there before the call. When the file is loaded, both
  programs scale the components to RMS microvolt and compute the inverse weight
  matrix again as a pseudo-inverse (``eeg_checkset.m``, lines 1018 to 1028).
  This cause is read in the code of the two programs, not measured. No issue:
  the test cases pass.

**Window**

- **macOS: the EEGPrep window is 60 points shorter** and 1 point wider, 539 × 199
  points against 538 × 259. Its rows are closer together, 26 points apart against
  36, and its edit boxes are 22 points high against 30. A label sits 4 to 5 points
  above the middle of its edit box, against 2 points below in EEGLAB. EEGPrep
  gives a window the same height on every system, the one EEGLAB gives it on
  Linux, while EEGLAB makes its own windows 1.5 times taller on macOS. This
  difference is intended and was decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the letters of the labels are closer together in EEGPrep.** The first
  label is 418 points wide against 436. The label
  ``List of component(s) to remove from data`` is 287 points wide against 294,
  and ``Or list of component(s) to retain`` is 220 points wide against 224.
- macOS: the title bars of the two windows are grey because neither window was
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close.
- **Linux: a label is 2 pixels lower in EEGPrep.** The edit boxes are at the same
  height in both programs, and both windows have the same size, 569 × 205
  pixels.
- **Windows: the EEGPrep window is 37 pixels taller** and 50 pixels wider, 1104 ×
  402 pixels against 1054 × 365, at a display scale of 200 %. Its rows are further
  apart, 52 pixels against 48, and its edit boxes are 44 pixels high against 40.
  A label sits 3 to 5 pixels above the middle of its edit box, and at the middle
  in EEGLAB. This is the reverse of macOS: EEGPrep gives a window the same height
  on every system, and on Windows that height is larger than the one of EEGLAB.
  The height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The edit boxes have a thicker and darker border
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button. The
  EEGLAB title bar has both. The two title bars have the same height, 58 pixels.
- **Windows: the text of the window is not in the same font** in the two
  programs, and the letters are thinner in EEGPrep. The label
  ``List of component(s) to remove from data`` is 584 pixels wide in EEGPrep
  against 577. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the ERP of the 80 epochs of ``eeglab_data_epochs_ica.set`` after
components 1, 3 and 6 are removed, drawn by ``pop_timtopo``.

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
- **The tick marks are not the same.** The two y axes have the same ticks, one
  every 5 µV. EEGLAB also draws tick marks on the top and right sides of the
  plot. The tick marks point into the plot in EEGLAB and out of it in EEGPrep.
- **The text is not the same**: the font differs, the axis labels are larger in
  EEGLAB, and the latency above the map (``336``) is bold in EEGPrep and regular
  in EEGLAB. Negative tick labels have a hyphen in EEGLAB (``-1000``) and the
  longer minus sign in EEGPrep (``−1000``).
- **The scalp map does not have the same size.** Its outline is 136 points across
  in EEGLAB against 118 in EEGPrep on macOS, and 170 pixels against 118 on
  Linux. The EEGLAB figure is larger too: the map takes 12 % of its width,
  against 15 % in EEGPrep.
- **The nose of the head is not drawn the same way**: narrow with a round tip in
  EEGLAB, wider with a sharp tip in EEGPrep.
- **The background is white in EEGPrep** and light blue in EEGLAB.
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1604
  × 1332 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself. In
  the EEGLAB capture the latency ``336`` is just under the title with no space
  between them, the ``+`` of the colour bar is drawn over the bar, and the label
  of the latency axis reaches the bottom edge of the window.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
