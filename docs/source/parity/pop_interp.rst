:html_theme.sidebar_secondary.remove: true

pop_interp
==========

``pop_interp`` replaces the data of chosen channels by data interpolated from the
other channels (menu **Tools > Interpolate electrodes**). This page compares its
window, the spectrum of the data after three channels are interpolated, and the
interpolated data themselves, in EEGLAB and in EEGPrep. How a comparison is made
and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, buttons, order and default values on macOS and Linux,
       and the same button is disabled. The style of the buttons and of the menu
       and the height of the window differ.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background
       of the figure differ.
   * - Numbers
     - **5 of 9 test cases fail**, on macOS and on Linux. EEGPrep raises an error
       for the four calls on the epoched file, and the method ``invdist`` does not
       give the same data, at a distance of 0.26. The 4 others are identical to
       EEGLAB, bit for bit.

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
     - .. image:: ../_static/parity/pop_interp/window_eeglab_mac.png
          :width: 94.0%
          :alt: pop_interp window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_interp/window_eegprep_mac.png
          :width: 94.0%
          :alt: pop_interp window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_interp/window_eeglab_linux.png
          :width: 100.0%
          :alt: pop_interp window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_interp/window_eegprep_linux.png
          :width: 99.8%
          :alt: pop_interp window in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. The Windows run of December 19, 2026 did not finish: EEGPrep opened its window and wrote no numbers within 90 minutes (issue `#1264 <https://github.com/sccn/eegprep/issues/1264>`__).
     - No capture yet. The Windows run of December 19, 2026 did not finish: EEGPrep opened its window and wrote no numbers within 90 minutes (issue `#1264 <https://github.com/sccn/eegprep/issues/1264>`__).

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
     - .. image:: ../_static/parity/pop_interp/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_interp output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_interp/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_interp output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_interp/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_interp output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_interp/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_interp output in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. The Windows run of December 19, 2026 did not finish: EEGPrep opened its window and wrote no numbers within 90 minutes (issue `#1264 <https://github.com/sccn/eegprep/issues/1264>`__).
     - No capture yet. The Windows run of December 19, 2026 did not finish: EEGPrep opened its window and wrote no numbers within 90 minutes (issue `#1264 <https://github.com/sccn/eegprep/issues/1264>`__).

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the data of the dataset after the call (EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 2.6e-01, bound 1.0e-05: **fails for 5 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``spherical_f4``
     - 0
     - 534.521
     - identical
     - yes
   * - ``spherical_f3_t7_po4``
     - 0
     - 534.521
     - identical
     - yes
   * - ``spherical_10_to_60_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``invdist_f4_p7``
     - 1.4e+02
     - 534.521
     - 2.6e-01
     - **no**
   * - ``removed_channels_from_locations``
     - 0
     - 534.521
     - identical
     - yes
   * - ``spherical_epochs``
     -
     -
     - missing in EEGPrep
     - no
   * - ``spherical_kang_epochs``
     -
     -
     - missing in EEGPrep
     - no
   * - ``invdist_epochs``
     -
     -
     - missing in EEGPrep
     - no
   * - ``spherical_epochs_0_to_1_s``
     -
     -
     - missing in EEGPrep
     - no

.. image:: ../_static/parity/pop_interp/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_interp test case on macOS

Linux
~~~~~

Largest distance 2.6e-01, bound 1.0e-05: **fails for 5 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``spherical_f4``
     - 0
     - 534.521
     - identical
     - yes
   * - ``spherical_f3_t7_po4``
     - 0
     - 534.521
     - identical
     - yes
   * - ``spherical_10_to_60_s``
     - 0
     - 534.521
     - identical
     - yes
   * - ``invdist_f4_p7``
     - 1.4e+02
     - 534.521
     - 2.6e-01
     - **no**
   * - ``removed_channels_from_locations``
     - 0
     - 534.521
     - identical
     - yes
   * - ``spherical_epochs``
     -
     -
     - missing in EEGPrep
     - no
   * - ``spherical_kang_epochs``
     -
     -
     - missing in EEGPrep
     - no
   * - ``invdist_epochs``
     -
     -
     - missing in EEGPrep
     - no
   * - ``spherical_epochs_0_to_1_s``
     -
     -
     - missing in EEGPrep
     - no

.. image:: ../_static/parity/pop_interp/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_interp test case on Linux

Windows
~~~~~~~

No numbers yet. The Windows run of December 19, 2026 did not finish: EEGPrep opened its window and wrote no numbers within 90 minutes (issue `#1264 <https://github.com/sccn/eegprep/issues/1264>`__).

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `522b54294 <https://github.com/sccn/eeglab/commit/522b542946229bf77a0907da3b1cfe1eb5eaea5d>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `125200891 <https://github.com/sccn/eegprep/commit/125200891ecb0fa1103426a2864ce4cb9a6b6093>`__ of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data.set`` and ``sample_data/eeglab_data_epochs_ica.set`` of that EEGLAB commit, with the ``.fdt`` data file of each dataset. Their SHA-256 digests are the same on every system.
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

   % spherical_f4
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, 5, 'spherical');
   value = EEG.data;

   % spherical_f3_t7_po4
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [3 11 28], 'spherical');
   value = EEG.data;

   % spherical_10_to_60_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [3 11], 'spherical', [10 60]);
   value = EEG.data;

   % invdist_f4_p7
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [5 20], 'invdist');
   value = EEG.data;

   % removed_channels_from_locations
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   chanlocs = EEG.chanlocs;
   EEG = pop_select(EEG, 'rmchannel', {'F4' 'P7'});
   EEG = pop_interp(EEG, chanlocs, 'spherical');
   value = EEG.data;

   % spherical_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [3 11 28], 'spherical');
   value = EEG.data;

   % spherical_kang_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [3 11 28], 'sphericalKang');
   value = EEG.data;

   % invdist_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, 5, 'invdist');
   value = EEG.data;

   % spherical_epochs_0_to_1_s
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [3 11], 'spherical', [0 1]);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_interp(EEG, [3 11 28], 'spherical');
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # spherical_f4
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_interp(EEG, 5, 'spherical')
   value = EEG['data']

   # spherical_f3_t7_po4
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_interp(EEG, [3, 11, 28], 'spherical')
   value = EEG['data']

   # spherical_10_to_60_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_interp(EEG, [3, 11], 'spherical', [10, 60])
   value = EEG['data']

   # invdist_f4_p7
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_interp(EEG, [5, 20], 'invdist')
   value = EEG['data']

   # removed_channels_from_locations
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   chanlocs = EEG['chanlocs']
   EEG = pop_select(EEG, rmchannel=['F4', 'P7'])
   EEG = pop_interp(EEG, chanlocs, 'spherical')
   value = EEG['data']

   # spherical_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_interp(EEG, [3, 11, 28], 'spherical')
   value = EEG['data']

   # spherical_kang_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_interp(EEG, [3, 11, 28], 'sphericalKang')
   value = EEG['data']

   # invdist_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_interp(EEG, 5, 'invdist')
   value = EEG['data']

   # spherical_epochs_0_to_1_s
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_interp(EEG, [3, 11], 'spherical', [0, 1])
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_interp(EEG, [3, 11, 28], 'spherical')
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``03df2955a968ac68195fbbfd80b806ad0dc182995c296d848b66a67367a89316``
      * - ``output_eeglab_mac.png``
        - ``55c3654ce3a61d463abe04ea81193211cddbea62bbb8e789ddb0f6b9fe24dc3b``
      * - ``window_eegprep_mac.png``
        - ``0561c8a4db8a352e1cff3ed48a6ff6677c8e7640005264dff476b86906e3dd07``
      * - ``output_eegprep_mac.png``
        - ``f0fa9d5fece6284abdb089d512746b53cc3d0c9a488aba26ef3458602097a20d``
      * - ``window_eeglab_linux.png``
        - ``71f4c7fb9090036c77cb2c858fba20f786b1702b9aba609ffe7d38c032b68c2d``
      * - ``output_eeglab_linux.png``
        - ``8c341bb5549ab304a1673dfd9a736d0e948dfdae360ea3a4b91065398d9fd155``
      * - ``window_eegprep_linux.png``
        - ``27d8198c9120f2ba03617a3b680f0671dad29fc6d6f637842241ddb128a12a1d``
      * - ``output_eegprep_linux.png``
        - ``962c06a06abe7f1ce5696d9990a1cccd9453dd1dbd7a8607cd5101dddb583f9a``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

Four of the nine test cases are within the bound, on macOS and on Linux: they are
identical to EEGLAB, bit for bit. Five fail on both systems, with the same
numbers. The largest distance is 0.26.

- ``spherical_epochs``, ``spherical_kang_epochs``, ``invdist_epochs`` and
  ``spherical_epochs_0_to_1_s`` **fail: EEGPrep raises an error.** These four
  test cases use the epoched file ``eeglab_data_epochs_ica.set``, where the
  channels ``EOG1`` and ``EOG2`` have no location: their ``X`` is an empty array.
  The line of EEGPrep that looks for channels without a location
  (``eeg_interp.py``, line 132, ``np.array_equal(locs[i]['X'], []) or
  np.isnan(locs[i]['X'])``) stops on such an array with ``The truth value of an
  empty array is ambiguous``. EEGLAB leaves the two channels out
  (``eeg_interp.m``, line 224) and interpolates the four calls. There is no
  result in EEGPrep, so no distance is computed. The five test cases on
  ``eeglab_data.set`` do not meet this error: all its channels have a location.
- ``invdist_f4_p7`` **fails: the two programs do not place the channels the same
  way.** The distance is 0.26. The two interpolated channels, ``F4`` and ``P7``,
  differ by up to 138 µV for data that reach 535 µV, and the 30 other channels
  are identical. For the method ``'invdist'`` EEGLAB gives the angle of each
  channel in degrees to the MATLAB function ``pol2cart``, which expects radians
  (``eeg_interp.m``, lines 288 and 289), then interpolates with ``griddata(...,
  'v4')``. EEGPrep converts the angles to radians (``_theta_radius`` in
  ``eeg_interp.py``) and interpolates with a thin-plate spline
  (``_planar_v4_interpolate``). The difference starts in EEGLAB, so EEGLAB is
  looked at first and nothing is changed in EEGPrep before that.
- The values saved by this page fit that cause. The method ``v4`` computed on
  the angles in degrees gives the data of EEGLAB within 1.2e-07 µV. Computed on
  the angles in radians, it is still 13 µV from the data of EEGPrep, a distance
  of 0.024: the thin-plate spline of EEGPrep is not the method ``v4``, and this
  second difference stays once the angles agree. The channels interpolated by
  EEGPrep follow the recorded ones more closely. Their correlation with the
  recorded channel is 0.80 for ``F4`` and 0.95 for ``P7``, against 0.58 and 0.45
  in EEGLAB.

The failing test cases are followed in issue
`#1264 <https://github.com/sccn/eegprep/issues/1264>`__.

**Window**

The window is opened on the continuous dataset ``eeglab_data.set``. In both
programs and on both systems it shows the text ``none selected``, the button
``Select from removed channels`` is disabled, the menu shows ``Spherical`` and
the edit box of the time range is empty.

- **macOS: the EEGPrep window is 132 points shorter**, 452 × 407 points against
  452 × 539. The width is the same. Its rows are closer together and its edit box
  is 22 points high against 30. Its buttons are lower by the same 8 points. The
  labels ``Interpolation method`` and ``Time range [min max] (s)`` sit 5 points
  above the middle of their control, against 2 to 6 points below in EEGLAB.
  EEGPrep gives a window the same height on every system, the one EEGLAB gives it
  on Linux, while EEGLAB makes its own windows 1.5 times taller on macOS. This
  difference is intended and was decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the menu** ``Spherical`` **does not have the same shape.** EEGLAB
  draws it with rounded corners and a triangle, EEGPrep with square corners and a
  chevron.
- **The disabled button** ``Select from removed channels`` **is not drawn the
  same way**, on both systems. EEGLAB shows it in a paler blue than its other
  buttons, with blue-grey text. EEGPrep keeps the grey of its other buttons and
  writes the text in light grey.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The note ``Note: for group level analysis, interpolate in STUDY`` is 350 points
  wide against 366 in EEGLAB. On Linux it has the same width in both programs,
  within 1 pixel.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons and the menu are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close. The icon at
  the left of the title bar is the MATLAB logo in EEGLAB and a plain window icon
  in EEGPrep.
- **Linux: both windows have the same size within 1 pixel** (480 × 413 for
  EEGPrep against 481 × 413). The buttons, the menu and the edit box are at the
  same height in both windows, and the text of the labels sits 2 pixels lower in
  EEGPrep.
- Linux: in the EEGLAB capture the button ``Use specific channels of other
  dataset`` has a darker border than the other buttons. No button has one in the
  EEGPrep capture, and none has one in the macOS captures. This is probably the
  mouse pointer of the test machine resting on that button: a state of the
  desktop, not a difference between the two programs.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the spectrum of the data after the channels ``F3``, ``T7`` and
``PO4`` are interpolated with the method ``spherical``, drawn by
``pop_spectopo``. The traces and the three scalp maps, at 6, 10 and 22 Hz, look
the same in the two programs.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB, which is wider than tall: 1111 × 725 points on macOS and
  1404 × 902 pixels on Linux. EEGPrep opens a nearly square figure: 760 × 692
  points on macOS and 770 × 693 pixels on Linux.
- **The background is white in EEGPrep** and light blue in EEGLAB, where only the
  inside of the plot is white.
- **The scalp maps are larger in EEGPrep** compared with the spectrum. A map is
  124 points across in EEGPrep against 102 in EEGLAB on macOS, and 124 pixels
  against 127 on Linux: 16 % of the width of the figure against 9 %. The head
  outline is thicker in EEGPrep.
- **The colour bar is thinner in EEGPrep**: 16 points wide against 34 on macOS,
  and 16 pixels against 42 on Linux. It is also shorter, 125 against 150 points
  on macOS.
- **The scalp maps are not at the same place.** EEGLAB spreads them over the
  width of the spectrum. EEGPrep puts them closer together and further to the
  left. The line that joins the 22 Hz map to the spectrum is nearly vertical in
  EEGLAB and slanted in EEGPrep.
- **The text of the axes is smaller in EEGPrep** and in another font, and the
  tick marks are shorter and point outward. In EEGLAB they point inward. The
  negative tick label has a hyphen in EEGLAB (``-5``) and the longer minus sign
  in EEGPrep (``−5``).
- **macOS: the words of the label of the power axis are further apart in
  EEGLAB** than in EEGPrep. On Linux they are not.
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.

The figure differences are followed in issue
`#1223 <https://github.com/sccn/eegprep/issues/1223>`__.
