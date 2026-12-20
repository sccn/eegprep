:html_theme.sidebar_secondary.remove: true

pop_selectevent
===============

``pop_selectevent`` selects events by their type, their latency, their index or
any other event field, and can remove the other events or the epochs that hold
none of the selected events (menu **Edit > Select epochs or events**). This page
compares its window, the ERP of the epochs kept by a selection, and the indices
and latencies of the selected events, in EEGLAB and in EEGPrep. How a comparison
is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, rows, labels, order and default values on macOS, Linux and
       Windows, and no label is cut in EEGPrep. The size of the window and the
       style of the buttons differ. On Windows EEGLAB cuts the text of one button.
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
     - .. image:: ../_static/parity/pop_selectevent/window_eeglab_mac.png
          :width: 95.4%
          :alt: pop_selectevent window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_selectevent/window_eegprep_mac.png
          :width: 96.6%
          :alt: pop_selectevent window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_selectevent/window_eeglab_linux.png
          :width: 99.3%
          :alt: pop_selectevent window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_selectevent/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_selectevent window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_selectevent/window_eeglab_windows.png
          :width: 93.4%
          :alt: pop_selectevent window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_selectevent/window_eegprep_windows.png
          :width: 98.1%
          :alt: pop_selectevent window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_selectevent/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_selectevent output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_selectevent/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_selectevent output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_selectevent/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_selectevent output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_selectevent/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_selectevent output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_selectevent/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_selectevent output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_selectevent/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_selectevent output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the indices of the selected events (counted from 1), latencies of the events of the dataset after the call, or its data (EEG.data), as the name of the test case says: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 0, bound 1.0e-09: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``type_square_indices``
     - 0
     - 153.000
     - identical
     - yes
   * - ``type_square_keep_only_latencies``
     - 0
     - 30248.009
     - identical
     - yes
   * - ``latency_10_to_60_s_indices``
     - 0
     - 40.000
     - identical
     - yes
   * - ``rt_and_square_among_events_20_to_60_latencies``
     - 0
     - 11768.009
     - identical
     - yes
   * - ``omit_rt_omit_events_1_to_10_indices``
     - 0
     - 153.000
     - identical
     - yes
   * - ``omit_latency_10_to_60_s_latencies``
     - 0
     - 30305.485
     - identical
     - yes
   * - ``epochs_position_1_data``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epochs_rt_200_to_400_ms_indices``
     - 0
     - 148.000
     - identical
     - yes
   * - ``epochs_rt_200_to_400_ms_keep_only_latencies``
     - 0
     - 12078.059
     - identical
     - yes

.. image:: ../_static/parity/pop_selectevent/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_selectevent test case on macOS

Linux
~~~~~

Largest distance 0, bound 1.0e-09: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``type_square_indices``
     - 0
     - 153.000
     - identical
     - yes
   * - ``type_square_keep_only_latencies``
     - 0
     - 30248.009
     - identical
     - yes
   * - ``latency_10_to_60_s_indices``
     - 0
     - 40.000
     - identical
     - yes
   * - ``rt_and_square_among_events_20_to_60_latencies``
     - 0
     - 11768.009
     - identical
     - yes
   * - ``omit_rt_omit_events_1_to_10_indices``
     - 0
     - 153.000
     - identical
     - yes
   * - ``omit_latency_10_to_60_s_latencies``
     - 0
     - 30305.485
     - identical
     - yes
   * - ``epochs_position_1_data``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epochs_rt_200_to_400_ms_indices``
     - 0
     - 148.000
     - identical
     - yes
   * - ``epochs_rt_200_to_400_ms_keep_only_latencies``
     - 0
     - 12078.059
     - identical
     - yes

.. image:: ../_static/parity/pop_selectevent/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_selectevent test case on Linux

Windows
~~~~~~~

Largest distance 0, bound 1.0e-09: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``type_square_indices``
     - 0
     - 153.000
     - identical
     - yes
   * - ``type_square_keep_only_latencies``
     - 0
     - 30248.009
     - identical
     - yes
   * - ``latency_10_to_60_s_indices``
     - 0
     - 40.000
     - identical
     - yes
   * - ``rt_and_square_among_events_20_to_60_latencies``
     - 0
     - 11768.009
     - identical
     - yes
   * - ``omit_rt_omit_events_1_to_10_indices``
     - 0
     - 153.000
     - identical
     - yes
   * - ``omit_latency_10_to_60_s_latencies``
     - 0
     - 30305.485
     - identical
     - yes
   * - ``epochs_position_1_data``
     - 0
     - 529.736
     - identical
     - yes
   * - ``epochs_rt_200_to_400_ms_indices``
     - 0
     - 148.000
     - identical
     - yes
   * - ``epochs_rt_200_to_400_ms_keep_only_latencies``
     - 0
     - 12078.059
     - identical
     - yes

.. image:: ../_static/parity/pop_selectevent/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_selectevent test case on Windows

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
   * - Windows
     - Windows-11-10.0.26100-SP0 (ARM64)
     - 24.2.0.2923080 (R2024b) Update 6 (PCWIN64)
     - 3.12.16, 2.5.5, 1.18.1, 3.11.2, 6.12.0

The calls in EEGLAB, where ``fixtures`` is the folder of the input files:

.. code-block:: matlab

   % type_square_indices
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'type', {'square'});
   value = indices;

   % type_square_keep_only_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'type', {'square'}, 'deleteevents', 'on');
   value = [EEG.event.latency];

   % latency_10_to_60_s_indices
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'latency', '10<=60');
   value = indices;

   % rt_and_square_among_events_20_to_60_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'type', {'rt' 'square'}, 'event', 20:60, 'deleteevents', 'on');
   value = [EEG.event.latency];

   % omit_rt_omit_events_1_to_10_indices
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'omittype', {'rt'}, 'omitevent', 1:10);
   value = indices;

   % omit_latency_10_to_60_s_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'omitlatency', '10<=60', 'deleteevents', 'on');
   value = [EEG.event.latency];

   % epochs_position_1_data
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'position', 1, 'deleteevents', 'off', 'deleteepochs', 'on', 'invertepochs', 'off');
   value = EEG.data;

   % epochs_rt_200_to_400_ms_indices
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'type', {'rt'}, 'latency', '200<=400', 'deleteepochs', 'off');
   value = indices;

   % epochs_rt_200_to_400_ms_keep_only_latencies
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'type', {'rt'}, 'latency', '200<=400', 'deleteevents', 'on', 'deleteepochs', 'on');
   value = [EEG.event.latency];

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, indices] = pop_selectevent(EEG, 'position', 1, 'deleteevents', 'off', 'deleteepochs', 'on', 'invertepochs', 'off');
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # type_square_indices
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_selectevent(EEG, type=['square'])
   value = indices

   # type_square_keep_only_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_selectevent(EEG, type=['square'], deleteevents='on')
   value = [event['latency'] for event in EEG['event']]

   # latency_10_to_60_s_indices
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_selectevent(EEG, latency='10<=60')
   value = indices

   # rt_and_square_among_events_20_to_60_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_selectevent(EEG, type=['rt', 'square'], event=list(range(20, 61)), deleteevents='on')
   value = [event['latency'] for event in EEG['event']]

   # omit_rt_omit_events_1_to_10_indices
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_selectevent(EEG, omittype=['rt'], omitevent=list(range(1, 11)))
   value = indices

   # omit_latency_10_to_60_s_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indices = pop_selectevent(EEG, omitlatency='10<=60', deleteevents='on')
   value = [event['latency'] for event in EEG['event']]

   # epochs_position_1_data
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, indices = pop_selectevent(EEG, position=1, deleteevents='off', deleteepochs='on', invertepochs='off')
   value = EEG['data']

   # epochs_rt_200_to_400_ms_indices
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, indices = pop_selectevent(EEG, type=['rt'], latency='200<=400', deleteepochs='off')
   value = indices

   # epochs_rt_200_to_400_ms_keep_only_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, indices = pop_selectevent(EEG, type=['rt'], latency='200<=400', deleteevents='on', deleteepochs='on')
   value = [event['latency'] for event in EEG['event']]

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, indices = pop_selectevent(EEG, position=1, deleteevents='off', deleteepochs='on', invertepochs='off')
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``eddbf0686a923a37877d2e57fe80272819b7f41eb4289635c61a49dfc0f4923c``
      * - ``output_eeglab_mac.png``
        - ``8969bf67a78ae902fb69059e72ac20e34058b36aa6408a14eef8317ef05af97f``
      * - ``window_eegprep_mac.png``
        - ``bdb7aee4746ce770dc1bb30981fe6424361f71798e57d4ea1823ff32302e34c6``
      * - ``output_eegprep_mac.png``
        - ``f4a508625870b1efd26328954a2830b568021a53e72cc548b617fac8ad50eaa7``
      * - ``window_eeglab_linux.png``
        - ``a92c911de9be09d6b36043cdc2def5ba874cd8ef8c0a0325878375bc54595d71``
      * - ``output_eeglab_linux.png``
        - ``874f78b5fcf9523cd9b8c223707279cf4f9a4322dcdce2a57bcbf3f804792ea5``
      * - ``window_eegprep_linux.png``
        - ``49d251577551f65402d3b12fcc6cfe84e984b34b19baf4fc91ed5e4a8cb9cfab``
      * - ``output_eegprep_linux.png``
        - ``971544688b72989ffd22d808ae4b5339ab44768f948058d9fb02bbaaa91f2b04``
      * - ``window_eeglab_windows.png``
        - ``d31440fe7e4b3d0cd9f9cff2d10c7e8da1a03fe199df2bf36d7a54f0242ff256``
      * - ``output_eeglab_windows.png``
        - ``3e655279c5cef9a078969764aa4001d285989323508b8418d76c2575b90f54d7``
      * - ``window_eegprep_windows.png``
        - ``1258f493b9aaf55bdb7afbaa86c27bae4202cc8faf52f38fb9d8afd997c0cb91``
      * - ``output_eegprep_windows.png``
        - ``27b92b6f8ce7cd2e015c57318a99bdafd5665b7e3fe91b41021b4d61a8667888``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-09. It is stricter than for the data of a dataset,
because eight of the nine test cases compare event indices and event latencies,
which are double precision numbers in both programs. The ninth compares the data
of the selected epochs, on which nothing is computed.

None. The indices of the selected events, the latencies of the events that are
kept and the data of the selected epochs are identical in the two programs for
the nine test cases, on macOS, on Linux and on Windows. The size of the result
is the same too, for example 34 events between 10 and 60 s, and 120 events left
when this range is omitted.

One difference is not exercised by the test cases. It is read in the code of the
two programs, not measured. For a latency range to omit (``'omitlatency',
'10<=60'``), EEGLAB uses strict limits: it omits the events whose latency is
above 10 s and below 60 s (``pop_selectevent.m``, lines 454 and 455). EEGPrep
uses inclusive limits, as both programs do for a range to select: it also omits
an event that sits exactly on 10 s or on 60 s (function ``_matching_indices`` of
``pop_selectevent.py``). No event of the sample file sits exactly on a limit:
the nearest ones are 0.72 s from 10 s and 0.76 s from 60 s. The test case
``omit_latency_10_to_60_s_latencies`` therefore gives the same events in both
programs.

**Window**

The window is opened on the continuous dataset ``eeglab_data.set``. It has one
row for each event field (``latency (s)``, ``type``, ``position``), the row
``Event indices`` and the part ``Event selection``. All the edit boxes are empty
in both programs. The check box ``Keep only selected events and remove all other
events`` is checked and the five others are empty, in both programs and on the
three systems.

- **macOS: the EEGPrep window is 132 points shorter** and 14 points wider, 1158 ×
  407 points against 1144 × 539. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones. A checked box is
  drawn smaller in EEGPrep.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The longest label, ``Select all events NOT selected above (Set this button and
  "all BUT" buttons (above) for logical OR)``, is 680 points wide against 703 in
  EEGLAB. It is shown in full in both programs, on the three systems.
- **macOS and Linux: the text of the button** ``Event latency`` **is not at the
  same place.** EEGLAB writes it right of the middle of the button, by 7 points
  on macOS and 7 pixels on Linux. The description of the field stored in the
  dataset starts with three spaces, and EEGLAB keeps them. EEGPrep centres the
  text. The texts of ``Event type`` and ``Stimulus position`` are centred in both
  programs on these two systems.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB. A checked box is drawn smaller in EEGPrep.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close.
- **Linux: the EEGPrep window is 8 pixels wider** (1199 × 413 against 1191 ×
  413). The edit boxes and the buttons are at the same height in both windows,
  and the text of the labels sits 2 pixels lower in EEGPrep.
- Linux: in the EEGLAB capture the edit box of ``Event indices`` has a darker
  border than the other boxes. No box has one in the EEGPrep capture.
- **Windows: the EEGPrep window is 83 pixels taller** and 112 pixels wider, 2352
  × 818 pixels against 2240 × 735, at a display scale of 200 %. Its rows are
  further apart and its edit boxes are 44 pixels high against 40. This is the
  reverse of macOS: EEGPrep gives a window the same height on every system, and
  on Windows that height is larger than the one of EEGLAB. The height on Windows
  is followed in issue `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: EEGLAB cuts the text of the button** ``Stimulus position``. The text
  starts at the left edge of the button and three dots end it at the right edge.
  The texts of ``Event latency`` and ``Event type`` are left of the middle of
  their buttons, by 76 and 85 pixels. EEGPrep centres the three texts and cuts
  none. The descriptions stored in the dataset end with spaces, 46 of them after
  ``Stimulus position``, and EEGLAB keeps them (``pop_selectevent.m``, line
  143). MATLAB on the Windows machine seems to count these spaces in the width of
  the text, where MATLAB on macOS and Linux does not. The two shifts fit this
  cause: ``Event latency`` has 3 spaces before it and 20 after, ``Event type``
  has 19 after, and 76 and 85 pixels are in the ratio of 8.5 to 9.5 spaces. This
  cause is read in the dataset and in the code, not tested.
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

The figure is the ERP of the 40 epochs of ``eeglab_data_epochs_ica.set`` that
hold an event with ``position`` 1, drawn by ``pop_timtopo``.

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
  edge of the colour bar. The map is 173 pixels across against 237 in EEGPrep,
  15 % of the width of the figure in both programs.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1226 <https://github.com/sccn/eegprep/issues/1226>`__.
