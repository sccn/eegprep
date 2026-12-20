:html_theme.sidebar_secondary.remove: true

pop_rejcont
===========

``pop_rejcont`` rejects the portions of continuous data whose spectrum, in a chosen
range of frequencies, goes above a threshold (menu **Tools > Automatic continuous
rejection**, shown when all the menus are displayed). This page compares its
window, the spectrum of the data after the rejection, and the limits of the
rejected regions and the data themselves, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows.
       In EEGPrep the text of the first edit box is cut. The colour of the text
       and the size of the window differ.
   * - Output
     - **The spectra differ, by up to 2.7 dB**, although the data are identical:
       ``pop_spectopo`` of EEGLAB computes the spectrum piece by piece between the
       cuts left by the rejection, EEGPrep over the whole data. The three scalp
       maps look alike. The layout of the figure differs.
   * - Numbers
     - **1 of 9 test cases fails**, on macOS, on Linux and on Windows: with 0.1 s
       added around each region, EEGLAB returns limits that are not whole samples
       and EEGPrep returns whole samples, at a distance of 7.0e-06. The 8 others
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
     - .. image:: ../_static/parity/pop_rejcont/window_eeglab_mac.png
          :width: 94.1%
          :alt: pop_rejcont window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejcont/window_eegprep_mac.png
          :width: 95.5%
          :alt: pop_rejcont window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejcont/window_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rejcont window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejcont/window_eegprep_linux.png
          :width: 99.5%
          :alt: pop_rejcont window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejcont/window_eeglab_windows.png
          :width: 92.5%
          :alt: pop_rejcont window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejcont/window_eegprep_windows.png
          :width: 97.6%
          :alt: pop_rejcont window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rejcont/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rejcont output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejcont/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_rejcont output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejcont/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rejcont output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejcont/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_rejcont output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejcont/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rejcont output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejcont/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_rejcont output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the first and last point of each rejected region (selectedregions) where the name of the test case ends with regions, latencies of the boundary events where it says so, or else the data of the dataset after the call (EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 7.0e-06, bound 1.0e-09: **fails for 1 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``help_example_regions``
     - 0
     - 28640.000
     - identical
     - yes
   * - ``help_example``
     - 0
     - 534.521
     - identical
     - yes
   * - ``no_taper_regions``
     - 0
     - 26816.000
     - identical
     - yes
   * - ``default_options_regions``
     - 0
     - 28640.000
     - identical
     - yes
   * - ``channels_1_to_16_threshold_8_db``
     - 0
     - 402.307
     - identical
     - yes
   * - ``freq_5_to_15_hz_threshold_8_db_boundary_latencies``
     - 0
     - 22752.500
     - identical
     - yes
   * - ``epochs_of_1_s_two_contiguous``
     - 0
     - 534.521
     - identical
     - yes
   * - ``add_0p1_s_regions``
     - 2.0e-01
     - 28620.800
     - 7.0e-06
     - **no**
   * - ``one_contiguous_epoch_regions``
     - 0
     - 28640.000
     - identical
     - yes

.. image:: ../_static/parity/pop_rejcont/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejcont test case on macOS

Linux
~~~~~

Largest distance 7.0e-06, bound 1.0e-09: **fails for 1 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``help_example_regions``
     - 0
     - 28640.000
     - identical
     - yes
   * - ``help_example``
     - 0
     - 534.521
     - identical
     - yes
   * - ``no_taper_regions``
     - 0
     - 26816.000
     - identical
     - yes
   * - ``default_options_regions``
     - 0
     - 28640.000
     - identical
     - yes
   * - ``channels_1_to_16_threshold_8_db``
     - 0
     - 402.307
     - identical
     - yes
   * - ``freq_5_to_15_hz_threshold_8_db_boundary_latencies``
     - 0
     - 22752.500
     - identical
     - yes
   * - ``epochs_of_1_s_two_contiguous``
     - 0
     - 534.521
     - identical
     - yes
   * - ``add_0p1_s_regions``
     - 2.0e-01
     - 28620.800
     - 7.0e-06
     - **no**
   * - ``one_contiguous_epoch_regions``
     - 0
     - 28640.000
     - identical
     - yes

.. image:: ../_static/parity/pop_rejcont/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejcont test case on Linux

Windows
~~~~~~~

Largest distance 7.0e-06, bound 1.0e-09: **fails for 1 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``help_example_regions``
     - 0
     - 28640.000
     - identical
     - yes
   * - ``help_example``
     - 0
     - 534.521
     - identical
     - yes
   * - ``no_taper_regions``
     - 0
     - 26816.000
     - identical
     - yes
   * - ``default_options_regions``
     - 0
     - 28640.000
     - identical
     - yes
   * - ``channels_1_to_16_threshold_8_db``
     - 0
     - 402.307
     - identical
     - yes
   * - ``freq_5_to_15_hz_threshold_8_db_boundary_latencies``
     - 0
     - 22752.500
     - identical
     - yes
   * - ``epochs_of_1_s_two_contiguous``
     - 0
     - 534.521
     - identical
     - yes
   * - ``add_0p1_s_regions``
     - 2.0e-01
     - 28620.800
     - 7.0e-06
     - **no**
   * - ``one_contiguous_epoch_regions``
     - 0
     - 28640.000
     - identical
     - yes

.. image:: ../_static/parity/pop_rejcont/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejcont test case on Windows

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `522b54294 <https://github.com/sccn/eeglab/commit/522b542946229bf77a0907da3b1cfe1eb5eaea5d>`__ on macOS and Linux, commit `4ef2319ec <https://github.com/sccn/eeglab/commit/4ef2319ecebb95e3cba11da2c6062f8e1ba56fe3>`__ on Windows, each of the default branch, a clean clone on each system.
- **EEGPrep:** commit `125200891 <https://github.com/sccn/eegprep/commit/125200891ecb0fa1103426a2864ce4cb9a6b6093>`__ on macOS and Linux, commit `3b1b9bc16 <https://github.com/sccn/eegprep/commit/3b1b9bc16a3dc2aefadd84b509cef7535a6d05ae>`__ on Windows, each of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data.set`` of that EEGLAB commit, with the ``.fdt`` data file of each dataset. Their SHA-256 digests are the same on every system.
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

   % help_example_regions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   value = selectedregions;

   % help_example
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   value = EEG.data;

   % no_taper_regions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.25, 'taper', 'none', 'eegplot', 'off');
   value = selectedregions;

   % default_options_regions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'eegplot', 'off');
   value = selectedregions;

   % channels_1_to_16_threshold_8_db
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:16, 'freqlimit', [20 40], 'threshold', 8, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   value = EEG.data;

   % freq_5_to_15_hz_threshold_8_db_boundary_latencies
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [5 15], 'threshold', 8, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   value = [EEG.event(strcmp({EEG.event.type}, 'boundary')).latency];

   % epochs_of_1_s_two_contiguous
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 1, 'contiguous', 2, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   value = EEG.data;

   % add_0p1_s_regions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.1, 'taper', 'hamming', 'eegplot', 'off');
   value = selectedregions;

   % one_contiguous_epoch_regions
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 0.5, 'contiguous', 1, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   value = selectedregions;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, selectedregions] = pop_rejcont(EEG, 'elecrange', 1:32, 'freqlimit', [20 40], 'threshold', 10, 'epochlength', 0.5, 'contiguous', 4, 'addlength', 0.25, 'taper', 'hamming', 'eegplot', 'off');
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # help_example_regions
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=0.5, contiguous=4, addlength=0.25, taper='hamming', eegplot='off')
   value = selectedregions

   # help_example
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=0.5, contiguous=4, addlength=0.25, taper='hamming', eegplot='off')
   value = EEG['data']

   # no_taper_regions
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=0.5, contiguous=4, addlength=0.25, taper='none', eegplot='off')
   value = selectedregions

   # default_options_regions
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, eegplot='off')
   value = selectedregions

   # channels_1_to_16_threshold_8_db
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 17)), freqlimit=[20, 40], threshold=8, epochlength=0.5, contiguous=4, addlength=0.25, taper='hamming', eegplot='off')
   value = EEG['data']

   # freq_5_to_15_hz_threshold_8_db_boundary_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[5, 15], threshold=8, epochlength=0.5, contiguous=4, addlength=0.25, taper='hamming', eegplot='off')
   value = [event['latency'] for event in EEG['event'] if event['type'] == 'boundary']

   # epochs_of_1_s_two_contiguous
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=1, contiguous=2, addlength=0.25, taper='hamming', eegplot='off')
   value = EEG['data']

   # add_0p1_s_regions
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=0.5, contiguous=4, addlength=0.1, taper='hamming', eegplot='off')
   value = selectedregions

   # one_contiguous_epoch_regions
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=0.5, contiguous=1, addlength=0.25, taper='hamming', eegplot='off')
   value = selectedregions

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, selectedregions = pop_rejcont(EEG, elecrange=list(range(1, 33)), freqlimit=[20, 40], threshold=10, epochlength=0.5, contiguous=4, addlength=0.25, taper='hamming', eegplot='off')
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``08fe8136141bb569031a631860f3f4ca6fc867b7aad3576900b708d6ad10d79c``
      * - ``output_eeglab_mac.png``
        - ``8ec7286df1065075b1ecf560def1528d715c08b92063b0c46d607b2b95fabab0``
      * - ``window_eegprep_mac.png``
        - ``c2dfbe6459017900f9d8fccc499a0208e07f667f61343dbfe993e9ce363bcb72``
      * - ``output_eegprep_mac.png``
        - ``09db5e7aa49597eedb00e3a41ec4342226846952843ed0b0790f0fad0d03130c``
      * - ``window_eeglab_linux.png``
        - ``8db55c6c77fa131083736ab41caa9649af003978e0e4ac274d50834aced8dd05``
      * - ``output_eeglab_linux.png``
        - ``4b4680ed144faa69d53f772cd26b3a742e37b8db1f213a38d25e0963a059f190``
      * - ``window_eegprep_linux.png``
        - ``6b851cb5cb26f55dd4dfac463428375d825f8a6c0a9b967709f6492b770483f3``
      * - ``output_eegprep_linux.png``
        - ``2024aa20c45a3433808acde9cafe579fe57063fcf81868e5eac11016fcb27b85``
      * - ``window_eeglab_windows.png``
        - ``9fda5263f1e32b6162d9aca08857db0157ccb22fb3cb66a9750b4ded6f406f05``
      * - ``output_eeglab_windows.png``
        - ``36ddb7639dcb624d3c97e60f7f3cc2637e25dde57ebbd465353dfe67340690f7``
      * - ``window_eegprep_windows.png``
        - ``e01a109c24616f19e03aff217b5f1b3ae874a55a68cf7838b4bc2c8c52d08fc2``
      * - ``output_eegprep_windows.png``
        - ``1cc7bc84744ce259df23acf6431dd0225ba42e142b67e2d59d63d40d42dd9129``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-09, because every number compared is a count of
samples or a data value that is only copied. Eight of the nine test cases are
within the bound, on macOS, on Linux and on Windows: they are identical to
EEGLAB, bit for bit. One fails on the three systems, at the same distance.

- ``add_0p1_s_regions`` **fails at 7.0e-06: the limits of the regions are not
  whole samples in EEGLAB.** The call adds 0.1 s before and after each region. At
  128 Hz that is 12.8 samples. EEGLAB returns the first region as 3508.2 to
  4108.8, and EEGPrep as 3508 to 4109. The 16 limits all differ by 0.2 sample.
  EEGLAB adds ``opt.addlength*EEG.srate`` without rounding (``pop_rejcont.m``,
  lines 325 and 326) and returns these values as ``selectedregions`` (line 332).
  It rounds them only later, when it removes the data (line 352). EEGPrep rounds
  before it returns them (``pop_rejcont.py``, line 324). The difference starts in
  EEGLAB, so EEGLAB is looked at first and nothing is changed in EEGPrep before
  that.
- The values saved by this page fit that cause, on the three systems: once
  rounded, the 16 limits of EEGLAB are the 16 limits of EEGPrep. With the other
  test cases the added length is 0.25 s, which is 32 samples, and the limits are
  whole samples in both programs.
- Not covered by a test case, not tested: the data left after the rejection with
  0.1 s added. Both programs remove the rounded regions, so the data should be
  the same.
- The eight other test cases are identical. The same regions are found in the two
  programs: 8 regions with the call of the help text, 5 without a taper, 28 with
  the default options and 20 when one epoch is enough. The data left are
  identical too: 27,720 of 30,504 samples with the call of the help text, 24,552
  with channels 1 to 16 and a threshold of 8 dB, and 26,120 with epochs of 1 s.
  The 15 boundary events of the call with 5 to 15 Hz are at the same latencies.

The failing test case is followed in issue
`#1276 <https://github.com/sccn/eegprep/issues/1276>`__.

**Window**

The window is opened on the continuous dataset ``eeglab_data.set``. In both
programs and on the three systems the six edit boxes hold ``[1:32]``, ``20 40``,
``10``, ``0.5``, ``4`` and ``0.25``, and the check box is checked. Neither window
has a Help button: the buttons are ``Cancel`` and ``Ok``.

- **The text of the first edit box is cut in EEGPrep**, on the three systems:
  the lower end of the brackets of ``[1:32]`` is missing, and on Windows the
  upper end too. That box is 21 points or pixels high in EEGPrep on macOS and
  Linux, where the five others are 22, and 42 pixels against 44 on Windows. In
  EEGLAB the text is whole and the six boxes have the same height.
- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 96 points shorter** and 9 points wider, 596 ×
  301 points against 587 × 397. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The longest label, ``Use hanning window before computing FFT``, is 300 points
  wide against 311 in EEGLAB. On Linux it has the same width in both programs.
- **macOS and Linux: the checked box does not look the same.** It is 11 points
  or pixels across in EEGPrep against 12 in EEGLAB. EEGLAB draws a dark grey
  border and a black mark. EEGPrep draws no border and a black mark on macOS,
  and a pale grey border and a dark blue mark on Linux.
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
- **Linux: the EEGPrep window is 3 pixels narrower** (621 × 307 against 624 ×
  307). The edit boxes and the buttons are at the same height in both windows,
  within 1 pixel, and the text of the labels sits 2 pixels lower in EEGPrep.
- **Windows: the EEGPrep window is 59 pixels taller** and 64 pixels wider, 1218 ×
  606 pixels against 1154 × 547, at a display scale of 200 %. Its rows are further
  apart and its edit boxes are 44 pixels high against 40. This is the reverse of
  macOS: EEGPrep gives a window the same height on every system, and on Windows
  that height is larger than the one of EEGLAB. The height on Windows is followed
  in issue `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The edit boxes have a thicker and darker border
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button. The
  checked box looks alike in both: blue, with rounded corners and a white mark.
- **Windows: the text of the window is not in the same font** in the two
  programs. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the spectrum from 2 to 25 Hz of the 32 channels of
``eeglab_data.set`` after the rejection made by the call of the help text, with
scalp maps at 6, 10 and 22 Hz. It is drawn by ``pop_spectopo``. The same 8
regions are rejected in the two programs, and the data left are identical (test
case ``help_example``).

- **The two figures do not show the same spectra**, on the three systems. At 2
  Hz the highest trace is near 20.5 dB in EEGLAB, well above the others, and
  near 18.8 dB in EEGPrep, among the others. The rejection leaves 8 cuts in the
  data, each marked by a boundary event. ``pop_spectopo`` of EEGLAB gives these
  cuts to ``spectopo`` (``pop_spectopo.m``, lines 304 to 316), which computes
  the spectrum of each piece between two cuts and averages the pieces
  (``spectopo.m``, lines 956 to 973). ``pop_spectopo`` of EEGPrep does not read
  the boundary events and computes the spectrum over the whole data, so that
  some of its windows of 1 s run across a cut (``boundaries`` is in the list of
  options that are not done yet, ``pop_spectopo.py``, line 321). The difference
  starts in EEGPrep, in ``pop_spectopo`` and not in ``pop_rejcont``.
- The data saved by this page fit that cause. The spectrum computed over the
  whole data has its highest trace at 18.83 dB at 2 Hz, as in the EEGPrep
  figure. Computed piece by piece it is at 20.48 dB, as in the EEGLAB figure.
  From 2 to 25 Hz the two rules differ by up to 2.7 dB, in channel ``FPz`` at
  4 Hz, and three values out of four differ by more than 0.1 dB. At 6, 10 and
  22 Hz, the frequencies of the maps, they differ by up to 1.6, 1.0 and 0.6 dB.
- The three scalp maps look alike in the two programs, although the values behind
  them are not the same.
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
- **The colour bar is thinner in EEGPrep**: 17 points wide against 34 on macOS,
  and 16 pixels against 42 on Linux. It is also shorter, 126 against 151 points
  on macOS and 125 against 188 pixels on Linux.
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
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1524
  × 1372 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself. In
  the EEGLAB capture the label of the frequency axis is not visible and the label
  of the power axis is cut by the edge of the window. The EEGPrep figure shows
  both. A map is 128 pixels across against 248 in EEGPrep, 11 % of the width of
  the figure against 16 %.
- Windows: the EEGPrep figure is as tall as the desktop of the test machine, 1372
  pixels, which may limit its height.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The spectra that differ are followed in issue
`#1276 <https://github.com/sccn/eegprep/issues/1276>`__.
The other figure differences are followed in issue
`#1223 <https://github.com/sccn/eegprep/issues/1223>`__.
