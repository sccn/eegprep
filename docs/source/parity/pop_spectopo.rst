:html_theme.sidebar_secondary.remove: true

pop_spectopo
============

``pop_spectopo`` computes the power spectrum of each channel, or of each
independent component, and plots it with scalp maps of the power at chosen
frequencies (menu **Plot > Channel spectra and maps**). This page compares its
window, its figure for the continuous sample dataset, and the spectra it returns,
in EEGLAB and in EEGPrep. How a comparison is made and what its bound means is
explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows.
       The colour of the text and the size of the window differ.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background
       of the figure differ.
   * - Numbers
     - **2 of 9 test cases fail**, on macOS, on Linux and on Windows. One is over
       the bound by a hair, at 1.02e-05. The other, at 1.09, compares two outputs
       that do not hold the same thing. The 7 others are within the bound, at
       4.9e-08 at most.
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
     - .. image:: ../_static/parity/pop_spectopo/window_eeglab_mac.png
          :width: 94.6%
          :alt: pop_spectopo window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_spectopo/window_eegprep_mac.png
          :width: 96.2%
          :alt: pop_spectopo window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_spectopo/window_eeglab_linux.png
          :width: 98.7%
          :alt: pop_spectopo window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_spectopo/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_spectopo window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_spectopo/window_eeglab_windows.png
          :width: 92.8%
          :alt: pop_spectopo window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_spectopo/window_eegprep_windows.png
          :width: 96.3%
          :alt: pop_spectopo window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_spectopo/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_spectopo output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_spectopo/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_spectopo output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_spectopo/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_spectopo output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_spectopo/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_spectopo output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_spectopo/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_spectopo output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_spectopo/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_spectopo output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the power spectra returned by the call, in dB: one row per channel, or per component where the name of the test case says so: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 1.1e+00, bound 1.0e-05: **fails for 2 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``continuous_whole_recording``
     - 1.8e-14
     - 28.156
     - 6.3e-16
     - yes
   * - ``continuous_10_to_60_s``
     - 4.6e-14
     - 28.335
     - 1.6e-15
     - yes
   * - ``continuous_first_15_percent``
     - 3.6e-14
     - 28.865
     - 1.2e-15
     - yes
   * - ``continuous_2_to_25_hz_with_scalp_maps``
     - 1.8e-14
     - 28.156
     - 6.3e-16
     - yes
   * - ``epochs_whole_epoch``
     - 5.7e-14
     - 27.522
     - 2.1e-15
     - yes
   * - ``epochs_erp``
     - 6.0e-04
     - 59.257
     - 1.0e-05
     - **no**
   * - ``epochs_0_to_1000_ms``
     - 3.6e-14
     - 27.393
     - 1.3e-15
     - yes
   * - ``components_spectra_of_components``
     - 3.7e-14
     - 37.325
     - 1.0e-15
     - yes
   * - ``components_first_output``
     - 3.0e+01
     - 27.522
     - 1.1e+00
     - **no**

.. image:: ../_static/parity/pop_spectopo/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_spectopo test case on macOS

Linux
~~~~~

Largest distance 1.1e+00, bound 1.0e-05: **fails for 2 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``continuous_whole_recording``
     - 1.8e-14
     - 28.156
     - 6.3e-16
     - yes
   * - ``continuous_10_to_60_s``
     - 4.6e-14
     - 28.335
     - 1.6e-15
     - yes
   * - ``continuous_first_15_percent``
     - 3.6e-14
     - 28.865
     - 1.2e-15
     - yes
   * - ``continuous_2_to_25_hz_with_scalp_maps``
     - 1.8e-14
     - 28.156
     - 6.3e-16
     - yes
   * - ``epochs_whole_epoch``
     - 5.7e-14
     - 27.522
     - 2.1e-15
     - yes
   * - ``epochs_erp``
     - 6.0e-04
     - 59.257
     - 1.0e-05
     - **no**
   * - ``epochs_0_to_1000_ms``
     - 3.6e-14
     - 27.393
     - 1.3e-15
     - yes
   * - ``components_spectra_of_components``
     - 1.8e-06
     - 37.325
     - 4.9e-08
     - yes
   * - ``components_first_output``
     - 3.0e+01
     - 27.522
     - 1.1e+00
     - **no**

.. image:: ../_static/parity/pop_spectopo/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_spectopo test case on Linux

Windows
~~~~~~~

Largest distance 1.1e+00, bound 1.0e-05: **fails for 2 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``continuous_whole_recording``
     - 1.8e-14
     - 28.156
     - 6.3e-16
     - yes
   * - ``continuous_10_to_60_s``
     - 4.6e-14
     - 28.335
     - 1.6e-15
     - yes
   * - ``continuous_first_15_percent``
     - 3.6e-14
     - 28.865
     - 1.2e-15
     - yes
   * - ``continuous_2_to_25_hz_with_scalp_maps``
     - 1.8e-14
     - 28.156
     - 6.3e-16
     - yes
   * - ``epochs_whole_epoch``
     - 5.7e-14
     - 27.522
     - 2.1e-15
     - yes
   * - ``epochs_erp``
     - 6.0e-04
     - 59.257
     - 1.0e-05
     - **no**
   * - ``epochs_0_to_1000_ms``
     - 4.3e-14
     - 27.393
     - 1.6e-15
     - yes
   * - ``components_spectra_of_components``
     - 3.2e-14
     - 37.325
     - 8.6e-16
     - yes
   * - ``components_first_output``
     - 3.0e+01
     - 27.522
     - 1.1e+00
     - **no**

.. image:: ../_static/parity/pop_spectopo/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_spectopo test case on Windows

How it was made
---------------

- **Date:** 2026-12-20 (UTC).
- **EEGLAB:** commit `522b54294 <https://github.com/sccn/eeglab/commit/522b542946229bf77a0907da3b1cfe1eb5eaea5d>`__ on macOS and Linux, commit `4ef2319ec <https://github.com/sccn/eeglab/commit/4ef2319ecebb95e3cba11da2c6062f8e1ba56fe3>`__ on Windows, each of the default branch, a clean clone on each system.
- **EEGPrep:** commit `125200891 <https://github.com/sccn/eegprep/commit/125200891ecb0fa1103426a2864ce4cb9a6b6093>`__ on macOS and Linux, commit `3b1b9bc16 <https://github.com/sccn/eegprep/commit/3b1b9bc16a3dc2aefadd84b509cef7535a6d05ae>`__ on Windows, each of the default branch, a clean clone on each system.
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

   % continuous_whole_recording
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [], 'EEG');
   value = spectra;

   % continuous_10_to_60_s
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [10000 60000], 'EEG');
   value = spectra;

   % continuous_first_15_percent
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [], 'EEG', 'percent', 15);
   value = spectra;

   % continuous_2_to_25_hz_with_scalp_maps
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');
   value = spectra;

   % epochs_whole_epoch
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [], 'EEG');
   value = spectra;

   % epochs_erp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [], 'ERP');
   value = spectra;

   % epochs_0_to_1000_ms
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); spectra = pop_spectopo(EEG, 1, [0 1000], 'EEG');
   value = spectra;

   % components_spectra_of_components
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [spectra, freqs, speccomp] = pop_spectopo(EEG, 0, [EEG.xmin EEG.xmax]*1000, 'EEG', 'freq', 10, 'plotchan', 0, 'icacomps', 1:32, 'nicamaps', 5, 'freqrange', [2 25], 'electrodes', 'off');
   value = speccomp;

   % components_first_output
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [spectra, freqs, speccomp] = pop_spectopo(EEG, 0, [EEG.xmin EEG.xmax]*1000, 'EEG', 'freq', 10, 'plotchan', 0, 'icacomps', 1:32, 'nicamaps', 5, 'freqrange', [2 25], 'electrodes', 'off');
   value = spectra;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # continuous_whole_recording
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   result = pop_spectopo(EEG, 1, [], 'EEG', plot='off')
   value = result['spectra']

   # continuous_10_to_60_s
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   result = pop_spectopo(EEG, 1, [10000, 60000], 'EEG', plot='off')
   value = result['spectra']

   # continuous_first_15_percent
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   result = pop_spectopo(EEG, 1, [], 'EEG', percent=15, plot='off')
   value = result['spectra']

   # continuous_2_to_25_hz_with_scalp_maps
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   result = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', freq=[6, 10, 22], freqrange=[2, 25], electrodes='off', plot='off')
   value = result['spectra']

   # epochs_whole_epoch
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_spectopo(EEG, 1, [], 'EEG', plot='off')
   value = result['spectra']

   # epochs_erp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_spectopo(EEG, 1, [], 'ERP', plot='off')
   value = result['spectra']

   # epochs_0_to_1000_ms
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_spectopo(EEG, 1, [0, 1000], 'EEG', plot='off')
   value = result['spectra']

   # components_spectra_of_components
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_spectopo(EEG, 0, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', freq=10, plotchan=0, icacomps=list(range(1, 33)), nicamaps=5, freqrange=[2, 25], electrodes='off', plot='off')
   value = result['spectra']

   # components_first_output
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_spectopo(EEG, 0, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', freq=10, plotchan=0, icacomps=list(range(1, 33)), nicamaps=5, freqrange=[2, 25], electrodes='off', plot='off')
   value = result['spectra']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``686578675ec35bf4d4a0d0310b9ed11aff233dd9fa0905a78e032239a81cf714``
      * - ``output_eeglab_mac.png``
        - ``07bc8fe13cc31c3606111f5e06c1e509e2de1f86df83a565ff3801548452cf28``
      * - ``window_eegprep_mac.png``
        - ``6bdd888f0c8ba308ca7034eb54dfbdc8f03b17b631f47545605db0d162d3da19``
      * - ``output_eegprep_mac.png``
        - ``32c3eadaa3b264358f24419295c9b9a6984a9e2dee11d7050c875a2258398cd0``
      * - ``window_eeglab_linux.png``
        - ``bfc6bce8f5684ee5a9b108b754ecd6bd5bece5709b791b8e8820bde3541aa4b8``
      * - ``output_eeglab_linux.png``
        - ``25a1791124242d74711edae067065cd2344817c4ab5c1b400d2d1b04de55235c``
      * - ``window_eegprep_linux.png``
        - ``2c99ba9b0c7cec50b8e31260c17e1cbf78b61cc3fd5d8343e99d2b3db1e9420d``
      * - ``output_eegprep_linux.png``
        - ``f3338dd5743a4fc0d43a6dcd528f0858ebca327d3c30de03d9b2847f0ea40777``
      * - ``window_eeglab_windows.png``
        - ``af982eb40d4f23b925e3fe338cb50a28fc055abb5bba05167e623a4d55c90021``
      * - ``output_eeglab_windows.png``
        - ``3c49aae54ffc056a064da1f13f5f01df394489adfc9293f72b4b2cfdad4775cf``
      * - ``window_eegprep_windows.png``
        - ``7147111d0b384ff5013b1f7f095dc6d1747d70d02ecb890994b8121a3a59a6fa``
      * - ``output_eegprep_windows.png``
        - ``042f024102d0935fffd5a09ba360e9287f0fb90ad9970f61108bf27498fb0383``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The compared values are spectra in dB: 65 frequencies, from 0 to 64 Hz, for 32
channels or 32 components. Seven of the nine test cases are within the bound, on
macOS, on Linux and on Windows, and the same two fail on the three systems. The
largest distance is 1.09.

- ``epochs_erp`` **fails by a hair: one value of 2080 is over the bound.** The
  distance is 1.02e-05 for a bound of 1e-05, on the three systems, with the same
  two values on each. The value is the last frequency, 64 Hz, of channel 12,
  where the spectrum of the ERP is at its lowest. It is -59.2567 dB in EEGLAB and
  the value of EEGPrep is -59.2561 dB, 0.0006 dB apart. The 2079 other values
  differ by 0.0003 dB at most. EEGLAB averages the epochs in single precision
  before it computes the spectrum (``pop_spectopo.m``, line 337,
  ``mean(SIGTMP,3)``). EEGPrep averages them in double precision
  (``_channel_spectral_data`` in ``pop_spectopo.py``, ``np.nanmean``). The power
  at -59 dB is so small that the rounding of the single precision average shows.
  Averaging the epochs of the sample file in single and then in double precision
  moves this same value by 0.0006 dB, in the same direction.
- ``components_first_output`` **fails: the first output does not hold the same
  thing in the two programs.** Called for components (``dataflag`` 0), EEGLAB
  returns the spectra of the channels as its first output and the spectra of the
  components as its third. EEGPrep returns the spectra of the components in
  ``spectra`` and leaves ``speccomp`` empty. The test case compares the two first
  outputs, so it compares channel spectra with component spectra: the distance is
  1.09 on the three systems, a difference of 30 dB at most. The first output of
  EEGLAB is the same, value for value, as its result for ``epochs_whole_epoch``.
  The test case ``components_spectra_of_components`` compares the spectra of the
  components of the two programs with each other, and it passes.
- **Linux: the spectra of the components are less close than on macOS and on
  Windows.** The test case ``components_spectra_of_components`` is at 4.9e-08 on
  Linux, at 1.0e-15 on macOS and at 8.6e-16 on Windows. The three are within the
  bound. On Linux the values of EEGLAB are those of macOS, and the values of
  EEGPrep are 1.8e-06 dB away from those it gives on macOS. On Windows the values
  of both programs are 5.5e-06 dB away from those on macOS, and they agree with
  each other. The cause was not looked for. No issue: the test case passes.
- The six other test cases are at 2.1e-15 at most on the three systems, the
  rounding of double precision numbers. Their distances are the same on macOS and
  on Linux. On Windows one differs: ``epochs_0_to_1000_ms`` is at 1.6e-15 against
  1.3e-15. No test case is identical bit for bit.

The failing test cases are followed in issue
`#1271 <https://github.com/sccn/eegprep/issues/1271>`__.

**Window**

The window is opened on the continuous dataset ``eeglab_data.set``. It has five
rows, and the five edit boxes hold the same values in both programs and on the
three systems: ``0 238304.6875``, ``100``, ``6 10 22``, ``2 25`` and
``'electrodes','off'``.

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 78 points shorter** and 11 points wider, 657 ×
  249 points against 646 × 327. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The longest label, ``Spectral and scalp map options (see topoplot):``, is 324
  points wide against 334 in EEGLAB. On Linux it has the same width in both
  programs.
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
- **Linux: the EEGPrep window is 9 pixels wider** (683 × 255 against 674 × 255).
  The edit boxes and the buttons are at the same height in both windows, and the
  text of the labels sits 2 pixels lower in EEGPrep.
- **Windows: the EEGPrep window is 47 pixels taller** and 48 pixels wider, 1316 ×
  502 pixels against 1268 × 455, at a display scale of 200 %. Its rows are further
  apart, its edit boxes are 44 pixels high against 40 and its buttons 48 against
  42. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The edit boxes have a thicker and darker border
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button.
- **Windows: the text of the window is not in the same font** in the two
  programs. The label of the first row is 661 pixels wide in EEGPrep against 670
  in EEGLAB, and the label of the last row is 654 pixels wide against 644. A
  label is centred on its edit box in EEGLAB and sits 3 to 4 pixels above the
  middle in EEGPrep.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the spectrum of the 32 channels of the continuous dataset
``eeglab_data.set`` from 2 to 25 Hz, with scalp maps at 6, 10 and 22 Hz. It is
the figure of ``pop_spectopo`` itself, for the call of the test case
``continuous_2_to_25_hz_with_scalp_maps``. The traces and the three scalp maps
look the same in the two programs.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB, which is wider than tall: 1111 × 725 points on macOS and
  1404 × 902 pixels on Linux. EEGPrep opens a nearly square figure: 760 × 692
  points on macOS and 770 × 693 pixels on Linux.
- **The background is white in EEGPrep** and light blue in EEGLAB, where only the
  inside of the plot is white.
- **The scalp maps are larger in EEGPrep** compared with the spectrum. A map is
  124 points across in EEGPrep against 102 in EEGLAB on macOS, and 124 pixels
  against 127 on Linux: 16 % of the width of the figure against 9 %. On these two
  systems the head outline is thicker in EEGPrep.
- **macOS and Linux: the colour bar is thinner in EEGPrep**: 16 points wide
  against 34 on macOS, and 16 pixels against 42 on Linux. It is also shorter, 125
  against 150 points on macOS.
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
  the figure against 16 %. The colour bar has the same width in both, 34 pixels
  against 33, and the head outline is as thick as in EEGPrep.
- Windows: the EEGPrep figure is as tall as the desktop of the test machine, 1372
  pixels, which may limit its height.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1223 <https://github.com/sccn/eegprep/issues/1223>`__.
