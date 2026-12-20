:html_theme.sidebar_secondary.remove: true

pop_rejspec
===========

``pop_rejspec`` marks or rejects the epochs whose power spectrum goes below a lower
limit or above an upper limit, in a chosen range of frequencies (menu **Tools >
Reject data epochs > Reject by spectra**). This page compares its window, the ERP
after the marked epochs are rejected, and the rejection flags, the spectra and
the data themselves, in EEGLAB and in EEGPrep. How a comparison is made and what
its bound means is explained in :doc:`index`.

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
     - **3 of 9 test cases fail**, on macOS, on Linux and on Windows. The
       multitaper spectra
       differ, at a distance of 0.069. The FFT spectra differ where the power is
       almost zero, at 1.2e-03. One epoch is marked in EEGLAB only when a
       frequency limit falls between two frequencies of the spectrum. The 6
       others are identical to EEGLAB, bit for bit.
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
     - .. image:: ../_static/parity/pop_rejspec/window_eeglab_mac.png
          :width: 94.8%
          :alt: pop_rejspec window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejspec/window_eegprep_mac.png
          :width: 97.3%
          :alt: pop_rejspec window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejspec/window_eeglab_linux.png
          :width: 99.3%
          :alt: pop_rejspec window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejspec/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_rejspec window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejspec/window_eeglab_windows.png
          :width: 93.1%
          :alt: pop_rejspec window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejspec/window_eegprep_windows.png
          :width: 98.7%
          :alt: pop_rejspec window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rejspec/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rejspec output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejspec/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_rejspec output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejspec/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rejspec output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejspec/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_rejspec output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejspec/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rejspec output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejspec/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_rejspec output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the quantity that the name of the test case says: the rejection flag of each of the 80 epochs (EEG.reject.rejfreq for channel data, EEG.reject.icarejfreq for components, 1 marked, 0 kept), the flags of each channel in each epoch (EEG.reject.rejfreqE), the spectra the flags come from (EEG.specdata, in dB with the mean over the epochs removed, channels by frequencies by epochs), or the data of the dataset once the marked epochs are removed (EEG.data): the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 1.0e+00, bound 1.0e-05: **fails for 3 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``multitaper_all_channels_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``multitaper_all_channels_spectra``
     - 1.8e+00
     - 26.556
     - 6.9e-02
     - **no**
   * - ``fft_all_channels_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``fft_all_channels_spectra``
     - 9.1e-02
     - 78.395
     - 1.2e-03
     - **no**
   * - ``fft_half_to_4_hz_flags``
     - 1.0e+00
     - 1.000
     - 1.0e+00
     - **no**
   * - ``fft_ten_channels_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``multitaper_two_bands_two_thresholds_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_multitaper_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``reject_multitaper_all_channels``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_rejspec/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejspec test case on macOS

Linux
~~~~~

Largest distance 1.0e+00, bound 1.0e-05: **fails for 3 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``multitaper_all_channels_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``multitaper_all_channels_spectra``
     - 1.8e+00
     - 26.556
     - 6.9e-02
     - **no**
   * - ``fft_all_channels_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``fft_all_channels_spectra``
     - 9.1e-02
     - 78.395
     - 1.2e-03
     - **no**
   * - ``fft_half_to_4_hz_flags``
     - 1.0e+00
     - 1.000
     - 1.0e+00
     - **no**
   * - ``fft_ten_channels_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``multitaper_two_bands_two_thresholds_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_multitaper_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``reject_multitaper_all_channels``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_rejspec/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejspec test case on Linux

Windows
~~~~~~~

Largest distance 1.0e+00, bound 1.0e-05: **fails for 3 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``multitaper_all_channels_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``multitaper_all_channels_spectra``
     - 1.8e+00
     - 26.556
     - 6.9e-02
     - **no**
   * - ``fft_all_channels_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``fft_all_channels_spectra``
     - 9.0e-02
     - 78.214
     - 1.2e-03
     - **no**
   * - ``fft_half_to_4_hz_flags``
     - 1.0e+00
     - 1.000
     - 1.0e+00
     - **no**
   * - ``fft_ten_channels_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``multitaper_two_bands_two_thresholds_channel_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_multitaper_flags``
     - 0
     - 1.000
     - identical
     - yes
   * - ``reject_multitaper_all_channels``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_rejspec/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejspec test case on Windows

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

   % multitaper_all_channels_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'multitaper', 'threshold', [-10 10], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.reject.rejfreq;

   % multitaper_all_channels_spectra
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'multitaper', 'threshold', [-10 10], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.specdata;

   % fft_all_channels_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'fft', 'threshold', [-30 30], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.reject.rejfreq;

   % fft_all_channels_spectra
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'fft', 'threshold', [-30 30], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.specdata;

   % fft_half_to_4_hz_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'fft', 'threshold', [-30 30], 'freqlimits', [0.5 4], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.reject.rejfreq;

   % fft_ten_channels_channel_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:10, 'method', 'fft', 'threshold', [-25 25], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.reject.rejfreqE;

   % multitaper_two_bands_two_thresholds_channel_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'multitaper', 'threshold', [-10 10; -12 12], 'freqlimits', [0 2; 20 40], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.reject.rejfreqE;

   % components_multitaper_flags
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 0, 'elecrange', 1:32, 'method', 'multitaper', 'threshold', [-10 10], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 0);
   value = EEG.reject.icarejfreq;

   % reject_multitaper_all_channels
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'multitaper', 'threshold', [-10 10], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 1);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, Irej] = pop_rejspec(EEG, 1, 'elecrange', 1:32, 'method', 'multitaper', 'threshold', [-10 10], 'freqlimits', [15 30], 'eegplotplotallrej', 0, 'eegplotreject', 1);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # multitaper_all_channels_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='multitaper', threshold=[-10, 10], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['reject']['rejfreq']

   # multitaper_all_channels_spectra
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='multitaper', threshold=[-10, 10], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['specdata']

   # fft_all_channels_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='fft', threshold=[-30, 30], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['reject']['rejfreq']

   # fft_all_channels_spectra
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='fft', threshold=[-30, 30], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['specdata']

   # fft_half_to_4_hz_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='fft', threshold=[-30, 30], freqlimits=[0.5, 4], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['reject']['rejfreq']

   # fft_ten_channels_channel_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 11)), method='fft', threshold=[-25, 25], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['reject']['rejfreqE']

   # multitaper_two_bands_two_thresholds_channel_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='multitaper', threshold=[[-10, 10], [-12, 12]], freqlimits=[[0, 2], [20, 40]], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['reject']['rejfreqE']

   # components_multitaper_flags
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 0, elecrange=list(range(1, 33)), method='multitaper', threshold=[-10, 10], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=0)
   value = EEG['reject']['icarejfreq']

   # reject_multitaper_all_channels
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='multitaper', threshold=[-10, 10], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=1)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, Irej = pop_rejspec(EEG, 1, elecrange=list(range(1, 33)), method='multitaper', threshold=[-10, 10], freqlimits=[15, 30], eegplotplotallrej=0, eegplotreject=1)
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``e179caea4c4c99bb3aca8c4a215a22b83993ad8bbc70c88751185e6f7922ade8``
      * - ``output_eeglab_mac.png``
        - ``8592081307ed7330d6210607717355acd715aa40bff476350902dc4dda1fc822``
      * - ``window_eegprep_mac.png``
        - ``a8a438ca09b2b22480724aa25f42cb3c1d9127fd69191155c2e3b3fc48fae66f``
      * - ``output_eegprep_mac.png``
        - ``393c1d0e62d2c4f92e16c9ccc9bfe2bb70b71d139aad7fa33672612ea29010bc``
      * - ``window_eeglab_linux.png``
        - ``3af11747a25276328b8692f810f16bf3d7fc8e235fb3d5211ad6b58d6d787a6f``
      * - ``output_eeglab_linux.png``
        - ``0343a66a2ca044e615de37d20a956a086bcfd2fbd9af4d710b93030a59582805``
      * - ``window_eegprep_linux.png``
        - ``d741416e05468fafc67aa29e4222bb3cef113c0a9e14bc62388e0d4828686602``
      * - ``output_eegprep_linux.png``
        - ``4d8a178171f6bf0c43351922cca3c68fbc30e3aa78901973c9cfe7b4e3412ad2``
      * - ``window_eeglab_windows.png``
        - ``e4e87bf91f49c55b24d122233578e27dcd5e834a47f6944538d0dbd50fdddc9c``
      * - ``output_eeglab_windows.png``
        - ``df6c70d7ec7aaaeb5a9b24e89d14357993e22d9eb1c84624cda2dfc3bc5d3759``
      * - ``window_eegprep_windows.png``
        - ``e23ca09f4d3de2f056a5eac520ce212d870fbb1462842cb48d7117b89e979171``
      * - ``output_eegprep_windows.png``
        - ``174bb36e7474b72eee1e6b1894a26de576337225a873d3af1ebeb7969700fbd5``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-05. Six of the nine test cases are within the bound,
on macOS, on Linux and on Windows: they are identical to EEGLAB, bit for bit.
The same three fail on the three systems, with the same distances to two
digits. The largest distance is 1: a flag is 0 or 1, so one epoch marked in one
program only gives 1.

- ``multitaper_all_channels_spectra`` **fails at 0.069: the two programs do not
  use the same tapers.** The spectra differ by up to 1.85 dB, at 61.25 Hz in
  channel ``Pz``, and 98 % of the 657,920 values are over the bound. Half of them
  differ by more than 0.01 dB. EEGLAB calls the MATLAB function ``pmtm``
  (``pop_rejspec.m``, line 307), whose Slepian tapers are symmetric. EEGPrep
  builds its tapers with ``sym=False`` in ``scipy.signal.windows.dpss``
  (``_multitaper_power`` in ``functions/popfunc/_rejection.py``, lines 288 to
  290), and these tapers are not symmetric. The difference starts in EEGPrep.
  The numbers are the same on the three systems.
- The values saved by this page fit that cause, but not fully. Computed again
  from the sample file with ``sym=False``, the spectra are those of EEGPrep,
  within 3e-09 dB. With ``sym=True`` half of the values come within 1.2e-06 dB
  of EEGLAB and 99.5 % are within the bound. A rest of 0.12 dB on macOS and on
  Windows and of 0.09 dB on Linux stays between 61 and 64 Hz, where the power is
  lowest: a distance of 4.7e-03 and 3.3e-03, still over the bound. The
  spectra saved by EEGLAB are in single precision and those of EEGPrep in double
  precision. A trial in single precision did not remove the rest: its cause is
  not known.
- ``fft_all_channels_spectra`` **fails at 1.2e-03: the two programs do not round
  the same way where the power is almost zero.** 115 of the 491,520 values are
  over the bound on macOS, 122 on Linux and 112 on Windows, all above 34 Hz. The
  largest difference, 0.091 dB on macOS and Linux and 0.090 dB on Windows, is at
  the last frequency, 64 Hz, in channel ``C3`` of epoch 59. The squared FFT
  value there is 1.6e-06, against a median of 143 at that frequency and of
  29,000 at 15 Hz. At the other frequencies the difference is 0.006 dB at most.
  Both
  programs compute this FFT in single precision: EEGLAB because its data are in
  single precision (``pop_rejspec.m``, line 292), EEGPrep because NumPy keeps
  the precision of the data (``_fft_power`` in
  ``functions/popfunc/_rejection.py``, lines 276 and 277). Where the power is
  that low the result is mostly rounding, and the FFT of MATLAB and the FFT of
  NumPy do not round the same way. The same FFT computed in double precision
  gives a value 0.107 dB from EEGLAB and 0.015 dB from EEGPrep at that place on
  macOS: neither program holds the exact value there. EEGLAB itself does not
  give the same value on every system at that place: -78.40 dB on macOS and
  Linux, -78.21 dB on Windows. EEGPrep gives -78.30 dB on the three.
- ``fft_half_to_4_hz_flags`` **fails: one epoch is marked in EEGLAB only.**
  EEGLAB marks 17 epochs and EEGPrep 16, on the three systems. The epoch is
  number 30. With the FFT
  method the frequencies of the spectrum are 0.333 Hz apart, so the lower limit
  of 0.5 Hz falls between 0.333 and 0.667 Hz. EEGLAB starts at 0.333 Hz, below
  the limit, and EEGPrep at 0.667 Hz. In epoch 30 channel ``PO7`` is at -37.6 dB
  at 0.333 Hz, under the limit of -30 dB, and no channel is outside -30 to 30 dB
  from 0.667 to 4 Hz. EEGLAB turns each limit into a position with ``floor``
  (``eegthresh.m``, lines 113 and 114), on a frequency axis that
  ``pop_rejspec.m`` (line 291) starts at 0.167 Hz, half the first frequency of
  the spectrum. EEGPrep keeps the frequencies that are inside the limits
  (``spectrum_marks`` in ``functions/popfunc/_rejection.py``, line 263). For the
  multitaper method EEGPrep follows the rule of EEGLAB (line 260), and the flags
  agree.
- The values saved by this page fit that cause. Applied to the spectra saved by
  EEGLAB, the rule of EEGLAB keeps the frequencies 1 to 12 and marks 17 epochs,
  and the rule of EEGPrep keeps the frequencies 2 to 12 and marks 16. These are
  the flags of the two programs. The rule of EEGLAB keeps the frequency at
  0.333 Hz with either start of the axis, 0.167 or 0.333 Hz.
- The six other test cases are identical. The same epochs are marked in the two
  programs: 10 of 80 with the multitaper method at 10 dB, 44 with the FFT method
  at 30 dB between 15 and 30 Hz, and 20 with the components. The flags of each
  channel are identical too, and so are the data of the 70 epochs that are left.
  The spectra differ, but no value is close enough to a limit to change a flag.

The failing test cases are followed in issue
`#1274 <https://github.com/sccn/eegprep/issues/1274>`__.

**Window**

The window is opened on the epoched dataset ``eeglab_data_epochs_ica.set``. In
both programs and on the three systems the five edit boxes hold ``1:32``, ``-30``,
``30``, ``15`` and ``30``, the menu shows ``FFT`` and the two check boxes are
empty.

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 114 points shorter** and 19 points wider, 744 ×
  354 points against 725 × 468. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the menu** ``FFT`` **does not have the same shape.** EEGLAB draws it
  pale blue with rounded corners and a triangle, EEGPrep white with square
  corners and a chevron.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The longest label, ``Maximum power rejection threshold(s) (dB)``, is 298 points
  wide against 304 in EEGLAB. On Linux it has the same width in both programs.
- **The empty check boxes are a little larger in EEGPrep**, 13 points or pixels
  across against 12, with a paler border, on macOS and Linux.
- macOS: the title bar is grey in both captures, because neither window was the
  active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons and the menu are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close. The icon at
  the left of the title bar is the MATLAB logo in EEGLAB and a plain window icon
  in EEGPrep.
- **Linux: the EEGPrep window is 5 pixels wider** (765 × 360 against 760 × 360).
  The edit boxes and the buttons are at the same height in both windows, within
  1 pixel, and the text of the labels sits 2 pixels lower in EEGPrep.
- **Windows: the EEGPrep window is 71 pixels taller** and 86 pixels wider, 1510 ×
  712 pixels against 1424 × 641, at a display scale of 200 %. Its rows are further
  apart and its edit boxes are 44 pixels high against 40. This is the reverse of
  macOS: EEGPrep gives a window the same height on every system, and on Windows
  that height is larger than the one of EEGLAB. The height on Windows is followed
  in issue `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The edit boxes have a thicker and darker border
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button. An
  empty check box is larger and square in EEGPrep, 26 pixels across, smaller
  with rounded corners in EEGLAB.
- **Windows: the menu** ``FFT`` **does not have the same shape.** EEGLAB draws it
  pale blue without a border and with a thin chevron, EEGPrep white with a dark
  border and a thick chevron.
- **Windows: the text of the window is not in the same font** in the two
  programs. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the ERP of the 70 epochs of ``eeglab_data_epochs_ica.set`` that are
left when the epochs whose multitaper spectrum goes outside -10 to 10 dB between
15 and 30 Hz, in one of the 32 channels, are rejected, drawn by ``pop_timtopo``.
The same 10 epochs are rejected in the two programs, and the map is at 414 ms in
both, on the three systems.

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
  EEGLAB, and the latency above the map (``414``) is bold in EEGPrep and regular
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
