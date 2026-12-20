:html_theme.sidebar_secondary.remove: true

pop_rejchan
===========

``pop_rejchan`` rejects the channels whose probability, kurtosis or spectrum is
too far from that of the other channels (menu **Tools > Automatic channel
rejection**). This page compares its window, the spectrum of the data after the
rejection, and the measure of each channel and the rejected channels themselves,
in EEGLAB and in EEGPrep. How a comparison is made and what its bound means is
explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order, default values and disabled controls on macOS,
       Linux and Windows. The colour of the text, the shape of the menu and the
       size of the window differ.
   * - Output
     - The spectra and the scalp maps look the same. The shape and the background
       of the figure differ.
   * - Numbers
     - **3 of 9 test cases fail**, on macOS, on Linux and on Windows: the spectrum
       measure is not computed the same way in the two programs, and the
       probability measure is at 1.5e-05, just above the bound. The 6 others are
       within the bound, at 6.6e-06 at most.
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
     - .. image:: ../_static/parity/pop_rejchan/window_eeglab_mac.png
          :width: 94.5%
          :alt: pop_rejchan window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejchan/window_eegprep_mac.png
          :width: 98.3%
          :alt: pop_rejchan window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejchan/window_eeglab_linux.png
          :width: 99.0%
          :alt: pop_rejchan window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejchan/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_rejchan window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejchan/window_eeglab_windows.png
          :width: 92.8%
          :alt: pop_rejchan window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejchan/window_eegprep_windows.png
          :width: 99.1%
          :alt: pop_rejchan window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_rejchan/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_rejchan output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_rejchan/output_eegprep_mac.png
          :width: 54.1%
          :alt: pop_rejchan output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_rejchan/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_rejchan output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_rejchan/output_eegprep_linux.png
          :width: 54.8%
          :alt: pop_rejchan output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_rejchan/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_rejchan output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_rejchan/output_eegprep_windows.png
          :width: 54.3%
          :alt: pop_rejchan output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the measure returned for each tested channel (kurtosis, probability or spectrum), or, where the name of the test case says so, the rejection flag of each of the 32 channels (1 rejected, 0 kept). One bound for both: the flags, which are 0 or 1, pass only when identical: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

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
   * - ``kurtosis_normalized``
     - 1.4e-04
     - 60.367
     - 2.3e-06
     - yes
   * - ``kurtosis_normalized_rejected_channels``
     - 0
     - 1.000
     - identical
     - yes
   * - ``kurtosis_absolute``
     - 1.6e-04
     - 25.443
     - 6.2e-06
     - yes
   * - ``probability_normalized``
     - 1.7e-04
     - 11.413
     - 1.5e-05
     - **no**
   * - ``probability_normalized_rejected_channels``
     - 0
     - 1.000
     - identical
     - yes
   * - ``spectrum_normalized_1_to_50_hz``
     - 2.9e+00
     - 3.030
     - 9.6e-01
     - **no**
   * - ``kurtosis_normalized_without_eog_channels``
     - 1.4e-04
     - 88.887
     - 1.6e-06
     - yes
   * - ``epochs_kurtosis_normalized``
     - 3.2e-04
     - 47.426
     - 6.6e-06
     - yes
   * - ``epochs_spectrum_normalized_1_to_50_hz``
     - 3.0e+00
     - 2.915
     - 1.0e+00
     - **no**

.. image:: ../_static/parity/pop_rejchan/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejchan test case on macOS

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
   * - ``kurtosis_normalized``
     - 1.4e-04
     - 60.367
     - 2.3e-06
     - yes
   * - ``kurtosis_normalized_rejected_channels``
     - 0
     - 1.000
     - identical
     - yes
   * - ``kurtosis_absolute``
     - 1.6e-04
     - 25.443
     - 6.2e-06
     - yes
   * - ``probability_normalized``
     - 1.7e-04
     - 11.413
     - 1.5e-05
     - **no**
   * - ``probability_normalized_rejected_channels``
     - 0
     - 1.000
     - identical
     - yes
   * - ``spectrum_normalized_1_to_50_hz``
     - 2.9e+00
     - 3.030
     - 9.6e-01
     - **no**
   * - ``kurtosis_normalized_without_eog_channels``
     - 1.4e-04
     - 88.887
     - 1.6e-06
     - yes
   * - ``epochs_kurtosis_normalized``
     - 3.2e-04
     - 47.426
     - 6.6e-06
     - yes
   * - ``epochs_spectrum_normalized_1_to_50_hz``
     - 3.0e+00
     - 2.915
     - 1.0e+00
     - **no**

.. image:: ../_static/parity/pop_rejchan/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejchan test case on Linux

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
   * - ``kurtosis_normalized``
     - 1.4e-04
     - 60.367
     - 2.3e-06
     - yes
   * - ``kurtosis_normalized_rejected_channels``
     - 0
     - 1.000
     - identical
     - yes
   * - ``kurtosis_absolute``
     - 1.6e-04
     - 25.443
     - 6.2e-06
     - yes
   * - ``probability_normalized``
     - 1.7e-04
     - 11.413
     - 1.5e-05
     - **no**
   * - ``probability_normalized_rejected_channels``
     - 0
     - 1.000
     - identical
     - yes
   * - ``spectrum_normalized_1_to_50_hz``
     - 2.9e+00
     - 3.030
     - 9.6e-01
     - **no**
   * - ``kurtosis_normalized_without_eog_channels``
     - 1.4e-04
     - 88.887
     - 1.6e-06
     - yes
   * - ``epochs_kurtosis_normalized``
     - 3.2e-04
     - 47.426
     - 6.6e-06
     - yes
   * - ``epochs_spectrum_normalized_1_to_50_hz``
     - 3.0e+00
     - 2.915
     - 1.0e+00
     - **no**

.. image:: ../_static/parity/pop_rejchan/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_rejchan test case on Windows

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

   % kurtosis_normalized
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'kurt');
   value = measure';

   % kurtosis_normalized_rejected_channels
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'kurt');
   value = ismember(1:32, indelec);

   % kurtosis_absolute
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'off', 'measure', 'kurt');
   value = measure';

   % probability_normalized
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'prob');
   value = measure';

   % probability_normalized_rejected_channels
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'prob');
   value = ismember(1:32, indelec);

   % spectrum_normalized_1_to_50_hz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'spec', 'freqrange', [1 50]);
   value = measure';

   % kurtosis_normalized_without_eog_channels
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', [1 3:5 7:32], 'threshold', 3, 'norm', 'on', 'measure', 'kurt');
   value = measure';

   % epochs_kurtosis_normalized
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'kurt');
   value = measure';

   % epochs_spectrum_normalized_1_to_50_hz
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'spec', 'freqrange', [1 50]);
   value = measure';

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   [EEG, indelec, measure] = pop_rejchan(EEG, 'elec', 1:32, 'threshold', 5, 'norm', 'on', 'measure', 'kurt');
   figure; pop_spectopo(EEG, 1, [EEG.xmin EEG.xmax]*1000, 'EEG', 'percent', 100, 'freq', [6 10 22], 'freqrange', [2 25], 'electrodes', 'off');

The same calls in EEGPrep:

.. code-block:: python

   # kurtosis_normalized
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='kurt')
   value = measure

   # kurtosis_normalized_rejected_channels
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='kurt')
   value = np.isin(np.arange(1, 33), indelec)

   # kurtosis_absolute
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='off', measure='kurt')
   value = measure

   # probability_normalized
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='prob')
   value = measure

   # probability_normalized_rejected_channels
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='prob')
   value = np.isin(np.arange(1, 33), indelec)

   # spectrum_normalized_1_to_50_hz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='spec', freqrange=[1, 50])
   value = measure

   # kurtosis_normalized_without_eog_channels
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=[1, 3, 4, 5, *range(7, 33)], threshold=3, norm='on', measure='kurt')
   value = measure

   # epochs_kurtosis_normalized
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='kurt')
   value = measure

   # epochs_spectrum_normalized_1_to_50_hz
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='spec', freqrange=[1, 50])
   value = measure

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG, indelec, measure = pop_rejchan(EEG, elec=list(range(1, 33)), threshold=5, norm='on', measure='kurt')
   figure = pop_spectopo(EEG, 1, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], 'EEG', percent=100, freq=[6, 10, 22], freqrange=[2, 25], electrodes='off')['figure']

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``a599386d72eb5f2ecdcc9613c538e7d1139cf4b601c8849febda4a48913523e6``
      * - ``output_eeglab_mac.png``
        - ``f3e524180997a69f88e876ef50e954dc7647726036d16fd15d36b3fcc1157b9c``
      * - ``window_eegprep_mac.png``
        - ``87d8edf2d55036cb04dc9dd6178419a6c2a7aad02830ed1b54161102c1160db6``
      * - ``output_eegprep_mac.png``
        - ``e3559df9a278db071133af0b20b1374da165f151e534639958fbb56b2a8087ee``
      * - ``window_eeglab_linux.png``
        - ``3220d9a7e63d257ed30751ee64d3cb6b416f5b98abce259cee181bf9b905477d``
      * - ``output_eeglab_linux.png``
        - ``d5aae453ff1fe70f2ab916293febd1c92845e83a394516662d6c59551cdc50e7``
      * - ``window_eegprep_linux.png``
        - ``6f5527011f99fd5649080b4f6e3812a39142c3c2b307395ae4fd360aa754e6f2``
      * - ``output_eegprep_linux.png``
        - ``2de6a4b204063dd172b47d4a88e70a453e447a2c1068b69e46693a60d7504bbd``
      * - ``window_eeglab_windows.png``
        - ``1c90113a97d6152539dc14e8ea5a6d3f8b3f2aa9e7b2a62c7fa439bcb7e7c1f6``
      * - ``output_eeglab_windows.png``
        - ``9998abb2576ce5bd15dd48961879e2afdacc9c7038ec3fc509834448fe9895bb``
      * - ``window_eegprep_windows.png``
        - ``3d1b62eda4e1697c4ca34dcf3a2117ca43945dea6dcd91e293ea892ea48ae74a``
      * - ``output_eegprep_windows.png``
        - ``2e315ec94a711bf9c36a779eb891afd60f4a1ed69021944bd38a94c38f539c39``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-05. The same channels are rejected in the two
programs in the two test cases that compare them: ``FPz``, ``EOG1`` and ``EOG2``
with the kurtosis, ``FPz`` and ``EOG1`` with the probability. The distances are
the same on macOS, on Linux and on Windows.

- ``spectrum_normalized_1_to_50_hz`` (0.96) and
  ``epochs_spectrum_normalized_1_to_50_hz`` (1.04) **fail: the two programs do not
  compute the same spectrum.** EEGLAB takes the spectrum of ``pop_spectopo``
  (``pop_rejchan.m``, line 166): an average over windows of one second, in dB,
  with one value per Hz. It keeps the values from the frequency nearest to the
  lower limit to the frequency nearest to the upper limit. It normalizes each
  frequency over the channels, with a standard deviation computed with N-1, and
  returns the largest value of each channel. EEGPrep computes one FFT of the
  whole data, the epochs put end to end (``functions/popfunc/pop_rejchan.py``,
  lines 173 to 187). That gives about 11,700 frequencies between 1 and 50 Hz.
  It keeps those within the limits and normalizes with N. With so many
  frequencies the largest value of a channel is always high: for the continuous
  data the measure goes from 1.7 to 3.9 in EEGPrep and from -0.9 to 3.0 in
  EEGLAB. No channel is over the threshold of 5 in either program, and no test
  case compares the channels rejected with this measure. EEGLAB also drops the
  top of the frequency range when the mean spectrum falls below -20 dB there
  (lines 177 to 182), which EEGPrep does not do. This cut is not applied in
  these two test cases.
- ``probability_normalized`` **fails at 1.5e-05: the probability measure differs
  in the fifth digit.** To estimate how probable a value is, both programs sort
  the values into 1000 bins. EEGLAB does it on the single precision data with
  single precision arithmetic (``realproba.m``, line 63). EEGPrep converts the
  data to double precision first (``_realproba`` in
  ``functions/popfunc/_rejection.py``), so some values fall in a neighbouring
  bin. When the binning is done in single precision in Python, the values of
  EEGLAB are found again to 2e-12. The largest difference is 1.7e-04 for a
  measure that reaches -11.4, and the rejected channels are the same.
- The six other test cases are within the bound. The two that compare the
  rejected channels are identical. The four that compare the kurtosis are at
  6.6e-06 at most. EEGLAB computes the kurtosis on its single precision data,
  and EEGPrep converts the data to double precision first. This cause is read in
  the code of the two programs, not measured.

The failing test cases are followed in issue
`#1268 <https://github.com/sccn/eegprep/issues/1268>`__.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **The disabled row does not have the same colours.** On macOS and Linux the
  label ``Spectrum freq. range`` and its value ``1  64`` are pale blue in EEGLAB
  and grey in EEGPrep, and the disabled edit box is paler in EEGPrep, with a
  darker border. On Windows EEGLAB draws the label with a white shadow and the
  edit box in grey. EEGPrep draws the label without a shadow and the edit box in
  pale blue.
- **macOS: the EEGPrep window is 78 points shorter** and 22 points wider, 570 ×
  249 points against 548 × 327. Its rows are closer together, its edit boxes are
  22 points high against 30 and its buttons 24 against 32. A label sits 4 points
  above the middle of its edit box, against 2 points below in EEGLAB. EEGPrep
  gives a window the same height on every system, the one EEGLAB gives it on
  Linux, while EEGLAB makes its own windows 1.5 times taller on macOS. This
  difference is intended and was decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the menu** ``Kurtosis`` **does not have the same shape.** EEGLAB
  draws it with rounded corners and a triangle, EEGPrep with square corners and a
  chevron.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones.
- **macOS: the checked box is drawn smaller in EEGPrep**, 11 × 13 points against
  14 × 14, and without a border.
- **macOS: the letters of the labels are a little closer together in EEGPrep.**
  The label ``Z-score threshold [max] or [min max]`` is 257.5 points wide against
  261 in EEGLAB.
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons and the menu are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close. The icon at
  its left end is the MATLAB logo in EEGLAB and an empty window in EEGPrep.
- **Linux: the EEGPrep window is 6 pixels wider** (580 × 255 against 574 × 255).
  The edit boxes and the buttons are at the same height in both windows, and the
  text of the labels sits 2 pixels lower in EEGPrep.
- **Linux: the checked box is drawn smaller in EEGPrep**, 13 pixels against 14,
  and its check mark is dark blue and thinner. It is black in EEGLAB.
- **Windows: the EEGPrep window is 47 pixels taller** and 74 pixels wider, 1150 ×
  502 pixels against 1076 × 455, at a display scale of 200 %. Its rows are further
  apart, its edit boxes are 44 pixels high against 40 and its buttons 48 against
  42. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons and the menu are grey or white with a dark border in
  EEGPrep**, nearly white with a thin border in EEGLAB. The edit boxes have a
  thicker and darker border in EEGPrep, and the chevron of the menu is larger.
  The EEGPrep title bar has no minimize and no maximize button.
- **Windows: the text of the window is not in the same font** in the two
  programs. The label of the first row is 429 pixels wide in EEGPrep against 448
  in EEGLAB. On macOS and Linux the letters have the same shape in both.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.

**Output**

The figure is the spectrum of the 29 channels of ``eeglab_data.set`` that are left
when the three channels with a normalized kurtosis above 5 (``FPz``, ``EOG1`` and
``EOG2``) are rejected, drawn by ``pop_spectopo``.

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
  tick marks are shorter and point outward. In EEGLAB they point inward. The
  negative tick label has a hyphen in EEGLAB (``-5``) and the longer minus sign
  in EEGPrep (``−5``).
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
