:html_theme.sidebar_secondary.remove: true

pop_newtimef
============

``pop_newtimef`` computes the time-frequency decomposition of the epochs of one
channel or component: the event-related spectral perturbation (ERSP) and the
inter-trial coherence (ITC) (menu **Plot > Time-frequency transforms > Channel
time-frequency**). The menu of EEGLAB calls it in place of the older
``pop_timef``. This page compares its window, its figure, and the computed ERSP
and ITC, in EEGLAB and in EEGPrep. How a comparison is made and what its bound
means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows. The size
       of the window, the shape of the menus and the colour of the text differ.
   * - Output
     - The ERSP, the ITC and the ERP show the same data. The shape of the figure,
       its tick marks and the width of its lines differ.
   * - Numbers
     - The 9 test cases are within the bound, on macOS, on Linux and on Windows. None is
       identical: EEGLAB computes in single precision by default. The largest
       distance is 3.1e-06.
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
     - .. image:: ../_static/parity/pop_newtimef/window_eeglab_mac.png
          :width: 95.1%
          :alt: pop_newtimef window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_newtimef/window_eegprep_mac.png
          :width: 99.6%
          :alt: pop_newtimef window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_newtimef/window_eeglab_linux.png
          :width: 97.8%
          :alt: pop_newtimef window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_newtimef/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_newtimef window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_newtimef/window_eeglab_windows.png
          :width: 96.1%
          :alt: pop_newtimef window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_newtimef/window_eegprep_windows.png
          :width: 99.6%
          :alt: pop_newtimef window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_newtimef/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_newtimef output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_newtimef/output_eegprep_mac.png
          :width: 51.3%
          :alt: pop_newtimef output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_newtimef/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_newtimef output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_newtimef/output_eegprep_linux.png
          :width: 52.0%
          :alt: pop_newtimef output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_newtimef/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_newtimef output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_newtimef/output_eegprep_windows.png
          :width: 51.4%
          :alt: pop_newtimef output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the ERSP (ersp) or magnitude of the ITC (itc) of the test case: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 3.1e-06, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``wavelet_ersp``
     - 1.2e-06
     - 5.558
     - 2.1e-07
     - yes
   * - ``wavelet_itc``
     - 3.4e-07
     - 0.640
     - 5.4e-07
     - yes
   * - ``fft_ersp``
     - 3.5e-06
     - 3.721
     - 9.4e-07
     - yes
   * - ``fft_itc``
     - 2.2e-06
     - 0.706
     - 3.1e-06
     - yes
   * - ``log_frequencies_ersp``
     - 8.6e-07
     - 5.353
     - 1.6e-07
     - yes
   * - ``no_baseline_ersp``
     - 1.2e-06
     - 37.059
     - 3.2e-08
     - yes
   * - ``trial_baseline_ersp``
     - 1.4e-06
     - 13.046
     - 1.1e-07
     - yes
   * - ``sub_epoch_ersp``
     - 7.3e-07
     - 2.823
     - 2.6e-07
     - yes
   * - ``component_ersp``
     - 8.5e-07
     - 4.905
     - 1.7e-07
     - yes

.. image:: ../_static/parity/pop_newtimef/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_newtimef test case on macOS

Linux
~~~~~

Largest distance 3.1e-06, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``wavelet_ersp``
     - 1.2e-06
     - 5.558
     - 2.1e-07
     - yes
   * - ``wavelet_itc``
     - 3.4e-07
     - 0.640
     - 5.4e-07
     - yes
   * - ``fft_ersp``
     - 3.5e-06
     - 3.721
     - 9.4e-07
     - yes
   * - ``fft_itc``
     - 2.2e-06
     - 0.706
     - 3.1e-06
     - yes
   * - ``log_frequencies_ersp``
     - 8.6e-07
     - 5.353
     - 1.6e-07
     - yes
   * - ``no_baseline_ersp``
     - 1.2e-06
     - 37.059
     - 3.2e-08
     - yes
   * - ``trial_baseline_ersp``
     - 1.4e-06
     - 13.046
     - 1.1e-07
     - yes
   * - ``sub_epoch_ersp``
     - 7.3e-07
     - 2.823
     - 2.6e-07
     - yes
   * - ``component_ersp``
     - 1.6e-06
     - 4.905
     - 3.3e-07
     - yes

.. image:: ../_static/parity/pop_newtimef/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_newtimef test case on Linux

Windows
~~~~~~~

Largest distance 3.1e-06, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``wavelet_ersp``
     - 1.2e-06
     - 5.558
     - 2.1e-07
     - yes
   * - ``wavelet_itc``
     - 3.4e-07
     - 0.640
     - 5.4e-07
     - yes
   * - ``fft_ersp``
     - 3.5e-06
     - 3.721
     - 9.4e-07
     - yes
   * - ``fft_itc``
     - 2.2e-06
     - 0.706
     - 3.1e-06
     - yes
   * - ``log_frequencies_ersp``
     - 8.6e-07
     - 5.353
     - 1.6e-07
     - yes
   * - ``no_baseline_ersp``
     - 1.2e-06
     - 37.059
     - 3.2e-08
     - yes
   * - ``trial_baseline_ersp``
     - 1.4e-06
     - 13.046
     - 1.1e-07
     - yes
   * - ``sub_epoch_ersp``
     - 7.3e-07
     - 2.823
     - 2.6e-07
     - yes
   * - ``component_ersp``
     - 1.1e-06
     - 4.905
     - 2.1e-07
     - yes

.. image:: ../_static/parity/pop_newtimef/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_newtimef test case on Windows

How it was made
---------------

- **Date:** 2026-12-19 (UTC).
- **EEGLAB:** commit `7620314bc <https://github.com/sccn/eeglab/commit/7620314bc9d44ae56881d2ab2fcc0485b10bb24f>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `e7558a9a6 <https://github.com/sccn/eegprep/commit/e7558a9a63811e27ce5891bb1055d0c231d548c7>`__ on macOS and Linux, commit `a5e57027f <https://github.com/sccn/eegprep/commit/a5e57027f3abc11a673ebab3138d43dfe6fea2b2>`__ on Windows, each of the default branch, a clean clone on each system.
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

   % wavelet_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [3         0.8], 'baseline',0,'plotphase','off','padratio',1,'winsize',128);
   value = ersp;

   % wavelet_itc
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [3         0.8], 'baseline',0,'plotphase','off','padratio',1,'winsize',128);
   value = abs(itc);

   % fft_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [0], 'baseline',0,'plotphase','off','padratio',1,'winsize',128);
   value = ersp;

   % fft_itc
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [0], 'baseline',0,'plotphase','off','padratio',1,'winsize',128);
   value = abs(itc);

   % log_frequencies_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [3         0.8], 'baseline',0,'freqs',[3 50] ,'nfreqs',40,'freqscale','log');
   value = ersp;

   % no_baseline_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [3         0.8], 'baseline',NaN,'padratio',1,'winsize',128);
   value = ersp;

   % trial_baseline_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-1000  1992], [3         0.8], 'baseline',0,'trialbase','full','padratio',1,'winsize',128);
   value = ersp;

   % sub_epoch_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 1, 1, [-500  1500], [3         0.8], 'baseline',0,'padratio',2);
   value = ersp;

   % component_ersp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [ersp, itc] = pop_newtimef(EEG, 0, 2, [-1000  1992], [3         0.8], 'baseline',0,'plotphase','off','padratio',1,'winsize',128);
   value = ersp;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure; pop_newtimef(EEG, 1, 1, [-1000 1992], [3 0.8], 'topovec', 1, 'elocs', EEG.chanlocs, 'chaninfo', EEG.chaninfo, 'caption', EEG.chanlocs(1).labels, 'baseline', 0, 'plotphase', 'off', 'padratio', 1, 'winsize', 128);

The same calls in EEGPrep:

.. code-block:: python

   # wavelet_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], [3, 0.8], baseline=0, plotphase='off', padratio=1, winsize=128, plot='off')
   value = result.ersp

   # wavelet_itc
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], [3, 0.8], baseline=0, plotphase='off', padratio=1, winsize=128, plot='off')
   value = np.abs(result.itc)

   # fft_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], 0, baseline=0, plotphase='off', padratio=1, winsize=128, plot='off')
   value = result.ersp

   # fft_itc
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], 0, baseline=0, plotphase='off', padratio=1, winsize=128, plot='off')
   value = np.abs(result.itc)

   # log_frequencies_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], [3, 0.8], baseline=0, freqs=[3, 50], nfreqs=40, freqscale='log', plot='off')
   value = result.ersp

   # no_baseline_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], [3, 0.8], baseline=float('nan'), padratio=1, winsize=128, plot='off')
   value = result.ersp

   # trial_baseline_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-1000, 1992], [3, 0.8], baseline=0, trialbase='full', padratio=1, winsize=128, plot='off')
   value = result.ersp

   # sub_epoch_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 1, 1, [-500, 1500], [3, 0.8], baseline=0, padratio=2, plot='off')
   value = result.ersp

   # component_ersp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_newtimef(EEG, 0, 2, [-1000, 1992], [3, 0.8], baseline=0, plotphase='off', padratio=1, winsize=128, plot='off')
   value = result.ersp

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   pop_newtimef(EEG, 1, 1, [-1000, 1992], [3, 0.8], baseline=0, plotphase='off', padratio=1, winsize=128)

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``42f13868f671b822806c4a7fbf7bc6b97a85f00a8dd459a9a58e9bd928bd2bd7``
      * - ``output_eeglab_mac.png``
        - ``7a57666a540c9a3c5f0734755d2e8a326bd93fa4398802a00ae9f014cc940af9``
      * - ``window_eegprep_mac.png``
        - ``09702b338598fc0536262ff2985725f7b504317ca9a0d6592cb68c076862da14``
      * - ``output_eegprep_mac.png``
        - ``7e26263bad19298f04b0c96b25c308e39e395fabcbd747dddd8e0d26a592e924``
      * - ``window_eeglab_linux.png``
        - ``47457675fb9a0daa11993accef21a143d26b608200786c47d075e94596511533``
      * - ``output_eeglab_linux.png``
        - ``bf5a6934cc202b2ab8299b63bad51f4c376903fb420ea1b615f0e295b99adf60``
      * - ``window_eegprep_linux.png``
        - ``66065bd6f098b421f3f77b56c9fa041a629b022d9b758e55381133e95e7f2762``
      * - ``output_eegprep_linux.png``
        - ``2846910e3b9d2389acccb7ca78172b86796febbbf12d822cc20d3db0dd9246e0``
      * - ``window_eeglab_windows.png``
        - ``03fbdad1547a7484f0d2d32240b245a85249ac08134f5ef992a5b766750c0980``
      * - ``output_eeglab_windows.png``
        - ``f53cdc8e14efc01157573b8ec0e49982ca0eb6d5a74963d9f955ba222110875b``
      * - ``window_eegprep_windows.png``
        - ``9665cd2ce10f20f901eab93dd8d5cf3d37668334adb5961ce46bef363d6f2d93``
      * - ``output_eegprep_windows.png``
        - ``e829d1279886f38e325f48de3a43fb806c63be066265f3c016a15af1c613902c``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

- **EEGLAB computes in single precision by default, EEGPrep in double.** The
  nine distances are between 3.2e-08 and 3.1e-06, the size of single precision
  rounding. EEGLAB keeps the data of a dataset in single precision (its option
  ``option_single``, on by default), and its decomposition is then computed in
  single precision. With that option off in EEGLAB, the same test cases were at
  about 1e-14 (measured on December 17, 2026).
- **The test case** ``component_ersp`` **is not at the same distance on the three
  systems**: 1.7e-07 on macOS, 3.3e-07 on Linux and 2.1e-07 on Windows. The eight other
  test cases have the same distance on the three systems. The input of this test case is the
  activity of a component, which both programs compute in single precision when
  the file is loaded. Measured for the ``pop_loadset`` page on the same day:
  after the load, that activity is identical in the two programs on macOS and
  differs by 3.7e-07 on Linux. The likely cause, not measured, is that MATLAB
  and NumPy do not use the same linear algebra library on Linux.
  On Windows the distance is 2.1e-07. There the activity after the load is
  identical in the two programs, as on macOS, so the load alone does not explain
  why the distance is not the one of macOS. The cause was not looked for.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 132 points shorter** and 51 points wider, 1110 ×
  407 points against 1059 × 539. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the three menus do not have the same shape.** EEGLAB draws them with
  rounded corners and a triangle, EEGPrep with square corners and a chevron. They
  are wider in EEGPrep: the third one reads ``Use divisive baseline (DIV)`` in
  full, where EEGLAB cuts it to ``Use divisive baseline (D…``.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones. A checked box is
  drawn smaller in EEGPrep.
- **Linux: the buttons and the menus are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB. The EEGPrep title bar has
  no minimize and no maximize button. The EEGPrep window is 25 pixels wider
  (1114 × 413 against 1089 × 413).
- Linux: in the EEGLAB capture the box of the wavelet cycles has a darker border
  than the other boxes. No box has one in the EEGPrep capture.
- macOS: the title bar of the EEGPrep window is grey. The window was not the
  active one when it was captured.
- **Windows: the EEGPrep window is 83 pixels taller** and 80 pixels wider, 2220 ×
  818 pixels against 2140 × 735, at a display scale of 200 %. Its rows are further
  apart. This is the reverse of macOS: EEGPrep gives a window the same height on
  every system, and on Windows that height is larger than the one of EEGLAB. The
  height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.
- Windows: the three menus are flat with a thin arrow in EEGLAB, and have a border
  and a larger arrow in EEGPrep.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The differences of this window are followed in issue
`#1247 <https://github.com/sccn/eegprep/issues/1247>`__.

**Output**

The figure is the ERSP and the ITC of channel FPz over the 80 epochs of
``eeglab_data_epochs_ica.set``, with the default values of the window.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB: 1111 × 725 points on macOS and 1404 × 902 pixels on Linux.
  EEGPrep opens a smaller, nearly square figure: 720 × 692 points on macOS and
  730 × 693 pixels on Linux.
- **The axes do not have the same tick marks.** Frequencies are labelled every
  5 Hz in EEGLAB and every 10 Hz in EEGPrep. Times are labelled every 200 ms in
  EEGLAB and every 250 ms in EEGPrep. The colour bar of the ITC is labelled every
  0.1 in EEGLAB and every 0.2 in EEGPrep.
- On Linux the colour bar of the ERSP is labelled every 0.5 dB in EEGLAB and
  every 1 dB in EEGPrep. On macOS both are labelled every 1 dB.
- **The two side panels do not have the same axis labels.** On Linux the panel
  of the mean power is labelled 10 and 30 dB in EEGLAB, 20 and 40 dB in EEGPrep.
  The panel of the mean ITC ends at 0.35 in EEGLAB and at 0.3 in EEGPrep.
- **The lines are thinner in EEGPrep**: the traces below and beside the two
  images, and the dashed line at time 0. That line is bright magenta in EEGLAB
  and dark purple in EEGPrep.
- **The outline of the head is thicker in EEGPrep.**
- **The text is larger in EEGPrep** compared with the figure, and the titles of
  the colour bars are not bold.
- **The background is white in EEGPrep** and light blue in EEGLAB.
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1444
  × 1372 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself.
- Windows: the EEGPrep figure is as tall as the desktop of the test machine, 1372
  pixels, which may limit its height.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1247 <https://github.com/sccn/eegprep/issues/1247>`__.
