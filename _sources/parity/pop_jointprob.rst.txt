:html_theme.sidebar_secondary.remove: true

pop_jointprob
=============

``pop_jointprob`` marks or rejects the epochs whose values are improbable, in one
channel or over all the channels (menu **Tools > Reject data epochs > Reject by
probability**). This page compares its window, the ERP after the marked epochs are
rejected, and the rejection flags, the probability measure and the data
themselves, in EEGLAB and in EEGPrep. How a comparison is made and what its bound
means is explained in :doc:`index`.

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
     - **4 of 9 test cases fail**, on macOS, on Linux and on Windows: the
       probability measure is not the same in the two programs. The 5 others,
       which compare the rejection flags and the data after the rejection, are
       identical to EEGLAB, bit for bit.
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
     - .. image:: ../_static/parity/pop_jointprob/window_eeglab_mac.png
          :width: 95.1%
          :alt: pop_jointprob window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_jointprob/window_eegprep_mac.png
          :width: 96.5%
          :alt: pop_jointprob window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_jointprob/window_eeglab_linux.png
          :width: 98.7%
          :alt: pop_jointprob window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_jointprob/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_jointprob window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_jointprob/window_eeglab_windows.png
          :width: 93.9%
          :alt: pop_jointprob window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_jointprob/window_eegprep_windows.png
          :width: 94.8%
          :alt: pop_jointprob window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_jointprob/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_jointprob output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_jointprob/output_eegprep_mac.png
          :width: 57.0%
          :alt: pop_jointprob output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_jointprob/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_jointprob output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_jointprob/output_eegprep_linux.png
          :width: 57.7%
          :alt: pop_jointprob output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_jointprob/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_jointprob output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_jointprob/output_eegprep_windows.png
          :width: 57.1%
          :alt: pop_jointprob output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the rejection flags of the epochs after the call (EEG.reject.rejjp, one 0 or 1 per epoch), the joint probability measure in standard deviations where the name of the test case says so (EEG.stats.jpE or EEG.stats.icajpE, one value per channel or component and epoch, and EEG.stats.jp, one value per epoch), and the data of the dataset (EEG.data) in the test cases that reject the marked epochs: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 2.0e-01, bound 1.0e-05: **fails for 4 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``all_channels_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_3_std_single_channel_measure``
     - 3.0e-03
     - 6.024
     - 5.1e-04
     - **no**
   * - ``all_channels_3_std_all_channel_measure``
     - 4.1e-04
     - 3.459
     - 1.2e-04
     - **no**
   * - ``ten_channels_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_3_std_all_channel_measure``
     - 6.9e-01
     - 3.459
     - 2.0e-01
     - **no**
   * - ``single_channel_5_all_channel_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_5_std_single_component_measure``
     - 4.8e-03
     - 5.282
     - 9.1e-04
     - **no**
   * - ``reject_all_channels_3_std``
     - 0
     - 370.774
     - identical
     - yes
   * - ``reject_components_5_std``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_jointprob/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_jointprob test case on macOS

Linux
~~~~~

Largest distance 2.0e-01, bound 1.0e-05: **fails for 4 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``all_channels_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_3_std_single_channel_measure``
     - 3.0e-03
     - 6.024
     - 5.1e-04
     - **no**
   * - ``all_channels_3_std_all_channel_measure``
     - 4.1e-04
     - 3.459
     - 1.2e-04
     - **no**
   * - ``ten_channels_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_3_std_all_channel_measure``
     - 6.9e-01
     - 3.459
     - 2.0e-01
     - **no**
   * - ``single_channel_5_all_channel_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_5_std_single_component_measure``
     - 4.8e-03
     - 5.282
     - 9.1e-04
     - **no**
   * - ``reject_all_channels_3_std``
     - 0
     - 370.774
     - identical
     - yes
   * - ``reject_components_5_std``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_jointprob/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_jointprob test case on Linux

Windows
~~~~~~~

Largest distance 2.0e-01, bound 1.0e-05: **fails for 4 of 9 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``all_channels_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``all_channels_3_std_single_channel_measure``
     - 3.0e-03
     - 6.024
     - 5.1e-04
     - **no**
   * - ``all_channels_3_std_all_channel_measure``
     - 4.1e-04
     - 3.459
     - 1.2e-04
     - **no**
   * - ``ten_channels_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``ten_channels_3_std_all_channel_measure``
     - 6.9e-01
     - 3.459
     - 2.0e-01
     - **no**
   * - ``single_channel_5_all_channel_3_std``
     - 0
     - 1.000
     - identical
     - yes
   * - ``components_5_std_single_component_measure``
     - 7.2e-03
     - 5.282
     - 1.4e-03
     - **no**
   * - ``reject_all_channels_3_std``
     - 0
     - 370.774
     - identical
     - yes
   * - ``reject_components_5_std``
     - 0
     - 529.736
     - identical
     - yes

.. image:: ../_static/parity/pop_jointprob/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_jointprob test case on Windows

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

   % all_channels_3_std
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:32, 3, 3, 0, 0);
   value = EEG.reject.rejjp(:)';

   % all_channels_3_std_single_channel_measure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:32, 3, 3, 0, 0);
   value = EEG.stats.jpE;

   % all_channels_3_std_all_channel_measure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:32, 3, 3, 0, 0);
   value = EEG.stats.jp(:)';

   % ten_channels_3_std
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:10, 3, 3, 0, 0);
   value = EEG.reject.rejjp(:)';

   % ten_channels_3_std_all_channel_measure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:10, 3, 3, 0, 0);
   value = EEG.stats.jp(:)';

   % single_channel_5_all_channel_3_std
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:32, 5, 3, 0, 0);
   value = EEG.reject.rejjp(:)';

   % components_5_std_single_component_measure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 0, 1:32, 5, 5, 0, 0);
   value = EEG.stats.icajpE;

   % reject_all_channels_3_std
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:32, 3, 3, 0, 1);
   value = EEG.data;

   % reject_components_5_std
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 0, 1:32, 5, 5, 0, 1);
   value = EEG.data;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   [EEG, locthresh, globthresh, nrej] = pop_jointprob(EEG, 1, 1:32, 3, 3, 0, 1);
   figure; pop_timtopo(EEG, [EEG.xmin EEG.xmax]*1000, NaN, 'ERP data and scalp maps');

The same calls in EEGPrep:

.. code-block:: python

   # all_channels_3_std
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 33)), 3, 3, 0, 0)
   value = np.ravel(EEG['reject']['rejjp'])

   # all_channels_3_std_single_channel_measure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 33)), 3, 3, 0, 0)
   value = EEG['stats']['jpE']

   # all_channels_3_std_all_channel_measure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 33)), 3, 3, 0, 0)
   value = np.ravel(EEG['stats']['jp'])

   # ten_channels_3_std
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 11)), 3, 3, 0, 0)
   value = np.ravel(EEG['reject']['rejjp'])

   # ten_channels_3_std_all_channel_measure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 11)), 3, 3, 0, 0)
   value = np.ravel(EEG['stats']['jp'])

   # single_channel_5_all_channel_3_std
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 33)), 5, 3, 0, 0)
   value = np.ravel(EEG['reject']['rejjp'])

   # components_5_std_single_component_measure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 0, list(range(1, 33)), 5, 5, 0, 0)
   value = EEG['stats']['icajpE']

   # reject_all_channels_3_std
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 33)), 3, 3, 0, 1)
   value = EEG['data']

   # reject_components_5_std
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 0, list(range(1, 33)), 5, 5, 0, 1)
   value = EEG['data']

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG, locthresh, globthresh, nrej = pop_jointprob(EEG, 1, list(range(1, 33)), 3, 3, 0, 1)
   figure = pop_timtopo(EEG, [EEG['xmin'] * 1000, EEG['xmax'] * 1000], float('nan'), 'ERP data and scalp maps')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``4bfcf621be2d1fc5f607eb351e93d0334e5fae2dc3cfdf77081e8300b3a3b175``
      * - ``output_eeglab_mac.png``
        - ``cc4f2c81c38a13f5718a069a929754a1e4ba60aad6d7dac73523478d3aee6556``
      * - ``window_eegprep_mac.png``
        - ``aa4b46a39169a3695c95a448de407202d86fb1e79361b264c25124d15e5592f3``
      * - ``output_eegprep_mac.png``
        - ``c39476d517b4085de3646910b2fa7b9ea61ab4212bc8437dc005cf17ba9a4e00``
      * - ``window_eeglab_linux.png``
        - ``9fd752baceb8ddfe9736e6f5d29e8a180f74c3513d1b95951fe928f8ee7b4a8b``
      * - ``output_eeglab_linux.png``
        - ``eab54f7850405020260d23728320e7dc85eefa95e833722f3cf6a1168f88b4dc``
      * - ``window_eegprep_linux.png``
        - ``d410c3dff03f524956d3c5b078380b774bec080f59c70356ba8fe56b3ef7b1f0``
      * - ``output_eegprep_linux.png``
        - ``eee397976f03b5b9af78aa3932d46e96c00a42060353ac1bfffd750559a842c5``
      * - ``window_eeglab_windows.png``
        - ``ba9846f5b422481a36036a7dcb6a92cebb8fe3d2638612ffe148c3adf6e08970``
      * - ``output_eeglab_windows.png``
        - ``6cb4a7ef6fecb5206baa417f10a3e9e4ecdcf6372b8c565037cafd7d5f01e388``
      * - ``window_eegprep_windows.png``
        - ``e1608eb489e4f3aea7b5a0895f6e1e54e1f80c47a47c39e2dc7c7e735c2998c2``
      * - ``output_eegprep_windows.png``
        - ``281abec7825490df5a9d6ce874c4c5193679edad1f32052e0ed2750500e236cd``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-05. The same epochs are marked in the two programs in
every test case: 12 of the 80 epochs with the 32 channels at 3 standard
deviations, 9 with channels 1 to 10, and 5 with a single-channel limit of 5. The
data after the rejection are identical too: 68 epochs are left with the channels
and 78 with the components. The four test cases that compare the measure itself
fail on the three systems. Their distances are the same on macOS and on Linux, and
one of them is larger on Windows.

- ``all_channels_3_std_single_channel_measure`` (5.1e-04),
  ``all_channels_3_std_all_channel_measure`` (1.2e-04) and
  ``components_5_std_single_component_measure`` (9.1e-04) **fail: the probability
  measure differs in the fourth digit.** To estimate how probable a value is, both
  programs sort the values into 1000 bins. EEGLAB does it on the single precision
  data with single precision arithmetic (``realproba.m``, line 63). EEGPrep
  converts the data to double precision first (``_realproba`` in
  ``functions/popfunc/_rejection.py``), so some values fall in a neighbouring
  bin. When the binning is done in single precision in Python, the values of
  EEGLAB are found again to 1e-13. The largest difference is 0.005 standard
  deviation, and no flag changes in these test cases.
- **Windows: the test case of the components is at 1.4e-03**, against 9.1e-04 on
  macOS and on Linux. The values of EEGPrep are the same on the three systems.
  Those of EEGLAB on Windows differ from those of EEGLAB on macOS by up to 0.007,
  for 24 of the 32 components. EEGLAB computes the component activations as a
  matrix product in single precision. Its last digit can change with the MATLAB
  release and the processor, and the binning turns such a change into another
  bin. This cause is read in the code, not measured. The two test cases of the
  channels have the same values on the three systems.
- ``ten_channels_3_std_all_channel_measure`` **fails at 0.20: the all-channel
  measure is not computed from the same channels.** With a subset of channels,
  here 1 to 10, EEGLAB still computes the all-channel measure ``EEG.stats.jp``
  from the 32 channels (``pop_jointprob.m``, lines 205 to 207: ``tmpdata2`` is
  built from the whole ``tmpdata``). EEGPrep computes it from the selected
  channels only (``jointprob_marks`` in ``_rejection.py``, ``data[selected]``).
  The values of EEGLAB are those of the test case with all the channels. Epoch
  16 is over the all-channel limit in EEGLAB and no epoch is in EEGPrep. The
  flags still agree, because epoch 16 is also marked by a single channel.
- Not covered by a test case: with a subset of channels, ``EEG.stats.jpE`` has one
  row per channel of the dataset in EEGLAB (32 × 80) and one row per selected
  channel in EEGPrep (10 × 80).

The failing test cases are followed in issue
`#1266 <https://github.com/sccn/eegprep/issues/1266>`__.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 96 points shorter** and 12 points wider, 821 ×
  301 points against 809 × 397. Its rows are closer together, its edit boxes are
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
- macOS: the title bar of the EEGPrep window is grey because the window was not
  the active one when it was captured. This is the state of the desktop, not a
  difference between the two programs (see :doc:`index`).
- **Linux: the buttons and the menu are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB.
- **Linux: the EEGPrep title bar has no minimize and no maximize button.** The
  EEGLAB title bar has four buttons: an upward arrow, minimize, maximize and
  close. The EEGPrep title bar has two: the upward arrow and close. The icon at
  its left end is the MATLAB logo in EEGLAB and an empty window in EEGPrep.
- **Linux: the EEGPrep window is 11 pixels wider** (851 × 307 against 840 × 307).
  The edit boxes and the buttons are at the same height in both windows, and the
  text of the labels sits 2 pixels lower in EEGPrep.
- **Linux: the checked box is drawn smaller in EEGPrep**, 13 pixels against 14,
  and its check mark is dark blue and thinner. It is black in EEGLAB. The empty
  box is 15 pixels wide against 14.
- **Windows: the EEGPrep window is 59 pixels taller** and 16 pixels wider, 1614 ×
  606 pixels against 1598 × 547, at a display scale of 200 %. Its rows are further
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

The figure is the ERP of the 68 epochs of ``eeglab_data_epochs_ica.set`` that are
left when the 12 epochs marked at 3 standard deviations in the 32 channels are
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
  EEGLAB, and the latency above the map (``414``) is bold in EEGPrep and regular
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
