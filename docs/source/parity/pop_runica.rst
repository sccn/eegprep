:html_theme.sidebar_secondary.remove: true

pop_runica
==========

``pop_runica`` runs an ICA decomposition of a dataset (menu **Tools > Decompose
data by ICA**). This page compares its window, the scalp maps of the components it
finds, and the unmixing matrix it returns, in EEGLAB and in EEGPrep. How a
comparison is made and what its bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, controls, order and default values on macOS and Linux. The
       list of algorithms and the size of the window on macOS differ.
   * - Output
     - The 32 scalp maps show the same components with the same polarity. Since
       pull request `#1321 <https://github.com/sccn/eegprep/pull/1321>`__ the
       page has the same size, background, bold titles and colour bar as in
       EEGLAB. The maps are slightly larger in EEGPrep.
   * - Numbers
     - 6 of 7 test cases are within the bound on macOS and on Linux. **1 fails:**
       with a PCA reduction, some components have the opposite sign.
   * - Windows
     - Not captured yet. On December 18, 2026 the capture was rejected: the EEGLAB
       figure with the 32 component maps did not fit on the desktop of the Windows
       test machine, and most of it was off the screen.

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
     - .. image:: ../_static/parity/pop_runica/window_eeglab_mac.png
          :width: 95.2%
          :alt: pop_runica window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_runica/window_eegprep_mac.png
          :width: 96.8%
          :alt: pop_runica window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_runica/window_eeglab_linux.png
          :width: 99.9%
          :alt: pop_runica window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_runica/window_eegprep_linux.png
          :width: 100.0%
          :alt: pop_runica window in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. On December 18, 2026 the EEGLAB figure did not fit on the desktop of the Windows machine.
     - No capture yet. On December 18, 2026 the EEGLAB figure did not fit on the desktop of the Windows machine.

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
     - .. image:: ../_static/parity/pop_runica/output_eeglab_mac.png
          :width: 98.9%
          :alt: pop_runica output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_runica/output_eegprep_mac.png
          :width: 98.9%
          :alt: pop_runica output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_runica/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_runica output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_runica/output_eegprep_linux.png
          :width: 100.0%
          :alt: pop_runica output in EEGPrep (Python) on Linux
   * - Windows
     - No capture yet. On December 18, 2026 the EEGLAB figure did not fit on the desktop of the Windows machine.
     - No capture yet. On December 18, 2026 the EEGLAB figure did not fit on the desktop of the Windows machine.

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the unmixing matrix, icaweights * icasphere: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 9.0e-01, bound 1.0e-03: **fails for 1 of 7 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``extended_infomax``
     - 2.8e-12
     - 0.659
     - 4.3e-12
     - yes
   * - ``extended_infomax_pca_16``
     - 3.7e-01
     - 0.410
     - 9.0e-01
     - **no**
   * - ``infomax``
     - 6.1e-13
     - 0.828
     - 7.4e-13
     - yes
   * - ``extended_infomax_16_chan``
     - 3.4e-15
     - 0.938
     - 3.7e-15
     - yes
   * - ``extended_infomax_epochs``
     - 8.1e-12
     - 0.825
     - 9.9e-12
     - yes
   * - ``sobi``
     - 5.1e-14
     - 0.665
     - 7.7e-14
     - yes
   * - ``jader``
     - 1.7e-04
     - 0.894
     - 1.9e-04
     - yes

.. image:: ../_static/parity/pop_runica/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_runica test case on macOS

Linux
~~~~~

Largest distance 9.0e-01, bound 1.0e-03: **fails for 1 of 7 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``extended_infomax``
     - 3.2e-13
     - 0.659
     - 4.8e-13
     - yes
   * - ``extended_infomax_pca_16``
     - 3.7e-01
     - 0.410
     - 9.0e-01
     - **no**
   * - ``infomax``
     - 6.6e-14
     - 0.828
     - 8.0e-14
     - yes
   * - ``extended_infomax_16_chan``
     - 3.8e-15
     - 0.938
     - 4.1e-15
     - yes
   * - ``extended_infomax_epochs``
     - 7.2e-13
     - 0.825
     - 8.7e-13
     - yes
   * - ``sobi``
     - 7.9e-14
     - 0.665
     - 1.2e-13
     - yes
   * - ``jader``
     - 1.7e-04
     - 0.894
     - 2.0e-04
     - yes

.. image:: ../_static/parity/pop_runica/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_runica test case on Linux

Windows
~~~~~~~

No numbers yet. On December 18, 2026 the EEGLAB figure did not fit on the desktop of the Windows machine, and the run was rejected.

How it was made
---------------

- **Date:** 2026-12-21 (UTC).
- **EEGLAB:** commit `ffa89b8fd <https://github.com/sccn/eeglab/commit/ffa89b8fd2142415178d314b5ac402f37ceb58bf>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `d4470ab45 <https://github.com/sccn/eegprep/commit/d4470ab450d7fb44da2c3b97d20f4e979947aeee>`__ of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data.set`` and ``sample_data/eeglab_data_epochs_ica.set`` of that EEGLAB commit, with their ``.fdt`` files. Their SHA-256 digests are the same on every system.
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

   % extended_infomax
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','runica','extended',1,'interrupt','off','pythoncompat','on');

   % extended_infomax_pca_16
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','runica','extended',1,'pca',16,'interrupt','off','pythoncompat','on');

   % infomax
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','runica','extended',0,'interrupt','off','pythoncompat','on');

   % extended_infomax_16_chan
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','runica','extended',1,'chanind',[1:16] ,'interrupt','off','pythoncompat','on');

   % extended_infomax_epochs
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','runica','extended',1,'interrupt','off','pythoncompat','on');

   % sobi
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','sobi');

   % jader
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_runica(EEG, 'icatype','jader');

   % output figure, drawn from the first test case
   pop_topoplot(EEG, 0, 1:32, EEG.setname, [6 6], 0, 'electrodes', 'on');

The same calls in EEGPrep:

.. code-block:: python

   # extended_infomax
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_runica(EEG, icatype='runica', extended=1, interrupt='off')

   # extended_infomax_pca_16
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_runica(EEG, icatype='runica', extended=1, pca=16, interrupt='off')

   # infomax
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_runica(EEG, icatype='runica', extended=0, interrupt='off')

   # extended_infomax_16_chan
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_runica(EEG, icatype='runica', extended=1, chanind=[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16], interrupt='off')

   # extended_infomax_epochs
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   EEG = pop_runica(EEG, icatype='runica', extended=1, interrupt='off')

   # sobi
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_runica(EEG, icatype='sobi')

   # jader
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_runica(EEG, icatype='jader')

   # output figure, drawn from the first test case
   pop_topoplot(EEG, 0, list(range(1, 33)), EEG['setname'], [6, 6], 0, electrodes='on')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``ad76c55c455b6a6642c9c7f0aa37455e2c3aef7cd4d2862e714a7c9f02b9d107``
      * - ``output_eeglab_mac.png``
        - ``13a16656948dbe6c64ae8430d24c13f9e200ae54bdf60b03abe18754d3e57b42``
      * - ``window_eegprep_mac.png``
        - ``70f851ed2ea13bf654414f2b754e1ba81faed48f1c28ec96d1890127aa458137``
      * - ``output_eegprep_mac.png``
        - ``c74a21f833229ad2ae247e39aa1059d1b84a15d767728267acd443ca7a6ea049``
      * - ``window_eeglab_linux.png``
        - ``2ccef8aa6b4615384678486096d90381ce238d1c28c0739b94d2d67c44e7fd23``
      * - ``output_eeglab_linux.png``
        - ``b7da78e6c1ebb1b490ce8d6b85d6d895aa21dd59d50e589154423b16177294d2``
      * - ``window_eegprep_linux.png``
        - ``38f382dac5421e70bbcd9fb67b4e0e1ff6306c18568e243da56f0d3ccb8ece01``
      * - ``output_eegprep_linux.png``
        - ``9a39f8a47da70966552ba70f755aae6959efc267679e197f01f0f2e48d58bf94``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

- **Fails: with a PCA reduction, some components have the opposite sign.** In
  the test case ``extended_infomax_pca_16`` (option ``'pca', 16``) the two
  programs find the same 16 components, but EEGPrep returns 4 of them (Linux) or
  3 of them (macOS) with the opposite sign. Once the signs are aligned, the
  distance is 2.7e-14 on Linux and 6.1e-14 on macOS (open marks in the figures).
  The cause is the PCA step: the principal axes come from an eigenvalue
  decomposition, the sign of an eigenvector is arbitrary, and SciPy and MATLAB
  do not choose the same one. EEGLAB returns the same signs on macOS and Linux.
  EEGPrep does not. The sign of an ICA component carries no information by
  itself, because the scalp map and the activity change sign together, but
  scripts that compare components across runs or systems see the change.
  Issue `#1214 <https://github.com/sccn/eegprep/issues/1214>`__.
- **Jade is much further from EEGLAB than the other algorithms, and still within
  the bound.** Its distance is 2.0e-04, against 1.0e-11 or less for Infomax and
  SOBI. No issue: it passes.
- EEGLAB is called with ``'pythoncompat', 'on'`` for the Infomax cases, so that
  it draws the same random numbers as EEGPrep. Without that option EEGLAB draws
  other random numbers, and the two results cannot be compared number by number.
  This difference is intended.

**Window**

- **The list of algorithms is not the same.** EEGPrep lists AMICA and the two
  Picard entries after the two Infomax entries, because it ships them. EEGLAB
  lists them only when their plugins are installed, and a new clone of EEGLAB has
  neither. This difference is intended.
- **macOS: the EEGPrep window is shorter**, 838 × 275 points against 824 × 362,
  and its list shows three full rows against four. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended. On Linux
  both windows have the same size within one pixel (866 × 281 against 865 × 281).
- **Linux: the selected row is blue in EEGPrep and grey in EEGLAB**, the buttons
  are grey against light blue, and the EEGLAB list has a horizontal scroll bar
  that EEGPrep does not show. The EEGPrep title bar has no maximize button.
- **macOS: the EEGPrep list has a white background** against light blue in
  EEGLAB, and its check box is smaller.

The window differences are followed in issue
`#1213 <https://github.com/sccn/eegprep/issues/1213>`__.

**Output**

The figure is drawn by ``pop_topoplot``. Pull request
`#1321 <https://github.com/sccn/eegprep/pull/1321>`__ (issue
`#1215 <https://github.com/sccn/eegprep/issues/1215>`__) gave it the size,
spacing, light blue background, bold titles and small colour bar of EEGLAB.

- **The maps are slightly larger in EEGPrep**, about 70 points across against
  62 on macOS, and 70 pixels against 62 on Linux, and the grid starts a little
  lower.
- **The head outline is thicker in EEGPrep**, 2.5 points against 2 in EEGLAB
  (about 3.5 to 4 pixels wide on Linux against 2.5 in EEGLAB), for the head
  ring, the nose and the ears. The electrode markers now have the same size as
  in EEGLAB (about 3.5 to 4 points across).
- **The labels of the colour bar touch the bar in EEGPrep.** EEGLAB leaves a
  small gap between the bar and its ``+``, ``0`` and ``-`` marks.
- **The EEGPrep figure is a little taller,** 900 × 972 points against 900 × 956 on
  macOS, and 910 × 973 pixels against 910 × 962 on Linux, because the Matplotlib
  toolbar is taller than the MATLAB toolstrip. The area of the maps is the same.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar, and the fonts differ. This difference is intended.

The figure differences are followed in issue
`#1338 <https://github.com/sccn/eegprep/issues/1338>`__.
