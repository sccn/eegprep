:html_theme.sidebar_secondary.remove: true

pop_erpimage
============

``pop_erpimage`` draws the ERP image of one channel or component: each epoch is
one row of a colour image, the rows are smoothed and can be sorted, and the ERP
is drawn below (menu **Plot > Channel ERP image**). This page compares its
window, its figure, and the computed image, ERP and sorting values, in EEGLAB and
in EEGPrep. How a comparison is made and what its bound means is explained in
:doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows. The size
       of the window and the colour of the text differ.
   * - Output
     - The ERP image and the ERP show the same data. The shape of the figure and
       its background differ.
   * - Numbers
     - The 9 test cases are within the bound, on macOS, on Linux and on Windows. One is
       identical. The largest distance is 2.1e-07: EEGLAB computes in single
       precision by default.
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
     - .. image:: ../_static/parity/pop_erpimage/window_eeglab_mac.png
          :width: 95.0%
          :alt: pop_erpimage window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_erpimage/window_eegprep_mac.png
          :width: 97.8%
          :alt: pop_erpimage window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_erpimage/window_eeglab_linux.png
          :width: 100.0%
          :alt: pop_erpimage window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_erpimage/window_eegprep_linux.png
          :width: 99.6%
          :alt: pop_erpimage window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_erpimage/window_eeglab_windows.png
          :width: 92.4%
          :alt: pop_erpimage window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_erpimage/window_eegprep_windows.png
          :width: 99.9%
          :alt: pop_erpimage window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_erpimage/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_erpimage output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_erpimage/output_eegprep_mac.png
          :width: 53.4%
          :alt: pop_erpimage output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_erpimage/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_erpimage output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_erpimage/output_eegprep_linux.png
          :width: 54.1%
          :alt: pop_erpimage output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_erpimage/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_erpimage output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_erpimage/output_eegprep_windows.png
          :width: 53.6%
          :alt: pop_erpimage output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the ERP image (outdata), ERP (erp) or sorting variable (outvar) of the test case: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 1.6e-07, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``default_image``
     - 8.8e-06
     - 55.092
     - 1.6e-07
     - yes
   * - ``default_erp``
     - 2.1e-06
     - 20.451
     - 1.0e-07
     - yes
   * - ``no_smoothing_image``
     - 0
     - 529.736
     - identical
     - yes
   * - ``smooth_20_decimate_4``
     - 6.6e-06
     - 42.272
     - 1.6e-07
     - yes
   * - ``sorted_by_rt_image``
     - 7.8e-06
     - 65.291
     - 1.2e-07
     - yes
   * - ``sorted_by_rt_latencies``
     - 1.7e-13
     - 582.366
     - 2.9e-16
     - yes
   * - ``aligned_to_rt_image``
     - 2.1e-14
     - 59.092
     - 3.6e-16
     - yes
   * - ``phase_sorted_image``
     - 8.4e-06
     - 58.339
     - 1.4e-07
     - yes
   * - ``component_image``
     - 1.4e-06
     - 9.959
     - 1.4e-07
     - yes

.. image:: ../_static/parity/pop_erpimage/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_erpimage test case on macOS

Linux
~~~~~

Largest distance 2.1e-07, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``default_image``
     - 8.8e-06
     - 55.092
     - 1.6e-07
     - yes
   * - ``default_erp``
     - 2.1e-06
     - 20.451
     - 1.0e-07
     - yes
   * - ``no_smoothing_image``
     - 0
     - 529.736
     - identical
     - yes
   * - ``smooth_20_decimate_4``
     - 6.6e-06
     - 42.272
     - 1.6e-07
     - yes
   * - ``sorted_by_rt_image``
     - 7.8e-06
     - 65.291
     - 1.2e-07
     - yes
   * - ``sorted_by_rt_latencies``
     - 1.7e-13
     - 582.366
     - 2.9e-16
     - yes
   * - ``aligned_to_rt_image``
     - 2.1e-14
     - 59.092
     - 3.6e-16
     - yes
   * - ``phase_sorted_image``
     - 8.4e-06
     - 58.339
     - 1.4e-07
     - yes
   * - ``component_image``
     - 2.1e-06
     - 9.959
     - 2.1e-07
     - yes

.. image:: ../_static/parity/pop_erpimage/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_erpimage test case on Linux

Windows
~~~~~~~

Largest distance 1.6e-07, bound 1.0e-05: **passes**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``default_image``
     - 8.8e-06
     - 55.092
     - 1.6e-07
     - yes
   * - ``default_erp``
     - 2.1e-06
     - 20.451
     - 1.0e-07
     - yes
   * - ``no_smoothing_image``
     - 0
     - 529.736
     - identical
     - yes
   * - ``smooth_20_decimate_4``
     - 6.6e-06
     - 42.272
     - 1.6e-07
     - yes
   * - ``sorted_by_rt_image``
     - 7.8e-06
     - 65.291
     - 1.2e-07
     - yes
   * - ``sorted_by_rt_latencies``
     - 1.7e-13
     - 582.366
     - 2.9e-16
     - yes
   * - ``aligned_to_rt_image``
     - 2.1e-14
     - 59.092
     - 3.6e-16
     - yes
   * - ``phase_sorted_image``
     - 8.4e-06
     - 58.339
     - 1.4e-07
     - yes
   * - ``component_image``
     - 1.2e-06
     - 9.959
     - 1.2e-07
     - yes

.. image:: ../_static/parity/pop_erpimage/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_erpimage test case on Windows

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

   % default_image
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {}, [], '', 'yerplabel','\muV','erp','on','cbar','on');
   value = outdata;

   % default_erp
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {}, [], '', 'yerplabel','\muV','erp','on','cbar','on');
   value = erp;

   % no_smoothing_image
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 1, 1, {}, [], '', 'yerplabel','\muV','erp','on','cbar','on');
   value = outdata;

   % smooth_20_decimate_4
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 20, 4, {}, [], '', 'yerplabel','\muV','erp','on','cbar','on');
   value = outdata;

   % sorted_by_rt_image
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {'rt'}, [], 'latency', 'yerplabel','\muV','erp','on','cbar','on');
   value = outdata;

   % sorted_by_rt_latencies
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {'rt'}, [], 'latency', 'yerplabel','\muV','erp','on','cbar','on');
   value = outvar;

   % aligned_to_rt_image
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {'rt'}, [], 'latency', 'yerplabel','\muV','erp','on','cbar','on','align',Inf);
   value = outdata;

   % phase_sorted_image
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {}, [], '', 'yerplabel','\muV','erp','on','cbar','on','phasesort',[0 0 10] );
   value = outdata;

   % component_image
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure('Visible', 'off'); [outdata, outvar, outtrials, limits, axhndls, erp] = pop_erpimage(EEG, 0, 2, [], 'Comp. 2', 10, 1, {}, [], '', 'yerplabel','\muV','erp','on','cbar','on');
   value = outdata;

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data_epochs_ica.set', 'filepath', fixtures);
   figure; pop_erpimage(EEG, 1, 1, [], 'FPz', 10, 1, {}, [], '', 'yerplabel', '\muV', 'erp', 'on', 'cbar', 'on', 'topo', {1 EEG.chanlocs EEG.chaninfo});

The same calls in EEGPrep:

.. code-block:: python

   # default_image
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, None, None, '', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.outdata

   # default_erp
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, None, None, '', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.erp

   # no_smoothing_image
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 1, 1, None, None, '', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.outdata

   # smooth_20_decimate_4
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 20, 4, None, None, '', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.outdata

   # sorted_by_rt_image
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, ['rt'], None, 'latency', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.outdata

   # sorted_by_rt_latencies
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, ['rt'], None, 'latency', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.outvar

   # aligned_to_rt_image
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, ['rt'], None, 'latency', yerplabel='\\muV', erp='on', cbar='on', align=float('inf'), plot='off')
   value = result.outdata

   # phase_sorted_image
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, None, None, '', yerplabel='\\muV', erp='on', cbar='on', phasesort=[0, 0, 10], plot='off')
   value = result.outdata

   # component_image
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   result = pop_erpimage(EEG, 0, 2, None, 'Comp. 2', 10, 1, None, None, '', yerplabel='\\muV', erp='on', cbar='on', plot='off')
   value = result.outdata

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data_epochs_ica.set')
   pop_erpimage(EEG, 1, 1, None, 'FPz', 10, 1, None, None, '', yerplabel='\\muV', erp='on', cbar='on')

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``ac245c258f9c790704fcd8630b080098a4bbd8f8a83b9f751eb965a37370c52b``
      * - ``output_eeglab_mac.png``
        - ``0cb9e8477a978f2373889009ac9c4620c1de5534d778f397ca9a3b8cd7dd16f8``
      * - ``window_eegprep_mac.png``
        - ``1451bc02081e3c25b38449a06a1292653ef83d0d3ef073ebdad56edd77defbbb``
      * - ``output_eegprep_mac.png``
        - ``797695de9bdb3075e6c556030030a4a8770fb13ca56990160bdb16ad589cd73a``
      * - ``window_eeglab_linux.png``
        - ``8abcc988635fe47223327ce2d617f6e9c764657ef1ba7c4c7a80fc20c2d4a393``
      * - ``output_eeglab_linux.png``
        - ``54da464ace06559bbd7922f13797fd3577e989db2e00eae7e3f4200822e60777``
      * - ``window_eegprep_linux.png``
        - ``9d662fa00f5d48efcdc823ec8bebee8f901e5b0b83e90b15c077908bfdde9a42``
      * - ``output_eegprep_linux.png``
        - ``4a313541de2a5112e2dedb2af980c873aeec903f78966cc23b6e04ed866b778b``
      * - ``window_eeglab_windows.png``
        - ``b7395b374711300f6f09a05a01a39c5b7c4c9e23fcf7e2bda57553f47603823a``
      * - ``output_eeglab_windows.png``
        - ``69edc2e319e4df06773e5c0b41888c2792876614150d4dce8d2353a2d782b6c4``
      * - ``window_eegprep_windows.png``
        - ``7214b16bad3b8b2e6066abc23765bb631f62316ae39c0a7d8ab94dfdb7fa496d``
      * - ``output_eegprep_windows.png``
        - ``367ff847aeeebef43bf5d190cd55c7490d6720ae5832398e51eab2098b643b26``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

- **EEGLAB smooths the image in single precision by default, EEGPrep in
  double.** Six test cases are at distances between 1.0e-07 and 2.1e-07: at most
  8.8e-06 µV, for values up to 65 µV. EEGLAB keeps the data of a dataset in
  single precision (its option ``option_single``, on by default). On the same
  data converted to double precision, EEGLAB gives the image of EEGPrep within
  2.6e-16 (test case ``default_image``, measured on December 17, 2026).
- ``no_smoothing_image`` is identical in the two programs: without smoothing no
  average is computed.
- ``sorted_by_rt_latencies`` (2.9e-16) and ``aligned_to_rt_image`` (3.6e-16) are
  at the rounding of double precision numbers.
- **The test case** ``component_image`` **is not at the same distance on the three
  systems**: 1.4e-07 on macOS, 2.1e-07 on Linux and 1.2e-07 on Windows. The eight other
  test cases have the same distance on the three systems. The input of this test case is the
  activity of a component, which both programs compute in single precision when
  the file is loaded. Measured for the ``pop_loadset`` page on the same day:
  after the load, that activity is identical in the two programs on macOS and
  differs by 3.7e-07 on Linux. The likely cause, not measured, is that MATLAB
  and NumPy do not use the same linear algebra library on Linux.
  On Windows the distance is 1.2e-07. There the activity after the load is
  identical in the two programs, as on macOS, so the load alone does not explain
  why the distance is not the one of macOS. The cause was not looked for.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 216 points shorter** and 32 points wider, 1145 ×
  646 points against 1113 × 862. Its rows are closer together and its edit boxes
  are 22 points high against 30. EEGPrep gives a window the same height on every
  system, the one EEGLAB gives it on Linux, while EEGLAB makes its own windows 1.5
  times taller on macOS. This difference is intended and was decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones. A checked box is
  drawn smaller in EEGPrep.
- **Linux: the buttons are grey with square corners in EEGPrep**, light blue with
  rounded corners in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button. The EEGPrep window is 5 pixels narrower (1166 × 652 against
  1171 × 652).
- macOS: the title bar of the EEGPrep window is grey. The window was not the
  active one when it was captured.
- **Windows: the EEGPrep window is 136 pixels taller** and 176 pixels wider, 2340
  × 1296 pixels against 2164 × 1160, at a display scale of 200 %. Its rows are
  further apart. This is the reverse of macOS: EEGPrep gives a window the same
  height on every system, and on Windows that height is larger than the one of
  EEGLAB. The height on Windows is followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons are grey with a dark border in EEGPrep**, nearly white
  with a thin border in EEGLAB. The EEGPrep title bar has no minimize and no
  maximize button.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The differences of this window are followed in issue
`#1248 <https://github.com/sccn/eegprep/issues/1248>`__.

**Output**

The figure is the ERP image of channel FPz over the 80 epochs of
``eeglab_data_epochs_ica.set``, with the default values of the window: a
smoothing over 10 epochs, the ERP, the colour bar and the place of the channel
on a head.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB: 1111 × 725 points on macOS and 1404 × 902 pixels on Linux.
  EEGPrep opens a smaller, nearly square figure: 750 × 732 points on macOS and
  760 × 733 pixels on Linux. The image is wider than tall in EEGLAB and nearly
  square in EEGPrep.
- **The background is not the same.** The EEGLAB figure is light blue. The
  EEGPrep figure is white, and only the panel of the ERP is light blue.
- **The head is larger in EEGPrep** compared with the image, and further from
  the top of the figure. The channel is marked in red in EEGLAB and in black in
  EEGPrep.
- **The title of the image is bold in EEGLAB** and regular in EEGPrep. The title
  bar reads ``Figure 1: erpimage()`` in EEGLAB and ``Figure 1`` in EEGPrep.
- EEGPrep draws a black frame around the image. EEGLAB draws none.
- **EEGPrep leaves a gap between the image and the panel of the ERP.** In EEGLAB
  the two touch, and the vertical line at time 0 runs through both.
- **The label** ``µV`` **of the ERP is not at the same place**: far to the left of
  the axis in EEGLAB, beside the tick labels in EEGPrep.
- **The outline of the head is thicker in EEGPrep.**
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1504
  × 1391 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself.
- Windows: the EEGPrep figure is taller than the desktop of the test machine (1391
  pixels against 1372), so the bottom of its capture is black.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1248 <https://github.com/sccn/eegprep/issues/1248>`__.
