:html_theme.sidebar_secondary.remove: true

pop_chanedit
============

``pop_chanedit`` edits the locations of the channels: it looks them up in a
template, reads them from a file, converts them between coordinate systems and
transforms them (menu **Edit > Channel locations**). This page compares its
window, the figure of its **Plot 2-D** button, and the channel locations after
eleven calls, in EEGLAB and in EEGPrep. How a comparison is made and what its
bound means is explained in :doc:`index`.

.. list-table::
   :stub-columns: 1
   :widths: 14 86

   * - Window
     - Same title, labels, order and default values on macOS, Linux and Windows. The
       size of the window, the shape of the menu and the colour of the text differ.
       On Windows the last row of buttons of the EEGPrep window is cut.
   * - Output
     - The same 30 channels are at the same places on the head. The size of the
       head, the text below it and the two axes differ.
   * - Numbers
     - **3 of 11 test cases fail**, on macOS, on Linux and on Windows: the two programs give
       no comparable result for these calls. The 8 others are within the bound,
       at 3.9e-16 at most.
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
     - .. image:: ../_static/parity/pop_chanedit/window_eeglab_mac.png
          :width: 94.8%
          :alt: pop_chanedit window in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_chanedit/window_eegprep_mac.png
          :width: 96.7%
          :alt: pop_chanedit window in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_chanedit/window_eeglab_linux.png
          :width: 97.8%
          :alt: pop_chanedit window in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_chanedit/window_eegprep_linux.png
          :width: 99.7%
          :alt: pop_chanedit window in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_chanedit/window_eeglab_windows.png
          :width: 93.2%
          :alt: pop_chanedit window in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_chanedit/window_eegprep_windows.png
          :width: 100.0%
          :alt: pop_chanedit window in EEGPrep (Python) on Windows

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
     - .. image:: ../_static/parity/pop_chanedit/output_eeglab_mac.png
          :width: 79.1%
          :alt: pop_chanedit output in EEGLAB (MATLAB) on macOS
     - .. image:: ../_static/parity/pop_chanedit/output_eegprep_mac.png
          :width: 45.6%
          :alt: pop_chanedit output in EEGPrep (Python) on macOS
   * - Linux
     - .. image:: ../_static/parity/pop_chanedit/output_eeglab_linux.png
          :width: 100.0%
          :alt: pop_chanedit output in EEGLAB (MATLAB) on Linux
     - .. image:: ../_static/parity/pop_chanedit/output_eegprep_linux.png
          :width: 46.3%
          :alt: pop_chanedit output in EEGPrep (Python) on Linux
   * - Windows
     - .. image:: ../_static/parity/pop_chanedit/output_eeglab_windows.png
          :width: 40.0%
          :alt: pop_chanedit output in EEGLAB (MATLAB) on Windows
     - .. image:: ../_static/parity/pop_chanedit/output_eegprep_windows.png
          :width: 45.7%
          :alt: pop_chanedit output in EEGPrep (Python) on Windows

All captures of this table are shown at one common scale. Click one to open the original.

Numbers
-------

One distance per test case, computed on the channel locations after the call: X, Y, Z, theta, radius, sph_theta, sph_phi and sph_radius of every channel: the largest absolute difference between EEGPrep and EEGLAB, divided by the largest absolute value in EEGLAB.

macOS
~~~~~

Largest distance 3.9e-16, bound 1.0e-09: **fails for 3 of 11 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``lookup_standard_1005``
     - 7.1e-14
     - 179.946
     - 3.9e-16
     - yes
   * - ``lookup_besa``
     - 3.6e-14
     - 180.000
     - 2.0e-16
     - yes
   * - ``load_locs_file``
     - 7.1e-14
     - 180.000
     - 3.9e-16
     - yes
   * - ``convert_cart2all``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``convert_topo2all``
     -
     -
     - shapes differ: EEGLAB (32, 4), EEGPrep (32, 8)
     - no
   * - ``transform_rotate``
     -
     -
     - missing in EEGPrep
     - no
   * - ``cart2all_then_transform``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``headrad_85``
     - 3.6e-14
     - 180.000
     - 2.0e-16
     - yes
   * - ``delete_channel_3``
     -
     -
     - missing in EEGPrep
     - no
   * - ``cart2all_changefield_topo2all``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``forcelocs_cz``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes

.. image:: ../_static/parity/pop_chanedit/numbers_mac.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_chanedit test case on macOS

Linux
~~~~~

Largest distance 3.9e-16, bound 1.0e-09: **fails for 3 of 11 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``lookup_standard_1005``
     - 7.1e-14
     - 179.946
     - 3.9e-16
     - yes
   * - ``lookup_besa``
     - 3.6e-14
     - 180.000
     - 2.0e-16
     - yes
   * - ``load_locs_file``
     - 7.1e-14
     - 180.000
     - 3.9e-16
     - yes
   * - ``convert_cart2all``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``convert_topo2all``
     -
     -
     - shapes differ: EEGLAB (32, 4), EEGPrep (32, 8)
     - no
   * - ``transform_rotate``
     -
     -
     - missing in EEGPrep
     - no
   * - ``cart2all_then_transform``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``headrad_85``
     - 3.6e-14
     - 180.000
     - 2.0e-16
     - yes
   * - ``delete_channel_3``
     -
     -
     - missing in EEGPrep
     - no
   * - ``cart2all_changefield_topo2all``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``forcelocs_cz``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes

.. image:: ../_static/parity/pop_chanedit/numbers_linux.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_chanedit test case on Linux

Windows
~~~~~~~

Largest distance 3.9e-16, bound 1.0e-09: **fails for 3 of 11 test cases**.

.. list-table::
   :header-rows: 1

   * - Test case
     - Largest difference
     - Largest EEGLAB value
     - Distance
     - Within the bound
   * - ``lookup_standard_1005``
     - 7.1e-14
     - 179.946
     - 3.9e-16
     - yes
   * - ``lookup_besa``
     - 3.6e-14
     - 180.000
     - 2.0e-16
     - yes
   * - ``load_locs_file``
     - 7.1e-14
     - 180.000
     - 3.9e-16
     - yes
   * - ``convert_cart2all``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``convert_topo2all``
     -
     -
     - shapes differ: EEGLAB (32, 4), EEGPrep (32, 8)
     - no
   * - ``transform_rotate``
     -
     -
     - missing in EEGPrep
     - no
   * - ``cart2all_then_transform``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``headrad_85``
     - 3.6e-14
     - 180.000
     - 2.0e-16
     - yes
   * - ``delete_channel_3``
     -
     -
     - missing in EEGPrep
     - no
   * - ``cart2all_changefield_topo2all``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes
   * - ``forcelocs_cz``
     - 2.8e-14
     - 180.000
     - 1.6e-16
     - yes

.. image:: ../_static/parity/pop_chanedit/numbers_windows.png
   :width: 640px
   :alt: Distance between EEGLAB and EEGPrep for each pop_chanedit test case on Windows

How it was made
---------------

- **Date:** 2026-12-19 (UTC).
- **EEGLAB:** commit `7620314bc <https://github.com/sccn/eeglab/commit/7620314bc9d44ae56881d2ab2fcc0485b10bb24f>`__ of the default branch, a clean clone on each system.
- **EEGPrep:** commit `e7558a9a6 <https://github.com/sccn/eegprep/commit/e7558a9a63811e27ce5891bb1055d0c231d548c7>`__ on macOS and Linux, commit `a5e57027f <https://github.com/sccn/eegprep/commit/a5e57027f3abc11a673ebab3138d43dfe6fea2b2>`__ on Windows, each of the default branch, a clean clone on each system.
- **Input files:** ``sample_data/eeglab_data.set`` and ``sample_data/eeglab_chan32.locs`` of that EEGLAB commit, with the ``.fdt`` data file of each dataset. Their SHA-256 digests are the same on every system.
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

   % lookup_standard_1005
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'lookup',fullfile(dipfit, 'standard_BEM', 'elec', 'standard_1005.elc'));
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % lookup_besa
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'lookup',fullfile(dipfit, 'standard_BESA', 'standard-10-5-cap385.elp'));
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % load_locs_file
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'load',{fullfile(fixtures, 'eeglab_chan32.locs'),'filetype','autodetect'});
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % convert_cart2all
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'convert',{'cart2all'});
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % convert_topo2all
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'convert',{'topo2all'});
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % transform_rotate
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'transform','TMP = X; X = -Y; Y = TMP');
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % cart2all_then_transform
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'convert',{'cart2all'},'transform','TMP = X; X = -Y; Y = TMP');
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % headrad_85
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'headrad',85);
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % delete_channel_3
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'delete',3);
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % cart2all_changefield_topo2all
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'convert',{'cart2all'},'changefield',{2,'theta',20},'convert',{'topo2all'});
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % forcelocs_cz
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'forcelocs',{0,'X','Cz'});
   value = cell2mat(cellfun(@(f) [EEG.chanlocs.(f)]', {'X' 'Y' 'Z' 'theta' 'radius' 'sph_theta' 'sph_phi' 'sph_radius'}, 'UniformOutput', false));

   % output figure
   EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', fixtures);
   EEG = pop_chanedit(EEG, 'lookup', fullfile(dipfit, 'standard_BEM', 'elec', 'standard_1005.elc'));
   figure; topoplot([], EEG.chanlocs, 'style', 'blank', 'drawaxis', 'on', 'electrodes', 'labelpoint', 'plotrad', [], 'chaninfo', EEG.chaninfo);

The same calls in EEGPrep:

.. code-block:: python

   # lookup_standard_1005
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'lookup', 'standard_1005.elc')
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # lookup_besa
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'lookup', 'standard-10-5-cap385.elp')
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # load_locs_file
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'load', [str(fixtures / 'eeglab_chan32.locs'), 'filetype', 'autodetect'])
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # convert_cart2all
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'convert', ['cart2all'])
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # convert_topo2all
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'convert', ['topo2all'])
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # transform_rotate
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'transform', 'TMP = X; X = -Y; Y = TMP')
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # cart2all_then_transform
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'convert', ['cart2all'], 'transform', 'TMP = X; X = -Y; Y = TMP')
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # headrad_85
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'headrad', 85)
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # delete_channel_3
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'delete', 3)
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # cart2all_changefield_topo2all
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'convert', ['cart2all'], 'changefield', [2, 'theta', 20], 'convert', ['topo2all'])
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # forcelocs_cz
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'forcelocs', [0, 'X', 'Cz'])
   value = np.array([[chan[f] for f in ('X', 'Y', 'Z', 'theta', 'radius', 'sph_theta', 'sph_phi', 'sph_radius')] for chan in EEG['chanlocs'] if np.size(chan.get('X', []))])

   # output figure
   EEG = pop_loadset(fixtures / 'eeglab_data.set')
   EEG = pop_chanedit(EEG, 'lookup', 'standard_1005.elc')
   located = [chan for chan in EEG['chanlocs'] if np.size(chan.get('X', []))]
   figure, axes = plt.subplots()
   topoplot([], located, electrodes='labelpoint', axes=axes)

.. dropdown:: SHA-256 digest of each capture

   .. list-table::
      :header-rows: 1

      * - File
        - SHA-256
      * - ``window_eeglab_mac.png``
        - ``ccafb54186e98dadbd01d670b4a3214bda39da47737aa944bb1cd26c1e0b15fe``
      * - ``output_eeglab_mac.png``
        - ``3470f9bfa4d1fe581c0b2cc3397ca90e8287dd963af4fe3f45a76ec29a1eee95``
      * - ``window_eegprep_mac.png``
        - ``6fb7fb75bbdee3d7a5701efc99e5348af4a55136031be8d61711efcfe3ef8a7a``
      * - ``output_eegprep_mac.png``
        - ``bd32b801b33297d5c7cd055ee22f3ea70f67bedb67e5a7853593d57d628042c4``
      * - ``window_eeglab_linux.png``
        - ``8cb5c47c169b219954a8ccf4a5ecc729f0a9ee310556fb68284d44a4cacda97a``
      * - ``output_eeglab_linux.png``
        - ``fae6afa4f0bbc7d14974ce95e7745452e1eaaa11635c4f2d82dd0516023dc0f3``
      * - ``window_eegprep_linux.png``
        - ``f88fcd6d8dd7dac12beb770872aa181964da5167dc10e9307d1922458fc0db06``
      * - ``output_eegprep_linux.png``
        - ``dd85c6d8a432218b29911f8a2db12aa4b4d78e2d71369a2e0c66f8d11783d196``
      * - ``window_eeglab_windows.png``
        - ``2894ff8839f98d0d8dab29d143d9b7f6e3b12302c10ec814c5cdd3c954af7add``
      * - ``output_eeglab_windows.png``
        - ``e660b650614f33e5122ae0a71e0ec2719ffbd9d5ef377944c4a8d374a21e5a8e``
      * - ``window_eegprep_windows.png``
        - ``b6fc7406289596bf63edd2635ce784e0a21d89b06238560f5f3687058201a50d``
      * - ``output_eegprep_windows.png``
        - ``30b38043907152d0cf014380aa4193b08e617a15df00d46ddf06bb0977a2a3ff``

Known differences
-----------------

Every difference seen in the captures and in the numbers of this page is listed
here.

**Numbers**

The bound of this page is 1e-09. It is stricter than for the data of a dataset,
because channel locations are computed in double precision in both programs.

- ``convert_topo2all`` **fails: EEGLAB leaves the Cartesian coordinates empty.**
  The sample dataset ``eeglab_data.set`` stores no spherical radius. Called on
  it, ``pop_chanedit(EEG, 'convert', {'topo2all'})`` leaves ``X``, ``Y`` and
  ``Z`` empty for every channel in EEGLAB. EEGPrep computes them on a sphere of
  radius 85. The two results do not have the same number of values, so no
  distance is computed. Once the radius is filled by ``'convert',
  {'cart2all'}``, the same conversion agrees in the two programs (test case
  ``cart2all_changefield_topo2all``, 1.6e-16).
- ``transform_rotate`` **fails: neither program applies the transform.** On the
  same dataset, EEGLAB prints ``Unknown error when applying transform``, changes
  values of the first channel only and returns. EEGPrep raises an error. Its
  message says that the transform is invalid, where the cause is the missing
  spherical radius. Once the radius is filled, both programs apply the same
  transform and agree (test case ``cart2all_then_transform``, 1.6e-16).
- ``delete_channel_3`` **fails: the two programs do not refuse the call the same
  way.** Neither program removes the location of a channel that has data. EEGLAB
  prints ``Channel structure size not consistent with the data so changes will be
  ignored`` and returns the dataset unchanged. EEGPrep raises an error, so there
  is no result to compare. Since pull request
  `#1260 <https://github.com/sccn/eegprep/pull/1260>`__ EEGPrep prints the same
  lines and returns the dataset unchanged: measured on macOS on December 19,
  2026, the distance is 0. The tables of this page date from the commits named
  above and still count this test case as failing until the page is measured
  again on the three systems.
- The eight other test cases are at 3.9e-16 at most, the rounding of double
  precision numbers, with the same distances on the three systems.

The three failing test cases are followed in issue
`#1252 <https://github.com/sccn/eegprep/issues/1252>`__.

**Window**

- **The text in the edit boxes is dark blue in EEGPrep** and black in EEGLAB, on
  the three systems.
- **macOS: the EEGPrep window is 235 points shorter** and 18 points wider, 890 ×
  699 points against 872 × 934. Its rows are closer together and its edit boxes
  are 22 points high against 30. A label sits 4 to 5 points above the middle of
  its edit box, against 2 points below in EEGLAB. EEGPrep gives a window the same
  height on every system, the one EEGLAB gives it on Linux, while EEGLAB makes its
  own windows 1.5 times taller on macOS. This difference is intended and was
  decided in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **macOS: the menu** ``Nose along +X`` **does not have the same shape.** EEGLAB
  draws it with rounded corners and a triangle, EEGPrep with square corners and a
  chevron.
- **macOS: the text of the buttons is dark blue in EEGPrep** and black in EEGLAB,
  and the buttons have square corners against rounded ones. A checked box is
  drawn smaller in EEGPrep.
- **Linux: the buttons and the menu are grey or white with square corners in
  EEGPrep**, light blue with rounded corners in EEGLAB. The EEGPrep title bar has
  no minimize and no maximize button. The EEGPrep window is 17 pixels wider
  (917 × 705 against 900 × 705).
- macOS: the title bar of the EEGPrep window is grey. The window was not the
  active one when it was captured.
- **Windows: the Help, Cancel and Ok buttons of the EEGPrep window are not
  visible.** The capture of the EEGPrep window is 1840 × 1304 pixels, at a display
  scale of 200 %, on a desktop 1372 pixels high, and it ends below the check box
  Overwrite Original Channels: the last row of the window is missing. The EEGLAB
  window is 1714 × 1255 pixels and shows the three buttons. EEGPrep gives a window
  the same height on every system, and on Windows that height is larger than the
  one of EEGLAB. Followed in issue
  `#1221 <https://github.com/sccn/eegprep/issues/1221>`__.
- **Windows: the buttons and the menu are grey or white with a dark border in
  EEGPrep**, nearly white with a thin border in EEGLAB. The rows are further apart
  in EEGPrep. The EEGPrep title bar has no minimize and no maximize button.

The style of the controls is shared by all the windows of EEGPrep and is followed
in issue `#745 <https://github.com/sccn/eegprep/issues/745>`__.
The differences of this window are followed in issue
`#1252 <https://github.com/sccn/eegprep/issues/1252>`__.

**Output**

The figure is what the **Plot 2-D** button of the window draws, after the
locations are looked up in the template ``standard_1005.elc``.

- **The figure does not have the same shape.** EEGLAB uses the default figure
  size of MATLAB: 1111 × 725 points on macOS and 1404 × 902 pixels on Linux.
  EEGPrep opens a smaller figure: 640 × 552 points on macOS and 650 × 553
  pixels on Linux.
- **The head is much smaller in EEGPrep**: about 210 pixels wide against 555 on
  Linux. The labels of the channels are closer together, and those at the edge
  run over the outline of the head.
- **The count of channels is not the same.** EEGLAB writes ``30 of 32 electrode
  locations shown`` and EEGPrep ``30 of 30``. The dataset has 32 channels, and
  the template has no location for ``EOG1`` and ``EOG2``.
- **EEGLAB draws the two axes** ``+X`` **and** ``+Y`` at the top left of the
  figure. EEGPrep does not.
- **The two lines of text below the head are not at the same place.** EEGLAB
  writes them at the left of the head, and the second one, ``Click on electrodes
  to toggle name/number``, is cut by the bottom of the figure. EEGPrep centres
  them under the head and shows both.
- **The title is bold in EEGLAB** and regular in EEGPrep. The background is white
  in EEGPrep and light blue in EEGLAB.
- MATLAB R2025b shows a new figure as a tab of its "Figures" window. For this
  page the figure is opened as a separate window, so that it can be captured.
- The EEGLAB figure has the MATLAB figure toolstrip and the EEGPrep figure has
  the Matplotlib toolbar. This difference is intended.
- **Windows: the EEGLAB figure is smaller.** It is 1124 × 995 pixels against 1284
  × 1092 for EEGPrep, at a display scale of 200 %. MATLAB is release R2024b on
  that machine: its figure has the older default size, a menu bar and a toolbar
  where R2025b has a toolstrip, and it opens as a separate window by itself.
- Windows: the title bar and the toolbar of the EEGPrep figure are dark, and those
  of the EEGLAB figure are light.

The figure differences are followed in issue
`#1252 <https://github.com/sccn/eegprep/issues/1252>`__.
