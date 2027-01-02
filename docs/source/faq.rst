.. _faq:

===
FAQ
===

Installation FAQ
================

What Python versions does EEGPrep support?
------------------------------------------

EEGPrep supports Python 3.12 and higher.
We recommend using Python 3.12 or 3.13 for development.

How do I install EEGPrep?
-------------------------

In a uv-managed project:

.. code-block:: bash

    uv add eegprep

Published releases can also be installed with pip:

.. code-block:: bash

    pip install eegprep

``uv add eegprep`` installs this package with NumPy, SciPy, Matplotlib,
psutil, and pyedflib, so cleaning, plotting, and EDF export need no brackets. The separate ``eegprep-lean`` reader is a different distribution.
``pip install "eegprep[full]"`` adds Octave, MNE with its recording readers,
PyBIDS, and Picard, which are the ``eeglab``, ``mne``, ``mne-io``, ``pybids``,
and ``picard`` extras, and restores the previous complete install. It also adds
``eegprep-sample-data``, the two sample recordings that ``eegprep-console cont``
and ``eegprep-console epoch`` open. ``eegprep.help()`` lists public names and the
extra each one needs. A missing extra raises ``ImportError`` naming the
function and the install command, and says what to do instead when another
path does not need that library.

For development installation from source:

.. code-block:: bash

    git clone https://github.com/sccn/eegprep.git
    cd eegprep
    uv sync --group dev

The ``dev`` group includes ONNX Runtime, so ICLabel runs from a source checkout
without an extra.

What are the system requirements?
---------------------------------

- **Operating System**: Linux, macOS, or Windows
- **Python**: 3.12 or higher
- **RAM**: Minimum 4GB (8GB+ recommended for large datasets)
- **Disk Space**: 500MB for installation and dependencies

Can I use EEGPrep on Windows?
-----------------------------

Yes, EEGPrep works on Windows. However, some optional features may require additional setup. We recommend using Windows Subsystem for Linux (WSL) for better compatibility.

What if I get dependency conflicts?
-----------------------------------

Refresh the uv environment:

.. code-block:: bash

    uv lock
    uv sync --group dev

Or create a fresh uv environment:

.. code-block:: bash

    rm -rf .venv
    uv sync --group dev

Does EEGPrep support GPU acceleration?
--------------------------------------

EEGPrep computes on the CPU by default. pAMICA (``pop_runica(EEG, icatype="pamica")``, from the
``pamica`` extra) is the one decomposition built on PyTorch, and its ``device`` argument selects a GPU that PyTorch supports.
The ``use_gpu`` argument of ``clean_asr`` exists for EEGLAB compatibility and is ignored, and ICLabel runs on
Open Neural Network Exchange (ONNX) Runtime's CPU provider. PyTorch is not needed for ICLabel.

Usage FAQ
=========

How do I load EEG data?
-----------------------

EEGPrep supports multiple formats:

.. code-block:: python

    from pathlib import Path

    import mne
    from eegprep import bids_list_eeg_files, eeg_mne2eeg, pop_load_frombids, pop_loadbv, pop_loadset

    # Load EEGLAB .set file
    EEG = pop_loadset(Path("sample_data") / "eeglab_data.set")

    # Load BrainVision through the .vhdr header
    EEG = pop_loadbv("/path/to/recording.vhdr")

    # Load from a BIDS dataset
    files = bids_list_eeg_files("/path/to/bids-root", subjects=["001"])
    EEG = pop_load_frombids(files[0])

    # Load from MNE-Python
    raw = mne.io.read_raw_edf("data.edf", preload=True)
    EEG = eeg_mne2eeg(raw)

What data formats are supported?
--------------------------------

EEGPrep supports:

- **EEGLAB**: .set and .fdt files
- **BIDS**: Brain Imaging Data Structure format
- **MNE-Python**: Raw and Epochs objects
- **EDF**: European Data Format
- **BrainVision**: ``.vhdr`` headers with companion ``.vmrk`` and ``.eeg``/``.dat`` files
- **Neuroscan**: .cnt files

How do I apply preprocessing?
-----------------------------

Apply preprocessing steps in sequence:

.. code-block:: python

    from eegprep import pop_clean_rawdata, pop_eegfiltnew, pop_loadset, pop_resample, pop_saveset

    # Load data
    EEG = pop_loadset("data.set")

    # Apply preprocessing steps
    EEG, filter_com = pop_eegfiltnew(EEG, locutoff=1, hicutoff=40, plotfreqz=False, return_com=True)
    EEG, resample_com = pop_resample(EEG, 128, return_com=True)
    EEG, clean_com = pop_clean_rawdata(EEG, BurstCriterion=20, return_com=True)

    # Save processed data
    pop_saveset(EEG, "data_processed.set")

How do I save processed data?
-----------------------------

Save in EEGLAB format:

.. code-block:: python

    eeg.save('data_processed.set')

Save in HDF5 format:

.. code-block:: python

    eeg.save('data_processed.h5')

Export to MNE-Python:

.. code-block:: python

    raw = eegprep.eeg_eeg2mne(eeg)
    raw.save('data_processed_raw.fif')

Can I use EEGPrep with MNE-Python?
----------------------------------

Yes! EEGPrep integrates seamlessly with MNE-Python:

.. code-block:: python

    import eegprep
    import mne

    # Load with MNE
    raw = mne.io.read_raw_edf('data.edf')

    # Convert to EEGPrep
    eeg = eegprep.eeg_mne2eeg(raw)

    # Process with EEGPrep
    eeg = eegprep.clean_artifacts(eeg)

    # Convert back to MNE
    raw = eegprep.eeg_eeg2mne(eeg)

How do I work with BIDS datasets?
---------------------------------

Load and process data, then export a BIDS-style folder:

.. code-block:: python

    from eegprep import pop_clean_rawdata, pop_exportbids, pop_loadset

    EEG = pop_loadset("data.set")
    EEG, clean_com = pop_clean_rawdata(EEG, BurstCriterion=20, return_com=True)
    pop_exportbids(EEG, "/path/to/bids-export", subject="001", task="rest")

Performance FAQ
===============

Why is preprocessing slow?
--------------------------

Preprocessing speed depends on:

- **Data size**: Larger datasets take longer
- **Sampling rate**: Higher sampling rates require more computation
- **Number of channels**: More channels = more computation
- **Algorithm complexity**: Some algorithms (ICA, ASR) are computationally intensive

To speed up processing:

1. Downsample data if appropriate
2. Process in parallel (for multiple subjects)
3. Use faster algorithms (e.g., ASR instead of ICA)

How much memory does EEGPrep use?
---------------------------------

Memory usage depends on:

- **Data size**: Roughly 8 bytes per sample per channel
- **Number of channels**: More channels = more memory
- **Sampling rate**: Higher rates = more samples = more memory

Example: 64 channels, 500 Hz sampling, 1 hour of data ≈ 1.2 GB

To reduce memory usage:

- Downsample data
- Process shorter segments
- Use memory-efficient algorithms

Can I process data in parallel?
-------------------------------

Yes, you can process multiple subjects in parallel:

.. code-block:: python

    from multiprocessing import Pool
    import eegprep

    def process_subject(subject_id):
        eeg = eegprep.pop_load_frombids('/bids', subject_id)
        eeg = eegprep.clean_artifacts(eeg)
        return eeg

    with Pool(4) as p:
        results = p.map(process_subject, ['sub-001', 'sub-002', 'sub-003'])

How can I optimize preprocessing?
---------------------------------

Tips for optimization:

1. **Choose appropriate parameters**: Use defaults as starting point
2. **Skip unnecessary steps**: Only apply needed preprocessing
3. **Use faster algorithms**: ASR is faster than ICA
4. **Downsample if appropriate**: Reduces computation
5. **Process in batches**: More efficient than one-by-one

Troubleshooting FAQ
===================

I get "ModuleNotFoundError: No module named 'eegprep'"
------------------------------------------------------

**Solution**: Install EEGPrep:

.. code-block:: bash

    uv add eegprep

Or if developing from source:

.. code-block:: bash

    uv sync --group dev

I get "ValueError: Data shape mismatch"
---------------------------------------

**Cause**: Data dimensions don't match expected format

**Solution**: Check data shape:

.. code-block:: python

    print(eeg.data.shape)  # Should be (channels, samples)
    print(eeg.nbchan)  # Number of channels
    print(eeg.pnts)  # Number of samples

My data has NaN values
----------------------

**Solution**: Handle NaN values:

.. code-block:: python

    import numpy as np

    # Remove NaN values
    eeg.data = np.nan_to_num(eeg.data)

    # Or interpolate
    eeg = eegprep.eeg_interp(eeg)

How do I debug preprocessing issues?
------------------------------------

Enable logging:

.. code-block:: python

    import logging
    logging.basicConfig(level=logging.DEBUG)

    # Now run preprocessing with debug output
    eeg = eegprep.clean_artifacts(eeg)

Check data at each step:

.. code-block:: python

    print(f"Original shape: {eeg.data.shape}")
    eeg = eegprep.clean_flatlines(eeg)
    print(f"After flatlines: {eeg.data.shape}")
    eeg = eegprep.clean_channels(eeg)
    print(f"After channels: {eeg.data.shape}")

Comparison FAQ
==============

How does EEGPrep compare to EEGLAB?
-----------------------------------

**EEGPrep**:

- Python-based (easier integration with modern tools)
- Open-source and actively maintained
- Scriptable and reproducible
- Good for batch processing

**EEGLAB**:

- MATLAB-based (established in neuroscience)
- Extensive GUI
- Large community and plugins
- Better for interactive exploration

**Recommendation**: Use EEGPrep for reproducible pipelines, EEGLAB for interactive exploration.

How does EEGPrep compare to MNE-Python?
---------------------------------------

**EEGPrep**:

- Specialized for EEG preprocessing
- EEGLAB-compatible
- Comprehensive artifact removal
- BIDS-native support

**MNE-Python**:

- General neuroimaging (EEG, MEG, fMRI)
- Extensive analysis tools
- Large community
- Better for source localization

**Recommendation**: Use EEGPrep for preprocessing, MNE for analysis.

How does EEGPrep compare to Fieldtrip?
--------------------------------------

**EEGPrep**:

- Python-based
- Modern, actively maintained
- Good for batch processing
- BIDS support

**Fieldtrip**:

- MATLAB-based
- Established in neuroscience
- Extensive documentation
- Good for MEG and EEG

**Recommendation**: Use EEGPrep for Python workflows, Fieldtrip for MATLAB workflows.

Data Format FAQ
===============

What is BIDS?
-------------

BIDS (Brain Imaging Data Structure) is a standard for organizing neuroimaging data. It ensures:

- Consistency across datasets
- Reproducibility
- Easy sharing
- Automated processing

Learn more: `BIDS Specification <https://bids-specification.readthedocs.io/en/stable/>`_

How do I convert data to BIDS?
------------------------------

Use the BIDS converter:

.. code-block:: python

    from eegprep import pop_exportbids, pop_loadset

    EEG = pop_loadset("data.set")
    pop_exportbids(EEG, "/path/to/bids-export", subject="001", task="rest")

What's the difference between .set and .fdt files?
--------------------------------------------------

- **.set**: EEGLAB header file (contains metadata)
- **.fdt**: EEGLAB data file (contains actual EEG data)

For a two-file dataset, rename both files together. A header with one EEG
structure requires the matching ``.fdt`` file to load samples. A header with
separate fields uses the recorded name first, even after a rename, and tries
the matching name only if the recorded file is missing.

Can I use EEGPrep with other data formats?
------------------------------------------

Yes, EEGPrep supports:

- EDF (European Data Format)
- BrainVision (``.vhdr`` with companion ``.vmrk`` and ``.eeg``/``.dat`` files)
- Neuroscan (.cnt)
- MNE-Python formats

Convert between formats:

.. code-block:: python

    import eegprep
    import mne

    # Load from any MNE-supported format
    raw = mne.io.read_raw('data.edf')

    # Convert to EEGPrep
    eeg = eegprep.eeg_mne2eeg(raw)

    # Save in EEGLAB format
    eeg.save('data.set')

Getting Help
============

- Check the :doc:`user_guide/index`
- Review :doc:`/auto_examples/index`
- Search `GitHub Issues <https://github.com/sccn/eegprep/issues>`_
- Ask in GitHub Discussions
- Contact the maintainers

Still have questions? Open an issue on GitHub!
