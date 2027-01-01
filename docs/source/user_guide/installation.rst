.. _installation:

============
Installation
============

This guide covers the installation of eegprep and its dependencies.

System Requirements
===================

Before installing eegprep, ensure your system meets the following requirements:

- **Python**: 3.12 or higher
- **uv**: Default package and environment manager for source installs and development
- **pip**: Optional fallback for published package installs
- **conda**: Optional environment manager when required by a local setup
- **Operating System**: Linux, macOS, or Windows
- **RAM**: Minimum 4GB (8GB+ recommended for large datasets)
- **Disk Space**: At least 500MB for installation and dependencies

Installation Methods
====================

Using uv (Recommended)
----------------------

For a project managed by uv, add the ``eegprep`` package with:

.. code-block:: bash

    uv add eegprep

This installs EEGPrep. It does not install the separate ``eegprep-lean``
distribution (import name ``eegprep_lean``). NumPy, SciPy, Matplotlib,
psutil, pyedflib, and h5py are part of this base install. Loading, cleaning,
plotting, and EDF, BDF, and GDF export work with no brackets.

Octave, MNE with its recording readers, PyBIDS, and Picard are extras.
Install them together with:

.. code-block:: bash

    uv add "eegprep[full]"

To include every optional extra, including the GUI, console, docs, ICLabel,
and PyTorch dependencies:

.. code-block:: bash

    uv add "eegprep[all]"

Using pip
---------

Published EEGPrep packages can also be installed with pip in non-uv
environments:

.. code-block:: bash

    pip install eegprep

From Source
-----------

To install eegprep from source for development:

.. code-block:: bash

    git clone https://github.com/sccn/eegprep.git
    cd eegprep
    uv sync --group dev

``uv sync`` creates the project environment, installs EEGPrep in editable mode,
and uses ``uv.lock`` for reproducible dependency resolution. The development
environment includes the GUI and console runtime dependencies, so a fresh
checkout can immediately launch ``uv run eegprep-console``. It also
installs the ``eeglab``, ``mne``, ``pybids``, ``picard``, and ``iclabel``
packages so the test suite can exercise Octave, MNE conversion, BIDS import,
Picard ICA, and ICLabel.

To develop or build documentation from source, include the docs extra:

.. code-block:: bash

    uv sync --group dev --extra docs

Optional Dependencies
=====================

eegprep has several optional dependencies that enable additional functionality.
Calling a function whose extra is not installed raises ``ImportError``. The
message names the library, the function, and the command to install it, for
example ``pip install "eegprep[mne]"``, and it mentions ``eegprep[full]``.
When another path does not need that library, the message says what to do
instead, such as leaving ``engine`` unset or using ``runica``.

``dir(eegprep)`` lists every public name. ``eegprep.help()`` prints those
names with a one-line summary, read from the function's docstring without
importing its module, and names the extra when one path of the function needs
it. ``help`` is not exported by ``from eegprep import *``.

``full`` restores the previous base install
-------------------------------------------

.. code-block:: bash

    uv add "eegprep[full]"

This installs five extras and the sample recordings:

- ``eegprep-sample-data``, the continuous and the epoched sample recordings
  (7.3 MB) that ``eegprep-console cont`` and ``eegprep-console epoch`` open.
  ``pip install eegprep-sample-data`` installs them alone, and
  ``eegprep_sample_data.path()`` returns their folder.
- ``eeglab`` (``oct2py``), the Octave runtime for
  ``pop_resample(..., engine="octave")``, ``iclabel(..., engine="octave")``,
  the RANSAC octave subroutine used by ``clean_channels``, and
  ``eeglab_clean_artifacts``.
- ``mne``, conversion to and from MNE objects and import of EGI ``.mff``
  folders with ``pop_mffimport``. Installs ``mne``, ``defusedxml``, and
  ``mffpy``. BrainVision
  recordings use EEGPrep's own reader, including for time-range imports.
  EEGLAB ``.set`` and BrainVision Analyzer ``.mat`` imports also work
  without this extra. For Neuroscan CNT and EEG files, run
  ``pip install eeglab_neuroscanio``.
- ``mne-io``, MNE's additional recording readers (``antio``,
  ``curryreader``, ``mffpy``, ``neo``, ``pandas``, ``pymef`` and
  ``pymatreader``) for File > Import data > Using the MNE-IO interface.
- ``pybids``, BIDS import and ``bids_preproc``.
- ``picard`` (``python-picard``), Picard ICA. The default ``runica`` path
  does not need it. This extra also installs scikit-learn.

Without ``full``, the MNE-IO menu needs only MNE, and offers to install MNE
alone when it is missing. To add MNE's additional recording readers, choose
MNE-IO in File > Manage EEGPrep extensions and click **Install reader**, or run
``pip install "eegprep[mne-io]"``.

``eegprep[all]`` includes these five extras and the sample recordings, plus
the GUI, console, docs, ICLabel, PyTorch, and BioSig extras.

Riemannian ASR (``clean_asr(..., useriemannian=True)`` and
``Distance="Riemannian"``) is included. It uses NumPy and SciPy; there is no
separate manifold package to install.

BioSig file import
------------------

Choose **File > Manage EEGPrep extensions**, select **BioSig**, and click
**Install reader**. Opening the BioSig import menu also offers installation.
Scripts can install the same reader with ``pip install "eegprep[biosig]"``.
BioSig reads EDF, BDF, and GDF from the BioSig import menu and ``pop_biosig``.
EDF and BDF recordings in BIDS datasets do not need it.

The Python package is compiled during installation on Linux and macOS and
needs the BioSig system library, ``libbiosig``, with its header files:

- Ubuntu or Debian: ``sudo apt install libbiosig-dev``
- macOS with Homebrew: ``brew install biosig``

Install the system library first, then the reader. When it is missing, the
installation stops and EEGPrep shows the command for your system.

On Windows no system library is needed: BioSig installs from a wheel that holds it.
EEGPrep asks for BioSig 4.0.3.post2 or newer, the first release whose Windows wheels
are built for NumPy 2.

ICLabel (component classification)
----------------------------------

``pop_iclabel`` and ``iclabel`` classify independent components with a packaged
Open Neural Network Exchange (ONNX) network run by ``onnxruntime``. Install the
``iclabel`` extra to enable them. It is not part of ``full``:

.. code-block:: bash

    uv add "eegprep[iclabel]"

PyTorch is not required to run ICLabel classification. Two network files ship
in the package. ``iclabel.onnx`` holds the full-precision weights (about 11.6 MB)
and is what ``iclabel`` and ``pop_iclabel`` load on every native platform; it
matches the previous PyTorch network to about 1e-6.
``iclabel_int8.onnx`` stores the weights as 8-bit integers (about 2.9 MB) for the
browser, where the host page supplies the model bytes to ONNX Runtime Web and
``iclabel_async`` awaits the result. :ref:`iclabel_measured_agreement` reports how
closely each file matches the others. Developers who change the network rebuild
both files with the ``torch`` extra, following :ref:`releasing`; ICLabel itself
does not need that extra.

In a browser (Pyodide), ``psutil`` and ``pyedflib`` are not installed because
they have no WebAssembly build, although every other install includes them. EDF
and BDF export, memory-based ``ReservePerJob`` reservations such as ``"4GB"``,
and the free-memory fallback of ASR then raise an ``ImportError`` that says so;
give ASR an explicit ``maxmem`` that fits its lookahead buffers instead.

pAMICA
------

pAMICA is a Python implementation of AMICA built on PyTorch.
It needs no executable.
Install it with the ``pamica`` extra, which also installs PyTorch:

.. code-block:: bash

    uv add "eegprep[pamica]"

``pop_runica(EEG, icatype="pamica")`` and ``eeg_pamica`` use it.
The extra is part of ``eegprep[all]`` and not of ``eegprep[full]``.

PyTorch is used only by pAMICA and by the developer export of the ICLabel networks
(see :ref:`releasing`); no other function needs it, and EEGPrep computes on the CPU
unless pAMICA's ``device`` argument selects a GPU.
For a GPU, install the PyTorch build that matches your CUDA version first, then the
``pamica`` extra; the troubleshooting section below shows how to find your CUDA version
and links PyTorch's install page.
For example, for NVIDIA GPUs with CUDA 11.8:

.. code-block:: bash

    uv add torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

and for CPU-only PyTorch:

.. code-block:: bash

    uv add torch --index-url https://download.pytorch.org/whl/cpu

AMICA
-----

EEGPrep can run AMICA through ``eeg_amica`` and ``ICAAlgorithm='amica'``, but
published EEGPrep packages do not include AMICA binaries. This keeps Python
package downloads smaller and avoids shipping platform-specific executables.

To use AMICA, install or download an AMICA executable separately, then provide
it in one of these ways:

.. code-block:: bash

    export AMICA_BINARY=/path/to/amica15ub

or pass the path directly:

.. code-block:: python

    eeg = eeg_amica(eeg, amica_binary="/path/to/amica15ub")

Source checkouts may contain development binaries under ``src/eegprep/bin/``.
Those files are for local development and tests, not for package distribution.

Documentation Building
----------------------

To build the documentation locally:

.. code-block:: bash

    uv sync --group dev --extra docs
    uv run --no-sync sphinx-build -b html docs/source docs/_build/html

The ``docs/Makefile`` target is also available:

.. code-block:: bash

    uv run --no-sync make -C docs html

All Optional Dependencies
--------------------------

To install all optional dependencies at once:

.. code-block:: bash

    uv add "eegprep[all]"

Or with specific extras:

.. code-block:: bash

    uv add "eegprep[iclabel,gui,docs]"

eegprep-lean
============

The commands on this page install EEGPrep. They do not install the separate
``eegprep-lean`` distribution (import name ``eegprep_lean``). In Pyodide that
package reads with ``PyfetchTransport(timeout_s=60)``. The browser request is
aborted if the response headers and the body have not both arrived within
``timeout_s`` seconds. A host that registers its own client with
``FetchTransport`` keeps that client's deadline. ``eegprep-lean`` does not
add a second one.

``eegprep_lean.to_eeg`` returns ``EEG["data"]`` in microvolts and converts
each channel by the unit that channel states:

* V, mV and uV are scaled to microvolts.
* A unit that is not a voltage, such as ``Boolean`` or ``DegC``, leaves the
  values as they are.
* A voltage it cannot read, such as ``nV`` or ``uVrms``, raises ``ValueError`` on
  an EEG or untyped channel.
* A missing unit (blank, ``n/a``, ``unknown`` or the like) raises
  ``ValueError`` on an EEG or untyped channel, unless you pass ``estimate_units=True``.

On a channel of another type, an unread or missing unit leaves the values as
they are. When the units differ or an estimate ran, ``EEG["etc"]["nemar"]["units"]``
lists the factor applied to each channel.

``estimate_units=True`` picks one unit, V, mV or uV, for all the EEG and untyped
channels that state none, from the typical size of their signal within one
second. Slow drift therefore does not count. The estimate is refused when the
window is shorter than one second, when no such channel has a signal to
measure, or when no choice gives a typical size of 0.6 to 600 microvolts. If
another EEG or untyped channel states V, mV or uV, the channels without a unit
then keep their values, and the record gives them the factor ``None`` and the
source ``estimate_refused``: leave them out before you use the amplitudes. If
none does, ``to_eeg`` raises ``ValueError``.

The estimate does not measure the true unit. It trusts the channel types: a
respiration or event-marker channel typed EEG joins the estimate, as in the
NEMAR dataset nm000185. A recording whose EEG is truly outside 0.6 to 600
microvolts is refused or read as the next unit, which is wrong by 1000. Check
the channel types and the record before you use the amplitudes. `Channel units
<https://github.com/sccn/eegprep/blob/develop/packages/eegprep-lean/README.md#channel-units>`_
in the package README has the full rules.

Verification
============

After installation, verify that eegprep is correctly installed by running:

.. code-block:: python

    import eegprep
    print(eegprep.__version__)
    eegprep.help()

You should see the version number, then a list of public names, printed
without any errors.

To verify all core modules are available:

.. code-block:: python

    from eegprep import (
        pop_loadset,
        pop_saveset,
        clean_artifacts,
        iclabel,
        pop_resample,
        pop_reref,
        topoplot
    )
    print("All core modules imported successfully!")

Troubleshooting
===============

Import Errors
-------------

**Problem**: ``ModuleNotFoundError: No module named 'eegprep'``

**Solution**: Ensure eegprep is installed:

.. code-block:: bash

    uv add eegprep

If installing from source, ensure you're in the correct directory and use:

.. code-block:: bash

    uv sync --group dev

Version Conflicts
-----------------

**Problem**: Conflicts with NumPy, SciPy, or other dependencies

**Solution**: Create a fresh virtual environment:

.. code-block:: bash

    uv venv eegprep_env
    source eegprep_env/bin/activate  # On Windows: eegprep_env\Scripts\activate
    uv pip install eegprep

pAMICA and PyTorch Installation Issues
---------------------------------------

**Problem**: PyTorch installation fails or pAMICA does not detect the GPU

**Solution**:

1. Check your CUDA version:

.. code-block:: bash

    nvidia-smi

2. Install the matching PyTorch version from https://pytorch.org/get-started/locally/

3. Verify PyTorch installation:

.. code-block:: python

    import torch
    print(torch.cuda.is_available())

EEGLAB File Format Issues
--------------------------

**Problem**: Cannot read .set files

EEGPrep reads ``.set`` files directly with SciPy (``scipy.io.loadmat``) and
``h5py`` for MATLAB v7.3 files, and writes them with ``scipy.io.savemat``
(MATLAB v6 and v7) or ``h5py`` (MATLAB v7.3). These libraries are installed
automatically, so a load failure is almost always a path or format problem
rather than a missing dependency.

**Solution**: Check that the path points at an existing ``.set`` file and that
any companion ``.fdt`` data file sits next to it:

.. code-block:: python

    from pathlib import Path
    from eegprep import pop_loadset

    path = Path("sub-01_task-rest_eeg.set")
    assert path.is_file(), f"no such file: {path}"
    EEG = pop_loadset(str(path))

Memory Issues
-------------

**Problem**: Out of memory errors when processing large datasets

**Solution**:

1. Process data in chunks or epochs
2. Reduce the number of channels if possible
3. Increase available RAM or use a machine with more memory

Getting Help
============

If you encounter issues not covered here:

1. Check the :doc:`../faq` section
2. Review the troubleshooting sections in this installation guide and FAQ
3. Visit the `GitHub Issues <https://github.com/sccn/eegprep/issues>`_ page
4. Check the :doc:`../api/index`

Next Steps
==========

After successful installation, proceed to the :ref:`quickstart` guide to learn how to use eegprep.
