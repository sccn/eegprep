"""The two EEGLAB sample recordings that ``eegprep-console cont`` and ``eegprep-console epoch`` open.

``pip install "eegprep[full]"`` installs this package. ``path()`` returns the folder that holds
``eeglab_data.set`` with ``eeglab_data.fdt`` and ``eeglab_data_epochs_ica.set`` with
``eeglab_data_epochs_ica.fdt``.
"""

from pathlib import Path

__version__ = "1.0.0"


def path() -> Path:
    """Return the folder that holds the sample recordings."""
    return Path(__file__).resolve().parent / "data"
