"""Import EDF, EDF+, BDF and BDF+ files with EEGPrep's own reader.

EEGLAB reads these files through the BIOSIG toolbox (``pop_biosig``). This
function needs nothing to install: it decodes the file with NumPy and applies
the BIOSIG calibration, so the samples are those of ``pop_biosig`` in EEGLAB.
The File menu records ``EEG = pop_readedf('file');``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from eegprep.functions.popfunc._pop_utils import format_history_value
from eegprep.plugins.EEG_BIDS.edf_bdf import read_edf_bdf


def pop_readedf(
    filename: str | Path, *, importevent: str = "on", return_com: bool = False
) -> dict[str, Any] | tuple[dict[str, Any], str]:
    """Import an EDF, EDF+, BDF or BDF+ file.

    EDF+ and BDF+ annotations and the rising edges of a BioSemi ``Status``
    channel become events. The annotation and ``Status`` channels are not kept
    as data. As in EEGLAB, the records of an EDF+D or BDF+D file are joined
    and channels stored at different sampling rates are repeated up to their
    common rate. Each gap between the records of an EDF+D or BDF+D file gets a
    ``boundary`` event half a sample before the first sample after the gap,
    whose duration is the missing time in samples. In a file without a ``Status``
    channel, the last channel becomes events and is removed only when its
    label names a trigger channel (``Status``, ``Trigger``, ``Event``,
    ``Marker``, ``STI``) and it holds few different values, as in EEGLAB's
    ``biosig2eeglab``. Any other last channel stays a data channel.

    Parameters
    ----------
    filename : str or Path
        File with the extension ``.edf`` or ``.bdf``.
    importevent : {'on', 'off'}, optional
        ``'off'`` imports no trigger and no annotation and keeps the last
        channel as data, as ``'importevent', 'off'`` in ``pop_biosig``. The
        boundary events of the gaps are kept. Default ``'on'``.
    return_com : bool, optional
        When true, also return the history command.

    Returns
    -------
    dict or tuple
        EEG dataset, or ``(EEG, command)`` when ``return_com`` is true.
    """
    path = Path(filename)
    if path.suffix.lower() not in {".edf", ".bdf"}:
        raise ValueError(
            f"pop_readedf cannot import {path} because the extension is not .edf or .bdf. "
            "Import a GDF file with pop_biosig."
        )
    eeg, _reader = read_edf_bdf(path, importevent=importevent)
    options = "" if importevent == "on" else ", 'importevent', 'off'"
    command = f"EEG = pop_readedf({format_history_value(path)}{options});"
    history = str(eeg.get("history") or "").strip()
    eeg["history"] = f"{history}\n{command}".lstrip()
    return (eeg, command) if return_com else eeg
