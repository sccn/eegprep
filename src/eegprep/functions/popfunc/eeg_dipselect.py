"""Select ICA components by dipole residual variance."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from eegprep.functions.miscfunc.matlab_inputs import struct_records
from eegprep.plugins.dipfit._utils import dipfit_record, normalize_model_list

logger = logging.getLogger(__name__)


def eeg_dipselect(
    EEG: dict[str, Any],
    rvThreshold: float | None = None,
    selectionType: str = "inbrain",
    depthThreshold: float = 1.0,
) -> list[int]:
    """Select 1-based ICA components with dipole residual variance below ``rvThreshold`` (%)."""
    if rvThreshold is None:
        threshold = 0.15
    else:
        threshold = float(rvThreshold) / 100.0
        if threshold > 1.0:
            raise ValueError("Error: residual variance threshold should be less than 1.")
    _ = depthThreshold

    models = _dipole_models(EEG)
    selected: list[int] = []
    for index, model in enumerate(models, start=1):
        rv = np.asarray(model.get("rv", np.nan), dtype=float).ravel()
        if rv.size == 1 and np.isfinite(rv[0]) and rv[0] < threshold:
            selected.append(index)

    if selected and str(selectionType).lower() != "rv":
        logger.warning("In-brain dipole selection is not implemented yet; selecting dipoles by residual variance only.")
    return selected


def _dipole_models(EEG: dict[str, Any]) -> list[dict[str, Any]]:
    raw = dipfit_record(EEG).get("model")
    records = struct_records(raw)
    if records is not None:
        return records
    return normalize_model_list(EEG)


__all__ = ["eeg_dipselect"]
