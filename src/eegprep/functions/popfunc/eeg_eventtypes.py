"""Summarize event types in an EEG dataset."""

from __future__ import annotations

from collections import Counter
from typing import Any

from eegprep.functions.miscfunc.matlab_num2str import _matlab_num2str
from eegprep.functions.popfunc._event_utils import events_as_list


def eeg_eventtypes(EEG: dict[str, Any]) -> tuple[list[str], list[int]]:
    """Return event type names and counts, sorted by decreasing count.

    Ties follow EEGLAB's reverse-alphabetical ordering.
    """
    if not isinstance(EEG, dict):
        raise TypeError("EEG must be a dataset dictionary")
    if "event" not in EEG:
        raise ValueError("EEG.event field not found")
    counts = Counter(_matlab_num2str(event.get("type", "")) for event in events_as_list(EEG["event"]))
    ordered = sorted(counts, key=lambda value: (counts[value], value), reverse=True)
    return ordered, [counts[value] for value in ordered]


__all__ = ["eeg_eventtypes"]
