"""Plot cached STUDY spectrum measures."""

from __future__ import annotations

from typing import Any

from eegprep.functions.studyfunc._std_measureplot import std_measureplot


def std_specplot(STUDY: dict[str, Any], ALLEEG: list[dict[str, Any]] | None, *args: Any, **kwargs: Any):
    """Plot precomputed spectra grouped by the selected STUDY design.

    Pass one name or a list to ``subject`` to keep only those subjects for
    channels and clusters. EEGLAB ignores ``subject`` for clusters.
    """
    return std_measureplot(STUDY, ALLEEG, "spec", *args, **kwargs)


__all__ = ["std_specplot"]
