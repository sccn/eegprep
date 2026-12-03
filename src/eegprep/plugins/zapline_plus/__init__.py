"""Zapline-plus plugin port (line-noise removal)."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "clean_data_with_zapline_plus": (
        "eegprep.plugins.zapline_plus.clean_data_with_zapline_plus",
        "clean_data_with_zapline_plus",
    ),
    "find_next_noisefreq": ("eegprep.plugins.zapline_plus.find_next_noisefreq", "find_next_noisefreq"),
    "pop_zapline_plus": ("eegprep.plugins.zapline_plus.pop_zapline_plus", "pop_zapline_plus"),
    "zapline_plus": ("eegprep.plugins.zapline_plus.zapline_plus", "zapline_plus"),
    "zapline_plus_apply": ("eegprep.plugins.zapline_plus.zapline_plus", "zapline_plus_apply"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    try:
        module_name, attr_name = _LAZY_EXPORTS[name]
    except KeyError as exc:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
    value = getattr(import_module(module_name), attr_name)
    globals()[name] = value
    return value
