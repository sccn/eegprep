"""neuroscanio plugin ports."""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "loadcnt": ("eegprep.plugins.neuroscanio.loadcnt", "loadcnt"),
    "loadeeg": ("eegprep.plugins.neuroscanio.loadeeg", "loadeeg"),
    "pop_loadcnt": ("eegprep.plugins.neuroscanio.pop_loadcnt", "pop_loadcnt"),
    "pop_loadeeg": ("eegprep.plugins.neuroscanio.pop_loadeeg", "pop_loadeeg"),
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
