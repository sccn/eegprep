"""neuroscanio plugin menu specs."""

from __future__ import annotations

from eegprep.functions.guifunc.menu_spec import MenuItemSpec, menu_item


def neuroscanio_import_menus() -> tuple[MenuItemSpec, ...]:
    """Return Neuroscan file import items for File > Import data."""
    return (
        menu_item(
            "From Neuroscan .CNT file",
            action="pop_loadcnt",
            separator=True,
            origin="plugin:neuroscanio",
        ),
        menu_item(
            "From Neuroscan .EEG file",
            action="pop_loadeeg",
            origin="plugin:neuroscanio",
        ),
    )
