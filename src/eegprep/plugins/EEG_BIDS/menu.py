"""EEG-BIDS plugin menu specs."""

from __future__ import annotations

from eegprep.functions.guifunc.menu_spec import MenuItemSpec, menu_item


def eeg_bids_import_menu() -> MenuItemSpec:
    """Return the File > Import BIDS folder to STUDY plugin entry."""
    return menu_item(
        "Import BIDS folder to STUDY",
        action="pop_importbids",
        userdata="startup:on;study:on",
        separator=True,
        origin="plugin:eeg_bids",
    )
