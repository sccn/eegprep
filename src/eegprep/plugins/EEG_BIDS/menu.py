"""EEG-BIDS plugin menu specs."""

from __future__ import annotations

from eegprep.functions.guifunc.menu_spec import MenuItemSpec, menu_item


def eeg_bids_import_items() -> tuple[MenuItemSpec, ...]:
    """Return File > Import data additions from the EEG-BIDS plugin."""
    return (menu_item("From BIDS folder structure", action="pop_importbids", separator=True, origin="plugin:eeg_bids"),)


def eeg_bids_tools_menu() -> MenuItemSpec:
    """Return the File > BIDS tools plugin submenu."""
    return menu_item(
        "BIDS tools",
        userdata="startup:on;study:on",
        separator=True,
        origin="plugin:eeg_bids",
        children=[
            menu_item("Import BIDS folder to STUDY", action="pop_importbids", origin="plugin:eeg_bids"),
            menu_item(
                "Edit BIDS task info",
                action="pop_taskinfo",
                userdata="study:on",
                separator=True,
                origin="plugin:eeg_bids",
            ),
            menu_item(
                "Edit BIDS participant info",
                action="pop_participantinfo",
                userdata="study:on",
                origin="plugin:eeg_bids",
            ),
            menu_item("Edit BIDS event info", action="pop_eventinfo", userdata="study:on", origin="plugin:eeg_bids"),
            menu_item(
                "Validate BIDS dataset",
                action="validate_bids",
                userdata="startup:on;study:on",
                separator=True,
                origin="plugin:eeg_bids",
            ),
        ],
    )
