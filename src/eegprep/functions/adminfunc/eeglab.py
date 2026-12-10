"""EEGPrep EEGLAB-style GUI entry point."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

try:
    import eegprep_sample_data
except ImportError:  # The full extra installs it; a plain pip install eegprep does not.
    eegprep_sample_data = None

from eegprep.functions.adminfunc.logs import enable_eegprep_info_logging
from eegprep.functions.adminfunc.pop_editoptions import load_eegprep_options
from eegprep.functions.guifunc.main_window import build_main_window, open_main_window
from eegprep.functions.guifunc.session import EEGPrepSession, has_eeg_data
from eegprep.functions.popfunc.pop_loadset import pop_loadset

logger = logging.getLogger(__name__)

_WORKSPACE_NAMES = ("ALLEEG", "EEG", "CURRENTSET", "ALLCOM", "STUDY", "CURRENTSTUDY")
# The eegprep wheel leaves the sample recordings out to remain small. A source checkout has them in
# sample_data, and an installed EEGPrep gets them from the eegprep-sample-data package.
SAMPLE_DATA_DIR = Path(__file__).resolve().parents[4] / "sample_data"
SAMPLE_RECORDINGS = {"cont": "eeglab_data.set", "epoch": "eeglab_data_epochs_ica.set"}
SAMPLE_DATA_MISSING_MESSAGE = (
    "eeglab {mode}: the sample recording {filename} is not installed, so no dataset is loaded. "
    'Install the sample recordings with `pip install "eegprep[full]"`, or alone with '
    "`pip install eegprep-sample-data`. Or run "
    "`git clone https://github.com/sccn/eegprep` and then, in the new eegprep folder, "
    "`uv run eegprep-console {mode}`. You can also download {filename} and its .fdt file from "
    "https://github.com/sccn/eegprep/tree/develop/sample_data and open the .set file with "
    "File > Load existing dataset."
)


def _sample_recording(filename: str) -> Path | None:
    """Return the sample recording from the source checkout, else from eegprep-sample-data, else None."""
    folders = []
    # src/eegprep beside sample_data marks a source checkout, not an unrelated folder near an installed package.
    if (SAMPLE_DATA_DIR.parent / "src" / "eegprep").is_dir():
        folders.append(SAMPLE_DATA_DIR)
    if eegprep_sample_data is not None:
        folders.append(eegprep_sample_data.path())
    for folder in folders:
        sample = folder / filename
        if sample.is_file() and sample.with_suffix(".fdt").is_file():
            return sample
    return None


def load_sample_dataset(session: EEGPrepSession, mode: str) -> None:
    """Clear the session and load the ``"cont"`` or ``"epoch"`` sample recording, as ``eeglab cont`` does."""
    filename = SAMPLE_RECORDINGS[mode]
    sample = _sample_recording(filename)
    if session.ALLEEG or session.STUDY:
        session.clear_all()
    if sample is None:
        logger.warning(SAMPLE_DATA_MISSING_MESSAGE.format(mode=mode, filename=filename))
        return
    session.store_current(
        pop_loadset(sample), new=True, command=f"EEG = pop_loadset({str(sample)!r});", mark_saved=True
    )


def eeglab(
    onearg: str | None = None,
    *,
    session: EEGPrepSession | None = None,
    workspace: dict[str, Any] | None = None,
    show: bool = True,
    block: bool = False,
    all_menus: bool | None = None,
    include_plugins: bool = True,
    native_menu_bar: bool | None = None,
    native_file_dialogs: bool | None = None,
) -> Any:
    """Start the EEGPrep EEGLAB-style main window.

    Args:
        onearg: EEGLAB-like command. ``"nogui"`` returns a session only,
            ``"full"`` enables legacy/advanced menu items, ``"versions"``
            returns the package version string, and ``"redraw"`` restores the
            session window and refreshes its dataset display. ``"cont"`` and
            ``"epoch"`` clear all datasets, load the continuous or epoched
            sample recording, and show it in the session window.
        session: Optional existing GUI session.
        workspace: Namespace read by ``"redraw"`` for ``ALLEEG``, ``EEG``,
            ``CURRENTSET``, ``ALLCOM``, ``STUDY`` and ``CURRENTSTUDY``, as
            ``eeglab redraw`` reads the MATLAB workspace. A script passes
            ``globals()``. Redraw updates a visible main window or restores
            the supplied session's closed or minimized window. It opens a
            new window if it cannot find one for the session.
        show: Show the Qt window before returning.
        block: Enter the Qt event loop.
        all_menus: Override ``EEG_OPTIONS["option_allmenus"]``.
        include_plugins: Include plugin-contributed menus.
        native_menu_bar: Use the native macOS menu bar when ``True``. ``None``
            keeps EEGPrep's platform default; set ``False`` to keep menus in
            the window on macOS.
        native_file_dialogs: Override the global file-dialog option. ``True``
            uses platform-native pickers, ``False`` uses Qt pickers, and
            ``None`` follows ``EEG_OPTIONS["option_native_dialogs"]``.

    Returns:
        ``EEGPrepMainWindow`` by default, or ``EEGPrepSession`` for
        ``onearg="nogui"``.
    """
    if onearg == "versions":
        from eegprep import __version__

        return __version__
    if onearg == "nogui":
        return session or EEGPrepSession()
    reuse_window = onearg == "redraw" or onearg in SAMPLE_RECORDINGS
    window = open_main_window(session) if reuse_window else None
    gui_session = window.session if window is not None else session or EEGPrepSession()
    if onearg in SAMPLE_RECORDINGS:
        load_sample_dataset(gui_session, onearg)
    if onearg == "redraw" and workspace is not None:
        state = {key.lower(): workspace[key] for key in _WORKSPACE_NAMES if key in workspace}
        if not state.get("alleeg", gui_session.ALLEEG) and has_eeg_data(state.get("eeg")):
            # eeglab.m:1522-1523, 1681-1691: redraw stores an unstored EEG into empty ALLEEG and selects set 1.
            state["alleeg"] = [state["eeg"]]
            state["currentset"] = 1
        gui_session.apply_workspace_state(**state)
    if window is None:
        if session is None:
            load_eegprep_options()
        window = build_main_window(
            gui_session,
            all_menus=True if onearg == "full" else all_menus,
            include_plugins=include_plugins,
            native_menu_bar=native_menu_bar,
            native_file_dialogs=native_file_dialogs,
        )
        if block:
            return window.exec()
    else:
        window.refresh()
    if show:
        if reuse_window:
            window.bring_to_front()
        else:
            window.show()
    return window


def gui(
    onearg: str | None = None,
    *,
    session: EEGPrepSession | None = None,
    show: bool = True,
    block: bool = False,
    all_menus: bool | None = None,
    include_plugins: bool = True,
    native_menu_bar: bool | None = None,
    native_file_dialogs: bool | None = None,
) -> Any:
    """Start the EEGPrep GUI.

    This is the EEGPrep-first alias for :func:`eeglab`, which remains available
    for EEGLAB-compatible workflows.
    """
    return eeglab(
        onearg,
        session=session,
        show=show,
        block=block,
        all_menus=all_menus,
        include_plugins=include_plugins,
        native_menu_bar=native_menu_bar,
        native_file_dialogs=native_file_dialogs,
    )


def main(argv: list[str] | None = None) -> int:
    """Console-script entry point for ``eegprep-gui``."""
    parser = argparse.ArgumentParser(description="Launch the EEGPrep GUI.")
    parser.add_argument("--nogui", action="store_true", help="Initialize session state without opening a window")
    parser.add_argument(
        "--full",
        action="store_true",
        help="Also show EEGLAB's legacy menu items (option_allmenus), not needed for normal use",
    )
    parser.add_argument("--no-plugins", action="store_true", help="Hide plugin-contributed menu items")
    parser.add_argument(
        "--window-menu-bar",
        action="store_true",
        help="Keep menus inside the EEGPrep window instead of using the native macOS menu bar",
    )
    args = parser.parse_args(argv)
    if args.nogui:
        eeglab("nogui", show=False)
        return 0
    # Progress lines such as std_precomp's go to the terminal that started eegprep-gui.
    restore_logging = enable_eegprep_info_logging()
    try:
        eeglab(
            "full" if args.full else None,
            block=True,
            include_plugins=not args.no_plugins,
            native_menu_bar=False if args.window_menu_bar else None,
        )
    finally:
        restore_logging()
    return 0
