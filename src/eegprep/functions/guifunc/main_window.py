"""PySide6 EEGLAB-style main window for EEGPrep."""

from __future__ import annotations

import asyncio
from decimal import Decimal, ROUND_HALF_UP
import ctypes
import ctypes.util
import logging
import sys
from collections import Counter
from collections.abc import Coroutine
from dataclasses import replace
from typing import Any

import numpy as np

from eegprep.extension_runtime import ExtensionRuntime
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.guifunc.eeglab_menu import eeglab_menus
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.menu_placeholders import is_placeholder_action
from eegprep.functions.guifunc.menu_spec import MenuItemSpec, menu_enabled
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.guifunc.theme import (
    EEGLAB_BACKGROUND,
    EEGLAB_TEXT,
    eeglab_floating_dialog_stylesheet,
    set_window_stylesheet,
)
from eegprep.functions.guifunc.warndlg2 import warndlg2

try:  # pragma: no cover - optional GUI dependency
    from PySide6 import QtCore, QtGui, QtWidgets
except ImportError:  # pragma: no cover - optional GUI dependency
    QtCore = None
    QtGui = None
    QtWidgets = None


BACKEEGLABCOLOR = EEGLAB_BACKGROUND
GUITEXTCOLOR = EEGLAB_TEXT
PLUGINMENUCOLOR = "#800080"
APP_NAME = "EEGPrep"
_MACOS_MENU_BRANDING_RETRY_MS = 100
COMING_SOON_SUFFIX = " (coming soon)"
COMING_SOON_TOOLTIP = "This workflow is not available in EEGPrep yet."
logger = logging.getLogger(__name__)


def _require_qt() -> tuple[Any, Any, Any]:
    if QtCore is None or QtGui is None or QtWidgets is None:
        raise RuntimeError(
            "PySide6 is required for the EEGPrep main window. Install it with "
            "`pip install -e .[gui]` or `pip install eegprep[gui]`."
        )
    return QtCore, QtGui, QtWidgets


class EEGPrepMainWindow:
    """EEGLAB-like main window backed by an :class:`EEGPrepSession`."""

    def __init__(
        self,
        session: EEGPrepSession | None = None,
        *,
        all_menus: bool | None = None,
        include_plugins: bool = True,
        extension_runtime: ExtensionRuntime | None = None,
        native_menu_bar: bool | None = None,
        native_file_dialogs: bool | None = None,
    ) -> None:
        qt_core, qt_gui, qt_widgets = _require_qt()
        self._qt_core = qt_core
        self._qt_gui = qt_gui
        self._qt_widgets = qt_widgets
        _prepare_application_branding(qt_core)
        self.app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
        self.app.setApplicationName(APP_NAME)
        self.app.setApplicationDisplayName(APP_NAME)
        self.session = session or EEGPrepSession()
        self.all_menus = bool(EEG_OPTIONS.get("option_allmenus", 0)) if all_menus is None else bool(all_menus)
        self._menu_option = bool(EEG_OPTIONS["option_allmenus"])
        self.include_plugins = include_plugins
        self.extension_runtime = (
            extension_runtime
            if include_plugins and extension_runtime is not None
            else ExtensionRuntime.discover(include_plugins=include_plugins)
        )
        self.window = qt_widgets.QMainWindow()
        self.window.setObjectName(APP_NAME)
        self.window.eegprep_main_window = self  # read back by open_main_window()
        self.window.setWindowTitle(APP_NAME)
        self.window.resize(520, 380)
        self.window.setMinimumSize(460, 340)
        set_window_stylesheet(self.window, _main_window_stylesheet())
        use_native_menu_bar = sys.platform == "darwin" if native_menu_bar is None else bool(native_menu_bar)
        self.window.menuBar().setNativeMenuBar(use_native_menu_bar)
        self.dispatcher = MenuActionDispatcher(
            self.session,
            refresh=self.refresh,
            native_file_dialogs=native_file_dialogs,
            extension_runtime=self.extension_runtime,
            reload_extensions=self.reload_extensions,
        )
        self._async_menu_tasks: set[asyncio.Task[None]] = set()
        self._menu_refs: list[Any] = []
        self._build_central_widget()
        self.refresh()

    def show(self) -> "EEGPrepMainWindow":
        """Show the main window and return ``self``."""
        self.window.show()
        self.window.raise_()
        self._queue_application_branding()
        return self

    def bring_to_front(self) -> None:
        """Restore the window and give it focus when redraw is requested from the console."""
        if self.window.isMinimized():
            self.window.setWindowState(self.window.windowState() & ~self._qt_core.Qt.WindowState.WindowMinimized)
        self.show()
        if self.app.platformName() == "cocoa":
            # Qt can focus the window within EEGPrep while the terminal remains the active macOS app.
            runtime = _macos_objc_runtime()
            if runtime is not None:
                _objc_msg_send(runtime, None, ctypes.c_bool)(
                    _macos_shared_application(runtime), _objc_selector(runtime, "activateIgnoringOtherApps:"), True
                )
        self.window.activateWindow()

    def exec(self) -> int:
        """Show the window and run the Qt event loop."""
        self.show()
        return self.app.exec()

    def reload_extensions(self) -> ExtensionRuntime:
        """Discover the installed plugins again, after one was installed or removed."""
        self.extension_runtime = ExtensionRuntime.discover(include_plugins=self.include_plugins)
        return self.extension_runtime

    def refresh(self) -> None:
        """Refresh menus and summary text from session state."""
        option = bool(EEG_OPTIONS["option_allmenus"])
        if option != self._menu_option:
            self.all_menus = option
            self._menu_option = option
        self._build_menus()
        self._update_summary()

    def menu_inventory(self) -> list[dict[str, Any]]:
        """Return an inventory of the rendered Qt menu tree."""
        return [_action_inventory(action) for action in self.window.menuBar().actions()]

    def open_menu(self, label: str) -> Any:
        """Open a top-level menu for deterministic screenshot capture."""
        for action in self.window.menuBar().actions():
            if action.text() == label and action.menu() is not None:
                menu = action.menu()
                pos = self.window.menuBar().actionGeometry(action).bottomLeft()
                menu.popup(self.window.menuBar().mapToGlobal(pos))
                self.app.processEvents()
                return menu
        raise ValueError(f"No top-level menu labeled {label!r}")

    def _build_central_widget(self) -> None:
        qt_core, _qt_gui, qt_widgets = self._qt_core, self._qt_gui, self._qt_widgets
        central = qt_widgets.QWidget()
        central.setObjectName("main_panel")
        outer = qt_widgets.QVBoxLayout(central)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(0)

        frame = qt_widgets.QFrame()
        frame.setObjectName("eegprep_frame")
        frame.setFrameShape(qt_widgets.QFrame.Box)
        frame.setFrameShadow(qt_widgets.QFrame.Plain)
        frame_layout = qt_widgets.QVBoxLayout(frame)
        frame_layout.setContentsMargins(30, 4, 14, 6)
        frame_layout.setSpacing(1)

        self.heading = qt_widgets.QLabel("No current dataset")
        self.heading.setObjectName("win0")
        self.heading.setAlignment(qt_core.Qt.AlignLeft)
        _configure_eeglab_label(self.heading, qt_widgets)
        frame_layout.addWidget(self.heading)

        self.stack = qt_widgets.QStackedWidget()
        frame_layout.addWidget(self.stack, 1)

        startup = qt_widgets.QWidget()
        startup_layout = qt_widgets.QVBoxLayout(startup)
        startup_layout.setContentsMargins(0, 3, 0, 0)
        startup_layout.setSpacing(0)
        self.startup_labels = []
        for index, line in enumerate(_startup_lines()):
            label = qt_widgets.QLabel(line)
            label.setObjectName("startup_title" if index == 0 else "startup_line")
            _configure_eeglab_label(label, qt_widgets)
            self.startup_labels.append(label)
            # eeglab.m lays out the startup rows across the full figure height.
            startup_layout.addWidget(label, 1)
        self.stack.addWidget(startup)

        data_panel = qt_widgets.QWidget()
        data_layout = qt_widgets.QGridLayout(data_panel)
        data_layout.setContentsMargins(0, 3, 0, 0)
        data_layout.setHorizontalSpacing(10)
        data_layout.setVerticalSpacing(0)
        self.file_label = qt_widgets.QLabel("")
        self.file_label.setObjectName("win1")
        _configure_eeglab_label(self.file_label, qt_widgets)
        data_layout.addWidget(self.file_label, 0, 0, 1, 2)
        self.name_labels = []
        self.value_labels = []
        for row in range(12):
            name_label = qt_widgets.QLabel("")
            value_label = qt_widgets.QLabel("")
            name_label.setObjectName(f"win{row + 2}")
            value_label.setObjectName(f"val{row + 2}")
            _configure_eeglab_label(name_label, qt_widgets)
            _configure_eeglab_label(value_label, qt_widgets)
            self.name_labels.append(name_label)
            self.value_labels.append(value_label)
            data_layout.addWidget(name_label, row + 1, 0)
            data_layout.addWidget(value_label, row + 1, 1)
        data_layout.setColumnStretch(0, 1)
        data_layout.setColumnStretch(1, 1)
        self.stack.addWidget(data_panel)

        outer.addWidget(frame)
        self.window.setCentralWidget(central)

    def _build_menus(self) -> None:
        menubar = self.window.menuBar()
        kept: list[Any] = []
        statuses = self.session.menu_statuses()
        specs = self._current_menu_specs()
        if not menubar.actions():
            for spec in specs:
                self._add_top_menu(menubar, spec, statuses, kept)
        else:
            for action, spec in zip(menubar.actions(), specs):
                menu = action.menu()
                kept.append(menu)
                _set_menu_enabled(menu, action, menu_enabled(spec, statuses))
                self._refresh_menu(menu, spec.children, statuses, kept)
        self._menu_refs = kept
        _set_macos_application_menu_title(APP_NAME)

    def _refresh_menu(self, menu: Any, specs: tuple[MenuItemSpec, ...], statuses: set[str], kept: list[Any]) -> None:
        actions = [action for action in menu.actions() if not action.isSeparator()]
        keys = [(action.property("eegprep_label"), action.data()) for action in actions]
        if keys != [(spec.label, spec.action) for spec in specs]:
            for action in actions:
                if action.menu() is not None:
                    action.menu().deleteLater()
            menu.clear()
            for spec in specs:
                self._add_menu_item(menu, spec, statuses, kept)
            return
        for action, spec in zip(actions, specs):
            submenu = action.menu()
            if submenu is not None:
                kept.append(submenu)
                _set_menu_enabled(submenu, action, menu_enabled(spec, statuses))
                self._refresh_menu(submenu, spec.children, statuses, kept)
            else:
                action.setEnabled(menu_enabled(spec, statuses) and not _is_coming_soon_item(spec))
                action.setCheckable(spec.checked or bool(spec.action and spec.action.startswith("retrieve_dataset:")))
                action.setChecked(spec.checked)

    def _apply_application_branding(self) -> None:
        self.app.setApplicationName(APP_NAME)
        self.app.setApplicationDisplayName(APP_NAME)
        _set_macos_bundle_name(APP_NAME)
        _set_macos_process_name(APP_NAME)
        _set_macos_application_menu_title(APP_NAME)

    def _queue_application_branding(self) -> None:
        self._apply_application_branding()
        self._qt_core.QTimer.singleShot(0, self._apply_application_branding)
        # Cocoa can populate or rewrite the native application menu after
        # QMainWindow.show() returns or after native file dialogs close, so
        # the first pass may have no app-menu item to rename. Keep the retry
        # short and idempotent.
        self._qt_core.QTimer.singleShot(
            _MACOS_MENU_BRANDING_RETRY_MS,
            self._apply_application_branding,
        )

    def _dispatch_menu_action(self, action_id: str) -> None:
        try:
            pending = self.dispatcher.dispatch_gui(action_id, self.window)
            if pending is not None:
                self._schedule_async_menu_action(action_id, pending)
        finally:
            self._queue_application_branding()

    def _schedule_async_menu_action(self, action_id: str, coroutine: Coroutine[Any, Any, None]) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            # Exceptions cannot propagate out of a Qt slot, so tell the user directly.
            coroutine.close()
            warndlg2(
                f"Cannot run {action_id}: it waits for an asynchronous backend, and no asyncio event loop is running.",
                APP_NAME,
                parent=self.window,
            )
            return
        task = loop.create_task(coroutine)
        # The loop keeps only weak references to tasks; hold this one until it finishes.
        self._async_menu_tasks.add(task)
        task.add_done_callback(self._finish_async_menu_action)

    def _finish_async_menu_action(self, task: asyncio.Task[None]) -> None:
        self._async_menu_tasks.discard(task)
        if task.cancelled():
            return
        # The dispatcher already shows action errors to the user; anything that
        # reaches here escaped that handling, so record it instead of losing it.
        exception = task.exception()
        if exception is not None:
            logger.error("Asynchronous EEGPrep GUI menu action failed: %s", exception, exc_info=exception)

    def _current_menu_specs(self) -> tuple[MenuItemSpec, ...]:
        specs = []
        for spec in eeglab_menus(
            all_menus=self.all_menus,
            include_plugins=self.include_plugins,
            extension_runtime=self.extension_runtime,
        ):
            if spec.label == "Datasets":
                spec = spec.with_children(self._dataset_menu_items())
                if self.session.dataset_summaries():
                    spec = replace(spec, userdata="study:on")
            specs.append(spec)
        return tuple(specs)

    def _dataset_menu_items(self) -> tuple[MenuItemSpec, ...]:
        summaries = self.session.dataset_summaries()
        if not summaries:
            return (MenuItemSpec("Select multiple datasets", action="select_multiple_datasets", separator=True),)
        study_selected = self.session.CURRENTSTUDY == 1 and bool(self.session.STUDY)
        items = [
            MenuItemSpec(
                label,
                action=f"retrieve_dataset:{index}",
                userdata="study:on",
                enabled=True,
                checked=selected and not study_selected,
            )
            for index, label, selected in summaries
        ]
        items.append(
            MenuItemSpec(
                "Select multiple datasets", action="select_multiple_datasets", userdata="study:on", separator=True
            )
        )
        if self.session.STUDY:
            items.append(
                MenuItemSpec(
                    "Select the study set",
                    action="select_study_set",
                    userdata="study:on",
                    separator=True,
                    checked=study_selected,
                )
            )
        return tuple(items)

    def _add_top_menu(self, menubar: Any, spec: MenuItemSpec, statuses: set[str], kept: list[Any]) -> Any:
        menu = self._qt_widgets.QMenu(spec.label, menubar)
        menu.setToolTipsVisible(True)
        menubar.addMenu(menu)
        kept.append(menu)
        action = menu.menuAction()
        _apply_action_metadata(action, spec, self._qt_gui)
        _set_menu_enabled(menu, action, menu_enabled(spec, statuses))
        if spec.tag:
            menu.setObjectName(spec.tag)
        for child in spec.children:
            self._add_menu_item(menu, child, statuses, kept)
        return action

    def _add_menu_item(self, menu: Any, spec: MenuItemSpec, statuses: set[str], kept: list[Any]) -> Any:
        if spec.separator:
            menu.addSeparator()
        if spec.children:
            submenu = self._qt_widgets.QMenu(spec.label, menu)
            submenu.setToolTipsVisible(True)
            menu.addMenu(submenu)
            kept.append(submenu)
            if spec.tag:
                submenu.setObjectName(spec.tag)
            action = submenu.menuAction()
            _apply_action_metadata(action, spec, self._qt_gui)
            _set_menu_enabled(submenu, action, menu_enabled(spec, statuses))
            if spec.origin != "core":
                action.setIconText(spec.label)
            for child in spec.children:
                self._add_menu_item(submenu, child, statuses, kept)
            return action
        coming_soon = _is_coming_soon_item(spec)
        action = menu.addAction(_display_menu_label(spec))
        _apply_action_metadata(action, spec, self._qt_gui)
        if coming_soon:
            _mark_coming_soon_action(action)
        action.setEnabled(menu_enabled(spec, statuses) and not coming_soon)
        if spec.checked:
            action.setCheckable(True)
            action.setChecked(True)
        if spec.action and not coming_soon:
            action.triggered.connect(
                lambda _checked=False, action_id=spec.action: self._dispatch_menu_action(action_id)
            )
        if spec.origin != "core":
            action.setProperty("eegprep_plugin", True)
        return action

    def _update_summary(self) -> None:
        statuses = self.session.menu_statuses()
        if "startup" in statuses and not self.session.CURRENTSET:
            self.stack.setCurrentIndex(0)
            self.heading.setText("No current dataset")
            return
        self.stack.setCurrentIndex(1)
        title, file_line, rows = _summary_for_session(self.session)
        self.heading.setText(title)
        self.file_label.setText(file_line)
        for index, (name_label, value_label) in enumerate(zip(self.name_labels, self.value_labels)):
            if index < len(rows):
                name, value = rows[index]
                name_label.setText(name)
                value_label.setText(value)
                name_label.show()
                value_label.show()
            else:
                name_label.clear()
                value_label.clear()
                name_label.hide()
                value_label.hide()


def build_main_window(
    session: EEGPrepSession | None = None,
    *,
    all_menus: bool | None = None,
    include_plugins: bool = True,
    extension_runtime: ExtensionRuntime | None = None,
    native_menu_bar: bool | None = None,
    native_file_dialogs: bool | None = None,
) -> EEGPrepMainWindow:
    """Build an EEGPrep main window without entering the Qt event loop."""
    return EEGPrepMainWindow(
        session=session,
        all_menus=all_menus,
        include_plugins=include_plugins,
        extension_runtime=extension_runtime,
        native_menu_bar=native_menu_bar,
        native_file_dialogs=native_file_dialogs,
    )


def open_main_window(session: EEGPrepSession | None = None) -> EEGPrepMainWindow | None:
    """Find a visible main window, or a closed window retained by the requested session."""
    _qt_core, _qt_gui, qt_widgets = _require_qt()
    app = qt_widgets.QApplication.instance()
    if app is None:
        return None
    closed = None
    for widget in app.topLevelWidgets():
        window = getattr(widget, "eegprep_main_window", None)
        if window is None or (session is not None and window.session is not session):
            continue
        if widget.isVisible():
            return window
        if session is not None:
            closed = window
    return closed


def _summary_for_session(session: EEGPrepSession) -> tuple[str, str, list[tuple[str, str]]]:
    eeg = session.current_eeg()
    if session.CURRENTSTUDY == 1 and session.STUDY:
        study = session.STUDY
        # Deleted datasets leave empty ALLEEG slots; they are not datasets of the STUDY.
        datasets = [dataset for dataset in session.ALLEEG if dataset]
        return (
            f"STUDY set: {study.get('name', '')}",
            _short_file_line("Study filename", study.get("filepath", ""), study.get("filename", "")),
            [
                ("Study task name", str(study.get("task", ""))),
                ("Nb of subjects", str(max(1, len(study.get("subject", []) or [])))),
                ("Nb of conditions", _per_subject_count(study.get("condition", []) or [])),
                ("Nb of sessions", _per_subject_count(study.get("session", []) or [])),
                ("Nb of groups", _per_subject_count(study.get("group", []) or [])),
                ("Epoch consistency", _epoch_consistency(datasets)),
                ("Channels per frame", _unique_values(datasets, "nbchan")),
                ("Channel locations", _study_channel_locations(datasets)),
                ("Clusters", str(len(study.get("cluster", []) or []))),
                ("Status", _study_status(datasets)),
                ("Total size (Mb)", _size_mb(datasets)),
            ],
        )
    if isinstance(eeg, list) and len(eeg) > 1:
        indices = ",".join(str(index) for index in session.CURRENTSET)
        return (
            f"Datasets {indices}",
            "Groupname: -(soon)-",
            [
                ("Number of datasets", str(len(eeg))),
                ("Dataset type", _dataset_type(eeg)),
                ("Epoch consistency", _epoch_consistency(eeg)),
                ("Channels per frame", _unique_values(eeg, "nbchan")),
                ("Channel consistency", _channel_consistency(eeg)),
                ("Channel locations", _study_channel_locations(eeg)),
                ("Events (total)", str(sum(_collection_len(item.get("event")) for item in eeg))),
                ("Sampling rate (Hz)", _unique_values(eeg, "srate")),
                ("ICA weights", _ica_weight_state(eeg)),
                ("Identical ICA", _identical_ica(eeg)),
                ("Total size (Mb)", _size_mb(eeg)),
            ],
        )
    if isinstance(eeg, list):
        eeg = eeg[0] if eeg else {}
    setname = str(eeg.get("setname") or "(no dataset name)")
    prefix = f"#{session.CURRENTSET[0]}: " if session.CURRENTSET else ""
    limits = [float(eeg.get(key, 0) or 0) for key in ("xmin", "xmax")]
    integral_limits = all(value.is_integer() for value in limits)
    rows = [
        ("Channels per frame", str(int(eeg.get("nbchan", 0) or 0))),
        ("Frames per epoch", str(int(eeg.get("pnts", 0) or 0))),
        ("Epochs", str(int(eeg.get("trials", 0) or 0))),
        ("Events", "none" if _collection_len(eeg.get("event")) == 0 else str(_collection_len(eeg.get("event")))),
        ("Sampling rate (Hz)", str(int(round(float(eeg.get("srate", 0) or 0))))),
        ("Epoch start (sec)", _format_time(limits[0], integral_limits)),
        ("Epoch end (sec)", _format_time(limits[1], integral_limits)),
        ("Reference", _reference_state(eeg)),
        ("Channel locations", _channel_location_state(eeg)),
        ("ICA weights", _yes_no(not _empty_array(eeg.get("icasphere")))),
        ("Dataset size (Mb)", _size_mb(eeg)),
    ]
    return (
        prefix + _truncate(setname, 31),
        _short_file_line("Filename", eeg.get("filepath", ""), eeg.get("filename", "")),
        rows,
    )


def _startup_lines() -> list[str]:
    return [
        "Suggested steps to get started",
        '- Create a new or load an existing dataset:',
        '   Use "File > Import data"           (new)',
        '   Or  "File > Load existing dataset" (load)',
        "   (find tutorial data in sample_data folder)",
        "- If newly imported raw dataset",
        '  "Edit > Channel locations" (look up locations)',
        '  "File > Import event info" (for continuous data)',
        '- Filter data: "Tools > Filter data"',
        '- Reject data: "Tools > Reject data by eye"',
        '- Run ICA: "Tools > Run ICA" (can take time)',
        '- Reject by ICA: "Tools > Reject data using ICA"',
        '- Epoch data: "Tools > Extract epochs"',
        '- Plot ERP: "Plot > Channel ERP > In scalp array"',
    ]


def _main_window_stylesheet() -> str:
    return f"""
    QMainWindow, QWidget#main_panel {{
        background: {BACKEEGLABCOLOR};
        color: {GUITEXTCOLOR};
    }}
    QWidget#main_panel QLabel {{
        background: transparent;
        color: {GUITEXTCOLOR};
        font-family: "Courier New", Courier, monospace;
        font-size: 13px;
    }}
    QWidget#main_panel QLabel#win0 {{
        font-weight: bold;
        font-size: 16px;
    }}
    QWidget#main_panel QLabel#startup_title {{
        font-weight: bold;
    }}
    QMenuBar {{
        background: #dce8ff;
        border-bottom: 1px solid #7f8fb4;
        color: {GUITEXTCOLOR};
    }}
    QMenuBar::item {{
        background: transparent;
        color: {GUITEXTCOLOR};
        padding: 4px 10px;
    }}
    QMenuBar::item:selected {{
        background: #c6d9ff;
    }}
    QMenuBar::item:disabled {{
        background: transparent;
        color: #64708f;
    }}
    QMenuBar::item:disabled:selected {{
        background: transparent;
        color: #64708f;
    }}
    QFrame#eegprep_frame {{
        border: 1px solid #777777;
        background: {BACKEEGLABCOLOR};
    }}
    """ + eeglab_floating_dialog_stylesheet()


def _configure_eeglab_label(label: Any, qt_widgets: Any) -> None:
    label.setMinimumWidth(0)
    label.setSizePolicy(qt_widgets.QSizePolicy.Ignored, qt_widgets.QSizePolicy.Fixed)


def _prepare_application_branding(qt_core: Any) -> None:
    qt_core.QCoreApplication.setApplicationName(APP_NAME)
    _set_macos_bundle_name(APP_NAME)
    _set_macos_process_name(APP_NAME)


def _set_macos_process_name(name: str) -> None:
    runtime = _macos_objc_runtime()
    if runtime is None:
        return
    ctypes, _objc, foundation = runtime
    process_info = _objc_msg_send(runtime, ctypes.c_void_p)(
        _objc_class(runtime, "NSProcessInfo"),
        _objc_selector(runtime, "processInfo"),
    )
    if not process_info:
        return
    ns_name = _macos_nsstring(runtime, name)
    if not ns_name:
        return
    try:
        _objc_msg_send(runtime, None, ctypes.c_void_p)(
            process_info,
            _objc_selector(runtime, "setProcessName:"),
            ns_name,
        )
    finally:
        foundation.CFRelease(ns_name)


def _set_macos_bundle_name(name: str) -> None:
    runtime = _macos_objc_runtime()
    if runtime is None:
        return
    ctypes, _objc, foundation = runtime
    bundle = _objc_msg_send(runtime, ctypes.c_void_p)(
        _objc_class(runtime, "NSBundle"),
        _objc_selector(runtime, "mainBundle"),
    )
    if not bundle:
        return
    info = _objc_msg_send(runtime, ctypes.c_void_p)(bundle, _objc_selector(runtime, "infoDictionary"))
    if not info:
        return
    ns_name = _macos_nsstring(runtime, name)
    ns_bundle_name = _macos_nsstring(runtime, "CFBundleName")
    ns_bundle_display_name = _macos_nsstring(runtime, "CFBundleDisplayName")
    if not ns_name or not ns_bundle_name or not ns_bundle_display_name:
        for value in (ns_name, ns_bundle_name, ns_bundle_display_name):
            if value:
                foundation.CFRelease(value)
        return
    try:
        set_object = _objc_msg_send(runtime, None, ctypes.c_void_p, ctypes.c_void_p)
        set_object(info, _objc_selector(runtime, "setObject:forKey:"), ns_name, ns_bundle_name)
        set_object(info, _objc_selector(runtime, "setObject:forKey:"), ns_name, ns_bundle_display_name)
    finally:
        foundation.CFRelease(ns_name)
        foundation.CFRelease(ns_bundle_name)
        foundation.CFRelease(ns_bundle_display_name)


def _macos_process_name() -> str | None:
    runtime = _macos_objc_runtime()
    if runtime is None:
        return None
    ctypes, _objc, _foundation = runtime
    process_info = _objc_msg_send(runtime, ctypes.c_void_p)(
        _objc_class(runtime, "NSProcessInfo"),
        _objc_selector(runtime, "processInfo"),
    )
    name = _objc_msg_send(runtime, ctypes.c_void_p)(process_info, _objc_selector(runtime, "processName"))
    if not name:
        return None
    text = _objc_msg_send(runtime, ctypes.c_char_p)(name, _objc_selector(runtime, "UTF8String"))
    return None if text is None else text.decode()


def _set_macos_application_menu_title(name: str) -> None:
    runtime = _macos_objc_runtime()
    if runtime is None:
        return
    menu_item = _macos_application_menu_item(runtime)
    if not menu_item:
        return
    _ctypes, _objc, _foundation = runtime
    _set_macos_object_title(runtime, menu_item, name)
    submenu = _objc_msg_send(runtime, _ctypes.c_void_p)(menu_item, _objc_selector(runtime, "submenu"))
    if submenu:
        _set_macos_object_title(runtime, submenu, name)


def _set_macos_object_title(runtime: tuple[Any, Any, Any], target: Any, name: str) -> None:
    _ctypes, _objc, foundation = runtime
    ns_name = _macos_nsstring(runtime, name)
    if not ns_name:
        return
    try:
        _objc_msg_send(runtime, None, _ctypes.c_void_p)(
            target,
            _objc_selector(runtime, "setTitle:"),
            ns_name,
        )
    finally:
        foundation.CFRelease(ns_name)


def _macos_application_menu_title() -> str | None:
    runtime = _macos_objc_runtime()
    if runtime is None:
        return None
    ctypes, _objc, _foundation = runtime
    menu_item = _macos_application_menu_item(runtime)
    if not menu_item:
        return None
    title = _objc_msg_send(runtime, ctypes.c_void_p)(menu_item, _objc_selector(runtime, "title"))
    if not title:
        return None
    text = _objc_msg_send(runtime, ctypes.c_char_p)(title, _objc_selector(runtime, "UTF8String"))
    return None if text is None else text.decode()


def _macos_shared_application(runtime: tuple[Any, Any, Any]) -> Any:
    return _objc_msg_send(runtime, ctypes.c_void_p)(
        _objc_class(runtime, "NSApplication"),
        _objc_selector(runtime, "sharedApplication"),
    )


def _macos_application_menu_item(runtime: tuple[Any, Any, Any]) -> Any:
    app = _macos_shared_application(runtime)
    menu = _objc_msg_send(runtime, ctypes.c_void_p)(app, _objc_selector(runtime, "mainMenu"))
    if not menu:
        return None
    return _objc_msg_send(runtime, ctypes.c_void_p, ctypes.c_long)(
        menu,
        _objc_selector(runtime, "itemAtIndex:"),
        0,
    )


def _macos_objc_runtime() -> tuple[Any, Any, Any] | None:
    if sys.platform != "darwin":
        return None
    try:
        objc_path = ctypes.util.find_library("objc")
        foundation_path = ctypes.util.find_library("Foundation")
        if objc_path is None or foundation_path is None:
            return None
        objc = ctypes.cdll.LoadLibrary(objc_path)
        foundation = ctypes.cdll.LoadLibrary(foundation_path)
    except Exception:
        return None
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    foundation.CFStringCreateWithCString.restype = ctypes.c_void_p
    foundation.CFStringCreateWithCString.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32]
    foundation.CFRelease.restype = None
    foundation.CFRelease.argtypes = [ctypes.c_void_p]
    return ctypes, objc, foundation


def _objc_class(runtime: tuple[Any, Any, Any], name: str) -> Any:
    _ctypes, objc, _foundation = runtime
    return objc.objc_getClass(name.encode("utf-8"))


def _objc_selector(runtime: tuple[Any, Any, Any], name: str) -> Any:
    _ctypes, objc, _foundation = runtime
    return objc.sel_registerName(name.encode("utf-8"))


def _objc_msg_send(runtime: tuple[Any, Any, Any], restype: Any, *argtypes: Any) -> Any:
    ctypes, objc, _foundation = runtime
    prototype = ctypes.CFUNCTYPE(restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes)
    return prototype(("objc_msgSend", objc))


def _macos_nsstring(runtime: tuple[Any, Any, Any], text: str) -> Any:
    _ctypes, _objc, foundation = runtime
    utf8 = 0x08000100
    return foundation.CFStringCreateWithCString(None, text.encode("utf-8"), utf8)


def _apply_action_metadata(action: Any, spec: MenuItemSpec, qt_gui: Any) -> None:
    action.setMenuRole(qt_gui.QAction.MenuRole.NoRole)
    action.setObjectName(spec.tag or spec.action or spec.label)
    action.setProperty("eegprep_label", spec.label)
    action.setProperty("eegprep_tag", spec.tag or "")
    action.setProperty("eegprep_separator", bool(spec.separator))
    action.setProperty("eegprep_origin", spec.origin)
    action.setProperty("eegprep_checked", bool(spec.checked))
    if spec.action:
        action.setData(spec.action)
    if spec.tooltip:
        action.setToolTip(spec.tooltip)
        action.setStatusTip(spec.tooltip)


def _set_menu_enabled(menu: Any | None, action: Any, enabled: bool) -> None:
    action.setEnabled(enabled)
    if menu is not None:
        menu.setEnabled(enabled)


def _is_coming_soon_item(spec: MenuItemSpec) -> bool:
    return bool(spec.action and not spec.children and is_placeholder_action(spec.action))


def _display_menu_label(spec: MenuItemSpec) -> str:
    if _is_coming_soon_item(spec):
        return f"{spec.label}{COMING_SOON_SUFFIX}"
    return spec.label


def _mark_coming_soon_action(action: Any) -> None:
    action.setProperty("eegprep_implementation_state", "coming_soon")
    action.setToolTip(COMING_SOON_TOOLTIP)
    action.setStatusTip(COMING_SOON_TOOLTIP)
    font = action.font()
    font.setItalic(True)
    action.setFont(font)


def _action_inventory(action: Any) -> dict[str, Any]:
    menu = action.menu()
    children = (
        [_action_inventory(child) for child in menu.actions() if not child.isSeparator()] if menu is not None else []
    )
    return {
        "label": action.text(),
        "source_label": str(action.property("eegprep_label") or action.text()),
        "enabled": action.isEnabled(),
        "implementation_state": str(action.property("eegprep_implementation_state") or "implemented"),
        "separator": bool(action.property("eegprep_separator")),
        "checked": action.isChecked(),
        "tag": str(action.property("eegprep_tag") or ""),
        "children": children,
    }


def _short_file_line(label: str, filepath: Any, filename: Any) -> str:
    path = "/".join(part for part in (str(filepath or ""), str(filename or "")) if part)
    if not path:
        return f"{label}: none"
    return f"{label}: ...{path[-26:]}" if len(path) > 26 else f"{label}: {path}"


def _truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[: max_chars - 3] + "..."


def _format_time(value: float, integral: bool) -> str:
    return str(int(value)) if integral else f"{value:6.3f}"


def _reference_state(eeg: dict[str, Any]) -> str:
    chanlocs = _as_list(eeg.get("chanlocs"))
    refs = Counter(_display_scalar(chan.get("ref")) for chan in chanlocs if isinstance(chan, dict))
    return (max(sorted(refs), key=refs.get) or "unknown") if refs else "unknown"


def _channel_location_state(eeg: dict[str, Any]) -> str:
    chanlocs = _as_list(eeg.get("chanlocs"))
    if not chanlocs:
        return "No"
    if all(isinstance(chan, dict) and not _has_value(chan.get("theta")) for chan in chanlocs):
        return "No (labels only)"
    return "Yes"


def _has_value(value: Any) -> bool:
    if isinstance(value, np.ndarray):
        return value.size > 0
    if value is None or value == "":
        return False
    return True


def _display_scalar(value: Any) -> str:
    if isinstance(value, (list, tuple)) and not value:
        return ""
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        if value.size == 1:
            return str(value.item())
        return str(value.tolist())
    return "" if value in (None, "") else str(value)


def _dataset_type(eeg_list: list[dict[str, Any]]) -> str:
    trials = {int(eeg.get("trials", 1) or 1) for eeg in eeg_list}
    if trials == {1}:
        return "continuous"
    if 1 in trials:
        return "epoched and continuous"
    return "epoched"


def _unique_values(eeg_list: list[dict[str, Any]], key: str) -> str:
    return ", ".join(_format_scalar(value) for value in sorted({eeg.get(key, "") for eeg in eeg_list}))


def _format_scalar(value: Any) -> str:
    if isinstance(value, (int, float)) and float(value) == round(float(value)):
        return str(int(value))
    return str(value)


def _per_subject_count(values: Any) -> str:
    return f"{max(1, len(values))} per subject"


def _epoch_consistency(eeg_list: list[dict[str, Any]]) -> str:
    trials = {int(eeg.get("trials", 1) or 1) for eeg in eeg_list}
    if trials == {1}:
        return "no"
    return "yes" if len(trials) == 1 else "no"


def _channel_consistency(eeg_list: list[dict[str, Any]]) -> str:
    return "yes" if len({int(eeg.get("nbchan", 0) or 0) for eeg in eeg_list}) == 1 else "no"


def _study_channel_locations(eeg_list: list[dict[str, Any]]) -> str:
    states = {_channel_location_state(eeg).lower().startswith("yes") for eeg in eeg_list}
    if states == {True}:
        return "yes"
    if states == {False}:
        return "no"
    return "mixed, yes and no"


def _identical_ica(eeg_list: list[dict[str, Any]]) -> str:
    if not eeg_list:
        return "no"
    first_weights = eeg_list[0].get("icaweights")
    if _empty_array(first_weights):
        return "no"
    for eeg in eeg_list[1:]:
        weights = eeg.get("icaweights")
        if _empty_array(weights):
            return "no"
        if isinstance(first_weights, np.ndarray) and isinstance(weights, np.ndarray):
            if not np.array_equal(first_weights, weights):
                return "no"
        elif first_weights != weights:
            return "no"
    return "yes"


def _ica_weight_state(eeg_list: list[dict[str, Any]]) -> str:
    states = {not _empty_array(eeg.get("icaweights")) for eeg in eeg_list}
    return "mixed, yes and no" if len(states) > 1 else _yes_no(True in states)


def _study_status(eeg_list: list[dict[str, Any]]) -> str:
    has_ica = all(not _empty_array(eeg.get("icaweights")) for eeg in eeg_list)
    return "Ready to precluster" if has_ica else "Missing ICA dec."


def _yes_no(value: bool) -> str:
    return "Yes" if value else "No"


def _empty_array(value: Any) -> bool:
    if value is None:
        return True
    if isinstance(value, np.ndarray):
        return value.size == 0
    if isinstance(value, list):
        return len(value) == 0
    return False


def _as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return []
        return value.tolist()
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def _collection_len(value: Any) -> int:
    if value is None:
        return 0
    if isinstance(value, np.ndarray):
        return int(value.size)
    try:
        return len(value)
    except TypeError:
        return 1


def _size_mb(value: Any) -> str:
    number = Decimal(_memory_bytes(value, set())) / Decimal("1000000")
    return str(number.quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def _memory_bytes(value: Any, seen: set[int]) -> int:
    if id(value) in seen:
        return 0
    seen.add(id(value))
    size = sys.getsizeof(value)
    if isinstance(value, dict):
        return size + sum(_memory_bytes(key, seen) + _memory_bytes(item, seen) for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return size + sum(_memory_bytes(item, seen) for item in value)
    if isinstance(value, np.ndarray):
        if value.base is not None:
            size += _memory_bytes(value.base, seen)
        if value.dtype.hasobject:
            size += sum(_memory_bytes(item, seen) for item in value.flat)
    return size
