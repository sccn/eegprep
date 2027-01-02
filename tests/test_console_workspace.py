from __future__ import annotations

import ast
import asyncio
import copy
from contextlib import redirect_stderr
import gc
import io
import importlib
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import textwrap
import warnings
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from prompt_toolkit import PromptSession
from prompt_toolkit.application import create_app_session
from prompt_toolkit.auto_suggest import AutoSuggestFromHistory
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.data_structures import Size
from prompt_toolkit.history import InMemoryHistory
from prompt_toolkit.input import create_pipe_input
from prompt_toolkit.output import DummyOutput
from prompt_toolkit.output.color_depth import ColorDepth
from prompt_toolkit.output.vt100 import Vt100_Output

import eegprep
from eegprep.functions.popfunc.pop_reref import pop_reref

from eegprep.extension_runtime import ExtensionRuntime
from eegprep.extensions import (
    ExtensionPopFunction,
    ExtensionRecord,
    ExtensionSourceType,
    ExtensionSpec,
    ExtensionStatus,
    LazyImport,
)
from eegprep.functions.adminfunc import console as console_module
from eegprep.functions.adminfunc import eeglab as eeglab_module
from eegprep.functions.adminfunc.console import EEGPrepConsoleWorkspace
from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
from eegprep.functions.adminfunc.pop_delset import pop_delset
from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.popfunc import pop_erpimage as pop_erpimage_module
from eegprep.functions.popfunc.pop_erpimage import pop_erpimage
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_newtimef import pop_newtimef
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.std_checkconsist import std_checkconsist
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_findgroupvars import std_findgroupvars
from eegprep.plugins.ICLabel.iclabel import iclabel
from tests.fixtures import (
    SAMPLE_DATASET_PATH,
    create_erpimage_epochs,
    gate_iclabel_backend,
    opened_dialog_values,
    questdlg2_button,
)
from tests.test_cnt_eeglab_tests import _write_cnt
from tests.test_legacy_signal_io_eeglab_tests import _write_neuroscan_eeg

REPO_ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.usefixtures("close_figures")


def _demo_eeg(setname: str = "demo"):
    return {
        "setname": setname,
        "data": np.array([[1.0, 2.0], [3.0, 4.0]]),
        "nbchan": 2,
        "pnts": 2,
        "trials": 1,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": 0.01,
        "chanlocs": [{"labels": "Cz"}, {"labels": "Pz"}],
        "event": [],
        "urevent": [],
        "epoch": [],
    }


def _extension_runtime(spec: ExtensionSpec) -> ExtensionRuntime:
    return ExtensionRuntime.from_records(
        (
            ExtensionRecord(
                name=spec.name,
                status=ExtensionStatus.INSTALLED,
                spec=spec,
                source_type=ExtensionSourceType.INSTALLED,
            ),
        )
    )


def _write_extension_package(tmp_path, package: str, files: dict[str, str], monkeypatch) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    for module_name in list(sys.modules):
        if module_name == package or module_name.startswith(f"{package}."):
            del sys.modules[module_name]
    package_dir = tmp_path / package
    package_dir.mkdir(exist_ok=True)
    (package_dir / "__init__.py").write_text("", encoding="utf-8")
    for relative_path, content in files.items():
        path = package_dir / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(content).strip() + "\n", encoding="utf-8")
    importlib.invalidate_caches()


def _fake_pop_reref(EEG, ref, *, return_com=False):
    output = dict(EEG, setname="reref", ref=list(ref))
    command = "EEG = pop_reref(EEG, []);"
    return (output, command) if return_com else output


def _fake_pop_without_command(eeg, *, return_com=False):
    output = dict(eeg, setname="no-history-command")
    return (output, "") if return_com else output


def _fake_pop_topoplot(eeg, *, return_com=False):
    command = "pop_topoplot(EEG, typeplot=1, items=[0])"
    return (["figure"], command) if return_com else ["figure"]


def _fake_pop_eegplot(
    eeg,
    icacomp=1,
    superpose=0,
    reject=1,
    *,
    command_callback=None,
    return_com=False,
):
    _fake_pop_eegplot.command_callback = command_callback
    command = f"pop_eegplot(EEG, {icacomp}, {superpose}, {reject})"
    return (None, command) if return_com else "window"


_fake_pop_eegplot.command_callback = None


def _fake_pop_rejcont_browser(eeg, *args, command_callback=None, return_com=False, **kwargs):
    del args, kwargs
    _fake_pop_rejcont_browser.command_callback = command_callback
    return (eeg, "") if return_com else eeg


_fake_pop_rejcont_browser.command_callback = None


def _fake_pop_copyset(ALLEEG, set_in, set_out=None, *, return_com=False):
    copied = dict(ALLEEG[int(set_in) - 1], setname="copied")
    output = list(ALLEEG)
    output.append(copied)
    command = "[ALLEEG EEG CURRENTSET LASTCOM] = pop_copyset(ALLEEG, 1, 2);"
    return (output, copied, 2, command) if return_com else (output, copied, 2)


def _fake_pop_study(STUDY, ALLEEG, *, return_com=False):
    study = {"name": "console study", "datasetinfo": [{"index": 1, "subject": "S01"}], "design": []}
    command = "STUDY, ALLEEG = pop_study(STUDY, ALLEEG, name='console study')"
    return (study, ALLEEG, command) if return_com else (study, ALLEEG)


def _fake_pop_fresh_study(*, return_com=False):
    study = {"name": "fresh study", "design": []}
    command = "STUDY = pop_freshstudy()"
    return (study, command) if return_com else study


def test_session_changes_update_console_namespace():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={})
    eeg = _demo_eeg()

    session.store_current(eeg, new=True, command="EEG = demo;")

    assert workspace.namespace["EEG"] is session.EEG
    assert workspace.namespace["ALLEEG"] is session.ALLEEG
    assert workspace.namespace["CURRENTSET"] == 1
    assert workspace.namespace["LASTCOM"] == "EEG = demo;"


def test_storedisk_session_retrieve_and_console_pop_call_stay_synchronized(tmp_path):
    from eegprep.functions.adminfunc.eeg_options import EEG_OPTIONS
    from eegprep.functions.adminfunc.storage import OffloadedData
    from eegprep.functions.popfunc.pop_loadset import pop_loadset
    from eegprep.functions.popfunc.pop_saveset import pop_saveset

    old_options = dict(EEG_OPTIONS)
    try:
        EEG_OPTIONS["option_storedisk"] = 1
        first = _demo_eeg("first")
        second = _demo_eeg("second")
        first["times"] = np.arange(first["pnts"], dtype=float)
        second["times"] = np.arange(second["pnts"], dtype=float)
        first_file = tmp_path / "first.set"
        second_file = tmp_path / "second.set"
        pop_saveset(first, first_file, savemode="twofiles")
        pop_saveset(second, second_file, savemode="twofiles")

        session = EEGPrepSession()
        workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": _fake_pop_reref})
        session.store_current(pop_loadset(first_file), new=True, command="EEG = pop_loadset('first.set');")
        session.store_current(pop_loadset(second_file), new=True, command="EEG = pop_loadset('second.set');")

        assert isinstance(workspace.namespace["ALLEEG"][0]["data"], OffloadedData)

        session.retrieve(1)

        assert workspace.namespace["EEG"] is session.EEG
        assert workspace.namespace["EEG"]["setname"] == "first"
        assert isinstance(workspace.namespace["ALLEEG"][1]["data"], OffloadedData)

        result = workspace.namespace["pop_reref"](workspace.namespace["EEG"], [])
        workspace.after_execute("pop_reref(EEG, [])")

        assert result[0] is session.EEG
        assert session.EEG["setname"] == "reref"
        assert session.CURRENTSET == [1]
        assert isinstance(session.ALLEEG[1]["data"], OffloadedData)
        assert session.ALLCOM[-1] == "EEG = pop_reref(EEG, []);"
    finally:
        EEG_OPTIONS.clear()
        EEG_OPTIONS.update(old_options)


ICLABEL_ASYNC_COMMAND = "EEG = await pop_iclabel_async(EEG, 'default');"
ICLABEL_EEGLAB_COMMAND = "EEG = pop_iclabel(EEG, 'default');"


def _iclabel_console(sample_ica_eeg, *setnames):
    session = EEGPrepSession()
    for setname in setnames or ("sample",):
        session.store_current(dict(sample_ica_eeg, setname=setname), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    workspace.namespace["np"] = np
    return session, workspace


@pytest.fixture
def iclabel_console(sample_ica_eeg):
    """Open consoles like ``_iclabel_console`` and close each one at teardown, even after a failure."""
    workspaces = []

    def open_console(*setnames):
        session, workspace = _iclabel_console(sample_ica_eeg, *setnames)
        workspaces.append(workspace)
        return session, workspace

    yield open_console
    for workspace in workspaces:
        workspace.close()


def _run_during_console_iclabel(workspace, backend, during):
    """Start console ``pop_iclabel_async``, call ``during`` while inference is suspended, then finish it."""

    async def scenario():
        task = asyncio.create_task(workspace.namespace["pop_iclabel_async"](workspace.namespace["EEG"], "default"))
        await backend.wait_started(task)
        try:
            during()
        finally:
            backend.release.set()
        return await task

    return asyncio.run(scenario())


@pytest.mark.parametrize(
    "source",
    [
        "first_sample = EEG['data'].flat[0]",
        "weights = EEG['icaweights'].copy()\nnp.fill_diagonal(weights, 0.0)",
        "scratch = EEG['data'].copy()\nscratch *= 2",
        "ordered = np.sort(EEG['data'])",
        "scratch = EEG.copy()\nscratch['setname'] = 'scratch'",
    ],
)
def test_console_scratch_work_during_async_iclabel_keeps_the_result(sample_ica_eeg, monkeypatch, source):
    session, workspace = _iclabel_console(sample_ica_eeg)
    backend = gate_iclabel_backend(monkeypatch)

    result = _run_during_console_iclabel(workspace, backend, lambda: _run_console(workspace, source))

    assert result.eeg is session.EEG
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND]
    workspace.close()


def test_console_save_flag_change_during_async_iclabel_keeps_the_result(sample_ica_eeg, monkeypatch):
    session, workspace = _iclabel_console(sample_ica_eeg)
    backend = gate_iclabel_backend(monkeypatch)

    result = _run_during_console_iclabel(workspace, backend, session.mark_current_saved)

    assert result.eeg is session.EEG
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    workspace.close()


def test_console_bare_iclabel_async_returns_its_result_without_a_freshness_check(iclabel_console, monkeypatch):
    session, workspace = iclabel_console("first", "second")
    session.retrieve(1)
    backend = gate_iclabel_backend(monkeypatch)

    async def scenario():
        task = asyncio.create_task(workspace.namespace["iclabel_async"](workspace.namespace["EEG"]))
        await backend.wait_started(task)
        session.retrieve(2)
        backend.release.set()
        return await task

    classified = asyncio.run(scenario())

    assert classified["setname"] == "first"
    assert classified["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    assert session.CURRENTSET == [2]
    assert all("ic_classification" not in dataset["etc"] for dataset in session.ALLEEG)
    assert session.ALLCOM == []


def test_console_sync_pop_during_async_iclabel_runs_and_discards_the_stale_result(sample_ica_eeg, monkeypatch):
    session, workspace = _iclabel_console(sample_ica_eeg)
    backend = gate_iclabel_backend(monkeypatch)

    with pytest.raises(RuntimeError, match="discarded"):
        _run_during_console_iclabel(workspace, backend, lambda: _run_console(workspace, "EEG = pop_reref(EEG, [])"))

    assert session.ALLCOM == ["EEG = pop_reref( EEG, []);"]
    assert "ic_classification" not in session.EEG["etc"]
    workspace.close()


def test_console_reads_gui_edits_made_while_async_iclabel_is_in_flight(sample_ica_eeg, monkeypatch):
    session, workspace = _iclabel_console(sample_ica_eeg)
    backend = gate_iclabel_backend(monkeypatch)

    def gui_rename_then_console_read():
        session.EEG["setname"] = "renamed in GUI"
        _run_console(workspace, "seen = EEG['setname']")

    with pytest.raises(RuntimeError, match="discarded"):
        _run_during_console_iclabel(workspace, backend, gui_rename_then_console_read)

    assert workspace.namespace["seen"] == "renamed in GUI"
    assert session.EEG["setname"] == "renamed in GUI"
    assert "ic_classification" not in session.EEG["etc"]
    workspace.close()


def test_console_pop_iclabel_async_commits_the_real_classification_once(sample_ica_eeg):
    session, workspace = _iclabel_console(sample_ica_eeg)
    expected = iclabel(session.EEG)["etc"]["ic_classification"]["ICLabel"]["classifications"]

    result = asyncio.run(workspace.namespace["pop_iclabel_async"](workspace.namespace["EEG"], "default"))
    workspace.after_execute("await pop_iclabel_async(EEG, 'default')")

    assert result.eeg is session.EEG
    np.testing.assert_array_equal(session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"], expected)
    assert session.CURRENTSET == [1]
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND]
    assert workspace.namespace["LASTCOM"] == ICLABEL_ASYNC_COMMAND
    workspace.close()


def test_console_async_iclabel_records_the_eeglab_form_in_the_dataset_history(sample_ica_eeg):
    session, workspace = _iclabel_console(sample_ica_eeg)

    asyncio.run(workspace.namespace["pop_iclabel_async"](workspace.namespace["EEG"], "default"))

    # eegh(n) replays ALLCOM, so that keeps the awaitable form; the dataset's own history
    # travels with a saved .set into MATLAB EEGLAB, which has no await.
    for dataset in (session.EEG, session.ALLEEG[0]):
        assert dataset["history"].splitlines()[-1] == ICLABEL_EEGLAB_COMMAND
        assert "await" not in dataset["history"]
    assert session.ALLCOM[-1] == ICLABEL_ASYNC_COMMAND
    workspace.close()


def test_console_history_added_during_async_iclabel_is_kept_with_the_result(sample_ica_eeg, monkeypatch):
    session, workspace = _iclabel_console(sample_ica_eeg)
    backend = gate_iclabel_backend(monkeypatch)
    plot = "pop_eegplot(EEG, 1, 1, 1);"

    _run_during_console_iclabel(workspace, backend, lambda: _run_console(workspace, f"eegh({plot!r}, EEG)"))

    # Adding to the dataset's own history keeps the result, so the result must not overwrite it.
    for dataset in (session.EEG, session.ALLEEG[0]):
        assert dataset["history"].splitlines()[-2:] == [plot, ICLABEL_EEGLAB_COMMAND]
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    workspace.close()


def test_console_async_iclabel_stored_as_a_new_dataset_keeps_its_own_history(sample_ica_eeg):
    session, workspace = _iclabel_console(sample_ica_eeg)
    _run_console(workspace, "eegh('pop_eegplot(EEG, 1, 1, 1);', EEG)")
    other = dict(session.EEG, setname="other", history="% history of the other dataset")

    asyncio.run(workspace.namespace["pop_iclabel_async"](other, "default"))

    assert session.CURRENTSET == [2]
    assert session.EEG["setname"] == "other"
    assert session.EEG["history"].splitlines() == ["% history of the other dataset", ICLABEL_EEGLAB_COMMAND]
    assert "pop_eegplot" in session.ALLEEG[0]["history"]
    workspace.close()


def test_console_pop_iclabel_async_captures_the_selection_when_called(sample_ica_eeg):
    session, workspace = _iclabel_console(sample_ica_eeg, "first", "second")
    session.retrieve(1)

    pending = workspace.namespace["pop_iclabel_async"](workspace.namespace["EEG"], "default")
    session.retrieve(2)

    with pytest.raises(RuntimeError, match="the dataset selection changed"):
        asyncio.run(pending)
    assert session.CURRENTSET == [2]
    assert all("ic_classification" not in dataset["etc"] for dataset in session.ALLEEG)
    assert session.ALLCOM == []
    workspace.close()


def _console(source):
    return lambda session, workspace: _run_console(workspace, source)


def _gui_store_new(session, _workspace):
    session.store_current(dict(session.EEG, setname="stored as new"), new=True)


@pytest.mark.parametrize(
    ("during", "message", "edit_survives"),
    [
        (
            _console("EEG['data'][0, 0] = 99.0"),
            "the selected dataset was modified",
            lambda session: session.EEG["data"][0, 0] == 99.0,
        ),
        (
            _console("np.putmask(EEG['data'], EEG['data'] > 0, 0.0)"),
            "the selected dataset was modified",
            lambda session: not (session.EEG["data"] > 0).any(),
        ),
        (
            _console("ALLEEG[1]['setname'] = 'edited through ALLEEG'"),
            "the selected dataset was modified",
            lambda session: session.EEG["setname"] == "edited through ALLEEG",
        ),
        (
            _console("CURRENTSET = 1"),
            "the dataset selection changed",
            lambda session: session.CURRENTSET == [1],
        ),
        (
            _gui_store_new,
            "the dataset selection changed",
            lambda session: session.CURRENTSET == [3] and session.EEG["setname"] == "stored as new",
        ),
    ],
    ids=["data-edit", "putmask", "alleeg-alias", "retrieve", "store-new"],
)
def test_console_edit_during_async_iclabel_discards_the_result_and_keeps_the_edit(
    sample_ica_eeg, monkeypatch, during, message, edit_survives
):
    session, workspace = _iclabel_console(sample_ica_eeg, "first", "second")
    backend = gate_iclabel_backend(monkeypatch)

    with pytest.raises(RuntimeError, match=f"pop_iclabel_async result discarded because {message}"):
        _run_during_console_iclabel(workspace, backend, lambda: during(session, workspace))

    assert edit_survives(session)
    assert ICLABEL_ASYNC_COMMAND not in session.ALLCOM
    assert all("ic_classification" not in dataset["etc"] for dataset in session.ALLEEG)
    assert "ic_classification" not in session.EEG["etc"]
    workspace.close()


def test_console_edit_of_one_selected_dataset_discards_a_multi_dataset_async_iclabel(sample_ica_eeg, monkeypatch):
    session, workspace = _iclabel_console(sample_ica_eeg, "first", "second")
    session.retrieve([1, 2])
    backend = gate_iclabel_backend(monkeypatch)

    with pytest.raises(RuntimeError, match="the selected dataset was modified"):
        _run_during_console_iclabel(
            workspace, backend, lambda: _run_console(workspace, "EEG[1]['setname'] = 'edited second'")
        )

    assert [dataset["setname"] for dataset in session.EEG] == ["first", "edited second"]
    assert all("ic_classification" not in dataset["etc"] for dataset in session.ALLEEG)
    workspace.close()


@pytest.mark.parametrize(
    "during",
    [
        "eegh('pop_eegplot(EEG, 1, 1, 1);', EEG)",
        "ALLEEG[0]['setname'] = 'unselected edit'",
    ],
    ids=["history-only", "unselected-dataset"],
)
def test_console_history_and_unselected_edits_during_async_iclabel_keep_the_result(sample_ica_eeg, monkeypatch, during):
    session, workspace = _iclabel_console(sample_ica_eeg, "first", "second")
    backend = gate_iclabel_backend(monkeypatch)

    result = _run_during_console_iclabel(workspace, backend, lambda: _run_console(workspace, during))

    assert result.eeg is session.EEG
    assert session.CURRENTSET == [2]
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    assert session.ALLCOM[-1] == ICLABEL_ASYNC_COMMAND
    workspace.close()


def test_console_second_concurrent_async_iclabel_reports_the_concurrent_commit(iclabel_console, monkeypatch):
    session, workspace = iclabel_console()
    backend = gate_iclabel_backend(monkeypatch)
    classify = workspace.namespace["pop_iclabel_async"]

    async def scenario():
        first = asyncio.create_task(classify(workspace.namespace["EEG"], "default"))
        second = asyncio.create_task(classify(workspace.namespace["EEG"], "default"))
        await backend.wait_started(first, second, calls=2)
        backend.release.set()
        return await asyncio.gather(first, second, return_exceptions=True)

    first_result, second_result = asyncio.run(scenario())

    assert first_result.eeg is session.EEG
    assert isinstance(second_result, RuntimeError)
    assert "concurrent pop_iclabel_async call" in str(second_result)
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND]
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)


def test_console_async_iclabel_preserves_ordered_multi_dataset_selection(sample_ica_eeg):
    session, workspace = _iclabel_console(sample_ica_eeg, "first", "second")
    session.retrieve([2, 1])

    asyncio.run(workspace.namespace["pop_iclabel_async"](workspace.namespace["EEG"], "default"))

    assert session.CURRENTSET == [2, 1]
    assert [session.ALLEEG[index - 1]["setname"] for index in session.CURRENTSET] == ["second", "first"]
    assert all(dataset["etc"]["ic_classification"]["ICLabel"]["version"] == "default" for dataset in session.ALLEEG)
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND]
    workspace.close()


class _BlankSubcompDialog:
    opened = False

    def run(self, spec, initial_values=None):
        self.opened = True
        return {"remove": "", "retain": ""}


@pytest.mark.parametrize("prefix", ["", "EEG = "])
@pytest.mark.parametrize(
    ("arguments", "flags", "changed"),
    [
        ("list(range(1, 33)), 0, 1", "false", False),
        ("[], 0, 0", "empty", False),
        pytest.param("", "flagged", True, marks=pytest.mark.modal_dialogs),
        ("[], 0, 0", "false", True),
    ],
)
def test_console_subcomp_saved_and_history(epochs, prefix, arguments, flags, changed):
    session = EEGPrepSession()
    session.store_current(copy.deepcopy(epochs), new=True, mark_saved=True)
    if flags == "flagged":
        session.store_current(copy.deepcopy(epochs), new=True, mark_saved=True)
        session.ALLEEG[1]["reject"]["gcompreject"].flat[0] = True
        session.retrieve([1, 2])
    elif flags == "empty":
        session.EEG["reject"]["gcompreject"] = []

    workspace = EEGPrepConsoleWorkspace(session)
    args = f", {arguments}" if arguments else ""
    source = f"{prefix}pop_subcomp(EEG{args})"
    before = [dataset["data"].copy() for dataset in session.ALLEEG]
    try:
        if flags == "flagged":
            qt_core = pytest.importorskip("PySide6.QtCore")
            qt_widgets = pytest.importorskip("PySide6.QtWidgets")
            app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
            qt_core.QTimer.singleShot(10, lambda: questdlg2_button(app.activeModalWidget(), "Yes").click())
        exec(source, workspace.namespace)
        workspace.after_execute(source)
        assert len(session.ALLCOM) == int(changed)
        for dataset, original in zip(session.ALLEEG, before, strict=True):
            assert dataset["saved"] == ("no" if changed else "yes")
            if not changed:
                np.testing.assert_array_equal(dataset["data"], original)
        if flags == "flagged":
            assert session.ALLEEG[1]["icaweights"].shape[0] == 31
    finally:
        workspace.close()


@pytest.mark.parametrize("prefix", ["", "EEG = "])
def test_console_subcomp_unflagged_group_warns_without_changes(epochs, prefix, qt_dialogs):
    session = EEGPrepSession()
    for _ in range(2):
        session.store_current(copy.deepcopy(epochs), new=True, mark_saved=True)
    session.retrieve([1, 2])
    workspace = EEGPrepConsoleWorkspace(session)
    dialog = _BlankSubcompDialog()
    workspace.namespace["dialog"] = dialog
    source = f"{prefix}pop_subcomp(EEG, renderer=dialog)"
    try:
        exec(source, workspace.namespace)
        workspace.after_execute(source)
        assert qt_dialogs.messages == [
            (
                "Warning",
                "You have multiple datasets selected and no components\nflagged for rejection. Flag components first.",
            )
        ]
        assert not dialog.opened
        assert session.ALLCOM == []
        for dataset in session.ALLEEG:
            assert dataset["saved"] == "yes"
            np.testing.assert_array_equal(dataset["data"], epochs["data"])
    finally:
        workspace.close()


class _DefaultIclabelDialog:
    """Headless ICLabel version dialog that chooses the default network."""

    def run(self, spec, initial_values=None):
        return {"icversion": 1}


def test_gui_async_iclabel_reaches_the_console_and_replays_there_on_another_dataset(iclabel_console):
    session, workspace = iclabel_console("first", "second")
    session.retrieve(1)

    asyncio.run(MenuActionDispatcher(session).dispatch_gui_async("pop_iclabel", None, renderer=_DefaultIclabelDialog()))

    first = workspace.namespace["EEG"]
    assert first["setname"] == "first"
    assert first["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    assert workspace.namespace["ALLCOM"] == [ICLABEL_ASYNC_COMMAND]
    assert workspace.namespace["LASTCOM"] == ICLABEL_ASYNC_COMMAND

    _run_console(workspace, "CURRENTSET = 2")
    replayed = asyncio.run(workspace.namespace["eegh"](2))

    second = workspace.namespace["EEG"]
    assert replayed == ICLABEL_ASYNC_COMMAND
    assert second is session.ALLEEG[1]
    assert second["setname"] == "second"
    np.testing.assert_array_equal(
        second["etc"]["ic_classification"]["ICLabel"]["classifications"],
        first["etc"]["ic_classification"]["ICLabel"]["classifications"],
    )
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND, "CURRENTSET = 2", ICLABEL_ASYNC_COMMAND]

    # As in EEGLAB's eegh, a command identical to the most recent entry is
    # recorded once, so running ICLabel again adds no second entry.
    asyncio.run(workspace.namespace["eegh"](1))
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND, "CURRENTSET = 2", ICLABEL_ASYNC_COMMAND]


def test_console_async_iclabel_without_ica_raises_and_leaves_the_session_unchanged():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session)

    with pytest.raises(ValueError, match="requires an ICA decomposition"):
        asyncio.run(workspace.namespace["pop_iclabel_async"](workspace.namespace["EEG"], "default"))

    assert session.EEG["setname"] == "demo"
    assert session.CURRENTSET == [1]
    assert session.ALLCOM == []
    workspace.close()


def test_console_currentset_reassignment_preserves_both_datasets():
    session = EEGPrepSession()
    session.store_current(_demo_eeg("first"), new=True)
    session.store_current(_demo_eeg("second"), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={})
    session.retrieve(1)

    assert workspace.namespace["EEG"]["setname"] == "first"
    assert session.CURRENTSET == [1]

    workspace.namespace["CURRENTSET"] = 2
    workspace.after_execute("CURRENTSET = 2")

    assert session.CURRENTSET == [2]
    assert session.EEG["setname"] == "second"
    assert session.ALLEEG[0]["setname"] == "first"
    assert session.ALLEEG[1]["setname"] == "second"
    assert workspace.namespace["EEG"]["setname"] == "second"


def _delset_console_session(selected):
    """Return a session and a console workspace with the real ``pop_delset`` wrapper bound."""
    session = EEGPrepSession()
    for name in ("first", "second", "third"):
        session.store_current(_demo_eeg(name), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_delset": pop_delset})
    session.retrieve(selected)
    return session, workspace


def _run_console(workspace, source):
    exec(source, workspace.namespace)  # noqa: S102 - exercising the console execution path
    workspace.after_execute(source)


def test_console_pop_loadset_records_explicit_defaults():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_loadset": pop_loadset})

    _run_console(workspace, "EEG = pop_loadset('sample_data/eeglab_data.set', loadmode='all', verbose='on')")

    assert "'loadmode', 'all', 'verbose', 'on'" in session.LASTCOM
    assert session.ALLCOM[-1] == session.LASTCOM


@pytest.mark.parametrize("option", [("loadmode", "all"), ("verbose", "off")])
def test_console_pop_loadset_history_replays_samples_and_events(option):
    first, command = pop_loadset("filename", "eeglab_data.set", "filepath", "sample_data", *option, return_com=True)
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_loadset": pop_loadset})
    session.add_history(command)

    workspace.execute_history_command(command)

    np.testing.assert_array_equal(first["data"], session.EEG["data"])
    np.testing.assert_equal(first["event"].tolist(), session.EEG["event"].tolist())


@pytest.mark.parametrize("reader", ["pop_loadcnt", "pop_loadeeg"])
@pytest.mark.parametrize("prefix", ["", "EEG = ", "EEG = eegprep."])
def test_console_neuroscan_import(tmp_path, reader, prefix):
    if reader == "pop_loadcnt":
        path = _write_cnt(tmp_path / "recording.cnt", np.arange(40).reshape(2, 20), dataformat="int16", rate=100)
    else:
        path = tmp_path / "recording.eeg"
        _write_neuroscan_eeg(path)
    expected, command = getattr(eegprep, reader)(str(path), return_com=True)
    assert expected["history"] == command

    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    _run_console(workspace, f"{prefix}{reader}({str(path)!r})")

    assert session.CURRENTSET == [1]
    assert session.EEG["history"] == session.ALLEEG[0]["history"] == expected["history"]
    assert session.ALLCOM == [command]
    assert session.LASTCOM == command

    workspace.execute_history_command(command)

    assert session.CURRENTSET == [2]
    assert len(session.ALLEEG) == 2
    for eeg in [session.EEG, *session.ALLEEG]:
        assert eeg["history"] == expected["history"]
        np.testing.assert_array_equal(eeg["data"], expected["data"])
    assert session.ALLCOM == [command]
    assert session.LASTCOM == command


@pytest.mark.parametrize(
    "fn", ["pop_chanevent", "pop_importevent", "pop_importepoch", "pop_importpres", "pop_importerplab"]
)
@pytest.mark.parametrize("prefix", ["", "EEG = ", "EEG = eegprep."])
def test_console_metadata_import_history(tmp_path, fn, prefix):
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    data = np.zeros((3, 50, 2) if fn == "pop_importepoch" else (3, 100))
    data[2, 10:20] = 1
    workspace.namespace["data"] = data
    _run_console(workspace, "EEG = pop_importdata(data=data, srate=100)")

    path = tmp_path / "events.txt"
    if fn == "pop_chanevent":
        args = "3, edge='leading', oper='X>0.5', delchan='off'"
    elif fn == "pop_importevent":
        path.write_text("stim 0.1\n")
        args = f"event={str(path)!r}, fields=['type', 'latency'], timeunit=1, append='yes'"
    elif fn == "pop_importepoch":
        path.write_text("left\nright\n")
        args = f"{str(path)!r}, ['response'], headerlines=0"
    elif fn == "pop_importpres":
        path.write_text("Export\n\nEvent Type\tCode\tTime\tDuration\nPicture\t11\t100\t20\n")
        args = f"{str(path)!r}, append='yes'"
    else:
        session.EEG["event"] = [{"type": 11, "latency": 2}]
        path.write_text('11 "Target" 1\n')
        bins = tmp_path / "bins.txt"
        bins.write_text("b1 = (1) label Target\n")
        args = f"{str(path)!r}, {str(bins)!r}, 1"

    for count in (1, 2):
        _run_console(workspace, f"{prefix}{fn}(EEG, {args})")
        history = session.EEG["history"]
        assert history.count(f"{fn}(") == count
        assert session.ALLEEG[0]["history"] == history
        command = history.splitlines()[-1]
        assert session.ALLCOM[-1] == command
        assert session.LASTCOM == command


def test_console_repeated_reref():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session)

    _run_console(workspace, "EEG = pop_reref(EEG, [])")
    _run_console(workspace, "EEG = pop_reref(EEG, [])")

    assert session.CURRENTSET == [1]
    assert session.EEG["history"].splitlines().count("EEG = pop_reref( EEG, []);") == 2


def test_console_bare_pop_loadset_opens_the_file_chooser_and_records_history(qt_dialogs, monkeypatch):
    QtWidgets = qt_dialogs.qt.QtWidgets
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    path = SAMPLE_DATASET_PATH.resolve()
    answers = [str(path), "", ""]
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName", lambda *_args, **_kwargs: (answers.pop(0), ""))
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_loadset": pop_loadset})
    command = f"EEG = pop_loadset('filename', 'eeglab_data.set', 'filepath', '{path.parent}');"

    _run_console(workspace, "EEG = pop_loadset()")

    assert session.CURRENTSET == [2]
    assert session.EEG["filename"] == "eeglab_data.set"
    assert workspace.namespace["EEG"] is session.EEG
    assert session.LASTCOM == command
    assert session.ALLCOM[-1] == command

    for source in ("EEG = pop_loadset()", "EEG = pop_loadset(loadmode='info')"):
        _run_console(workspace, source)

        # Cancel leaves the datasets, the selection and the history as they were.
        assert len(session.ALLEEG) == 2
        assert session.CURRENTSET == [2]
        assert workspace.namespace["EEG"] is session.EEG
        assert session.ALLCOM[-1] == command


@pytest.mark.gui
def test_console_pop_loadset_chooser_follows_the_console_file_dialog_setting(qt_dialogs, monkeypatch):
    QtWidgets = qt_dialogs.qt.QtWidgets
    monkeypatch.setitem(EEG_OPTIONS, "option_native_dialogs", 1)
    options = []
    monkeypatch.setattr(
        QtWidgets.QFileDialog,
        "getOpenFileName",
        lambda *_args, **kwargs: (options.append(kwargs.get("options")), ("", ""))[1],
    )
    session = EEGPrepSession()
    # eegprep-console opens its window with Qt file dialogs unless --native-file-dialogs is given.
    main = console_module.gui("full", session=session, native_menu_bar=False, native_file_dialogs=False)
    workspace = EEGPrepConsoleWorkspace(session, window=main, exports={"pop_loadset": pop_loadset})
    try:
        _run_console(workspace, "EEG = pop_loadset()")
    finally:
        workspace.close()
        main.window.close()

    assert options == [QtWidgets.QFileDialog.Option.DontUseNativeDialog]


def test_datasets_menu_lists_a_dataset_whose_name_is_an_empty_array():
    """A dataset built outside pop_loadset can still carry MATLAB's empty name as an array."""
    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["setname"] = np.zeros((0, 0))
    session.store_current(eeg, new=True)
    assert session.dataset_summaries() == [(1, "Dataset 1:(no dataset name)", True)]


def test_console_pop_delset_keeps_dataset_numbers_and_moves_selection():
    session, workspace = _delset_console_session(2)

    _run_console(workspace, "ALLEEG, com = pop_delset(ALLEEG, [2])")

    assert session.ALLEEG[1] == {}  # emptied in place, as in EEGLAB
    assert session.ALLEEG[2]["setname"] == "third"  # dataset 3 keeps its number
    assert session.CURRENTSET == [3]
    assert session.EEG["setname"] == "third"
    assert workspace.namespace["CURRENTSET"] == 3
    assert [index for index, _label, _selected in session.dataset_summaries()] == [1, 3]


def test_console_pop_delset_of_trailing_dataset_trims_without_duplicating():
    session, workspace = _delset_console_session(3)

    _run_console(workspace, "ALLEEG, com = pop_delset(ALLEEG, [3])")

    # The trimmed list must not be mistaken for a selection of new datasets.
    assert [eeg["setname"] for eeg in session.ALLEEG] == ["first", "second"]
    assert session.CURRENTSET == [2]
    assert session.EEG["setname"] == "second"


def test_menu_and_console_dataset_deletion_keep_study_rows_with_surviving_datasets():
    menu_sets = [
        {**_demo_eeg(f"Set {i}"), "subject": f"S{i}", "condition": f"c{i}", "filename": f"S{i}.set", "filepath": ""}
        for i in (1, 2, 3)
    ]
    menu_study, menu_alleeg = pop_study(None, menu_sets, name="MenuDelete")
    menu_session = EEGPrepSession()
    menu_workspace = EEGPrepConsoleWorkspace(menu_session)
    try:
        menu_session.set_study(menu_study, menu_alleeg)
        menu_session.delete_indices([1, 3])

        assert menu_workspace.namespace["STUDY"] is menu_session.STUDY
        assert menu_session.STUDY["subject"] == ["S2"]
        assert menu_session.STUDY["condition"] == ["c2"]
        assert std_checkconsist(menu_session.STUDY, "uniform", "condition") == 1
        assert std_findgroupvars(menu_session.STUDY) == ["condition"]
        checked_menu, menu_datasets = std_checkset(
            menu_workspace.namespace["STUDY"], menu_workspace.namespace["ALLEEG"]
        )
        assert [
            (row["index"], row["filename"], row["subject"], row["condition"]) for row in checked_menu["datasetinfo"]
        ] == [(1, "S2.set", "S2", "c2")]
        assert checked_menu["subject"] == ["S2"]
        assert [eeg["subject"] for eeg in menu_datasets] == ["S2"]
    finally:
        menu_workspace.close()

    unnamed_sets = [
        {**_demo_eeg("same"), "subject": f"S{i}", "condition": f"c{i}", "filename": "", "filepath": ""}
        for i in (1, 2, 3)
    ]
    console_study, console_alleeg = pop_study(None, unnamed_sets, name="ConsoleDelete")
    console_session = EEGPrepSession()
    console_workspace = EEGPrepConsoleWorkspace(console_session)
    try:
        console_session.set_study(console_study, console_alleeg)
        _run_console(console_workspace, "pop_delset(ALLEEG, [1, 3])")

        assert console_workspace.namespace["STUDY"] is console_session.STUDY
        assert console_session.STUDY["subject"] == ["S2"]
        assert console_session.STUDY["condition"] == ["c2"]
        assert std_checkconsist(console_session.STUDY, "uniform", "condition") == 1
        assert std_findgroupvars(console_session.STUDY) == ["condition"]
        checked_console, console_datasets = std_checkset(
            console_workspace.namespace["STUDY"], console_workspace.namespace["ALLEEG"]
        )
        assert [
            (row["index"], row["setname"], row["subject"], row["condition"]) for row in checked_console["datasetinfo"]
        ] == [(1, "same", "S2", "c2")]
        assert checked_console["subject"] == ["S2"]
        assert [eeg["subject"] for eeg in console_datasets] == ["S2"]
    finally:
        console_workspace.close()


def test_refilled_deleted_slot_keeps_its_own_subject_in_pop_study():
    sets = [
        {**_demo_eeg(f"Set {i}"), "subject": f"S{i}", "condition": f"c{i}", "filename": f"S{i}.set", "filepath": ""}
        for i in (1, 2, 3)
    ]
    study, alleeg = pop_study(None, sets, name="Initial")
    session = EEGPrepSession()
    session.set_study(study, alleeg)

    session.delete_indices([1])
    s4 = {**_demo_eeg("Set 4"), "subject": "S4", "condition": "c4", "filename": "S4.set", "filepath": ""}
    stored_index = session.store_current(s4, new=True)
    assert stored_index == 1

    edited_study, edited_alleeg = pop_study(session.STUDY, session.ALLEEG, name="E")

    assert [eeg["subject"] for eeg in edited_alleeg] == ["S4", "S2", "S3"]
    assert [(row["index"], row["subject"], row["condition"]) for row in edited_study["datasetinfo"]] == [
        (1, "S4", "c4"),
        (2, "S2", "c2"),
        (3, "S3", "c3"),
    ]
    assert edited_study["subject"] == ["S2", "S3", "S4"]


def test_console_currentset_on_deleted_slot_selects_a_remaining_dataset():
    session, workspace = _delset_console_session(2)
    _run_console(workspace, "ALLEEG, com = pop_delset(ALLEEG, [2])")

    _run_console(workspace, "CURRENTSET = 2")

    # eeglab redraw refuses to leave the selection on an emptied slot.
    assert session.CURRENTSET == [3]
    assert session.EEG["setname"] == "third"


def test_console_pop_study_result_updates_shared_study_workspace():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_study": _fake_pop_study})

    result = workspace.namespace["pop_study"](workspace.namespace["STUDY"], workspace.namespace["ALLEEG"])
    assigned_study, assigned_alleeg = result

    assert session.CURRENTSTUDY == 1
    assert session.STUDY["name"] == "console study"
    assert workspace.namespace["STUDY"] is session.STUDY
    assert session.ALLCOM[-1].startswith("STUDY, ALLEEG = pop_study(")
    assert assigned_study is session.STUDY
    assert assigned_alleeg is session.ALLEEG
    assert result.command == session.LASTCOM
    assert len(result) == 2


def test_console_replay_of_select_study_set_restores_study_mode():
    session = EEGPrepSession()
    session.store_current(_demo_eeg("first"), new=True)
    session.store_current(_demo_eeg("second"), new=True)
    session.STUDY = {"name": "study", "datasetinfo": [], "design": []}
    refreshed: list[tuple[int, set[str]]] = []
    workspace = EEGPrepConsoleWorkspace(
        session, refresh=lambda: refreshed.append((session.CURRENTSTUDY, session.menu_statuses()))
    )
    dispatcher = MenuActionDispatcher(session)
    dispatcher.dispatch("select_study_set")
    select_study_command = session.LASTCOM
    dispatcher.dispatch("retrieve_dataset:2")
    retrieve_command = session.LASTCOM
    assert session.CURRENTSTUDY == 0

    workspace.execute_history_command(select_study_command)

    # The main window repaints only on refresh, so the last one must see study mode.
    assert refreshed[-1] == (1, {"study"})
    assert session.CURRENTSTUDY == 1
    assert session.CURRENTSET == [1, 2]
    assert workspace.namespace["CURRENTSTUDY"] == 1

    workspace.execute_history_command(retrieve_command)

    assert session.CURRENTSTUDY == 0
    assert session.CURRENTSET == [2]
    workspace.close()


def test_console_pop_savestudy_updates_study_datasets_and_history(tmp_path):
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    session.STUDY = {"name": "console study", "datasetinfo": [], "design": []}
    session.CURRENTSTUDY = 1
    workspace = EEGPrepConsoleWorkspace(session)

    path = tmp_path / "console.study"
    result = workspace.namespace["pop_savestudy"](workspace.namespace["STUDY"], workspace.namespace["ALLEEG"], path)
    study, datasets = result

    assert path.is_file()
    assert study is session.STUDY
    assert session.STUDY["filename"] == "console.study"
    assert datasets is session.ALLEEG
    assert session.ALLEEG[0]["setname"] == "demo"
    assert result.command == session.ALLCOM[-1]
    assert result.command.startswith("[STUDY ALLEEG] = pop_savestudy(")


def test_console_pop_precomp_result_updates_shared_study_history():
    from eegprep.functions.studyfunc.pop_precomp import pop_precomp
    from eegprep.functions.studyfunc.pop_study import pop_study

    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["data"] = np.dstack([eeg["data"], eeg["data"] + 1.0])
    eeg["trials"] = 2
    session.store_current(eeg, new=True)
    session.STUDY, session.ALLEEG = pop_study(None, session.ALLEEG, name="console measures")
    session.CURRENTSTUDY = 1
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_precomp": pop_precomp})

    result = workspace.namespace["pop_precomp"](
        workspace.namespace["STUDY"], workspace.namespace["ALLEEG"], "channels", erp="on"
    )
    assigned_study, assigned_alleeg = result

    assert assigned_study is session.STUDY
    assert assigned_alleeg is session.ALLEEG
    assert session.STUDY["changrp"][0]["erpdata"]
    assert session.ALLCOM[-1].startswith("STUDY, ALLEEG = pop_precomp(")


def test_command_echo_is_separate_from_session_history():
    session = EEGPrepSession()
    writes = []
    workspace = EEGPrepConsoleWorkspace(session, command_echo=writes.append, exports={})

    session.echo_command("EEG = pop_resample( EEG, 64);")
    assert session.ALLCOM == []

    session.add_history("EEG = pop_resample( EEG, 64);")

    assert writes == ["EEG = pop_resample( EEG, 64);"]
    assert session.ALLCOM == ["EEG = pop_resample( EEG, 64);"]
    workspace.close()


def test_default_console_eegh_prints_session_history_after_public_exports_bind(capsys):
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    session.add_history("EEG = pop_loadset('sample.set');")
    session.add_history("EEG = pop_resample(EEG, 64);")

    assert workspace.namespace["eegh"]() is None
    assert workspace.namespace["eegprep"].eegh() is None
    expected = "1. EEG = pop_resample(EEG, 64);\n2. EEG = pop_loadset('sample.set');\n"
    assert capsys.readouterr().out == expected * 2
    workspace.close()


def test_console_eegh_positive_index_replays_command_through_workspace():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": _fake_pop_reref})
    session.add_history("EEG = pop_reref(EEG, []);")

    replayed = workspace.namespace["eegh"](1)

    assert replayed == "EEG = pop_reref(EEG, []);"
    assert session.EEG["setname"] == "reref"
    assert session.LASTCOM == "EEG = pop_reref(EEG, []);"
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);"]
    workspace.close()


@pytest.mark.parametrize("action, edit", [("load", False), ("load", True), ("lookup", False)])
def test_console_chanedit_replays_initial_file(tmp_path, action, edit):
    path = tmp_path / "cap.locs"
    path.write_text("1 0 0.5 FPz\n2 90 0.3 Pz\n")
    eeg = dict(_demo_eeg(), chanlocs=[])

    class Renderer:
        def run(self, spec, initial_values=None):
            values = opened_dialog_values(spec, initial_values)
            if spec.function_name == "chanedit_lookup":
                return dict(values, filename=str(path), import_file=action == "load")
            if edit:
                values["field_labels"] = "Cz"
            return values

    expected, command = eegprep.pop_chanedit(eeg, renderer=Renderer(), return_com=True)
    assert command.startswith(f"EEG=pop_chanedit(EEG, {{'{action}','{path}'}}")
    session = EEGPrepSession()
    session.store_current(eeg, new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    try:
        session.add_history(command)
        assert workspace.namespace["eegh"](1) == command
        np.testing.assert_array_equal(session.EEG["chanlocs"], expected["chanlocs"])
        if edit:
            assert [loc["labels"] for loc in session.EEG["chanlocs"]] == ["Cz", "Pz"]
    finally:
        workspace.close()


@pytest.mark.modal_dialogs
def test_console_chanedit_reopens_empty_prompt():
    pytest.importorskip("PySide6")
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialog

    _app = QApplication.instance() or QApplication([])
    seen = []

    def cancel():
        dialog = QApplication.activeModalWidget()
        if isinstance(dialog, QDialog):
            seen.append(dialog.windowTitle())
            dialog.reject()

    session = EEGPrepSession()
    session.store_current(dict(_demo_eeg(), chanlocs=[]), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    timer = QTimer()
    timer.timeout.connect(cancel)
    timer.start(20)
    try:
        command = "EEG=pop_chanedit(EEG, []);"
        session.add_history(command)
        assert workspace.namespace["eegh"](1) == command
        assert seen == ["Look up channel locations?", "Edit channel info -- pop_chanedit()"]
        assert len(session.EEG["chanlocs"]) == 0
    finally:
        timer.stop()
        workspace.close()


def test_execute_history_command_rejects_text_outside_session_history():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={})

    with pytest.raises(ValueError, match="session history"):
        workspace.execute_history_command("ran = True")

    assert session.ALLCOM == []
    assert "ran" not in workspace.namespace

    session.add_history("ran = True")
    workspace.execute_history_command("ran = True")
    assert workspace.namespace["ran"] is True
    assert session.ALLCOM == ["ran = True"]
    workspace.close()


def test_eegh_replay_records_the_stack_command_once():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_nop": _fake_pop_without_command})
    session.add_history("EEG = pop_nop(EEG);")
    session.add_history("marker;")

    replayed = workspace.namespace["eegh"](2)

    assert replayed == "EEG = pop_nop(EEG);"
    assert session.EEG["setname"] == "no-history-command"
    assert session.ALLCOM == ["EEG = pop_nop(EEG);", "marker;", "EEG = pop_nop(EEG);"]

    workspace.namespace["eegh"](1)
    assert session.ALLCOM == ["EEG = pop_nop(EEG);", "marker;", "EEG = pop_nop(EEG);"]
    workspace.close()


def test_eegh_replay_of_assignment_records_the_stack_text_once():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={})
    session.add_history("EEG = EEG;")
    session.add_history("marker;")

    assert workspace.namespace["eegh"](2) == "EEG = EEG;"
    assert session.ALLCOM == ["EEG = EEG;", "marker;", "EEG = EEG;"]
    workspace.close()


def test_eegh_replay_of_display_command_is_appended_once():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session)
    session.add_history("disp(1);")
    session.add_history("disp(2);")

    assert workspace.namespace["eegh"](2) == "disp(1);"
    assert session.ALLCOM == ["disp(1);", "disp(2);", "disp(1);"]
    workspace.close()


def test_multiline_pop_chanplot_history_replays_and_is_recorded_once():
    """Two plot buttons of pop_chanplot record one two-line ``STUDY = pop_chanplot(...)`` entry."""
    from eegprep.functions.studyfunc.pop_chanplot import pop_chanplot
    from eegprep.functions.studyfunc.pop_study import pop_study
    from eegprep.functions.studyfunc.std_precomp import std_precomp
    from tests.fixtures import create_test_eeg

    first = create_test_eeg(n_channels=3, n_samples=64, n_trials=4, srate=128)
    first.update({"setname": "one", "subject": "S01", "condition": "target"})
    second = create_test_eeg(n_channels=3, n_samples=64, n_trials=4, srate=128)
    second.update({"setname": "two", "subject": "S02", "condition": "standard"})
    study, datasets = pop_study(None, [first, second], name="Console replay study")
    study, datasets = std_precomp(study, datasets, "channels", spec="on")
    # The dialog joins the command of each plot button with a newline (pop_chanplot, gui=True).
    lines = [
        pop_chanplot(study, datasets, channels=[channel], measure="spec", plot="off", return_com=True)[1]
        for channel in (1, 2)
    ]
    command = "\n".join(lines)
    session = EEGPrepSession(STUDY=study, ALLEEG=datasets, CURRENTSTUDY=1)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_chanplot": pop_chanplot})
    before = set(plt.get_fignums())
    try:
        session.set_study(study, command=command)

        # Line 2 receives the STUDY that line 1 assigned, still the compact console result.
        assert workspace.namespace["eegh"](1) == command
        assert session.ALLCOM == [command]
        assert session.STUDY["etc"]["last_chanplot"]["channels"] == [2]
        assert workspace.namespace["STUDY"] is session.STUDY

        session.STUDY["etc"].pop("last_chanplot")
        _run_console(workspace, command)
        assert session.STUDY["etc"]["last_chanplot"]["channels"] == [2]
        assert workspace.namespace["STUDY"] is session.STUDY
        # Typed as one console block, each call records its own line.
        assert session.ALLCOM == [command, *lines]
    finally:
        for num in set(plt.get_fignums()) - before:
            plt.close(num)
        workspace.close()


def test_console_eegh_replays_await_history_entry_as_an_awaitable(sample_ica_eeg):
    session, workspace = _iclabel_console(sample_ica_eeg)
    session.add_history(ICLABEL_ASYNC_COMMAND)

    replay = workspace.namespace["eegh"](1)
    assert "ic_classification" not in session.EEG["etc"]
    replayed = asyncio.run(replay)

    assert replayed == ICLABEL_ASYNC_COMMAND
    assert session.EEG["etc"]["ic_classification"]["ICLabel"]["classifications"].shape == (32, 7)
    assert session.ALLCOM == [ICLABEL_ASYNC_COMMAND]
    workspace.close()


def test_console_eegh_replays_await_text_inside_a_string_synchronously():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    command = "EEG = pop_editset(EEG, 'setname', 'await review');"
    session.add_history(command)

    replayed = workspace.namespace["eegh"](1)

    assert replayed == command
    assert session.EEG["setname"] == "await review"
    workspace.close()


def test_console_eegh_names_the_history_entry_that_cannot_be_replayed():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session)
    session.add_history("EEG = pop_editset(EEG, 'setname', ;")

    with pytest.raises(
        SyntaxError, match=r"History entry 1 could not be replayed as Python: .*pop_editset.*never closed"
    ):
        workspace.namespace["eegh"](1)

    workspace.close()


def test_console_eegh_clear_and_remove_notify_session_listeners():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={})
    session.add_history("EEG = first;")
    session.add_history("EEG = second;")
    notified: list[tuple[list[str], str]] = []
    session.add_change_listener(lambda _session: notified.append((list(session.ALLCOM), session.LASTCOM)))

    assert workspace.namespace["eegh"](-1) == ""
    assert session.ALLCOM == ["EEG = first;"]
    assert session.LASTCOM == "EEG = first;"
    assert workspace.namespace["LASTCOM"] == "EEG = first;"

    assert workspace.namespace["eegh"](0) == ""
    assert session.ALLCOM == []
    assert session.LASTCOM == ""
    assert workspace.namespace["ALLCOM"] == []
    assert workspace.namespace["LASTCOM"] == ""
    assert notified == [(["EEG = first;"], "EEG = first;"), ([], "")]
    workspace.close()


def test_typed_command_logs_and_warnings_reach_stream_immediately(tmp_path):
    pytest.importorskip("prompt_toolkit")
    logger = logging.getLogger("eegprep.tests.console_typed")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("INFO (%(name)s) %(message)s"))
    log_path = tmp_path / "typed.log"
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(logging.Formatter("%(levelname)s %(message)s"))
    logger.addHandler(handler)
    logger.addHandler(file_handler)
    restore = console_module._install_prompt_safe_logging()
    try:
        logger.info("typed command log")
        logger.info("second typed log")
        assert "INFO (eegprep.tests.console_typed) typed command log" in output.getvalue()
        with mock.patch.object(console_module.sys, "stderr", output):
            warnings.warn("typed command warning", UserWarning, stacklevel=1)
        assert "UserWarning: typed command warning" in output.getvalue()
    finally:
        restore()
        logger.removeHandler(file_handler)
        file_handler.close()
        logger.removeHandler(handler)
        logger.propagate = True

    assert log_path.read_text(encoding="utf-8") == "INFO typed command log\nINFO second typed log\n"


async def _wait_for_prompt_state(
    predicate,
    *,
    raw_stream: io.StringIO,
    prompt_session: PromptSession,
    prompt_task: asyncio.Task[str],
) -> None:
    # Sleep past Windows 15.625 ms event-loop clock resolution so prompt_toolkit's
    # max_postpone_time=0.01 redraw callback sees an empty _ready queue and runs.
    for _ in range(40):
        if predicate():
            return
        if prompt_task.done():
            break
        await asyncio.sleep(0.05)
    if predicate():
        return
    task_done = prompt_task.done()
    task_error = (
        "cancelled" if task_done and prompt_task.cancelled() else (prompt_task.exception() if task_done else None)
    )
    raise AssertionError(
        "timed out waiting for prompt output: "
        f"buffer={prompt_session.default_buffer.text!r}, "
        f"task_done={task_done}, "
        f"task_exception={task_error!r}, "
        f"stream_tail={raw_stream.getvalue()[-200:]!r}"
    )


def test_terminal_write_repaints_prompt_outside_gui_action_and_after_worker_action():
    eeg_session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(eeg_session, exports={})

    async def run_prompt():
        raw_stream = io.StringIO()
        output = Vt100_Output(
            raw_stream,
            lambda: Size(rows=24, columns=80),
            term="xterm",
            default_color_depth=ColorDepth.DEPTH_1_BIT,
            enable_cpr=False,
        )
        with create_pipe_input() as pipe_input, create_app_session(input=pipe_input, output=output):
            prompt_session = PromptSession(input=pipe_input, output=output)
            prompt_task = asyncio.create_task(prompt_session.prompt_async("In [1]: "))

            async def wait_until(predicate):
                await _wait_for_prompt_state(
                    predicate,
                    raw_stream=raw_stream,
                    prompt_session=prompt_session,
                    prompt_task=prompt_task,
                )

            await wait_until(lambda: "In [1]:" in raw_stream.getvalue())
            pipe_input.send_text("draft_cmd")
            await wait_until(
                lambda: prompt_session.default_buffer.text == "draft_cmd" and "draft_cmd" in raw_stream.getvalue()
            )

            main_mark = len(raw_stream.getvalue())
            console_module._terminal_write("PLAIN-LOG\n", stream=raw_stream)
            console_module._terminal_write("PLAIN-WARN\n", stream=raw_stream)
            await wait_until(lambda: "In [1]: draft_cmd" in raw_stream.getvalue()[main_mark:])
            await asyncio.sleep(0)
            after_main_writes = raw_stream.getvalue()[main_mark:]

            worker_mark = len(raw_stream.getvalue())
            with eeg_session.gui_action("outer"):
                with eeg_session.gui_action("inner"):
                    worker = threading.Thread(
                        target=lambda: console_module._terminal_write("WORKER-LOG\n", stream=raw_stream)
                    )
                    worker.start()
                    worker.join()
                await asyncio.sleep(0.05)
                after_inner_action = raw_stream.getvalue()[worker_mark:]
            await wait_until(lambda: "In [1]: draft_cmd" in raw_stream.getvalue()[worker_mark:])
            await asyncio.sleep(0)
            after_outer_action = raw_stream.getvalue()[worker_mark:]

            prompt_session.app.exit(result=prompt_session.default_buffer.text)
            typed = await prompt_task
        return typed, after_main_writes, after_inner_action, after_outer_action

    try:
        typed, after_main_writes, after_inner_action, after_outer_action = asyncio.run(run_prompt())
    finally:
        workspace.close()

    assert typed == "draft_cmd"
    assert "PLAIN-LOG\n" in after_main_writes
    assert "PLAIN-WARN\n" in after_main_writes
    assert after_main_writes.count("In [1]: draft_cmd") == 1
    assert after_main_writes.index("PLAIN-WARN\n") < after_main_writes.index("In [1]: draft_cmd")
    assert "WORKER-LOG\n" in after_inner_action
    assert "In [1]: draft_cmd" not in after_inner_action
    assert after_outer_action.count("In [1]: draft_cmd") == 1
    assert after_outer_action.index("WORKER-LOG\n") < after_outer_action.index("In [1]: draft_cmd")


def test_terminal_write_erases_multiline_prompt_before_repaint():
    async def run_prompt():
        raw_stream = io.StringIO()
        output = Vt100_Output(
            raw_stream,
            lambda: Size(rows=24, columns=80),
            term="xterm",
            default_color_depth=ColorDepth.DEPTH_1_BIT,
            enable_cpr=False,
        )
        with create_pipe_input() as pipe_input, create_app_session(input=pipe_input, output=output):
            prompt_session = PromptSession(input=pipe_input, output=output, multiline=True)
            prompt_task = asyncio.create_task(prompt_session.prompt_async("In [1]: "))

            async def wait_until(predicate):
                await _wait_for_prompt_state(
                    predicate,
                    raw_stream=raw_stream,
                    prompt_session=prompt_session,
                    prompt_task=prompt_task,
                )

            await wait_until(lambda: "In [1]:" in raw_stream.getvalue())
            pipe_input.send_text("for i in x:\n    y")
            await wait_until(
                lambda: prompt_session.default_buffer.text == "for i in x:\n    y" and "    y" in raw_stream.getvalue()
            )

            mark = len(raw_stream.getvalue())
            console_module._terminal_write("PLAIN-1\n", stream=raw_stream)
            console_module._terminal_write("PLAIN-LAST\n", stream=raw_stream)
            await wait_until(lambda: "    y" in raw_stream.getvalue()[mark:])
            await asyncio.sleep(0)
            tail = raw_stream.getvalue()[mark:]

            prompt_session.app.exit(result=prompt_session.default_buffer.text)
            typed = await prompt_task
        return typed, tail

    typed, tail = asyncio.run(run_prompt())

    assert typed == "for i in x:\n    y"
    assert "PLAIN-1\n" in tail
    assert "PLAIN-LAST\n" in tail
    assert tail.index("PLAIN-1\n") < tail.index("PLAIN-LAST\n")
    after_last = tail[tail.index("PLAIN-LAST\n") :]
    assert re.search(r"\x1b\[\d*A", after_last) is None
    assert re.search(r"\x1b\[\d*A", tail[: tail.index("PLAIN-1\n")]) is not None
    assert "for i in x:" in after_last
    assert "    y" in after_last


def test_terminal_write_bypasses_prompt_toolkit_stdout_proxy():
    pt_app = pytest.importorskip("prompt_toolkit.application")
    pt_plain = pytest.importorskip("prompt_toolkit.output.plain_text")
    pt_patch = pytest.importorskip("prompt_toolkit.patch_stdout")
    raw_stream = io.StringIO()
    with pt_app.create_app_session(output=pt_plain.PlainTextOutput(raw_stream)):
        proxy = pt_patch.StdoutProxy(raw=True)
        try:
            console_module._terminal_write("In [1]: x\n", stream=proxy)
            assert "In [1]: x\n" in raw_stream.getvalue()
        finally:
            proxy.close()


def test_gui_action_writes_output_chronologically_around_command_echo():
    session = EEGPrepSession()
    stream = io.StringIO()
    workspace = EEGPrepConsoleWorkspace(
        session,
        command_echo=lambda command: console_module._terminal_write(f"In [1]: {command}\n", stream=stream),
        exports={},
    )
    try:
        with session.gui_action("pop_demo"):
            console_module._terminal_write("WARNING before command\n", stream=stream)
            assert "WARNING before command" in stream.getvalue()
            session.echo_command("EEG = pop_demo(EEG);")
            console_module._terminal_write("WARNING after command\n", stream=stream)
    finally:
        workspace.close()

    output = stream.getvalue()
    assert (
        output.index("WARNING before command")
        < output.index("In [1]: EEG = pop_demo(EEG);")
        < output.index("WARNING after command")
    )


def test_gui_action_streams_logger_warnings_chronologically_around_command_echo():
    logger = logging.getLogger("eegprep.tests.console_gui")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("WARNING (%(name)s) %(message)s"))
    logger.addHandler(handler)

    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(
        session,
        command_echo=lambda command: console_module._terminal_write(f"In [1]: {command}\n", stream=output),
        exports={},
    )
    restore = console_module._install_prompt_safe_logging()
    try:
        with session.gui_action("pop_demo"):
            logger.warning("logger warning before command")
            assert "WARNING (eegprep.tests.console_gui) logger warning before command" in output.getvalue()
            session.echo_command("EEG = pop_demo(EEG);")
            logger.warning("logger warning after command")
    finally:
        restore()
        workspace.close()
        logger.removeHandler(handler)
        logger.propagate = True

    console_output = output.getvalue()
    assert (
        console_output.index("WARNING (eegprep.tests.console_gui) logger warning before command")
        < console_output.index("In [1]: EEG = pop_demo(EEG);")
        < console_output.index("WARNING (eegprep.tests.console_gui) logger warning after command")
    )


def test_prompt_safe_logging_leaves_handlers_that_have_no_stream_yet(tmp_path):
    # A FileHandler with delay=True has stream None until its first record, like torch's
    # lazily opened trace handler, which a CI run reaches by importing torch.
    logger = logging.getLogger("eegprep.tests.console_lazy_handler")
    logger.propagate = False
    lazy = logging.FileHandler(tmp_path / "lazy.log", delay=True)
    logger.addHandler(lazy)
    assert lazy.stream is None

    restore = console_module._install_prompt_safe_logging()
    try:
        assert lazy.stream is None
    finally:
        restore()
        logger.removeHandler(lazy)
        logger.propagate = True
        lazy.close()

    assert lazy.stream is None


def test_gui_action_streams_late_created_logger_handlers_chronologically_around_command_echo():
    logger = logging.getLogger("eegprep.tests.console_gui_late")
    logger.setLevel(logging.WARNING)
    logger.propagate = False
    output = io.StringIO()

    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(
        session,
        command_echo=lambda command: console_module._terminal_write(f"In [1]: {command}\n", stream=output),
        exports={},
    )
    restore = console_module._install_prompt_safe_logging()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("WARNING (%(name)s) %(message)s"))
    logger.addHandler(handler)
    try:
        with session.gui_action("pop_demo"):
            logger.warning("late handler warning before command")
            assert "WARNING (eegprep.tests.console_gui_late) late handler warning before command" in output.getvalue()
            session.echo_command("EEG = pop_demo(EEG);")
            logger.warning("late handler warning after command")
    finally:
        logger.removeHandler(handler)
        logger.propagate = True
        restore()
        workspace.close()

    console_output = output.getvalue()
    assert (
        console_output.index("WARNING (eegprep.tests.console_gui_late) late handler warning before command")
        < console_output.index("In [1]: EEG = pop_demo(EEG);")
        < console_output.index("WARNING (eegprep.tests.console_gui_late) late handler warning after command")
    )


def test_gui_action_writes_store_current_output_without_command_echo():
    session = EEGPrepSession()
    stream = io.StringIO()
    workspace = EEGPrepConsoleWorkspace(
        session,
        command_echo=lambda command: console_module._terminal_write(f"In [1]: {command}\n", stream=stream),
        exports={},
    )
    try:
        with session.gui_action("pop_loadset"):
            console_module._terminal_write("WARNING before command\n", stream=stream)
            assert "WARNING before command" in stream.getvalue()
            session.store_current(_demo_eeg(), new=True, command="EEG = pop_loadset('demo.set');")
    finally:
        workspace.close()

    output = stream.getvalue()
    assert "In [1]:" not in output
    assert "WARNING before command" in output


@pytest.mark.parametrize(
    ("action", "patch_target"),
    [
        ("pop_editset", "eegprep.functions.popfunc.pop_editset.pop_editset"),
        ("pop_reref", "eegprep.functions.popfunc.pop_reref.pop_reref"),
    ],
)
def test_gui_pop_action_warning_output_precedes_echoed_command(action, patch_target):
    from eegprep.functions.guifunc.menu_actions import MenuActionDispatcher

    newset_actions = {
        "pop_clean_rawdata",
        "pop_epoch",
        "pop_interp",
        "pop_reref",
        "pop_resample",
        "pop_rmdat",
        "pop_select",
        "pop_selectevent",
        "pop_subcomp",
    }
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    stream = io.StringIO()
    line_numbers = {"next": 1}

    def command_echo(command):
        line_number = line_numbers["next"]
        line_numbers["next"] += 1
        console_module._terminal_write(f"In [{line_number}]: {command}\n", stream=stream)

    workspace = EEGPrepConsoleWorkspace(session, command_echo=command_echo, exports={})
    dispatcher = MenuActionDispatcher(session)
    command = f"EEG = {action}(EEG);"

    def fake_pop(eeg, *args, **kwargs):
        assert kwargs["return_com"] is True
        warnings.warn("warning before command", RuntimeWarning, stacklevel=2)
        assert "RuntimeWarning: warning before command" in stream.getvalue()
        return dict(eeg, setname=action), command

    restore = console_module._install_prompt_safe_logging()
    try:
        with (
            mock.patch.object(console_module.sys, "stderr", stream),
            mock.patch(patch_target, side_effect=fake_pop),
        ):
            dispatcher.dispatch_gui(action)
    finally:
        restore()
        workspace.close()

    output = stream.getvalue()
    assert output.index("RuntimeWarning: warning before command") < output.index(f"In [1]: {command}")
    if action in newset_actions:
        assert session.ALLCOM == [
            command,
            "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'overwrite', 'on', 'gui', 'off');",
        ]
    else:
        assert session.ALLCOM == [command]


def test_gui_action_output_reaches_terminal_before_pop_newset_dialog():
    from eegprep.functions.popfunc import pop_resample as pop_resample_module

    class _StreamSnapshotHandler(logging.Handler):
        def __init__(self) -> None:
            super().__init__()
            self.snapshots: list[tuple[str, str]] = []

        def emit(self, record: logging.LogRecord) -> None:
            self.snapshots.append((record.getMessage(), output.getvalue()))

    logger = logging.getLogger("eegprep")
    output = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(message)s"))
    observer = _StreamSnapshotHandler()
    logger.addHandler(handler)
    logger.addHandler(observer)
    previous_level = logger.level
    logger.setLevel(logging.INFO)

    session = EEGPrepSession()
    session.store_current(pop_loadset(str(SAMPLE_DATASET_PATH)), new=True)
    workspace = EEGPrepConsoleWorkspace(
        session,
        command_echo=lambda command: console_module._terminal_write(f"In [1]: {command}\n", stream=output),
        exports={},
    )
    real_pop_resample = pop_resample_module.pop_resample
    output_when_dialog_opens: list[str] = []

    def newset_dialog(alleeg, eeg, currentset, **options):
        output_when_dialog_opens.append(output.getvalue())
        return [*alleeg, eeg], eeg, 2, "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'gui', 'off');"

    restore = console_module._install_prompt_safe_logging()
    try:
        with (
            mock.patch.object(
                pop_resample_module,
                "pop_resample",
                side_effect=lambda eeg, **kwargs: real_pop_resample(eeg, 64, **kwargs),
            ),
            mock.patch("eegprep.functions.guifunc.menu_actions.pop_newset", side_effect=newset_dialog),
        ):
            MenuActionDispatcher(session).dispatch_gui("pop_resample", parent=object())
    finally:
        restore()
        workspace.close()
        logger.removeHandler(observer)
        logger.removeHandler(handler)
        logger.setLevel(previous_level)

    finished_snapshots = [snapshot for message, snapshot in observer.snapshots if "resampling finished" in message]
    assert finished_snapshots
    assert "resampling data" in finished_snapshots[0]
    assert "resampling finished" in output_when_dialog_opens[0]
    assert output.getvalue().index("resampling finished") < output.getvalue().index("In [1]: EEG = pop_resample(")


def test_console_eeg_assignment_stores_current_dataset_and_refreshes():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})
    edited = dict(session.EEG, setname="edited")

    workspace.namespace["EEG"] = edited
    workspace.after_execute("EEG = edited")

    assert session.EEG["setname"] == "edited"
    assert session.ALLEEG[0]["setname"] == "edited"
    assert session.ALLCOM[-1] == "EEG = edited"
    refresh.assert_called_once()


def test_console_lastcom_assignment_updates_unified_history_once():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={})

    workspace.namespace["LASTCOM"] = "EEG = custom_command(EEG);"
    workspace.after_execute("LASTCOM = 'EEG = custom_command(EEG);'")

    assert session.LASTCOM == "EEG = custom_command(EEG);"
    assert session.ALLCOM == ["EEG = custom_command(EEG);"]


def test_bare_pop_call_updates_session_and_returns_compact_unpackable_result():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    refresh = mock.Mock()
    writes = []
    workspace = EEGPrepConsoleWorkspace(
        session,
        refresh=refresh,
        command_echo=writes.append,
        exports={"pop_reref": _fake_pop_reref},
    )

    result = workspace.namespace["pop_reref"](workspace.namespace["EEG"], [])
    workspace.after_execute("pop_reref(EEG, [])")

    eeg, command = result
    assert eeg is session.EEG
    assert command == "EEG = pop_reref(EEG, []);"
    assert session.EEG["setname"] == "reref"
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);"]
    assert "array" not in repr(result)
    assert writes == []
    refresh.assert_called_once()


def test_bare_legacy_pop_averef_alias_updates_session_history():
    from eegprep.functions.popfunc.pop_averef import pop_averef

    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_averef": pop_averef})

    result = workspace.namespace["pop_averef"](workspace.namespace["EEG"])
    workspace.after_execute("pop_averef(EEG)")

    eeg, command = result
    assert eeg is session.EEG
    assert command == "EEG = pop_averef( EEG, 0);"
    assert session.ALLCOM == ["EEG = pop_averef( EEG, 0);"]
    np.testing.assert_allclose(session.EEG["data"].mean(axis=0), np.zeros(2), atol=1e-12)
    workspace.close()


def test_console_dataset_state_result_updates_session_once_without_duplicate_history():
    session = EEGPrepSession()
    session.store_current(_demo_eeg("one"), new=True)
    session.store_current(_demo_eeg("two"), new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})
    first = dict(session.ALLEEG[0], setname="one edited")
    second = dict(session.ALLEEG[1], setname="two edited")
    command = "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, CURRENTSET, retrieve=[2, 1]);"

    result = workspace.accept_pop_result(([first, second], [second, first], [2, 1], command), (), {})

    assert list(result)[3] == command
    assert session.CURRENTSET == [2, 1]
    assert [item["setname"] for item in session.EEG] == ["two edited", "one edited"]
    assert [item["setname"] for item in session.ALLEEG] == ["one edited", "two edited"]
    assert session.ALLCOM == [command]
    refresh.assert_called_once()


def test_pop_call_without_history_command_records_raw_console_source():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_interp": _fake_pop_without_command})

    result = workspace.namespace["pop_interp"](workspace.namespace["EEG"])
    workspace.after_execute("pop_interp(EEG)")

    eeg, command = result
    assert eeg is session.EEG
    assert command == ""
    assert session.EEG["setname"] == "no-history-command"
    assert session.ALLCOM == ["pop_interp(EEG)"]


def test_non_mutating_pop_plot_call_records_history_without_storing_dataset():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    original_eeg = session.EEG
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_topoplot": _fake_pop_topoplot})

    result = workspace.namespace["pop_topoplot"](workspace.namespace["EEG"])

    assert result == (["figure"], "pop_topoplot(EEG, typeplot=1, items=[0])")
    assert session.EEG is original_eeg
    assert session.ALLCOM == ["pop_topoplot(EEG, typeplot=1, items=[0])"]


def test_console_pop_erpimage_records_history_without_storing_a_dataset():
    session = EEGPrepSession()
    session.store_current(create_erpimage_epochs(), new=True)
    original_eeg = session.EEG
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_erpimage": pop_erpimage})

    result = workspace.namespace["pop_erpimage"](
        workspace.namespace["EEG"], 1, 2, smooth=1, sortingtype="rt", sortingeventfield="rt", plot="off"
    )
    workspace.after_execute("pop_erpimage(EEG, 1, 2, smooth=1, sortingtype='rt', sortingeventfield='rt', plot='off')")

    image, command = result
    assert command == "pop_erpimage(EEG, 1, 2, smooth=1, decimate=0, sortingtype='rt', sortingeventfield='rt')"
    assert session.EEG is original_eeg and len(session.ALLEEG) == 1
    assert session.ALLCOM == [command]
    assert workspace.namespace["LASTCOM"] == command
    np.testing.assert_array_equal(image.sortidx, [3, 1, 5, 0, 4, 2])


class _ErpimageDialog:
    """inputgui stand-in for the menu: records the initial values and applies one edit per opening (None cancels)."""

    def __init__(self, *edits):
        self.edits = list(edits)
        self.shown = []

    def __call__(self, spec, initial_values=None, renderer=None):
        self.shown.append(initial_values)
        edit = self.edits.pop(0) if self.edits else {}
        return None if edit is None else {**opened_dialog_values(spec, initial_values), **edit}


def _erpimage_session(eeg=None):
    session = EEGPrepSession()
    session.store_current(create_erpimage_epochs() if eeg is None else eeg, new=True)
    return session


def test_menu_pop_erpimage_history_replays_in_the_console(monkeypatch):
    session = _erpimage_session()
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_erpimage": pop_erpimage})
    edit = {"chan": "B", "smooth": "1", "field": "rt", "type": "rt", "nosort": True}
    monkeypatch.setattr(pop_erpimage_module, "inputgui", _ErpimageDialog(edit))
    MenuActionDispatcher(session).dispatch("pop_erpimage:channels")

    command = "pop_erpimage(EEG, 1, 'B', smooth=1, decimate=1, sortingtype=['rt'], sortingeventfield='rt', nosort=True)"
    assert session.ALLCOM == [command]
    assert workspace.namespace["LASTCOM"] == command
    edited = workspace.namespace["LASTCOM"].replace("nosort=True", "noplot=True")
    replayed, replay_command = eval(edited, workspace.namespace)
    workspace.after_execute(edited)
    assert replay_command == edited
    assert session.ALLCOM == [command, edited]
    assert workspace.namespace["LASTCOM"] == edited
    np.testing.assert_array_equal(replayed.sortidx, [3, 1, 5, 0, 4, 2])


def test_menu_pop_erpimage_reopens_with_the_last_matching_command(monkeypatch):
    eeg = create_erpimage_epochs()
    eeg.update(icaweights=np.eye(3), icasphere=np.eye(3), icawinv=np.eye(3), icachansind=np.arange(3))
    session = _erpimage_session(eeg)
    dialog = _ErpimageDialog({"chan": "B", "smooth": "1", "nosort": True}, {}, {"chan": "2"})
    monkeypatch.setattr(pop_erpimage_module, "inputgui", dialog)
    dispatcher = MenuActionDispatcher(session)
    dispatcher.dispatch("pop_erpimage:channels")
    component_command = "pop_erpimage(EEG, 0, 2, smooth=3, decimate=1)"
    session.add_history(component_command)
    dispatcher.dispatch("pop_erpimage:channels")
    session.add_history("pop_erpimage(EEG, 1, 3, smooth=4, decimate=1)")
    dispatcher.dispatch("pop_erpimage:components")

    command = "pop_erpimage(EEG, 1, 'B', smooth=1, decimate=1, nosort=True)"
    assert dialog.shown[0] == {"plotmap": True}
    assert dialog.shown[1] == {"plotmap": True, "chan": "B", "smooth": "1", "decimate": "1", "nosort": True}
    assert dialog.shown[2] == {"plotmap": True, "chan": "2", "smooth": "3", "decimate": "1"}
    assert session.ALLCOM[:3] == [command, component_command, command]


def test_console_pop_erpimage_notifies_gui_listeners():
    session = _erpimage_session()
    notified = []
    session.add_change_listener(lambda _session: notified.append(session.LASTCOM))
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_erpimage": pop_erpimage})

    _result, command = workspace.namespace["pop_erpimage"](workspace.namespace["EEG"], 1, 2, smooth=1, plot="off")
    workspace.after_execute("pop_erpimage(EEG, 1, 2, smooth=1, plot='off')")

    assert notified[-1] == command == "pop_erpimage(EEG, 1, 2, smooth=1, decimate=0)"


def test_menu_pop_erpimage_echoes_to_the_console_and_refreshes_the_gui(monkeypatch):
    session = _erpimage_session()
    echoed, refresh = [], mock.Mock()
    session.add_command_echo_listener(echoed.append)
    monkeypatch.setattr(pop_erpimage_module, "inputgui", _ErpimageDialog())

    MenuActionDispatcher(session, refresh=refresh).dispatch_gui("pop_erpimage:channels")

    assert echoed == [session.LASTCOM] == session.ALLCOM == ["pop_erpimage(EEG, 1, 1, smooth=1, decimate=1)"]
    refresh.assert_called_once()


def test_menu_component_variant_plots_components_and_records_history(monkeypatch):
    eeg = create_erpimage_epochs()
    eeg.update(icaweights=np.eye(3), icasphere=np.eye(3), icawinv=np.eye(3), icachansind=np.arange(3))
    session = _erpimage_session(eeg)
    monkeypatch.setattr(pop_erpimage_module, "inputgui", _ErpimageDialog({"chan": "2", "projchan": "3"}))

    MenuActionDispatcher(session).dispatch("pop_erpimage:components")

    assert session.ALLCOM == ["pop_erpimage(EEG, 0, 2, projchan=3, smooth=1, decimate=1)"]


def test_cancelled_menu_dialog_leaves_the_history_alone(monkeypatch):
    session = _erpimage_session()
    monkeypatch.setattr(pop_erpimage_module, "inputgui", _ErpimageDialog(None))
    figures = plt.get_fignums()

    MenuActionDispatcher(session).dispatch("pop_erpimage:channels")

    assert session.ALLCOM == [] and session.LASTCOM == ""
    assert plt.get_fignums() == figures


def test_timewarped_pop_newtimef_console_call_records_replayable_history():
    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["data"] = np.stack([np.tile(np.sin(np.linspace(0, 4 * np.pi, 64)), (3, 1)).T] * 2)
    eeg["pnts"] = 64
    eeg["trials"] = 3
    eeg["srate"] = 100.0
    eeg["xmin"] = -0.1
    eeg["xmax"] = 0.53
    eeg["times"] = np.linspace(-100, 530, 64)
    session.store_current(eeg, new=True)
    original_eeg = session.EEG
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_newtimef": pop_newtimef})
    markers = [[0, 200], [10, 210], [-10, 190]]

    result = workspace.namespace["pop_newtimef"](
        workspace.namespace["EEG"],
        1,
        1,
        [-100, 530],
        [0],
        freqs=[5, 20],
        timesout=8,
        timewarp=markers,
        timewarpms=[0, 200],
        timewarpidx=[1, 2],
        plot="off",
    )

    _tf_result, command = result
    assert session.EEG is original_eeg
    assert session.ALLCOM == [command]
    assert "'timewarp'," in command
    ast.parse(console_module._console_python_command(command))


def test_gui_pop_eegplot_accept_updates_console_namespace_without_duplicate_history():
    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["data"] = np.arange(8, dtype=float).reshape(2, 4)
    eeg["pnts"] = 4
    eeg["xmax"] = 0.03
    session.store_current(eeg, new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})
    dispatcher = MenuActionDispatcher(session)
    captured = {}
    command = "pop_eegplot(EEG, 1, 0, 1)"

    def fake_pop_eegplot(eeg_in, *, command_callback=None, return_com=False, **_kwargs):
        captured["callback"] = command_callback
        assert eeg_in is session.EEG
        assert return_com is True
        return eeg_in, command

    with mock.patch("eegprep.functions.popfunc.pop_eegplot.pop_eegplot", side_effect=fake_pop_eegplot):
        dispatcher.dispatch("pop_eegplot:data")

    assert workspace.namespace["LASTCOM"] == command
    assert workspace.namespace["CURRENTSET"] == 1
    assert session.ALLCOM == [command]

    out = dict(session.EEG)
    out["data"] = np.asarray(out["data"])[:, :2]
    out["pnts"] = 2
    out["xmax"] = 0.01
    captured["callback"](out, command)

    assert workspace.namespace["CURRENTSET"] == 2
    assert workspace.namespace["EEG"]["pnts"] == 2
    assert len(workspace.namespace["ALLEEG"]) == 2
    assert session.ALLCOM == [command]


def test_console_pop_eegplot_accept_callback_refreshes_session_after_browser_accept():
    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["data"] = np.arange(8, dtype=float).reshape(2, 4)
    eeg["pnts"] = 4
    eeg["xmax"] = 0.03
    session.store_current(eeg, new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={"pop_eegplot": _fake_pop_eegplot})

    result = workspace.namespace["pop_eegplot"](workspace.namespace["EEG"])
    workspace.after_execute("pop_eegplot(EEG)")

    eeg_out, command = result
    assert eeg_out is session.EEG
    assert command == "pop_eegplot(EEG, 1, 0, 1)"
    assert "no EEG change" in repr(result)
    assert session.ALLCOM == [command]
    assert callable(_fake_pop_eegplot.command_callback)

    out = dict(session.EEG)
    out["data"] = np.asarray(out["data"])[:, :2]
    out["pnts"] = 2
    out["xmax"] = 0.01
    _fake_pop_eegplot.command_callback(out, command)

    assert session.CURRENTSET == [2]
    assert session.EEG["pnts"] == 2
    assert len(session.ALLEEG) == 2
    assert session.ALLCOM == [command]
    refresh.assert_called_once()


def test_console_pop_eegplot_positional_reject_argument_controls_accept_storage():
    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["data"] = np.arange(8, dtype=float).reshape(2, 4)
    eeg["pnts"] = 4
    eeg["xmax"] = 0.03
    session.store_current(eeg, new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_eegplot": _fake_pop_eegplot})

    result = workspace.namespace["pop_eegplot"](workspace.namespace["EEG"], 1, 0, 0)
    workspace.after_execute("pop_eegplot(EEG, 1, 0, 0)")

    _eeg_out, command = result
    assert command == "pop_eegplot(EEG, 1, 0, 0)"
    out = dict(session.EEG)
    out["data"] = np.asarray(out["data"])[:, :2]
    out["pnts"] = 2
    out["xmax"] = 0.01
    _fake_pop_eegplot.command_callback(out, command)

    assert session.CURRENTSET == [1]
    assert session.EEG["pnts"] == 2
    assert len(session.ALLEEG) == 1


def test_console_rejcont_browser_defers_store_until_accept():
    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["data"] = np.arange(8, dtype=float).reshape(2, 4)
    eeg["pnts"] = 4
    eeg["xmax"] = 0.03
    session.store_current(eeg, new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(
        session,
        refresh=refresh,
        exports={"pop_rejcont": _fake_pop_rejcont_browser},
    )

    result = workspace.namespace["pop_rejcont"](workspace.namespace["EEG"])
    workspace.after_execute("pop_rejcont(EEG)")

    eeg_out, command = result
    assert eeg_out is session.EEG
    assert command == ""
    assert session.ALLCOM == []
    assert len(session.ALLEEG) == 1
    assert callable(_fake_pop_rejcont_browser.command_callback)

    accepted = dict(session.EEG)
    accepted["data"] = np.asarray(session.EEG["data"])[:, :2]
    accepted["pnts"] = 2
    accept_command = "EEG = pop_rejcont(EEG, 'eegplot', 'on');"
    _fake_pop_rejcont_browser.command_callback(accepted, accept_command)

    assert session.CURRENTSET == [2]
    assert session.EEG["pnts"] == 2
    assert len(session.ALLEEG) == 2
    assert session.ALLCOM == [accept_command]
    assert refresh.call_count >= 1


def test_bare_dataset_pop_call_updates_alleeg_eeg_currentset_and_history():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={"pop_copyset": _fake_pop_copyset})

    result = workspace.namespace["pop_copyset"](workspace.namespace["ALLEEG"], 1, 2)
    workspace.after_execute("pop_copyset(ALLEEG, 1, 2)")

    alleeg, eeg, currentset, command = result
    assert alleeg is session.ALLEEG
    assert eeg is session.EEG
    assert currentset == 2
    assert command == "[ALLEEG EEG CURRENTSET LASTCOM] = pop_copyset(ALLEEG, 1, 2);"
    assert session.CURRENTSET == [2]
    assert session.EEG["setname"] == "copied"
    assert session.ALLCOM == [command]
    assert "array" not in repr(result)
    refresh.assert_called_once()


def test_single_assignment_pop_call_without_history_resets_namespace_to_session_eeg():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_interp": _fake_pop_without_command})

    result = workspace.namespace["pop_interp"](workspace.namespace["EEG"])
    workspace.namespace["EEG"] = result
    workspace.after_execute("EEG = pop_interp(EEG)")

    assert workspace.namespace["EEG"] is session.EEG
    assert session.EEG["setname"] == "no-history-command"
    assert session.ALLCOM == ["EEG = pop_interp(EEG)"]


def test_eegprep_proxy_pop_call_updates_session_like_direct_pop_call():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": _fake_pop_reref})

    result = workspace.namespace["eegprep"].pop_reref(workspace.namespace["EEG"], [])
    workspace.after_execute("eegprep.pop_reref(EEG, [])")

    eeg, command = result
    assert eeg is session.EEG
    assert command == "EEG = pop_reref(EEG, []);"
    assert session.EEG["setname"] == "reref"
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);"]


def test_keyword_eeg_pop_call_updates_current_dataset_in_place():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": _fake_pop_reref})

    result = workspace.namespace["pop_reref"](EEG=workspace.namespace["EEG"], ref=[])
    workspace.after_execute("pop_reref(EEG=EEG, ref=[])")

    eeg, command = result
    assert eeg is session.EEG
    assert command == "EEG = pop_reref(EEG, []);"
    assert session.EEG["setname"] == "reref"
    assert session.CURRENTSET == [1]
    assert len(session.ALLEEG) == 1
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);"]


def test_console_restores_aliased_pop_wrapper_after_from_import():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": _fake_pop_reref})

    workspace.namespace["reref"] = _fake_pop_reref
    workspace.after_execute("from eegprep import pop_reref as reref")
    result = workspace.namespace["reref"](workspace.namespace["EEG"], [])
    workspace.after_execute("reref(EEG, [])")

    eeg, command = result
    assert eeg is session.EEG
    assert command == "EEG = pop_reref(EEG, []);"
    assert session.EEG["setname"] == "reref"
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);"]


def test_console_restores_pop_alias_imported_after_pop_call_in_same_cell():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(
        session,
        exports={"pop_reref": _fake_pop_reref, "pop_resample": _fake_pop_without_command},
    )

    result = workspace.namespace["pop_reref"](workspace.namespace["EEG"], [])
    workspace.namespace["resample"] = _fake_pop_without_command
    workspace.after_execute("pop_reref(EEG, []); from eegprep import pop_resample as resample")

    assert result[0] is session.EEG
    assert isinstance(workspace.namespace["resample"], console_module.ConsolePopFunction)
    second = workspace.namespace["resample"](workspace.namespace["EEG"])
    workspace.after_execute("resample(EEG)")

    assert second[0] is session.EEG
    assert session.EEG["setname"] == "no-history-command"
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);", "resample(EEG)"]


def test_console_restores_aliased_eegprep_import_proxy():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={})

    workspace.namespace["ep"] = console_module.eegprep
    workspace.after_execute("import eegprep as ep")

    assert isinstance(workspace.namespace["ep"], console_module.ConsoleEEGPrepModule)


def test_extension_pop_namespace_updates_session_and_remains_console_local(
    tmp_path,
    monkeypatch,
):
    package = "console_extension_namespace"
    _write_extension_package(
        tmp_path,
        package,
        {
            "pop_functions.py": """
                import numpy as np

                def pop_console_ext(EEG, gain=2.0, *, return_com=False):
                    output = dict(EEG)
                    output["data"] = np.asarray(EEG["data"], dtype=float) * float(gain)
                    output["setname"] = "extension-console"
                    command = f"EEG = pop_console_ext(EEG, gain={float(gain)!r});"
                    return (output, command) if return_com else output
            """,
        },
        monkeypatch,
    )
    runtime = _extension_runtime(
        ExtensionSpec(
            name="console_extension",
            pop_functions=(
                ExtensionPopFunction("pop_console_ext", LazyImport(f"{package}.pop_functions", "pop_console_ext")),
            ),
        )
    )
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={}, extension_runtime=runtime)

    result = workspace.namespace["pop_console_ext"](workspace.namespace["EEG"], gain=3.0)
    workspace.after_execute("pop_console_ext(EEG, gain=3.0)")

    assert result.command == "EEG = pop_console_ext(EEG, gain=3.0);"
    assert workspace.namespace["EEG"] is session.EEG
    assert workspace.namespace["eegprep"].pop_console_ext is workspace.namespace["pop_console_ext"]
    np.testing.assert_allclose(session.EEG["data"], np.array([[3.0, 6.0], [9.0, 12.0]]))
    assert session.ALLCOM == ["EEG = pop_console_ext(EEG, gain=3.0);"]

    with pytest.raises(ImportError):
        exec("from eegprep import pop_console_ext", workspace.namespace)
    workspace.after_execute("from eegprep import pop_console_ext", success=False)

    assert workspace.namespace["pop_console_ext"].name == "pop_console_ext"
    assert session.ALLCOM == ["EEG = pop_console_ext(EEG, gain=3.0);"]


@pytest.mark.gui
def test_plugin_installed_or_removed_in_the_manager_reaches_the_console(tmp_path, monkeypatch):
    pytest.importorskip("PySide6.QtWidgets")
    package = "eeglab_example"
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    main = console_module.gui("full", session=session, native_menu_bar=False, native_file_dialogs=True)
    workspace = EEGPrepConsoleWorkspace(session, window=main, extension_runtime=main.extension_runtime)
    try:
        assert "pop_example_gain" not in workspace.namespace

        # what an installer leaves in site-packages: the package and its metadata
        example = Path(__file__).resolve().parents[1] / "examples" / "extensions" / package / "src" / package
        shutil.copytree(example, tmp_path / package)
        dist_info = tmp_path / f"{package}-0.1.0.dist-info"
        dist_info.mkdir()
        (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {package}\nVersion: 0.1.0\n")
        (dist_info / "entry_points.txt").write_text(f"[eeglab.plugins]\nexample = {package}:eeglab_plugin.json\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        with session.gui_action("plugin_menu"):  # the manager closes and the plugins are discovered again
            main.reload_extensions()

        workspace.namespace["pop_example_gain"](workspace.namespace["EEG"], 3)
        workspace.after_execute("pop_example_gain(EEG, 3)")
        np.testing.assert_allclose(session.EEG["data"], np.array([[3.0, 6.0], [9.0, 12.0]]))
        assert session.ALLCOM == ["EEG = pop_example_gain(EEG, 3);"]

        shutil.rmtree(dist_info)
        shutil.rmtree(tmp_path / package)
        importlib.invalidate_caches()
        with session.gui_action("plugin_menu"):
            main.reload_extensions()

        assert "pop_example_gain" not in workspace.namespace
        with pytest.raises(AttributeError):
            workspace.namespace["eegprep"].pop_example_gain(session.EEG, 3)
    finally:
        workspace.close()
        main.window.close()
        for name in [name for name in sys.modules if name.split(".")[0] == package]:
            del sys.modules[name]


def test_assignment_style_pop_call_does_not_duplicate_history():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": _fake_pop_reref})

    result = workspace.namespace["pop_reref"](workspace.namespace["EEG"], [])
    workspace.namespace["EEG"], workspace.namespace["LASTCOM"] = result
    workspace.after_execute("EEG, LASTCOM = pop_reref(EEG, [])")

    assert session.EEG["setname"] == "reref"
    assert session.ALLCOM == ["EEG = pop_reref(EEG, []);"]


def test_failed_pop_call_does_not_mutate_session_or_history():
    def failing_pop(eeg, ref, *, return_com=False):
        raise ValueError("bad ref")

    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_reref": failing_pop})

    with pytest.raises(ValueError, match="bad ref"):
        workspace.namespace["pop_reref"](workspace.namespace["EEG"], [])

    assert session.EEG["setname"] == "demo"
    assert session.ALLCOM == []


def test_multiple_selected_datasets_stay_selected_after_pop_call():
    def fake_pop_select(eeg, *, return_com=False):
        output = [dict(item, setname=f"{item['setname']}-selected") for item in eeg]
        command = "EEG = pop_select(EEG);"
        return (output, command) if return_com else output

    session = EEGPrepSession()
    session.store_current(_demo_eeg("one"), new=True)
    session.store_current(_demo_eeg("two"), new=True)
    session.retrieve([1, 2])
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_select": fake_pop_select})

    workspace.namespace["pop_select"](workspace.namespace["EEG"])

    assert session.CURRENTSET == [1, 2]
    assert [item["setname"] for item in session.ALLEEG] == ["one-selected", "two-selected"]


def test_real_pop_epoch_updates_console_session_and_history():
    from eegprep.functions.popfunc.pop_epoch import pop_epoch

    eeg = {
        "setname": "continuous",
        "data": np.arange(400, dtype=np.float32).reshape(2, 200),
        "nbchan": 2,
        "pnts": 200,
        "trials": 1,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": 1.99,
        "event": [{"type": "stim", "latency": 100, "duration": 0}],
        "urevent": [],
        "epoch": [],
    }
    session = EEGPrepSession()
    session.store_current(eeg, new=True)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={"pop_epoch": pop_epoch})

    result = workspace.namespace["pop_epoch"](workspace.namespace["EEG"], ["stim"], [-0.1, 0.1])
    workspace.after_execute("pop_epoch(EEG, ['stim'], [-0.1, 0.1])")

    output, command = result
    assert output is session.EEG
    assert session.EEG["trials"] == 1
    assert session.EEG["pnts"] == 20
    assert command == "EEG = pop_epoch( EEG, { 'stim' }, [-0.1 0.1]);"
    assert session.ALLCOM == [command]
    refresh.assert_called_once()


def test_safe_after_execute_sync_error_recovers_namespace_without_crashing():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={})
    writes = []

    workspace.namespace["EEG"] = 3
    console_module._safe_after_execute(workspace, "EEG = 3", success=True, write=writes.append)

    assert session.EEG["setname"] == "demo"
    assert workspace.namespace["EEG"] is session.EEG
    assert session.ALLCOM == []
    assert "EEGPrep workspace sync failed" in "".join(writes)


class _FakeEvents:
    def __init__(self):
        self.callbacks = {}

    def register(self, name, callback):
        self.callbacks[name] = callback


class _FakeHistoryManager:
    def __init__(self):
        self.inputs = []

    def store_inputs(self, line_number, source, source_raw=None):
        self.inputs.append((line_number, source, source_raw))


class _FakeShell:
    def __init__(self):
        self.events = _FakeEvents()
        self.history_manager = _FakeHistoryManager()
        self.execution_count = 1
        self.enabled_gui = None
        self.called = False

    def enable_matplotlib(self, gui):
        self.enabled_gui = gui

    def __call__(self):
        self.called = True
        callback = self.events.callbacks["post_run_cell"]
        callback(SimpleNamespace(info=SimpleNamespace(raw_cell="EEG"), success=True))


def test_run_console_forwards_cli_options_to_gui_launcher():
    shell = _FakeShell()
    captured = {}

    def shell_factory(namespace, banner):
        captured["namespace"] = namespace
        captured["banner"] = banner
        return shell

    def gui_launcher(*args, **kwargs):
        captured["gui_args"] = args
        captured["gui_kwargs"] = kwargs
        return SimpleNamespace(refresh=mock.Mock())

    assert (
        console_module.run_console(
            ["--full", "--no-plugins", "--window-menu-bar"],
            shell_factory=shell_factory,
            gui_launcher=gui_launcher,
        )
        == 0
    )

    assert captured["gui_args"] == ("full",)
    assert captured["gui_kwargs"]["include_plugins"] is False
    assert captured["gui_kwargs"]["native_menu_bar"] is False
    assert captured["gui_kwargs"]["native_file_dialogs"] is False
    assert "EEGPrep interactive console" in captured["banner"]
    assert shell.enabled_gui == "qt"
    # Non-interactive: pop_* display via show_figures(), so plot='off' pops nothing.
    assert not plt.isinteractive()
    assert shell.called is True
    assert "EEG" in captured["namespace"]


def test_run_console_banner_lists_loaded_plugins_with_versions():
    external = ExtensionRecord(
        name="demo_plugin",
        status=ExtensionStatus.INSTALLED,
        spec=ExtensionSpec(name="demo_plugin", version="1.2.3"),
    )
    runtime = ExtensionRuntime.from_records((*ExtensionRuntime.discover().records, external))
    captured = {}

    def shell_factory(namespace, banner):
        captured["banner"] = banner
        return _FakeShell()

    console_module.run_console(
        [],
        shell_factory=shell_factory,
        gui_launcher=lambda *args, **kwargs: SimpleNamespace(refresh=mock.Mock(), extension_runtime=runtime),
    )

    banner = captured["banner"]
    assert f'eegprep: adding "clean_rawdata" v{eegprep.__version__} (bundled)' in banner
    assert 'eegprep: adding "demo_plugin" v1.2.3' in banner
    assert "pop_reref" not in banner
    assert "Tip:" not in console_module._ipython_shell_factory({}, banner).banner


@pytest.mark.gui
@pytest.mark.parametrize("state", ["background", "minimized", "closed"])
def test_console_redraw_restores_its_window_and_dataset(state):
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    qt_test = pytest.importorskip("PySide6.QtTest").QTest
    session = EEGPrepSession()
    main = console_module.gui("full", session=session, native_menu_bar=False, native_file_dialogs=True)
    workspace = EEGPrepConsoleWorkspace(session, window=main)
    other = qt_widgets.QWidget()
    try:
        session.store_current(_demo_eeg("first"), new=True)
        session.store_current(_demo_eeg("second"), new=True)
        current = session.EEG
        if state == "closed":
            main.window.close()
        elif state == "minimized":
            main.window.showMinimized()
        other.show()
        other.activateWindow()
        assert qt_test.qWaitForWindowActive(other)

        for _ in range(2):
            restored = workspace.namespace["eeglab"]("redraw")
            assert restored is main
            assert qt_test.qWaitForWindowActive(main.window)
            assert main.window.isVisible() and not main.window.isMinimized()
            assert main.heading.text() == "#2: second"
            assert workspace.namespace["EEG"] is current
            assert main.all_menus and not main.window.menuBar().isNativeMenuBar()
            assert main.dispatcher.native_file_dialogs
    finally:
        workspace.close()
        main.window.close()
        other.close()


@pytest.mark.gui
@pytest.mark.parametrize(("mode", "shape"), [("cont", (32, 30504)), ("epoch", (32, 384, 80))])
def test_console_eeglab_sample_mode_replaces_datasets_in_its_window(mode, shape):
    pytest.importorskip("PySide6.QtWidgets")
    session = EEGPrepSession()
    main = console_module.gui(session=session, native_menu_bar=False)
    workspace = EEGPrepConsoleWorkspace(session, window=main)
    try:
        session.store_current(_demo_eeg("first"), new=True)
        session.store_current(_demo_eeg("second"), new=True)

        assert workspace.namespace["eeglab"](mode) is main
        assert len(session.ALLEEG) == 1
        assert workspace.namespace["CURRENTSET"] == 1
        assert workspace.namespace["EEG"] is session.EEG
        assert session.EEG["data"].shape == shape
        assert main.heading.text().startswith("#1: ")
    finally:
        workspace.close()
        main.window.close()


def test_ipython_adapter_records_gui_command_as_input_and_advances_prompt():
    shell = _FakeShell()
    workspace = EEGPrepConsoleWorkspace(EEGPrepSession(), exports={})
    adapter = console_module._IPythonShellAdapter(shell, workspace)

    with mock.patch.object(console_module, "_terminal_write") as terminal_write:
        adapter.echo_gui_command("EEG = pop_loadset('demo.set');")

    assert shell.execution_count == 2
    assert shell.history_manager.inputs == [
        (1, "EEG = pop_loadset(file_path='demo.set')", "EEG = pop_loadset(file_path='demo.set')")
    ]
    terminal_write.assert_called_once_with(
        "In [1]: EEG = pop_loadset(file_path='demo.set')\n",
        stream=console_module.sys.stderr,
    )


@pytest.mark.parametrize(
    ("typed", "expected"),
    [("eeglab(", "eeglab('redraw')"), ("pop_", "pop_reref")],
)
def test_ipython_shell_tab_accepts_history_suggestion_else_completes(typed, expected):
    shell = console_module._ipython_shell_factory({}, "")
    history = InMemoryHistory()
    history.append_string("eeglab('redraw')")

    async def type_then_tab(pipe_input, session):
        for keys in (typed, "\t"):
            pipe_input.send_text(keys)
            await asyncio.sleep(0.2)
        session.app.exit(result=session.default_buffer.text)

    async def run_prompt():
        with create_pipe_input() as pipe_input:
            session = PromptSession(
                input=pipe_input,
                output=DummyOutput(),
                history=history,
                auto_suggest=AutoSuggestFromHistory(),
                completer=WordCompleter(["pop_reref"]),
                key_bindings=shell._merge_shortcuts(shell.shortcuts),
            )
            typing = asyncio.ensure_future(type_then_tab(pipe_input, session))
            text = await session.prompt_async()
            await typing
            return text

    assert asyncio.run(run_prompt()) == expected


@pytest.mark.gui
@pytest.mark.skipif(sys.platform == "win32", reason="Windows keeps IPython timer Qt input hook")
def test_console_qt_inputhook_fires_once_while_nested_modal_loop_runs():
    qt_core = pytest.importorskip("PySide6.QtCore")
    qt_widgets = pytest.importorskip("PySide6.QtWidgets")
    inputhooks = pytest.importorskip("IPython.terminal.pt_inputhooks")
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])

    console_module._ipython_shell_factory({}, "")
    _name, hook = inputhooks.get_inputhook_name_and_func("qt")
    assert hook is console_module._qt_inputhook

    class _SockActCounter(qt_core.QObject):
        def __init__(self) -> None:
            super().__init__()
            self.count = 0

        def eventFilter(self, _watched, event) -> bool:
            if event.type() == qt_core.QEvent.Type.SockAct:
                self.count += 1
            return False

    def run_once() -> int:
        read_fd, write_fd = os.pipe()
        context = SimpleNamespace(fileno=lambda: read_fd, input_is_ready=lambda: False)
        counter = _SockActCounter()
        nested_finished = False

        def run_nested_modal_loop() -> None:
            nonlocal nested_finished
            os.write(write_fd, b"x")
            nested = qt_core.QEventLoop()
            qt_core.QTimer.singleShot(200, nested.quit)
            nested.exec()
            nested_finished = True

        app.installEventFilter(counter)
        try:
            qt_core.QTimer.singleShot(0, run_nested_modal_loop)
            hook(context)
        finally:
            app.removeEventFilter(counter)
            os.close(read_fd)
            os.close(write_fd)
        assert nested_finished
        return counter.count

    gc.collect()
    notifiers_before = sum(1 for obj in gc.get_objects() if isinstance(obj, qt_core.QSocketNotifier))
    assert run_once() == 1
    assert run_once() == 1
    gc.collect()
    assert sum(1 for obj in gc.get_objects() if isinstance(obj, qt_core.QSocketNotifier)) == notifiers_before


def test_ipython_adapter_echoes_gui_commands_as_valid_python():
    shell = _FakeShell()
    workspace = EEGPrepConsoleWorkspace(EEGPrepSession(), exports={})
    adapter = console_module._IPythonShellAdapter(shell, workspace)

    with mock.patch.object(console_module, "_terminal_write") as terminal_write:
        adapter.echo_gui_command("EEG = pop_interp(EEG, [1], 'spherical', [5 10]);")

    echoed = shell.history_manager.inputs[0][1]
    assert echoed == "EEG = pop_interp(EEG, bad_elec=[1], method='spherical', t_range=[5, 10])"
    ast.parse(echoed)
    terminal_write.assert_called_once_with(
        "In [1]: EEG = pop_interp(EEG, bad_elec=[1], method='spherical', t_range=[5, 10])\n",
        stream=console_module.sys.stderr,
    )


def test_console_python_command_tells_matlab_history_from_python_input():
    convert = console_module._console_python_command
    # Python cannot parse these, so "%" starts a comment and the quote after a name is a transpose.
    assert (
        convert("EEG = pop_reref( EEG, []) % average reference") == "EEG = pop_reref(EEG, ref=[])  # average reference"
    )
    assert convert("x = A'; % note") == "x = A'  # note"
    assert convert("x = (A*B)'; y = x.' % two transposes") == "x = (A*B)'; y = x.'  # two transposes"
    # Python parses these, so "%" stays the modulo operator and the quote opens a string.
    assert convert("x = 7 % 3") == "x = 7 % 3"
    assert convert("print(f'{x}; % kept')") == "print(f'{x}; % kept')"
    # A keyword argument or a ['name'] index is Python: its strings and its comment are kept.
    assert convert(r"pop_saveset(EEG, filename='a.set', filepath='C:\\')") == (
        r"pop_saveset(EEG, filename='a.set', filepath='C:\\')"
    )
    assert convert(r"EEG['notes'] = 'line1\nline2'  # it's [1:0:5]") == r"EEG['notes'] = 'line1\nline2'  # it's [1:0:5]"
    # A cell of several lines is one statement: its comment is not split off the header.
    cell = "if EEG['nbchan'] % 2 == 0:  # even\n    EEG['setname'] = 'even'"
    assert convert(cell) == "if EEG['nbchan'] % 2 == 0:\n    EEG['setname'] = 'even'"
    # A double-quoted Python string keeps its text, as does a string beside a ['name'] index.
    assert convert('EEG["setname"] = "don\'t"') == 'EEG[\'setname\'] = "don\'t"'
    assert convert('print(f"{x}; % it\'s kept")') == 'print(f"{x}; % it\'s kept")'
    assert convert("EEG['setname'] = 'don\\'t'") == 'EEG[\'setname\'] = "don\'t"'
    # A MATLAB string has no backslash escape: a Windows folder ends at its quote, the comment follows.
    assert (
        convert(r"EEG = pop_saveset(EEG, 'filename', 'a.set', 'filepath', 'C:\data\'); % saved")
        == r"EEG = pop_saveset(EEG, filename='a.set', filepath='C:\\data\\')  # saved"
    )


def test_console_python_command_keeps_python_escapes_triple_quotes_and_comment_semicolon():
    convert = console_module._console_python_command
    # A dictionary with a string key is Python: the escapes of its strings are kept.
    assert convert(r"EEG.update({'setname': 'don\'t'})") == "EEG.update({'setname': \"don't\"})"
    assert convert(r"EEG.update({'notes': 'line1\nline2'})") == r"EEG.update({'notes': 'line1\nline2'})"
    # So is a line whose strings, read as MATLAB, leave no valid Python.
    assert convert(r"print('don\'t')") == 'print("don\'t")'
    # A triple-quoted string is one string, whatever follows a quote inside it.
    assert convert("EEG['notes'] = '''x'; y'''") == 'EEG[\'notes\'] = "x\'; y"'
    assert convert("EEG['notes'] = '''x' # y'''") == 'EEG[\'notes\'] = "x\' # y"'
    assert convert("notes = '''x' [1 2]; y'''") == 'notes = "x\' [1 2]; y"'
    # MATLAB strings that start and end with a quote keep their MATLAB reading.
    assert convert("EEG = pop_editset(EEG, 'setname', '''quoted''');") == (
        "EEG = pop_editset(EEG, setname=\"'quoted'\")"
    )
    # The semicolon that ends a comment belongs to the comment.
    assert convert("x = 1  # note;") == "x = 1  # note;"
    assert convert("x = 1;  # note") == "x = 1  # note"


def test_command_after_eegh_remove_does_not_repeat_pop_newset_line():
    session = EEGPrepSession()
    workspace = EEGPrepConsoleWorkspace(session, exports={})
    # EEGLAB records a blank at the end of the pop_newset line (pop_newset.m:120).
    newset = "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, 1, 'retrieve', 1); "
    session.apply_workspace_state(allcom=[newset, "EEG = pop_resample( EEG, 64);"])
    workspace.pull_from_session()

    _run_console(workspace, "eegh(-1)")
    _run_console(workspace, "CURRENTSTUDY = 0")

    assert session.ALLCOM == [newset, "CURRENTSTUDY = 0"]
    workspace.close()


def test_console_python_command_converts_common_eeglab_history_syntax():
    commands = [
        "[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, CURRENTSET, 'retrieve', 1);",
        "CURRENTSTUDY = 0;[ALLEEG EEG CURRENTSET] = pop_newset(ALLEEG, EEG, CURRENTSET, 'retrieve', 2);",
        "EEG = pop_select(EEG, 'channel', [1 2], 'chantype', {'EEG' 'EOG'});",
        "LASTCOM = pop_export(EEG, '/tmp/demo''s data.tsv');",
        "EEG = pop_resample( EEG, 64);",
        "EEG = pop_comments(EEG, '', 'sample notes');",
        "comments = pop_comments(comments, '', {'second' 'third'}, 1);",
        "EEG = pop_editset(EEG, 'setname', 'edited', 'subject', 'S01');",
        "EEG = pop_reref( EEG, [1], 'exclude', [4]);",
        "EEG = pop_reref( EEG, [], 'huber', 25);",
        "STUDY, ALLEEG = pop_study(STUDY, ALLEEG, name='demo');",
        "(ALLEEG, EEG, CURRENTSET) = pop_newset(ALLEEG, EEG, CURRENTSET, retrieve=3)",
    ]

    converted = [console_module._console_python_command(command) for command in commands]

    assert converted == [
        "ALLEEG, EEG, CURRENTSET, LASTCOM = pop_newset(ALLEEG, EEG, CURRENTSET, retrieve=1)",
        "CURRENTSTUDY = 0; ALLEEG, EEG, CURRENTSET, LASTCOM = pop_newset(ALLEEG, EEG, CURRENTSET, retrieve=2)",
        "EEG = pop_select(EEG, channel=[0, 1], chantype=['EEG', 'EOG'])",
        'LASTCOM = pop_export(EEG, filename="/tmp/demo\'s data.tsv")',
        "EEG = pop_resample(EEG, freq=64)",
        "EEG = pop_comments(EEG, plottitle='', newcomments='sample notes')",
        "comments = pop_comments(EEG=comments, plottitle='', newcomments=['second', 'third'], concat=1)",
        "EEG = pop_editset(EEG, setname='edited', subject='S01')",
        "EEG = pop_reref(EEG, ref=[1], exclude=[4])",
        "EEG = pop_reref(EEG, ref=[], huber=25)",
        "STUDY, ALLEEG = pop_study(STUDY, ALLEEG, name='demo')",
        "ALLEEG, EEG, CURRENTSET = pop_newset(ALLEEG, EEG, CURRENTSET, retrieve=3)",
    ]
    for command in converted:
        ast.parse(command)


def test_console_pop_select_numeric_channels_zero_based_on_replay():
    # GUI/history is 1-based (EEGLAB parity); the 0-based Python API requires the
    # console to zero-base numeric channel selections so replayed history selects
    # the same channels. Channel-by-name and chantype selections must pass through.
    numeric = console_module._console_python_command("EEG = pop_select(EEG, 'channel', [1 3], 'rmchannel', [5]);")
    assert numeric == "EEG = pop_select(EEG, channel=[0, 2], rmchannel=[4])"
    by_name = console_module._console_python_command(
        "EEG = pop_select(EEG, 'channel', {'Fz' 'Cz'}, 'chantype', {'EEG'});"
    )
    assert by_name == "EEG = pop_select(EEG, channel=['Fz', 'Cz'], chantype=['EEG'])"
    for command in (numeric, by_name):
        ast.parse(command)


def test_prompt_safe_logging_install_restores_stream_handlers():
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    root_logger = logging.getLogger()
    root_logger.addHandler(handler)
    try:
        restore = console_module._install_prompt_safe_logging()

        assert isinstance(handler.stream, console_module._PromptSafeStream)

        restore()

        assert handler.stream is stream
    finally:
        root_logger.removeHandler(handler)


def test_prompt_safe_logging_handles_background_thread_records_without_traceback():
    logger = logging.getLogger("eegprep.tests.console_background")
    original_level = logger.level
    original_propagate = logger.propagate
    original_raise_exceptions = logging.raiseExceptions
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logging.raiseExceptions = True
    output = io.StringIO()
    errors = io.StringIO()
    handler = logging.StreamHandler(output)
    handler.setFormatter(logging.Formatter("%(levelname)s (%(name)s) %(message)s"))
    logger.addHandler(handler)
    restore = console_module._install_prompt_safe_logging()

    try:
        with redirect_stderr(errors):
            thread = threading.Thread(target=lambda: logger.info("worker progress"))
            thread.start()
            thread.join()
    finally:
        restore()
        logger.removeHandler(handler)
        logger.setLevel(original_level)
        logger.propagate = original_propagate
        logging.raiseExceptions = original_raise_exceptions

    assert "INFO (eegprep.tests.console_background) worker progress" in output.getvalue()
    assert "Logging error" not in errors.getvalue()
    assert "RuntimeError" not in errors.getvalue()


@pytest.mark.parametrize(
    ("source", "expected_targets"),
    [
        ("ALLEEG.append(new_eeg)", {"ALLEEG"}),
        ("EEG['data'].fill(0)", {"EEG"}),
        ("ALLEEG.append(new_eeg); ALLEEG.reverse()", {"ALLEEG"}),
        ("STUDY.update({'name': 'updated'})", {"STUDY"}),
        ("items.append(1)", set()),
        ("EEG.get('data')", set()),
        ("ALLCOM.append('command')", set()),
        ("not valid Python", set()),
    ],
)
def test_workspace_assignment_targets_detects_only_supported_mutations(source, expected_targets):
    assert console_module._workspace_assignment_targets(source) == expected_targets


@pytest.mark.parametrize(
    ("source", "expected_names", "expected_current_name", "expected_data"),
    [
        ("ALLEEG.append(new_eeg)", ["beta", "alpha", "new"], "alpha", None),
        ("EEG['data'].fill(0)", ["beta", "alpha"], "alpha", 0.0),
        ("EEG.pop('custom')", ["beta", "alpha"], "alpha", None),
        # Reordering ALLEEG keeps the same dataset current at its new index.
        (
            "ALLEEG.sort(key=lambda item: item['setname'])",
            ["alpha", "beta"],
            "alpha",
            None,
        ),
    ],
)
def test_console_in_place_mutations_sync_session_once(
    source,
    expected_names,
    expected_current_name,
    expected_data,
):
    session = EEGPrepSession()
    session.store_current(_demo_eeg("beta"), new=True)
    alpha = _demo_eeg("alpha")
    alpha["custom"] = "present"
    session.store_current(alpha, new=True)
    notifications = mock.Mock()
    session.add_change_listener(notifications)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})
    workspace.namespace["new_eeg"] = _demo_eeg("new")

    exec(source, workspace.namespace)
    workspace.after_execute(source)

    assert [item.get("setname") for item in session.ALLEEG] == expected_names
    assert session.EEG.get("setname") == expected_current_name
    if expected_data is not None:
        np.testing.assert_array_equal(session.EEG["data"], expected_data)
    if source == "EEG.pop('custom')":
        assert "custom" not in session.EEG
    assert session.ALLCOM == [source]
    notifications.assert_called_once_with(session)
    refresh.assert_called_once()


@pytest.mark.parametrize("source", ["ALLEEG.pop()"])
def test_console_alleeg_removal_reselects_a_remaining_dataset(source):
    session = EEGPrepSession()
    session.store_current(_demo_eeg("beta"), new=True)
    session.store_current(_demo_eeg("alpha"), new=True)
    notifications = mock.Mock()
    session.add_change_listener(notifications)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})

    exec(source, workspace.namespace)
    workspace.after_execute(source)

    assert len(session.ALLEEG) == 1
    assert session.CURRENTSET == [1]
    assert session.EEG is session.ALLEEG[0]
    assert session.ALLCOM == [source]
    notifications.assert_called_once_with(session)
    refresh.assert_called_once()


@pytest.mark.parametrize("source", ["ALLEEG.remove(ALLEEG[0])"])
def test_console_alleeg_removal_of_lower_dataset_keeps_current_dataset(source):
    session = EEGPrepSession()
    session.store_current(_demo_eeg("first"), new=True)
    session.store_current(_demo_eeg("second"), new=True)
    session.store_current(_demo_eeg("third"), new=True)
    session.apply_workspace_state(currentset=[2], command="")
    current = session.EEG
    workspace = EEGPrepConsoleWorkspace(session, refresh=mock.Mock(), exports={})

    exec(source, workspace.namespace)
    workspace.after_execute(source)

    assert [item.get("setname") for item in session.ALLEEG] == ["second", "third"]
    assert session.CURRENTSET == [1]
    assert session.EEG is current
    assert workspace.namespace["CURRENTSET"] == 1


def test_console_alleeg_clear_resets_the_dataset_selection():
    session = EEGPrepSession()
    session.store_current(_demo_eeg("demo"), new=True)
    notifications = mock.Mock()
    session.add_change_listener(notifications)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})
    source = "ALLEEG.clear()"

    exec(source, workspace.namespace)
    workspace.after_execute(source)

    assert session.ALLEEG == []
    assert session.CURRENTSET == []
    assert session.EEG["data"].size == 0
    assert session.ALLCOM == [source]
    notifications.assert_called_once_with(session)
    refresh.assert_called_once()


def test_console_study_in_place_update_syncs_state_and_history_once():
    session = EEGPrepSession()
    session.STUDY = {"name": "original", "datasetinfo": []}
    session.CURRENTSTUDY = 1
    notifications = mock.Mock()
    session.add_change_listener(notifications)
    refresh = mock.Mock()
    workspace = EEGPrepConsoleWorkspace(session, refresh=refresh, exports={})
    source = "STUDY.update({'name': 'updated'})"

    exec(source, workspace.namespace)
    workspace.after_execute(source)

    assert session.STUDY["name"] == "updated"
    assert session.CURRENTSTUDY == 1
    assert session.ALLCOM == [source]
    notifications.assert_called_once_with(session)
    refresh.assert_called_once()


def test_reref_history_replay_preserves_one_based_reference_and_exclusion():
    eeg = _demo_eeg()
    eeg["data"] = np.arange(40, dtype=float).reshape(4, 10)
    eeg.update(nbchan=4, pnts=10, trials=1, chanlocs=[{"labels": f"Ch{i + 1}"} for i in range(4)])
    out, command = pop_reref(eeg, [1], exclude=[4], keepref="on", return_com=True)
    namespace = {"EEG": eeg, "pop_reref": pop_reref}
    exec(console_module._console_python_command(command), namespace)
    np.testing.assert_array_equal(namespace["EEG"]["data"], out["data"])
    np.testing.assert_array_equal(out["data"][3], eeg["data"][3])


@pytest.mark.parametrize(("mode", "trials", "pnts"), [("cont", 1, 30504), ("epoch", 80, 384)])
def test_console_starts_with_sample_dataset(mode, trials, pnts):
    sessions = []
    namespaces = []

    def gui_launcher(*args, session, **kwargs):
        sessions.append(session)
        return SimpleNamespace(refresh=lambda: None)

    def shell_factory(namespace, banner):
        namespaces.append(namespace)
        return _FakeShell()

    assert console_module.run_console(["--full", mode], shell_factory=shell_factory, gui_launcher=gui_launcher) == 0
    session = sessions[0]
    namespace = namespaces[0]
    assert namespace["CURRENTSET"] == 1
    assert namespace["EEG"] is session.EEG
    assert session.EEG["data"].shape == ((32, pnts) if trials == 1 else (32, pnts, trials))
    assert "pop_loadset" in session.LASTCOM


@pytest.mark.parametrize("layout", ["no_folder", "folder_outside_checkout", "checkout_without_fdt"])
def test_console_starts_empty_when_sample_data_is_not_installed(layout, tmp_path, monkeypatch, caplog):
    namespaces = []
    sample_dir = tmp_path / "sample_data"
    if layout != "no_folder":
        sample_dir.mkdir()
        shutil.copy(eeglab_module.SAMPLE_DATA_DIR / "eeglab_data.set", sample_dir)
    if layout == "folder_outside_checkout":
        shutil.copy(eeglab_module.SAMPLE_DATA_DIR / "eeglab_data.fdt", sample_dir)
    if layout == "checkout_without_fdt":
        (tmp_path / "src" / "eegprep").mkdir(parents=True)
    monkeypatch.setattr(eeglab_module, "SAMPLE_DATA_DIR", sample_dir)
    monkeypatch.setattr(eeglab_module, "eegprep_sample_data", None)

    def shell_factory(namespace, banner):
        namespaces.append(namespace)
        return _FakeShell()

    with caplog.at_level("WARNING", logger=eeglab_module.__name__):
        status = console_module.run_console(
            ["cont"], shell_factory=shell_factory, gui_launcher=lambda *args, **kwargs: SimpleNamespace()
        )

    assert status == 0
    assert namespaces[0]["CURRENTSET"] == 0
    assert "eeglab_data.set" in caplog.text
    assert 'pip install "eegprep[full]"' in caplog.text
    assert "git clone https://github.com/sccn/eegprep" in caplog.text


_FRESH_INSTALL_CONSOLE = textwrap.dedent(
    """
    import json
    from types import SimpleNamespace

    from eegprep.functions.adminfunc import console


    class Shell:
        events = SimpleNamespace(register=lambda name, callback: None)
        history_manager = None
        execution_count = 1

        def enable_matplotlib(self, gui):
            pass

        def __call__(self):
            pass


    loaded = {}
    for mode in ("cont", "epoch"):
        namespaces = []
        console.run_console(
            [mode],
            shell_factory=lambda namespace, banner: namespaces.append(namespace) or Shell(),
            gui_launcher=lambda *args, **kwargs: SimpleNamespace(),
        )
        loaded[mode] = {"shape": list(namespaces[0]["EEG"]["data"].shape), "command": namespaces[0]["LASTCOM"]}
    print(json.dumps(loaded))
    """
)


@pytest.mark.slow
def test_installed_wheels_open_both_sample_recordings_from_eegprep_sample_data(tmp_path):
    """Built wheels in a fresh environment have no source checkout, so the recordings come from the package."""
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv builds the wheels and the fresh environment")
    dist = tmp_path / "dist"
    for project in (REPO_ROOT, REPO_ROOT / "packages" / "eegprep-sample-data"):
        subprocess.run([uv, "build", "--out-dir", str(dist), str(project)], check=True)
    wheels = sorted(dist.glob("*.whl"))
    with zipfile.ZipFile(next(dist.glob("eegprep_sample_data-*.whl"))) as wheel:
        for name in ("eeglab_data.set", "eeglab_data.fdt", "eeglab_data_epochs_ica.set", "eeglab_data_epochs_ica.fdt"):
            assert wheel.read(f"eegprep_sample_data/data/{name}") == (REPO_ROOT / "sample_data" / name).read_bytes()
    environment = tmp_path / "env"
    subprocess.run([uv, "venv", "--python", sys.executable, str(environment)], check=True)
    python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([uv, "pip", "install", "--python", str(python), *map(str, wheels)], check=True)

    result = subprocess.run(
        [str(python), "-I", "-c", _FRESH_INSTALL_CONSOLE], cwd=tmp_path, check=True, capture_output=True, text=True
    )

    loaded = json.loads(result.stdout.splitlines()[-1])
    assert loaded["cont"]["shape"] == [32, 30504]
    assert loaded["epoch"]["shape"] == [32, 384, 80]
    assert all("eegprep_sample_data" in item["command"] for item in loaded.values()), loaded


def test_history_replay_of_eeg_assignment_from_pop_without_history_command_keeps_eeg(tmp_path):
    from eegprep.functions.popfunc.pop_saveset import pop_saveset

    session = EEGPrepSession()
    eeg = _demo_eeg()
    eeg["times"] = np.arange(eeg["pnts"], dtype=float)
    session.store_current(eeg, new=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_saveset": pop_saveset})
    save_file = os.fspath(tmp_path / "test.set")
    command = f"EEG = pop_saveset(EEG, {save_file!r})"
    session.add_history(command)

    workspace.execute_history_command(command)

    assert workspace.namespace["EEG"] is session.EEG
    assert session.EEG["filename"] == "test.set"
    assert session.EEG["saved"] == "yes" and session.ALLEEG[0]["saved"] == "yes"
    assert session.ALLCOM == [command]


def test_eeg_assignment_from_deferred_browser_pop_records_nothing_until_accept():
    session = EEGPrepSession()
    session.store_current(_demo_eeg(), new=True, mark_saved=True)
    workspace = EEGPrepConsoleWorkspace(session, exports={"pop_rejcont": _fake_pop_rejcont_browser})

    _run_console(workspace, "EEG = pop_rejcont(EEG)")

    assert workspace.namespace["EEG"] is session.EEG
    assert session.ALLCOM == [] and session.LASTCOM == ""
    assert session.EEG["saved"] == "yes"
