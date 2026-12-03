from __future__ import annotations

import os

import numpy as np
import numpy.testing as npt
import pytest

from eegprep.functions.popfunc.pop_comments import pop_comments, pop_comments_dialog_spec
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from tests.eeglab_tests import eeglab_test
from tests.fixtures import SAMPLE_DATASET_PATH


@pytest.mark.gui
@pytest.mark.parametrize("filename", ["eeglab_data.set", "eeglab_data_epochs_ica.set"])
def test_tutorial_comments_wrap_for_display_and_preserve_saved_text(qt_dialogs, filename):
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH.with_name(filename)))
    comments = eeg["comments"]
    expected = comments if isinstance(comments, str) else "\n".join(str(row).rstrip() for row in comments)

    class Renderer:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec)
            displayed = widgets["comments"].toPlainText()
            assert displayed.split() == expected.split()
            assert max(map(len, displayed.splitlines())) <= 53
            return {"comments": widgets["comments"].toPlainText()}

    out, command = pop_comments(eeg, renderer=Renderer(), return_com=True)
    assert out["comments"] == expected
    assert "\n" in out["comments"]
    assert "{" in command


@pytest.mark.gui
@pytest.mark.parametrize(
    ("size", "editor", "cancel", "save"),
    [
        ((1394, 840), (181, 97, 1134, 582), (181, 713, 216, 68), (1046, 713, 216, 68)),
        ((950, 620), (124, 72, 773, 430), (124, 527, 147, 51), (712, 527, 147, 51)),
    ],
)
def test_comments_figure_resizes_like_matlab(qt_dialogs, size, editor, cancel, save):
    qt = pytest.importorskip("PySide6.QtWidgets")
    widget = qt_dialogs.build(pop_comments_dialog_spec("Dataset notes", "Initial text"))["comments"]
    dialog = widget.window()
    dialog.resize(*size)
    dialog.show()
    qt.QApplication.processEvents()
    buttons = {button.text(): button for button in dialog.findChildren(qt.QPushButton)}
    for control, ref in [(widget, editor), (buttons["CANCEL"], cancel), (buttons["SAVE"], save)]:
        assert control.geometry().getRect() == pytest.approx(ref, abs=1)
    assert widget.font().family() == "Courier"
    assert widget.font().pointSizeF() == 10
    title = dialog.findChild(qt.QLabel)
    assert title.text() == "Dataset notes"
    assert abs(title.geometry().center().x() - 0.5175 * size[0]) < 2
    assert title.geometry().bottom() < editor[1]


@pytest.mark.gui
def test_comments_figure_fits_the_screen(qt_dialogs):
    qt = pytest.importorskip("PySide6.QtWidgets")
    spec = pop_comments_dialog_spec("Dataset notes", "Initial text")
    dialog = qt_dialogs.build(spec)["comments"].window()
    available = qt.QApplication.primaryScreen().availableGeometry().size()
    assert available.width() < spec.size[0] or available.height() < spec.size[1]
    assert dialog.width() <= available.width()
    assert dialog.height() <= available.height()


def _eeg():
    return {
        "setname": "demo",
        "comments": "old comment",
        "data": np.zeros((1, 4), dtype=np.float32),
        "nbchan": 1,
        "pnts": 4,
        "trials": 1,
        "srate": 100.0,
        "xmin": 0.0,
        "xmax": 0.03,
        "times": np.arange(4),
        "event": [],
        "urevent": [],
        "epoch": [],
    }


def _source_strvcat(*rows):
    width = max(map(len, rows))
    return np.array([row.ljust(width) for row in rows])


@eeglab_test("unittesting_popfunc/pop_comments/popfunc_pop_comments_wrapperTest.m", "test_pass_newcomments")
def test_reference_comments_replacement(eeglab_backend):
    comments = np.array([["Line nr. 1", "This is line nr.2", " ", "And this is the final line"]], dtype=object)
    first, second = "New line 1", "And this one is also new                             "
    new_comments = np.array([[first, second]], dtype=object)
    result, _command = eeglab_backend("pop_comments", comments, "", new_comments, nargout=2)
    # near.m compares character codes at 1e-4, hence requires exact characters.
    npt.assert_array_equal(result, _source_strvcat(first, second))


@eeglab_test("unittesting_popfunc/pop_comments/popfunc_pop_comments_wrapperTest.m", "test_pass_newcomments_concat")
def test_reference_comments_concatenation(eeglab_backend):
    old = ("Line nr. 1", "This is line nr.2", " ", "And this is the final line                           ")
    new = ("New line 1", "And this one is also new                             ")
    comments, new_comments = np.array([old], dtype=object), np.array([new], dtype=object)
    result, _command = eeglab_backend("pop_comments", comments, "", new_comments, 1.0, nargout=2)
    npt.assert_array_equal(result, _source_strvcat(*old, *new))


def _reference_step(label: str) -> None:
    # A killed runner never flushes pytest's capture.
    os.write(1, f"pop_comments workflow: {label}\n".encode())


@eeglab_test("unittesting_popfunc/pop_comments/popfunc_pop_comments_wrapperTest.m", "test_test_pop_comments")
def test_reference_comments_original_workflow(eeglab_backend, eeglab_suite_root):
    for old in ("", "another "):
        new = "test pass!"
        _reference_step(f"replace {old!r}")
        new = eeglab_backend("pop_comments", old, "Testing!", new, 0.0)
        _reference_step(f"concat {old!r}")
        new = eeglab_backend("pop_comments", old, "Testing!", new, 1.0)
    new = np.array([["test pass!", "pass again!"]], dtype=object)
    _reference_step("cell replace")
    new = eeglab_backend("pop_comments", "another ", "Testing!", new, 0.0)
    _reference_step("cell concat")
    new = eeglab_backend("pop_comments", "another ", "Testing!", new, 1.0)
    dataset = eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"
    if not dataset.is_file():
        pytest.fail(f"sample dataset missing: {dataset}", pytrace=False)
    _reference_step("pop_loadset")
    eeg = eeglab_backend("pop_loadset", str(dataset))
    for concatenate in (1.0, 0.0):
        _reference_step(f"dataset concat {concatenate}")
        eeg["comments"] = eeglab_backend(
            "pop_comments",
            eeg["comments"],
            "",
            _source_strvcat("un exemple", " ", "de nouveau dataset"),
            concatenate,
        )


def test_pop_comments_replaces_eeg_comments_without_mutating_input():
    eeg = _eeg()

    out, com = pop_comments(eeg, "", "new comment", return_com=True)

    assert eeg["comments"] == "old comment"
    assert out["comments"] == "new comment"
    assert com == "EEG = pop_comments(EEG, '', 'new comment');"


def test_pop_comments_gui_uses_renderer_text_and_cancel_returns_original():
    class Renderer:
        def __init__(self, result):
            self.result = result
            self.spec = None

        def run(self, spec, initial_values=None):
            self.spec = spec
            return self.result

    renderer = Renderer({"comments": "from gui"})
    eeg = _eeg()

    out, com = pop_comments(eeg, "About this dataset", gui=True, renderer=renderer, return_com=True)

    assert renderer.spec is not None
    assert renderer.spec.title == "Read/Enter text -- pop_comments()"
    assert renderer.spec.function_name == "pop_comments"
    assert out["comments"] == "from gui"
    assert com == "EEG = pop_comments(EEG, '', 'from gui');"

    cancelled = pop_comments(eeg, gui=True, renderer=Renderer(None))
    assert cancelled is not eeg
    npt.assert_array_equal(cancelled["data"], eeg["data"])
    assert cancelled["comments"] == eeg["comments"]
    assert cancelled["setname"] == eeg["setname"]


def test_pop_comments_current_suite_replaces_cell_comments():
    old_comments = ["Line nr. 1", "This is line nr.2", " ", "And this is the final line"]

    result = pop_comments(old_comments, "", ["New line 1", "And this one is also new"])

    assert result == "New line 1\nAnd this one is also new"


def test_pop_comments_current_suite_concatenates_cell_comments():
    old_comments = ["Line nr. 1", "This is line nr.2", " ", "And this is the final line"]

    result = pop_comments(old_comments, "", ["New line 1", "And this one is also new"], 1)

    assert result == (
        "Line nr. 1\nThis is line nr.2\n\nAnd this is the final line\nNew line 1\nAnd this one is also new"
    )


def test_pop_comments_current_suite_string_cell_and_dataset_workflow():
    assert pop_comments("", "Testing!", "test pass!", 0) == "test pass!"
    assert pop_comments("", "Testing!", "test pass!", 1) == "test pass!"
    assert pop_comments("another ", "Testing!", "test pass!", 0) == "test pass!"
    assert pop_comments("another ", "Testing!", "test pass!", 1) == "another\ntest pass!"
    assert pop_comments("another ", "Testing!", ["test pass!", "pass again!"], 0) == "test pass!\npass again!"
    assert pop_comments("another ", "Testing!", ["test pass!", "pass again!"], 1) == (
        "another\ntest pass!\npass again!"
    )

    eeg = _eeg()
    eeg["comments"] = pop_comments(eeg["comments"], "", ["un exemple", " ", "de nouveau dataset"], 1)
    assert eeg["comments"].endswith("un exemple\n\nde nouveau dataset")
    eeg["comments"] = pop_comments(eeg["comments"], "", ["un exemple", " ", "de nouveau dataset"], 0)
    assert eeg["comments"] == "un exemple\n\nde nouveau dataset"
