"""Current eeglab_tests coverage for editing individual event values."""

import numpy as np

from eegprep.functions.popfunc.pop_editeventvals import pop_editeventvals, pop_editeventvals_dialog_spec
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from tests.eeglab_tests import eeglab_test


@eeglab_test(
    "unittesting_popfunc/pop_editeventvals/popfunc_pop_editeventvals_wrapperTest.m", "test_test_pop_editeventvals"
)
def test_reference_editeventvals_original_recording(eeglab_backend, eeglab_suite_root):
    eeg = eeglab_backend("pop_loadset", str(eeglab_suite_root / "eeglab/sample_data/eeglab_data.set"))
    eeglab_backend(
        "pop_editeventvals",
        eeg,
        "changefield",
        np.array([[1.0, "latency", 1.1]], dtype=object),
        "changefield",
        np.array([[1.0, "position", 2.0]], dtype=object),
    )


def test_pop_editeventvals_current_suite_changes_multiple_fields_on_one_event():
    eeg = pop_loadset("sample_data/eeglab_data.set")

    output = pop_editeventvals(
        eeg,
        "changefield",
        [1, "latency", 1.1],
        "changefield",
        [1, "position", 2],
    )

    expected_latency = (1.1 - eeg["xmin"]) * eeg["srate"] + 1
    changed = [event for event in output["event"] if np.isclose(event["latency"], expected_latency)]
    assert len(changed) == 1
    assert changed[0]["position"] == 2
    assert output["urevent"][changed[0]["urevent"]]["latency"] == expected_latency


def test_event_editor_leaves_one_row_between_fields_and_navigation(qt_dialogs):
    eeg = {"event": [{"latency": 1, "type": "A", "stimulus_category_at_trial_onset": 1}], "srate": 100, "trials": 1}
    spec = pop_editeventvals_dialog_spec(eeg)
    widgets = qt_dialogs.build(spec)
    dialog = qt_dialogs.dialogs[-1]
    dialog.show()
    assert widgets["desc_latency"].text() == "latency (sec)"
    assert spec.geometry[-4] == (1,)
    assert (
        widgets["desc_latency"].x() == widgets["desc_type"].x() == widgets["desc_stimulus_category_at_trial_onset"].x()
    )
    button = widgets["append_button"]
    assert button.width() >= button.sizeHint().width()
