import ast
import copy
import os
import sys
import time

import numpy as np
import pytest
import scipy.io

from eegprep.functions.adminfunc.console import _console_python_command
from eegprep.functions.guifunc.spec import controls_by_tag
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.studyfunc.pop_addindepvar import (
    apply_addindepvar_combine,
    pop_addindepvar,
    pop_addindepvar_dialog_spec,
)
from eegprep.functions.studyfunc.pop_loadstudy import pop_loadstudy
from eegprep.functions.studyfunc.pop_study import pop_study, pop_study_dialog_spec
from eegprep.functions.studyfunc.pop_studydesign import (
    apply_studydesign_add,
    apply_studydesign_delete,
    apply_studydesign_delete_variable,
    apply_studydesign_new_variable,
    apply_studydesign_rename,
    apply_studydesign_select,
    apply_studydesign_select_subjects,
    apply_studydesign_set_subjects,
    commit_studydesign_editor,
    pop_studydesign,
    pop_studydesign_dialog_spec,
    studydesign_editor_state,
    studydesign_factor_lines,
)
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_editset import std_editset
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_maketrialinfo import std_maketrialinfo
from tests.fixtures import create_test_eeg


class _Renderer:
    def __init__(self, result):
        self.result = result

    def run(self, spec, initial_values=None):
        self.spec = spec
        return self.result


def _study_inputs():
    eeg = create_test_eeg(n_channels=2, n_samples=10)
    eeg.update({"setname": "one", "subject": "S01", "condition": "target", "filename": "one.set"})
    study, alleeg = pop_study(None, [eeg], name="Study")
    return study, alleeg


def test_pop_study_dialog_spec_exposes_ten_rows_per_page():
    datasets = []
    for index in range(12):
        eeg = create_test_eeg(n_channels=2, n_samples=10)
        eeg.update({"setname": f"set{index + 1}", "subject": f"S{index + 1:02d}", "filename": f"set{index + 1}.set"})
        datasets.append(eeg)
    study, alleeg = pop_study(None, datasets, name="Study")

    spec = pop_study_dialog_spec(study, alleeg)
    controls = controls_by_tag(spec)

    assert "dataset_12_subject" not in controls
    second = controls_by_tag(pop_study_dialog_spec(study, alleeg, page=2))
    assert second["dataset_12_subject"].value == "S12"
    assert second["dataset_13_components"].string == ""


def test_pop_study_gui_updates_metadata_and_returns_python_history():
    study, alleeg = _study_inputs()
    renderer = _Renderer(
        {
            "name": "Edited",
            "task": "task",
            "notes": "notes",
            "dataset_1_subject": "S02",
            "dataset_1_session": "2",
            "dataset_1_run": "1",
            "dataset_1_condition": "standard",
            "dataset_1_group": "control",
        }
    )

    edited, edited_alleeg, command = pop_study(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert edited["name"] == "Edited"
    assert edited["datasetinfo"][0]["subject"] == "S02"
    assert edited["datasetinfo"][0]["session"] == 2
    assert edited_alleeg[0]["condition"] == "standard"
    assert "'commands'" in command
    python_command = _console_python_command(command)
    ast.parse(python_command)
    namespace = {"STUDY": study, "ALLEEG": alleeg, "std_editset": std_editset, "std_checkset": std_checkset}
    exec(python_command, namespace)
    assert namespace["STUDY"]["datasetinfo"][0]["subject"] == "S02"
    assert namespace["ALLEEG"][0]["condition"] == "standard"


def test_pop_study_gui_ignores_untouched_components_button_label():
    study, alleeg = _study_inputs()
    renderer = _Renderer(
        {
            "name": "Edited",
            "task": "",
            "notes": "",
            "dataset_1_subject": "S02",
            "dataset_1_components": "All comp.",
        }
    )

    edited, _edited_alleeg, command = pop_study(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert edited["datasetinfo"][0]["subject"] == "S02"
    assert "comps" not in command
    ast.parse(_console_python_command(command))


def test_pop_study_gui_records_selected_components():
    study, alleeg = _study_inputs()
    renderer = _Renderer(
        {
            "name": "Study",
            "task": "",
            "notes": "",
            "dataset_1_components": [1, 2],
        }
    )

    edited, _edited_alleeg, command = pop_study(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert edited["datasetinfo"][0]["comps"] == [1, 2]
    assert "'comps', [1 2]" in command
    ast.parse(_console_python_command(command))


def test_pop_study_clear_removes_selected_rows_after_other_edits():
    _, base = _study_inputs()
    datasets = [dict(base[0], filename=f"{i}.set", subject=f"S{i}") for i in range(4)]
    result = {"dataset_1_filename": "", "dataset_3_filename": "", "dataset_4_subject": "Last"}
    study, edited, com = pop_study(None, datasets, gui=True, renderer=_Renderer(result), return_com=True)
    assert [row["subject"] for row in study["datasetinfo"]] == ["S1", "Last"]
    assert [eeg["filename"] for eeg in edited] == ["1.set", "3.set"]
    assert "'remove'" in com


def test_loaded_study_pages_keep_unsubmitted_rows_and_cancel(qt_dialogs):
    _, base = _study_inputs()
    datasets = [dict(base[0], filename=f"{i}.set", subject=f"S{i}") for i in range(1, 13)]
    study, datasets = pop_study(
        None,
        datasets,
        commands=["index", 1, "comps", [1, 2, 3], "index", 2, "comps", [1, 2, 3], "index", 12, "comps", [1, 2, 3]],
    )

    class EditPages:
        def __init__(self, cancel=False):
            self.count = 0
            self.cancel = cancel

        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec, initial_values)
            dialog = qt_dialogs.dialogs[-1]
            dialog.show()
            self.count += 1
            assert len([k for k in widgets if k.endswith("_filename")]) == 10
            first_subject = widgets["dataset_1_subject"]
            assert widgets["page"].text().strip() == "Page 1"
            assert widgets["dataset_1_number"].text() == "1"
            assert widgets["dataset_1_components"].text() == "Comp.: 1 2 3"
            widgets["dataset_1_clear"].click()
            widgets["dataset_1_filename"].setText("1.set")
            widgets["dataset_1_subject"].setText("First")

            widgets["next_page"].click()
            assert dialog.isVisible()
            assert widgets["dataset_1_subject"] is first_subject
            assert widgets["page"].text().strip() == "Page 2"
            assert widgets["dataset_1_number"].text() == "11"
            assert widgets["dataset_1_subject"].text() == "S11"
            widgets["dataset_1_subject"].setText("Eleventh")
            widgets["dataset_2_clear"].click()
            widgets["dataset_2_filename"].setText("12.set")
            widgets["dataset_2_subject"].setText("S2")
            if self.cancel:
                return None

            widgets["prev_page"].click()
            assert dialog.isVisible()
            assert widgets["page"].text().strip() == "Page 1"
            assert widgets["dataset_1_number"].text() == "1"
            assert widgets["dataset_1_subject"].text() == "First"
            assert widgets["dataset_1_components"].text() == "All comp."
            assert widgets["dataset_2_components"].text() == "All comp."

            widgets["next_page"].click()
            assert dialog.isVisible()
            assert widgets["page"].text().strip() == "Page 2"
            assert widgets["dataset_1_number"].text() == "11"
            assert widgets["dataset_1_subject"].text() == "Eleventh"
            assert widgets["dataset_2_components"].text() == "All comp."
            assert widgets["dataset_3_components"].text() == ""
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    renderer = EditPages()
    edited, updated, command = pop_study(study, datasets, gui=True, renderer=renderer, return_com=True)
    assert renderer.count == 1
    assert len(edited["datasetinfo"]) == len(updated) == 12
    assert [edited["datasetinfo"][i]["subject"] for i in (0, 10)] == ["First", "Eleventh"]
    assert [edited["datasetinfo"][i]["comps"] for i in (0, 1, 11)] == [[], [], []]
    assert "Eleventh" in command
    cancel_renderer = EditPages(True)
    _, unchanged, command = pop_study(study, datasets, gui=True, renderer=cancel_renderer, return_com=True)
    assert cancel_renderer.count == 1
    assert unchanged[0]["subject"] == "S1" and command == ""


def test_pop_study_page_turn_updates_component_count(qt_dialogs):
    _, base = _study_inputs()
    datasets = [dict(base[0], filename=f"{i}.set", subject=f"S{i}") for i in range(1, 13)]
    datasets[10] = dict(datasets[10], icaweights=np.eye(2), icasphere=np.eye(2))
    study, datasets = pop_study(None, datasets)

    class PickPageTwoComponents:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec, initial_values)
            widgets["next_page"].click()
            qt_dialogs.answers["listdlg2"] = ([2], 1, "")
            widgets["dataset_1_components"].click()
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    edited, _updated = pop_study(study, datasets, gui=True, renderer=PickPageTwoComponents())
    assert qt_dialogs.calls[-1][0] == "listdlg2"
    assert qt_dialogs.calls[-1][1]["liststring"] == ["IC 1", "IC 2"]
    assert not any("No components found" in text for _title, text in qt_dialogs.messages)
    assert edited["datasetinfo"][10]["comps"] == [2]
    assert edited["datasetinfo"][0]["comps"] == []


def test_pop_study_bad_typed_filename_stops_page_change(tmp_path, qt_dialogs):
    _, base = _study_inputs()
    datasets = [dict(base[0], filename=f"{i}.set", subject=f"S{i}") for i in range(1, 13)]
    study, datasets = pop_study(None, datasets)

    class BadTypedOnNextPage:
        def run(self, spec, initial_values=None):
            widgets = qt_dialogs.build(spec, initial_values)
            widgets["dataset_1_filename"].setText(str(tmp_path / "missing.set"))
            widgets["next_page"].click()
            assert len(qt_dialogs.messages) == 1
            assert widgets["page"].text().strip() == "Page 1"
            assert widgets["dataset_1_filename"].text() == "1.set"
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    edited, updated = pop_study(study, datasets, gui=True, renderer=BadTypedOnNextPage())
    assert len(edited["datasetinfo"]) == len(updated) == 12
    assert edited["datasetinfo"][0]["filename"] == "1.set"


def test_pop_study_dialog_spec_handles_numpy_component_lists():
    study, alleeg = _study_inputs()
    study["datasetinfo"][0]["comps"] = np.array([1, 2, 3, 4])

    spec = pop_study_dialog_spec(study, alleeg)
    controls = controls_by_tag(spec)

    assert controls["dataset_1_components"].string == "Comp.: 1 2 ..."
    assert controls["dataset_1_components"].value == [1, 2, 3, 4]


def test_pop_study_gui_clear_resets_components_to_all():
    # The Clear button leaves an empty component list on the row; OK must accept it
    # (comps=[] means all components, as in EEGLAB) instead of raising.
    study, alleeg = _study_inputs()
    study["datasetinfo"][0]["comps"] = [1, 2]
    renderer = _Renderer({"name": "Study", "task": "", "notes": "", "dataset_1_components": []})

    edited, _edited_alleeg, command = pop_study(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert edited["datasetinfo"][0]["comps"] == []
    assert "'comps', []" in command
    ast.parse(_console_python_command(command))


def test_pop_study_browse_loads_dataset_header_and_fills_row(tmp_path, qt_dialogs, monkeypatch):
    from eegprep.functions.popfunc.pop_saveset import pop_saveset

    eeg = create_test_eeg(n_channels=2, n_samples=10)
    eeg.update(
        {
            "setname": "sub07",
            "subject": "S07",
            "session": 2,
            "run": 3,
            "condition": "oddball",
            "group": "patient",
            "icaweights": np.eye(2),
            "icasphere": np.eye(2),
        }
    )
    set_path = tmp_path / "sub07.set"
    pop_saveset(eeg, str(set_path))
    initial = create_test_eeg(n_channels=2, n_samples=10)
    initial.update({"setname": "initial", "subject": "S01", "filename": "initial.set"})
    monkeypatch.setattr(qt_dialogs.qt, "choose_path", lambda *_a, **_kw: str(set_path))

    class BrowseThenAccept:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            widgets = qt_dialogs.build(spec, initial_values)
            if self.opens == 1:
                assert widgets["dataset_1_subject"].text() == "S01"
                widgets["name"].setText("Loaded Study")
                widgets["dataset_1_browse"].click()
            else:
                assert widgets["name"].text() == "Loaded Study"
                assert widgets["dataset_1_subject"].text() == "S07"
                assert widgets["dataset_1_session"].text() == "2"
                assert widgets["dataset_1_run"].text() == "3"
                assert widgets["dataset_1_condition"].text() == "oddball"
                assert widgets["dataset_1_group"].text() == "patient"
                assert widgets["dataset_1_components"].text() == "All comp."
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    renderer = BrowseThenAccept()
    study, alleeg, command = pop_study(None, [initial], gui=True, renderer=renderer, return_com=True)
    assert renderer.opens == 2
    assert study["name"] == "Loaded Study"
    assert study["datasetinfo"][0]["subject"] == "S07"
    assert "'load'" in command


def test_pop_study_select_by_rv_updates_component_buttons_and_commands(tmp_path, qt_dialogs):
    d1 = create_test_eeg(n_channels=3, n_samples=10)
    d1.update(
        {
            "setname": "d1",
            "subject": "S01",
            "filename": "d1.set",
            "icaweights": np.eye(3),
            "icasphere": np.eye(3),
            "dipfit": {"model": [{"rv": 0.04}, {"rv": 0.22}, {"rv": 0.11}]},
        }
    )
    d2 = create_test_eeg(n_channels=3, n_samples=10)
    d2.update(
        {
            "setname": "d2",
            "subject": "S02",
            "filename": "d2.set",
            "icaweights": np.eye(3),
            "icasphere": np.eye(3),
            "dipfit": {"model": [{"rv": 0.30}, {"rv": 0.08}, {"rv": 0.50}]},
        }
    )
    d3 = create_test_eeg(n_channels=3, n_samples=10)
    d3.update(
        {
            "setname": "d3",
            "subject": "S03",
            "icaweights": np.eye(3),
            "icasphere": np.eye(3),
            "dipfit": {"model": [{"rv": 0.01}, {"rv": 0.90}, {"rv": 0.90}]},
        }
    )
    d3_path = tmp_path / "d3.set"
    pop_saveset(d3, str(d3_path))
    study, alleeg = pop_study(None, [d1, d2], name="RVStudy")
    study["cluster"] = [
        {"name": "ParentCluster", "sets": [[1]], "comps": [1], "child": ["Cls 1"]},
        {"name": "Cls 1", "sets": [[1]], "comps": [1], "child": []},
    ]

    class SelectByRvFlow:
        def __init__(self):
            self.titles = []

        def run(self, spec, initial_values=None):
            self.titles.append(spec.title)
            widgets = qt_dialogs.build(spec, initial_values)
            if len(self.titles) == 1:
                widgets["select_by_rv"].click()
            elif len(self.titles) == 2:
                assert spec.title == "pop_study():  Pre-select components"
                assert "Enter maximum residual (topo map - dipole proj.) var. (in %)" in spec.controls[0].string
                assert "NOTE: This will delete any existing component clusters!" in spec.controls[0].string
                assert widgets["rv"].text() == "15"
                assert widgets["inbrain"].isChecked() is True
                widgets["inbrain"].setChecked(False)
            elif len(self.titles) == 3:
                assert widgets["dataset_1_components"].text() == "Comp.: 1 3"
                assert widgets["dataset_2_components"].text() == "Comp.: 2"
                assert widgets["delete_cluster_info"].isChecked() is True
                qt_dialogs.qt.QtDialogRenderer._apply_study_component_selection(
                    widgets,
                    controls_by_tag(spec)["dataset_2_components"].callback.params,
                    [3],
                )
                widgets["dataset_3_filename"].setText(str(d3_path))
                widgets["dataset_3_filename"].returnPressed.emit()
            else:
                assert widgets["dataset_2_components"].text() == "Comp.: 3"
                assert widgets["dataset_3_components"].text() == "All comp."
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    flow = SelectByRvFlow()
    edited, _alleeg, command = pop_study(study, alleeg, gui=True, renderer=flow, return_com=True)
    assert len(flow.titles) == 4
    assert edited["datasetinfo"][0]["comps"] == [1, 3]
    assert edited["datasetinfo"][1]["comps"] == [3]
    assert edited["datasetinfo"][2]["comps"] == [1, 2, 3]
    assert [c["name"] for c in edited["cluster"]] == ["ParentCluster"]
    assert "'inbrain', 'off', 'dipselect', 0.15" in command
    assert command.index("'dipselect'") < command.index("'comps', [3]")
    assert command.index("'dipselect'") < command.index("'comps', []")
    ns = {
        "STUDY": copy.deepcopy(study),
        "ALLEEG": copy.deepcopy(alleeg),
        "std_editset": std_editset,
        "std_checkset": std_checkset,
    }
    exec(_console_python_command(command), ns)
    assert ns["STUDY"]["datasetinfo"][2]["comps"] == [1, 2, 3]


def test_pop_study_dialog_spec_reads_new_study_rows_from_alleeg_without_defaults():
    eeg = create_test_eeg(n_channels=4, n_samples=10)
    eeg.update(
        {"setname": "raw", "subject": "", "filename": "raw.set", "icaweights": np.eye(4), "icasphere": np.eye(4)}
    )

    new_controls = controls_by_tag(pop_study_dialog_spec(None, [eeg]))
    assert new_controls["dataset_1_subject"].value == ""
    assert new_controls["dataset_1_components"].string == "All comp."
    assert new_controls["dataset_1_components"].value == []

    existing = {"datasetinfo": [{"filename": "raw.set", "filepath": "", "subject": "S99", "comps": [1, 2]}]}
    existing_controls = controls_by_tag(pop_study_dialog_spec(existing, [eeg]))
    assert existing_controls["dataset_1_subject"].value == "S99"
    assert existing_controls["dataset_1_components"].string == "Comp.: 1 2"


def test_pop_study_requires_subject_for_every_dataset_row(qt_dialogs):
    eeg = create_test_eeg(n_channels=2, n_samples=10)
    eeg.update({"setname": "one", "subject": "", "filename": "one.set"})

    class MissingSubjectThenFix:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            widgets = qt_dialogs.build(spec, initial_values)
            if self.opens == 1:
                widgets["name"].setText("KeptName")
            else:
                assert widgets["name"].text() == "KeptName"
                widgets["dataset_1_subject"].setText("S01")
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    renderer = MissingSubjectThenFix()
    study, _alleeg = pop_study(None, [eeg], gui=True, renderer=renderer)
    assert renderer.opens == 2
    assert ("Error", "All datasets must have a subject name or code") in qt_dialogs.messages
    assert study["name"] == "KeptName"
    assert study["datasetinfo"][0]["subject"] == "S01"


def test_pop_study_delete_cluster_checkbox_toggles_rows_and_warns_without_clusters(qt_dialogs):
    study, alleeg = _study_inputs()
    no_clust_widgets = qt_dialogs.build(pop_study_dialog_spec(study, alleeg))
    assert no_clust_widgets["dataset_1_filename"].isReadOnly() is False
    assert no_clust_widgets["dataset_1_browse"].isEnabled() is True
    no_clust_widgets["delete_cluster_info"].click()
    assert no_clust_widgets["delete_cluster_info"].isChecked() is False
    assert any("No cluster present" in text for _title, text in qt_dialogs.messages)

    matlab_parent_study = dict(study, cluster=[{"name": "Parentcluster 1", "sets": [[1]], "comps": [1], "child": []}])
    matlab_parent_widgets = qt_dialogs.build(pop_study_dialog_spec(matlab_parent_study, alleeg))
    assert matlab_parent_widgets["dataset_1_filename"].isReadOnly() is False
    assert matlab_parent_widgets["dataset_1_browse"].isEnabled() is True

    study["cluster"] = [
        {"name": "ParentCluster", "sets": [[1]], "comps": [1], "child": ["Cls 1"]},
        {"name": "Cls 1", "sets": [[1]], "comps": [1], "child": []},
    ]
    clust_widgets = qt_dialogs.build(pop_study_dialog_spec(study, alleeg))
    for row in range(1, 11):
        assert clust_widgets[f"dataset_{row}_filename"].isReadOnly() is True
        assert clust_widgets[f"dataset_{row}_browse"].isEnabled() is False
        assert clust_widgets[f"dataset_{row}_session"].isEnabled() is False
        assert clust_widgets[f"dataset_{row}_components"].isEnabled() is False
        assert clust_widgets[f"dataset_{row}_subject"].isEnabled() is True

    clust_widgets["delete_cluster_info"].setChecked(True)
    for row in range(1, 11):
        assert clust_widgets[f"dataset_{row}_filename"].isReadOnly() is False
        assert clust_widgets[f"dataset_{row}_browse"].isEnabled() is True
        assert clust_widgets[f"dataset_{row}_session"].isEnabled() is True
        assert clust_widgets[f"dataset_{row}_components"].isEnabled() is True


def test_pop_study_dialog_title_and_header_for_new_and_existing_study():
    study, alleeg = _study_inputs()
    new_spec = pop_study_dialog_spec(None, alleeg)
    edit_spec = pop_study_dialog_spec(study, alleeg)

    assert new_spec.title == "Create a new STUDY set -- pop_study()"
    assert edit_spec.title == "Create a new STUDY set -- pop_study()"
    assert new_spec.controls[0].string == "Create a new STUDY set"
    assert edit_spec.controls[0].string == "Edit STUDY set information - remember to save changes"


def test_pop_study_gui_prompts_when_channel_locations_are_missing(tmp_path, monkeypatch):
    import eegprep.functions.studyfunc.pop_study as pop_study_mod
    from eegprep.functions.popfunc.pop_saveset import pop_saveset

    eeg = create_test_eeg(n_channels=3, n_samples=10)
    eeg["chanlocs"] = []
    eeg.update({"setname": "nolocs", "subject": "S01"})
    eeg = pop_saveset(eeg, str(tmp_path / "nolocs.set"))

    prompts = []
    monkeypatch.setattr(
        pop_study_mod,
        "questdlg2",
        lambda prompt, title, *buttons, **_kw: (prompts.append((title, buttons)), "No, abort")[1],
        raising=False,
    )
    aborted_study, _aborted_alleeg, aborted_com = pop_study(
        None,
        [eeg],
        gui=True,
        renderer=_Renderer({"dataset_1_subject": "S01"}),
        return_com=True,
    )
    assert prompts == [("Dataset format problem", ("Yes", "No, abort", "Yes"))]
    assert aborted_com == ""
    assert aborted_study["datasetinfo"] == []

    monkeypatch.setattr(pop_study_mod, "questdlg2", lambda *_a, **_kw: "Yes")
    created, created_alleeg, created_com = pop_study(
        None,
        [eeg],
        gui=True,
        renderer=_Renderer({"dataset_1_subject": "S01"}),
        return_com=True,
    )
    assert [loc["labels"] for loc in created_alleeg[0]["chanlocs"]] == ["1", "2", "3"]
    assert "'addchannellabels', 'on'" in created_com
    assert "'savedat', 'on'" in created_com
    assert len(created["datasetinfo"]) == 1


def test_pop_study_history_warnings_and_empty_alleeg_load(tmp_path, qt_dialogs, monkeypatch, caplog):
    from eegprep.functions.popfunc.pop_saveset import pop_saveset

    study, alleeg = _study_inputs()
    study["cluster"] = [
        {"name": "ParentCluster", "sets": [[1]], "comps": [1], "child": ["Cls 1"]},
        {"name": "Cls 1", "sets": [[1]], "comps": [1], "child": []},
    ]
    renamed, _alleeg, name_only_com = pop_study(
        study,
        alleeg,
        gui=True,
        renderer=_Renderer({"name": "RenamedOnly", "task": "", "notes": "", "dataset_1_subject": "S01"}),
        return_com=True,
    )
    lines = name_only_com.splitlines()
    assert len(lines) == 2
    assert "'name', 'RenamedOnly'" in lines[0]
    assert "'task'" not in lines[0]
    assert "'notes'" not in lines[0]
    assert "'commands'" not in lines[0]
    assert "'updatedat', 'on'" in lines[0]
    assert "'rmclust', 'off'" in lines[0]
    assert lines[1] == "[STUDY ALLEEG] = std_checkset(STUDY, ALLEEG);"
    assert [c["name"] for c in renamed["cluster"]] == ["ParentCluster", "Cls 1"]
    converted = _console_python_command(name_only_com)
    ast.parse(converted)
    ns = {
        "STUDY": copy.deepcopy(study),
        "ALLEEG": copy.deepcopy(alleeg),
        "std_editset": std_editset,
        "std_checkset": std_checkset,
    }
    exec(converted, ns)
    assert ns["STUDY"]["name"] == "RenamedOnly"

    eeg_warn = create_test_eeg(n_channels=2, n_samples=10)
    eeg_warn["event"] = [{"type": "stim", "latency": 1, "duration": 0, "condition": "conflict"}]
    eeg_warn.update({"setname": "warnset", "subject": "S05", "session": 2})
    saved_path = tmp_path / "warnset.set"
    pop_saveset(eeg_warn, str(saved_path))
    monkeypatch.setattr(qt_dialogs.qt, "choose_path", lambda *_a, **_kw: str(saved_path))

    caplog.clear()
    pop_study(
        None,
        [eeg_warn],
        gui=True,
        renderer=_Renderer({"dataset_1_subject": "S05", "dataset_1_session": "2"}),
    )
    messages = [rec.message for rec in caplog.records]
    assert any('Rename field "condition"' in msg for msg in messages)
    assert any("Sessions are usually numbered starting at 1" in msg for msg in messages)

    class LoadIntoEmptyAlleeg:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            widgets = qt_dialogs.build(spec, initial_values)
            if self.opens == 1:
                widgets["dataset_1_browse"].click()
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    empty_study, loaded_alleeg, empty_com = pop_study(
        None, [], gui=True, renderer=LoadIntoEmptyAlleeg(), return_com=True
    )
    assert len(loaded_alleeg) == 1
    assert empty_study["datasetinfo"][0]["subject"] == "S05"
    assert "std_editset(STUDY, []" in empty_com


def test_pop_study_typed_filename_loads_header_on_ok(tmp_path, qt_dialogs):
    eeg = create_test_eeg(n_channels=2, n_samples=10)
    eeg.update(
        {
            "setname": "sub08",
            "subject": "S08",
            "session": 1,
            "condition": "rare",
            "group": "ctrl",
        }
    )
    set_path = tmp_path / "sub08.set"
    pop_saveset(eeg, str(set_path))
    initial = create_test_eeg(n_channels=2, n_samples=10)
    initial.update({"setname": "initial", "subject": "S01", "filename": "initial.set"})

    class TypePathThenOk:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            if self.opens > 3:
                return None
            widgets = qt_dialogs.build(spec, initial_values)
            widgets["dataset_2_filename"].setText(str(set_path))
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    renderer = TypePathThenOk()
    study, alleeg, command = pop_study(None, [initial], gui=True, renderer=renderer, return_com=True)
    assert renderer.opens == 1
    assert qt_dialogs.messages == []
    assert len(alleeg) == 2
    assert study["datasetinfo"][1]["subject"] == "S08"
    assert study["datasetinfo"][1]["condition"] == "rare"
    assert "'load'" in command

    three_comp_1 = create_test_eeg(n_channels=3, n_samples=10)
    three_comp_1.update(
        {
            "setname": "three1",
            "subject": "S01",
            "filename": "three1.set",
            "icaweights": np.eye(3),
            "icasphere": np.eye(3),
        }
    )
    three_comp_2 = create_test_eeg(n_channels=3, n_samples=10)
    three_comp_2.update(
        {
            "setname": "three2",
            "subject": "S02",
            "filename": "three2.set",
            "icaweights": np.eye(3),
            "icasphere": np.eye(3),
        }
    )
    existing_study, existing_alleeg = pop_study(None, [three_comp_1, three_comp_2], name="CompStudy")
    two_comp = create_test_eeg(n_channels=3, n_samples=10)
    two_comp.update(
        {
            "setname": "sub09",
            "subject": "S09",
            "condition": "novel",
            "icaweights": np.zeros((2, 3)),
            "icasphere": np.eye(3),
        }
    )
    two_comp["icaweights"][0, 0] = 1.0
    two_comp["icaweights"][1, 1] = 1.0
    two_comp_path = tmp_path / "sub09_2comp.set"
    pop_saveset(two_comp, str(two_comp_path))

    class ReplaceExistingRowThenOk:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            if self.opens > 3:
                return None
            widgets = qt_dialogs.build(spec, initial_values)
            assert widgets["dataset_2_components"].text() == "Comp.: 1 2 3"
            widgets["dataset_2_filename"].setText(str(two_comp_path))
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    replace_renderer = ReplaceExistingRowThenOk()
    replaced_study, replaced_alleeg, replace_com = pop_study(
        existing_study,
        existing_alleeg,
        gui=True,
        renderer=replace_renderer,
        return_com=True,
    )
    assert replace_renderer.opens == 1
    assert len(replaced_alleeg) == 2
    assert replaced_study["datasetinfo"][1]["subject"] == "S09"
    assert replaced_study["datasetinfo"][1]["comps"] == [1, 2]
    assert "'comps'" not in replace_com


def test_pop_study_invalid_typed_filename_warns_clears_row_and_keeps_edits(tmp_path, qt_dialogs):
    initial = create_test_eeg(n_channels=2, n_samples=10)
    initial.update({"setname": "initial", "subject": "S01", "filename": "initial.set"})
    bad_path = tmp_path / "nonexistent_typo.set"

    class BadPathThenOk:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            if self.opens > 3:
                return None
            widgets = qt_dialogs.build(spec, initial_values)
            if self.opens == 1:
                widgets["name"].setText("Preserved Study")
                widgets["dataset_2_filename"].setText(str(bad_path))
                widgets["dataset_2_filename"].returnPressed.emit()
            else:
                assert widgets["name"].text() == "Preserved Study"
                assert widgets["dataset_2_filename"].text() == ""
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    renderer = BadPathThenOk()
    study, alleeg = pop_study(None, [initial], gui=True, renderer=renderer)
    assert renderer.opens == 2
    assert any("nonexistent_typo.set" in msg for _title, msg in qt_dialogs.messages)
    assert study["name"] == "Preserved Study"
    assert len(alleeg) == 1

    qt_dialogs.messages.clear()
    second = create_test_eeg(n_channels=2, n_samples=10)
    second.update({"setname": "second", "subject": "S02", "filename": "second.set"})
    two_study, two_alleeg = pop_study(None, [initial, second], name="TwoSetStudy")

    class BadPathOverExistingRowThenOk:
        def __init__(self):
            self.opens = 0

        def run(self, spec, initial_values=None):
            self.opens += 1
            if self.opens > 3:
                return None
            widgets = qt_dialogs.build(spec, initial_values)
            if self.opens == 1:
                widgets["dataset_2_filename"].setText(str(bad_path))
                widgets["dataset_2_filename"].returnPressed.emit()
            else:
                assert widgets["dataset_2_filename"].text() == "second.set"
                assert widgets["dataset_2_subject"].text() == "S02"
            return {k: qt_dialogs.qt._read_widget(w) for k, w in widgets.items()}

    existing_renderer = BadPathOverExistingRowThenOk()
    kept_study, kept_alleeg, kept_com = pop_study(
        two_study,
        two_alleeg,
        gui=True,
        renderer=existing_renderer,
        return_com=True,
    )
    assert existing_renderer.opens == 2
    assert any("nonexistent_typo.set" in msg for _title, msg in qt_dialogs.messages)
    assert len(kept_study["datasetinfo"]) == 2
    assert len(kept_alleeg) == 2
    assert [row["subject"] for row in kept_study["datasetinfo"]] == ["S01", "S02"]
    assert "'remove'" not in kept_com


def test_pop_study_script_history_preserves_rmclust_off_and_options(tmp_path):
    study, alleeg = _study_inputs()
    study["cluster"] = [
        {"name": "ParentCluster", "sets": [[1]], "comps": [1], "child": ["Cls 1"]},
        {"name": "Cls 1", "sets": [[1]], "comps": [1], "child": []},
    ]
    kept, _kept_alleeg, com = pop_study(study, alleeg, name="y", rmclust="off", return_com=True)
    assert [c["name"] for c in kept["cluster"]] == ["ParentCluster", "Cls 1"]
    assert "'rmclust', 'off'" in com
    ns = {
        "STUDY": copy.deepcopy(study),
        "ALLEEG": copy.deepcopy(alleeg),
        "std_editset": std_editset,
    }
    exec(_console_python_command(com), ns)
    assert [c["name"] for c in ns["STUDY"]["cluster"]] == ["ParentCluster", "Cls 1"]

    set_path = tmp_path / "opt.set"
    saved_eeg = pop_saveset(copy.deepcopy(alleeg[0]), str(set_path))
    _opt_study, _opt_alleeg, opt_com = pop_study(
        None,
        [saved_eeg],
        name="Opts",
        savedat="on",
        resave="off",
        filename="opts.study",
        filepath=tmp_path,
        addchannellabels="on",
        inbrain="off",
        return_com=True,
    )
    for expected in (
        "'savedat', 'on'",
        "'resave', 'off'",
        "'filename', 'opts.study'",
        "'filepath'",
        "'addchannellabels', 'on'",
        "'inbrain', 'off'",
    ):
        assert expected in opt_com


def test_pop_study_open_and_cancel_does_not_deepcopy_datasets():
    class _NoDeepCopy:
        def __deepcopy__(self, _memo):
            raise AssertionError("pop_study window copied dataset before submit")

    eeg = create_test_eeg(n_channels=2, n_samples=10)
    eeg.update({"setname": "nocopy", "subject": "S01", "filename": "nocopy.set", "_sentinel": _NoDeepCopy()})
    _study, returned_alleeg = pop_study(None, [eeg], gui=True, renderer=_Renderer(None))
    assert len(returned_alleeg) == 1


def test_pop_study_component_selection_propagates_to_same_recording_rows():
    # EEGLAB pop_study applies a component selection to every dataset with the same
    # subject, session, and run (they share one ICA decomposition).
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc.qt import _VALUE_PROPERTY, QtDialogRenderer, _require_qt

    _qt_core, qt_widgets = _require_qt()
    qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    datasets = []
    for setname, subject, condition in (("a", "S01", "target"), ("b", "S01", "standard"), ("c", "S02", "target")):
        eeg = create_test_eeg(n_channels=2, n_samples=10)
        eeg.update(
            {"setname": setname, "subject": subject, "session": 1, "condition": condition, "filename": f"{setname}.set"}
        )
        datasets.append(eeg)
    study, alleeg = pop_study(None, datasets, name="Study")
    controls = controls_by_tag(pop_study_dialog_spec(study, alleeg))
    widgets = {}
    for tag, control in controls.items():
        if control.style == "edit":
            widgets[tag] = qt_widgets.QLineEdit(str(control.value or ""))
        elif control.style == "pushbutton":
            widgets[tag] = qt_widgets.QPushButton(control.string)

    QtDialogRenderer._apply_study_component_selection(widgets, controls["dataset_1_components"].callback.params, [1, 2])

    assert widgets["dataset_1_components"].property(_VALUE_PROPERTY) == [1, 2]
    assert widgets["dataset_2_components"].property(_VALUE_PROPERTY) == [1, 2]  # same subject/session/run
    assert widgets["dataset_2_components"].text() == "Comp.: 1 2"
    assert widgets["dataset_3_components"].property(_VALUE_PROPERTY) is None  # other subject: untouched
    assert widgets["dataset_3_components"].text() == "All comp."


def test_pop_study_rows_align_with_and_without_component_selection():
    _qt_core, qt_widgets, renderer_type = _gui()
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    datasets = []
    for index in range(2):
        eeg = create_test_eeg(n_channels=2, n_samples=10)
        eeg.update({"setname": f"s{index}", "subject": f"S0{index}", "filename": f"s{index}.set"})
        datasets.append(eeg)
    commands = ["index", 1, "comps", [1, 2, 3, 4], "index", 2, "comps", [100, 101, 102]]
    study, alleeg = pop_study(None, datasets, name="Study", commands=commands)
    _app, dialog, widgets = renderer_type().build_dialog(pop_study_dialog_spec(study, alleeg))
    dialog.show()
    app.processEvents()

    def column(tag):
        widget = widgets[tag]
        return widget.mapTo(dialog, widget.rect().topLeft()).x(), widget.width()

    assert widgets["dataset_1_components"].text() == "Comp.: 1 2 ..."
    expected = column("dataset_1_components")
    for tag in ("select_by_rv", "dataset_2_components", "dataset_3_components"):
        assert column(tag) == expected
    widest = widgets["dataset_2_components"]
    assert widest.text() == "Comp.: 100 101 102"
    # Qt's offscreen platform on Windows has no system font; its fallback draws this label 270 px wide.
    if sys.platform != "win32":
        assert widest.fontMetrics().horizontalAdvance(widest.text()) <= widest.contentsRect().width() - 8
    for suffix in ("subject", "group", "clear"):
        assert column(f"dataset_1_{suffix}") == column(f"dataset_3_{suffix}")
    dialog.close()


def test_pop_studydesign_gui_updates_subject_selection():
    study, alleeg = _study_inputs()
    renderer = _Renderer(
        {
            "subjects": "S01",
            "designind": "1",
        }
    )

    edited, _alleeg, command = pop_studydesign(study, alleeg, gui=True, renderer=renderer, return_com=True)

    assert edited["design"][0]["cases"]["value"] == ["S01"]
    ast.parse(command)


def _reaction_time_study():
    """Epoched STUDY whose time-locking events carry a continuous ``rt`` field.

    This is the state ``event_processing_study`` reaches before
    ``STUDY > Select/Edit study design(s)`` > New > Add variable.
    """
    eeg = create_test_eeg(n_channels=2, n_samples=10, n_trials=3)
    for index, event in enumerate(eeg["event"]):
        event["epoch"] = index + 1
        event["rt"] = np.empty((0, 0)) if index == 2 else (300.0 if index == 0 else 450.0)
    eeg.update({"setname": "rt", "subject": "S01", "filename": "rt.set"})
    return pop_study(None, [eeg], name="RT study")


@pytest.mark.modal_dialogs
def test_pop_studydesign_new_button_opens_add_variable_for_rt():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc.qt import QtDialogRenderer, _require_qt

    try:
        qt_core, qt_widgets = _require_qt()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    study, alleeg = _reaction_time_study()
    spec = pop_studydesign_dialog_spec(study, alleeg)
    assert controls_by_tag(spec)["new_variable"].callback.name == "studydesign_new_variable"
    renderer = QtDialogRenderer()
    app, dialog, widgets = renderer.build_dialog(spec)
    observed: dict[str, object] = {"tries": 0}

    def choose_rt():
        observed["tries"] = int(observed["tries"]) + 1
        child = app.activeModalWidget()
        if child is None or child.windowTitle() != "Add variable":
            if int(observed["tries"]) > 50:
                for widget in app.topLevelWidgets():
                    if widget.windowTitle() == "Add variable":
                        widget.reject()
                return
            qt_core.QTimer.singleShot(10, choose_rt)
            return
        try:
            observed["title"] = child.windowTitle()
            factors = child.findChild(qt_widgets.QListWidget, "lbfact0")
            for row in range(factors.count()):
                if factors.item(row).text() == "rt":
                    factors.setCurrentRow(row)
                    break
            vartype = child.findChild(qt_widgets.QComboBox, "vartype")
            values = child.findChild(qt_widgets.QListWidget, "lbval0")
            observed["vartype"] = vartype.currentText()
            observed["values_enabled"] = values.isEnabled()
            observed["values"] = [values.item(row).text() for row in range(values.count())]
        finally:
            child.accept()

    qt_core.QTimer.singleShot(10, choose_rt)
    widgets["new_variable"].click()
    dialog.close()

    stored = widgets["variable_summary"].property("eegprep_value")
    assert observed["title"] == "Add variable"
    assert observed["vartype"] == "Continuous variable"
    assert observed["values_enabled"] is False
    assert observed["values"] == ["300", "450"]
    assert stored[-1]["label"] == "rt"
    assert stored[-1]["vartype"] == "continuous"
    assert stored[-1]["value"] == []


def test_pop_studydesign_new_variable_lists_and_stores_continuous_rt():
    study, alleeg = _reaction_time_study()
    before_study, before_alleeg = copy.deepcopy(study), copy.deepcopy(alleeg)
    controls = controls_by_tag(pop_studydesign_dialog_spec(study, alleeg))
    callback = controls["new_variable"].callback

    assert callback.name == "studydesign_new_variable"
    assert "rt" in callback.params["varlist"]["factors"]
    rt_index = callback.params["varlist"]["factors"].index("rt")
    assert callback.params["varlist"]["numerical"][rt_index] is True
    assert "trialinfo" not in study["datasetinfo"][0] or not any(
        "rt" in row for row in study["datasetinfo"][0].get("trialinfo") or []
    )

    renderer = _Renderer(
        {
            "subjects": "",
            "designind": 1,
            "variable_summary": [{"label": "rt", "value": [], "vartype": "continuous"}],
        }
    )
    edited, edited_alleeg, command = pop_studydesign(study, alleeg, gui=True, renderer=renderer, return_com=True)

    rt_variable = edited["design"][0]["variable"][0]
    assert rt_variable["label"] == "rt"
    assert rt_variable["vartype"] == "continuous"
    assert rt_variable["pairing"] == "off"
    assert rt_variable["level"] == "one"
    assert [float(value) for value in rt_variable["value"]] == [300.0, 450.0]
    trialinfo = edited["datasetinfo"][0]["trialinfo"]
    assert len(trialinfo) == 3
    assert [row.get("rt") for row in trialinfo if "rt" in row] == [300.0, 450.0]
    assert [row.get("rt") for row in edited_alleeg[0]["trialinfo"] if "rt" in row] == [300.0, 450.0]
    assert "std_maketrialinfo" in command
    assert "variable1='rt'" in command
    assert "vartype1='continuous'" in command
    ast.parse(command)
    namespace = {
        "STUDY": before_study,
        "ALLEEG": before_alleeg,
        "std_makedesign": std_makedesign,
        "std_maketrialinfo": std_maketrialinfo,
    }
    exec(command, namespace)
    assert namespace["STUDY"]["design"][0]["variable"][0]["label"] == "rt"
    assert namespace["STUDY"]["design"][0]["variable"][0]["vartype"] == "continuous"


@pytest.mark.gui
def test_add_variable_lists_leave_the_reference_right_margin(qt_dialogs):
    spec = pop_addindepvar_dialog_spec({"factors": ["condition"], "factorvals": [["A", "B"]], "numerical": [False]})
    fields = qt_dialogs.build(spec)
    menu = fields["vartype"].geometry()
    for tag in ("lbfact0", "lbval0"):
        rectangle = fields[tag].geometry()
        assert rectangle.left() == menu.left()
        # The right edge is inset by 2% of the drawable width (95% of the figure).
        expected_inset = 0.02 * 0.95 * fields[tag].window().width()
        assert menu.width() - rectangle.width() == pytest.approx(expected_inset, abs=1)
        assert rectangle.height() > 3 * menu.height()


def test_pop_addindepvar_dialog_selects_categorical_values_and_combines_them():
    varlist = {
        "factors": ["None", "condition"],
        "factorvals": [[], ["standard", "target", "oddball"]],
        "numerical": [True, False],
    }
    renderer = _Renderer({"lbfact0": 2, "lbval0": [2], "vartype": 1})

    label, values, categorical = pop_addindepvar(varlist, gui=True, renderer=renderer)

    assert label == "condition"
    assert values == ["target"]
    assert categorical == 1

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc.qt import QtDialogRenderer, _require_qt

    try:
        _require_qt()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    spec = pop_addindepvar_dialog_spec(varlist)
    state = controls_by_tag(spec)["lbfact0"].callback.params
    qt_renderer = QtDialogRenderer()
    _app, dialog, widgets = qt_renderer.build_dialog(spec)
    widgets["lbfact0"].setCurrentRow(1)
    for row in range(widgets["lbval0"].count()):
        widgets["lbval0"].item(row).setSelected(row < 2)
    warning = apply_addindepvar_combine(widgets, state)
    dialog.close()

    assert warning is None
    assert state["factorvals"][1][-1] == ["standard", "target"]


def _two_condition_study():
    datasets = []
    for subject, condition in (("S01", "target"), ("S02", "standard")):
        eeg = create_test_eeg(n_channels=2, n_samples=10)
        eeg.update({"setname": subject, "subject": subject, "condition": condition, "filename": f"{subject}.set"})
        datasets.append(eeg)
    return pop_study(None, datasets, name="Study")


@pytest.mark.gui
def test_studydesign_opens_legacy_empty_variable_and_preserves_other_factors(qt_dialogs):
    study, datasets = _two_condition_study()
    study["design"][0]["variable"].append({"label": np.empty((0, 0)), "value": [], "vartype": "categorical"})
    spec = pop_studydesign_dialog_spec(study, datasets)
    controls = qt_dialogs.build(spec)
    panel = controls["independent_header"]
    assert panel.title() == "Edit the independent variables for this design"
    assert panel.geometry().contains(controls["variable_summary"].geometry())
    assert all(v["label"] for v in controls_by_tag(spec)["new_design"].callback.params["variables"])
    _, _, com = commit_studydesign_editor(study, datasets, studydesign_editor_state(study, datasets), resave=False)
    assert com == ""


def test_studydesign_mat_roundtrip_legacy_empty_fields(tmp_path):
    study_path = tmp_path / "legacy.study"
    scipy.io.savemat(
        study_path,
        {
            "STUDY": {
                "name": "Legacy",
                "filename": "legacy.study",
                "filepath": "",
                "datasetinfo": np.array(
                    [
                        {
                            "filename": "S01.set",
                            "filepath": "",
                            "subject": "S01",
                            "condition": "target",
                            "session": 1.0,
                            "index": 1.0,
                        },
                        {
                            "filename": "S02.set",
                            "filepath": "",
                            "subject": "S02",
                            "condition": "standard",
                            "session": 2.0,
                            "index": 2.0,
                        },
                    ],
                    dtype=object,
                ),
                "design": {
                    "name": "STUDY.design 1",
                    "filepath": "",
                    "cases": {"label": "subject", "value": np.array(["S01", "S02"], dtype=object)},
                    "variable": np.array(
                        [
                            {
                                "label": "condition",
                                "value": np.array(["standard", "target"], dtype=object),
                                "vartype": "categorical",
                            },
                            {
                                "label": "session",
                                "value": [],
                                "vartype": "continuous",
                            },
                            {
                                "label": "",
                                "value": [],
                                "vartype": "",
                            },
                        ],
                        dtype=object,
                    ),
                    "include": [],
                    "limo": [],
                },
            }
        },
    )
    study, alleeg = pop_loadstudy(study_path, load_datasets=False)

    spec = pop_studydesign_dialog_spec(study, alleeg)
    controls = controls_by_tag(spec)
    assert [v["label"] for v in controls["new_design"].callback.params["variables"]] == ["condition", "session"]
    assert controls["variable_summary"].string.split("|") == [
        "Categorical variable: condition - Values (standard - target)",
        "Continuous variable: session",
    ]

    state = studydesign_editor_state(study, alleeg)
    unchanged, _, com = commit_studydesign_editor(study, alleeg, state, resave=False)
    assert com == ""
    assert unchanged["design"][0]["name"] == "STUDY.design 1"

    apply_studydesign_rename(state, "Renamed design")
    renamed, _, rename_com = commit_studydesign_editor(study, alleeg, state, resave=False)
    assert renamed["design"][0]["name"] == "Renamed design"
    assert [v["label"] for v in renamed["design"][0]["variable"]] == ["condition", "session"]
    assert "std_makedesign" in rename_com
    assert "name='Renamed design'" in rename_com


def _editor_state(study, alleeg):
    return controls_by_tag(pop_studydesign_dialog_spec(study, alleeg))["new_design"].callback.params


def _commit_editor(study, alleeg, state, **result):
    payload = {"designind": state, "subjects": state.get("subject_text") or "", "resave": False}
    payload.update(result)
    return pop_studydesign(study, alleeg, gui=True, renderer=_Renderer(payload), return_com=True)


def test_pop_studydesign_controls_are_wired():
    study, alleeg = _two_condition_study()
    controls = controls_by_tag(pop_studydesign_dialog_spec(study, alleeg))
    expected = {
        "subjects": "studydesign_set_subjects",
        "select_subjects": "studydesign_select_subjects",
        "new_design": "studydesign_add_design",
        "rename_design": "studydesign_rename_design",
        "delete_design": "studydesign_delete_design",
        "designind": "studydesign_select_design",
        "new_variable": "studydesign_new_variable",
        "edit_variable": "studydesign_edit_variable",
        "delete_variable": "studydesign_delete_variable",
        "list_factors": "studydesign_list_factors",
    }
    for tag, name in expected.items():
        assert controls[tag].callback.name == name
    spec = pop_studydesign_dialog_spec(study, alleeg)
    assert spec.help_label == "Web help"
    assert spec.help_text == "pop_studydesign"
    assert controls["resave"].value is True
    assert "show_message" not in {control.callback.name for control in spec.controls if control.callback}


def test_pop_studydesign_add_rename_and_delete_match_std_makedesign():
    study, alleeg = _two_condition_study()
    state = _editor_state(study, alleeg)

    assert apply_studydesign_delete(state) == "The first STUDY design cannot be removed, only modified"
    apply_studydesign_add(state)
    apply_studydesign_rename(state, "Only S01")
    apply_studydesign_select_subjects(state, ["S01"])
    edited, _alleeg, command = _commit_editor(study, alleeg, state)

    reference = std_makedesign(
        copy.deepcopy(study),
        copy.deepcopy(alleeg),
        2,
        name="Only S01",
        defaultdesign="forceoff",
        subjselect=["S01"],
        return_com=True,
    )[0]
    assert [design["name"] for design in edited["design"]] == ["STUDY.design 1", "Only S01"]
    assert edited["design"][1]["cases"]["value"] == ["S01"]
    assert edited["design"][1]["variable"] == reference["design"][1]["variable"]
    assert "std_makedesign" in command
    assert "name='Only S01'" in command
    assert "subjselect=['S01']" in command
    assert "variable1='none'" in command
    assert "variable2='none'" in command
    assert "defaultdesign='off'" in command
    ast.parse(command)
    namespace = {"STUDY": copy.deepcopy(study), "ALLEEG": copy.deepcopy(alleeg), "std_makedesign": std_makedesign}
    exec(command, namespace)
    assert namespace["STUDY"]["design"][1]["variable"] == []

    state = _editor_state(edited, alleeg)
    apply_studydesign_select(state, 2)
    assert apply_studydesign_delete(state) is None
    deleted, _alleeg, delete_command = _commit_editor(edited, alleeg, state)
    assert len(deleted["design"]) == 1
    assert "del STUDY['design'][1]" in delete_command


@pytest.mark.parametrize("use_editor", [True, False])
def test_pop_studydesign_removed_group_stays_removed_on_replay(use_editor):
    _, datasets = _two_condition_study()
    datasets[0]["group"], datasets[1]["group"] = "g1", "g2"
    study, alleeg = pop_study(None, datasets)
    state = _editor_state(study, alleeg)
    assert [v["label"] for v in state["variables"]] == ["condition", "group"]
    if use_editor:
        state["variable_index"] = 2
        assert apply_studydesign_delete_variable(state)
        edited, _, command = _commit_editor(study, alleeg, state)
    else:
        renderer = _Renderer({"variable_summary": state["variables"][:1]})
        edited, _, command = pop_studydesign(study, alleeg, gui=True, renderer=renderer, return_com=True)

    variables = edited["design"][0]["variable"]
    assert [v["label"] for v in variables] == ["condition"]
    namespace = {"STUDY": study, "ALLEEG": alleeg, "std_makedesign": std_makedesign}
    exec(command, namespace)
    assert namespace["STUDY"]["design"][0]["variable"] == variables


def test_pop_studydesign_subject_text_rejects_unknown_names():
    study, alleeg = _two_condition_study()
    state = _editor_state(study, alleeg)
    warning = apply_studydesign_set_subjects(state, "S99")
    assert warning == "Unknown subject(s) - check syntax"
    assert state["designs"][0]["cases"]["value"] == ["S01", "S02"]
    assert apply_studydesign_set_subjects(state, "S02") is None
    edited, _alleeg, command = _commit_editor(study, alleeg, state)
    reference = std_makedesign(
        copy.deepcopy(study),
        copy.deepcopy(alleeg),
        1,
        name="STUDY.design 1",
        variable1="condition",
        values1=["standard", "target"],
        vartype1="categorical",
        subjselect=["S02"],
        defaultdesign="off",
        return_com=True,
    )[0]
    assert edited["design"][0]["cases"]["value"] == ["S02"]
    assert edited["design"][0]["variable"][0]["label"] == reference["design"][0]["variable"][0]["label"]
    assert edited["design"][0]["variable"][0]["value"] == reference["design"][0]["variable"][0]["value"]
    assert "subjselect=['S02']" in command


def test_pop_studydesign_lists_first_level_factors_by_name():
    design = {
        "variable": [
            {"label": "type", "value": ["a", "b"], "vartype": "categorical"},
            {"label": "load", "value": [1, 2], "vartype": "categorical"},
        ]
    }
    lines = studydesign_factor_lines(design, [])
    assert lines[2:] == ["1. load = 1", "2. load = 2", "3. type = a", "4. type = b", "5. Constant"]


def test_pop_studydesign_edits_and_lists_factors_without_a_four_variable_cap():
    study, alleeg = _two_condition_study()
    state = _editor_state(study, alleeg)
    lines = studydesign_factor_lines(state["designs"][0], state["datasetinfo"])
    assert "2nd-level available statistics" in lines
    assert "* t-test/ANOVA using condition = target" in lines
    assert apply_studydesign_delete_variable(state) is True
    for _index in range(5):
        updated, warning = apply_studydesign_new_variable(
            state["variables"],
            state["varlist"],
            {"lbfact0": {"label": "condition", "values": ["target"], "categorical": 1}},
        )
        assert warning is None
        state["variables"] = updated
        state["designs"][0]["variable"] = updated
    edited, _alleeg, command = _commit_editor(study, alleeg, state)
    labels = [variable["label"] for variable in edited["design"][0]["variable"]]
    assert labels == ["condition", "condition", "condition", "condition"]
    assert "variable4='condition'" in command
    assert "variable5" not in command


def _gui():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from eegprep.functions.guifunc.qt import QtDialogRenderer, _require_qt

    try:
        qt_core, qt_widgets = _require_qt()
    except RuntimeError as exc:
        pytest.skip(str(exc))
    return qt_core, qt_widgets, QtDialogRenderer


_MODAL_WAIT_SECONDS = 5.0


def _modal_candidates(app):
    found = []
    seen: set[int] = set()

    def add(widget):
        if widget is None or id(widget) in seen:
            return
        seen.add(id(widget))
        found.append(widget)

    add(app.activeModalWidget())
    for widget in app.topLevelWidgets():
        if widget.isVisible():
            add(widget)
    for widget in app.allWidgets():
        if widget.isVisible() and widget.inherits("QDialog"):
            add(widget)
    return found


def _dialog_text(widget, qt_widgets) -> str:
    parts = []
    text = getattr(widget, "text", None)
    if callable(text):
        parts.append(str(text()))
    for label in widget.findChildren(qt_widgets.QLabel):
        parts.append(label.text())
    return "\n".join(parts)


def _on_modal(qt_core, qt_widgets, predicate, action, trigger):
    state: dict[str, str | None] = {"error": None}
    started = time.monotonic()

    def dismiss(app):
        for widget in _modal_candidates(app):
            if widget.inherits("QDialog"):
                widget.reject()

    def poll():
        app = qt_widgets.QApplication.instance()
        for child in _modal_candidates(app):
            if predicate(child):
                action(child)
                return
        if time.monotonic() - started >= _MODAL_WAIT_SECONDS:
            dismiss(app)
            state["error"] = "expected dialog did not open"
            return
        qt_core.QTimer.singleShot(10, poll)

    qt_core.QTimer.singleShot(10, poll)
    result = trigger()
    if state["error"] is not None:
        pytest.fail(state["error"])
    return result


@pytest.mark.modal_dialogs
def test_pop_studydesign_offscreen_buttons_match_std_makedesign(tmp_path):
    qt_core, qt_widgets, renderer_type = _gui()
    study, alleeg = _two_condition_study()
    study["filename"] = "designs.study"
    study["filepath"] = str(tmp_path)
    before = copy.deepcopy(study)
    app = qt_widgets.QApplication.instance() or qt_widgets.QApplication([])
    _app, dialog, widgets = renderer_type().build_dialog(pop_studydesign_dialog_spec(study, alleeg))
    for tag in (
        "subjects",
        "select_subjects",
        "new_design",
        "rename_design",
        "delete_design",
        "designind",
        "new_variable",
        "edit_variable",
        "delete_variable",
        "list_factors",
        "variable_summary",
        "resave",
    ):
        assert widgets[tag].objectName() == tag
    assert dialog.findChild(qt_widgets.QPushButton, "ok").objectName() == "ok"
    assert dialog.findChild(qt_widgets.QPushButton, "cancel").objectName() == "cancel"
    assert dialog.findChild(qt_widgets.QPushButton, "help").objectName() == "help"

    def close_warning(child):
        assert "first STUDY design" in _dialog_text(child, qt_widgets)
        child.accept()

    _on_modal(
        qt_core,
        qt_widgets,
        lambda child: child.objectName() == "questdlg2" and "first STUDY design" in _dialog_text(child, qt_widgets),
        close_warning,
        widgets["delete_design"].click,
    )
    assert widgets["designind"].count() == 1

    widgets["new_design"].click()
    assert [widgets["designind"].item(row).text() for row in range(widgets["designind"].count())] == [
        "STUDY.design 1",
        "Design 2",
    ]

    def rename(child):
        child.findChild(qt_widgets.QLineEdit, "answer0").setText("Renamed design")
        child.accept()

    _on_modal(
        qt_core,
        qt_widgets,
        lambda child: child.windowTitle() == "Rename Study Design",
        rename,
        widgets["rename_design"].click,
    )
    assert widgets["designind"].currentItem().text() == "Renamed design"

    widgets["designind"].setCurrentRow(0)

    def read_factors(child):
        texts = [label.text() for label in child.findChildren(qt_widgets.QLabel)]
        assert "* t-test/ANOVA using condition = target" in texts
        child.accept()

    _on_modal(
        qt_core,
        qt_widgets,
        lambda child: child.windowTitle() == "List factors",
        read_factors,
        widgets["list_factors"].click,
    )

    def keep_target(child):
        values = child.findChild(qt_widgets.QListWidget, "lbval0")
        for row in range(values.count()):
            values.item(row).setSelected(values.item(row).text() == "target")
        child.accept()

    _on_modal(
        qt_core,
        qt_widgets,
        lambda child: child.windowTitle() == "Add variable",
        keep_target,
        widgets["edit_variable"].click,
    )
    assert "target" in widgets["variable_summary"].item(0).text()
    assert "standard" not in widgets["variable_summary"].item(0).text()

    def choose_s01(child):
        values = child.findChild(qt_widgets.QListWidget, "listboxvals")
        for row in range(values.count()):
            values.item(row).setSelected(values.item(row).text() == "S01")
        child.findChild(qt_widgets.QPushButton, "ok").click()

    _on_modal(
        qt_core,
        qt_widgets,
        lambda child: child.objectName() == "listdlg2",
        choose_s01,
        widgets["select_subjects"].click,
    )
    assert widgets["subjects"].text().strip() == "S01"

    dialog.findChild(qt_widgets.QPushButton, "help").click()
    help_dialog = next(widget for widget in app.topLevelWidgets() if widget.objectName() == "pophelp")
    assert help_dialog.windowTitle().startswith("pop_studydesign")
    help_dialog.close()

    state = widgets["designind"].property("eegprep_value")
    edited, _alleeg, command = _commit_editor(study, alleeg, state, resave=True)
    reference = std_makedesign(
        copy.deepcopy(before),
        copy.deepcopy(alleeg),
        1,
        name="STUDY.design 1",
        variable1="condition",
        values1=["target"],
        vartype1="categorical",
        subjselect=["S01"],
        defaultdesign="off",
        return_com=True,
    )[0]
    assert edited["design"][0]["variable"][0]["value"] == reference["design"][0]["variable"][0]["value"]
    assert edited["design"][0]["cases"]["value"] == ["S01"]
    assert edited["design"][1]["name"] == "Renamed design"
    assert (tmp_path / "designs.study").is_file()
    assert "pop_savestudy" in command
    ast.parse("\n".join(_console_python_command(line) for line in command.splitlines() if line.strip()))
    dialog.close()

    def cancel(child):
        child.findChild(qt_widgets.QPushButton, "cancel").click()

    cancelled, _alleeg, cancel_command = _on_modal(
        qt_core,
        qt_widgets,
        lambda child: child.objectName() == "pop_studydesign",
        cancel,
        lambda: pop_studydesign(before, alleeg, gui=True, return_com=True),
    )
    assert cancel_command == ""
    assert cancelled["design"][0]["cases"]["value"] == ["S01", "S02"]
