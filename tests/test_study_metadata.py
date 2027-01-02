import io
from pathlib import Path

import numpy as np
import pytest
from scipy.io import savemat
from scipy.io.matlab._mio5 import MatFile5Writer, VarWriter5
from scipy.io.matlab._mio5_params import miUINT16, mxCHAR_CLASS

from eegprep.functions.adminfunc.pop_delset import pop_delset
from eegprep.functions.guifunc.session import EEGPrepSession
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.studyfunc._study_measure_cells import group_channel_measures
from eegprep.functions.studyfunc.pop_loadstudy import _normalize_loaded_study, pop_loadstudy
from eegprep.functions.studyfunc.pop_savestudy import _study_for_mat, _write_study_v73, pop_savestudy
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.pop_addindepvar import pop_addindepvar
from eegprep.functions.studyfunc.pop_importgroupvar import pop_importgroupvar
from eegprep.functions.studyfunc.pop_listfactors import pop_listfactors
from eegprep.functions.studyfunc.pop_studydesign import (
    apply_studydesign_new_variable,
    commit_studydesign_editor,
    studydesign_editor_state,
)
from eegprep.functions.studyfunc.std_addvarlevel import std_addvarlevel
from eegprep.functions.studyfunc.std_builddesignmat import std_builddesignmat
from eegprep.functions.studyfunc.std_checkconsist import std_checkconsist
from eegprep.functions.studyfunc.std_checkfiles import std_checkfiles
from eegprep.functions.studyfunc.std_checkset import std_checkset
from eegprep.functions.studyfunc.std_editset import std_editset
from eegprep.functions.studyfunc.std_erpplot import std_erpplot
from eegprep.functions.studyfunc.std_findgroupvars import std_findgroupvars
from eegprep.functions.studyfunc.std_getindvar import std_getindvar
from eegprep.functions.studyfunc.std_makedesign import std_makedesign
from eegprep.functions.studyfunc.std_precomp import std_precomp
from eegprep.functions.studyfunc.std_rebuilddesign import std_rebuilddesign
from eegprep.functions.studyfunc.std_saveindvar import std_saveindvar
from eegprep.functions.studyfunc.std_selectdataset import std_selectdataset
from eegprep.functions.studyfunc.std_selectdesign import std_selectdesign
from tests.fixtures import SAMPLE_DATASET_PATH, create_test_eeg, zero_bytes


def _eeg(setname="demo", *, subject="", condition="", group="", session=None, run=None, srate=250.0):
    eeg = create_test_eeg(n_channels=4, n_samples=20, srate=srate)
    eeg.update(
        {
            "setname": setname,
            "filename": f"{setname}.set",
            "filepath": "",
            "subject": subject,
            "condition": condition,
            "group": group,
            "session": [] if session is None else session,
            "run": [] if run is None else run,
        }
    )
    return eeg


def test_pop_study_skips_empty_alleeg_slots():
    # A deleted dataset leaves an empty ALLEEG slot; STUDY numbering compacts like std_editset.
    study, alleeg = pop_study(None, [_eeg("one", subject="S01"), {}, _eeg("three", subject="S03")], name="Gaps")

    assert [info["setname"] for info in study["datasetinfo"]] == ["one", "three"]
    assert [info["index"] for info in study["datasetinfo"]] == [1, 2]
    assert [eeg["setname"] for eeg in alleeg] == ["one", "three"]


def test_std_editset_updates_datasetinfo_and_loaded_dataset_metadata():
    study, alleeg = pop_study(None, [_eeg("one")], name="Initial")

    edited, edited_alleeg, command = std_editset(
        study,
        alleeg,
        name="Edited",
        commands=["index", 1, "subject", "S99", "session", 2, "condition", "rare"],
        return_com=True,
    )

    assert edited["name"] == "Edited"
    assert edited["datasetinfo"][0]["subject"] == "S99"
    assert edited["datasetinfo"][0]["session"] == 2
    assert edited_alleeg[0]["subject"] == "S99"
    assert edited_alleeg[0]["condition"] == "rare"
    assert alleeg[0].get("subject", "") == ""
    assert alleeg[0].get("condition", "") == ""
    assert "std_editset" in command


def test_std_editset_accepts_nested_command_groups_and_list_values():
    # Nested groups follow EEGLAB's {{'index', 1, ...}, ...}; list values such as
    # comps=[] or [3, 4] are values, not command groups.
    study, alleeg = pop_study(None, [_eeg("one"), _eeg("two")], name="Initial")

    edited, _edited_alleeg = std_editset(
        study,
        alleeg,
        commands=[["index", 1, "subject", "S01", "comps", [3, 4]], ["index", 2, "comps", []]],
    )

    assert edited["datasetinfo"][0]["subject"] == "S01"
    assert edited["datasetinfo"][0]["comps"] == [3, 4]
    assert edited["datasetinfo"][1]["comps"] == []
    with pytest.raises(ValueError, match="key/value"):
        std_editset(study, alleeg, commands=["index", 1, "subject"])


def test_std_editset_defers_remove_until_end_of_commands():
    study, alleeg = pop_study(
        None,
        [_eeg("one", subject="S01"), _eeg("two", subject="S02"), _eeg("three", subject="S03")],
        name="Three",
    )

    edited, edited_alleeg = std_editset(study, alleeg, commands=[["remove", 1], ["remove", 2]])

    assert [info["subject"] for info in edited["datasetinfo"]] == ["S03"]
    assert [eeg["setname"] for eeg in edited_alleeg] == ["three"]


def test_std_editset_dipselect_inbrain_and_return_commands(caplog):
    from eegprep.functions.popfunc.eeg_dipselect import eeg_dipselect

    weights = np.eye(3)
    sphere = np.eye(3)
    s1_a = _eeg("s1_a", subject="S01", condition="a")
    s1_a.update({"icaweights": weights, "icasphere": sphere})
    s1_b = _eeg("s1_b", subject="S01", condition="b")
    s1_b.update(
        {
            "icaweights": weights.copy(),
            "icasphere": sphere.copy(),
            "dipfit": {"model": [{"rv": 0.05}, {"rv": 0.25}, {"rv": 0.12}]},
        }
    )
    s2 = _eeg("s2", subject="S02", condition="a")
    s2.update({"icaweights": weights.copy(), "icasphere": sphere.copy()})

    assert eeg_dipselect(s1_b, 15, "rv") == [1, 3]
    with pytest.raises(ValueError):
        eeg_dipselect(s1_b, 120, "rv")

    study, alleeg = pop_study(None, [s1_a, s1_b, s2], name="Dipoles")
    study["cluster"].append({"name": "Cls 1", "sets": [[1]], "comps": [1]})

    selected, _alleeg = std_editset(study, alleeg, commands=["dipselect", 0.15])
    assert selected["datasetinfo"][0]["comps"] == [1, 3]
    assert selected["datasetinfo"][1]["comps"] == [1, 3]
    assert selected["datasetinfo"][2]["comps"] == [1, 2, 3]
    assert "dipselect" not in selected["datasetinfo"][0]
    assert len(selected["cluster"]) <= 1

    all_comps, _alleeg = std_editset(selected, alleeg, commands=["dipselect", 1])
    assert all_comps["datasetinfo"][0]["comps"] == [1, 2, 3]

    caplog.clear()
    inbrain_study, _alleeg = std_editset(study, alleeg, inbrain="on")
    assert inbrain_study["datasetinfo"][0]["comps"] == [1, 3]
    assert any("brain" in record.message.lower() for record in caplog.records)

    early, _alleeg = std_editset(
        study,
        alleeg,
        commands=["inbrain", "off", "dipselect", 0.10, "return", "index", 1, "subject", "IGNORED"],
    )
    assert early["datasetinfo"][0]["comps"] == [1]
    assert early["datasetinfo"][0]["subject"] == "S01"


def test_std_editset_updates_alleeg_and_saved_flag_only_for_changed_fields(tmp_path):
    d1 = _eeg("one", subject="S01", condition="target", session=1, run=1, group="g1")
    d2 = _eeg("two", subject="S02", condition="standard", session=1, run=1, group="g1")
    d1["saved"] = "yes"
    d2["saved"] = "yes"
    study, alleeg = pop_study(None, [d1, d2], name="SavedFlags")
    alleeg[0]["saved"] = "yes"
    alleeg[1]["saved"] = "yes"

    edited, edited_alleeg = std_editset(
        study,
        alleeg,
        commands=["index", 1, "condition", "oddball", "comps", [1, 2], "site", "UCSD"],
        updatedat="on",
    )

    assert edited["datasetinfo"][0]["condition"] == "oddball"
    assert edited["datasetinfo"][0]["comps"] == [1, 2]
    assert edited["datasetinfo"][0]["site"] == "UCSD"
    assert edited_alleeg[0]["condition"] == "oddball"
    assert edited_alleeg[0]["saved"] == "no"
    assert "comps" not in edited_alleeg[0]
    assert "site" not in edited_alleeg[0]
    assert edited_alleeg[1]["saved"] == "yes"

    path = tmp_path / "loaded.set"
    pop_saveset(d1, str(path))
    _loaded_study, loaded_alleeg = std_editset(
        None,
        [],
        commands=["index", 1, "load", str(path)],
        updatedat="on",
    )
    assert loaded_alleeg[0]["saved"] == "yes"

    empty1 = _eeg("empty1", subject="")
    empty2 = _eeg("empty2", subject="")
    empty1["saved"] = "yes"
    empty2["saved"] = "yes"
    default_study, default_alleeg = std_editset(None, [empty1, empty2], name="x")
    renamed_study, renamed_alleeg = std_editset(default_study, default_alleeg, name="y")
    assert renamed_study["name"] == "y"
    assert [eeg["subject"] for eeg in renamed_alleeg] == ["", ""]
    assert [eeg["saved"] for eeg in renamed_alleeg] == ["yes", "yes"]

    _explicit_study, explicit_alleeg = std_editset(
        renamed_study,
        renamed_alleeg,
        commands=["index", 1, "subject", "S1"],
    )
    assert [eeg["subject"] for eeg in explicit_alleeg] == ["S1", ""]
    assert [eeg["saved"] for eeg in explicit_alleeg] == ["no", "yes"]


def test_std_editset_and_pop_study_keep_empty_and_existing_study_text():
    unnamed, alleeg = pop_study(None, [_eeg("one", subject="S01")])
    assert unnamed["name"] == ""

    named, alleeg = std_editset(unnamed, alleeg, name="MyStudy", task="Oddball", notes="Initial notes")
    kept, _alleeg = std_editset(named, alleeg, name="", task="", notes="")
    assert (kept["name"], kept["task"], kept["notes"]) == ("MyStudy", "Oddball", "Initial notes")


def test_std_editset_rmclust_and_nonempty_commands_clear_clusters():
    study, alleeg = pop_study(None, [_eeg("one", subject="S01")], name="Clusters")
    study["cluster"] = [
        {"name": "ParentCluster", "sets": [[1]], "comps": [1], "child": ["Cls 1"]},
        {"name": "Cls 1", "sets": [[1]], "comps": [1], "child": []},
    ]
    study["cache"] = [{"cached": 1}]
    study["changrp"] = [{"name": "Ch1", "channels": ["Ch1"]}]

    cleared_by_default, _alleeg = std_editset(study, alleeg, name="Renamed")
    assert [c["name"] for c in cleared_by_default["cluster"]] == ["ParentCluster"]
    assert cleared_by_default["cache"] == []
    assert len(cleared_by_default["changrp"]) == 1

    kept, _alleeg = std_editset(study, alleeg, name="Kept", rmclust="off")
    assert [c["name"] for c in kept["cluster"]] == ["ParentCluster", "Cls 1"]
    assert kept["cache"] == [{"cached": 1}]
    assert len(kept["changrp"]) == 1

    cleared_by_cmd, _alleeg = std_editset(study, alleeg, commands=["index", 1, "condition", "new"], rmclust="off")
    assert [c["name"] for c in cleared_by_cmd["cluster"]] == ["ParentCluster"]
    assert cleared_by_cmd["changrp"] == []
    assert cleared_by_cmd["cache"] == [{"cached": 1}]


def test_std_editset_channel_locations_savedat_and_resave(tmp_path):
    from eegprep.functions.popfunc.pop_loadset import pop_loadset

    has_locs = _eeg("has", subject="S01")
    no_locs = _eeg("none", subject="S02")
    no_locs["chanlocs"] = []
    with pytest.raises(ValueError, match="Some datasets have channel locations"):
        std_editset(None, [has_locs, no_locs])

    d1 = _eeg("d1", subject="S01")
    d2 = _eeg("d2", subject="S02")
    d1["chanlocs"] = []
    d2["chanlocs"] = []
    p1 = tmp_path / "d1.set"
    p2 = tmp_path / "d2.set"
    d1 = pop_saveset(d1, str(p1))
    d2 = pop_saveset(d2, str(p2))

    saved_study, saved_alleeg = std_editset(None, [d1, d2], name="AutoLabels", filename="auto.study", filepath=tmp_path)
    assert [loc["labels"] for loc in saved_alleeg[0]["chanlocs"]] == ["1", "2", "3", "4"]
    assert saved_alleeg[0]["saved"] == "yes"
    reloaded_d1 = pop_loadset(str(p1))
    assert [loc["labels"] for loc in reloaded_d1["chanlocs"]] == ["1", "2", "3", "4"]
    assert (tmp_path / "auto.study").is_file()

    std_editset(saved_study, saved_alleeg, name="UpdatedName", resave="on")
    reloaded_study, _ = pop_loadstudy("auto.study", filepath=tmp_path, load_datasets="off")
    assert reloaded_study["name"] == "UpdatedName"


@pytest.mark.parametrize(
    ("label", "rows", "values", "pairing"),
    [
        (
            "condition",
            [("S01", "pre"), ("S01", "post"), ("S02", "pre"), ("S02", "post"), ("S03", "")],
            ["pre", "post"],
            "off",
        ),
        ("condition", [("S01", "pre"), ("S02", "")], ["pre"], "off"),
        ("group", [("S01", "patient"), ("S02", "")], ["patient"], "off"),
        ("condition", [("S01", "pre"), ("S01", "post"), ("S02", "pre"), ("S02", "post")], ["pre", "post"], "on"),
        ("condition", [("S01", "pre"), ("S01", "")], ["pre"], "on"),
    ],
)
def test_std_makedesign_pairs_across_all_dataset_labels(label, rows, values, pairing):
    study, alleeg = pop_study(
        None, [_eeg(str(i), subject=subject, **{label: value}) for i, (subject, value) in enumerate(rows)]
    )
    study = std_makedesign(study, alleeg, 1, variable1=label, values1=values, variable2="none")

    assert study["design"][0]["variable"][0]["pairing"] == pairing


@pytest.mark.parametrize("blank", ["", None, [], np.empty((0, 0), dtype="<U1")])
def test_std_getindvar_groups_unlabelled_subjects(blank):
    second = {"subject": "S02"}
    if blank is not None:
        second["condition"] = blank
    study = {"datasetinfo": [{"subject": "S01", "condition": "pre"}, second]}

    assert std_getindvar(study) == (["condition"], [["", "pre"]], [[["S02"], ["S01"]]], ["off"])


@pytest.mark.parametrize("blank", [[], ""])
def test_std_getindvar_ignores_empty_numeric_sessions(blank):
    study = {"datasetinfo": [{"subject": "S01", "session": 1}, {"subject": "S02", "session": blank}]}

    assert std_getindvar(study) == ([], [], [], [])


def test_std_makedesign_selects_1_based_design_and_validates_variables():
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="target", group="control"),
            _eeg("two", subject="S02", condition="standard", group="patient"),
        ],
    )

    study, command = std_makedesign(study, alleeg, 2, variable1="group", values1=["control"], return_com=True)

    assert study["currentdesign"] == 2
    assert study["design"][1]["variable"][0]["label"] == "group"
    assert study["design"][1]["variable"][0]["value"] == ["control"]
    assert study["design"][1]["variable"][0]["pairing"] == "off"
    assert study["design"][1]["variable"][0]["level"] == "two"
    assert study["design"][1]["variable"][0]["levelindex"] == [1]
    assert "std_makedesign" in command
    with pytest.raises(ValueError, match="Unknown STUDY design variable"):
        std_makedesign(study, alleeg, 1, variable1="missing")
    with pytest.raises(ValueError, match="Unknown STUDY design variable"):
        std_makedesign(study, alleeg, 1, variable1="filename")
    with pytest.raises(ValueError, match="Cannot select"):
        std_selectdesign(study, alleeg, 3)


@pytest.mark.parametrize("designind", [1, 2])
@pytest.mark.parametrize("variable2", [None, "none", ""])
def test_std_makedesign_group_default_and_history(designind, variable2):
    study, alleeg = pop_study(
        None,
        [
            _eeg(f"{subject}_{condition}", subject=subject, condition=condition, group=group)
            for subject, group in (("S01", "g1"), ("S02", "g2"))
            for condition in ("pre", "post")
        ],
    )
    options = {} if variable2 is None else {"variable2": variable2}
    result, command = std_makedesign(study, alleeg, designind, variable1="condition", return_com=True, **options)
    assert result["currentdesign"] == designind
    variables = result["design"][designind - 1]["variable"]
    labels = [variable["label"] for variable in variables]
    if variable2 is None:
        assert labels == ["condition", "group"]
        assert variables[1]["value"] == ["g1", "g2"]
        explicit = std_makedesign(study, alleeg, designind, variable1="condition", variable2="group")
        assert variables == explicit["design"][designind - 1]["variable"]
    else:
        assert labels == ["condition"]

    namespace = {"STUDY": study, "ALLEEG": alleeg, "std_makedesign": std_makedesign}
    exec(command, namespace)
    assert namespace["STUDY"]["design"][designind - 1]["variable"] == variables

    result, alleeg = std_precomp(result, alleeg, [1], erp="on")
    _, cells, *_ = std_erpplot(result, alleeg, channels=[1], noplot="on")
    assert len(cells) == 2
    if variable2 is None:
        assert [len(row) for row in cells] == [2, 2]
        assert all(cell.shape[-1] == 1 for row in cells for cell in row)
    else:
        assert all(cell.shape[-1] == 2 for cell in cells)


@pytest.mark.parametrize(
    ("groups", "options", "expected"),
    [
        (("", ""), {"variable1": "condition"}, "condition"),
        (("g1", "g1"), {"variable1": "condition"}, "condition"),
        (("g1", "g2"), {"variable1": "condition", "defaultdesign": "forceoff"}, "condition"),
        (("g1", "g2"), {"variable1": "group"}, "group"),
    ],
)
def test_std_makedesign_skips_group_default(groups, options, expected):
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="pre", group=groups[0]),
            _eeg("two", subject="S02", condition="post", group=groups[1]),
        ],
    )
    result = std_makedesign(study, alleeg, 1, **options)
    assert [variable["label"] for variable in result["design"][0]["variable"]] == [expected]


def test_std_makedesign_delfiles_off_preserves_cached_measures():
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="target", group="control"),
            _eeg("two", subject="S02", condition="standard", group="patient"),
        ],
    )
    erpdata = [[1.0, 2.0, 3.0]]
    study["changrp"] = [{"name": "Ch1", "channels": ["Ch1"], "erpdata": erpdata, "erptimes": [0.0, 1.0, 2.0]}]

    kept, _command = std_makedesign(
        study, alleeg, 2, variable1="group", values1=["control"], delfiles="off", return_com=True
    )
    assert kept["changrp"][0]["erpdata"] == erpdata
    assert kept["changrp"][0]["erptimes"] == [0.0, 1.0, 2.0]

    study["changrp"] = [{"name": "Ch1", "channels": ["Ch1"], "erpdata": erpdata, "erptimes": [0.0, 1.0, 2.0]}]
    cleared, _command = std_makedesign(
        study, alleeg, 2, variable1="group", values1=["control"], delfiles="on", return_com=True
    )
    assert "erpdata" not in cleared["changrp"][0]
    assert "erptimes" not in cleared["changrp"][0]


@pytest.mark.parametrize("label", ["condition", "group", "session", "load"])
def test_std_makedesign_omits_empty_fields(label):
    study, alleeg = pop_study(None, [_eeg("one", subject="S01"), _eeg("two", subject="S02")])
    study["datasetinfo"][0]["trialinfo"] = [{"load": ""}, {"load": []}]

    result, command = std_makedesign(study, alleeg, 1, variable1=label, return_com=True)

    assert result["design"][0]["variable"] == []
    namespace = {"STUDY": study, "ALLEEG": alleeg, "std_makedesign": std_makedesign}
    exec(command, namespace)
    assert namespace["STUDY"]["design"][0]["variable"] == []


def test_std_makedesign_keeps_condition_after_empty_group():
    study, alleeg = pop_study(
        None, [_eeg("one", subject="S01", condition="pre"), _eeg("two", subject="S02", condition="post")]
    )

    result = std_makedesign(study, alleeg, 1, variable1="group", variable2="condition")

    assert [variable["label"] for variable in result["design"][0]["variable"]] == ["condition"]


def test_std_makedesign_accepts_numpy_subject_selection():
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="target"),
            _eeg("two", subject="S02", condition="standard"),
        ],
    )

    selected, _command = std_makedesign(study, alleeg, 1, subjselect=np.array(["S01"]), return_com=True)
    all_subjects, _command = std_makedesign(study, alleeg, 1, subjselect=np.array([]), return_com=True)

    assert selected["design"][0]["cases"]["value"] == ["S01"]
    assert all_subjects["design"][0]["cases"]["value"] == ["S01", "S02"]


def test_pop_savestudy_resave_uses_existing_study_path(tmp_path):
    eeg = _eeg("saved", subject="S01", condition="target")
    study, alleeg = pop_study(None, [eeg], name="Initial study")
    saved, _datasets, _save_command = pop_savestudy(study, alleeg, filename="saved.study", filepath=tmp_path)

    saved["name"] = "Resaved study"
    resaved, _datasets, command = pop_savestudy(saved, alleeg, savemode="resave")
    reloaded, _loaded_alleeg = pop_loadstudy("saved.study", filepath=tmp_path, load_datasets="off")

    assert resaved["filename"] == "saved.study"
    assert Path(resaved["filepath"]) == tmp_path
    assert reloaded["name"] == "Resaved study"
    assert "'savemode', 'resave'" in command


def test_pop_savestudy_resavedatasets_writes_loaded_dataset_files(tmp_path):
    eeg = _eeg("saved", subject="S01", condition="target")
    eeg["filepath"] = str(tmp_path)
    eeg["saved"] = "no"
    study, alleeg = pop_study(None, [eeg], name="Dataset resave study")

    saved, _datasets, command = pop_savestudy(
        study, alleeg, filename="saved.study", filepath=tmp_path, resavedatasets="on"
    )
    reloaded, loaded_alleeg = pop_loadstudy(saved["filename"], filepath=saved["filepath"])

    assert (tmp_path / "saved.set").exists()
    assert alleeg[0]["saved"] == "no"
    assert loaded_alleeg[0]["setname"] == "saved"
    assert reloaded["name"] == "Dataset resave study"
    assert "'resavedatasets', 'on'" in command


class _Latin1CharWriter(VarWriter5):
    """Write MATLAB char arrays as uint16 code points, which is what EEGLAB saves."""

    def write_char(self, arr, codec="ascii"):
        text = arr.item() if getattr(arr, "shape", None) == () else "".join(map(str, np.atleast_1d(arr).reshape(-1)))
        if text.isascii():
            return super().write_char(arr, codec)
        codes = np.array([ord(character) for character in text], dtype="<u2")
        self.write_header((1, codes.size), mxCHAR_CLASS)
        self.write_element(codes, mdtype=miUINT16)


def _write_uint16_study(path: Path, study: dict) -> None:
    buffer = io.BytesIO()
    writer = MatFile5Writer(buffer, do_compression=False, unicode_strings=False)
    writer.write_file_header()
    writer._matrix_writer = _Latin1CharWriter(writer)
    writer._matrix_writer.write_top(study, b"STUDY", False)
    path.write_bytes(buffer.getvalue())


def test_pop_loadstudy_decodes_mat_uint16_chars_as_latin1(tmp_path):
    # MATLAB char is uint16. scipy's default utf-8 codec turns 0xE4/0xB8 into
    # U+FFFD or raises; EEGLAB keeps the Latin-1 characters.
    path = tmp_path / "latin.study"
    _write_uint16_study(
        path,
        {
            "name": "ä¸",
            "notes": "café",
            "filename": "latin.study",
            "filepath": "/old/study",
            "design": {"name": "Design ä", "variable": []},
        },
    )

    study, alleeg = pop_loadstudy(path, load_datasets=False)

    assert alleeg == []
    assert study["name"] == "ä¸"
    assert study["notes"] == "café"
    assert study["design"][0]["name"] == "Design ä"
    assert study["etc"]["oldfilepath"] == "/old/study"


def test_pop_loadstudy_keeps_ragged_measure_cells(tmp_path):
    # EEGLAB stores changrp.erpdata as a cell array whose cells have different
    # column counts. A rectangular numeric conversion cannot represent that.
    erpdata = np.empty((2, 1), dtype=object)
    erpdata[0, 0] = np.array([1.0, 2.0])
    erpdata[1, 0] = np.array([3.0, 4.0, 5.0, 6.0, 7.0])
    path = tmp_path / "ragged.study"
    savemat(
        path,
        {
            "STUDY": {
                "name": "Ragged",
                "filename": "ragged.study",
                "filepath": str(tmp_path),
                "changrp": {"name": "Cz", "erpdata": erpdata},
            }
        },
        do_compression=False,
    )

    study, alleeg = pop_loadstudy(path, load_datasets=False)

    assert alleeg == []
    saved = study["changrp"][0]["erpdata"]
    assert [int(np.asarray(row).size) for row in saved] == [2, 5]
    _ok, report = std_checkfiles(study, alleeg, return_report=True)
    erp_shapes = [entry["shape"] for entry in report["measure_cache"]["checked"] if entry["field"] == "erpdata"]
    assert erp_shapes == [[2], [5]]
    assert report["measure_cache"]["problems"] == []


def test_pop_loadstudy_rebases_a_moved_study_onto_its_new_directory(tmp_path):
    dataset_dir = tmp_path / "s02"
    dataset_dir.mkdir()
    pop_saveset(_eeg("saved", subject="S01", condition="target"), str(dataset_dir / "saved.set"))
    old_root = "C:\\recordings\\study"
    study_path = tmp_path / "moved.study"
    savemat(
        study_path,
        {
            "STUDY": {
                "name": "Moved",
                "filename": "moved.study",
                "filepath": old_root,
                "datasetinfo": {
                    "filename": "saved.set",
                    "filepath": old_root + "\\s02",
                    "subject": "S01",
                    "condition": "target",
                    "index": np.array([[1.0]]),
                },
            }
        },
        do_compression=False,
    )

    study, alleeg = pop_loadstudy(study_path)

    assert study["filepath"] == str(tmp_path)
    assert study["etc"]["oldfilepath"] == old_root
    assert Path(alleeg[0]["filepath"]) == dataset_dir
    assert alleeg[0]["setname"] == "saved"
    assert study["datasetinfo"][0]["subject"] == "S01"
    assert study["datasetinfo"][0]["filepath"] == str(dataset_dir)


def test_pop_loadstudy_finds_a_dataset_by_its_parent_folder_name(tmp_path):
    dataset_dir = tmp_path / "s02"
    dataset_dir.mkdir()
    pop_saveset(_eeg("saved", subject="S02"), str(dataset_dir / "saved.set"))
    study_path = tmp_path / "fallback.study"
    savemat(
        study_path,
        {
            "STUDY": {
                "name": "Fallback",
                "filename": "fallback.study",
                "filepath": "/old/study",
                "datasetinfo": {
                    "filename": "saved.set",
                    "filepath": "/elsewhere/s02",
                    "subject": "S02",
                    "index": np.array([[1.0]]),
                },
            }
        },
        do_compression=False,
    )

    _study, alleeg = pop_loadstudy(study_path)

    assert Path(alleeg[0]["filepath"]) == dataset_dir


def test_pop_loadstudy_missing_mat_dataset_names_the_file(tmp_path):
    study_path = tmp_path / "missing.study"
    savemat(
        study_path,
        {
            "STUDY": {
                "name": "Missing",
                "filename": "missing.study",
                "filepath": str(tmp_path),
                "datasetinfo": {
                    "filename": "missing.set",
                    "filepath": str(tmp_path),
                    "subject": "S01",
                    "index": np.array([[1.0]]),
                },
            }
        },
        do_compression=False,
    )

    with pytest.raises(FileNotFoundError, match="missing.set"):
        pop_loadstudy(study_path)


def _read_prefix(path, count):
    with path.open("rb") as file:
        return file.read(count)


@pytest.mark.parametrize(
    "payload",
    [
        b"/annex/objects/SHA256E-s4788508--" + b"0f3a9c1d" * 8 + b".set\n",
        b"",
        b'{"name": "Cut", "datasetinfo": [',
        b"\x89HDF\r\n\x1a\n" + b"\x00" * 64,
        _read_prefix(SAMPLE_DATASET_PATH, 19),
        _read_prefix(SAMPLE_DATASET_PATH, 100),
        _read_prefix(SAMPLE_DATASET_PATH, 127),
        _read_prefix(SAMPLE_DATASET_PATH, 5000),
        _read_prefix(SAMPLE_DATASET_PATH.with_name("eeglab_data_hdf5.set"), 400),
    ],
    ids=[
        "annex-pointer",
        "empty",
        "cut-json",
        "not-text",
        "mat-cut-19",
        "mat-cut-100",
        "mat-cut-127",
        "mat-cut-5000",
        "mat73-cut-400",
    ],
)
def test_pop_loadstudy_unreadable_file_names_the_file(tmp_path, payload):
    path = tmp_path / "pointer.study"
    path.write_bytes(payload)
    with pytest.raises(ValueError, match=r"pop_loadstudy.*pointer\.study.*not a valid STUDY file.*intact copy"):
        pop_loadstudy(path, load_datasets=False)


def test_pop_loadstudy_damaged_compressed_mat_names_the_file(tmp_path):
    intact = tmp_path / "intact.study"
    savemat(intact, {"STUDY": {"name": "demo", "notes": "abc" * 500}}, do_compression=True)
    path = tmp_path / "damaged.study"
    zero_bytes(intact, path, 200)
    with pytest.raises(
        ValueError, match=r"pop_loadstudy.*damaged\.study.*not a valid STUDY file.*intact copy"
    ) as raised:
        pop_loadstudy(path, load_datasets=False)
    assert raised.value.__cause__ is not None


@pytest.mark.parametrize("start", [800, 2200, 20000])
def test_pop_loadstudy_damaged_mat73_names_the_file(tmp_path, start):
    study, _alleeg = pop_study(None, [_eeg("first", subject="S01", condition="target")], name="Damaged")
    intact = tmp_path / "intact.study"
    _write_study_v73(intact, _study_for_mat(study))
    assert pop_loadstudy(intact, load_datasets=False)[0]["name"] == "Damaged"
    path = tmp_path / "damaged.study"
    zero_bytes(intact, path, start)
    with pytest.raises(
        ValueError, match=r"pop_loadstudy.*damaged\.study.*not a valid STUDY file.*intact copy"
    ) as raised:
        pop_loadstudy(path, load_datasets=False)
    assert raised.value.__cause__ is not None


def test_pop_loadstudy_missing_study_file_stays_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="absent.study"):
        pop_loadstudy(tmp_path / "absent.study", load_datasets=False)


def test_pop_loadstudy_missing_dataset_fails_without_realigning_metadata(tmp_path):
    first = _eeg("first", subject="S01", condition="target", session=1, run=1)
    second = _eeg("second", subject="S02", condition="standard", session=2, run=2)
    first_file = tmp_path / "first.set"
    second_file = tmp_path / "second.set"
    pop_saveset(first, str(first_file))
    pop_saveset(second, str(second_file))
    for eeg, path in ((first, first_file), (second, second_file)):
        eeg["filename"] = path.name
        eeg["filepath"] = str(tmp_path)
    study, alleeg = pop_study(None, [first, second], name="Saved study")
    pop_savestudy(study, alleeg, filename="saved.study", filepath=tmp_path)
    second_file.unlink()

    with pytest.raises(FileNotFoundError, match="second.set"):
        pop_loadstudy("saved.study", filepath=tmp_path)

    unloaded_study, unloaded_alleeg = pop_loadstudy("saved.study", filepath=tmp_path, load_datasets="off")
    assert unloaded_alleeg == []
    assert unloaded_study["datasetinfo"][1]["subject"] == "S02"
    assert unloaded_study["datasetinfo"][1]["session"] == 2


def test_design_variable_helpers_build_factors_and_matrices():
    study, alleeg = pop_study(
        None,
        [
            _eeg("s01_target", subject="S01", condition="target", group="control"),
            _eeg("s01_standard", subject="S01", condition="standard", group="control"),
            _eeg("s02_target", subject="S02", condition="target", group="patient"),
        ],
    )

    study, command = std_makedesign(
        study,
        alleeg,
        1,
        variable1="condition",
        variable2="group",
        return_com=True,
    )
    leveled = std_addvarlevel(study)
    factors = pop_listfactors(leveled, constant="off")
    factors_with_command, list_command = pop_listfactors(leveled, constant="off", return_com=True)
    variable, values, categorical = pop_addindepvar(
        {"factors": ["condition"], "factorvals": [["standard", "target"]], "numerical": [False]},
        var="condition",
        values=["target"],
    )
    variable_com, values_com, categorical_com, add_command = pop_addindepvar(
        {"factors": ["condition"], "factorvals": [["standard", "target"]], "numerical": [False]},
        var="condition",
        values=["target"],
        return_com=True,
    )
    matrix, labels, catflag = std_builddesignmat(
        {
            "variable": [
                {"label": "condition", "value": ["target", "standard"], "vartype": "categorical"},
                {"label": "rt", "value": [], "vartype": "continuous"},
            ]
        },
        [{"condition": "target", "rt": 300.0}, {"condition": "standard", "rt": 400.0}],
        expanding=True,
    )

    assert "std_makedesign" in command
    assert leveled["design"][0]["variable"][0]["level"] == "one"
    assert leveled["design"][0]["variable"][1]["level"] == "two"
    assert {factor["description"] for factor in factors} >= {"condition - standard", "condition - target"}
    assert factors_with_command == factors
    assert variable == "condition"
    assert values == ["target"]
    assert categorical == 1
    assert (variable_com, values_com, categorical_com) == (variable, values, categorical)
    assert list_command.startswith("factors = pop_listfactors(STUDY")
    assert add_command.startswith("variable, values, categorical = pop_addindepvar(")
    exec_namespace = {"STUDY": leveled, "pop_listfactors": pop_listfactors, "pop_addindepvar": pop_addindepvar}
    exec(list_command, exec_namespace)
    exec(add_command, exec_namespace)
    assert exec_namespace["factors"] == factors
    assert exec_namespace["variable"] == "condition"
    assert exec_namespace["values"] == ["target"]
    assert exec_namespace["categorical"] == 1
    display_options = pop_listfactors(leveled, splitreg="on", interaction="on", gui="off")
    assert display_options == pop_listfactors(leveled)
    assert labels == ["condition-target", "condition-standard", "rt", "constant"]
    np.testing.assert_allclose(matrix[:, -2:], [[300.0, 1.0], [400.0, 1.0]])
    np.testing.assert_array_equal(catflag, np.asarray([True, True, False, False]))


def test_rebuild_preserves_mixed_session_levels():
    study, alleeg = pop_study(
        None,
        [
            _eeg(f"{subject}_{session}", subject=subject, session=session)
            for subject in ("S01", "S02")
            for session in (1, "retest")
        ],
    )
    study = std_makedesign(study, alleeg, 1, variable1="session", variable2="none")
    rebuilt = std_rebuilddesign(study, alleeg)
    assert rebuilt["design"][0]["variable"][0]["value"] == [1, "retest"]

    varlist = studydesign_editor_state(study, alleeg)["varlist"]
    levels = varlist["factorvals"][varlist["factors"].index("session")]
    assert levels == [1, "retest"]
    assert std_selectdataset(study, alleeg, "session", levels[0])[0] == [1, 3]


@pytest.mark.parametrize(("picked", "expected"), [([1], [""]), ([1, 3], ["", "pre"])])
def test_design_editor_keeps_selected_blank_condition(picked, expected):
    study, alleeg = pop_study(
        None,
        [
            _eeg(str(i), subject=subject, condition=condition)
            for i, (subject, condition) in enumerate([("S01", "pre"), ("S01", "post"), ("S02", "pre"), ("S02", "")])
        ],
    )
    state = studydesign_editor_state(study, alleeg)
    varlist = state["varlist"]
    factor = varlist["factors"].index("condition")
    assert varlist["factorvals"][factor] == ["", "post", "pre"]
    variables, warning = apply_studydesign_new_variable([], varlist, {"lbfact0": factor + 1, "lbval0": picked})
    assert warning is None
    state["designs"][0]["variable"] = variables
    edited, _, _ = commit_studydesign_editor(study, alleeg, state, resave=False)
    assert edited["design"][0]["variable"][0]["value"] == expected


@pytest.mark.parametrize("reload_study", [False, True])
def test_std_makedesign_default_group_includes_unlabelled_subject(epochs, tmp_path, reload_study):
    study, alleeg = pop_study(
        None,
        [
            dict(epochs, subject=subject, condition=condition, group=group)
            for subject, group in (("S01", "patient"), ("S02", ""))
            for condition in ("pre", "post")
        ],
    )
    study = std_makedesign(study, alleeg, 1, variable1="condition")
    if reload_study:
        pop_savestudy(study, alleeg, filename="groups.study", filepath=tmp_path)
        study, _ = pop_loadstudy("groups.study", filepath=tmp_path, load_datasets="off")
    condition, group = study["design"][0]["variable"]
    assert condition["pairing"] == "on"
    assert group["label"] == "group"
    assert group["value"] == ["", "patient"]
    assert group["pairing"] == "off"

    study, alleeg = std_precomp(study, alleeg, ["Cz"], erp="on")
    with pytest.raises(ValueError, match="Type error - excepting string numerical for field group in data file"):
        std_erpplot(study, alleeg, channels=["Cz"], noplot="on")


def test_erp_cells_include_unlabelled_subjects(epochs, tmp_path):
    datasets = [
        dict(epochs, subject=f"S{i}", condition=condition, data=epochs["data"] * i)
        for i, condition in enumerate(["pre", "", "pre", ""], start=1)
    ]
    study, alleeg = pop_study(None, datasets)
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["", "pre"], variable2="none")
    study, alleeg = std_precomp(study, alleeg, ["Cz"], erp="on")
    erps = np.asarray(study["changrp"][0]["erpdata"])
    grouped = group_channel_measures(study, [erps], "erp", design=1)
    assert grouped.cases == [[["S2", "S4"]], [["S1", "S3"]]]
    with pytest.raises(ValueError, match="Type error - excepting string numerical for field condition in data file"):
        std_erpplot(study, alleeg, channels=["Cz"], noplot="on")

    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=[[""], "pre"], variable2="none")
    _, cells, *_ = std_erpplot(study, alleeg, channels=["Cz"], noplot="on")

    assert [cell.shape[-1] for cell in cells] == [2, 2]
    np.testing.assert_array_equal(cells[0], erps[[1, 3]].T)
    np.testing.assert_array_equal(cells[1], erps[[0, 2]].T)

    pop_savestudy(study, alleeg, filename="conditions.study", filepath=tmp_path)
    loaded, _ = pop_loadstudy("conditions.study", filepath=tmp_path, load_datasets="off")
    loaded, alleeg = std_precomp(loaded, alleeg, ["Cz"], erp="on")
    _, reloaded_cells, *_ = std_erpplot(loaded, alleeg, channels=["Cz"], noplot="on")
    for before, after in zip(cells, reloaded_cells, strict=True):
        np.testing.assert_array_equal(after, before)
    rebuilt = std_rebuilddesign(loaded, alleeg)
    assert rebuilt["design"][0]["variable"][0]["value"] == [[""], "pre"]


@pytest.mark.parametrize("values", [[""], ["", "pre"], ["pre", ""]])
def test_rebuild_removes_blank_condition(epochs, values):
    study, alleeg = pop_study(
        None,
        [
            dict(epochs, subject=subject, condition=condition)
            for subject, condition in [("S01", "pre"), ("S01", "post"), ("S02", "pre"), ("S02", "")]
        ],
    )
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=values, variable2="none")
    assert study["design"][0]["variable"][0]["value"] == values

    rebuilt = std_rebuilddesign(study, alleeg)
    variables = rebuilt["design"][0]["variable"]
    assert [variable["value"] for variable in variables] == ([["pre"]] if "pre" in values else [])


@pytest.mark.parametrize(
    ("selected", "expected"),
    [
        (["S01", "S02"], ["S01"]),
        (["S03", "S01"], ["S01", "S03"]),
        (["S02"], ["S01", "S03", "S09"]),
        ([], ["S01", "S03", "S09"]),
        (["", "S01", "S03"], ["S01", "S03", "S09"]),
        (["S01", "", "S03"], ["S01", "S03"]),
        (np.array([["", "S01", "S03"]], dtype=object), ["S01", "S03", "S09"]),
        ("S03", ["S03"]),
    ],
)
def test_rebuild_updates_selected_subjects_after_rename(selected, expected):
    study, alleeg = pop_study(
        None, [_eeg(condition, subject=f"S0{i}", condition=condition) for i, condition in enumerate("abc", 1)]
    )
    study = std_makedesign(study, alleeg, 1, variable1="condition")
    study["design"][0]["cases"]["value"] = selected
    study["datasetinfo"][1]["subject"] = "S09"

    rebuilt = std_rebuilddesign(study, alleeg)
    assert rebuilt["design"][0]["cases"]["value"] == expected


def test_rebuild_keeps_selected_condition_until_it_is_constant():
    study, alleeg = pop_study(
        None, [_eeg("pre", subject="S01", condition="pre"), _eeg("post", subject="S01", condition="post")]
    )
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["pre"])

    rebuilt = std_rebuilddesign(study, alleeg)
    variable = rebuilt["design"][0]["variable"][0]
    assert variable["value"] == ["pre"]
    assert variable["levelindex"] == [1]

    rebuilt["datasetinfo"][1]["condition"] = "pre"
    assert std_rebuilddesign(rebuilt, alleeg)["design"][0]["variable"] == []


@pytest.mark.parametrize(("label", "level"), [("group", "patient"), ("condition", "pre")])
def test_rebuild_keeps_selected_text_when_another_dataset_is_unlabelled(label, level):
    study, alleeg = pop_study(None, [_eeg("one", subject="S01", **{label: level}), _eeg("two", subject="S02")])
    study = std_makedesign(study, alleeg, 1, variable1=label)

    rebuilt = std_rebuilddesign(study, alleeg)
    assert [(var["label"], var["value"]) for var in rebuilt["design"][0]["variable"]] == [(label, [level])]

    rebuilt["datasetinfo"][0][label] = "other"
    assert std_rebuilddesign(rebuilt, alleeg)["design"][0]["variable"] == []


def test_rebuild_distinguishes_blank_trial_text_from_empty_numbers():
    study, alleeg = pop_study(None, [_eeg("one", subject="S01")])
    study["datasetinfo"][0]["trialinfo"] = [{"cue": "square", "code": 1}, {"cue": "circle", "code": 2}]
    study = std_makedesign(study, alleeg, 1, variable1="cue", variable2="code")
    study["datasetinfo"][0]["trialinfo"][1] = {"cue": "", "code": []}

    rebuilt = std_rebuilddesign(study, alleeg)
    assert [(var["label"], var["value"]) for var in rebuilt["design"][0]["variable"]] == [("cue", ["square"])]


def test_rebuild_drops_missing_group_selection_only_in_requested_design():
    study, alleeg = pop_study(
        None, [_eeg("one", subject="S01", group="control"), _eeg("two", subject="S02", group="patient")]
    )
    study = std_makedesign(study, alleeg, 1, variable1="group", values1=["control"])
    study = std_makedesign(study, alleeg, 2, variable1="group", values1=["patient"])
    rebuilt = std_rebuilddesign(study, alleeg, designind=1)
    assert rebuilt["design"][0]["variable"][0]["value"] == ["control"]

    rebuilt["datasetinfo"][0]["group"] = "other"
    updated = std_rebuilddesign(rebuilt, alleeg, designind=1)
    assert updated["design"][0]["variable"] == []
    assert updated["design"][1] == study["design"][1]
    assert updated["currentdesign"] == 2


@pytest.mark.parametrize("field", ["group", "condition"])
def test_rebuild_keeps_cleared_study_label(field):
    study, alleeg = pop_study(
        None, [_eeg("one", subject="S01", **{field: "a"}), _eeg("two", subject="S02", **{field: "b"})]
    )
    study = std_makedesign(study, alleeg, 1, variable1=field, values1=["a"])
    assert study["design"][0]["variable"][0]["value"] == ["a"]
    study["datasetinfo"][0][field] = ""

    rebuilt = std_rebuilddesign(study, alleeg)
    assert rebuilt["datasetinfo"][0][field] == ""
    assert rebuilt[field] == ["b"]
    assert rebuilt["design"][0]["variable"] == []
    assert alleeg[0][field] == "a"


@pytest.mark.parametrize("field", ["session", "run"])
def test_checkset_keeps_cleared_study_number(field):
    study, alleeg = pop_study(
        None, [_eeg("one", subject="S01", **{field: 1}), _eeg("two", subject="S02", **{field: 2})]
    )
    study["datasetinfo"][0][field] = []

    checked, _ = std_checkset(study, alleeg)
    assert checked["datasetinfo"][0][field] == []
    assert alleeg[0][field] == 1


def test_pop_study_assigns_missing_subjects():
    study, _ = pop_study(None, [_eeg("one"), _eeg("two")])
    assert study["subject"] == ["S1", "S2"]


def test_rebuild_keeps_condition_after_reload_with_variable_length_trial_events(epochs, tmp_path):
    study, alleeg = pop_study(None, [dict(epochs, subject="S01", condition=c) for c in ("pre", "post")])
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=["pre"])
    # Older STUDY files store all event positions for each epoch.
    for info in study["datasetinfo"]:
        info["trialinfo"] = [{"eventposition": epoch["eventposition"]} for epoch in epochs["epoch"]]
    pop_savestudy(study, alleeg, filename="epochs.study", filepath=tmp_path)
    loaded, _ = pop_loadstudy("epochs.study", filepath=tmp_path, load_datasets="off")

    rebuilt = std_rebuilddesign(loaded, alleeg)
    assert rebuilt["design"][0]["variable"][0]["value"] == ["pre"]


def test_rebuild_preserves_trial_code_order_after_reload(tmp_path):
    study, alleeg = pop_study(None, [_eeg("one", subject="S01")])
    study["datasetinfo"][0]["trialinfo"] = [{"code": code} for code in (1, 2, 3)]
    study = std_makedesign(study, alleeg, 1, variable1="code", values1=[3, 1])
    pop_savestudy(study, alleeg, filename="codes.study", filepath=tmp_path)
    loaded, _ = pop_loadstudy("codes.study", filepath=tmp_path, load_datasets="off")

    rebuilt = std_rebuilddesign(loaded, alleeg)
    assert rebuilt["design"][0]["variable"][0]["value"] == [3, 1]
    rebuilt["datasetinfo"][0]["trialinfo"] = [{"code": 2}, {"code": 3}]
    updated = std_rebuilddesign(rebuilt, alleeg)
    variable = updated["design"][0]["variable"][0]
    assert variable["value"] == [3]
    assert variable["levelindex"] == [1]


def test_rebuild_filters_members_of_combined_levels():
    study, alleeg = pop_study(
        None, [_eeg("one", subject="S01", condition="target"), _eeg("two", subject="S01", condition="standard")]
    )
    study = std_makedesign(study, alleeg, 1, variable1="condition", values1=[["target", "standard"], ["standard"]])
    rebuilt = std_rebuilddesign(study, alleeg)
    assert rebuilt["design"][0]["variable"][0]["value"] == [["standard", "target"], ["standard"]]

    study["datasetinfo"][1]["condition"] = "oddball"
    updated = std_rebuilddesign(study, alleeg)
    assert updated["design"][0]["variable"][0]["value"] == [["target"]]


def test_rebuild_keeps_continuous_regressor_without_explicit_levels():
    study, alleeg = pop_study(None, [_eeg("one", subject="S01"), _eeg("two", subject="S02")])
    study = pop_importgroupvar(study, 1, variable="age", values=[26, 45], vartype="continuous")

    rebuilt = std_rebuilddesign(study, alleeg)
    matrix, labels, _ = std_builddesignmat(rebuilt["design"][0], rebuilt["datasetinfo"])
    np.testing.assert_array_equal(matrix[:, labels.index("age")], [26, 45])


def test_import_save_and_rebuild_independent_variables():
    study, alleeg = pop_study(
        None,
        [
            _eeg("s01", subject="S01", condition="target", group="control"),
            _eeg("s02", subject="S02", condition="standard", group="patient"),
        ],
    )

    imported, import_command = pop_importgroupvar(
        study,
        1,
        variable="age_group",
        values={"S01": "young", "S02": "older"},
        return_com=True,
    )
    saved, save_command = std_saveindvar(imported, return_com=True)
    imported["datasetinfo"][1]["condition"] = "oddball"
    rebuilt, rebuild_command = std_rebuilddesign(imported, alleeg, return_com=True)

    assert imported["datasetinfo"][0]["age_group"] == "young"
    assert imported["design"][0]["variable"][-1]["label"] == "age_group"
    assert imported["design"][0]["variable"][-1]["level"] == "two"
    assert "pop_importgroupvar" in import_command
    assert saved["etc"]["eegprep"]["independent_variables"]
    assert "std_saveindvar" in save_command
    condition = next(var for var in rebuilt["design"][0]["variable"] if var["label"] == "condition")
    assert condition["value"] == ["target"]
    assert "std_rebuilddesign" in rebuild_command
    assert std_findgroupvars(imported) == ["condition", "group", "age_group"]


def test_std_findgroupvars_requires_one_unique_value_within_each_subject():
    study = {
        "datasetinfo": [
            {"index": 1, "subject": "S01", "condition": "target", "group": "control"},
            {"index": 2, "subject": "S01", "condition": "standard", "group": "control"},
            {"index": 3, "subject": "S02", "condition": "target", "group": "patient"},
        ]
    }

    assert std_findgroupvars(study) == ["group"]


def test_std_checkset_drops_the_datasetinfo_row_of_a_deleted_dataset():
    # Deleting a dataset leaves an empty ALLEEG slot. Its STUDY row must go with it instead
    # of shifting onto the next dataset, as std_editset.m removes both arrays together.
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="a"),
            _eeg("two", subject="S02", condition="b"),
            _eeg("three", subject="S03", condition="c"),
        ],
        name="Gaps",
    )
    alleeg, _command = pop_delset(alleeg, [2])

    checked, datasets = std_checkset(study, alleeg)

    rows = [(info["index"], info["setname"], info["subject"], info["condition"]) for info in checked["datasetinfo"]]
    assert rows == [(1, "one", "S01", "a"), (2, "three", "S03", "c")]
    assert [eeg["setname"] for eeg in datasets] == ["one", "three"]


def test_std_checkset_matches_rows_after_direct_alleeg_delete_and_append():
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="a"),
            _eeg("two", subject="S02", condition="b"),
            _eeg("three", subject="S03", condition="c"),
        ],
        name="DirectDelete",
    )
    trimmed = list(alleeg)
    del trimmed[0]

    checked, datasets = std_checkset(study, trimmed)

    rows = [(info["index"], info["filename"], info["subject"], info["condition"]) for info in checked["datasetinfo"]]
    assert rows == [(1, "two.set", "S02", "b"), (2, "three.set", "S03", "c")]
    assert checked["subject"] == ["S02", "S03"]
    assert checked["condition"] == ["b", "c"]
    assert [eeg["filename"] for eeg in datasets] == ["two.set", "three.set"]

    grown = list(alleeg)
    del grown[0]
    grown.append(_eeg("four", subject="S04", condition="d"))

    checked_grown, grown_datasets = std_checkset(study, grown)

    grown_rows = [
        (info["index"], info["filename"], info["subject"], info["condition"]) for info in checked_grown["datasetinfo"]
    ]
    assert grown_rows == [
        (1, "two.set", "S02", "b"),
        (2, "three.set", "S03", "c"),
        (3, "four.set", "S04", "d"),
    ]
    assert checked_grown["subject"] == ["S02", "S03", "S04"]
    assert checked_grown["condition"] == ["b", "c", "d"]
    assert [eeg["filename"] for eeg in grown_datasets] == ["two.set", "three.set", "four.set"]


def test_std_checkset_raises_on_ambiguous_unsaved_datasets_after_direct_delete():
    sets = []
    for subject, condition in (("S01", "a"), ("S02", "b"), ("S03", "c")):
        eeg = _eeg("same", subject=subject, condition=condition)
        eeg["filename"] = ""
        sets.append(eeg)
    study, alleeg = pop_study(None, sets, name="Ambiguous")
    del alleeg[0]

    with pytest.raises(ValueError, match="same"):
        std_checkset(study, alleeg)


def test_std_checkset_keeps_row_metadata_when_a_file_is_renamed():
    study, alleeg = pop_study(
        None,
        [
            _eeg("one", subject="S01", condition="a"),
            _eeg("two", subject="S02", condition="b"),
            _eeg("three", subject="S03", condition="c"),
        ],
        name="Rename",
    )
    alleeg[0] = {**alleeg[0], "filename": "one_renamed.set", "subject": "", "condition": ""}

    checked, _datasets = std_checkset(study, alleeg)

    rows = [(info["index"], info["filename"], info["subject"], info["condition"]) for info in checked["datasetinfo"]]
    assert rows == [
        (1, "one_renamed.set", "S01", "a"),
        (2, "two.set", "S02", "b"),
        (3, "three.set", "S03", "c"),
    ]


def test_pop_study_edit_keeps_metadata_with_its_dataset_after_a_delete():
    study, alleeg = pop_study(
        None,
        [_eeg("one", subject="S01"), _eeg("two", subject="S02"), _eeg("three", subject="S03")],
        name="Gaps",
    )
    alleeg, _command = pop_delset(alleeg, [1])

    edited, edited_alleeg = pop_study(study, alleeg, name="Edited")

    rows = [(info["index"], info["setname"], info["subject"]) for info in edited["datasetinfo"]]
    assert rows == [(1, "two", "S02"), (2, "three", "S03")]
    assert [eeg["setname"] for eeg in edited_alleeg] == ["two", "three"]


def test_std_checkset_keeps_positional_rows_when_a_dataset_is_appended():
    # Without a deleted slot the rows still pair by position, so a new dataset gets a new row.
    study, alleeg = pop_study(None, [_eeg("one", subject="S01"), _eeg("two", subject="S02")], name="Grow")
    alleeg.append(_eeg("three"))

    checked, _datasets = std_checkset(study, alleeg)

    rows = [(info["setname"], info["subject"]) for info in checked["datasetinfo"]]
    assert rows == [("one", "S01"), ("two", "S02"), ("three", "S3")]


def test_pop_savestudy_after_a_delete_writes_each_dataset_with_its_own_metadata(tmp_path):
    study, alleeg = pop_study(
        None,
        [_eeg("one", subject="S01"), _eeg("two", subject="S02"), _eeg("three", subject="S03")],
        name="Gaps",
    )
    alleeg, _command = pop_delset(alleeg, [2])

    pop_savestudy(study, alleeg, filename="gaps.study", filepath=tmp_path)
    reloaded, _alleeg = pop_loadstudy("gaps.study", filepath=tmp_path, load_datasets="off")
    rows = [(info["index"], info["setname"], info["subject"]) for info in reloaded["datasetinfo"]]
    assert rows == [(1, "one", "S01"), (2, "three", "S03")]


def test_pop_savestudy_without_alleeg_after_session_delete_roundtrips_saved_datasets(tmp_path):
    saved_sets = [
        pop_saveset(
            _eeg(f"Set {i}", subject=f"S{i}", condition=f"c{i}"),
            filename=f"S{i}.set",
            filepath=str(tmp_path),
        )
        for i in (1, 2, 3)
    ]
    study, alleeg = pop_study(None, saved_sets, name="SavedDelete")
    session = EEGPrepSession()
    session.set_study(study, alleeg)

    session.delete_indices([1])

    assert session.STUDY["subject"] == ["S2", "S3"]
    assert std_checkconsist(session.STUDY, "uniform", "condition") == 1
    assert std_findgroupvars(session.STUDY) == ["condition"]

    pop_savestudy(session.STUDY, filename="after_delete.study", filepath=tmp_path)
    reloaded, reloaded_alleeg = pop_loadstudy("after_delete.study", filepath=tmp_path)

    rows = [(info["index"], info["filename"], info["subject"], info["condition"]) for info in reloaded["datasetinfo"]]
    assert rows == [(1, "S2.set", "S2", "c2"), (2, "S3.set", "S3", "c3")]
    assert [eeg["subject"] for eeg in reloaded_alleeg] == ["S2", "S3"]


def test_loaded_cluster_sets_keep_one_column_per_component():
    study = _normalize_loaded_study(
        {
            "cluster": [
                {
                    "name": "ParentCluster",
                    "sets": np.array([[1, 1, 2], [1, 2, 2]]),
                    "comps": np.array([[3, 4, 5]]),
                },
                {
                    "name": "One component",
                    "sets": np.array([[1], [2]]),
                    "comps": np.array([7]),
                },
            ]
        }
    )
    sets = np.asarray(study["cluster"][0]["sets"])
    comps = np.asarray(study["cluster"][0]["comps"]).ravel()
    assert sets.shape == (2, 3)
    assert sets.shape[1] == comps.size
    one_column = np.asarray(study["cluster"][1]["sets"])
    assert one_column.shape == (2, 1)
    assert one_column.shape[1] == np.asarray(study["cluster"][1]["comps"]).size
