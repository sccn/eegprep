"""Compare pop_study and std_editset outputs with EEGLAB in MATLAB.

Skips when ``EEGPREP_SKIP_MATLAB=1`` and otherwise runs identical command lists
in EEGLAB and EEGPrep, requiring exact equality on STUDY and ALLEEG metadata.
"""

from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import flatten_dict, pop_saveset
from eegprep.functions.studyfunc.pop_study import pop_study
from eegprep.functions.studyfunc.std_editset import std_editset
from eegprep.plugins.dipfit.pop_dipfit_gridsearch import pop_dipfit_gridsearch
from eegprep.plugins.dipfit.pop_dipfit_settings import pop_dipfit_settings
from tests.matlab_batch_engine import read_matlab_value

_SAMPLE_DIR = Path(__file__).resolve().parents[1] / "sample_data"


def _plain(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        if value.dtype.names:
            if value.shape == (1, 1):
                return {name: _plain(value[name][0, 0]) for name in value.dtype.names}
            return [
                _plain({name: value[name][index] for name in value.dtype.names}) for index in np.ndindex(value.shape)
            ]
        if value.size == 0:
            return []
        if value.dtype == object or value.size > 1:
            return [_plain(item) for item in value.ravel(order="F")]
        return _plain(value.reshape(-1)[0])
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _struct_rows(value: Any) -> list[dict[str, Any]]:
    value = _plain(value)
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, list):
        return []
    if len(value) == 1 and isinstance(value[0], list):
        value = value[0]
    return [item for item in value if isinstance(item, dict)]


def _canonical_int_field(value: Any) -> Any:
    value = _plain(value)
    if value is None or value == "" or value == []:
        return []
    if isinstance(value, list):
        cleaned = [_canonical_int_field(item) for item in value if item not in (None, "", [])]
        return int(cleaned[0]) if len(cleaned) == 1 and isinstance(cleaned[0], int) else cleaned
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (float, np.floating)):
        number = float(value)
        return int(number) if number.is_integer() else number
    return value


def _ica_count(eeg: dict[str, Any]) -> int:
    weights = eeg.get("icaweights")
    if isinstance(weights, np.ndarray):
        return int(weights.shape[0]) if weights.ndim == 2 and weights.size else 0
    if isinstance(weights, list) and weights and isinstance(weights[0], list):
        return len(weights)
    return 0


def _effective_comps(raw_comps: Any, n_ica: int) -> list[int]:
    plain = _plain(raw_comps)
    if plain in (None, "", []):
        return list(range(1, n_ica + 1))
    if isinstance(plain, list):
        flat: list[int] = []
        for item in plain:
            if isinstance(item, list):
                flat.extend(int(x) for x in item)
            else:
                flat.append(int(item))
        return flat if flat else list(range(1, n_ica + 1))
    return [int(plain)]


def _non_parent_cluster_count(study: dict[str, Any]) -> int:
    clusters = _struct_rows(study.get("cluster"))
    return sum(1 for c in clusters if not str(c.get("name") or "").lower().startswith("parentcluster"))


def _canonical_state(
    study_raw: Any, alleeg_raw: Any, *, raw_alleeg_list: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    study = _plain(study_raw) if not isinstance(study_raw, dict) else study_raw
    info_rows = _struct_rows(study.get("datasetinfo"))
    alleeg_rows = raw_alleeg_list if raw_alleeg_list is not None else _struct_rows(alleeg_raw)
    assert len(info_rows) == len(alleeg_rows)
    datasets_summary = []
    alleeg_summary = []
    for info, eeg in zip(info_rows, alleeg_rows):
        n_ica = _ica_count(eeg)
        datasets_summary.append(
            {
                "filename": str(info.get("filename") or ""),
                "subject": str(info.get("subject") or ""),
                "condition": str(info.get("condition") or ""),
                "group": str(info.get("group") or ""),
                "session": _canonical_int_field(info.get("session")),
                "run": _canonical_int_field(info.get("run")),
                "comps": _effective_comps(info.get("comps"), n_ica),
            }
        )
        alleeg_summary.append(
            {
                "subject": str(eeg.get("subject") or ""),
                "condition": str(eeg.get("condition") or ""),
                "group": str(eeg.get("group") or ""),
                "session": _canonical_int_field(eeg.get("session")),
                "run": _canonical_int_field(eeg.get("run")),
                "saved": str(eeg.get("saved") or ""),
            }
        )
    return {
        "name": str(study.get("name") or ""),
        "task": str(study.get("task") or ""),
        "notes": str(study.get("notes") or ""),
        "dataset_count": len(info_rows),
        "non_parent_clusters": _non_parent_cluster_count(study),
        "datasetinfo": datasets_summary,
        "alleeg": alleeg_summary,
    }


def _matlab_quote(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def _matlab_state(engine: Any, directory: Path) -> dict[str, Any]:
    study = read_matlab_value(engine, "STUDY", directory)
    n_sets = int(read_matlab_value(engine, "length(ALLEEG)", directory))
    alleeg_rows = []
    for idx in range(1, n_sets + 1):
        row = {
            field: _plain(read_matlab_value(engine, f"ALLEEG({idx}).{field}", directory))
            for field in ("subject", "condition", "group", "session", "run", "saved")
        }
        n_ica = int(read_matlab_value(engine, f"size(ALLEEG({idx}).icaweights, 1)", directory))
        row["icaweights"] = np.zeros((n_ica, 1)) if n_ica else np.zeros((0, 0))
        alleeg_rows.append(row)
    return _canonical_state(study, None, raw_alleeg_list=alleeg_rows)


def _prepare_three_datasets_with_dipoles(tmp_path: Path) -> list[Path]:
    src_set = _SAMPLE_DIR / "eeglab_data_epochs_ica.set"
    eeg = pop_loadset(str(src_set))
    eeg = pop_dipfit_settings(eeg, model="standardBESA", coord_transform=[0, 0, 0, 0, 0, 0, 1, 1, 1])
    eeg = pop_dipfit_gridsearch(eeg, list(range(1, 33)), [-40, 0, 40], [-40, 0, 40], [0, 40, 80], 100)
    eeg["dipfit"] = dict(eeg["dipfit"], model=flatten_dict(eeg["dipfit"]["model"]))

    paths: list[Path] = []
    for index in range(1, 4):
        folder = tmp_path / f"s{index}"
        folder.mkdir()
        dest_set = folder / "eeglab_data_epochs_ica.set"
        pop_saveset(deepcopy(eeg), str(dest_set))
        paths.append(dest_set)
    return paths


@pytest.mark.skipif(os.environ.get("EEGPREP_SKIP_MATLAB") == "1", reason="MATLAB not available")
def test_pop_study_trialinfo_and_default_design_match_eeglab(tmp_path: Path) -> None:
    path = str(_SAMPLE_DIR / "eeglab_data_epochs_ica.set")
    study, _ = pop_study(None, [pop_loadset(path)], name="Sample epochs")

    engine = get_eeglab("MAT", auto_file_roundtrip=False)
    try:
        engine.eval(
            f"[STUDY, ALLEEG] = pop_study([], pop_loadset({_matlab_quote(path)}), 'name', 'Sample epochs');",
            nargout=0,
        )
        rows = _struct_rows(read_matlab_value(engine, "STUDY.datasetinfo(1).trialinfo", tmp_path))
        variables = _struct_rows(read_matlab_value(engine, "STUDY.design(1).variable", tmp_path))
    finally:
        engine.eval("clear STUDY ALLEEG;", nargout=0)

    assert study["datasetinfo"][0]["trialinfo"] == rows
    assert study["design"][0]["variable"] == variables == []


@pytest.mark.skipif(os.environ.get("EEGPREP_SKIP_MATLAB") == "1", reason="MATLAB not available")
def test_pop_study_and_std_editset_match_eeglab_exactly(tmp_path: Path) -> None:
    paths = _prepare_three_datasets_with_dipoles(tmp_path)
    qpaths = [_matlab_quote(str(p)) for p in paths]
    engine = get_eeglab("MAT", auto_file_roundtrip=False)
    try:
        # 1. Load three files with metadata, updatedat='off'
        load_cmds_py = [
            [
                "index",
                1,
                "load",
                str(paths[0]),
                "subject",
                "S01",
                "condition",
                "std",
                "group",
                "ctrl",
                "session",
                1,
                "run",
                1,
            ],
            [
                "index",
                2,
                "load",
                str(paths[1]),
                "subject",
                "S02",
                "condition",
                "odd",
                "group",
                "pat",
                "session",
                2,
                "run",
                1,
            ],
            [
                "index",
                3,
                "load",
                str(paths[2]),
                "subject",
                "S03",
                "condition",
                "std",
                "group",
                "ctrl",
                "session",
                1,
                "run",
                2,
            ],
        ]
        load_cmds_mat = (
            f"{{{{'index',1,'load',{qpaths[0]},'subject','S01','condition','std','group','ctrl','session',1,'run',1}},"
            f"{{'index',2,'load',{qpaths[1]},'subject','S02','condition','odd','group','pat','session',2,'run',1}},"
            f"{{'index',3,'load',{qpaths[2]},'subject','S03','condition','std','group','ctrl','session',1,'run',2}}}}"
        )
        py_study, py_alleeg = std_editset(
            None, [], name="ParityStudy", task="Oddball", notes="Run1", commands=load_cmds_py, updatedat="off"
        )
        engine.eval("clear STUDY ALLEEG;", nargout=0)
        engine.eval(
            f"[STUDY, ALLEEG] = std_editset([], [], 'name', 'ParityStudy', 'task', 'Oddball', 'notes', 'Run1', "
            f"'commands', {load_cmds_mat}, 'updatedat', 'off');",
            nargout=0,
        )
        assert _canonical_state(py_study, None, raw_alleeg_list=py_alleeg) == _matlab_state(engine, tmp_path)

        # 2. Edit after load with updatedat='on' (only changed datasets get saved='no' when starting from loaded files)
        py_study_on, py_alleeg_on = std_editset(None, [], name="ParityOn", commands=load_cmds_py, updatedat="on")
        engine.eval("clear STUDY ALLEEG;", nargout=0)
        engine.eval(
            f"[STUDY, ALLEEG] = std_editset([], [], 'name', 'ParityOn', 'commands', {load_cmds_mat}, 'updatedat', 'on');",
            nargout=0,
        )
        assert _canonical_state(py_study_on, None, raw_alleeg_list=py_alleeg_on) == _matlab_state(engine, tmp_path)

        # Edit only dataset 2 after saving/marking all 'yes' so dataset 1 & 3 stay saved='yes' and dataset 2 becomes 'no'
        for item in py_alleeg_on:
            item["saved"] = "yes"
        engine.eval("for k=1:length(ALLEEG), ALLEEG(k).saved = 'yes'; end", nargout=0)
        py_study_on, py_alleeg_on = std_editset(
            py_study_on,
            py_alleeg_on,
            name="",
            commands=[["index", 2, "condition", "target", "run", 3]],
            updatedat="on",
        )
        engine.eval(
            "[STUDY, ALLEEG] = std_editset(STUDY, ALLEEG, 'name', '', "
            "'commands', {{'index', 2, 'condition', 'target', 'run', 3}}, 'updatedat', 'on');",
            nargout=0,
        )
        assert _canonical_state(py_study_on, None, raw_alleeg_list=py_alleeg_on) == _matlab_state(engine, tmp_path)

        # 3. dipselect (residual variance 15%) across real dipole models
        py_study_dip, py_alleeg_dip = std_editset(
            py_study_on, py_alleeg_on, commands=["inbrain", "off", "dipselect", 0.15], updatedat="off"
        )
        engine.eval(
            "[STUDY, ALLEEG] = std_editset(STUDY, ALLEEG, 'commands', {'inbrain', 'off', 'dipselect', 0.15}, 'updatedat', 'off');",
            nargout=0,
        )
        dip_state = _canonical_state(py_study_dip, None, raw_alleeg_list=py_alleeg_dip)
        assert dip_state == _matlab_state(engine, tmp_path)
        assert 0 < len(dip_state["datasetinfo"][0]["comps"]) < 32

        # 4. rmclust='off' vs rmclust='on' on a STUDY with one added cluster
        py_study_clust = deepcopy(py_study_dip)
        py_study_clust["cluster"] = [
            {"name": "ParentCluster", "sets": [[1]], "comps": [1], "child": ["Cls 1"]},
            {"name": "Cls 1", "sets": [[1]], "comps": [1], "child": []},
        ]
        engine.eval(
            "STUDY.cluster(2).name = 'Cls 1'; STUDY.cluster(2).sets = 1; STUDY.cluster(2).comps = 1;",
            nargout=0,
        )
        py_kept, py_alleeg_kept = std_editset(py_study_clust, py_alleeg_dip, notes="KeptCluster", rmclust="off")
        engine.eval(
            "[STUDY, ALLEEG] = std_editset(STUDY, ALLEEG, 'notes', 'KeptCluster', 'rmclust', 'off');", nargout=0
        )
        kept_state = _canonical_state(py_kept, None, raw_alleeg_list=py_alleeg_kept)
        assert kept_state == _matlab_state(engine, tmp_path)
        assert kept_state["non_parent_clusters"] == 1

        py_dropped, py_alleeg_dropped = std_editset(py_kept, py_alleeg_kept, notes="DroppedCluster", rmclust="on")
        engine.eval(
            "[STUDY, ALLEEG] = std_editset(STUDY, ALLEEG, 'notes', 'DroppedCluster', 'rmclust', 'on');", nargout=0
        )
        dropped_state = _canonical_state(py_dropped, None, raw_alleeg_list=py_alleeg_dropped)
        assert dropped_state == _matlab_state(engine, tmp_path)
        assert dropped_state["non_parent_clusters"] == 0

        # 5. Deferred removal: remove 1 then remove 2 out of 3 keeps dataset 3 ('S03')
        py_rem, py_alleeg_rem = pop_study(
            py_dropped, py_alleeg_dropped, commands=[["remove", 1], ["remove", 2]], updatedat="off"
        )
        engine.eval(
            "[STUDY, ALLEEG] = pop_study(STUDY, ALLEEG, 'commands', {{'remove', 1}, {'remove', 2}}, 'updatedat', 'off');",
            nargout=0,
        )
        rem_state = _canonical_state(py_rem, None, raw_alleeg_list=py_alleeg_rem)
        assert rem_state == _matlab_state(engine, tmp_path)
        assert [row["subject"] for row in rem_state["datasetinfo"]] == ["S03"]
    finally:
        engine.eval("clear STUDY ALLEEG;", nargout=0)
