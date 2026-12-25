"""
Test suite for bids_preproc.py
"""

import importlib
import json
import logging
import os
from pathlib import Path
import shutil
import socket
import tempfile
import unittest

import numpy as np
import pytest

from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files
from eegprep.plugins.EEG_BIDS.bids_preproc import _write_events_tsv, bids_preproc
from eegprep.plugins.EEG_BIDS.coords import coords_to_mm
from eegprep.utils.testing import DebuggableTestCase, is_debug
from tests.fixtures import SAMPLE_DATASET_PATH

logger = logging.getLogger(__name__)

curhost = socket.gethostname()

# add your host to this list if you want to run the (very) slow tests
slow_tests_hosts_only = [
    'ck-carbon',
    'MacBook-Pro-10.local',
    'MacBook-Pro-10.lan',
    'sccn-delorme.ucsd.edu',
    'jamming',
    'DESKTOP-TGLFTPM',
]

# add your host to this list if you want to run things in parallel
if curhost in ['ck-carbon', 'MacBook-Pro-10.local', 'MacBook-Pro-10.lan', 'jamming', 'sccn-delorme.ucsd.edu']:
    reservation = '8GB'
else:
    reservation = ''


def test_iclabel_stage_removes_flagged_components_without_dialog(tmp_path, monkeypatch):
    pytest.importorskip("bids")

    def dialog_opened(*args, **kwargs):
        raise AssertionError("pop_subcomp opened a dialog")

    monkeypatch.setattr(importlib.import_module("eegprep.functions.guifunc.questdlg2"), "questdlg2", dialog_opened)
    monkeypatch.setattr(importlib.import_module("eegprep.functions.popfunc.pop_subcomp"), "inputgui", dialog_opened)

    (tmp_path / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}))
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(eeg_dir / "sub-01_task-rest_eeg.set"))
    derivatives = tmp_path / "derivatives" / "eegprep"
    derivatives.mkdir(parents=True)
    stages = tmp_path / "stages"

    bids_preproc(
        str(tmp_path),
        NumJobs=1,
        WithICLabel=True,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        SaveIntermediateStages=True,
        IntermediateDir=str(stages),
    )

    output = derivatives / "sub-01" / "eeg"
    report = json.loads((output / "sub-01_task-rest_desc-report_eeg.json").read_text())
    assert report["Errors"] == []
    assert report["ICLabel"] == {"Applied": True}

    before = pop_loadset(str(stages / "sub-01_task-rest_eeg_stage10_iclabel_py.set"))
    after = pop_loadset(str(output / "sub-01_task-rest_desc-iclabel_eeg.set"))
    n_flagged = np.count_nonzero(before["reject"]["gcompreject"])
    assert n_flagged > 0
    assert after["icaweights"].shape[0] == before["icaweights"].shape[0] - n_flagged


@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
def test_report_names_failed_stage_after_cached_stages(tmp_path):
    pytest.importorskip("bids")
    pytest.importorskip("picard")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    src = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(src))
    deriv = tmp_path / "derivatives" / "eegprep"
    deriv.mkdir(parents=True)
    report_path = deriv / "sub-01" / "eeg" / "sub-01_task-rest_desc-report_eeg.json"
    early = dict(
        SamplingRate=100,
        WithICA=True,
        ICAAlgorithm="picard",
        WithInterp=True,
        NumJobs=1,
        SkipIfPresent=True,
    )

    bids_preproc(str(tmp_path), **early)
    first = json.loads(report_path.read_text(encoding="utf-8"))
    assert first["Errors"] == []

    bids_preproc(str(tmp_path), EpochEvents=[], EpochLimits=(-0.2, 0.5, 1.0), **early)
    second = json.loads(report_path.read_text(encoding="utf-8"))

    assert second["Epoching"]["Applied"] == "Error"
    assert "EpochLimits" in second["Epoching"]["Error"]["Message"]
    assert second["CommonAverageReference"] == {"Applied": "Skipped", "Reason": "Previous stage failed"}
    for stage in ("Import", "ChannelSelection", "Resample", "CleanArtifacts", "ICA"):
        assert second[stage] == first[stage]


@pytest.mark.parametrize(
    ("events", "modalities", "numpy_events", "numpy_modalities", "retained"),
    [
        (["square", "rt"], ["EEG", "EOG"], np.array(["square", "rt"]), np.array(["EEG", "EOG"]), 31),
        ("rt", ["EEG"], np.array("rt"), np.array("EEG"), 30),
    ],
    ids=["arrays", "zero_dimensional_arrays"],
)
def test_numpy_name_options_match_lists(tmp_path, events, modalities, numpy_events, numpy_modalities, retained):
    pytest.importorskip("bids")
    plain = tmp_path / "plain"
    numpy_options = tmp_path / "numpy_options"
    recording = "sub-01/eeg/sub-01_task-rest_eeg.set"
    (plain / recording).parent.mkdir(parents=True)
    (plain / "dataset_description.json").write_text(json.dumps({"Name": "Test", "BIDSVersion": "1.9.0"}))
    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    for channel in eeg["chanlocs"]:
        channel["type"] = "EEG"
    eeg["chanlocs"][-2]["type"] = "EOG"
    eeg["chanlocs"][-1]["type"] = "MISC"
    pop_saveset(eeg, str(plain / recording))
    shutil.copytree(plain, numpy_options)

    def run(folder, events, modalities):
        out = folder / "derivatives" / "eegprep"
        bids_preproc(
            str(folder / recording),
            OutputDir=str(out),
            NumJobs=1,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
            SamplingRate=100,
            EpochLimits=(-0.2, 0.5),
            UseHashes=True,
            EpochEvents=events,
            OnlyModalities=modalities,
        )
        results = out / "sub-01" / "eeg"
        report = json.loads(next(results.glob("*desc-report*.json")).read_text())
        del report["LastUpdated"]
        return report, sorted(path.name for path in results.iterdir())

    report, filenames = run(plain, events, modalities)
    assert report["Errors"] == []
    assert report["Epoching"]["Applied"] is True
    assert report["ChannelSelection"]["Applied"] is True
    assert len(report["ChannelSelection"]["Retain"]) == retained
    assert run(numpy_options, numpy_events, numpy_modalities) == (report, filenames)


@unittest.skipIf(os.getenv('EEGPREP_SKIP_MATLAB') == '1', "MATLAB not available")
class TestBidsPreproc(DebuggableTestCase):
    """Basic test cases for clean_artifacts function."""

    def setUp(self):
        """Set up test fixtures."""
        # root path of all OpenNeuro datasets on this host
        if curhost == 'ck-carbon':
            self.root_path = os.path.expanduser('~/data/OpenNeuro')
        elif curhost in ['MacBook-Pro-10.local', 'MacBook-Pro-10.lan', 'sccn-delorme.ucsd.edu']:
            self.root_path = os.path.abspath(os.path.expanduser('data'))
        elif curhost == 'jamming' or curhost == 'DESKTOP-TGLFTPM':
            self.root_path = os.path.abspath(os.path.expanduser('data'))
        else:
            self.root_path = None
            logger.warning(
                f"Skipping test TestBidsPreproc on unknown test host {curhost}; "
                f"please add support for your hostname to the above list to "
                f"enable this test."
            )

        # list of studies to run end-to-end tests on (set to run first 2 recordings in each)
        self.studies = [
            {
                'studyname': 'ds002680',
                'subjects': ['002'],  # first subject, has 2 sessions
                'runs': [],  # needs to be >= 10 otherwise MATLAB-side filtering by run fails
            },
            {
                'studyname': 'ds003061',
                'subjects': ['001'],  # , '002'],
                'runs': [2],
            },
        ]

    def test_end2end(self):
        """End-to-end test vs MATLAB."""
        from eegprep import bids_preproc, pop_loadset, eeg_checkset_strict_mode
        from eegprep.functions.adminfunc.eeglabcompat import get_eeglab
        from tools.eeg_bids.stage_comparison import generate_comparison_table, save_comparison_report
        from datetime import datetime

        for study in self.studies:
            studyname = study['studyname']
            subjects = study['subjects']
            runs = study['runs']

            abstol = 200

            if self.root_path is None:
                self.skipTest("Skipping test_end2end on unknown host")

            candidates = [studyname, studyname + '-download']
            retain = [d for d in os.listdir(self.root_path) if d in candidates]
            if len(retain) == 0:
                self.skipTest(f"Skipping test_end2end because neither {candidates} exist in {self.root_path}")

            study_path = os.path.join(self.root_path, retain[0])

            timestamp = datetime.now().strftime('%y%m%d_%H%M')
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            stage_dir = os.path.join(project_root, 'temp', f'stage_analysis_{timestamp}')
            os.makedirs(stage_dir, exist_ok=True)
            print(f"Stage comparison directory: {stage_dir}")

            print(f"Running bids_preproc() on {study_path}...")
            ALLEEG_py = bids_preproc(
                study_path,
                ReservePerJob=reservation,
                # just the first few subjects of the main task
                Subjects=subjects,
                Runs=runs,
                # Stage files are written only for stages computed in this call.
                SkipIfPresent=False,
                UseHashes=True,
                MinimizeDiskUsage=False,
                ApplyEvents=True,
                EventColumn='value',  # <- needed for this study to match pop_importbids() in MATLAB
                # channel selection - match MATLAB's default behavior
                OnlyModalities=['EEG'],  # <- filter to EEG channels only, matching MATLAB
                # resample
                SamplingRate=128,
                # reinterpolate
                WithInterp=True,
                # epoch around all events; short limits to reduce disk space
                EpochEvents=[],
                EpochLimits=[-0.2, 0.5],
                EpochBaseline=[-0.2, 0],
                WithICA=True,
                ICAAlgorithm='picard',
                WithICLabel=True,
                SaveIntermediateStages=True,
                IntermediateDir=stage_dir,
                ReturnData=True,
            )

            print(f"Running bids_pipeline() on {study_path}...")
            eeglab = get_eeglab('MATLAB')
            result_paths = eeglab.bids_pipeline(
                study_path,
                [f'sub-{s}' for s in subjects],
                [f'{r}' for r in runs],
                100,
                'SaveIntermediateStages',
                True,
                'IntermediateDir',
                stage_dir,
            )

            with eeg_checkset_strict_mode(False):
                ALLEEG_mat = [pop_loadset(p.item()) for p in result_paths.flatten()]
            for p in result_paths.flatten():
                p = p.item()
                if os.path.exists(p):
                    os.remove(p)

            print("Comparing Python vs MATLAB results...")
            print(f"Python returned: {type(ALLEEG_py)}, length: {len(ALLEEG_py) if ALLEEG_py else 'N/A'}")
            print(f"MATLAB returned: {type(ALLEEG_mat)}, length: {len(ALLEEG_mat)}")
            for k in range(min(len(ALLEEG_py) if ALLEEG_py else 0, len(ALLEEG_mat))):
                EEG_py = ALLEEG_py[k] if ALLEEG_py else None
                EEG_mat = ALLEEG_mat[k]
                if EEG_py is None:
                    print(f"Python EEG #{k} is None!")
                    continue
                print(f"Comparing subject #{k}: {EEG_py['filename']}...")
                print(f"  Python: {EEG_py['data'].shape} (epochs={EEG_py.get('trials', 'N/A')})")
                print(f"  MATLAB: {EEG_mat['data'].shape} (epochs={EEG_mat.get('trials', 'N/A')})")
                if 'epoch' in EEG_py and 'epoch' in EEG_mat:
                    print(f"  Python epochs: {len(EEG_py['epoch'])}, MATLAB epochs: {len(EEG_mat['epoch'])}")
                np.testing.assert_allclose(EEG_py['data'][:, :, :], EEG_mat['data'][:, :, :], rtol=0, atol=abstol)
                print("passed.")

            print("\n" + "=" * 80)
            print("Generating stage-by-stage comparison report...")
            try:
                comparison_table = generate_comparison_table(stage_dir)
                print(comparison_table)
                save_comparison_report(stage_dir, comparison_table, studyname, subjects, runs)
                print(f"Report saved to: {os.path.join(stage_dir, 'comparison_report.md')}")
            except Exception as e:
                print(f"Could not generate comparison report: {e}")
            print("=" * 80 + "\n")

    @unittest.skipIf(
        curhost not in slow_tests_hosts_only,
        f"Slow stress test skipped by default on hosts other than {slow_tests_hosts_only}",
    )
    def test_crashability_slow(self):
        """Test whether bids_preproc chokes on any of the studies in a given
        repository of BIDS-compliant studies (relative to root_path).
        """
        from eegprep import bids_preproc

        if self.root_path is None:
            self.skipTest("Skipping test_crashability_slow on unknown host")

        all_paths = sorted([d for d in os.listdir(self.root_path) if d.endswith('-download')])
        print(f"Found {len(all_paths)} BIDS datasets in {self.root_path}:")
        for p in all_paths:
            print(f" - {p}")

        for p in all_paths:
            bids_preproc(
                os.path.join(self.root_path, p),
                ReservePerJob=reservation,
                subjects=[0, 1],
                sessions=[0, 1],
                runs=[0, 1, 2],
                SkipIfPresent=True,  # <- for quicker re-runs
                # maximal settings enabled to test everything that could go wrong
                # (except ICA/IClabel, which are too slow for a test)
                bidsevent=True,
                SamplingRate=128,
                WithInterp=True,
                EpochEvents=[],
                EpochLimits=[-0.2, 0.5],
                EpochBaseline=[None, 0],
                MinimizeDiskUsage=False,
            )


def test_rerun_report_matches_fresh_run_and_keeps_error_history(tmp_path):
    pytest.importorskip("bids")
    if is_debug():
        pytest.skip("bids_preproc propagates errors under a debugger")

    root = tmp_path / "bids"
    src = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src.parent.mkdir(parents=True)
    (root / "dataset_description.json").write_text('{"Name": "t", "BIDSVersion": "1.9.0"}')
    eeg = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), point=[1, 2305])
    pop_saveset(eeg, str(src))

    common = dict(
        NumJobs=1,
        SkipIfPresent=False,
        WithInterp=False,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        EpochEvents=["square"],
    )
    fail_resample = dict(SamplingRate=-1, EpochLimits=[-0.2, 0.5], CommonAverageReference=True)
    fail_epoching = dict(EpochLimits=[0], CommonAverageReference=False)

    def run(out, settings):
        bids_preproc(str(src), OutputDir=str(out), **common, **settings)
        (report_path,) = out.rglob("*desc-report*_eeg.json")
        return json.loads(report_path.read_text())

    def stages(report):
        return {key: value for key, value in report.items() if key not in ("Errors", "LastUpdated")}

    shared = tmp_path / "shared"
    fresh_a = run(shared, fail_resample)
    fresh_b = run(tmp_path / "fresh_b", fail_epoching)
    rerun_b = run(shared, fail_epoching)
    final = run(shared, fail_resample)

    assert fresh_a["Resample"]["Applied"] == "Error"
    assert fresh_b["Epoching"]["Applied"] == "Error"
    assert stages(rerun_b) == stages(fresh_b)
    assert stages(final) == stages(fresh_a)
    assert final["Errors"] == fresh_a["Errors"] + fresh_b["Errors"] + fresh_a["Errors"]


def test_creates_missing_output_folder(tmp_path):
    pytest.importorskip("bids")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}), encoding="utf-8"
    )
    eeg_dir = tmp_path / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(eeg_dir / "sub-01_task-rest_eeg.set"))

    bids_preproc(
        str(tmp_path),
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    derivatives = tmp_path / "derivatives" / "eegprep"
    desc = json.loads((derivatives / "dataset_description.json").read_text(encoding="utf-8"))
    assert desc["DatasetType"] == "derivative"
    report_path = derivatives / "sub-01" / "eeg" / "sub-01_task-rest_desc-report_eeg.json"
    assert json.loads(report_path.read_text(encoding="utf-8"))["Errors"] == []


def _strict_loads(text):
    def reject(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(text, parse_constant=reject)


@pytest.fixture
def sidecar_recording(tmp_path):
    pytest.importorskip("bids")
    root = tmp_path / "bids"
    src = root / "sub-01/eeg/sub-01_task-rest_eeg.set"
    src.parent.mkdir(parents=True)
    (root / "dataset_description.json").write_text('{"Name":"test","BIDSVersion":"1.9.0"}')
    eeg = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), point=[1, 2305])
    pop_saveset(eeg, str(src))

    common = dict(
        NumJobs=1,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        ReturnData=True,
    )
    return root, src, common


@pytest.mark.parametrize(
    "step, use_hashes",
    [("pop_resample", True), ("eeg_runica", True), ("eeg_runica", False)],
)
def test_sidecar_lists_steps_loaded_from_cache(sidecar_recording, step, use_hashes):
    root, src, common = sidecar_recording
    reused = root / "derivatives" / "reused"
    fresh = root / "derivatives" / "fresh"
    sidecar = src.relative_to(root).with_suffix(".json")
    enabled = dict(SamplingRate=100) if step == "pop_resample" else dict(WithICA=True)
    epoch = dict(EpochEvents=["square"], EpochLimits=[-0.2, 0.5])
    if use_hashes:
        common["UseHashes"] = True
        first, second, last = enabled, {}, enabled | epoch
    else:
        # Leave the final referenced file for the last run so it rewrites the sidecar.
        no_reference = dict(CommonAverageReference=False)
        first, second, last = enabled | no_reference, epoch | no_reference, enabled

    assert bids_preproc(str(src), OutputDir=str(reused), **common, **first) is not None
    assert bids_preproc(str(src), OutputDir=str(reused), **common, **second) is not None
    (reused / sidecar).unlink()
    eeg = bids_preproc(str(src), OutputDir=str(reused), **common, **last)
    assert bids_preproc(str(src), OutputDir=str(fresh), **common, **last) is not None

    if step == "pop_resample":
        assert eeg["srate"] == 100
    else:
        assert eeg["icaweights"].size > 0
    report = max(reused.rglob("*_desc-report*_eeg.json"), key=lambda path: path.stat().st_mtime_ns)
    for steps in (_strict_loads(eeg["etc"]["bids_preproc_steps"]), _strict_loads(report.read_text())):
        assert steps["CleanArtifacts"]["BurstCriterionRefTolerances"] == ["-inf", 5.5]
        assert steps["CleanArtifacts"]["WindowCriterionTolerances"] == ["-inf", 7]
    filters = json.loads((reused / sidecar).read_text())["SoftwareFilters"]
    assert step in filters
    assert filters == json.loads((fresh / sidecar).read_text())["SoftwareFilters"]


class TestWriteEventsTsv(unittest.TestCase):
    """events.tsv onsets use 1-based, possibly fractional, sample latencies."""

    def setUp(self):
        self.EEG = pop_loadset(str(SAMPLE_DATASET_PATH))
        self.tmpdir = tempfile.mkdtemp()
        self.fpath = os.path.join(self.tmpdir, 'events.tsv')

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def _read_rows(self):
        with open(self.fpath) as fp:
            header = fp.readline().rstrip('\n').split('\t')
            rows = [line.rstrip('\n').split('\t') for line in fp]
        return header, rows

    def test_fractional_latencies_written_without_drops(self):
        events, srate = self.EEG['event'], self.EEG['srate']
        # sample data has fractional latencies, which previously raised IndexError
        self.assertNotEqual(events[0]['latency'], int(events[0]['latency']))

        _write_events_tsv(self.EEG, self.fpath)

        header, rows = self._read_rows()
        self.assertEqual(header, ['onset', 'duration', 'trial_type'])
        self.assertEqual(len(rows), len(events))
        for row, e in zip(rows, events):
            self.assertAlmostEqual(float(row[0]), (e['latency'] - 1) / srate, places=12)
            self.assertEqual(float(row[1]), 0.0)
            self.assertEqual(row[2], e['type'])

    def test_first_and_last_sample_onsets(self):
        srate, pnts = self.EEG['srate'], self.EEG['pnts']
        first, last = dict(self.EEG['event'][0]), dict(self.EEG['event'][1])
        first['latency'], last['latency'] = 1.0, float(pnts)
        self.EEG['event'] = [first, last]

        _write_events_tsv(self.EEG, self.fpath)

        _, rows = self._read_rows()
        self.assertEqual(len(rows), 2)
        self.assertEqual(float(rows[0][0]), 0.0)
        self.assertAlmostEqual(float(rows[1][0]), (pnts - 1) / srate, places=12)


@pytest.mark.slow
def test_recleaning_recomputes_ica_and_removes_unused_iclabel(tmp_path):
    pytest.importorskip("bids")
    (tmp_path / "README").write_text("BIDS preprocessing test")
    raw = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    raw.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(raw))

    root = str(tmp_path)
    bids_preproc(root, NumJobs=1, WithICA=True, BurstRejection="on")
    derivatives = tmp_path / "derivatives"
    picard = next(derivatives.rglob("*desc-picard*.set"))
    iclabel = picard.with_name(picard.name.replace("desc-picard", "desc-iclabel"))
    first = pop_loadset(str(picard))
    pop_saveset(first, str(iclabel), savemode="twofiles")
    for path in derivatives.rglob("*desc-cleaned*"):
        path.unlink()

    (result,) = bids_preproc(
        root, NumJobs=1, WithICA=True, BurstCriterion="off", WindowCriterion="off", ReturnData=True
    )
    cleaned = next(derivatives.rglob("*desc-cleaned*.set"))
    final = next(derivatives.rglob("*desc-final*.set"))
    pnts = pop_loadset(str(cleaned))["pnts"]
    assert pnts != first["pnts"]
    assert pnts == pop_loadset(str(picard))["pnts"] == pop_loadset(str(final))["pnts"] == result["pnts"]
    assert not iclabel.exists()
    assert not iclabel.with_suffix(".fdt").exists()


@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
def test_failed_removal_is_a_cleaning_error_and_is_retried(tmp_path):
    pytest.importorskip("bids")
    (tmp_path / "README").write_text("BIDS preprocessing test")
    raw = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    raw.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(raw))
    deriv = tmp_path / "derivatives" / "eegprep" / "sub-01" / "eeg"
    deriv.mkdir(parents=True)
    iclabel = deriv / "sub-01_task-rest_desc-iclabel_eeg.set"
    pop_saveset(pop_loadset(str(raw)), str(iclabel), savemode="twofiles")
    fdt = iclabel.with_suffix(".fdt")
    old_samples = fdt.read_bytes()
    opts = dict(NumJobs=1, SamplingRate=100, BurstCriterion="off", WindowCriterion="off")

    # A folder in place of the .fdt makes its removal fail on every platform.
    fdt.unlink()
    fdt.mkdir()
    bids_preproc(str(tmp_path), **opts)
    report = json.loads((deriv / "sub-01_task-rest_desc-report_eeg.json").read_text(encoding="utf-8"))
    assert not iclabel.exists()
    assert not list(deriv.glob("*desc-cleaned*"))
    assert report["CleanArtifacts"]["Applied"] == "Error"
    assert report["CommonAverageReference"] == {"Applied": "Skipped", "Reason": "Previous stage failed"}

    fdt.rmdir()
    fdt.write_bytes(old_samples)
    bids_preproc(str(tmp_path), **opts)
    report = json.loads((deriv / "sub-01_task-rest_desc-report_eeg.json").read_text(encoding="utf-8"))
    assert not fdt.exists()
    assert list(deriv.glob("*desc-cleaned*.set"))
    assert report["CleanArtifacts"]["Applied"] is True
    assert report["CommonAverageReference"] == {"Applied": True}


@pytest.fixture
def bids_recording(tmp_path):
    pytest.importorskip("bids")
    ds = tmp_path / "ds"
    eeg_dir = ds / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (ds / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}), encoding="utf-8")
    (ds / "README").write_text("Test dataset", encoding="utf-8")
    recording = eeg_dir / "sub-01_task-rest_eeg.set"
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(recording))
    return ds, recording


@pytest.mark.parametrize("cwd", ["sub-01/eeg", "sub-01", "."])
def test_single_recording_given_by_relative_path(bids_recording, monkeypatch, cwd):
    ds, recording = bids_recording
    monkeypatch.chdir(ds / cwd)
    bids_preproc(
        os.path.relpath(recording),
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    output = ds / "derivatives" / "eegprep" / "sub-01" / "eeg"
    assert (output / "sub-01_task-rest_desc-final_eeg.set").is_file()
    report = output / "sub-01_task-rest_desc-report_eeg.json"
    assert json.loads(report.read_text(encoding="utf-8"))["Errors"] == []
    assert not (ds / "sub-01" / "derivatives").exists()
    assert not (ds / "sub-01" / "eeg" / "derivatives").exists()


@pytest.mark.parametrize("outputdir", ["..", "derivatives/..", "{root}"])
@pytest.mark.parametrize("single_file", [False, True])
def test_rejects_output_at_dataset_root(bids_recording, monkeypatch, outputdir, single_file):
    ds, recording = bids_recording
    cwd = ds / "work"
    cwd.mkdir()
    monkeypatch.chdir(cwd)
    before = {p: p.read_bytes() for p in ds.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="bids_preproc.*OutputDir") as exc:
        bids_preproc(
            str(recording if single_file else ds),
            OutputDir=outputdir,
            NumJobs=1,
            FinalDesc="",
            SkipIfPresent=False,
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )

    assert str(ds) in str(exc.value)
    assert {p: p.read_bytes() for p in ds.rglob("*") if p.is_file()} == before


@pytest.mark.parametrize(("outputdir", "reportdir"), [("eegprep", None), ("derivatives/eegprep", "reports")])
def test_relative_outputdir_under_dataset_root(tmp_path, monkeypatch, bids_recording, outputdir, reportdir):
    ds, recording = bids_recording
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    monkeypatch.chdir(cwd)

    bids_preproc(
        str(ds),
        NumJobs=1,
        OutputDir=outputdir,
        ReportDir=reportdir,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    assert list(cwd.iterdir()) == []
    derivatives = ds / "derivatives" / "eegprep"
    assert (derivatives / "dataset_description.json").is_file()
    assert (derivatives / "README").is_file()
    output_eeg = derivatives / "sub-01" / "eeg"
    assert (output_eeg / "sub-01_task-rest_desc-final_eeg.set").is_file()
    report_dir = derivatives / reportdir if reportdir else output_eeg
    report = report_dir / "sub-01_task-rest_desc-report_eeg.json"
    assert json.loads(report.read_text(encoding="utf-8"))["Errors"] == []
    assert not (recording.parent / "derivatives").exists()


@pytest.mark.parametrize("given", ["folder", "recording"])
def test_report_relpath_is_relative_to_dataset_root(bids_recording, given):
    ds, recording = bids_recording
    bids_preproc(
        str(ds if given == "folder" else recording),
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    report = ds / "derivatives" / "eegprep" / "sub-01" / "eeg" / "sub-01_task-rest_desc-report_eeg.json"
    input_file = json.loads(report.read_text(encoding="utf-8"))["Import"]["InputFile"]
    assert input_file["Relpath"] == "sub-01/eeg/sub-01_task-rest_eeg.set"


def test_use_hashes_ignores_report_and_stage_file_options(tmp_path):
    pytest.importorskip("bids")
    recording = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    recording.parent.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text('{"Name": "Test", "BIDSVersion": "1.9.0"}')
    shutil.copy(SAMPLE_DATASET_PATH.parent / "eeglab_data_hdf5.set", recording)
    out = tmp_path / "derivatives" / "eegprep"

    def recordings(**options):
        bids_preproc(
            str(recording),
            OutputDir=str(out),
            NumJobs=1,
            UseHashes=True,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
            **options,
        )
        return sorted(p.name for p in (out / "sub-01" / "eeg").iterdir() if p.suffix == ".set")

    plain = recordings()
    assert len(plain) == 2  # desc-cleaned and desc-final
    assert recordings(ReportDir="reports") == plain
    assert recordings(WithReport=False) == plain
    assert recordings(SaveIntermediateStages=True, IntermediateDir=str(tmp_path / "stages")) == plain
    # MaxMem and availableRAM_GB set the number of ASR blocks, which changes the cleaned data.
    assert len(recordings(MaxMem=128)) == 4
    assert len(recordings(availableRAM_GB=1.0)) == 6


class TestCoordsToMm(unittest.TestCase):
    """Regression tests that coords_to_mm never mutates the caller's array."""

    def test_does_not_mutate_input(self):
        for unit, factor in (('mm', 1.0), ('cm', 10.0), ('m', 1000.0)):
            with self.subTest(unit=unit):
                coords = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
                original = coords.copy()

                out = coords_to_mm(coords, unit)

                # Caller's array is unchanged and the result is a distinct array.
                self.assertTrue(np.array_equal(original, coords))
                self.assertIsNot(out, coords)
                np.testing.assert_array_equal(out, original * factor)


def _dataset_with_cleaned_file(tmp_path, second_format=False):
    pytest.importorskip("bids")
    root = tmp_path / "ds"
    (root / "sub-01" / "eeg").mkdir(parents=True)
    (root / "README").write_text("Sample EEG recording")
    EEG = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60])
    recording = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    pop_saveset(EEG, str(recording))
    if second_format:
        stem = recording.stem
        np.array([[1, 2], [3, 4]], dtype=np.int16).tofile(recording.with_suffix(".dat"))
        recording.with_suffix(".vmrk").write_text(
            f"Brain Vision Data Exchange Marker File, Version 1.0\n\n[Common Infos]\nDataFile={stem}.dat\n",
            encoding="utf-8",
        )
        recording.with_suffix(".vhdr").write_text(
            "Brain Vision Data Exchange Header File Version 1.0\n"
            f"\n[Common Infos]\nDataFile={stem}.dat\nMarkerFile={stem}.vmrk\n"
            "DataFormat=BINARY\nDataType=TIMEDOMAIN\nDataOrientation=VECTORIZED\n"
            "NumberOfChannels=2\nDataPoints=2\nSamplingInterval=4000\n"
            "\n[Binary Infos]\nBinaryFormat=INT_16\n"
            "\n[Channel Infos]\nCh1=Cz,,1,uV\nCh2=Pz,,1,uV\n",
            encoding="utf-8",
        )

    bids_preproc(str(root), NumJobs=1)
    (cleaned,) = (root / "derivatives").rglob("*desc-cleaned*.set")
    for final in (root / "derivatives").rglob("*desc-final*.set"):
        final.unlink()
    return root, cleaned


@pytest.mark.parametrize("second_format", [False, True])
def test_truncated_cleaned_file_is_recomputed(tmp_path, second_format):
    root, cleaned = _dataset_with_cleaned_file(tmp_path, second_format=second_format)
    intact = cleaned.read_bytes()
    cleaned.write_bytes(intact[: len(intact) // 2])

    (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)

    assert result is not None
    assert pop_loadset(str(cleaned))["data"].shape[0] > 0
    assert list((root / "derivatives").rglob("*desc-final*.set"))


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize("second_format", [False, True])
@pytest.mark.parametrize(("suffix", "halve_set"), [(".set", False), (".fdt", False), (".fdt", True)])
def test_cleaned_file_without_read_access_is_kept(tmp_path, suffix, halve_set, second_format):
    root, cleaned = _dataset_with_cleaned_file(tmp_path, second_format=second_format)
    protected = cleaned.with_suffix(suffix)
    if halve_set:
        cleaned.write_bytes(cleaned.read_bytes()[: cleaned.stat().st_size // 2])
    contents = {path: path.read_bytes() for path in (cleaned, cleaned.with_suffix(".fdt"))}
    protected.chmod(0)

    (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)

    assert result is None
    assert protected.stat().st_mode & 0o777 == 0
    protected.chmod(0o600)
    assert {path: path.read_bytes() for path in contents} == contents


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize("second_format", [False, True])
def test_unused_fdt_without_read_access_does_not_block_the_cleaned_file(tmp_path, second_format):
    root, cleaned = _dataset_with_cleaned_file(tmp_path, second_format=second_format)
    pop_saveset(pop_loadset(str(cleaned)), str(cleaned), savemode="onefile")
    unused = cleaned.with_suffix(".fdt")
    unused.chmod(0)

    (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)

    assert result is not None
    assert unused.stat().st_mode & 0o777 == 0


def _strict_json(path):
    def reject(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def _prepare_bids_dataset(root):
    (root / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}), encoding="utf-8")
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(eeg_dir / "sub-01_task-rest_eeg.set"))
    output = root / "derivatives" / "eegprep"
    output.mkdir(parents=True)
    return output / "sub-01" / "eeg"


def test_numpy_options_write_same_json_as_plain_values(tmp_path):
    pytest.importorskip("bids")
    plain = tmp_path / "plain"
    numpy_options = tmp_path / "numpy"
    recording = "sub-01/eeg/sub-01_task-rest_eeg.set"
    (plain / recording).parent.mkdir(parents=True)
    (plain / "dataset_description.json").write_text(json.dumps({"Name": "Test", "BIDSVersion": "1.9.0"}))
    eeg = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), point=[1, 2305])
    pop_saveset(eeg, str(plain / recording))
    shutil.copytree(plain, numpy_options)

    def run(folder, **options):
        out = folder / "derivatives" / "eegprep"
        bids_preproc(
            str(folder / recording),
            OutputDir=str(out),
            NumJobs=1,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
            **options,
        )
        results = out / "sub-01" / "eeg"
        report = json.loads((results / "sub-01_task-rest_desc-report_eeg.json").read_text())
        assert report["Errors"] == []
        del report["LastUpdated"]
        return (results / "sub-01_task-rest_eeg.json").read_text(), report

    expected = run(
        plain,
        SamplingRate=100,
        NumSamples=50,
        ChannelCriterionMaxBadTime=0.5,
        WindowCriterionTolerances=(-np.inf, 7.0),
        BurstCriterionRefTolerances=(-np.inf, 5.5),
    )
    actual = run(
        numpy_options,
        SamplingRate=np.int64(100),
        NumSamples=np.int32(50),
        ChannelCriterionMaxBadTime=np.float32(0.5),
        WindowCriterionTolerances=np.array([-np.inf, 7.0]),
        BurstCriterionRefTolerances=np.array([-np.inf, 5.5]),
    )
    assert actual == expected


def test_report_strict_json_default_cleaning(tmp_path):
    pytest.importorskip("bids")
    output = _prepare_bids_dataset(tmp_path)

    bids_preproc(str(tmp_path), NumJobs=1)

    report = _strict_json(output / "sub-01_task-rest_desc-report_eeg.json")
    sidecar = _strict_json(output / "sub-01_task-rest_eeg.json")
    assert report["Errors"] == []
    cleaning = report["CleanArtifacts"]
    filters = sidecar["SoftwareFilters"]["clean_artifacts"]
    assert cleaning["BurstCriterionRefTolerances"] == filters["BurstCriterionRefTolerances"] == ["-inf", 5.5]
    assert cleaning["WindowCriterionTolerances"] == filters["WindowCriterionTolerances"] == ["-inf", 7]


def test_report_strict_json_after_epoching_error(tmp_path):
    pytest.importorskip("bids")
    output = _prepare_bids_dataset(tmp_path)

    bids_preproc(
        str(tmp_path),
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        EpochEvents=["square"],
        EpochLimits=(-1, 2, 3),
    )

    assert not (output / "sub-01_task-rest_eeg.json").exists()
    report = _strict_json(output / "sub-01_task-rest_desc-report_eeg.json")
    assert report["Epoching"]["Applied"] == "Error"
    assert len(report["Errors"]) == 1
    assert report["CleanArtifacts"]["BurstCriterionRefTolerances"] == ["-inf", 5.5]
    assert report["CleanArtifacts"]["WindowCriterionTolerances"] == ["-inf", 7]


_PAIRED_HDF5_SET = SAMPLE_DATASET_PATH.parent / "eeglab_data_hdf5.set"
_PAIRED_STIM_EDF = Path(__file__).resolve().parent / "fixtures" / "edf" / "test_edf_stim_channel.edf"


@pytest.fixture
def paired_format_bids(tmp_path):
    pytest.importorskip("bids")
    root = tmp_path / "bids"
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    (root / "dataset_description.json").write_text(
        json.dumps({"Name": "paired", "BIDSVersion": "1.9.0"}),
        encoding="utf-8",
    )
    set_path = eeg_dir / "sub-01_task-rest_eeg.set"
    edf_path = eeg_dir / "sub-01_task-rest_eeg.edf"
    shutil.copyfile(_PAIRED_HDF5_SET, set_path)
    shutil.copyfile(_PAIRED_STIM_EDF, edf_path)
    options = dict(
        FlatlineCriterion="off",
        Highpass="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        CommonAverageReference=True,
        NumJobs=1,
        ReturnData=True,
    )
    return root, set_path, edf_path, options


def _age_derivative_sets(derivatives_root: Path) -> dict[Path, int]:
    files = sorted(path for path in derivatives_root.rglob("*") if path.is_file() and path.suffix in {".set", ".fdt"})
    assert files
    mtimes: dict[Path, int] = {}
    for path in files:
        shifted = path.stat().st_mtime_ns - 1_000_000_000
        os.utime(path, ns=(shifted, shifted))
        mtimes[path] = path.stat().st_mtime_ns
    return mtimes


@pytest.mark.parametrize("set_first", [True, False])
def test_paired_formats_single_file_recomputes_other_format(paired_format_bids, caplog, set_first):
    _root, set_path, edf_path, options = paired_format_bids
    shapes = {set_path: (32, 30504), edf_path: (19, 1228)}
    first, second = (set_path, edf_path) if set_first else (edf_path, set_path)

    first_eeg = bids_preproc(str(first), **options)
    assert first_eeg["data"].shape == shapes[first]

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="eegprep.plugins.EEG_BIDS.bids_preproc"):
        second_eeg = bids_preproc(str(second), **options)

    assert second_eeg["data"].shape == shapes[second]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(f"is not recorded as created from {second.name}" in msg and first.name in msg for msg in warnings), (
        warnings
    )


def test_paired_formats_does_not_reuse_other_format_cleaned_stage(paired_format_bids, caplog):
    root, set_path, edf_path, options = paired_format_bids
    first_eeg = bids_preproc(str(set_path), **options)
    assert first_eeg["data"].shape == (32, 30504)

    final_files = list((root / "derivatives").rglob("*desc-final*"))
    assert final_files
    for path in final_files:
        path.unlink()
    assert list((root / "derivatives").rglob("*desc-cleaned*.set"))

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="eegprep.plugins.EEG_BIDS.bids_preproc"):
        second_eeg = bids_preproc(str(edf_path), **options)

    assert second_eeg["data"].shape == (19, 1228)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(set_path.name in msg and edf_path.name in msg for msg in warnings), warnings


def test_paired_formats_folder_processes_first_listed_format_once(paired_format_bids, caplog):
    root, set_path, edf_path, options = paired_format_bids
    shapes = {str(set_path): (32, 30504), str(edf_path): (19, 1228)}
    listed = bids_list_eeg_files(str(root))
    assert len(listed) == 2

    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="eegprep.plugins.EEG_BIDS.bids_preproc"):
        results = bids_preproc(str(root), **options)

    assert len(results) == 1
    assert results[0]["data"].shape == shapes[listed[0]]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(set_path.name in msg and edf_path.name in msg for msg in warnings), warnings


def test_paired_formats_folder_broken_link_does_not_replace_existing_format(paired_format_bids):
    root, set_path, edf_path, options = paired_format_bids
    edf_path.unlink()
    edf_path.symlink_to(root / "missing.edf")

    results = bids_preproc(str(root), **options)

    shapes = [item["data"].shape for item in results if item is not None]
    assert shapes == [(32, 30504)]
    assert None in results
    assert set_path.is_file()


def test_single_format_repeat_keeps_mtimes_and_omits_source_field(paired_format_bids, caplog):
    root, set_path, edf_path, options = paired_format_bids
    set_path.unlink()

    first = bids_preproc(str(edf_path), **options)
    assert first["data"].shape == (19, 1228)

    derivatives = root / "derivatives"
    for saved_set in derivatives.rglob("*.set"):
        loaded = pop_loadset(str(saved_set))
        assert "eegprep_source" not in loaded["etc"]

    mtimes_before = _age_derivative_sets(derivatives)
    second = bids_preproc(str(edf_path), **options)
    assert second["data"].shape == (19, 1228)
    assert {path: path.stat().st_mtime_ns for path in mtimes_before} == mtimes_before

    shutil.copyfile(_PAIRED_HDF5_SET, set_path)
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="eegprep.plugins.EEG_BIDS.bids_preproc"):
        third = bids_preproc(str(edf_path), **options)
    assert third["data"].shape == (19, 1228)
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        f"is not recorded as created from {edf_path.name}" in msg and set_path.name in msg for msg in warnings
    ), warnings


def test_paired_formats_repeat_same_file_keeps_mtimes(paired_format_bids):
    root, _set_path, edf_path, options = paired_format_bids

    first = bids_preproc(str(edf_path), **options)
    assert first["data"].shape == (19, 1228)

    mtimes_before = _age_derivative_sets(root / "derivatives")
    second = bids_preproc(str(edf_path), **options)
    assert second["data"].shape == (19, 1228)
    assert {path: path.stat().st_mtime_ns for path in mtimes_before} == mtimes_before


@pytest.mark.slow
def test_paired_formats_repeat_with_ica_reuses_ica_file(paired_format_bids):
    root, set_path, _edf_path, options = paired_format_bids
    shortened = pop_select(pop_loadset(str(set_path)), point=[1, 2305])
    pop_saveset(shortened, str(set_path))

    first = bids_preproc(str(set_path), **options, WithICA=True)
    assert first["data"].shape == (32, 2305)
    assert first["icaweights"].size > 0

    derivatives = root / "derivatives"
    mtimes_before = _age_derivative_sets(derivatives)
    ica_files = [path for path in mtimes_before if "desc-picard" in path.name]
    assert ica_files

    second = bids_preproc(str(set_path), **options, WithICA=True)
    assert second["data"].shape == (32, 2305)
    assert {path: path.stat().st_mtime_ns for path in mtimes_before} == mtimes_before

    for path in derivatives.rglob("*desc-final*"):
        path.unlink()
    third = bids_preproc(str(set_path), **options, WithICA=True)
    assert third["data"].shape == (32, 2305)
    assert {path: path.stat().st_mtime_ns for path in ica_files} == {path: mtimes_before[path] for path in ica_files}


def test_paired_formats_rebuilds_truncated_derivatives(paired_format_bids):
    root, set_path, _edf_path, options = paired_format_bids

    first = bids_preproc(str(set_path), **options)
    assert first["data"].shape == (32, 30504)
    derivatives = root / "derivatives"
    (cleaned,) = derivatives.rglob("*desc-cleaned*.set")
    for final in derivatives.rglob("*desc-final*.set"):
        final.unlink()
    cleaned.write_bytes(cleaned.read_bytes()[: cleaned.stat().st_size // 2])

    rebuilt = bids_preproc(str(set_path), **options)
    assert rebuilt is not None
    assert rebuilt["data"].shape == (32, 30504)

    bids_preproc(str(root), **{**options, "ReturnData": False})
    (final,) = derivatives.rglob("*desc-final*.set")
    final.write_bytes(final.read_bytes()[: final.stat().st_size // 2])

    assert bids_preproc(str(root), **{**options, "ReturnData": False}) is None
    assert pop_loadset(str(final))["data"].shape == (19, 1228)


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize(("suffix", "halve_set"), [(".set", False), (".fdt", True)])
def test_paired_formats_folder_unreadable_derivative_does_not_stop_run(paired_format_bids, suffix, halve_set):
    root, _set_path, edf_path, options = paired_format_bids
    sub2_dir = root / "sub-02" / "eeg"
    sub2_dir.mkdir(parents=True)
    shutil.copyfile(edf_path, sub2_dir / "sub-02_task-rest_eeg.edf")

    initial = bids_preproc(str(root), **options)
    assert [eeg["data"].shape for eeg in initial] == [(19, 1228), (19, 1228)]

    (cleaned,) = (root / "derivatives").rglob("sub-01*desc-cleaned*.set")
    pop_saveset(pop_loadset(str(cleaned)), str(cleaned), savemode="twofiles")
    protected = cleaned.with_suffix(suffix)
    if halve_set:
        cleaned.write_bytes(cleaned.read_bytes()[: cleaned.stat().st_size // 2])
    contents = {path: path.read_bytes() for path in (cleaned, cleaned.with_suffix(".fdt"))}
    protected.chmod(0)
    try:
        results = bids_preproc(str(root), **options)
        assert results[0] is None
        assert results[1] is not None
        assert results[1]["data"].shape == (19, 1228)
        assert protected.stat().st_mode & 0o777 == 0
    finally:
        protected.chmod(0o600)
    assert {path: path.read_bytes() for path in contents} == contents


@pytest.mark.parametrize("use_folder", [False, True])
def test_single_format_truncated_final_raises_and_keeps_report(paired_format_bids, use_folder):
    root, set_path, edf_path, options = paired_format_bids
    edf_path.unlink()

    first = bids_preproc(str(set_path), **options)
    assert first["data"].shape == (32, 30504)

    derivatives = root / "derivatives"
    (final,) = derivatives.rglob("*desc-final*.set")
    (report,) = derivatives.rglob("*desc-report*.json")
    report_before = report.read_bytes()
    truncated = final.read_bytes()[: final.stat().st_size // 2]
    final.write_bytes(truncated)

    target = root if use_folder else set_path
    with pytest.raises(ValueError):
        bids_preproc(str(target), **options)

    assert report.read_bytes() == report_before
    assert final.read_bytes() == truncated

    final.unlink()
    rebuilt = bids_preproc(str(target), **options)
    eeg = rebuilt[0] if use_folder else rebuilt
    assert eeg["data"].shape == (32, 30504)
    report_after = json.loads(report.read_text(encoding="utf-8"))
    assert report_after["Errors"] == []
    assert report_after["Import"]["InputFile"]["Filename"] == set_path.name


if __name__ == '__main__':
    unittest.main()
