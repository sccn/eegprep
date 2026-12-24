"""
Test suite for bids_preproc.py
"""

import json
import logging
import os
import shutil
import socket
import tempfile
import unittest

import numpy as np
import pytest

from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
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
                # reuse results for for quicker re-runs
                SkipIfPresent=True,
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


def _copy_sample_recording(root):
    pytest.importorskip("bids")
    (root / "README").write_text("BIDS preprocessing test")
    raw = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    raw.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(raw))


def _epoch_sample(root, limits, reference=True, **options):
    (eeg,) = bids_preproc(
        str(root),
        NumJobs=1,
        EpochLimits=limits,
        BurstCriterion="off",
        WindowCriterion="off",
        CommonAverageReference=reference,
        ReturnData=True,
        **{"EpochEvents": [], **options},
    )
    return eeg


def _stored_bytes(set_file):
    return [path.read_bytes() for path in (set_file, set_file.with_suffix(".fdt"))]


@pytest.mark.slow
def test_shorter_epochs_rebuild_final_after_reference_off(tmp_path):
    _copy_sample_recording(tmp_path)

    def run(limits, reference=True, reuse=True):
        return _epoch_sample(tmp_path, limits, reference, SkipIfPresent=reuse)

    assert run((-0.2, 0.5))["pnts"] == 90
    derivatives = tmp_path / "derivatives"
    cleaned = next(derivatives.rglob("*desc-cleaned*.set"))
    epoch = next(derivatives.rglob("*desc-epoch*.set"))
    final = next(derivatives.rglob("*desc-final*.set"))
    cleaned_mtime = cleaned.stat().st_mtime_ns
    epoch.unlink()
    epoch.with_suffix(".fdt").unlink()

    short = (-0.1, 0.2)
    run(short, reference=False)
    leftover = [path.name for path in (final, final.with_suffix(".fdt")) if path.exists()]

    resumed = run(short)
    assert cleaned.stat().st_mtime_ns == cleaned_mtime
    fresh = run(short, reuse=False)
    assert resumed["data"].shape == fresh["data"].shape == (30, 39, 154)
    np.testing.assert_array_equal(resumed["data"], fresh["data"])
    assert not leftover


def _dataset_without_epoch_file(root):
    _copy_sample_recording(root)
    _epoch_sample(root, (-0.2, 0.5))
    (epoch,) = (root / "derivatives").rglob("*desc-epoch*.set")
    epoch.unlink()
    epoch.with_suffix(".fdt").unlink()
    (final,) = (root / "derivatives").rglob("*desc-final*.set")
    return epoch, final


def _epoching_report(root):
    (report,) = (root / "derivatives").rglob("*desc-report*.json")
    return json.loads(report.read_text())["Epoching"]


@pytest.mark.slow
def test_failed_epoching_keeps_previous_final(tmp_path):
    epoch, final = _dataset_without_epoch_file(tmp_path)
    before = _stored_bytes(final)

    assert _epoch_sample(tmp_path, (-0.1, 0.2), reference=False, EpochBaseline=(-0.15, 0)) is None

    assert "Bad time range" in _epoching_report(tmp_path)["Error"]["Message"]
    assert not epoch.exists()
    assert _stored_bytes(final) == before


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize("suffix", [".set", ".fdt"])
def test_epoching_keeps_final_without_read_access(tmp_path, suffix):
    epoch, final = _dataset_without_epoch_file(tmp_path)
    before = _stored_bytes(final)
    protected = final.with_suffix(suffix)
    protected.chmod(0)

    assert _epoch_sample(tmp_path, (-0.1, 0.2), reference=False) is None

    assert protected.stat().st_mode & 0o777 == 0
    protected.chmod(0o600)
    assert protected.name in _epoching_report(tmp_path)["Error"]["Message"]
    assert not epoch.exists()
    assert _stored_bytes(final) == before


@pytest.mark.slow
def test_epoching_keeps_earlier_stage_named_final(tmp_path):
    _copy_sample_recording(tmp_path)
    stages = ("desc-final", "desc-picard", "desc-iclabel", "desc-epoch")
    _epoch_sample(tmp_path, (-0.1, 0.2), reference=False, EpochEvents=None, StageNames=stages)
    cleaned = next((tmp_path / "derivatives").rglob("*desc-final*.set"))
    before = _stored_bytes(cleaned)
    assert _epoch_sample(tmp_path, (-0.1, 0.2), reference=False, StageNames=stages)["data"].shape == (30, 39, 154)
    assert _stored_bytes(cleaned) == before


@pytest.mark.slow
def test_epoching_without_fitting_window_removes_previous_final(tmp_path):
    _, final = _dataset_without_epoch_file(tmp_path)

    _epoch_sample(tmp_path, (-1000, 1000), reference=False)

    assert not final.exists()
    assert not final.with_suffix(".fdt").exists()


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


if __name__ == '__main__':
    unittest.main()
