"""
Test suite for bids_preproc.py
"""

import contextlib
import importlib
import json
import logging
import os
import shutil
import socket
import subprocess
import tempfile
import unittest

import h5py
import numpy as np
import pytest
from scipy.io import loadmat, savemat

import eegprep
from eegprep.functions.popfunc.eeg_runica import eeg_runica
from eegprep.functions.popfunc.pop_load_frombids import pop_load_frombids
from eegprep.functions.popfunc.pop_loadset import pop_loadset
from eegprep.functions.popfunc.pop_saveset import pop_saveset
from eegprep.functions.popfunc.pop_select import pop_select
from eegprep.functions.popfunc.pop_subcomp import pop_subcomp
from eegprep.plugins.EEG_BIDS.bids import metadata_for_bids_file
from eegprep.plugins.EEG_BIDS.bids_list_eeg_files import bids_list_eeg_files
from eegprep.plugins.EEG_BIDS.bids_preproc import _stage_file_complete, _write_events_tsv, bids_preproc
from eegprep.plugins.EEG_BIDS.coords import coords_to_mm
from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import iclabel
from eegprep.utils.testing import DebuggableTestCase, is_debug
from tests.fixtures import SAMPLE_DATASET_PATH, dataset_open_in_another_process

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


def test_stage_file_complete(tmp_path):
    stage = tmp_path / "stage.set"
    assert not _stage_file_complete(str(stage))

    eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    pop_saveset(eeg, str(stage), savemode="twofiles")
    assert _stage_file_complete(str(stage))
    stage.with_suffix(".fdt").unlink()
    assert not _stage_file_complete(str(stage))

    pop_saveset(eeg, str(stage), savemode="onefile")
    assert _stage_file_complete(str(stage))
    with stage.open("r+b") as stream:
        stream.truncate(stage.stat().st_size // 2)
    assert not _stage_file_complete(str(stage))
    with stage.open("r+b") as stream:
        stream.truncate(127)
    assert not _stage_file_complete(str(stage))


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize("suffix", [".set", ".fdt"])
def test_truncated_stage_preserves_protected_files(tmp_path, suffix):
    stage = tmp_path / "stage.set"
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(stage), savemode="twofiles")
    with stage.open("r+b") as stream:
        stream.truncate(100)
    protected = stage.with_suffix(suffix)
    protected.chmod(0)
    try:
        if os.access(protected, os.R_OK):
            pytest.skip("Process can still read protected files")
        with pytest.raises(PermissionError):
            _stage_file_complete(str(stage))
    finally:
        protected.chmod(0o600)


def _run_ica(root, common_average_reference):
    pytest.importorskip("bids")
    (root / "README").write_text("Sample EEG recording")
    raw = root / "sub-01/eeg/sub-01_task-rest_eeg.set"
    raw.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(raw))
    options = dict(
        NumJobs=1,
        WithICA=True,
        WithICLabel=False,
        CommonAverageReference=common_average_reference,
        BurstCriterion="off",
        WindowCriterion="off",
        ReturnData=True,
    )
    (eeg,) = bids_preproc(str(root), Subjects="01", **options)
    assert eeg is not None
    ica = next((root / "derivatives").rglob("*desc-picard*.set"))
    return ica, options


@pytest.mark.slow
@pytest.mark.parametrize("car", [True, False])
def test_rerun_restores_missing_ica_samples(tmp_path, car):
    ica, options = _run_ica(tmp_path, car)
    if car:
        final = next(ica.parent.glob("*desc-final*.set"))
        final_time = final.stat().st_mtime_ns
    samples = ica.with_suffix(".fdt")
    samples.unlink()

    (eeg,) = bids_preproc(str(tmp_path), **options)

    assert eeg is not None
    assert samples.is_file()
    assert pop_loadset(str(ica))["icaweights"].shape == (30, 30)
    if car:
        assert final.stat().st_mtime_ns > final_time


@pytest.mark.slow
def test_rerun_restores_ica_and_final_without_recleaning(tmp_path):
    ica, options = _run_ica(tmp_path, True)
    cleaned = next(ica.parent.glob("*desc-cleaned*.set"))
    cleaned_time = cleaned.stat().st_mtime_ns
    final = next(ica.parent.glob("*desc-final*.set"))
    final.unlink()
    final.with_suffix(".fdt").unlink()
    samples = ica.with_suffix(".fdt")
    samples.unlink()

    (eeg,) = bids_preproc(str(tmp_path), **options)

    assert eeg is not None
    assert samples.is_file()
    assert pop_loadset(str(ica))["icaweights"].shape == (30, 30)
    assert final.is_file()
    assert final.with_suffix(".fdt").is_file()
    assert cleaned.stat().st_mtime_ns == cleaned_time


@pytest.mark.slow
def test_rerun_reuses_ica_with_embedded_samples(tmp_path):
    ica, options = _run_ica(tmp_path, False)
    pop_saveset(pop_loadset(str(ica)), str(ica), savemode="onefile")
    samples = ica.with_suffix(".fdt")
    samples.unlink(missing_ok=True)
    ica_time = ica.stat().st_mtime_ns

    (eeg,) = bids_preproc(str(tmp_path), **options)

    assert not samples.exists()
    assert ica.stat().st_mtime_ns == ica_time
    assert eeg["icaweights"].shape == (30, 30)


@pytest.mark.slow
def test_rerun_preserves_embedded_ica_with_stale_datfile(tmp_path):
    ica, options = _run_ica(tmp_path, False)
    # EEGLAB can retain datfile when resaving the same dataset with embedded samples.
    header = {k: v for k, v in loadmat(ica).items() if not k.startswith("__")}
    header["data"] = pop_loadset(str(ica))["data"]
    savemat(ica, header)
    samples = ica.with_suffix(".fdt")
    samples.unlink()
    original = ica.read_bytes()

    (eeg,) = bids_preproc(str(tmp_path), **options)

    assert not samples.exists()
    assert ica.read_bytes() == original
    np.testing.assert_array_equal(eeg["data"], header["data"])


@pytest.mark.slow
@pytest.mark.parametrize("short_header", [False, True])
def test_rerun_rebuilds_truncated_cleaned_file_with_intact_final(tmp_path, short_header):
    if short_header:
        second = tmp_path / "sub-02/eeg/sub-02_task-rest_eeg.set"
        second.parent.mkdir(parents=True)
        pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(second))
    ica, options = _run_ica(tmp_path, True)
    cleaned = next(ica.parent.glob("*desc-cleaned*.set"))
    with cleaned.open("r+b") as stream:
        stream.truncate(100 if short_header else cleaned.stat().st_size // 2)

    results = bids_preproc(str(tmp_path), **options)

    assert len(results) == (2 if short_header else 1)
    assert all(eeg is not None for eeg in results)
    assert pop_loadset(str(cleaned))["data"].shape == results[0]["data"].shape
    if short_header:
        assert next((tmp_path / "derivatives").rglob("sub-02*desc-final*.set")).is_file()


@pytest.mark.slow
def test_rerun_restores_missing_iclabel_samples(tmp_path):
    pytest.importorskip("bids")
    (tmp_path / "README").write_text("Sample EEG recording")
    raw = tmp_path / "sub-01/eeg/sub-01_task-rest_eeg.set"
    raw.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(raw))
    options = dict(NumJobs=1, WithICLabel=True, BurstCriterion="off", WindowCriterion="off", ReturnData=True)
    (first,) = bids_preproc(str(tmp_path), **options)
    derivatives = tmp_path / "derivatives"
    samples = next(derivatives.rglob("*desc-iclabel*.fdt"))
    samples.unlink()

    (eeg,) = bids_preproc(str(tmp_path), **options)

    assert not list(derivatives.rglob("*desc-picard*"))
    assert samples.is_file()
    assert eeg["icaweights"].shape == first["icaweights"].shape


@pytest.mark.slow
def test_rerun_restores_missing_ica_file_when_separate_files_requested(tmp_path):
    pytest.importorskip("bids")
    (tmp_path / "README").write_text("Sample EEG recording")
    recording = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    recording.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(recording))

    root = str(tmp_path)
    common = dict(NumJobs=1, BurstCriterion="off", WindowCriterion="off")
    bids_preproc(root, WithICA=True, **common)
    derivatives = tmp_path / "derivatives"
    cleaned = next(derivatives.rglob("*desc-cleaned*.set"))
    picard = next(derivatives.rglob("*desc-picard*.set"))
    final = next(derivatives.rglob("*desc-final*.set"))
    labeled = picard.with_name(picard.name.replace("desc-picard", "desc-iclabel"))

    # Prepare the cached ICLabel result without opening the component removal dialog.
    eeg = iclabel(pop_loadset(str(picard)))
    thresholds = np.full((7, 2), np.nan)
    thresholds[1:3] = [0.9, 1.0]
    eeg = eeg_icflag(eeg, thresholds)
    pop_saveset(pop_subcomp(eeg, [], gui=False), str(labeled))

    ica_files = (picard, picard.with_suffix(".fdt"))
    cleaned_mtime = cleaned.stat().st_mtime_ns
    for path in ica_files:
        path.unlink()
    rerun = dict(WithICA=True, WithICLabel=True, ReturnData=True, **common)
    (result,) = bids_preproc(root, MinimizeDiskUsage=False, **rerun)

    assert picard.exists()
    assert picard.with_suffix(".fdt").exists()
    assert pop_loadset(str(picard))["icaweights"].shape == (30, 30)
    np.testing.assert_array_equal(result["data"], pop_loadset(str(final))["data"])
    assert result["icaweights"].shape[0] == 29
    assert cleaned.stat().st_mtime_ns == cleaned_mtime

    for path in ica_files:
        path.unlink()
    mtimes = {path: path.stat().st_mtime_ns for path in (cleaned, labeled, final)}
    bids_preproc(root, MinimizeDiskUsage=True, **rerun)

    assert not any(path.exists() for path in ica_files)
    for path, mtime in mtimes.items():
        assert path.stat().st_mtime_ns == mtime


def test_iclabel_stage_removes_flagged_components_without_dialog(tmp_path, monkeypatch):
    pytest.importorskip("bids")

    def dialog_opened(*args, **kwargs):
        raise AssertionError("pop_subcomp opened a dialog")

    monkeypatch.setattr(importlib.import_module("eegprep.functions.popfunc.pop_subcomp"), "questdlg2", dialog_opened)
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
        ("rt", ["EEG"], np.array("rt"), np.array("EEG"), 28),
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


def test_eeg_selection_keeps_channel_referenced_to_eog(bids_recording):
    ds, recording = bids_recording
    eeg = pop_loadset(str(recording))
    # The file has no positions, so the import looks them up from the labels.
    eeg["chanlocs"] = [{"labels": channel["labels"], "type": "EEG"} for channel in eeg["chanlocs"]]
    eeg["chanlocs"][0]["labels"] = "Fp1-EOG1"
    pop_saveset(eeg, str(recording))

    result = bids_preproc(
        str(recording),
        OutputDir=str(ds / "derivatives" / "eegprep"),
        NumJobs=1,
        OnlyModalities=["EEG"],
        ReturnData=True,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    assert result["nbchan"] == 30
    assert result["chanlocs"][0]["labels"].startswith("Fp1")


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


@pytest.mark.parametrize("keep_report", [True, False])
def test_report_lists_resampling_of_loaded_cleaned_file(sidecar_recording, keep_report):
    root, src, common = sidecar_recording
    out = root / "derivatives" / "eegprep"
    sidecar = out / src.relative_to(root).with_suffix(".json")
    options = dict(OutputDir=str(out), **common)

    assert bids_preproc(str(src), SamplingRate=100, **options) is not None
    (report_path,) = out.rglob("*desc-report*_eeg.json")
    if not keep_report:
        report_path.unlink()
    eeg = bids_preproc(str(src), EpochEvents=["square"], EpochLimits=[-0.2, 0.5], **options)

    assert eeg["srate"] == 100
    assert json.loads(report_path.read_text())["Resample"] == {"Applied": True, "SamplingRate": 100}
    assert json.loads(sidecar.read_text())["SoftwareFilters"]["pop_resample"] == {"SamplingRate": 100}

    eeg = bids_preproc(str(src), SkipIfPresent=False, **options)
    assert eeg["srate"] == 128
    assert json.loads(report_path.read_text())["Resample"] == {"Applied": False}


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


def _lookup_recording(src, labels, types):
    eeg = pop_select(pop_loadset(str(src)), channel=list(range(len(labels))))
    eeg["chanlocs"] = [{"labels": name, "type": kind} for name, kind in zip(labels, types, strict=True)]
    src.with_name("sub-01_task-rest_channels.tsv").write_text(
        "name\ttype\tunits\n" + "".join(f"{name}\t{kind}\tuV\n" for name, kind in zip(labels, types, strict=True))
    )
    return eeg


def test_bipolar_lookup_preserves_recorded_channels(sidecar_recording, caplog):
    root, src, options = sidecar_recording
    labels = (
        "Fp1-F7 F7-T7 T7-P7 P7-O1 Fp1-F3 F3-C3 C3-P3 P3-O1 "
        "Fp2-F4 F4-C4 C4-P4 P4-O2 Fp2-F8 F8-T8 T8-P8 P8-O2 Fz-Cz Cz-Pz"
    ).split()
    eeg = _lookup_recording(src, labels, ["EEG"] * len(labels))
    eeg["data"][-2] = 0
    pop_saveset(eeg, str(src))
    options["FlatlineCriterion"] = 5
    (result,) = bids_preproc(str(root), WithInterp=True, CommonAverageReference=False, ApplyEvents=False, **options)

    np.testing.assert_array_equal(result["data"], np.delete(eeg["data"], -2, axis=0))
    assert [ch["labels"] for ch in result["chanlocs"]] == [name.split("-")[0] for name in labels if name != "Fz-Cz"]
    report = json.loads(next(root.rglob("*desc-report*.json")).read_text())
    assert report["ChannelInterp"] == {"Applied": False, "Reason": "Duplicate channel labels"}
    assert "Duplicate channel labels" in caplog.text


def test_interpolation_skips_stale_cleaned_labels(sidecar_recording, caplog):
    root, src, options = sidecar_recording
    labels = ["Fp1-REF", "Fp2", "Cz-REF", "Pz", "Oz-REF"]
    eeg = _lookup_recording(src, labels, ["EEG"] * len(labels))
    eeg["data"][2] = 0
    pop_saveset(eeg, str(src))
    options.update(FlatlineCriterion=5, CommonAverageReference=False, ApplyEvents=False)
    (cleaned,) = bids_preproc(str(root), WithInterp=False, **options)

    # Before lookup shortened labels, the cleaned file still had the reference suffixes.
    retained = labels[:2] + labels[3:]
    for ch, label in zip(cleaned["chanlocs"], retained, strict=True):
        ch["labels"] = label
    pop_saveset(cleaned, str(next(root.rglob("*desc-cleaned*.set"))))
    (result,) = bids_preproc(str(root), WithInterp=True, **options)

    np.testing.assert_array_equal(result["data"], np.delete(eeg["data"], 2, axis=0))
    assert [ch["labels"] for ch in result["chanlocs"]] == retained
    report = json.loads(next(root.rglob("*desc-report*.json")).read_text())
    assert report["ChannelInterp"] == {"Applied": False, "Reason": "Channel labels do not match the original recording"}
    assert "SkipIfPresent=False" in caplog.text


def test_modality_selection_with_duplicate_lookup_labels(sidecar_recording):
    root, src, options = sidecar_recording
    eeg = _lookup_recording(src, ["Fp1-EOG1", "Fp1-REF", "Cz-REF"], ["EOG", "EEG", "EEG"])
    pop_saveset(eeg, str(src))
    (result,) = bids_preproc(
        str(root), OnlyModalities=["EEG"], CommonAverageReference=False, ApplyEvents=False, **options
    )

    np.testing.assert_array_equal(result["data"], eeg["data"][1:])
    assert [ch["type"] for ch in result["chanlocs"]] == ["EEG", "EEG"]
    report = json.loads(next(root.rglob("*desc-report*.json")).read_text())
    assert report["ChannelSelection"]["Retain"] == ["Fp1", "Cz"]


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


def test_rerun_without_events_removes_old_events_file(sidecar_recording):
    root, src, common = sidecar_recording
    events_file = root / "derivatives/eegprep/sub-01/eeg/sub-01_task-rest_events.tsv"

    first = bids_preproc(str(src), SkipIfPresent=False, **common)
    assert len(first["event"]) > 0
    assert len(events_file.read_text().splitlines()) == len(first["event"]) + 1

    eeg = pop_loadset(str(src))
    eeg["event"] = []
    eeg["urevent"] = []
    pop_saveset(eeg, str(src))
    second = bids_preproc(str(src), SkipIfPresent=False, **common)

    assert second is not None
    assert len(second["event"]) == 0
    assert not events_file.exists()


@pytest.mark.parametrize("use_hashes, select", [(False, True), (True, True), (False, False)])
def test_new_report_lists_import_loaded_from_cache(sidecar_recording, use_hashes, select):
    root, src, common = sidecar_recording
    eeg = pop_loadset(str(src))
    for ch in eeg["chanlocs"]:
        ch["type"] = "EOG" if ch["labels"].startswith("EOG") else "EEG"
    pop_saveset(eeg, str(src))
    out = root / "derivatives" / "eegprep"
    selection = dict(OnlyModalities=["EEG"]) if select else dict(OnlyChannelsWithPosition=False)
    opts = dict(OutputDir=str(out), SamplingRate=100, **selection, **common)
    if use_hashes:
        opts["UseHashes"] = True

    assert bids_preproc(str(src), **opts) is not None
    first_reports = set(out.rglob("*desc-report*_eeg.json"))
    (first_path,) = first_reports
    if use_hashes:
        assert bids_preproc(str(src), **opts, CommonAverageReference=False, WithInterp=True) is not None
        (new_path,) = set(out.rglob("*desc-report*_eeg.json")) - first_reports
    else:
        for path in (out / "sub-01" / "eeg").glob("*desc-final*"):
            path.unlink()
        assert bids_preproc(str(src), **opts, ReportDir="reports") is not None
        (new_path,) = (out / "reports").iterdir()

    first = json.loads(first_path.read_text())
    new = json.loads(new_path.read_text())
    if select:
        assert first["ChannelSelection"]["Applied"] is True
        assert len(first["ChannelSelection"]["Retain"]) == 30
    else:
        assert first["ChannelSelection"] == {"Applied": False}
    for section in ("Import", "ChannelSelection", "Resample", "CleanArtifacts"):
        assert new[section] == first[section]


@pytest.mark.parametrize("prior", ["failed", "applied"])
def test_rerun_sidecar_filters_match_fresh_run(sidecar_recording, prior):
    if is_debug():
        pytest.skip("bids_preproc propagates errors under a debugger")

    root, src, common = sidecar_recording
    common["SkipIfPresent"] = False
    epoch = dict(EpochEvents=["square"], EpochLimits=[-0.2, 0.5])
    out = root / "derivatives" / prior
    sidecar = src.relative_to(root).with_suffix(".json")
    previous = dict(OutputDir=str(out), CommonAverageReference=True, **common)
    extra = {}
    if prior == "failed":
        assert bids_preproc(str(src), SamplingRate=-1, **previous) is None
        assert not (out / sidecar).exists()
    else:
        assert bids_preproc(str(src), SamplingRate=100, EpochBaseline=(None, 0), **epoch, **previous) is not None
        extra = {"acquisition": {"Highpass": 0.1}}
        content = json.loads((out / sidecar).read_text())
        content["SoftwareFilters"].update(extra)
        (out / sidecar).write_text(json.dumps(content))

    final = dict(CommonAverageReference=False, **epoch, **common)
    fresh_out = root / "derivatives" / "fresh"
    assert bids_preproc(str(src), OutputDir=str(fresh_out), **final) is not None
    assert bids_preproc(str(src), OutputDir=str(out), **final) is not None
    fresh = json.loads((fresh_out / sidecar).read_text())["SoftwareFilters"]
    rerun = json.loads((out / sidecar).read_text())["SoftwareFilters"]
    assert set(fresh) == {"clean_artifacts", "pop_epoch"}
    assert rerun == fresh | extra


def test_rerun_sidecar_keeps_cached_filters_without_report(sidecar_recording):
    root, src, common = sidecar_recording
    out = root / "derivatives" / "cached"
    sidecar = out / src.relative_to(root).with_suffix(".json")
    options = dict(OutputDir=str(out), WithReport=False, SamplingRate=100, **common)
    assert bids_preproc(str(src), **options) is not None
    first = json.loads(sidecar.read_text())["SoftwareFilters"]

    assert bids_preproc(str(src), EpochEvents=["square"], EpochLimits=[-0.2, 0.5], **options) is not None
    rerun = json.loads(sidecar.read_text())["SoftwareFilters"]
    assert "pop_epoch" in rerun
    for name in ("clean_artifacts", "pop_resample"):
        assert rerun[name] == first[name]


@pytest.mark.parametrize("prior_rate", [None, 80])
def test_directory_sidecar_preserves_input_resampling(sidecar_recording, tmp_path, prior_rate):
    root, src, common = sidecar_recording
    source = tmp_path / "resampled"
    out = tmp_path / "output"
    sidecar = src.relative_to(root).with_suffix(".json")
    options = dict(SkipIfPresent=False, CommonAverageReference=False, **common)
    bids_preproc(str(root), OutputDir=str(source), SamplingRate=100, FinalDesc="", **options)
    original = json.loads((source / sidecar).read_text())["SoftwareFilters"]["pop_resample"]
    assert original == {"SamplingRate": 100}

    if prior_rate is not None:
        bids_preproc(str(source), OutputDir=str(out), SamplingRate=prior_rate, **options)
        previous = json.loads((out / sidecar).read_text())["SoftwareFilters"]
        assert previous["pop_resample"] == {"SamplingRate": prior_rate}

    (result,) = bids_preproc(str(source), OutputDir=str(out), **options)
    assert result["srate"] == 100
    filters = json.loads((out / sidecar).read_text())["SoftwareFilters"]
    assert filters["pop_resample"] == original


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


def test_report_lists_iclabel_loaded_from_cache(bids_recording):
    pytest.importorskip("onnxruntime")
    ds, recording = bids_recording
    out = ds / "derivatives" / "eegprep"
    opts = dict(
        OutputDir=str(out),
        NumJobs=1,
        UseHashes=True,
        WithICLabel=True,
        MinimizeDiskUsage=False,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    bids_preproc(str(recording), **opts)
    (computed,) = out.rglob("*_desc-report*_eeg.json")
    (stage,) = out.rglob("*_desc-iclabel*_eeg.set")
    written = stage.stat().st_mtime_ns

    bids_preproc(str(recording), EpochEvents=["square"], EpochLimits=[-0.1, 0.4], **opts)
    (cached,) = set(out.rglob("*_desc-report*_eeg.json")) - {computed}

    assert stage.stat().st_mtime_ns == written
    report = json.loads(cached.read_text(encoding="utf-8"))
    assert report["Errors"] == []
    assert report["ICLabel"] == json.loads(computed.read_text(encoding="utf-8"))["ICLabel"] == {"Applied": True}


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


def test_final_desc_with_picard_alias_labels_ica_file(bids_recording):
    pytest.importorskip("picard")
    ds, recording = bids_recording

    def stage_files(outputdir, **ica_options):
        bids_preproc(
            str(recording),
            OutputDir=outputdir,
            FinalDesc="desc-x",
            NumJobs=1,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
            CommonAverageReference=False,
            **ica_options,
        )
        output = ds / outputdir / "sub-01" / "eeg"
        return output, sorted(p.name for p in output.glob("*.set"))

    _, explicit = stage_files("derivatives/explicit", WithICA=True, ICAAlgorithm="picard")
    output, alias = stage_files("derivatives/alias", WithPicard=True)

    assert alias == explicit == ["sub-01_task-rest_desc-cleaned_eeg.set", "sub-01_task-rest_desc-x_eeg.set"]
    assert pop_loadset(str(output / "sub-01_task-rest_desc-x_eeg.set"))["icaweights"].size > 0


@pytest.mark.parametrize(
    "second_opts",
    [
        pytest.param({"AmicaArgs": {"max_iter": 10}}, id="amica_args"),
        pytest.param({"ICAAlgorithm": "picard"}, id="picard"),
    ],
)
def test_use_hashes_reuses_cleaned_file_across_ica_options(bids_recording, second_opts):
    if second_opts.get("ICAAlgorithm") == "picard":
        pytest.importorskip("picard")
    ds, recording = bids_recording
    output_eeg = ds / "derivatives" / "eegprep" / "sub-01" / "eeg"
    base_opts = dict(
        UseHashes=True,
        NumJobs=1,
        WithICA=True,
        CommonAverageReference=False,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    bids_preproc(str(recording), **base_opts)
    first_sets = {p.name for p in output_eeg.glob("*.set")}
    cleaned = [name for name in first_sets if "desc-cleaned" in name]
    picard = [name for name in first_sets if "desc-picard" in name]
    assert len(first_sets) == 2
    assert len(cleaned) == 1
    assert len(picard) == 1
    cleaned_path = output_eeg / cleaned[0]
    cleaned_mtime_ns = cleaned_path.stat().st_mtime_ns

    bids_preproc(str(recording), **base_opts, **second_opts)
    second_sets = {p.name for p in output_eeg.glob("*.set")}
    new_sets = second_sets - first_sets
    assert len(new_sets) == 1
    assert all("desc-picard" in name for name in new_sets)
    assert [name for name in second_sets if "desc-cleaned" in name] == cleaned
    assert cleaned_path.stat().st_mtime_ns == cleaned_mtime_ns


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


def test_output_in_working_directory_above_dataset(tmp_path, bids_recording, monkeypatch):
    ds, _ = bids_recording
    monkeypatch.chdir(tmp_path)
    for _ in range(2):
        bids_preproc(
            ds.name,
            OutputDir=".",
            NumJobs=1,
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )
        assert (tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_desc-final_eeg.set").is_file()


@pytest.mark.parametrize("folder", ["derivatives/prev", "derivatives"])
@pytest.mark.parametrize("parent_description", [False, True])
@pytest.mark.parametrize("single_file", [False, True])
def test_rejects_output_at_parent_dataset_root(
    tmp_path, bids_recording, monkeypatch, single_file, parent_description, folder
):
    ds, recording = bids_recording
    (recording.parent / "sub-01_task-rest_events.tsv").write_text("onset\tduration\ttrial_type\n1\t0\tA\n2\t0\tB\n")
    (recording.parent / "sub-01_task-rest_channels.tsv").write_text("name\ttype\tunits\nFPz\tEEG\tuV\n")
    study = tmp_path / "study"
    dataset = study / folder
    shutil.copytree(ds, study)
    shutil.copytree(ds, dataset)
    if not parent_description:
        (study / "dataset_description.json").unlink()
    monkeypatch.chdir(study)
    before = {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="bids_preproc.*OutputDir") as exc:
        bids_preproc(
            str(dataset / recording.relative_to(ds) if single_file else dataset),
            OutputDir=".",
            NumJobs=1,
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )

    assert str(study) in str(exc.value)
    assert {p: p.read_bytes() for p in study.rglob("*") if p.is_file()} == before


def test_single_recording_in_undescribed_derivative_folder_is_rejected(tmp_path, bids_recording):
    ds, recording = bids_recording
    study = tmp_path / "study"
    deriv = study / "derivatives" / "prev"
    shutil.copytree(ds, study)
    shutil.copytree(ds, deriv)
    (deriv / "dataset_description.json").unlink()
    inner_recording = deriv / recording.relative_to(ds)
    before = {path: path.read_bytes() if path.is_file() else None for path in study.rglob("*")}

    with pytest.raises(ValueError, match="dataset_description.json") as error:
        bids_preproc(
            str(inner_recording),
            NumJobs=1,
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )

    assert str(inner_recording) in str(error.value)
    assert {path: path.read_bytes() if path.is_file() else None for path in study.rglob("*")} == before


def test_reloads_event_latencies_of_epoched_folder_output(bids_recording):
    ds, _ = bids_recording
    bids_preproc(
        str(ds),
        NumJobs=1,
        EpochEvents=["square"],
        EpochLimits=(-0.5, 1),
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    final_set = next((ds / "derivatives" / "eegprep").rglob("*desc-final_eeg.set"))
    saved, loaded = pop_loadset(str(final_set)), pop_load_frombids(str(final_set))
    assert saved["trials"] == 80
    np.testing.assert_allclose(
        [event["latency"] for event in loaded["event"]], [event["latency"] for event in saved["event"]], atol=1e-6
    )


def _dataset_with_stored_ica(tmp_path):
    pytest.importorskip("bids")
    root = tmp_path / "ds"
    (root / "sub-01" / "eeg").mkdir(parents=True)
    (root / "README").write_text("Sample EEG recording")
    EEG = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60])
    pop_saveset(EEG, str(root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"))
    options = dict(NumJobs=1, WithICA=True, WithICLabel=False)

    bids_preproc(str(root), **options)
    (stored,) = (root / "derivatives").rglob("*desc-picard*.set")
    for final in (root / "derivatives").rglob("*desc-final*.set"):
        final.unlink()
    return root, options, stored


@pytest.mark.slow
@pytest.mark.parametrize("suffix", [".set", ".fdt"])
def test_truncated_ica_stage_file_is_recomputed(tmp_path, suffix):
    root, options, stored = _dataset_with_stored_ica(tmp_path)
    damaged = stored.with_suffix(suffix)
    intact = damaged.read_bytes()
    damaged.write_bytes(intact[: len(intact) // 2])

    (result,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **options)

    assert result is not None
    assert pop_loadset(str(stored))["icaweights"].size > 0
    assert list((root / "derivatives").rglob("*desc-final*.set"))


@pytest.mark.slow
def test_truncated_iclabel_file_recomputes_ica_that_was_not_stored(tmp_path):
    pytest.importorskip("bids")
    (tmp_path / "README").write_text("Sample EEG recording")
    raw = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    raw.parent.mkdir(parents=True)
    pop_saveset(pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60]), str(raw))
    options = dict(NumJobs=1, WithICLabel=True, MinimizeDiskUsage=True, ReturnData=True)

    (fresh,) = bids_preproc(str(tmp_path), **options)
    derivatives = tmp_path / "derivatives"
    assert not list(derivatives.rglob("*desc-picard*.set"))
    (iclabel_file,) = derivatives.rglob("*desc-iclabel*.set")
    for final in derivatives.rglob("*desc-final*.set"):
        final.unlink()
    iclabel_file.write_bytes(iclabel_file.read_bytes()[: iclabel_file.stat().st_size // 2])

    (result,) = bids_preproc(str(tmp_path), SkipIfPresent=True, **options)

    assert result is not None
    np.testing.assert_allclose(result["data"], fresh["data"], rtol=1e-5, atol=1e-4)
    assert pop_loadset(str(iclabel_file))["icaweights"].size > 0


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize(("suffix", "halve_set"), [(".set", False), (".fdt", False), (".fdt", True)])
def test_ica_stage_file_without_read_access_is_kept(tmp_path, suffix, halve_set):
    root, options, stored = _dataset_with_stored_ica(tmp_path)
    protected = stored.with_suffix(suffix)
    if halve_set:
        stored.write_bytes(stored.read_bytes()[: stored.stat().st_size // 2])
    contents = {path: path.read_bytes() for path in (stored, stored.with_suffix(".fdt"))}
    protected.chmod(0)

    (result,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **options)

    assert result is None
    assert protected.stat().st_mode & 0o777 == 0
    protected.chmod(0o600)
    assert {path: path.read_bytes() for path in contents} == contents


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
def test_unused_fdt_without_read_access_does_not_block_the_ica_stage_file(tmp_path):
    root, options, stored = _dataset_with_stored_ica(tmp_path)
    pop_saveset(pop_loadset(str(stored)), str(stored), savemode="onefile")
    unused = stored.with_suffix(".fdt")
    unused.chmod(0)

    (result,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **options)

    assert result is not None
    assert unused.stat().st_mode & 0o777 == 0


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="file locks were only checked on macOS and Linux")
@pytest.mark.parametrize("stage", ["desc-cleaned", "desc-picard", "desc-iclabel"])
def test_stage_file_open_in_another_process_is_kept(tmp_path, stage):
    root, options, stored = _dataset_with_stored_ica(tmp_path)
    options["WithICLabel"] = stage == "desc-iclabel"
    in_use = stored.with_name(stored.name.replace("desc-picard", stage))
    pop_saveset(pop_loadset(str(stored)), str(in_use), version="7.3")
    samples = in_use.with_suffix(".fdt")
    samples_id = samples.stat().st_ino

    with dataset_open_in_another_process(in_use):
        (result,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **options)

    assert result is None
    with h5py.File(in_use) as file:
        assert file.attrs["edited"] == 1
    assert samples.stat().st_ino == samples_id


@pytest.mark.parametrize("target", ["list folder", "list recording", "preproc folder"])
def test_rejects_derivative_folder_without_description(tmp_path, bids_recording, target):
    ds, recording = bids_recording
    study = tmp_path / "study"
    prev = study / "derivatives" / "prev"
    shutil.copytree(ds, study)
    shutil.copytree(ds, prev)
    (prev / "dataset_description.json").unlink()
    before = {p: p.read_bytes() for p in study.rglob("*") if p.is_file()}

    with pytest.raises(ValueError, match="dataset_description.json") as exc:
        if target == "preproc folder":
            bids_preproc(
                str(prev),
                NumJobs=1,
                ChannelCriterion="off",
                LineNoiseCriterion="off",
                BurstCriterion="off",
                WindowCriterion="off",
            )
        else:
            bids_list_eeg_files(str(prev if target == "list folder" else prev / recording.relative_to(ds)))

    assert str(prev) in str(exc.value)
    assert str(study) in str(exc.value)
    assert {p: p.read_bytes() for p in study.rglob("*") if p.is_file()} == before


def test_list_accepts_paths_inside_dataset(bids_recording):
    ds, recording = bids_recording
    for path in (ds, recording.parent.parent, recording):
        assert bids_list_eeg_files(str(path)) == [str(recording)]


def test_use_hashes_ignores_stage_labels(bids_recording):
    ds, recording = bids_recording
    output = ds / "derivatives" / "eegprep" / "sub-01" / "eeg"

    def recordings(**options):
        bids_preproc(
            str(recording),
            UseHashes=True,
            NumJobs=1,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
            CommonAverageReference=False,
            EpochEvents=["square"],
            EpochLimits=(-0.2, 0.5),
            **options,
        )
        return sorted(p.name for p in output.glob("*.set"))

    first = recordings()
    (cleaned,) = [n for n in first if "desc-cleaned" in n]
    written = (output / cleaned).stat().st_mtime_ns
    recordings(FinalDesc="desc-preproc")
    recordings(StageNames=["desc-cleaned", "desc-picard", "desc-iclabel", "desc-ep"])
    names = recordings(FinalDesc="")
    assert [n for n in names if "desc-cleaned" in n] == [cleaned]
    assert (output / cleaned).stat().st_mtime_ns == written
    assert len(names) == 5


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


def test_copies_non_eeg_modality_sidecars(bids_recording, monkeypatch):
    ds, _ = bids_recording
    copied = {
        "sub-01/ieeg/sub-01_electrodes.tsv": b"name\tx\ty\tz\nLA1\t1\t2\t3\n",
        "sub-01/ieeg/sub-01_task-rest_channels.tsv": b"name\ttype\tunits\nLA1\tSEEG\tuV\n",
        "sub-01/ieeg/sub-01_task-rest_events.tsv": b"onset\tduration\tvalue\n1.0\t0.5\tcue\n",
        "sub-01/ieeg/sub-01_task-rest_events.json": b'{"onset": {"Units": "s"}}\n',
        "sub-01/beh/sub-01_task-x_events.tsv": b"onset\tduration\tvalue\n2.0\t0.25\tgo\n",
        "sub-01/emg/sub-01_task-x_channels.tsv": b"name\ttype\tunits\nEMG1\tEMG\tuV\n",
    }
    omitted = (
        "task-rest_events.tsv",
        "sub-01/sub-01_task-rest_events.tsv",
        "sub-01/ses-1/sub-01_ses-1_task-rest_events.tsv",
        "sub-01/eeg/sub-01_task-other_events.tsv",
    )
    for rel, content in copied.items():
        path = ds / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    shared_events = b"onset\tduration\tvalue\n1.0\t0.5\tsquare\n"
    for rel in omitted:
        path = ds / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(shared_events)

    monkeypatch.chdir(ds.parent)
    bids_preproc(
        ds.name,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        WithInterp=False,
        WithICA=False,
        WithICLabel=False,
        CommonAverageReference=False,
        NumJobs=1,
        ReturnData=False,
    )

    derivatives = ds / "derivatives" / "eegprep"
    for rel, content in copied.items():
        assert (derivatives / rel).read_bytes() == content
    for rel in omitted:
        assert not (derivatives / rel).exists()
    for suffix in ("channels", "events", "electrodes"):
        assert (derivatives / f"sub-01/eeg/sub-01_task-rest_{suffix}.tsv").is_file()


_HASHED_RUN_OPTIONS = dict(
    UseHashes=True,
    NumJobs=1,
    Highpass="off",
    FlatlineCriterion="off",
    ChannelCriterion="off",
    LineNoiseCriterion="off",
    BurstCriterion="off",
    WindowCriterion="off",
)


def _derived_set_names(ds):
    return sorted(p.name for p in (ds / "derivatives" / "eegprep" / "sub-01" / "eeg").glob("*.set"))


def test_use_hashes_resolves_defaults_and_aliases(bids_recording):
    ds, recording = bids_recording
    bids_preproc(str(recording), **_HASHED_RUN_OPTIONS)
    plain = _derived_set_names(ds)

    for written_default in (
        dict(ApplyEvents=False),
        dict(ApplyChanlocs=True),
        dict(ApplyMetadata=True),
        dict(EventColumn=""),
    ):
        bids_preproc(str(recording), **written_default, **_HASHED_RUN_OPTIONS)
        assert _derived_set_names(ds) == plain, written_default

    bids_preproc(str(recording), ApplyEvents=True, **_HASHED_RUN_OPTIONS)
    with_events = _derived_set_names(ds)
    assert len(with_events) > len(plain)

    bids_preproc(str(recording), bidsevent=True, **_HASHED_RUN_OPTIONS)
    assert _derived_set_names(ds) == with_events
    bids_preproc(
        str(recording),
        ApplyEvents=True,
        bidschanloc=True,
        bidsmetadata=True,
        eventtype="",
        **_HASHED_RUN_OPTIONS,
    )
    assert _derived_set_names(ds) == with_events

    bids_preproc(str(ds), bidsevent=True, **_HASHED_RUN_OPTIONS)
    assert _derived_set_names(ds) == with_events


def test_use_hashes_resolves_with_picard(bids_recording):
    pytest.importorskip("picard")
    ds, recording = bids_recording
    bids_preproc(str(recording), WithICA=True, ICAAlgorithm="picard", **_HASHED_RUN_OPTIONS)
    explicit = _derived_set_names(ds)

    bids_preproc(str(recording), WithPicard=True, **_HASHED_RUN_OPTIONS)
    assert _derived_set_names(ds) == explicit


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


@pytest.mark.parametrize("use_hashes", [False, True])
def test_rerun_with_saved_iclabel_file_skips_ica(bids_recording, monkeypatch, use_hashes):
    pytest.importorskip("onnxruntime")
    ds, recording = bids_recording
    out = ds / "derivatives" / "eegprep"
    opts = dict(
        OutputDir=str(out),
        NumJobs=1,
        UseHashes=use_hashes,
        WithICLabel=True,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        CommonAverageReference=False,
        ReturnData=True,
    )
    ica_runs = []

    def counted_runica(*args, **kwargs):
        ica_runs.append(1)
        return eeg_runica(*args, **kwargs)

    monkeypatch.setattr(eegprep, "eeg_runica", counted_runica)

    assert bids_preproc(str(recording), **opts) is not None
    assert len(ica_runs) == 1
    (stored,) = out.rglob("*_desc-iclabel*_eeg.set")
    written = stored.stat().st_mtime_ns
    first_reports = set(out.rglob("*_desc-report*_eeg.json")) if use_hashes else set()

    epoched = bids_preproc(str(recording), EpochEvents=["square"], EpochLimits=[-0.2, 0.5], **opts)

    assert epoched["trials"] > 1
    assert epoched["icaweights"].shape == pop_loadset(str(stored))["icaweights"].shape
    assert stored.stat().st_mtime_ns == written
    assert not list(out.rglob("*_desc-picard*"))
    (report,) = set(out.rglob("*_desc-report*_eeg.json")) - first_reports
    assert json.loads(report.read_text(encoding="utf-8"))["ICA"] == {"Type": "RUNICA", "Applied": True}
    assert len(ica_runs) == 1


@pytest.mark.parametrize("with_report", [True, False])
def test_rerun_keeps_ica_type_of_file_without_step_record(bids_recording, with_report):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("picard")
    ds, recording = bids_recording
    pop_saveset(pop_select(pop_loadset(str(recording)), point=[1, 4000]), str(recording))
    out = ds / "derivatives" / "eegprep"
    opts = dict(
        OutputDir=str(out),
        NumJobs=1,
        WithReport=with_report,
        WithICLabel=True,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )
    bids_preproc(str(recording), ICAAlgorithm="picard", **opts)
    for path in [*out.rglob("*_desc-cleaned*_eeg.set"), *out.rglob("*_desc-iclabel*_eeg.set")]:
        eeg = pop_loadset(str(path))
        del eeg["etc"]["bids_preproc_steps"]  # EEGPrep 0.6.0 saved no step record
        pop_saveset(eeg, str(path))

    bids_preproc(str(recording), ICAAlgorithm="runica", EpochEvents=["square"], EpochLimits=[-0.2, 0.5], **opts)

    expected = {"Type": "PICARD"}
    reports = set(out.rglob("*_desc-report*_eeg.json"))
    (sidecar,) = set(out.rglob("*_eeg.json")) - reports
    sidecar_data = json.loads(sidecar.read_text(encoding="utf-8"))
    assert sidecar_data["RecordingType"] == "epoched"  # the second run finished
    assert sidecar_data["SoftwareFilters"]["eeg_runica"] == expected
    assert len(reports) == with_report
    for report in reports:
        assert json.loads(report.read_text(encoding="utf-8"))["ICA"] == {**expected, "Applied": True}


def test_only_modalities_string_matches_list(bids_recording):
    ds, recording = bids_recording
    eeg = pop_loadset(str(recording))
    for ch in eeg["chanlocs"]:
        ch["type"] = "EEG"
    eeg["chanlocs"][-2]["type"] = "EOG"
    eeg["chanlocs"][-1]["type"] = "MISC"
    pop_saveset(eeg, str(recording))
    # The loader types EOG1 and EOG2 by their label, whatever the file says.
    expected_labels = [ch["labels"] for ch in eeg["chanlocs"][:-2] if ch["labels"] not in {"EOG1", "EOG2"}]

    def run(folder_name, modalities):
        out = ds / "derivatives" / folder_name
        result = bids_preproc(
            str(recording),
            OutputDir=str(out),
            OnlyModalities=modalities,
            NumJobs=1,
            UseHashes=True,
            ReturnData=True,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )
        (report_path,) = out.rglob("*desc-report*_eeg.json")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        labels = [ch["labels"] for ch in result["chanlocs"]]
        files = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
        return report, labels, files

    list_report, list_labels, list_files = run("list", ["EEG"])
    str_report, str_labels, str_files = run("string", "EEG")

    assert len(expected_labels) == 28
    assert list_report["Errors"] == []
    assert list_report["ChannelSelection"] == {"Applied": True, "Retain": expected_labels}
    assert list_labels == expected_labels
    assert str_report["Errors"] == []
    assert str_report["ChannelSelection"] == list_report["ChannelSelection"]
    assert str_labels == list_labels
    assert str_files == list_files


def test_single_recording_describes_output_folder(tmp_path, bids_recording):
    _, recording = bids_recording
    out = tmp_path / "out"
    no_clean = dict(
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    bids_preproc(str(recording), OutputDir=str(out), **no_clean)

    desc_path = out / "dataset_description.json"
    desc = json.loads(desc_path.read_text(encoding="utf-8"))
    assert desc["DatasetType"] == "derivative"
    assert desc["Name"] == "t"
    assert desc["IsEpoched"] is False

    eeg_out = out / "sub-01" / "eeg"
    assert sorted(bids_list_eeg_files(str(out))) == [
        str(eeg_out / "sub-01_task-rest_desc-cleaned_eeg.set"),
        str(eeg_out / "sub-01_task-rest_desc-final_eeg.set"),
    ]

    custom = b'{"Name": "custom", "BIDSVersion": "1.9.0", "DatasetType": "derivative"}\n'
    desc_path.write_bytes(custom)
    bids_preproc(str(recording), OutputDir=str(out), SamplingRate=64, SkipIfPresent=False, **no_clean)
    assert desc_path.read_bytes() == custom


@pytest.mark.parametrize(
    "doi",
    [None, "doi:10.18112/openneuro.ds002680.v1.2.0", "https://doi.org/10.18112/openneuro.ds002680.v1.2.0"],
)
def test_single_recording_default_output_matches_folder_call(bids_recording, doi):
    ds, recording = bids_recording
    source = ds / "dataset_description.json"
    desc = json.loads(source.read_text(encoding="utf-8"))
    desc["DatasetDOI"] = doi
    source.write_text(json.dumps(desc), encoding="utf-8")
    no_clean = dict(
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    bids_preproc(str(recording), **no_clean)
    desc_path = ds / "derivatives" / "eegprep" / "dataset_description.json"
    single_text = desc_path.read_text(encoding="utf-8")
    expected = [{"DOI": doi, "URL": "https://openneuro.org/datasets/ds002680"}] if doi else []
    assert json.loads(single_text)["SourceDatasets"] == expected
    assert (desc_path.parent / "sub-01" / "eeg" / "sub-01_task-rest_desc-final_eeg.set").is_file()

    desc_path.write_text('{"Name": "stale", "BIDSVersion": "1.9.0"}\n', encoding="utf-8")
    bids_preproc(str(ds), **no_clean)
    assert desc_path.read_text(encoding="utf-8") == single_text


def test_single_recording_reuses_read_only_output(bids_recording, caplog):
    ds, recording = bids_recording
    out = ds / "derivatives" / "eegprep"
    options = dict(
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )
    bids_preproc(str(recording), **options)
    (final,) = out.rglob("*desc-final_eeg.set")
    expected = pop_loadset(str(final))["data"]
    desc = out / "dataset_description.json"
    desc.unlink()
    mode = out.stat().st_mode
    try:
        out.chmod(0o555)
        if os.access(out, os.W_OK):
            pytest.skip("Cannot enforce a read-only output directory")
        result = bids_preproc(str(recording), ReturnData=True, **options)
    finally:
        out.chmod(mode)

    np.testing.assert_array_equal(result["data"], expected)
    assert not desc.exists()
    assert str(desc) in caplog.text


@pytest.mark.parametrize("linked", [None, "dataset", "subject"])
def test_single_recording_output_inside_raw_dataset(bids_recording, monkeypatch, linked):
    ds, recording = bids_recording
    fn = recording.name
    if linked:
        if linked == "subject":
            link = ds / "sub-01"
            target = link.rename(ds.parent / "external")
            fn = str(recording)
        else:
            link = ds.parent / "linked"
            target = ds
            fn = str(link / recording.relative_to(ds))
        try:
            link.symlink_to(target, target_is_directory=True)
        except OSError as exc:
            pytest.skip(f"Cannot create a directory symlink: {exc}")
    monkeypatch.chdir(recording.parent)
    no_clean = dict(
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    bids_preproc(fn, OutputDir=".", **no_clean)
    bids_preproc(fn, OutputDir=".", **no_clean)

    assert not (recording.parent / "dataset_description.json").exists()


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


@pytest.mark.parametrize(
    "other_folder, kept_shared",
    [
        (None, set()),
        ("sub-02/emg", {"coordsystem.json"}),
        ("sub-01/meg", {"coordsystem.json", "sub-01/sub-01_coordsystem.json"}),
    ],
)
@pytest.mark.parametrize("root_name", ["ds", "eeg"])
def test_skips_shared_eeg_coordsystem_files(bids_recording, root_name, other_folder, kept_shared):
    ds = bids_recording[0].rename(bids_recording[0].with_name(root_name))
    eeg_coords = json.dumps({"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m", "MEGCoordinateUnits": "m"})
    texts = {
        "coordsystem.json": eeg_coords,
        "sub-01/sub-01_coordsystem.json": eeg_coords,
        "sub-01/eeg/sub-01_coordsystem.json": eeg_coords,
        "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json": eeg_coords,
        "space-hand_coordsystem.json": json.dumps({"EMGCoordinateSystem": "Other", "EMGCoordinateUnits": "mm"}),
        "sub-01/sub-01_space-damaged_coordsystem.json": "{",
    }
    kept = {"space-hand_coordsystem.json", "sub-01/sub-01_space-damaged_coordsystem.json", *kept_shared}
    if other_folder:
        other_file = f"{other_folder}/{other_folder[:6]}_coordsystem.json"
        texts[other_file] = eeg_coords
        kept.add(other_file)
    for rel, text in texts.items():
        (ds / rel).parent.mkdir(parents=True, exist_ok=True)
        (ds / rel).write_text(text, encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        WithInterp=False,
        WithICA=False,
        WithICLabel=False,
        CommonAverageReference=False,
        NumJobs=1,
        ReturnData=False,
    )

    derivatives = ds / "derivatives" / "eegprep"
    found = {p.relative_to(derivatives).as_posix() for p in derivatives.rglob("*coordsystem.json")}
    assert found == {"sub-01/eeg/sub-01_task-rest_coordsystem.json", *kept}
    eeg_out = json.loads((derivatives / "sub-01/eeg/sub-01_task-rest_coordsystem.json").read_text(encoding="utf-8"))
    assert eeg_out["EEGCoordinateSystem"] == "EEGLAB"
    assert eeg_out["EEGCoordinateUnits"] == "mm"
    for rel in kept:
        assert (derivatives / rel).read_text(encoding="utf-8") == texts[rel]


LANDMARKS = {"NAS": [0, 0.092, 0], "LPA": [-0.076, 0, 0], "RPA": [0.076, 0, 0]}
CAPTRAK = {
    "EEGCoordinateSystem": "CapTrak",
    "EEGCoordinateUnits": "m",
    "EEGCoordinateSystemDescription": "RAS",
    "AnatomicalLandmarkCoordinates": LANDMARKS,
    "IntendedFor": ["bids::sub-01/anat/sub-01_T1w.nii.gz", "bids::sub-01/ses-01/anat/sub-01_ses-01_T1w.nii.gz"],
}
OTHER = {
    "EEGCoordinateSystem": "Other",
    "EEGCoordinateUnits": "cm",
    "AnatomicalLandmarkCoordinates": {"NAS": [1, 2, 3]},
}
ALIGNED = OTHER | {"FiducialsCoordinates": {"NAS": [1, 2, 3]}, "IntendedFor": ["bids::sub-01/anat/sub-01_T2w.nii.gz"]}
NO_LANDMARKS = {"EEGCoordinateSystem": "Other", "EEGCoordinateUnits": "cm"}
CAPTRAK_FRAME = {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m"}
CAPTRAK_LANDMARK_FRAME = {
    "AnatomicalLandmarkCoordinateSystem": "CapTrak",
    "AnatomicalLandmarkCoordinateUnits": "m",
    "AnatomicalLandmarkCoordinateSystemDescription": "RAS",
}
CTF_FRAMES = {
    "EEGCoordinateSystem": "CTF",
    "EEGCoordinateUnits": "cm",
    "AnatomicalLandmarkCoordinateSystem": "CTF",
    "AnatomicalLandmarkCoordinateUnits": "cm",
}


@pytest.mark.parametrize(
    "electrodes, coordsystems",
    [
        pytest.param(["sub-01_electrodes.tsv"], {"sub-01/sub-01_coordsystem.json": CAPTRAK}, id="subject"),
        pytest.param(["sub-01_electrodes.tsv"], {"sub-01/eeg/sub-01_coordsystem.json": CAPTRAK}, id="eeg"),
        pytest.param(
            ["sub-01_electrodes.tsv"],
            {
                "coordsystem.json": CAPTRAK,
                "sub-01/eeg/sub-01_coordsystem.json": {"EEGCoordinateSystem": "EEGLAB", "EEGCoordinateUnits": "mm"},
            },
            id="root-and-eeg-without-landmarks",
        ),
        pytest.param(
            ["sub-01_electrodes.tsv"],
            {"coordsystem.json": OTHER, "sub-01/sub-01_coordsystem.json": CAPTRAK},
            id="closest-landmarks",
        ),
        pytest.param(
            ["sub-01_space-CapTrak_electrodes.tsv"],
            {
                "sub-01/sub-01_space-Aligned_coordsystem.json": OTHER,
                "sub-01/sub-01_space-CapTrak_coordsystem.json": CAPTRAK,
            },
            id="space-of-electrodes",
        ),
        pytest.param(
            ["sub-01_space-CapTrak_electrodes.tsv"],
            {
                "sub-01/eeg/sub-01_space-Aligned_coordsystem.json": ALIGNED,
                "sub-01/sub-01_space-CapTrak_coordsystem.json": CAPTRAK,
            },
            id="space-of-electrodes-above-another-space",
        ),
        pytest.param(
            ["sub-01_space-CapTrak_electrodes.tsv"],
            {"coordsystem.json": CAPTRAK, "sub-01/eeg/sub-01_space-Aligned_coordsystem.json": ALIGNED},
            id="space-of-electrodes-and-no-label",
        ),
        pytest.param(
            ["sub-01_electrodes.tsv"],
            {"coordsystem.json": OTHER, "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json": CAPTRAK},
            id="space-of-loaded-file",
        ),
        pytest.param(
            ["sub-01_electrodes.tsv"],
            {
                "sub-01/eeg/sub-01_coordsystem.json": NO_LANDMARKS,
                "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json": CAPTRAK,
            },
            id="no-label-without-landmarks",
        ),
        pytest.param(
            [],
            {
                "sub-01/sub-01_coordsystem.json": NO_LANDMARKS | {"AnatomicalLandmarkCoordinateSystem": "Other"},
                "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json": CAPTRAK | CAPTRAK_LANDMARK_FRAME,
            },
            id="no-label-names-only-the-landmark-system",
        ),
        pytest.param(
            [],
            {
                "sub-01/sub-01_space-CapTrak_coordsystem.json": CAPTRAK | CAPTRAK_LANDMARK_FRAME,
                "sub-01/eeg/sub-01_coordsystem.json": CTF_FRAMES,
            },
            id="closer-file-names-only-the-landmark-system",
        ),
        pytest.param(
            [],
            {"coordsystem.json": CTF_FRAMES, "sub-01/sub-01_space-CapTrak_coordsystem.json": CAPTRAK},
            id="no-label-names-the-landmark-system-of-an-electrode-frame",
        ),
        pytest.param(
            ["sub-01_space-CapTrak_electrodes.tsv"],
            {
                "sub-01/sub-01_space-CapTrak_coordsystem.json": CAPTRAK | CAPTRAK_LANDMARK_FRAME,
                "sub-01/eeg/sub-01_coordsystem.json": CTF_FRAMES,
            },
            id="space-of-electrodes-and-closer-landmark-system",
        ),
        pytest.param(
            ["sub-01_space-CapTrak_electrodes.tsv", "sub-01_space-Other_electrodes.tsv"],
            {
                "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json": CAPTRAK,
                "sub-01/eeg/sub-01_space-Other_coordsystem.json": OTHER,
            },
            id="two-electrodes-files",
        ),
        pytest.param([], {"sub-01/sub-01_space-CapTrak_coordsystem.json": CAPTRAK}, id="no-electrodes"),
        pytest.param(
            [],
            {"coordsystem.json": CAPTRAK, "sub-01/eeg/sub-01_space-Aligned_coordsystem.json": OTHER},
            id="no-electrodes-and-no-label",
        ),
        pytest.param(
            [],
            {
                "sub-01/sub-01_coordsystem.json": NO_LANDMARKS,
                "sub-01/sub-01_space-Aligned_coordsystem.json": ALIGNED,
                "sub-01/eeg/sub-01_space-CapTrak_coordsystem.json": CAPTRAK,
            },
            id="no-electrodes-closest-space",
        ),
    ],
)
@pytest.mark.parametrize("name", ["sub-01_task-rest", "sub-01_task-rest_desc-clean"], ids=["raw", "derivative"])
def test_recording_keeps_landmarks_of_shared_coordsystem_files(bids_recording, electrodes, coordsystems, name):
    ds, recording = bids_recording
    if "desc-" in name:
        description = {"Name": "Test", "BIDSVersion": "1.9.0", "DatasetType": "derivative"}
        (ds / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8")
        recording = recording.rename(recording.with_name(f"{name}_eeg.set"))
    for rel, fields in coordsystems.items():
        (ds / rel).write_text(json.dumps(fields), encoding="utf-8")
    chanlocs = pop_loadset(str(recording))["chanlocs"]
    tables = {"sub-01_task-rest_channels.tsv": ["name\ttype\tunits", *(f"{c['labels']}\tEEG\tuV" for c in chanlocs)]}
    for table in electrodes:
        tables[table] = ["name\tx\ty\tz", *(f"{c['labels']}\t{c['X']}\t{c['Y']}\t{c['Z']}" for c in chanlocs)]
    for table, rows in tables.items():
        (recording.parent / table).write_text("\n".join(rows), encoding="utf-8")
    options = dict(
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
    )
    derivatives = ds / "derivatives" / "eegprep"
    written = derivatives / f"sub-01/eeg/{name}_coordsystem.json"

    for _run in ("fresh", "from the cleaned file"):
        (result,) = bids_preproc(str(ds), ReturnData=True, **options)
        assert result is not None
        assert list(derivatives.rglob("*coordsystem.json")) == [written]
        fields = json.loads(written.read_text(encoding="utf-8"))
        assert (fields["EEGCoordinateSystem"], fields["EEGCoordinateUnits"]) == ("EEGLAB", "mm")
        assert fields["AnatomicalLandmarkCoordinates"] == LANDMARKS
        assert fields["AnatomicalLandmarkCoordinateSystem"] == "CapTrak"
        assert fields["AnatomicalLandmarkCoordinateUnits"] == "m"
        assert fields["AnatomicalLandmarkCoordinateSystemDescription"] == "RAS"
        assert fields["IntendedFor"] == CAPTRAK["IntendedFor"]
        assert "FiducialsCoordinates" not in fields
        written.unlink()
        for final in derivatives.rglob("*desc-final*"):
            final.unlink()


def test_coordsystem_file_of_another_acquisition_is_not_used(bids_recording):
    ds, recording = bids_recording
    wet = recording.with_name("sub-01_acq-wet_task-rest_eeg.set")
    pop_saveset(pop_loadset(str(recording)), str(wet))
    (ds / "sub-01/eeg/sub-01_acq-wet_coordsystem.json").write_text(json.dumps(CAPTRAK), encoding="utf-8")
    unused = "sub-01/sub-01_acq-dry_coordsystem.json"
    (ds / unused).write_text(json.dumps(OTHER), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    derivatives = ds / "derivatives" / "eegprep"
    found = {
        p.relative_to(derivatives).as_posix(): json.loads(p.read_text(encoding="utf-8"))
        for p in derivatives.rglob("*coordsystem.json")
    }
    plain_file, wet_file = (f"sub-01/eeg/sub-01_{name}_coordsystem.json" for name in ("task-rest", "acq-wet_task-rest"))
    assert set(found) == {plain_file, wet_file, unused}
    assert "AnatomicalLandmarkCoordinates" not in found[plain_file]
    assert found[wet_file]["AnatomicalLandmarkCoordinates"] == LANDMARKS
    assert found[unused] == OTHER


@pytest.mark.parametrize(
    "subject_frame, expected_frame",
    [
        pytest.param({}, ("CapTrak", "m", "RAS"), id="inherited"),
        pytest.param(
            {"EEGCoordinateSystem": "CapTrak", "EEGCoordinateUnits": "m"}, ("CapTrak", "m", "RAS"), id="repeated"
        ),
        pytest.param({"EEGCoordinateSystem": "CTF", "EEGCoordinateUnits": "cm"}, ("CTF", "cm", None), id="eeg"),
        pytest.param(
            {"AnatomicalLandmarkCoordinateSystem": "CTF", "AnatomicalLandmarkCoordinateUnits": "cm"},
            ("CTF", "cm", None),
            id="landmarks",
        ),
        pytest.param({"MEGCoordinateSystem": "CTF", "MEGCoordinateUnits": "cm"}, ("CTF", "cm", None), id="meg"),
    ],
)
def test_subject_landmarks_override_those_of_the_dataset(bids_recording, subject_frame, expected_frame):
    ds, _ = bids_recording
    dataset = CAPTRAK | {"AnatomicalLandmarkCoordinates": {"NAS": [0, 0.083, 0]}}
    subject = {"AnatomicalLandmarkCoordinates": LANDMARKS, **subject_frame}
    (ds / "coordsystem.json").write_text(json.dumps(dataset), encoding="utf-8")
    (ds / "sub-01/sub-01_coordsystem.json").write_text(json.dumps(subject), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    written = ds / "derivatives/eegprep/sub-01/eeg/sub-01_task-rest_coordsystem.json"
    fields = json.loads(written.read_text(encoding="utf-8"))
    assert fields["AnatomicalLandmarkCoordinates"] == LANDMARKS
    parts = ("System", "Units", "SystemDescription")
    assert tuple(fields.get(f"AnatomicalLandmarkCoordinate{part}") for part in parts) == expected_frame
    assert fields["IntendedFor"] == CAPTRAK["IntendedFor"]


@pytest.mark.parametrize(
    "repeated",
    [(), ("EEGCoordinateSystem",), ("EEGCoordinateUnits",), ("EEGCoordinateSystem", "EEGCoordinateUnits")],
    ids=["inherited", "system", "units", "system-and-units"],
)
@pytest.mark.parametrize(
    "shared",
    [
        pytest.param({"space-CapTrak_": CAPTRAK_FRAME, "space-Aligned_": OTHER}, id="two-spaces"),
        pytest.param({"": CAPTRAK_FRAME}, id="no-space-label"),
        pytest.param({"": CAPTRAK_FRAME, "sub-01/eeg/sub-01_": NO_LANDMARKS}, id="closer-frame"),
    ],
)
def test_subject_landmarks_of_a_space_inherit_its_frame(bids_recording, shared, repeated):
    ds, _ = bids_recording
    for label, fields in shared.items():
        (ds / f"{label}coordsystem.json").write_text(json.dumps(fields), encoding="utf-8")
    subject = {"AnatomicalLandmarkCoordinates": LANDMARKS, **{field: CAPTRAK_FRAME[field] for field in repeated}}
    (ds / "sub-01/sub-01_space-CapTrak_coordsystem.json").write_text(json.dumps(subject), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    written = ds / "derivatives/eegprep/sub-01/eeg/sub-01_task-rest_coordsystem.json"
    fields = json.loads(written.read_text(encoding="utf-8"))
    assert fields["AnatomicalLandmarkCoordinates"] == LANDMARKS
    assert fields["AnatomicalLandmarkCoordinateSystem"] == "CapTrak"
    assert fields["AnatomicalLandmarkCoordinateUnits"] == "m"


@pytest.mark.parametrize("dataset_type", ["raw", "derivative"])
@pytest.mark.parametrize("electrodes", [False, True], ids=["no-electrodes", "electrodes"])
@pytest.mark.parametrize("labels", [("_desc-cleaned#5d37ed2d", "_desc-cleaned#dd6cd8fc"), ("", "_desc-final")])
def test_coordsystem_file_of_another_desc_label_is_not_used(bids_recording, dataset_type, electrodes, labels):
    ds, recording = bids_recording
    description = {"Name": "Test", "BIDSVersion": "1.9.0", "DatasetType": dataset_type}
    (ds / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8")
    eeg = pop_loadset(str(recording))
    recording.unlink()
    names = [f"sub-01_task-rest{label}" for label in labels]
    for name in names:
        pop_saveset(eeg, str(recording.with_name(f"{name}_eeg.set")))
    chanlocs = eeg["chanlocs"]
    channels = "\n".join(["name\ttype\tunits", *(f"{c['labels']}\tEEG\tuV" for c in chanlocs)])
    recording.with_name("sub-01_task-rest_channels.tsv").write_text(channels, encoding="utf-8")
    if electrodes:
        rows = ["name\tx\ty\tz", *(f"{c['labels']}\t{c['X']}\t{c['Y']}\t{c['Z']}" for c in chanlocs)]
        recording.with_name("sub-01_electrodes.tsv").write_text("\n".join(rows), encoding="utf-8")
    unmatched = "sub-01_task-rest_desc-other_coordsystem.json"
    recording.with_name(unmatched).write_text(json.dumps(OTHER), encoding="utf-8")
    sidecar = recording.with_name(f"{names[1]}_coordsystem.json")
    sidecar.write_text(json.dumps(CAPTRAK), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    folder = ds / "derivatives/eegprep/sub-01/eeg"
    found = {p.name: json.loads(p.read_text(encoding="utf-8")) for p in folder.glob("*coordsystem.json")}
    assert set(found) == {unmatched, *(f"{name}_coordsystem.json" for name in names)}
    assert found[unmatched] == OTHER
    assert "AnatomicalLandmarkCoordinates" not in found[f"{names[0]}_coordsystem.json"]
    assert found[f"{names[1]}_coordsystem.json"]["AnatomicalLandmarkCoordinates"] == LANDMARKS


@pytest.mark.parametrize("electrodes", [False, True], ids=["no-electrodes", "electrodes"])
@pytest.mark.parametrize(
    "coordsystems, expected",
    [
        pytest.param({"_space-CapTrak": CAPTRAK}, LANDMARKS, id="own-space"),
        pytest.param({"_space-CapTrak": CAPTRAK, "_space-Aligned": OTHER}, LANDMARKS, id="two-spaces"),
        pytest.param({"_space-Aligned": OTHER}, None, id="another-space"),
        pytest.param({"": CAPTRAK, "_space-Aligned": OTHER}, LANDMARKS, id="no-space-label"),
        pytest.param(
            {"": NO_LANDMARKS, "_space-CapTrak": CAPTRAK},
            LANDMARKS,
            id="own-space-and-no-label",
        ),
    ],
)
def test_coordsystem_file_of_another_space_is_not_used(bids_recording, coordsystems, expected, electrodes):
    ds, recording = bids_recording
    description = {"Name": "Test", "BIDSVersion": "1.9.0", "DatasetType": "derivative"}
    (ds / "dataset_description.json").write_text(json.dumps(description), encoding="utf-8")
    recording = recording.rename(recording.with_name("sub-01_task-rest_space-CapTrak_eeg.set"))
    folder = "sub-01/eeg" if electrodes else "sub-01"
    for label, fields in coordsystems.items():
        (ds / folder / f"sub-01{label}_coordsystem.json").write_text(json.dumps(fields), encoding="utf-8")
    if electrodes:
        chanlocs = pop_loadset(str(recording))["chanlocs"]
        channels = "\n".join(["name\ttype\tunits", *(f"{c['labels']}\tEEG\tuV" for c in chanlocs)])
        recording.with_name("sub-01_space-CapTrak_channels.tsv").write_text(channels, encoding="utf-8")
        rows = ["name\tx\ty\tz", *(f"{c['labels']}\t{c['X']}\t{c['Y']}\t{c['Z']}" for c in chanlocs)]
        recording.with_name("sub-01_space-CapTrak_electrodes.tsv").write_text("\n".join(rows), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    derivatives = ds / "derivatives/eegprep"
    found = {
        p.relative_to(derivatives).as_posix(): json.loads(p.read_text(encoding="utf-8"))
        for p in derivatives.rglob("*coordsystem.json")
    }
    fields = found.pop("sub-01/eeg/sub-01_task-rest_space-CapTrak_coordsystem.json")
    assert fields.get("AnatomicalLandmarkCoordinates") == expected
    assert fields.get("AnatomicalLandmarkCoordinateSystem") == (expected and "CapTrak")
    kept = {f"{folder}/sub-01_space-Aligned_coordsystem.json": OTHER} if "_space-Aligned" in coordsystems else {}
    assert found == kept


def test_coordsystem_file_of_another_space_than_the_electrodes_is_not_used(bids_recording):
    ds, recording = bids_recording
    (ds / "sub-01/sub-01_space-Aligned_coordsystem.json").write_text(json.dumps(ALIGNED), encoding="utf-8")
    chanlocs = pop_loadset(str(recording))["chanlocs"]
    channels = "\n".join(["name\ttype\tunits", *(f"{c['labels']}\tEEG\tuV" for c in chanlocs)])
    recording.with_name("sub-01_task-rest_channels.tsv").write_text(channels, encoding="utf-8")
    rows = ["name\tx\ty\tz", *(f"{c['labels']}\t{c['X']}\t{c['Y']}\t{c['Z']}" for c in chanlocs)]
    recording.with_name("sub-01_space-CapTrak_electrodes.tsv").write_text("\n".join(rows), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    written = ds / "derivatives/eegprep/sub-01/eeg/sub-01_task-rest_coordsystem.json"
    fields = json.loads(written.read_text(encoding="utf-8"))
    assert set(fields) == {"EEGCoordinateSystem", "EEGCoordinateUnits", "EEGCoordinateSystemDescription"}


@pytest.mark.parametrize(
    "apply_chanlocs, system, unit, landmarks",
    [(False, "CTF", "cm", {"NAS": [9, 0, 0]}), (True, "CapTrak", "m", LANDMARKS)],
)
def test_unused_electrodes_file_does_not_choose_the_space(bids_recording, apply_chanlocs, system, unit, landmarks):
    ds, recording = bids_recording
    ctf = {
        "EEGCoordinateSystem": "CTF",
        "EEGCoordinateUnits": "cm",
        "AnatomicalLandmarkCoordinates": {"NAS": [9, 0, 0]},
    }
    (ds / "coordsystem.json").write_text(json.dumps(ctf), encoding="utf-8")
    recording.with_name("sub-01_space-CapTrak_coordsystem.json").write_text(json.dumps(CAPTRAK), encoding="utf-8")
    chanlocs = pop_loadset(str(recording))["chanlocs"]
    channels = "\n".join(["name\ttype\tunits", *(f"{c['labels']}\tEEG\tuV" for c in chanlocs)])
    recording.with_name("sub-01_task-rest_channels.tsv").write_text(channels, encoding="utf-8")
    rows = ["name\tx\ty\tz", *(f"{c['labels']}\t{c['X']}\t{c['Y']}\t{c['Z']}" for c in chanlocs)]
    recording.with_name("sub-01_electrodes.tsv").write_text("\n".join(rows), encoding="utf-8")

    bids_preproc(
        str(ds),
        ApplyChanlocs=apply_chanlocs,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    written = ds / "derivatives/eegprep/sub-01/eeg/sub-01_task-rest_coordsystem.json"
    fields = json.loads(written.read_text(encoding="utf-8"))
    assert fields["AnatomicalLandmarkCoordinates"] == landmarks
    assert fields["AnatomicalLandmarkCoordinateSystem"] == system
    assert fields["AnatomicalLandmarkCoordinateUnits"] == unit


def test_coordsystem_file_of_another_run_only_fills_in(bids_recording):
    ds, recording = bids_recording
    eeg = pop_loadset(str(recording))
    recording.unlink()
    for run in ("01", "02"):
        pop_saveset(eeg, str(recording.with_name(f"sub-01_task-rest_run-{run}_eeg.set")))
    chanlocs = eeg["chanlocs"]
    channels = "\n".join(["name\ttype\tunits", *(f"{c['labels']}\tEEG\tuV" for c in chanlocs)])
    recording.with_name("sub-01_task-rest_channels.tsv").write_text(channels, encoding="utf-8")
    rows = ["name\tx\ty\tz", *(f"{c['labels']}\t{c['X']}\t{c['Y']}\t{c['Z']}" for c in chanlocs)]
    recording.with_name("sub-01_electrodes.tsv").write_text("\n".join(rows), encoding="utf-8")
    first_run = OTHER | {"FiducialsCoordinates": {"NAS": [1, 2, 3]}}
    recording.with_name("sub-01_run-01_coordsystem.json").write_text(json.dumps(first_run), encoding="utf-8")
    (ds / "sub-01/sub-01_coordsystem.json").write_text(json.dumps(CAPTRAK), encoding="utf-8")

    bids_preproc(
        str(ds),
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        NumJobs=1,
        ReturnData=False,
    )

    folder = ds / "derivatives/eegprep/sub-01/eeg"
    fields = json.loads((folder / "sub-01_task-rest_run-02_coordsystem.json").read_text(encoding="utf-8"))
    assert fields["AnatomicalLandmarkCoordinates"] == LANDMARKS
    assert (fields["AnatomicalLandmarkCoordinateSystem"], fields["AnatomicalLandmarkCoordinateUnits"]) == (
        "CapTrak",
        "m",
    )
    assert fields["FiducialsCoordinates"] == {"NAS": [1, 2, 3]}
    assert (fields["FiducialsCoordinateSystem"], fields["FiducialsCoordinateUnits"]) == ("Other", "cm")


def test_only_modalities_without_match_warns(bids_recording, caplog):
    ds, recording = bids_recording
    eeg = pop_loadset(str(recording))
    for channel in eeg["chanlocs"]:
        channel["type"] = "EEG"
    eeg["chanlocs"][-2]["type"] = "EOG"
    eeg["chanlocs"][-1]["type"] = "MISC"
    pop_saveset(eeg, str(recording))
    out = ds / "derivatives" / "eegprep"

    with caplog.at_level(logging.WARNING):
        result = bids_preproc(
            str(recording),
            OutputDir=str(out),
            NumJobs=1,
            OnlyModalities=["EGG"],
            ReturnData=True,
            Highpass="off",
            FlatlineCriterion="off",
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )

    warnings = [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "OnlyModalities" in r.getMessage()
    ]
    assert len(warnings) == 1
    assert "EGG" in warnings[0]
    assert result["nbchan"] == 32
    (report_path,) = out.rglob("*desc-report*_eeg.json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["Errors"] == []
    assert report["ChannelSelection"]["Applied"] is False
    assert report["ChannelSelection"]["Reason"] == warnings[0]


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


def _dataset_with_cleaned_file(tmp_path):
    pytest.importorskip("bids")
    root = tmp_path / "ds"
    (root / "sub-01" / "eeg").mkdir(parents=True)
    (root / "README").write_text("Sample EEG recording")
    EEG = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60])
    pop_saveset(EEG, str(root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"))

    bids_preproc(str(root), NumJobs=1)
    (cleaned,) = (root / "derivatives").rglob("*desc-cleaned*.set")
    for final in (root / "derivatives").rglob("*desc-final*.set"):
        final.unlink()
    return root, cleaned


def test_truncated_cleaned_file_is_recomputed(tmp_path):
    root, cleaned = _dataset_with_cleaned_file(tmp_path)
    intact = cleaned.read_bytes()
    cleaned.write_bytes(intact[: len(intact) // 2])

    (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)

    assert result is not None
    assert pop_loadset(str(cleaned))["data"].shape[0] > 0
    assert list((root / "derivatives").rglob("*desc-final*.set"))


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize(("suffix", "halve_set"), [(".set", False), (".fdt", False), (".fdt", True)])
def test_cleaned_file_without_read_access_is_kept(tmp_path, suffix, halve_set):
    root, cleaned = _dataset_with_cleaned_file(tmp_path)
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
def test_unused_fdt_without_read_access_does_not_block_the_cleaned_file(tmp_path):
    root, cleaned = _dataset_with_cleaned_file(tmp_path)
    pop_saveset(pop_loadset(str(cleaned)), str(cleaned), savemode="onefile")
    unused = cleaned.with_suffix(".fdt")
    unused.chmod(0)

    (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)

    assert result is not None
    assert unused.stat().st_mode & 0o777 == 0


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="file locks were only checked on macOS and Linux")
@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
@pytest.mark.skipif(os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE", reason="HDF5 locking disabled")
@pytest.mark.parametrize(("removed", "stage"), [("desc-picard", "ICA"), ("desc-cleaned", "CleanArtifacts")])
def test_reprocessing_keeps_iclabel_open_in_another_process(tmp_path, removed, stage):
    pytest.importorskip("onnxruntime")
    root, cleaned = _dataset_with_cleaned_file(tmp_path)
    options = dict(NumJobs=1, WithICLabel=True, MinimizeDiskUsage=False, ReturnData=True)
    bids_preproc(str(root), **options)
    folder = cleaned.parent
    (iclabel,) = folder.glob("*desc-iclabel*.set")
    pop_saveset(pop_loadset(str(iclabel)), str(iclabel), version="7.3")
    for desc in ("desc-final", removed):
        (path,) = folder.glob(f"*{desc}*.set")
        path.unlink()
        path.with_suffix(".fdt").unlink()
    inodes = {path: path.stat().st_ino for path in folder.iterdir() if path.suffix in (".set", ".fdt")}

    with dataset_open_in_another_process(iclabel):
        (result,) = bids_preproc(str(root), SkipIfPresent=True, **options)

    assert result is None
    for path, inode in inodes.items():
        assert path.stat().st_ino == inode
    (report,) = folder.glob("*desc-report*.json")
    step = json.loads(report.read_text(encoding="utf-8"))[stage]
    assert step["Applied"] == "Error"
    assert "open in another program" in step["Error"]["Message"]
    with h5py.File(iclabel) as file:
        assert file.attrs["edited"] == 1

    (result,) = bids_preproc(str(root), SkipIfPresent=True, **options)
    assert result is not None


def _mark_fdt_and_remove_set(cleaned):
    samples = cleaned.with_suffix(".fdt")
    cleaned.unlink()
    original = samples.read_bytes()
    marked = bytes([original[0] ^ 0xFF]) + original[1:]
    samples.write_bytes(marked)
    return samples, marked


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
def test_protected_fdt_is_kept_when_cleaned_set_is_missing(tmp_path):
    root, cleaned = _dataset_with_cleaned_file(tmp_path)
    samples, marked = _mark_fdt_and_remove_set(cleaned)
    inode = samples.stat().st_ino
    samples.chmod(0)
    try:
        if os.access(samples, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)
        assert result is None
        assert samples.stat().st_mode & 0o777 == 0
        assert samples.stat().st_ino == inode
    finally:
        samples.chmod(0o600)
    assert samples.read_bytes() == marked
    (report,) = (root / "derivatives").rglob("*desc-report*.json")
    assert samples.name in json.loads(report.read_text())["Errors"][0]["Message"]


def test_readable_fdt_without_cleaned_set_is_recomputed(tmp_path):
    root, cleaned = _dataset_with_cleaned_file(tmp_path)
    samples, marked = _mark_fdt_and_remove_set(cleaned)

    (result,) = bids_preproc(str(root), NumJobs=1, SkipIfPresent=True, ReturnData=True)

    assert result is not None
    assert cleaned.exists()
    assert samples.read_bytes() != marked


def _strict_json(path):
    def reject(token):
        raise ValueError(f"Invalid JSON number {token}")

    return json.loads(path.read_text(encoding="utf-8"), parse_constant=reject)


def test_truncated_final_file_is_recomputed(tmp_path):
    pytest.importorskip("bids")
    root = tmp_path / "ds"
    root.mkdir()
    (root / "README").write_text("Sample EEG recording")
    EEG = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60])
    for sub in ("sub-01", "sub-02"):
        (root / sub / "eeg").mkdir(parents=True)
        pop_saveset(EEG, str(root / sub / "eeg" / f"{sub}_task-rest_eeg.set"))

    bids_preproc(str(root), NumJobs=1)
    final_1, _ = sorted((root / "derivatives").rglob("*desc-final*.set"))
    expected = pop_loadset(str(final_1))["data"]
    intact = final_1.read_bytes()
    final_1.write_bytes(intact[: len(intact) // 2])

    results = bids_preproc(str(root), NumJobs=1, ReturnData=True)

    assert len(results) == 2
    assert all(result is not None for result in results)
    np.testing.assert_array_equal(results[0]["data"], expected)
    np.testing.assert_array_equal(pop_loadset(str(final_1))["data"], expected)


def _dataset_with_final_file(tmp_path, **options):
    pytest.importorskip("bids")
    root = tmp_path / "ds"
    source = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    source.parent.mkdir(parents=True)
    (root / "README").write_text("Sample EEG recording")
    pop_saveset(pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60]), str(source))
    bids_preproc(str(root), NumJobs=1, **options)
    (final,) = (root / "derivatives").rglob("*desc-final*.set")
    return root, final


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize(("suffix", "halve_set"), [(".set", False), (".fdt", False), (".fdt", True)])
def test_final_file_without_read_access_is_kept(tmp_path, suffix, halve_set):
    root, final = _dataset_with_final_file(tmp_path)
    if halve_set:
        final.write_bytes(final.read_bytes()[: final.stat().st_size // 2])
    contents = {path: path.read_bytes() for path in (final, final.with_suffix(".fdt"))}
    protected = final.with_suffix(suffix)
    protected.chmod(0)

    with pytest.raises(PermissionError):
        bids_preproc(str(root), NumJobs=1, ReturnData=True)

    assert protected.stat().st_mode & 0o777 == 0
    protected.chmod(0o600)
    assert {path: path.read_bytes() for path in contents} == contents


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
def test_unused_fdt_without_read_access_does_not_block_the_final_file(tmp_path):
    root, final = _dataset_with_final_file(tmp_path)
    pop_saveset(pop_loadset(str(final)), str(final), savemode="onefile")
    unused = final.with_suffix(".fdt")
    unused.chmod(0)

    (result,) = bids_preproc(str(root), NumJobs=1, ReturnData=True)

    assert result is not None
    assert unused.stat().st_mode & 0o777 == 0


@pytest.mark.skipif(os.name == "nt", reason="file locks were only checked on macOS and Linux")
def test_final_file_open_in_another_process_is_kept(tmp_path):
    root, final = _dataset_with_final_file(tmp_path)
    pop_saveset(pop_loadset(str(final)), str(final), version="7.3")
    samples_id = final.with_suffix(".fdt").stat().st_ino

    with dataset_open_in_another_process(final):
        with pytest.raises(PermissionError):
            bids_preproc(str(root), NumJobs=1, ReturnData=True)

    with h5py.File(final) as file:
        assert file.attrs["edited"] == 1
    assert final.with_suffix(".fdt").stat().st_ino == samples_id


@pytest.mark.skipif(os.name == "nt", reason="file locks were only checked on macOS and Linux")
@pytest.mark.skipif(os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE", reason="HDF5 locking disabled")
def test_intermediate_file_open_in_another_process_is_kept(bids_recording, tmp_path, caplog):
    ds, recording = bids_recording
    stages = tmp_path / "stages"
    options = dict(
        NumJobs=1,
        SkipIfPresent=False,
        ReturnData=True,
        SaveIntermediateStages=True,
        IntermediateDir=str(stages),
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )
    expected = bids_preproc(str(recording), **options)["data"]
    (stage,) = stages.glob("*_stage01_import_py.set")
    pop_saveset(pop_loadset(str(stage)), str(stage), version="7.3")
    stage_id = stage.stat().st_ino
    samples = stage.with_suffix(".fdt")
    samples_id = samples.stat().st_ino

    with dataset_open_in_another_process(stage):
        result = bids_preproc(str(recording), **options)

    assert result is not None
    np.testing.assert_array_equal(result["data"], expected)
    assert stage.stat().st_ino == stage_id
    assert samples.stat().st_ino == samples_id
    with h5py.File(stage) as file:
        assert file.attrs["edited"] == 1
    assert any(str(stage) in message and "open in another program" in message for message in caplog.messages)
    (report,) = ds.rglob("*desc-report*_eeg.json")
    assert json.loads(report.read_text())["Errors"] == []

    bids_preproc(str(recording), **options)
    assert not h5py.is_hdf5(stage)


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize("protected", [True, False])
def test_intermediate_samples_without_set(bids_recording, tmp_path, caplog, protected):
    ds, recording = bids_recording
    stages = tmp_path / "stages"
    stages.mkdir()
    samples = stages / "sub-01_task-rest_eeg_stage14_reref_py.fdt"
    samples.write_bytes(b"protected")
    inode = samples.stat().st_ino
    stage = samples.with_suffix(".set")
    try:
        if protected:
            samples.chmod(0)
            if os.access(samples, os.R_OK):
                pytest.skip("Current user can read files with mode 000")

        result = bids_preproc(
            str(recording),
            NumJobs=1,
            SkipIfPresent=True,
            ReturnData=True,
            SaveIntermediateStages=True,
            IntermediateDir=str(stages),
            ChannelCriterion="off",
            LineNoiseCriterion="off",
            BurstCriterion="off",
            WindowCriterion="off",
        )
        saved = samples.stat()
    finally:
        if protected:
            samples.chmod(0o600)

    assert result is not None
    (report,) = ds.rglob("*desc-report*_eeg.json")
    assert json.loads(report.read_text())["Errors"] == []
    if protected:
        assert saved.st_ino == inode
        assert saved.st_mode & 0o777 == 0
        assert samples.read_bytes() == b"protected"
        assert not stage.exists()
        assert sum(str(samples) in msg and "Permission denied" in msg for msg in caplog.messages) == 1
    else:
        assert stage.exists()
        np.testing.assert_array_equal(pop_loadset(str(stage))["data"], result["data"])


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.parametrize(("stage", "rebuilt"), [("desc-cleaned", False), ("desc-epoch", True)])
def test_repair_of_the_final_file_keeps_protected_earlier_files(tmp_path, stage, rebuilt):
    epochs = dict(EpochEvents=["square"], EpochLimits=(-0.2, 0.5))
    root, final = _dataset_with_final_file(tmp_path, **epochs)
    expected = pop_loadset(str(final))["data"]
    final.write_bytes(final.read_bytes()[: final.stat().st_size // 2])
    protected = final.with_name(final.name.replace("desc-final", stage)).with_suffix(".fdt")
    samples = np.fromfile(protected, dtype="<f4")
    samples[0] = 123.25
    samples.tofile(protected)
    protected.chmod(0)

    (result,) = bids_preproc(str(root), NumJobs=1, ReturnData=True, **epochs)

    assert protected.stat().st_mode & 0o777 == 0
    protected.chmod(0o600)
    np.testing.assert_array_equal(np.fromfile(protected, dtype="<f4"), samples)
    assert (result is not None) == rebuilt
    if rebuilt:
        np.testing.assert_array_equal(result["data"], expected)
        np.testing.assert_array_equal(pop_loadset(str(final))["data"], expected)


@pytest.mark.parametrize("return_data", [True, False])
def test_missing_final_samples_are_restored_without_rewriting_the_epoch_file(tmp_path, return_data):
    epochs = dict(EpochEvents=["square"], EpochLimits=(-0.2, 0.5))
    root, final = _dataset_with_final_file(tmp_path, **epochs)
    expected = pop_loadset(str(final))["data"]
    epoch = final.with_name(final.name.replace("desc-final", "desc-epoch"))
    epoch_time = epoch.stat().st_mtime_ns
    final.with_suffix(".fdt").unlink()

    bids_preproc(str(root), NumJobs=1, ReturnData=return_data, **epochs)

    np.testing.assert_array_equal(pop_loadset(str(final))["data"], expected)
    assert epoch.stat().st_mtime_ns == epoch_time


def test_repair_that_recomputes_cleaning_writes_the_epoch_file_again(tmp_path):
    epochs = dict(EpochEvents=["square"], EpochLimits=(-0.2, 0.5))
    root, final = _dataset_with_final_file(tmp_path, **epochs)
    expected = pop_loadset(str(final))["data"]
    epoch = final.with_name(final.name.replace("desc-final", "desc-epoch"))
    expected_epochs = pop_loadset(str(epoch))["data"]
    for damaged in (final, final.with_name(final.name.replace("desc-final", "desc-cleaned"))):
        damaged.write_bytes(damaged.read_bytes()[: damaged.stat().st_size // 2])

    (result,) = bids_preproc(str(root), NumJobs=1, ReturnData=True, **epochs)

    np.testing.assert_array_equal(result["data"], expected)
    assert epoch.exists() and epoch.with_suffix(".fdt").exists()
    np.testing.assert_array_equal(pop_loadset(str(epoch))["data"], expected_epochs)


def _prepare_bids_dataset(root):
    (root / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}), encoding="utf-8")
    eeg_dir = root / "sub-01" / "eeg"
    eeg_dir.mkdir(parents=True)
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(eeg_dir / "sub-01_task-rest_eeg.set"))
    output = root / "derivatives" / "eegprep"
    output.mkdir(parents=True)
    return output / "sub-01" / "eeg"


def _create_60s_bids_dataset(tmp_path):
    pytest.importorskip("bids")
    root = tmp_path / "ds"
    (root / "sub-01" / "eeg").mkdir(parents=True)
    (root / "README").write_text("Sample EEG recording", encoding="utf-8")
    eeg = pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), time=[0, 60])
    pop_saveset(eeg, str(root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"))
    return root


def _remove_set_and_flip_fdt(set_path):
    samples = set_path.with_suffix(".fdt")
    set_path.unlink()
    original = samples.read_bytes()
    marked = bytes([original[0] ^ 0xFF]) + original[1:]
    samples.write_bytes(marked)
    return samples, marked


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
@pytest.mark.parametrize(
    ("stage_desc", "options", "error_stage"),
    [
        ("desc-picard", {"WithICA": True, "ICAAlgorithm": "picard"}, "ICA"),
        ("desc-iclabel", {"WithICLabel": True, "ICAAlgorithm": "picard"}, "ICLabel"),
        ("desc-epoch", {"EpochEvents": [], "EpochLimits": (-0.2, 0.5)}, "Epoching"),
        ("desc-final", {"WithInterp": True, "CommonAverageReference": False}, "ChannelInterp"),
        ("desc-final", {}, "CommonAverageReference"),
    ],
)
def test_protected_later_stage_fdt_is_kept_when_set_is_missing(tmp_path, stage_desc, options, error_stage):
    if options.get("ICAAlgorithm") == "picard":
        pytest.importorskip("picard")
    if options.get("WithICLabel"):
        pytest.importorskip("onnxruntime")
    root = _create_60s_bids_dataset(tmp_path)
    common = dict(NumJobs=1, BurstCriterion="off", WindowCriterion="off", **options)

    bids_preproc(str(root), **common)
    (report_path,) = (root / "derivatives").rglob("*desc-report*.json")
    first_clean = json.loads(report_path.read_text(encoding="utf-8"))["CleanArtifacts"]
    (stage_set,) = (root / "derivatives").rglob(f"*{stage_desc}*.set")
    samples, marked = _remove_set_and_flip_fdt(stage_set)
    inode = samples.stat().st_ino
    samples.chmod(0)
    try:
        if os.access(samples, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **common)
        assert result is None
        assert samples.stat().st_mode & 0o777 == 0
        assert samples.stat().st_ino == inode
        second_report = json.loads(report_path.read_text(encoding="utf-8"))
        assert samples.name in second_report["Errors"][-1]["Message"]
        assert second_report[error_stage]["Applied"] == "Error"
        assert second_report["CleanArtifacts"] == first_clean
    finally:
        if samples.exists():
            samples.chmod(0o600)
    assert samples.read_bytes() == marked

    (recovered,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **common)
    assert recovered is not None
    assert stage_set.exists()
    assert samples.read_bytes() != marked


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
def test_protected_unwritten_ica_fdt_does_not_block_iclabel(tmp_path):
    pytest.importorskip("picard")
    pytest.importorskip("onnxruntime")
    root = _create_60s_bids_dataset(tmp_path)
    protected = root / "derivatives" / "eegprep" / "sub-01" / "eeg" / "sub-01_task-rest_desc-picard_eeg.fdt"
    protected.parent.mkdir(parents=True)
    marked = b"protected-ica-samples"
    protected.write_bytes(marked)
    inode = protected.stat().st_ino
    protected.chmod(0)
    try:
        if os.access(protected, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(
            str(root),
            NumJobs=1,
            BurstCriterion="off",
            WindowCriterion="off",
            WithICLabel=True,
            ICAAlgorithm="picard",
            SkipIfPresent=True,
            ReturnData=True,
        )
        assert result is not None
        assert not protected.with_suffix(".set").exists()
        assert protected.stat().st_mode & 0o777 == 0
        assert protected.stat().st_ino == inode
    finally:
        if protected.exists():
            protected.chmod(0o600)
    assert protected.read_bytes() == marked


@contextlib.contextmanager
def _read_denied(path):
    if os.name == "nt":
        user = os.environ["USERNAME"]
        deny, restore = ["/deny", f"{user}:(RD)"], ["/remove:d", user]
        subprocess.run(["icacls", str(path), *deny], check=True, capture_output=True)
    else:
        path.chmod(0)
    try:
        yield
    finally:
        if path.exists():
            if os.name == "nt":
                subprocess.run(["icacls", str(path), *restore], check=True, capture_output=True)
            else:
                path.chmod(0o600)


@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
@pytest.mark.parametrize("halve_set", [False, True])
def test_protected_final_files_are_kept_when_cleaning_runs_again(tmp_path, halve_set):
    root = _create_60s_bids_dataset(tmp_path)
    common = dict(NumJobs=1, BurstCriterion="off", WindowCriterion="off")
    bids_preproc(str(root), **common)
    (final_set,) = (root / "derivatives").rglob("*desc-final*.set")
    (clean_set,) = (root / "derivatives").rglob("*desc-cleaned*.set")
    samples = final_set.with_suffix(".fdt")
    if halve_set:
        final_set.write_bytes(final_set.read_bytes()[: final_set.stat().st_size // 2])
    before = final_set.read_bytes(), samples.read_bytes()
    clean_set.unlink()
    with _read_denied(samples):
        if os.name != "nt" and os.access(samples, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), SkipIfPresent=True, ReturnData=True, **common)
        assert result is None
        assert not clean_set.exists()
    assert (final_set.read_bytes(), samples.read_bytes()) == before
    (report_path,) = (root / "derivatives").rglob("*desc-report*.json")
    assert samples.name in json.loads(report_path.read_text(encoding="utf-8"))["Errors"][-1]["Message"]


@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
def test_protected_samples_shared_by_cleaned_and_final_file_are_kept(tmp_path):
    root = _create_60s_bids_dataset(tmp_path)
    options = dict(NumJobs=1, ReturnData=True, BurstCriterion="off", WindowCriterion="off", FinalDesc="desc-final")
    (first,) = bids_preproc(str(root), **options)
    (final_set,) = (root / "derivatives").rglob("*desc-final*.set")
    samples, marked = _remove_set_and_flip_fdt(final_set)
    with _read_denied(samples):
        if os.name != "nt" and os.access(samples, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), SkipIfPresent=True, **options)
        assert result is None
    assert samples.read_bytes() == marked
    assert not final_set.exists()

    (retry,) = bids_preproc(str(root), SkipIfPresent=True, **options)

    np.testing.assert_array_equal(retry["data"], first["data"])


@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
@pytest.mark.parametrize("savemode", ["twofiles", "onefile"])
def test_epochs_are_not_saved_when_the_final_file_is_protected(tmp_path, savemode):
    root = _create_60s_bids_dataset(tmp_path)
    options = dict(
        NumJobs=1,
        ReturnData=True,
        BurstCriterion="off",
        WindowCriterion="off",
        EpochEvents=["square"],
        EpochLimits=(-0.2, 0.5),
    )
    (first,) = bids_preproc(str(root), **options)
    (clean_set, epoch_set, final_set) = (
        next((root / "derivatives").rglob(f"*{desc}*.set")) for desc in ("desc-cleaned", "desc-epoch", "desc-final")
    )
    pop_saveset(pop_select(pop_loadset(str(clean_set)), time=[0, 30]), str(clean_set), savemode=savemode)
    epoch_set.unlink()
    with _read_denied(final_set.with_suffix(".fdt")):
        if os.name != "nt" and os.access(final_set.with_suffix(".fdt"), os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), SkipIfPresent=True, **options)
        assert result is None
    assert not epoch_set.exists()
    assert pop_loadset(str(final_set))["trials"] == first["trials"]

    (retry,) = bids_preproc(str(root), SkipIfPresent=True, **options)

    assert retry["trials"] < first["trials"]
    assert retry["trials"] == pop_loadset(str(epoch_set))["trials"]


@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
def test_protected_epoch_fdt_does_not_block_continuous_data_without_valid_epochs(tmp_path):
    root = _create_60s_bids_dataset(tmp_path)
    raw = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    eeg = pop_select(pop_loadset(str(raw)), time=[0, 10])
    # Each epoch of -0.2 to 0.5 s crosses the boundary that follows its event.
    eeg["event"] = [
        {"type": kind, "latency": latency, "duration": duration}
        for kind, latency, duration in [
            ("stim", 300.0, 0.0),
            ("boundary", 304.5, 1.0),
            ("stim", 800.0, 0.0),
            ("boundary", 804.5, 1.0),
        ]
    ]
    pop_saveset(eeg, str(raw))
    options = dict(
        NumJobs=1,
        ReturnData=True,
        BurstCriterion="off",
        WindowCriterion="off",
        EpochEvents=["stim"],
        EpochLimits=(-0.2, 0.5),
    )
    (expected,) = bids_preproc(str(root), **options)
    assert expected["trials"] == 1
    (final_set,) = (root / "derivatives").rglob("*desc-final*.set")
    final_set.unlink()
    protected = final_set.with_name(final_set.name.replace("desc-final", "desc-epoch")).with_suffix(".fdt")
    protected.write_bytes(b"protected epochs")
    with _read_denied(protected):
        if os.name != "nt" and os.access(protected, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), SkipIfPresent=True, **options)

    np.testing.assert_array_equal(result["data"], expected["data"])
    assert final_set.exists()
    assert protected.read_bytes() == b"protected epochs"


@pytest.mark.parametrize("reuse", [False, True])
def test_rerun_rebuilds_epochs_saved_as_desc_final(tmp_path, reuse):
    root = _create_60s_bids_dataset(tmp_path)
    options = dict(
        NumJobs=1,
        ReturnData=True,
        BurstCriterion="off",
        WindowCriterion="off",
        EpochEvents=["square"],
        EpochLimits=(-0.2, 0.5),
        CommonAverageReference=False,
        FinalDesc="desc-final",
    )
    (first,) = bids_preproc(str(root), **options)
    (epoch_set,) = (root / "derivatives").rglob("*desc-final*.set")
    (clean_set,) = (root / "derivatives").rglob("*desc-cleaned*.set")
    if reuse:
        clean_set.unlink()

    (second,) = bids_preproc(str(root), SkipIfPresent=reuse, **options)

    np.testing.assert_array_equal(second["data"], first["data"])
    np.testing.assert_array_equal(pop_loadset(str(epoch_set))["data"], first["data"])


@pytest.mark.slow
@pytest.mark.parametrize(
    "missing",
    [
        ("desc-final",),
        ("desc-epoch",),
        ("desc-picard",),
        ("desc-cleaned",),
        ("desc-picard", "desc-iclabel", "desc-epoch", "desc-final"),
    ],
)
def test_unused_fdt_without_read_access_does_not_block_a_stage(tmp_path, missing):
    pytest.importorskip("picard")
    pytest.importorskip("onnxruntime")
    root = _create_60s_bids_dataset(tmp_path)
    source = root / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    pop_saveset(pop_loadset(str(source)), str(source), savemode="onefile")
    source.with_suffix(".fdt").unlink()
    options = dict(
        NumJobs=1,
        ReturnData=True,
        BurstCriterion="off",
        WindowCriterion="off",
        WithICLabel=True,
        ICAAlgorithm="picard",
        MinimizeDiskUsage=False,
        EpochEvents=["square"],
        EpochLimits=(-0.2, 0.5),
    )
    (first,) = bids_preproc(str(root), **options)
    stages = {
        stage: next((root / "derivatives").rglob(f"*{stage}*.set"))
        for stage in ("desc-cleaned", "desc-picard", "desc-iclabel", "desc-epoch", "desc-final")
    }
    for stage in missing:
        stages[stage].unlink()
    unused = [path.with_suffix(".fdt") for path in stages.values()]

    with contextlib.ExitStack() as denied:
        for path in unused:
            path.write_bytes(b"unused samples")
            denied.enter_context(_read_denied(path))
        if os.name != "nt" and os.access(unused[0], os.R_OK):
            pytest.skip("this user can read files without read permission")
        (second,) = bids_preproc(str(root), SkipIfPresent=True, **options)

    np.testing.assert_allclose(second["data"], first["data"], rtol=0, atol=1e-3)
    assert all(path.exists() for path in stages.values())
    assert [path.read_bytes() for path in unused] == [b"unused samples"] * len(unused)


@pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")
@pytest.mark.skipif(is_debug(), reason="bids_preproc does not catch errors under a debugger")
def test_skip_if_present_false_replaces_protected_final_fdt(tmp_path):
    root = _create_60s_bids_dataset(tmp_path)
    common = dict(NumJobs=1, BurstCriterion="off", WindowCriterion="off")
    bids_preproc(str(root), **common)
    (final_set,) = (root / "derivatives").rglob("*desc-final*.set")
    samples, marked = _remove_set_and_flip_fdt(final_set)
    samples.chmod(0)
    try:
        if os.access(samples, os.R_OK):
            pytest.skip("this user can read files without read permission")
        (result,) = bids_preproc(str(root), SkipIfPresent=False, ReturnData=True, **common)
        assert result is not None
        assert final_set.exists()
    finally:
        if samples.exists():
            samples.chmod(0o600)
    assert samples.read_bytes() != marked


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


@pytest.mark.parametrize(
    ("recording_sidecar", "expected"),
    [
        (None, 60),
        ({"EEGReference": "Cz"}, 60),
        ({"PowerLineFrequency": 50}, 50),
    ],
)
def test_sidecar_inherits_power_line_frequency(tmp_path, recording_sidecar, expected):
    bids = pytest.importorskip("bids")
    output = _prepare_bids_dataset(tmp_path)
    (tmp_path / "task-rest_eeg.json").write_text(
        json.dumps({"TaskName": "rest", "PowerLineFrequency": 60}), encoding="utf-8"
    )
    if recording_sidecar is not None:
        (tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.json").write_text(
            json.dumps(recording_sidecar), encoding="utf-8"
        )

    bids_preproc(
        str(tmp_path),
        NumJobs=1,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        WithInterp=False,
        CommonAverageReference=False,
    )

    layout = bids.BIDSLayout(str(tmp_path / "derivatives" / "eegprep"), validate=False)
    metadata = metadata_for_bids_file(layout, str(output / "sub-01_task-rest_desc-cleaned_eeg.set"))
    assert metadata["PowerLineFrequency"] == expected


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


def test_use_hashes_reuses_files_when_options_are_numpy_values(tmp_path):
    pytest.importorskip("bids")
    recording = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    recording.parent.mkdir(parents=True)
    (tmp_path / "dataset_description.json").write_text('{"Name": "Test", "BIDSVersion": "1.9.0"}')
    shutil.copy(SAMPLE_DATASET_PATH.parent / "eeglab_data_hdf5.set", recording)
    out = tmp_path / "derivatives" / "eegprep"

    def run(**options):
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
        return sorted(p.name for p in (out / "sub-01" / "eeg").iterdir())

    plain = run(
        SamplingRate=100,
        NumSamples=50,
        ChannelCriterionMaxBadTime=0.5,
        WindowCriterionTolerances=(-np.inf, 7.0),
        Channels_ignore=["EOG1"],
        AmicaArgs={"max_iter": 100},
    )
    assert any("_desc-final" in name and "_desc-final_" not in name for name in plain)
    numpy_values = run(
        SamplingRate=np.int64(100),
        NumSamples=np.int32(50),
        ChannelCriterionMaxBadTime=np.float32(0.5),
        WindowCriterionTolerances=np.array([-np.inf, 7.0]),
        Channels_ignore=[np.str_("EOG1")],
        AmicaArgs={"max_iter": np.int64(100)},
    )
    assert numpy_values == plain


@pytest.mark.parametrize("rerun", ["epoching off", "no events"])
def test_continuous_rerun_removes_epoch_length(tmp_path, rerun):
    pytest.importorskip("bids")
    sidecar = _prepare_bids_dataset(tmp_path) / "sub-01_task-rest_eeg.json"
    src = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    options = dict(
        ReturnData=True,
        NumJobs=1,
        SkipIfPresent=False,
        Highpass="off",
        FlatlineCriterion="off",
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
        CommonAverageReference=False,
        EpochEvents=["square"],
        EpochLimits=(-0.2, 0.5),
    )
    epoched = bids_preproc(str(src), **options)
    assert epoched["data"].ndim == 3
    assert _strict_json(sidecar)["EpochLength"] == epoched["xmax"] - epoched["xmin"]

    if rerun == "epoching off":
        options["EpochEvents"] = None
    else:
        eeg = pop_loadset(str(src))
        eeg["event"] = []
        eeg["urevent"] = []
        pop_saveset(eeg, str(src))
    continuous = bids_preproc(str(src), **options)
    assert continuous["data"].ndim == 2
    content = _strict_json(sidecar)
    assert content["RecordingType"] == "continuous"
    assert content["RecordingDuration"] == continuous["xmax"] - continuous["xmin"]
    assert "EpochLength" not in content


@pytest.mark.parametrize("target", ["recording", "folder", "relative folder"])
@pytest.mark.parametrize("folder", ["prev", "eeg"])
def test_preproc_nested_dataset(tmp_path, monkeypatch, folder, target):
    pytest.importorskip("bids")
    study = tmp_path / "study"
    dataset = study / "derivatives" / folder
    recording = dataset / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    for root, path in ((study, study / "sub-02" / "eeg" / "sub-02_task-rest_eeg.set"), (dataset, recording)):
        path.parent.mkdir(parents=True)
        (root / "dataset_description.json").write_text(json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}))
        (root / "README").write_text("Test dataset")
        pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(path))
    monkeypatch.chdir(dataset.parent)
    path = {"recording": str(recording), "folder": str(dataset), "relative folder": folder}[target]
    if target != "recording":
        assert bids_list_eeg_files(path) == [str(recording)]

    def input_files():
        return {
            path: path.read_bytes()
            for path in dataset.rglob("*")
            if path.is_file() and not path.is_relative_to(dataset / "derivatives")
        }

    before = input_files()
    bids_preproc(
        path,
        NumJobs=1,
        ChannelCriterion="off",
        LineNoiseCriterion="off",
        BurstCriterion="off",
        WindowCriterion="off",
    )

    output = dataset / "derivatives" / "eegprep"
    eeg = output / "sub-01" / "eeg"
    assert (eeg / "sub-01_task-rest_desc-final_eeg.set").is_file()
    report = json.loads((eeg / "sub-01_task-rest_desc-report_eeg.json").read_text())
    assert report["Errors"] == []
    if target != "recording":
        assert (output / "dataset_description.json").is_file()
    assert not (study / "derivatives" / "eegprep").exists()
    assert not (output / "derivatives").exists()
    assert input_files() == before


if __name__ == '__main__':
    unittest.main()
