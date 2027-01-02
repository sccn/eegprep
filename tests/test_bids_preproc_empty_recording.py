"""Tests for bids_preproc leaving out recordings emptied by cleaning."""

import json
import os
from pathlib import Path

import pytest

from eegprep import bids_preproc, pop_loadset, pop_saveset, pop_select
from tests.fixtures import SAMPLE_DATASET_PATH, dataset_open_in_another_process

REASON = "No data left after clean_artifacts"
KEEP_ALL = dict(
    NumJobs=1,
    ReturnData=True,
    CommonAverageReference=False,
    Highpass="off",
    FlatlineCriterion="off",
    ChannelCriterion="off",
    LineNoiseCriterion="off",
    BurstCriterion="off",
    WindowCriterion="off",
)
# window rejection with these limits flags every sample of the recording
REJECT_ALL = {**KEEP_ALL, "WindowCriterion": 0.1, "WindowCriterionTolerances": (-1, 1)}
N_SAMPLES = 2305


@pytest.fixture
def short_recording(tmp_path: Path) -> Path:
    pytest.importorskip("bids")
    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}),
        encoding="utf-8",
    )
    source = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    source.parent.mkdir(parents=True)
    pop_saveset(pop_select(pop_loadset(str(SAMPLE_DATASET_PATH)), point=[[1, N_SAMPLES]]), str(source))
    return source


def _returned_samples(source: Path, options: dict, **overrides) -> list[int]:
    return [EEG["pnts"] for EEG in bids_preproc(str(source.parents[2]), **{**options, **overrides})]


def _add_second_subject(source: Path) -> None:
    other = source.parents[2] / "sub-02" / "eeg" / "sub-02_task-rest_eeg.set"
    other.parent.mkdir(parents=True)
    pop_saveset(pop_loadset(str(source)), str(other))


def _derived_json(source: Path, name: str) -> dict:
    folder = source.parents[2] / "derivatives" / "eegprep" / "sub-01" / "eeg"
    return json.loads((folder / name).read_text(encoding="utf-8"))


def test_bids_preproc_leaves_out_emptied_cleaned_recording(tmp_path: Path) -> None:
    pytest.importorskip("bids")

    (tmp_path / "dataset_description.json").write_text(
        json.dumps({"Name": "t", "BIDSVersion": "1.9.0"}),
        encoding="utf-8",
    )
    sample_eeg = pop_loadset(str(SAMPLE_DATASET_PATH))
    src_01 = tmp_path / "sub-01" / "eeg" / "sub-01_task-rest_eeg.set"
    src_02 = tmp_path / "sub-02" / "eeg" / "sub-02_task-rest_eeg.set"
    src_01.parent.mkdir(parents=True, exist_ok=True)
    src_02.parent.mkdir(parents=True, exist_ok=True)
    pop_saveset(sample_eeg, str(src_01))
    pop_saveset(sample_eeg, str(src_02))

    source_files = sorted([*src_01.parent.iterdir(), *src_02.parent.iterdir()])
    source_sizes = {p: p.stat().st_size for p in source_files}

    root = str(tmp_path)
    deriv = tmp_path / "derivatives" / "eegprep"
    sub02_deriv = deriv / "sub-02" / "eeg"
    sub02_report_path = sub02_deriv / "sub-02_task-rest_desc-report_eeg.json"
    excluded_list_path = deriv / "excluded_recordings.json"

    bids_preproc(root, NumJobs=1, SkipIfPresent=True)
    run1_report = json.loads(sub02_report_path.read_text(encoding="utf-8"))
    run1_errors_len = len(run1_report["Errors"])

    sub02_cln = sub02_deriv / "sub-02_task-rest_desc-cleaned_eeg.set"
    cln_eeg = pop_loadset(str(sub02_cln))
    emptied_eeg = pop_select(cln_eeg, nopoint=[[1, cln_eeg["pnts"]]])
    pop_saveset(emptied_eeg, str(sub02_cln))
    for final_file in sub02_deriv.glob("*desc-final*"):
        final_file.unlink()

    run_opts = dict(
        WithICA=True,
        ICAAlgorithm="picard",
        EpochEvents=["square"],
        EpochLimits=(-0.5, 1.0),
        ReturnData=True,
        NumJobs=1,
        SkipIfPresent=True,
    )

    results = bids_preproc(root, **run_opts)
    assert isinstance(results, list)
    assert len(results) == 1
    assert results[0]["data"].ndim == 3
    assert results[0]["trials"] > 0

    run2_report = json.loads(sub02_report_path.read_text(encoding="utf-8"))
    assert run2_report.get("Excluded") == {"Reason": REASON}
    for stage in ("ICA", "Epoching", "CommonAverageReference"):
        assert run2_report[stage] == {"Applied": "Skipped", "Reason": REASON}
    assert len(run2_report["Errors"]) == run1_errors_len

    excluded_text_run2 = excluded_list_path.read_text(encoding="utf-8")
    assert json.loads(excluded_text_run2) == {
        "Excluded": [{"File": "sub-02/eeg/sub-02_task-rest_eeg.set", "Reason": REASON}]
    }
    assert list(sub02_deriv.glob("*desc-picard*")) == []
    assert list(sub02_deriv.glob("*desc-epoch*")) == []
    for path, size in source_sizes.items():
        assert path.exists()
        assert path.stat().st_size == size

    results_repeat = bids_preproc(root, **run_opts)
    assert isinstance(results_repeat, list)
    assert len(results_repeat) == 1
    assert results_repeat[0]["data"].ndim == 3
    assert results_repeat[0]["trials"] > 0
    assert excluded_list_path.read_text(encoding="utf-8") == excluded_text_run2

    results_subset = bids_preproc(root, Subjects=["01"], **run_opts)
    assert isinstance(results_subset, list)
    assert len(results_subset) == 1
    assert excluded_list_path.read_text(encoding="utf-8") == excluded_text_run2


@pytest.mark.parametrize("with_report", [False, True])
def test_forced_exclusion_is_not_undone_by_the_earlier_cleaned_file(short_recording: Path, with_report: bool) -> None:
    source_bytes = {p.name: p.read_bytes() for p in short_recording.parent.iterdir()}
    assert _returned_samples(short_recording, KEEP_ALL, WithReport=with_report) == [N_SAMPLES]
    assert _returned_samples(short_recording, REJECT_ALL, WithReport=with_report, SkipIfPresent=False) == []

    # the next run has no report to read, so only the derivative files can mislead it
    for report in short_recording.parents[2].glob("derivatives/**/*desc-report*.json"):
        report.unlink()
    assert _returned_samples(short_recording, REJECT_ALL, WithReport=with_report) == []
    assert {p.name: p.read_bytes() for p in short_recording.parent.iterdir()} == source_bytes


def test_forced_exclusion_removes_the_later_files_of_the_earlier_run(short_recording: Path) -> None:
    derived = short_recording.parents[2] / "derivatives" / "eegprep" / "sub-01" / "eeg"
    options = dict(WithICA=True, CommonAverageReference=True)
    assert _returned_samples(short_recording, KEEP_ALL, **options) == [N_SAMPLES]
    assert {p.name for p in derived.glob("*.set")} == {
        f"sub-01_task-rest_desc-{stage}_eeg.set" for stage in ("cleaned", "picard", "final")
    }

    assert _returned_samples(short_recording, REJECT_ALL, **options, SkipIfPresent=False) == []
    assert [p.name for p in derived.iterdir() if p.suffix in (".set", ".fdt")] == []


@pytest.mark.parametrize("average_reference", [False, True])
def test_forced_exclusion_removes_the_labelled_metadata_of_the_earlier_run(
    short_recording: Path, average_reference: bool
) -> None:
    derived = short_recording.parents[2] / "derivatives" / "eegprep" / "sub-01" / "eeg"
    options = {**REJECT_ALL, "UseHashes": True, "CommonAverageReference": average_reference}
    shortened = pop_loadset(str(short_recording))
    # the same options keep a part of the complete recording
    pop_saveset(pop_loadset(str(SAMPLE_DATASET_PATH)), str(short_recording))
    assert _returned_samples(short_recording, options) != []
    assert len(list(derived.glob("*_events.tsv"))) == 1

    pop_saveset(shortened, str(short_recording))
    assert _returned_samples(short_recording, options, SkipIfPresent=False) == []
    (report,) = derived.iterdir()
    assert "desc-report" in report.name


@pytest.mark.skipif(os.name == "nt", reason="file locks were only checked on macOS and Linux")
@pytest.mark.skipif(os.environ.get("HDF5_USE_FILE_LOCKING", "").upper() == "FALSE", reason="HDF5 locking disabled")
def test_forced_exclusion_keeps_all_files_when_the_cleaned_file_is_open_elsewhere(short_recording: Path) -> None:
    derived = short_recording.parents[2] / "derivatives" / "eegprep" / "sub-01" / "eeg"
    options = dict(CommonAverageReference=True)
    assert _returned_samples(short_recording, KEEP_ALL, **options) == [N_SAMPLES]
    cleaned = derived / "sub-01_task-rest_desc-cleaned_eeg.set"
    pop_saveset(pop_loadset(str(cleaned)), str(cleaned), version="7.3")
    stage_files = sorted(p.name for p in derived.iterdir() if p.suffix in (".set", ".fdt"))

    with dataset_open_in_another_process(cleaned):
        bids_preproc(str(short_recording.parents[2]), **{**REJECT_ALL, **options}, SkipIfPresent=False)

    assert sorted(p.name for p in derived.iterdir() if p.suffix in (".set", ".fdt")) == stage_files
    report = _derived_json(short_recording, "sub-01_task-rest_desc-report_eeg.json")
    assert any(cleaned.name in error["Message"] for error in report["Errors"])


@pytest.mark.parametrize(
    "late_stages",
    [
        {"CommonAverageReference": True},
        {"CommonAverageReference": True, "ReturnData": False},
        {"WithInterp": True, "EpochEvents": ["square"], "EpochLimits": (-0.2, 0.5)},
        {"WithICLabel": True, "ICAAlgorithm": "picard"},
    ],
)
def test_retry_without_report_supersedes_the_exclusion(short_recording: Path, late_stages: dict) -> None:
    root = str(short_recording.parents[2])
    derivatives = short_recording.parents[2] / "derivatives" / "eegprep"
    report_name = "sub-01_task-rest_desc-report_eeg.json"
    keep_all = {**KEEP_ALL, **late_stages}
    bids_preproc(root, **{**REJECT_ALL, **late_stages, "ApplyEvents": True, "SamplingRate": 64})
    assert _derived_json(short_recording, report_name)["Excluded"] == {"Reason": REASON}
    bids_preproc(root, **keep_all, SkipIfPresent=False, WithReport=False)
    derived = derivatives / "sub-01" / "eeg"
    saved = {p.name: p.read_bytes() for p in derived.iterdir() if p.suffix in (".set", ".fdt")}

    bids_preproc(root, **keep_all, WithReport=False)
    bids_preproc(root, **keep_all)
    assert {p.name: p.read_bytes() for p in derived.iterdir() if p.suffix in (".set", ".fdt")} == saved
    cached_report = _derived_json(short_recording, report_name)
    excluded_list = json.loads((derivatives / "excluded_recordings.json").read_text(encoding="utf-8"))
    assert excluded_list == {"Excluded": []}

    # the report must describe the saved files, as the report of a fresh run does
    (derived / report_name).unlink()
    bids_preproc(root, **keep_all, SkipIfPresent=False)
    fresh_report = _derived_json(short_recording, report_name)
    del cached_report["LastUpdated"], fresh_report["LastUpdated"]
    assert cached_report == fresh_report


NEEDS_CHMOD = pytest.mark.skipif(os.name == "nt", reason="chmod cannot deny read access on Windows")


@pytest.mark.parametrize("suffix", [".fdt", ".set"])
@pytest.mark.parametrize("damage", [pytest.param("protected", marks=NEEDS_CHMOD), "shortened"])
def test_restoring_a_report_treats_a_damaged_file_as_any_cached_run_does(
    short_recording: Path, suffix: str, damage: str
) -> None:
    root = short_recording.parents[2]
    _add_second_subject(short_recording)
    common = {"CommonAverageReference": True, "ReturnData": False}
    options = {**KEEP_ALL, **common}
    bids_preproc(str(root), **{**REJECT_ALL, **common}, Subjects=["01"])
    bids_preproc(str(root), **options, Subjects=["01"], SkipIfPresent=False, WithReport=False)
    rejected = _derived_json(short_recording, "sub-01_task-rest_desc-report_eeg.json")
    assert rejected["Excluded"] == {"Reason": REASON}

    final = root / "derivatives" / "eegprep" / "sub-01" / "eeg" / "sub-01_task-rest_desc-final_eeg.set"
    damaged = final.with_suffix(suffix)
    if damage == "shortened":
        damaged.write_bytes(damaged.read_bytes()[: damaged.stat().st_size // 2])
    contents = {path: path.read_bytes() for path in (final, final.with_suffix(".fdt"))}
    if damage == "protected":
        damaged.chmod(0)

    bids_preproc(str(root), **options)

    assert list(root.glob("derivatives/eegprep/sub-02/eeg/*desc-final_eeg.set"))
    if damage == "protected":
        assert damaged.stat().st_mode & 0o777 == 0
        damaged.chmod(0o600)
    if (suffix, damage) == (".set", "shortened"):
        # only a damaged header is rebuilt when the samples are not returned
        assert pop_loadset(str(final))["pnts"] == N_SAMPLES
    else:
        assert {path: path.read_bytes() for path in contents} == contents
    report = _derived_json(short_recording, "sub-01_task-rest_desc-report_eeg.json")
    assert "Excluded" not in report
    if (suffix, damage) == (".set", "protected"):
        assert any(final.name in error["Message"] for error in report["Errors"])
    else:
        assert report["CleanArtifacts"]["WindowCriterion"] == "off"
        assert report["CommonAverageReference"] == {"Applied": True}


def test_retry_drops_the_stage_entries_of_the_exclusion(short_recording: Path) -> None:
    assert _returned_samples(short_recording, REJECT_ALL, WithInterp=True) == []
    report = _derived_json(short_recording, "sub-01_task-rest_desc-report_eeg.json")
    assert report["ChannelInterp"] == {"Applied": "Skipped", "Reason": REASON}

    assert _returned_samples(short_recording, KEEP_ALL, WithInterp=True, SkipIfPresent=False) == [N_SAMPLES]
    report = _derived_json(short_recording, "sub-01_task-rest_desc-report_eeg.json")
    assert REASON not in json.dumps(report)
    assert REASON not in json.dumps(_derived_json(short_recording, "sub-01_task-rest_eeg.json"))


def test_cached_run_leaves_out_an_empty_cleaned_file(short_recording: Path) -> None:
    derivatives = short_recording.parents[2] / "derivatives" / "eegprep"
    assert _returned_samples(short_recording, KEEP_ALL) == [N_SAMPLES]
    cleaned = derivatives / "sub-01" / "eeg" / "sub-01_task-rest_desc-cleaned_eeg.set"
    pop_saveset(pop_select(pop_loadset(str(cleaned)), nopoint=[[1, N_SAMPLES]]), str(cleaned))

    assert _returned_samples(short_recording, KEEP_ALL) == []
    excluded = json.loads((derivatives / "excluded_recordings.json").read_text(encoding="utf-8"))
    assert excluded == {"Excluded": [{"File": "sub-01/eeg/sub-01_task-rest_eeg.set", "Reason": REASON}]}


@pytest.mark.parametrize("excluded_subjects", [[], ["01"], ["01", "02"]])
def test_run_without_a_change_does_not_write_a_protected_exclusion_list(
    short_recording: Path, excluded_subjects: list[str]
) -> None:
    root = short_recording.parents[2]
    _add_second_subject(short_recording)
    assert _returned_samples(short_recording, REJECT_ALL) == []
    kept = [subject for subject in ("01", "02") if subject not in excluded_subjects]
    if kept:
        assert _returned_samples(short_recording, KEEP_ALL, Subjects=kept, SkipIfPresent=False)
    excluded_list = root / "derivatives" / "eegprep" / "excluded_recordings.json"
    content = excluded_list.read_bytes()
    assert len(json.loads(content)["Excluded"]) == len(excluded_subjects)

    excluded_list.chmod(0o444)
    try:
        assert _returned_samples(short_recording, KEEP_ALL) == [N_SAMPLES] * len(kept)
        # one subject at a time must not change the order of the list
        for subject in ("01", "02"):
            expected = [N_SAMPLES] if subject in kept else []
            assert _returned_samples(short_recording, KEEP_ALL, Subjects=[subject]) == expected
    finally:
        excluded_list.chmod(0o644)
    assert excluded_list.read_bytes() == content


def test_protected_exclusion_list_does_not_discard_the_results(
    short_recording: Path, caplog: pytest.LogCaptureFixture
) -> None:
    assert _returned_samples(short_recording, REJECT_ALL) == []
    excluded_list = short_recording.parents[2] / "derivatives" / "eegprep" / "excluded_recordings.json"
    content = excluded_list.read_bytes()

    excluded_list.chmod(0o444)
    try:
        # this run has to empty the list and cannot
        assert _returned_samples(short_recording, KEEP_ALL, SkipIfPresent=False) == [N_SAMPLES]
    finally:
        excluded_list.chmod(0o644)
    assert excluded_list.read_bytes() == content
    assert any(r.levelname == "ERROR" and "excluded_recordings.json" in r.getMessage() for r in caplog.records)


@pytest.mark.skipif(os.name == "nt", reason="symbolic links need extra rights on Windows")
def test_exclusion_of_a_linked_subject_is_listed_and_cleared_by_its_path_in_the_dataset(short_recording: Path) -> None:
    root = short_recording.parents[2]
    _add_second_subject(short_recording)
    subject, external = root / "sub-01", root.parent / f"{root.name}_external"
    subject.rename(external)
    subject.symlink_to(external)
    derivatives = root / "derivatives" / "eegprep"
    excluded_list = derivatives / "reports" / "excluded_recordings.json"

    assert _returned_samples(short_recording, REJECT_ALL, ReportDir="reports") == []
    listed = [entry["File"] for entry in json.loads(excluded_list.read_text(encoding="utf-8"))["Excluded"]]
    assert listed == [f"sub-{label}/eeg/sub-{label}_task-rest_eeg.set" for label in ("01", "02")]
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in derivatives.rglob("*desc-report_eeg.json")]
    assert listed == sorted(report["Import"]["InputFile"]["Relpath"] for report in reports)

    subject.unlink()
    external.rename(subject)
    assert _returned_samples(short_recording, KEEP_ALL, ReportDir="reports", SkipIfPresent=False) == [N_SAMPLES] * 2
    assert json.loads(excluded_list.read_text(encoding="utf-8")) == {"Excluded": []}


def test_cached_run_does_not_blame_cleaning_for_zero_trials(short_recording: Path) -> None:
    EEG = pop_loadset(str(short_recording))
    event = next(event for event in EEG["event"] if event["type"] == "square")
    # too early for a complete epoch
    EEG["event"], EEG["urevent"] = [{"type": "square", "latency": 2.0, "duration": event["duration"]}], []
    pop_saveset(EEG, str(short_recording))
    derivatives = short_recording.parents[2] / "derivatives" / "eegprep"
    options = {**KEEP_ALL, "EpochEvents": ["square"], "EpochLimits": (-0.2, 0.5)}

    for skip in (True, True, False):
        (epoched,) = bids_preproc(str(short_recording.parents[2]), **options, SkipIfPresent=skip)
        assert epoched["data"].shape[2] == 0
        assert not (derivatives / "excluded_recordings.json").exists()
    cleaned = derivatives / "sub-01" / "eeg" / "sub-01_task-rest_desc-cleaned_eeg.set"
    assert pop_loadset(str(cleaned))["pnts"] == N_SAMPLES
