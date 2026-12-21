import hashlib
import http.server
import io
import json
import re
import threading
from pathlib import Path
from urllib.error import HTTPError

import numpy as np
import pytest

from eegprep.plugins.ICLabel.iclabel import postprocess_network_output, prepare_network_inputs
from eegprep.plugins.ICLabel.iclabel_net_onnx import run_iclabel_net
from eegprep.plugins.ICLabel.pop_icflag import ICLABEL_CLASSES
from tools.iclabel.freeze_iclabel_evaluation import _download_recording, _feature_archive_is_valid, _verify_recording
from tools.iclabel.quantize_iclabel_onnx import (
    DEFAULT_EVALUATION_FEATURES,
    DEFAULT_FROZEN_MANIFEST,
    DEFAULT_REPORT,
    DEFAULT_TEACHER_PROBABILITIES,
    MAX_PROBABILITY_ABS_DIFF,
    MIN_CLASS_COUNT,
    MIN_CLASS_KEEP_REJECT_AGREEMENT,
    MIN_CLASS_TOP1_AGREEMENT,
    MIN_KEEP_REJECT_AGREEMENT,
    MIN_TOP1_AGREEMENT,
    PACKAGED_FLOAT32_MODEL,
    PACKAGED_MODEL,
    _attach_class_sources,
    _validate_frozen_manifest,
    compare_predictions,
    evaluate_model,
    gate_failures,
    load_frozen_manifest,
    load_verified_feature_archive,
    load_verified_teacher,
    main,
    network_inputs_from_features,
    report_mismatches,
    run_network,
)


_NET_ICL_MAT = Path(__file__).parents[1] / "src" / "eegprep" / "plugins" / "ICLabel" / "netICL.mat"
_METRICS_AT_GATE_BOUNDARY = {
    "top1_agreement": MIN_TOP1_AGREEMENT,
    "keep_reject_agreement": MIN_KEEP_REJECT_AGREEMENT,
    "max_probability_abs_diff": MAX_PROBABILITY_ABS_DIFF,
    "per_class_agreement": {
        name: {
            "count": 0,
            "top1_agreement": None,
            "keep_reject_agreement": None,
            "max_probability_abs_diff": None,
        }
        for name in ICLABEL_CLASSES
    }
    | {
        "Other": {
            "count": MIN_CLASS_COUNT,
            "top1_agreement": MIN_CLASS_TOP1_AGREEMENT,
            "keep_reject_agreement": MIN_CLASS_KEEP_REJECT_AGREEMENT,
            "max_probability_abs_diff": 0.0,
        }
    },
}


def _reference_network_inputs(features):
    """Independent oracle for the production ICLabel augmentation and NCHW layout."""
    topo, psdmed, autocorr = features
    topo = np.single(np.concatenate([topo, -topo, topo[:, ::-1, :, :], -topo[:, ::-1, :, :]], axis=3))
    psdmed = np.single(np.tile(psdmed, (1, 1, 1, 4)))
    autocorr = np.single(np.tile(autocorr, (1, 1, 1, 4)))
    return {
        "image": np.transpose(topo, (3, 2, 0, 1)),
        "psdmed": np.transpose(psdmed, (3, 2, 0, 1)),
        "autocorr": np.transpose(autocorr, (3, 2, 0, 1)),
    }


def _frozen_inputs():
    manifest = load_frozen_manifest(DEFAULT_FROZEN_MANIFEST)
    features = load_verified_feature_archive(DEFAULT_EVALUATION_FEATURES, manifest)
    return manifest, features, load_verified_teacher(DEFAULT_TEACHER_PROBABILITIES, manifest)


@pytest.fixture(scope="module")
def frozen_inputs():
    return _frozen_inputs()


@pytest.fixture(scope="module")
def compact_evaluation(tmp_path_factory, frozen_inputs):
    """Stratified 37-component subset spanning all 7 classes (Other >= 20 verified, 6 thin classes).

    ``test_evaluate_model_reproduces_the_committed_report_for_the_packaged_model`` runs the
    full 2,526-component evaluation set once; unit and CLI contract tests use this real subset
    so they do not repeat 25 full-dataset CNN sweeps on every pytest run.
    """
    manifest, features, teacher = frozen_inputs
    labels = np.argmax(teacher, axis=1)
    selected: list[int] = []
    for class_index, class_name in enumerate(ICLABEL_CLASSES):
        quota = MIN_CLASS_COUNT if class_name == "Other" else 3
        matches = np.flatnonzero(labels == class_index)[:quota].tolist()
        assert matches, f"Frozen teacher has no components for {class_name}"
        selected.extend(matches)
    indices = np.asarray(sorted(selected), dtype=int)

    subset_dir = tmp_path_factory.mktemp("iclabel_compact")
    features_subset = tuple(np.ascontiguousarray(array[..., indices]) for array in features)
    teacher_subset = np.ascontiguousarray(teacher[indices])
    features_path = subset_dir / "evaluation_features.npz"
    teacher_path = subset_dir / "evaluation_teacher_probabilities.npy"
    np.savez(features_path, topo=features_subset[0], psd=features_subset[1], autocorr=features_subset[2])
    np.save(teacher_path, teacher_subset)

    subset_labels = np.argmax(teacher_subset, axis=1)
    recording = {
        **manifest["evaluation"]["recordings"][0],
        "dataset": "ds002680",
        "subject": "sub-002",
        "component_count": int(len(indices)),
        "component_indices": list(range(len(indices))),
    }
    manifest_subset = {
        **manifest,
        "datasets": {"ds002680": manifest["datasets"]["ds002680"]},
        "selection_policy": {
            **manifest["selection_policy"],
            "evaluation_subjects": {"ds002680": ["sub-002"]},
        },
        "evaluation": {
            **manifest["evaluation"],
            "component_count": int(len(indices)),
            "recordings": [recording],
            "feature_archive": {
                "path": features_path.name,
                "sha256": hashlib.sha256(features_path.read_bytes()).hexdigest(),
            },
            "teacher_probabilities": {
                **manifest["evaluation"]["teacher_probabilities"],
                "path": teacher_path.name,
                "sha256": hashlib.sha256(teacher_path.read_bytes()).hexdigest(),
                "class_distribution": {
                    name: int(np.sum(subset_labels == idx)) for idx, name in enumerate(ICLABEL_CLASSES)
                },
            },
        },
    }
    _validate_frozen_manifest(manifest_subset)
    manifest_path = subset_dir / "evaluation_manifest.json"
    manifest_path.write_text(json.dumps(manifest_subset, indent=2), encoding="utf-8")

    eval_kwargs = {
        "evaluation_features": features_path,
        "teacher_probabilities": teacher_path,
        "manifest": manifest_path,
    }
    report_path = subset_dir / "parity_report.json"
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        pass
    else:
        report_subset = evaluate_model(PACKAGED_MODEL, **eval_kwargs)
        assert gate_failures(report_subset["metrics"]) == []
        report_path.write_text(json.dumps(report_subset, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "manifest": manifest_subset,
        "features": features_subset,
        "teacher": teacher_subset,
        "eval_kwargs": eval_kwargs,
        "report_path": report_path,
        "cli_args": (
            "--manifest",
            str(manifest_path),
            "--evaluation-features",
            str(features_path),
            "--teacher-probabilities",
            str(teacher_path),
        ),
    }


@pytest.mark.parametrize(
    ("mutate", "message"),
    (
        (lambda manifest: manifest["selection_policy"].update(label_based_selection=True), "label filtering"),
        (lambda manifest: manifest["selection_policy"].update(confidence_based_filtering=True), "confidence"),
        (
            lambda manifest: manifest["evaluation"]["recordings"][0].update(component_indices=list(range(30))),
            "retain all",
        ),
        (lambda m: m["evaluation"].update(component_count=1), "component_count"),
        (lambda m: m["evaluation"]["recordings"][0].update(dataset="unknown"), "unknown dataset"),
        (lambda m: m["evaluation"]["recordings"][1].update(subject="sub-002"), "unique and sorted"),
        (lambda manifest: manifest["evaluation"]["recordings"].reverse(), "unique and sorted"),
        (lambda manifest: manifest["evaluation"]["teacher_probabilities"].pop("sha256"), "teacher_probabilities"),
    ),
)
def test_manifest_validation_rejects_biased_or_incomplete_selection(tmp_path, mutate, message):
    manifest = json.loads(DEFAULT_FROZEN_MANIFEST.read_text(encoding="utf-8"))
    mutate(manifest)
    path = tmp_path / "evaluation_manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ValueError, match=message):
        load_frozen_manifest(path)


def test_manifest_and_class_sources_distinguish_shared_subject_ids():
    manifest = json.loads(DEFAULT_FROZEN_MANIFEST.read_text())
    first, second = manifest["evaluation"]["recordings"][:2]
    first.update(dataset="ds002680", component_count=18, component_indices=list(range(18)))
    second.update(dataset="ds003061", subject="sub-002", component_count=13, component_indices=list(range(13)))
    manifest["datasets"] = {"ds002680": {}, "ds003061": {}}
    manifest["selection_policy"]["evaluation_subjects"] = {ds: ["sub-002"] for ds in manifest["datasets"]}
    manifest["evaluation"].update(recordings=[first, second], component_count=31)
    _validate_frozen_manifest(manifest)

    teacher = np.load(DEFAULT_TEACHER_PROBABILITIES)[:31]
    metrics = compare_predictions(teacher, teacher)
    _attach_class_sources(metrics, teacher, manifest)
    rows = metrics["per_class_agreement"]
    assert rows["Other"]["subjects"] == ["ds002680/sub-002", "ds003061/sub-002"]
    assert rows["Other"]["datasets"] == ["ds002680", "ds003061"]
    assert rows["Eye"]["datasets"] == ["ds002680"]
    assert rows["Brain"]["subjects"] == ["ds003061/sub-002"]
    assert rows["Heart"]["datasets"] == []


def test_original_evaluation_components_are_unchanged(frozen_inputs):
    _, features, teacher = frozen_inputs
    assert hashlib.sha256(teacher[:217].tobytes()).hexdigest() == (
        "49a96d45694276d1681701af18a8252d943930a96d9400fd6fe8b727776aa4f7"
    )
    assert [hashlib.sha256(f[..., :217].tobytes()).hexdigest() for f in features] == [
        "21894ae92ad2d4e796140b4cdfc61f460c89418bd854616a49f29f20cb7a0f8d",
        "42682b720cec7df1e1f2b5b33241b8124afadaf97eb0a6edbd59da2a1ea59f7d",
        "978ce7629c0e871f976f0995c6420f4bc9c4c45123456a25b2401cd3cab857c0",
    ]


def test_shipped_report_measures_every_class():
    rows = json.loads(DEFAULT_REPORT.read_text())["metrics"]["per_class_agreement"]
    assert [name for name in ICLABEL_CLASSES if rows[name]["count"] == 0] == []


def test_compare_predictions_reports_overall_and_per_class_agreement():
    teacher = np.array(
        [
            [0.02, 0.94, 0.01, 0.01, 0.01, 0.005, 0.005],
            [0.02, 0.01, 0.94, 0.01, 0.01, 0.005, 0.005],
            [0.80, 0.03, 0.03, 0.03, 0.03, 0.04, 0.04],
            [0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.70],
        ]
    )
    model_probabilities = teacher.copy()
    model_probabilities[3] = [0.55, 0.05, 0.05, 0.05, 0.05, 0.05, 0.40]

    metrics = compare_predictions(teacher, model_probabilities)

    assert metrics["top1_agreement"] == pytest.approx(0.75)
    assert metrics["keep_reject_agreement"] == pytest.approx(1.0)
    assert metrics["max_probability_abs_diff"] == pytest.approx(0.50)
    assert metrics["mean_probability_abs_diff"] == pytest.approx(0.8 / 28)
    assert metrics["per_class_agreement"]["Brain"]["count"] == 1
    assert metrics["per_class_agreement"]["Brain"]["top1_agreement"] == pytest.approx(1.0)
    assert metrics["per_class_agreement"]["Other"]["count"] == 1
    assert metrics["per_class_agreement"]["Other"]["top1_agreement"] == pytest.approx(0.0)


def test_compare_predictions_exposes_rejection_threshold_boundaries():
    teacher = np.array(
        [
            [0.9001, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0999],
            [0.0, 0.9999, 0.0, 0.0, 0.0, 0.0, 0.0001],
            [0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.1],
        ]
    )
    model_probabilities = np.array(
        [
            [0.8999, 0.0, 0.0, 0.0, 0.0, 0.0, 0.1001],
            [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.9001, 0.0, 0.0, 0.0, 0.0999],
        ]
    )
    thresholds = np.array(
        [
            [0.9, 1.0],
            [0.9, 1.0],
            [0.9, 1.0],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [np.nan, np.nan],
        ]
    )

    metrics = compare_predictions(teacher, model_probabilities, thresholds)

    assert metrics["top1_agreement"] == pytest.approx(1.0)
    assert metrics["keep_reject_agreement"] == pytest.approx(0.0)


def test_gate_passes_with_every_metric_on_its_boundary():
    assert gate_failures(_METRICS_AT_GATE_BOUNDARY) == []


@pytest.mark.parametrize(
    ("metric", "value", "message"),
    (
        ("top1_agreement", np.nextafter(MIN_TOP1_AGREEMENT, -np.inf), "top-1 agreement"),
        ("keep_reject_agreement", np.nextafter(MIN_KEEP_REJECT_AGREEMENT, -np.inf), "keep-or-reject agreement"),
        ("max_probability_abs_diff", np.nextafter(MAX_PROBABILITY_ABS_DIFF, np.inf), "maximum probability"),
        ("top1_agreement", np.nan, "top-1 agreement"),
        ("keep_reject_agreement", np.nan, "keep-or-reject agreement"),
        ("max_probability_abs_diff", np.nan, "maximum probability"),
    ),
)
def test_each_gate_criterion_fails_on_its_own(metric, value, message):
    failures = gate_failures({**_METRICS_AT_GATE_BOUNDARY, metric: value})

    assert len(failures) == 1
    assert message in failures[0]


def _class_row(count: int, top1: float | None, keep: float | None = 1.0) -> dict:
    if count == 0:
        return {
            "count": 0,
            "top1_agreement": None,
            "keep_reject_agreement": None,
            "max_probability_abs_diff": None,
        }
    return {
        "count": count,
        "top1_agreement": top1,
        "keep_reject_agreement": keep,
        "max_probability_abs_diff": 0.0,
    }


def _per_class_metrics(**rows: dict) -> dict:
    per_class = {name: _class_row(0, None) for name in ICLABEL_CLASSES}
    per_class.update(rows)
    return {**_METRICS_AT_GATE_BOUNDARY, "per_class_agreement": per_class}


def test_per_class_gate_passes_a_verified_class():
    metrics = _per_class_metrics(
        Other=_class_row(20, 0.95, 0.95),
        Brain=_class_row(19, 0.0, 0.0),
    )

    assert gate_failures(metrics) == []


def test_per_class_gate_fails_a_verified_class_below_the_floor():
    top1_failures = gate_failures(_per_class_metrics(Other=_class_row(20, 0.94, 1.0)))
    keep_failures = gate_failures(_per_class_metrics(Other=_class_row(20, 1.0, 0.94)))

    assert len(top1_failures) == 1
    assert "gate_failures" in top1_failures[0]
    assert "Other" in top1_failures[0]
    assert "0.95" in top1_failures[0]
    assert "top-1" in top1_failures[0]
    assert len(keep_failures) == 1
    assert "keep-or-reject" in keep_failures[0]
    assert "0.95" in keep_failures[0]
    for message in (top1_failures[0], keep_failures[0]):
        assert "quantization" in message
        assert "reviewed human pull request" in message


def test_per_class_gate_leaves_a_thin_class_unverified():
    other = np.array([0.02, 0.02, 0.02, 0.02, 0.02, 0.02, 0.88])
    heart = np.array([0.39, 0.02, 0.02, 0.40, 0.02, 0.02, 0.13])
    heart_model = heart.copy()
    heart_model[0] += 0.01
    heart_model[3] -= 0.01
    teacher = np.vstack([other] * 20 + [heart])
    model_probabilities = np.vstack([other] * 20 + [heart_model])

    metrics = compare_predictions(teacher, model_probabilities)
    failures = gate_failures(metrics)

    assert failures == []
    assert "Heart" in metrics["unverified_classes"]
    assert "Other" in metrics["evaluated_classes"]
    assert metrics["per_class_agreement"]["Heart"]["count"] == 1
    assert metrics["per_class_agreement"]["Heart"]["top1_agreement"] == pytest.approx(0.0)


def test_shipped_report_passes_the_per_class_gate():
    report = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
    model_bytes = PACKAGED_MODEL.read_bytes()

    assert report["packaged_model"]["sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert report["packaged_model"]["size_bytes"] == len(model_bytes)
    assert gate_failures(report["metrics"]) == []
    rows = report["metrics"]["per_class_agreement"]
    evaluated = [name for name in ICLABEL_CLASSES if rows[name]["count"] >= MIN_CLASS_COUNT]
    assert report["metrics"]["evaluated_classes"] == evaluated
    assert report["metrics"]["unverified_classes"] == [name for name in ICLABEL_CLASSES if name not in evaluated]
    for row in rows.values():
        assert bool(row["subjects"]) == bool(row["count"])
        assert row["datasets"] == sorted({subject.split("/")[0] for subject in row["subjects"]})


_COVERAGE_DOCS = (
    Path("docs/source/user_guide/ica_rejection.rst"),
    Path("src/eegprep/resources/help/pop_iclabel.md"),
    Path("src/eegprep/resources/help/pop_iclabel_async.md"),
)


def test_documented_int8_figures_match_the_parity_report():
    report = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
    metrics = report["metrics"]
    per_class = metrics["per_class_agreement"]
    set_diff = f"{metrics['max_probability_abs_diff']:.5f}"
    repo = Path(__file__).parents[1]
    for relative in _COVERAGE_DOCS:
        text = (repo / relative).read_text(encoding="utf-8")
        assert re.search(rf"(?<![\d.]){re.escape(set_diff)}(?![\d])", text)
        for name in ICLABEL_CLASSES:
            status = "verified" if name in metrics["evaluated_classes"] else "unverified"
            assert f"{name} ({per_class[name]['count']}, {status})" in text


def test_frozen_feature_archive_hash_is_verified(tmp_path):
    manifest = load_frozen_manifest(DEFAULT_FROZEN_MANIFEST)
    mutated = tmp_path / "evaluation_features.npz"
    mutated.write_bytes(_checkpoint_bytes(components=1))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_feature_archive(mutated, manifest)


def test_frozen_teacher_hash_is_verified(tmp_path):
    manifest = load_frozen_manifest(DEFAULT_FROZEN_MANIFEST)
    teacher = np.load(DEFAULT_TEACHER_PROBABILITIES)
    teacher[0, 0] += np.float32(1e-3)
    mutated = tmp_path / "evaluation_teacher_probabilities.npy"
    np.save(mutated, teacher)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_verified_teacher(mutated, manifest)


def test_frozen_teacher_matches_the_netICL_network(compact_evaluation):
    torch = pytest.importorskip("torch")
    from eegprep.plugins.ICLabel.iclabel_net import ICLabelNet

    features = compact_evaluation["features"]
    teacher = compact_evaluation["teacher"]
    model = ICLabelNet(str(_NET_ICL_MAT))
    model.eval()
    with torch.no_grad():
        output = model(*(torch.from_numpy(np.ascontiguousarray(array)) for array in prepare_network_inputs(features)))

    np.testing.assert_allclose(postprocess_network_output(output.numpy()), teacher, rtol=1e-4, atol=1e-5)


def test_production_prepare_inputs_match_independent_reference(compact_evaluation):
    features = compact_evaluation["features"]
    actual = network_inputs_from_features(features)
    expected = _reference_network_inputs(features)

    for name in expected:
        np.testing.assert_array_equal(actual[name], expected[name])


def test_parity_report_records_the_packaged_model_and_frozen_inputs():
    report = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
    manifest = load_frozen_manifest(DEFAULT_FROZEN_MANIFEST)
    model_bytes = PACKAGED_MODEL.read_bytes()

    assert report["packaged_model"]["sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert report["packaged_model"]["size_bytes"] == len(model_bytes)
    float32_bytes = PACKAGED_FLOAT32_MODEL.read_bytes()
    assert report["float32_model"]["path"] == "src/eegprep/plugins/ICLabel/iclabel.onnx"
    assert report["float32_model"]["sha256"] == hashlib.sha256(float32_bytes).hexdigest()
    assert report["float32_model"]["size_bytes"] == len(float32_bytes)
    assert report["evaluation_features"]["sha256"] == manifest["evaluation"]["feature_archive"]["sha256"]
    assert report["teacher_probabilities"]["sha256"] == manifest["evaluation"]["teacher_probabilities"]["sha256"]
    assert report["gate_pass"] is True
    assert gate_failures(report["metrics"]) == []


def test_frozen_teacher_came_from_the_recorded_full_precision_network():
    report = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
    manifest = load_frozen_manifest(DEFAULT_FROZEN_MANIFEST)

    assert report["float32_model"]["sha256"] in manifest["evaluation"]["teacher_probabilities"]["source"]


def test_production_runtime_passes_the_frozen_gate(frozen_inputs, compact_evaluation):
    pytest.importorskip("onnxruntime")
    manifest, _, full_teacher = frozen_inputs
    full_labels = np.argmax(full_teacher, axis=1)
    assert {name: int(np.sum(full_labels == idx)) for idx, name in enumerate(ICLABEL_CLASSES)} == (
        manifest["evaluation"]["teacher_probabilities"]["class_distribution"]
    )

    features = compact_evaluation["features"]
    teacher = compact_evaluation["teacher"]
    probabilities = postprocess_network_output(run_iclabel_net(*prepare_network_inputs(features)))
    metrics = compare_predictions(teacher, probabilities)

    assert gate_failures(metrics) == []
    assert (
        metrics["teacher_class_distribution"]
        == compact_evaluation["manifest"]["evaluation"]["teacher_probabilities"]["class_distribution"]
    )


def test_production_runtime_reproduces_the_frozen_float32_teacher(compact_evaluation):
    pytest.importorskip("onnxruntime")
    features = compact_evaluation["features"]
    teacher = compact_evaluation["teacher"]

    probabilities = postprocess_network_output(run_iclabel_net(*prepare_network_inputs(features)))

    # The native default is the float32 network the teacher was frozen from, so unlike the 8-bit
    # file it matches to float32 noise on every component, not just inside the gate.
    np.testing.assert_allclose(probabilities, teacher, rtol=1e-4, atol=1e-5)


def test_native_backend_runs_the_full_precision_file_and_not_the_int8_file(compact_evaluation):
    pytest.importorskip("onnxruntime")
    features = compact_evaluation["features"]

    native = run_iclabel_net(*prepare_network_inputs(features))

    np.testing.assert_array_equal(native, run_network(PACKAGED_FLOAT32_MODEL, features))
    assert not np.array_equal(native, run_network(PACKAGED_MODEL, features))


def test_packaged_full_precision_model_matches_torch_on_the_evaluation_components(compact_evaluation):
    torch = pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    from eegprep.plugins.ICLabel.iclabel_net import ICLabelNet

    features = compact_evaluation["features"]
    inputs = prepare_network_inputs(features)
    model = ICLabelNet(str(_NET_ICL_MAT))
    model.eval()
    with torch.no_grad():
        reference = model(*(torch.from_numpy(np.ascontiguousarray(array)) for array in inputs)).numpy()

    packaged = run_iclabel_net(*inputs)

    np.testing.assert_allclose(packaged, reference, rtol=1e-4, atol=1e-5)
    metrics = compare_predictions(postprocess_network_output(reference), postprocess_network_output(packaged))
    assert metrics["top1_agreement"] == 1.0
    assert metrics["keep_reject_agreement"] == 1.0
    assert metrics["max_probability_abs_diff"] < 1e-5


def test_int8_file_is_quantized_and_the_native_file_is_not():
    onnx = pytest.importorskip("onnx")

    def operators(path):
        return {node.op_type for node in onnx.load(path).graph.node}

    assert "DequantizeLinear" not in operators(PACKAGED_FLOAT32_MODEL)
    assert "DequantizeLinear" in operators(PACKAGED_MODEL)
    assert PACKAGED_MODEL.stat().st_size * 3 < PACKAGED_FLOAT32_MODEL.stat().st_size


def test_quantizing_the_packaged_float32_model_reproduces_the_packaged_int8_model(tmp_path, compact_evaluation):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    report_path = tmp_path / "parity_report.json"

    main(
        [
            *compact_evaluation["cli_args"],
            "--float32-artifact",
            str(PACKAGED_FLOAT32_MODEL),
            "--output",
            str(tmp_path / "iclabel_int8.onnx"),
            "--report",
            str(report_path),
            "--require-float32-close-to",
            str(PACKAGED_FLOAT32_MODEL),
            "--require-identical-to",
            str(PACKAGED_MODEL),
            "--require-matching-report",
            str(compact_evaluation["report_path"]),
        ]
    )

    assert json.loads(report_path.read_text(encoding="utf-8"))["gate_pass"] is True
    assert (tmp_path / "iclabel_int8.onnx").read_bytes() == PACKAGED_MODEL.read_bytes()


def test_evaluate_model_reproduces_the_committed_report_for_the_packaged_model():
    pytest.importorskip("onnxruntime")
    committed = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))

    report = evaluate_model(PACKAGED_MODEL)

    assert gate_failures(report["metrics"]) == []
    assert report_mismatches(report, committed) == []
    assert {key: value for key, value in report.items() if key != "metrics"} == {
        key: value for key, value in committed.items() if key != "metrics"
    }


def test_report_records_the_float32_network_it_is_given(tmp_path, compact_evaluation):
    pytest.importorskip("onnxruntime")
    changed = bytearray(PACKAGED_FLOAT32_MODEL.read_bytes())
    changed[-1] ^= 0xFF
    candidate = tmp_path / "iclabel_float32.onnx"
    candidate.write_bytes(bytes(changed))

    default = evaluate_model(PACKAGED_MODEL, **compact_evaluation["eval_kwargs"])["float32_model"]
    report = evaluate_model(PACKAGED_MODEL, float32_model=candidate, **compact_evaluation["eval_kwargs"])[
        "float32_model"
    ]

    assert default["sha256"] == hashlib.sha256(PACKAGED_FLOAT32_MODEL.read_bytes()).hexdigest()
    assert report["sha256"] == hashlib.sha256(candidate.read_bytes()).hexdigest() != default["sha256"]
    assert report["size_bytes"] == candidate.stat().st_size
    # The path label stays the packaged file's, which is where the artifact is copied to.
    assert report["path"] == default["path"] == "src/eegprep/plugins/ICLabel/iclabel.onnx"


def test_quantize_reports_the_float32_artifact_it_quantized(tmp_path, compact_evaluation):
    onnx = pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    # Same network, different bytes: a metadata entry changes the file and no output.
    model = onnx.load(str(PACKAGED_FLOAT32_MODEL))
    model.metadata_props.add(key="note", value="regenerated")
    artifact = tmp_path / "iclabel_float32.onnx"
    onnx.save(model, str(artifact))
    report_path = tmp_path / "parity_report.json"

    main(
        [
            *compact_evaluation["cli_args"],
            "--float32-artifact",
            str(artifact),
            "--output",
            str(tmp_path / "iclabel_int8.onnx"),
            "--report",
            str(report_path),
            "--require-float32-close-to",
            str(PACKAGED_FLOAT32_MODEL),
            "--require-matching-report",
            str(compact_evaluation["report_path"]),
        ]
    )

    recorded = json.loads(report_path.read_text(encoding="utf-8"))["float32_model"]
    assert recorded["sha256"] == hashlib.sha256(artifact.read_bytes()).hexdigest()
    assert recorded["sha256"] != hashlib.sha256(PACKAGED_FLOAT32_MODEL.read_bytes()).hexdigest()
    assert recorded["size_bytes"] == artifact.stat().st_size


@pytest.mark.parametrize("edit", [{"gate_pass": False}, {"report_sha256": "0" * 64}])
def test_report_mismatches_rejects_a_stale_reference_digest(edit):
    committed = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
    reference = {**committed, **edit}

    (message,) = report_mismatches(committed, reference)

    assert "report_mismatches" in message
    assert "report_sha256" in message
    assert "restore" in message.lower()


def test_report_mismatches_allow_only_cross_cpu_drift_noise():
    committed = json.loads(DEFAULT_REPORT.read_text(encoding="utf-8"))
    drift = committed["metrics"]["max_probability_abs_diff"]

    def with_metric(key, value):
        return {**committed, "metrics": {**committed["metrics"], key: value}}

    assert report_mismatches(committed, committed) == []
    assert report_mismatches(with_metric("max_probability_abs_diff", drift + 1e-6), committed) == []
    assert report_mismatches(with_metric("max_probability_abs_diff", drift + 1e-4), committed) == [
        f"metrics.max_probability_abs_diff: {drift + 1e-4!r} != {drift!r}"
    ]
    distribution = {**committed["metrics"]["model_class_distribution"], "Brain": 17, "Other": 194}
    assert len(report_mismatches(with_metric("model_class_distribution", distribution), committed)) == 1
    stricter_gate = {**committed, "gate": {**committed["gate"], "maximum_probability_abs_diff": 0.01}}
    assert report_mismatches(stricter_gate, committed)[0].startswith("gate: ")


@pytest.fixture(scope="module")
def float32_export(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from tools.iclabel.export_iclabel_onnx import export, verify

    path = export(_NET_ICL_MAT, tmp_path_factory.mktemp("iclabel") / "iclabel_float32.onnx")
    # Same bound as export_iclabel_onnx.main().
    assert verify(_NET_ICL_MAT, path) <= 1e-4
    return path


def test_regeneration_from_netICL_reproduces_the_packaged_model(float32_export, tmp_path, compact_evaluation):
    import onnx

    report_path = tmp_path / "parity_report.json"
    output = tmp_path / "iclabel_int8.onnx"

    main(
        [
            *compact_evaluation["cli_args"],
            "--float32-artifact",
            str(float32_export),
            "--output",
            str(output),
            "--report",
            str(report_path),
            "--require-float32-close-to",
            str(PACKAGED_FLOAT32_MODEL),
            "--require-identical-to",
            str(PACKAGED_MODEL),
            "--require-matching-report",
            str(compact_evaluation["report_path"]),
        ]
    )

    assert json.loads(report_path.read_text(encoding="utf-8"))["gate_pass"] is True
    model = onnx.load(output)
    tensor_types = {value.type.tensor_type.elem_type for value in (*model.graph.input, *model.graph.output)}
    assert tensor_types == {onnx.TensorProto.FLOAT}
    assert {"DequantizeLinear", "Softmax"} <= {node.op_type for node in model.graph.node}


def test_regeneration_fails_without_a_report_when_the_float32_export_differs_from_the_packaged_one(
    float32_export, tmp_path, compact_evaluation
):
    # The 8-bit file moves probabilities by up to 0.0135, far beyond float32 noise.
    report_path = tmp_path / "parity_report.json"

    with pytest.raises(SystemExit, match="differs from"):
        main(
            [
                *compact_evaluation["cli_args"],
                "--float32-artifact",
                str(float32_export),
                "--output",
                str(tmp_path / "iclabel_int8.onnx"),
                "--report",
                str(report_path),
                "--require-float32-close-to",
                str(PACKAGED_MODEL),
            ]
        )

    assert not report_path.exists()
    assert not (tmp_path / "iclabel_int8.onnx").exists()


def test_regeneration_fails_without_a_report_when_the_required_model_differs(
    float32_export, tmp_path, compact_evaluation
):
    # The int8 model passes the gate but is not the float32 network it is
    # required to reproduce here.
    report_path = tmp_path / "parity_report.json"

    with pytest.raises(SystemExit, match="not numerically identical"):
        main(
            [
                *compact_evaluation["cli_args"],
                "--float32-artifact",
                str(float32_export),
                "--output",
                str(tmp_path / "iclabel.onnx"),
                "--report",
                str(report_path),
                "--require-identical-to",
                str(float32_export),
            ]
        )

    assert not report_path.exists()


def test_regeneration_fails_without_a_report_when_the_committed_report_differs(
    float32_export, tmp_path, compact_evaluation
):
    committed = json.loads(compact_evaluation["report_path"].read_text(encoding="utf-8"))
    stale = tmp_path / "stale_parity_report.json"
    stale.write_text(
        json.dumps({**committed, "metrics": {**committed["metrics"], "mean_probability_abs_diff": 0.002}}),
        encoding="utf-8",
    )
    report_path = tmp_path / "parity_report.json"

    with pytest.raises(SystemExit, match="mean_probability_abs_diff"):
        main(
            [
                *compact_evaluation["cli_args"],
                "--float32-artifact",
                str(float32_export),
                "--output",
                str(tmp_path / "iclabel.onnx"),
                "--report",
                str(report_path),
                "--require-matching-report",
                str(stale),
            ]
        )

    assert not report_path.exists()


def test_quantize_exits_nonzero_without_a_report_when_the_gate_fails(float32_export, tmp_path, compact_evaluation):
    import onnx
    from onnx import numpy_helper

    # Scaling the final Conv weights scales the logits, which moves the
    # softmax probabilities far beyond the 0.015 gate.
    model = onnx.load(float32_export)
    final_conv = [node for node in model.graph.node if node.op_type == "Conv"][-1]
    weights = next(initializer for initializer in model.graph.initializer if initializer.name == final_conv.input[1])
    weights.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(weights) * np.float32(1.5), name=weights.name))
    perturbed = tmp_path / "perturbed_float32.onnx"
    onnx.save(model, perturbed)
    report_path = tmp_path / "parity_report.json"

    with pytest.raises(SystemExit, match="failed the frozen gate"):
        main(
            [
                *compact_evaluation["cli_args"],
                "--float32-artifact",
                str(perturbed),
                "--output",
                str(tmp_path / "out.onnx"),
                "--report",
                str(report_path),
            ]
        )

    assert not report_path.exists()


def _checkpoint_bytes(components=31, value=0.0):
    buffer = io.BytesIO()
    np.savez_compressed(
        buffer,
        topo=np.full((32, 32, 1, components), value, dtype=np.float32),
        psd=np.zeros((1, 100, 1, components), dtype=np.float32),
        autocorr=np.zeros((1, 100, 1, components), dtype=np.float32),
    )
    return buffer.getvalue()


@pytest.mark.parametrize(
    ("contents", "reason"),
    (
        (b"", "is unreadable (EOFError"),
        (_checkpoint_bytes()[: len(_checkpoint_bytes()) // 2], "is unreadable (BadZipFile"),
        (b"not an npz archive", "is unreadable"),
        (_checkpoint_bytes(components=30), "has shapes"),
        (_checkpoint_bytes(value=np.nan), "contains non-finite values"),
    ),
    ids=("zero-byte", "truncated", "not-npz", "wrong-component-count", "non-finite"),
)
def test_freeze_logs_why_it_recomputes_a_feature_checkpoint(tmp_path, capsys, contents, reason):
    checkpoint = tmp_path / "sub-002.npz"
    checkpoint.write_bytes(contents)

    assert _feature_archive_is_valid(checkpoint, 31) is False
    assert f"RECOMPUTE feature checkpoint {checkpoint} {reason}" in capsys.readouterr().err


def test_freeze_reuses_a_valid_feature_checkpoint_silently(tmp_path, capsys):
    checkpoint = tmp_path / "sub-002.npz"
    checkpoint.write_bytes(_checkpoint_bytes())

    assert _feature_archive_is_valid(checkpoint, 31) is True
    assert capsys.readouterr().err == ""


_RECORDING_BYTES = b"EEGLAB set file stand-in" * 64
_RECORDING = {
    "dataset": "ds002680",
    "subject": "sub-002",
    "source_path": "sub-002/ses-01/eeg/sub-002_ses-01_task-gonogo_run-1_eeg.set",
    "git_annex_key": "MD5E-s1536--recording.set",
    "size_bytes": len(_RECORDING_BYTES),
    "md5": hashlib.md5(_RECORDING_BYTES, usedforsecurity=False).hexdigest(),
}
_CORRUPT_RECORDING_BYTES = b"X" * len(_RECORDING_BYTES)


@pytest.mark.parametrize(
    ("contents", "message"),
    ((_RECORDING_BYTES[:-1], "Size mismatch"), (_CORRUPT_RECORDING_BYTES, "MD5 mismatch")),
)
def test_freeze_rejects_a_recording_with_the_wrong_size_or_checksum(tmp_path, contents, message):
    path = tmp_path / "recording.set"
    path.write_bytes(contents)

    with pytest.raises(ValueError, match=message):
        _verify_recording(path, _RECORDING)


def test_freeze_accepts_a_recording_that_matches_the_manifest(tmp_path):
    path = tmp_path / "recording.set"
    path.write_bytes(_RECORDING_BYTES)

    _verify_recording(path, _RECORDING)


class _RecordingServer:
    """Local HTTP server that answers each path with a queue of (status, body) responses."""

    def __init__(self, responses):
        self.responses = {path: list(queue) for path, queue in responses.items()}
        self.requests = []
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                server.requests.append(self.path)
                status, body = server.responses[self.path].pop(0)
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc_info):
        self._httpd.shutdown()
        self._httpd.server_close()

    def manifest(self):
        return {
            "datasets": {
                "ds002680": {
                    "s3_object_url_template": self.url + "/nemar/{git_annex_key}",
                    "openneuro_s3_url_template": self.url + "/openneuro/{source_path}",
                }
            }
        }


_NEMAR_PATH = "/nemar/" + _RECORDING["git_annex_key"]
_OPENNEURO_PATH = "/openneuro/" + _RECORDING["source_path"]


@pytest.mark.parametrize(
    ("responses", "expected_requests"),
    (
        ({_NEMAR_PATH: [(200, _RECORDING_BYTES)]}, [_NEMAR_PATH]),
        (
            {_NEMAR_PATH: [(200, _CORRUPT_RECORDING_BYTES), (200, _CORRUPT_RECORDING_BYTES), (200, _RECORDING_BYTES)]},
            [_NEMAR_PATH] * 3,
        ),
        ({_NEMAR_PATH: [(404, b"")], _OPENNEURO_PATH: [(200, _RECORDING_BYTES)]}, [_NEMAR_PATH, _OPENNEURO_PATH]),
        (
            {_NEMAR_PATH: [(200, _CORRUPT_RECORDING_BYTES)] * 3, _OPENNEURO_PATH: [(200, _RECORDING_BYTES)]},
            [_NEMAR_PATH] * 3 + [_OPENNEURO_PATH],
        ),
    ),
    ids=("first-try", "retry-after-checksum-mismatch", "fallback-after-404", "fallback-after-three-mismatches"),
)
def test_freeze_download_retries_and_falls_back_until_the_checksum_matches(tmp_path, responses, expected_requests):
    path = tmp_path / "data" / _RECORDING["source_path"]

    with _RecordingServer(responses) as server:
        _download_recording(server.manifest(), _RECORDING, path)

    assert server.requests == expected_requests
    assert path.read_bytes() == _RECORDING_BYTES
    assert not path.with_name(path.name + ".part").exists()


def test_freeze_download_fails_when_both_sources_serve_bad_data(tmp_path):
    path = tmp_path / "data" / _RECORDING["source_path"]
    responses = {
        _NEMAR_PATH: [(200, _CORRUPT_RECORDING_BYTES)] * 3,
        _OPENNEURO_PATH: [(200, _CORRUPT_RECORDING_BYTES)] * 3,
    }

    with _RecordingServer(responses) as server, pytest.raises(ValueError, match="MD5 mismatch"):
        _download_recording(server.manifest(), _RECORDING, path)

    assert not path.exists()
    assert not path.with_name(path.name + ".part").exists()


def test_freeze_download_does_not_fall_back_after_a_server_error(tmp_path):
    path = tmp_path / "data" / _RECORDING["source_path"]

    with _RecordingServer({_NEMAR_PATH: [(500, b"")]}) as server, pytest.raises(HTTPError):
        _download_recording(server.manifest(), _RECORDING, path)

    assert server.requests == [_NEMAR_PATH]
    assert not path.exists()


def test_freeze_download_reuses_a_verified_recording_without_a_request(tmp_path):
    path = tmp_path / "data" / _RECORDING["source_path"]
    path.parent.mkdir(parents=True)
    path.write_bytes(_RECORDING_BYTES)

    with _RecordingServer({}) as server:
        _download_recording(server.manifest(), _RECORDING, path)

    assert server.requests == []
