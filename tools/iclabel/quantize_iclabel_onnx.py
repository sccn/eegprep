"""Quantize the ICLabel network to int8 and check it against the frozen gate.

This developer-only tool turns the float32 ONNX export of ``netICL.mat`` into
the packaged ``src/eegprep/plugins/ICLabel/iclabel_int8.onnx``, the network the
browser loads. The float32 export itself is the packaged ``iclabel.onnx``, which
every native backend loads; this tool uses it as the gate's teacher and never
changes it. Only Conv weights are quantized (int8 per output channel, with a
float ``DequantizeLinear`` before each Conv), so the model inputs, outputs, and
softmax stay float32. Feature extraction, float32 casting, the four-way
augmentation, and the averaging of augmented outputs run outside the network
and are unchanged.

The gate compares the quantized model with frozen float32 "teacher"
probabilities, the outputs of the unquantized network, on the evaluation
components described in ``evaluation_manifest.json``. It passes when the
most probable class agrees for at least 95% of components, the keep-or-reject
decision under the default ``pop_icflag`` thresholds agrees for at least 99%,
and no class probability moves by more than 0.015. A class is verified only
when it has at least 20 components and both its top-1 agreement and its
keep-or-reject agreement are at least 0.95. A class with fewer components is
unverified and is not a failure. A verified class below 0.95 is a failure.

Regenerate the packaged models after changing ``netICL.mat``,
``iclabel_net.py``, or this script, from the repository root::

    uv sync --group dev --extra torch
    uv run --no-sync python tools/iclabel/export_iclabel_onnx.py \\
        --onnx-path build/iclabel/iclabel_float32.onnx
    uv run --no-sync python tools/iclabel/quantize_iclabel_onnx.py \\
        --float32-artifact build/iclabel/iclabel_float32.onnx \\
        --output build/iclabel/iclabel_int8.onnx \\
        --report tools/iclabel/parity_report.json
    cp build/iclabel/iclabel_float32.onnx src/eegprep/plugins/ICLabel/iclabel.onnx
    cp build/iclabel/iclabel_int8.onnx src/eegprep/plugins/ICLabel/iclabel_int8.onnx

Then commit both models and ``parity_report.json`` together: the tests and
the release workflow require the int8 model's SHA-256 to equal
``packaged_model.sha256`` in the report and the full-precision model's to equal
``float32_model.sha256``. The report records the float32 artifact given to this
step, so copy that same file to ``iclabel.onnx``. The quantize step exits nonzero,
without writing the report, when the gate fails.

Replacing ``iclabel.onnx`` also means refreezing the teacher with
:func:`write_teacher_probabilities` (the command is recorded in
``evaluation_manifest.json``) and updating the SHA-256 in the manifest's
``source`` field, because the teacher probabilities are that file's outputs. When only
the quantization changed, keep the committed ``iclabel.onnx``: skip the export and
the first ``cp`` above, and pass the committed file as ``--float32-artifact``.

CI runs the export and quantize steps into a temporary directory with
``--require-float32-close-to src/eegprep/plugins/ICLabel/iclabel.onnx``,
``--require-identical-to src/eegprep/plugins/ICLabel/iclabel_int8.onnx`` and
``--require-matching-report tools/iclabel/parity_report.json``, so the
committed models and the gate numbers in the committed report are reproduced
from ``netICL.mat`` on every run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from eegprep.plugins.ICLabel.eeg_icflag import eeg_icflag
from eegprep.plugins.ICLabel.iclabel import postprocess_network_output, prepare_network_inputs
from eegprep.plugins.ICLabel.iclabel_net_onnx import INPUT_NAMES, OUTPUT_NAME
from eegprep.plugins.ICLabel.pop_icflag import DEFAULT_ICFLAG_THRESHOLDS, ICLABEL_CLASSES


MIN_TOP1_AGREEMENT = 0.95
MIN_KEEP_REJECT_AGREEMENT = 0.99
MAX_PROBABILITY_ABS_DIFF = 0.015
MIN_CLASS_COUNT = 20
MIN_CLASS_TOP1_AGREEMENT = MIN_TOP1_AGREEMENT
MIN_CLASS_KEEP_REJECT_AGREEMENT = 0.95
_REPO_ROOT = Path(__file__).resolve().parents[2]
PACKAGED_FLOAT32_MODEL = _REPO_ROOT / "src" / "eegprep" / "plugins" / "ICLabel" / "iclabel.onnx"
PACKAGED_MODEL = _REPO_ROOT / "src" / "eegprep" / "plugins" / "ICLabel" / "iclabel_int8.onnx"
DEFAULT_FROZEN_MANIFEST = Path(__file__).with_name("evaluation_manifest.json")
DEFAULT_EVALUATION_FEATURES = Path(__file__).with_name("evaluation_features.npz")
DEFAULT_TEACHER_PROBABILITIES = Path(__file__).with_name("evaluation_teacher_probabilities.npy")
DEFAULT_REPORT = Path(__file__).with_name("parity_report.json")
_HASH_CHUNK_SIZE = 1024 * 1024
# ONNX Runtime float32 probabilities differ across CPUs by about 1e-6 (eager PyTorch versus
# ONNX Runtime: 1.19e-06 on the evaluation set), and the drift metrics move by at most as much.
# The other metrics are counts and ratios whose decisions sit at least 0.0024 from a tie or
# threshold, so they must match exactly.
_DRIFT_METRICS = ("max_probability_abs_diff", "mean_probability_abs_diff")
_DRIFT_METRIC_TOLERANCE = 1e-5
# A fresh float32 export need not be byte-identical to the packaged one across PyTorch versions;
# its raw network outputs on the evaluation features must agree to the cross-CPU float32 noise
# above, which is also the atol the native ICLabel tests use against PyTorch and MATLAB.
FLOAT32_REGENERATION_TOLERANCE = 1e-5


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(_HASH_CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _require_sha256(path: Path, expected_sha256: str, description: str) -> None:
    # Fail closed: gate metrics are only meaningful for the exact frozen inputs.
    actual_sha256 = _sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"ICLabel {description} SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}")


def load_frozen_manifest(path: Path = DEFAULT_FROZEN_MANIFEST) -> dict[str, Any]:
    """Load and validate the committed, pre-quantization evaluation manifest."""
    with Path(path).open(encoding="utf-8") as handle:
        manifest = json.load(handle)
    _validate_frozen_manifest(manifest)
    return manifest


def _validate_frozen_manifest(manifest: Mapping[str, Any]) -> None:
    if manifest.get("status") != "frozen":
        raise ValueError("ICLabel evaluation manifest must have status='frozen'")
    policy = manifest.get("selection_policy")
    if not isinstance(policy, Mapping):
        raise ValueError("ICLabel evaluation manifest is missing selection_policy")
    if policy.get("confidence_based_filtering") is not False:
        raise ValueError("ICLabel evaluation selection cannot use confidence filtering")
    if policy.get("label_based_selection") is not False:
        raise ValueError("ICLabel evaluation selection cannot use label filtering")
    if policy.get("selection_declared_before_quantized_evaluation") is not True:
        raise ValueError("ICLabel evaluation selection must be declared before quantized evaluation")

    evaluation = manifest.get("evaluation")
    if not isinstance(evaluation, Mapping) or not isinstance(evaluation.get("recordings"), list):
        raise ValueError("ICLabel manifest is missing evaluation recordings")
    for entry in ("feature_archive", "teacher_probabilities"):
        metadata = evaluation.get(entry)
        if not isinstance(metadata, Mapping) or not all(
            isinstance(metadata.get(field), str) for field in ("path", "sha256")
        ):
            raise ValueError(f"ICLabel evaluation {entry} metadata must include path and sha256")
    datasets = manifest.get("datasets")
    if not isinstance(datasets, Mapping) or not datasets:
        raise ValueError("ICLabel manifest is missing datasets")
    subjects = {dataset: [] for dataset in datasets}
    total = 0
    for recording in evaluation["recordings"]:
        if not isinstance(recording, Mapping):
            raise ValueError("ICLabel evaluation recording must be an object")
        dataset = recording.get("dataset")
        if dataset not in datasets:
            raise ValueError(f"ICLabel evaluation recording has unknown dataset {dataset}")
        for field in ("subject", "source_path", "size_bytes", "md5"):
            if field not in recording:
                raise ValueError(f"ICLabel evaluation recording is missing {field}")
        count = recording.get("component_count")
        if not isinstance(count, int) or count < 1 or recording.get("component_indices") != list(range(count)):
            raise ValueError(f"ICLabel evaluation recordings must retain all {count} components in order")
        total += count
        subjects[dataset].append(recording["subject"])

    if not total or evaluation.get("component_count") != total:
        raise ValueError("ICLabel evaluation component_count does not match its recordings")
    if any(ids != sorted(set(ids)) for ids in subjects.values()):
        raise ValueError("ICLabel evaluation subjects must be unique and sorted within each dataset")
    if policy.get("evaluation_subjects") != subjects:
        raise ValueError("ICLabel evaluation subject policy does not match its recordings")


def load_feature_archive(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load saved float32 topography, PSD, and autocorrelation features."""
    with np.load(path, allow_pickle=False) as archive:
        features = tuple(np.asarray(archive[name], dtype=np.float32) for name in ("topo", "psd", "autocorr"))
    _validate_feature_arrays(features)
    return features


def load_verified_feature_archive(path: Path, manifest: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load the evaluation features only when their frozen hash and count match the manifest."""
    evaluation = manifest["evaluation"]
    _require_sha256(path, evaluation["feature_archive"]["sha256"], "evaluation feature archive")
    features = load_feature_archive(path)
    if features[0].shape[3] != evaluation["component_count"]:
        raise ValueError(
            f"ICLabel evaluation feature archive has {features[0].shape[3]} components; "
            f"expected {evaluation['component_count']}"
        )
    return features


def load_verified_teacher(path: Path, manifest: Mapping[str, Any]) -> np.ndarray:
    """Load the frozen float32 teacher probabilities after checking their hash and shape."""
    evaluation = manifest["evaluation"]
    _require_sha256(path, evaluation["teacher_probabilities"]["sha256"], "teacher probabilities")
    teacher = np.load(path, allow_pickle=False)
    expected_shape = (evaluation["component_count"], len(ICLABEL_CLASSES))
    if teacher.dtype != np.float32 or teacher.shape != expected_shape:
        raise ValueError(
            f"ICLabel teacher probabilities must be float32 {expected_shape}, got {teacher.dtype} {teacher.shape}"
        )
    return teacher


def write_teacher_probabilities(
    float32_artifact: Path,
    output: Path = DEFAULT_TEACHER_PROBABILITIES,
    evaluation_features: Path = DEFAULT_EVALUATION_FEATURES,
    manifest: Path = DEFAULT_FROZEN_MANIFEST,
) -> str:
    """Freeze float32 teacher probabilities for the evaluation set and return their SHA-256.

    Run this only when ``netICL.mat`` or the evaluation features change, then
    record the returned hash in ``evaluation_manifest.json``.
    """
    features = load_verified_feature_archive(evaluation_features, load_frozen_manifest(manifest))
    np.save(output, predict_features(float32_artifact, features))
    return _sha256(output)


def _validate_feature_arrays(features: Sequence[np.ndarray]) -> None:
    if len(features) != 3:
        raise ValueError("ICLabel feature archive must contain topo, psd, and autocorr arrays")
    shapes = [array.shape for array in features]
    if len(shapes[0]) != 4 or shapes[0][:3] != (32, 32, 1):
        raise ValueError(f"ICLabel topography features must have shape (32, 32, 1, n), got {shapes[0]}")
    if len(shapes[1]) != 4 or len(shapes[2]) != 4 or shapes[1][:3] != (1, 100, 1) or shapes[2][:3] != (1, 100, 1):
        raise ValueError(f"ICLabel PSD/autocorrelation features must have shape (1, 100, 1, n), got {shapes[1:]}")
    if shapes[0][3] == 0 or not (shapes[0][3] == shapes[1][3] == shapes[2][3]):
        raise ValueError("ICLabel feature arrays must contain the same component count")
    if not all(np.isfinite(array).all() for array in features):
        raise ValueError("ICLabel feature arrays must be finite")


def network_inputs_from_features(features: Sequence[np.ndarray]) -> dict[str, np.ndarray]:
    """Build named network inputs with the production ICLabel augmentation."""
    _validate_feature_arrays(features)
    return dict(zip(INPUT_NAMES, prepare_network_inputs(features)))


def run_network(model_path: Path, features: Sequence[np.ndarray]) -> np.ndarray:
    """Return the raw network output of an ICLabel ONNX model, one row per augmented component."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    (output,) = session.run([OUTPUT_NAME], network_inputs_from_features(features))
    return np.asarray(output, dtype=np.float32)


def predict_features(model_path: Path, features: Sequence[np.ndarray]) -> np.ndarray:
    """Run an ICLabel ONNX model and return one 7-class row per component."""
    return postprocess_network_output(run_network(model_path, features))


def _rejection_flags(classifications: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    eeg = {"etc": {"ic_classification": {"ICLabel": {"classifications": classifications}}}}
    return np.asarray(eeg_icflag(eeg, thresholds)["reject"]["gcompreject"], dtype=bool)


def _per_class_outcome(per_class: Mapping[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Split classes into evaluated, unverified, and gate failures.

    ``MIN_CLASS_COUNT``, ``MIN_CLASS_TOP1_AGREEMENT``, and ``MIN_CLASS_KEEP_REJECT_AGREEMENT``
    are the only thresholds. A class below the count is unverified. A class at or above the
    count is evaluated only when both agreement floors hold; each missed floor is a failure.
    """
    missing = [name for name in ICLABEL_CLASSES if name not in per_class]
    if missing:
        return (
            [],
            [],
            [
                f"gate_failures: per_class_agreement is missing {missing}. "
                "Pass the per_class_agreement dict returned by compare_predictions."
            ],
        )
    evaluated: list[str] = []
    unverified: list[str] = []
    failures: list[str] = []
    remedy = "Correct the int8 quantization and rerun the gate. Floor changes require a reviewed human pull request."
    for name in ICLABEL_CLASSES:
        row = per_class[name]
        count = int(row["count"])
        if count < MIN_CLASS_COUNT:
            unverified.append(name)
            continue
        top1 = float(row["top1_agreement"])
        keep = float(row["keep_reject_agreement"])
        passed = True
        if not top1 >= MIN_CLASS_TOP1_AGREEMENT:
            passed = False
            failures.append(
                f"gate_failures: {name} has {count} components but top-1 agreement {top1} is below "
                f"{MIN_CLASS_TOP1_AGREEMENT}. {remedy}"
            )
        if not keep >= MIN_CLASS_KEEP_REJECT_AGREEMENT:
            passed = False
            failures.append(
                f"gate_failures: {name} has {count} components but keep-or-reject agreement {keep} is below "
                f"{MIN_CLASS_KEEP_REJECT_AGREEMENT}. {remedy}"
            )
        if passed:
            evaluated.append(name)
    return evaluated, unverified, failures


def compare_predictions(
    teacher: np.ndarray,
    model_probabilities: np.ndarray,
    thresholds: np.ndarray = DEFAULT_ICFLAG_THRESHOLDS,
) -> dict[str, Any]:
    """Compare model probabilities with the teacher's: values, class labels, and keep/reject decisions.

    ``evaluated_classes`` met the count and both agreement floors. ``unverified_classes`` had fewer
    than ``MIN_CLASS_COUNT`` components. A class that misses a floor is in neither list;
    ``gate_failures`` names it from the same rule.
    """
    teacher = np.asarray(teacher, dtype=float)
    model_probabilities = np.asarray(model_probabilities, dtype=float)
    if teacher.shape != model_probabilities.shape or teacher.ndim != 2 or teacher.shape[1] != len(ICLABEL_CLASSES):
        raise ValueError("ICLabel predictions must be matching (components, 7) arrays")
    if not np.isfinite(teacher).all() or not np.isfinite(model_probabilities).all():
        raise ValueError("ICLabel predictions must be finite")

    teacher_labels = np.argmax(teacher, axis=1)
    model_labels = np.argmax(model_probabilities, axis=1)
    teacher_reject = _rejection_flags(teacher, thresholds)
    model_reject = _rejection_flags(model_probabilities, thresholds)
    per_class: dict[str, dict[str, Any]] = {}
    for class_index, class_name in enumerate(ICLABEL_CLASSES):
        selected = teacher_labels == class_index
        count = int(np.sum(selected))
        if count == 0:
            top1 = keep_reject = drift = None
        else:
            top1 = float(np.mean(model_labels[selected] == class_index))
            keep_reject = float(np.mean(teacher_reject[selected] == model_reject[selected]))
            drift = float(np.max(np.abs(teacher[selected] - model_probabilities[selected])))
        per_class[class_name] = {
            "count": count,
            "top1_agreement": top1,
            "keep_reject_agreement": keep_reject,
            "max_probability_abs_diff": drift,
        }
    evaluated_classes, unverified_classes, _ = _per_class_outcome(per_class)

    return {
        "sample_count": int(teacher.shape[0]),
        "max_probability_abs_diff": float(np.max(np.abs(teacher - model_probabilities))),
        "mean_probability_abs_diff": float(np.mean(np.abs(teacher - model_probabilities))),
        "top1_agreement": float(np.mean(teacher_labels == model_labels)),
        "keep_reject_agreement": float(np.mean(teacher_reject == model_reject)),
        "teacher_class_distribution": {
            name: int(np.sum(teacher_labels == index)) for index, name in enumerate(ICLABEL_CLASSES)
        },
        "model_class_distribution": {
            name: int(np.sum(model_labels == index)) for index, name in enumerate(ICLABEL_CLASSES)
        },
        "per_class_agreement": per_class,
        "evaluated_classes": evaluated_classes,
        "unverified_classes": unverified_classes,
    }


def gate_failures(metrics: Mapping[str, Any]) -> list[str]:
    """Return one message per gate criterion that ``metrics`` fails; empty means it passes.

    The aggregate criteria always apply. A class with fewer than ``MIN_CLASS_COUNT`` components
    is unverified and is not a failure. A class at or above that count fails when its top-1 or
    keep-or-reject agreement is below its floor. Those class lists come from ``_per_class_outcome``.
    """
    # Written as ``not (value >= limit)`` so a NaN metric fails instead of passing.
    failures = []
    top1 = float(metrics["top1_agreement"])
    if not top1 >= MIN_TOP1_AGREEMENT:
        failures.append(f"top-1 agreement {top1:.4f} is below {MIN_TOP1_AGREEMENT}")
    keep_reject = float(metrics["keep_reject_agreement"])
    if not keep_reject >= MIN_KEEP_REJECT_AGREEMENT:
        failures.append(f"keep-or-reject agreement {keep_reject:.4f} is below {MIN_KEEP_REJECT_AGREEMENT}")
    drift = float(metrics["max_probability_abs_diff"])
    if not drift <= MAX_PROBABILITY_ABS_DIFF:
        failures.append(f"maximum probability difference {drift:.6f} exceeds {MAX_PROBABILITY_ABS_DIFF}")
    per_class = metrics.get("per_class_agreement")
    if not isinstance(per_class, Mapping):
        failures.append(
            "gate_failures: metrics has no per_class_agreement. Pass the dict returned by compare_predictions."
        )
        return failures
    failures.extend(_per_class_outcome(per_class)[2])
    return failures


def _metrics_match(actual: Any, wanted: Any, key: str) -> bool:
    if key in _DRIFT_METRICS and isinstance(actual, (int, float)) and isinstance(wanted, (int, float)):
        return abs(float(actual) - float(wanted)) <= _DRIFT_METRIC_TOLERANCE
    if isinstance(actual, Mapping) and isinstance(wanted, Mapping):
        if set(actual) != set(wanted):
            return False
        return all(_metrics_match(actual[name], wanted[name], str(name)) for name in actual)
    if isinstance(actual, list) and isinstance(wanted, list):
        if len(actual) != len(wanted):
            return False
        return all(_metrics_match(item, other, key) for item, other in zip(actual, wanted))
    return bool(actual == wanted)


def report_mismatches(report: Mapping[str, Any], reference: Mapping[str, Any]) -> list[str]:
    """Verify the reference report's digest and compare its gate and metrics with the new report.

    Drift metrics, including per-class probability differences, may differ by
    ``_DRIFT_METRIC_TOLERANCE``. Every other gate and metric value must be equal.
    """
    mismatches = []
    if reference.get("report_sha256") != _report_sha256(reference):
        mismatches.append(
            "report_mismatches: report_sha256 does not match the reference report's contents. "
            "Restore the reviewed reference report and rerun the parity check."
        )
    if report["gate"] != reference["gate"]:
        mismatches.append(f"gate: {report['gate']} != {reference['gate']}")
    metrics, expected = report["metrics"], reference["metrics"]
    for key in sorted(metrics.keys() | expected.keys()):
        actual, wanted = metrics.get(key), expected.get(key)
        if not _metrics_match(actual, wanted, key):
            mismatches.append(f"metrics.{key}: {actual!r} != {wanted!r}")
    return mismatches


def quantize_weight_only(model_input: Path, model_output: Path) -> Path:
    """Write a Conv-weight-only int8 QDQ artifact with float inputs and outputs."""
    import onnx
    from onnx import helper, numpy_helper

    model = onnx.load(str(model_input))
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    replacement_initializers = []
    quantized_weight_names = set()
    dequant_nodes = {}
    graph_nodes = list(model.graph.node)
    for node in graph_nodes:
        if node.op_type != "Conv" or len(node.input) < 2:
            continue
        weight_name = node.input[1]
        initializer = initializers.get(weight_name)
        if initializer is None:
            raise ValueError(f"ICLabel Conv weight {weight_name!r} is not an initializer")
        weights = numpy_helper.to_array(initializer).astype(np.float32, copy=False)
        axes = tuple(range(1, weights.ndim))
        scale = np.max(np.abs(weights), axis=axes) / 127.0
        scale = np.where(scale == 0, 1.0, scale).astype(np.float32)
        reshape = (scale.shape[0],) + (1,) * (weights.ndim - 1)
        quantized = np.clip(np.rint(weights / scale.reshape(reshape)), -127, 127).astype(np.int8)
        int8_name = f"{weight_name}_int8"
        scale_name = f"{weight_name}_scale"
        zero_point_name = f"{weight_name}_zero_point"
        dequant_name = f"{weight_name}_dequantized"
        quantized_weight_names.add(weight_name)
        replacement_initializers.extend(
            [
                numpy_helper.from_array(quantized, name=int8_name),
                numpy_helper.from_array(scale, name=scale_name),
                numpy_helper.from_array(np.zeros(scale.shape, dtype=np.int8), name=zero_point_name),
            ]
        )
        dequant_nodes[id(node)] = helper.make_node(
            "DequantizeLinear",
            [int8_name, scale_name, zero_point_name],
            [dequant_name],
            name=f"{weight_name}_dequantize",
            axis=0,
        )
        node.input[1] = dequant_name

    if not dequant_nodes:
        raise ValueError("ICLabel model contains no Conv weights to quantize")
    kept_initializers = [
        initializer for initializer in model.graph.initializer if initializer.name not in quantized_weight_names
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers + replacement_initializers)
    nodes = []
    for node in graph_nodes:
        nodes.append(dequant_nodes.get(id(node)))
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(node for node in nodes if node is not None)
    onnx.checker.check_model(model)
    model_output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(model_output))
    return model_output


def evaluate_model(
    model: Path,
    evaluation_features: Path = DEFAULT_EVALUATION_FEATURES,
    teacher_probabilities: Path = DEFAULT_TEACHER_PROBABILITIES,
    manifest: Path = DEFAULT_FROZEN_MANIFEST,
    float32_model: Path = PACKAGED_FLOAT32_MODEL,
) -> dict[str, Any]:
    """Evaluate an int8 ICLabel model against the frozen teacher on the evaluation set.

    The report also records the full-precision network ``float32_model`` (size and SHA-256,
    under the packaged ``iclabel.onnx`` path label) as ``float32_model``. It defaults to the
    packaged file; ``main`` passes the float32 artifact being quantized, so a regeneration
    records the network it is about to ship and not the one it replaces.
    """
    frozen_manifest = load_frozen_manifest(manifest)
    evaluation = frozen_manifest["evaluation"]
    features = load_verified_feature_archive(evaluation_features, frozen_manifest)
    teacher = load_verified_teacher(teacher_probabilities, frozen_manifest)
    thresholds = np.asarray(DEFAULT_ICFLAG_THRESHOLDS, dtype=float)
    metrics = compare_predictions(teacher, predict_features(model, features), thresholds)
    _attach_class_sources(metrics, teacher, frozen_manifest)
    report = {
        "manifest": Path(manifest).name,
        "evaluation_features": {
            "path": evaluation["feature_archive"]["path"],
            "sha256": evaluation["feature_archive"]["sha256"],
            "component_count": evaluation["component_count"],
        },
        "teacher_probabilities": {
            "path": evaluation["teacher_probabilities"]["path"],
            "sha256": evaluation["teacher_probabilities"]["sha256"],
        },
        "class_names": list(ICLABEL_CLASSES),
        "thresholds": [[None if np.isnan(value) else float(value) for value in row] for row in thresholds],
        "gate": {
            "minimum_top1_agreement": MIN_TOP1_AGREEMENT,
            "minimum_keep_reject_agreement": MIN_KEEP_REJECT_AGREEMENT,
            "maximum_probability_abs_diff": MAX_PROBABILITY_ABS_DIFF,
            "minimum_class_count": MIN_CLASS_COUNT,
            "minimum_class_top1_agreement": MIN_CLASS_TOP1_AGREEMENT,
            "minimum_class_keep_reject_agreement": MIN_CLASS_KEEP_REJECT_AGREEMENT,
        },
        "quantization": (
            "int8 Conv weights per output channel with a float DequantizeLinear before each Conv; "
            "float32 model inputs, outputs, and softmax; feature extraction, augmentation, and "
            "output averaging unchanged from iclabel.py"
        ),
        "packaged_model": {
            "path": PACKAGED_MODEL.relative_to(_REPO_ROOT).as_posix(),
            "size_bytes": Path(model).stat().st_size,
            "sha256": _sha256(model),
        },
        # The full-precision network every native run loads, and the frozen teacher's source;
        # recorded so a change to it is visible in the report and caught by release.yml.
        "float32_model": {
            "path": PACKAGED_FLOAT32_MODEL.relative_to(_REPO_ROOT).as_posix(),
            "size_bytes": Path(float32_model).stat().st_size,
            "sha256": _sha256(float32_model),
        },
        "gate_pass": not gate_failures(metrics),
        "metrics": metrics,
    }
    report["report_sha256"] = _report_sha256(report)
    return report


def _attach_class_sources(metrics: dict[str, Any], teacher: np.ndarray, manifest: Mapping[str, Any]) -> None:
    labels = np.argmax(np.asarray(teacher), axis=1)
    recordings = manifest["evaluation"]["recordings"]
    subjects = {name: [] for name in ICLABEL_CLASSES}
    offset = 0
    for recording in recordings:
        width = len(recording["component_indices"])
        if offset + width > len(labels):
            raise ValueError(
                "evaluate_model: the teacher has fewer rows than evaluation_manifest.json recordings. "
                "Regenerate the teacher from evaluation_features.npz without reordering recordings."
            )
        present = {ICLABEL_CLASSES[int(label)] for label in labels[offset : offset + width]}
        offset += width
        subject = f"{recording['dataset']}/{recording['subject']}"
        for name in present:
            subjects[name].append(subject)
    if offset != len(labels):
        raise ValueError(
            f"evaluate_model: the teacher has {len(labels)} components but the manifest recordings cover {offset}. "
            "Regenerate the teacher from evaluation_features.npz without reordering recordings."
        )
    for name in ICLABEL_CLASSES:
        row = metrics["per_class_agreement"][name]
        row["subjects"] = subjects[name]
        row["datasets"] = sorted({subject.split("/")[0] for subject in subjects[name]})
        if bool(row["count"]) != bool(subjects[name]):
            raise ValueError(
                f"evaluate_model: {name} has {row['count']} components and subjects {subjects[name]}. "
                "Keep the teacher row order aligned with evaluation_manifest.json recordings."
            )


def _without_drift(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _without_drift(item) for key, item in value.items() if key not in _DRIFT_METRICS}
    if isinstance(value, list):
        return [_without_drift(item) for item in value]
    return value


def _report_sha256(report: Mapping[str, Any]) -> str:
    """SHA-256 of the report with ``report_sha256`` and probability-drift fields removed.

    Those drift fields move by about 1e-6 across CPUs, and the hash cannot include itself.
    """
    payload = {key: value for key, value in report.items() if key != "report_sha256"}
    encoded = json.dumps(_without_drift(payload), indent=2, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(encoded).hexdigest()


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--float32-artifact",
        type=Path,
        required=True,
        help="float32 ONNX export of netICL.mat written by export_iclabel_onnx.py",
    )
    parser.add_argument("--output", type=Path, required=True, help="where to write the int8 model")
    parser.add_argument(
        "--require-float32-close-to",
        type=Path,
        help=(
            "fail unless the float32 artifact's raw outputs on the evaluation features are within "
            f"{FLOAT32_REGENERATION_TOLERANCE} of this model's (the packaged iclabel.onnx)"
        ),
    )
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="parity report, written only on success")
    parser.add_argument(
        "--require-identical-to",
        type=Path,
        help="fail unless the new model's raw outputs on the evaluation features equal this model's exactly",
    )
    parser.add_argument(
        "--require-matching-report",
        type=Path,
        help="verify the committed report's digest and require its gate and metrics to match the new report",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_FROZEN_MANIFEST,
        help="frozen evaluation manifest (defaults to evaluation_manifest.json)",
    )
    parser.add_argument(
        "--evaluation-features",
        type=Path,
        default=DEFAULT_EVALUATION_FEATURES,
        help="frozen evaluation feature archive (defaults to evaluation_features.npz)",
    )
    parser.add_argument(
        "--teacher-probabilities",
        type=Path,
        default=DEFAULT_TEACHER_PROBABILITIES,
        help="frozen float32 teacher probabilities (defaults to evaluation_teacher_probabilities.npy)",
    )
    args = parser.parse_args(argv)

    features: tuple[np.ndarray, np.ndarray, np.ndarray] | None = None
    if args.require_float32_close_to is not None:
        features = load_verified_feature_archive(args.evaluation_features, load_frozen_manifest(args.manifest))
        difference = float(
            np.max(
                np.abs(
                    run_network(args.float32_artifact, features) - run_network(args.require_float32_close_to, features)
                )
            )
        )
        if not difference <= FLOAT32_REGENERATION_TOLERANCE:
            raise SystemExit(
                f"ICLabel float32 export {args.float32_artifact} differs from {args.require_float32_close_to} "
                f"by {difference:.3e} on the evaluation features; the limit is {FLOAT32_REGENERATION_TOLERANCE}"
            )

    model = quantize_weight_only(args.float32_artifact, args.output)
    report = evaluate_model(
        model,
        evaluation_features=args.evaluation_features,
        teacher_probabilities=args.teacher_probabilities,
        manifest=args.manifest,
        float32_model=args.float32_artifact,
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    failures = gate_failures(report["metrics"])
    if failures:
        raise SystemExit(f"ICLabel int8 model {model} failed the frozen gate: {'; '.join(failures)}")
    if args.require_identical_to is not None:
        # Both models run here, in the same ONNX Runtime on the same CPU, so kernel
        # differences between machines cancel and exact equality is platform
        # independent: it fails only when the two networks differ.
        if features is None:
            features = load_verified_feature_archive(args.evaluation_features, load_frozen_manifest(args.manifest))
        if not np.array_equal(run_network(model, features), run_network(args.require_identical_to, features)):
            raise SystemExit(
                f"ICLabel int8 model {model} is not numerically identical to {args.require_identical_to} "
                "on the evaluation features"
            )
    if args.require_matching_report is not None:
        reference = json.loads(args.require_matching_report.read_text(encoding="utf-8"))
        mismatches = report_mismatches(report, reference)
        if mismatches:
            raise SystemExit(
                f"ICLabel parity report for {model} does not match {args.require_matching_report}: "
                + "; ".join(mismatches)
            )
    args.report.parent.mkdir(parents=True, exist_ok=True)
    with args.report.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=True)
        handle.write("\n")


if __name__ == "__main__":
    main()
