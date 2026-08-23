from __future__ import annotations

import argparse
import hashlib
import json
import math
import stat
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath

import numpy as np
from sklearn.metrics import f1_score, recall_score

from .config import NUM_CLASSES, RANDOM_SEED
from .synthetic_demo import (
    CLASS_FREQUENCIES,
    DemoResult,
    MISSING_NODE_PATTERN,
    NODE_FREQUENCY_OFFSET,
    NOISE_STD,
    SAMPLE_RATE,
    SIGNAL_SAMPLE_COUNT,
    SYNTHETIC_GENERATOR_VERSION,
    SYNTHETIC_HOP,
    SYNTHETIC_N_FFT,
    SYNTHETIC_TARGET_FREQ,
    SYNTHETIC_TARGET_TIME,
    run_demo,
    synthetic_test_label_sets,
)
from .validate_submission import validate_submission_predictions


BENCHMARK_MANIFEST_SCHEMA = "benchmark-manifest-v1"
BENCHMARK_REPORT_SCHEMA = "benchmark-report-v1"
BENCHMARK_FIXTURE_SCHEMA = "benchmark-fixture-v1"
BENCHMARK_GENERATOR_NAME = "wairc.synthetic_iq"
_BENCHMARK_MANIFEST_FILENAME = "benchmark-manifest.json"

_REPORT_FIELDS = frozenset(
    {
        "schemaVersion",
        "profile",
        "seed",
        "status",
        "metrics",
        "deterministic_signature",
        "runtime_seconds",
        "manifest",
        "artifacts",
    }
)
_METRIC_FIELDS = frozenset(
    {
        "exact_match_accuracy",
        "macro_f1",
        "per_class_recall",
        "threshold",
        "train_samples",
        "test_samples",
    }
)
_DEMO_RESULT_PATH_FIELDS = frozenset(
    {"output_dir", "submission_path", "model_path", "metrics_path"}
)
_DEMO_RESULT_FIELDS = _METRIC_FIELDS | _DEMO_RESULT_PATH_FIELDS
_CONDITION_REPORT_FIELDS = frozenset({"name", "metrics", "artifacts"})

_EXPECTED_FIXTURE_REDISTRIBUTION = {
    "status": "repository-authored-parameters-only",
    "license": "MIT",
    "raw_iq_included": False,
    "model_weights_included": False,
    "private_labels_included": False,
    "external_recordings_included": False,
}


@dataclass(frozen=True)
class BenchmarkCondition:
    name: str
    noise_std: float
    missing_node_pattern: tuple[int | None, ...]
    artifact_dir: str
    frequency_offset_hz: float = 0.0
    timing_offset_samples: int = 0
    signal_gain: float = 1.0


@dataclass(frozen=True)
class BenchmarkProfile:
    name: str
    train_samples_per_class: int
    conditions: tuple[BenchmarkCondition, ...] = ()


BENCHMARK_PROFILES = {
    "cpu-smoke": BenchmarkProfile(name="cpu-smoke", train_samples_per_class=2),
    "robustness-small": BenchmarkProfile(
        name="robustness-small",
        train_samples_per_class=2,
        conditions=(
            BenchmarkCondition("baseline", NOISE_STD, MISSING_NODE_PATTERN, "conditions/baseline"),
            BenchmarkCondition("all-nodes-present", NOISE_STD, (None,), "conditions/all-nodes-present"),
            BenchmarkCondition("high-noise", 0.20, MISSING_NODE_PATTERN, "conditions/high-noise"),
            BenchmarkCondition("node0-missing", NOISE_STD, (0,), "conditions/node0-missing"),
            BenchmarkCondition("node1-missing", NOISE_STD, (1,), "conditions/node1-missing"),
            BenchmarkCondition("node2-missing", NOISE_STD, (2,), "conditions/node2-missing"),
            BenchmarkCondition(
                "frequency-offset",
                NOISE_STD,
                MISSING_NODE_PATTERN,
                "conditions/frequency-offset",
                frequency_offset_hz=180.0,
            ),
            BenchmarkCondition(
                "timing-offset",
                NOISE_STD,
                MISSING_NODE_PATTERN,
                "conditions/timing-offset",
                timing_offset_samples=32,
            ),
            BenchmarkCondition(
                "low-gain",
                NOISE_STD,
                MISSING_NODE_PATTERN,
                "conditions/low-gain",
                signal_gain=0.5,
            ),
            BenchmarkCondition(
                "combined-stress",
                0.20,
                MISSING_NODE_PATTERN,
                "conditions/combined-stress",
                frequency_offset_hz=180.0,
                timing_offset_samples=32,
                signal_gain=0.5,
            ),
        ),
    ),
}


class _DuplicateJsonKeyError(ValueError):
    pass


def _unique_json_object(pairs: list[tuple[str, object]]) -> dict[str, object]:
    value: dict[str, object] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateJsonKeyError
        value[key] = item
    return value

_SUPPORTED_ROBUSTNESS_CONDITION_SEQUENCES = (
    ("baseline", "high-noise", "node0-missing"),
    (
        "baseline",
        "high-noise",
        "node0-missing",
        "frequency-offset",
        "timing-offset",
        "low-gain",
    ),
    (
        "baseline",
        "high-noise",
        "node0-missing",
        "frequency-offset",
        "timing-offset",
        "low-gain",
        "combined-stress",
    ),
    (
        "baseline",
        "high-noise",
        "node0-missing",
        "node1-missing",
        "node2-missing",
        "frequency-offset",
        "timing-offset",
        "low-gain",
        "combined-stress",
    ),
    tuple(condition.name for condition in BENCHMARK_PROFILES["robustness-small"].conditions),
)

_CONDITION_BASE_FIELDS = frozenset({"name", "noise_std", "missing_node_pattern"})
_CONDITION_CONTROL_DEFAULTS = {
    "frequency_offset_hz": 0.0,
    "timing_offset_samples": 0,
    "signal_gain": 1.0,
}
_CONDITION_FULL_FIELDS = _CONDITION_BASE_FIELDS | frozenset(_CONDITION_CONTROL_DEFAULTS)


@dataclass(frozen=True)
class BenchmarkResult:
    output_dir: str
    profile: str
    seed: int
    manifest_path: str
    report_path: str
    exact_match_accuracy: float
    deterministic_signature: str


def _canonical_json(value: object) -> bytes:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _condition_manifest(condition: BenchmarkCondition) -> dict[str, object]:
    return {
        "name": condition.name,
        "noise_std": condition.noise_std,
        "missing_node_pattern": list(condition.missing_node_pattern),
        "frequency_offset_hz": condition.frequency_offset_hz,
        "timing_offset_samples": condition.timing_offset_samples,
        "signal_gain": condition.signal_gain,
    }


def _manifest(profile: BenchmarkProfile, seed: int) -> dict[str, object]:
    return {
        "schemaVersion": BENCHMARK_MANIFEST_SCHEMA,
        "profile": profile.name,
        "seed": seed,
        "generator": {
            "name": BENCHMARK_GENERATOR_NAME,
            "version": SYNTHETIC_GENERATOR_VERSION,
        },
        "data": {
            "sample_rate_hz": SAMPLE_RATE,
            "node_count": 3,
            "num_classes": NUM_CLASSES,
            "class_mapping": list(range(NUM_CLASSES)),
            "class_frequencies_hz": [float(value) for value in CLASS_FREQUENCIES],
            "signal_sample_count": SIGNAL_SAMPLE_COUNT,
            "noise_std": NOISE_STD,
            "node_frequency_offset_hz": NODE_FREQUENCY_OFFSET,
            "missing_node_pattern": list(MISSING_NODE_PATTERN),
        },
        "transform": {
            "profile": "stft-v1",
            "n_fft": SYNTHETIC_N_FFT,
            "hop": SYNTHETIC_HOP,
            "target_freq": SYNTHETIC_TARGET_FREQ,
            "target_time": SYNTHETIC_TARGET_TIME,
        },
        "training": {
            "model": "sklearn.OneVsRestClassifier(LogisticRegression)",
            "train_samples_per_class": profile.train_samples_per_class,
            "solver": "liblinear",
            "max_iter": 500,
            "C": 10.0,
        },
        "evaluation": {
            "metric": "exact_match_accuracy",
            "additional_metrics": ["macro_f1", "per_class_recall"],
            "synthetic_only": True,
            "conditions": [
                _condition_manifest(condition)
                for condition in (
                    profile.conditions
                    or (BenchmarkCondition("cpu-smoke", NOISE_STD, MISSING_NODE_PATTERN, "demo"),)
                )
            ],
        },
    }


def _metrics(result: DemoResult) -> dict[str, object]:
    return {
        "exact_match_accuracy": float(result.exact_match_accuracy),
        "macro_f1": float(result.macro_f1),
        "per_class_recall": [float(value) for value in result.per_class_recall],
        "threshold": float(result.threshold),
        "train_samples": int(result.train_samples),
        "test_samples": int(result.test_samples),
    }


def _signature(manifest: dict[str, object], metrics: dict[str, object]) -> str:
    return hashlib.sha256(_canonical_json({"manifest": manifest, "metrics": metrics})).hexdigest()


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"Report field {field!r} must be numeric")
    try:
        number = float(value)
    except OverflowError:
        raise ValueError(f"Report field {field!r} must be finite") from None
    if not math.isfinite(number):
        raise ValueError(f"Report field {field!r} must be finite")
    return number


def _metric_summary(metrics: object) -> dict[str, object]:
    if not isinstance(metrics, dict):
        raise ValueError("Report metrics must be an object")
    if set(metrics) != _METRIC_FIELDS:
        raise ValueError("Report metrics do not match the supported schema")
    exact_match = _number(metrics.get("exact_match_accuracy"), "exact_match_accuracy")
    macro_f1 = _number(metrics.get("macro_f1"), "macro_f1")
    threshold = _number(metrics.get("threshold"), "threshold")
    recall = metrics.get("per_class_recall")
    if not isinstance(recall, list) or len(recall) != NUM_CLASSES:
        raise ValueError(f"Report per_class_recall must contain {NUM_CLASSES} values")
    recall_values = [_number(value, "per_class_recall") for value in recall]
    if any(not 0.0 <= value <= 1.0 for value in [exact_match, macro_f1, threshold, *recall_values]):
        raise ValueError("Report metrics must be between 0 and 1")
    for field in ("train_samples", "test_samples"):
        value = metrics.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise ValueError(f"Report {field} must be a positive integer")
    test_samples = metrics["test_samples"]
    return {
        "exact_match_accuracy": exact_match,
        "macro_f1": macro_f1,
        "mean_recall": sum(recall_values) / len(recall_values),
        "min_recall": min(recall_values),
        "threshold": threshold,
        "test_samples": test_samples,
    }


def _sha256_digest(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _relative_name(value: object, field: str) -> str:
    if (
        not isinstance(value, str)
        or not value
        or "`" in value
        or not value.isprintable()
    ):
        raise ValueError(f"Report field {field!r} must be a non-empty relative path")
    windows_path = PureWindowsPath(value)
    normalized = value.replace("\\", "/")
    posix_path = PurePosixPath(normalized)
    if (
        windows_path.is_absolute()
        or bool(windows_path.drive)
        or bool(windows_path.root)
        or posix_path.is_absolute()
        or ".." in windows_path.parts
        or ".." in posix_path.parts
        or normalized in {"", "."}
    ):
        raise ValueError(f"Report field {field!r} must be a relative path")
    return posix_path.as_posix()


def _relative_names(value: object, field: str) -> list[str]:
    if not isinstance(value, list):
        raise ValueError(f"Report field {field!r} must be a list of relative paths")
    names = [_relative_name(item, field) for item in value]
    if any(item != name for item, name in zip(value, names, strict=True)):
        raise ValueError(f"Report field {field!r} must use canonical POSIX paths")
    if not names:
        raise ValueError(f"Report field {field!r} must not be empty")
    if len(names) != len(set(names)):
        raise ValueError(f"Report field {field!r} must not contain duplicate paths")
    return names


def _expected_condition_artifacts(condition: BenchmarkCondition) -> list[str]:
    return [
        f"{condition.artifact_dir}/metrics.json",
        f"{condition.artifact_dir}/submission.txt",
    ]


def _supported_robustness_conditions(names: tuple[str, ...]) -> tuple[BenchmarkCondition, ...]:
    if names not in _SUPPORTED_ROBUSTNESS_CONDITION_SEQUENCES:
        raise ValueError("Report conditions do not match a supported benchmark profile revision")
    conditions_by_name = {
        condition.name: condition for condition in BENCHMARK_PROFILES["robustness-small"].conditions
    }
    return tuple(conditions_by_name[name] for name in names)


def _safe_file_name(path: Path) -> str:
    raw_path = str(path)
    windows_path = PureWindowsPath(raw_path)
    if "\\" in raw_path or windows_path.drive:
        name = windows_path.name
    else:
        name = PurePosixPath(raw_path).name
    if (
        name in {"", ".", ".."}
        or not name.isprintable()
    ):
        return "invalid"
    return name


def _validate_report_fields(report: object) -> dict[str, object]:
    if not isinstance(report, dict) or report.get("schemaVersion") != BENCHMARK_REPORT_SCHEMA:
        raise ValueError(f"Expected {BENCHMARK_REPORT_SCHEMA} report")
    if set(report) != _REPORT_FIELDS:
        raise ValueError("Benchmark report does not match the supported schema")
    profile = report.get("profile")
    status = report.get("status")
    signature = report.get("deterministic_signature")
    seed = report.get("seed")
    if not isinstance(profile, str) or profile not in BENCHMARK_PROFILES:
        raise ValueError("Report profile is not supported")
    if status != "passed":
        raise ValueError("Report status must be 'passed'")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Report seed must be an integer")
    if not _sha256_digest(signature):
        raise ValueError("Report deterministic_signature must be a SHA-256 hex digest")

    runtime_seconds = _number(report.get("runtime_seconds"), "runtime_seconds")
    if runtime_seconds < 0:
        raise ValueError("Report runtime_seconds must be non-negative")
    raw_manifest_name = report.get("manifest")
    manifest_name = _relative_name(raw_manifest_name, "manifest")
    if raw_manifest_name != _BENCHMARK_MANIFEST_FILENAME:
        raise ValueError("Report manifest must be the original sibling benchmark-manifest.json")
    artifact_names = _relative_names(report.get("artifacts"), "artifacts")

    raw_metrics = report.get("metrics")
    rows: list[tuple[str, dict[str, object]]] = []
    condition_artifacts: list[str] = []
    if isinstance(raw_metrics, dict) and "conditions" in raw_metrics:
        if profile != "robustness-small":
            raise ValueError("Report conditions are only supported for robustness-small")
        if set(raw_metrics) != {"conditions"}:
            raise ValueError("Report robustness metrics do not match the supported schema")
        conditions = raw_metrics["conditions"]
        if not isinstance(conditions, list) or not conditions:
            raise ValueError("Report conditions must be a non-empty list")
        condition_names: list[str] = []
        for condition in conditions:
            if not isinstance(condition, dict):
                raise ValueError("Each report condition must be an object")
            if set(condition) != _CONDITION_REPORT_FIELDS:
                raise ValueError("Report condition does not match the supported schema")
            name = condition.get("name")
            if (
                not isinstance(name, str)
                or not name
                or any(character not in "abcdefghijklmnopqrstuvwxyz0123456789-_" for character in name)
            ):
                raise ValueError("Each report condition must have a non-empty name")
            condition_names.append(name)
        expected_conditions = _supported_robustness_conditions(tuple(condition_names))
        for condition, expected_condition in zip(conditions, expected_conditions, strict=True):
            name = expected_condition.name
            rows.append((name, _metric_summary(condition.get("metrics"))))
            artifacts = _relative_names(condition.get("artifacts"), "condition artifacts")
            if artifacts != _expected_condition_artifacts(expected_condition):
                raise ValueError("Report condition artifacts do not match the benchmark profile")
            condition_artifacts.extend(artifacts)
        if condition_artifacts != artifact_names:
            raise ValueError("Report artifacts do not match condition artifacts")
    else:
        if profile != "cpu-smoke":
            raise ValueError("robustness-small reports must contain conditions")
        rows.append((profile, _metric_summary(raw_metrics)))
        if artifact_names != ["demo/metrics.json", "demo/submission.txt"]:
            raise ValueError("Report artifacts do not match the cpu-smoke profile")

    return {
        "profile": profile,
        "status": status,
        "signature": signature,
        "seed": seed,
        "manifestName": manifest_name,
        "artifactNames": artifact_names,
        "rows": rows,
        "conditionCount": len(rows),
    }


def _load_json_object(path: Path, kind: str) -> dict[str, object]:
    try:
        path_status = path.stat()
    except FileNotFoundError:
        raise ValueError(f"Referenced benchmark {kind} was not found") from None
    except OSError:
        raise ValueError(f"Referenced benchmark {kind} could not be read") from None
    if not stat.S_ISREG(path_status.st_mode):
        raise ValueError(f"Referenced benchmark {kind} must be a regular file")
    try:
        value = json.loads(
            path.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_json_object,
        )
    except FileNotFoundError:
        raise ValueError(f"Referenced benchmark {kind} was not found") from None
    except OSError:
        raise ValueError(f"Referenced benchmark {kind} could not be read") from None
    except (json.JSONDecodeError, UnicodeError, RecursionError, _DuplicateJsonKeyError) as error:
        raise ValueError(f"Referenced benchmark {kind} is not valid JSON") from error
    if not isinstance(value, dict):
        raise ValueError(f"Referenced benchmark {kind} must be a JSON object")
    return value


def _validate_manifest_linkage(
    manifest: dict[str, object],
    *,
    profile: str,
    seed: int,
    metrics: object,
    signature: str,
) -> None:
    if manifest.get("schemaVersion") != BENCHMARK_MANIFEST_SCHEMA:
        raise ValueError(f"Expected {BENCHMARK_MANIFEST_SCHEMA} manifest")
    if manifest.get("profile") != profile:
        raise ValueError("Benchmark manifest profile does not match report")
    manifest_seed = manifest.get("seed")
    if isinstance(manifest_seed, bool) or not isinstance(manifest_seed, int):
        raise ValueError("Benchmark manifest seed must be an integer")
    if manifest_seed != seed:
        raise ValueError("Benchmark manifest seed does not match report")
    for field in ("generator", "data", "transform", "training", "evaluation"):
        if not isinstance(manifest.get(field), dict):
            raise ValueError(f"Benchmark manifest field {field!r} must be an object")
    expected_manifest = _manifest(BENCHMARK_PROFILES[profile], seed)
    if set(manifest) != set(expected_manifest):
        raise ValueError("Benchmark manifest does not match the supported profile schema")
    for field in ("generator", "data", "transform", "training"):
        if _canonical_json(manifest[field]) != _canonical_json(expected_manifest[field]):
            raise ValueError("Benchmark manifest does not match the supported profile schema")
    evaluation = manifest["evaluation"]
    assert isinstance(evaluation, dict)
    expected_evaluation = expected_manifest["evaluation"]
    assert isinstance(expected_evaluation, dict)
    if set(evaluation) != set(expected_evaluation):
        raise ValueError("Benchmark manifest evaluation does not match the supported schema")
    for field in ("metric", "additional_metrics", "synthetic_only"):
        if _canonical_json(evaluation[field]) != _canonical_json(expected_evaluation[field]):
            raise ValueError("Benchmark manifest evaluation does not match the supported schema")
    manifest_conditions = evaluation.get("conditions")
    if not isinstance(manifest_conditions, list) or not manifest_conditions:
        raise ValueError("Benchmark manifest evaluation conditions must be a non-empty list")
    if not all(isinstance(condition, dict) for condition in manifest_conditions):
        raise ValueError("Benchmark manifest conditions must be objects")
    manifest_names = [condition.get("name") for condition in manifest_conditions]
    if not all(isinstance(name, str) and name for name in manifest_names):
        raise ValueError("Benchmark manifest conditions must have names")
    if isinstance(metrics, dict) and "conditions" in metrics:
        report_conditions = metrics["conditions"]
        assert isinstance(report_conditions, list)
        report_names = [condition["name"] for condition in report_conditions]
        if report_names != manifest_names:
            raise ValueError("Benchmark manifest conditions do not match report")
        expected_conditions = _supported_robustness_conditions(tuple(report_names))
    elif manifest_names != [profile]:
        raise ValueError("Benchmark manifest conditions do not match report profile")
    else:
        expected_conditions = (
            BenchmarkCondition("cpu-smoke", NOISE_STD, MISSING_NODE_PATTERN, "demo"),
        )
    condition_field_sets = {frozenset(condition) for condition in manifest_conditions}
    allowed_field_sets = {_CONDITION_FULL_FIELDS}
    if profile == "cpu-smoke" or len(expected_conditions) == 3:
        allowed_field_sets.add(_CONDITION_BASE_FIELDS)
    if len(condition_field_sets) != 1 or not condition_field_sets.issubset(allowed_field_sets):
        raise ValueError("Benchmark manifest conditions do not match the supported schema")
    normalized_conditions: list[dict[str, object]] = []
    for condition in manifest_conditions:
        assert isinstance(condition, dict)
        normalized = dict(condition)
        for field, default in _CONDITION_CONTROL_DEFAULTS.items():
            normalized.setdefault(field, default)
        normalized_conditions.append(normalized)
    expected_condition_values = [_condition_manifest(condition) for condition in expected_conditions]
    if _canonical_json(normalized_conditions) != _canonical_json(expected_condition_values):
        raise ValueError("Benchmark manifest conditions do not match the supported profile schema")
    if _signature(manifest, metrics) != signature:
        raise ValueError("Benchmark report deterministic_signature does not match manifest and metrics")


def _load_verified_benchmark_report(report_path: Path) -> tuple[dict[str, object], dict[str, object]]:
    report_path = Path(report_path)
    report = _load_json_object(report_path, "report")
    fields = _validate_report_fields(report)
    try:
        report_dir = report_path.parent.resolve()
        manifest_path = (report_dir / str(fields["manifestName"])).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError("Report manifest path could not be resolved") from error
    try:
        manifest_path.relative_to(report_dir)
    except ValueError as error:
        raise ValueError("Report manifest must stay inside the report directory") from error
    manifest = _load_json_object(manifest_path, "manifest")
    _validate_manifest_linkage(
        manifest,
        profile=str(fields["profile"]),
        seed=int(fields["seed"]),
        metrics=report.get("metrics"),
        signature=str(fields["signature"]),
    )
    return report, fields


def verify_benchmark_report(report_path: Path) -> dict[str, object]:
    """Validate one report and its linked manifest without exposing local paths."""
    path = Path(report_path)
    result: dict[str, object] = {
        "valid": False,
        "artifactType": "benchmark-report",
        "schemaVersion": None,
        "fileName": _safe_file_name(path),
    }
    try:
        _, fields = _load_verified_benchmark_report(path)
    except ValueError as error:
        result["error"] = str(error)
        return result
    result.update(
        {
            "valid": True,
            "schemaVersion": BENCHMARK_REPORT_SCHEMA,
            "details": {
                "profile": fields["profile"],
                "seed": fields["seed"],
                "status": fields["status"],
                "deterministicSignature": fields["signature"],
                "manifestFileName": fields["manifestName"],
                "artifactCount": len(fields["artifactNames"]),
                "conditionCount": fields["conditionCount"],
            },
        }
    )
    return result


def _resolve_run_path(run_root: Path, relative_name: str, kind: str) -> Path:
    try:
        path = (run_root / relative_name).resolve()
    except (OSError, RuntimeError) as error:
        raise ValueError(f"Benchmark {kind} path could not be resolved") from error
    try:
        path.relative_to(run_root)
    except ValueError as error:
        raise ValueError(f"Benchmark {kind} must stay inside the run directory") from error
    return path


def _require_regular_run_file(path: Path, kind: str) -> None:
    try:
        path_status = path.stat()
    except FileNotFoundError:
        raise ValueError(f"Benchmark {kind} was not found") from None
    except OSError:
        raise ValueError(f"Benchmark {kind} could not be read") from None
    if not stat.S_ISREG(path_status.st_mode):
        raise ValueError(f"Benchmark {kind} must be a regular file")


def _run_condition_records(
    report: dict[str, object],
) -> list[tuple[dict[str, object], str, str]]:
    metrics = report["metrics"]
    if isinstance(metrics, dict) and "conditions" in metrics:
        conditions = metrics["conditions"]
        assert isinstance(conditions, list)
        return [
            (
                condition["metrics"],
                condition["artifacts"][0],
                condition["artifacts"][1],
            )
            for condition in conditions
        ]
    assert isinstance(metrics, dict)
    artifacts = report["artifacts"]
    assert isinstance(artifacts, list)
    return [(metrics, artifacts[0], artifacts[1])]


def _validate_metrics_artifact(path: Path, expected_metrics: dict[str, object]) -> None:
    payload = _load_json_object(path, "metrics artifact")
    if set(payload) != _DEMO_RESULT_FIELDS or any(
        not isinstance(payload[field], str) or not payload[field] or not payload[field].isprintable()
        for field in _DEMO_RESULT_PATH_FIELDS
    ):
        raise ValueError("Benchmark metrics artifact does not match the supported schema")
    metrics = {field: payload[field] for field in _METRIC_FIELDS}
    try:
        _metric_summary(metrics)
    except ValueError:
        raise ValueError("Benchmark metrics artifact does not match the supported schema") from None
    if _canonical_json(metrics) != _canonical_json(expected_metrics):
        raise ValueError("Benchmark metrics artifact does not match the report")


def _validate_recomputed_metrics(
    predictions: dict[int, list[int]],
    expected_metrics: dict[str, object],
    profile: str,
) -> None:
    label_sets = synthetic_test_label_sets()
    expected_ids = set(range(len(label_sets)))
    if set(predictions) != expected_ids:
        raise ValueError("Benchmark submission artifact does not match the synthetic sample IDs")

    expected_train_samples = (
        BENCHMARK_PROFILES[profile].train_samples_per_class * NUM_CLASSES + NUM_CLASSES
    )
    if (
        expected_metrics["train_samples"] != expected_train_samples
        or expected_metrics["test_samples"] != len(label_sets)
    ):
        raise ValueError("Benchmark metrics do not match the synthetic sample counts")

    truth = np.zeros((len(label_sets), NUM_CLASSES), dtype=np.int64)
    for sample_id, labels in enumerate(label_sets):
        truth[sample_id, list(labels)] = 1
    predicted = np.asarray([predictions[sample_id] for sample_id in range(len(label_sets))])
    exact_match = float(np.mean(np.all(predicted == truth, axis=1)))
    macro_f1 = float(f1_score(truth, predicted, average="macro", zero_division=0))
    per_class_recall = [
        float(value) for value in recall_score(truth, predicted, average=None, zero_division=0)
    ]

    expected_recall = expected_metrics["per_class_recall"]
    assert isinstance(expected_recall, list)
    if (
        not math.isclose(
            exact_match,
            float(expected_metrics["exact_match_accuracy"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or not math.isclose(
            macro_f1,
            float(expected_metrics["macro_f1"]),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        or any(
            not math.isclose(actual, float(expected), rel_tol=0.0, abs_tol=1e-12)
            for actual, expected in zip(per_class_recall, expected_recall, strict=True)
        )
    ):
        raise ValueError("Benchmark submission artifact metrics do not match the report")


def _validate_submission_artifact(
    path: Path,
    expected_metrics: dict[str, object],
    profile: str,
) -> None:
    _require_regular_run_file(path, "submission artifact")
    label_sets = synthetic_test_label_sets()
    try:
        predictions, errors = validate_submission_predictions(path, set(range(len(label_sets))))
    except (OSError, UnicodeError, ValueError):
        raise ValueError("Benchmark submission artifact could not be validated") from None
    if errors:
        raise ValueError("Benchmark submission artifact is invalid")
    if any(sum(values) not in {1, 2} for values in predictions.values()):
        raise ValueError("Benchmark submission artifact violates the synthetic label-count rule")
    _validate_recomputed_metrics(predictions, expected_metrics, profile)


def verify_benchmark_run(run_dir: Path) -> dict[str, object]:
    """Validate one complete benchmark directory without loading model files."""
    result: dict[str, object] = {
        "valid": False,
        "artifactType": "benchmark-run",
        "schemaVersion": None,
        "fileName": "benchmark-report.json",
    }
    try:
        try:
            run_root = Path(run_dir).resolve()
        except (OSError, RuntimeError) as error:
            raise ValueError("Benchmark run directory could not be resolved") from error
        report_path = _resolve_run_path(
            run_root,
            "benchmark-report.json",
            "report",
        )
        report, fields = _load_verified_benchmark_report(report_path)
        records = _run_condition_records(report)
        profile = str(fields["profile"])
        for expected_metrics, metrics_name, submission_name in records:
            metrics_path = _resolve_run_path(run_root, metrics_name, "metrics artifact")
            submission_path = _resolve_run_path(run_root, submission_name, "submission artifact")
            _validate_metrics_artifact(metrics_path, expected_metrics)
            _validate_submission_artifact(submission_path, expected_metrics, profile)
    except (OSError, RuntimeError, ValueError) as error:
        result["error"] = str(error)
        return result
    result.update(
        {
            "valid": True,
            "schemaVersion": BENCHMARK_REPORT_SCHEMA,
            "details": {
                "profile": fields["profile"],
                "seed": fields["seed"],
                "status": fields["status"],
                "deterministicSignature": fields["signature"],
                "manifestFileName": fields["manifestName"],
                "artifactCount": len(fields["artifactNames"]),
                "conditionCount": fields["conditionCount"],
            },
        }
    )
    return result


def render_benchmark_summary(report: object) -> str:
    fields = _validate_report_fields(report)
    assert isinstance(report, dict)
    profile = str(fields["profile"])
    status = str(fields["status"])
    signature = str(fields["signature"])
    seed = int(fields["seed"])
    rows = fields["rows"]
    assert isinstance(rows, list)

    lines = [
        "# Synthetic benchmark summary",
        "",
        f"- Profile: `{profile}`",
        f"- Seed: `{seed}`",
        f"- Status: **{status.upper()}**",
        "- Synthetic-only: `true`",
        f"- Deterministic signature: `{signature}`",
    ]
    lines.append(f"- Manifest: `{fields['manifestName']}`")
    lines.extend(
        [
            "",
            "## Metrics",
            "",
            "| Condition | Exact-match | Macro F1 | Mean recall | Min recall | Threshold | Test samples |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, metrics in rows:
        lines.append(
            f"| `{name}` | {metrics['exact_match_accuracy']:.3f} | "
            f"{metrics['macro_f1']:.3f} | {metrics['mean_recall']:.3f} | "
            f"{metrics['min_recall']:.3f} | {metrics['threshold']:.3f} | {metrics['test_samples']} |"
        )

    artifacts = fields["artifactNames"]
    assert isinstance(artifacts, list)
    if artifacts:
        lines.extend(["", "## Relative artifacts", ""])
        lines.extend(f"- `{artifact}`" for artifact in artifacts)
    lines.extend(
        [
            "",
            "> This summary reports a functional check on generated synthetic data; it is not a real-data benchmark or competition score.",
            "",
        ]
    )
    return "\n".join(lines)


def write_benchmark_summary(report_path: Path, output_path: Path | None = None) -> Path:
    report_path = Path(report_path)
    report, _ = _load_verified_benchmark_report(report_path)
    summary = render_benchmark_summary(report)
    output_path = report_path.with_name("benchmark-summary.md") if output_path is None else Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(summary, encoding="utf-8")
    return output_path


def _load_benchmark_fixture(fixture_path: Path) -> dict[str, object]:
    fixture_path = Path(fixture_path)
    try:
        fixture = json.loads(fixture_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"Benchmark fixture {fixture_path.name!r} was not found") from None
    except OSError:
        raise ValueError(f"Benchmark fixture {fixture_path.name!r} could not be read") from None
    except json.JSONDecodeError as error:
        raise ValueError(f"Benchmark fixture {fixture_path.name!r} is not valid JSON") from error

    if not isinstance(fixture, dict):
        raise ValueError("Benchmark fixture must be a JSON object")
    if fixture.get("schemaVersion") != BENCHMARK_FIXTURE_SCHEMA:
        raise ValueError(f"Expected {BENCHMARK_FIXTURE_SCHEMA} fixture")
    if fixture.get("redistribution") != _EXPECTED_FIXTURE_REDISTRIBUTION:
        raise ValueError("Benchmark fixture redistribution metadata is not supported")

    profile = fixture.get("profile")
    if not isinstance(profile, str) or profile not in BENCHMARK_PROFILES:
        raise ValueError("Benchmark fixture profile is not supported")
    seed = fixture.get("seed")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Benchmark fixture seed must be an integer")

    expected = fixture.get("expected")
    if not isinstance(expected, dict):
        raise ValueError("Benchmark fixture expected metadata must be an object")
    if expected.get("report_schema") != BENCHMARK_REPORT_SCHEMA:
        raise ValueError(f"Benchmark fixture expected report must use {BENCHMARK_REPORT_SCHEMA}")
    signature = expected.get("deterministic_signature")
    if (
        not isinstance(signature, str)
        or len(signature) != 64
        or any(character not in "0123456789abcdef" for character in signature)
    ):
        raise ValueError("Benchmark fixture deterministic_signature must be a SHA-256 hex digest")

    for field in ("generator", "data", "transform", "training"):
        if not isinstance(fixture.get(field), dict):
            raise ValueError(f"Benchmark fixture field {field!r} must be an object")
    if "evaluation" in fixture and not isinstance(fixture["evaluation"], dict):
        raise ValueError("Benchmark fixture field 'evaluation' must be an object")
    return fixture


def verify_benchmark_fixture(fixture_path: Path, output_dir: Path) -> BenchmarkResult:
    fixture = _load_benchmark_fixture(fixture_path)
    result = run_benchmark(output_dir, profile=fixture["profile"], seed=fixture["seed"])
    manifest = json.loads(Path(result.manifest_path).read_text(encoding="utf-8"))
    report = json.loads(Path(result.report_path).read_text(encoding="utf-8"))

    for field in ("generator", "profile", "seed", "data", "transform", "training"):
        if fixture.get(field) != manifest.get(field):
            raise ValueError(f"Benchmark fixture field {field!r} does not match generated manifest")
    if "evaluation" in fixture and fixture["evaluation"] != manifest.get("evaluation"):
        raise ValueError("Benchmark fixture field 'evaluation' does not match generated manifest")

    expected = fixture["expected"]
    if report.get("schemaVersion") != expected["report_schema"]:
        raise ValueError("Benchmark fixture expected report schema does not match generated report")
    if report.get("deterministic_signature") != expected["deterministic_signature"]:
        raise ValueError("Benchmark fixture deterministic_signature does not match generated report")
    return result


def run_benchmark(
    output_dir: Path,
    profile: str = "cpu-smoke",
    seed: int = RANDOM_SEED,
) -> BenchmarkResult:
    selected_profile = BENCHMARK_PROFILES.get(profile)
    if selected_profile is None:
        available = ", ".join(sorted(BENCHMARK_PROFILES))
        raise ValueError(f"Unknown benchmark profile {profile!r}. Available profiles: {available}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError("seed must be an integer")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = _manifest(selected_profile, seed)
    manifest_path = output_dir / _BENCHMARK_MANIFEST_FILENAME
    report_path = output_dir / "benchmark-report.json"
    _write_json(manifest_path, manifest)

    started = time.perf_counter()
    if selected_profile.conditions:
        condition_metrics: list[dict[str, object]] = []
        for condition in selected_profile.conditions:
            demo_result = run_demo(
                output_dir / condition.artifact_dir,
                seed=seed,
                train_samples_per_class=selected_profile.train_samples_per_class,
                test_noise_std=condition.noise_std,
                test_missing_node_pattern=condition.missing_node_pattern,
                test_frequency_offset_hz=condition.frequency_offset_hz,
                test_timing_offset_samples=condition.timing_offset_samples,
                test_signal_gain=condition.signal_gain,
            )
            condition_metrics.append(
                {
                    "name": condition.name,
                    "metrics": _metrics(demo_result),
                    "artifacts": [
                        f"{condition.artifact_dir}/metrics.json",
                        f"{condition.artifact_dir}/submission.txt",
                    ],
                }
            )
        metrics: dict[str, object] = {"conditions": condition_metrics}
        exact_match_accuracy = float(condition_metrics[0]["metrics"]["exact_match_accuracy"])
        artifacts = [
            artifact
            for condition in condition_metrics
            for artifact in condition["artifacts"]
        ]
    else:
        demo_result = run_demo(
            output_dir / "demo",
            seed=seed,
            train_samples_per_class=selected_profile.train_samples_per_class,
        )
        metrics = _metrics(demo_result)
        exact_match_accuracy = float(demo_result.exact_match_accuracy)
        artifacts = ["demo/metrics.json", "demo/submission.txt"]
    deterministic_signature = _signature(manifest, metrics)
    report = {
        "schemaVersion": BENCHMARK_REPORT_SCHEMA,
        "profile": selected_profile.name,
        "seed": seed,
        "status": "passed",
        "metrics": metrics,
        "deterministic_signature": deterministic_signature,
        "runtime_seconds": round(time.perf_counter() - started, 6),
        "manifest": manifest_path.name,
        "artifacts": artifacts,
    }
    _write_json(report_path, report)
    return BenchmarkResult(
        output_dir=str(output_dir.resolve()),
        profile=selected_profile.name,
        seed=seed,
        manifest_path=str(manifest_path.resolve()),
        report_path=str(report_path.resolve()),
        exact_match_accuracy=exact_match_accuracy,
        deterministic_signature=deterministic_signature,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reproducible synthetic benchmarks.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    run_parser = subparsers.add_parser("run", help="Run a synthetic benchmark profile")
    run_parser.add_argument("--profile", choices=sorted(BENCHMARK_PROFILES), default="cpu-smoke")
    run_parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark"))
    run_parser.add_argument("--seed", type=int, default=RANDOM_SEED)
    summarize_parser = subparsers.add_parser("summarize", help="Render a Markdown summary from a benchmark report")
    summarize_parser.add_argument("report_path", type=Path)
    summarize_parser.add_argument("--output", type=Path)
    verify_report_parser = subparsers.add_parser(
        "verify-report", help="Validate a benchmark report and its linked manifest"
    )
    verify_report_parser.add_argument("report_path", type=Path)
    verify_report_parser.add_argument("--json", action="store_true", help="Print a machine-readable result")
    verify_run_parser = subparsers.add_parser(
        "verify-run",
        help="Validate a benchmark run directory and its declared metrics/submission artifacts",
    )
    verify_run_parser.add_argument("run_dir", type=Path)
    verify_run_parser.add_argument("--json", action="store_true", help="Print a machine-readable result")
    verify_parser = subparsers.add_parser(
        "verify-fixture", help="Replay and verify a redistributable benchmark fixture"
    )
    verify_parser.add_argument("fixture_path", type=Path)
    verify_parser.add_argument("--output-dir", type=Path, default=Path("outputs/benchmark-fixture"))
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.action in {"verify-report", "verify-run"}:
        result = (
            verify_benchmark_report(args.report_path)
            if args.action == "verify-report"
            else verify_benchmark_run(args.run_dir)
        )
        if args.json:
            print(json.dumps(result, ensure_ascii=True, sort_keys=True))
        else:
            state = "VALID" if result["valid"] else "INVALID"
            print(f"{state}: {result['artifactType']} / {result['schemaVersion']} / {result['fileName']}")
            for key, value in result.get("details", {}).items():
                print(f"- {key}: {json.dumps(value, ensure_ascii=True, sort_keys=True)}")
            if result.get("error"):
                print(f"- error: {result['error']}")
        if not result["valid"]:
            raise SystemExit(1)
        return
    if args.action == "summarize":
        try:
            output_path = write_benchmark_summary(args.report_path, args.output)
        except ValueError as error:
            print(f"Benchmark report validation failed: {error}")
            raise SystemExit(1) from None
        print(f"Benchmark summary: {output_path.resolve()}")
        return
    if args.action == "verify-fixture":
        result = verify_benchmark_fixture(args.fixture_path, args.output_dir)
        print("Benchmark fixture verified")
        print(f"Profile: {result.profile}")
        print(f"Deterministic signature: {result.deterministic_signature}")
        print(f"Manifest: {result.manifest_path}")
        print(f"Report: {result.report_path}")
        return
    result = run_benchmark(args.output_dir, profile=args.profile, seed=args.seed)
    print("Synthetic benchmark passed")
    print(f"Profile: {result.profile}")
    metric_label = (
        "Baseline synthetic exact-match accuracy"
        if result.profile == "robustness-small"
        else "Synthetic exact-match accuracy"
    )
    print(f"{metric_label}: {result.exact_match_accuracy:.3f}")
    print(f"Manifest: {result.manifest_path}")
    print(f"Report: {result.report_path}")


if __name__ == "__main__":
    main()
