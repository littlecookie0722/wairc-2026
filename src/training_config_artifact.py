"""Versioned, path-safe records of effective training configuration."""

from __future__ import annotations

from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .run_manifest import _validate_run_id
from .json_utils import dumps_strict_json, load_strict_json


TRAINING_CONFIG_SCHEMA = "training-config-v1"
LEGACY_TRAINING_CONFIG_SCHEMA = "legacy-unversioned"
TRAINING_CONFIG_ARTIFACT_TYPE = "training-config"

SINGLE_MODEL_WORKFLOW = "single-model"
KFOLD_WORKFLOW = "k-fold"
SUPPORTED_WORKFLOWS = frozenset({SINGLE_MODEL_WORKFLOW, KFOLD_WORKFLOW})

_PATH_ARGUMENTS = frozenset({"train_root", "save_dir", "cache_dir"})

_SINGLE_MODEL_ARGUMENTS = (
    "arch",
    "no_pretrained",
    "epochs",
    "batch_size",
    "num_workers",
    "lr",
    "weight_decay",
    "warmup_epochs",
    "patience",
    "min_delta",
    "val_ratio",
    "seed",
    "loss",
    "pos_weight_max",
    "dropout",
    "n_fft",
    "hop",
    "target_time",
    "cache_time",
    "time_mask",
    "freq_mask",
    "specaug_p",
    "max_samples",
    "device",
    "no_amp",
    "grad_clip",
    "select_metric",
    "run_id",
)

_KFOLD_ARGUMENTS = (
    "fold",
    "n_splits",
    "tag",
    "arch",
    "no_pretrained",
    "epochs",
    "batch_size",
    "num_workers",
    "lr",
    "weight_decay",
    "warmup_epochs",
    "patience",
    "min_delta",
    "seed",
    "loss",
    "pos_weight_max",
    "dropout",
    "n_fft",
    "hop",
    "target_time",
    "cache_time",
    "time_mask",
    "freq_mask",
    "specaug_p",
    "max_samples",
    "device",
    "no_amp",
    "grad_clip",
    "select_metric",
    "run_id",
)

_INTEGER_ARGUMENTS = frozenset(
    {
        "epochs",
        "batch_size",
        "num_workers",
        "warmup_epochs",
        "patience",
        "seed",
        "n_fft",
        "hop",
        "target_time",
        "cache_time",
        "time_mask",
        "freq_mask",
        "n_splits",
    }
)
_FLOAT_ARGUMENTS = frozenset(
    {
        "lr",
        "weight_decay",
        "min_delta",
        "val_ratio",
        "pos_weight_max",
        "dropout",
        "specaug_p",
        "grad_clip",
    }
)
_BOOLEAN_ARGUMENTS = frozenset({"no_pretrained", "no_amp"})
_STRING_ARGUMENTS = frozenset({"arch", "loss", "device", "select_metric", "tag"})
_OPTIONAL_INTEGER_ARGUMENTS = frozenset({"fold", "max_samples"})
_OPTIONAL_STRING_ARGUMENTS = frozenset({"run_id"})
_ARGUMENT_CHOICES = {
    "arch": frozenset(
        {
            "resnet18",
            "resnet34",
            "resnet50",
            "efficientnet_b0",
            "efficientnet_b2",
            "convnext_tiny",
            "densenet121",
        }
    ),
    "loss": frozenset({"bce_pos", "asymmetric", "focal"}),
    "select_metric": frozenset({"strict", "micro_f1", "macro_f1"}),
}


def make_training_config_payload(
    *,
    run_id: str,
    workflow: str,
    arguments: dict[str, Any],
    device: str,
    amp: bool,
    train_rows: int,
    validation_rows: int | None = None,
    folds: list[int] | None = None,
) -> dict[str, Any]:
    """Build one validated v1 configuration from parsed training arguments."""
    normalized_arguments = _normalize_arguments(arguments, workflow, allow_path_arguments=True)
    resolved = _make_resolved(
        workflow=workflow,
        device=device,
        amp=amp,
        train_rows=train_rows,
        validation_rows=validation_rows,
        folds=folds,
    )
    payload = {
        "schemaVersion": TRAINING_CONFIG_SCHEMA,
        "artifactType": TRAINING_CONFIG_ARTIFACT_TYPE,
        "runId": run_id,
        "workflow": workflow,
        "arguments": normalized_arguments,
        "resolved": resolved,
    }
    return _normalize_v1(payload)


def write_training_config(path: Path, payload: dict[str, Any]) -> None:
    """Validate and write one v1 training configuration."""
    normalized = _normalize_v1(payload)
    Path(path).write_text(
        dumps_strict_json(normalized, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def load_training_config(path: Path) -> dict[str, Any]:
    """Load v1 or either historical flat training configuration format."""
    payload = load_strict_json(Path(path))
    if not isinstance(payload, dict):
        raise ValueError("Training config must be a JSON object")
    if "schemaVersion" not in payload:
        return _normalize_legacy(payload)
    if payload.get("schemaVersion") != TRAINING_CONFIG_SCHEMA:
        raise ValueError(f"Unsupported training config schema {payload.get('schemaVersion')!r}")
    return _normalize_v1(payload)


def _normalize_v1(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise ValueError("Training config payload must be an object")
    expected_keys = {
        "schemaVersion",
        "artifactType",
        "runId",
        "workflow",
        "arguments",
        "resolved",
    }
    _require_exact_keys(payload, expected_keys, "Training config")
    if payload["schemaVersion"] != TRAINING_CONFIG_SCHEMA:
        raise ValueError(f"Unsupported training config schema {payload['schemaVersion']!r}")
    if payload["artifactType"] != TRAINING_CONFIG_ARTIFACT_TYPE:
        raise ValueError("Training config has an invalid artifactType")

    try:
        run_id = _validate_run_id(payload["runId"])
    except ValueError as error:
        raise ValueError("Training config runId must be a path-free printable identifier") from error

    workflow = _validate_workflow(payload["workflow"])
    arguments = _normalize_arguments(payload["arguments"], workflow, allow_path_arguments=False)
    resolved = _normalize_resolved(payload["resolved"], workflow)
    if resolved["device"] != arguments["device"]:
        raise ValueError("Training config resolved device does not match arguments.device")
    expected_amp = arguments["device"].split(":", 1)[0] == "cuda" and not arguments["no_amp"]
    if resolved["amp"] != expected_amp:
        raise ValueError("Training config resolved amp does not match arguments")
    argument_run_id = arguments["run_id"]
    if argument_run_id not in {None, ""} and argument_run_id != run_id:
        raise ValueError("Training config runId does not match arguments.run_id")

    return {
        "schemaVersion": TRAINING_CONFIG_SCHEMA,
        "artifactType": TRAINING_CONFIG_ARTIFACT_TYPE,
        "runId": run_id,
        "workflow": workflow,
        "arguments": arguments,
        "resolved": resolved,
    }


def _normalize_legacy(payload: dict[str, Any]) -> dict[str, Any]:
    has_single_fields = "val_ratio" in payload or "val_rows" in payload
    has_kfold_fields = any(name in payload for name in ("fold", "n_splits", "tag", "folds"))
    if has_single_fields == has_kfold_fields:
        raise ValueError("Legacy training config workflow is ambiguous")

    workflow = SINGLE_MODEL_WORKFLOW if has_single_fields else KFOLD_WORKFLOW
    argument_names = set(_argument_names(workflow))
    resolved_names = {"amp", "train_rows", "val_rows"} if workflow == SINGLE_MODEL_WORKFLOW else {
        "train_rows",
        "folds",
    }
    allowed_keys = argument_names | _PATH_ARGUMENTS | resolved_names
    _require_exact_keys(
        payload,
        allowed_keys,
        "Legacy training config",
        allow_missing=_PATH_ARGUMENTS | {"run_id"},
    )

    raw_arguments = {name: payload[name] for name in argument_names if name in payload}
    raw_arguments.setdefault("run_id", None)
    raw_arguments.update({name: payload[name] for name in _PATH_ARGUMENTS if name in payload})
    arguments = _normalize_arguments(raw_arguments, workflow, allow_path_arguments=True)
    run_id = arguments["run_id"] if arguments["run_id"] not in {None, ""} else None

    if workflow == SINGLE_MODEL_WORKFLOW:
        resolved = _make_resolved(
            workflow=workflow,
            device=arguments["device"],
            amp=payload["amp"],
            train_rows=payload["train_rows"],
            validation_rows=payload["val_rows"],
            folds=None,
        )
    else:
        resolved = _make_resolved(
            workflow=workflow,
            device=arguments["device"],
            amp=arguments["device"].startswith("cuda") and not arguments["no_amp"],
            train_rows=payload["train_rows"],
            validation_rows=None,
            folds=payload["folds"],
        )

    return {
        "schemaVersion": LEGACY_TRAINING_CONFIG_SCHEMA,
        "artifactType": TRAINING_CONFIG_ARTIFACT_TYPE,
        "runId": run_id,
        "workflow": workflow,
        "arguments": arguments,
        "resolved": resolved,
    }


def _normalize_arguments(
    arguments: dict[str, Any],
    workflow: str,
    *,
    allow_path_arguments: bool,
) -> dict[str, Any]:
    workflow = _validate_workflow(workflow)
    if not isinstance(arguments, dict):
        raise ValueError("Training config arguments must be an object")

    path_arguments = set(arguments) & _PATH_ARGUMENTS
    if path_arguments and not allow_path_arguments:
        names = ", ".join(sorted(path_arguments))
        raise ValueError(f"Training config arguments must not contain path keys: {names}")
    for name in path_arguments:
        if not isinstance(arguments[name], (str, Path)):
            raise ValueError(f"Training config path argument {name} must be a path or string")

    names = _argument_names(workflow)
    expected = set(names)
    actual = set(arguments) - path_arguments
    unknown = actual - expected
    missing = expected - actual
    if unknown:
        raise ValueError(f"Training config arguments contain unknown keys: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"Training config arguments are missing keys: {', '.join(sorted(missing))}")

    normalized: dict[str, Any] = {}
    for name in names:
        value = arguments[name]
        _validate_argument_value(name, value)
        if name == "run_id" and value not in {None, ""}:
            try:
                value = _validate_run_id(value)
            except ValueError as error:
                raise ValueError(
                    "Training config arguments.run_id must be a path-free printable identifier"
                ) from error
        if isinstance(value, str):
            _reject_absolute_path(value, f"arguments.{name}")
        normalized[name] = value
    return normalized


def _validate_argument_value(name: str, value: Any) -> None:
    if name in _INTEGER_ARGUMENTS:
        valid = isinstance(value, int) and not isinstance(value, bool)
        expected = "an integer"
    elif name in _FLOAT_ARGUMENTS:
        valid = isinstance(value, float)
        expected = "a float"
    elif name in _BOOLEAN_ARGUMENTS:
        valid = isinstance(value, bool)
        expected = "a boolean"
    elif name in _STRING_ARGUMENTS:
        valid = isinstance(value, str)
        expected = "a string"
    elif name in _OPTIONAL_INTEGER_ARGUMENTS:
        valid = value is None or (isinstance(value, int) and not isinstance(value, bool))
        expected = "an integer or null"
    elif name in _OPTIONAL_STRING_ARGUMENTS:
        valid = value is None or isinstance(value, str)
        expected = "a string or null"
    else:
        raise AssertionError(f"Missing training config argument validator for {name}")
    if not valid:
        raise ValueError(f"Training config argument {name} must be {expected}")
    choices = _ARGUMENT_CHOICES.get(name)
    if choices is not None and value not in choices:
        raise ValueError(f"Training config argument {name} has an unsupported value")
    if name == "device" and value == "":
        raise ValueError("Training config argument device must not be empty")


def _make_resolved(
    *,
    workflow: str,
    device: str,
    amp: bool,
    train_rows: int,
    validation_rows: int | None,
    folds: list[int] | None,
) -> dict[str, Any]:
    workflow = _validate_workflow(workflow)
    if workflow == SINGLE_MODEL_WORKFLOW:
        if validation_rows is None or folds is not None:
            raise ValueError("Single-model config requires validation_rows and forbids folds")
        resolved = {
            "device": device,
            "amp": amp,
            "trainRows": train_rows,
            "validationRows": validation_rows,
        }
    else:
        if validation_rows is not None or folds is None:
            raise ValueError("K-fold config requires folds and forbids validation_rows")
        resolved = {
            "device": device,
            "amp": amp,
            "trainRows": train_rows,
            "folds": folds,
        }
    return _normalize_resolved(resolved, workflow)


def _normalize_resolved(resolved: dict[str, Any], workflow: str) -> dict[str, Any]:
    if not isinstance(resolved, dict):
        raise ValueError("Training config resolved must be an object")
    common = {"device", "amp", "trainRows"}
    conditional = {"validationRows"} if workflow == SINGLE_MODEL_WORKFLOW else {"folds"}
    _require_exact_keys(resolved, common | conditional, "Training config resolved")

    device = resolved["device"]
    if not isinstance(device, str) or not device:
        raise ValueError("Training config resolved device must be a non-empty string")
    _reject_absolute_path(device, "resolved.device")
    amp = resolved["amp"]
    if not isinstance(amp, bool):
        raise ValueError("Training config resolved amp must be a boolean")
    train_rows = _validate_row_count(resolved["trainRows"], "trainRows")

    normalized: dict[str, Any] = {"device": device, "amp": amp, "trainRows": train_rows}
    if workflow == SINGLE_MODEL_WORKFLOW:
        normalized["validationRows"] = _validate_row_count(
            resolved["validationRows"],
            "validationRows",
        )
    else:
        folds = resolved["folds"]
        if not isinstance(folds, list) or not folds:
            raise ValueError("Training config resolved folds must be a non-empty list")
        if any(not isinstance(fold, int) or isinstance(fold, bool) or fold < 0 for fold in folds):
            raise ValueError("Training config resolved folds must contain non-negative integers")
        if len(set(folds)) != len(folds):
            raise ValueError("Training config resolved folds must be unique")
        normalized["folds"] = list(folds)
    return normalized


def _validate_row_count(value: Any, name: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"Training config resolved {name} must be a non-negative integer")
    return value


def _validate_workflow(workflow: Any) -> str:
    if not isinstance(workflow, str) or workflow not in SUPPORTED_WORKFLOWS:
        raise ValueError("Training config workflow must be 'single-model' or 'k-fold'")
    return workflow


def _argument_names(workflow: str) -> tuple[str, ...]:
    return _SINGLE_MODEL_ARGUMENTS if workflow == SINGLE_MODEL_WORKFLOW else _KFOLD_ARGUMENTS


def _require_exact_keys(
    payload: dict[str, Any],
    expected: set[str],
    description: str,
    *,
    allow_missing: frozenset[str] = frozenset(),
) -> None:
    actual = set(payload)
    unknown = actual - expected
    missing = expected - actual - allow_missing
    if unknown:
        raise ValueError(f"{description} contains unknown keys: {', '.join(sorted(unknown))}")
    if missing:
        raise ValueError(f"{description} is missing keys: {', '.join(sorted(missing))}")


def _reject_absolute_path(value: str, field: str) -> None:
    if PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        raise ValueError(f"Training config {field} must not contain an absolute path")
