"""Versioned provenance records for data-backed training runs."""

from __future__ import annotations

import platform
import re
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version as distribution_version
from pathlib import Path
from typing import Any

from .json_utils import dumps_strict_json, load_strict_json


RUN_MANIFEST_SCHEMA = "run-manifest-v1"
RUN_MANIFEST_FIELDS = frozenset(
    {
        "schemaVersion",
        "runId",
        "status",
        "createdAt",
        "finishedAt",
        "git",
        "runtime",
        "data",
        "transform",
        "model",
        "training",
        "command",
        "arguments",
        "outputs",
        "artifactIndex",
        "metrics",
        "error",
    }
)


def validate_run_manifest_fields(manifest: object) -> dict[str, Any]:
    """Validate the closed top-level field set shared by readers and writers."""
    if not isinstance(manifest, dict):
        raise ValueError("Run manifest must be a JSON object")
    if manifest.get("schemaVersion") != RUN_MANIFEST_SCHEMA:
        raise ValueError("Run manifest must use run-manifest-v1 metadata")
    if set(manifest) - RUN_MANIFEST_FIELDS:
        raise ValueError("Run manifest contains unsupported fields")
    return manifest


def _validate_run_id(value: object) -> str:
    if (
        not isinstance(value, str)
        or not value
        or not value.isprintable()
        or "/" in value
        or "\\" in value
        or re.match(r"(?i)^[a-z]:", value)
    ):
        raise ValueError("Run ID must be a path-free printable identifier")
    return value


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _run_git(*args: str) -> str | None:
    try:
        result = subprocess.run(
            ["git", *args],
            capture_output=True,
            check=True,
            text=True,
            timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout.strip()


def _git_provenance() -> dict[str, Any]:
    commit = _run_git("rev-parse", "HEAD")
    dirty_output = _run_git("status", "--porcelain")
    return {
        "commit": commit or "unknown",
        "dirty": dirty_output is None or bool(dirty_output),
    }


def _installed_package_version(distribution_name: str) -> str:
    try:
        return distribution_version(distribution_name)
    except PackageNotFoundError:
        return "unavailable"


def _runtime_provenance(device: str) -> dict[str, str]:
    torch_version = _installed_package_version("torch")
    cuda_version = "unavailable"
    device_name = "unavailable"
    try:
        import torch

        cuda_version = getattr(torch.version, "cuda", None) or "unavailable"
        if device.startswith("cuda") and torch.cuda.is_available():
            device_name = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.system().lower(),
        "numpy": _installed_package_version("numpy"),
        "scipy": _installed_package_version("scipy"),
        "scikitLearn": _installed_package_version("scikit-learn"),
        "torch": torch_version,
        "torchvision": _installed_package_version("torchvision"),
        "cuda": str(cuda_version),
        "device": device,
        "deviceName": device_name,
    }


def make_run_id(prefix: str, seed: int) -> str:
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    return _validate_run_id(f"{prefix}-{timestamp}-{seed}-{uuid.uuid4().hex[:8]}")


def create_run_manifest(
    *,
    run_id: str,
    command: list[str],
    args: dict[str, Any],
    data: dict[str, Any],
    transform: dict[str, Any],
    model: dict[str, Any],
    training: dict[str, Any],
    device: str,
) -> dict[str, Any]:
    """Create a serializable manifest without exposing local absolute paths."""
    run_id = _validate_run_id(run_id)
    return {
        "schemaVersion": RUN_MANIFEST_SCHEMA,
        "runId": run_id,
        "status": "running",
        "createdAt": _utc_now(),
        "git": _git_provenance(),
        "runtime": _runtime_provenance(device),
        "data": data,
        "transform": transform,
        "model": model,
        "training": training,
        "command": _sanitize_command(command, args),
        "arguments": _public_arguments(args),
    }


def _sanitize_command(command: list[str], args: dict[str, Any]) -> list[str]:
    path_flags = {"--train-root": "<train_root>", "--save-dir": "<save_dir>", "--cache-dir": "<cache_dir>"}
    sanitized: list[str] = []
    replacement: str | None = None
    for token in command:
        value = "python" if token == sys.executable else token
        if replacement is not None:
            value = replacement
            replacement = None
        elif value in path_flags:
            replacement = path_flags[value]
        elif any(value.startswith(f"{flag}=") for flag in path_flags):
            flag = next(flag for flag in path_flags if value.startswith(f"{flag}="))
            value = f"{flag}={path_flags[flag]}"
        else:
            value = re.sub(r"(?:[A-Za-z]:[\\/]|/(?:Users|home|tmp)/)[^\s]*", "<local-path>", value)
        sanitized.append(value)
    return sanitized


def _public_arguments(args: dict[str, Any]) -> dict[str, Any]:
    """Keep useful CLI context while removing machine-specific paths."""
    output: dict[str, Any] = {}
    for key, value in args.items():
        if key in {"train_root", "save_dir", "cache_dir"}:
            continue
        if isinstance(value, Path):
            output[key] = value.name
        elif isinstance(value, (str, int, float, bool)) or value is None:
            output[key] = value
        else:
            output[key] = str(value)
    return output


def write_run_manifest(path: Path, manifest: dict[str, Any]) -> None:
    manifest = validate_run_manifest_fields(manifest)
    _validate_run_id(manifest.get("runId"))
    encoded = dumps_strict_json(manifest, indent=2, ensure_ascii=False) + "\n"
    path.write_text(encoded, encoding="utf-8")


def finalize_run_manifest(path: Path, status: str, **updates: Any) -> None:
    if status not in {"completed", "failed"}:
        raise ValueError("status must be 'completed' or 'failed'")
    manifest = validate_run_manifest_fields(load_strict_json(path))
    manifest["status"] = status
    manifest["finishedAt"] = _utc_now()
    manifest.update(updates)
    _validate_run_id(manifest.get("runId"))
    write_run_manifest(path, manifest)


def finalize_run_manifest_with_artifacts(
    path: Path,
    status: str,
    *,
    outputs: dict[str, Any],
    artifact_index_schema: str | None = None,
    **updates: Any,
) -> None:
    """Finalize a manifest and add optional content-addressed artifact references."""
    if status != "completed":
        raise ValueError("Artifact indexing requires status 'completed'")

    from .artifact_index import ARTIFACT_INDEX_SCHEMA, build_artifact_index

    manifest = validate_run_manifest_fields(load_strict_json(Path(path)))
    artifact_index = build_artifact_index(
        manifest.get("runId"),
        Path(path).parent,
        outputs,
        schema_version=(
            ARTIFACT_INDEX_SCHEMA if artifact_index_schema is None else artifact_index_schema
        ),
    )
    finalize_run_manifest(path, status, outputs=outputs, artifactIndex=artifact_index, **updates)
