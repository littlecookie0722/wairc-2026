"""Privacy-safe references for artifacts linked from a run manifest."""

from __future__ import annotations

import hashlib
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any

from .run_manifest import _validate_run_id

ARTIFACT_INDEX_V1_SCHEMA = "artifact-index-v1"
ARTIFACT_INDEX_V2_SCHEMA = "artifact-index-v2"
ARTIFACT_INDEX_V3_SCHEMA = "artifact-index-v3"
ARTIFACT_INDEX_SCHEMA = ARTIFACT_INDEX_V1_SCHEMA
ARTIFACT_INDEX_ALGORITHM = "sha256"
ARTIFACT_INDEX_FIELDS = frozenset({"schemaVersion", "runId", "algorithm", "artifacts"})
ARTIFACT_INDEX_ENTRY_REQUIRED_FIELDS = frozenset(
    {"role", "fileName", "artifactType", "schemaVersion", "sizeBytes", "sha256"}
)
ARTIFACT_INDEX_ENTRY_OPTIONAL_FIELDS = frozenset({"fold", "tag"})
INDEXED_OUTPUT_ROLES = frozenset({"checkpoint", "checkpoints", "oof", "rule"})
INDEXED_OUTPUT_ROLES_V2 = INDEXED_OUTPUT_ROLES | {"validationProbabilities"}
INDEXED_OUTPUT_ROLES_V3 = INDEXED_OUTPUT_ROLES_V2 | {"config", "history", "summary"}
AUXILIARY_OUTPUT_ROLES = frozenset({"config", "history", "summary"})
AUXILIARY_ARTIFACT_TYPE = "auxiliary-file"
_EXPECTED_ARTIFACT_TYPES = {
    "checkpoint": "model-checkpoint",
    "checkpoints": "model-checkpoint",
    "oof": "oof-predictions",
    "rule": "inference-rule",
    "validationProbabilities": "validation-predictions",
}
_WINDOWS_INVALID_FILENAME_CHARACTERS = frozenset('<>:"|?*')
_WINDOWS_RESERVED_FILENAMES = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{number}" for number in range(1, 10)}
    | {f"LPT{number}" for number in range(1, 10)}
    | {f"COM{number}" for number in "\u00b9\u00b2\u00b3"}
    | {f"LPT{number}" for number in "\u00b9\u00b2\u00b3"}
)


def indexed_output_roles(schema_version: str) -> frozenset[str]:
    """Return the exact manifest roles covered by one index schema."""
    if schema_version == ARTIFACT_INDEX_V1_SCHEMA:
        return INDEXED_OUTPUT_ROLES
    if schema_version == ARTIFACT_INDEX_V2_SCHEMA:
        return INDEXED_OUTPUT_ROLES_V2
    if schema_version == ARTIFACT_INDEX_V3_SCHEMA:
        return INDEXED_OUTPUT_ROLES_V3
    raise ValueError(f"Unsupported artifact index schema {schema_version!r}")


def build_artifact_index(
    run_id: str,
    output_dir: Path,
    outputs: dict[str, Any],
    *,
    schema_version: str = ARTIFACT_INDEX_SCHEMA,
) -> dict[str, Any]:
    """Build content-addressed references for supported manifest outputs."""
    from .artifact_inspect import inspect_artifact

    try:
        run_id = _validate_run_id(run_id)
    except ValueError as error:
        raise ValueError("Artifact index runId must be a path-free printable identifier") from error
    indexed_roles = indexed_output_roles(schema_version)
    output_dir = Path(output_dir).resolve()
    artifacts: list[dict[str, Any]] = []
    for role in sorted(indexed_roles):
        values = outputs.get(role)
        if values is None:
            continue
        names = [values] if isinstance(values, str) else values
        if not isinstance(names, list) or not all(isinstance(name, str) for name in names):
            raise ValueError(f"Artifact index output {role} must be a filename or list of filenames")
        for name in names:
            path = _resolve_output(output_dir, name)
            if not path.is_file():
                raise FileNotFoundError(f"Artifact index output is missing: {path.name}")
            if role in AUXILIARY_OUTPUT_ROLES:
                summary = {
                    "artifactType": AUXILIARY_ARTIFACT_TYPE,
                    "schemaVersion": None,
                    "details": {},
                }
            else:
                summary = inspect_artifact(path)
                if not summary["valid"]:
                    raise ValueError(f"Artifact index output is invalid: {path.name}")
                if summary["artifactType"] != _EXPECTED_ARTIFACT_TYPES[role]:
                    raise ValueError(f"Artifact index output {role} has an unexpected artifact type")
            entry: dict[str, Any] = {
                "role": role,
                "fileName": path.name,
                "artifactType": summary["artifactType"],
                "schemaVersion": summary["schemaVersion"],
                "sizeBytes": path.stat().st_size,
                "sha256": _file_digest(path),
            }
            details = summary.get("details", {})
            fold = details.get("fold")
            if fold is not None:
                if isinstance(fold, bool) or not isinstance(fold, int) or fold < 0:
                    raise ValueError("Artifact index output has invalid fold metadata")
                entry["fold"] = fold
            tag = details.get("tag")
            if tag is not None:
                if not isinstance(tag, str):
                    raise ValueError("Artifact index output has invalid tag metadata")
                entry["tag"] = tag
            artifacts.append(entry)
    return {
        "schemaVersion": schema_version,
        "runId": run_id,
        "algorithm": ARTIFACT_INDEX_ALGORITHM,
        "artifacts": artifacts,
    }


def file_sha256(path: Path) -> str:
    """Return the SHA-256 digest of one file without exposing its path."""
    return _file_digest(Path(path))


def _is_safe_output_filename(name: str) -> bool:
    """Return whether a manifest output is one printable cross-platform filename."""
    if (
        not name
        or not name.isprintable()
        or name in {".", ".."}
        or name.endswith((" ", "."))
        or any(character in _WINDOWS_INVALID_FILENAME_CHARACTERS for character in name)
        or name.split(".", 1)[0].rstrip(" .").upper() in _WINDOWS_RESERVED_FILENAMES
    ):
        return False
    windows_path = PureWindowsPath(name)
    posix_path = PurePosixPath(name)
    return (
        not windows_path.drive
        and not windows_path.root
        and not posix_path.is_absolute()
        and windows_path.name == name
        and posix_path.name == name
    )


def _resolve_output(output_dir: Path, name: str) -> Path:
    if not _is_safe_output_filename(name):
        raise ValueError("Artifact index output must be a filename in the run directory")
    resolved = (output_dir / name).resolve()
    try:
        resolved.relative_to(output_dir)
    except ValueError as error:
        raise ValueError("Artifact index output must stay inside the run directory") from error
    return resolved


def _file_digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()
