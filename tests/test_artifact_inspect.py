import json

import numpy as np
import pytest
import torch

from src.artifact_cli import main as artifact_main
from src.artifact_index import (
    ARTIFACT_INDEX_V2_SCHEMA,
    ARTIFACT_INDEX_V3_SCHEMA,
    build_artifact_index,
)
from src.artifact_inspect import inspect_artifact, validate_run_manifest
from src.cache_artifact import write_cache_artifact
from src.checkpoint import make_checkpoint_payload
from src.oof_artifact import write_oof_artifact
from src.oof_aggregate_artifact import write_oof_aggregate_artifact
from src.rule_artifact import make_rule_payload, write_rule_artifact
from src.training_config_artifact import (
    TRAINING_CONFIG_ARTIFACT_TYPE,
    TRAINING_CONFIG_SCHEMA,
    make_training_config_payload,
    write_training_config,
)
from src.validation_artifact import write_validation_artifact


UNSAFE_OUTPUT_FILENAMES = (
    pytest.param(r"C:\Users\alice\secret\model.pth", id="windows-absolute"),
    pytest.param(r"C:model.pth", id="windows-drive-relative"),
    pytest.param(r"\private\model.pth", id="windows-root-relative"),
    pytest.param(r"\\server\share\model.pth", id="windows-unc"),
    pytest.param("/home/alice/private/model.pth", id="posix-absolute"),
    pytest.param("../model.pth", id="posix-parent-traversal"),
    pytest.param(r"..\model.pth", id="windows-parent-traversal"),
    pytest.param("nested/model.pth", id="posix-subpath"),
    pytest.param(r"nested\model.pth", id="windows-subpath"),
    pytest.param("model.pth\nprivate", id="control-character"),
    pytest.param("model.pth:secret", id="windows-alternate-data-stream"),
    pytest.param("CON", id="windows-reserved-device"),
    pytest.param("nul.pth", id="windows-reserved-device-with-extension"),
    pytest.param("COM\u00b9.log", id="windows-reserved-superscript-device"),
    pytest.param("LPT\u00b2", id="windows-reserved-superscript-device-without-extension"),
    pytest.param("CON .txt", id="windows-reserved-device-with-space"),
    pytest.param("model?.pth", id="windows-invalid-character"),
    pytest.param("model.pth.", id="windows-trailing-dot"),
    pytest.param("model.pth ", id="windows-trailing-space"),
)


def _assert_secret_absent(value, secret):
    if isinstance(value, dict):
        for key, item in value.items():
            _assert_secret_absent(key, secret)
            _assert_secret_absent(item, secret)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _assert_secret_absent(item, secret)
    elif isinstance(value, str):
        assert secret not in value


def _checkpoint_payload():
    return make_checkpoint_payload(
        model_state_dict={"weight": torch.ones(1)},
        arch="resnet18",
        dropout=0.3,
        num_classes=9,
        n_fft=8,
        hop=2,
        target_freq=5,
        target_time=4,
        cache_time=7,
        epoch=2,
        metrics={"strict": 0.5},
        pretrained=False,
        fold=1,
        tag="demo",
    )


def _oof_values():
    return {
        "probs": np.asarray([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]], dtype=np.float32),
        "labels": np.asarray([[0, 0, 0, 0, 0, 0, 0, 0, 1]], dtype=np.int32),
        "indices": np.asarray([4], dtype=np.int32),
        "sample_ids": np.asarray([104], dtype=np.int64),
    }


def _kfold_arguments():
    return {
        "fold": None,
        "n_splits": 5,
        "tag": "demo",
        "arch": "resnet18",
        "no_pretrained": True,
        "epochs": 2,
        "batch_size": 2,
        "num_workers": 0,
        "lr": 0.001,
        "weight_decay": 0.0001,
        "warmup_epochs": 1,
        "patience": 2,
        "min_delta": 0.0001,
        "seed": 2026,
        "loss": "bce_pos",
        "pos_weight_max": 8.0,
        "dropout": 0.3,
        "n_fft": 8,
        "hop": 2,
        "target_time": 4,
        "cache_time": 7,
        "time_mask": 1,
        "freq_mask": 1,
        "specaug_p": 0.5,
        "max_samples": None,
        "device": "cpu",
        "no_amp": True,
        "grad_clip": 5.0,
        "select_metric": "strict",
        "run_id": None,
    }


def _single_model_arguments():
    arguments = _kfold_arguments()
    for name in ("fold", "n_splits", "tag"):
        arguments.pop(name)
    arguments["val_ratio"] = 0.2
    return arguments


def _write_versioned_artifacts(tmp_path):
    checkpoint = tmp_path / "model.pth"
    torch.save(_checkpoint_payload(), checkpoint)

    oof = tmp_path / "oof.npz"
    write_oof_artifact(oof, **_oof_values(), fold=0, metric=0.75)

    rule = tmp_path / "rule.json"
    selected = {"method": "per_class_thresholds", "thresholds": [0.5] * 9, "accuracy": 0.75}
    write_rule_artifact(rule, make_rule_payload(selected, num_classes=9))

    cache = tmp_path / "cache.npz"
    write_cache_artifact(
        cache,
        x=np.zeros((3, 5, 7), dtype=np.float32),
        node_mask=np.asarray([1, 0, 1], dtype=np.float32),
        n_fft=8,
        hop=2,
        target_freq=5,
        cache_time=7,
    )
    aggregate = tmp_path / "rule.oof_probs.npz"
    values = _oof_values()
    write_oof_aggregate_artifact(
        aggregate,
        probs=values["probs"],
        labels=values["labels"],
        sample_ids=values["sample_ids"],
        source_files=[oof.name],
    )
    validation = tmp_path / "best_val_probs.npz"
    write_validation_artifact(
        validation,
        probs=values["probs"],
        labels=values["labels"],
        sample_ids=values["sample_ids"],
        epoch=2,
        metric_name="strict",
        metric_value=0.75,
    )
    return {
        "checkpoint": checkpoint,
        "oof": oof,
        "rule": rule,
        "cache": cache,
        "aggregate": aggregate,
        "validation": validation,
    }


def _write_manifest(
    tmp_path,
    *,
    mismatch=False,
    with_index=False,
    index_schema="artifact-index-v1",
    versioned_config=False,
):
    paths = _write_versioned_artifacts(tmp_path)
    checkpoint_payload = torch.load(paths["checkpoint"], map_location="cpu")
    checkpoint_payload["fold"] = 0
    torch.save(checkpoint_payload, paths["checkpoint"])
    manifest = {
        "schemaVersion": "run-manifest-v1",
        "runId": "demo-run",
        "status": "completed",
        "runtime": {"device": "cpu"},
        "data": {"split": "k-fold"},
        "arguments": _kfold_arguments(),
        "model": {"numClasses": 9},
        "transform": {"version": "stft-v1", "nFft": 8, "hop": 2, "targetFreq": 5, "targetTime": 4, "cacheTime": 7},
        "training": {"folds": [0]},
        "outputs": {
            "checkpoint": "model.pth",
            "oof": ["oof.npz"],
            "rule": "rule.json",
            "validationProbabilities": "best_val_probs.npz",
            "config": "config.json",
            "history": "history.json",
        },
    }
    rule_payload = json.loads(paths["rule"].read_text(encoding="utf-8"))
    rule_payload["source_files"] = ["missing.npz" if mismatch else "oof.npz"]
    paths["rule"].write_text(json.dumps(rule_payload), encoding="utf-8")
    config_path = tmp_path / "config.json"
    if versioned_config:
        config = make_training_config_payload(
            run_id=manifest["runId"],
            workflow="k-fold",
            arguments=manifest["arguments"],
            device="cpu",
            amp=False,
            train_rows=4,
            folds=[0],
        )
        write_training_config(config_path, config)
    else:
        config_path.write_text("{}", encoding="utf-8")
    (tmp_path / "history.json").write_text("[]", encoding="utf-8")
    manifest_path = tmp_path / "run-manifest.json"
    if with_index:
        manifest["artifactIndex"] = build_artifact_index(
            manifest["runId"],
            tmp_path,
            manifest["outputs"],
            schema_version=index_schema,
        )
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest_path


@pytest.mark.parametrize("kind", ["checkpoint", "oof", "rule", "cache", "aggregate", "validation"])
def test_inspect_artifact_summarizes_versioned_artifacts_without_absolute_paths(tmp_path, kind):
    path = _write_versioned_artifacts(tmp_path)[kind]

    result = inspect_artifact(path)

    assert result["valid"] is True
    assert result["fileName"] == path.name
    _assert_secret_absent(result, str(path))
    assert result["schemaVersion"] in {
        "checkpoint-v1",
        "oof-v1",
        "rule-v1",
        "cache-v1",
        "oof-aggregate-v1",
        "validation-predictions-v1",
    }


def test_inspect_training_config_routes_metadata_and_redacts_arguments(tmp_path):
    path = tmp_path / "renamed.json"
    arguments = {**_kfold_arguments(), "save_dir": tmp_path}
    payload = make_training_config_payload(
        run_id="demo-run",
        workflow="k-fold",
        arguments=arguments,
        device="cpu",
        amp=False,
        train_rows=4,
        folds=[0],
    )
    write_training_config(path, payload)

    result = inspect_artifact(path)

    assert result["valid"] is True
    assert result["artifactType"] == TRAINING_CONFIG_ARTIFACT_TYPE
    assert result["schemaVersion"] == TRAINING_CONFIG_SCHEMA
    assert result["details"] == {
        "runId": "demo-run",
        "workflow": "k-fold",
        "argumentCount": len(_kfold_arguments()),
        "device": "cpu",
        "amp": False,
        "trainRows": 4,
        "folds": [0],
    }
    _assert_secret_absent(result, str(tmp_path))


def test_inspect_training_config_routes_historical_filename_without_paths(tmp_path):
    path = tmp_path / "config_demo.json"
    legacy = {
        **_kfold_arguments(),
        "save_dir": str(tmp_path),
        "train_rows": 4,
        "folds": [0],
    }
    path.write_text(json.dumps(legacy), encoding="utf-8")

    result = inspect_artifact(path)

    assert result["valid"] is True
    assert result["artifactType"] == TRAINING_CONFIG_ARTIFACT_TYPE
    assert result["schemaVersion"] == "legacy-unversioned"
    _assert_secret_absent(result, str(tmp_path))


def test_inspect_training_config_rejects_path_like_run_id_without_echoing_it(tmp_path):
    path = tmp_path / "config.json"
    payload = make_training_config_payload(
        run_id="demo-run",
        workflow="single-model",
        arguments=_single_model_arguments(),
        device="cpu",
        amp=False,
        train_rows=3,
        validation_rows=1,
    )
    payload["runId"] = "private/alice/run"
    payload["arguments"]["run_id"] = "private/alice/run"
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = inspect_artifact(path)

    assert result["valid"] is False
    assert "path-free printable identifier" in result["error"]
    assert "alice" not in result["error"]
    assert "private" not in result["error"]


def test_inspect_rule_named_config_is_not_misclassified(tmp_path):
    path = tmp_path / "config.json"
    selected = {"method": "per_class_thresholds", "thresholds": [0.5] * 9, "accuracy": 0.75}
    write_rule_artifact(path, make_rule_payload(selected, num_classes=9))

    result = inspect_artifact(path)

    assert result["valid"] is True
    assert result["artifactType"] == "inference-rule"


@pytest.mark.parametrize("kind", ["checkpoint", "oof", "rule", "cache", "aggregate", "validation"])
def test_inspect_artifact_accepts_legacy_formats(tmp_path, kind):
    paths = {
        "checkpoint": tmp_path / "legacy.pth",
        "oof": tmp_path / "legacy.npz",
        "rule": tmp_path / "legacy.json",
        "cache": tmp_path / "legacy-cache.npz",
        "aggregate": tmp_path / "legacy-aggregate.npz",
        "validation": tmp_path / "legacy-validation.npz",
    }
    if kind == "checkpoint":
        torch.save({"model_state_dict": {"weight": torch.zeros(1)}, "arch": "resnet18"}, paths[kind])
    elif kind == "oof":
        values = _oof_values()
        np.savez(paths[kind], probs=values["probs"], labels=values["labels"], indices=values["indices"])
    elif kind == "rule":
        paths[kind].write_text(json.dumps({"thresholds": [0.5] * 9}), encoding="utf-8")
    elif kind == "aggregate":
        values = _oof_values()
        np.savez(
            paths[kind],
            probs=values["probs"],
            labels=values["labels"],
            sample_ids=values["sample_ids"],
        )
    elif kind == "validation":
        values = _oof_values()
        np.savez(paths[kind], probs=values["probs"], labels=values["labels"])
    else:
        np.savez_compressed(
            paths[kind],
            x=np.zeros((3, 5, 7), dtype=np.float16),
            node_mask=np.asarray([1, 0, 1], dtype=np.float32),
        )

    result = inspect_artifact(paths[kind])

    assert result["valid"] is True
    assert result["schemaVersion"] == "legacy-unversioned"


def test_inspect_artifact_routes_malformed_aggregate_to_aggregate_validation(tmp_path):
    path = tmp_path / "malformed-aggregate.npz"
    values = _oof_values()
    np.savez(
        path,
        schemaVersion=np.asarray(["oof-aggregate-v1"]),
        aggregationMethod=np.asarray("mean"),
        probs=values["probs"],
        labels=values["labels"],
        sample_ids=values["sample_ids"],
    )

    result = inspect_artifact(path)

    assert result["valid"] is False
    assert "OOF aggregate metadata schemaVersion must be a scalar string" in result["error"]
    assert "Unable to read NPZ artifact" not in result["error"]


def test_validate_run_manifest_checks_linked_artifacts_without_paths(tmp_path):
    path = _write_manifest(tmp_path)

    result = validate_run_manifest(path)

    assert result["valid"] is True
    assert result["artifactType"] == "run-manifest"
    assert result["details"]["outputCount"] == 6
    assert result["details"]["artifactIndexPresent"] is False
    assert result["details"]["indexedArtifactCount"] == 0
    assert result["details"]["validatedArtifactCount"] == 4
    assert result["details"]["auxiliaryOutputs"]["config"] == ["config.json"]
    _assert_secret_absent(result, str(tmp_path))


def test_validate_run_manifest_checks_training_config_linkage(tmp_path):
    path = _write_manifest(tmp_path, versioned_config=True)
    config_path = tmp_path / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["runId"] = "other-run"
    config["arguments"]["arch"] = "resnet34"
    config["arguments"]["device"] = "cuda"
    config["resolved"]["device"] = "cuda"
    config["resolved"]["folds"] = [1]
    config_path.write_text(json.dumps(config), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "config runId does not match manifest" in result["errors"]
    assert "config arguments do not match manifest" in result["errors"]
    assert "config resolved device does not match manifest" in result["errors"]
    assert "config resolved folds do not match manifest" in result["errors"]
    _assert_secret_absent(result, str(tmp_path))


def test_validate_run_manifest_checks_training_config_workflow(tmp_path):
    path = _write_manifest(tmp_path, versioned_config=True)
    config = make_training_config_payload(
        run_id="demo-run",
        workflow="single-model",
        arguments=_single_model_arguments(),
        device="cpu",
        amp=False,
        train_rows=3,
        validation_rows=1,
    )
    write_training_config(tmp_path / "config.json", config)

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "config workflow does not match manifest" in result["errors"]


def test_validate_run_manifest_rejects_auxiliary_output_directory(tmp_path):
    path = _write_manifest(tmp_path)
    history_path = tmp_path / "history.json"
    history_path.unlink()
    history_path.mkdir()

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "history output is not a file: history.json" in result["errors"]
    _assert_secret_absent(result, str(tmp_path))


def test_validate_run_manifest_rejects_empty_output_without_directory_name(tmp_path):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"]["history"] = ""
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "history references an unsafe path" in result["errors"]
    _assert_secret_absent(result, tmp_path.name)


def test_validate_run_manifest_accepts_kfold_fold_metadata(tmp_path):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"]["folds"] = [0]
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is True


def test_validate_run_manifest_rejects_mismatched_rule_sources(tmp_path):
    path = _write_manifest(tmp_path, mismatch=True)

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "rule source_files do not match manifest oof outputs" in result["errors"]


def test_validate_run_manifest_rejects_mismatched_validation_metadata(tmp_path):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["training"]["selectMetric"] = "macro_f1"
    manifest["metrics"] = {"bestEpoch": 3, "bestMetric": 0.5}
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "validationProbabilities metric does not match manifest" in result["errors"]
    assert "validationProbabilities epoch does not match manifest" in result["errors"]
    assert "validationProbabilities metric value does not match manifest" in result["errors"]


def test_validate_run_manifest_rejects_unsafe_output_reference(tmp_path):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"]["checkpoint"] = str(tmp_path / "model.pth")
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "checkpoint references an unsafe path" in result["errors"]


@pytest.mark.parametrize("unsafe_name", UNSAFE_OUTPUT_FILENAMES)
def test_validate_run_manifest_rejects_cross_platform_unsafe_output_without_leaking_value(
    tmp_path,
    unsafe_name,
):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"]["checkpoint"] = unsafe_name
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert result["errors"] == ["checkpoint references an unsafe path"]
    _assert_secret_absent(result, unsafe_name)


@pytest.mark.parametrize(
    "unsafe_role",
    (
        pytest.param(r"C:\Users\alice\private", id="windows-path"),
        pytest.param("/home/alice/private", id="posix-path"),
        pytest.param("\x1b[31mprivate", id="terminal-control"),
    ),
)
def test_artifact_cli_rejects_unsafe_output_role_without_echoing_value(
    tmp_path,
    capsys,
    unsafe_role,
):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["outputs"] = {unsafe_role: 7}
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        artifact_main(["validate-run", str(path)])

    assert error.value.code == 1
    output = capsys.readouterr().out
    assert "Run manifest contains an unsafe output role" in output
    assert unsafe_role not in output


@pytest.mark.parametrize(
    ("field", "unsafe_value", "message"),
    (
        pytest.param("runId", r"C:\Users\alice\private", "path-free printable", id="run-id-path"),
        pytest.param("runId", "private\x1b[31m", "path-free printable", id="run-id-control"),
        pytest.param("status", "/home/alice/private", "unsupported status", id="status-path"),
    ),
)
def test_artifact_cli_rejects_unsafe_manifest_summary_fields_without_echoing_value(
    tmp_path,
    capsys,
    field,
    unsafe_value,
    message,
):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = unsafe_value
    path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        artifact_main(["validate-run", str(path)])

    assert error.value.code == 1
    output = capsys.readouterr().out
    assert message in output
    assert unsafe_value not in output


@pytest.mark.parametrize("location", ("manifest", "index", "entry"))
def test_validate_run_manifest_rejects_duplicate_json_keys_at_any_depth_without_leaking_values(
    tmp_path,
    location,
):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    text = json.dumps(manifest)
    private_value = r"C:\Users\alice\private\duplicate-value"

    if location == "manifest":
        needle = '"runId": "demo-run"'
        replacement = f'{needle}, "runId": {json.dumps(private_value)}'
    elif location == "index":
        needle = '"algorithm": "sha256"'
        replacement = f'{needle}, "algorithm": {json.dumps(private_value)}'
    else:
        digest = manifest["artifactIndex"]["artifacts"][0]["sha256"]
        needle = f'"sha256": "{digest}"'
        replacement = f'{needle}, "sha256": {json.dumps(private_value)}'
    assert needle in text
    path.write_text(text.replace(needle, replacement, 1), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "not valid unambiguous JSON" in result["error"]
    _assert_secret_absent(result, private_value)
    _assert_secret_absent(result, str(tmp_path))


@pytest.mark.parametrize("constant", ("NaN", "Infinity", "-Infinity", "1e400", "-1e400"))
def test_validate_run_manifest_rejects_non_finite_json_numbers(tmp_path, constant):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["metrics"] = {"bestMetric": None}
    text = json.dumps(manifest).replace('"bestMetric": null', f'"bestMetric": {constant}')
    path.write_text(text, encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "not valid unambiguous JSON" in result["error"]


@pytest.mark.parametrize("location", ("manifest", "index", "entry"))
def test_validate_run_manifest_rejects_unknown_schema_fields_without_leaking_values(
    tmp_path,
    location,
):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    private_value = r"C:\Users\alice\private\unknown-field"
    if location == "manifest":
        manifest["privatePath"] = private_value
        expected_error = "Run manifest contains unsupported fields"
    elif location == "index":
        manifest["artifactIndex"]["privatePath"] = private_value
        expected_error = "artifactIndex fields do not match the declared schema"
    else:
        manifest["artifactIndex"]["artifacts"][0]["privatePath"] = private_value
        expected_error = "artifactIndex entry fields do not match the declared schema"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert expected_error in json.dumps(result)
    assert "privatePath" not in json.dumps(result)
    _assert_secret_absent(result, private_value)
    _assert_secret_absent(result, str(tmp_path))


@pytest.mark.parametrize(
    ("location", "field", "expected_error"),
    (
        ("manifest", "runId", "path-free printable identifier"),
        ("index", "algorithm", "artifactIndex fields do not match the declared schema"),
        ("entry", "sha256", "artifactIndex entry fields do not match the declared schema"),
    ),
)
def test_validate_run_manifest_rejects_missing_required_schema_fields(
    tmp_path,
    location,
    field,
    expected_error,
):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if location == "manifest":
        manifest.pop(field)
    elif location == "index":
        manifest["artifactIndex"].pop(field)
    else:
        manifest["artifactIndex"]["artifacts"][0].pop(field)
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert expected_error in json.dumps(result)


def test_validate_run_manifest_checks_artifact_index_integrity(tmp_path):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))

    result = validate_run_manifest(path)

    assert result["valid"] is True
    assert result["details"]["artifactIndexPresent"] is True
    assert result["details"]["indexedArtifactCount"] == 3
    assert manifest["artifactIndex"]["schemaVersion"] == "artifact-index-v1"
    assert {entry["role"] for entry in manifest["artifactIndex"]["artifacts"]} == {
        "checkpoint",
        "oof",
        "rule",
    }

    rule_path = tmp_path / "rule.json"
    rule_payload = json.loads(rule_path.read_text(encoding="utf-8"))
    rule_payload["note"] = "changed after indexing"
    rule_path.write_text(json.dumps(rule_payload), encoding="utf-8")

    changed = validate_run_manifest(path)
    assert changed["valid"] is False
    assert "artifactIndex size mismatch for rule.json" in changed["errors"]
    assert "artifactIndex digest mismatch for rule.json" in changed["errors"]


def test_validate_run_manifest_checks_v2_validation_probability_integrity(tmp_path):
    path = _write_manifest(tmp_path, with_index=True, index_schema=ARTIFACT_INDEX_V2_SCHEMA)
    manifest = json.loads(path.read_text(encoding="utf-8"))

    result = validate_run_manifest(path)

    assert result["valid"] is True
    assert result["details"]["indexedArtifactCount"] == 4
    validation_entry = next(
        entry
        for entry in manifest["artifactIndex"]["artifacts"]
        if entry["role"] == "validationProbabilities"
    )
    assert validation_entry["artifactType"] == "validation-predictions"
    assert validation_entry["schemaVersion"] == "validation-predictions-v1"

    validation_path = tmp_path / "best_val_probs.npz"
    with validation_path.open("ab") as file:
        file.write(b"\n")
    assert inspect_artifact(validation_path)["valid"] is True

    changed = validate_run_manifest(path)
    assert changed["valid"] is False
    assert "artifactIndex size mismatch for best_val_probs.npz" in changed["errors"]
    assert "artifactIndex digest mismatch for best_val_probs.npz" in changed["errors"]


def test_validate_run_manifest_checks_v3_auxiliary_output_integrity(tmp_path):
    path = _write_manifest(
        tmp_path,
        with_index=True,
        index_schema=ARTIFACT_INDEX_V3_SCHEMA,
        versioned_config=True,
    )
    manifest = json.loads(path.read_text(encoding="utf-8"))

    result = validate_run_manifest(path)

    assert result["valid"] is True
    assert result["details"]["indexedArtifactCount"] == 6
    auxiliary_entries = {
        entry["role"]: entry
        for entry in manifest["artifactIndex"]["artifacts"]
        if entry["role"] in {"config", "history"}
    }
    assert set(auxiliary_entries) == {"config", "history"}
    assert all(entry["artifactType"] == "auxiliary-file" for entry in auxiliary_entries.values())
    assert all(entry["schemaVersion"] is None for entry in auxiliary_entries.values())
    assert result["details"]["outputs"]["config"] == ["config.json"]

    config_path = tmp_path / "config.json"
    config_path.write_text('{"changed": true}', encoding="utf-8")

    changed = validate_run_manifest(path)
    assert changed["valid"] is False
    assert "artifactIndex size mismatch for config.json" in changed["errors"]
    assert "artifactIndex digest mismatch for config.json" in changed["errors"]


def test_validate_run_manifest_rejects_unknown_artifact_index_schema(tmp_path):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["artifactIndex"]["schemaVersion"] = "artifact-index-v4"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert (
        "artifactIndex must use artifact-index-v1, artifact-index-v2, or artifact-index-v3 metadata"
        in result["errors"]
    )


def test_validate_run_manifest_rejects_incomplete_artifact_index(tmp_path):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["artifactIndex"]["artifacts"].pop()
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "artifactIndex entries do not match manifest artifact outputs" in result["errors"]


@pytest.mark.parametrize("invalid_index", (None, False, "private-index", 7, []))
def test_validate_run_manifest_rejects_malformed_artifact_index_without_paths(
    tmp_path,
    invalid_index,
):
    path = _write_manifest(tmp_path)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["artifactIndex"] = invalid_index
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "artifactIndex must be an object" in result["errors"]
    if isinstance(invalid_index, str):
        _assert_secret_absent(result, invalid_index)
    _assert_secret_absent(result, str(tmp_path))


def test_validate_run_manifest_rejects_unsafe_artifact_index_filename_without_paths(tmp_path):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest["artifactIndex"]["artifacts"][0]["fileName"] = str(tmp_path / "model.pth")
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "artifactIndex entry has an unsafe filename" in result["errors"]
    _assert_secret_absent(result, str(tmp_path))


def test_validate_run_manifest_strictly_checks_indexed_fold_and_tag(tmp_path):
    path = _write_manifest(tmp_path, with_index=True)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    checkpoint_entry = next(
        entry for entry in manifest["artifactIndex"]["artifacts"] if entry["role"] == "checkpoint"
    )
    checkpoint_entry["fold"] = False
    checkpoint_entry["tag"] = "other"
    path.write_text(json.dumps(manifest), encoding="utf-8")

    result = validate_run_manifest(path)

    assert result["valid"] is False
    assert "artifactIndex fold mismatch for model.pth" in result["errors"]
    assert "artifactIndex tag mismatch for model.pth" in result["errors"]


def test_build_artifact_index_rejects_unsafe_output_without_leaking_path(tmp_path):
    unsafe_name = str(tmp_path / "model.pth")

    with pytest.raises(ValueError) as error:
        build_artifact_index("demo-run", tmp_path, {"checkpoint": unsafe_name})

    assert "filename in the run directory" in str(error.value)
    assert str(tmp_path) not in str(error.value)

    with pytest.raises(ValueError, match="filename in the run directory"):
        build_artifact_index(
            "demo-run",
            tmp_path,
            {"history": ""},
            schema_version=ARTIFACT_INDEX_V3_SCHEMA,
        )


@pytest.mark.parametrize("unsafe_name", UNSAFE_OUTPUT_FILENAMES)
def test_build_artifact_index_rejects_cross_platform_unsafe_output_without_leaking_value(
    tmp_path,
    unsafe_name,
):
    with pytest.raises(ValueError, match="filename in the run directory") as error:
        build_artifact_index("demo-run", tmp_path, {"checkpoint": unsafe_name})

    assert unsafe_name not in str(error.value)


def test_build_artifact_index_rejects_artifact_role_mismatch(tmp_path):
    rule_path = _write_versioned_artifacts(tmp_path)["rule"]

    with pytest.raises(ValueError, match="checkpoint has an unexpected artifact type"):
        build_artifact_index("demo-run", tmp_path, {"checkpoint": rule_path.name})


def test_build_artifact_index_rejects_unsafe_run_id(tmp_path):
    with pytest.raises(ValueError, match="path-free printable identifier"):
        build_artifact_index(r"C:\Users\alice\private", tmp_path, {})


def test_artifact_cli_json_reports_invalid_artifact_and_returns_nonzero(tmp_path, capsys):
    path = tmp_path / "invalid.pth"
    torch.save({"schemaVersion": "checkpoint-v1", "arch": "resnet18"}, path)

    with pytest.raises(SystemExit) as error:
        artifact_main(["validate", str(path), "--json"])

    assert error.value.code == 1
    output = json.loads(capsys.readouterr().out)
    assert output["valid"] is False
    assert output["fileName"] == path.name
    _assert_secret_absent(output, str(path))


def test_artifact_cli_redacts_terminal_controls_from_loader_errors(tmp_path, capsys):
    path = tmp_path / "invalid-rule.json"
    path.write_text(json.dumps({"method": "private\x1b[31m"}), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        artifact_main(["validate", str(path)])

    assert error.value.code == 1
    output = capsys.readouterr().out
    assert "artifact failed validation" in output
    assert "\x1b" not in output
    assert "private" not in output


@pytest.mark.parametrize("validator", (inspect_artifact, validate_run_manifest))
def test_artifact_entrypoints_redact_windows_parent_paths_cross_platform(validator):
    private_path = r"C:\Users\alice\private\definitely-missing-artifact.pth"

    result = validator(private_path)

    assert result["fileName"] == "definitely-missing-artifact.pth"
    assert "alice" not in json.dumps(result)
    assert "private" not in json.dumps(result)


@pytest.mark.parametrize("validator", (inspect_artifact, validate_run_manifest))
def test_artifact_entrypoints_redact_control_characters_in_file_name(validator):
    result = validator("private\nmissing-artifact.pth")

    assert result["fileName"] == "<redacted>"
    assert "private" not in json.dumps(result)


def test_artifact_cli_inspect_json_reports_valid_artifact(tmp_path, capsys):
    path = _write_versioned_artifacts(tmp_path)["rule"]

    artifact_main(["inspect", str(path), "--json"])

    output = json.loads(capsys.readouterr().out)
    assert output["valid"] is True
    assert output["artifactType"] == "inference-rule"


def test_artifact_cli_validate_run_json_reports_linkage(tmp_path, capsys):
    path = _write_manifest(tmp_path)

    artifact_main(["validate-run", str(path), "--json"])

    output = json.loads(capsys.readouterr().out)
    assert output["valid"] is True
    assert output["artifactType"] == "run-manifest"
