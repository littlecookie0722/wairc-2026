import copy
import json
import sys

import pytest

from src.training_config_artifact import (
    LEGACY_TRAINING_CONFIG_SCHEMA,
    TRAINING_CONFIG_ARTIFACT_TYPE,
    TRAINING_CONFIG_SCHEMA,
    load_training_config,
    make_training_config_payload,
    write_training_config,
)
from src.train_spectrogram import parse_args as parse_single_model_args
from src.train_spectrogram_kfold import parse_args as parse_kfold_args


def single_model_arguments():
    return {
        "arch": "resnet34",
        "no_pretrained": False,
        "epochs": 40,
        "batch_size": 16,
        "num_workers": 2,
        "lr": 1e-3,
        "weight_decay": 1e-4,
        "warmup_epochs": 2,
        "patience": 10,
        "min_delta": 1e-4,
        "val_ratio": 0.2,
        "seed": 2026,
        "loss": "bce_pos",
        "pos_weight_max": 8.0,
        "dropout": 0.3,
        "n_fft": 512,
        "hop": 128,
        "target_time": 768,
        "cache_time": 1536,
        "time_mask": 40,
        "freq_mask": 25,
        "specaug_p": 0.5,
        "max_samples": None,
        "device": "cpu",
        "no_amp": False,
        "grad_clip": 5.0,
        "select_metric": "strict",
        "run_id": "single-run",
    }


def kfold_arguments():
    values = single_model_arguments()
    values.pop("val_ratio")
    values.update({"fold": None, "n_splits": 5, "tag": "r34", "run_id": "kfold-run"})
    return values


def make_single_payload(arguments=None):
    return make_training_config_payload(
        run_id="single-run",
        workflow="single-model",
        arguments=single_model_arguments() if arguments is None else arguments,
        device="cpu",
        amp=False,
        train_rows=80,
        validation_rows=20,
    )


def make_kfold_payload(arguments=None):
    if arguments is None:
        arguments = kfold_arguments()
        arguments["device"] = "cuda:0"
    return make_training_config_payload(
        run_id="kfold-run",
        workflow="k-fold",
        arguments=arguments,
        device="cuda:0",
        amp=True,
        train_rows=100,
        folds=[0, 1, 2, 3, 4],
    )


def test_single_model_v1_round_trip_is_path_safe(tmp_path):
    arguments = single_model_arguments()
    arguments.update(
        {
            "train_root": tmp_path / "private-train",
            "save_dir": tmp_path / "private-output",
            "cache_dir": tmp_path / "private-cache",
        }
    )
    payload = make_single_payload(arguments)
    path = tmp_path / "config.json"

    write_training_config(path, payload)
    loaded = load_training_config(path)

    assert loaded == payload
    assert loaded["schemaVersion"] == TRAINING_CONFIG_SCHEMA
    assert loaded["artifactType"] == TRAINING_CONFIG_ARTIFACT_TYPE
    assert loaded["workflow"] == "single-model"
    assert loaded["resolved"] == {
        "device": "cpu",
        "amp": False,
        "trainRows": 80,
        "validationRows": 20,
    }
    assert not {"train_root", "save_dir", "cache_dir"} & loaded["arguments"].keys()
    assert str(tmp_path) not in path.read_text(encoding="utf-8")


def test_kfold_v1_round_trip_uses_conditional_folds(tmp_path):
    payload = make_kfold_payload()
    path = tmp_path / "config_kfold.json"

    write_training_config(path, payload)

    assert load_training_config(path) == payload
    assert payload["workflow"] == "k-fold"
    assert payload["resolved"] == {
        "device": "cuda:0",
        "amp": True,
        "trainRows": 100,
        "folds": [0, 1, 2, 3, 4],
    }


@pytest.mark.parametrize("location", ("top-level", "arguments", "resolved"))
def test_training_config_loader_rejects_duplicate_json_keys_recursively(tmp_path, location):
    path = tmp_path / "duplicate-config.json"
    text = json.dumps(make_single_payload())
    if location == "top-level":
        text = '{"runId":"private-run",' + text[1:]
    elif location == "arguments":
        text = text.replace('"arguments": {', '"arguments": {"seed": 1,', 1)
    else:
        text = text.replace('"resolved": {', '"resolved": {"device": "private-device",', 1)
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="valid unambiguous JSON") as error:
        load_training_config(path)

    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "constant",
    (
        pytest.param("NaN", id="nan"),
        pytest.param("Infinity", id="infinity"),
        pytest.param("-Infinity", id="negative-infinity"),
        pytest.param("1e400", id="positive-overflow"),
        pytest.param("-1e400", id="negative-overflow"),
    ),
)
def test_training_config_loader_rejects_non_finite_json_numbers(tmp_path, constant):
    payload = make_single_payload()
    payload["arguments"]["lr"] = None
    path = tmp_path / "nonstandard-number-config.json"
    text = json.dumps(payload).replace('"lr": null', f'"lr": {constant}', 1)
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ValueError, match="valid unambiguous JSON"):
        load_training_config(path)


@pytest.mark.parametrize("value", (float("nan"), float("inf"), float("-inf")))
def test_training_config_writer_does_not_overwrite_for_non_finite_values(tmp_path, value):
    path = tmp_path / "config.json"
    path.write_text("preserve me", encoding="utf-8")
    payload = make_single_payload()
    payload["arguments"]["lr"] = value

    with pytest.raises(ValueError, match="valid unambiguous JSON"):
        write_training_config(path, payload)

    assert path.read_text(encoding="utf-8") == "preserve me"


def test_loads_legacy_single_model_flat_config_without_paths(tmp_path):
    legacy = single_model_arguments()
    legacy.pop("run_id")
    legacy.update(
        {
            "train_root": "C:/private/train",
            "save_dir": "C:/private/output",
            "cache_dir": "C:/private/cache",
            "amp": False,
            "train_rows": 80,
            "val_rows": 20,
        }
    )
    path = tmp_path / "legacy-single.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = load_training_config(path)

    assert loaded["schemaVersion"] == LEGACY_TRAINING_CONFIG_SCHEMA
    assert loaded["artifactType"] == TRAINING_CONFIG_ARTIFACT_TYPE
    assert loaded["runId"] is None
    assert loaded["workflow"] == "single-model"
    assert loaded["resolved"] == {
        "device": "cpu",
        "amp": False,
        "trainRows": 80,
        "validationRows": 20,
    }
    assert not {"train_root", "save_dir", "cache_dir"} & loaded["arguments"].keys()
    assert loaded["arguments"]["run_id"] is None
    assert "C:/private" not in json.dumps(loaded)


def test_loads_legacy_kfold_flat_config_and_derives_amp(tmp_path):
    legacy = kfold_arguments()
    legacy.pop("run_id")
    legacy.update(
        {
            "device": "cuda:0",
            "train_root": "D:/private/train",
            "save_dir": "D:/private/output",
            "cache_dir": "D:/private/cache",
            "train_rows": 100,
            "folds": [1, 3],
        }
    )
    path = tmp_path / "legacy-kfold.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")

    loaded = load_training_config(path)

    assert loaded["schemaVersion"] == LEGACY_TRAINING_CONFIG_SCHEMA
    assert loaded["runId"] is None
    assert loaded["workflow"] == "k-fold"
    assert loaded["resolved"] == {
        "device": "cuda:0",
        "amp": True,
        "trainRows": 100,
        "folds": [1, 3],
    }
    assert not {"train_root", "save_dir", "cache_dir"} & loaded["arguments"].keys()


def test_rejects_unknown_schema_and_unknown_argument(tmp_path):
    unknown_schema = make_single_payload()
    unknown_schema["schemaVersion"] = "training-config-v9"
    schema_path = tmp_path / "unknown-schema.json"
    schema_path.write_text(json.dumps(unknown_schema), encoding="utf-8")

    with pytest.raises(ValueError, match="Unsupported training config schema"):
        load_training_config(schema_path)

    arguments = single_model_arguments()
    arguments["future_option"] = 1
    with pytest.raises(ValueError, match="unknown keys: future_option"):
        make_single_payload(arguments)


def test_rejects_ambiguous_numeric_types_and_invalid_artifact_type(tmp_path):
    arguments = single_model_arguments()
    arguments["epochs"] = True
    with pytest.raises(ValueError, match="argument epochs must be an integer"):
        make_single_payload(arguments)

    payload = make_single_payload()
    payload["artifactType"] = "auxiliary-file"
    path = tmp_path / "wrong-type.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid artifactType"):
        load_training_config(path)


def test_rejects_wrong_workflow_conditional_fields(tmp_path):
    with pytest.raises(ValueError, match="requires validation_rows and forbids folds"):
        make_training_config_payload(
            run_id="single-run",
            workflow="single-model",
            arguments=single_model_arguments(),
            device="cpu",
            amp=False,
            train_rows=80,
            validation_rows=20,
            folds=[0],
        )

    with pytest.raises(ValueError, match="requires folds and forbids validation_rows"):
        make_training_config_payload(
            run_id="kfold-run",
            workflow="k-fold",
            arguments=kfold_arguments(),
            device="cpu",
            amp=False,
            train_rows=100,
            validation_rows=20,
            folds=[0, 1],
        )

    payload = make_single_payload()
    payload["resolved"] = {
        "device": "cpu",
        "amp": False,
        "trainRows": 80,
        "folds": [0],
    }
    path = tmp_path / "wrong-fields.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="Training config resolved"):
        load_training_config(path)


def test_rejects_inconsistent_resolved_device_and_amp():
    arguments = single_model_arguments()
    with pytest.raises(ValueError, match="resolved device does not match"):
        make_training_config_payload(
            run_id="single-run",
            workflow="single-model",
            arguments=arguments,
            device="cuda:0",
            amp=False,
            train_rows=80,
            validation_rows=20,
        )

    arguments["device"] = "cuda:0"
    with pytest.raises(ValueError, match="resolved amp does not match"):
        make_training_config_payload(
            run_id="single-run",
            workflow="single-model",
            arguments=arguments,
            device="cuda:0",
            amp=False,
            train_rows=80,
            validation_rows=20,
        )


def test_v1_loader_rejects_path_keys_and_absolute_identifier_values(tmp_path):
    with_path_key = make_single_payload()
    with_path_key["arguments"]["train_root"] = "C:/private/train"
    path_key_file = tmp_path / "path-key.json"
    path_key_file.write_text(json.dumps(with_path_key), encoding="utf-8")
    with pytest.raises(ValueError, match="must not contain path keys: train_root"):
        load_training_config(path_key_file)

    absolute_run_id = copy.deepcopy(make_single_payload())
    absolute_run_id["runId"] = "C:/private/run"
    absolute_run_id["arguments"]["run_id"] = "C:/private/run"
    run_id_file = tmp_path / "absolute-run-id.json"
    run_id_file.write_text(json.dumps(absolute_run_id), encoding="utf-8")
    with pytest.raises(ValueError, match="runId must be a path-free printable identifier"):
        load_training_config(run_id_file)


@pytest.mark.parametrize("run_id", ("private/alice/run", r"private\alice\run", "private\x1b[31m"))
def test_training_config_rejects_path_like_or_control_run_ids(run_id):
    payload = make_single_payload()
    payload["runId"] = run_id
    payload["arguments"]["run_id"] = run_id

    with pytest.raises(ValueError, match="path-free printable identifier"):
        make_training_config_payload(
            run_id=run_id,
            workflow="single-model",
            arguments=payload["arguments"],
            device="cpu",
            amp=False,
            train_rows=80,
            validation_rows=20,
        )


def test_current_training_parsers_match_v1_argument_contract(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["train"])
    single_arguments = vars(parse_single_model_args())
    single = make_training_config_payload(
        run_id="single-run",
        workflow="single-model",
        arguments=single_arguments,
        device=single_arguments["device"],
        amp=single_arguments["device"].startswith("cuda") and not single_arguments["no_amp"],
        train_rows=80,
        validation_rows=20,
    )

    monkeypatch.setattr(sys, "argv", ["train-kfold"])
    parsed_kfold_arguments = vars(parse_kfold_args())
    kfold = make_training_config_payload(
        run_id="kfold-run",
        workflow="k-fold",
        arguments=parsed_kfold_arguments,
        device=parsed_kfold_arguments["device"],
        amp=parsed_kfold_arguments["device"].startswith("cuda") and not parsed_kfold_arguments["no_amp"],
        train_rows=100,
        folds=list(range(parsed_kfold_arguments["n_splits"])),
    )

    assert set(single["arguments"]) == set(single_model_arguments())
    assert set(kfold["arguments"]) == set(kfold_arguments())
