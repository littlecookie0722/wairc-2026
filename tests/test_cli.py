import json
import sys

import pytest

from src import __version__
from src.cli import main


def test_cli_prints_help_and_version(capsys):
    main([])
    help_output = capsys.readouterr().out
    assert "wairc <command>" in help_output
    assert "demo" in help_output
    assert "validate" in help_output
    assert "benchmark" in help_output
    assert "artifact" in help_output
    assert "doctor" in help_output

    main(["--version"])
    assert capsys.readouterr().out.strip() == __version__


def test_cli_rejects_unknown_command():
    with pytest.raises(SystemExit, match="Unknown command"):
        main(["unknown"])


def test_cli_restores_process_arguments_after_dispatch(monkeypatch):
    original = ["pytest", "sentinel"]
    monkeypatch.setattr(sys, "argv", original)

    with pytest.raises(SystemExit) as exc_info:
        main(["validate", "--help"])

    assert exc_info.value.code == 0
    assert sys.argv is original


def test_cli_doctor_json_reports_runtime_contract(capsys):
    main(["doctor", "--json"])

    report = json.loads(capsys.readouterr().out)
    assert report["schemaVersion"] == "doctor-v1"
    assert report["status"] == "ok"
    assert set(report["checks"]) == {"python", "torch", "torchvision", "cuda", "package"}
    assert report["checks"]["package"]["version"] == __version__
    assert isinstance(report["checks"]["cuda"]["available"], bool)


def test_artifact_cli_human_output_lists_run_validation_errors(monkeypatch, capsys, tmp_path):
    from src import artifact_cli

    monkeypatch.setattr(
        artifact_cli,
        "validate_run_manifest",
        lambda _path: {
            "valid": False,
            "artifactType": "run-manifest",
            "schemaVersion": "run-manifest-v1",
            "fileName": "run-manifest.json",
            "details": {"errorCount": 2},
            "errors": ["checkpoint metadata mismatch", "artifact index digest mismatch"],
        },
    )

    with pytest.raises(SystemExit) as error:
        artifact_cli.main(["validate-run", str(tmp_path / "run-manifest.json")])

    assert error.value.code == 1
    output = capsys.readouterr().out
    assert "- error: checkpoint metadata mismatch" in output
    assert "- error: artifact index digest mismatch" in output
    assert tmp_path.name not in output
