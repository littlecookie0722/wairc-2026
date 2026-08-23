import csv
import hashlib
import json
import shutil
from pathlib import Path

import pytest

from src.benchmark import (
    render_benchmark_summary,
    run_benchmark,
    verify_benchmark_fixture,
    verify_benchmark_report,
    verify_benchmark_run,
    write_benchmark_summary,
)


FIXTURE = Path(__file__).parent / "fixtures" / "benchmark" / "synthetic_iq_v1.json"
ROBUSTNESS_FIXTURE = Path(__file__).parent / "fixtures" / "benchmark" / "synthetic_iq_robustness_v1.json"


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


def _resign_report(report, manifest):
    payload = json.dumps(
        {"manifest": manifest, "metrics": report["metrics"]},
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    report["deterministic_signature"] = hashlib.sha256(payload).hexdigest()


@pytest.fixture(scope="module")
def cpu_benchmark_run_template(tmp_path_factory):
    output = tmp_path_factory.mktemp("verified-benchmark-run") / "cpu-smoke"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    return output


def _copy_benchmark_run(source, destination):
    return Path(shutil.copytree(source, destination))


def test_synthetic_benchmark_writes_path_free_deterministic_report(tmp_path):
    first = run_benchmark(tmp_path / "first", seed=2026)
    second = run_benchmark(tmp_path / "second", seed=2026)

    first_manifest = json.loads((tmp_path / "first" / "benchmark-manifest.json").read_text(encoding="utf-8"))
    first_report = json.loads((tmp_path / "first" / "benchmark-report.json").read_text(encoding="utf-8"))
    second_report = json.loads((tmp_path / "second" / "benchmark-report.json").read_text(encoding="utf-8"))

    assert first_manifest["schemaVersion"] == "benchmark-manifest-v1"
    assert first_manifest["generator"]["version"] == "synthetic-iq-v1"
    assert first_manifest["data"]["class_mapping"] == list(range(9))
    assert first_manifest["data"]["missing_node_pattern"] == [0, 1, 2, None]
    assert first_report["schemaVersion"] == "benchmark-report-v1"
    assert first_report["status"] == "passed"
    assert first_report["profile"] == "cpu-smoke"
    assert first_report["metrics"] == second_report["metrics"]
    assert first_report["deterministic_signature"] == second_report["deterministic_signature"]
    assert first.deterministic_signature == second.deterministic_signature
    assert first_report["artifacts"] == ["demo/metrics.json", "demo/submission.txt"]
    _assert_secret_absent(first_manifest, str(tmp_path))
    _assert_secret_absent(first_report, str(tmp_path))
    assert (tmp_path / "first" / "demo" / "metrics.json").exists()
    assert (tmp_path / "first" / "demo" / "submission.txt").exists()


def test_redistributable_fixture_matches_cpu_smoke_manifest(tmp_path):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    result = run_benchmark(tmp_path / "fixture", profile="cpu-smoke", seed=fixture["seed"])
    manifest = json.loads((tmp_path / "fixture" / "benchmark-manifest.json").read_text(encoding="utf-8"))
    report = json.loads((tmp_path / "fixture" / "benchmark-report.json").read_text(encoding="utf-8"))

    assert fixture["schemaVersion"] == "benchmark-fixture-v1"
    assert fixture["redistribution"] == {
        "status": "repository-authored-parameters-only",
        "license": "MIT",
        "raw_iq_included": False,
        "model_weights_included": False,
        "private_labels_included": False,
        "external_recordings_included": False,
    }
    assert fixture["generator"] == manifest["generator"]
    assert fixture["profile"] == manifest["profile"]
    for section in ("data", "transform", "training"):
        assert fixture[section] == manifest[section]
    assert fixture["expected"]["report_schema"] == report["schemaVersion"]
    assert fixture["expected"]["deterministic_signature"] == report["deterministic_signature"]
    assert result.deterministic_signature == fixture["expected"]["deterministic_signature"]


def test_redistributable_fixture_matches_robustness_manifest(tmp_path):
    fixture = json.loads(ROBUSTNESS_FIXTURE.read_text(encoding="utf-8"))
    result = run_benchmark(tmp_path / "fixture", profile=fixture["profile"], seed=fixture["seed"])
    manifest = json.loads((tmp_path / "fixture" / "benchmark-manifest.json").read_text(encoding="utf-8"))
    report = json.loads((tmp_path / "fixture" / "benchmark-report.json").read_text(encoding="utf-8"))

    assert fixture["schemaVersion"] == "benchmark-fixture-v1"
    assert fixture["fixtureId"] == "synthetic-iq-v1-robustness-small"
    assert fixture["redistribution"] == {
        "status": "repository-authored-parameters-only",
        "license": "MIT",
        "raw_iq_included": False,
        "model_weights_included": False,
        "private_labels_included": False,
        "external_recordings_included": False,
    }
    assert fixture["generator"] == manifest["generator"]
    assert fixture["profile"] == manifest["profile"]
    for section in ("data", "transform", "training", "evaluation"):
        assert fixture[section] == manifest[section]
    assert fixture["expected"]["report_schema"] == report["schemaVersion"]
    assert fixture["expected"]["deterministic_signature"] == report["deterministic_signature"]
    assert result.deterministic_signature == fixture["expected"]["deterministic_signature"]


@pytest.mark.parametrize("fixture_path", [FIXTURE, ROBUSTNESS_FIXTURE])
def test_verify_benchmark_fixture_replays_manifest_and_signature(tmp_path, fixture_path):
    fixture = json.loads(fixture_path.read_text(encoding="utf-8"))

    result = verify_benchmark_fixture(fixture_path, tmp_path / fixture["profile"])

    assert result.profile == fixture["profile"]
    assert result.deterministic_signature == fixture["expected"]["deterministic_signature"]


def test_verify_benchmark_fixture_rejects_signature_mismatch_without_path_leak(tmp_path):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    fixture["expected"]["deterministic_signature"] = "0" * 64
    fixture_path = tmp_path / "invalid-fixture.json"
    fixture_path.write_text(json.dumps(fixture), encoding="utf-8")

    with pytest.raises(ValueError, match="deterministic_signature") as error:
        verify_benchmark_fixture(fixture_path, tmp_path / "output")

    assert str(tmp_path) not in str(error.value)


@pytest.mark.parametrize(
    "case",
    ("nested-duplicate", "nan", "infinity", "negative-infinity", "overflow"),
)
def test_verify_benchmark_fixture_rejects_ambiguous_json_before_running(
    tmp_path, monkeypatch, case
):
    fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
    if case == "nested-duplicate":
        text = json.dumps(fixture)
        text = text.replace(
            '"expected": {',
            '"expected": {"report_schema": "private-schema",',
            1,
        )
    elif case != "overflow":
        fixture["seed"] = {
            "nan": float("nan"),
            "infinity": float("inf"),
            "negative-infinity": float("-inf"),
        }[case]
        text = json.dumps(fixture)
    else:
        fixture["seed"] = None
        text = json.dumps(fixture).replace('"seed": null', '"seed": 1e400', 1)

    fixture_path = tmp_path / "invalid-fixture.json"
    fixture_path.write_text(text, encoding="utf-8")
    output_dir = tmp_path / "must-not-exist"
    called = False

    def unexpected_run(*_args, **_kwargs):
        nonlocal called
        called = True
        raise AssertionError("run_benchmark must not run for invalid fixture JSON")

    monkeypatch.setattr("src.benchmark.run_benchmark", unexpected_run)

    with pytest.raises(ValueError, match="not valid JSON") as error:
        verify_benchmark_fixture(fixture_path, output_dir)

    assert called is False
    assert not output_dir.exists()
    assert "private-schema" not in str(error.value)


def test_verify_benchmark_fixture_cli_redacts_strict_json_failure(
    tmp_path,
    monkeypatch,
    capsys,
):
    from src.benchmark import main

    fixture_path = tmp_path / "invalid-fixture.json"
    fixture_path.write_text('{"schemaVersion":"private","schemaVersion":"other"}', encoding="utf-8")
    output_dir = tmp_path / "must-not-exist"

    def unexpected_run(*_args, **_kwargs):
        raise AssertionError("run_benchmark must not run for invalid fixture JSON")

    monkeypatch.setattr("src.benchmark.run_benchmark", unexpected_run)

    with pytest.raises(SystemExit) as error:
        main(["verify-fixture", str(fixture_path), "--output-dir", str(output_dir)])

    captured = capsys.readouterr()
    output = captured.out + captured.err
    assert error.value.code == 1
    assert "Benchmark fixture verification failed" in output
    assert "Traceback" not in output
    assert "private" not in output
    assert str(tmp_path) not in output
    assert not output_dir.exists()


def test_synthetic_benchmark_cli_accepts_profile_and_output_dir(tmp_path, capsys):
    from src.benchmark import main

    main(["run", "--profile", "cpu-smoke", "--output-dir", str(tmp_path / "cli")])

    output = capsys.readouterr().out
    assert "Synthetic benchmark passed" in output
    assert (tmp_path / "cli" / "benchmark-report.json").exists()

    from src.cli import main as cli_main

    cli_main(
        [
            "benchmark",
            "summarize",
            str(tmp_path / "cli" / "benchmark-report.json"),
            "--output",
            str(tmp_path / "cli" / "summary.md"),
        ]
    )
    assert "Benchmark summary:" in capsys.readouterr().out
    assert (tmp_path / "cli" / "summary.md").exists()


def test_synthetic_benchmark_cli_verifies_redistributable_fixture(tmp_path, capsys):
    from src.benchmark import main

    main(["verify-fixture", str(FIXTURE), "--output-dir", str(tmp_path / "fixture")])

    output = capsys.readouterr().out
    assert "Benchmark fixture verified" in output
    assert "Deterministic signature:" in output
    assert (tmp_path / "fixture" / "benchmark-report.json").exists()


def test_robustness_small_reports_each_controlled_condition(tmp_path):
    result = run_benchmark(tmp_path / "robustness", profile="robustness-small", seed=2026)

    manifest = json.loads(
        (tmp_path / "robustness" / "benchmark-manifest.json").read_text(encoding="utf-8")
    )
    report = json.loads(
        (tmp_path / "robustness" / "benchmark-report.json").read_text(encoding="utf-8")
    )
    conditions = report["metrics"]["conditions"]

    assert result.profile == "robustness-small"
    expected_names = [
        "baseline",
        "all-nodes-present",
        "high-noise",
        "node0-missing",
        "node1-missing",
        "node2-missing",
        "frequency-offset",
        "timing-offset",
        "low-gain",
        "combined-stress",
    ]
    assert [condition["name"] for condition in manifest["evaluation"]["conditions"]] == expected_names
    manifest_by_name = {condition["name"]: condition for condition in manifest["evaluation"]["conditions"]}
    assert manifest_by_name["all-nodes-present"]["missing_node_pattern"] == [None]
    assert manifest_by_name["node0-missing"]["missing_node_pattern"] == [0]
    assert manifest_by_name["node1-missing"]["missing_node_pattern"] == [1]
    assert manifest_by_name["node2-missing"]["missing_node_pattern"] == [2]
    assert manifest_by_name["frequency-offset"]["frequency_offset_hz"] == 180.0
    assert manifest_by_name["timing-offset"]["timing_offset_samples"] == 32
    assert manifest_by_name["low-gain"]["signal_gain"] == 0.5
    assert manifest_by_name["combined-stress"]["noise_std"] == 0.20
    assert manifest_by_name["combined-stress"]["frequency_offset_hz"] == 180.0
    assert manifest_by_name["combined-stress"]["timing_offset_samples"] == 32
    assert manifest_by_name["combined-stress"]["signal_gain"] == 0.5
    assert [condition["name"] for condition in conditions] == expected_names
    assert all(0.0 <= condition["metrics"]["exact_match_accuracy"] <= 1.0 for condition in conditions)
    assert all(len(condition["metrics"]["per_class_recall"]) == 9 for condition in conditions)
    assert all(
        (tmp_path / "robustness" / condition["artifacts"][0]).exists()
        and (tmp_path / "robustness" / condition["artifacts"][1]).exists()
        for condition in conditions
    )
    with (tmp_path / "robustness" / "conditions" / "all-nodes-present" / "data" / "test" / "index.csv").open(
        newline="", encoding="utf-8"
    ) as index_file:
        all_nodes_rows = list(csv.DictReader(index_file))
    assert all(
        int(row[f"has_node{node}"]) == 1 and float(row[f"sample_rate_node{node}"]) == 4096.0
        for row in all_nodes_rows
        for node in range(3)
    )
    _assert_secret_absent(manifest, str(tmp_path))
    _assert_secret_absent(report, str(tmp_path))
    verification = verify_benchmark_run(tmp_path / "robustness")
    assert verification["valid"] is True
    assert verification["details"]["conditionCount"] == len(expected_names)


def test_benchmark_summary_renders_cpu_and_robustness_reports(tmp_path):
    cpu_output = tmp_path / "cpu"
    robust_output = tmp_path / "robust"
    run_benchmark(cpu_output, profile="cpu-smoke", seed=2026)
    run_benchmark(robust_output, profile="robustness-small", seed=2026)

    cpu_summary = write_benchmark_summary(cpu_output / "benchmark-report.json")
    robust_summary = write_benchmark_summary(
        robust_output / "benchmark-report.json", tmp_path / "robust-summary.md"
    )
    cpu_text = cpu_summary.read_text(encoding="utf-8")
    robust_text = robust_summary.read_text(encoding="utf-8")

    assert "# Synthetic benchmark summary" in cpu_text
    assert "| `cpu-smoke` |" in cpu_text
    assert "Synthetic-only: `true`" in cpu_text
    assert "| `baseline` |" in robust_text
    assert "| `high-noise` |" in robust_text
    assert "| `node0-missing` |" in robust_text
    assert "| `frequency-offset` |" in robust_text
    assert "| `timing-offset` |" in robust_text
    assert "| `low-gain` |" in robust_text
    assert "| `combined-stress` |" in robust_text
    assert str(tmp_path) not in cpu_text
    assert str(tmp_path) not in robust_text


def test_verify_benchmark_report_checks_manifest_and_signature_without_paths(tmp_path):
    output = tmp_path / "verified"
    run_benchmark(output, profile="cpu-smoke", seed=2026)

    result = verify_benchmark_report(output / "benchmark-report.json")

    assert result == {
        "valid": True,
        "artifactType": "benchmark-report",
        "schemaVersion": "benchmark-report-v1",
        "fileName": "benchmark-report.json",
        "details": {
            "profile": "cpu-smoke",
            "seed": 2026,
            "status": "passed",
            "deterministicSignature": "d401aacd6630ecaaffdb3108c5c21674f9b139c80271c2d3491e45560c4519de",
            "manifestFileName": "benchmark-manifest.json",
            "artifactCount": 2,
            "conditionCount": 1,
        },
    }
    _assert_secret_absent(result, str(tmp_path))


def test_verify_benchmark_report_rejects_tampering_and_unsafe_paths_without_leaks(tmp_path):
    output = tmp_path / "invalid"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    report_path = output / "benchmark-report.json"
    manifest_path = output / "benchmark-manifest.json"
    original_report = json.loads(report_path.read_text(encoding="utf-8"))
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def check_invalid(report, manifest, message):
        report_path.write_text(json.dumps(report), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = verify_benchmark_report(report_path)
        assert result["valid"] is False
        assert message in result["error"]
        _assert_secret_absent(result, str(tmp_path))

    changed_metrics = json.loads(json.dumps(original_report))
    changed_metrics["metrics"]["exact_match_accuracy"] = 0.0
    check_invalid(changed_metrics, original_manifest, "deterministic_signature does not match")

    changed_manifest = json.loads(json.dumps(original_manifest))
    changed_manifest["seed"] = 7
    check_invalid(original_report, changed_manifest, "manifest seed does not match")

    mutations = [
        ("deterministic_signature", "not-a-sha256", "SHA-256 hex digest"),
        ("status", "failed", "status must be 'passed'"),
        ("profile", "private-profile", "profile is not supported"),
        ("runtime_seconds", -1, "runtime_seconds must be non-negative"),
        ("runtime_seconds", 10**1000, "runtime_seconds' must be finite"),
        ("manifest", "/home/alice/private/manifest.json", "relative path"),
        ("manifest", "private/benchmark-manifest.json", "original sibling"),
        ("manifest", "./benchmark-manifest.json", "original sibling"),
        ("manifest", "benchmark-manifest.json/", "original sibling"),
        ("artifacts", [r"C:\Users\alice\private.bin"], "relative path"),
        ("artifacts", ["../private.bin"], "relative path"),
        ("artifacts", [7], "relative path"),
        ("artifacts", ["demo/metrics.json", "demo\\metrics.json"], "canonical POSIX paths"),
        ("artifacts", ["demo/metrics.json/", "demo/submission.txt"], "canonical POSIX paths"),
        ("artifacts", ["demo/./metrics.json", "demo/submission.txt"], "canonical POSIX paths"),
        ("artifacts", ["demo/`private`.json"], "relative path"),
    ]
    for field, value, message in mutations:
        changed = json.loads(json.dumps(original_report))
        changed[field] = value
        check_invalid(changed, original_manifest, message)

    changed = json.loads(json.dumps(original_report))
    changed["privatePath"] = "/home/alice/private"
    check_invalid(changed, original_manifest, "does not match the supported schema")

    changed = json.loads(json.dumps(original_report))
    changed["metrics"]["privatePath"] = "/home/alice/private"
    _resign_report(changed, original_manifest)
    check_invalid(changed, original_manifest, "metrics do not match the supported schema")


def test_verify_benchmark_report_requires_profile_artifacts(tmp_path):
    cpu_output = tmp_path / "cpu"
    run_benchmark(cpu_output, profile="cpu-smoke", seed=2026)
    cpu_report_path = cpu_output / "benchmark-report.json"
    cpu_report = json.loads(cpu_report_path.read_text(encoding="utf-8"))
    cpu_report["artifacts"] = ["totally/unrelated.txt", "totally/else.txt"]
    cpu_report_path.write_text(json.dumps(cpu_report), encoding="utf-8")

    cpu_result = verify_benchmark_report(cpu_report_path)

    assert cpu_result["valid"] is False
    assert "artifacts do not match the cpu-smoke profile" in cpu_result["error"]

    robust_output = tmp_path / "robustness"
    run_benchmark(robust_output, profile="robustness-small", seed=2026)
    robust_report_path = robust_output / "benchmark-report.json"
    robust_report = json.loads(robust_report_path.read_text(encoding="utf-8"))
    robust_report["metrics"]["conditions"][0]["artifacts"] = [
        "conditions/baseline/unrelated.json",
        "conditions/baseline/submission.txt",
    ]
    robust_report["artifacts"][0] = "conditions/baseline/unrelated.json"
    _resign_report(
        robust_report,
        json.loads((robust_output / "benchmark-manifest.json").read_text(encoding="utf-8")),
    )
    robust_report_path.write_text(json.dumps(robust_report), encoding="utf-8")

    robust_result = verify_benchmark_report(robust_report_path)

    assert robust_result["valid"] is False
    assert "condition artifacts do not match the benchmark profile" in robust_result["error"]


def test_verify_benchmark_report_accepts_supported_historical_condition_contracts(tmp_path):
    output = tmp_path / "historical"
    run_benchmark(output, profile="robustness-small", seed=2026)
    report_path = output / "benchmark-report.json"
    manifest_path = output / "benchmark-manifest.json"
    original_report = json.loads(report_path.read_text(encoding="utf-8"))
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    reports_by_name = {
        condition["name"]: condition for condition in original_report["metrics"]["conditions"]
    }
    manifests_by_name = {
        condition["name"]: condition for condition in original_manifest["evaluation"]["conditions"]
    }
    historical_sequences = [
        (
            "v0.4",
            ["baseline", "high-noise", "node0-missing"],
            True,
            "c3cfa438bb92a6b94caa0e91e892886997ee1ee0b685806febafebebd845a39c",
        ),
        (
            "v0.5",
            [
                "baseline",
                "high-noise",
                "node0-missing",
                "frequency-offset",
                "timing-offset",
                "low-gain",
            ],
            False,
            "265f6951ade54649553e89a08f6c993853d5e8dbd37da21d11fdce975adec586",
        ),
        (
            "v0.7",
            [
                "baseline",
                "high-noise",
                "node0-missing",
                "frequency-offset",
                "timing-offset",
                "low-gain",
                "combined-stress",
            ],
            False,
            "074049d5bf1c693a0a1bbf8b076be0153771ff2d9342c27f964b81fd46d49435",
        ),
        (
            "v0.9",
            [
                "baseline",
                "high-noise",
                "node0-missing",
                "node1-missing",
                "node2-missing",
                "frequency-offset",
                "timing-offset",
                "low-gain",
                "combined-stress",
            ],
            False,
            "8a52835e956b876a04735c4dd5e0e5ac9fdebeabca9dfe3584db47d5a0dd3adf",
        ),
        (
            "v0.11",
            [
                "baseline",
                "all-nodes-present",
                "high-noise",
                "node0-missing",
                "node1-missing",
                "node2-missing",
                "frequency-offset",
                "timing-offset",
                "low-gain",
                "combined-stress",
            ],
            False,
            "aaca2c54b09475a40f888f0a3ef6ac3f50c60e0a4ee07ab303f8690b34be9559",
        ),
    ]

    for version, names, legacy_condition_fields, expected_signature in historical_sequences:
        report = json.loads(json.dumps(original_report))
        report_conditions = [json.loads(json.dumps(reports_by_name[name])) for name in names]
        report["metrics"]["conditions"] = report_conditions
        report["artifacts"] = [
            artifact for condition in report_conditions for artifact in condition["artifacts"]
        ]
        manifest = json.loads(json.dumps(original_manifest))
        manifest_conditions = [json.loads(json.dumps(manifests_by_name[name])) for name in names]
        if legacy_condition_fields:
            for condition in manifest_conditions:
                for field in ("frequency_offset_hz", "timing_offset_samples", "signal_gain"):
                    del condition[field]
        manifest["evaluation"]["conditions"] = manifest_conditions
        _resign_report(report, manifest)
        assert report["deterministic_signature"] == expected_signature, version
        report_path.write_text(json.dumps(report), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        result = verify_benchmark_report(report_path)

        assert result["valid"] is True
        assert result["details"]["conditionCount"] == len(names)
        assert result["details"]["artifactCount"] == len(names) * 2


def test_verify_benchmark_report_accepts_legacy_cpu_condition_manifest(tmp_path):
    output = tmp_path / "legacy-cpu"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    report_path = output / "benchmark-report.json"
    manifest_path = output / "benchmark-manifest.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    condition = manifest["evaluation"]["conditions"][0]
    for field in ("frequency_offset_hz", "timing_offset_samples", "signal_gain"):
        del condition[field]
    _resign_report(report, manifest)
    assert report["deterministic_signature"] == (
        "3580e1aa11909e171845622159978d1d797d5e7c69c947116ec3ebccb97d37cf"
    )
    report_path.write_text(json.dumps(report), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = verify_benchmark_report(report_path)

    assert result["valid"] is True


def test_verify_benchmark_report_rejects_resigned_malformed_manifest(tmp_path):
    output = tmp_path / "manifest-schema"
    run_benchmark(output, profile="cpu-smoke", seed=1)
    report_path = output / "benchmark-report.json"
    manifest_path = output / "benchmark-manifest.json"
    original_report = json.loads(report_path.read_text(encoding="utf-8"))
    original_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    def check_invalid(manifest, message):
        report = json.loads(json.dumps(original_report))
        _resign_report(report, manifest)
        report_path.write_text(json.dumps(report), encoding="utf-8")
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        result = verify_benchmark_report(report_path)
        assert result["valid"] is False
        assert message in result["error"]

    bool_seed = json.loads(json.dumps(original_manifest))
    bool_seed["seed"] = True
    check_invalid(bool_seed, "manifest seed must be an integer")

    missing_generator_version = json.loads(json.dumps(original_manifest))
    del missing_generator_version["generator"]["version"]
    check_invalid(missing_generator_version, "does not match the supported profile schema")

    boolean_evaluation_flag = json.loads(json.dumps(original_manifest))
    boolean_evaluation_flag["evaluation"]["synthetic_only"] = 1
    check_invalid(boolean_evaluation_flag, "evaluation does not match the supported schema")


def test_verify_benchmark_report_requires_regular_report_and_manifest_files(tmp_path):
    report_directory = tmp_path / "report-directory"
    report_directory.mkdir()

    report_result = verify_benchmark_report(report_directory)

    assert report_result["valid"] is False
    assert report_result["error"] == "Referenced benchmark report must be a regular file"

    output = tmp_path / "manifest-directory"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    manifest_path = output / "benchmark-manifest.json"
    manifest_path.unlink()
    manifest_path.mkdir()

    manifest_result = verify_benchmark_report(output / "benchmark-report.json")

    assert manifest_result["valid"] is False
    assert manifest_result["error"] == "Referenced benchmark manifest must be a regular file"


def test_verify_benchmark_report_normalizes_invalid_utf8_error(tmp_path):
    report_path = tmp_path / "benchmark-report.json"
    report_path.write_bytes(b"\xff")

    result = verify_benchmark_report(report_path)

    assert result["valid"] is False
    assert result["error"] == "Referenced benchmark report is not valid JSON"
    _assert_secret_absent(result, str(tmp_path))


def test_verify_benchmark_report_normalizes_json_recursion_error(tmp_path, monkeypatch):
    report_path = tmp_path / "benchmark-report.json"
    report_path.write_text("{}", encoding="utf-8")

    def raise_recursion_error(_value, **_kwargs):
        raise RecursionError("private parser detail")

    monkeypatch.setattr("src.json_utils.json.loads", raise_recursion_error)

    result = verify_benchmark_report(report_path)

    assert result["valid"] is False
    assert result["error"] == "Referenced benchmark report is not valid JSON"
    assert "private" not in result["error"]


@pytest.mark.parametrize("location", ("report", "manifest"))
@pytest.mark.parametrize(
    "value",
    (
        pytest.param(float("nan"), id="nan"),
        pytest.param(float("inf"), id="infinity"),
        pytest.param(float("-inf"), id="negative-infinity"),
    ),
)
def test_verify_benchmark_report_rejects_nonstandard_json_constants(
    tmp_path, cpu_benchmark_run_template, location, value
):
    output = _copy_benchmark_run(
        cpu_benchmark_run_template,
        tmp_path / f"{location}-nonstandard-number",
    )
    report_path = output / "benchmark-report.json"
    if location == "report":
        path = report_path
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["runtime_seconds"] = value
    else:
        path = output / "benchmark-manifest.json"
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["data"]["sample_rate_hz"] = value
    path.write_text(json.dumps(payload), encoding="utf-8")

    result = verify_benchmark_report(report_path)

    assert result["valid"] is False
    assert result["error"] == f"Referenced benchmark {location} is not valid JSON"


@pytest.mark.parametrize("location", ("report-top", "report-nested", "manifest-nested"))
def test_verify_benchmark_report_rejects_duplicate_json_keys(tmp_path, location):
    output = tmp_path / location
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    report_path = output / "benchmark-report.json"
    manifest_path = output / "benchmark-manifest.json"

    if location == "report-top":
        text = report_path.read_text(encoding="utf-8")
        report_path.write_text('{"status":"failed",' + text.lstrip()[1:], encoding="utf-8")
    elif location == "report-nested":
        text = report_path.read_text(encoding="utf-8")
        report_path.write_text(
            text.replace('"metrics": {', '"metrics": {"threshold": 0.1,', 1),
            encoding="utf-8",
        )
    else:
        text = manifest_path.read_text(encoding="utf-8")
        manifest_path.write_text(
            text.replace('"generator": {', '"generator": {"name": "private",', 1),
            encoding="utf-8",
        )

    result = verify_benchmark_report(report_path)

    assert result["valid"] is False
    expected_kind = "manifest" if location == "manifest-nested" else "report"
    assert result["error"] == f"Referenced benchmark {expected_kind} is not valid JSON"
    assert "private" not in result["error"]


def test_verify_benchmark_report_normalizes_path_resolution_errors(tmp_path, monkeypatch):
    output = tmp_path / "resolve-error"
    run_benchmark(output, profile="cpu-smoke", seed=2026)

    def raise_runtime_error(_path):
        raise RuntimeError("private symlink detail")

    monkeypatch.setattr(Path, "resolve", raise_runtime_error)

    result = verify_benchmark_report(output / "benchmark-report.json")

    assert result["valid"] is False
    assert result["error"] == "Report manifest path could not be resolved"
    assert "private" not in result["error"]


def test_verify_report_output_redacts_cross_platform_paths_and_control_characters(capsys):
    from src.benchmark import main

    windows_path = r"C:\Users\alice\private\benchmark-report.json"
    windows_result = verify_benchmark_report(Path(windows_path))

    assert windows_result["fileName"] == "benchmark-report.json"
    assert "alice" not in json.dumps(windows_result)

    with pytest.raises(SystemExit) as windows_error:
        main(["verify-report", windows_path])
    assert windows_error.value.code == 1
    human_output = capsys.readouterr().out
    assert "benchmark-report.json" in human_output
    assert "alice" not in human_output

    control_path = "private\nreport.json"
    with pytest.raises(SystemExit) as control_error:
        main(["verify-report", control_path, "--json"])
    assert control_error.value.code == 1
    json_output = capsys.readouterr().out
    result = json.loads(json_output)
    assert result["fileName"] == "invalid"
    assert "private" not in json_output


@pytest.mark.parametrize("report_path", [Path("C:/"), Path(r"\\private-server\private-share")])
def test_verify_report_redacts_drive_and_share_roots(report_path, monkeypatch):
    def raise_fixed_error(_path):
        raise ValueError("Report could not be loaded")

    monkeypatch.setattr("src.benchmark._load_verified_benchmark_report", raise_fixed_error)

    result = verify_benchmark_report(report_path)

    assert result["fileName"] == "invalid"
    _assert_secret_absent(result, "C:")
    _assert_secret_absent(result, "private-server")
    _assert_secret_absent(result, "private-share")


def test_summary_refuses_tampered_report_before_writing(tmp_path):
    output = tmp_path / "tampered"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    report_path = output / "benchmark-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["metrics"]["macro_f1"] = 0.0
    report_path.write_text(json.dumps(report), encoding="utf-8")
    summary_path = output / "summary.md"

    with pytest.raises(ValueError, match="deterministic_signature does not match"):
        write_benchmark_summary(report_path, summary_path)

    assert not summary_path.exists()


def test_verify_and_summary_refuse_report_without_original_manifest(tmp_path, capsys):
    from src.benchmark import main

    output = tmp_path / "report-only"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    report_path = output / "benchmark-report.json"
    (output / "benchmark-manifest.json").unlink()
    summary_path = output / "summary.md"

    result = verify_benchmark_report(report_path)
    assert result["valid"] is False
    assert result["error"] == "Referenced benchmark manifest was not found"

    with pytest.raises(SystemExit) as verify_error:
        main(["verify-report", str(report_path)])
    assert verify_error.value.code == 1
    assert "Referenced benchmark manifest was not found" in capsys.readouterr().out

    with pytest.raises(SystemExit) as summary_error:
        main(["summarize", str(report_path), "--output", str(summary_path)])
    assert summary_error.value.code == 1
    assert "Referenced benchmark manifest was not found" in capsys.readouterr().out
    assert not summary_path.exists()


def test_verify_report_cli_supports_json_and_redacts_invalid_paths(tmp_path, capsys):
    from src.benchmark import main

    output = tmp_path / "cli-verify"
    run_benchmark(output, profile="cpu-smoke", seed=2026)
    report_path = output / "benchmark-report.json"

    main(["verify-report", str(report_path), "--json"])
    result = json.loads(capsys.readouterr().out)
    assert result["valid"] is True
    assert result["details"]["profile"] == "cpu-smoke"
    _assert_secret_absent(result, str(tmp_path))

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["manifest"] = "/home/alice/private/manifest.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["verify-report", str(report_path)])

    assert error.value.code == 1
    output_text = capsys.readouterr().out
    assert "INVALID: benchmark-report" in output_text
    assert "relative path" in output_text
    assert "/home/alice" not in output_text
    assert tmp_path.name not in output_text


def test_render_benchmark_summary_rejects_unverified_status_and_signature():
    report = {
        "schemaVersion": "benchmark-report-v1",
        "profile": "cpu-smoke",
        "seed": 2026,
        "status": "passed",
        "metrics": {
            "exact_match_accuracy": 0.5,
            "macro_f1": 0.5,
            "per_class_recall": [0.5] * 9,
            "threshold": 0.5,
            "train_samples": 18,
            "test_samples": 1,
        },
        "deterministic_signature": "not-a-sha256",
        "runtime_seconds": 1.0,
        "manifest": "/home/alice/private/manifest.json",
        "artifacts": ["demo/metrics.json"],
    }

    with pytest.raises(ValueError, match="SHA-256 hex digest"):
        render_benchmark_summary(report)


def test_verify_benchmark_run_accepts_complete_cpu_run(cpu_benchmark_run_template):
    result = verify_benchmark_run(cpu_benchmark_run_template)

    assert result["valid"] is True
    assert result["artifactType"] == "benchmark-run"
    assert result["schemaVersion"] == "benchmark-report-v1"
    assert result["details"]["profile"] == "cpu-smoke"
    assert result["details"]["artifactCount"] == 2
    assert result["details"]["conditionCount"] == 1
    _assert_secret_absent(result, str(cpu_benchmark_run_template.parent))


def test_verify_benchmark_run_accepts_relocated_run_with_stale_absolute_metadata(
    tmp_path, cpu_benchmark_run_template
):
    original = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / "before-move")
    metrics_path = original / "demo" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    old_demo_dir = (original / "demo").resolve()
    metrics.update(
        {
            "output_dir": str(old_demo_dir),
            "submission_path": str(old_demo_dir / "submission.txt"),
            "model_path": str(old_demo_dir / "model.joblib"),
            "metrics_path": str(old_demo_dir / "metrics.json"),
        }
    )
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")
    relocated = original.rename(tmp_path / "after-move")

    assert not old_demo_dir.exists()
    result = verify_benchmark_run(relocated)

    assert result["valid"] is True
    assert result["details"]["profile"] == "cpu-smoke"


def test_verify_benchmark_run_does_not_require_model_or_generated_data(
    tmp_path, cpu_benchmark_run_template
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / "without-optional-artifacts")
    (run_dir / "demo" / "model.joblib").unlink()
    shutil.rmtree(run_dir / "demo" / "data")

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is True


def test_verify_benchmark_run_rejects_tampered_metrics_artifact(
    tmp_path, cpu_benchmark_run_template
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / "tampered-metrics")
    metrics_path = run_dir / "demo" / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    metrics["macro_f1"] = 0.0 if metrics["macro_f1"] != 0.0 else 1.0
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is False
    assert result["error"] == "Benchmark metrics artifact does not match the report"


def test_verify_benchmark_run_recomputes_submission_metrics_after_resigning_report(
    tmp_path, cpu_benchmark_run_template
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / "resigned-metrics")
    report_path = run_dir / "benchmark-report.json"
    manifest_path = run_dir / "benchmark-manifest.json"
    metrics_path = run_dir / "demo" / "metrics.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    changed_accuracy = 0.0 if report["metrics"]["exact_match_accuracy"] != 0.0 else 1.0
    report["metrics"]["exact_match_accuracy"] = changed_accuracy
    metrics["exact_match_accuracy"] = changed_accuracy
    _resign_report(report, manifest)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is False
    assert result["error"] == "Benchmark submission artifact metrics do not match the report"


@pytest.mark.parametrize(
    ("replacement", "expected_error"),
    [
        ("not-a-submission-row", "Benchmark submission artifact is invalid"),
        (
            "0: [0, 0, 0, 0, 0, 0, 0, 0, 0]",
            "Benchmark submission artifact violates the synthetic label-count rule",
        ),
        (
            "0: [1, 1, 1, 0, 0, 0, 0, 0, 0]",
            "Benchmark submission artifact violates the synthetic label-count rule",
        ),
    ],
    ids=("format", "no-active-label", "three-active-labels"),
)
def test_verify_benchmark_run_rejects_invalid_submission_rows(
    tmp_path, cpu_benchmark_run_template, replacement, expected_error
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / "invalid-submission")
    submission_path = run_dir / "demo" / "submission.txt"
    lines = submission_path.read_text(encoding="utf-8").splitlines()
    lines[0] = replacement
    submission_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is False
    assert result["error"] == expected_error


@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        ("missing", "Referenced benchmark metrics artifact was not found"),
        ("directory", "Referenced benchmark metrics artifact must be a regular file"),
        ("duplicate-json", "Referenced benchmark metrics artifact is not valid JSON"),
        ("nan-json", "Referenced benchmark metrics artifact is not valid JSON"),
        ("infinity-json", "Referenced benchmark metrics artifact is not valid JSON"),
    ],
)
def test_verify_benchmark_run_rejects_unusable_metrics_files(
    tmp_path, cpu_benchmark_run_template, case, expected_error
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / f"metrics-{case}")
    metrics_path = run_dir / "demo" / "metrics.json"
    if case == "missing":
        metrics_path.unlink()
    elif case == "directory":
        metrics_path.unlink()
        metrics_path.mkdir()
    elif case == "duplicate-json":
        text = metrics_path.read_text(encoding="utf-8")
        metrics_path.write_text('{"train_samples": 0,' + text.lstrip()[1:], encoding="utf-8")
    else:
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        metrics["threshold"] = float("nan") if case == "nan-json" else float("inf")
        metrics_path.write_text(json.dumps(metrics), encoding="utf-8")

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is False
    assert result["error"] == expected_error


@pytest.mark.parametrize(
    ("case", "expected_error"),
    [
        ("missing", "Benchmark submission artifact was not found"),
        ("directory", "Benchmark submission artifact must be a regular file"),
    ],
)
def test_verify_benchmark_run_rejects_unusable_submission_files(
    tmp_path, cpu_benchmark_run_template, case, expected_error
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / f"submission-{case}")
    submission_path = run_dir / "demo" / "submission.txt"
    submission_path.unlink()
    if case == "directory":
        submission_path.mkdir()

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is False
    assert result["error"] == expected_error


def test_verify_benchmark_run_rejects_artifact_symlink_outside_run(
    tmp_path, cpu_benchmark_run_template
):
    run_dir = _copy_benchmark_run(cpu_benchmark_run_template, tmp_path / "symlink-run")
    metrics_path = run_dir / "demo" / "metrics.json"
    outside_path = tmp_path / "outside-metrics.json"
    metrics_path.replace(outside_path)
    try:
        metrics_path.symlink_to(outside_path.resolve())
    except OSError as error:
        pytest.skip(f"File symlinks are not available: {error}")

    result = verify_benchmark_run(run_dir)

    assert result["valid"] is False
    assert result["error"] == "Benchmark metrics artifact must stay inside the run directory"


def test_verify_benchmark_run_redacts_run_directory_resolution_errors(monkeypatch):
    def raise_private_error(_path):
        raise OSError(r"C:\Users\alice\private-run")

    monkeypatch.setattr(Path, "resolve", raise_private_error)

    result = verify_benchmark_run(Path("private-run"))

    assert result["valid"] is False
    assert result["error"] == "Benchmark run directory could not be resolved"
    assert "alice" not in json.dumps(result)


def test_verify_run_cli_emits_json_and_redacts_failed_paths(
    tmp_path, capsys, cpu_benchmark_run_template
):
    from src.cli import main as cli_main

    cli_main(["benchmark", "verify-run", str(cpu_benchmark_run_template), "--json"])
    valid_result = json.loads(capsys.readouterr().out)
    assert valid_result["valid"] is True
    assert valid_result["details"]["profile"] == "cpu-smoke"
    _assert_secret_absent(valid_result, str(cpu_benchmark_run_template.parent))

    invalid_dir = _copy_benchmark_run(
        cpu_benchmark_run_template,
        tmp_path / "private-customer-run",
    )
    report_path = invalid_dir / "benchmark-report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["manifest"] = "/home/alice/private/benchmark-manifest.json"
    report_path.write_text(json.dumps(report), encoding="utf-8")

    with pytest.raises(SystemExit) as error:
        cli_main(["benchmark", "verify-run", str(invalid_dir), "--json"])

    assert error.value.code == 1
    invalid_output = capsys.readouterr().out
    invalid_result = json.loads(invalid_output)
    assert invalid_result["valid"] is False
    assert "relative path" in invalid_result["error"]
    assert "alice" not in invalid_output
    assert "private-customer-run" not in invalid_output
    assert tmp_path.name not in invalid_output
