import json

import pytest

from src.json_utils import StrictJsonError, dumps_strict_json, load_strict_json, loads_strict_json


@pytest.mark.parametrize(
    "text",
    (
        '{"outer": [{"value": 1e400}]}',
        '{"outer": [{"value": -1e400}]}',
        '{"outer": [{"value": NaN}]}',
        '{"outer": [{"value": Infinity}]}',
        '{"outer": [{"value": -Infinity}]}',
        '{"outer": [{"value": 1, "value": 2}]}',
    ),
)
def test_strict_json_reader_rejects_ambiguous_or_non_finite_nested_values(text):
    with pytest.raises(StrictJsonError, match="not valid unambiguous JSON"):
        loads_strict_json(text)


def test_strict_json_reader_normalizes_parser_value_errors(monkeypatch):
    def fail_parser(*_args, **_kwargs):
        raise ValueError("private parser detail")

    monkeypatch.setattr("src.json_utils.json.loads", fail_parser)

    with pytest.raises(StrictJsonError, match="not valid unambiguous JSON") as error:
        loads_strict_json("{}")

    assert "private" not in str(error.value)


def test_strict_json_reader_does_not_echo_duplicate_key_names():
    private_key = r"C:\Users\alice\private-key"
    encoded_key = json.dumps(private_key)

    with pytest.raises(StrictJsonError, match="not valid unambiguous JSON") as error:
        loads_strict_json(f"{{{encoded_key}: 1, {encoded_key}: 2}}")

    assert private_key not in str(error.value)
    assert "private" not in str(error.value)


@pytest.mark.parametrize(
    "value",
    (
        {"nested": {1: "numeric-key"}},
        {"nested": {1: "numeric-key", "1": "string-key"}},
        {"nested": [float("nan")]},
        {"nested": [float("inf")]},
        {"nested": [float("-inf")]},
    ),
)
def test_strict_json_writer_rejects_lossy_or_non_finite_values(value):
    with pytest.raises(StrictJsonError, match="valid unambiguous JSON") as error:
        dumps_strict_json(value)

    assert "numeric-key" not in str(error.value)


def test_strict_json_writer_rejects_non_utf8_text_when_not_escaped():
    with pytest.raises(StrictJsonError, match="valid unambiguous JSON"):
        dumps_strict_json({"value": "\ud800"}, ensure_ascii=False)


def test_strict_json_file_loader_normalizes_invalid_utf8(tmp_path):
    path = tmp_path / "invalid.json"
    path.write_bytes(b'{"value":"\xff"}')

    with pytest.raises(StrictJsonError, match="not valid UTF-8 JSON"):
        load_strict_json(path)


def test_strict_json_writer_preserves_canonical_options():
    encoded = dumps_strict_json(
        {"second": [2], "first": 1},
        sort_keys=True,
        separators=(",", ":"),
    )

    assert encoded == '{"first":1,"second":[2]}'
    assert json.loads(encoded) == {"first": 1, "second": [2]}
