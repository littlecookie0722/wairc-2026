"""Strict JSON parsing for versioned metadata and provenance files."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any


class StrictJsonError(ValueError):
    """Raised when one JSON document has ambiguous or non-standard syntax."""


class _DuplicateJsonKeyError(ValueError):
    pass


class _NonStandardJsonConstantError(ValueError):
    pass


class _NonFiniteJsonNumberError(ValueError):
    pass


def _unique_json_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    value: dict[str, Any] = {}
    for key, item in pairs:
        if key in value:
            raise _DuplicateJsonKeyError
        value[key] = item
    return value


def _reject_json_constant(_value: str) -> None:
    raise _NonStandardJsonConstantError


def _reject_non_finite_numbers(value: Any) -> None:
    if isinstance(value, float) and not math.isfinite(value):
        raise _NonFiniteJsonNumberError
    if isinstance(value, dict):
        for item in value.values():
            _reject_non_finite_numbers(item)
    elif isinstance(value, list):
        for item in value:
            _reject_non_finite_numbers(item)


def _require_string_object_keys(value: Any) -> None:
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError
            _require_string_object_keys(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _require_string_object_keys(item)


def loads_strict_json(text: str) -> Any:
    """Parse one RFC-compatible JSON document without duplicate object keys."""
    try:
        value = json.loads(
            text,
            object_pairs_hook=_unique_json_object,
            parse_constant=_reject_json_constant,
        )
        _reject_non_finite_numbers(value)
        return value
    except (RecursionError, ValueError) as error:
        raise StrictJsonError("JSON document is not valid unambiguous JSON") from error


def dumps_strict_json(
    value: Any,
    *,
    ensure_ascii: bool = True,
    indent: int | None = None,
    sort_keys: bool = False,
    separators: tuple[str, str] | None = None,
) -> str:
    """Serialize one value and verify that its JSON representation is unambiguous."""
    try:
        _require_string_object_keys(value)
        text = json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            sort_keys=sort_keys,
            separators=separators,
            allow_nan=False,
        )
        text.encode("utf-8")
        loads_strict_json(text)
    except (RecursionError, TypeError, UnicodeError, ValueError) as error:
        raise StrictJsonError("Value cannot be represented as valid unambiguous JSON") from error
    return text


def load_strict_json(path: Path) -> Any:
    """Read and strictly parse one UTF-8 JSON document."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except UnicodeError as error:
        raise StrictJsonError("JSON document is not valid UTF-8 JSON") from error
    return loads_strict_json(text)
