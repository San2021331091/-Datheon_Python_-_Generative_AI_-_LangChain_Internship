"""Strict JSON extraction and parsing for LLM outputs."""

from __future__ import annotations

import json
import re
from typing import Any

_CODE_FENCE_RE = re.compile(
    r"^\s*```(?:json)?\s*\r?\n(?P<body>[\s\S]*?)\r?\n```\s*$",
    re.IGNORECASE,
)


class JSONParseError(ValueError):
    """Raised when an LLM response is empty, malformed JSON, or non-JSON text."""

    def __init__(self, message: str, raw_content: str = "") -> None:
        super().__init__(message)
        self.message = message
        self.raw_content = raw_content


def parse_json_response(raw_content: str) -> dict[str, Any]:
    """Parse a raw model response into a JSON object.

    Unwraps a single outer markdown ```json code fence when models emit one in
    fallback mode, but rejects prose wrapped around JSON, malformed syntax, and
    non-object JSON roots (such as arrays or scalars).
    """
    if raw_content is None or not raw_content.strip():
        raise JSONParseError("Model returned an empty response instead of JSON.", raw_content or "")

    candidate = raw_content.strip()
    fence_match = _CODE_FENCE_RE.match(candidate)
    if fence_match:
        candidate = fence_match.group("body").strip()

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise JSONParseError(
            f"Malformed JSON returned by model at line {exc.lineno}, column {exc.colno}: {exc.msg}.",
            raw_content,
        ) from exc

    if not isinstance(parsed, dict):
        raise JSONParseError(
            f"Expected a top-level JSON object, got {type(parsed).__name__}.",
            raw_content,
        )

    return parsed
