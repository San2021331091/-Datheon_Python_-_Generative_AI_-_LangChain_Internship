"""Pydantic schema validation, error formatting, and strict JSON Schema conversion."""

from __future__ import annotations

import copy
from typing import Any, TypeVar

from pydantic import BaseModel, ValidationError

T = TypeVar("T", bound=BaseModel)

# Keywords unsupported by strict provider JSON Schema grammar compilers.
_UNSUPPORTED_STRICT_KEYWORDS = frozenset(
    {
        "default",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
        "pattern",
        "format",
    }
)


class SchemaValidationError(ValueError):
    """Raised when parsed JSON fails Pydantic schema validation."""

    def __init__(
        self,
        errors: list[str],
        raw_errors: list[dict[str, Any]] | None = None,
    ) -> None:
        self.errors = errors
        self.raw_errors = raw_errors or []
        summary = "; ".join(errors) if errors else "Schema validation failed."
        super().__init__(summary)


def format_validation_errors(exc: ValidationError) -> list[str]:
    """Format Pydantic ValidationError entries into concise, actionable messages."""
    formatted: list[str] = []
    for err in exc.errors():
        loc_parts = []
        for part in err.get("loc", ()):
            if isinstance(part, int):
                if loc_parts:
                    loc_parts[-1] = f"{loc_parts[-1]}[{part}]"
                else:
                    loc_parts.append(f"[{part}]")
            else:
                loc_parts.append(str(part))
        field_path = ".".join(loc_parts) if loc_parts else "root"
        msg = err.get("msg", "Invalid value")
        formatted.append(f"{field_path}: {msg}")
    return formatted


def validate_payload(payload: dict[str, Any], model_cls: type[T]) -> T:
    """Validate a dictionary payload against a Pydantic schema class."""
    try:
        return model_cls.model_validate(payload)
    except ValidationError as exc:
        formatted = format_validation_errors(exc)
        raw = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": err.get("msg", ""),
                "type": err.get("type", ""),
            }
            for err in exc.errors()
        ]
        raise SchemaValidationError(formatted, raw) from exc


def validate_extraction_fields(
    extraction_fields: list[str] | None,
    model_cls: type[BaseModel],
) -> list[str]:
    """Validate requested extraction field names against a schema model."""
    valid_fields = list(model_cls.model_fields.keys())
    if not extraction_fields:
        return valid_fields

    cleaned: list[str] = []
    invalid: list[str] = []
    for field in extraction_fields:
        name = field.strip()
        if not name:
            continue
        if name not in model_cls.model_fields:
            invalid.append(name)
        elif name not in cleaned:
            cleaned.append(name)

    if invalid:
        raise ValueError(
            f"Unsupported extraction field(s) {invalid} for {model_cls.__name__}. "
            f"Valid fields: {valid_fields}"
        )

    return cleaned or valid_fields


def project_selected_fields(
    validated: BaseModel,
    extraction_fields: list[str] | None,
) -> dict[str, Any] | None:
    """Return a JSON-ready subset containing only requested fields when specified."""
    if not extraction_fields:
        return None
    dumped = validated.model_dump(mode="json")
    projected: dict[str, Any] = {}
    if "document_type" in dumped:
        projected["document_type"] = dumped["document_type"]
    for field_name in extraction_fields:
        if field_name in dumped:
            projected[field_name] = dumped[field_name]
    return projected


def _transform_strict_node(node: Any) -> Any:
    """Recursively normalize a JSON schema node for OpenAI/OpenRouter strict mode."""
    if isinstance(node, list):
        return [_transform_strict_node(item) for item in node]
    if not isinstance(node, dict):
        return node

    # Preserve description annotations for stripped constraints so the model still knows them.
    constraint_notes: list[str] = []
    if "format" in node:
        constraint_notes.append(f"format: {node['format']}")
    if "pattern" in node:
        constraint_notes.append(f"pattern: {node['pattern']}")
    if "minimum" in node:
        constraint_notes.append(f"min: {node['minimum']}")
    if "maximum" in node:
        constraint_notes.append(f"max: {node['maximum']}")
    if "minLength" in node:
        constraint_notes.append(f"minLength: {node['minLength']}")

    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key in _UNSUPPORTED_STRICT_KEYWORDS:
            continue
        cleaned[key] = _transform_strict_node(value)

    if constraint_notes:
        existing_desc = str(cleaned.get("description", "")).strip()
        note_str = f"Constraints: {', '.join(constraint_notes)}."
        cleaned["description"] = f"{existing_desc} ({note_str})".strip() if existing_desc else note_str

    # OpenAI strict mode forbids sibling keywords alongside $ref.
    if "$ref" in cleaned:
        return {"$ref": cleaned["$ref"]}

    if cleaned.get("type") == "object" or "properties" in cleaned:
        props = cleaned.get("properties", {})
        cleaned["additionalProperties"] = False
        cleaned["required"] = list(props.keys())

    return cleaned


def to_strict_json_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Generate an OpenAI/OpenRouter strict-mode compatible JSON Schema for a Pydantic model."""
    raw_schema = copy.deepcopy(model_cls.model_json_schema())
    return _transform_strict_node(raw_schema)
