"""Tests for invoice Pydantic schemas, strict JSON schema output, and prompt templates."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prompts.invoice_prompt import INVOICE_PROMPT_TEMPLATE
from schemas.invoice_schema import InvoiceAnalysis
from utils.validator import SchemaValidationError, to_strict_json_schema, validate_payload

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_expected_invoice_example_validates() -> None:
    payload = json.loads((EXAMPLES_DIR / "expected_invoice_output.json").read_text(encoding="utf-8"))
    validated = validate_payload(payload, InvoiceAnalysis)
    assert validated.invoice_number == "INV-2026-0418"
    assert validated.currency == "USD"
    assert validated.payment_status == "pending"
    assert len(validated.items) == 3
    assert validated.total_amount == 5670.0


def test_invoice_normalizes_currency_and_payment_status() -> None:
    payload = {
        "document_type": "invoice",
        "invoice_number": "INV-001",
        "invoice_date": "2026-12-01",
        "due_date": "2026-12-15",
        "seller": {"name": "ABC Technologies", "address": "Dhaka, Bangladesh"},
        "customer": {"name": "John Smith", "billing_address": None},
        "items": [
            {
                "description": "Software Development",
                "quantity": 2,
                "unit_price": 500.0,
                "total": 1000.0,
            }
        ],
        "subtotal": 1000.0,
        "tax": 50.0,
        "discount": None,
        "total_amount": 1050.0,
        "currency": " usd ",
        "payment_status": "Paid in Full",
    }
    validated = validate_payload(payload, InvoiceAnalysis)
    assert validated.currency == "USD"
    assert validated.payment_status == "paid"


def test_invoice_rejects_extra_fields_and_invalid_constraints() -> None:
    bad_payload = {
        "document_type": "invoice",
        "invoice_number": "INV-ERR",
        "invoice_date": "2026-12-15",
        "due_date": "2026-12-01",  # earlier than invoice_date
        "seller": {"name": "ABC Corp", "address": None},
        "customer": {"name": "Client", "billing_address": None},
        "items": [
            {
                "description": "Consulting",
                "quantity": 0,  # must be > 0
                "unit_price": -10,  # must be >= 0
                "total": 0,
            }
        ],
        "subtotal": 100.0,
        "tax": 5.0,
        "discount": None,
        "total_amount": 105.0,
        "currency": "DOLLARS",  # invalid 3-letter code
        "unexpected_extra": "not allowed",
    }
    with pytest.raises(SchemaValidationError) as exc_info:
        validate_payload(bad_payload, InvoiceAnalysis)

    joined = "\n".join(exc_info.value.errors)
    assert "unexpected_extra" in joined
    assert "currency" in joined
    assert "items[0].quantity" in joined
    assert "items[0].unit_price" in joined


def test_invoice_rejects_due_date_before_invoice_date() -> None:
    payload = json.loads((EXAMPLES_DIR / "expected_invoice_output.json").read_text(encoding="utf-8"))
    payload["invoice_date"] = "2026-12-15"
    payload["due_date"] = "2026-12-01"

    with pytest.raises(SchemaValidationError) as exc_info:
        validate_payload(payload, InvoiceAnalysis)

    assert "due_date" in "\n".join(exc_info.value.errors)


def test_invoice_strict_json_schema_has_no_unsupported_keywords() -> None:
    schema = to_strict_json_schema(InvoiceAnalysis)

    def _walk(node: object) -> None:
        if isinstance(node, dict):
            if "properties" in node:
                assert node.get("additionalProperties") is False
                assert set(node.get("required", [])) == set(node["properties"].keys())
            for forbidden in ("minLength", "minimum", "pattern", "format", "default"):
                assert forbidden not in node
            for val in node.values():
                _walk(val)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(schema)


def test_invoice_prompt_template_supports_dynamic_parameters() -> None:
    messages_with_few_shot = INVOICE_PROMPT_TEMPLATE.render_messages(
        "Invoice #123 Total $50",
        extraction_fields=["invoice_number", "total_amount", "currency"],
        custom_instructions="Highlight currency carefully.",
        include_few_shot=True,
        strict_schema=True,
    )
    assert messages_with_few_shot[0]["role"] == "system"
    assert "invoice_number, total_amount, currency" in messages_with_few_shot[0]["content"]
    assert "Highlight currency carefully." in messages_with_few_shot[0]["content"]
    # system + 2 few-shot pairs (4 msgs) + target user message = 6
    assert len(messages_with_few_shot) == 6

    messages_zero_shot = INVOICE_PROMPT_TEMPLATE.render_messages(
        "Invoice #123 Total $50",
        include_few_shot=False,
    )
    assert len(messages_zero_shot) == 2
