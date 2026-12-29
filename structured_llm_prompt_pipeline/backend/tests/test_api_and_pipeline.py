"""Tests for JSON parsing, retry/correction pipeline, OpenRouter fallback, and FastAPI routes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AuthenticationError, BadRequestError

from config import Settings
from main import create_app, get_analyzer_service
from services.document_analyzer import (
    DocumentAnalysisValidationError,
    DocumentAnalyzerService,
)
from services.openai_service import (
    LLMAuthenticationError,
    LLMCompletionResult,
    OpenRouterChatService,
)
from utils.json_parser import JSONParseError, parse_json_response

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _make_settings(**overrides: object) -> Settings:
    defaults = {
        "api_key": "sk-or-test-key",
        "base_url": "https://openrouter.ai/api/v1",
        "default_model": "openai/gpt-4o-mini",
        "request_timeout": 30.0,
        "max_api_retries": 0,
        "max_validation_retries": 2,
        "app_name": "Test Analyzer",
        "app_url": "http://localhost:3000",
        "cors_origins": ("http://localhost:3000",),
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def test_parse_json_response_cases() -> None:
    assert parse_json_response('{"a": 1}') == {"a": 1}
    assert parse_json_response('```json\n{"a": 2}\n```') == {"a": 2}

    with pytest.raises(JSONParseError):
        parse_json_response("")
    with pytest.raises(JSONParseError):
        parse_json_response("Here is your JSON:\n{\"a\": 1}")
    with pytest.raises(JSONParseError):
        parse_json_response("[1, 2, 3]")
    with pytest.raises(JSONParseError):
        parse_json_response("{broken json")


def test_analyzer_retries_and_self_corrects_invalid_json_and_schema() -> None:
    valid_invoice = json.loads(
        (EXAMPLES_DIR / "expected_invoice_output.json").read_text(encoding="utf-8")
    )
    invalid_schema_payload = dict(valid_invoice)
    invalid_schema_payload["currency"] = "INVALID"
    invalid_schema_payload["extra_bogus"] = 123

    mock_llm = MagicMock(spec=OpenRouterChatService)
    mock_llm.create_structured_completion.side_effect = [
        LLMCompletionResult(
            content="Not valid JSON at all",
            model="openai/gpt-4o-mini",
            response_format_mode="json_schema",
            prompt_tokens=100,
            completion_tokens=10,
            total_tokens=110,
        ),
        LLMCompletionResult(
            content=json.dumps(invalid_schema_payload),
            model="openai/gpt-4o-mini",
            response_format_mode="json_schema",
            prompt_tokens=150,
            completion_tokens=40,
            total_tokens=190,
        ),
        LLMCompletionResult(
            content=json.dumps(valid_invoice),
            model="openai/gpt-4o-mini",
            response_format_mode="json_schema",
            prompt_tokens=200,
            completion_tokens=80,
            total_tokens=280,
        ),
    ]

    service = DocumentAnalyzerService(llm_service=mock_llm, settings=_make_settings())
    result = service.analyze(
        document_text="Sample invoice text for correction testing.",
        document_type="invoice",
        extraction_fields=["invoice_number", "total_amount", "currency"],
    )

    assert result.success is True
    assert result.metadata.attempts == 3
    assert result.metadata.retries_used == 2
    assert result.metadata.usage.total_tokens == 580
    assert [log.status for log in result.metadata.attempt_logs] == [
        "json_error",
        "validation_error",
        "passed",
    ]
    assert result.selected_data == {
        "document_type": "invoice",
        "invoice_number": "INV-2026-0418",
        "total_amount": 5670.0,
        "currency": "USD",
    }

    # Verify the 3rd call received the validation feedback message.
    third_call_messages = mock_llm.create_structured_completion.call_args_list[2].kwargs["messages"]
    assert "extra_bogus" in third_call_messages[-1]["content"]
    assert "currency" in third_call_messages[-1]["content"]


def test_analyzer_raises_validation_error_after_exhausting_retries() -> None:
    mock_llm = MagicMock(spec=OpenRouterChatService)
    mock_llm.create_structured_completion.return_value = LLMCompletionResult(
        content='{"document_type": "invoice"}',
        model="openai/gpt-4o-mini",
        response_format_mode="json_schema",
        prompt_tokens=50,
        completion_tokens=10,
        total_tokens=60,
    )

    service = DocumentAnalyzerService(
        llm_service=mock_llm,
        settings=_make_settings(max_validation_retries=1),
    )
    with pytest.raises(DocumentAnalysisValidationError) as exc_info:
        service.analyze(
            document_text="Some invoice content here.",
            document_type="invoice",
        )

    assert len(exc_info.value.attempt_logs) == 2
    assert all(log.status == "validation_error" for log in exc_info.value.attempt_logs)


def test_openrouter_service_falls_back_from_json_schema_to_json_object() -> None:
    fake_request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    bad_req_response = httpx.Response(400, request=fake_request)
    bad_req_error = BadRequestError(
        "response_format json_schema is not supported by this model",
        response=bad_req_response,
        body={"error": {"message": "response_format json_schema is not supported"}},
    )

    ok_response = SimpleNamespace(
        model="custom/model",
        choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
    )

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = [bad_req_error, ok_response]

    svc = OpenRouterChatService(settings=_make_settings(), client=mock_client)
    res = svc.create_structured_completion(
        messages=[{"role": "user", "content": "hi"}],
        schema_name="test_schema",
        json_schema={"type": "object"},
        strict_schema=True,
    )
    assert res.response_format_mode == "json_object"
    assert res.content == '{"ok": true}'
    assert mock_client.chat.completions.create.call_count == 2


def test_openrouter_service_maps_authentication_error() -> None:
    fake_request = httpx.Request("POST", "https://openrouter.ai/api/v1/chat/completions")
    auth_response = httpx.Response(401, request=fake_request)
    auth_error = AuthenticationError("Invalid key", response=auth_response, body=None)

    mock_client = MagicMock()
    mock_client.chat.completions.create.side_effect = auth_error

    svc = OpenRouterChatService(settings=_make_settings(), client=mock_client)
    with pytest.raises(LLMAuthenticationError) as exc_info:
        svc.create_structured_completion(
            messages=[{"role": "user", "content": "hi"}],
            schema_name="test_schema",
            json_schema={"type": "object"},
        )
    assert exc_info.value.status_code == 401


def test_fastapi_endpoints_with_mocked_analyzer() -> None:
    expected_resume = json.loads(
        (EXAMPLES_DIR / "expected_resume_output.json").read_text(encoding="utf-8")
    )
    mock_llm = MagicMock(spec=OpenRouterChatService)
    mock_llm.create_structured_completion.return_value = LLMCompletionResult(
        content=json.dumps(expected_resume),
        model="openai/gpt-4o-mini",
        response_format_mode="json_schema",
        prompt_tokens=120,
        completion_tokens=90,
        total_tokens=210,
    )

    test_settings = _make_settings()
    mock_service = DocumentAnalyzerService(llm_service=mock_llm, settings=test_settings)

    app = create_app(test_settings)
    app.dependency_overrides[get_analyzer_service] = lambda: mock_service
    client = TestClient(app)

    health_res = client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["api_configured"] is True

    models_res = client.get("/api/models")
    assert models_res.status_code == 200
    models_payload = models_res.json()
    assert len(models_payload["models"]) >= 5
    assert all(
        m["id"].endswith(":free") or m["id"] in {"openrouter/free", "gemini-3.8-flash"}
        for m in models_payload["models"]
    )

    types_res = client.get("/api/document-types")
    assert types_res.status_code == 200
    assert {item["document_type"] for item in types_res.json()} == {"invoice", "resume"}

    examples_res = client.get("/api/examples")
    assert examples_res.status_code == 200
    assert len(examples_res.json()) == 4

    preview_res = client.post(
        "/api/prompts/preview",
        json={
            "document_type": "resume",
            "document_text": "Marcus Chen Python Engineer",
            "include_few_shot": True,
        },
    )
    assert preview_res.status_code == 200
    assert len(preview_res.json()["messages"]) == 6

    analyze_res = client.post(
        "/api/analyze",
        json={
            "document_type": "resume",
            "document_text": (EXAMPLES_DIR / "sample_resume.txt").read_text(encoding="utf-8"),
        },
    )
    assert analyze_res.status_code == 200
    body = analyze_res.json()
    assert body["data"]["candidate_name"] == "Marcus Chen"
    assert body["metadata"]["response_format_mode"] == "json_schema"

    upload_res = client.post(
        "/api/analyze/upload",
        data={"document_type": "resume", "include_few_shot": "true"},
        files={"file": ("resume.txt", b"Marcus Chen\nEmail: marcus.chen@devmail.io\nPython", "text/plain")},
    )
    assert upload_res.status_code == 200
    assert upload_res.json()["data"]["candidate_name"] == "Marcus Chen"

    bad_upload_res = client.post(
        "/api/analyze/upload",
        data={"document_type": "resume"},
        files={"file": ("virus.exe", b"MZ...", "application/octet-stream")},
    )
    assert bad_upload_res.status_code == 400
