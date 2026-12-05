"""Unit tests for helpers, secret redaction, AST calculator, and LLMManager."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage

from backend.llm import LLMConfigurationError, LLMManager, RuntimeConfig
from utils.helpers import (
    build_chat_history_messages,
    extract_chunk_text,
    format_sources_markdown,
    redact_secrets,
    safe_calculator,
    sanitize_filename,
    stream_text_chunks,
    validate_user_query,
)


def test_query_validation_and_filename_sanitization() -> None:
    assert validate_user_query(None) is None
    assert validate_user_query("   \n\t ") is None
    assert validate_user_query("  What is PTO?  ") == "What is PTO?"

    assert sanitize_filename("../../secrets/My Doc (1).pdf") == "My_Doc_1.pdf"
    assert sanitize_filename("notes.MD") == "notes.md"
    with pytest.raises(ValueError):
        sanitize_filename("script.py")
    with pytest.raises(ValueError):
        sanitize_filename("")


def test_secret_redaction_and_safe_calculator() -> None:
    masked = redact_secrets("Error with key sk-secret-12345", ("sk-secret-12345", ""))
    assert "sk-secret-12345" not in masked
    assert "[REDACTED]" in masked

    assert safe_calculator("(54 - 48.6) / 48.6 * 100") == "11.1111"
    assert safe_calculator("2 + 3 * 4") == "14"
    assert "Division by zero" in safe_calculator("10 / 0")
    assert "Unsupported" in safe_calculator("__import__('os').system('echo hi')")


def test_stream_chunk_extraction_history_and_source_formatting() -> None:
    chunks = [
        AIMessageChunk(content="Hello "),
        AIMessageChunk(content=[{"type": "text", "text": "world"}]),
        AIMessageChunk(content=""),
        "!",
    ]
    assert list(stream_text_chunks(iter(chunks))) == ["Hello ", "world", "!"]
    assert extract_chunk_text(None) == ""

    history = build_chat_history_messages(
        [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
            {"role": "user", "content": "   "},
        ]
    )
    assert len(history) == 2
    assert isinstance(history[0], HumanMessage)
    assert isinstance(history[1], AIMessage)

    md = format_sources_markdown(
        [{"source_index": 1, "filename": "roadmap.pdf", "page_number": 2, "score": 0.91}]
    )
    assert "[Source 1]" in md
    assert "Page 2" in md


def test_llm_manager_missing_key_and_error_formatting(tmp_path: Path) -> None:
    cfg = RuntimeConfig(
        gemini_api_key="",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        tavily_api_key="",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_chunk_size=900,
        default_chunk_overlap=150,
        default_top_k=4,
        max_agent_iterations=6,
        request_timeout=30.0,
        documents_dir=tmp_path / "docs",
        vectorstore_dir=tmp_path / "vs",
    )
    mgr = LLMManager(config=cfg)
    with pytest.raises(LLMConfigurationError):
        mgr.get_chat_model(model="gemini-3.8-flash")
    with pytest.raises(LLMConfigurationError):
        mgr.get_chat_model(model="nvidia/nemotron-3.5-super-vl:free")

    cfg_with_secret = RuntimeConfig(
        gemini_api_key="AIzaTestKeySecret",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        tavily_api_key="",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_chunk_size=900,
        default_chunk_overlap=150,
        default_top_k=4,
        max_agent_iterations=6,
        request_timeout=30.0,
        documents_dir=tmp_path / "docs",
        vectorstore_dir=tmp_path / "vs",
    )
    mgr2 = LLMManager(config=cfg_with_secret)
    formatted = mgr2.format_error(RuntimeError("401 failed with AIzaTestKeySecret"))
    assert "AIzaTestKeySecret" not in formatted
    assert "authentication failed" in formatted.lower()
