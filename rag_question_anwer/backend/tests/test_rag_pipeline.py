"""Tests for the LangChain RAG answering pipeline, grounding, and error handling."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from config import Settings
from schemas.api_schema import AskRequest, ChatTurn, SearchRequest
from services.embeddings import EmbeddingFactory, LocalSubwordEmbeddings
from services.llm_provider import LLMProviderFactory, LLMServiceError
from services.rag_pipeline import RAGPipelineService
from services.vector_store import VectorStoreManager

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        gemini_api_key="AIzaSyFakeTestSecret123",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_vector_store="sqlite_numpy",
        default_chunk_size=600,
        default_chunk_overlap=100,
        default_top_k=4,
        max_upload_mb=25,
        request_timeout=30.0,
        app_name="Test RAG",
        app_url="http://localhost:3000",
        cors_origins=("http://localhost:3000",),
        data_dir=data_dir,
        uploads_dir=data_dir / "uploads",
        vectorstores_dir=data_dir / "vectorstores",
        catalog_path=data_dir / "catalog.json",
    )


class RecordingFakeChatModel(GenericFakeChatModel):
    """Fake LangChain chat model that records formatted inputs and returns scripted AIMessages."""

    recorded_messages: list[Any] = []

    def _generate(self, messages: list[Any], stop: Any = None, run_manager: Any = None, **kwargs: Any):
        self.recorded_messages.append(messages)
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def test_rag_pipeline_ingests_pdf_retrieves_and_generates_cited_answer(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    emb_factory = EmbeddingFactory(settings=cfg, override_embeddings=LocalSubwordEmbeddings())
    caps = {"sqlite_numpy": (True, None), "chromadb": (False, "Off"), "faiss": (False, "Off")}
    vs_manager = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)

    scripted_reply = AIMessage(
        content="Q3 FY2026 revenue reached $48.6 million, up 31% year-over-year [Source 1].",
        usage_metadata={"input_tokens": 180, "output_tokens": 24, "total_tokens": 204},
    )
    fake_llm = RecordingFakeChatModel(messages=iter([scripted_reply]))
    llm_factory = LLMProviderFactory(settings=cfg, override_chat_model=fake_llm)

    pipeline = RAGPipelineService(
        settings=cfg,
        vector_store_manager=vs_manager,
        llm_factory=llm_factory,
    )

    ingested = pipeline.ingest_local_file(
        file_path=EXAMPLES_DIR / "sample_quarterly_report.pdf",
        chunk_size=500,
        chunk_overlap=80,
    )
    assert ingested.document.file_type == "pdf"
    assert ingested.document.page_count == 3
    assert ingested.document.chunk_count >= 3

    search_res = pipeline.search(
        SearchRequest(query="Total quarterly revenue Q3 FY2026", top_k=2)
    )
    assert search_res.total_results == 2
    assert any("48.6 million" in r.content for r in search_res.results)

    ask_res = pipeline.ask(
        AskRequest(
            question="What was total revenue in Q3 FY2026?",
            top_k=3,
            chat_history=[
                ChatTurn(role="user", content="Hi"),
                ChatTurn(role="assistant", content="Hello, ask about your documents."),
            ],
        )
    )
    assert ask_res.grounded is True
    assert ask_res.insufficient_context is False
    assert "$48.6 million" in ask_res.answer
    assert len(ask_res.sources) == 3
    assert ask_res.sources[0].filename == "sample_quarterly_report.pdf"
    assert ask_res.sources[0].page_number in {1, 2, 3}
    assert ask_res.prompt_tokens == 180
    assert ask_res.completion_tokens == 24
    assert ask_res.total_tokens == 204
    assert "[Source 1]" in ask_res.rendered_prompt
    assert len(fake_llm.recorded_messages) == 1


def test_rag_pipeline_short_circuits_when_threshold_excludes_all_chunks(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    emb_factory = EmbeddingFactory(settings=cfg, override_embeddings=LocalSubwordEmbeddings())
    caps = {"sqlite_numpy": (True, None), "chromadb": (False, "Off"), "faiss": (False, "Off")}
    vs_manager = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)

    fake_llm = RecordingFakeChatModel(messages=iter([]))
    llm_factory = LLMProviderFactory(settings=cfg, override_chat_model=fake_llm)
    pipeline = RAGPipelineService(settings=cfg, vector_store_manager=vs_manager, llm_factory=llm_factory)

    pipeline.ingest_local_file(file_path=EXAMPLES_DIR / "sample_company_handbook.txt")

    res = pipeline.ask(
        AskRequest(
            question="What is the recipe for chocolate soufflé?",
            top_k=3,
            score_threshold=0.99,
        )
    )
    assert res.grounded is False
    assert res.insufficient_context is True
    assert res.sources == []
    assert res.generation_ms == 0
    assert len(fake_llm.recorded_messages) == 0


def test_rag_pipeline_detects_insufficient_context_answer_and_redacts_secrets(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    emb_factory = EmbeddingFactory(settings=cfg, override_embeddings=LocalSubwordEmbeddings())
    caps = {"sqlite_numpy": (True, None), "chromadb": (False, "Off"), "faiss": (False, "Off")}
    vs_manager = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)

    insufficient_msg = AIMessage(
        content="I could not find sufficient information in the uploaded documents to answer this question."
    )
    fake_llm = RecordingFakeChatModel(messages=iter([insufficient_msg]))
    llm_factory = LLMProviderFactory(settings=cfg, override_chat_model=fake_llm)
    pipeline = RAGPipelineService(settings=cfg, vector_store_manager=vs_manager, llm_factory=llm_factory)

    pipeline.ingest_local_file(file_path=EXAMPLES_DIR / "sample_company_handbook.txt")
    res = pipeline.ask(AskRequest(question="Who won the 1998 World Cup?", top_k=2))
    assert res.insufficient_context is True
    assert res.grounded is False

    mapped = llm_factory.map_provider_error(
        RuntimeError("401 Unauthorized using AIzaSyFakeTestSecret123"),
        model="gemini-3.8-flash",
    )
    assert isinstance(mapped, LLMServiceError)
    assert mapped.status_code == 401
    assert "AIzaSyFakeTestSecret123" not in mapped.message
