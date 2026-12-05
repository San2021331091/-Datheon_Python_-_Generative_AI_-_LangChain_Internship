"""Tests for LangChain RAG ingestion, incremental indexing, retrieval, and token streaming."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterator

import pytest
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult

from backend.llm import LLMManager, LocalSubwordEmbeddings, RuntimeConfig
from backend.rag_pipeline import RAGPipeline, RAGPipelineError

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"


class FakeStreamingChatModel(BaseChatModel):
    """Minimal streaming-capable fake ChatModel for LangChain LCEL tests."""

    reply_chunks: list[str]
    recorded_batches: list[list[BaseMessage]] = []

    @property
    def _llm_type(self) -> str:
        return "fake-streaming-chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.recorded_batches.append(messages)
        full = "".join(self.reply_chunks)
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=full))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        self.recorded_batches.append(messages)
        for part in self.reply_chunks:
            yield ChatGenerationChunk(message=AIMessageChunk(content=part))


def _make_config(tmp_path: Path) -> RuntimeConfig:
    docs = tmp_path / "documents"
    docs.mkdir(parents=True, exist_ok=True)
    for src in DOCS_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, docs / src.name)
    vs = tmp_path / "vectorstore"
    vs.mkdir(parents=True, exist_ok=True)
    return RuntimeConfig(
        gemini_api_key="",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        tavily_api_key="",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_chunk_size=600,
        default_chunk_overlap=100,
        default_top_k=4,
        max_agent_iterations=6,
        request_timeout=30.0,
        documents_dir=docs,
        vectorstore_dir=vs,
    )


def test_incremental_indexing_latin1_and_upload_delete(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    llm_mgr = LLMManager(config=cfg, embeddings_override=LocalSubwordEmbeddings())
    rag = RAGPipeline(config=cfg, llm_manager=llm_mgr)

    summaries = rag.ensure_indexed()
    names = [s.filename for s in summaries]
    assert "company_ai_policy.txt" in names
    assert "langchain_rag_handbook.txt" in names
    assert "product_roadmap_2026.pdf" in names

    pdf_summary = next(s for s in summaries if s.filename == "product_roadmap_2026.pdf")
    assert pdf_summary.page_count == 2
    assert pdf_summary.chunk_count >= 2

    # Second call uses manifest hash cache cleanly
    assert len(rag.ensure_indexed()) == 3

    # Upload a Latin-1 text document and verify TextLoader fallback + retrieval
    latin_bytes = "Café engineering notes: Espresso machine warranty is 24 months.".encode("latin-1")
    uploaded = rag.ingest_uploaded_file(raw_filename="cafe_notes.txt", content=latin_bytes)
    assert uploaded.filename == "cafe_notes.txt"

    _, hits, _ = rag.retrieve(query="Espresso machine warranty", top_k=2)
    assert hits and hits[0]["filename"] == "cafe_notes.txt"

    assert rag.delete_document("cafe_notes.txt") is True
    assert all(d.filename != "cafe_notes.txt" for d in rag.list_documents())

    with pytest.raises(RAGPipelineError):
        rag.ingest_uploaded_file(raw_filename="bad.pdf", content=b"not a pdf")


def test_rag_streaming_answer_and_insufficient_context(tmp_path: Path) -> None:
    cfg = _make_config(tmp_path)
    fake_model = FakeStreamingChatModel(
        reply_chunks=["Engineers receive ", "22 days ", "of annual PTO [Source 1]."]
    )
    llm_mgr = LLMManager(
        config=cfg,
        chat_model_override=fake_model,
        embeddings_override=LocalSubwordEmbeddings(),
    )
    rag = RAGPipeline(config=cfg, llm_manager=llm_mgr)

    res = rag.stream_answer(
        question="How many PTO days do engineers get?",
        chat_history=[
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi, how can I help?"},
        ],
        top_k=3,
    )
    assert res.insufficient_context is False
    assert len(res.sources) >= 1
    streamed = list(res.token_stream)
    assert streamed == ["Engineers receive ", "22 days ", "of annual PTO [Source 1]."]
    assert len(fake_model.recorded_batches) == 1

    # High threshold yields insufficient context without calling LLM
    empty_res = rag.stream_answer(
        question="Unrelated topic",
        score_threshold=0.99,
    )
    assert empty_res.insufficient_context is True
    assert empty_res.sources == []
    assert "could not find sufficient information" in "".join(empty_res.token_stream).lower()
    assert len(fake_model.recorded_batches) == 1
