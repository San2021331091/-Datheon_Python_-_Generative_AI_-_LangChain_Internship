"""Tests for persistent vector store indexing, similarity/MMR search, filtering, and deletion."""

from __future__ import annotations

from pathlib import Path

import pytest
from langchain_core.documents import Document

from config import Settings
from services.embeddings import EmbeddingFactory, LocalSubwordEmbeddings
from services.vector_store import VectorStoreError, VectorStoreManager


def _make_settings(tmp_path: Path) -> Settings:
    data_dir = tmp_path / "data"
    return Settings(
        gemini_api_key="",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_vector_store="sqlite_numpy",
        default_chunk_size=1000,
        default_chunk_overlap=200,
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


def _sample_chunks(doc_id: str, filename: str, texts: list[str]) -> list[Document]:
    return [
        Document(
            page_content=text,
            metadata={
                "document_id": doc_id,
                "filename": filename,
                "source": filename,
                "file_type": "txt",
                "chunk_index": idx,
                "chunk_id": f"{doc_id}::chunk_{idx}",
                "page_number": idx + 1,
            },
        )
        for idx, text in enumerate(texts)
    ]


def test_sqlite_numpy_persistence_retrieval_filtering_and_deletion(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    emb_factory = EmbeddingFactory(settings=cfg, override_embeddings=LocalSubwordEmbeddings())
    caps = {"sqlite_numpy": (True, None), "chromadb": (False, "Disabled"), "faiss": (False, "Disabled")}

    manager = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)

    doc1_chunks = _sample_chunks(
        "doc1",
        "benefits.txt",
        [
            "Full-time engineers receive 22 days of paid time off (PTO) and 16 weeks of parental leave.",
            "Engineers work on-site on Tuesdays and Wednesdays at the Austin hub.",
        ],
    )
    doc2_chunks = _sample_chunks(
        "doc2",
        "incident_sla.txt",
        [
            "Severity-1 production outages require PagerDuty acknowledgment within 10 minutes.",
            "Blameless postmortem documents must be published within 48 hours after closure.",
        ],
    )

    manager.add_document_chunks(
        document_id="doc1",
        filename="benefits.txt",
        file_type="txt",
        file_size_bytes=256,
        page_count=1,
        chunk_size=1000,
        chunk_overlap=200,
        uploaded_at="2026-12-05T00:00:00Z",
        preview_text=doc1_chunks[0].page_content,
        stored_path=None,
        chunks=doc1_chunks,
        vector_store="sqlite_numpy",
        embedding_model="local-subword-384",
    )
    manager.add_document_chunks(
        document_id="doc2",
        filename="incident_sla.txt",
        file_type="txt",
        file_size_bytes=256,
        page_count=1,
        chunk_size=1000,
        chunk_overlap=200,
        uploaded_at="2026-12-05T00:00:00Z",
        preview_text=doc2_chunks[0].page_content,
        stored_path=None,
        chunks=doc2_chunks,
        vector_store="sqlite_numpy",
        embedding_model="local-subword-384",
    )

    # Simulate fresh restart by instantiating a new manager reading from disk.
    reloaded = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)
    docs = reloaded.list_documents()
    assert len(docs) == 2

    backend, emb_id, hits = reloaded.search(
        query="How many days of paid time off PTO do engineers get?",
        top_k=2,
        search_type="similarity",
    )
    assert backend == "sqlite_numpy"
    assert emb_id == "local-subword-384"
    assert len(hits) == 2
    assert hits[0].document_id == "doc1"
    assert 0.0 <= hits[0].score <= 1.0

    # Document filtering works cleanly.
    _, _, scoped_hits = reloaded.search(
        query="acknowledgment SLA",
        top_k=2,
        document_ids=["doc2"],
    )
    assert all(h.document_id == "doc2" for h in scoped_hits)

    # MMR search returns diverse chunks with valid scores.
    _, _, mmr_hits = reloaded.search(
        query="Austin hub PTO outages",
        top_k=3,
        search_type="mmr",
    )
    assert len(mmr_hits) == 3

    # Chunk inspection returns sorted document chunks.
    doc_info, chunks = reloaded.get_document_chunks("doc1")
    assert doc_info.filename == "benefits.txt"
    assert [c.chunk_index for c in chunks] == [0, 1]

    # Deleting doc1 removes only doc1's vectors and catalog entry.
    deleted_name, removed_count = reloaded.delete_document("doc1")
    assert deleted_name == "benefits.txt"
    assert removed_count == 2
    assert [d.document_id for d in reloaded.list_documents()] == ["doc2"]

    with pytest.raises(VectorStoreError) as missing_exc:
        reloaded.delete_document("doc1")
    assert missing_exc.value.status_code == 404

    # Clearing removes everything cleanly.
    docs_removed, chunks_removed = reloaded.clear_knowledge_base()
    assert docs_removed == 1
    assert chunks_removed == 2
    assert reloaded.list_documents() == []


def test_unavailable_vector_store_raises_clear_error(tmp_path: Path) -> None:
    cfg = _make_settings(tmp_path)
    emb_factory = EmbeddingFactory(settings=cfg, override_embeddings=LocalSubwordEmbeddings())
    caps = {"sqlite_numpy": (True, None), "chromadb": (False, "Blocked by policy"), "faiss": (False, "Blocked by policy")}
    manager = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)

    with pytest.raises(VectorStoreError) as exc:
        manager.resolve_vector_store("chromadb")
    assert exc.value.status_code == 503
    assert "sqlite_numpy" in exc.value.message
