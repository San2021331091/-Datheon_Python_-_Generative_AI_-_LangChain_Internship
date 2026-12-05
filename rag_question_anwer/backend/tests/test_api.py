"""FastAPI integration tests covering document uploads, chunk inspection, search, QA, and deletion."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

from config import Settings
from main import create_app
from services.embeddings import EmbeddingFactory, LocalSubwordEmbeddings
from services.llm_provider import LLMProviderFactory
from services.rag_pipeline import RAGPipelineService
from services.vector_store import VectorStoreManager

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _build_test_client(tmp_path: Path) -> TestClient:
    data_dir = tmp_path / "data"
    cfg = Settings(
        gemini_api_key="",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_vector_store="sqlite_numpy",
        default_chunk_size=700,
        default_chunk_overlap=100,
        default_top_k=4,
        max_upload_mb=25,
        request_timeout=30.0,
        app_name="Test RAG API",
        app_url="http://localhost:3000",
        cors_origins=("http://localhost:3000",),
        data_dir=data_dir,
        uploads_dir=data_dir / "uploads",
        vectorstores_dir=data_dir / "vectorstores",
        catalog_path=data_dir / "catalog.json",
    )
    emb_factory = EmbeddingFactory(settings=cfg, override_embeddings=LocalSubwordEmbeddings())
    caps = {"sqlite_numpy": (True, None), "chromadb": (False, "Off"), "faiss": (False, "Off")}
    vs_manager = VectorStoreManager(settings=cfg, embedding_factory=emb_factory, capabilities_override=caps)

    fake_llm = GenericFakeChatModel(
        messages=iter(
            [
                AIMessage(
                    content="Full-time employees receive 22 days of PTO per year [Source 1].",
                    usage_metadata={"input_tokens": 110, "output_tokens": 18, "total_tokens": 128},
                )
            ]
        )
    )
    llm_factory = LLMProviderFactory(settings=cfg, override_chat_model=fake_llm)
    pipeline = RAGPipelineService(
        settings=cfg,
        vector_store_manager=vs_manager,
        llm_factory=llm_factory,
    )
    app = create_app(settings=cfg, rag_service=pipeline)
    return TestClient(app)


def test_health_models_and_examples_endpoints(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["default_vector_store"] == "sqlite_numpy"
    assert body["indexed_documents_count"] == 0

    models = client.get("/api/models")
    assert models.status_code == 200
    assert len(models.json()["llm_models"]) >= 4
    assert len(models.json()["embedding_models"]) >= 2

    examples = client.get("/api/examples")
    assert examples.status_code == 200
    ids = [item["id"] for item in examples.json()]
    assert "quarterly-report-pdf" in ids
    assert "company-handbook-txt" in ids


def test_upload_validation_multifile_search_ask_chunks_and_delete(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    # Unsupported extension returns 415
    bad_ext = client.post(
        "/api/documents/upload",
        files=[("files", ("bad.docx", b"fake", "application/octet-stream"))],
    )
    assert bad_ext.status_code == 415

    # Corrupted PDF header returns 400
    bad_pdf = client.post(
        "/api/documents/upload",
        files=[("files", ("corrupt.pdf", b"not a real pdf", "application/pdf"))],
    )
    assert bad_pdf.status_code == 400

    # Mixed valid + invalid multi-file upload indexes valid ones and reports failed item
    pdf_bytes = (EXAMPLES_DIR / "sample_quarterly_report.pdf").read_bytes()
    txt_bytes = (EXAMPLES_DIR / "sample_company_handbook.txt").read_bytes()
    multi = client.post(
        "/api/documents/upload",
        files=[
            ("files", ("report.pdf", pdf_bytes, "application/pdf")),
            ("files", ("handbook.txt", txt_bytes, "text/plain")),
            ("files", ("ignored.exe", b"MZ", "application/octet-stream")),
        ],
        data={"chunk_size": "500", "chunk_overlap": "100"},
    )
    assert multi.status_code == 200
    upload_data = multi.json()
    assert upload_data["total_uploaded"] == 2
    assert len(upload_data["failed"]) == 1
    assert upload_data["total_chunks_added"] >= 4

    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    docs = docs_res.json()["documents"]
    assert len(docs) == 2

    handbook_doc = next(d for d in docs if d["filename"] == "handbook.txt")
    chunks_res = client.get(f"/api/documents/{handbook_doc['document_id']}/chunks")
    assert chunks_res.status_code == 200
    assert chunks_res.json()["total_chunks"] == handbook_doc["chunk_count"]

    search_res = client.post(
        "/api/search",
        json={"query": "paid time off PTO days", "top_k": 3},
    )
    assert search_res.status_code == 200
    assert search_res.json()["total_results"] >= 1

    ask_res = client.post(
        "/api/ask",
        json={"question": "How many PTO days do full-time employees receive?", "top_k": 3},
    )
    assert ask_res.status_code == 200
    ask_json = ask_res.json()
    assert ask_json["grounded"] is True
    assert "22 days of PTO" in ask_json["answer"]
    assert len(ask_json["sources"]) >= 1

    del_res = client.delete(f"/api/documents/{handbook_doc['document_id']}")
    assert del_res.status_code == 200
    assert del_res.json()["deleted"] is True

    clear_res = client.delete("/api/documents")
    assert clear_res.status_code == 200
    assert clear_res.json()["documents_removed"] == 1
    assert client.get("/api/documents").json()["total_documents"] == 0


def test_ingest_example_document_and_empty_ask_error(tmp_path: Path) -> None:
    client = _build_test_client(tmp_path)

    empty_ask = client.post("/api/ask", json={"question": "Anything?"})
    assert empty_ask.status_code == 400
    assert empty_ask.json()["error_code"] == "no_documents_indexed"

    ex_res = client.post("/api/documents/examples/quarterly-report-pdf")
    assert ex_res.status_code == 200
    assert ex_res.json()["total_uploaded"] == 1
    assert ex_res.json()["uploaded"][0]["document"]["page_count"] == 3
