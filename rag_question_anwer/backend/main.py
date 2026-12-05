"""FastAPI application and CLI entrypoint for the Document-Based RAG Q&A System."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import (
    SUPPORTED_EMBEDDING_MODELS,
    SUPPORTED_VECTOR_STORES,
    Settings,
    VectorStoreType,
    get_settings,
)
from schemas.api_schema import (
    AskRequest,
    AskResponse,
    ClearKnowledgeBaseResponse,
    DeleteDocumentResponse,
    DocumentChunksResponse,
    DocumentListResponse,
    ExampleDocumentInfo,
    FailedUploadItem,
    HealthResponse,
    ModelOption,
    ModelsResponse,
    SearchRequest,
    SearchResponse,
    UploadDocumentsResponse,
    UploadedDocumentItem,
    VectorStoreOption,
)
from services.document_loader import DocumentLoadError
from services.embeddings import EmbeddingServiceError
from services.llm_provider import LLMServiceError, OpenRouterModelCatalog
from services.rag_pipeline import RAGPipelineService
from services.text_splitter import TextChunkingError
from services.vector_store import VectorStoreError
from utils.file_security import FileSecurityError

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"

EXAMPLE_CATALOG: tuple[dict[str, str], ...] = (
    {
        "id": "quarterly-report-pdf",
        "title": "Aurora Cloud Q3 FY2026 Report",
        "filename": "sample_quarterly_report.pdf",
        "file_type": "pdf",
        "description": "3-page PDF covering financial highlights, vector search infrastructure, and Q4 guidance (great for multi-page citations).",
    },
    {
        "id": "company-handbook-txt",
        "title": "Aurora Engineering Handbook",
        "filename": "sample_company_handbook.txt",
        "file_type": "txt",
        "description": "Plain-text employee handbook with hybrid schedule, PTO, security rules, and on-call SLAs.",
    },
    {
        "id": "rag-architecture-txt",
        "title": "RAG Architecture Technical Guide",
        "filename": "sample_rag_architecture.txt",
        "file_type": "txt",
        "description": "Technical overview of recursive chunking, vector embeddings, ChromaDB/FAISS, and grounded answering.",
    },
)


@lru_cache(maxsize=1)
def get_rag_service() -> RAGPipelineService:
    """Provide a singleton RAGPipelineService for FastAPI route handlers."""
    return RAGPipelineService()


def _build_vector_store_options(service: RAGPipelineService) -> list[VectorStoreOption]:
    caps = service.vector_store.get_capabilities()
    options: list[VectorStoreOption] = []
    for entry in SUPPORTED_VECTOR_STORES:
        store_id = entry["id"]
        ok, reason = caps.get(store_id, (False, "Unavailable"))
        options.append(
            VectorStoreOption(
                id=store_id,  # type: ignore[arg-type]
                label=entry["label"],
                notes=entry["notes"],
                available=ok,
                unavailable_reason=reason,
            )
        )
    return options


def create_app(
    settings: Settings | None = None,
    rag_service: RAGPipelineService | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    openrouter_catalog = OpenRouterModelCatalog(settings=cfg)

    def resolve_service() -> RAGPipelineService:
        return rag_service if rag_service is not None else get_rag_service()

    application = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description=(
            "Document-Based Question Answering System using LangChain, RecursiveCharacterTextSplitter, "
            "Vector Databases (ChromaDB / FAISS / SQLite+NumPy), and Google Gemini / OpenRouter LLMs."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(FileSecurityError)
    async def file_security_handler(_request: Request, exc: FileSecurityError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @application.exception_handler(DocumentLoadError)
    async def doc_load_handler(_request: Request, exc: DocumentLoadError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @application.exception_handler(TextChunkingError)
    async def chunking_handler(_request: Request, exc: TextChunkingError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"detail": str(exc), "error_code": "invalid_chunking_config"},
        )

    @application.exception_handler(EmbeddingServiceError)
    async def embedding_handler(_request: Request, exc: EmbeddingServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @application.exception_handler(VectorStoreError)
    async def vector_store_handler(_request: Request, exc: VectorStoreError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @application.exception_handler(LLMServiceError)
    async def llm_handler(_request: Request, exc: LLMServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": exc.message, "error_code": exc.error_code},
        )

    @application.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health(service: RAGPipelineService = Depends(resolve_service)) -> HealthResponse:
        docs = service.vector_store.list_documents()
        total_chunks = sum(d.chunk_count for d in docs)
        return HealthResponse(
            status="ok",
            gemini_api_configured=bool(cfg.gemini_api_key),
            openrouter_api_configured=bool(cfg.openrouter_api_key),
            default_llm_model=cfg.default_llm_model,
            default_embedding_model=cfg.default_embedding_model,
            default_vector_store=cfg.default_vector_store,
            supported_vector_stores=_build_vector_store_options(service),
            supported_file_types=[".pdf", ".txt"],
            max_upload_mb=cfg.max_upload_mb,
            indexed_documents_count=len(docs),
            total_chunks_count=total_chunks,
        )

    @application.get("/api/models", response_model=ModelsResponse, tags=["system"])
    def list_models(service: RAGPipelineService = Depends(resolve_service)) -> ModelsResponse:
        raw_llms, catalog_status = service.llm_factory.catalog_models(openrouter_catalog)
        llm_options = [
            ModelOption(
                id=item["id"],
                label=item["label"],
                provider=item["provider"],
                notes=item.get("notes", ""),
                configured=bool(item.get("configured", True)),
                available=True,
            )
            for item in raw_llms
        ]

        caps = service.vector_store.get_capabilities()
        emb_options: list[ModelOption] = []
        for entry in SUPPORTED_EMBEDDING_MODELS:
            emb_id = entry["id"]
            available, reason = caps.get(emb_id, (True, None))
            emb_options.append(
                ModelOption(
                    id=emb_id,
                    label=entry["label"],
                    provider=entry["provider"],
                    notes=entry["notes"],
                    configured=cfg.is_embedding_configured(emb_id),
                    available=available,
                    unavailable_reason=reason,
                )
            )

        return ModelsResponse(
            default_llm_model=cfg.default_llm_model,
            default_embedding_model=cfg.default_embedding_model,
            default_vector_store=cfg.default_vector_store,
            llm_models=llm_options,
            embedding_models=emb_options,
            vector_stores=_build_vector_store_options(service),
            openrouter_catalog_status=catalog_status,
        )

    @application.get("/api/examples", response_model=list[ExampleDocumentInfo], tags=["examples"])
    def list_examples() -> list[ExampleDocumentInfo]:
        items: list[ExampleDocumentInfo] = []
        for entry in EXAMPLE_CATALOG:
            path = EXAMPLES_DIR / entry["filename"]
            if path.exists():
                items.append(
                    ExampleDocumentInfo(
                        id=entry["id"],
                        title=entry["title"],
                        filename=entry["filename"],
                        file_type=entry["file_type"],  # type: ignore[arg-type]
                        description=entry["description"],
                        size_bytes=path.stat().st_size,
                    )
                )
        return items

    @application.post(
        "/api/documents/examples/{example_id}",
        response_model=UploadDocumentsResponse,
        tags=["documents"],
    )
    def ingest_example_document(
        example_id: str,
        chunk_size: int = Query(default=cfg.default_chunk_size, ge=100, le=8000),
        chunk_overlap: int = Query(default=cfg.default_chunk_overlap, ge=0, le=4000),
        vector_store: Optional[VectorStoreType] = Query(default=None),
        embedding_model: Optional[str] = Query(default=None),
        service: RAGPipelineService = Depends(resolve_service),
    ) -> UploadDocumentsResponse:
        match = next((e for e in EXAMPLE_CATALOG if e["id"] == example_id), None)
        if match is None:
            raise HTTPException(status_code=404, detail=f"Sample document '{example_id}' not found.")

        path = EXAMPLES_DIR / match["filename"]
        uploaded_item = service.ingest_local_file(
            file_path=path,
            filename=match["filename"],
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_store=vector_store,
            embedding_model=embedding_model,
        )
        return UploadDocumentsResponse(
            uploaded=[uploaded_item],
            failed=[],
            total_uploaded=1,
            total_chunks_added=uploaded_item.document.chunk_count,
            message=f"Indexed sample document '{uploaded_item.document.filename}' ({uploaded_item.document.chunk_count} chunks).",
        )

    @application.post(
        "/api/documents/upload",
        response_model=UploadDocumentsResponse,
        tags=["documents"],
    )
    async def upload_documents(
        files: list[UploadFile] = File(...),
        chunk_size: int = Form(default=cfg.default_chunk_size),
        chunk_overlap: int = Form(default=cfg.default_chunk_overlap),
        vector_store: Optional[VectorStoreType] = Form(default=None),
        embedding_model: Optional[str] = Form(default=None),
        service: RAGPipelineService = Depends(resolve_service),
    ) -> UploadDocumentsResponse:
        if not files:
            raise HTTPException(status_code=400, detail="Please select at least one .pdf or .txt file.")

        uploaded: list[UploadedDocumentItem] = []
        failed: list[FailedUploadItem] = []

        for upload in files:
            raw_name = upload.filename or "document"
            try:
                content = await upload.read()
                item = service.ingest_bytes(
                    raw_filename=raw_name,
                    content=content,
                    chunk_size=chunk_size,
                    chunk_overlap=chunk_overlap,
                    vector_store=vector_store,
                    embedding_model=embedding_model,
                )
                uploaded.append(item)
            except (FileSecurityError, DocumentLoadError) as exc:
                failed.append(
                    FailedUploadItem(
                        filename=raw_name,
                        error=exc.message,
                        error_code=exc.error_code,
                    )
                )
            except TextChunkingError as exc:
                failed.append(
                    FailedUploadItem(
                        filename=raw_name,
                        error=str(exc),
                        error_code="invalid_chunking_config",
                    )
                )
            finally:
                await upload.close()

        if not uploaded and failed:
            first = failed[0]
            status = 415 if first.error_code == "unsupported_file_type" else 400
            if first.error_code == "file_too_large":
                status = 413
            elif first.error_code in {"empty_extracted_text", "encrypted_pdf"}:
                status = 422
            raise HTTPException(status_code=status, detail=first.error)

        total_chunks = sum(item.document.chunk_count for item in uploaded)
        msg = f"Successfully indexed {len(uploaded)} document(s) into {total_chunks} vector chunk(s)."
        if failed:
            msg += f" {len(failed)} file(s) failed validation."

        return UploadDocumentsResponse(
            uploaded=uploaded,
            failed=failed,
            total_uploaded=len(uploaded),
            total_chunks_added=total_chunks,
            message=msg,
        )

    @application.get("/api/documents", response_model=DocumentListResponse, tags=["documents"])
    def list_documents(
        vector_store: Optional[VectorStoreType] = Query(default=None),
        embedding_model: Optional[str] = Query(default=None),
        service: RAGPipelineService = Depends(resolve_service),
    ) -> DocumentListResponse:
        docs = service.vector_store.list_documents(
            vector_store=vector_store,
            embedding_model=embedding_model,
        )
        return DocumentListResponse(
            documents=docs,
            total_documents=len(docs),
            total_chunks=sum(d.chunk_count for d in docs),
        )

    @application.get(
        "/api/documents/{document_id}/chunks",
        response_model=DocumentChunksResponse,
        tags=["documents"],
    )
    def get_document_chunks(
        document_id: str,
        service: RAGPipelineService = Depends(resolve_service),
    ) -> DocumentChunksResponse:
        doc_info, chunks = service.vector_store.get_document_chunks(document_id)
        return DocumentChunksResponse(
            document=doc_info,
            chunks=chunks,
            total_chunks=len(chunks),
        )

    @application.delete(
        "/api/documents/{document_id}",
        response_model=DeleteDocumentResponse,
        tags=["documents"],
    )
    def delete_document(
        document_id: str,
        service: RAGPipelineService = Depends(resolve_service),
    ) -> DeleteDocumentResponse:
        filename, removed = service.vector_store.delete_document(document_id)
        return DeleteDocumentResponse(
            deleted=True,
            document_id=document_id,
            filename=filename,
            chunks_removed=removed,
            message=f"Deleted '{filename}' and removed {removed} chunk(s) from the vector store.",
        )

    @application.delete(
        "/api/documents",
        response_model=ClearKnowledgeBaseResponse,
        tags=["documents"],
    )
    def clear_documents(
        vector_store: Optional[VectorStoreType] = Query(default=None),
        service: RAGPipelineService = Depends(resolve_service),
    ) -> ClearKnowledgeBaseResponse:
        docs_removed, chunks_removed = service.vector_store.clear_knowledge_base(
            vector_store=vector_store
        )
        return ClearKnowledgeBaseResponse(
            cleared=True,
            documents_removed=docs_removed,
            chunks_removed=chunks_removed,
            vector_store=vector_store,
            message=f"Cleared {docs_removed} document(s) and {chunks_removed} chunk(s).",
        )

    @application.post("/api/search", response_model=SearchResponse, tags=["rag"])
    def search_chunks(
        payload: SearchRequest,
        service: RAGPipelineService = Depends(resolve_service),
    ) -> SearchResponse:
        return service.search(payload)

    @application.post("/api/ask", response_model=AskResponse, tags=["rag"])
    def ask_question(
        payload: AskRequest,
        service: RAGPipelineService = Depends(resolve_service),
    ) -> AskResponse:
        return service.ask(payload)

    return application


app = create_app()


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="DocuMind RAG Q&A Backend & CLI")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI server")
    serve_parser.add_argument("--host", default="127.0.0.1")
    serve_parser.add_argument("--port", type=int, default=8000)
    serve_parser.add_argument("--reload", action="store_true")

    ingest_parser = subparsers.add_parser("ingest", help="Ingest a local .pdf or .txt file")
    ingest_parser.add_argument("--file", required=True, help="Path to .pdf or .txt file")
    ingest_parser.add_argument("--chunk-size", type=int, default=1000)
    ingest_parser.add_argument("--chunk-overlap", type=int, default=200)
    ingest_parser.add_argument("--vector-store", default=None)
    ingest_parser.add_argument("--embedding-model", default=None)

    ask_parser = subparsers.add_parser("ask", help="Ask a question against indexed documents")
    ask_parser.add_argument("--question", required=True)
    ask_parser.add_argument("--top-k", type=int, default=4)
    ask_parser.add_argument("--vector-store", default=None)
    ask_parser.add_argument("--embedding-model", default=None)
    ask_parser.add_argument("--model", default=None)

    args = parser.parse_args()
    if args.command == "serve":
        uvicorn.run("main:app", host=args.host, port=args.port, reload=args.reload)
        return

    service = get_rag_service()
    if args.command == "ingest":
        result = service.ingest_local_file(
            file_path=Path(args.file),
            chunk_size=args.chunk_size,
            chunk_overlap=args.chunk_overlap,
            vector_store=args.vector_store,
            embedding_model=args.embedding_model,
        )
        print(json.dumps(result.model_dump(), indent=2))
        return

    if args.command == "ask":
        response = service.ask(
            AskRequest(
                question=args.question,
                top_k=args.top_k,
                vector_store=args.vector_store,
                embedding_model=args.embedding_model,
                model=args.model,
            )
        )
        print(json.dumps(response.model_dump(), indent=2))


if __name__ == "__main__":
    _run_cli()
