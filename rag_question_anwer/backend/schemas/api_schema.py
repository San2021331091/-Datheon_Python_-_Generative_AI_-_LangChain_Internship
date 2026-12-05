"""Pydantic v2 API request and response schemas for the RAG Q&A backend."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator

VectorStoreBackend = Literal["chromadb", "faiss", "sqlite_numpy"]
SearchStrategy = Literal["similarity", "mmr"]


class ModelOption(BaseModel):
    id: str
    label: str
    provider: str
    notes: str = ""
    configured: bool = True
    available: bool = True
    unavailable_reason: str | None = None


class VectorStoreOption(BaseModel):
    id: VectorStoreBackend
    label: str
    notes: str = ""
    available: bool = True
    unavailable_reason: str | None = None


class HealthResponse(BaseModel):
    status: str = "ok"
    gemini_api_configured: bool
    openrouter_api_configured: bool
    default_llm_model: str
    default_embedding_model: str
    default_vector_store: VectorStoreBackend
    supported_vector_stores: list[VectorStoreOption]
    supported_file_types: list[str]
    max_upload_mb: int
    indexed_documents_count: int
    total_chunks_count: int


class ModelsResponse(BaseModel):
    default_llm_model: str
    default_embedding_model: str
    default_vector_store: VectorStoreBackend
    llm_models: list[ModelOption]
    embedding_models: list[ModelOption]
    vector_stores: list[VectorStoreOption]
    openrouter_catalog_status: str = "not_configured"


class ExampleDocumentInfo(BaseModel):
    id: str
    title: str
    filename: str
    file_type: Literal["pdf", "txt"]
    description: str
    size_bytes: int


class IndexedDocumentInfo(BaseModel):
    document_id: str
    filename: str
    file_type: Literal["pdf", "txt"]
    file_size_bytes: int
    page_count: int
    chunk_count: int
    chunk_size: int
    chunk_overlap: int
    vector_store: VectorStoreBackend
    embedding_model: str
    uploaded_at: str
    preview_text: str = ""


class UploadedDocumentItem(BaseModel):
    document: IndexedDocumentInfo
    processing_ms: int


class FailedUploadItem(BaseModel):
    filename: str
    error: str
    error_code: str = "upload_failed"


class UploadDocumentsResponse(BaseModel):
    uploaded: list[UploadedDocumentItem]
    failed: list[FailedUploadItem] = Field(default_factory=list)
    total_uploaded: int
    total_chunks_added: int
    message: str


class DocumentListResponse(BaseModel):
    documents: list[IndexedDocumentInfo]
    total_documents: int
    total_chunks: int


class ChunkRecord(BaseModel):
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    char_count: int
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunksResponse(BaseModel):
    document: IndexedDocumentInfo
    chunks: list[ChunkRecord]
    total_chunks: int


class DeleteDocumentResponse(BaseModel):
    deleted: bool
    document_id: str
    filename: str
    chunks_removed: int
    message: str


class ClearKnowledgeBaseResponse(BaseModel):
    cleared: bool
    documents_removed: int
    chunks_removed: int
    vector_store: VectorStoreBackend | None = None
    message: str


class RetrievedChunk(BaseModel):
    source_index: int
    chunk_id: str
    document_id: str
    filename: str
    page_number: int | None = None
    chunk_index: int
    score: float = Field(ge=0.0, le=1.0)
    content: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    search_type: SearchStrategy = "similarity"
    vector_store: VectorStoreBackend | None = None
    embedding_model: str | None = None
    document_ids: list[str] | None = None


class SearchResponse(BaseModel):
    query: str
    vector_store: VectorStoreBackend
    embedding_model_used: str
    search_type: SearchStrategy
    retrieval_ms: int
    total_results: int
    results: list[RetrievedChunk]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=8000)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=4, ge=1, le=20)
    score_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    search_type: SearchStrategy = "similarity"
    vector_store: VectorStoreBackend | None = None
    embedding_model: str | None = None
    model: str | None = None
    temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    document_ids: list[str] | None = None
    chat_history: list[ChatTurn] = Field(default_factory=list, max_length=20)

    @model_validator(mode="after")
    def _strip_question(self) -> "AskRequest":
        cleaned = self.question.strip()
        if not cleaned:
            raise ValueError("Question must not be empty.")
        self.question = cleaned
        return self


class AskResponse(BaseModel):
    question: str
    answer: str
    grounded: bool
    insufficient_context: bool
    sources: list[RetrievedChunk]
    model_used: str
    embedding_model_used: str
    vector_store: VectorStoreBackend
    search_type: SearchStrategy
    retrieval_ms: int
    generation_ms: int
    total_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    rendered_prompt: str = ""
