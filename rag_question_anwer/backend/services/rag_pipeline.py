"""End-to-end LangChain RAG ingestion, retrieval, and grounded QA pipeline."""

from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any, Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from config import Settings, VectorStoreType, get_settings
from schemas.api_schema import (
    AskRequest,
    AskResponse,
    ChatTurn,
    RetrievedChunk,
    SearchRequest,
    SearchResponse,
    UploadedDocumentItem,
)
from services.document_loader import DocumentLoadError, DocumentLoaderService
from services.llm_provider import LLMProviderFactory
from services.text_splitter import RecursiveChunkerService
from services.vector_store import VectorStoreManager
from utils.file_security import (
    persist_uploaded_bytes,
    sanitize_filename,
    validate_file_bytes,
    validate_file_type,
)

SYSTEM_GROUNDING_PROMPT = """You are DocuMind, a precise Retrieval-Augmented Generation (RAG) document assistant.

Answer the user's question based ONLY on the retrieved document excerpts provided below.

Strict Grounding Rules:
1. Rely exclusively on facts directly stated in the provided Context Excerpts. Do not invent facts, extrapolate unsupported details, or rely on outside knowledge.
2. Cite supporting sources inline using bracketed tags like [Source 1] or [Source 2] corresponding to the excerpt numbers.
3. If the provided Context Excerpts do not contain enough information to answer the question (or part of the question), clearly state: "I could not find sufficient information in the uploaded documents to answer this question." and briefly note what IS present if helpful.
4. Keep your answer clear, structured, and concise."""

_INSUFFICIENT_PHRASES: tuple[str, ...] = (
    "could not find sufficient information in the uploaded documents",
    "do not contain enough information",
    "does not contain enough information",
    "not mentioned in the provided",
    "not provided in the context",
    "no information in the provided",
)


def _format_context_blocks(sources: list[RetrievedChunk]) -> str:
    blocks: list[str] = []
    for src in sources:
        page_label = f"Page {src.page_number}" if src.page_number is not None else "Plain Text"
        header = (
            f"[Source {src.source_index}] File: {src.filename} | "
            f"{page_label} | Chunk #{src.chunk_index} | Score: {src.score:.2f}"
        )
        blocks.append(f"{header}\n{src.content}")
    return "\n\n---\n\n".join(blocks)


def _extract_message_text(message: Any) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _extract_token_usage(message: Any) -> tuple[int, int, int]:
    usage = getattr(message, "usage_metadata", None) or {}
    if isinstance(usage, dict):
        prompt_t = int(usage.get("input_tokens") or usage.get("prompt_tokens") or 0)
        comp_t = int(usage.get("output_tokens") or usage.get("completion_tokens") or 0)
        total_t = int(usage.get("total_tokens") or (prompt_t + comp_t))
        return prompt_t, comp_t, total_t

    meta = getattr(message, "response_metadata", None) or {}
    token_usage = meta.get("token_usage") or meta.get("usage_metadata") or {}
    if isinstance(token_usage, dict):
        prompt_t = int(token_usage.get("prompt_tokens") or token_usage.get("prompt_token_count") or 0)
        comp_t = int(token_usage.get("completion_tokens") or token_usage.get("candidates_token_count") or 0)
        total_t = int(token_usage.get("total_tokens") or token_usage.get("total_token_count") or (prompt_t + comp_t))
        return prompt_t, comp_t, total_t
    return 0, 0, 0


class RAGPipelineService:
    """Coordinate document ingestion, recursive chunking, vector retrieval, and LLM answering."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        loader: DocumentLoaderService | None = None,
        splitter: RecursiveChunkerService | None = None,
        vector_store_manager: VectorStoreManager | None = None,
        llm_factory: LLMProviderFactory | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.loader = loader or DocumentLoaderService()
        self.splitter = splitter or RecursiveChunkerService()
        self.vector_store = vector_store_manager or VectorStoreManager(settings=self.settings)
        self.llm_factory = llm_factory or LLMProviderFactory(settings=self.settings)

    def ingest_bytes(
        self,
        *,
        raw_filename: str | None,
        content: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        vector_store: VectorStoreType | None = None,
        embedding_model: str | None = None,
    ) -> UploadedDocumentItem:
        """Validate, save, extract, split, embed, and store an uploaded document."""
        start = time.perf_counter()
        safe_name = sanitize_filename(raw_filename)
        file_type = validate_file_type(safe_name)
        validate_file_bytes(
            content=content,
            file_type=file_type,
            max_upload_bytes=self.settings.max_upload_bytes,
            filename=safe_name,
        )

        # Verify target store & embeddings before writing files on disk.
        resolved_store = self.vector_store.resolve_vector_store(vector_store)
        resolved_emb, _ = self.vector_store.embedding_factory.get_embeddings(embedding_model)

        document_id = uuid.uuid4().hex[:12]
        saved_path = persist_uploaded_bytes(
            uploads_dir=self.settings.uploads_dir,
            document_id=document_id,
            safe_filename=safe_name,
            content=content,
        )

        try:
            item = self._process_saved_file(
                file_path=saved_path,
                document_id=document_id,
                filename=safe_name,
                file_type=file_type,
                file_size_bytes=len(content),
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                vector_store=resolved_store,
                embedding_model=resolved_emb,
                started_at=start,
            )
            return item
        except Exception:
            if saved_path.exists():
                saved_path.unlink(missing_ok=True)
            raise

    def ingest_local_file(
        self,
        *,
        file_path: Path,
        filename: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        vector_store: VectorStoreType | None = None,
        embedding_model: str | None = None,
    ) -> UploadedDocumentItem:
        """Ingest a local file path (e.g., CLI or bundled example document)."""
        if not file_path.exists() or not file_path.is_file():
            raise DocumentLoadError(
                f"Source file '{file_path}' does not exist.",
                status_code=404,
                error_code="file_not_found",
            )
        content = file_path.read_bytes()
        return self.ingest_bytes(
            raw_filename=filename or file_path.name,
            content=content,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            vector_store=vector_store,
            embedding_model=embedding_model,
        )

    def _process_saved_file(
        self,
        *,
        file_path: Path,
        document_id: str,
        filename: str,
        file_type: Literal["pdf", "txt"],
        file_size_bytes: int,
        chunk_size: int | None,
        chunk_overlap: int | None,
        vector_store: VectorStoreType,
        embedding_model: str,
        started_at: float,
    ) -> UploadedDocumentItem:
        eff_chunk_size = chunk_size if chunk_size is not None else self.settings.default_chunk_size
        eff_chunk_overlap = (
            chunk_overlap if chunk_overlap is not None else self.settings.default_chunk_overlap
        )

        loaded = self.loader.load_file(
            file_path=file_path,
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            file_size_bytes=file_size_bytes,
        )
        chunks = self.splitter.split_documents(
            loaded.documents,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_chunk_overlap,
        )
        doc_info = self.vector_store.add_document_chunks(
            document_id=loaded.document_id,
            filename=loaded.filename,
            file_type=loaded.file_type,
            file_size_bytes=loaded.file_size_bytes,
            page_count=loaded.page_count,
            chunk_size=eff_chunk_size,
            chunk_overlap=eff_chunk_overlap,
            uploaded_at=loaded.uploaded_at,
            preview_text=loaded.preview_text,
            stored_path=file_path,
            chunks=chunks,
            vector_store=vector_store,
            embedding_model=embedding_model,
        )
        elapsed_ms = int((time.perf_counter() - started_at) * 1000)
        return UploadedDocumentItem(document=doc_info, processing_ms=elapsed_ms)

    def search(self, request: SearchRequest) -> SearchResponse:
        """Execute pure semantic similarity or MMR search over indexed chunks."""
        start = time.perf_counter()
        backend, emb_id, chunks = self.vector_store.search(
            query=request.query.strip(),
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            search_type=request.search_type,
            vector_store=request.vector_store,
            embedding_model=request.embedding_model,
            document_ids=request.document_ids,
        )
        retrieval_ms = int((time.perf_counter() - start) * 1000)
        return SearchResponse(
            query=request.query.strip(),
            vector_store=backend,
            embedding_model_used=emb_id,
            search_type=request.search_type,
            retrieval_ms=retrieval_ms,
            total_results=len(chunks),
            results=chunks,
        )

    def ask(self, request: AskRequest) -> AskResponse:
        """Retrieve relevant document chunks and generate a grounded answer using LangChain."""
        total_start = time.perf_counter()

        retrieval_start = time.perf_counter()
        backend, emb_id, sources = self.vector_store.search(
            query=request.question,
            top_k=request.top_k,
            score_threshold=request.score_threshold,
            search_type=request.search_type,
            vector_store=request.vector_store,
            embedding_model=request.embedding_model,
            document_ids=request.document_ids,
        )
        retrieval_ms = int((time.perf_counter() - retrieval_start) * 1000)

        target_model_id = (request.model or self.settings.default_llm_model).strip()
        if not sources:
            total_ms = int((time.perf_counter() - total_start) * 1000)
            return AskResponse(
                question=request.question,
                answer=(
                    "I could not find relevant passages in the uploaded documents meeting your "
                    "retrieval criteria. Try lowering the similarity threshold, increasing Top-K, "
                    "or uploading additional relevant documents."
                ),
                grounded=False,
                insufficient_context=True,
                sources=[],
                model_used=target_model_id,
                embedding_model_used=emb_id,
                vector_store=backend,
                search_type=request.search_type,
                retrieval_ms=retrieval_ms,
                generation_ms=0,
                total_ms=total_ms,
                rendered_prompt="",
            )

        context_text = _format_context_blocks(sources)
        history_messages = self._convert_history(request.chat_history)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", SYSTEM_GROUNDING_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                (
                    "human",
                    "Context Excerpts:\n{context}\n\nQuestion:\n{question}\n\n"
                    "Provide a grounded answer citing [Source N] tags:",
                ),
            ]
        )

        rendered_prompt = prompt.format(
            chat_history=history_messages,
            context=context_text,
            question=request.question,
        )

        model_used, chat_model = self.llm_factory.get_chat_model(
            model=request.model,
            temperature=request.temperature,
        )

        chain = prompt | chat_model
        gen_start = time.perf_counter()
        try:
            ai_msg = chain.invoke(
                {
                    "chat_history": history_messages,
                    "context": context_text,
                    "question": request.question,
                }
            )
        except Exception as exc:
            raise self.llm_factory.map_provider_error(exc, model=model_used) from exc
        generation_ms = int((time.perf_counter() - gen_start) * 1000)

        answer_text = _extract_message_text(ai_msg)
        if not answer_text:
            answer_text = "I could not find sufficient information in the uploaded documents to answer this question."

        lowered_ans = answer_text.lower()
        insufficient = any(phrase in lowered_ans for phrase in _INSUFFICIENT_PHRASES)
        grounded = not insufficient
        prompt_t, comp_t, total_t = _extract_token_usage(ai_msg)
        total_ms = int((time.perf_counter() - total_start) * 1000)

        return AskResponse(
            question=request.question,
            answer=answer_text,
            grounded=grounded,
            insufficient_context=insufficient,
            sources=sources,
            model_used=model_used,
            embedding_model_used=emb_id,
            vector_store=backend,
            search_type=request.search_type,
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            total_ms=total_ms,
            prompt_tokens=prompt_t,
            completion_tokens=comp_t,
            total_tokens=total_t,
            rendered_prompt=rendered_prompt,
        )

    @staticmethod
    def _convert_history(turns: list[ChatTurn]) -> list[HumanMessage | AIMessage]:
        messages: list[HumanMessage | AIMessage] = []
        for turn in turns:
            text = turn.content.strip()
            if not text:
                continue
            if turn.role == "user":
                messages.append(HumanMessage(content=text))
            else:
                messages.append(AIMessage(content=text))
        return messages
