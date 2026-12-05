"""LangChain RAG pipeline with persistent vector storage and token streaming."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_text_splitters import RecursiveCharacterTextSplitter

from backend.llm import LLMManager, RuntimeConfig, load_runtime_config
from utils.helpers import (
    build_chat_history_messages,
    sanitize_filename,
    stream_text_chunks,
    validate_user_query,
)

RAG_SYSTEM_PROMPT = """You are AuroraBot, an accurate Retrieval-Augmented Generation (RAG) assistant.

Answer the user's question primarily from the Retrieved Context Excerpts below and the active conversation history.

Grounding Guidelines:
1. Cite supporting sources inline as [Source 1], [Source 2], etc.
2. Never invent file facts, numbers, or policies not supported by the context excerpts.
3. If the context excerpts do not contain enough information to answer the question, explicitly say: "I could not find sufficient information in the indexed documents to answer this question." and state what information is missing.
4. Format answers clearly using concise Markdown (bullet points or short paragraphs)."""

_INSUFFICIENT_PHRASES: tuple[str, ...] = (
    "could not find sufficient information in the indexed documents",
    "do not contain enough information",
    "does not contain enough information",
    "not mentioned in the provided",
    "not provided in the context",
)


class RAGPipelineError(RuntimeError):
    """Raised when document ingestion, retrieval, or validation fails."""


@dataclass
class IndexedDocumentSummary:
    filename: str
    file_type: str
    sha256: str
    page_count: int
    chunk_count: int
    size_bytes: int


@dataclass
class RAGStreamResult:
    """Streaming RAG execution handle returned to the Streamlit UI."""

    question: str
    model_used: str
    embedding_model_used: str
    sources: list[dict[str, Any]] = field(default_factory=list)
    token_stream: Iterator[str] = field(default_factory=lambda: iter(()))
    insufficient_context: bool = False
    retrieval_ms: int = 0


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            h.update(block)
    return h.hexdigest()


def _sanitize_profile(name: str) -> str:
    return "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name)


class PersistentVectorIndex:
    """Thread-safe SQLite + NumPy cosine similarity store inside vectorstore/."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    chunk_id TEXT PRIMARY KEY,
                    filename TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_filename ON chunks(filename)"
            )
            conn.commit()

    def upsert_document_chunks(
        self,
        *,
        filename: str,
        chunks: list[Document],
        vectors: list[list[float]],
    ) -> None:
        rows: list[tuple[str, str, str, str, bytes, int]] = []
        for idx, (doc, vec) in enumerate(zip(chunks, vectors)):
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr = arr / norm
            chunk_id = str(doc.metadata.get("chunk_id") or f"{filename}::chunk_{idx}")
            rows.append(
                (
                    chunk_id,
                    filename,
                    doc.page_content,
                    json.dumps(doc.metadata, ensure_ascii=False),
                    arr.tobytes(),
                    int(arr.shape[0]),
                )
            )
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks WHERE filename = ?", (filename,))
            conn.executemany(
                """
                INSERT INTO chunks (chunk_id, filename, content, metadata_json, embedding, dim)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()

    def delete_document(self, filename: str) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM chunks WHERE filename = ?", (filename,))
            conn.commit()
            return int(cur.rowcount or 0)

    def clear(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute("DELETE FROM chunks")
            conn.commit()

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return int(row[0]) if row else 0

    def search(
        self,
        *,
        query_vector: list[float],
        top_k: int = 4,
        score_threshold: float = 0.0,
        filenames: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT chunk_id, filename, content, metadata_json, embedding, dim FROM chunks"
            ).fetchall()

        if not rows:
            return []

        allowed = set(filenames) if filenames else None
        candidates: list[tuple[str, str, str, dict[str, Any]]] = []
        vecs: list[np.ndarray] = []
        for chunk_id, filename, content, meta_json, blob, dim in rows:
            if allowed is not None and filename not in allowed:
                continue
            candidates.append((chunk_id, filename, content, json.loads(meta_json)))
            vecs.append(np.frombuffer(blob, dtype=np.float32, count=dim).copy())

        if not vecs:
            return []

        matrix = np.vstack(vecs)
        q_arr = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm

        sims = matrix @ q_arr
        order = np.argsort(-sims)[:top_k]

        results: list[dict[str, Any]] = []
        for idx in order:
            score = round(max(0.0, min(1.0, float(sims[int(idx)]))), 4)
            if score < score_threshold:
                continue
            chunk_id, filename, content, meta = candidates[int(idx)]
            page_num = meta.get("page_number")
            results.append(
                {
                    "source_index": len(results) + 1,
                    "chunk_id": chunk_id,
                    "filename": filename,
                    "page_number": int(page_num) if isinstance(page_num, int) else None,
                    "chunk_index": int(meta.get("chunk_index", 0)),
                    "score": score,
                    "content": content,
                    "metadata": meta,
                }
            )
        return results


class RAGPipeline:
    """LangChain RAG pipeline with incremental indexing, retrieval, and token streaming."""

    SUPPORTED_SUFFIXES: set[str] = {".pdf", ".txt", ".md"}
    TEXT_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin-1")

    def __init__(
        self,
        *,
        config: RuntimeConfig | None = None,
        llm_manager: LLMManager | None = None,
    ) -> None:
        self.config = config or load_runtime_config()
        self.llm_manager = llm_manager or LLMManager(config=self.config)
        self._lock = threading.RLock()

    def _index_dir(self, embedding_model: str) -> Path:
        return self.config.vectorstore_dir / _sanitize_profile(embedding_model)

    def _manifest_path(self, embedding_model: str) -> Path:
        return self._index_dir(embedding_model) / "manifest.json"

    def _vector_index(self, embedding_model: str) -> PersistentVectorIndex:
        return PersistentVectorIndex(self._index_dir(embedding_model) / "vectors.sqlite3")

    def _load_manifest(self, embedding_model: str) -> dict[str, dict[str, Any]]:
        path = self._manifest_path(embedding_model)
        if not path.exists():
            return {}
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def _save_manifest(self, embedding_model: str, manifest: dict[str, dict[str, Any]]) -> None:
        path = self._manifest_path(embedding_model)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)

    def _load_file(self, file_path: Path) -> tuple[list[Document], int]:
        suffix = file_path.suffix.lower()
        filename = file_path.name
        if suffix == ".pdf":
            try:
                raw_docs = PyPDFLoader(str(file_path)).load()
            except Exception as exc:
                raise RAGPipelineError(f"Failed to load PDF '{filename}': {exc}") from exc
            total_pages = len(raw_docs)
            cleaned: list[Document] = []
            for idx, doc in enumerate(raw_docs):
                text = (doc.page_content or "").replace("\x00", "").strip()
                if not text:
                    continue
                meta = dict(doc.metadata or {})
                raw_page = meta.get("page")
                page_number = int(raw_page) + 1 if isinstance(raw_page, int) else idx + 1
                meta["filename"] = filename
                meta["source"] = filename
                meta["page_number"] = page_number
                meta["total_pages"] = total_pages
                cleaned.append(Document(page_content=text, metadata=meta))
            if not cleaned:
                raise RAGPipelineError(f"PDF '{filename}' contains no extractable text.")
            return cleaned, total_pages

        last_err: Exception | None = None
        raw_docs = []
        for enc in self.TEXT_ENCODINGS:
            try:
                raw_docs = TextLoader(str(file_path), encoding=enc).load()
                last_err = None
                break
            except (UnicodeDecodeError, RuntimeError) as exc:
                last_err = exc
                continue
        if last_err is not None or not raw_docs:
            raise RAGPipelineError(f"Failed to read text document '{filename}': {last_err}")

        cleaned_txt: list[Document] = []
        for doc in raw_docs:
            text = (doc.page_content or "").replace("\x00", "").strip()
            if not text:
                continue
            meta = dict(doc.metadata or {})
            meta["filename"] = filename
            meta["source"] = filename
            meta["page_number"] = None
            cleaned_txt.append(Document(page_content=text, metadata=meta))
        if not cleaned_txt:
            raise RAGPipelineError(f"Text file '{filename}' is empty.")
        return cleaned_txt, 1

    def _split_documents(
        self,
        docs: list[Document],
        *,
        chunk_size: int,
        chunk_overlap: int,
    ) -> list[Document]:
        if chunk_size < 150 or chunk_size > 8000:
            raise RAGPipelineError("chunk_size must be between 150 and 8000 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise RAGPipelineError("chunk_overlap must be >= 0 and less than chunk_size.")

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        chunks = splitter.split_documents(docs)
        out: list[Document] = []
        for idx, doc in enumerate(chunks):
            text = (doc.page_content or "").strip()
            if not text:
                continue
            meta = dict(doc.metadata or {})
            fname = str(meta.get("filename") or "document")
            meta["chunk_index"] = len(out)
            meta["chunk_id"] = f"{fname}::chunk_{len(out)}"
            out.append(Document(page_content=text, metadata=meta))
        if not out:
            raise RAGPipelineError("Text splitting produced zero chunks.")
        return out

    def ensure_indexed(
        self,
        *,
        embedding_model: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        force_rebuild: bool = False,
    ) -> list[IndexedDocumentSummary]:
        """Incrementally index documents in data/documents/ into vectorstore/."""
        eff_size = chunk_size if chunk_size is not None else self.config.default_chunk_size
        eff_overlap = chunk_overlap if chunk_overlap is not None else self.config.default_chunk_overlap
        emb_id, embeddings = self.llm_manager.get_embeddings(embedding_model)

        with self._lock:
            index = self._vector_index(emb_id)
            manifest = {} if force_rebuild else self._load_manifest(emb_id)
            if force_rebuild:
                index.clear()

            disk_files = sorted(
                p
                for p in self.config.documents_dir.iterdir()
                if p.is_file() and p.suffix.lower() in self.SUPPORTED_SUFFIXES
            )
            disk_names = {p.name for p in disk_files}

            # Remove stale manifest/vector entries if files were deleted from disk.
            removed = [name for name in list(manifest.keys()) if name not in disk_names]
            for name in removed:
                index.delete_document(name)
                manifest.pop(name, None)

            changed = bool(removed) or force_rebuild
            for file_path in disk_files:
                digest = _file_sha256(file_path)
                existing = manifest.get(file_path.name)
                if (
                    existing
                    and existing.get("sha256") == digest
                    and existing.get("chunk_size") == eff_size
                    and existing.get("chunk_overlap") == eff_overlap
                ):
                    continue

                docs, page_count = self._load_file(file_path)
                chunks = self._split_documents(
                    docs,
                    chunk_size=eff_size,
                    chunk_overlap=eff_overlap,
                )
                vectors = embeddings.embed_documents([c.page_content for c in chunks])
                index.upsert_document_chunks(
                    filename=file_path.name,
                    chunks=chunks,
                    vectors=vectors,
                )
                manifest[file_path.name] = {
                    "filename": file_path.name,
                    "file_type": file_path.suffix.lower().lstrip("."),
                    "sha256": digest,
                    "page_count": page_count,
                    "chunk_count": len(chunks),
                    "size_bytes": file_path.stat().st_size,
                    "chunk_size": eff_size,
                    "chunk_overlap": eff_overlap,
                }
                changed = True

            if changed:
                self._save_manifest(emb_id, manifest)

            return [
                IndexedDocumentSummary(
                    filename=item["filename"],
                    file_type=item["file_type"],
                    sha256=item["sha256"],
                    page_count=int(item["page_count"]),
                    chunk_count=int(item["chunk_count"]),
                    size_bytes=int(item["size_bytes"]),
                )
                for item in sorted(manifest.values(), key=lambda x: x["filename"])
            ]

    def ingest_uploaded_file(
        self,
        *,
        raw_filename: str | None,
        content: bytes,
        embedding_model: str | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> IndexedDocumentSummary:
        """Validate and save an uploaded document, then index it immediately."""
        if not content:
            raise RAGPipelineError("Uploaded file is empty (0 bytes).")
        try:
            safe_name = sanitize_filename(raw_filename)
        except ValueError as exc:
            raise RAGPipelineError(str(exc)) from exc

        if safe_name.endswith(".pdf") and not content[:1024].lstrip().startswith(b"%PDF-"):
            raise RAGPipelineError(f"File '{safe_name}' does not have a valid PDF header.")
        if not safe_name.endswith(".pdf") and b"\x00" in content:
            raise RAGPipelineError(f"File '{safe_name}' contains binary bytes and cannot be loaded as text.")

        target = (self.config.documents_dir / safe_name).resolve()
        if self.config.documents_dir.resolve() not in target.parents:
            raise RAGPipelineError("Invalid upload destination path.")

        previous_bytes = target.read_bytes() if target.exists() else None
        target.write_bytes(content)
        try:
            summaries = self.ensure_indexed(
                embedding_model=embedding_model,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except Exception:
            if previous_bytes is None:
                target.unlink(missing_ok=True)
            else:
                target.write_bytes(previous_bytes)
            raise

        for item in summaries:
            if item.filename == safe_name:
                return item
        raise RAGPipelineError(f"Document '{safe_name}' was saved but could not be indexed.")

    def delete_document(
        self,
        filename: str,
        *,
        embedding_model: str | None = None,
    ) -> bool:
        """Delete a document from data/documents/ and the vector index."""
        safe_name = sanitize_filename(filename)
        target = (self.config.documents_dir / safe_name).resolve()
        if self.config.documents_dir.resolve() not in target.parents:
            raise RAGPipelineError("Invalid document path.")

        existed = target.exists()
        if existed:
            target.unlink(missing_ok=True)
        self.ensure_indexed(embedding_model=embedding_model)
        return existed

    def list_documents(self, *, embedding_model: str | None = None) -> list[IndexedDocumentSummary]:
        """Return currently indexed document summaries."""
        emb_id, _ = self.llm_manager.get_embeddings(embedding_model)
        manifest = self._load_manifest(emb_id)
        return [
            IndexedDocumentSummary(
                filename=item["filename"],
                file_type=item["file_type"],
                sha256=item["sha256"],
                page_count=int(item["page_count"]),
                chunk_count=int(item["chunk_count"]),
                size_bytes=int(item["size_bytes"]),
            )
            for item in sorted(manifest.values(), key=lambda x: x["filename"])
        ]

    def retrieve(
        self,
        *,
        query: str,
        top_k: int = 4,
        score_threshold: float = 0.0,
        embedding_model: str | None = None,
        filenames: list[str] | None = None,
    ) -> tuple[str, list[dict[str, Any]], int]:
        """Embed query and retrieve top-K matching chunks from the persistent vector store."""
        cleaned_query = validate_user_query(query)
        if cleaned_query is None:
            raise RAGPipelineError("Query cannot be empty.")

        start = time.perf_counter()
        self.ensure_indexed(embedding_model=embedding_model)
        emb_id, embeddings = self.llm_manager.get_embeddings(embedding_model)
        index = self._vector_index(emb_id)
        if index.count() == 0:
            return emb_id, [], int((time.perf_counter() - start) * 1000)

        q_vec = embeddings.embed_query(cleaned_query)
        hits = index.search(
            query_vector=q_vec,
            top_k=top_k,
            score_threshold=score_threshold,
            filenames=filenames,
        )
        elapsed_ms = int((time.perf_counter() - start) * 1000)
        return emb_id, hits, elapsed_ms

    @staticmethod
    def _format_context(sources: list[dict[str, Any]]) -> str:
        blocks: list[str] = []
        for src in sources:
            loc = f"Page {src['page_number']}" if isinstance(src.get("page_number"), int) else "Text"
            blocks.append(
                f"[Source {src['source_index']}] {src['filename']} ({loc}, score {src['score']:.2f}):\n"
                f"{src['content']}"
            )
        return "\n\n---\n\n".join(blocks)

    def stream_answer(
        self,
        *,
        question: str,
        chat_history: list[dict[str, Any]] | None = None,
        model: str | None = None,
        embedding_model: str | None = None,
        top_k: int | None = None,
        score_threshold: float = 0.0,
        temperature: float = 0.2,
        filenames: list[str] | None = None,
    ) -> RAGStreamResult:
        """Retrieve relevant context and return a live token-streaming RAG generator."""
        cleaned = validate_user_query(question)
        if cleaned is None:
            raise RAGPipelineError("Please enter a non-empty question.")

        eff_k = top_k if top_k is not None else self.config.default_top_k
        emb_id, sources, retrieval_ms = self.retrieve(
            query=cleaned,
            top_k=eff_k,
            score_threshold=score_threshold,
            embedding_model=embedding_model,
            filenames=filenames,
        )
        target_model, chat_model = self.llm_manager.get_chat_model(
            model=model,
            temperature=temperature,
            streaming=True,
        )

        if not sources:
            fallback = (
                "I could not find sufficient information in the indexed documents to answer "
                "this question. Try uploading relevant `.pdf` or `.txt` documents or lowering the "
                "similarity threshold."
            )
            return RAGStreamResult(
                question=cleaned,
                model_used=target_model,
                embedding_model_used=emb_id,
                sources=[],
                token_stream=iter([fallback]),
                insufficient_context=True,
                retrieval_ms=retrieval_ms,
            )

        context_text = self._format_context(sources)
        history_msgs = build_chat_history_messages(chat_history or [])
        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", RAG_SYSTEM_PROMPT),
                MessagesPlaceholder(variable_name="chat_history"),
                (
                    "human",
                    "Retrieved Context Excerpts:\n{context}\n\n"
                    "Question: {question}\n\n"
                    "Answer clearly using the context excerpts and cite [Source N]:",
                ),
            ]
        )

        chain = prompt | chat_model

        def _token_generator() -> Iterator[str]:
            try:
                raw_stream = chain.stream(
                    {
                        "chat_history": history_msgs,
                        "context": context_text,
                        "question": cleaned,
                    }
                )
                yielded = False
                for delta in stream_text_chunks(raw_stream):
                    yielded = True
                    yield delta
                if not yielded:
                    yield "I could not generate a response from the selected model."
            except Exception as exc:
                raise RuntimeError(self.llm_manager.format_error(exc, model=target_model)) from exc

        return RAGStreamResult(
            question=cleaned,
            model_used=target_model,
            embedding_model_used=emb_id,
            sources=sources,
            token_stream=_token_generator(),
            insufficient_context=False,
            retrieval_ms=retrieval_ms,
        )

    def answer(self, **kwargs: Any) -> tuple[str, RAGStreamResult]:
        """Collect streamed RAG answer into a single string (convenient for CLI/tests)."""
        result = self.stream_answer(**kwargs)
        full_text = "".join(result.token_stream).strip()
        if any(p in full_text.lower() for p in _INSUFFICIENT_PHRASES):
            result.insufficient_context = True
        return full_text, result
