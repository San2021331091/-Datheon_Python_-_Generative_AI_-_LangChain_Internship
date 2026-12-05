"""Persistent LangChain vector stores (ChromaDB, FAISS, and SQLite+NumPy) and document catalog."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import uuid
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStore

from config import (
    SUPPORTED_VECTOR_STORES,
    Settings,
    VectorStoreType,
    detect_runtime_capabilities,
    get_settings,
)
from schemas.api_schema import ChunkRecord, IndexedDocumentInfo, RetrievedChunk, SearchStrategy
from services.embeddings import EmbeddingFactory


class VectorStoreError(RuntimeError):
    """Raised when vector store indexing, retrieval, or deletion fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 500,
        error_code: str = "vector_store_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


def _sanitize_profile(name: str) -> str:
    return "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in name)


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(1.0, float(value))), 4)


def _cosine_mmr_indices(
    query_vec: np.ndarray,
    candidate_vecs: np.ndarray,
    *,
    k: int,
    lambda_mult: float = 0.5,
) -> list[int]:
    """Select diverse top-k indices using Maximum Marginal Relevance (MMR)."""
    if len(candidate_vecs) == 0 or k <= 0:
        return []
    k = min(k, len(candidate_vecs))
    query_sims = candidate_vecs @ query_vec
    best_first = int(np.argmax(query_sims))
    selected = [best_first]
    selected_set = {best_first}

    while len(selected) < k:
        best_idx = -1
        best_mmr = -float("inf")
        selected_matrix = candidate_vecs[selected]
        for idx in range(len(candidate_vecs)):
            if idx in selected_set:
                continue
            redundancy = float(np.max(selected_matrix @ candidate_vecs[idx]))
            mmr_score = lambda_mult * float(query_sims[idx]) - (1.0 - lambda_mult) * redundancy
            if mmr_score > best_mmr:
                best_mmr = mmr_score
                best_idx = idx
        if best_idx < 0:
            break
        selected.append(best_idx)
        selected_set.add(best_idx)
    return selected


def _matches_filter(metadata: dict[str, Any], where: dict[str, Any] | Callable[[dict[str, Any]], bool] | None) -> bool:
    if where is None:
        return True
    if callable(where):
        return bool(where(metadata))
    for key, condition in where.items():
        val = metadata.get(key)
        if isinstance(condition, dict) and "$in" in condition:
            if val not in condition["$in"]:
                return False
        elif val != condition:
            return False
    return True


class SQLiteNumpyVectorStore(VectorStore):
    """Persistent LangChain VectorStore backed by SQLite metadata storage and NumPy cosine search."""

    def __init__(self, *, persist_directory: Path, embedding: Embeddings) -> None:
        self.persist_directory = persist_directory
        self.persist_directory.mkdir(parents=True, exist_ok=True)
        self.db_path = self.persist_directory / "vectors.sqlite3"
        self._embedding = embedding
        self._lock = threading.RLock()
        self._init_schema()

    @property
    def embeddings(self) -> Embeddings:
        return self._embedding

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(str(self.db_path), check_same_thread=False)

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    content TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    embedding BLOB NOT NULL,
                    dim INTEGER NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_chunks_document_id ON chunks(document_id)"
            )
            conn.commit()

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: list[dict[str, Any]] | None = None,
        *,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> list[str]:
        text_list = list(texts)
        if not text_list:
            return []

        meta_list = metadatas or [{} for _ in text_list]
        id_list = ids or [str(uuid.uuid4()) for _ in text_list]
        vectors = self._embedding.embed_documents(text_list)

        rows: list[tuple[str, str, str, str, bytes, int]] = []
        for chunk_id, text, meta, vec in zip(id_list, text_list, meta_list, vectors):
            arr = np.asarray(vec, dtype=np.float32)
            norm = float(np.linalg.norm(arr))
            if norm > 0.0:
                arr = arr / norm
            doc_id = str(meta.get("document_id") or "")
            rows.append(
                (
                    chunk_id,
                    doc_id,
                    text,
                    json.dumps(meta, ensure_ascii=False),
                    arr.tobytes(),
                    int(arr.shape[0]),
                )
            )

        with self._lock, self._connect() as conn:
            conn.executemany(
                """
                INSERT OR REPLACE INTO chunks (id, document_id, content, metadata_json, embedding, dim)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                rows,
            )
            conn.commit()
        return id_list

    def delete(self, ids: list[str] | None = None, **kwargs: Any) -> bool:
        if not ids:
            return True
        placeholders = ",".join("?" for _ in ids)
        with self._lock, self._connect() as conn:
            conn.execute(f"DELETE FROM chunks WHERE id IN ({placeholders})", list(ids))
            conn.commit()
        return True

    def delete_by_document_id(self, document_id: str) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute("DELETE FROM chunks WHERE document_id = ?", (document_id,))
            conn.commit()
            return int(cur.rowcount or 0)

    def count(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()
            return int(row[0]) if row else 0

    def get_document_chunks(self, document_id: str) -> list[Document]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT content, metadata_json FROM chunks WHERE document_id = ?",
                (document_id,),
            ).fetchall()
        docs = [Document(page_content=content, metadata=json.loads(meta_json)) for content, meta_json in rows]
        docs.sort(key=lambda d: int(d.metadata.get("chunk_index", 0)))
        return docs

    def _load_candidates(
        self,
        where: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
    ) -> tuple[list[Document], np.ndarray]:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT content, metadata_json, embedding, dim FROM chunks"
            ).fetchall()

        docs: list[Document] = []
        vecs: list[np.ndarray] = []
        for content, meta_json, blob, dim in rows:
            meta = json.loads(meta_json)
            if not _matches_filter(meta, where):
                continue
            arr = np.frombuffer(blob, dtype=np.float32, count=dim).copy()
            docs.append(Document(page_content=content, metadata=meta))
            vecs.append(arr)

        if not vecs:
            return [], np.empty((0, 0), dtype=np.float32)
        return docs, np.vstack(vecs)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> list[Document]:
        return [doc for doc, _ in self.similarity_search_with_relevance_scores(query, k=k, **kwargs)]

    def similarity_search_with_relevance_scores(
        self,
        query: str,
        k: int = 4,
        *,
        filter: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
        **kwargs: Any,
    ) -> list[tuple[Document, float]]:
        docs, matrix = self._load_candidates(filter)
        if not docs:
            return []

        q_arr = np.asarray(self._embedding.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm

        sims = matrix @ q_arr
        order = np.argsort(-sims)[:k]
        return [(docs[int(idx)], _clamp_score(float(sims[int(idx)]))) for idx in order]

    def max_marginal_relevance_search_with_scores(
        self,
        query: str,
        *,
        k: int = 4,
        fetch_k: int = 20,
        lambda_mult: float = 0.5,
        filter: dict[str, Any] | Callable[[dict[str, Any]], bool] | None = None,
    ) -> list[tuple[Document, float]]:
        docs, matrix = self._load_candidates(filter)
        if not docs:
            return []

        q_arr = np.asarray(self._embedding.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm

        sims = matrix @ q_arr
        top_fetch = np.argsort(-sims)[: max(k, fetch_k)]
        cand_docs = [docs[int(i)] for i in top_fetch]
        cand_vecs = matrix[top_fetch]
        cand_sims = sims[top_fetch]

        chosen = _cosine_mmr_indices(q_arr, cand_vecs, k=k, lambda_mult=lambda_mult)
        return [(cand_docs[i], _clamp_score(float(cand_sims[i]))) for i in chosen]

    @classmethod
    def from_texts(
        cls,
        texts: list[str],
        embedding: Embeddings,
        metadatas: list[dict[str, Any]] | None = None,
        *,
        persist_directory: Path,
        ids: list[str] | None = None,
        **kwargs: Any,
    ) -> "SQLiteNumpyVectorStore":
        store = cls(persist_directory=persist_directory, embedding=embedding)
        store.add_texts(texts, metadatas=metadatas, ids=ids)
        return store


class VectorStoreManager:
    """Coordinate persistent ChromaDB, FAISS, and SQLite+NumPy stores alongside document metadata."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedding_factory: EmbeddingFactory | None = None,
        capabilities_override: dict[str, tuple[bool, str | None]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedding_factory = embedding_factory or EmbeddingFactory(settings=self.settings)
        self._capabilities_override = capabilities_override
        self._lock = threading.RLock()
        self._stores: dict[tuple[str, str], Any] = {}
        self.settings.data_dir.mkdir(parents=True, exist_ok=True)
        self.settings.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.settings.vectorstores_dir.mkdir(parents=True, exist_ok=True)

    def get_capabilities(self) -> dict[str, tuple[bool, str | None]]:
        if self._capabilities_override is not None:
            return self._capabilities_override
        return detect_runtime_capabilities()

    def resolve_vector_store(self, requested: VectorStoreType | None = None) -> VectorStoreType:
        target: VectorStoreType = requested or self.settings.default_vector_store
        supported = {item["id"] for item in SUPPORTED_VECTOR_STORES}
        if target not in supported:
            raise VectorStoreError(
                f"Unsupported vector store '{target}'.",
                status_code=400,
                error_code="unsupported_vector_store",
            )
        caps = self.get_capabilities()
        ok, reason = caps.get(target, (False, "Unavailable"))
        if not ok:
            raise VectorStoreError(
                f"Vector store '{target}' is unavailable on this host ({reason}). "
                "Please select an available vector store such as 'sqlite_numpy'.",
                status_code=503,
                error_code="vector_store_unavailable",
            )
        return target

    def _store_dir(self, backend: VectorStoreType, embedding_model: str) -> Path:
        return self.settings.vectorstores_dir / backend / _sanitize_profile(embedding_model)

    def _load_catalog(self) -> list[dict[str, Any]]:
        if not self.settings.catalog_path.exists():
            return []
        try:
            raw = json.loads(self.settings.catalog_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, list) else []
        except (OSError, json.JSONDecodeError):
            return []

    def _save_catalog(self, entries: list[dict[str, Any]]) -> None:
        tmp_path = self.settings.catalog_path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(entries, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp_path.replace(self.settings.catalog_path)

    @staticmethod
    def _to_doc_info(entry: dict[str, Any]) -> IndexedDocumentInfo:
        return IndexedDocumentInfo(
            document_id=entry["document_id"],
            filename=entry["filename"],
            file_type=entry["file_type"],
            file_size_bytes=int(entry["file_size_bytes"]),
            page_count=int(entry["page_count"]),
            chunk_count=int(entry["chunk_count"]),
            chunk_size=int(entry["chunk_size"]),
            chunk_overlap=int(entry["chunk_overlap"]),
            vector_store=entry["vector_store"],
            embedding_model=entry["embedding_model"],
            uploaded_at=entry["uploaded_at"],
            preview_text=entry.get("preview_text", ""),
        )

    def list_documents(
        self,
        *,
        vector_store: VectorStoreType | None = None,
        embedding_model: str | None = None,
    ) -> list[IndexedDocumentInfo]:
        with self._lock:
            entries = self._load_catalog()
            filtered = []
            for entry in entries:
                if vector_store and entry.get("vector_store") != vector_store:
                    continue
                if embedding_model and entry.get("embedding_model") != embedding_model:
                    continue
                filtered.append(self._to_doc_info(entry))
            return filtered

    def get_document_entry(self, document_id: str) -> dict[str, Any]:
        with self._lock:
            for entry in self._load_catalog():
                if entry.get("document_id") == document_id:
                    return entry
        raise VectorStoreError(
            f"Document '{document_id}' was not found in the knowledge base.",
            status_code=404,
            error_code="document_not_found",
        )

    def _get_or_open_store(
        self,
        *,
        backend: VectorStoreType,
        embedding_model: str,
        create_if_missing: bool = True,
    ) -> Any:
        emb_id, embeddings = self.embedding_factory.get_embeddings(embedding_model)
        cache_key = (backend, emb_id)
        if cache_key in self._stores:
            return self._stores[cache_key]

        store_dir = self._store_dir(backend, emb_id)

        if backend == "sqlite_numpy":
            if not create_if_missing and not (store_dir / "vectors.sqlite3").exists():
                return None
            store = SQLiteNumpyVectorStore(persist_directory=store_dir, embedding=embeddings)
            self._stores[cache_key] = store
            return store

        if backend == "chromadb":
            from langchain_chroma import Chroma

            if not create_if_missing and not store_dir.exists():
                return None
            store_dir.mkdir(parents=True, exist_ok=True)
            store = Chroma(
                collection_name="rag_documents",
                embedding_function=embeddings,
                persist_directory=str(store_dir),
                collection_configuration={"hnsw": {"space": "cosine"}},
            )
            self._stores[cache_key] = store
            return store

        if backend == "faiss":
            from langchain_community.vectorstores import FAISS

            if not (store_dir / "index.faiss").exists():
                return None
            store = FAISS.load_local(
                str(store_dir),
                embeddings,
                allow_dangerous_deserialization=True,
            )
            self._stores[cache_key] = store
            return store

        raise VectorStoreError(
            f"Unsupported vector store '{backend}'.",
            status_code=400,
            error_code="unsupported_vector_store",
        )

    def add_document_chunks(
        self,
        *,
        document_id: str,
        filename: str,
        file_type: str,
        file_size_bytes: int,
        page_count: int,
        chunk_size: int,
        chunk_overlap: int,
        uploaded_at: str,
        preview_text: str,
        stored_path: Path | None,
        chunks: list[Document],
        vector_store: VectorStoreType | None = None,
        embedding_model: str | None = None,
    ) -> IndexedDocumentInfo:
        backend = self.resolve_vector_store(vector_store)
        emb_id, embeddings = self.embedding_factory.get_embeddings(embedding_model)
        chunk_ids = [str(chunk.metadata["chunk_id"]) for chunk in chunks]

        with self._lock:
            store_dir = self._store_dir(backend, emb_id)
            if backend == "faiss":
                from langchain_community.vectorstores import FAISS
                from langchain_community.vectorstores.utils import DistanceStrategy

                existing = self._get_or_open_store(
                    backend="faiss",
                    embedding_model=emb_id,
                    create_if_missing=False,
                )
                if existing is None:
                    store_dir.mkdir(parents=True, exist_ok=True)
                    store = FAISS.from_documents(
                        chunks,
                        embeddings,
                        ids=chunk_ids,
                        distance_strategy=DistanceStrategy.EUCLIDEAN_DISTANCE,
                    )
                    self._stores[(backend, emb_id)] = store
                else:
                    store = existing
                    store.add_documents(chunks, ids=chunk_ids)
                store.save_local(str(store_dir))
            else:
                store = self._get_or_open_store(
                    backend=backend,
                    embedding_model=emb_id,
                    create_if_missing=True,
                )
                store.add_documents(chunks, ids=chunk_ids)

            catalog = self._load_catalog()
            entry = {
                "document_id": document_id,
                "filename": filename,
                "file_type": file_type,
                "file_size_bytes": file_size_bytes,
                "page_count": page_count,
                "chunk_count": len(chunks),
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
                "vector_store": backend,
                "embedding_model": emb_id,
                "uploaded_at": uploaded_at,
                "preview_text": preview_text,
                "stored_path": str(stored_path) if stored_path else None,
                "chunk_ids": chunk_ids,
            }
            catalog.append(entry)
            self._save_catalog(catalog)
            return self._to_doc_info(entry)

    def search(
        self,
        *,
        query: str,
        top_k: int = 4,
        score_threshold: float | None = None,
        search_type: SearchStrategy = "similarity",
        vector_store: VectorStoreType | None = None,
        embedding_model: str | None = None,
        document_ids: list[str] | None = None,
    ) -> tuple[VectorStoreType, str, list[RetrievedChunk]]:
        backend = self.resolve_vector_store(vector_store)
        emb_id, embeddings = self.embedding_factory.get_embeddings(embedding_model)

        with self._lock:
            matching_docs = self.list_documents(vector_store=backend, embedding_model=emb_id)
            if document_ids:
                allowed = set(document_ids)
                matching_docs = [d for d in matching_docs if d.document_id in allowed]
            if not matching_docs:
                raise VectorStoreError(
                    f"No indexed documents were found for vector store '{backend}' and embedding model '{emb_id}'. "
                    "Please upload and index at least one document first.",
                    status_code=400,
                    error_code="no_documents_indexed",
                )

            store = self._get_or_open_store(
                backend=backend,
                embedding_model=emb_id,
                create_if_missing=False,
            )
            if store is None:
                raise VectorStoreError(
                    "Vector store index is empty. Please upload documents first.",
                    status_code=400,
                    error_code="no_documents_indexed",
                )

            results_with_scores = self._execute_backend_search(
                backend=backend,
                store=store,
                embeddings=embeddings,
                query=query,
                top_k=top_k,
                search_type=search_type,
                document_ids=document_ids,
            )

        retrieved: list[RetrievedChunk] = []
        for doc, raw_score in results_with_scores:
            score = _clamp_score(raw_score)
            if score_threshold is not None and score < score_threshold:
                continue
            meta = dict(doc.metadata or {})
            page_num = meta.get("page_number")
            retrieved.append(
                RetrievedChunk(
                    source_index=len(retrieved) + 1,
                    chunk_id=str(meta.get("chunk_id") or ""),
                    document_id=str(meta.get("document_id") or ""),
                    filename=str(meta.get("filename") or meta.get("source") or "document"),
                    page_number=int(page_num) if isinstance(page_num, int) else None,
                    chunk_index=int(meta.get("chunk_index", 0)),
                    score=score,
                    content=doc.page_content,
                    metadata=meta,
                )
            )
        return backend, emb_id, retrieved

    def _execute_backend_search(
        self,
        *,
        backend: VectorStoreType,
        store: Any,
        embeddings: Embeddings,
        query: str,
        top_k: int,
        search_type: SearchStrategy,
        document_ids: list[str] | None,
    ) -> list[tuple[Document, float]]:
        if backend == "sqlite_numpy":
            where_filter = (
                {"document_id": {"$in": document_ids}}
                if document_ids
                else None
            )
            if search_type == "mmr":
                return store.max_marginal_relevance_search_with_scores(
                    query,
                    k=top_k,
                    fetch_k=max(top_k * 4, 20),
                    filter=where_filter,
                )
            return store.similarity_search_with_relevance_scores(
                query,
                k=top_k,
                filter=where_filter,
            )

        if backend == "chromadb":
            where_filter = None
            if document_ids:
                where_filter = (
                    {"document_id": document_ids[0]}
                    if len(document_ids) == 1
                    else {"document_id": {"$in": document_ids}}
                )
            fetch_k = max(top_k * 4, 20) if search_type == "mmr" else top_k
            raw_hits = store.similarity_search_with_score(query, k=fetch_k, filter=where_filter)
            scored = [(doc, _clamp_score(1.0 - float(dist))) for doc, dist in raw_hits]
            if search_type == "mmr" and len(scored) > 1:
                return self._rerank_mmr_with_embeddings(
                    embeddings=embeddings,
                    query=query,
                    candidates=scored,
                    k=top_k,
                )
            return scored[:top_k]

        if backend == "faiss":
            filter_fn = (
                (lambda meta: meta.get("document_id") in set(document_ids))
                if document_ids
                else None
            )
            fetch_k = max(top_k * 4, 20) if search_type == "mmr" else top_k
            raw_hits = store.similarity_search_with_score(
                query,
                k=fetch_k,
                filter=filter_fn,
                fetch_k=max(fetch_k * 4, 40),
            )
            # Unit L2-normalized vectors satisfy ||u - v||^2 = 2 - 2*cos(theta).
            scored = [(doc, _clamp_score(1.0 - float(dist) / 2.0)) for doc, dist in raw_hits]
            if search_type == "mmr" and len(scored) > 1:
                return self._rerank_mmr_with_embeddings(
                    embeddings=embeddings,
                    query=query,
                    candidates=scored,
                    k=top_k,
                )
            return scored[:top_k]

        raise VectorStoreError(f"Unsupported backend '{backend}'.", status_code=400)

    @staticmethod
    def _rerank_mmr_with_embeddings(
        *,
        embeddings: Embeddings,
        query: str,
        candidates: list[tuple[Document, float]],
        k: int,
    ) -> list[tuple[Document, float]]:
        q_arr = np.asarray(embeddings.embed_query(query), dtype=np.float32)
        q_norm = float(np.linalg.norm(q_arr))
        if q_norm > 0.0:
            q_arr = q_arr / q_norm
        cand_vecs = np.asarray(
            embeddings.embed_documents([doc.page_content for doc, _ in candidates]),
            dtype=np.float32,
        )
        norms = np.linalg.norm(cand_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        cand_vecs = cand_vecs / norms
        chosen = _cosine_mmr_indices(q_arr, cand_vecs, k=k, lambda_mult=0.5)
        return [candidates[i] for i in chosen]

    def get_document_chunks(self, document_id: str) -> tuple[IndexedDocumentInfo, list[ChunkRecord]]:
        with self._lock:
            entry = self.get_document_entry(document_id)
            doc_info = self._to_doc_info(entry)
            backend: VectorStoreType = entry["vector_store"]
            emb_id: str = entry["embedding_model"]

            caps = self.get_capabilities()
            if not caps.get(backend, (False, None))[0]:
                raise VectorStoreError(
                    f"Cannot read chunks from unavailable backend '{backend}'.",
                    status_code=503,
                    error_code="vector_store_unavailable",
                )

            store = self._get_or_open_store(
                backend=backend,
                embedding_model=emb_id,
                create_if_missing=False,
            )
            if store is None:
                return doc_info, []

            docs: list[Document] = []
            if backend == "sqlite_numpy":
                docs = store.get_document_chunks(document_id)
            elif backend == "chromadb":
                raw = store._collection.get(
                    where={"document_id": document_id},
                    include=["documents", "metadatas"],
                )
                for text, meta in zip(raw.get("documents") or [], raw.get("metadatas") or []):
                    docs.append(Document(page_content=text, metadata=dict(meta or {})))
                docs.sort(key=lambda d: int(d.metadata.get("chunk_index", 0)))
            elif backend == "faiss":
                for doc in getattr(store.docstore, "_dict", {}).values():
                    if isinstance(doc, Document) and doc.metadata.get("document_id") == document_id:
                        docs.append(doc)
                docs.sort(key=lambda d: int(d.metadata.get("chunk_index", 0)))

            records = [
                ChunkRecord(
                    chunk_id=str(doc.metadata.get("chunk_id") or ""),
                    document_id=document_id,
                    filename=str(doc.metadata.get("filename") or doc_info.filename),
                    page_number=(
                        int(doc.metadata["page_number"])
                        if isinstance(doc.metadata.get("page_number"), int)
                        else None
                    ),
                    chunk_index=int(doc.metadata.get("chunk_index", 0)),
                    char_count=len(doc.page_content),
                    content=doc.page_content,
                    metadata=dict(doc.metadata or {}),
                )
                for doc in docs
            ]
            return doc_info, records

    def delete_document(self, document_id: str) -> tuple[str, int]:
        with self._lock:
            catalog = self._load_catalog()
            target_idx = None
            target_entry = None
            for idx, entry in enumerate(catalog):
                if entry.get("document_id") == document_id:
                    target_idx = idx
                    target_entry = entry
                    break
            if target_idx is None or target_entry is None:
                raise VectorStoreError(
                    f"Document '{document_id}' was not found in the knowledge base.",
                    status_code=404,
                    error_code="document_not_found",
                )

            backend: VectorStoreType = target_entry["vector_store"]
            emb_id: str = target_entry["embedding_model"]
            chunk_ids: list[str] = list(target_entry.get("chunk_ids") or [])
            chunk_count = int(target_entry.get("chunk_count", len(chunk_ids)))

            caps = self.get_capabilities()
            if caps.get(backend, (False, None))[0]:
                store = self._get_or_open_store(
                    backend=backend,
                    embedding_model=emb_id,
                    create_if_missing=False,
                )
                if store is not None:
                    if backend == "sqlite_numpy":
                        store.delete_by_document_id(document_id)
                    elif backend == "chromadb" and chunk_ids:
                        store.delete(ids=chunk_ids)
                    elif backend == "faiss" and chunk_ids:
                        existing_ids = set(getattr(store, "index_to_docstore_id", {}).values())
                        ids_to_remove = [cid for cid in chunk_ids if cid in existing_ids]
                        if ids_to_remove:
                            store.delete(ids=ids_to_remove)
                        store_dir = self._store_dir(backend, emb_id)
                        if getattr(store.index, "ntotal", 0) == 0:
                            shutil.rmtree(store_dir, ignore_errors=True)
                            self._stores.pop((backend, emb_id), None)
                        else:
                            store.save_local(str(store_dir))

            stored_path_raw = target_entry.get("stored_path")
            if stored_path_raw:
                stored_path = Path(stored_path_raw).resolve()
                if self.settings.uploads_dir.resolve() in stored_path.parents and stored_path.exists():
                    stored_path.unlink(missing_ok=True)

            catalog.pop(target_idx)
            self._save_catalog(catalog)
            return str(target_entry["filename"]), chunk_count

    def clear_knowledge_base(
        self,
        *,
        vector_store: VectorStoreType | None = None,
    ) -> tuple[int, int]:
        with self._lock:
            catalog = self._load_catalog()
            if vector_store is None:
                docs_removed = len(catalog)
                chunks_removed = sum(int(e.get("chunk_count", 0)) for e in catalog)
                for entry in catalog:
                    stored_path_raw = entry.get("stored_path")
                    if stored_path_raw:
                        p = Path(stored_path_raw).resolve()
                        if self.settings.uploads_dir.resolve() in p.parents and p.exists():
                            p.unlink(missing_ok=True)
                self._stores.clear()
                shutil.rmtree(self.settings.vectorstores_dir, ignore_errors=True)
                self.settings.vectorstores_dir.mkdir(parents=True, exist_ok=True)
                self._save_catalog([])
                return docs_removed, chunks_removed

            kept: list[dict[str, Any]] = []
            docs_removed = 0
            chunks_removed = 0
            for entry in catalog:
                if entry.get("vector_store") == vector_store:
                    docs_removed += 1
                    chunks_removed += int(entry.get("chunk_count", 0))
                    stored_path_raw = entry.get("stored_path")
                    if stored_path_raw:
                        p = Path(stored_path_raw).resolve()
                        if self.settings.uploads_dir.resolve() in p.parents and p.exists():
                            p.unlink(missing_ok=True)
                else:
                    kept.append(entry)

            for key in [k for k in self._stores if k[0] == vector_store]:
                self._stores.pop(key, None)
            shutil.rmtree(self.settings.vectorstores_dir / vector_store, ignore_errors=True)
            self._save_catalog(kept)
            return docs_removed, chunks_removed
