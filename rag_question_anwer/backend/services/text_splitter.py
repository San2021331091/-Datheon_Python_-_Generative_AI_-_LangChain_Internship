"""Recursive text splitting service using LangChain's RecursiveCharacterTextSplitter."""

from __future__ import annotations

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


class TextChunkingError(ValueError):
    """Raised when chunking configuration is invalid or yields no chunks."""


class RecursiveChunkerService:
    """Split extracted LangChain documents into overlapping semantic chunks."""

    DEFAULT_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", " ", "")

    def split_documents(
        self,
        documents: list[Document],
        *,
        chunk_size: int = 1000,
        chunk_overlap: int = 200,
    ) -> list[Document]:
        """Split documents while preserving source metadata and assigning chunk IDs."""
        if not documents:
            raise TextChunkingError("Cannot chunk an empty document collection.")
        if chunk_size < 100 or chunk_size > 8000:
            raise TextChunkingError("chunk_size must be between 100 and 8000 characters.")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise TextChunkingError(
                "chunk_overlap must be >= 0 and strictly less than chunk_size."
            )

        splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=list(self.DEFAULT_SEPARATORS),
            length_function=len,
            is_separator_regex=False,
        )

        split_docs = splitter.split_documents(documents)
        cleaned_chunks: list[Document] = []
        per_doc_counter: dict[str, int] = {}

        for doc in split_docs:
            text = (doc.page_content or "").strip()
            if not text:
                continue

            metadata = dict(doc.metadata or {})
            doc_id = str(metadata.get("document_id") or "doc")
            chunk_index = per_doc_counter.get(doc_id, 0)
            per_doc_counter[doc_id] = chunk_index + 1

            metadata["chunk_index"] = chunk_index
            metadata["chunk_id"] = f"{doc_id}::chunk_{chunk_index}"
            metadata["chunk_char_count"] = len(text)
            metadata["chunk_size"] = chunk_size
            metadata["chunk_overlap"] = chunk_overlap

            # Ensure primitive metadata types for strict vector store compatibility (ChromaDB).
            if metadata.get("page_number") is None:
                metadata.pop("page_number", None)

            cleaned_chunks.append(Document(page_content=text, metadata=metadata))

        if not cleaned_chunks:
            raise TextChunkingError("Document splitting produced zero non-empty chunks.")

        return cleaned_chunks
