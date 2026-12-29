"""Document loading and text extraction using LangChain document loaders."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


class DocumentLoadError(RuntimeError):
    """Raised when document loading or text extraction fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_code: str = "document_load_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


@dataclass(frozen=True)
class LoadedDocumentResult:
    """Extracted LangChain documents and summary metadata for a single file."""

    document_id: str
    filename: str
    file_type: Literal["pdf", "txt"]
    file_size_bytes: int
    page_count: int
    uploaded_at: str
    preview_text: str
    documents: list[Document]


class DocumentLoaderService:
    """Load PDF and TXT files via LangChain PyPDFLoader and TextLoader."""

    TEXT_ENCODINGS: tuple[str, ...] = ("utf-8", "utf-8-sig", "cp1252", "latin-1")

    def load_file(
        self,
        *,
        file_path: Path,
        document_id: str,
        filename: str,
        file_type: Literal["pdf", "txt"],
        file_size_bytes: int | None = None,
    ) -> LoadedDocumentResult:
        """Load a validated PDF or TXT file and enrich metadata on every page."""
        if not file_path.exists() or not file_path.is_file():
            raise DocumentLoadError(
                f"Document file '{filename}' could not be located on disk.",
                status_code=404,
                error_code="file_not_found",
            )

        actual_size = file_size_bytes if file_size_bytes is not None else file_path.stat().st_size
        uploaded_at = datetime.now(timezone.utc).isoformat()

        if file_type == "pdf":
            raw_docs = self._load_pdf(file_path=file_path, filename=filename)
        elif file_type == "txt":
            raw_docs = self._load_text(file_path=file_path, filename=filename)
        else:
            raise DocumentLoadError(
                f"Unsupported document type '{file_type}'.",
                status_code=415,
                error_code="unsupported_file_type",
            )

        non_empty_docs: list[Document] = []
        total_pages = len(raw_docs) if file_type == "pdf" else 1

        for idx, doc in enumerate(raw_docs):
            cleaned_text = (doc.page_content or "").replace("\x00", "").strip()
            if not cleaned_text:
                continue

            metadata = dict(doc.metadata or {})
            raw_page = metadata.get("page")
            if file_type == "pdf":
                page_number = int(raw_page) + 1 if isinstance(raw_page, int) else idx + 1
                metadata["page"] = page_number - 1
                metadata["page_number"] = page_number
            else:
                metadata.pop("page", None)
                metadata["page_number"] = None

            metadata["document_id"] = document_id
            metadata["filename"] = filename
            metadata["source"] = filename
            metadata["file_type"] = file_type
            metadata["total_pages"] = total_pages
            metadata["uploaded_at"] = uploaded_at

            non_empty_docs.append(Document(page_content=cleaned_text, metadata=metadata))

        if not non_empty_docs:
            raise DocumentLoadError(
                f"No extractable text was found in '{filename}'. "
                "If this is a scanned PDF without embedded text, please upload a text-searchable PDF or .txt file.",
                status_code=422,
                error_code="empty_extracted_text",
            )

        combined_preview = "\n\n".join(doc.page_content for doc in non_empty_docs)[:600]
        return LoadedDocumentResult(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            file_size_bytes=actual_size,
            page_count=total_pages,
            uploaded_at=uploaded_at,
            preview_text=combined_preview,
            documents=non_empty_docs,
        )

    def _load_pdf(self, *, file_path: Path, filename: str) -> list[Document]:
        """Extract pages from a PDF file using LangChain's PyPDFLoader."""
        try:
            loader = PyPDFLoader(str(file_path))
            return loader.load()
        except Exception as exc:
            lowered = str(exc).lower()
            if "cryptography" in lowered or "password" in lowered or "encrypted" in lowered:
                raise DocumentLoadError(
                    f"PDF '{filename}' appears password-protected or encrypted and cannot be extracted.",
                    status_code=422,
                    error_code="encrypted_pdf",
                ) from exc
            raise DocumentLoadError(
                f"Failed to parse PDF '{filename}': {exc}",
                status_code=400,
                error_code="corrupted_pdf",
            ) from exc

    def _load_text(self, *, file_path: Path, filename: str) -> list[Document]:
        """Extract text from a plain-text file using LangChain's TextLoader."""
        last_error: Exception | None = None
        for encoding in self.TEXT_ENCODINGS:
            try:
                loader = TextLoader(str(file_path), encoding=encoding)
                return loader.load()
            except UnicodeDecodeError as exc:
                last_error = exc
                continue
            except Exception as exc:
                # TextLoader wraps decode failures in a generic error; try next encoding.
                last_error = exc
                continue

        raise DocumentLoadError(
            f"Failed to read text document '{filename}': {last_error or 'decoding error'}",
            status_code=400,
            error_code="text_decode_error",
        )
