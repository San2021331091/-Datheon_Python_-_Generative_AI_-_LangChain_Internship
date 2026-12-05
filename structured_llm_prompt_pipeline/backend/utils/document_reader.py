"""Utilities for reading plain text and PDF document uploads."""

from __future__ import annotations

import io
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".pdf", ".json", ".csv", ".log"})
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB


class DocumentReadError(ValueError):
    """Raised when an uploaded file cannot be parsed into readable text."""


def extract_text_from_upload(filename: str, content: bytes) -> str:
    """Extract UTF-8 text from an uploaded text or PDF document."""
    if not content:
        raise DocumentReadError("Uploaded file is empty.")
    if len(content) > MAX_UPLOAD_BYTES:
        raise DocumentReadError(
            f"Uploaded file exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB."
        )

    suffix = Path(filename or "").suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise DocumentReadError(
            f"Unsupported file extension '{suffix}'. Supported formats: {supported}."
        )

    if suffix == ".pdf":
        return _extract_pdf_text(content)

    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            text = content.decode(encoding).strip()
            break
        except UnicodeDecodeError:
            continue
    else:
        raise DocumentReadError("Could not decode uploaded file as text.")

    if len(text) < 10:
        raise DocumentReadError("Extracted document text is too short to analyze.")
    return text


def _extract_pdf_text(content: bytes) -> str:
    """Extract text across all pages of an uploaded PDF file."""
    try:
        reader = PdfReader(io.BytesIO(content))
    except Exception as exc:
        raise DocumentReadError(f"Failed to read PDF document: {exc}") from exc

    pages: list[str] = []
    for page in reader.pages:
        page_text = (page.extract_text() or "").strip()
        if page_text:
            pages.append(page_text)

    combined = "\n\n".join(pages).strip()
    if len(combined) < 10:
        raise DocumentReadError(
            "PDF contains no extractable text (scanned image-only PDFs are not supported without OCR)."
        )
    return combined
