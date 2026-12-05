"""Secure file upload validation, sanitization, and storage helpers."""

from __future__ import annotations

import re
import uuid
from pathlib import Path
from typing import Literal

ALLOWED_EXTENSIONS: dict[str, Literal["pdf", "txt"]] = {
    ".pdf": "pdf",
    ".txt": "txt",
}

_FILENAME_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


class FileSecurityError(ValueError):
    """Raised when an uploaded file fails security, format, or size validation."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 400,
        error_code: str = "invalid_file",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


def sanitize_filename(raw_filename: str | None) -> str:
    """Return a safe display filename stripped of directory traversal components."""
    if not raw_filename:
        raise FileSecurityError(
            "Uploaded file is missing a filename.",
            error_code="missing_filename",
        )
    # Reject null bytes and strip any Windows or POSIX directory path components.
    cleaned = raw_filename.replace("\x00", "").strip()
    base = Path(cleaned.replace("\\", "/")).name
    if not base or base in {".", ".."}:
        raise FileSecurityError(
            "Uploaded filename is invalid.",
            error_code="invalid_filename",
        )
    stem = _FILENAME_SAFE_RE.sub("_", Path(base).stem).strip("._-") or "document"
    suffix = Path(base).suffix.lower()
    return f"{stem[:100]}{suffix}"


def validate_file_type(filename: str) -> Literal["pdf", "txt"]:
    """Validate that the file extension is .pdf or .txt."""
    suffix = Path(filename).suffix.lower()
    file_type = ALLOWED_EXTENSIONS.get(suffix)
    if file_type is None:
        raise FileSecurityError(
            f"Unsupported file format '{suffix or 'unknown'}'. Only .pdf and .txt files are allowed.",
            status_code=415,
            error_code="unsupported_file_type",
        )
    return file_type


def validate_file_bytes(
    *,
    content: bytes,
    file_type: Literal["pdf", "txt"],
    max_upload_bytes: int,
    filename: str,
) -> None:
    """Validate file size, non-emptiness, and basic magic/text integrity."""
    if not content:
        raise FileSecurityError(
            f"File '{filename}' is empty (0 bytes).",
            status_code=400,
            error_code="empty_file",
        )
    if len(content) > max_upload_bytes:
        max_mb = max_upload_bytes // (1024 * 1024)
        raise FileSecurityError(
            f"File '{filename}' exceeds the maximum allowed upload size of {max_mb} MB.",
            status_code=413,
            error_code="file_too_large",
        )

    if file_type == "pdf":
        # Allow minor leading whitespace/BOM before %PDF- header if present.
        header_window = content[:1024].lstrip()
        if not header_window.startswith(b"%PDF-"):
            raise FileSecurityError(
                f"File '{filename}' has a .pdf extension but does not appear to be a valid PDF document.",
                status_code=400,
                error_code="invalid_pdf_header",
            )
    elif file_type == "txt":
        if b"\x00" in content:
            raise FileSecurityError(
                f"File '{filename}' contains binary null bytes and cannot be processed as plain text.",
                status_code=400,
                error_code="binary_text_file",
            )


def persist_uploaded_bytes(
    *,
    uploads_dir: Path,
    document_id: str,
    safe_filename: str,
    content: bytes,
) -> Path:
    """Persist validated upload bytes inside a scoped uploads directory."""
    uploads_dir.mkdir(parents=True, exist_ok=True)
    storage_name = f"{document_id}_{uuid.uuid4().hex[:8]}_{safe_filename}"
    target = (uploads_dir / storage_name).resolve()
    if uploads_dir.resolve() not in target.parents:
        raise FileSecurityError(
            "Resolved upload path escapes storage boundary.",
            status_code=400,
            error_code="unsafe_path",
        )
    target.write_bytes(content)
    return target
