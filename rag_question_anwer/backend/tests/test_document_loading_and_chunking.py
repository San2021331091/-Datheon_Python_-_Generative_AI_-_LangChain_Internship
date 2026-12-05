"""Tests for file security, LangChain document loaders, and recursive text splitting."""

from __future__ import annotations

from pathlib import Path

import pytest

from services.document_loader import DocumentLoadError, DocumentLoaderService
from services.text_splitter import RecursiveChunkerService, TextChunkingError
from utils.file_security import (
    FileSecurityError,
    sanitize_filename,
    validate_file_bytes,
    validate_file_type,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def test_filename_sanitization_and_type_validation() -> None:
    assert sanitize_filename("../../secret/My Report (v2).pdf") == "My_Report_v2.pdf"
    assert sanitize_filename("C:\\Users\\test\\notes.TXT") == "notes.txt"
    assert validate_file_type("notes.txt") == "txt"
    assert validate_file_type("report.pdf") == "pdf"

    with pytest.raises(FileSecurityError):
        sanitize_filename("")
    with pytest.raises(FileSecurityError):
        validate_file_type("malware.exe")
    with pytest.raises(FileSecurityError):
        validate_file_type("spreadsheet.xlsx")


def test_file_bytes_validation_rejects_empty_oversized_binary_and_bad_pdf() -> None:
    with pytest.raises(FileSecurityError) as empty_exc:
        validate_file_bytes(content=b"", file_type="txt", max_upload_bytes=1024, filename="a.txt")
    assert empty_exc.value.error_code == "empty_file"

    with pytest.raises(FileSecurityError) as size_exc:
        validate_file_bytes(content=b"a" * 200, file_type="txt", max_upload_bytes=100, filename="big.txt")
    assert size_exc.value.error_code == "file_too_large"

    with pytest.raises(FileSecurityError) as bin_exc:
        validate_file_bytes(content=b"abc\x00def", file_type="txt", max_upload_bytes=1024, filename="bin.txt")
    assert bin_exc.value.error_code == "binary_text_file"

    with pytest.raises(FileSecurityError) as pdf_exc:
        validate_file_bytes(content=b"NOT A PDF", file_type="pdf", max_upload_bytes=1024, filename="fake.pdf")
    assert pdf_exc.value.error_code == "invalid_pdf_header"


def test_pdf_loader_preserves_multipage_metadata() -> None:
    loader = DocumentLoaderService()
    pdf_path = EXAMPLES_DIR / "sample_quarterly_report.pdf"
    result = loader.load_file(
        file_path=pdf_path,
        document_id="doc_pdf_1",
        filename="sample_quarterly_report.pdf",
        file_type="pdf",
    )

    assert result.page_count == 3
    assert len(result.documents) == 3
    assert [d.metadata["page_number"] for d in result.documents] == [1, 2, 3]
    assert all(d.metadata["filename"] == "sample_quarterly_report.pdf" for d in result.documents)
    assert all(d.metadata["document_id"] == "doc_pdf_1" for d in result.documents)
    assert "48.6 million" in result.documents[0].page_content
    assert "Vector Search Engine v2" in result.documents[1].page_content
    assert "North America" in result.documents[2].page_content


def test_text_loader_handles_encodings_and_rejects_empty_text(tmp_path: Path) -> None:
    loader = DocumentLoaderService()

    latin_file = tmp_path / "latin.txt"
    latin_file.write_bytes("Café résumé details.\nSecond line.".encode("latin-1"))
    loaded = loader.load_file(
        file_path=latin_file,
        document_id="doc_txt_1",
        filename="latin.txt",
        file_type="txt",
    )
    assert loaded.page_count == 1
    assert loaded.documents[0].metadata["page_number"] is None
    assert "Café" in loaded.documents[0].page_content

    whitespace_file = tmp_path / "blank.txt"
    whitespace_file.write_text("   \n\t  ", encoding="utf-8")
    with pytest.raises(DocumentLoadError) as exc:
        loader.load_file(
            file_path=whitespace_file,
            document_id="doc_blank",
            filename="blank.txt",
            file_type="txt",
        )
    assert exc.value.error_code == "empty_extracted_text"


def test_recursive_chunker_respects_size_overlap_and_metadata() -> None:
    loader = DocumentLoaderService()
    loaded = loader.load_file(
        file_path=EXAMPLES_DIR / "sample_company_handbook.txt",
        document_id="doc_handbook",
        filename="sample_company_handbook.txt",
        file_type="txt",
    )

    splitter = RecursiveChunkerService()
    chunks = splitter.split_documents(loaded.documents, chunk_size=400, chunk_overlap=80)

    assert len(chunks) >= 3
    for idx, chunk in enumerate(chunks):
        assert len(chunk.page_content) <= 400
        assert chunk.metadata["document_id"] == "doc_handbook"
        assert chunk.metadata["filename"] == "sample_company_handbook.txt"
        assert chunk.metadata["chunk_index"] == idx
        assert chunk.metadata["chunk_id"] == f"doc_handbook::chunk_{idx}"

    with pytest.raises(TextChunkingError):
        splitter.split_documents(loaded.documents, chunk_size=200, chunk_overlap=200)
    with pytest.raises(TextChunkingError):
        splitter.split_documents(loaded.documents, chunk_size=50, chunk_overlap=10)
