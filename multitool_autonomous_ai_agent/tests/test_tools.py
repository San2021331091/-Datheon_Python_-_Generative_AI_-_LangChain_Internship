from __future__ import annotations

from pathlib import Path

import pytest

from tools import ToolInputError, calculate_expression, read_workspace_file


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        ("125 * 8", "1000"),
        ("(10 + 2) / 3", "4"),
        ("sqrt(81) + pi", repr(9 + 3.141592653589793)),
        ("2 ** 3 ** 2", "512"),
    ],
)
def test_calculator_accepts_supported_arithmetic(
    expression: str,
    expected: str,
) -> None:
    assert calculate_expression(expression) == expected


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('whoami')",
        "open('secret.txt')",
        "math.sqrt(4)",
        "[x for x in (1, 2)]",
        "1 / 0",
        "2 ** 101",
        "round(1.2, 1000000000)",
        "True + 1",
    ],
)
def test_calculator_rejects_unsafe_or_invalid_expressions(expression: str) -> None:
    with pytest.raises(ToolInputError):
        calculate_expression(expression)


def test_file_reader_returns_utf8_text_from_workspace(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("Hello, café.", encoding="utf-8")

    relative, content = read_workspace_file("notes.txt", tmp_path, 100)

    assert relative == "notes.txt"
    assert content == "Hello, café."


@pytest.mark.parametrize(
    "path",
    [
        "../outside.txt",
        "..\\outside.txt",
        "C:\\Windows\\win.ini",
        "/etc/passwd",
        ".env",
        "credentials.txt",
        "private.pem",
        "api_key.txt",
    ],
)
def test_file_reader_rejects_traversal_absolute_and_sensitive_paths(
    tmp_path: Path,
    path: str,
) -> None:
    with pytest.raises(ToolInputError):
        read_workspace_file(path, tmp_path, 100)


def test_file_reader_rejects_missing_oversized_and_non_utf8_files(
    tmp_path: Path,
) -> None:
    with pytest.raises(ToolInputError, match="does not exist"):
        read_workspace_file("missing.txt", tmp_path, 100)

    (tmp_path / "large.txt").write_text("x" * 11, encoding="utf-8")
    with pytest.raises(ToolInputError, match="too large"):
        read_workspace_file("large.txt", tmp_path, 10)

    (tmp_path / "binary.txt").write_bytes(b"\xff")
    with pytest.raises(ToolInputError, match="UTF-8"):
        read_workspace_file("binary.txt", tmp_path, 10)


def test_file_reader_rejects_symlink_escape(tmp_path: Path) -> None:
    outside = tmp_path.parent / f"{tmp_path.name}-outside.txt"
    outside.write_text("outside", encoding="utf-8")
    link = tmp_path / "link.txt"
    try:
        link.symlink_to(outside)
    except (NotImplementedError, OSError):
        pytest.skip("Symlink creation is not permitted in this environment.")

    with pytest.raises(ToolInputError, match="Symbolic links"):
        read_workspace_file("link.txt", tmp_path, 100)
