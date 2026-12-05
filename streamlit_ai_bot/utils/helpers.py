"""Reusable validation, formatting, AST math, and session helpers."""

from __future__ import annotations

import ast
import operator
import re
from pathlib import Path
from typing import Any, Iterable, Iterator

from langchain_core.messages import AIMessage, HumanMessage

ALLOWED_UPLOAD_EXTENSIONS: set[str] = {".pdf", ".txt", ".md"}
_SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
_MAX_EXPRESSION_LEN = 200
_MAX_EXPONENT = 100
_MAX_RESULT_MAGNITUDE = 1e15

_BIN_OPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def redact_secrets(text: str, secrets: Iterable[str]) -> str:
    """Replace any configured secret strings inside text with [REDACTED]."""
    cleaned = text
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned


def validate_user_query(raw_query: str | None) -> str | None:
    """Return stripped query string, or None when input is empty or whitespace-only."""
    if not raw_query:
        return None
    stripped = raw_query.strip()
    return stripped if stripped else None


def sanitize_filename(raw_filename: str | None) -> str:
    """Sanitize uploaded filenames and verify extension is .pdf, .txt, or .md."""
    if not raw_filename:
        raise ValueError("Uploaded file is missing a filename.")
    cleaned = raw_filename.replace("\x00", "").strip()
    base = Path(cleaned.replace("\\", "/")).name
    if not base or base in {".", ".."}:
        raise ValueError("Uploaded filename is invalid.")
    suffix = Path(base).suffix.lower()
    if suffix not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise ValueError(f"Unsupported file type '{suffix or 'unknown'}'. Allowed: {allowed}.")
    stem = _SAFE_NAME_RE.sub("_", Path(base).stem).strip("._-") or "document"
    return f"{stem[:100]}{suffix}"


def extract_chunk_text(chunk: Any) -> str:
    """Extract plain text delta from a LangChain AIMessageChunk or string chunk."""
    if chunk is None:
        return ""
    if isinstance(chunk, str):
        return chunk
    content = getattr(chunk, "content", None)
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and isinstance(item.get("text"), str):
                parts.append(item["text"])
        return "".join(parts)
    return str(content)


def stream_text_chunks(stream_iter: Iterator[Any]) -> Iterator[str]:
    """Yield only non-empty string deltas from a LangChain streaming iterator."""
    for chunk in stream_iter:
        delta = extract_chunk_text(chunk)
        if delta:
            yield delta


def build_chat_history_messages(
    messages: list[dict[str, Any]],
    *,
    max_messages: int = 12,
) -> list[HumanMessage | AIMessage]:
    """Convert stored Streamlit session messages into bounded LangChain history turns."""
    recent = messages[-max_messages:] if max_messages > 0 else []
    history: list[HumanMessage | AIMessage] = []
    for msg in recent:
        role = msg.get("role")
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        if role == "user":
            history.append(HumanMessage(content=content))
        elif role == "assistant":
            history.append(AIMessage(content=content))
    return history


def format_sources_markdown(sources: list[dict[str, Any]]) -> str:
    """Format retrieved document sources into a readable Markdown summary."""
    if not sources:
        return "No document excerpts retrieved."
    lines: list[str] = []
    for src in sources:
        idx = src.get("source_index", "?")
        filename = src.get("filename", "document")
        page = src.get("page_number")
        score = src.get("score")
        loc = f"Page {page}" if isinstance(page, int) else "Text"
        score_str = f" · Relevance {float(score) * 100:.0f}%" if score is not None else ""
        lines.append(f"- **[Source {idx}] `{filename}`** ({loc}{score_str})")
    return "\n".join(lines)


def _eval_ast_node(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if abs(val) > _MAX_RESULT_MAGNITUDE:
            raise ValueError("Numeric literal exceeds allowed magnitude.")
        return val
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        return _UNARY_OPS[type(node.op)](_eval_ast_node(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(f"Exponent exceeds limit of {_MAX_EXPONENT}.")
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
            raise ValueError("Division by zero is not allowed.")
        result = float(_BIN_OPS[type(node.op)](left, right))
        if abs(result) > _MAX_RESULT_MAGNITUDE:
            raise ValueError("Calculation result exceeds allowed magnitude.")
        return result
    raise ValueError("Unsupported arithmetic syntax.")


def safe_calculator(expression: str) -> str:
    """Safely evaluate basic arithmetic expressions via restricted AST parsing."""
    expr = (expression or "").strip()
    if not expr:
        return "Calculator error: expression cannot be empty."
    if len(expr) > _MAX_EXPRESSION_LEN:
        return f"Calculator error: expression exceeds {_MAX_EXPRESSION_LEN} characters."
    try:
        tree = ast.parse(expr, mode="eval")
        value = _eval_ast_node(tree)
    except Exception as exc:
        return f"Calculator error: {exc}"

    if value.is_integer():
        return str(int(value))
    return f"{value:.6g}"
