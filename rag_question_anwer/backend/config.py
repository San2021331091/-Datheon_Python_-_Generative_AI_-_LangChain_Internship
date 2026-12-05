"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load rag_question_anwer/.env, then backend/.env, then repo-root .env without overriding explicit env vars.
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BACKEND_DIR / ".env", override=False)
load_dotenv(PROJECT_ROOT.parent / ".env", override=False)

VectorStoreType = Literal["chromadb", "faiss", "sqlite_numpy"]
SearchType = Literal["similarity", "mmr"]

RECOMMENDED_LLM_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-3.8-flash",
        "label": "Google Gemini 3.8 Flash",
        "provider": "Google Gemini API",
        "notes": "Fast, grounded question answering via direct Gemini API.",
    },
    {
        "id": "gemini-4-hydrogen",
        "label": "Google Gemini 4 Hydrogen",
        "provider": "Google Gemini API",
        "notes": "Balanced frontier reasoning for complex multi-document synthesis.",
    },
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "label": "NVIDIA Nemotron 3.5 Super VL (Free)",
        "provider": "NVIDIA (via OpenRouter Free)",
        "notes": "Document-focused model available via OpenRouter free tier.",
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "label": "Google Gemma 4 31B (Free)",
        "provider": "Google (via OpenRouter Free)",
        "notes": "High-accuracy open-weights QA model via OpenRouter free tier.",
    },
    {
        "id": "google/gemma-4-26b-a4b-it:free",
        "label": "Google Gemma 4 26B A4B (Free)",
        "provider": "Google (via OpenRouter Free)",
        "notes": "Efficient MoE instruction model via OpenRouter free tier.",
    },
    {
        "id": "baidu/ernie-5.5-flash-preview:free",
        "label": "Baidu ERNIE 5.5 Flash Preview (Free)",
        "provider": "Baidu (via OpenRouter Free)",
        "notes": "Fast long-context chat model via OpenRouter free tier.",
    },
)

SUPPORTED_EMBEDDING_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-embedding-001",
        "label": "Gemini Embedding 001",
        "provider": "Google Gemini API",
        "notes": "High-accuracy 768-dim semantic embeddings via Gemini API (requires GEMINI_API_KEY).",
    },
    {
        "id": "local-minilm-l6-v2",
        "label": "Local ONNX MiniLM-L6-v2",
        "provider": "Local ONNX Runtime",
        "notes": "Local 384-dim sentence-transformer embeddings via ONNX runtime.",
    },
    {
        "id": "local-subword-384",
        "label": "Local Subword-384 (Offline)",
        "provider": "Pure Python + NumPy",
        "notes": "Zero-key offline lexical/subword 384-dim embeddings; works on any host.",
    },
)

SUPPORTED_VECTOR_STORES: tuple[dict[str, str], ...] = (
    {
        "id": "chromadb",
        "label": "ChromaDB (Persistent)",
        "notes": "Disk-persisted HNSW cosine vector database with metadata filtering.",
    },
    {
        "id": "faiss",
        "label": "FAISS (Local Index)",
        "notes": "High-speed vector similarity index saved locally to disk.",
    },
    {
        "id": "sqlite_numpy",
        "label": "SQLite + NumPy (Persistent)",
        "notes": "Pure-Python/NumPy exact cosine vector store persisted in SQLite on disk.",
    },
)


def _probe_python_snippet(code: str) -> tuple[bool, str | None]:
    """Run a quick isolated subprocess probe to verify native extensions load and run safely."""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except Exception as exc:
        return False, str(exc)

    if proc.returncode == 0:
        return True, None
    stderr = (proc.stderr or "").strip()
    if "Application Control" in stderr:
        return False, "Blocked by OS Application Control policy on this host."
    if proc.returncode < 0 or proc.returncode > 255:
        return False, f"Native extension terminated unexpectedly (exit code {proc.returncode})."
    last_line = stderr.splitlines()[-1] if stderr else f"Probe failed with exit code {proc.returncode}"
    return False, last_line


@lru_cache(maxsize=1)
def detect_runtime_capabilities() -> dict[str, tuple[bool, str | None]]:
    """Safely probe optional native runtime dependencies in isolated subprocesses."""
    chroma_ok, chroma_err = _probe_python_snippet(
        "import chromadb; c = chromadb.EphemeralClient(); "
        "col = c.get_or_create_collection('probe_col'); "
        "col.add(ids=['1'], documents=['ok'], embeddings=[[0.1]*8], metadatas=[{'k':'v'}]); "
        "print(col.count())"
    )
    faiss_ok, faiss_err = _probe_python_snippet(
        "import faiss, numpy as np; idx = faiss.IndexFlatL2(4); "
        "idx.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)); print(idx.ntotal)"
    )
    onnx_ok, onnx_err = _probe_python_snippet(
        "import onnxruntime; print(onnxruntime.__version__)"
    )
    return {
        "chromadb": (chroma_ok, chroma_err),
        "faiss": (faiss_ok, faiss_err),
        "sqlite_numpy": (True, None),
        "local-minilm-l6-v2": (onnx_ok, onnx_err),
    }


def _resolve_gemini_api_key() -> str:
    """Resolve the Google Gemini Developer API key from standard env variable names."""
    for var_name in ("GEMINI_API_KEY", "GEMINI_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(var_name, "").strip()
        if value and value != "your_gemini_api_key_here":
            return value
    return ""


def _resolve_openrouter_api_key() -> str:
    """Resolve the OpenRouter/OpenAI-compatible API key from standard env variable names."""
    for var_name in ("OPENROUTER_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        value = os.getenv(var_name, "").strip()
        if value and value != "your_openrouter_api_key_here":
            return value
    return ""


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the RAG Q&A backend."""

    gemini_api_key: str
    openrouter_api_key: str
    openrouter_base_url: str
    default_llm_model: str
    default_embedding_model: str
    default_vector_store: VectorStoreType
    default_chunk_size: int
    default_chunk_overlap: int
    default_top_k: int
    max_upload_mb: int
    request_timeout: float
    app_name: str
    app_url: str
    cors_origins: tuple[str, ...]
    data_dir: Path
    uploads_dir: Path
    vectorstores_dir: Path
    catalog_path: Path

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024

    def is_llm_configured_for_model(self, model: str | None = None) -> bool:
        target = (model or self.default_llm_model).strip()
        if target.startswith("gemini-"):
            return bool(self.gemini_api_key)
        return bool(self.openrouter_api_key)

    def is_embedding_configured(self, embedding_model: str | None = None) -> bool:
        target = (embedding_model or self.default_embedding_model).strip()
        if target in {"local-minilm-l6-v2", "local-subword-384"}:
            return True
        if target.startswith("gemini-"):
            return bool(self.gemini_api_key)
        return bool(self.openrouter_api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime configuration."""
    raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

    gemini_key = _resolve_gemini_api_key()
    openrouter_key = _resolve_openrouter_api_key()
    caps = detect_runtime_capabilities()

    raw_default_llm = os.getenv("DEFAULT_LLM_MODEL", "").strip()
    if not raw_default_llm:
        raw_default_llm = (
            "gemini-3.8-flash"
            if gemini_key or not openrouter_key
            else "nvidia/nemotron-3.5-super-vl:free"
        )

    raw_default_emb = os.getenv("DEFAULT_EMBEDDING_MODEL", "").strip()
    if not raw_default_emb:
        if gemini_key:
            raw_default_emb = "gemini-embedding-001"
        elif caps.get("local-minilm-l6-v2", (False, None))[0]:
            raw_default_emb = "local-minilm-l6-v2"
        else:
            raw_default_emb = "local-subword-384"

    raw_store = os.getenv("DEFAULT_VECTOR_STORE", "faiss").strip().lower()
    # Honor an explicit store choice even when its native runtime is unavailable.
    # VectorStoreManager reports that condition instead of silently choosing a different backend.
    if raw_store in {"chromadb", "faiss", "sqlite_numpy"}:
        default_store: VectorStoreType = raw_store  # type: ignore[assignment]
    elif caps.get("chromadb", (False, None))[0]:
        default_store = "chromadb"
    elif caps.get("faiss", (False, None))[0]:
        default_store = "faiss"
    else:
        default_store = "sqlite_numpy"

    data_dir = Path(os.getenv("RAG_DATA_DIR", str(BACKEND_DIR / "data"))).resolve()
    uploads_dir = data_dir / "uploads"
    vectorstores_dir = data_dir / "vectorstores"
    catalog_path = data_dir / "catalog.json"

    return Settings(
        gemini_api_key=gemini_key,
        openrouter_api_key=openrouter_key,
        openrouter_base_url=os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ).strip(),
        default_llm_model=raw_default_llm,
        default_embedding_model=raw_default_emb,
        default_vector_store=default_store,
        default_chunk_size=int(os.getenv("DEFAULT_CHUNK_SIZE", "1000")),
        default_chunk_overlap=int(os.getenv("DEFAULT_CHUNK_OVERLAP", "200")),
        default_top_k=int(os.getenv("DEFAULT_TOP_K", "4")),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "25")),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        app_name=os.getenv("APP_NAME", "DocuMind RAG Workbench").strip(),
        app_url=os.getenv("APP_URL", "http://localhost:3000").strip(),
        cors_origins=origins,
        data_dir=data_dir,
        uploads_dir=uploads_dir,
        vectorstores_dir=vectorstores_dir,
        catalog_path=catalog_path,
    )
