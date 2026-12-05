"""LLM, embedding, and runtime configuration management."""

from __future__ import annotations

import hashlib
import math
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from dotenv import load_dotenv
from langchain_core.embeddings import Embeddings
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_openai import ChatOpenAI

from utils.helpers import redact_secrets

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BACKEND_DIR / ".env", override=False)
load_dotenv(PROJECT_ROOT.parent / ".env", override=False)

RECOMMENDED_LLM_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-4-hydrogen",
        "label": "Google Gemini 4 Hydrogen",
        "provider": "Google Gemini",
        "notes": "Fast, balanced streaming model for grounded RAG and tool-calling agents.",
    },
    {
        "id": "gemini-3.8-flash",
        "label": "Google Gemini 3.8 Flash",
        "provider": "Google Gemini",
        "notes": "Gemini 3.8 Flash model via Google Gemini API.",
    },
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "label": "NVIDIA Nemotron 3.5 Super VL (Free)",
        "provider": "OpenRouter Free",
        "notes": "Document-focused free model via OpenRouter.",
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "label": "Google Gemma 4 31B (Free)",
        "provider": "OpenRouter Free",
        "notes": "Strong open-weights QA model via OpenRouter.",
    },
    {
        "id": "deepseek/deepseek-v4-flash",
        "label": "DeepSeek V4 Flash",
        "provider": "OpenRouter",
        "notes": "Fast tool-calling chat model via OpenRouter.",
    },
)

SUPPORTED_EMBEDDING_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-embedding-001",
        "label": "Gemini Embedding 001 (768-dim)",
        "provider": "Google Gemini API",
        "notes": "Dense semantic embeddings via Gemini API (requires GEMINI_API_KEY).",
    },
    {
        "id": "local-subword-384",
        "label": "Local Subword-384 (Offline)",
        "provider": "Local NumPy",
        "notes": "Zero-key deterministic local embeddings; works offline.",
    },
)


class LLMConfigurationError(RuntimeError):
    """Raised when required provider credentials or settings are missing."""


class LLMInvocationError(RuntimeError):
    """Raised when an LLM or embedding request fails."""


def _resolve_env(*names: str, placeholder: str = "") -> str:
    for name in names:
        val = os.getenv(name, "").strip()
        if val and val != placeholder:
            return val
    return ""


@dataclass(frozen=True)
class RuntimeConfig:
    """Immutable configuration loaded from environment variables."""

    gemini_api_key: str
    openrouter_api_key: str
    openrouter_base_url: str
    tavily_api_key: str
    default_llm_model: str
    default_embedding_model: str
    default_chunk_size: int
    default_chunk_overlap: int
    default_top_k: int
    max_agent_iterations: int
    request_timeout: float
    documents_dir: Path
    vectorstore_dir: Path

    @property
    def has_any_llm_key(self) -> bool:
        return bool(self.gemini_api_key or self.openrouter_api_key)

    def is_model_configured(self, model_id: str | None = None) -> bool:
        target = (model_id or self.default_llm_model).strip()
        if target.startswith("gemini-"):
            return bool(self.gemini_api_key)
        return bool(self.openrouter_api_key)

    def is_embedding_configured(self, embedding_id: str | None = None) -> bool:
        target = (embedding_id or self.default_embedding_model).strip()
        if target == "local-subword-384":
            return True
        if target.startswith("gemini-"):
            return bool(self.gemini_api_key)
        return False

    def secrets(self) -> tuple[str, ...]:
        return (self.gemini_api_key, self.openrouter_api_key, self.tavily_api_key)


def load_runtime_config(
    *,
    documents_dir: Path | None = None,
    vectorstore_dir: Path | None = None,
) -> RuntimeConfig:
    """Load runtime configuration from environment variables and .env files."""
    gemini_key = _resolve_env(
        "GEMINI_API_KEY",
        "GEMINI_KEY",
        "GOOGLE_API_KEY",
        placeholder="your_gemini_api_key_here",
    )
    openrouter_key = _resolve_env(
        "OPENROUTER_KEY",
        "OPENROUTER_API_KEY",
        "OPENAI_API_KEY",
        placeholder="your_openrouter_api_key_here",
    )
    tavily_key = _resolve_env("TAVILY_API_KEY")

    default_llm = os.getenv("DEFAULT_LLM_MODEL", "").strip()
    if not default_llm:
        if gemini_key or not openrouter_key:
            default_llm = "gemini-4-hydrogen"
        else:
            default_llm = "nvidia/nemotron-3.5-super-vl:free"

    default_emb = os.getenv("DEFAULT_EMBEDDING_MODEL", "").strip()
    if not default_emb:
        default_emb = "gemini-embedding-001" if gemini_key else "local-subword-384"

    docs_path = (documents_dir or (PROJECT_ROOT / "data" / "documents")).resolve()
    vec_path = (vectorstore_dir or (PROJECT_ROOT / "vectorstore")).resolve()
    docs_path.mkdir(parents=True, exist_ok=True)
    vec_path.mkdir(parents=True, exist_ok=True)

    return RuntimeConfig(
        gemini_api_key=gemini_key,
        openrouter_api_key=openrouter_key,
        openrouter_base_url=os.getenv(
            "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
        ).strip().rstrip("/"),
        tavily_api_key=tavily_key,
        default_llm_model=default_llm,
        default_embedding_model=default_emb,
        default_chunk_size=max(200, int(os.getenv("DEFAULT_CHUNK_SIZE", "900"))),
        default_chunk_overlap=max(0, int(os.getenv("DEFAULT_CHUNK_OVERLAP", "150"))),
        default_top_k=max(1, int(os.getenv("DEFAULT_TOP_K", "4"))),
        max_agent_iterations=max(1, int(os.getenv("MAX_AGENT_ITERATIONS", "6"))),
        request_timeout=float(os.getenv("REQUEST_TIMEOUT_SECONDS", "60")),
        documents_dir=docs_path,
        vectorstore_dir=vec_path,
    )


def _l2_normalize(vec: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return [float(v) for v in vec]
    return [float(v) / norm for v in vec]


class NormalizedEmbeddings(Embeddings):
    """Wrap any LangChain Embeddings with unit L2 normalization and safe error redaction."""

    def __init__(self, inner: Embeddings, *, label: str, secrets: tuple[str, ...] = ()) -> None:
        self._inner = inner
        self._label = label
        self._secrets = secrets

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._inner.embed_documents(texts)
        except Exception as exc:
            raise LLMInvocationError(
                f"{self._label} error: {redact_secrets(str(exc), self._secrets)}"
            ) from exc
        return [_l2_normalize(v) for v in vectors]

    def embed_query(self, text: str) -> list[float]:
        try:
            vec = self._inner.embed_query(text)
        except Exception as exc:
            raise LLMInvocationError(
                f"{self._label} error: {redact_secrets(str(exc), self._secrets)}"
            ) from exc
        return _l2_normalize(vec)


class LocalSubwordEmbeddings(Embeddings):
    """Deterministic 384-dim signed projection subword/word n-gram embeddings."""

    _TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension

    def _encode(self, text: str) -> list[float]:
        vec = np.zeros(self.dimension, dtype=np.float32)
        lowered = (text or "").lower()
        tokens = self._TOKEN_RE.findall(lowered)

        features: list[tuple[str, float]] = []
        for idx, tok in enumerate(tokens):
            features.append((f"w:{tok}", 1.8))
            if idx + 1 < len(tokens):
                features.append((f"b:{tok}_{tokens[idx + 1]}", 1.2))
            if len(tok) >= 3:
                padded = f"<{tok}>"
                for pos in range(len(padded) - 2):
                    features.append((f"c:{padded[pos:pos + 3]}", 0.55))

        if not features and lowered.strip():
            features.append((f"raw:{lowered.strip()[:128]}", 1.0))

        for feat, weight in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "little") % self.dimension
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 0.0:
            vec /= norm
        return vec.tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class LLMManager:
    """Factory for streaming LangChain ChatModels and LangChain Embeddings."""

    def __init__(
        self,
        config: RuntimeConfig | None = None,
        *,
        chat_model_override: BaseChatModel | None = None,
        embeddings_override: Embeddings | None = None,
        chat_model_factory: Callable[[str, float], BaseChatModel] | None = None,
    ) -> None:
        self.config = config or load_runtime_config()
        self._chat_override = chat_model_override
        self._emb_override = embeddings_override
        self._chat_factory = chat_model_factory
        self._emb_cache: dict[str, Embeddings] = {}

    def get_embeddings(self, embedding_model: str | None = None) -> tuple[str, Embeddings]:
        target = (embedding_model or self.config.default_embedding_model).strip()
        if self._emb_override is not None:
            return target, self._emb_override
        if target in self._emb_cache:
            return target, self._emb_cache[target]

        if target == "gemini-embedding-001":
            if not self.config.gemini_api_key:
                raise LLMConfigurationError(
                    "GEMINI_API_KEY is missing for 'gemini-embedding-001'. "
                    "Add GEMINI_API_KEY to .env or switch to 'local-subword-384' embeddings."
                )
            inner = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                google_api_key=self.config.gemini_api_key,
                output_dimensionality=768,
            )
            wrapped = NormalizedEmbeddings(
                inner,
                label="Google Gemini Embeddings",
                secrets=self.config.secrets(),
            )
            self._emb_cache[target] = wrapped
            return target, wrapped

        if target == "local-subword-384":
            wrapped = NormalizedEmbeddings(
                LocalSubwordEmbeddings(),
                label="Local Subword-384 Embeddings",
            )
            self._emb_cache[target] = wrapped
            return target, wrapped

        raise LLMConfigurationError(f"Unsupported embedding model '{target}'.")

    def get_chat_model(
        self,
        *,
        model: str | None = None,
        temperature: float = 0.2,
        streaming: bool = True,
    ) -> tuple[str, BaseChatModel]:
        target = (model or self.config.default_llm_model).strip() or self.config.default_llm_model
        if self._chat_override is not None:
            return target, self._chat_override
        if self._chat_factory is not None:
            return target, self._chat_factory(target, temperature)

        if target.startswith("gemini-"):
            if not self.config.gemini_api_key:
                raise LLMConfigurationError(
                    f"GEMINI_API_KEY is missing for model '{target}'. "
                    "Set GEMINI_API_KEY in .env or select an OpenRouter model."
                )
            chat = ChatGoogleGenerativeAI(
                model=target,
                google_api_key=self.config.gemini_api_key,
                temperature=temperature,
                timeout=self.config.request_timeout,
                max_retries=2,
            )
            return target, chat

        if not self.config.openrouter_api_key:
            raise LLMConfigurationError(
                f"OPENROUTER_KEY is missing for model '{target}'. "
                "Set OPENROUTER_KEY in .env or select a Google Gemini model."
            )

        chat = ChatOpenAI(
            model=target,
            api_key=self.config.openrouter_api_key,
            base_url=self.config.openrouter_base_url,
            temperature=temperature,
            streaming=streaming,
            timeout=self.config.request_timeout,
            max_retries=2,
            default_headers={
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "Streamlit Streaming RAG & Agent Bot",
            },
        )
        return target, chat

    def format_error(self, exc: Exception, *, model: str = "") -> str:
        """Convert provider/runtime errors into safe, user-friendly UI messages."""
        raw = redact_secrets(str(exc), self.config.secrets())
        lowered = raw.lower()
        name = type(exc).__name__

        if isinstance(exc, LLMConfigurationError):
            return raw
        if "winerror 10013" in lowered or ("socket" in lowered and "access permission" in lowered):
            return (
                "Outbound network access to the LLM provider was blocked by the environment. "
                "Ensure network permissions are enabled."
            )
        if any(tok in lowered for tok in ("401", "403", "unauthorized", "api key not valid", "permission denied")):
            return f"API authentication failed for '{model or self.config.default_llm_model}'. Check your .env API key."
        if any(tok in lowered for tok in ("429", "rate limit", "resource_exhausted", "quota")):
            return f"Rate limit reached for '{model or self.config.default_llm_model}'. Please wait briefly and try again."
        if "timeout" in lowered or "connection" in lowered or "timed out" in lowered:
            return f"Connection to LLM backend failed or timed out: {raw}"
        return f"LLM pipeline error ({name}): {raw}"
