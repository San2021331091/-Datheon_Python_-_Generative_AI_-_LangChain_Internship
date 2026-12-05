"""LangChain-compatible embedding providers with L2 normalization and error mapping."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Callable

import numpy as np
from langchain_core.embeddings import Embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from config import SUPPORTED_EMBEDDING_MODELS, Settings, detect_runtime_capabilities, get_settings


class EmbeddingServiceError(RuntimeError):
    """Raised when generating vector embeddings fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_code: str = "embedding_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


def _l2_normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    if norm <= 0.0:
        return [float(v) for v in vector]
    return [float(v) / norm for v in vector]


class NormalizedEmbeddings(Embeddings):
    """Wrap any LangChain Embeddings implementation with unit L2 normalization and clean error handling."""

    def __init__(
        self,
        inner: Embeddings,
        *,
        provider_label: str = "embedding provider",
        secret: str = "",
    ) -> None:
        self._inner = inner
        self._provider_label = provider_label
        self._secret = secret

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._inner.embed_documents(texts)
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc
        return [_l2_normalize(vec) for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        try:
            vector = self._inner.embed_query(text)
        except EmbeddingServiceError:
            raise
        except Exception as exc:
            raise self._map_error(exc) from exc
        return _l2_normalize(vector)

    def _map_error(self, exc: Exception) -> EmbeddingServiceError:
        raw = str(exc)
        if self._secret:
            raw = raw.replace(self._secret, "[REDACTED]")
        lowered = raw.lower()

        if (
            isinstance(exc, PermissionError)
            or "winerror 10013" in lowered
            or ("socket" in lowered and "access permission" in lowered)
        ):
            return EmbeddingServiceError(
                f"Outbound network connection to {self._provider_label} was blocked. "
                "Verify network access or switch to local embeddings.",
                status_code=504,
                error_code="embedding_connection_blocked",
            )

        if any(
            term in lowered
            for term in ("api key not valid", "unauthorized", "permission denied", "401", "403")
        ):
            return EmbeddingServiceError(
                f"{self._provider_label} authentication failed. Verify your configured API key.",
                status_code=401,
                error_code="embedding_auth_failed",
            )

        if any(term in lowered for term in ("resource_exhausted", "rate limit", "quota", "429")):
            return EmbeddingServiceError(
                f"{self._provider_label} rate limit exceeded. Please retry shortly.",
                status_code=429,
                error_code="embedding_rate_limited",
            )

        if any(term in lowered for term in ("timeout", "timed out", "connection")):
            return EmbeddingServiceError(
                f"Failed to reach {self._provider_label}: {raw}",
                status_code=504,
                error_code="embedding_connection_error",
            )

        return EmbeddingServiceError(
            f"{self._provider_label} failed while generating embeddings: {raw}",
            status_code=502,
            error_code="embedding_provider_error",
        )


class LocalOnnxMiniLMEmbeddings(Embeddings):
    """LangChain Embeddings adapter backed by ChromaDB's local ONNX MiniLM-L6-v2 model."""

    def __init__(self) -> None:
        self._ef = None

    def _get_ef(self):
        if self._ef is None:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2

            self._ef = ONNXMiniLM_L6_V2()
        return self._ef

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        ef = self._get_ef()
        vectors = ef(texts)
        return [[float(x) for x in vec] for vec in vectors]

    def embed_query(self, text: str) -> list[float]:
        ef = self._get_ef()
        vectors = ef([text])
        return [float(x) for x in vectors[0]]


class LocalSubwordEmbeddings(Embeddings):
    """Deterministic 384-dim signed random-projection subword + word n-gram embeddings."""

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


class EmbeddingFactory:
    """Create and cache LangChain Embeddings instances by model ID."""

    def __init__(
        self,
        settings: Settings | None = None,
        override_embeddings: Embeddings | None = None,
        custom_factory: Callable[[str], Embeddings] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._override = override_embeddings
        self._custom_factory = custom_factory
        self._cache: dict[str, Embeddings] = {}

    def resolve_model_id(self, requested: str | None = None) -> str:
        model_id = (requested or self.settings.default_embedding_model).strip()
        supported_ids = {item["id"] for item in SUPPORTED_EMBEDDING_MODELS}
        if model_id not in supported_ids and self._override is None and self._custom_factory is None:
            raise EmbeddingServiceError(
                f"Unsupported embedding model '{model_id}'. Supported models: {', '.join(sorted(supported_ids))}.",
                status_code=400,
                error_code="unsupported_embedding_model",
            )
        return model_id

    def get_embeddings(self, embedding_model: str | None = None) -> tuple[str, Embeddings]:
        model_id = self.resolve_model_id(embedding_model)

        if self._override is not None:
            return model_id, self._override

        if model_id in self._cache:
            return model_id, self._cache[model_id]

        if self._custom_factory is not None:
            created = self._custom_factory(model_id)
            self._cache[model_id] = created
            return model_id, created

        if model_id == "gemini-embedding-001":
            if not self.settings.gemini_api_key:
                raise EmbeddingServiceError(
                    "GEMINI_API_KEY is not configured for 'gemini-embedding-001'. "
                    "Set GEMINI_API_KEY in .env or select 'local-subword-384' embeddings.",
                    status_code=503,
                    error_code="embedding_api_not_configured",
                )
            inner = GoogleGenerativeAIEmbeddings(
                model="gemini-embedding-001",
                google_api_key=self.settings.gemini_api_key,
                output_dimensionality=768,
            )
            wrapped = NormalizedEmbeddings(
                inner,
                provider_label="Google Gemini Embeddings",
                secret=self.settings.gemini_api_key,
            )
            self._cache[model_id] = wrapped
            return model_id, wrapped

        if model_id == "local-minilm-l6-v2":
            caps = detect_runtime_capabilities()
            ok, reason = caps.get("local-minilm-l6-v2", (False, "ONNX runtime unavailable"))
            if not ok:
                raise EmbeddingServiceError(
                    f"Local ONNX MiniLM-L6-v2 is unavailable on this host ({reason}). "
                    "Use 'gemini-embedding-001' or 'local-subword-384'.",
                    status_code=503,
                    error_code="embedding_runtime_unavailable",
                )
            wrapped = NormalizedEmbeddings(
                LocalOnnxMiniLMEmbeddings(),
                provider_label="Local ONNX MiniLM-L6-v2",
            )
            self._cache[model_id] = wrapped
            return model_id, wrapped

        if model_id == "local-subword-384":
            wrapped = NormalizedEmbeddings(
                LocalSubwordEmbeddings(),
                provider_label="Local Subword-384",
            )
            self._cache[model_id] = wrapped
            return model_id, wrapped

        raise EmbeddingServiceError(
            f"Unsupported embedding model '{model_id}'.",
            status_code=400,
            error_code="unsupported_embedding_model",
        )
