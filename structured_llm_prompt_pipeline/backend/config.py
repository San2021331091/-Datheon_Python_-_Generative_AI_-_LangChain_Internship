"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent

# Load root .env first, then backend/.env if present without overriding explicit env vars.
load_dotenv(PROJECT_ROOT / ".env", override=False)
load_dotenv(BACKEND_DIR / ".env", override=False)


RECOMMENDED_MODELS: tuple[dict[str, str], ...] = (
    {
        "id": "gemini-3.8-flash",
        "label": "Google Gemini 3.8 Flash",
        "provider": "Google Gemini API",
        "notes": "Selected model; direct Gemini API with structured JSON Schema output.",
    },
    {
        "id": "nvidia/nemotron-3.5-super-vl:free",
        "label": "NVIDIA Nemotron 3.5 Super VL (Free)",
        "provider": "NVIDIA (via OpenRouter Free)",
        "notes": "Document-focused multimodal model with JSON Schema structured-output support.",
    },
    {
        "id": "baidu/ernie-5.5-flash-preview:free",
        "label": "Baidu ERNIE 5.5 Flash Preview (Free)",
        "provider": "Baidu (via OpenRouter Free)",
        "notes": "Fast general-purpose model with a 1M-token context and JSON Schema structured outputs.",
    },
    {
        "id": "google/gemma-4-31b-it:free",
        "label": "Google Gemma 4 31B (Free)",
        "provider": "Google (via OpenRouter Free)",
        "notes": "Strong document understanding and JSON responses; supports text and image input.",
    },
    {
        "id": "google/gemma-4-26b-a4b-it:free",
        "label": "Google Gemma 4 26B A4B (Free)",
        "provider": "Google (via OpenRouter Free)",
        "notes": "Efficient multimodal model with JSON Schema structured output support.",
    },
    {
        "id": "particle-ai/particle-1:free",
        "label": "Particle-1 (Free)",
        "provider": "Particle AI (via OpenRouter Free)",
        "notes": "Long-context multimodal model with JSON Schema support and strong structured-output reliability.",
    },
)


def _resolve_api_key() -> str:
    """Resolve the OpenRouter/OpenAI-compatible API key."""
    for var_name in ("OPENROUTER_KEY", "OPENROUTER_API_KEY", "OPENAI_API_KEY"):
        value = os.getenv(var_name, "").strip()
        if value:
            return value
    return ""


def _resolve_gemini_api_key() -> str:
    """Resolve the Google Gemini Developer API key."""
    for var_name in ("GEMINI_API_KEY", "GEMINI_KEY", "GOOGLE_API_KEY"):
        value = os.getenv(var_name, "").strip()
        if value:
            return value
    return ""


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for the document analyzer backend."""

    api_key: str
    base_url: str
    default_model: str
    request_timeout: float
    max_api_retries: int
    max_validation_retries: int
    app_name: str
    app_url: str
    cors_origins: tuple[str, ...]
    gemini_api_key: str = ""

    @property
    def is_configured(self) -> bool:
        """Return True when at least one supported provider key is configured."""
        return bool(self.api_key or self.gemini_api_key)

    def is_configured_for_model(self, model: str) -> bool:
        """Return whether the selected model's provider has an API key."""
        if model.strip().startswith("gemini-"):
            return bool(self.gemini_api_key)
        return bool(self.api_key)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and cache runtime configuration."""
    raw_origins = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    origins = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

    return Settings(
        api_key=_resolve_api_key(),
        gemini_api_key=_resolve_gemini_api_key(),
        base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").strip(),
        default_model=os.getenv(
            "DEFAULT_MODEL",
            os.getenv(
                "GEMINI_MODEL",
                os.getenv("OPENROUTER_MODEL", "gemini-3.8-flash"),
            ),
        ).strip(),
        request_timeout=float(os.getenv("OPENROUTER_TIMEOUT_SECONDS", "60")),
        max_api_retries=int(os.getenv("MAX_API_RETRIES", "2")),
        max_validation_retries=int(os.getenv("MAX_VALIDATION_RETRIES", "2")),
        app_name=os.getenv("APP_NAME", "Structured LLM Document Analyzer").strip(),
        app_url=os.getenv("APP_URL", "http://localhost:3000").strip(),
        cors_origins=origins,
    )
