"""LangChain LLM provider factory (Google Gemini + OpenRouter) and catalog discovery."""

from __future__ import annotations

import threading
import time
from decimal import Decimal, InvalidOperation
from typing import Any, Callable

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from config import RECOMMENDED_LLM_MODELS, Settings, get_settings

OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


class LLMServiceError(RuntimeError):
    """Base error raised when an LLM provider request fails."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 502,
        error_code: str = "llm_service_error",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.error_code = error_code


class OpenRouterModelCatalog:
    """Fetch and briefly cache OpenRouter's free GPT-family models."""

    def __init__(self, settings: Settings | None = None, *, cache_ttl_seconds: int = 900) -> None:
        self.settings = settings or get_settings()
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cached_models: list[dict[str, str]] = []
        self._cache_expires_at = 0.0
        self._cache_status = "not_configured"
        self._lock = threading.Lock()

    def list_free_gpt_models(self) -> tuple[list[dict[str, str]], str]:
        with self._lock:
            if time.monotonic() < self._cache_expires_at:
                return list(self._cached_models), self._cache_status

            models: list[dict[str, str]] = []
            status = "not_configured"
            if self.settings.openrouter_api_key:
                try:
                    models = self._fetch_free_gpt_models()
                    status = "available"
                except (httpx.HTTPError, ValueError, TypeError, KeyError):
                    status = "unavailable"

            self._cached_models = models
            self._cache_status = status
            self._cache_expires_at = time.monotonic() + self.cache_ttl_seconds
            return list(models), status

    def _fetch_free_gpt_models(self) -> list[dict[str, str]]:
        headers = {
            "Authorization": f"Bearer {self.settings.openrouter_api_key}",
            "Accept": "application/json",
        }
        params = {
            "arch": "GPT",
            "q": "gpt",
            "supported_parameters": "temperature",
            "endpoints": "/api/v1/chat/completions",
            "sort": "most-popular",
            "limit": "50",
        }
        with httpx.Client(timeout=min(self.settings.request_timeout, 12.0)) as client:
            response = client.get(OPENROUTER_MODELS_URL, headers=headers, params=params)
            response.raise_for_status()
            payload = response.json()

        records = payload.get("data", []) if isinstance(payload, dict) else []
        if not isinstance(records, list):
            return []

        models: list[dict[str, str]] = []
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, dict):
                continue
            model_id = record.get("id")
            name = record.get("name")
            pricing = record.get("pricing") or {}
            if not isinstance(model_id, str) or not isinstance(pricing, dict):
                continue
            is_free = (
                self._is_zero_price(pricing.get("prompt"))
                and self._is_zero_price(pricing.get("completion"))
                and self._is_zero_price(pricing.get("request", 0))
            )
            if not is_free or model_id in seen:
                continue
            seen.add(model_id)
            label = name.strip() if isinstance(name, str) and name.strip() else model_id
            models.append(
                {
                    "id": model_id,
                    "label": f"{label} (Free)",
                    "provider": "OpenRouter Free GPT",
                    "notes": "Free GPT-family model discovered from OpenRouter catalog.",
                }
            )
        return models

    @staticmethod
    def _is_zero_price(value: Any) -> bool:
        try:
            return Decimal(str(value)) == 0
        except (InvalidOperation, TypeError, ValueError):
            return False


class LLMProviderFactory:
    """Build LangChain ChatModel instances for Google Gemini or OpenRouter."""

    def __init__(
        self,
        settings: Settings | None = None,
        override_chat_model: BaseChatModel | None = None,
        custom_factory: Callable[[str, float], BaseChatModel] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._override = override_chat_model
        self._custom_factory = custom_factory

    def get_chat_model(
        self,
        *,
        model: str | None = None,
        temperature: float = 0.1,
    ) -> tuple[str, BaseChatModel]:
        target_model = (model or self.settings.default_llm_model).strip()
        if not target_model:
            target_model = self.settings.default_llm_model

        if self._override is not None:
            return target_model, self._override

        if self._custom_factory is not None:
            return target_model, self._custom_factory(target_model, temperature)

        if target_model.startswith("gemini-"):
            if not self.settings.gemini_api_key:
                raise LLMServiceError(
                    f"GEMINI_API_KEY is not configured for model '{target_model}'. "
                    "Set GEMINI_API_KEY in .env or select an OpenRouter model.",
                    status_code=503,
                    error_code="api_not_configured",
                )
            chat = ChatGoogleGenerativeAI(
                model=target_model,
                google_api_key=self.settings.gemini_api_key,
                temperature=temperature,
                timeout=self.settings.request_timeout,
                max_retries=2,
            )
            return target_model, chat

        if not self.settings.openrouter_api_key:
            raise LLMServiceError(
                f"OPENROUTER_KEY is not configured for model '{target_model}'. "
                "Set OPENROUTER_KEY in .env or select a Gemini model.",
                status_code=503,
                error_code="api_not_configured",
            )

        chat = ChatOpenAI(
            model=target_model,
            api_key=self.settings.openrouter_api_key,
            base_url=self.settings.openrouter_base_url,
            temperature=temperature,
            timeout=self.settings.request_timeout,
            max_retries=2,
            default_headers={
                "HTTP-Referer": self.settings.app_url,
                "X-Title": self.settings.app_name,
            },
        )
        return target_model, chat

    def map_provider_error(self, exc: Exception, *, model: str) -> LLMServiceError:
        """Translate LangChain / provider SDK exceptions into clean HTTP-mapped errors."""
        if isinstance(exc, LLMServiceError):
            return exc

        raw = str(exc)
        for secret in (self.settings.gemini_api_key, self.settings.openrouter_api_key):
            if secret:
                raw = raw.replace(secret, "[REDACTED]")
        lowered = raw.lower()
        exc_name = type(exc).__name__.lower()

        if (
            isinstance(exc, PermissionError)
            or "winerror 10013" in lowered
            or ("socket" in lowered and "access permission" in lowered)
        ):
            return LLMServiceError(
                "The backend cannot open an outbound connection to the LLM provider. "
                "Verify network access is enabled.",
                status_code=504,
                error_code="provider_connection_error",
            )

        if any(
            term in lowered
            for term in ("api key not valid", "unauthorized", "authentication", "permission denied", "401", "403")
        ):
            return LLMServiceError(
                f"Authentication failed for model '{model}'. Verify your configured API key.",
                status_code=401,
                error_code="authentication_failed",
            )

        if any(term in lowered for term in ("resource_exhausted", "rate limit", "quota", "429")):
            return LLMServiceError(
                f"Rate limit exceeded for model '{model}'. Please retry shortly.",
                status_code=429,
                error_code="rate_limit_exceeded",
            )

        if "timeout" in exc_name or "connection" in exc_name or "timed out" in lowered:
            return LLMServiceError(
                f"Timed out or lost connection while contacting model '{model}': {raw}",
                status_code=504,
                error_code="provider_connection_error",
            )

        return LLMServiceError(
            f"LLM generation failed for model '{model}': {raw}",
            status_code=502,
            error_code="provider_api_error",
        )

    def catalog_models(self, openrouter_catalog: OpenRouterModelCatalog) -> tuple[list[dict[str, Any]], str]:
        models: list[dict[str, Any]] = []
        seen: set[str] = set()
        for entry in RECOMMENDED_LLM_MODELS:
            item = dict(entry)
            item["configured"] = self.settings.is_llm_configured_for_model(item["id"])
            models.append(item)
            seen.add(item["id"])

        discovered, status = openrouter_catalog.list_free_gpt_models()
        for entry in discovered:
            if entry["id"] not in seen:
                item = dict(entry)
                item["configured"] = self.settings.is_llm_configured_for_model(item["id"])
                models.append(item)
                seen.add(item["id"])
        return models, status
