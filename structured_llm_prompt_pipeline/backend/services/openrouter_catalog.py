"""Discover currently free GPT-family models from OpenRouter's model catalog."""

from __future__ import annotations

import threading
import time
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from config import Settings, get_settings


OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"


class OpenRouterModelCatalog:
    """Fetch and briefly cache OpenRouter's free GPT-family model options."""

    def __init__(
        self,
        settings: Settings | None = None,
        *,
        cache_ttl_seconds: int = 900,
    ) -> None:
        self.settings = settings or get_settings()
        self.cache_ttl_seconds = cache_ttl_seconds
        self._cached_models: list[dict[str, str]] = []
        self._cache_expires_at = 0.0
        self._cache_status = "unavailable"
        self._lock = threading.Lock()

    def list_free_gpt_models(self) -> tuple[list[dict[str, str]], str]:
        """Return free GPT models and whether the live catalog lookup succeeded."""
        with self._lock:
            if time.monotonic() < self._cache_expires_at:
                return list(self._cached_models), self._cache_status

            models: list[dict[str, str]] = []
            status = "unavailable"
            if self.settings.api_key:
                try:
                    models = self._fetch_free_gpt_models()
                    status = "available"
                except (httpx.HTTPError, httpx.InvalidURL, ValueError, TypeError, KeyError):
                    # Keep the existing curated options available if catalog lookup fails.
                    status = "unavailable"

            self._cached_models = models
            self._cache_status = status
            self._cache_expires_at = time.monotonic() + self.cache_ttl_seconds
            return list(models), status

    def _fetch_free_gpt_models(self) -> list[dict[str, str]]:
        headers = {
            "Authorization": f"Bearer {self.settings.api_key}",
            "Accept": "application/json",
        }
        params = {
            "arch": "GPT",
            "q": "gpt",
            "supported_parameters": "temperature",
            "endpoints": "/api/v1/chat/completions",
            "sort": "most-popular",
            "limit": "100",
        }
        with httpx.Client(timeout=min(self.settings.request_timeout, 15.0)) as client:
            response = client.get(OPENROUTER_MODELS_URL, headers=headers, params=params)
            response.raise_for_status()
            payload = response.json()

        if not isinstance(payload, dict):
            raise ValueError("OpenRouter model catalog returned an invalid response")
        records = payload.get("data", [])
        if not isinstance(records, list):
            raise ValueError("OpenRouter model catalog did not return a data list")

        models: list[dict[str, str]] = []
        seen: set[str] = set()
        for record in records:
            if not isinstance(record, dict):
                continue
            model_id = record.get("id")
            name = record.get("name")
            architecture = record.get("architecture") or {}
            pricing = record.get("pricing") or {}
            if not isinstance(model_id, str) or not isinstance(pricing, dict):
                continue
            if not isinstance(architecture, dict):
                continue

            is_gpt_family = (
                str(architecture.get("tokenizer", "")).casefold() == "gpt"
                or "gpt" in model_id.casefold()
                or (isinstance(name, str) and "gpt" in name.casefold())
            )
            is_free = self._is_zero_price(pricing.get("prompt")) and self._is_zero_price(
                pricing.get("completion")
            ) and self._is_zero_price(pricing.get("request", 0))
            if not is_gpt_family or not is_free or model_id in seen:
                continue

            seen.add(model_id)
            display_name = name.strip() if isinstance(name, str) and name.strip() else model_id
            parameters = record.get("supported_parameters") or []
            schema_note = (
                "Supports JSON Schema output."
                if "structured_outputs" in parameters or "json_schema" in parameters
                else ""
            )
            models.append(
                {
                    "id": model_id,
                    "label": f"{display_name} (Free)",
                    "provider": "OpenRouter Free GPT",
                    "notes": "Free GPT-family model from the live OpenRouter catalog."
                    + (f" {schema_note}" if schema_note else ""),
                }
            )
        return models

    @staticmethod
    def _is_zero_price(value: Any) -> bool:
        try:
            return Decimal(str(value)) == 0
        except (InvalidOperation, TypeError, ValueError):
            return False
