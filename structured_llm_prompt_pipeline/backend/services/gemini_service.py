"""Google Gemini API integration with JSON Schema structured output."""

from __future__ import annotations

import time
from typing import Any

from config import Settings, get_settings
from services.openai_service import (
    LLMAuthenticationError,
    LLMCompletionResult,
    LLMConfigurationError,
    LLMConnectionError,
    LLMRateLimitError,
    LLMServiceError,
)


class GeminiChatService:
    """Generate document extraction responses with Google's Gemini Developer API."""

    def __init__(self, settings: Settings | None = None, client: Any | None = None) -> None:
        self.settings = settings or get_settings()
        self._client = client
        self._types: Any | None = None

    def _get_client(self) -> Any:
        """Create the Google Gen AI client lazily so other providers still start without it."""
        if self._client is not None:
            return self._client
        if not self.settings.gemini_api_key:
            raise LLMConfigurationError(
                "No Gemini API key is configured. Set GEMINI_API_KEY in the project .env file."
            )

        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise LLMConfigurationError(
                "The Google Gen AI SDK is missing. Install backend requirements to use Gemini."
            ) from exc

        self._types = types
        self._client = genai.Client(
            api_key=self.settings.gemini_api_key,
            http_options=types.HttpOptions(
                timeout=int(self.settings.request_timeout * 1000)
            ),
        )
        return self._client

    def create_structured_completion(
        self,
        *,
        messages: list[dict[str, str]],
        schema_name: str,
        json_schema: dict[str, Any] | None = None,
        model: str | None = None,
        temperature: float = 0.0,
        strict_schema: bool = True,
    ) -> LLMCompletionResult:
        """Call Gemini with JSON output, using the supplied schema when supported."""
        client = self._get_client()
        types = self._types
        if types is None:
            from google.genai import types

        target_model = (model or self.settings.default_model).strip()
        system_instruction, contents = self._convert_messages(messages, types)
        use_schema = bool(strict_schema and json_schema)
        response_mode = "json_schema" if use_schema else "json_object"
        config: dict[str, Any] = {
            "temperature": temperature,
            "response_mime_type": "application/json",
            "max_output_tokens": 8192,
        }
        if system_instruction:
            config["system_instruction"] = system_instruction
        if use_schema:
            config["response_json_schema"] = json_schema

        try:
            response = self._call_with_retries(
                client=client,
                target_model=target_model,
                contents=contents,
                config=config,
            )
        except LLMServiceError as exc:
            schema_error_terms = (
                "response_json_schema",
                "response schema",
                "json schema",
                "structured output",
                "unsupported schema",
            )
            if not use_schema or exc.status_code != 400 or not any(
                term in exc.message.lower() for term in schema_error_terms
            ):
                raise

            # Keep JSON mode if a provider rejects a particular schema keyword; the
            # analyzer still validates and retries the returned payload with Pydantic.
            config.pop("response_json_schema", None)
            response_mode = "json_object"
            response = self._call_with_retries(
                client=client,
                target_model=target_model,
                contents=contents,
                config=config,
            )

        usage = getattr(response, "usage_metadata", None)
        return LLMCompletionResult(
            content=str(getattr(response, "text", None) or ""),
            model=getattr(response, "model_version", None) or target_model,
            response_format_mode=response_mode,
            prompt_tokens=int(getattr(usage, "prompt_token_count", 0) or 0),
            completion_tokens=int(getattr(usage, "candidates_token_count", 0) or 0),
            total_tokens=int(getattr(usage, "total_token_count", 0) or 0),
        )

    @staticmethod
    def _convert_messages(
        messages: list[dict[str, str]], types: Any
    ) -> tuple[str, list[Any]]:
        """Convert OpenAI-style prompt messages to Gemini system and content turns."""
        system_parts: list[str] = []
        contents: list[Any] = []
        for message in messages:
            text = message.get("content", "")
            role = message.get("role", "user")
            if role == "system":
                system_parts.append(text)
                continue

            contents.append(
                types.Content(
                    role="model" if role == "assistant" else "user",
                    parts=[types.Part.from_text(text=text)],
                )
            )
        return "\n\n".join(system_parts), contents

    def _call_with_retries(
        self,
        *,
        client: Any,
        target_model: str,
        contents: list[Any],
        config: dict[str, Any],
    ) -> Any:
        """Retry transient Google API failures and map them to app-level errors."""
        attempts = max(1, self.settings.max_api_retries + 1)
        for attempt in range(1, attempts + 1):
            try:
                return client.models.generate_content(
                    model=target_model,
                    contents=contents,
                    config=config,
                )
            except Exception as exc:
                status_code = self._status_code(exc)
                error_text = str(exc)
                lowered = error_text.lower()
                exception_name = type(exc).__name__.lower()

                socket_access_denied = (
                    isinstance(exc, PermissionError)
                    or "winerror 10013" in lowered
                    or ("socket" in lowered and "access permission" in lowered)
                )
                if socket_access_denied:
                    raise LLMConnectionError(
                        "The backend cannot open an outbound connection to Google Gemini API. "
                        "Run the backend with network access enabled."
                    ) from exc

                if status_code in (401, 403) or any(
                    term in lowered
                    for term in ("api key not valid", "unauthorized", "permission denied")
                ):
                    raise LLMAuthenticationError(
                        "Google Gemini API authentication failed. Verify GEMINI_API_KEY."
                    ) from exc

                if status_code == 429 or any(
                    term in lowered for term in ("resource_exhausted", "rate limit", "quota")
                ):
                    if attempt >= attempts:
                        raise LLMRateLimitError(
                            "Google Gemini API rate limit exceeded. Please retry shortly."
                        ) from exc
                    time.sleep(min(2.0**attempt, 6.0))
                    continue

                transient = (
                    (status_code is not None and status_code >= 500)
                    or "timeout" in exception_name
                    or "connection" in exception_name
                )
                if transient:
                    if attempt >= attempts:
                        raise LLMConnectionError(
                            f"Failed to reach Google Gemini API after {attempts} attempt(s)."
                        ) from exc
                    time.sleep(min(1.5 * attempt, 4.0))
                    continue

                mapped_status = status_code if status_code and 400 <= status_code < 500 else 502
                safe_message = error_text
                if self.settings.gemini_api_key:
                    safe_message = safe_message.replace(
                        self.settings.gemini_api_key, "[REDACTED]"
                    )
                raise LLMServiceError(
                    f"Google Gemini API rejected model '{target_model}': {safe_message}",
                    status_code=mapped_status,
                    error_code="provider_api_error",
                ) from exc

        raise LLMConnectionError("Exhausted Google Gemini API retry attempts.")

    @staticmethod
    def _status_code(exc: Exception) -> int | None:
        raw_status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        try:
            return int(raw_status) if raw_status is not None else None
        except (TypeError, ValueError):
            return None
