"""OpenAI SDK integration configured for OpenRouter APIs with structured outputs."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    BadRequestError,
    OpenAI,
    PermissionDeniedError,
    RateLimitError,
)

from config import Settings, get_settings


class LLMServiceError(RuntimeError):
    """Base error raised when an AI provider call fails."""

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


class LLMConfigurationError(LLMServiceError):
    """Raised when required API credentials are not configured."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=503, error_code="api_not_configured")


class LLMAuthenticationError(LLMServiceError):
    """Raised when OpenRouter rejects the configured API credentials."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=401, error_code="authentication_failed")


class LLMRateLimitError(LLMServiceError):
    """Raised when OpenRouter rate limits persist after retries."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=429, error_code="rate_limit_exceeded")


class LLMConnectionError(LLMServiceError):
    """Raised when network connectivity or request timeout prevents completion."""

    def __init__(self, message: str) -> None:
        super().__init__(message, status_code=504, error_code="provider_connection_error")


@dataclass(frozen=True)
class LLMCompletionResult:
    """Normalized completion payload returned by OpenRouterChatService."""

    content: str
    model: str
    response_format_mode: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class OpenRouterChatService:
    """Wrapper around OpenAI Python SDK targeting OpenRouter endpoints."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: OpenAI | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._client = client

    def _get_client(self) -> OpenAI:
        """Lazily initialize an OpenAI client pointed at OpenRouter."""
        if self._client is not None:
            return self._client
        if not self.settings.api_key:
            raise LLMConfigurationError(
                "No OpenRouter API key is configured. Set OPENROUTER_KEY or OPENROUTER_API_KEY in .env."
            )
        self._client = OpenAI(
            api_key=self.settings.api_key,
            base_url=self.settings.base_url,
            timeout=self.settings.request_timeout,
            default_headers={
                "HTTP-Referer": self.settings.app_url,
                "X-Title": self.settings.app_name,
            },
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
        """Send chat completion request preferring provider JSON Schema mode."""
        client = self._get_client()
        target_model = (model or self.settings.default_model).strip()

        modes_to_try: list[tuple[str, dict[str, Any] | None]] = []
        if strict_schema and json_schema is not None:
            modes_to_try.append(
                (
                    "json_schema",
                    {
                        "type": "json_schema",
                        "json_schema": {
                            "name": schema_name,
                            "strict": True,
                            "schema": json_schema,
                        },
                    },
                )
            )
        modes_to_try.append(("json_object", {"type": "json_object"}))
        modes_to_try.append(("prompt_only", None))

        last_bad_request: Exception | None = None
        for mode_name, response_format in modes_to_try:
            try:
                response = self._call_with_retries(
                    client=client,
                    model=target_model,
                    messages=messages,
                    temperature=temperature,
                    response_format=response_format,
                )
                return self._extract_completion(response, target_model, mode_name)
            except BadRequestError as exc:
                last_bad_request = exc
                err_text = str(exc).lower()
                # Fall back only when the selected model does not support response_format mode.
                if mode_name != "prompt_only" and any(
                    token in err_text
                    for token in (
                        "response_format",
                        "json_schema",
                        "structured",
                        "json_object",
                        "not supported",
                        "unsupported",
                    )
                ):
                    continue
                raise LLMServiceError(
                    f"Provider rejected request parameters for model '{target_model}': {exc}",
                    status_code=400,
                    error_code="invalid_provider_request",
                ) from exc

        raise LLMServiceError(
            f"Model '{target_model}' rejected all structured response modes: {last_bad_request}",
            status_code=400,
            error_code="unsupported_structured_output",
        )

    def _call_with_retries(
        self,
        *,
        client: OpenAI,
        model: str,
        messages: list[dict[str, str]],
        temperature: float,
        response_format: dict[str, Any] | None,
    ) -> Any:
        """Call OpenAI chat completions with backoff retries on transient errors."""
        attempts = max(1, self.settings.max_api_retries + 1)
        for attempt in range(1, attempts + 1):
            try:
                kwargs: dict[str, Any] = {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                }
                if response_format is not None:
                    kwargs["response_format"] = response_format
                return client.chat.completions.create(**kwargs)
            except (AuthenticationError, PermissionDeniedError) as exc:
                raise LLMAuthenticationError(
                    "OpenRouter API authentication failed. Verify your configured API key."
                ) from exc
            except RateLimitError as exc:
                if attempt >= attempts:
                    raise LLMRateLimitError(
                        "OpenRouter rate limit exceeded. Please retry shortly."
                    ) from exc
                time.sleep(min(2.0**attempt, 6.0))
            except (APITimeoutError, APIConnectionError) as exc:
                if attempt >= attempts:
                    raise LLMConnectionError(
                        f"Failed to reach OpenRouter API after {attempts} attempt(s): {exc}"
                    ) from exc
                time.sleep(min(1.5 * attempt, 4.0))
            except BadRequestError:
                raise
            except APIStatusError as exc:
                status = getattr(exc, "status_code", 502) or 502
                if status >= 500 and attempt < attempts:
                    time.sleep(min(1.5 * attempt, 4.0))
                    continue
                raise LLMServiceError(
                    f"OpenRouter API returned error status {status}: {exc.message}",
                    status_code=502 if status >= 500 else status,
                    error_code="provider_api_error",
                ) from exc

        raise LLMConnectionError("Exhausted API retry attempts.")

    @staticmethod
    def _extract_completion(
        response: Any,
        fallback_model: str,
        mode_name: str,
    ) -> LLMCompletionResult:
        """Normalize OpenAI chat completion response into LLMCompletionResult."""
        choices = getattr(response, "choices", None) or []
        if not choices:
            raise LLMServiceError(
                "OpenRouter returned no completion choices.",
                status_code=502,
                error_code="empty_provider_response",
            )

        message = getattr(choices[0], "message", None)
        content = getattr(message, "content", None) or ""
        if isinstance(content, list):
            # Support structured content block lists if returned by a model provider.
            content = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part)
                for part in content
            )

        usage = getattr(response, "usage", None)
        return LLMCompletionResult(
            content=str(content),
            model=getattr(response, "model", None) or fallback_model,
            response_format_mode=mode_name,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            total_tokens=int(getattr(usage, "total_tokens", 0) or 0),
        )
