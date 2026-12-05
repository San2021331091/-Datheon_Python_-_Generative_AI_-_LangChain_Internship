"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


class ConfigurationError(ValueError):
    """Raised when required environment configuration is missing or invalid."""


def _positive_int(name: str, default: int) -> int:
    raw_value = os.getenv(name, str(default)).strip()
    try:
        value = int(raw_value)
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a positive integer.") from exc
    if value < 1:
        raise ConfigurationError(f"{name} must be a positive integer.")
    return value


@dataclass(frozen=True)
class Settings:
    """Validated runtime settings for the research agent."""

    openai_api_key: str
    model_name: str
    workspace_dir: Path
    max_agent_iterations: int
    max_file_bytes: int
    tavily_api_key: str = ""
    api_base_url: str = "https://openrouter.ai/api/v1"


def load_settings() -> Settings:
    """Load settings and fail with actionable messages without exposing secrets."""
    api_key = next(
        (
            os.getenv(name, "").strip()
            for name in ("OPENROUTER_API_KEY", "OPENROUTER_KEY", "OPENAI_API_KEY")
            if os.getenv(name, "").strip()
        ),
        "",
    )
    if not api_key:
        raise ConfigurationError(
            "An OpenRouter API key is missing. Set OPENROUTER_API_KEY or OPENROUTER_KEY in .env."
        )

    model_name = os.getenv("MODEL_NAME", "").strip() or "deepseek/deepseek-v4-flash"

    tavily_api_key = os.getenv("TAVILY_API_KEY", "").strip()
    if not tavily_api_key:
        raise ConfigurationError(
            "A Tavily API key is missing. Set TAVILY_API_KEY in .env."
        )

    workspace_value = os.getenv("WORKSPACE_DIR", "./workspace").strip()
    if not workspace_value:
        raise ConfigurationError("WORKSPACE_DIR must not be empty.")
    workspace_dir = Path(workspace_value).expanduser()
    if not workspace_dir.is_absolute():
        workspace_dir = PROJECT_ROOT / workspace_dir
    workspace_dir = workspace_dir.resolve()
    if not workspace_dir.is_dir():
        raise ConfigurationError(
            f"Workspace directory does not exist: {workspace_dir}"
        )

    return Settings(
        openai_api_key=api_key,
        model_name=model_name,
        workspace_dir=workspace_dir,
        max_agent_iterations=_positive_int("MAX_AGENT_ITERATIONS", 6),
        max_file_bytes=_positive_int("MAX_FILE_BYTES", 200_000),
        tavily_api_key=tavily_api_key,
        api_base_url=os.getenv(
            "OPENROUTER_BASE_URL",
            "https://openrouter.ai/api/v1",
        ).strip().rstrip("/"),
    )
