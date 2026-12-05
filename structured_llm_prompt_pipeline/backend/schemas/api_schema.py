"""FastAPI request, response, and metadata schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

from schemas.invoice_schema import InvoiceAnalysis
from schemas.resume_schema import ResumeAnalysis

DocumentType = Literal["invoice", "resume"]


class PromptParameters(BaseModel):
    """Dynamic parameters controlling prompt rendering and extraction behavior."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_type: DocumentType = Field(
        ...,
        description="Target document type to analyze ('invoice' or 'resume').",
    )
    extraction_fields: Optional[list[str]] = Field(
        default=None,
        description="Optional subset of top-level schema fields to emphasize during extraction.",
    )
    custom_instructions: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional user-supplied instructions injected into the prompt template.",
    )
    include_few_shot: bool = Field(
        default=True,
        description="Whether to include curated few-shot examples in the prompt.",
    )
    strict_schema: bool = Field(
        default=True,
        description="Whether to enforce provider JSON Schema mode when supported.",
    )


class AnalyzeRequest(BaseModel):
    """Payload for POST /api/analyze."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_text: str = Field(
        ...,
        min_length=10,
        max_length=150000,
        description="Raw unstructured text content of the invoice or resume.",
    )
    document_type: DocumentType = Field(
        ...,
        description="Document category ('invoice' or 'resume').",
    )
    extraction_fields: Optional[list[str]] = Field(
        default=None,
        description="Optional subset of top-level fields to highlight and project.",
    )
    custom_instructions: Optional[str] = Field(
        default=None,
        max_length=2000,
        description="Optional custom analysis instructions appended to prompt template.",
    )
    include_few_shot: bool = Field(
        default=True,
        description="Include few-shot examples in the prompt.",
    )
    strict_schema: bool = Field(
        default=True,
        description="Use provider-supported JSON Schema mode first when available.",
    )
    model: Optional[str] = Field(
        default=None,
        description="Provider model ID override (defaults to configured model).",
    )
    temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Sampling temperature (0.0 recommended for deterministic extraction).",
    )
    max_validation_retries: Optional[int] = Field(
        default=None,
        ge=0,
        le=5,
        description="Override maximum correction retries on JSON or Pydantic validation failure.",
    )


class PromptPreviewRequest(BaseModel):
    """Payload for POST /api/prompts/preview."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_text: str = Field(
        default="<sample document content>",
        min_length=1,
        max_length=150000,
    )
    document_type: DocumentType
    extraction_fields: Optional[list[str]] = None
    custom_instructions: Optional[str] = Field(default=None, max_length=2000)
    include_few_shot: bool = True
    strict_schema: bool = True


class TokenUsage(BaseModel):
    """Token accounting returned by the model provider."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ValidationAttemptLog(BaseModel):
    """Diagnostic record for each generation/validation attempt."""

    attempt: int
    mode: str
    status: Literal["passed", "json_error", "validation_error"]
    errors: list[str] = Field(default_factory=list)


class ExtractionMetadata(BaseModel):
    """Operational telemetry accompanying an analysis response."""

    model_used: str
    response_format_mode: str
    attempts: int
    retries_used: int
    latency_ms: int
    few_shot_enabled: bool
    strict_schema_requested: bool
    usage: TokenUsage = Field(default_factory=TokenUsage)
    attempt_logs: list[ValidationAttemptLog] = Field(default_factory=list)


class AnalyzeResponse(BaseModel):
    """Structured response returned by POST /api/analyze and /api/analyze/upload."""

    success: bool = True
    document_type: DocumentType
    data: InvoiceAnalysis | ResumeAnalysis
    selected_data: Optional[dict[str, Any]] = Field(
        default=None,
        description="Projected subset matching extraction_fields when a subset is requested.",
    )
    metadata: ExtractionMetadata


class DocumentTypeInfo(BaseModel):
    """Metadata describing a registered document analyzer type."""

    document_type: str
    display_name: str
    description: str
    fields: list[str]
    json_schema: dict[str, Any]


class ExampleDocumentInfo(BaseModel):
    """Bundled sample document available for testing in the UI."""

    id: str
    title: str
    document_type: DocumentType
    description: str
    content: str


class PromptMessagePreview(BaseModel):
    """Single rendered chat message."""

    role: str
    content: str


class PromptPreviewResponse(BaseModel):
    """Rendered parameterized prompt messages and JSON schema preview."""

    document_type: DocumentType
    messages: list[PromptMessagePreview]
    json_schema: dict[str, Any]
    selected_fields: list[str]


class HealthResponse(BaseModel):
    """Backend health and configuration readiness payload."""

    status: Literal["ok"] = "ok"
    api_configured: bool
    gemini_api_configured: bool
    openrouter_api_configured: bool
    base_url: str
    default_model: str
    supported_document_types: list[str]
