"""Modular document analysis pipeline orchestrating prompts, LLM calls, and validation."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from config import Settings, get_settings
from prompts.base_prompt import BasePromptTemplate
from prompts.invoice_prompt import INVOICE_PROMPT_TEMPLATE
from prompts.resume_prompt import RESUME_PROMPT_TEMPLATE
from schemas.api_schema import (
    AnalyzeResponse,
    DocumentType,
    DocumentTypeInfo,
    ExtractionMetadata,
    PromptMessagePreview,
    PromptPreviewResponse,
    TokenUsage,
    ValidationAttemptLog,
)
from schemas.invoice_schema import InvoiceAnalysis
from schemas.resume_schema import ResumeAnalysis
from services.gemini_service import GeminiChatService
from services.openai_service import LLMCompletionResult, OpenRouterChatService
from utils.json_parser import JSONParseError, parse_json_response
from utils.validator import (
    SchemaValidationError,
    project_selected_fields,
    to_strict_json_schema,
    validate_extraction_fields,
    validate_payload,
)


@dataclass(frozen=True)
class DocumentTypeSpec:
    """Registry entry coupling a document type with its schema and prompt template."""

    document_type: str
    display_name: str
    description: str
    schema_model: type[BaseModel]
    prompt_template: BasePromptTemplate


class DocumentAnalysisValidationError(ValueError):
    """Raised when LLM output fails JSON parsing or Pydantic validation after retries."""

    def __init__(
        self,
        message: str,
        *,
        errors: list[str],
        attempt_logs: list[ValidationAttemptLog],
        last_raw_output: str = "",
    ) -> None:
        super().__init__(message)
        self.message = message
        self.errors = errors
        self.attempt_logs = attempt_logs
        self.last_raw_output = last_raw_output


class DocumentAnalyzerRegistry:
    """Extensible registry of supported document analysis pipelines."""

    def __init__(self) -> None:
        self._specs: dict[str, DocumentTypeSpec] = {}

    def register(self, spec: DocumentTypeSpec) -> None:
        """Register or replace a document type specification."""
        self._specs[spec.document_type] = spec

    def get(self, document_type: str) -> DocumentTypeSpec:
        """Retrieve a registered document type specification or raise ValueError."""
        if document_type not in self._specs:
            supported = ", ".join(sorted(self._specs.keys()))
            raise ValueError(
                f"Unsupported document_type '{document_type}'. Supported types: {supported}."
            )
        return self._specs[document_type]

    def list_specs(self) -> list[DocumentTypeInfo]:
        """Return schema and field metadata for every registered document type."""
        items: list[DocumentTypeInfo] = []
        for spec in self._specs.values():
            items.append(
                DocumentTypeInfo(
                    document_type=spec.document_type,
                    display_name=spec.display_name,
                    description=spec.description,
                    fields=list(spec.schema_model.model_fields.keys()),
                    json_schema=to_strict_json_schema(spec.schema_model),
                )
            )
        return items

    def supported_types(self) -> list[str]:
        """Return registered document type identifiers."""
        return list(self._specs.keys())


def build_default_registry() -> DocumentAnalyzerRegistry:
    """Create the default registry with invoice and resume analyzers."""
    registry = DocumentAnalyzerRegistry()
    registry.register(
        DocumentTypeSpec(
            document_type="invoice",
            display_name="Invoice",
            description="Extract vendor, customer, dates, line items, taxes, discounts, totals, and payment status.",
            schema_model=InvoiceAnalysis,
            prompt_template=INVOICE_PROMPT_TEMPLATE,
        )
    )
    registry.register(
        DocumentTypeSpec(
            document_type="resume",
            display_name="Resume / CV",
            description="Extract candidate profile, contact details, education, work history, skills, certifications, and projects.",
            schema_model=ResumeAnalysis,
            prompt_template=RESUME_PROMPT_TEMPLATE,
        )
    )
    return registry


class DocumentAnalyzerService:
    """End-to-end document extraction service with schema validation and correction retries."""

    def __init__(
        self,
        *,
        llm_service: OpenRouterChatService | None = None,
        gemini_service: GeminiChatService | None = None,
        registry: DocumentAnalyzerRegistry | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self._injected_llm_service = llm_service
        self.llm_service = llm_service or OpenRouterChatService(settings=self.settings)
        self.gemini_service = gemini_service or GeminiChatService(settings=self.settings)
        self.registry = registry or build_default_registry()

    def preview_prompt(
        self,
        *,
        document_type: DocumentType,
        document_text: str,
        extraction_fields: list[str] | None = None,
        custom_instructions: str | None = None,
        include_few_shot: bool = True,
        strict_schema: bool = True,
    ) -> PromptPreviewResponse:
        """Render the parameterized prompt and JSON Schema without invoking the LLM."""
        spec = self.registry.get(document_type)
        selected_fields = validate_extraction_fields(extraction_fields, spec.schema_model)
        rendered = spec.prompt_template.render_messages(
            document_text,
            extraction_fields=extraction_fields,
            custom_instructions=custom_instructions,
            include_few_shot=include_few_shot,
            strict_schema=strict_schema,
        )
        return PromptPreviewResponse(
            document_type=document_type,
            messages=[PromptMessagePreview(**msg) for msg in rendered],
            json_schema=to_strict_json_schema(spec.schema_model),
            selected_fields=selected_fields,
        )

    def analyze(
        self,
        *,
        document_text: str,
        document_type: DocumentType,
        extraction_fields: list[str] | None = None,
        custom_instructions: str | None = None,
        include_few_shot: bool = True,
        strict_schema: bool = True,
        model: str | None = None,
        temperature: float = 0.0,
        max_validation_retries: int | None = None,
    ) -> AnalyzeResponse:
        """Extract, parse, and validate structured document JSON with automatic correction retries."""
        start_time = time.perf_counter()
        spec = self.registry.get(document_type)
        validated_fields = validate_extraction_fields(extraction_fields, spec.schema_model)
        all_fields = list(spec.schema_model.model_fields.keys())
        is_subset = bool(extraction_fields) and len(validated_fields) < len(all_fields)

        strict_json_schema = to_strict_json_schema(spec.schema_model)
        messages = spec.prompt_template.render_messages(
            document_text,
            extraction_fields=extraction_fields,
            custom_instructions=custom_instructions,
            include_few_shot=include_few_shot,
            strict_schema=strict_schema,
        )

        retry_budget = (
            self.settings.max_validation_retries
            if max_validation_retries is None
            else max_validation_retries
        )
        total_attempts = 1 + max(0, retry_budget)

        attempt_logs: list[ValidationAttemptLog] = []
        total_prompt_tokens = 0
        total_completion_tokens = 0
        total_tokens = 0
        last_raw_output = ""
        last_errors: list[str] = []
        last_completion: LLMCompletionResult | None = None
        selected_model = (model or self.settings.default_model).strip()
        completion_service = self.llm_service
        if self._injected_llm_service is None and selected_model.startswith("gemini-"):
            completion_service = self.gemini_service

        for attempt in range(1, total_attempts + 1):
            completion = completion_service.create_structured_completion(
                messages=messages,
                schema_name=f"{document_type}_extraction",
                json_schema=strict_json_schema,
                model=model,
                temperature=temperature,
                strict_schema=strict_schema,
            )
            last_completion = completion
            last_raw_output = completion.content
            total_prompt_tokens += completion.prompt_tokens
            total_completion_tokens += completion.completion_tokens
            total_tokens += completion.total_tokens

            try:
                parsed = parse_json_response(completion.content)
                validated = validate_payload(parsed, spec.schema_model)
            except JSONParseError as exc:
                last_errors = [exc.message]
                attempt_logs.append(
                    ValidationAttemptLog(
                        attempt=attempt,
                        mode=completion.response_format_mode,
                        status="json_error",
                        errors=last_errors,
                    )
                )
            except SchemaValidationError as exc:
                last_errors = exc.errors
                attempt_logs.append(
                    ValidationAttemptLog(
                        attempt=attempt,
                        mode=completion.response_format_mode,
                        status="validation_error",
                        errors=last_errors,
                    )
                )
            else:
                attempt_logs.append(
                    ValidationAttemptLog(
                        attempt=attempt,
                        mode=completion.response_format_mode,
                        status="passed",
                        errors=[],
                    )
                )
                elapsed_ms = int((time.perf_counter() - start_time) * 1000)
                selected_data = (
                    project_selected_fields(validated, validated_fields) if is_subset else None
                )
                return AnalyzeResponse(
                    success=True,
                    document_type=document_type,
                    data=validated,  # type: ignore[arg-type]
                    selected_data=selected_data,
                    metadata=ExtractionMetadata(
                        model_used=completion.model,
                        response_format_mode=completion.response_format_mode,
                        attempts=attempt,
                        retries_used=attempt - 1,
                        latency_ms=elapsed_ms,
                        few_shot_enabled=include_few_shot,
                        strict_schema_requested=strict_schema,
                        usage=TokenUsage(
                            prompt_tokens=total_prompt_tokens,
                            completion_tokens=total_completion_tokens,
                            total_tokens=total_tokens,
                        ),
                        attempt_logs=attempt_logs,
                    ),
                )

            if attempt < total_attempts:
                messages = spec.prompt_template.render_correction_messages(
                    messages,
                    last_raw_output,
                    last_errors,
                )

        raise DocumentAnalysisValidationError(
            f"Extraction failed schema validation after {total_attempts} attempt(s): "
            + "; ".join(last_errors),
            errors=last_errors,
            attempt_logs=attempt_logs,
            last_raw_output=last_raw_output,
        )
