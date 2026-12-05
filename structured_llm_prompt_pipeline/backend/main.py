"""FastAPI application and CLI entrypoint for the AI Document Analyzer."""

from __future__ import annotations

import argparse
import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

import uvicorn
from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import RECOMMENDED_MODELS, Settings, get_settings
from schemas.api_schema import (
    AnalyzeRequest,
    AnalyzeResponse,
    DocumentType,
    DocumentTypeInfo,
    ExampleDocumentInfo,
    HealthResponse,
    PromptPreviewRequest,
    PromptPreviewResponse,
)
from services.document_analyzer import (
    DocumentAnalysisValidationError,
    DocumentAnalyzerService,
)
from services.openrouter_catalog import OpenRouterModelCatalog
from services.openai_service import LLMServiceError
from utils.document_reader import DocumentReadError, extract_text_from_upload

EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"


@lru_cache(maxsize=1)
def get_analyzer_service() -> DocumentAnalyzerService:
    """Provide a singleton DocumentAnalyzerService for FastAPI route handlers."""
    return DocumentAnalyzerService()


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    cfg = settings or get_settings()
    openrouter_catalog = OpenRouterModelCatalog(settings=cfg)

    application = FastAPI(
        title=cfg.app_name,
        version="1.0.0",
        description=(
            "Structured LLM prompt pipeline for analyzing invoices and resumes via "
            "Google Gemini or OpenRouter-compatible APIs with Pydantic validation."
        ),
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(LLMServiceError)
    async def llm_error_handler(_request: Request, exc: LLMServiceError) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.message,
                "error_code": exc.error_code,
            },
        )

    @application.exception_handler(DocumentAnalysisValidationError)
    async def validation_error_handler(
        _request: Request, exc: DocumentAnalysisValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={
                "detail": exc.message,
                "error_code": "schema_validation_failed",
                "errors": exc.errors,
                "attempt_logs": [log.model_dump() for log in exc.attempt_logs],
            },
        )

    @application.get("/api/health", response_model=HealthResponse, tags=["system"])
    def health(
        analyzer: DocumentAnalyzerService = Depends(get_analyzer_service),
    ) -> HealthResponse:
        """Report service readiness and configuration state."""
        return HealthResponse(
            status="ok",
            api_configured=cfg.is_configured_for_model(cfg.default_model),
            gemini_api_configured=bool(cfg.gemini_api_key),
            openrouter_api_configured=bool(cfg.api_key),
            base_url=(
                "https://generativelanguage.googleapis.com"
                if cfg.default_model.startswith("gemini-")
                else cfg.base_url
            ),
            default_model=cfg.default_model,
            supported_document_types=analyzer.registry.supported_types(),
        )

    @application.get("/api/models", tags=["system"])
    def list_models() -> dict[str, object]:
        """Return Gemini, recommended OpenRouter, and free GPT catalog models."""
        models = [dict(model) for model in RECOMMENDED_MODELS]
        discovered_models, catalog_status = openrouter_catalog.list_free_gpt_models()
        known_ids = {model["id"] for model in models}
        for model in discovered_models:
            if model["id"] not in known_ids:
                models.append(model)
                known_ids.add(model["id"])
        return {
            "default_model": cfg.default_model,
            "models": models,
            "free_gpt_models_found": len(discovered_models),
            "openrouter_catalog_status": catalog_status,
        }

    @application.get(
        "/api/document-types",
        response_model=list[DocumentTypeInfo],
        tags=["schemas"],
    )
    def list_document_types(
        analyzer: DocumentAnalyzerService = Depends(get_analyzer_service),
    ) -> list[DocumentTypeInfo]:
        """Return registered document types, extraction fields, and strict JSON schemas."""
        return analyzer.registry.list_specs()

    @application.get(
        "/api/examples",
        response_model=list[ExampleDocumentInfo],
        tags=["examples"],
    )
    def list_examples() -> list[ExampleDocumentInfo]:
        """Return bundled sample invoice and resume documents for quick testing."""
        catalog: list[tuple[str, str, DocumentType, str, str]] = [
            (
                "invoice-full",
                "Enterprise Cloud Invoice",
                "invoice",
                "Multi-line invoice with discount, tax, billing addresses, and pending status.",
                "sample_invoice.txt",
            ),
            (
                "invoice-partial",
                "Partial Studio Invoice",
                "invoice",
                "Minimal invoice missing due date, billing address, discount, and status (tests null defaults).",
                "sample_invoice_partial.txt",
            ),
            (
                "resume-senior",
                "Senior AI Engineer Resume",
                "resume",
                "Full resume with work experience, education, skills, certifications, and projects.",
                "sample_resume.txt",
            ),
            (
                "resume-graduate",
                "Entry-Level Graduate Resume",
                "resume",
                "Concise graduate resume with empty work history and projects (tests empty arrays).",
                "sample_resume_graduate.txt",
            ),
        ]
        items: list[ExampleDocumentInfo] = []
        for item_id, title, doc_type, desc, filename in catalog:
            file_path = EXAMPLES_DIR / filename
            if file_path.exists():
                items.append(
                    ExampleDocumentInfo(
                        id=item_id,
                        title=title,
                        document_type=doc_type,
                        description=desc,
                        content=file_path.read_text(encoding="utf-8"),
                    )
                )
        return items

    @application.post(
        "/api/prompts/preview",
        response_model=PromptPreviewResponse,
        tags=["prompts"],
    )
    def preview_prompt(
        payload: PromptPreviewRequest,
        analyzer: DocumentAnalyzerService = Depends(get_analyzer_service),
    ) -> PromptPreviewResponse:
        """Preview rendered parameterized prompt messages and target JSON schema."""
        try:
            return analyzer.preview_prompt(
                document_type=payload.document_type,
                document_text=payload.document_text,
                extraction_fields=payload.extraction_fields,
                custom_instructions=payload.custom_instructions,
                include_few_shot=payload.include_few_shot,
                strict_schema=payload.strict_schema,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post(
        "/api/analyze",
        response_model=AnalyzeResponse,
        tags=["analysis"],
    )
    def analyze_document(
        payload: AnalyzeRequest,
        analyzer: DocumentAnalyzerService = Depends(get_analyzer_service),
    ) -> AnalyzeResponse:
        """Analyze raw document text and return strictly validated structured JSON."""
        try:
            return analyzer.analyze(
                document_text=payload.document_text,
                document_type=payload.document_type,
                extraction_fields=payload.extraction_fields,
                custom_instructions=payload.custom_instructions,
                include_few_shot=payload.include_few_shot,
                strict_schema=payload.strict_schema,
                model=payload.model,
                temperature=payload.temperature,
                max_validation_retries=payload.max_validation_retries,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @application.post(
        "/api/analyze/upload",
        response_model=AnalyzeResponse,
        tags=["analysis"],
    )
    async def analyze_uploaded_document(
        file: UploadFile = File(...),
        document_type: DocumentType = Form(...),
        extraction_fields: Optional[str] = Form(default=None),
        custom_instructions: Optional[str] = Form(default=None),
        include_few_shot: bool = Form(default=True),
        strict_schema: bool = Form(default=True),
        model: Optional[str] = Form(default=None),
        temperature: float = Form(default=0.0),
        analyzer: DocumentAnalyzerService = Depends(get_analyzer_service),
    ) -> AnalyzeResponse:
        """Analyze an uploaded .txt, .md, .pdf, .csv, or .json document."""
        raw_bytes = await file.read()
        try:
            document_text = extract_text_from_upload(file.filename or "upload.txt", raw_bytes)
        except DocumentReadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        parsed_fields: list[str] | None = None
        if extraction_fields and extraction_fields.strip():
            stripped = extraction_fields.strip()
            if stripped.startswith("["):
                try:
                    decoded = json.loads(stripped)
                    if not isinstance(decoded, list):
                        raise ValueError("extraction_fields JSON must be an array.")
                    parsed_fields = [str(x) for x in decoded]
                except Exception as exc:
                    raise HTTPException(status_code=400, detail=f"Invalid extraction_fields: {exc}") from exc
            else:
                parsed_fields = [part.strip() for part in stripped.split(",") if part.strip()]

        try:
            return analyzer.analyze(
                document_text=document_text,
                document_type=document_type,
                extraction_fields=parsed_fields,
                custom_instructions=custom_instructions,
                include_few_shot=include_few_shot,
                strict_schema=strict_schema,
                model=model,
                temperature=temperature,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return application


app = create_app()


def _run_cli() -> None:
    """CLI entrypoint supporting both FastAPI server launch and direct file analysis."""
    parser = argparse.ArgumentParser(description="AI Document Analyzer Backend & CLI")
    subparsers = parser.add_subparsers(dest="command")

    serve_cmd = subparsers.add_parser("serve", help="Run the FastAPI server.")
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)
    serve_cmd.add_argument("--reload", action="store_true")

    analyze_cmd = subparsers.add_parser("analyze", help="Analyze a local text/PDF file.")
    analyze_cmd.add_argument("--type", required=True, choices=["invoice", "resume"])
    analyze_cmd.add_argument("--file", required=True, help="Path to document file.")
    analyze_cmd.add_argument("--model", default=None)
    analyze_cmd.add_argument("--no-few-shot", action="store_true")
    analyze_cmd.add_argument("--instructions", default=None)

    args = parser.parse_args()
    if args.command == "analyze":
        target_path = Path(args.file)
        text = extract_text_from_upload(target_path.name, target_path.read_bytes())
        service = DocumentAnalyzerService()
        result = service.analyze(
            document_text=text,
            document_type=args.type,
            custom_instructions=args.instructions,
            include_few_shot=not args.no_few_shot,
            model=args.model,
        )
        print(result.model_dump_json(indent=2))
        return

    host = getattr(args, "host", "127.0.0.1")
    port = getattr(args, "port", 8000)
    reload_flag = getattr(args, "reload", False)
    uvicorn.run("main:app", host=host, port=port, reload=reload_flag)


if __name__ == "__main__":
    _run_cli()
