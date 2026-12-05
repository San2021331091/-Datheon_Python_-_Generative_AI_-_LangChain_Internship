import type {
  AnalyzeResponse,
  ApiErrorPayload,
  DocumentType,
  DocumentTypeInfo,
  ExampleDocumentInfo,
  HealthResponse,
  ModelsResponse,
  PromptPreviewResponse,
} from "./types";

const API_BASE = process.env.NEXT_PUBLIC_API_BASE || "/backend-api";

export class ApiRequestError extends Error {
  status: number;
  errorCode?: string;
  errors?: string[];

  constructor(status: number, payload: ApiErrorPayload) {
    super(payload.detail || `Request failed with status ${status}`);
    this.status = status;
    this.errorCode = payload.error_code;
    this.errors = payload.errors;
  }
}

async function handleResponse<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let payload: ApiErrorPayload = {
      detail: `HTTP ${res.status} ${res.statusText}`,
    };
    try {
      const parsed = await res.json();
      if (parsed && typeof parsed === "object") {
        payload = {
          detail:
            typeof parsed.detail === "string"
              ? parsed.detail
              : JSON.stringify(parsed.detail ?? payload.detail),
          error_code: parsed.error_code,
          errors: Array.isArray(parsed.errors) ? parsed.errors : undefined,
          attempt_logs: Array.isArray(parsed.attempt_logs)
            ? parsed.attempt_logs
            : undefined,
        };
      }
    } catch {
      // Ignore non-JSON error responses.
    }
    throw new ApiRequestError(res.status, payload);
  }
  return (await res.json()) as T;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/health`, { cache: "no-store" });
  return handleResponse<HealthResponse>(res);
}

export async function fetchModels(): Promise<ModelsResponse> {
  const res = await fetch(`${API_BASE}/models`, { cache: "no-store" });
  return handleResponse<ModelsResponse>(res);
}

export async function fetchDocumentTypes(): Promise<DocumentTypeInfo[]> {
  const res = await fetch(`${API_BASE}/document-types`, { cache: "no-store" });
  return handleResponse<DocumentTypeInfo[]>(res);
}

export async function fetchExamples(): Promise<ExampleDocumentInfo[]> {
  const res = await fetch(`${API_BASE}/examples`, { cache: "no-store" });
  return handleResponse<ExampleDocumentInfo[]>(res);
}

export async function previewPrompt(params: {
  document_type: DocumentType;
  document_text: string;
  extraction_fields?: string[] | null;
  custom_instructions?: string | null;
  include_few_shot: boolean;
  strict_schema: boolean;
}): Promise<PromptPreviewResponse> {
  const res = await fetch(`${API_BASE}/prompts/preview`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return handleResponse<PromptPreviewResponse>(res);
}

export async function analyzeText(params: {
  document_type: DocumentType;
  document_text: string;
  extraction_fields?: string[] | null;
  custom_instructions?: string | null;
  include_few_shot: boolean;
  strict_schema: boolean;
  model?: string | null;
  temperature?: number;
}): Promise<AnalyzeResponse> {
  const res = await fetch(`${API_BASE}/analyze`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(params),
  });
  return handleResponse<AnalyzeResponse>(res);
}

export async function analyzeFileUpload(params: {
  file: File;
  document_type: DocumentType;
  extraction_fields?: string[] | null;
  custom_instructions?: string | null;
  include_few_shot: boolean;
  strict_schema: boolean;
  model?: string | null;
}): Promise<AnalyzeResponse> {
  const formData = new FormData();
  formData.append("file", params.file);
  formData.append("document_type", params.document_type);
  formData.append("include_few_shot", String(params.include_few_shot));
  formData.append("strict_schema", String(params.strict_schema));
  if (params.extraction_fields && params.extraction_fields.length > 0) {
    formData.append("extraction_fields", JSON.stringify(params.extraction_fields));
  }
  if (params.custom_instructions && params.custom_instructions.trim()) {
    formData.append("custom_instructions", params.custom_instructions.trim());
  }
  if (params.model && params.model.trim()) {
    formData.append("model", params.model.trim());
  }

  const res = await fetch(`${API_BASE}/analyze/upload`, {
    method: "POST",
    body: formData,
  });
  return handleResponse<AnalyzeResponse>(res);
}
