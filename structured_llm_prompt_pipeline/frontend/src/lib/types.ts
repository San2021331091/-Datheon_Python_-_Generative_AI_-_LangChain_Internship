export type DocumentType = "invoice" | "resume";

export interface SellerInfo {
  name: string | null;
  address: string | null;
}

export interface CustomerInfo {
  name: string | null;
  billing_address: string | null;
}

export interface InvoiceItem {
  description: string;
  quantity: number;
  unit_price: number;
  total: number;
}

export interface InvoiceAnalysis {
  document_type: "invoice";
  invoice_number: string | null;
  invoice_date: string | null;
  due_date: string | null;
  seller: SellerInfo;
  customer: CustomerInfo;
  items: InvoiceItem[];
  subtotal: number | null;
  tax: number | null;
  discount: number | null;
  total_amount: number | null;
  currency: string | null;
  payment_status: string | null;
}

export interface EducationEntry {
  degree: string;
  institution: string;
  field_of_study: string | null;
  graduation_year: number | null;
  gpa: string | null;
}

export interface WorkExperienceEntry {
  job_title: string;
  company: string;
  location: string | null;
  start_date: string | null;
  end_date: string | null;
  responsibilities: string[];
}

export interface CertificationEntry {
  name: string;
  issuer: string | null;
  year: number | null;
}

export interface ProjectEntry {
  name: string;
  description: string | null;
  technologies: string[];
  url: string | null;
}

export interface ResumeAnalysis {
  document_type: "resume";
  candidate_name: string | null;
  email: string | null;
  phone: string | null;
  location: string | null;
  professional_summary: string | null;
  education: EducationEntry[];
  work_experience: WorkExperienceEntry[];
  technical_skills: string[];
  soft_skills: string[];
  certifications: CertificationEntry[];
  projects: ProjectEntry[];
  languages: string[];
  years_of_experience: number | null;
}

export interface TokenUsage {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
}

export interface ValidationAttemptLog {
  attempt: number;
  mode: string;
  status: "passed" | "json_error" | "validation_error";
  errors: string[];
}

export interface ExtractionMetadata {
  model_used: string;
  response_format_mode: string;
  attempts: number;
  retries_used: number;
  latency_ms: number;
  few_shot_enabled: boolean;
  strict_schema_requested: boolean;
  usage: TokenUsage;
  attempt_logs: ValidationAttemptLog[];
}

export interface AnalyzeResponse {
  success: boolean;
  document_type: DocumentType;
  data: InvoiceAnalysis | ResumeAnalysis;
  selected_data: Record<string, unknown> | null;
  metadata: ExtractionMetadata;
}

export interface DocumentTypeInfo {
  document_type: DocumentType;
  display_name: string;
  description: string;
  fields: string[];
  json_schema: Record<string, unknown>;
}

export interface ExampleDocumentInfo {
  id: string;
  title: string;
  document_type: DocumentType;
  description: string;
  content: string;
}

export interface ModelOption {
  id: string;
  label: string;
  provider: string;
  notes: string;
}

export interface ModelsResponse {
  default_model: string;
  models: ModelOption[];
  free_gpt_models_found?: number;
  openrouter_catalog_status?: "available" | "unavailable";
}

export interface HealthResponse {
  status: "ok";
  api_configured: boolean;
  gemini_api_configured: boolean;
  openrouter_api_configured: boolean;
  base_url: string;
  default_model: string;
  supported_document_types: string[];
}

export interface PromptMessagePreview {
  role: string;
  content: string;
}

export interface PromptPreviewResponse {
  document_type: DocumentType;
  messages: PromptMessagePreview[];
  json_schema: Record<string, unknown>;
  selected_fields: string[];
}

export interface ApiErrorPayload {
  detail: string;
  error_code?: string;
  errors?: string[];
  attempt_logs?: ValidationAttemptLog[];
}
