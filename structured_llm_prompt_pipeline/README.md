# Structured LLM Document Analysis System (DocuSchema AI)

An end-to-end AI-powered document analysis application built with **FastAPI**, **Pydantic v2**, the **Google Gen AI Python SDK** and **OpenAI Python SDK via OpenRouter**, and **Next.js + shadcn/ui**. It converts unstructured **invoices** and **resumes** into strictly validated JSON using parameterized prompt templates, few-shot learning, provider-native JSON Schema structured outputs, and automated validation-guided retry correction.

## Project Structure

```text
structured_llm_prompt_pipeline/
├── .env                         # Environment variables (provider keys, etc.)
├── .env.example                 # Safe configuration template
├── README.md                    # Project setup & usage documentation
├── instructions.md              # Problem statement & requirements
├── backend/
│   ├── main.py                  # FastAPI server + CLI entrypoint
│   ├── config.py                # Environment configuration & model list
│   ├── requirements.txt         # Python dependencies
│   ├── pytest.ini               # Pytest configuration
│   ├── prompts/
│   │   ├── base_prompt.py       # Parameterized prompt compiler & correction turn builder
│   │   ├── invoice_prompt.py    # Invoice prompt template & few-shot examples
│   │   └── resume_prompt.py     # Resume prompt template & few-shot examples
│   ├── schemas/
│   │   ├── invoice_schema.py    # Strict InvoiceAnalysis Pydantic v2 schema
│   │   ├── resume_schema.py     # Strict ResumeAnalysis Pydantic v2 schema
│   │   └── api_schema.py        # Request, response, prompt preview, and telemetry models
│   ├── services/
│   │   ├── gemini_service.py    # Gemini API client and JSON Schema structured output
│   │   ├── openai_service.py    # OpenRouter OpenAI SDK client and error handling
│   │   └── document_analyzer.py # Registry-based pipeline with JSON parse & retry-on-validation loop
│   ├── utils/
│   │   ├── json_parser.py       # Strict JSON parser (unwraps single fences, rejects prose/malformed JSON)
│   │   ├── validator.py         # Pydantic validator, error formatter & strict JSON Schema builder
│   │   └── document_reader.py   # Text extraction for .txt, .md, .pdf, .csv, and .json uploads
│   ├── examples/
│   │   ├── sample_invoice.txt
│   │   ├── sample_invoice_partial.txt
│   │   ├── sample_resume.txt
│   │   ├── sample_resume_graduate.txt
│   │   ├── expected_invoice_output.json
│   │   └── expected_resume_output.json
│   └── tests/
│       ├── test_invoice.py
│       ├── test_resume.py
│       └── test_api_and_pipeline.py
└── frontend/                    # Next.js App Router + Tailwind CSS + shadcn/ui workbench
    ├── next.config.ts           # Proxies /backend-api/* -> http://127.0.0.1:8000/api/*
    └── src/
        ├── app/
        ├── components/
        └── lib/
```

## Key Features

- **Google Gemini and OpenRouter support**: Uses Google's `google-genai` SDK for `gemini-3.8-flash` with JSON Schema output, and the OpenAI SDK through OpenRouter for the five recommended free models plus live-discovered GPT-family models with zero input, output, and request pricing. Provider keys are configured independently.
- **Parameterized Prompt Templates**: Dynamically customize `document_type`, `extraction_fields`, `custom_instructions`, `include_few_shot`, and `strict_schema` via API or UI without changing code.
- **Strict Pydantic v2 Validation**:
  - `InvoiceAnalysis`: Validates ISO dates (`due_date >= invoice_date`), 3-letter ISO currency codes, non-negative prices/totals, positive item quantities, normalized payment status enums, and `extra="forbid"`.
  - `ResumeAnalysis`: Validates RFC emails (`EmailStr`), phone digit formatting, bounded years, deduplicated skill lists, structured education/experience/certifications/projects, and `extra="forbid"`.
- **Self-Correcting Retry Pipeline**: If an AI response fails JSON parsing or Pydantic validation, `DocumentAnalyzerService` sends the exact formatted errors back to the model for automated correction (up to `MAX_VALIDATION_RETRIES`).
- **Next.js + shadcn/ui Workbench**: Paste text or upload `.pdf`/`.txt`/`.md` files, tweak prompt parameters, preview rendered prompts & strict JSON schemas, inspect pipeline trace logs, view structured invoice/resume cards, and copy/export JSON.

## Setup & Installation

### 1. Environment Configuration

Copy `.env.example` to `.env` (or configure your existing `.env`) in the repository root. Add a Gemini Developer API key for the default model; the OpenRouter key is optional if you only use Gemini.

```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENROUTER_KEY=your_openrouter_api_key_here
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1
DEFAULT_MODEL=gemini-3.8-flash
OPENROUTER_MODEL=nvidia/nemotron-3.5-super-vl:free
```

The OpenRouter key accepts `OPENROUTER_KEY`, `OPENROUTER_API_KEY`, or `OPENAI_API_KEY`. The Gemini key accepts `GEMINI_API_KEY`, `GEMINI_KEY`, or `GOOGLE_API_KEY`. Unless overridden by `DEFAULT_MODEL`, `GEMINI_MODEL`, or `OPENROUTER_MODEL`, Gemini Flash 3.8 is the default; OpenRouter model IDs can still be selected in the workbench. The model picker also loads free GPT-family models from the OpenRouter catalog when the OpenRouter key is configured.

### 2. Backend Setup (FastAPI)

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run backend tests:

```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```

Start the FastAPI backend server (`http://127.0.0.1:8000`, Swagger UI at `http://127.0.0.1:8000/docs`):

```powershell
cd backend
.\.venv\Scripts\python.exe main.py serve --host 127.0.0.1 --port 8000
```

CLI usage (analyze a local document directly):

```powershell
cd backend
.\.venv\Scripts\python.exe main.py analyze --type invoice --file examples/sample_invoice.txt
```

### 3. Frontend Setup (Next.js + shadcn/ui)

```powershell
cd frontend
pnpm install
pnpm run dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser. Next.js proxies `/backend-api/*` requests directly to `http://127.0.0.1:8000/api/*` (configurable via `BACKEND_URL`).

## FastAPI Endpoints

- `GET /api/health` — Backend readiness, API key presence, default model, and supported document types
- `GET /api/models` — Gemini Flash 3.8, recommended free OpenRouter models, and GPT-family models currently listed as free by OpenRouter
- `GET /api/document-types` — Registered document types, fields, and strict JSON schemas
- `GET /api/examples` — Bundled sample invoice and resume documents
- `POST /api/prompts/preview` — Render parameterized prompt messages and JSON schema without calling the LLM
- `POST /api/analyze` — Analyze raw document text and return Pydantic-validated JSON + telemetry
- `POST /api/analyze/upload` — Analyze an uploaded `.txt`, `.md`, `.pdf`, `.csv`, or `.json` file

## Screenshots

<a href="./screenshots/docuschema-2026-12-29.png"><img src="./screenshots/docuschema-2026-12-29.png" width="420" alt="DocuSchema updated screenshot"></a>

<a href="./screenshots/screenshot-2026-12-05-175957.png"><img src="./screenshots/screenshot-2026-12-05-175957.png" width="420" alt="Screenshot 1"></a>
<a href="./screenshots/screenshot-2026-12-05-180127.png"><img src="./screenshots/screenshot-2026-12-05-180127.png" width="420" alt="Screenshot 2"></a>
<a href="./screenshots/screenshot-2026-12-05-180433.png"><img src="./screenshots/screenshot-2026-12-05-180433.png" width="420" alt="Screenshot 3"></a>
<a href="./screenshots/screenshot-2026-12-05-181139.png"><img src="./screenshots/screenshot-2026-12-05-181139.png" width="420" alt="Screenshot 4"></a>
<a href="./screenshots/screenshot-2026-12-05-18123774.png"><img src="./screenshots/screenshot-2026-12-05-18123774.png" width="420" alt="Screenshot 5"></a>
<a href="./screenshots/screenshot-2026-12-05-18683.png"><img src="./screenshots/screenshot-2026-12-05-18683.png" width="420" alt="Screenshot 6"></a>
