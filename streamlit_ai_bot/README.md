# AuroraBot — Streaming RAG & AI Agent Streamlit Interface

A responsive, interactive conversational web application built with **Streamlit**, **Python 3**, and **LangChain**. It connects a persistent Retrieval-Augmented Generation (RAG) document pipeline and a tool-calling AI Agent to a real-time streaming chat UI with persistent session history, source citations, document upload management, and graceful error handling.

## Project Structure

```text
streamlit_ai_bot/
├── app.py                      # Main Streamlit conversational UI (chat, streaming, session state)
├── backend/
│   ├── __init__.py
│   ├── rag_pipeline.py         # LangChain loaders (PyPDFLoader, TextLoader), RecursiveCharacterTextSplitter, vector index & streaming
│   ├── agent.py                # LangChain tool-calling AI Agent (search_documents, list_documents, calculator) with streaming
│   └── llm.py                  # Google Gemini & OpenRouter LLM/Embedding configuration + safe error mapping
├── data/
│   └── documents/              # Source PDF and TXT documents (pre-loaded samples + uploaded files)
├── vectorstore/                # Persistent SQLite + NumPy cosine vector storage & hash manifest
├── utils/
│   ├── __init__.py
│   └── helpers.py              # Query validation, filename sanitization, secret redaction, AST calculator, stream helpers
├── tests/
│   ├── test_helpers_and_llm.py # Unit tests for validation, redaction, AST calculator & LLM config
│   ├── test_rag_pipeline.py    # Tests for incremental indexing, PDF/TXT extraction, retrieval & streaming
│   ├── test_agent.py           # Tests for tool-calling RAG+calculator agent loop & streaming
│   └── test_streamlit_app.py   # End-to-end Streamlit AppTest UI & session-state tests
├── .streamlit/config.toml      # Clean light theme and headless server configuration
├── .env.example                # Safe environment variable template
├── .gitignore
├── pytest.ini
├── requirements.txt
└── README.md
```

## Key Features

- **Conversational Chat UI (`FR-01`)**: Uses `st.chat_message()` and `st.chat_input()` with clear user/assistant distinction, starter prompts, and collapsible source/trace panels.
- **Real-Time Streaming (`FR-02`)**: Streams token deltas progressively via LangChain `.stream()` and `st.write_stream()` with retrieval spinners and live `st.status()` tool traces.
- **Persistent Session History (`FR-03`, `FR-04`)**: Preserves messages, citations, tool traces, and settings in `st.session_state` across Streamlit reruns and multi-turn conversations.
- **Dual Mode — RAG & AI Agent (`FR-05`)**:
  - **RAG Assistant**: Incrementally indexes `.pdf`, `.txt`, and `.md` files in `data/documents/`, retrieves top-K semantic chunks from `vectorstore/`, and streams grounded answers citing `[Source N]`.
  - **AI Agent (Tools + RAG)**: Uses LangChain native tool calling (`search_documents`, `list_documents`, `calculator`) with bounded iterations and streamed final synthesis.
- **Error Handling & Conversation Reset (`FR-06`, `FR-07`)**: Rejects empty/whitespace queries cleanly, catches API/auth/connection/upload errors without crashing, redacts configured secrets, and offers one-click **Clear Conversation / New Chat**.

## Setup & Installation

### 1. Create Virtual Environment & Install Dependencies

```powershell
cd streamlit_ai_bot
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and set at least one LLM provider key (`GEMINI_API_KEY` / `GEMINI_KEY` or `OPENROUTER_KEY` / `OPENROUTER_API_KEY`):

```env
GEMINI_API_KEY=your_gemini_api_key_here
OPENROUTER_KEY=your_openrouter_api_key_here
DEFAULT_LLM_MODEL=gemini-4-hydrogen
DEFAULT_EMBEDDING_MODEL=gemini-embedding-001
```

If `GEMINI_API_KEY` is omitted, the app automatically defaults to `local-subword-384` embeddings (offline NumPy embeddings) and OpenRouter models when `OPENROUTER_KEY` is set.

### 3. Run the Streamlit Application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) in your browser.

### 4. Run Automated Tests

```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Screenshots

<a href="./screenshots/aurorabot-2026-12-29.png"><img src="./screenshots/aurorabot-2026-12-29.png" width="420" alt="AuroraBot updated screenshot"></a>

<a href="./screenshots/screenshot-2026-12-06-005931.png"><img src="./screenshots/screenshot-2026-12-06-005931.png" width="420" alt="Screenshot 1"></a>
<a href="./screenshots/screenshot-2026-12-06-010527.png"><img src="./screenshots/screenshot-2026-12-06-010527.png" width="420" alt="Screenshot 2"></a>
<a href="./screenshots/screenshot-2026-12-06-010555.png"><img src="./screenshots/screenshot-2026-12-06-010555.png" width="420" alt="Screenshot 3"></a>
<a href="./screenshots/screenshot-2026-12-06-011109.png"><img src="./screenshots/screenshot-2026-12-06-011109.png" width="420" alt="Screenshot 4"></a>
<a href="./screenshots/screenshot-2026-12-06-011128.png"><img src="./screenshots/screenshot-2026-12-06-011128.png" width="420" alt="Screenshot 5"></a>
<a href="./screenshots/screenshot-2026-12-06-011152.png"><img src="./screenshots/screenshot-2026-12-06-011152.png" width="420" alt="Screenshot 6"></a>
