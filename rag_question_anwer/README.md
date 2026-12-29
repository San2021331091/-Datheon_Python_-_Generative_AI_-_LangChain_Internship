# 🧠 DocuMind — RAG Question Answering System

<p align="center">
  <strong>AI-Powered Document Question Answering with Retrieval-Augmented Generation (RAG)</strong>
</p>

<p align="center">
  Built with LangChain, FastAPI, Google Gemini, OpenRouter, FAISS, ChromaDB, and Nuxt.
</p>

---

## 📌 Overview

**DocuMind RAG Workbench** is an AI-powered document question-answering application that allows users to upload PDF and TXT documents, process their contents, generate vector embeddings, and ask questions using natural language.

The application implements **Retrieval-Augmented Generation (RAG)** to provide context-aware answers grounded in uploaded documents rather than relying entirely on an LLM's pre-trained knowledge.

Users can manage their document knowledge base, select different embedding models and vector databases, search relevant document chunks, and receive AI-generated answers with source references.

## ✨ Features

### 📄 Document Management

- Upload multiple PDF and TXT documents.
- Load built-in example documents.
- Extract text from uploaded documents.
- Configure chunk size and chunk overlap.
- View indexed documents and their metadata.
- Inspect document chunks.
- Delete individual documents or clear the entire knowledge base.

### 🤖 AI-Powered Question Answering

- Ask natural-language questions about uploaded documents.
- Retrieve relevant document chunks using semantic similarity.
- Generate context-aware answers using LLMs.
- Display retrieved source documents and page references.
- Support similarity and Maximum Marginal Relevance (MMR) retrieval.

### 🔗 Multiple LLM Providers

- Google Gemini API.
- OpenRouter API.
- Support for configurable language models.
- Model availability and configuration detection.

### 🧬 Embedding Models

- Gemini Embedding 001.
- Local ONNX MiniLM-L6-v2.
- Local Subword-384 (offline embedding option).

### 🗄️ Vector Database Support

Choose from three vector storage backends:

| Vector Store | Description |
|---|---|
| ChromaDB | Persistent vector database |
| FAISS | High-performance local similarity search |
| SQLite + NumPy | Persistent local vector storage |

### 🖥️ Modern User Interface

- Nuxt 4 and Vue 3 frontend.
- Document upload interface.
- Interactive AI chat workspace.
- Knowledge base management.
- Document search interface.
- Model and vector database configuration.
- Responsive user experience.

### 🔒 Additional Capabilities

- File validation and upload security.
- Configurable upload size limits.
- Persistent document and vector storage.
- API error handling.
- Automated backend tests.
- Docker-based backend deployment.

---

## 🏗️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| AI Framework | LangChain |
| Backend | FastAPI |
| Frontend | Nuxt 4, Vue 3 |
| Styling | Tailwind CSS |
| LLM Providers | Google Gemini, OpenRouter |
| Embeddings | Gemini, ONNX MiniLM, Subword |
| Vector Databases | FAISS, ChromaDB, SQLite + NumPy |
| Document Processing | PyPDF |
| Data Validation | Pydantic |
| Deployment | Docker, Docker Compose |
| Testing | Pytest |

---

## ⚙️ How It Works

The application follows a Retrieval-Augmented Generation architecture.

```mermaid
flowchart TD
    A[Upload PDF / TXT Documents] --> B[Document Loader]
    B --> C[Text Extraction]
    C --> D[Text Chunking]
    D --> E[Embedding Generation]
    E --> F[Vector Database]
    G[User Question] --> H[Question Embedding]
    H --> I[Similarity Search / MMR]
    F --> I
    I --> J[Relevant Context Retrieval]
    J --> K[LLM - Gemini / OpenRouter]
    K --> L[Grounded Answer + Sources]
```

### RAG Pipeline

1. **Document Upload:** Users upload PDF or TXT files.
2. **Text Extraction:** The document loader extracts readable text.
3. **Text Chunking:** Documents are divided into smaller chunks using LangChain's recursive text-splitting approach.
4. **Embedding Generation:** Each chunk is converted into a numerical vector representation.
5. **Vector Storage:** Embeddings and document metadata are stored in the selected vector database.
6. **Question Processing:** The user's question is converted into an embedding.
7. **Retrieval:** Relevant chunks are retrieved using similarity search or MMR.
8. **Context Generation:** Retrieved chunks are supplied as context to the selected LLM.
9. **Answer Generation:** The LLM generates a context-aware response with source references.

---

## 📂 Project Structure

```text
rag_question_anwer/
│
├── backend/
│   ├── examples/
│   │   ├── sample_company_handbook.txt
│   │   ├── sample_quarterly_report.pdf
│   │   └── sample_rag_architecture.txt
│   │
│   ├── schemas/
│   │   └── api_schema.py
│   │
│   ├── services/
│   │   ├── document_loader.py
│   │   ├── embeddings.py
│   │   ├── llm_provider.py
│   │   ├── rag_pipeline.py
│   │   ├── text_splitter.py
│   │   └── vector_store.py
│   │
│   ├── tests/
│   │   ├── test_api.py
│   │   ├── test_document_loading_and_chunking.py
│   │   ├── test_rag_pipeline.py
│   │   └── test_vector_store.py
│   │
│   ├── utils/
│   │   └── file_security.py
│   │
│   ├── config.py
│   ├── main.py
│   ├── requirements.txt
│   └── Dockerfile
│
├── frontend/
│   ├── app/
│   │   └── pages/
│   │       └── index.vue
│   ├── public/
│   ├── package.json
│   ├── pnpm-lock.yaml
│   └── nuxt.config.ts
│
├── screenshots/
│
├── .env.example
├── compose.yaml
└── README.md
```

---

## 🚀 Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/San2021331091/-Datheon_Python_-_Generative_AI_-_LangChain_Internship.git

cd -Datheon_Python_-_Generative_AI_-_LangChain_Internship/rag_question_anwer
```

### 2. Configure Environment Variables

Create a `.env` file using the example configuration:

```bash
cp .env.example .env
```

Configure your API credentials:

```env
# Google Gemini API
GEMINI_API_KEY=your_gemini_api_key

# OpenRouter API (Optional)
OPENROUTER_KEY=your_openrouter_api_key
OPENROUTER_BASE_URL=https://openrouter.ai/api/v1

# Model Configuration
DEFAULT_LLM_MODEL=gemini-3.8-flash
DEFAULT_EMBEDDING_MODEL=gemini-embedding-001
DEFAULT_VECTOR_STORE=faiss

# RAG Configuration
DEFAULT_CHUNK_SIZE=1000
DEFAULT_CHUNK_OVERLAP=200
DEFAULT_TOP_K=4

# Upload Configuration
MAX_UPLOAD_MB=25
REQUEST_TIMEOUT_SECONDS=60

# CORS Configuration
CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000
```

**Note:** Configure at least one supported LLM provider to generate AI answers. Local embedding models are also available.

### 3. Start the Backend Using Docker

Make sure Docker and Docker Compose are installed.

From the project root:

```bash
docker compose up --build -d backend
```

The backend API will be available at:

```text
http://127.0.0.1:8000
```

API documentation:

```text
http://127.0.0.1:8000/docs
```

### 4. Start the Frontend

Open another terminal:

```bash
cd frontend
```

Install dependencies:

```bash
corepack pnpm install
```

Start the development server:

```bash
corepack pnpm dev
```

The frontend will be available at:

```text
http://localhost:3000
```

---

## 🧪 Running Tests

Navigate to the backend directory:

```bash
cd backend
```

Install the dependencies if you are not using Docker:

```bash
pip install -r requirements.txt
```

Run the test suite:

```bash
pytest
```

The tests cover:

- API endpoints.
- Document loading and text extraction.
- Text chunking.
- RAG pipeline functionality.
- Vector database operations.

---

## 🔌 API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/health` | Check backend health |
| GET | `/api/models` | Get available LLMs, embeddings, and vector stores |
| GET | `/api/examples` | List example documents |
| POST | `/api/documents/upload` | Upload and index documents |
| POST | `/api/documents/examples/{example_id}` | Index an example document |
| GET | `/api/documents` | List indexed documents |
| GET | `/api/documents/{document_id}/chunks` | Retrieve document chunks |
| DELETE | `/api/documents/{document_id}` | Delete a document |
| DELETE | `/api/documents` | Clear the knowledge base |
| POST | `/api/search` | Search relevant document chunks |
| POST | `/api/ask` | Ask questions using RAG |

Interactive API documentation:

[http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs)

---

## 📸 Application Screenshots

Screenshots of the application are available in the `screenshots/` directory.

| Screenshot | Preview |
|---|---|
| Application Interface | `Screenshot 2026-12-05 222832.png` |
| Document Workspace | `Screenshot 2026-12-05 222849.png` |
| RAG Question Answering | `Screenshot 2026-12-05 223312.png` |
| Document Search | `Screenshot 2026-12-05 223326.png` |

---

## 💾 Data Persistence

The application stores uploaded documents, document metadata, and vector indexes under:

```text
backend/data/
```

When using Docker Compose, this directory is mounted into the backend container to preserve application data across container restarts.

---

## 🔐 Security Notes

- Never commit API keys or private credentials.
- Keep your `.env` file out of version control.
- Use `.env.example` as a configuration template.
- Only upload supported PDF and TXT documents.
- Respect API provider usage limits and applicable data privacy requirements.

---

## 🎯 Use Cases

DocuMind can be used for:

- Research paper analysis.
- Question answering over PDF documents.
- Company handbook search.
- Technical documentation assistance.
- Business report analysis.
- Knowledge base management.
- Document-based AI assistants.

---

## 🔮 Future Improvements

Potential areas for further development include:

- Support for DOCX and additional document formats.
- Conversation history and persistent chat sessions.
- Multi-user authentication and access control.
- Advanced hybrid search.
- Document summarization.
- Cloud deployment.
- Improved retrieval evaluation and observability.

---

## 👨‍💻 Author

**San2021331091**

Project: Datheon Python – Generative AI – LangChain Internship

GitHub Repository:

[https://github.com/San2021331091/-Datheon_Python_-_Generative_AI_-_LangChain_Internship](https://github.com/San2021331091/-Datheon_Python_-_Generative_AI_-_LangChain_Internship)

---

## 📜 License

No specific license is declared for this project in the inspected project directory. Please contact the repository owner for usage and distribution permissions.

---

<p align="center">
  <strong>Built with ❤️ using Python, LangChain, and Generative AI.</strong>
</p>

## Screenshots

<a href="./screenshots/documind-2026-12-29.png"><img src="./screenshots/documind-2026-12-29.png" width="420" alt="DocuMind updated screenshot"></a>

<a href="./screenshots/Screenshot%202026-12-05%20222832.png"><img src="./screenshots/Screenshot%202026-12-05%20222832.png" width="420" alt="Screenshot 1"></a>
<a href="./screenshots/Screenshot%202026-12-05%20222849.png"><img src="./screenshots/Screenshot%202026-12-05%20222849.png" width="420" alt="Screenshot 2"></a>
<a href="./screenshots/Screenshot%202026-12-05%20223312.png"><img src="./screenshots/Screenshot%202026-12-05%20223312.png" width="420" alt="Screenshot 3"></a>
<a href="./screenshots/Screenshot%202026-12-05%20223326.png"><img src="./screenshots/Screenshot%202026-12-05%20223326.png" width="420" alt="Screenshot 4"></a>
