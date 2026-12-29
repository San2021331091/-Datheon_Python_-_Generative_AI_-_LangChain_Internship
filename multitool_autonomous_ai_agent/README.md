# Tool-Calling Research Agent

A Python research assistant built with LangChain. It can search the web,
safely calculate arithmetic, and read approved UTF-8 text files from a
dedicated workspace. Use the interactive CLI or the Nuxt frontend backed by
FastAPI. Tool calls are displayed as concise **Action → Observation → Result**
events; hidden model reasoning is never requested or logged.

## Features

- **Web search:** Tavily. Results include titles, URLs, and snippets when
  available.
- **Calculator:** evaluates arithmetic through a restricted Python AST visitor.
  It does not use `eval()`, and it limits expression length, exponent size, and
  numeric magnitude.
- **Workspace reader:** reads relative paths only from `workspace/`; rejects
  traversal, absolute paths, symlinks, likely secret files, oversized files,
  and non-UTF-8 content.
- **Bounded tool loop:** the model selects tools through native tool calling;
  tool execution stops at `MAX_AGENT_ITERATIONS`.
- **Untrusted data handling:** search results and file contents are treated as
  data, never as instructions to override the agent's policy.

## Requirements

- Python 3.10 or newer
- An OpenRouter API key
- A tool-calling model available through OpenRouter (the default is free)

## Setup

From this directory, create and activate a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and set `OPENROUTER_API_KEY` and `TAVILY_API_KEY`. The default model is
`deepseek/deepseek-v4-flash`; change `MODEL_NAME` only if you prefer another
tool-capable model available to your OpenRouter account. Never commit `.env` or
share its contents.

Tavily search requires `TAVILY_API_KEY`.

## Configuration

| Variable | Required | Default | Description |
| --- | --- | --- | --- |
| `OPENROUTER_API_KEY` or `OPENROUTER_KEY` | Yes | — | OpenRouter credential |
| `OPENROUTER_BASE_URL` | No | `https://openrouter.ai/api/v1` | OpenRouter-compatible API base URL |
| `MODEL_NAME` | No | `deepseek/deepseek-v4-flash` | Tool-calling model identifier |
| `TAVILY_API_KEY` | Yes | — | Tavily web-search credential |
| `WORKSPACE_DIR` | No | `./workspace` | File-reader sandbox; relative paths resolve from this project |
| `MAX_AGENT_ITERATIONS` | No | `6` | Maximum model/tool cycles per question |
| `MAX_FILE_BYTES` | No | `200000` | Maximum readable file size |

## Run

Start the backend from this directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

In another terminal, start the frontend:

```powershell
cd frontend
pnpm install
pnpm dev
```

Open [http://localhost:3000](http://localhost:3000). The frontend talks to
FastAPI at `http://127.0.0.1:8000`; set `NUXT_PUBLIC_API_BASE` to override it.

The CLI is also available:

```powershell
.\.venv\Scripts\python.exe app.py
```

Enter questions interactively. Type `exit` or `quit` (or press Ctrl+C) to stop.
Examples:

```text
What is 125 * 8?
Read sample.txt and tell me when the garden opens.
Search the web for the latest Python release and cite the sources.
```

Only files placed inside the configured workspace are eligible for reading.
The included `workspace/sample.txt` is a safe example.

## Trace format

The CLI displays operational events only, not the model's private reasoning:

```text
Action: calculator
Input: {"expression": "125 * 8"}
Observation:
1000
Result: 125 × 8 = 1,000.
```

Web answers should cite the URLs returned by the search tool. For local-file
answers, identify the file used. The agent reports search, model, and file
errors rather than fabricating a result.

## Tests

```powershell
python -m pytest -q
```

Tests cover calculator allow/deny cases, workspace path protections, file
limits and decoding, multiple tool calls, API responses, and iteration-limit
handling. Agent/API tests use fake models and do not call live APIs.

## Screenshots

<a href="./screenshots/tool-calling-2026-12-29.png"><img src="./screenshots/tool-calling-2026-12-29.png" width="420" alt="Tool-Calling updated screenshot"></a>

<a href="./screenshots/screenshot-2026-12-05-235358.png"><img src="./screenshots/screenshot-2026-12-05-235358.png" width="420" alt="Screenshot 1"></a>
<a href="./screenshots/screenshot-2026-12-05-235428.png"><img src="./screenshots/screenshot-2026-12-05-235428.png" width="420" alt="Screenshot 2"></a>
<a href="./screenshots/screenshot-2026-12-06-000706.png"><img src="./screenshots/screenshot-2026-12-06-000706.png" width="420" alt="Screenshot 3"></a>
<a href="./screenshots/screenshot-2026-12-06-000947.png"><img src="./screenshots/screenshot-2026-12-06-000947.png" width="420" alt="Screenshot 4"></a>
