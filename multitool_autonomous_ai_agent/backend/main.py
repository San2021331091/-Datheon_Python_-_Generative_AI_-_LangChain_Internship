"""FastAPI endpoints for the tool-calling research agent."""

from __future__ import annotations

import asyncio
from functools import lru_cache

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from agent import ResearchAgent
from config import ConfigurationError, Settings, load_settings

app = FastAPI(
    title="Tool-Calling Research Agent",
    description="Web search, safe calculations, and read-only workspace file access.",
    version="1.0.0",
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://127.0.0.1:3000"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)


class ChatRequest(BaseModel):
    """A user question sent by the frontend."""

    question: str = Field(min_length=1, max_length=4_000)


class ChatResponse(BaseModel):
    """Final answer plus visible tool actions and observations."""

    answer: str
    trace: list[str]


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load validated settings once for this server process."""
    return load_settings()


@lru_cache(maxsize=1)
def get_agent() -> ResearchAgent:
    """Create one reusable model client for API requests."""
    return ResearchAgent.from_settings(get_settings())


@app.get("/api/health")
def health() -> dict[str, str]:
    try:
        settings = get_settings()
    except ConfigurationError as exc:
        return {"status": "needs_configuration", "message": str(exc)}
    return {
        "status": "ok",
        "provider": "OpenRouter",
        "model": settings.model_name,
    }


@app.post("/api/chat", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    question = request.question.strip()
    if not question:
        raise HTTPException(status_code=422, detail="Question must not be blank.")
    try:
        agent = get_agent()
    except (ConfigurationError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    trace: list[str] = []
    answer = await asyncio.to_thread(agent.run, question, trace.append)
    return ChatResponse(answer=answer, trace=trace)
