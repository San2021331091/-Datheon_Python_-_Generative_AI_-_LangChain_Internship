"""Tests for the LangChain tool-calling ConversationalAgent with streaming output."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterator

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool

from backend.agent import AgentStepEvent, ConversationalAgent
from backend.llm import LLMManager, LocalSubwordEmbeddings, RuntimeConfig
from backend.rag_pipeline import RAGPipeline

DOCS_DIR = Path(__file__).resolve().parent.parent / "data" / "documents"


class ScriptedToolCallingChatModel(BaseChatModel):
    """Fake tool-calling ChatModel that simulates streamed tool call turns then streamed text."""

    turns: list[list[AIMessageChunk]]
    turn_index: int = 0

    @property
    def _llm_type(self) -> str:
        return "scripted-tool-chat"

    def bind_tools(self, tools: list[BaseTool | dict[str, Any]], **kwargs: Any) -> "ScriptedToolCallingChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        chunks = list(self._stream(messages))
        text = "".join(str(c.message.content) for c in chunks if isinstance(c.message.content, str))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        idx = min(self.turn_index, len(self.turns) - 1)
        self.turn_index += 1
        for chunk in self.turns[idx]:
            yield ChatGenerationChunk(message=chunk)


def test_agent_executes_rag_and_calculator_tools_then_streams_answer(tmp_path: Path) -> None:
    docs = tmp_path / "documents"
    docs.mkdir(parents=True, exist_ok=True)
    for src in DOCS_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, docs / src.name)
    vs = tmp_path / "vectorstore"
    vs.mkdir(parents=True, exist_ok=True)

    cfg = RuntimeConfig(
        gemini_api_key="",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        tavily_api_key="",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_chunk_size=700,
        default_chunk_overlap=100,
        default_top_k=3,
        max_agent_iterations=5,
        request_timeout=30.0,
        documents_dir=docs,
        vectorstore_dir=vs,
    )

    scripted_model = ScriptedToolCallingChatModel(
        turns=[
            [
                AIMessageChunk(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_documents",
                            "args": {"query": "hiring targets Austin Seattle London"},
                            "id": "call_1",
                            "type": "tool_call",
                        },
                        {
                            "name": "calculator",
                            "args": {"expression": "18 + 10 + 6"},
                            "id": "call_2",
                            "type": "tool_call",
                        },
                    ],
                )
            ],
            [
                AIMessageChunk(content="The planned "),
                AIMessageChunk(content="engineering hires "),
                AIMessageChunk(content="total 34 across all hubs [Source 1]."),
            ],
        ]
    )

    llm_mgr = LLMManager(
        config=cfg,
        chat_model_override=scripted_model,
        embeddings_override=LocalSubwordEmbeddings(),
    )
    rag = RAGPipeline(config=cfg, llm_manager=llm_mgr)
    agent = ConversationalAgent(rag_pipeline=rag, config=cfg, llm_manager=llm_mgr)

    events: list[AgentStepEvent] = []
    res = agent.stream_response(
        question="Total engineering hires across Austin, Seattle, and London?",
        on_step=events.append,
    )
    streamed = list(res.token_stream)
    assert streamed == [
        "The planned ",
        "engineering hires ",
        "total 34 across all hubs [Source 1].",
    ]
    assert len(res.collected_sources) >= 1
    assert [e.kind for e in events] == ["action", "observation", "action", "observation"]
    assert "34" in events[-1].payload
