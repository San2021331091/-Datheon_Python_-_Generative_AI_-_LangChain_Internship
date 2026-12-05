"""End-to-end Streamlit UI tests covering chat, streaming, session state, reset, and errors."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any, Iterator

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langchain_core.tools import BaseTool
from streamlit.testing.v1 import AppTest

from backend.agent import ConversationalAgent
from backend.llm import LLMManager, LocalSubwordEmbeddings, RuntimeConfig
from backend.rag_pipeline import RAGPipeline

PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_PATH = PROJECT_ROOT / "app.py"
DOCS_DIR = PROJECT_ROOT / "data" / "documents"


class SequenceStreamingModel(BaseChatModel):
    """Deterministic streaming fake ChatModel supporting multi-turn chat and simulated failures."""

    responses: list[list[str] | Exception]
    call_count: int = 0

    @property
    def _llm_type(self) -> str:
        return "sequence-fake-chat"

    def bind_tools(self, tools: list[BaseTool | dict[str, Any]], **kwargs: Any) -> "SequenceStreamingModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        text = "".join(str(c.message.content) for c in self._stream(messages))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        idx = min(self.call_count, len(self.responses) - 1)
        self.call_count += 1
        item = self.responses[idx]
        if isinstance(item, Exception):
            raise item
        for token in item:
            yield ChatGenerationChunk(message=AIMessageChunk(content=token))


def _create_app_test(tmp_path: Path, responses: list[list[str] | Exception]) -> tuple[AppTest, SequenceStreamingModel]:
    docs = tmp_path / "documents"
    docs.mkdir(parents=True, exist_ok=True)
    for src in DOCS_DIR.iterdir():
        if src.is_file():
            shutil.copy2(src, docs / src.name)
    vs = tmp_path / "vectorstore"
    vs.mkdir(parents=True, exist_ok=True)

    cfg = RuntimeConfig(
        gemini_api_key="test-gemini-key",
        openrouter_api_key="",
        openrouter_base_url="https://openrouter.ai/api/v1",
        tavily_api_key="",
        default_llm_model="gemini-3.8-flash",
        default_embedding_model="local-subword-384",
        default_chunk_size=700,
        default_chunk_overlap=100,
        default_top_k=3,
        max_agent_iterations=4,
        request_timeout=30.0,
        documents_dir=docs,
        vectorstore_dir=vs,
    )
    model = SequenceStreamingModel(responses=responses)
    llm_mgr = LLMManager(
        config=cfg,
        chat_model_override=model,
        embeddings_override=LocalSubwordEmbeddings(),
    )
    rag = RAGPipeline(config=cfg, llm_manager=llm_mgr)
    agent = ConversationalAgent(rag_pipeline=rag, config=cfg, llm_manager=llm_mgr)

    at = AppTest.from_file(str(APP_PATH), default_timeout=20)
    at.session_state["_rag_pipeline_override"] = rag
    at.session_state["_agent_override"] = agent
    at.run()
    return at, model


def test_streamlit_chat_streaming_history_rerun_empty_reset_and_error(tmp_path: Path) -> None:
    at, model = _create_app_test(
        tmp_path,
        responses=[
            ["Aurora Tech engineers ", "receive 22 days ", "of PTO [Source 1]."],
            ["The Q1 roadmap launches ", "Aurora StreamChat v2 [Source 1]."],
            ConnectionError("Simulated backend connection failure"),
        ],
    )
    assert not at.exception
    assert at.session_state["messages"] == []
    initial_session_id = at.session_state["session_id"]

    # 1. Submit empty/whitespace query -> ignored, no backend LLM call
    at.chat_input[0].set_value("   ").run()
    assert not at.exception
    assert model.call_count == 0
    assert at.session_state["messages"] == []
    assert any("non-empty" in w.value.lower() for w in at.warning)

    # 2. Submit valid first question -> streams answer and stores in session_state.messages
    at.chat_input[0].set_value("How many PTO days do engineers receive?").run()
    assert not at.exception
    assert model.call_count == 1
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][0]["role"] == "user"
    assert "22 days of PTO" in at.session_state["messages"][1]["content"]
    assert len(at.session_state["messages"][1]["sources"]) >= 1

    # 3. Submit second question -> prior messages stay visible in chat history
    at.chat_input[0].set_value("What is the Q1 2026 roadmap?").run()
    assert not at.exception
    assert model.call_count == 2
    assert len(at.session_state["messages"]) == 4
    assert len(at.chat_message) >= 4

    # 4. Rerun app -> active session history is preserved
    at.run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 4

    # 5. Backend failure shows meaningful error without crashing or erasing prior history
    at.chat_input[0].set_value("Trigger simulated failure").run()
    assert not at.exception
    assert len(at.error) >= 1
    assert "connection" in at.error[0].value.lower()
    assert len(at.session_state["messages"]) == 5  # user prompt appended, failed assistant handled cleanly

    # 6. Clear conversation resets messages and issues a fresh session ID
    clear_btn = next(b for b in at.button if b.key == "header_clear")
    clear_btn.click().run()
    assert not at.exception
    assert at.session_state["messages"] == []
    assert at.session_state["session_id"] != initial_session_id


def test_streamlit_agent_mode_streaming(tmp_path: Path) -> None:
    at, model = _create_app_test(
        tmp_path,
        responses=[
            ["Aurora Tech ", "targets 99.95% SLA [Source 1]."],
        ],
    )
    at.sidebar.radio[0].set_value("AI Agent (Tools + RAG)").run()
    at.chat_input[0].set_value("What is the uptime SLA?").run()

    assert not at.exception
    assert model.call_count == 1
    assert len(at.session_state["messages"]) == 2
    assert at.session_state["messages"][1]["mode"] == "AI Agent (Tools + RAG)"
    assert "99.95% SLA" in at.session_state["messages"][1]["content"]
