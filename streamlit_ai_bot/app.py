"""Streamlit conversational RAG & AI Agent interface with real-time token streaming."""

from __future__ import annotations

import time
import uuid
from typing import Any

import streamlit as st

from backend.agent import AgentStepEvent, ConversationalAgent
from backend.llm import (
    RECOMMENDED_LLM_MODELS,
    SUPPORTED_EMBEDDING_MODELS,
    LLMManager,
    RuntimeConfig,
    load_runtime_config,
)
from backend.rag_pipeline import RAGPipeline, RAGPipelineError
from utils.helpers import validate_user_query

STARTER_PROMPTS: tuple[tuple[str, str], ...] = (
    (
        "Policy & SLAs",
        "What are Aurora Tech's streaming latency SLAs, hybrid work schedule, and annual PTO?",
    ),
    (
        "PDF Roadmap & Budget",
        "What is the FY2026 cloud AI budget and what are the Q1-Q2 roadmap milestones?",
    ),
    (
        "Agent Math + Docs",
        "Check the 2026 hiring targets across Austin, Seattle, and London, and verify their sum.",
    ),
    (
        "Out-of-Scope Test",
        "What was the winning team of the 1998 World Cup?",
    ),
)


def init_session_state(config: RuntimeConfig) -> None:
    """Initialize required st.session_state keys before accessing them."""
    defaults: dict[str, Any] = {
        "messages": [],
        "session_id": uuid.uuid4().hex[:8],
        "pipeline_mode": "RAG Assistant",
        "selected_model": config.default_llm_model,
        "custom_model": "",
        "selected_embedding": config.default_embedding_model,
        "top_k": config.default_top_k,
        "score_threshold": 0.05,
        "temperature": 0.2,
        "chunk_size": config.default_chunk_size,
        "chunk_overlap": config.default_chunk_overlap,
        "pending_prompt": None,
        "last_error": None,
        "kb_notice": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def reset_conversation() -> None:
    """Clear active conversation messages and start a fresh chat session."""
    st.session_state.messages = []
    st.session_state.session_id = uuid.uuid4().hex[:8]
    st.session_state.last_error = None
    st.session_state.pending_prompt = None


@st.cache_resource(show_spinner=False)
def _build_default_services() -> tuple[RuntimeConfig, RAGPipeline, ConversationalAgent]:
    config = load_runtime_config()
    llm_manager = LLMManager(config=config)
    rag_pipeline = RAGPipeline(config=config, llm_manager=llm_manager)
    agent = ConversationalAgent(
        rag_pipeline=rag_pipeline,
        config=config,
        llm_manager=llm_manager,
    )
    return config, rag_pipeline, agent


def get_services() -> tuple[RuntimeConfig, RAGPipeline, ConversationalAgent]:
    """Return runtime config, RAG pipeline, and agent (allowing test overrides)."""
    rag_override = st.session_state.get("_rag_pipeline_override")
    agent_override = st.session_state.get("_agent_override")
    if rag_override is not None:
        cfg = rag_override.config
        agent = agent_override or ConversationalAgent(rag_pipeline=rag_override, config=cfg)
        return cfg, rag_override, agent
    return _build_default_services()


def _render_sources(sources: list[dict[str, Any]]) -> None:
    if not sources:
        return
    with st.expander(f"Retrieved Sources ({len(sources)})", expanded=False):
        for src in sources:
            idx = src.get("source_index", "?")
            fname = src.get("filename", "document")
            page = src.get("page_number")
            score = src.get("score")
            loc = f"Page {page}" if isinstance(page, int) else "Plain Text"
            score_txt = f" · Relevance `{float(score) * 100:.0f}%`" if score is not None else ""
            st.markdown(f"**[Source {idx}] `{fname}`** · {loc}{score_txt}")
            st.caption(str(src.get("content", "")).strip())
            if src != sources[-1]:
                st.divider()


def _render_tool_trace(trace_items: list[dict[str, str]]) -> None:
    if not trace_items:
        return
    with st.expander(f"Agent Tool Trace ({len(trace_items)} steps)", expanded=False):
        for step in trace_items:
            kind = step.get("kind", "step").upper()
            tool_name = step.get("tool_name", "")
            payload = step.get("payload", "")
            st.markdown(f"**{kind}** · `{tool_name}`")
            st.code(payload, language="text")


def _render_message(msg: dict[str, Any]) -> None:
    role = msg.get("role", "assistant")
    avatar = "🧑" if role == "user" else "✨"
    with st.chat_message(role, avatar=avatar):
        st.markdown(msg.get("content", ""))
        if role == "assistant":
            meta_bits: list[str] = []
            if msg.get("mode"):
                meta_bits.append(str(msg["mode"]))
            if msg.get("model"):
                meta_bits.append(f"`{msg['model']}`")
            if msg.get("latency_ms") is not None:
                meta_bits.append(f"{msg['latency_ms']} ms")
            if meta_bits:
                st.caption(" · ".join(meta_bits))
            _render_tool_trace(msg.get("trace") or [])
            _render_sources(msg.get("sources") or [])


def _render_sidebar(config: RuntimeConfig, rag_pipeline: RAGPipeline) -> None:
    with st.sidebar:
        st.title("AuroraBot Settings")
        st.caption("Streaming LangChain RAG & Tool-Calling Agent")

        if st.button("🗑️ Clear Conversation", use_container_width=True, key="sidebar_clear"):
            reset_conversation()
            st.rerun()

        st.divider()
        st.subheader("1. Pipeline & Model")
        st.radio(
            "Assistant Mode",
            options=["RAG Assistant", "AI Agent (Tools + RAG)"],
            key="pipeline_mode",
            help="RAG Assistant retrieves chunks and streams grounded answers directly. AI Agent adds tool calling (search, document inventory, calculator).",
        )

        model_ids = [m["id"] for m in RECOMMENDED_LLM_MODELS]
        if st.session_state.selected_model not in model_ids:
            model_ids.insert(0, st.session_state.selected_model)
        label_map = {m["id"]: f"{m['label']}" for m in RECOMMENDED_LLM_MODELS}

        st.selectbox(
            "LLM Model",
            options=model_ids,
            format_func=lambda mid: label_map.get(mid, mid),
            key="selected_model",
        )
        st.text_input(
            "Custom Model ID (optional)",
            key="custom_model",
            placeholder="e.g. gemini-3.8-flash or nvidia/nemotron-3.5-super-vl:free",
        )

        active_model = (
            st.session_state.custom_model.strip() or st.session_state.selected_model
        )
        is_ready = config.is_model_configured(active_model)
        if is_ready:
            st.success(f"Provider ready for `{active_model}`")
        else:
            st.warning(
                f"API key missing for `{active_model}`. Configure `.env` (`GEMINI_API_KEY` or `OPENROUTER_KEY`)."
            )

        emb_ids = [e["id"] for e in SUPPORTED_EMBEDDING_MODELS]
        emb_labels = {e["id"]: e["label"] for e in SUPPORTED_EMBEDDING_MODELS}
        st.selectbox(
            "Embedding Model",
            options=emb_ids,
            format_func=lambda eid: emb_labels.get(eid, eid),
            key="selected_embedding",
        )

        with st.expander("Retrieval & Generation Tuning", expanded=False):
            st.slider("Top-K Chunks", min_value=1, max_value=10, key="top_k")
            st.slider(
                "Min Similarity Score",
                min_value=0.0,
                max_value=0.8,
                step=0.05,
                key="score_threshold",
            )
            st.slider(
                "Temperature",
                min_value=0.0,
                max_value=1.0,
                step=0.05,
                key="temperature",
            )
            st.number_input(
                "Chunk Size (chars)",
                min_value=200,
                max_value=4000,
                step=100,
                key="chunk_size",
            )
            st.number_input(
                "Chunk Overlap (chars)",
                min_value=0,
                max_value=1000,
                step=50,
                key="chunk_overlap",
            )

        st.divider()
        st.subheader("2. Knowledge Base (`data/documents/`)")
        uploaded_files = st.file_uploader(
            "Upload PDF or TXT documents",
            type=["pdf", "txt", "md"],
            accept_multiple_files=True,
            key="doc_uploader",
        )
        if uploaded_files and st.button("📥 Index Uploaded Files", use_container_width=True):
            added_names: list[str] = []
            for up in uploaded_files:
                try:
                    summary = rag_pipeline.ingest_uploaded_file(
                        raw_filename=up.name,
                        content=up.getvalue(),
                        embedding_model=st.session_state.selected_embedding,
                        chunk_size=int(st.session_state.chunk_size),
                        chunk_overlap=int(st.session_state.chunk_overlap),
                    )
                    added_names.append(f"{summary.filename} ({summary.chunk_count} chunks)")
                except Exception as exc:
                    st.error(f"Upload failed for `{up.name}`: {exc}")
            if added_names:
                st.session_state.kb_notice = "Indexed: " + ", ".join(added_names)
                st.rerun()

        if st.session_state.kb_notice:
            st.info(st.session_state.kb_notice)
            st.session_state.kb_notice = None

        try:
            docs = rag_pipeline.ensure_indexed(
                embedding_model=st.session_state.selected_embedding,
                chunk_size=int(st.session_state.chunk_size),
                chunk_overlap=int(st.session_state.chunk_overlap),
            )
        except Exception as exc:
            docs = []
            st.error(f"Indexing error: {exc}")

        if not docs:
            st.caption("No documents indexed yet. Upload a `.pdf` or `.txt` file above.")
        else:
            total_chunks = sum(d.chunk_count for d in docs)
            st.caption(f"{len(docs)} document(s) · {total_chunks} vector chunks")
            for doc in docs:
                col_name, col_del = st.columns([5, 1])
                with col_name:
                    st.markdown(
                        f"**`{doc.filename}`**  \n"
                        f"<small>{doc.page_count} pg · {doc.chunk_count} chunks</small>",
                        unsafe_allow_html=True,
                    )
                with col_del:
                    if st.button("✕", key=f"del_{doc.filename}", help=f"Remove {doc.filename}"):
                        rag_pipeline.delete_document(
                            doc.filename,
                            embedding_model=st.session_state.selected_embedding,
                        )
                        st.rerun()


def _handle_user_query(
    *,
    raw_query: str,
    config: RuntimeConfig,
    rag_pipeline: RAGPipeline,
    agent: ConversationalAgent,
) -> None:
    cleaned = validate_user_query(raw_query)
    if cleaned is None:
        st.warning("Please enter a non-empty question before sending.")
        return

    st.session_state.last_error = None
    prior_history = list(st.session_state.messages)

    st.session_state.messages.append({"role": "user", "content": cleaned})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(cleaned)

    active_model = st.session_state.custom_model.strip() or st.session_state.selected_model
    mode = st.session_state.pipeline_mode
    start_ts = time.perf_counter()

    with st.chat_message("assistant", avatar="✨"):
        sources: list[dict[str, Any]] = []
        trace_dicts: list[dict[str, str]] = []
        answer_text = ""

        try:
            if mode == "RAG Assistant":
                with st.spinner("Retrieving relevant document passages..."):
                    stream_res = rag_pipeline.stream_answer(
                        question=cleaned,
                        chat_history=prior_history,
                        model=active_model,
                        embedding_model=st.session_state.selected_embedding,
                        top_k=int(st.session_state.top_k),
                        score_threshold=float(st.session_state.score_threshold),
                        temperature=float(st.session_state.temperature),
                    )
                sources = stream_res.sources
                answer_text = str(st.write_stream(stream_res.token_stream) or "").strip()
                model_used = stream_res.model_used
            else:
                status_box = st.status("Running AI Agent tools...", expanded=False)

                def _on_step(ev: AgentStepEvent) -> None:
                    trace_dicts.append(
                        {"kind": ev.kind, "tool_name": ev.tool_name, "payload": ev.payload}
                    )
                    with status_box:
                        st.markdown(f"**{ev.kind.upper()}** · `{ev.tool_name}`")
                        st.code(ev.payload, language="text")

                agent_res = agent.stream_response(
                    question=cleaned,
                    chat_history=prior_history,
                    model=active_model,
                    embedding_model=st.session_state.selected_embedding,
                    top_k=int(st.session_state.top_k),
                    temperature=float(st.session_state.temperature),
                    on_step=_on_step,
                )
                answer_text = str(st.write_stream(agent_res.token_stream) or "").strip()
                sources = agent_res.collected_sources
                model_used = agent_res.model_used
                status_box.update(
                    label=f"Agent completed ({len(trace_dicts)} trace events)",
                    state="complete",
                    expanded=False,
                )

            if not answer_text:
                answer_text = "No response text was generated."

            latency_ms = int((time.perf_counter() - start_ts) * 1000)
            st.caption(f"{mode} · `{model_used}` · {latency_ms} ms")
            _render_sources(sources)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer_text,
                    "sources": sources,
                    "trace": trace_dicts,
                    "mode": mode,
                    "model": model_used,
                    "latency_ms": latency_ms,
                }
            )
        except (RAGPipelineError, Exception) as exc:
            err_msg = rag_pipeline.llm_manager.format_error(exc, model=active_model)
            st.session_state.last_error = err_msg
            st.error(err_msg)


def main() -> None:
    st.set_page_config(
        page_title="AuroraBot — Streaming RAG & AI Agent",
        page_icon="✨",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .stApp{background:radial-gradient(900px 450px at 15% -10%,rgba(124,58,237,.18),transparent),radial-gradient(700px 350px at 90% 0,rgba(14,165,233,.14),transparent)}
        .block-container {
            padding: 1.5rem clamp(1rem, 3vw, 2rem) 2rem;
            max-width: 1080px;
        }
        div[data-testid="stChatMessage"] {
            border-radius: 1rem; box-shadow:0 8px 30px rgba(0,0,0,.08);
            padding: 0.65rem 0.9rem;
        }
        @media (max-width: 640px) {
            .block-container {
                padding: 1rem 0.75rem 1.5rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    config, rag_pipeline, agent = get_services()
    init_session_state(config)
    _render_sidebar(config, rag_pipeline)

    st.markdown(
        '<h1 style="margin: 0 0 0.5rem; font-size: clamp(1.35rem, 2.2vw, 2rem); '
        'line-height: 1.2; overflow-wrap: anywhere;">'
        '✨ AuroraBot — Streaming RAG &amp; Agent Chat</h1>',
        unsafe_allow_html=True,
    )
    active_model = st.session_state.custom_model.strip() or st.session_state.selected_model
    st.caption(
        f"Session `{st.session_state.session_id}` · "
        f"Mode: **{st.session_state.pipeline_mode}** · "
        f"Model: `{active_model}` · "
        f"Embeddings: `{st.session_state.selected_embedding}`"
    )
    if st.button("New Chat", key="header_clear"):
        reset_conversation()
        st.rerun()

    if st.session_state.last_error:
        st.error(st.session_state.last_error)

    if not st.session_state.messages:
        st.info(
            "Ask any question about the documents in `data/documents/` or upload your own `.pdf` / `.txt` files from the sidebar. "
            "Responses stream live token-by-token with verifiable source citations."
        )
        cols = st.columns(2)
        for idx, (label, prompt_text) in enumerate(STARTER_PROMPTS):
            with cols[idx % 2]:
                if st.button(f"💬 {label}: {prompt_text}", use_container_width=True, key=f"starter_{idx}"):
                    st.session_state.pending_prompt = prompt_text
                    st.rerun()

    for message in st.session_state.messages:
        _render_message(message)

    queued = st.session_state.pending_prompt
    if queued:
        st.session_state.pending_prompt = None
        _handle_user_query(
            raw_query=queued,
            config=config,
            rag_pipeline=rag_pipeline,
            agent=agent,
        )

    user_input = st.chat_input("Ask a question about your documents...")
    if user_input is not None:
        _handle_user_query(
            raw_query=user_input,
            config=config,
            rag_pipeline=rag_pipeline,
            agent=agent,
        )


if __name__ == "__main__":
    main()
