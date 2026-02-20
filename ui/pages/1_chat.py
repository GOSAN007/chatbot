"""Chat page — the main Q&A interface."""
from __future__ import annotations

import streamlit as st

from app.config import get_settings
from app.core.memory import memory_count
from app.core.skills import skill_count
from app.core.vectorstore import document_count
from app.rag.chain import ask


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state.messages = []


def _build_chat_history() -> list[dict[str, str]]:
    """Convert session messages to LLM chat history (last 10 turns)."""
    history: list[dict[str, str]] = []
    for msg in st.session_state.messages[-20:]:
        history.append({"role": msg["role"], "content": msg["content"]})
    return history


def _format_sources(sources: list[dict]) -> str:
    if not sources:
        return ""
    parts: list[str] = []
    for s in sources[:5]:
        meta = s.get("metadata", {})
        name = meta.get("source_name", "unknown")
        page = meta.get("page_number", "")
        url = meta.get("url", "")
        sim = s.get("similarity", 0)
        ref = f"**{name}**"
        if page:
            ref += f" (p.{page})"
        if url:
            ref += f" [{url}]({url})"
        ref += f" — {sim:.0%}"
        parts.append(ref)
    return "\n".join(f"- {p}" for p in parts)


def _format_skills_used(skills_used: list[dict]) -> str:
    if not skills_used:
        return ""
    parts: list[str] = []
    for s in skills_used:
        conf = s.get("confidence", 0)
        parts.append(f"- **{s.get('category', '通用')}** — {s.get('trigger', '')} (置信度 {conf:.0%})")
    return "\n".join(parts)


def main() -> None:
    _init_state()
    settings = get_settings()

    # Sidebar
    with st.sidebar:
        st.markdown(f"**当前模型:** {settings.default_llm_provider} / {settings.default_llm_model}")
        st.markdown(f"**知识片段:** {document_count()}")
        st.markdown(f"**记忆条数:** {memory_count()}")
        st.markdown(f"**已学技能:** {skill_count()}")
        st.divider()
        if st.button("🗑️ 清空对话", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Chat header
    st.title("🧠 智能知识库助手")

    chunks = document_count()
    if chunks == 0:
        st.info("知识库为空。请先到「📚 知识库管理」页面添加数据。")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg.get("sources"):
                with st.expander("📎 来源引用"):
                    st.markdown(msg["sources"])
            if msg.get("skills_used"):
                with st.expander("🎯 使用的技能"):
                    st.markdown(msg["skills_used"])

    # Input
    if prompt := st.chat_input("输入你的问题..."):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                history = _build_chat_history()
                result = ask(prompt, chat_history=history)

            st.markdown(result["answer"])

            sources_md = _format_sources(result["sources"])
            if sources_md:
                with st.expander("📎 来源引用"):
                    st.markdown(sources_md)

            skills_md = _format_skills_used(result.get("skills_used", []))
            if skills_md:
                with st.expander("🎯 使用的技能"):
                    st.markdown(skills_md)

            st.session_state.messages.append({
                "role": "assistant",
                "content": result["answer"],
                "sources": sources_md,
                "skills_used": skills_md,
            })


main()
