"""Settings page — configure LLM, embedding, retrieval parameters."""
from __future__ import annotations

import streamlit as st

from app.config import get_settings
from app.core.llm import LLM_PROVIDERS, test_connection
from app.core.memory import reset_memory_instance
from app.core.vectorstore import reset_client


def main() -> None:
    st.title("⚙️ 系统设置")
    settings = get_settings()

    # ── LLM ──
    st.subheader("LLM 配置")

    providers = list(LLM_PROVIDERS.keys())
    provider_idx = providers.index(settings.default_llm_provider) if settings.default_llm_provider in providers else 0
    provider = st.selectbox("提供商", providers, index=provider_idx)

    models = LLM_PROVIDERS[provider]["models"]
    model_idx = models.index(settings.default_llm_model) if settings.default_llm_model in models else 0
    model = st.selectbox("模型", models, index=model_idx)

    temperature = st.slider("温度 (Temperature)", 0.0, 2.0, settings.default_llm_temperature, 0.1)

    # API Key
    api_key_field = ""
    if provider == "openai":
        api_key_field = st.text_input("OpenAI API Key", value=settings.openai_api_key, type="password")
    elif provider == "anthropic":
        api_key_field = st.text_input("Anthropic API Key", value=settings.anthropic_api_key, type="password")
    elif provider == "groq":
        api_key_field = st.text_input("Groq API Key", value=settings.groq_api_key, type="password")
    elif provider == "ollama":
        st.info("Ollama 本地运行，无需 API Key。请确保 Ollama 已启动。")

    col_test, col_save = st.columns(2)
    with col_test:
        if st.button("🔌 测试连接"):
            with st.spinner("测试中..."):
                ok = test_connection(provider, model, api_key_field or None)
            if ok:
                st.success("✅ 连接成功")
            else:
                st.error("❌ 连接失败，请检查 API Key 和模型名称")

    # ── Embedding ──
    st.divider()
    st.subheader("嵌入模型配置")

    emb_providers = ["openai", "huggingface"]
    emb_idx = emb_providers.index(settings.embedding_provider) if settings.embedding_provider in emb_providers else 0
    emb_provider = st.selectbox("嵌入提供商", emb_providers, index=emb_idx)

    emb_models = {
        "openai": ["text-embedding-3-small", "text-embedding-3-large", "text-embedding-ada-002"],
        "huggingface": ["all-MiniLM-L6-v2", "all-mpnet-base-v2", "paraphrase-multilingual-MiniLM-L12-v2"],
    }
    models_list = emb_models.get(emb_provider, [])
    emb_model_idx = models_list.index(settings.embedding_model) if settings.embedding_model in models_list else 0
    emb_model = st.selectbox("嵌入模型", models_list, index=emb_model_idx)

    # ── Retrieval ──
    st.divider()
    st.subheader("检索配置")

    top_k = st.number_input("检索数量 (Top-K)", min_value=1, max_value=20, value=settings.retrieval_top_k)
    score_threshold = st.slider("相似度阈值", 0.0, 1.0, settings.retrieval_score_threshold, 0.05)
    enable_mem0 = st.checkbox("启用 Mem0 记忆上下文", value=settings.enable_mem0_context)

    # ── Ingestion ──
    st.divider()
    st.subheader("分块配置")

    chunk_size = st.number_input("分块大小 (字符)", min_value=200, max_value=4000, value=settings.chunk_size, step=100)
    chunk_overlap = st.number_input("重叠大小 (字符)", min_value=0, max_value=1000, value=settings.chunk_overlap, step=50)

    # ── Google Drive ──
    st.divider()
    st.subheader("Google Drive 配置")
    google_creds = st.text_input(
        "Service Account JSON 路径",
        value=settings.google_service_account_file,
        placeholder="./credentials/service-account.json",
    )

    # ── Save ──
    st.divider()
    if st.button("💾 保存设置", type="primary", use_container_width=True):
        overrides: dict = {
            "default_llm_provider": provider,
            "default_llm_model": model,
            "default_llm_temperature": temperature,
            "embedding_provider": emb_provider,
            "embedding_model": emb_model,
            "retrieval_top_k": top_k,
            "retrieval_score_threshold": score_threshold,
            "enable_mem0_context": enable_mem0,
            "chunk_size": chunk_size,
            "chunk_overlap": chunk_overlap,
        }

        if google_creds:
            overrides["google_service_account_file"] = google_creds

        # Save API keys
        if provider == "openai" and api_key_field:
            overrides["openai_api_key"] = api_key_field
        elif provider == "anthropic" and api_key_field:
            overrides["anthropic_api_key"] = api_key_field
        elif provider == "groq" and api_key_field:
            overrides["groq_api_key"] = api_key_field

        settings.save_runtime(overrides)
        reset_memory_instance()
        reset_client()
        st.success("✅ 设置已保存")


main()
