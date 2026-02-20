"""Knowledge base management page."""
from __future__ import annotations

import streamlit as st

from app.config import get_settings
from app.core.vectorstore import delete_all, document_count, list_sources
from app.core.memory import delete_all_memories, memory_count
from app.ingestion.pipeline import (
    delete_source,
    ingest_folder,
    ingest_gdrive,
    ingest_pdf,
    ingest_raw_text,
    ingest_text_file,
    ingest_web,
)


def main() -> None:
    st.title("📚 知识库管理")
    settings = get_settings()

    # ── Add data source ──
    st.subheader("添加数据源")

    tab_file, tab_folder, tab_gdrive, tab_web, tab_text = st.tabs(
        ["📁 上传文件", "📂 本地文件夹", "☁️ Google Drive", "🌐 网站URL", "📝 手动输入"]
    )

    with tab_file:
        uploaded = st.file_uploader(
            "上传文件",
            type=["pdf", "txt", "md", "csv", "json", "yaml", "yml", "docx", "html"],
            accept_multiple_files=True,
        )
        if uploaded and st.button("处理并入库", key="btn_file"):
            for f in uploaded:
                tmp_path = f"/tmp/chatbot_upload_{f.name}"
                with open(tmp_path, "wb") as out:
                    out.write(f.read())
                with st.spinner(f"处理 {f.name}..."):
                    if f.name.lower().endswith(".pdf"):
                        result = ingest_pdf(tmp_path)
                    else:
                        result = ingest_text_file(tmp_path)
                if result["status"] == "success":
                    st.success(f"✅ {f.name} — {result['chunks']} 个知识片段")
                else:
                    st.warning(f"⚠️ {f.name} — 未提取到内容")

    with tab_folder:
        folder_path = st.text_input("本地文件夹路径", placeholder="/path/to/documents")
        folder_recursive = st.checkbox("递归扫描子文件夹", value=True, key="folder_recursive")
        if folder_path and st.button("扫描并入库", key="btn_folder"):
            with st.spinner(f"扫描文件夹 {folder_path}..."):
                try:
                    result = ingest_folder(folder_path, recursive=folder_recursive)
                    if result["status"] == "success":
                        st.success(f"✅ 文件夹 {folder_path} — {result['chunks']} 个知识片段")
                    else:
                        st.warning("⚠️ 文件夹中未找到可处理的文件")
                except FileNotFoundError:
                    st.error(f"❌ 文件夹不存在: {folder_path}")

    with tab_gdrive:
        gdrive_url = st.text_input(
            "Google Drive 文件夹 URL 或 ID",
            placeholder="https://drive.google.com/drive/folders/xxx 或 folder_id",
        )
        gdrive_creds = st.text_input(
            "Service Account JSON 路径（留空使用默认配置）",
            placeholder=settings.google_service_account_file or "./credentials/service-account.json",
        )
        gdrive_recursive = st.checkbox("递归扫描子文件夹", value=True, key="gdrive_recursive")
        if gdrive_url and st.button("读取并入库", key="btn_gdrive"):
            creds = gdrive_creds or settings.google_service_account_file
            if not creds:
                st.error("❌ 请配置 Google Service Account JSON 路径")
            else:
                with st.spinner("正在从 Google Drive 读取文件..."):
                    try:
                        result = ingest_gdrive(
                            gdrive_url, creds, recursive=gdrive_recursive
                        )
                        if result["status"] == "success":
                            st.success(f"✅ Google Drive — {result['chunks']} 个知识片段")
                        else:
                            st.warning("⚠️ 文件夹中未找到可处理的文件")
                    except Exception as e:
                        st.error(f"❌ Google Drive 读取失败: {e}")

    with tab_web:
        url = st.text_input("网站 URL", placeholder="https://example.com")
        col1, col2 = st.columns(2)
        with col1:
            crawl_depth = st.number_input("抓取深度", min_value=0, max_value=3, value=0)
        with col2:
            max_pages = st.number_input("最大页面数", min_value=1, max_value=100, value=20)
        if url and st.button("抓取并入库", key="btn_web"):
            with st.spinner(f"抓取 {url}..."):
                result = ingest_web(url, crawl_depth=crawl_depth, max_pages=max_pages)
            if result["status"] == "success":
                st.success(f"✅ {url} — {result['chunks']} 个知识片段")
            else:
                st.warning("⚠️ 网页未提取到内容")

    with tab_text:
        text_name = st.text_input("知识名称", value="manual_input", key="text_name")
        text_content = st.text_area("粘贴或输入文本内容", height=200, key="text_content")
        if text_content and st.button("入库", key="btn_text"):
            with st.spinner("处理中..."):
                result = ingest_raw_text(text_content, name=text_name)
            if result["status"] == "success":
                st.success(f"✅ {text_name} — {result['chunks']} 个知识片段")

    # ── Existing sources ──
    st.divider()
    st.subheader("已有知识源")

    sources = list_sources()
    if not sources:
        st.info("暂无数据，请先添加知识源。")
    else:
        for src in sources:
            col_info, col_action = st.columns([4, 1])
            with col_info:
                icon = {"pdf": "📄", "web": "🌐", "text": "📝", "folder": "📂", "gdrive": "☁️"}.get(
                    src["source_type"], "📎"
                )
                st.markdown(
                    f"{icon} **{src['source_name']}** — "
                    f"{src['chunk_count']} chunks — "
                    f"类型: {src['source_type']}"
                )
            with col_action:
                if st.button("🗑️", key=f"del_{src['source_id']}"):
                    delete_source(src["source_id"])
                    st.rerun()

    # ── Stats ──
    st.divider()
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        st.metric("知识片段总数", document_count())
    with col_s2:
        st.metric("记忆条数", memory_count())

    if st.button("🗑️ 清空所有数据", type="secondary"):
        delete_all()
        delete_all_memories()
        st.success("已清空全部知识和记忆。")
        st.rerun()


main()
