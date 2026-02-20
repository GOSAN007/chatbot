"""Streamlit main entry point — run with: streamlit run ui/app.py"""
from __future__ import annotations

import sys
from pathlib import Path

# Ensure project root is on path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st

st.set_page_config(
    page_title="智能知识库助手",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Redirect to chat page
pg = st.navigation([
    st.Page("pages/1_chat.py", title="对话问答", icon="💬", default=True),
    st.Page("pages/2_knowledge.py", title="知识库管理", icon="📚"),
    st.Page("pages/3_settings.py", title="系统设置", icon="⚙️"),
    st.Page("pages/4_skills.py", title="学习技能", icon="🎯"),
])

pg.run()
