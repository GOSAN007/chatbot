# 智能知识库 ChatBot 开发提示词

## 项目概述

开发一个**单用户智能知识库问答系统**，集成 Mem0 持久化记忆层，支持多种数据源自动采集与知识整理，通过对话方式查询知识库内容。

### 核心目标

- 支持多种数据源（网站、PDF、文本文件等）自动采集并构建知识库
- 利用 Mem0 作为记忆层，实现跨会话的知识持久化与智能检索
- LLM 可自由选择（OpenAI、Anthropic、Ollama 本地模型等）
- 提供美观实用的 Web UI，支持知识管理与对话问答
- 单用户模式，无需认证系统

---

## 技术架构

### 推荐技术栈

```
前端 UI:      Streamlit（快速开发，原生流式输出，丰富组件）
后端框架:     Python + FastAPI（API 层）
记忆层:       Mem0 (mem0ai) — 智能记忆提取与持久化
向量数据库:   Qdrant（轻量自托管）或 ChromaDB（纯 Python，零依赖部署）
文档处理:     LangChain DocumentLoaders + Unstructured
嵌入模型:     sentence-transformers/all-MiniLM-L6-v2（本地）或 OpenAI text-embedding-3-small
LLM:          可配置 — OpenAI / Anthropic / Ollama(本地) / Groq
网页抓取:     Firecrawl 或 BeautifulSoup + requests
PDF 解析:     PyMuPDF (fitz) + PyPDFLoader
文件夹扫描:   pathlib + 自动类型识别
Google Drive: google-api-python-client + google-auth
```

### 系统架构图

```
┌─────────────────────────────────────────────────────┐
│                   Streamlit UI                       │
│  ┌───────────┐  ┌──────────────┐  ┌──────────────┐  │
│  │ 知识库管理 │  │   对话问答    │  │   设置面板   │  │
│  │           │  │              │  │              │  │
│  │ - 添加数据 │  │ - 流式回复   │  │ - LLM 选择   │  │
│  │ - 数据列表 │  │ - 引用来源   │  │ - 模型参数   │  │
│  │ - 删除管理 │  │ - 对话历史   │  │ - 嵌入配置   │  │
│  └───────────┘  └──────────────┘  └──────────────┘  │
└──────────────────────┬──────────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────────┐
│                 FastAPI Backend                       │
│  ┌──────────┐  ┌───────────┐  ┌──────────────────┐  │
│  │ 数据采集  │  │ 知识处理   │  │  RAG + Mem0 引擎  │  │
│  │          │  │           │  │                  │  │
│  │ - 网页   │  │ - 分块    │  │ - 检索增强生成   │  │
│  │ - PDF    │  │ - 嵌入    │  │ - 记忆管理      │  │
│  │ - 文本   │  │ - 索引    │  │ - 上下文融合    │  │
│  └──────────┘  └───────────┘  └──────────────────┘  │
└──────────┬───────────┬──────────────┬───────────────┘
           │           │              │
           ▼           ▼              ▼
    ┌──────────┐ ┌──────────┐  ┌──────────┐
    │  Mem0    │ │ Qdrant/  │  │   LLM    │
    │ 记忆层   │ │ Chroma   │  │ Provider │
    └──────────┘ └──────────┘  └──────────┘
```

---

## 功能模块详细设计

### 1. 数据源采集模块

支持以下数据源类型，统一处理为文本块后入库：

| 数据源 | 处理方式 | 元数据 |
|--------|----------|--------|
| **本地文件夹** | 递归扫描文件夹，自动识别支持的文件类型并批量处理 | folder_path, filename, file_type |
| **Google Drive 文件夹** | 通过 Google Drive API 读取指定文件夹，自动下载并处理所有文件 | folder_id, folder_name, filename, drive_path |
| **网站 URL** | Firecrawl 深度抓取 或 BeautifulSoup 单页抓取 | url, title, crawl_date |
| **PDF 文件** | PyMuPDF 解析，按页分块 | filename, page_number, total_pages |
| **文本文件** | 直接读取 (.txt, .md, .csv) | filename, file_type |
| **手动输入** | 用户直接粘贴文本 | user_input, created_at |
| **JSON/YAML** | 结构化解析为文本描述 | filename, schema |

**文件夹数据源详细说明：**

本地文件夹：
- 指定路径后递归扫描所有子文件夹
- 自动识别文件类型：PDF, TXT, MD, CSV, JSON, YAML, DOCX, HTML
- 跳过隐藏文件（.开头）和二进制文件
- 支持设置文件大小上限和文件类型过滤

Google Drive 文件夹：
- 使用 Google Drive API v3 + Service Account 或 OAuth2 认证
- 输入 Google Drive 文件夹 URL 或 folder_id
- 自动遍历文件夹内所有文件（含子文件夹）
- 支持 Google Docs/Sheets/Slides 自动导出为文本
- 原生文件（PDF/TXT等）直接下载处理
- 依赖：google-api-python-client, google-auth

**处理流程：**

```
数据源 → 文本提取 → 智能分块(chunk) → 嵌入向量化 → 存入向量库 + Mem0记忆
```

**分块策略：**
- 默认 chunk_size: 1000 字符
- chunk_overlap: 200 字符
- 支持按语义分割（RecursiveCharacterTextSplitter）
- PDF 按页面自然边界分割

### 2. Mem0 记忆层集成

```python
from mem0 import Memory

config = {
    "llm": {
        "provider": "openai",          # 可切换: anthropic, ollama, groq
        "config": {
            "model": "gpt-4o-mini",    # 可配置
            "temperature": 0.1,
        }
    },
    "embedder": {
        "provider": "openai",          # 可切换: huggingface, ollama
        "config": {
            "model": "text-embedding-3-small"
        }
    },
    "vector_store": {
        "provider": "qdrant",          # 可切换: chroma
        "config": {
            "collection_name": "knowledge_base",
            "host": "localhost",
            "port": 6333,
        }
    },
    "version": "v2"
}

memory = Memory.from_config(config)
```

**Mem0 使用方式：**

- **知识入库**: `memory.add(text, user_id="default", metadata={...})`
- **知识检索**: `memory.search(query, user_id="default", limit=10)`
- **获取全部**: `memory.get_all(user_id="default")`
- **删除记忆**: `memory.delete(memory_id)`
- **更新记忆**: `memory.update(memory_id, new_data)`

### 3. RAG 问答引擎

```
用户提问
    │
    ▼
┌─────────────────┐
│ 1. Mem0 记忆检索 │  ← 检索相关记忆 (个性化上下文)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 2. 向量库语义检索 │  ← 检索相关文档块 (知识来源)
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 3. 重排序 + 融合  │  ← 合并记忆和文档，按相关性排序
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 4. Prompt 构建   │  ← 系统提示 + 知识上下文 + 用户问题
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 5. LLM 生成回答  │  ← 流式输出，引用来源
└────────┬────────┘
         │
         ▼
┌─────────────────┐
│ 6. 对话记忆更新   │  ← 将问答存入 Mem0 (学习用户偏好)
└─────────────────┘
```

**Prompt 模板：**

```
你是一个专业的知识库助手。基于以下知识内容回答用户问题。

## 知识上下文
{retrieved_context}

## 记忆上下文
{memory_context}

## 规则
- 仅基于提供的知识内容回答，不要编造信息
- 如果知识库中没有相关信息，明确告知用户
- 回答时引用来源（文档名称、页码或URL）
- 使用清晰简洁的语言

## 用户问题
{user_question}
```

### 4. LLM 配置模块

支持多种 LLM 提供商，通过配置文件切换：

```python
LLM_PROVIDERS = {
    "openai": {
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
        "requires": "OPENAI_API_KEY",
    },
    "anthropic": {
        "models": ["claude-sonnet-4-20250514", "claude-haiku-4-5-20251001"],
        "requires": "ANTHROPIC_API_KEY",
    },
    "ollama": {
        "models": ["llama3.2", "qwen2.5", "gemma2", "deepseek-r1"],
        "requires": None,  # 本地运行，无需 API Key
        "base_url": "http://localhost:11434",
    },
    "groq": {
        "models": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
        "requires": "GROQ_API_KEY",
    },
}
```

---

## UI 设计

### 页面布局（Streamlit 多页面应用）

#### 页面 1: 对话问答（主页）

```
┌─────────────────────────────────────────────────────────┐
│  🧠 智能知识库助手                    [⚙️ 设置] [📚 知识库] │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │ 🤖 你好！我是你的知识库助手。                      │    │
│  │    已加载 3 个知识库，包含 156 个知识片段。         │    │
│  │    请问有什么可以帮你的？                          │    │
│  └─────────────────────────────────────────────────┘    │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │ 👤 请介绍一下产品的核心功能                        │    │
│  └─────────────────────────────────────────────────┘    │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │ 🤖 根据知识库内容，产品核心功能包括：              │    │
│  │                                                   │    │
│  │    1. **智能客服** - 自动处理客户咨询...           │    │
│  │    2. **数据分析** - 实时业务数据看板...           │    │
│  │    3. **工作流自动化** - 自定义业务流程...         │    │
│  │                                                   │    │
│  │    📎 来源: product-manual.pdf (第12页)            │    │
│  └─────────────────────────────────────────────────┘    │
│                                                         │
│  ┌─────────────────────────────────────────────────┐    │
│  │  💬 输入你的问题...                    [发送 ▶️]  │    │
│  └─────────────────────────────────────────────────┘    │
│                                                         │
│  ── 侧边栏 ──────────────────────────────────────────── │
│  │ 🔧 当前模型: GPT-4o-mini                          │  │
│  │ 📊 知识片段: 156                                   │  │
│  │ 💾 记忆条数: 23                                    │  │
│  │                                                    │  │
│  │ [🗑️ 清空对话]  [📥 导出对话]                       │  │
│  └────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────┘
```

#### 页面 2: 知识库管理

```
┌─────────────────────────────────────────────────────────┐
│  📚 知识库管理                           [← 返回对话]    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─── 添加数据源 ──────────────────────────────────┐    │
│  │                                                  │    │
│  │  📁 [上传文件]  支持 PDF, TXT, MD, CSV, JSON     │    │
│  │                                                  │    │
│  │  🌐 [网站URL]  ________________________________  │    │
│  │               □ 深度抓取子页面  层级: [2]         │    │
│  │                                                  │    │
│  │  📝 [手动输入]                                   │    │
│  │     ┌────────────────────────────────────┐       │    │
│  │     │ 在此粘贴或输入文本内容...            │       │    │
│  │     └────────────────────────────────────┘       │    │
│  │                                                  │    │
│  │  ⚙️ 高级设置                                     │    │
│  │     分块大小: [1000]  重叠: [200]                │    │
│  │                                                  │    │
│  │              [🚀 开始处理并入库]                   │    │
│  └──────────────────────────────────────────────────┘    │
│                                                         │
│  ┌─── 已有知识源 ──────────────────────────────────┐    │
│  │                                                  │    │
│  │  📄 product-manual.pdf     56 chunks   2.3MB     │    │
│  │     添加于 2026-02-20       [🔍 预览] [🗑️ 删除]  │    │
│  │                                                  │    │
│  │  🌐 https://docs.example.com  42 chunks          │    │
│  │     抓取于 2026-02-19       [🔍 预览] [🗑️ 删除]  │    │
│  │                                                  │    │
│  │  📝 FAQ 常见问题            58 chunks             │    │
│  │     添加于 2026-02-18       [🔍 预览] [🗑️ 删除]  │    │
│  │                                                  │    │
│  │  ── 统计 ──────────────────────────────────────  │    │
│  │  总知识片段: 156  |  总记忆: 23  |  存储: 15MB   │    │
│  └──────────────────────────────────────────────────┘    │
└─────────────────────────────────────────────────────────┘
```

#### 页面 3: 设置

```
┌─────────────────────────────────────────────────────────┐
│  ⚙️ 系统设置                             [← 返回对话]    │
├─────────────────────────────────────────────────────────┤
│                                                         │
│  ┌─── LLM 配置 ───────────────────────────────────┐     │
│  │  提供商:  (●) OpenAI  ( ) Anthropic              │     │
│  │          ( ) Ollama   ( ) Groq                    │     │
│  │                                                   │     │
│  │  模型:    [gpt-4o-mini          ▾]                │     │
│  │  温度:    [0.7] ━━━━━━━●━━━━━━━━                  │     │
│  │  API Key: [sk-••••••••••••••••••]                 │     │
│  │           ✅ 连接测试通过                          │     │
│  └───────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─── 嵌入模型配置 ───────────────────────────────┐     │
│  │  提供商:  (●) OpenAI  ( ) HuggingFace(本地)      │     │
│  │  模型:    [text-embedding-3-small     ▾]          │     │
│  └───────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─── 检索配置 ───────────────────────────────────┐     │
│  │  检索数量 (Top-K):  [5]                           │     │
│  │  相似度阈值:        [0.7] ━━━━━━●━━━━━━━━         │     │
│  │  □ 启用重排序 (Reranker)                          │     │
│  │  □ 启用 Mem0 记忆上下文                           │     │
│  └───────────────────────────────────────────────────┘   │
│                                                         │
│  ┌─── 系统维护 ───────────────────────────────────┐     │
│  │  [🗑️ 清空所有知识]  [🗑️ 清空所有记忆]             │     │
│  │  [📥 导出配置]      [📤 导入配置]                  │     │
│  └───────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────┘
```

---

## 项目结构

```
chatbot/
├── PROMPT.md                   # 本文件 - 开发提示词
├── .env.example                # 环境变量模板
├── pyproject.toml              # 项目依赖 (uv/pip)
├── README.md                   # 项目说明
│
├── app/
│   ├── __init__.py
│   ├── main.py                 # FastAPI 入口
│   ├── config.py               # 配置管理 (Pydantic Settings)
│   │
│   ├── core/
│   │   ├── __init__.py
│   │   ├── memory.py           # Mem0 初始化与管理
│   │   ├── llm.py              # LLM 提供商抽象层
│   │   ├── embeddings.py       # 嵌入模型管理
│   │   └── vectorstore.py      # 向量数据库操作
│   │
│   ├── ingestion/
│   │   ├── __init__.py
│   │   ├── base.py             # 数据源基类 (Protocol)
│   │   ├── pdf.py              # PDF 解析
│   │   ├── web.py              # 网页抓取
│   │   ├── text.py             # 文本文件处理
│   │   ├── folder.py           # 本地文件夹递归扫描
│   │   ├── gdrive.py           # Google Drive 文件夹读取
│   │   ├── chunker.py          # 智能分块器
│   │   └── pipeline.py         # 统一处理流水线
│   │
│   ├── rag/
│   │   ├── __init__.py
│   │   ├── retriever.py        # 检索器 (向量 + Mem0)
│   │   ├── reranker.py         # 重排序器
│   │   ├── chain.py            # RAG 链组装
│   │   └── prompts.py          # Prompt 模板
│   │
│   └── api/
│       ├── __init__.py
│       ├── chat.py             # 对话 API
│       ├── knowledge.py        # 知识库管理 API
│       └── settings.py         # 设置 API
│
├── ui/
│   ├── app.py                  # Streamlit 主入口
│   ├── pages/
│   │   ├── 1_chat.py           # 对话页面
│   │   ├── 2_knowledge.py      # 知识库管理页面
│   │   └── 3_settings.py       # 设置页面
│   └── components/
│       ├── chat_message.py     # 消息气泡组件
│       ├── source_card.py      # 来源引用卡片
│       └── upload_form.py      # 上传表单组件
│
├── tests/
│   ├── __init__.py
│   ├── test_ingestion.py       # 数据采集测试
│   ├── test_memory.py          # Mem0 集成测试
│   ├── test_rag.py             # RAG 链测试
│   └── test_api.py             # API 端点测试
│
└── data/
    ├── uploads/                # 上传文件暂存
    └── db/                     # 本地数据库文件 (Chroma)
```

---

## 依赖清单

```toml
[project]
name = "chatbot-knowledge-base"
version = "0.1.0"
requires-python = ">=3.11"

dependencies = [
    # 核心框架
    "fastapi>=0.115.0",
    "uvicorn>=0.30.0",
    "streamlit>=1.40.0",

    # Mem0 记忆层
    "mem0ai>=1.0.0",

    # LLM 集成
    "openai>=1.50.0",
    "anthropic>=0.40.0",
    "litellm>=1.50.0",          # 统一 LLM 接口

    # 文档处理
    "langchain-community>=0.3.0",
    "langchain-text-splitters>=0.3.0",
    "pymupdf>=1.24.0",          # PDF 解析
    "beautifulsoup4>=4.12.0",   # 网页解析
    "requests>=2.32.0",
    "unstructured>=0.16.0",     # 通用文档解析
    "python-docx>=1.1.0",       # DOCX 解析

    # Google Drive
    "google-api-python-client>=2.150.0",
    "google-auth>=2.36.0",
    "google-auth-oauthlib>=1.2.0",

    # 向量与嵌入
    "sentence-transformers>=3.0.0",
    "chromadb>=0.5.0",          # 默认向量库
    "qdrant-client>=1.12.0",   # 可选向量库

    # 工具
    "pydantic>=2.9.0",
    "pydantic-settings>=2.6.0",
    "python-dotenv>=1.0.0",
    "python-multipart>=0.0.12",
    "httpx>=0.27.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.3.0",
    "pytest-asyncio>=0.24.0",
    "pytest-cov>=5.0.0",
    "ruff>=0.7.0",
    "black>=24.10.0",
]
```

---

## 环境变量

```env
# .env.example

# LLM 配置 (至少配置一个)
OPENAI_API_KEY=sk-xxx
ANTHROPIC_API_KEY=sk-ant-xxx
GROQ_API_KEY=gsk_xxx

# 默认 LLM
DEFAULT_LLM_PROVIDER=openai
DEFAULT_LLM_MODEL=gpt-4o-mini

# 嵌入模型
EMBEDDING_PROVIDER=openai
EMBEDDING_MODEL=text-embedding-3-small

# 向量数据库
VECTOR_STORE_PROVIDER=chroma   # chroma 或 qdrant
CHROMA_PERSIST_DIR=./data/db
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Google Drive (可选)
GOOGLE_SERVICE_ACCOUNT_FILE=./credentials/service-account.json
# 或使用 OAuth2
# GOOGLE_CLIENT_SECRET_FILE=./credentials/client_secret.json

# 应用设置
APP_HOST=0.0.0.0
APP_PORT=8000
STREAMLIT_PORT=8501
```

---

## 开发步骤

### Phase 1: 基础框架 (Day 1-2)

1. 初始化项目结构，配置 pyproject.toml
2. 实现 `config.py` — Pydantic Settings 加载环境变量
3. 实现 `core/llm.py` — LLM 提供商抽象，支持 OpenAI/Anthropic/Ollama
4. 实现 `core/memory.py` — Mem0 初始化与基本操作封装
5. 实现 `core/vectorstore.py` — ChromaDB 基本操作
6. 编写单元测试验证各模块

### Phase 2: 数据采集 (Day 3-4)

1. 实现 `ingestion/base.py` — 数据源 Protocol 定义
2. 实现 `ingestion/pdf.py` — PDF 文本提取
3. 实现 `ingestion/web.py` — 网页内容抓取
4. 实现 `ingestion/text.py` — 文本文件处理
5. 实现 `ingestion/chunker.py` — 智能分块
6. 实现 `ingestion/pipeline.py` — 统一处理流水线
7. 测试各数据源的采集与入库

### Phase 3: RAG 问答引擎 (Day 5-6)

1. 实现 `rag/retriever.py` — 混合检索 (向量 + Mem0)
2. 实现 `rag/prompts.py` — Prompt 模板管理
3. 实现 `rag/chain.py` — RAG 链组装，支持流式输出
4. 实现 `api/chat.py` — 对话 API (SSE 流式)
5. 实现 `api/knowledge.py` — 知识库管理 API
6. 集成测试

### Phase 4: UI 开发 (Day 7-8)

1. 实现 Streamlit 主页面框架
2. 实现对话页面 — 流式消息显示、来源引用
3. 实现知识库管理页面 — 文件上传、URL输入、数据列表
4. 实现设置页面 — LLM/嵌入模型/检索参数配置
5. UI 样式优化与交互细节

### Phase 5: 优化与测试 (Day 9-10)

1. 端到端测试
2. 性能优化（缓存、批量处理）
3. 错误处理完善
4. 文档编写

---

## 方案选型对比

### 为什么选择 Mem0 而不是纯 RAG？

| 特性 | 纯 RAG | Mem0 + RAG |
|------|--------|------------|
| 文档检索 | ✅ | ✅ |
| 跨会话记忆 | ❌ | ✅ |
| 用户偏好学习 | ❌ | ✅ |
| 对话上下文保持 | 有限 | ✅ |
| 知识冲突处理 | ❌ | ✅ (自动) |
| Token 消耗 | 高 | 低 (90%↓) |
| 响应延迟 | 标准 | 更快 (91%↓) |

### 为什么选择 Streamlit？

| 特性 | Streamlit | Gradio | React |
|------|-----------|--------|-------|
| 开发速度 | ⚡ 极快 | ⚡ 极快 | 🐢 慢 |
| 流式输出 | ✅ 原生 SSE | ⚠️ 轮询 | ✅ |
| 多页面 | ✅ 内置 | ❌ | ✅ |
| 文件上传 | ✅ 内置 | ✅ | 需开发 |
| 自定义程度 | 中等 | 低 | 高 |
| 部署 | ✅ 简单 | ✅ 简单 | ⚠️ 需构建 |

### 备选方案参考

如果需要更完整的开箱即用方案，可考虑：

- **[RAGFlow](https://github.com/infiniflow/ragflow)** — 完整的 RAG UI，含文档管理 + GraphRAG
- **[Dify](https://github.com/langgenius/dify)** — 低代码 AI 应用平台，含知识库功能
- **[Embedchain](https://github.com/embedchain/embedchain)** — 极简 RAG 框架，几行代码构建聊天机器人

---

## 参考资源

- [Mem0 官方文档](https://docs.mem0.ai)
- [Mem0 GitHub](https://github.com/mem0ai/mem0)
- [Mem0 研究论文](https://arxiv.org/pdf/2504.19413)
- [LangChain 文档加载器](https://python.langchain.com/docs/integrations/document_loaders)
- [Streamlit 文档](https://docs.streamlit.io)
- [ChromaDB 文档](https://docs.trychroma.com)
- [Qdrant 文档](https://qdrant.tech/documentation/)
- [Firecrawl 网页抓取](https://www.firecrawl.dev)
- [RAGFlow 开源方案](https://ragflow.io)
- [2026 RAG 框架对比](https://www.firecrawl.dev/blog/best-open-source-rag-frameworks)
