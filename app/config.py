from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

_SETTINGS_FILE = Path(__file__).resolve().parent.parent / "data" / "settings.json"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    openai_api_key: str = ""
    anthropic_api_key: str = ""
    groq_api_key: str = ""
    default_llm_provider: str = "openai"
    default_llm_model: str = "gpt-4o-mini"
    default_llm_temperature: float = 0.7

    # Embedding
    embedding_provider: str = "openai"
    embedding_model: str = "text-embedding-3-small"

    # Vector store
    vector_store_provider: str = "chroma"
    chroma_persist_dir: str = "./data/db"

    # Retrieval
    retrieval_top_k: int = 5
    retrieval_score_threshold: float = 0.3
    enable_reranker: bool = False
    enable_mem0_context: bool = True

    # Google Drive
    google_service_account_file: str = ""

    # App
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    streamlit_port: int = 8501

    # Ingestion defaults
    chunk_size: int = 1000
    chunk_overlap: int = 200

    def save_runtime(self, overrides: dict[str, Any]) -> None:
        """Persist runtime setting overrides to a JSON file."""
        existing: dict[str, Any] = {}
        if _SETTINGS_FILE.exists():
            existing = json.loads(_SETTINGS_FILE.read_text())
        existing.update(overrides)
        _SETTINGS_FILE.parent.mkdir(parents=True, exist_ok=True)
        _SETTINGS_FILE.write_text(json.dumps(existing, indent=2, ensure_ascii=False))

    @classmethod
    def load(cls) -> Settings:
        """Load settings with runtime overrides applied."""
        base = cls()
        if _SETTINGS_FILE.exists():
            overrides = json.loads(_SETTINGS_FILE.read_text())
            return base.model_copy(update=overrides)
        return base


def get_settings() -> Settings:
    return Settings.load()
