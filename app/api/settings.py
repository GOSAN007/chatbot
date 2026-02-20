from __future__ import annotations

from typing import Any

from fastapi import APIRouter
from pydantic import BaseModel

from app.config import get_settings
from app.core.llm import LLM_PROVIDERS, test_connection
from app.core.memory import reset_memory_instance
from app.core.vectorstore import reset_client

router = APIRouter(prefix="/api/settings", tags=["settings"])


class SettingsResponse(BaseModel):
    default_llm_provider: str
    default_llm_model: str
    default_llm_temperature: float
    embedding_provider: str
    embedding_model: str
    retrieval_top_k: int
    retrieval_score_threshold: float
    enable_reranker: bool
    enable_mem0_context: bool
    chunk_size: int
    chunk_overlap: int


class SettingsUpdate(BaseModel):
    default_llm_provider: str | None = None
    default_llm_model: str | None = None
    default_llm_temperature: float | None = None
    embedding_provider: str | None = None
    embedding_model: str | None = None
    retrieval_top_k: int | None = None
    retrieval_score_threshold: float | None = None
    enable_reranker: bool | None = None
    enable_mem0_context: bool | None = None
    chunk_size: int | None = None
    chunk_overlap: int | None = None
    openai_api_key: str | None = None
    anthropic_api_key: str | None = None
    groq_api_key: str | None = None


@router.get("/", response_model=SettingsResponse)
def get_current_settings() -> SettingsResponse:
    s = get_settings()
    return SettingsResponse(
        default_llm_provider=s.default_llm_provider,
        default_llm_model=s.default_llm_model,
        default_llm_temperature=s.default_llm_temperature,
        embedding_provider=s.embedding_provider,
        embedding_model=s.embedding_model,
        retrieval_top_k=s.retrieval_top_k,
        retrieval_score_threshold=s.retrieval_score_threshold,
        enable_reranker=s.enable_reranker,
        enable_mem0_context=s.enable_mem0_context,
        chunk_size=s.chunk_size,
        chunk_overlap=s.chunk_overlap,
    )


@router.put("/")
def update_settings(update: SettingsUpdate) -> dict[str, str]:
    overrides = {k: v for k, v in update.model_dump().items() if v is not None}
    if not overrides:
        return {"status": "no changes"}

    s = get_settings()
    s.save_runtime(overrides)

    # Reset cached instances if core settings changed
    reset_memory_instance()
    reset_client()

    return {"status": "updated"}


@router.get("/providers")
def get_providers() -> dict[str, Any]:
    return LLM_PROVIDERS


@router.post("/test-connection")
def test_llm_connection(
    provider: str,
    model: str,
    api_key: str | None = None,
) -> dict[str, bool]:
    ok = test_connection(provider, model, api_key)
    return {"connected": ok}
