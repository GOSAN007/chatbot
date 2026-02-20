from __future__ import annotations

from typing import Any

from mem0 import Memory

from app.config import get_settings

_memory_instance: Memory | None = None

USER_ID = "default"


def _build_config() -> dict[str, Any]:
    settings = get_settings()

    config: dict[str, Any] = {
        "version": "v2",
    }

    # LLM config for Mem0's internal extraction
    if settings.default_llm_provider == "openai" and settings.openai_api_key:
        config["llm"] = {
            "provider": "openai",
            "config": {
                "model": settings.default_llm_model,
                "temperature": 0.1,
                "api_key": settings.openai_api_key,
            },
        }
    elif settings.default_llm_provider == "anthropic" and settings.anthropic_api_key:
        config["llm"] = {
            "provider": "anthropic",
            "config": {
                "model": settings.default_llm_model,
                "temperature": 0.1,
                "api_key": settings.anthropic_api_key,
            },
        }
    elif settings.default_llm_provider == "ollama":
        config["llm"] = {
            "provider": "ollama",
            "config": {
                "model": settings.default_llm_model,
                "temperature": 0.1,
            },
        }

    # Embedder config
    if settings.embedding_provider == "openai" and settings.openai_api_key:
        config["embedder"] = {
            "provider": "openai",
            "config": {
                "model": settings.embedding_model,
                "api_key": settings.openai_api_key,
            },
        }
    elif settings.embedding_provider == "huggingface":
        config["embedder"] = {
            "provider": "huggingface",
            "config": {
                "model": settings.embedding_model,
            },
        }

    # Vector store
    if settings.vector_store_provider == "chroma":
        config["vector_store"] = {
            "provider": "chroma",
            "config": {
                "collection_name": "mem0_memories",
                "path": settings.chroma_persist_dir,
            },
        }

    return config


def get_memory() -> Memory:
    global _memory_instance
    if _memory_instance is None:
        _memory_instance = Memory.from_config(_build_config())
    return _memory_instance


def reset_memory_instance() -> None:
    """Force re-creation on next call (e.g. after settings change)."""
    global _memory_instance
    _memory_instance = None


def add_memory(text: str, metadata: dict[str, Any] | None = None) -> dict:
    return get_memory().add(text, user_id=USER_ID, metadata=metadata or {})


def search_memory(query: str, limit: int = 10) -> list[dict]:
    results = get_memory().search(query, user_id=USER_ID, limit=limit)
    if isinstance(results, dict):
        return results.get("results", [])
    return results


def get_all_memories() -> list[dict]:
    results = get_memory().get_all(user_id=USER_ID)
    if isinstance(results, dict):
        return results.get("results", [])
    return results


def delete_memory(memory_id: str) -> None:
    get_memory().delete(memory_id)


def delete_all_memories() -> None:
    get_memory().delete_all(user_id=USER_ID)


def memory_count() -> int:
    return len(get_all_memories())
