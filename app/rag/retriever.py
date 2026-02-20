from __future__ import annotations

from typing import Any

from app.config import get_settings
from app.core.memory import search_memory
from app.core.vectorstore import search_documents


def retrieve(
    query: str,
    *,
    top_k: int | None = None,
    use_memory: bool | None = None,
) -> dict[str, Any]:
    """Retrieve relevant context from both vector store and Mem0."""
    settings = get_settings()
    top_k = top_k or settings.retrieval_top_k
    use_memory = use_memory if use_memory is not None else settings.enable_mem0_context

    # Vector store retrieval
    docs = search_documents(query, top_k=top_k)

    # Mem0 memory retrieval
    memories: list[dict] = []
    if use_memory:
        memories = search_memory(query, limit=5)

    return {
        "documents": docs,
        "memories": memories,
    }
