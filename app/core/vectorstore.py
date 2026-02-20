from __future__ import annotations

from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings

from app.config import get_settings
from app.core.embeddings import embed_texts

_client: chromadb.ClientAPI | None = None

COLLECTION_NAME = "knowledge_base"


def _get_client() -> chromadb.ClientAPI:
    global _client
    if _client is None:
        settings = get_settings()
        _client = chromadb.PersistentClient(
            path=settings.chroma_persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
    return _client


def reset_client() -> None:
    global _client
    _client = None


def _get_collection() -> chromadb.Collection:
    client = _get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


def add_documents(
    texts: list[str],
    metadatas: list[dict[str, Any]],
    ids: list[str],
) -> None:
    """Add document chunks to the vector store."""
    collection = _get_collection()
    embeddings = embed_texts(texts)
    collection.add(
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
        ids=ids,
    )


def search_documents(
    query: str,
    top_k: int | None = None,
    score_threshold: float | None = None,
) -> list[dict[str, Any]]:
    """Search for similar documents."""
    settings = get_settings()
    top_k = top_k or settings.retrieval_top_k
    score_threshold = score_threshold or settings.retrieval_score_threshold

    collection = _get_collection()
    query_embedding = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            distance = results["distances"][0][i] if results["distances"] else 1.0
            similarity = 1 - distance  # cosine distance -> similarity
            if similarity >= score_threshold:
                docs.append({
                    "content": doc,
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "similarity": similarity,
                })
    return docs


def delete_by_source(source_id: str) -> None:
    """Delete all chunks belonging to a source."""
    collection = _get_collection()
    collection.delete(where={"source_id": source_id})


def delete_all() -> None:
    """Delete the entire collection and recreate it."""
    client = _get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass


def document_count() -> int:
    try:
        collection = _get_collection()
        return collection.count()
    except Exception:
        return 0


def list_sources() -> list[dict[str, Any]]:
    """List distinct knowledge sources with their chunk counts."""
    collection = _get_collection()
    all_data = collection.get(include=["metadatas"])
    if not all_data or not all_data["metadatas"]:
        return []

    sources: dict[str, dict[str, Any]] = {}
    for meta in all_data["metadatas"]:
        sid = meta.get("source_id", "unknown")
        if sid not in sources:
            sources[sid] = {
                "source_id": sid,
                "source_type": meta.get("source_type", "unknown"),
                "source_name": meta.get("source_name", sid),
                "chunk_count": 0,
                "created_at": meta.get("created_at", ""),
            }
        sources[sid]["chunk_count"] += 1

    return list(sources.values())
