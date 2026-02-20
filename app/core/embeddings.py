from __future__ import annotations

import openai

from app.config import get_settings

_local_model = None


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts using the configured provider."""
    settings = get_settings()

    if settings.embedding_provider == "openai":
        return _embed_openai(texts, settings.embedding_model, settings.openai_api_key)
    elif settings.embedding_provider == "huggingface":
        return _embed_huggingface(texts, settings.embedding_model)
    else:
        raise ValueError(f"Unknown embedding provider: {settings.embedding_provider}")


def _embed_openai(texts: list[str], model: str, api_key: str) -> list[list[float]]:
    client = openai.OpenAI(api_key=api_key)
    response = client.embeddings.create(input=texts, model=model)
    return [item.embedding for item in response.data]


def _embed_huggingface(texts: list[str], model: str) -> list[list[float]]:
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer

        _local_model = SentenceTransformer(model)
    embeddings = _local_model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()
