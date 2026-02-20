from __future__ import annotations

from typing import AsyncIterator

import litellm

from app.config import Settings, get_settings

LLM_PROVIDERS: dict[str, dict] = {
    "openai": {
        "models": ["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
        "prefix": "",
    },
    "anthropic": {
        "models": ["claude-sonnet-4-20250514", "claude-haiku-4-5-20251001"],
        "prefix": "",
    },
    "ollama": {
        "models": ["llama3.2", "qwen2.5", "gemma2", "deepseek-r1"],
        "prefix": "ollama/",
    },
    "groq": {
        "models": ["llama-3.3-70b-versatile", "mixtral-8x7b-32768"],
        "prefix": "groq/",
    },
}


def _model_id(provider: str, model: str) -> str:
    prefix = LLM_PROVIDERS.get(provider, {}).get("prefix", "")
    return f"{prefix}{model}"


def _api_key_for(provider: str, settings: Settings) -> str | None:
    mapping = {
        "openai": settings.openai_api_key,
        "anthropic": settings.anthropic_api_key,
        "groq": settings.groq_api_key,
    }
    key = mapping.get(provider)
    return key if key else None


def chat_completion(
    messages: list[dict[str, str]],
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> str:
    """Synchronous chat completion."""
    settings = get_settings()
    provider = provider or settings.default_llm_provider
    model = model or settings.default_llm_model
    temperature = temperature if temperature is not None else settings.default_llm_temperature

    response = litellm.completion(
        model=_model_id(provider, model),
        messages=messages,
        temperature=temperature,
        api_key=_api_key_for(provider, settings),
    )
    return response.choices[0].message.content


async def chat_completion_stream(
    messages: list[dict[str, str]],
    *,
    provider: str | None = None,
    model: str | None = None,
    temperature: float | None = None,
) -> AsyncIterator[str]:
    """Async streaming chat completion."""
    settings = get_settings()
    provider = provider or settings.default_llm_provider
    model = model or settings.default_llm_model
    temperature = temperature if temperature is not None else settings.default_llm_temperature

    response = await litellm.acompletion(
        model=_model_id(provider, model),
        messages=messages,
        temperature=temperature,
        api_key=_api_key_for(provider, settings),
        stream=True,
    )
    async for chunk in response:
        delta = chunk.choices[0].delta.content
        if delta:
            yield delta


def test_connection(provider: str, model: str, api_key: str | None = None) -> bool:
    """Test if a provider/model combination works."""
    try:
        litellm.completion(
            model=_model_id(provider, model),
            messages=[{"role": "user", "content": "hi"}],
            max_tokens=5,
            api_key=api_key,
        )
        return True
    except Exception:
        return False
