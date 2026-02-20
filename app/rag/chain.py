from __future__ import annotations

import threading
from typing import Any, AsyncIterator

from app.core.llm import chat_completion, chat_completion_stream
from app.core.memory import add_memory
from app.core.skills import extract_skill_from_qa, find_matching_skills, increment_skill_usage
from app.rag.prompts import build_messages
from app.rag.retriever import retrieve


def ask(
    question: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    save_to_memory: bool = True,
) -> dict[str, Any]:
    """Synchronous RAG Q&A with skill matching and learning."""
    context = retrieve(question)

    # Find matching skills
    matched_skills = find_matching_skills(question, top_k=3)

    messages = build_messages(
        user_question=question,
        context_docs=context["documents"],
        memory_items=context["memories"],
        chat_history=chat_history,
        skills=matched_skills,
    )

    answer = chat_completion(messages)

    # Increment usage for matched skills
    for skill in matched_skills:
        if skill.get("_id"):
            increment_skill_usage(skill["_id"])

    if save_to_memory:
        add_memory(
            f"Q: {question}\nA: {answer[:500]}",
            metadata={"type": "qa_pair"},
        )

    # Learn new skills in background (non-blocking)
    _learn_in_background(question, answer)

    return {
        "answer": answer,
        "sources": context["documents"],
        "memories_used": len(context["memories"]),
        "skills_used": [
            {
                "category": s.get("category", ""),
                "trigger": s.get("trigger", ""),
                "confidence": s.get("_confidence", 0),
            }
            for s in matched_skills
        ],
    }


async def ask_stream(
    question: str,
    *,
    chat_history: list[dict[str, str]] | None = None,
    save_to_memory: bool = True,
) -> AsyncIterator[str | dict[str, Any]]:
    """Streaming RAG Q&A with skill matching and learning."""
    context = retrieve(question)
    matched_skills = find_matching_skills(question, top_k=3)

    messages = build_messages(
        user_question=question,
        context_docs=context["documents"],
        memory_items=context["memories"],
        chat_history=chat_history,
        skills=matched_skills,
    )

    full_answer: list[str] = []
    async for chunk in chat_completion_stream(messages):
        full_answer.append(chunk)
        yield chunk

    answer_text = "".join(full_answer)

    for skill in matched_skills:
        if skill.get("_id"):
            increment_skill_usage(skill["_id"])

    if save_to_memory:
        add_memory(
            f"Q: {question}\nA: {answer_text[:500]}",
            metadata={"type": "qa_pair"},
        )

    _learn_in_background(question, answer_text)

    yield {
        "_meta": True,
        "sources": context["documents"],
        "memories_used": len(context["memories"]),
        "skills_used": [
            {
                "category": s.get("category", ""),
                "trigger": s.get("trigger", ""),
                "confidence": s.get("_confidence", 0),
            }
            for s in matched_skills
        ],
    }


def _learn_in_background(question: str, answer: str) -> None:
    """Extract skills in a background thread to avoid blocking the response."""

    def _do_learn() -> None:
        try:
            extract_skill_from_qa(question, answer)
        except Exception:
            pass

    thread = threading.Thread(target=_do_learn, daemon=True)
    thread.start()
