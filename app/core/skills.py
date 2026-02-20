"""Learning skills — chatbot automatically extracts and accumulates reusable
answer patterns, retrieval strategies, and domain knowledge from conversations.

A "skill" is a learned pattern containing:
- trigger: what type of question activates this skill
- strategy: how to retrieve and compose the answer
- template: a reusable answer structure
- confidence: how reliable this skill is (increases with repeated use)
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from app.core.llm import chat_completion

_SKILLS_COLLECTION = "learned_skills"

# ── Skill storage (ChromaDB-backed) ──


def _get_skills_collection():
    import chromadb
    from chromadb.config import Settings

    from app.config import get_settings

    settings = get_settings()
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=_SKILLS_COLLECTION,
        metadata={"hnsw:space": "cosine"},
    )


def _embed(texts: list[str]) -> list[list[float]]:
    from app.core.embeddings import embed_texts

    return embed_texts(texts)


# ── CRUD ──


def save_skill(skill: dict[str, Any]) -> str:
    """Persist a learned skill."""
    col = _get_skills_collection()
    skill_id = f"skill_{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S%f')}"
    now = datetime.now(timezone.utc).isoformat()

    # Embed the trigger for semantic matching
    trigger_text = skill.get("trigger", "")
    embedding = _embed([trigger_text])[0]

    col.add(
        ids=[skill_id],
        documents=[json.dumps(skill, ensure_ascii=False)],
        embeddings=[embedding],
        metadatas=[{
            "trigger": trigger_text,
            "category": skill.get("category", "general"),
            "confidence": str(skill.get("confidence", 0.5)),
            "use_count": "1",
            "created_at": now,
            "updated_at": now,
        }],
    )
    return skill_id


def find_matching_skills(query: str, top_k: int = 3, min_confidence: float = 0.3) -> list[dict[str, Any]]:
    """Find skills whose triggers are semantically similar to the query."""
    col = _get_skills_collection()
    if col.count() == 0:
        return []

    query_emb = _embed([query])[0]
    results = col.query(
        query_embeddings=[query_emb],
        n_results=min(top_k, col.count()),
        include=["documents", "metadatas", "distances"],
    )

    skills: list[dict[str, Any]] = []
    if results and results["documents"]:
        for i, doc in enumerate(results["documents"][0]):
            distance = results["distances"][0][i]
            similarity = 1 - distance
            meta = results["metadatas"][0][i]
            confidence = float(meta.get("confidence", 0))

            if similarity >= 0.3 and confidence >= min_confidence:
                skill_data = json.loads(doc)
                skill_data["_similarity"] = similarity
                skill_data["_id"] = results["ids"][0][i]
                skill_data["_use_count"] = int(meta.get("use_count", 0))
                skill_data["_confidence"] = confidence
                skills.append(skill_data)

    return skills


def increment_skill_usage(skill_id: str) -> None:
    """Increase use_count and confidence of a skill."""
    col = _get_skills_collection()
    existing = col.get(ids=[skill_id], include=["metadatas"])
    if not existing["metadatas"]:
        return

    meta = existing["metadatas"][0]
    use_count = int(meta.get("use_count", 1)) + 1
    # Confidence grows with usage, capped at 0.95
    confidence = min(0.95, float(meta.get("confidence", 0.5)) + 0.05)

    meta["use_count"] = str(use_count)
    meta["confidence"] = str(round(confidence, 2))
    meta["updated_at"] = datetime.now(timezone.utc).isoformat()

    col.update(ids=[skill_id], metadatas=[meta])


def get_all_skills() -> list[dict[str, Any]]:
    """Return all learned skills."""
    col = _get_skills_collection()
    if col.count() == 0:
        return []

    data = col.get(include=["documents", "metadatas"])
    skills: list[dict[str, Any]] = []
    for i, doc in enumerate(data["documents"]):
        skill = json.loads(doc)
        meta = data["metadatas"][i]
        skill["_id"] = data["ids"][i]
        skill["_confidence"] = float(meta.get("confidence", 0))
        skill["_use_count"] = int(meta.get("use_count", 0))
        skill["_created_at"] = meta.get("created_at", "")
        skills.append(skill)

    return sorted(skills, key=lambda s: s["_confidence"], reverse=True)


def delete_skill(skill_id: str) -> None:
    col = _get_skills_collection()
    col.delete(ids=[skill_id])


def delete_all_skills() -> None:
    import chromadb
    from chromadb.config import Settings

    from app.config import get_settings

    settings = get_settings()
    client = chromadb.PersistentClient(
        path=settings.chroma_persist_dir,
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        client.delete_collection(_SKILLS_COLLECTION)
    except Exception:
        pass


def skill_count() -> int:
    col = _get_skills_collection()
    return col.count()


# ── Skill extraction (runs after each Q&A) ──

_EXTRACT_PROMPT = """分析以下问答对，判断是否值得提取为一个可复用的"技能"。

技能是一种可以复用的回答模式，包含：
- trigger: 什么类型的问题会触发这个技能（用自然语言描述，不要太具体）
- category: 技能分类（如：产品咨询、技术支持、操作指南、故障排除、价格查询、功能介绍等）
- strategy: 回答策略（如何检索和组织信息）
- template: 可复用的回答结构模板
- key_points: 回答时应该包含的关键要素列表

## 问答对
用户问题: {question}
助手回答: {answer}

## 判断标准
- 如果这类问题可能被反复问到，且有固定的回答模式 → 提取
- 如果问题过于具体/一次性/闲聊 → 不提取

请用JSON格式回答。如果值得提取，返回:
{{"extract": true, "skill": {{"trigger": "...", "category": "...", "strategy": "...", "template": "...", "key_points": [...]}}}}

如果不值得提取，返回:
{{"extract": false, "reason": "..."}}

只返回JSON，不要其他内容。"""


def extract_skill_from_qa(question: str, answer: str) -> dict[str, Any] | None:
    """Analyze a Q&A pair and extract a reusable skill if applicable.

    Returns the skill dict if extracted, None otherwise.
    """
    prompt = _EXTRACT_PROMPT.format(question=question, answer=answer[:1000])

    try:
        response = chat_completion(
            [{"role": "user", "content": prompt}],
            temperature=0.1,
        )
        # Parse JSON from response
        text = response.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0]

        result = json.loads(text)

        if result.get("extract") and result.get("skill"):
            skill = result["skill"]
            skill["confidence"] = 0.5  # Initial confidence

            # Check if a similar skill already exists
            existing = find_matching_skills(skill["trigger"], top_k=1, min_confidence=0.0)
            if existing and existing[0]["_similarity"] > 0.85:
                # Skill already exists, just bump its confidence
                increment_skill_usage(existing[0]["_id"])
                return None

            skill_id = save_skill(skill)
            skill["_id"] = skill_id
            return skill

    except (json.JSONDecodeError, KeyError, Exception):
        pass

    return None
