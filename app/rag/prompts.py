from __future__ import annotations

SYSTEM_PROMPT = """你是一个专业的知识库助手。基于以下知识内容回答用户问题。

## 知识上下文
{context}

## 记忆上下文
{memory_context}

## 已学习的技能
{skills_context}

## 规则
- 仅基于提供的知识内容回答，不要编造信息
- 如果知识库中没有相关信息，明确告知用户
- 回答时引用来源（文档名称、页码或URL）
- 使用清晰简洁的语言
- 如果有匹配的技能，参考其回答模板和关键要素来组织回答
- 如果用户使用中文提问，用中文回答；如果使用英文，用英文回答"""


def build_messages(
    user_question: str,
    context_docs: list[dict],
    memory_items: list[dict],
    chat_history: list[dict] | None = None,
    skills: list[dict] | None = None,
) -> list[dict[str, str]]:
    """Build the message list for LLM completion."""
    # Format context
    context_parts: list[str] = []
    for i, doc in enumerate(context_docs, 1):
        source = doc.get("metadata", {}).get("source_name", "unknown")
        page = doc.get("metadata", {}).get("page_number", "")
        url = doc.get("metadata", {}).get("url", "")
        ref = f"[{source}"
        if page:
            ref += f" p.{page}"
        if url:
            ref += f" {url}"
        ref += "]"
        context_parts.append(f"{i}. {ref}\n{doc['content']}")

    context_text = "\n\n".join(context_parts) if context_parts else "（知识库中暂无相关内容）"

    # Format memory
    memory_parts: list[str] = []
    for item in memory_items:
        mem_text = item.get("memory", "") or item.get("text", "") or str(item)
        memory_parts.append(f"- {mem_text}")
    memory_text = "\n".join(memory_parts) if memory_parts else "（无历史记忆）"

    # Format skills
    skills_parts: list[str] = []
    if skills:
        for skill in skills:
            conf = skill.get("_confidence", skill.get("confidence", 0))
            parts = [f"[{skill.get('category', '通用')}] (置信度: {conf:.0%})"]
            if skill.get("trigger"):
                parts.append(f"  触发: {skill['trigger']}")
            if skill.get("strategy"):
                parts.append(f"  策略: {skill['strategy']}")
            if skill.get("template"):
                parts.append(f"  模板: {skill['template']}")
            if skill.get("key_points"):
                kp = ", ".join(skill["key_points"])
                parts.append(f"  关键要素: {kp}")
            skills_parts.append("\n".join(parts))
    skills_text = "\n\n".join(skills_parts) if skills_parts else "（暂无已学习的技能）"

    system = SYSTEM_PROMPT.format(
        context=context_text,
        memory_context=memory_text,
        skills_context=skills_text,
    )

    messages: list[dict[str, str]] = [{"role": "system", "content": system}]

    # Add chat history
    if chat_history:
        messages.extend(chat_history)

    messages.append({"role": "user", "content": user_question})
    return messages
