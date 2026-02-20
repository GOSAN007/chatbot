from __future__ import annotations

from pydantic import BaseModel
from fastapi import APIRouter

from app.rag.chain import ask

router = APIRouter(prefix="/api/chat", tags=["chat"])


class ChatRequest(BaseModel):
    question: str
    chat_history: list[dict[str, str]] = []


class ChatResponse(BaseModel):
    answer: str
    sources: list[dict] = []
    memories_used: int = 0


@router.post("/", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    result = ask(req.question, chat_history=req.chat_history or None)
    return ChatResponse(
        answer=result["answer"],
        sources=result["sources"],
        memories_used=result["memories_used"],
    )
