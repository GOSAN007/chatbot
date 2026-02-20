from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, Form, UploadFile
from pydantic import BaseModel

from app.core.vectorstore import delete_all, document_count, list_sources
from app.core.memory import delete_all_memories, memory_count
from app.ingestion.pipeline import (
    delete_source,
    ingest_folder,
    ingest_gdrive,
    ingest_pdf,
    ingest_raw_text,
    ingest_text_file,
    ingest_web,
)

router = APIRouter(prefix="/api/knowledge", tags=["knowledge"])

UPLOAD_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "uploads"


class IngestResult(BaseModel):
    source_id: str
    source_name: str = ""
    source_type: str = ""
    chunks: int = 0
    status: str = ""


class StatsResponse(BaseModel):
    total_chunks: int
    total_memories: int
    sources: list[dict[str, Any]]


@router.post("/upload", response_model=IngestResult)
def upload_file(file: UploadFile = File(...)) -> IngestResult:
    """Upload and ingest a file (PDF, TXT, MD, etc.)."""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    dest = UPLOAD_DIR / file.filename
    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    suffix = dest.suffix.lower()
    if suffix == ".pdf":
        result = ingest_pdf(dest)
    else:
        result = ingest_text_file(dest)

    return IngestResult(**result)


@router.post("/web", response_model=IngestResult)
def ingest_web_url(
    url: str = Form(...),
    crawl_depth: int = Form(0),
    max_pages: int = Form(20),
) -> IngestResult:
    result = ingest_web(url, crawl_depth=crawl_depth, max_pages=max_pages)
    return IngestResult(**result)


@router.post("/folder", response_model=IngestResult)
def ingest_local_folder(
    folder_path: str = Form(...),
    recursive: bool = Form(True),
) -> IngestResult:
    result = ingest_folder(folder_path, recursive=recursive)
    return IngestResult(**result)


@router.post("/gdrive", response_model=IngestResult)
def ingest_google_drive(
    folder_url_or_id: str = Form(...),
    credentials_path: str = Form(""),
    recursive: bool = Form(True),
) -> IngestResult:
    from app.config import get_settings

    creds = credentials_path or get_settings().google_service_account_file
    result = ingest_gdrive(folder_url_or_id, creds, recursive=recursive)
    return IngestResult(**result)


@router.post("/text", response_model=IngestResult)
def ingest_text(
    text: str = Form(...),
    name: str = Form("manual_input"),
) -> IngestResult:
    result = ingest_raw_text(text, name=name)
    return IngestResult(**result)


@router.get("/stats", response_model=StatsResponse)
def get_stats() -> StatsResponse:
    return StatsResponse(
        total_chunks=document_count(),
        total_memories=memory_count(),
        sources=list_sources(),
    )


@router.delete("/source/{source_id}")
def remove_source(source_id: str) -> dict[str, str]:
    delete_source(source_id)
    return {"status": "deleted", "source_id": source_id}


@router.delete("/all")
def clear_all() -> dict[str, str]:
    delete_all()
    delete_all_memories()
    return {"status": "cleared"}
