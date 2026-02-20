from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.core import vectorstore
from app.core.memory import add_memory
from app.ingestion.base import DataSource, Document
from app.ingestion.chunker import chunk_documents
from app.ingestion.folder import FolderSource
from app.ingestion.gdrive import GoogleDriveSource
from app.ingestion.pdf import PdfSource
from app.ingestion.text import TextFileSource
from app.ingestion.web import WebSource


def _generate_source_id(source_type: str, source_name: str) -> str:
    h = hashlib.md5(f"{source_type}:{source_name}".encode()).hexdigest()[:12]
    return f"{source_type}_{h}"


def ingest_source(
    source: DataSource,
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    add_to_memory: bool = True,
) -> dict[str, Any]:
    """Full ingestion pipeline: extract -> chunk -> embed -> store."""
    source_id = _generate_source_id(source.source_type, source.source_name)
    now = datetime.now(timezone.utc).isoformat()

    # 1. Extract
    documents = source.extract()
    if not documents:
        return {"source_id": source_id, "chunks": 0, "status": "empty"}

    # 2. Chunk
    chunks = chunk_documents(documents, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    if not chunks:
        return {"source_id": source_id, "chunks": 0, "status": "empty"}

    # 3. Prepare for vector store
    texts = [c.content for c in chunks]
    ids = [f"{source_id}_{i}_{uuid.uuid4().hex[:8]}" for i in range(len(chunks))]
    metadatas = [
        {
            **c.metadata,
            "source_id": source_id,
            "source_type": source.source_type,
            "source_name": source.source_name,
            "created_at": now,
        }
        for c in chunks
    ]

    # 4. Store in vector DB
    vectorstore.add_documents(texts=texts, metadatas=metadatas, ids=ids)

    # 5. Optionally add a summary to Mem0
    if add_to_memory:
        summary = (
            f"Added knowledge source: {source.source_name} "
            f"({source.source_type}), {len(chunks)} chunks."
        )
        add_memory(summary, metadata={"source_id": source_id, "action": "ingest"})

    return {
        "source_id": source_id,
        "source_name": source.source_name,
        "source_type": source.source_type,
        "chunks": len(chunks),
        "status": "success",
    }


# ── Convenience functions ──


def ingest_pdf(file_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    return ingest_source(PdfSource(file_path), **kwargs)


def ingest_web(url: str, crawl_depth: int = 0, max_pages: int = 20, **kwargs: Any) -> dict[str, Any]:
    return ingest_source(WebSource(url, crawl_depth=crawl_depth, max_pages=max_pages), **kwargs)


def ingest_text_file(file_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    return ingest_source(TextFileSource(file_path), **kwargs)


def ingest_folder(folder_path: str | Path, recursive: bool = True, **kwargs: Any) -> dict[str, Any]:
    return ingest_source(FolderSource(folder_path, recursive=recursive), **kwargs)


def ingest_gdrive(
    folder_url_or_id: str,
    credentials_path: str,
    recursive: bool = True,
    **kwargs: Any,
) -> dict[str, Any]:
    return ingest_source(
        GoogleDriveSource(folder_url_or_id, credentials_path, recursive=recursive),
        **kwargs,
    )


def ingest_raw_text(text: str, name: str = "manual_input", **kwargs: Any) -> dict[str, Any]:
    """Ingest raw text pasted by the user."""

    class _RawTextSource:
        @property
        def source_type(self) -> str:
            return "text"

        @property
        def source_name(self) -> str:
            return name

        def extract(self) -> list[Document]:
            return [Document(content=text, metadata={"input_type": "manual"})]

    return ingest_source(_RawTextSource(), **kwargs)


def delete_source(source_id: str) -> None:
    vectorstore.delete_by_source(source_id)
