from __future__ import annotations

import io
import re
import tempfile
from pathlib import Path
from typing import Any

from app.ingestion.base import Document
from app.ingestion.pdf import PdfSource
from app.ingestion.text import SUPPORTED_EXTENSIONS, TextFileSource

# Google Docs MIME type -> export format
_EXPORT_MAP: dict[str, tuple[str, str]] = {
    "application/vnd.google-apps.document": ("text/plain", ".txt"),
    "application/vnd.google-apps.spreadsheet": ("text/csv", ".csv"),
    "application/vnd.google-apps.presentation": ("text/plain", ".txt"),
}

# Native file MIME types we can handle
_NATIVE_MIME_EXTENSIONS: dict[str, str] = {
    "application/pdf": ".pdf",
    "text/plain": ".txt",
    "text/html": ".html",
    "text/csv": ".csv",
    "text/markdown": ".md",
    "application/json": ".json",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document": ".docx",
}


def _parse_folder_id(url_or_id: str) -> str:
    """Extract folder ID from a Google Drive URL or return as-is if already an ID."""
    match = re.search(r"folders/([a-zA-Z0-9_-]+)", url_or_id)
    if match:
        return match.group(1)
    # Assume it's a raw folder ID
    return url_or_id.strip()


def _build_service(credentials_path: str) -> Any:
    """Build a Google Drive API service."""
    from google.oauth2 import service_account
    from googleapiclient.discovery import build

    creds = service_account.Credentials.from_service_account_file(
        credentials_path,
        scopes=["https://www.googleapis.com/auth/drive.readonly"],
    )
    return build("drive", "v3", credentials=creds)


class GoogleDriveSource:
    """Read all files from a Google Drive folder and extract documents."""

    def __init__(
        self,
        folder_url_or_id: str,
        credentials_path: str,
        *,
        recursive: bool = True,
        max_file_size_mb: float = 50.0,
    ) -> None:
        self._folder_id = _parse_folder_id(folder_url_or_id)
        self._credentials_path = credentials_path
        self._recursive = recursive
        self._max_bytes = int(max_file_size_mb * 1024 * 1024)
        self._folder_name = ""

    @property
    def source_type(self) -> str:
        return "gdrive"

    @property
    def source_name(self) -> str:
        return self._folder_name or self._folder_id

    def extract(self) -> list[Document]:
        service = _build_service(self._credentials_path)

        # Get folder name
        folder_meta = service.files().get(fileId=self._folder_id, fields="name").execute()
        self._folder_name = folder_meta.get("name", self._folder_id)

        docs: list[Document] = []
        self._process_folder(service, self._folder_id, "", docs)
        return docs

    def _process_folder(
        self, service: Any, folder_id: str, path_prefix: str, docs: list[Document]
    ) -> None:
        query = f"'{folder_id}' in parents and trashed = false"
        page_token = None

        while True:
            resp = (
                service.files()
                .list(
                    q=query,
                    fields="nextPageToken, files(id, name, mimeType, size)",
                    pageSize=100,
                    pageToken=page_token,
                )
                .execute()
            )

            for item in resp.get("files", []):
                mime = item["mimeType"]
                name = item["name"]
                item_path = f"{path_prefix}/{name}" if path_prefix else name

                # Recurse into sub-folders
                if mime == "application/vnd.google-apps.folder":
                    if self._recursive:
                        self._process_folder(service, item["id"], item_path, docs)
                    continue

                # Skip oversized files
                size = int(item.get("size", 0))
                if size > self._max_bytes:
                    continue

                try:
                    file_docs = self._extract_file(service, item, item_path)
                    docs.extend(file_docs)
                except Exception:
                    continue

            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    def _extract_file(
        self, service: Any, item: dict, drive_path: str
    ) -> list[Document]:
        mime = item["mimeType"]
        name = item["name"]

        # Google Docs/Sheets/Slides -> export
        if mime in _EXPORT_MAP:
            export_mime, ext = _EXPORT_MAP[mime]
            content_bytes = (
                service.files()
                .export(fileId=item["id"], mimeType=export_mime)
                .execute()
            )
            text = content_bytes.decode("utf-8", errors="replace").strip()
            if not text:
                return []
            return [Document(
                content=text,
                metadata={
                    "filename": name,
                    "drive_path": drive_path,
                    "mime_type": mime,
                    "source_type": "gdrive",
                },
            )]

        # Native files -> download to temp and use existing extractors
        ext = _NATIVE_MIME_EXTENSIONS.get(mime)
        if ext is None:
            # Try to guess from filename
            ext = Path(name).suffix.lower()
            if ext not in SUPPORTED_EXTENSIONS:
                return []

        from googleapiclient.http import MediaIoBaseDownload

        request = service.files().get_media(fileId=item["id"])
        buffer = io.BytesIO()
        downloader = MediaIoBaseDownload(buffer, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(buffer.getvalue())
            tmp_path = Path(tmp.name)

        try:
            if ext == ".pdf":
                file_docs = PdfSource(tmp_path).extract()
            else:
                file_docs = TextFileSource(tmp_path).extract()

            # Enrich metadata with drive info
            return [
                Document(
                    content=doc.content,
                    metadata={
                        **doc.metadata,
                        "drive_path": drive_path,
                        "source_type": "gdrive",
                    },
                )
                for doc in file_docs
            ]
        finally:
            tmp_path.unlink(missing_ok=True)
