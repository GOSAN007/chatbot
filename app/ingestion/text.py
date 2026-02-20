from __future__ import annotations

import json
from pathlib import Path

import yaml

from app.ingestion.base import Document

_TEXT_EXTENSIONS = {".txt", ".md", ".csv", ".log", ".rst"}
_STRUCTURED_EXTENSIONS = {".json", ".yaml", ".yml"}
_DOCX_EXTENSIONS = {".docx"}
_HTML_EXTENSIONS = {".html", ".htm"}

SUPPORTED_EXTENSIONS = _TEXT_EXTENSIONS | _STRUCTURED_EXTENSIONS | _DOCX_EXTENSIONS | _HTML_EXTENSIONS | {".pdf"}


class TextFileSource:
    """Extract text from plain text, markdown, CSV, JSON, YAML, DOCX, HTML files."""

    def __init__(self, file_path: str | Path) -> None:
        self._path = Path(file_path)

    @property
    def source_type(self) -> str:
        return "text"

    @property
    def source_name(self) -> str:
        return self._path.name

    def extract(self) -> list[Document]:
        suffix = self._path.suffix.lower()
        meta = {"filename": self._path.name, "file_type": suffix}

        if suffix in _TEXT_EXTENSIONS:
            content = self._path.read_text(encoding="utf-8", errors="replace")
        elif suffix in _STRUCTURED_EXTENSIONS:
            content = self._read_structured()
        elif suffix in _DOCX_EXTENSIONS:
            content = self._read_docx()
        elif suffix in _HTML_EXTENSIONS:
            content = self._read_html()
        else:
            content = self._path.read_text(encoding="utf-8", errors="replace")

        if not content.strip():
            return []

        return [Document(content=content.strip(), metadata=meta)]

    def _read_structured(self) -> str:
        raw = self._path.read_text(encoding="utf-8")
        suffix = self._path.suffix.lower()
        if suffix == ".json":
            data = json.loads(raw)
        else:
            data = yaml.safe_load(raw)
        return json.dumps(data, indent=2, ensure_ascii=False) if data else ""

    def _read_docx(self) -> str:
        from docx import Document as DocxDocument

        doc = DocxDocument(str(self._path))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

    def _read_html(self) -> str:
        from bs4 import BeautifulSoup

        html = self._path.read_text(encoding="utf-8", errors="replace")
        soup = BeautifulSoup(html, "html.parser")
        for tag in soup(["script", "style"]):
            tag.decompose()
        return soup.get_text(separator="\n", strip=True)
