from __future__ import annotations

from pathlib import Path

import fitz  # PyMuPDF

from app.ingestion.base import Document


class PdfSource:
    """Extract text from a PDF file, one Document per page."""

    def __init__(self, file_path: str | Path) -> None:
        self._path = Path(file_path)

    @property
    def source_type(self) -> str:
        return "pdf"

    @property
    def source_name(self) -> str:
        return self._path.name

    def extract(self) -> list[Document]:
        docs: list[Document] = []
        with fitz.open(str(self._path)) as pdf:
            total_pages = len(pdf)
            for page_num, page in enumerate(pdf, start=1):
                text = page.get_text().strip()
                if text:
                    docs.append(Document(
                        content=text,
                        metadata={
                            "filename": self._path.name,
                            "page_number": str(page_num),
                            "total_pages": str(total_pages),
                        },
                    ))
        return docs
