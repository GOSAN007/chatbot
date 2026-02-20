from __future__ import annotations

from pathlib import Path

from app.ingestion.base import Document
from app.ingestion.pdf import PdfSource
from app.ingestion.text import SUPPORTED_EXTENSIONS, TextFileSource


class FolderSource:
    """Recursively scan a local folder and extract documents from all supported files."""

    def __init__(
        self,
        folder_path: str | Path,
        *,
        recursive: bool = True,
        extensions: set[str] | None = None,
        max_file_size_mb: float = 50.0,
    ) -> None:
        self._path = Path(folder_path)
        self._recursive = recursive
        self._extensions = extensions or SUPPORTED_EXTENSIONS
        self._max_bytes = int(max_file_size_mb * 1024 * 1024)

    @property
    def source_type(self) -> str:
        return "folder"

    @property
    def source_name(self) -> str:
        return self._path.name

    def extract(self) -> list[Document]:
        if not self._path.is_dir():
            raise FileNotFoundError(f"Folder not found: {self._path}")

        pattern = "**/*" if self._recursive else "*"
        docs: list[Document] = []

        for file_path in sorted(self._path.glob(pattern)):
            if not file_path.is_file():
                continue
            if file_path.name.startswith("."):
                continue
            if file_path.suffix.lower() not in self._extensions:
                continue
            if file_path.stat().st_size > self._max_bytes:
                continue

            try:
                file_docs = self._extract_file(file_path)
                # Inject folder-relative path into metadata
                rel_path = str(file_path.relative_to(self._path))
                for doc in file_docs:
                    enriched_meta = {**doc.metadata, "folder_path": rel_path}
                    docs.append(Document(content=doc.content, metadata=enriched_meta))
            except Exception:
                # Skip unreadable files
                continue

        return docs

    def _extract_file(self, file_path: Path) -> list[Document]:
        if file_path.suffix.lower() == ".pdf":
            return PdfSource(file_path).extract()
        return TextFileSource(file_path).extract()
