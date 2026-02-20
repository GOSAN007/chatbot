from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol


@dataclass(frozen=True)
class Document:
    """A single extracted document with its content and metadata."""

    content: str
    metadata: dict[str, str] = field(default_factory=dict)


class DataSource(Protocol):
    """Protocol for all data source implementations."""

    def extract(self) -> list[Document]:
        """Extract documents from the source."""
        ...

    @property
    def source_type(self) -> str:
        """Return the type identifier for this source."""
        ...

    @property
    def source_name(self) -> str:
        """Return a human-readable name for this source."""
        ...
