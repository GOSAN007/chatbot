from __future__ import annotations

from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from app.ingestion.base import Document


class WebSource:
    """Extract text from a web page (optionally crawl child pages)."""

    def __init__(self, url: str, *, crawl_depth: int = 0, max_pages: int = 20) -> None:
        self._url = url
        self._crawl_depth = crawl_depth
        self._max_pages = max_pages

    @property
    def source_type(self) -> str:
        return "web"

    @property
    def source_name(self) -> str:
        return self._url

    def extract(self) -> list[Document]:
        visited: set[str] = set()
        docs: list[Document] = []
        self._crawl(self._url, 0, visited, docs)
        return docs

    def _crawl(
        self, url: str, depth: int, visited: set[str], docs: list[Document]
    ) -> None:
        if url in visited or len(docs) >= self._max_pages:
            return
        visited.add(url)

        try:
            resp = requests.get(url, timeout=15, headers={"User-Agent": "KnowledgeBot/1.0"})
            resp.raise_for_status()
        except requests.RequestException:
            return

        soup = BeautifulSoup(resp.text, "html.parser")

        # Remove script/style/nav elements
        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = soup.get_text(separator="\n", strip=True)
        title = soup.title.string.strip() if soup.title and soup.title.string else url

        if text:
            docs.append(Document(
                content=text,
                metadata={"url": url, "title": title},
            ))

        # Crawl child links
        if depth < self._crawl_depth:
            base_domain = urlparse(self._url).netloc
            for a_tag in soup.find_all("a", href=True):
                href = urljoin(url, a_tag["href"])
                if urlparse(href).netloc == base_domain:
                    self._crawl(href, depth + 1, visited, docs)
