"""Search backends. The agent sees one ``web_search`` tool; what sits behind it is swappable.

* ``WikipediaSearch``: real results, no API key (good default for a demo or a quick run).
* ``BraveSearch``: general web search, needs ``BRAVE_API_KEY``.
* ``LocalCorpus``: BM25 over a folder of markdown files, with its own page fetcher.
  Deterministic and offline, which is what tests, evals and the demo run on.
"""

from __future__ import annotations

import html
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import httpx
import yaml

from dossier.research.fetch import USER_AGENT, FetchedPage
from dossier.tools.registry import ToolError, TransientToolError


@dataclass(frozen=True)
class SearchResult:
    title: str
    url: str
    snippet: str


class SearchBackend(Protocol):
    name: str

    def search(self, query: str, limit: int = 5) -> list[SearchResult]: ...


_TAGS = re.compile(r"<[^>]+>")


def _clean(text: str) -> str:
    return html.unescape(_TAGS.sub("", text)).strip()


def _http_get(client: httpx.Client, url: str, **kw) -> httpx.Response:
    try:
        response = client.get(url, **kw)
    except httpx.TimeoutException as exc:
        raise TransientToolError("search timed out") from exc
    except httpx.HTTPError as exc:
        raise TransientToolError(f"search network error: {exc}") from exc
    if response.status_code == 429 or response.status_code >= 500:
        raise TransientToolError(f"search service returned HTTP {response.status_code}")
    if response.status_code >= 400:
        raise ToolError(f"search service returned HTTP {response.status_code}")
    return response


class WikipediaSearch:
    name = "wikipedia"

    def __init__(self, language: str = "en", client: httpx.Client | None = None) -> None:
        self._api = f"https://{language}.wikipedia.org/w/api.php"
        self._page = f"https://{language}.wikipedia.org/wiki/"
        self._client = client or httpx.Client(
            timeout=15, headers={"User-Agent": USER_AGENT, "Accept": "application/json"}
        )

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        response = _http_get(
            self._client,
            self._api,
            params={
                "action": "query",
                "list": "search",
                "srsearch": query,
                "srlimit": limit,
                "format": "json",
            },
        )
        items = response.json().get("query", {}).get("search", [])
        return [
            SearchResult(
                title=item["title"],
                url=self._page + item["title"].replace(" ", "_"),
                snippet=_clean(item.get("snippet", "")),
            )
            for item in items
        ]


class BraveSearch:
    name = "brave"

    def __init__(self, api_key: str, client: httpx.Client | None = None) -> None:
        if not api_key:
            raise ToolError("BRAVE_API_KEY is not set")
        self._client = client or httpx.Client(
            timeout=15,
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        )

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        response = _http_get(
            self._client,
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": limit},
        )
        results = response.json().get("web", {}).get("results", [])
        return [
            SearchResult(r["title"], r["url"], _clean(r.get("description", ""))) for r in results
        ]


# ------------------------------------------------------------------- local corpus

_WORD = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    {
        *("a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in"),
        *("is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were"),
        *("what", "when", "where", "which", "who", "why", "how", "with"),
    }
)


def _tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(text.lower()) if t not in _STOP]


@dataclass
class _Doc:
    title: str
    url: str
    body: str
    tf: Counter[str]
    length: int


class LocalCorpus:
    """BM25 search and page fetching over ``*.md`` files with ``title`` / ``url`` front matter."""

    name = "local-corpus"

    def __init__(self, directory: Path) -> None:
        self.docs: list[_Doc] = []
        for path in sorted(directory.glob("*.md")):
            meta, body = self._split(path.read_text(encoding="utf-8"))
            title = str(meta.get("title") or path.stem)
            url = str(meta.get("url") or f"https://corpus.local/{path.stem}")
            tokens = _tokens(f"{title} {title} {title} {body}")
            self.docs.append(_Doc(title, url, body.strip(), Counter(tokens), len(tokens)))
        if not self.docs:
            raise ValueError(f"no .md documents found in {directory}")
        self._by_url = {d.url: d for d in self.docs}
        n = len(self.docs)
        df: Counter[str] = Counter()
        for d in self.docs:
            df.update(d.tf.keys())
        self._idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self._avg_len = sum(d.length for d in self.docs) / n

    @staticmethod
    def _split(raw: str) -> tuple[dict, str]:
        if raw.startswith("---\n"):
            end = raw.find("\n---", 4)
            if end != -1:
                return yaml.safe_load(raw[4:end]) or {}, raw[end + 4 :].lstrip("\n")
        return {}, raw

    def search(self, query: str, limit: int = 5) -> list[SearchResult]:
        k1, b = 1.5, 0.75
        terms = _tokens(query)
        scored: list[tuple[float, _Doc]] = []
        for doc in self.docs:
            score = 0.0
            for term in terms:
                freq = doc.tf.get(term, 0)
                if freq:
                    norm = freq + k1 * (1 - b + b * doc.length / self._avg_len)
                    score += self._idf.get(term, 0.0) * freq * (k1 + 1) / norm
            if score > 0:
                scored.append((score, doc))
        scored.sort(key=lambda pair: (-pair[0], pair[1].url))
        return [SearchResult(d.title, d.url, self._snippet(d, terms)) for _, d in scored[:limit]]

    @staticmethod
    def _snippet(doc: _Doc, terms: list[str]) -> str:
        sentences = re.split(r"(?<=[.!?])\s+", doc.body.replace("\n", " "))
        best = max(sentences, key=lambda s: sum(t in s.lower() for t in terms), default="")
        return best[:240]

    # PageFetcher
    def fetch(self, url: str) -> FetchedPage:
        doc = self._by_url.get(url)
        if doc is None:
            raise ToolError(f"HTTP 404 fetching {url}")
        return FetchedPage(doc.url, doc.title, doc.body)
