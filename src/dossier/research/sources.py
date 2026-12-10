"""Sources the agent has actually read, and the check that its citations are real.

Hallucinated citations are the classic failure of research agents. The defence here is
mechanical: a page only becomes citable once the fetch tool has returned it (it gets an
id like ``S3``), and a finding is only *verified* if the quote it gives appears verbatim
in that page's text. The model cannot cite what it never read, and cannot put words in a
source's mouth.
"""

from __future__ import annotations

import re
import threading
import unicodedata
from dataclasses import dataclass, field
from datetime import UTC, datetime

MIN_QUOTE_CHARS = 20
MAX_QUOTE_CHARS = 500


@dataclass
class Source:
    id: str
    url: str
    title: str
    text: str
    fetched_at: str = field(
        default_factory=lambda: datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds")
    )

    def public(self) -> dict[str, str]:
        return {"id": self.id, "url": self.url, "title": self.title, "fetched_at": self.fetched_at}


class SourceRegistry:
    def __init__(self) -> None:
        self._by_id: dict[str, Source] = {}
        self._by_url: dict[str, str] = {}
        self._lock = threading.Lock()

    def add(self, url: str, title: str, text: str) -> Source:
        """Register a fetched page. Fetching the same URL again reuses its id."""
        with self._lock:
            existing = self._by_url.get(url)
            if existing:
                return self._by_id[existing]
            source = Source(f"S{len(self._by_id) + 1}", url, title, text)
            self._by_id[source.id] = source
            self._by_url[url] = source.id
            return source

    def get(self, source_id: str) -> Source | None:
        return self._by_id.get(source_id.strip().upper())

    def all(self) -> list[Source]:
        return list(self._by_id.values())

    def __len__(self) -> int:
        return len(self._by_id)


_DASHES = re.compile(r"[‐-―−]")
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', " ": " "})
_SPACE = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Make quote matching tolerant of whitespace, case, smart quotes and dash styles."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES)
    text = _DASHES.sub("-", text)
    return _SPACE.sub(" ", text).strip().lower()


@dataclass(frozen=True)
class Verdict:
    ok: bool
    reason: str = ""


def verify_quote(registry: SourceRegistry, source_id: str, quote: str) -> Verdict:
    source = registry.get(source_id)
    if source is None:
        known = ", ".join(s.id for s in registry.all()) or "none yet"
        return Verdict(False, f"unknown source {source_id!r} (fetched so far: {known})")
    q = normalize(quote)
    if len(q) < MIN_QUOTE_CHARS:
        return Verdict(False, f"quote too short (minimum {MIN_QUOTE_CHARS} characters)")
    if len(q) > MAX_QUOTE_CHARS:
        return Verdict(False, f"quote too long (maximum {MAX_QUOTE_CHARS} characters)")
    if q not in normalize(source.text):
        return Verdict(False, f"quote not found verbatim in {source.id} ({source.url})")
    return Verdict(True)
