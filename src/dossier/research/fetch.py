"""Fetching a web page and turning it into clean text for the model.

An agent that follows model-chosen URLs is a classic SSRF vector, so the fetcher refuses
anything that does not resolve to a public address (loopback, private ranges, link-local
and cloud metadata addresses), and re-checks every redirect hop. It also honours
``robots.txt``, caps response size, and only accepts text-like content types.

Limit worth knowing: the address check and the connection are two lookups, so a hostile
DNS server could answer differently the second time (DNS rebinding). Closing that gap
needs a pinned-IP transport; for a research tool reading public pages the check below is
the pragmatic line, and ``allow_private`` exists only for tests and local corpora.
"""

from __future__ import annotations

import ipaddress
import re
import socket
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import urljoin, urlparse
from urllib.robotparser import RobotFileParser

import httpx
from selectolax.lexbor import LexborHTMLParser

from dossier.tools.registry import ToolError, TransientToolError

USER_AGENT = "dossier-research-agent/0.1 (+https://github.com/; polite research bot)"
TEXT_TYPES = (
    "text/html",
    "application/xhtml+xml",
    "text/plain",
    "application/json",
    "text/markdown",
)
MAX_REDIRECTS = 5

_NOISE = "script, style, noscript, template, svg, nav, header, footer, aside, form, iframe"
_MAIN = ("main", "article", "#mw-content-text", "#content", "[role=main]")
_BLANKS = re.compile(r"\n{3,}")


@dataclass
class FetchedPage:
    url: str
    title: str
    text: str


class PageFetcher(Protocol):
    def fetch(self, url: str) -> FetchedPage: ...


def extract_text(html: str) -> tuple[str, str]:
    """Return ``(title, text)`` with navigation, scripts and boilerplate removed."""
    tree = LexborHTMLParser(html)
    title_node = tree.css_first("title")
    title = title_node.text(strip=True) if title_node else ""
    for node in tree.css(_NOISE):
        node.decompose()
    root = next((n for sel in _MAIN if (n := tree.css_first(sel)) is not None), None)
    root = root or tree.body or tree.root
    if root is None:
        return title, ""
    text = root.text(separator="\n", strip=True)
    return title, _BLANKS.sub("\n\n", text).strip()


def _resolve(host: str) -> list[str]:
    try:
        return sorted({info[4][0] for info in socket.getaddrinfo(host, None)})
    except socket.gaierror as exc:
        raise ToolError(f"could not resolve host {host!r}") from exc


class HttpPageFetcher:
    def __init__(
        self,
        *,
        allow_private: bool = False,
        respect_robots: bool = True,
        max_bytes: int = 2_000_000,
        timeout: float = 20.0,
        resolver: Callable[[str], list[str]] = _resolve,
        client: httpx.Client | None = None,
    ) -> None:
        self.allow_private = allow_private
        self.respect_robots = respect_robots
        self.max_bytes = max_bytes
        self._resolver = resolver
        self._client = client or httpx.Client(
            timeout=timeout, headers={"User-Agent": USER_AGENT}, follow_redirects=False
        )
        self._robots: dict[str, RobotFileParser | None] = {}

    # ------------------------------------------------------------------ checks

    def _check_url(self, url: str) -> None:
        parts = urlparse(url)
        if parts.scheme not in ("http", "https"):
            raise ToolError(f"only http(s) URLs can be fetched, got {parts.scheme or 'none'!r}")
        if not parts.hostname:
            raise ToolError("URL has no host")
        if self.allow_private:
            return
        for address in self._resolver(parts.hostname):
            if not ipaddress.ip_address(address).is_global:
                raise ToolError(f"refusing to fetch non-public address ({parts.hostname})")

    def _robots_allows(self, url: str) -> bool:
        if not self.respect_robots:
            return True
        parts = urlparse(url)
        origin = f"{parts.scheme}://{parts.netloc}"
        if origin not in self._robots:
            parser = RobotFileParser()
            try:
                response = self._client.get(f"{origin}/robots.txt")
                if response.status_code == 200:
                    parser.parse(response.text.splitlines())
                    self._robots[origin] = parser
                else:  # no robots.txt, or not readable: nothing forbids us
                    self._robots[origin] = None
            except httpx.HTTPError:
                self._robots[origin] = None
        parser = self._robots[origin]
        return True if parser is None else parser.can_fetch(USER_AGENT, url)

    # ------------------------------------------------------------------- fetch

    def fetch(self, url: str) -> FetchedPage:
        current = url
        for _hop in range(MAX_REDIRECTS + 1):
            self._check_url(current)
            if not self._robots_allows(current):
                raise ToolError(f"robots.txt disallows fetching {current}")
            try:
                with self._client.stream("GET", current) as response:
                    if response.status_code in (301, 302, 303, 307, 308):
                        location = response.headers.get("location")
                        if not location:
                            raise ToolError("redirect without a Location header")
                        current = urljoin(current, location)
                        continue
                    return self._read(url, current, response)
            except httpx.TimeoutException as exc:
                raise TransientToolError(f"timed out fetching {current}") from exc
            except httpx.HTTPError as exc:
                raise TransientToolError(f"network error fetching {current}: {exc}") from exc
        raise ToolError(f"too many redirects (more than {MAX_REDIRECTS})")

    def _read(self, requested: str, final_url: str, response: httpx.Response) -> FetchedPage:
        status = response.status_code
        if status == 429 or status >= 500:
            raise TransientToolError(f"HTTP {status} from {final_url}")
        if status in (401, 403):
            raise ToolError(f"HTTP {status}: access to {final_url} is not permitted")
        if status >= 400:
            raise ToolError(f"HTTP {status} fetching {final_url}")

        content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
        if content_type and not content_type.startswith(TEXT_TYPES):
            raise ToolError(f"unsupported content type {content_type!r} (text pages only)")

        body = bytearray()
        for chunk in response.iter_bytes():
            body.extend(chunk)
            if len(body) > self.max_bytes:
                raise ToolError(f"page larger than {self.max_bytes // 1000} KB; not fetched")
        charset = response.charset_encoding or "utf-8"
        html = body.decode(charset, errors="replace")

        if content_type in ("text/plain", "application/json", "text/markdown"):
            return FetchedPage(final_url, final_url, html.strip())
        title, text = extract_text(html)
        if not text:
            raise ToolError(f"no readable text at {final_url} (it may need JavaScript)")
        return FetchedPage(final_url, title or final_url, text)
