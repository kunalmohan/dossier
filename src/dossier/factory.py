"""Build the pieces a run needs from simple names (used by the CLI and the evals)."""

from __future__ import annotations

import os
from pathlib import Path

import typer

import dossier
from dossier.llm.anthropic_client import DEFAULT_MODEL, AnthropicModel
from dossier.llm.base import LLMClient
from dossier.llm.baseline import ExtractiveBaseline
from dossier.research.fetch import HttpPageFetcher, PageFetcher
from dossier.research.search import BraveSearch, LocalCorpus, SearchBackend, WikipediaSearch

DATA_DIR = Path(dossier.__file__).parent / "data"
BUNDLED_CORPUS = DATA_DIR / "space_corpus"
BUNDLED_SUITE = DATA_DIR / "space_evals.yaml"

BACKENDS = ("wikipedia", "brave", "corpus")
AGENTS = ("claude", "baseline")


def build_search(backend: str, corpus_dir: Path | None) -> tuple[SearchBackend, PageFetcher]:
    if backend == "corpus":
        corpus = LocalCorpus(corpus_dir or BUNDLED_CORPUS)
        return corpus, corpus
    if backend == "wikipedia":
        return WikipediaSearch(), HttpPageFetcher()
    if backend == "brave":
        key = os.environ.get("BRAVE_API_KEY", "")
        if not key:
            raise typer.BadParameter("set BRAVE_API_KEY to use the brave backend")
        return BraveSearch(key), HttpPageFetcher()
    raise typer.BadParameter(f"unknown backend {backend!r}; choose from {', '.join(BACKENDS)}")


def build_llm(agent: str, model: str = DEFAULT_MODEL, effort: str = "high") -> LLMClient:
    if agent == "baseline":
        return ExtractiveBaseline()
    if agent == "claude":
        return AnthropicModel(model, effort=effort)
    raise typer.BadParameter(f"unknown agent {agent!r}; choose from {', '.join(AGENTS)}")
