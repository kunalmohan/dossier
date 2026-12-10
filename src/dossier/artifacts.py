"""Holds full-size tool output that is too big to put in the model's context.

The model sees a short head plus an artifact id and can page through the rest with
the ``read_artifact`` tool. History therefore stays small without ever being edited.
"""

from __future__ import annotations

import threading
from pathlib import Path


class ArtifactStore:
    def __init__(self, directory: Path | None = None) -> None:
        self._items: dict[str, str] = {}
        self._dir = directory
        self._lock = threading.Lock()
        if directory is not None:
            directory.mkdir(parents=True, exist_ok=True)

    def put(self, text: str) -> str:
        with self._lock:
            artifact_id = f"art_{len(self._items) + 1}"
            self._items[artifact_id] = text
        if self._dir is not None:
            (self._dir / f"{artifact_id}.txt").write_text(text, encoding="utf-8")
        return artifact_id

    def get(self, artifact_id: str, offset: int = 0, limit: int = 4000) -> str | None:
        text = self._items.get(artifact_id)
        if text is None:
            return None
        return text[offset : offset + limit]

    def size(self, artifact_id: str) -> int | None:
        text = self._items.get(artifact_id)
        return None if text is None else len(text)

    def __len__(self) -> int:
        return len(self._items)
