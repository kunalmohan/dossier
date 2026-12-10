"""Structured run traces.

Every decision the harness makes is an event: each model call (with tokens, cost and
latency), each tool call and result, budget warnings, loop detection and the final
outcome. Events are kept in memory and, when a directory is given, appended to
``trace.jsonl`` as they happen, so a crashed run still leaves a readable trail.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


@dataclass
class Event:
    seq: int
    t: float  # seconds since the run started
    type: str
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {"seq": self.seq, "t": round(self.t, 4), "type": self.type, **self.data},
            default=str,
        )


class Tracer:
    def __init__(
        self,
        path: Path | None = None,
        clock: Callable[[], float] = time.monotonic,
        listeners: list[Callable[[Event], None]] | None = None,
    ) -> None:
        self._clock = clock
        self._start = clock()
        self.events: list[Event] = []
        self._listeners = listeners or []
        self._lock = threading.Lock()  # tools run in parallel threads and all emit
        self._file = None
        self.started_at = datetime.now(UTC).replace(tzinfo=None).isoformat(timespec="seconds")
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            self._file = path.open("a", encoding="utf-8")

    def emit(self, type_: str, **data: Any) -> Event:
        with self._lock:
            event = Event(len(self.events) + 1, self._clock() - self._start, type_, data)
            self.events.append(event)
            if self._file is not None:
                self._file.write(event.to_json() + "\n")
                self._file.flush()
            for listener in self._listeners:
                listener(event)
        return event

    def of_type(self, type_: str) -> list[Event]:
        return [e for e in self.events if e.type == type_]

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


def load_trace(path: Path) -> list[dict[str, Any]]:
    """Read a ``trace.jsonl`` back into plain dicts, skipping a torn final line."""
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return events
