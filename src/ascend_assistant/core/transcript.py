"""In-memory transcript: the single source of truth for the view and the LLM context.

Nothing here is ever written to disk. Thread-safe: the GUI thread appends, the LLM worker
(phase 5) reads snapshots.
"""

from __future__ import annotations

import bisect
import threading
from dataclasses import dataclass
from datetime import datetime, timedelta

MAX_SEGMENTS = 5000


@dataclass(frozen=True)
class Segment:
    source: str  # "mic" (You) or "loopback" (Interviewer)
    started_at: datetime
    text: str


class TranscriptStore:
    def __init__(self, max_segments: int = MAX_SEGMENTS) -> None:
        self._segments: list[Segment] = []
        self._max = max_segments
        self._lock = threading.Lock()

    def add(self, segment: Segment) -> None:
        """Kept in speech order: a mic line held back by the echo check can arrive after a
        later call-audio line."""
        with self._lock:
            if self._segments and segment.started_at < self._segments[-1].started_at:
                bisect.insort(self._segments, segment, key=lambda s: s.started_at)
            else:
                self._segments.append(segment)
            if len(self._segments) > self._max:
                del self._segments[: len(self._segments) - self._max]

    def clear(self) -> None:
        with self._lock:
            self._segments.clear()

    def snapshot(self) -> list[Segment]:
        with self._lock:
            return list(self._segments)

    def recent(self, minutes: float, now: datetime | None = None) -> list[Segment]:
        cutoff = (now or datetime.now()) - timedelta(minutes=minutes)
        with self._lock:
            return [s for s in self._segments if s.started_at >= cutoff]

    def __len__(self) -> int:
        with self._lock:
            return len(self._segments)
