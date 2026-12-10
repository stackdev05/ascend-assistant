"""Builds the chat messages for a suggestion from the system prompt and the live transcript.

Layout keeps a stable prefix (system prompt first) so DeepSeek's automatic prefix cache can
reuse it. The transcript window is the last ``minutes`` minutes, capped at ``max_chars``
(oldest lines dropped first); consecutive lines of one speaker are merged to save tokens.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..core.transcript import Segment

SPEAKERS = {"loopback": "Interviewer", "mic": "You"}
INSTRUCTION = ("Suggest what I should say next: answer the interviewer's most recent "
               "question.")
AVOID_CHARS = 2000


def merge_turns(segments: list[Segment]) -> list[Segment]:
    turns: list[Segment] = []
    for s in segments:
        if turns and turns[-1].source == s.source:
            last = turns[-1]
            turns[-1] = Segment(last.source, last.started_at, f"{last.text} {s.text}")
        else:
            turns.append(s)
    return turns


def format_transcript(segments: list[Segment], max_chars: int) -> str:
    lines = [f"[{s.started_at:%H:%M:%S}] {SPEAKERS.get(s.source, s.source)}: {s.text}"
             for s in merge_turns(segments)]
    kept: list[str] = []
    total = 0
    for line in reversed(lines):  # newest first: the latest question matters most
        if total + len(line) + 1 > max_chars:
            if not kept:  # a single huge turn: keep its end
                kept.append("…" + line[-(max_chars - 1):])
            break
        kept.append(line)
        total += len(line) + 1
    return "\n".join(reversed(kept))


def build_messages(system_prompt: str, segments: list[Segment], *, minutes: float,
                   max_chars: int, avoid: str = "", now: datetime | None = None) -> list[dict]:
    cutoff = (now or datetime.now()) - timedelta(minutes=minutes)
    recent = [s for s in segments if s.started_at >= cutoff]
    transcript = format_transcript(recent, max_chars) or "(nothing transcribed yet)"
    user = f"Live interview transcript (oldest first):\n\n{transcript}\n\n{INSTRUCTION}"
    if avoid.strip():
        user += ("\n\nGive a different answer from this earlier suggestion:\n"
                 + avoid.strip()[:AVOID_CHARS])
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": user}]
