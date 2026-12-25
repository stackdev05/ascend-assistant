"""Builds the chat messages for a suggestion: the fixed system prompt, then the user message.

The user message holds the texts that are switched on in the current saved prompt (job
description, résumé, proposal), then the live transcript, then INSTRUCTIONS. The transcript comes
after the others, so that DeepSeek's automatic prefix cache can reuse everything before it.

The transcript window is the last ``minutes`` minutes, capped at ``max_chars`` (oldest lines
dropped first); consecutive lines of one speaker are merged to save tokens.
"""

from __future__ import annotations

from datetime import datetime, timedelta

from ..config.defaults import SYSTEM_PROMPT
from ..core.transcript import Segment

SPEAKERS = {"loopback": "Interviewer", "mic": "You"}
AVOID_CHARS = 2000

# Saved prompt field -> the tag around it in the user message, in this order.
TAGS = {"job_description": "job_description", "resume": "resume", "proposal": "my_proposal"}
INSTRUCTIONS = """\
The transcript is ordered from oldest to newest.

Suggest what I should say next. Focus on the interviewer's latest unanswered question and use \
relevant conversation history and candidate information to personalize the answer.

Return only the spoken answer."""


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


def user_message(prompt: dict, transcript: str) -> str:
    parts = [(tag, prompt[key].strip()) for key, tag in TAGS.items() if prompt[f"use_{key}"]]
    parts = [(tag, text) for tag, text in parts if text] + [("live_transcript", transcript)]
    blocks = [f"<{tag}>\n{text}\n</{tag}>" for tag, text in parts]
    return "\n\n".join([*blocks, INSTRUCTIONS])


def build_messages(prompt: dict, segments: list[Segment], *, minutes: float,
                   max_chars: int, avoid: str = "", now: datetime | None = None) -> list[dict]:
    cutoff = (now or datetime.now()) - timedelta(minutes=minutes)
    recent = [s for s in segments if s.started_at >= cutoff]
    transcript = format_transcript(recent, max_chars) or "(nothing transcribed yet)"
    user = user_message(prompt, transcript)
    if avoid.strip():
        user += ("\n\nGive a different answer from this earlier suggestion:\n"
                 + avoid.strip()[:AVOID_CHARS])
    return [{"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user}]
