"""Saving an interview: the transcript (and its AI summary) as a Markdown file.

Pure functions: no Qt, no network. Nothing is saved unless the user chooses to.
"""

from __future__ import annotations

import os
import re
import tempfile
from datetime import datetime
from pathlib import Path

from ..llm.context import merge_turns
from .transcript import Segment

SPEAKER_NAMES = {"loopback": "Interviewer", "mic": "You"}


def default_filename(started: datetime) -> str:
    return f"Interview {started:%Y-%m-%d %H%M}.md"


def clean_name(name: str) -> str:
    """Remove characters Windows doesn't allow in file names (may return "")."""
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "", name).strip().rstrip(".").strip()


def safe_filename(name: str) -> str:
    return clean_name(name) or "Interview.md"


def time_span(segments: list[Segment]) -> tuple[datetime, datetime]:
    return segments[0].started_at, segments[-1].started_at


def describe_span(started: datetime, ended: datetime) -> str:
    """'10 Dec 2026, 09:30–10:12 (42 min)'."""
    minutes = max(1, round((ended - started).total_seconds() / 60))
    day = f"{started.day} {started:%b %Y}"
    return f"{day}, {started:%H:%M}–{ended:%H:%M} ({minutes} min)"


def render_markdown(segments: list[Segment], summary: str | None,
                    summary_error: str | None = None) -> str:
    """The saved file: title, summary (or why there is none), then the full transcript."""
    started, ended = time_span(segments)
    parts = [f"# Interview — {describe_span(started, ended)}", ""]
    if summary and summary.strip():
        parts += [summary.strip(), ""]
    else:
        reason = summary_error or "not requested"
        parts += [f"_Summary unavailable: {reason}_", ""]
    parts += ["## Transcript", ""]
    for turn in merge_turns(segments):
        name = SPEAKER_NAMES.get(turn.source, turn.source)
        parts += [f"**{turn.started_at:%H:%M:%S} {name}:** {turn.text}", ""]
    return "\n".join(parts).rstrip() + "\n"


def write_text_atomic(path: Path, text: str) -> None:
    """Write via a temp file in the same folder, so a failure never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".interview-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
