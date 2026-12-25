"""The AI summary written at the top of a saved interview."""

from __future__ import annotations

from ..core.transcript import Segment
from .context import format_transcript
from .worker import AnswerRequest

SUMMARY_MAX_CHARS = 120_000  # ~30k tokens; the oldest lines are dropped beyond this
SUMMARY_MAX_TOKENS = 1200
SUMMARY_TEMPERATURE = 0.3

SUMMARY_PROMPT = """\
You summarize a job interview from its transcript, for the candidate ("You") to review \
afterwards. Lines labelled "Interviewer" are the interviewer; lines labelled "You" are the \
candidate. The transcript comes from speech recognition, so expect small errors.

Write Markdown with exactly these three sections and nothing else:

## Overview
Two or three sentences: the role or topics discussed and how the conversation went.

## Feedback
**What went well**
- bullet points

**To improve**
- bullet points: specific, actionable advice for the next interview

## Follow-ups
- promises made, next steps, questions to research or things to send afterwards
- or "None mentioned."

Use only what is in the transcript. Do not invent names, numbers or outcomes. Be concise.\
"""


def summary_messages(segments: list[Segment]) -> list[dict]:
    transcript = format_transcript(segments, SUMMARY_MAX_CHARS)
    return [{"role": "system", "content": SUMMARY_PROMPT},
            {"role": "user", "content": f"Interview transcript (oldest first):\n\n{transcript}"}]


def summary_request(segments: list[Segment], model: str) -> AnswerRequest:
    """Thinking off and a low temperature: a factual, quick summary."""
    return AnswerRequest(summary_messages(segments), model, SUMMARY_MAX_TOKENS,
                         SUMMARY_TEMPERATURE, thinking=False)
