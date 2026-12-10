"""Transcript quality filters: Whisper hallucinations and repeated lines.

Echo suppression (mic picking up the interviewer through the speakers) is added in the
robustness phase; it needs both sources' timing and lives with the transcript store.
"""

from __future__ import annotations

import re

# Whisper's well-known outputs for noise / silence / music (compared after normalize()).
HALLUCINATIONS = frozenset({
    "you", "thank you", "thanks", "thank you very much", "thanks for watching",
    "thank you for watching", "thank you so much for watching", "please subscribe",
    "like and subscribe", "bye", "bye bye", "so", "okay", "oh", "uh", "um", "hmm",
    "subtitles by the amara org community", "transcribed by", "the end",
})
SHORT_UTTERANCE_S = 2.0  # hallucination phrases are only suspicious in short clips

NO_SPEECH_PROB = 0.6
LOW_LOGPROB = -1.0

_ANNOTATION = re.compile(r"\[[^\]]*\]|\([^)]*\)|♪+|\*[^*]*\*")
_SPACES = re.compile(r"\s+")


def normalize(text: str) -> str:
    """Lowercase letters/digits only, single-spaced: for comparisons, not display."""
    return " ".join(re.sub(r"[^a-z0-9' ]+", " ", text.lower()).split())


def clean_text(text: str) -> str:
    """Remove sound annotations like [Music] / (laughs) / ♪ and tidy whitespace."""
    return _SPACES.sub(" ", _ANNOTATION.sub(" ", text)).strip()


def is_low_confidence(no_speech_prob: float, avg_logprob: float) -> bool:
    return no_speech_prob > NO_SPEECH_PROB and avg_logprob < LOW_LOGPROB


def is_hallucination(text: str, duration_s: float) -> bool:
    norm = normalize(text)
    if not norm:
        return True  # punctuation only ("...", "-")
    return duration_s < SHORT_UTTERANCE_S and norm in HALLUCINATIONS


def is_repetition_loop(text: str) -> bool:
    """Whisper sometimes repeats one phrase many times on noise: 'I'm sorry. I'm sorry. ...'"""
    words = normalize(text).split()
    if len(words) < 12:
        return False
    for n in range(1, 5):
        grams = [" ".join(words[i:i + n]) for i in range(0, len(words) - n + 1, n)]
        if grams and grams.count(max(set(grams), key=grams.count)) / len(grams) > 0.7:
            return True
    return False


class DuplicateFilter:
    """Drops a line identical to the previous line of the same source within window_s."""

    def __init__(self, window_s: float = 5.0) -> None:
        self.window_s = window_s
        self._last: dict[str, tuple[str, float]] = {}

    def is_duplicate(self, source: str, text: str, t: float) -> bool:
        norm = normalize(text)
        prev = self._last.get(source)
        self._last[source] = (norm, t)
        return prev is not None and prev[0] == norm and t - prev[1] <= self.window_s

    def reset(self) -> None:
        self._last.clear()
