"""Transcript quality filters: Whisper hallucinations, repeated lines, and echo.

Echo: without headphones the microphone also hears the interviewer through the speakers, so
the same words arrive twice: cleanly from the call audio (loopback) and again, fainter, from
the mic. The loopback copy is trusted; a mic line that overlaps loopback speech in time and
mostly repeats its words is dropped.
"""

from __future__ import annotations

import collections
import difflib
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


class EchoFilter:
    """Recognises mic lines that are the interviewer's voice picked up from the speakers.

    References are recent loopback lines with their speech times (monotonic seconds). A mic
    line is an echo when the loopback text spoken around the same time (+-window_s) contains
    most of its words in order: at least `ratio` of them, or all of them for 1-3 word lines.
    The mic copy is often partial or slightly misheard, hence containment, not equality.
    """

    def __init__(self, window_s: float = 1.5, ratio: float = 0.6, keep_s: float = 60.0) -> None:
        self.window_s = window_s
        self.ratio = ratio
        self.keep_s = keep_s
        self._refs: collections.deque[tuple[float, float, list[str]]] = collections.deque()

    def add_reference(self, text: str, t_start: float, t_end: float) -> None:
        words = normalize(text).split()
        if words:
            self._refs.append((t_start, t_end, words))
        while self._refs and t_end - self._refs[0][1] > self.keep_s:
            self._refs.popleft()

    def overlapping(self, t_start: float, t_end: float) -> list[str]:
        """Loopback words spoken within the window around [t_start, t_end], in order."""
        w = self.window_s
        words: list[str] = []
        for rs, re_, ref in sorted(self._refs):
            if rs <= t_end + w and re_ >= t_start - w:
                words.extend(ref)
        return words

    def is_echo(self, text: str, t_start: float, t_end: float) -> bool:
        words = normalize(text).split()
        if not words:
            return False
        ref = self.overlapping(t_start, t_end)
        if not ref:
            return False
        sm = difflib.SequenceMatcher(None, words, ref, autojunk=False)
        matched = sum(b.size for b in sm.get_matching_blocks())
        need = len(words) if len(words) <= 3 else self.ratio * len(words)
        return matched >= need

    def reset(self) -> None:
        self._refs.clear()
