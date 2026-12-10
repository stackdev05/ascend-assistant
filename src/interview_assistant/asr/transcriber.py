"""ASR worker: one thread, one model, utterances from both sources in arrival order.

If transcription falls behind (more than MERGE_BACKLOG utterances waiting), consecutive
utterances from the same source are merged so the backlog drains with fewer model calls.
Nothing is dropped silently: past MAX_BACKLOG the oldest utterance is dropped with a warning.
Audio is released as soon as it is transcribed; it is never written anywhere.
"""

from __future__ import annotations

import collections
import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from ..audio.dsp import TARGET_RATE
from ..audio.vad import Utterance
from . import filters

log = logging.getLogger(__name__)

MERGE_BACKLOG = 3
MAX_BACKLOG = 40
MAX_MERGED_S = 28.0  # stay inside Whisper's 30 s window
MERGE_GAP = np.zeros(int(0.2 * TARGET_RATE), dtype=np.float32)
STUCK_AFTER_S = 60.0  # one model call taking longer than this = worker considered hung


@dataclass(frozen=True)
class Transcript:
    source: str
    text: str
    started_at: datetime  # wall-clock time the speech started
    audio_s: float
    asr_s: float  # inference time
    latency_s: float  # end of speech -> text ready
    t_start: float = 0.0  # speech start / end, monotonic seconds (for echo matching)
    t_end: float = 0.0


class Transcriber:
    def __init__(self, get_model: Callable[[], object | None],
                 on_result: Callable[[Transcript], None], beam_size: int = 1) -> None:
        self._get_model = get_model
        self._on_result = on_result
        self.beam_size = beam_size
        self._q: collections.deque[Utterance] = collections.deque()
        self._cv = threading.Condition()
        self._stop = False
        self._thread: threading.Thread | None = None
        self._current: list[Utterance] = []  # taken from the queue, not yet transcribed
        self._dupes = filters.DuplicateFilter()
        self._beat = time.monotonic()
        self._busy_since: float | None = None
        self.dropped = 0

    # --- public ---------------------------------------------------------------------------
    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop = False
        self._thread = threading.Thread(target=self._run, name="asr-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._q.clear()
            self._cv.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=3.0)

    def submit(self, utt: Utterance) -> None:
        with self._cv:
            self._q.append(utt)
            if len(self._q) > MAX_BACKLOG:
                self._q.popleft()
                self.dropped += 1
                log.warning("asr: backlog over %d; dropped the oldest utterance", MAX_BACKLOG)
            self._cv.notify()

    def clear_backlog(self) -> None:
        with self._cv:
            self._q.clear()
        self._dupes.reset()

    def pending(self, source: str) -> list[tuple[float, float]]:
        """(start, end) of this source's utterances queued or being transcribed."""
        with self._cv:
            return [(u.t_start, u.t_end) for u in (*self._current, *self._q)
                    if u.source == source]

    @property
    def backlog(self) -> int:
        with self._cv:
            return len(self._q)

    @property
    def thread_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def alive(self) -> bool:
        """Thread running, and not stuck inside one model call."""
        if self._thread is None or not self._thread.is_alive():
            return False
        busy = self._busy_since
        return busy is None or time.monotonic() - busy < STUCK_AFTER_S

    def heartbeat_age(self) -> float:
        return 0.0 if self._busy_since is not None else time.monotonic() - self._beat

    # --- worker ---------------------------------------------------------------------------
    def _run(self) -> None:
        while True:
            with self._cv:
                self._beat = time.monotonic()
                if self._stop:
                    return
                model = self._get_model()
                if not self._q or model is None:
                    self._cv.wait(0.5)
                    continue
                batch = self._take()
                self._current = list(batch)
            self._busy_since = time.monotonic()
            try:
                for utt in batch:
                    result = self._transcribe(model, utt)
                    with self._cv:
                        self._current.remove(utt)
                    if result is not None:
                        self._on_result(result)
            except Exception:  # noqa: BLE001 - keep the worker alive
                log.exception("asr: transcription failed")
            finally:
                with self._cv:
                    self._current.clear()
                self._busy_since = None

    def _take(self) -> list[Utterance]:
        """Pop the next utterance, or all of them merged per source when behind."""
        if len(self._q) <= MERGE_BACKLOG:
            return [self._q.popleft()]
        items = list(self._q)
        self._q.clear()
        merged: list[Utterance] = []
        for u in items:
            last = merged[-1] if merged else None
            if (last is not None and last.source == u.source
                    and last.duration + u.duration < MAX_MERGED_S):
                merged[-1] = Utterance(u.source, np.concatenate([last.pcm, MERGE_GAP, u.pcm]),
                                       last.t_start, u.t_end, u.t_detected, u.forced)
            else:
                merged.append(u)
        log.info("asr: behind by %d utterances; merged into %d", len(items), len(merged))
        return merged

    def _transcribe(self, model, utt: Utterance) -> Transcript | None:
        t0 = time.monotonic()
        segments, _info = model.transcribe(
            utt.pcm, language="en", beam_size=self.beam_size, vad_filter=False,
            condition_on_previous_text=False, without_timestamps=True)
        parts = []
        for seg in segments:
            if filters.is_low_confidence(seg.no_speech_prob, seg.avg_logprob):
                continue
            parts.append(seg.text)
        t1 = time.monotonic()
        text = filters.clean_text(" ".join(parts))
        reason = ""
        if filters.is_hallucination(text, utt.duration):
            reason = "noise"
        elif filters.is_repetition_loop(text):
            reason = "repetition"
        elif self._dupes.is_duplicate(utt.source, text, utt.t_end):
            reason = "duplicate"
        # Timings only; transcript text never goes to the log.
        log.debug("asr: %s %.1fs audio -> %.2fs inference, %.2fs after speech end%s",
                  utt.source, utt.duration, t1 - t0, t1 - utt.t_detected,
                  f" (dropped: {reason})" if reason else "")
        if reason:
            return None
        started = datetime.now() - timedelta(seconds=max(0.0, time.monotonic() - utt.t_start))
        return Transcript(utt.source, text, started, utt.duration, t1 - t0,
                          t1 - utt.t_detected, utt.t_start, utt.t_end)
