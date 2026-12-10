"""TranscriptionService: audio frames in, transcript lines out.

    AudioCapture consumer (audio-<source> thread)
        -> per-source Endpointer (Silero VAD)  -> Utterance
        -> Transcriber (asr-worker thread, one Whisper model)  -> Transcript
        -> Qt signal ``transcript`` (delivered on the GUI thread)

Pause drops frames before the VAD; streams stay open so resuming is instant.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

from ..audio.vad import EndpointConfig, Endpointer, SileroVad
from ..config.settings import AsrSettings
from .model_manager import ModelManager, ModelStatus
from .transcriber import Transcriber, Transcript

log = logging.getLogger(__name__)

GAP_FLUSH_S = 0.5  # audio arriving this much later than expected = stream restarted


@dataclass(frozen=True)
class TranscriptionStatus:
    model: ModelStatus
    worker_alive: bool
    heartbeat_age: float
    backlog: int
    paused: bool


class TranscriptionService(QObject):
    transcript = Signal(object)  # Transcript
    status_changed = Signal()

    def __init__(self, settings: AsrSettings, models_dir: Path,
                 manager: ModelManager | None = None,
                 vad_factory: Callable[[], Callable[[np.ndarray], float]] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._settings = replace(settings)
        self.models = manager or ModelManager(models_dir)
        self.models.status_changed.connect(self.status_changed)
        self._vad_factory = vad_factory or SileroVad
        self._worker = Transcriber(lambda: self.models.model, self.transcript.emit,
                                   settings.beam_size)
        self._paused = False
        self._started = False
        self._epoch = 0  # bumped to make every source rebuild/reset its endpointer
        self._endpointers: dict[str, tuple[int, Endpointer]] = {}
        self._last_t: dict[str, float] = {}
        self._lock = threading.Lock()

    # --- lifecycle --------------------------------------------------------------------------
    def start(self) -> None:
        self._started = True
        self._worker.start()
        self.models.load(self._settings.model, self._settings.cpu_threads)

    def stop(self) -> None:
        self._started = False
        self._worker.stop()
        self.models.stop()

    def ensure_running(self) -> bool:
        """Restart the ASR worker if its thread died. Returns True if it was restarted."""
        if self._started and not self._worker.thread_running:
            log.error("asr: worker thread died; restarting it")
            self._worker.start()
            return True
        return False

    def apply_settings(self, settings: AsrSettings) -> None:
        old, self._settings = self._settings, replace(settings)
        self._worker.beam_size = settings.beam_size
        if (settings.endpoint_silence_ms, settings.max_utterance_s) != (
                old.endpoint_silence_ms, old.max_utterance_s):
            self._bump_epoch()
        if self._started:  # before start() the new choice is simply used by start()
            self.models.load(settings.model, settings.cpu_threads)

    def set_paused(self, paused: bool) -> None:
        if paused == self._paused:
            return
        self._paused = paused
        self._bump_epoch()  # discard half-heard speech on pause; start clean on resume
        if paused:
            self._worker.clear_backlog()
        self.status_changed.emit()

    def status(self) -> TranscriptionStatus:
        return TranscriptionStatus(self.models.status(), self._worker.alive(),
                                   self._worker.heartbeat_age(), self._worker.backlog,
                                   self._paused)

    # --- audio consumer (audio-<source> threads) --------------------------------------------
    def consume(self, source: str, pcm: np.ndarray, t: float) -> None:
        if self._paused:
            return
        ep = self._endpointer(source)
        last = self._last_t.get(source)
        self._last_t[source] = t
        expected = len(pcm) / 16000
        if last is not None and t - last > expected + GAP_FLUSH_S:
            utt = ep.flush(last)  # the stream restarted: finish what was heard before the gap
            if utt is not None:
                self._worker.submit(utt)
        for utt in ep.feed(pcm, t):
            self._worker.submit(utt)

    def _endpointer(self, source: str) -> Endpointer:
        with self._lock:
            epoch = self._epoch
            current = self._endpointers.get(source)
        if current is not None and current[0] == epoch:
            return current[1]
        s = self._settings
        cfg = EndpointConfig(end_silence_ms=s.endpoint_silence_ms,
                             max_utterance_s=s.max_utterance_s)
        if current is not None and current[1].config == cfg:
            ep = current[1]
            ep.reset()
        else:
            ep = Endpointer(source, self._vad_factory(), cfg)
        with self._lock:
            self._endpointers[source] = (epoch, ep)
        self._last_t.pop(source, None)
        return ep

    def _bump_epoch(self) -> None:
        with self._lock:
            self._epoch += 1


__all__ = ["TranscriptionService", "TranscriptionStatus", "Transcript"]
