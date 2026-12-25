"""TranscriptionService: audio frames in, transcript lines out.

    AudioCapture consumer (audio-<source> thread)
        -> per-source Endpointer (Silero VAD)  -> Utterance
        -> Transcriber (asr-worker thread; the current engine: the local Whisper model or
           Deepgram in the cloud)  -> Transcript
        -> echo gate (mic lines repeating the call audio are dropped)
        -> Qt signal ``transcript`` (delivered on the GUI thread)

Pause drops frames before the VAD; streams stay open so resuming is instant.

Echo gate: a mic line is held back while call audio spoken at the same time is still being
heard or transcribed (at most ECHO_HOLD_S), then compared with it. With headphones the call
audio is rarely busy while you talk, so mic lines are almost never delayed.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, QTimer, Signal

from ..audio.vad import EndpointConfig, Endpointer, SileroVad
from ..config import secrets
from ..config.defaults import ASR_ENGINE_DEEPGRAM
from ..config.settings import AsrSettings
from . import filters
from .deepgram import DeepgramClient, DeepgramEngine, missing_key_status
from .model_manager import ModelManager, ModelStatus
from .transcriber import Transcriber, Transcript

log = logging.getLogger(__name__)

GAP_FLUSH_S = 0.5  # audio arriving this much later than expected = stream restarted
ECHO_WINDOW_S = 1.5  # mic and call speech this close in time can be the same words
ECHO_HOLD_S = 5.0  # longest a mic line waits for the call audio's transcript
RELEASE_INTERVAL_MS = 250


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
    cloud_usage = Signal(str, float)  # Deepgram model, seconds of audio sent (worker thread)

    def __init__(self, settings: AsrSettings, models_dir: Path,
                 manager: ModelManager | None = None,
                 vad_factory: Callable[[], Callable[[np.ndarray], float]] | None = None,
                 deepgram_factory: Callable[[str, str], DeepgramClient] | None = None,
                 get_deepgram_key: Callable[[], str | None] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._settings = replace(settings)
        self.models = manager or ModelManager(models_dir)
        self.models.status_changed.connect(self.status_changed)
        self._vad_factory = vad_factory or SileroVad
        self._deepgram_factory = deepgram_factory or DeepgramClient
        self._get_deepgram_key = get_deepgram_key or secrets.get_deepgram_key
        self._cloud: DeepgramEngine | None = None
        self._cloud_spec: tuple[str, str] | None = None  # (key, model) _cloud was built for
        self._worker = Transcriber(self._current_model, self._on_result, settings.beam_size)
        self._echo = filters.EchoFilter(window_s=ECHO_WINDOW_S)
        self._held: list[tuple[Transcript, float]] = []  # (mic line, release deadline)
        self._held_lock = threading.Lock()
        self.echo_dropped = 0
        self._release_timer = QTimer(self)
        self._release_timer.setInterval(RELEASE_INTERVAL_MS)
        self._release_timer.timeout.connect(self._release_held)
        self._paused = False
        self._started = False
        self._epoch = 0  # bumped to make every source rebuild/reset its endpointer
        self._endpointers: dict[str, tuple[int, Endpointer]] = {}
        self._last_t: dict[str, float] = {}
        self._lock = threading.Lock()

    # --- lifecycle --------------------------------------------------------------------------
    def start(self) -> None:
        self._started = True
        self._release_timer.start()
        self._worker.start()
        self._sync_engine()

    def stop(self) -> None:
        self._started = False
        self._release_timer.stop()
        self._worker.stop()
        self.models.stop()
        self._close_cloud()

    @property
    def cloud(self) -> bool:
        return self._settings.engine == ASR_ENGINE_DEEPGRAM

    def deepgram_factory(self) -> Callable[[str, str], DeepgramClient]:
        """What builds Deepgram clients here (Settings uses it for the key test and balance)."""
        return self._deepgram_factory

    def _current_model(self):
        """The engine the worker transcribes with (None = not ready yet)."""
        return self._cloud if self.cloud else self.models.model

    def _sync_engine(self) -> None:
        """Prepare the current engine. The local model is loaded only when it is used; once
        loaded it stays, so switching back from Deepgram is instant."""
        s = self._settings
        if self.cloud:
            key = self._get_deepgram_key() or ""
            spec = (key, s.deepgram_model)
            if spec != self._cloud_spec:  # new key or model: a new client
                self._close_cloud()
                self._cloud_spec = spec
                if key:
                    self._cloud = DeepgramEngine(self._deepgram_factory(key, s.deepgram_model),
                                                 on_change=self.status_changed.emit,
                                                 on_usage=self.cloud_usage.emit)
                    self._cloud.verify_async()
            log.info("asr: engine Deepgram %s%s", s.deepgram_model, "" if key else " (no key)")
        else:
            self.models.load(s.model, s.cpu_threads)
        self.status_changed.emit()

    def _close_cloud(self) -> None:
        if self._cloud is not None:
            self._cloud.close()
        self._cloud, self._cloud_spec = None, None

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
            self._sync_engine()  # also picks up a new Deepgram key

    def set_paused(self, paused: bool) -> None:
        if paused == self._paused:
            return
        self._paused = paused
        self._bump_epoch()  # discard half-heard speech on pause; start clean on resume
        if paused:
            self._discard_pending()
        self.status_changed.emit()

    def reset_audio(self) -> None:
        """Forget half-heard speech and queued audio (e.g. after the PC slept)."""
        self._bump_epoch()
        self._discard_pending()

    def engine_status(self) -> ModelStatus:
        if not self.cloud:
            return self.models.status()
        cloud = self._cloud
        return cloud.status() if cloud is not None else missing_key_status(
            self._settings.deepgram_model)

    def status(self) -> TranscriptionStatus:
        return TranscriptionStatus(self.engine_status(), self._worker.alive(),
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

    def _discard_pending(self) -> None:
        self._worker.clear_backlog()
        with self._held_lock:
            self._held.clear()
        self._echo.reset()

    # --- results (asr-worker thread; release timer on the GUI thread) -----------------------
    def _on_result(self, t: Transcript) -> None:
        if t.source == "mic":
            with self._held_lock:
                self._held.append((t, time.monotonic() + ECHO_HOLD_S))
        else:
            self._echo.add_reference(t.text, t.t_start, t.t_end)
            self.transcript.emit(t)
        self._release_held()

    def _release_held(self) -> None:
        now = time.monotonic()
        ready: list[Transcript] = []
        with self._held_lock:
            if not self._held:
                return
            keep = []
            for t, deadline in self._held:
                if self._echo.is_echo(t.text, t.t_start, t.t_end):
                    self.echo_dropped += 1
                    log.debug("asr: mic %.1fs dropped: echo of call audio", t.audio_s)
                elif now < deadline and self._call_audio_busy(t.t_start, t.t_end):
                    keep.append((t, deadline))
                else:
                    ready.append(t)
            self._held = keep
        for t in ready:
            self.transcript.emit(t)

    def _call_audio_busy(self, t_start: float, t_end: float) -> bool:
        """Is loopback speech near [t_start, t_end] still being heard or transcribed?"""
        w = ECHO_WINDOW_S
        with self._lock:
            current = self._endpointers.get("loopback")
        start = current[1].speech_start if current is not None else None
        if start is not None and start <= t_end + w:
            return True
        return any(s <= t_end + w and e >= t_start - w
                   for s, e in self._worker.pending("loopback"))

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
