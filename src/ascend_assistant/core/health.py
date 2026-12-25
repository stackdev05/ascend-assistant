"""App status model: one pure evaluation of every component, plus a 1 s monitor.

Green "Listening" means every check passes:
  - speech model ready (warm-up inference succeeded)
  - transcriber alive, heartbeat < ASR_HEARTBEAT_MAX_S (or busy in a model call)
  - microphone stream running, last audio < FRAME_MAX_AGE_S ago
  - call-audio stream running (and delivering audio, when the keep-alive makes that
    expected)
  - the current AI provider's API key stored and not rejected by the server

Otherwise the first matching rule in evaluate() decides the status and its message.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from enum import Enum

from PySide6.QtCore import QObject, QTimer, Signal

from ..asr.model_manager import ModelState
from ..asr.service import TranscriptionStatus
from ..audio.capture import SourceState, SourceStatus

log = logging.getLogger(__name__)

FRAME_MAX_AGE_S = 2.0
ASR_HEARTBEAT_MAX_S = 3.0
SOURCE_LABELS = {"mic": "Microphone", "loopback": "Call audio"}


class Status(Enum):
    INITIALIZING = "Initializing"
    LISTENING = "Listening"
    PAUSED = "Paused"
    CONFIG_REQUIRED = "Configuration Required"
    ERROR = "Error"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class HealthReport:
    status: Status
    message: str = ""  # short text next to the status, e.g. "downloading model 37%"
    checks: tuple[Check, ...] = ()


@dataclass(frozen=True)
class HealthInputs:
    paused: bool
    has_key: bool
    key_rejected: bool
    audio: Mapping[str, SourceStatus]
    keepalive: bool  # call audio is expected to deliver frames continuously
    asr: TranscriptionStatus
    model_name: str  # configured speech model (shown before one is loaded)
    notice: str = ""  # transient info shown while Listening ("switched to …")
    provider_label: str = "DeepSeek"  # the current AI provider (answers and summaries)


def _stalled(src: str, st: SourceStatus, keepalive: bool) -> bool:
    if st.state is not SourceState.RUNNING or st.last_frame_age is None:
        return False
    if src == "loopback" and not keepalive:
        return False  # without keep-alive, no frames just means nothing is playing
    return st.last_frame_age > FRAME_MAX_AGE_S


def _audio_check(src: str, st: SourceStatus, keepalive: bool) -> Check:
    detail = st.device or st.state.value
    if st.state is not SourceState.RUNNING:
        detail = f"{detail} ({st.state.value})" if st.device else detail
    if st.fell_back:
        detail += " (default; saved device missing)"
    stalled = _stalled(src, st, keepalive)
    if stalled:
        detail += f": no audio for {st.last_frame_age:.1f} s"
    elif st.error and st.state is not SourceState.RUNNING:
        detail += f": {st.error}"
    return Check(SOURCE_LABELS[src], st.state is SourceState.RUNNING and not stalled, detail)


def evaluate(i: HealthInputs) -> HealthReport:
    model, asr = i.asr.model, i.asr
    worker_ok = asr.worker_alive and asr.heartbeat_age < ASR_HEARTBEAT_MAX_S

    key_detail = f"rejected by {i.provider_label}" if i.key_rejected else (
        "stored" if i.has_key else "not set")
    model_detail = f"{model.name or i.model_name} — {model.state.value}"
    if model.state is ModelState.DOWNLOADING and model.progress is not None:
        model_detail += f" {model.progress:.0%}"
    if model.error:
        model_detail += f": {model.error}"
    if worker_ok:
        worker_detail = f"running, {asr.backlog} waiting"
    elif asr.worker_alive:
        worker_detail = f"no heartbeat for {asr.heartbeat_age:.1f} s"
    else:
        worker_detail = "not running"
    checks = (
        Check(f"{i.provider_label} API key", i.has_key and not i.key_rejected, key_detail),
        *(_audio_check(s, st, i.keepalive) for s, st in i.audio.items()),
        Check("Speech model", model.state is ModelState.READY, model_detail),
        Check("Transcriber", worker_ok, worker_detail),
    )

    def label(states) -> str:
        return " and ".join(SOURCE_LABELS[s] for s, st in i.audio.items() if st.state in states)

    missing = label({SourceState.NO_DEVICE})
    reconnecting = label({SourceState.RECONNECTING})
    stalled = " and ".join(SOURCE_LABELS[s] for s, st in i.audio.items()
                        if _stalled(s, st, i.keepalive))
    starting = label({SourceState.STARTING, SourceState.STOPPED})

    if i.paused:
        status, msg = Status.PAUSED, ""
    elif missing:
        status, msg = Status.CONFIG_REQUIRED, f"{missing} not found"
    elif reconnecting:
        status, msg = Status.ERROR, f"reconnecting {reconnecting.lower()}…"
    elif stalled:
        status, msg = Status.ERROR, f"{stalled.lower()} not delivering audio"
    elif model.state is ModelState.FAILED and model.config_required:
        status, msg = Status.CONFIG_REQUIRED, model.error  # e.g. Deepgram key missing/rejected
    elif model.state is ModelState.FAILED and model.remote:
        status, msg = Status.ERROR, f"Deepgram: {model.error}"  # clears with the next sentence
    elif model.state is ModelState.FAILED:
        status, msg = Status.ERROR, f"speech model failed ({model.error}); retrying"
    elif model.state is ModelState.DOWNLOADING:
        pct = f" {model.progress:.0%}" if model.progress is not None else ""
        status, msg = Status.INITIALIZING, f"downloading speech model{pct}…"
    elif not i.has_key:
        status, msg = Status.CONFIG_REQUIRED, f"{i.provider_label} API key missing"
    elif i.key_rejected:
        status, msg = Status.ERROR, (f"{i.provider_label} rejected the API key; check it "
                                     "in Settings")
    elif model.state is not ModelState.READY and model.remote:
        status, msg = Status.INITIALIZING, "connecting to Deepgram…"
    elif model.state is not ModelState.READY:
        state = "loading" if model.state is ModelState.IDLE else model.state.value
        status, msg = Status.INITIALIZING, f"{state} speech model…"
    elif starting:
        status, msg = Status.INITIALIZING, "starting audio…"
    elif not worker_ok:
        status, msg = Status.ERROR, "transcriber stopped responding"
    else:
        status, msg = Status.LISTENING, i.notice
    return HealthReport(status, msg, checks)


class HealthMonitor(QObject):
    """Re-evaluates on demand and every second (catches silent failures: stalls, hangs)."""

    changed = Signal(object)  # HealthReport

    def __init__(self, collect: Callable[[], HealthInputs], interval_ms: int = 1000,
                 on_tick: Callable[[], None] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._collect = collect
        self._on_tick = on_tick
        self.report: HealthReport | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(interval_ms)
        self._timer.timeout.connect(self._tick)

    def start(self) -> None:
        self._timer.start()

    def stop(self) -> None:
        self._timer.stop()

    def refresh(self) -> HealthReport:
        report = evaluate(self._collect())
        prev = self.report
        if report != prev:
            self.report = report
            if prev is None or prev.status is not report.status:
                failing = [c.name for c in report.checks if not c.ok]
                log.info("status: %s -> %s%s%s", prev.status.value if prev else "—",
                         report.status.value,
                         f" ({report.message})" if report.message else "",
                         f"; failing: {', '.join(failing)}" if failing else "")
            self.changed.emit(report)
        return report

    def _tick(self) -> None:
        if self._on_tick is not None:
            self._on_tick()
        self.refresh()
