"""Composition root: owns settings and wires the UI to the audio/ASR/LLM services."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer
from PySide6.QtWidgets import QApplication

from .asr.model_manager import ModelState
from .asr.service import TranscriptionService
from .asr.transcriber import Transcript
from .audio.capture import AudioCapture, SourceState
from .config import paths, secrets
from .config import settings as settings_mod
from .config.settings import Settings
from .core.health import Check, HealthReport, Status
from .core.transcript import Segment, TranscriptStore
from .ui.main_window import MainWindow
from .ui.settings_panel import SettingsPanel
from .ui.theme import apply_theme

log = logging.getLogger(__name__)

SOURCE_LABELS = {"mic": "Microphone", "loopback": "Call audio"}


class App(QObject):
    def __init__(self, qapp: QApplication, settings: Settings,
                 settings_path: Path | None = None, capture: AudioCapture | None = None,
                 transcription: TranscriptionService | None = None) -> None:
        super().__init__()
        self.qapp = qapp
        self.settings = settings
        self._settings_path = settings_path
        self.paused = False
        self._has_key = secrets.get_api_key() is not None
        self.transcript = TranscriptStore()

        apply_theme(qapp, settings.display.font_size)
        self.window = MainWindow()
        self.window.restore_state(settings.window)
        self.window.set_privacy(settings.display.privacy_mode)

        self.capture = capture or AudioCapture(settings.audio)
        self.capture.level.connect(self.window.set_level)
        self.capture.status_changed.connect(self._on_audio_status)

        self.transcription = transcription or TranscriptionService(settings.asr,
                                                                   paths.models_dir())
        self.capture.add_consumer(self.transcription.consume)
        self.transcription.transcript.connect(self._on_transcript)
        self.transcription.status_changed.connect(self.refresh_health)

        # Catches conditions that raise no event (a hung ASR worker); phase 4 extends it.
        self._health_timer = QTimer(self)
        self._health_timer.setInterval(1000)
        self._health_timer.timeout.connect(self.refresh_health)

        w = self.window
        w.settings_requested.connect(self.open_settings)
        w.clear_answer_requested.connect(self.clear_answer)
        w.clear_transcript_requested.connect(self.clear_transcript)
        w.pause_toggled.connect(self.set_paused)
        w.privacy_toggled.connect(self.set_privacy)
        w.suggest_requested.connect(self.suggest)
        w.regenerate_requested.connect(self.suggest)
        w.closing.connect(self.save_settings)

        self._on_audio_status()

    # --- lifecycle ---------------------------------------------------------------------------
    def start(self) -> None:
        self.window.show()
        self.transcription.start()
        self.capture.start()
        self._health_timer.start()

    def shutdown(self) -> None:
        self._health_timer.stop()
        self.save_settings()
        self.capture.stop()
        self.transcription.stop()

    def activate(self) -> None:
        """Bring the window to the front (second launch, Ctrl+Shift+H restore)."""
        w = self.window
        w.setWindowState(w.windowState() & ~Qt.WindowState.WindowMinimized)
        w.show()
        w.raise_()
        w.activateWindow()

    # --- actions -----------------------------------------------------------------------------
    def suggest(self) -> None:
        # Phase 5 replaces this with the streaming DeepSeek request.
        if not secrets.get_api_key():
            self.window.answer.show_error("DeepSeek API key not set. Add it in Settings (⚙).")
            return
        self.window.answer.show_error("Answer generation is added in a later build.")

    def clear_answer(self) -> None:
        self.window.answer.clear()

    def clear_transcript(self) -> None:
        self.transcript.clear()
        self.window.transcript.clear()

    def _on_transcript(self, t: Transcript) -> None:
        self.transcript.add(Segment(t.source, t.started_at, t.text))
        self.window.transcript.append_segment(t.source, t.started_at, t.text)

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.transcription.set_paused(paused)
        self.window.set_paused(paused)
        log.info("listening %s", "paused" if paused else "resumed")
        self.refresh_health()

    def set_privacy(self, enabled: bool) -> None:
        # Phase 7 applies the compact / on-top / opacity layout; phase 1 persists the choice.
        self.settings.display.privacy_mode = enabled
        self.window.set_privacy(enabled)
        self.save_settings()

    def open_settings(self) -> None:
        panel = SettingsPanel(self.settings, self.window, capture=self.capture,
                              transcription=self.transcription)
        panel.saved.connect(self._on_settings_saved)
        panel.exec()
        panel.deleteLater()

    def _on_settings_saved(self, new: Settings) -> None:
        panel_size = list(new.window.settings_panel_size)
        new.window = self.settings.window  # window geometry is owned by the main window
        new.window.settings_panel_size = panel_size
        font_changed = new.display.font_size != self.settings.display.font_size
        self.settings = new
        if font_changed:
            apply_theme(self.qapp, new.display.font_size)
        self.capture.apply_settings(new.audio)
        self.transcription.apply_settings(new.asr)
        self._has_key = secrets.get_api_key() is not None
        self.save_settings()
        self.refresh_health()

    def save_settings(self) -> None:
        self.window.save_state(self.settings.window)
        try:
            settings_mod.save(self.settings, self._settings_path)
        except OSError as e:
            log.error("could not save settings: %s", e)

    # --- status ------------------------------------------------------------------------------
    def _on_audio_status(self) -> None:
        for src, st in self.capture.status().items():
            tip = f"{SOURCE_LABELS[src]}: {st.device or '—'} ({st.state.value})"
            self.window.set_meter_state(src, st.state is SourceState.RUNNING, tip)
        self.refresh_health()

    def refresh_health(self) -> None:
        """Interim status logic; phase 4's HealthMonitor adds per-stream heartbeats to it."""
        has_key = self._has_key
        audio = self.capture.status()
        asr = self.transcription.status()
        model = asr.model
        checks = [Check("DeepSeek API key", has_key, "stored" if has_key else "not set")]
        for src, st in audio.items():
            detail = st.device or st.state.value
            if st.fell_back:
                detail += " (default; saved device missing)"
            if st.error and st.state is not SourceState.RUNNING:
                detail += f": {st.error}"
            checks.append(Check(SOURCE_LABELS[src], st.state is SourceState.RUNNING, detail))
        model_detail = f"{model.name or self.settings.asr.model} — {model.state.value}"
        if model.state is ModelState.DOWNLOADING and model.progress is not None:
            model_detail += f" {model.progress:.0%}"
        if model.error:
            model_detail += f": {model.error}"
        checks.append(Check("Speech model", model.state is ModelState.READY, model_detail))
        checks.append(Check("Transcriber", asr.worker_alive,
                            f"running, {asr.backlog} waiting" if asr.worker_alive
                            else "not running"))
        checks = tuple(checks)

        states = {st.state for st in audio.values()}
        missing = [SOURCE_LABELS[s] for s, st in audio.items()
                   if st.state is SourceState.NO_DEVICE]
        reconnecting = [SOURCE_LABELS[s] for s, st in audio.items()
                        if st.state is SourceState.RECONNECTING]
        if self.paused:
            status, msg = Status.PAUSED, ""
        elif missing:
            status, msg = Status.CONFIG_REQUIRED, f"{', '.join(missing)} not found"
        elif reconnecting:
            status, msg = Status.ERROR, f"reconnecting {', '.join(reconnecting).lower()}…"
        elif model.state is ModelState.FAILED:
            status, msg = Status.ERROR, f"speech model failed ({model.error}); retrying"
        elif model.state is ModelState.DOWNLOADING:
            pct = f" {model.progress:.0%}" if model.progress is not None else ""
            status, msg = Status.INITIALIZING, f"downloading speech model{pct}…"
        elif not has_key:
            status, msg = Status.CONFIG_REQUIRED, "API key missing"
        elif model.state is not ModelState.READY:
            status, msg = Status.INITIALIZING, f"{model.state.value} speech model…"
            if model.state is ModelState.IDLE:
                msg = "loading speech model…"
        elif states & {SourceState.STARTING, SourceState.STOPPED}:
            status, msg = Status.INITIALIZING, "starting audio…"
        elif not asr.worker_alive:
            status, msg = Status.ERROR, "transcriber stopped"
        else:
            status, msg = Status.LISTENING, ""
        self.window.set_health(HealthReport(status, msg, checks))
