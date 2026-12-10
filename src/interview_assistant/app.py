"""Composition root: owns settings and wires the UI to the audio/ASR/LLM services."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QApplication

from .asr.service import TranscriptionService
from .asr.transcriber import Transcript
from .audio.capture import AudioCapture, SourceState
from .config import paths, secrets
from .config import settings as settings_mod
from .config.settings import Settings
from .core.health import SOURCE_LABELS, HealthInputs, HealthMonitor
from .core.transcript import Segment, TranscriptStore
from .ui.main_window import MainWindow
from .ui.settings_panel import SettingsPanel
from .ui.theme import apply_theme

log = logging.getLogger(__name__)

NOTICE_S = 6.0  # how long "microphone switched to …" stays next to the status


class App(QObject):
    def __init__(self, qapp: QApplication, settings: Settings,
                 settings_path: Path | None = None, capture: AudioCapture | None = None,
                 transcription: TranscriptionService | None = None) -> None:
        super().__init__()
        self.qapp = qapp
        self.settings = settings
        self._settings_path = settings_path
        self.paused = False
        self._closing = False
        self._has_key = secrets.get_api_key() is not None
        self.key_rejected = False  # set by phase 5 when DeepSeek answers 401
        self._notice: tuple[str, float] = ("", 0.0)
        self._devices_in_use: dict[str, str] = {}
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

        # Re-evaluated on every event and once a second (stalls and hangs raise no event).
        self.health = HealthMonitor(self._health_inputs, on_tick=self._health_tick,
                                    parent=self)
        self.health.changed.connect(self.window.set_health)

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
        self.health.start()

    def shutdown(self) -> None:
        self._closing = True  # components stopping now is not a status change
        self.health.stop()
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
            if st.state is SourceState.RUNNING:
                prev = self._devices_in_use.get(src)
                if prev and prev != st.device:
                    self._set_notice(f"{SOURCE_LABELS[src].lower()} switched to {st.device}")
                    log.info("audio: %s switched from %r to %r", src, prev, st.device)
                self._devices_in_use[src] = st.device
        self.refresh_health()

    def _set_notice(self, text: str) -> None:
        self._notice = (text, time.monotonic() + NOTICE_S)

    def _health_inputs(self) -> HealthInputs:
        notice, until = self._notice
        return HealthInputs(
            paused=self.paused, has_key=self._has_key, key_rejected=self.key_rejected,
            audio=self.capture.status(), keepalive=self.capture.keepalive_active,
            asr=self.transcription.status(), model_name=self.settings.asr.model,
            notice=notice if time.monotonic() < until else "")

    def _health_tick(self) -> None:
        self.transcription.ensure_running()

    def refresh_health(self) -> None:
        if not self._closing:
            self.health.refresh()
