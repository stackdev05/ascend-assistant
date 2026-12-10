"""Composition root: owns settings and wires the UI to the audio/ASR/LLM services."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import QObject, Qt
from PySide6.QtWidgets import QApplication

from .audio.capture import AudioCapture, SourceState
from .config import secrets
from .config import settings as settings_mod
from .config.settings import Settings
from .core.health import Check, HealthReport, Status
from .ui.main_window import MainWindow
from .ui.settings_panel import SettingsPanel
from .ui.theme import apply_theme

log = logging.getLogger(__name__)

SOURCE_LABELS = {"mic": "Microphone", "loopback": "Call audio"}


class App(QObject):
    def __init__(self, qapp: QApplication, settings: Settings,
                 settings_path: Path | None = None, capture: AudioCapture | None = None) -> None:
        super().__init__()
        self.qapp = qapp
        self.settings = settings
        self._settings_path = settings_path
        self.paused = False

        apply_theme(qapp, settings.display.font_size)
        self.window = MainWindow()
        self.window.restore_state(settings.window)
        self.window.set_privacy(settings.display.privacy_mode)

        self.capture = capture or AudioCapture(settings.audio)
        self.capture.level.connect(self.window.set_level)
        self.capture.status_changed.connect(self._on_audio_status)

        w = self.window
        w.settings_requested.connect(self.open_settings)
        w.clear_answer_requested.connect(self.clear_answer)
        w.clear_transcript_requested.connect(w.transcript.clear)
        w.pause_toggled.connect(self.set_paused)
        w.privacy_toggled.connect(self.set_privacy)
        w.suggest_requested.connect(self.suggest)
        w.regenerate_requested.connect(self.suggest)
        w.closing.connect(self.save_settings)

        self._on_audio_status()

    # --- lifecycle ---------------------------------------------------------------------------
    def start(self) -> None:
        self.window.show()
        self.capture.start()

    def shutdown(self) -> None:
        self.save_settings()
        self.capture.stop()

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

    def set_paused(self, paused: bool) -> None:
        self.paused = paused
        self.window.set_paused(paused)
        log.info("listening %s", "paused" if paused else "resumed")
        self.refresh_health()

    def set_privacy(self, enabled: bool) -> None:
        # Phase 7 applies the compact / on-top / opacity layout; phase 1 persists the choice.
        self.settings.display.privacy_mode = enabled
        self.window.set_privacy(enabled)
        self.save_settings()

    def open_settings(self) -> None:
        panel = SettingsPanel(self.settings, self.window, capture=self.capture)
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
        """Interim status logic; phase 4's HealthMonitor replaces it with heartbeat checks."""
        has_key = secrets.get_api_key() is not None
        audio = self.capture.status()
        checks = [Check("DeepSeek API key", has_key, "stored" if has_key else "not set")]
        for src, st in audio.items():
            detail = st.device or st.state.value
            if st.fell_back:
                detail += " (default; saved device missing)"
            if st.error and st.state is not SourceState.RUNNING:
                detail += f": {st.error}"
            checks.append(Check(SOURCE_LABELS[src], st.state is SourceState.RUNNING, detail))
        checks.append(Check("Transcription model", False, "not in this build"))

        states = {st.state for st in audio.values()}
        missing = [SOURCE_LABELS[s] for s, st in audio.items()
                   if st.state is SourceState.NO_DEVICE]
        reconnecting = [SOURCE_LABELS[s] for s, st in audio.items()
                        if st.state is SourceState.RECONNECTING]
        if self.paused:
            report = HealthReport(Status.PAUSED, "", tuple(checks))
        elif missing:
            report = HealthReport(Status.CONFIG_REQUIRED,
                                  f"{', '.join(missing)} not found", tuple(checks))
        elif reconnecting:
            report = HealthReport(Status.ERROR, f"reconnecting {', '.join(reconnecting).lower()}…",
                                  tuple(checks))
        elif not has_key:
            report = HealthReport(Status.CONFIG_REQUIRED, "API key missing", tuple(checks))
        elif states & {SourceState.STARTING, SourceState.STOPPED}:
            report = HealthReport(Status.INITIALIZING, "starting audio…", tuple(checks))
        else:
            report = HealthReport(Status.INITIALIZING, "transcription not built yet",
                                  tuple(checks))
        self.window.set_health(report)
