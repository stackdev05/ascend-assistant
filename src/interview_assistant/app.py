"""Composition root: owns settings and wires the UI to the audio/ASR/LLM services."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QObject, QRect, Qt
from PySide6.QtWidgets import QApplication

from .asr.service import TranscriptionService
from .asr.transcriber import Transcript
from .audio.capture import AudioCapture, SourceState
from .config import paths, secrets
from .config import settings as settings_mod
from .config.settings import Settings
from .core.health import SOURCE_LABELS, HealthInputs, HealthMonitor
from .core.hotkeys import HotkeyManager, describe
from .core.transcript import Segment, TranscriptStore
from .llm.context import build_messages
from .llm.deepseek import ErrorKind, LlmError
from .llm.worker import AnswerRequest, LlmWorker
from .ui.main_window import MainWindow
from .ui.settings_panel import SettingsPanel
from .ui.theme import apply_theme

log = logging.getLogger(__name__)

NOTICE_S = 6.0  # how long "microphone switched to …" stays next to the status
HOTKEY_NOTICE_S = 20.0
SLEEP_GAP_S = 15.0  # the 1 s health tick was silent this long (wall clock) = PC slept


class App(QObject):
    def __init__(self, qapp: QApplication, settings: Settings,
                 settings_path: Path | None = None, capture: AudioCapture | None = None,
                 transcription: TranscriptionService | None = None,
                 llm: LlmWorker | None = None,
                 hotkeys: HotkeyManager | None = None) -> None:
        super().__init__()
        self.qapp = qapp
        self.settings = settings
        self._settings_path = settings_path
        self.paused = False
        self._started = False
        self._closing = False
        self._last_tick_wall = time.time()
        self._has_key = secrets.get_api_key() is not None
        self.key_rejected = False  # DeepSeek answered 401/403 to the stored key
        self._notice: tuple[str, float] = ("", 0.0)
        self._devices_in_use: dict[str, str] = {}
        self.transcript = TranscriptStore()
        # In-session geometry per mode (compact?) -> rect. Qt's restoreGeometry() loses the
        # frame size right after a frameless <-> framed switch, so switches use these rects;
        # the saved blobs are for the next start.
        self._mode_rects: dict[bool, QRect] = {}

        apply_theme(qapp, settings.display.font_size)
        self.window = MainWindow()
        self.window.restore_splitter_b64(settings.window.splitter)
        self._apply_window_mode(restore_geometry=True)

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

        self.llm = llm or LlmWorker(parent=self)
        self.llm.delta.connect(self._on_answer_delta)
        self.llm.finished.connect(self._on_answer_finished)
        self.llm.failed.connect(self._on_answer_failed)
        self._answer_gen = 0
        self._last_answer = ""
        self._request_key: str | None = None
        self._rejected_key: str | None = None

        # Registered in start() (not here) so building an App never grabs global keys.
        self.hotkeys = hotkeys or HotkeyManager(parent=self)
        self.hotkeys.triggered.connect(self._on_hotkey)

        w = self.window
        w.settings_requested.connect(self.open_settings)
        w.clear_answer_requested.connect(self.clear_answer)
        w.clear_transcript_requested.connect(self.clear_transcript)
        w.pause_toggled.connect(self.set_paused)
        w.compact_toggled.connect(self.set_compact)
        w.suggest_requested.connect(self.suggest)
        w.regenerate_requested.connect(self.regenerate)
        w.closing.connect(self.save_settings)

        self._on_audio_status()

    # --- lifecycle ---------------------------------------------------------------------------
    def start(self) -> None:
        self.window.show()
        self.transcription.start()
        self.capture.start()
        self._last_tick_wall = time.time()
        self.health.start()
        self._started = True
        self._register_hotkeys()

    def shutdown(self) -> None:
        self._closing = True  # components stopping now is not a status change
        self.hotkeys.close()
        self.health.stop()
        self.save_settings()
        self.llm.cancel()
        self.capture.stop()
        self.transcription.stop()

    # --- hotkeys -----------------------------------------------------------------------------
    def _register_hotkeys(self) -> None:
        errors = self.hotkeys.apply(self.settings.hotkeys)
        self.window.set_hotkey_hints({a: describe(t) for a, t in self.settings.hotkeys.items()
                                      if t and a not in errors})
        if errors:
            first = next(iter(errors))
            combo = describe(self.settings.hotkeys.get(first, ""))
            more = f" (+{len(errors) - 1} more)" if len(errors) > 1 else ""
            self._set_notice(f"hotkey {combo} unavailable: {errors[first]}{more}; "
                             "change it in Settings", HOTKEY_NOTICE_S)
            self.refresh_health()

    def _on_hotkey(self, action: str) -> None:
        handlers = {
            "suggest": self.suggest,
            "regenerate": self.regenerate,
            "clear_answer": self.clear_answer,
            "toggle_pause": lambda: self.set_paused(not self.paused),
            "toggle_window": self.toggle_window,
        }
        handler = handlers.get(action)
        if handler is not None:
            handler()

    def toggle_window(self) -> None:
        """Ctrl+Shift+H: minimize if visible, otherwise bring back. Listening continues."""
        w = self.window
        if w.isVisible() and not w.isMinimized():
            if w.compact:
                w.hide()  # frameless tool-like window: hiding is instant and leaves no button
            else:
                w.showMinimized()
        else:
            self.activate()

    def activate(self) -> None:
        """Bring the window to the front (second launch, Ctrl+Shift+H restore)."""
        w = self.window
        w.setWindowState(w.windowState() & ~Qt.WindowState.WindowMinimized)
        w.show()
        w.raise_()
        w.activateWindow()

    # --- actions -----------------------------------------------------------------------------
    def suggest(self) -> None:
        self._request_answer(regenerate=False)

    def regenerate(self) -> None:
        self._request_answer(regenerate=True)

    def _request_answer(self, regenerate: bool) -> None:
        """Stream a suggestion for the latest question; replaces any answer in progress."""
        answer = self.window.answer
        key = secrets.get_api_key()
        if not key:
            self.llm.cancel()
            answer.show_error("DeepSeek API key not set. Add it in Settings (⚙).")
            return
        segments = self.transcript.snapshot()
        if not segments:
            self.llm.cancel()
            answer.show_error("Nothing has been transcribed yet. Suggestions are based on "
                              "the live transcript.")
            return
        llm = self.settings.llm
        avoid = self._last_answer if regenerate else ""
        messages = build_messages(llm.system_prompt, segments, minutes=llm.context_minutes,
                                  max_chars=llm.max_context_chars, avoid=avoid)
        answer.begin()
        self._request_key = key
        self._answer_gen = self.llm.request(
            key, llm.base_url, AnswerRequest(messages, llm.model, llm.max_tokens,
                                             llm.temperature))
        log.info("llm: request %d (%s, %d transcript lines)", self._answer_gen,
                 "regenerate" if regenerate else "suggest", len(segments))

    def _on_answer_delta(self, gen: int, text: str) -> None:
        if gen == self._answer_gen:
            self.window.answer.append_delta(text)

    def _on_answer_finished(self, gen: int, text: str) -> None:
        if gen != self._answer_gen:
            return
        self._last_answer = text
        self.window.answer.finish()
        self._set_key_rejected(False)

    def _on_answer_failed(self, gen: int, err: LlmError) -> None:
        if gen != self._answer_gen:
            return
        self.window.answer.show_error(err.message)
        if err.kind is ErrorKind.AUTH:
            self._rejected_key = self._request_key
            self._set_key_rejected(True)
        elif err.kind is not ErrorKind.NETWORK and err.kind is not ErrorKind.TIMEOUT:
            self._set_key_rejected(False)  # the server accepted the key

    def _set_key_rejected(self, rejected: bool) -> None:
        if rejected != self.key_rejected:
            self.key_rejected = rejected
            self.refresh_health()

    def clear_answer(self) -> None:
        self.llm.cancel()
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

    # --- window mode ------------------------------------------------------------------------
    def set_compact(self, on: bool) -> None:
        """Switch between the full window and the compact one; each keeps its own geometry."""
        if on == self.window.compact:
            return
        self._store_geometry()
        self.settings.display.compact_mode = on
        self._apply_window_mode(restore_geometry=True)
        log.info("window: %s mode", "compact" if on else "normal")
        self.save_settings()

    def _apply_window_mode(self, restore_geometry: bool = False) -> None:
        d = self.settings.display
        self.window.set_window_mode(d.compact_mode, d.opacity, d.always_on_top,
                                    self._restore_geometry if restore_geometry else None)

    def _store_geometry(self) -> None:
        state, w = self.settings.window, self.window
        self._mode_rects[w.compact] = QRect(w.geometry())
        if w.compact:
            state.compact_geometry = w.geometry_b64()
        else:
            state.geometry = w.geometry_b64()
            state.splitter = w.splitter_b64()  # compact squeezes the transcript: not saved

    def _restore_geometry(self) -> None:
        state, w = self.settings.window, self.window
        rect = self._mode_rects.get(w.compact)
        if rect is not None:
            w.setGeometry(rect)
        elif w.compact:
            if not w.restore_geometry_b64(state.compact_geometry):
                w.place_compact_default()
        elif not w.restore_geometry_b64(state.geometry):
            w.resize(460, 720)

    def open_settings(self) -> None:
        panel = SettingsPanel(self.settings, self.window, capture=self.capture,
                              transcription=self.transcription, llm=self.llm,
                              hotkeys=self.hotkeys)
        panel.saved.connect(self._on_settings_saved)
        panel.exec()
        panel.deleteLater()

    def _on_settings_saved(self, new: Settings) -> None:
        panel_size = list(new.window.settings_panel_size)
        new.window = self.settings.window  # window geometry is owned by the main window
        new.window.settings_panel_size = panel_size
        font_changed = new.display.font_size != self.settings.display.font_size
        compact_changed = new.display.compact_mode != self.settings.display.compact_mode
        if compact_changed:
            self._store_geometry()  # into the slot of the mode being left
        old_hotkeys = dict(self.settings.hotkeys)
        self.settings = new
        if font_changed:
            apply_theme(self.qapp, new.display.font_size)
        # on-top / opacity / compact, and re-fits to the new font
        self._apply_window_mode(restore_geometry=compact_changed)
        self.capture.apply_settings(new.audio)
        self.transcription.apply_settings(new.asr)
        if new.hotkeys != old_hotkeys and self._started and not self._closing:
            self._register_hotkeys()
        key = secrets.get_api_key()
        if self.key_rejected and key != self._rejected_key:
            self.key_rejected = False  # a different key gets a fresh chance
        self._has_key = key is not None
        self.save_settings()
        self.refresh_health()

    def save_settings(self) -> None:
        self._store_geometry()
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

    def _set_notice(self, text: str, seconds: float = NOTICE_S) -> None:
        self._notice = (text, time.monotonic() + seconds)

    def _health_inputs(self) -> HealthInputs:
        notice, until = self._notice
        return HealthInputs(
            paused=self.paused, has_key=self._has_key, key_rejected=self.key_rejected,
            audio=self.capture.status(), keepalive=self.capture.keepalive_active,
            asr=self.transcription.status(), model_name=self.settings.asr.model,
            notice=notice if time.monotonic() < until else "")

    def _health_tick(self) -> None:
        now = time.time()
        gap, self._last_tick_wall = now - self._last_tick_wall, now
        if gap > SLEEP_GAP_S:
            self.on_resumed(gap)
        self.transcription.ensure_running()

    def on_resumed(self, gap_s: float) -> None:
        """The PC slept (or the app was frozen): audio devices may have changed or gone stale,
        and audio from before the gap is meaningless. Reopen everything and start clean."""
        log.info("power: resumed after %.0fs; reopening audio", gap_s)
        self.transcription.reset_audio()
        self.capture.refresh()
        self._set_notice("resumed after sleep; reconnecting audio")
        self.refresh_health()

    def refresh_health(self) -> None:
        if not self._closing:
            self.health.refresh()
