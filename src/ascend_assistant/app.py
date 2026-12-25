"""Composition root: owns settings and wires the UI to the audio/ASR/LLM services."""

from __future__ import annotations

import logging
import time
from pathlib import Path

from PySide6.QtCore import QEventLoop, QObject, QRect, QStandardPaths, Qt, QTimer
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog

from .asr.service import TranscriptionService
from .asr.transcriber import Transcript
from .audio.capture import AudioCapture, SourceState
from .config import paths, secrets
from .config import settings as settings_mod
from .config.defaults import APP_DISPLAY_NAME
from .config.settings import Settings, current_prompt, engine_label, llm_model
from .core import export
from .core.capture_protection import CaptureProtection
from .core.health import SOURCE_LABELS, HealthInputs, HealthMonitor
from .core.hotkeys import HotkeyManager, describe
from .core.library import InterviewLibrary
from .core.transcript import Segment, TranscriptStore
from .core.usage import UsageLog
from .llm.context import build_messages
from .llm.errors import ErrorKind, LlmError
from .llm.providers import Endpoint, Provider, provider
from .llm.summary import summary_request
from .llm.worker import AnswerRequest, LlmWorker
from .ui.main_window import MainWindow
from .ui.settings_panel import SettingsPanel
from .ui.theme import apply_theme

log = logging.getLogger(__name__)

NOTICE_S = 6.0  # how long "microphone switched to …" stays next to the status
HOTKEY_NOTICE_S = 20.0
SLEEP_GAP_S = 15.0  # the 1 s health tick was silent this long (wall clock) = PC slept
SUMMARY_TIMEOUT_S = 60.0  # then the interview is saved without a summary
SAVE_FOLDER_NAME = "Ascend Assistant"  # under Documents


def _signature(segments: list[Segment]) -> tuple:
    """Identifies a transcript's content well enough to tell "saved, unchanged since"."""
    last = segments[-1]
    return len(segments), last.started_at, last.text


class App(QObject):
    def __init__(self, qapp: QApplication, settings: Settings,
                 settings_path: Path | None = None, capture: AudioCapture | None = None,
                 transcription: TranscriptionService | None = None,
                 llm: LlmWorker | None = None,
                 hotkeys: HotkeyManager | None = None,
                 usage_log: UsageLog | None = None,
                 library: InterviewLibrary | None = None) -> None:
        super().__init__()
        self.qapp = qapp
        self.settings = settings
        self._settings_path = settings_path
        self.paused = False
        self._started = False
        self._closing = False
        self._last_tick_wall = time.time()
        self._has_key = secrets.get_llm_key(settings.llm.provider) is not None
        self.key_rejected = False  # the AI provider answered 401/403 to the stored key
        self._notice: tuple[str, float] = ("", 0.0)
        self._devices_in_use: dict[str, str] = {}
        self.transcript = TranscriptStore()
        # In-session geometry per mode (compact?) -> rect. Qt's restoreGeometry() loses the
        # frame size right after a frameless <-> framed switch, so switches use these rects;
        # the saved blobs are for the next start.
        self._mode_rects: dict[bool, QRect] = {}

        apply_theme(qapp)
        # Before the first window, so that it is never shown unprotected. Queued: a failure is
        # found while a window is being created, too early for a message box.
        self.capture_protection = CaptureProtection(self)
        self.capture_protection.failed.connect(self._show_capture_warning,
                                               Qt.ConnectionType.QueuedConnection)
        self.capture_protection.set_enabled(settings.display.hide_from_capture)
        self.window = MainWindow()
        self.window.set_taskbar_button(not settings.display.hide_from_capture)
        self.window.restore_splitter_b64(settings.window.splitter)
        self.window.set_compact_transcript_height(settings.window.compact_transcript_height)
        self._apply_display_content(settings)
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
        self._request_key: tuple[str, str] | None = None  # (provider, key) of the last answer
        self._rejected_key: tuple[str, str] | None = None
        self._saved_signature: tuple | None = None  # the transcript as last saved
        # Summaries for saved interviews use their own worker, so they never cancel an answer.
        self.summary_llm = LlmWorker(client_factory=self.llm._factory, parent=self)
        self.usage = usage_log or UsageLog(paths.usage_file())
        self.library = library or InterviewLibrary(paths.library_file())
        self.llm.usage.connect(self._record_usage)
        self.summary_llm.usage.connect(self._record_usage)
        self.transcription.cloud_usage.connect(self._record_deepgram_usage)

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
        w.save_requested.connect(self.save_interview)
        w.closing.connect(self.save_settings)
        w.close_guard = lambda: self.confirm_save("close")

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
        self.capture_protection.close()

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
            "save_interview": self.save_interview,
        }
        handler = handlers.get(action)
        if handler is not None:
            handler()

    def toggle_window(self) -> None:
        """Ctrl+Shift+H: put away if visible, otherwise bring back. Listening continues."""
        w = self.window
        if w.isVisible() and not w.isMinimized():
            if w.compact or not w.taskbar_button:
                w.hide()  # instant, and leaves no button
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
        prov, ep = self._llm_endpoint()
        if ep is None:
            self.llm.cancel()
            answer.show_error(f"{prov.label} API key not set. Add it in Settings (⚙).")
            return
        segments = self.transcript.snapshot()
        if not segments:
            self.llm.cancel()
            answer.show_error("Nothing has been transcribed yet. Suggestions are based on "
                              "the live transcript.")
            return
        llm = self.settings.llm
        avoid = self._last_answer if regenerate else ""
        messages = build_messages(current_prompt(llm), segments,
                                  minutes=llm.context_minutes,
                                  max_chars=llm.max_context_chars, avoid=avoid)
        answer.begin()
        self._request_key = (ep.provider, ep.key)
        self._answer_gen = self.llm.request(
            ep, AnswerRequest(messages, llm_model(llm), llm.max_tokens, llm.temperature,
                              llm.thinking))
        log.info("llm: %s request %d (%s, %d transcript lines)", ep.provider,
                 self._answer_gen, "regenerate" if regenerate else "suggest", len(segments))

    def _llm_endpoint(self) -> tuple[Provider, Endpoint | None]:
        """The current AI provider, and where to send requests (None: no key stored)."""
        llm = self.settings.llm
        prov = provider(llm.provider)
        key = secrets.get_llm_key(prov.id)
        if not key:
            return prov, None
        return prov, Endpoint(prov.id, key, llm.base_url if prov.id == "deepseek" else "")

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
        if err.kind is ErrorKind.EMPTY:
            # The system prompt asks for this when the interviewer asked nothing new.
            self.window.answer.show_no_suggestion()
        else:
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
        if not self.confirm_save("clear"):
            return
        self.transcript.clear()
        self.window.transcript.clear()
        self._saved_signature = None

    def save_interview(self) -> None:
        """Save button / hotkey: save now and keep going (the transcript stays)."""
        segments = self.transcript.snapshot()
        if not segments:
            self._set_notice("nothing to save yet")
            self.refresh_health()
            return
        if not self.window.isVisible() or self.window.isMinimized():
            self.activate()  # the hotkey works from other apps: show the dialogs in front
        path = self._save_interview(segments)
        if path is not None:
            self._set_notice(f"interview saved as {path.name}")
            self.refresh_health()

    # --- saving the interview ------------------------------------------------------------------
    def confirm_save(self, reason: str) -> bool:
        """Offer to save the interview before it is closed or cleared ("close" / "clear").

        Returns False when the user cancels (or saving failed): the close/clear must stop."""
        segments = self.transcript.snapshot()
        if (not segments or not self.settings.saving.ask_on_close
                or self.qapp.isSavingSession()  # Windows is logging off: no time to ask
                or _signature(segments) == self._saved_signature):  # already saved as is
            return True
        started, ended = export.time_span(segments)
        choice = self._ask_save(reason, len(segments), export.describe_span(started, ended))
        if choice == "discard":
            return True
        if choice != "save":
            return False
        path = self._save_interview(segments)
        if path is None:
            return False  # cancelled or failed: keep everything as it is
        if reason == "clear":
            self._set_notice(f"interview saved as {path.name}")
            self.refresh_health()
        return True

    def _save_interview(self, segments: list[Segment]) -> Path | None:
        """Choose a file, write the summary, save. None if cancelled or the write failed."""
        path = self._choose_save_path(segments[0].started_at)
        if path is None:
            return None
        summary, error = self._summarize(segments)
        try:
            export.write_text_atomic(path, export.render_markdown(segments, summary, error))
        except OSError as e:
            log.error("could not save the transcript: %s", type(e).__name__)
            self._show_save_error(path, e)
            return None
        log.info("transcript saved (%d lines, summary %s)", len(segments),
                 "ok" if summary else "unavailable")
        self.settings.saving.last_folder = str(path.parent)
        self._saved_signature = _signature(segments)
        self.library.add(path, segments)
        return path

    def _ask_save(self, reason: str, lines: int, span: str) -> str:
        """'save', 'discard' or 'cancel'."""
        box = QMessageBox(self.window)
        box.setIcon(QMessageBox.Icon.Question)
        box.setWindowTitle(APP_DISPLAY_NAME)
        what = "closing" if reason == "close" else "clearing the transcript"
        box.setText(f"Save this interview before {what}?")
        box.setInformativeText(f"{lines} transcript lines, {span}. It is saved as a Markdown "
                               "file with an AI summary.")
        save = box.addButton("Save…", QMessageBox.ButtonRole.AcceptRole)
        discard = box.addButton("Don't Save", QMessageBox.ButtonRole.DestructiveRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(save)
        box.setStyleSheet(  # QMessageBox wraps its text in a narrow column otherwise
            "QLabel#qt_msgbox_label, QLabel#qt_msgbox_informativelabel { min-width: 320px; }")
        box.exec()
        clicked = box.clickedButton()
        return "save" if clicked is save else "discard" if clicked is discard else "cancel"

    def _default_save_folder(self) -> Path:
        last = Path(self.settings.saving.last_folder) if self.settings.saving.last_folder else None
        if last is not None and last.is_dir():
            return last
        docs = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DocumentsLocation)
        return Path(docs or Path.home()) / SAVE_FOLDER_NAME

    def _choose_save_path(self, started) -> Path | None:
        folder = self._default_save_folder()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError:
            folder = Path.home()
        name, _ = QFileDialog.getSaveFileName(
            self.window, "Save interview", str(folder / export.default_filename(started)),
            "Markdown (*.md);;All files (*)")
        if not name:
            return None
        path = Path(name)
        path = path.with_name(export.safe_filename(path.name))
        return path if path.suffix else path.with_suffix(".md")

    def _summarize(self, segments: list[Segment]) -> tuple[str | None, str | None]:
        """(summary, None) or (None, why there is none). Shows progress; can be skipped."""
        prov, ep = self._llm_endpoint()
        if ep is None:
            return None, f"no {prov.label} API key is set"
        llm = self.settings.llm
        result: dict[str, str] = {}
        loop = QEventLoop()

        def done(gen: int, text: str) -> None:
            if gen == gen_box[0]:
                result["text"] = text
                loop.quit()

        def failed(gen: int, err: LlmError) -> None:
            if gen == gen_box[0]:
                result["error"] = err.message
                loop.quit()

        dlg = QProgressDialog("Writing the summary…", "Save without summary", 0, 0,
                              self.window)
        dlg.setWindowTitle(APP_DISPLAY_NAME)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.setAutoClose(False)
        dlg.setMinimumWidth(340)
        dlg.canceled.connect(lambda: (result.setdefault("error", "skipped"), loop.quit()))
        timer = QTimer(self)
        timer.setSingleShot(True)
        timer.timeout.connect(lambda: (result.setdefault("error",
                                                         f"{prov.label} took too long"),
                                       loop.quit()))
        self.summary_llm.finished.connect(done)
        self.summary_llm.failed.connect(failed)
        gen_box = [0]
        try:
            gen_box[0] = self.summary_llm.request(ep, summary_request(segments,
                                                                      llm_model(llm)))
            dlg.show()
            timer.start(int(SUMMARY_TIMEOUT_S * 1000))
            if not result:
                loop.exec()
        finally:
            timer.stop()
            self.summary_llm.finished.disconnect(done)
            self.summary_llm.failed.disconnect(failed)
            dlg.close()
            dlg.deleteLater()
        if "text" in result:
            return result["text"], None
        self.summary_llm.cancel()
        return None, result.get("error", "skipped")

    def _show_save_error(self, path: Path, error: OSError) -> None:
        QMessageBox.warning(self.window, APP_DISPLAY_NAME,
                            f"Couldn't save the interview to\n{path}\n\n{error.strerror or error}"
                            "\n\nNothing was closed or cleared.")

    def _record_deepgram_usage(self, model: str, seconds: float) -> None:
        self.usage.record_deepgram(model, seconds)

    def _record_usage(self, provider_id: str, model: str, usage: dict) -> None:
        counts = self.usage.record(provider_id, model, usage)
        log.info("llm: %s usage %d in (%d cached) + %d out tokens", provider_id,
                 counts.input + counts.cached, counts.cached, counts.output)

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
        state.splitter = w.splitter_b64()  # the full layout's, also while compact
        state.compact_transcript_height = w.compact_transcript_height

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
                              hotkeys=self.hotkeys, usage=self.usage, library=self.library)
        panel.saved.connect(self._on_settings_saved)
        panel.exec()
        panel.remember_view(self.settings.window)  # also after Cancel
        panel.deleteLater()

    def _apply_display_content(self, settings: Settings) -> None:
        """Display options that change the window's content rather than its mode."""
        d = settings.display
        self.window.set_content_font_size(d.font_size)
        self.window.transcript.set_show_timestamps(d.show_timestamps)
        self.window.set_action_buttons_visible(d.show_action_buttons)

    def _on_settings_saved(self, new: Settings) -> None:
        panel_size = list(new.window.settings_panel_size)
        panel_section = new.window.settings_panel_section
        new.window = self.settings.window  # window geometry is owned by the main window
        new.saving.last_folder = self.settings.saving.last_folder
        new.window.settings_panel_size = panel_size
        new.window.settings_panel_section = panel_section
        compact_changed = new.display.compact_mode != self.settings.display.compact_mode
        if compact_changed:
            self._store_geometry()  # into the slot of the mode being left
        old_hotkeys = dict(self.settings.hotkeys)
        self.settings = new
        self._apply_display_content(new)
        self.capture_protection.set_enabled(new.display.hide_from_capture)  # before any re-show
        self.window.set_taskbar_button(not new.display.hide_from_capture)
        # on-top / opacity / compact
        self._apply_window_mode(restore_geometry=compact_changed)
        self.capture.apply_settings(new.audio)
        self.transcription.apply_settings(new.asr)
        if new.hotkeys != old_hotkeys and self._started and not self._closing:
            self._register_hotkeys()
        current = (new.llm.provider, secrets.get_llm_key(new.llm.provider))
        if self.key_rejected and current != self._rejected_key:
            self.key_rejected = False  # another provider or key gets a fresh chance
        self._has_key = current[1] is not None
        self.save_settings()
        self.refresh_health()

    def _show_capture_warning(self, why: str) -> None:
        QMessageBox.warning(QApplication.activeModalWidget() or self.window, APP_DISPLAY_NAME,
                            f"Hide from screen capture isn't fully working: {why}."
                            "\n\nThe app may be visible in screenshots, recordings and screen "
                            "sharing.")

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
            provider_label=provider(self.settings.llm.provider).label,
            audio=self.capture.status(), keepalive=self.capture.keepalive_active,
            asr=self.transcription.status(), model_name=engine_label(self.settings.asr),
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
