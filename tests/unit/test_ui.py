from datetime import datetime

from PySide6.QtGui import QGuiApplication

from interview_assistant.app import App
from interview_assistant.config import secrets
from interview_assistant.config import settings as sm
from interview_assistant.core.health import Status
from interview_assistant.ui.main_window import MainWindow
from interview_assistant.ui.settings_panel import PromptSection, SettingsPanel


def test_transcript_appends_and_escapes(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.transcript.append_segment("loopback", datetime(2026, 1, 1, 10, 42, 5), "Tell me <about> you")
    w.transcript.append_segment("mic", datetime(2026, 1, 1, 10, 42, 19), "Sure.")
    text = w.transcript.toPlainText()
    assert "10:42:05  Interviewer: Tell me <about> you" in text.replace("\xa0", " ")
    assert "You: Sure." in text


class FakeClipboard:
    def __init__(self) -> None:
        self.value = ""

    def setText(self, text: str) -> None:  # noqa: N802 - mirrors Qt API
        self.value = text

    def text(self) -> str:
        return self.value


def test_answer_streaming_and_copy(qtbot, monkeypatch):
    clip = FakeClipboard()
    monkeypatch.setattr(QGuiApplication, "clipboard", staticmethod(lambda: clip))
    w = MainWindow()
    qtbot.addWidget(w)
    a = w.answer
    a.begin()
    assert a.streaming
    for part in ("**Situation:** ", "we had ", "a deadline."):
        a.append_delta(part)
    qtbot.waitUntil(lambda: "deadline" in a._browser.toPlainText(), timeout=1000)
    a.finish()
    assert not a.streaming
    assert a.plain_text() == "**Situation:** we had a deadline."
    assert "▍" not in a._browser.toPlainText()
    w.copy_btn.click()
    assert clip.text() == "**Situation:** we had a deadline."
    a.clear()
    assert a.plain_text() == "" and a._browser.toPlainText() == ""


def test_status_without_key_is_config_required(qtbot, qapp, tmp_path):
    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    assert app.window.status_pill.report.status is Status.CONFIG_REQUIRED


def test_status_with_key_and_pause(qtbot, qapp, tmp_path, memory_keyring):
    secrets.set_api_key("sk-test1234567890")
    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    assert app.window.status_pill.report.status is Status.INITIALIZING
    app.window.pause_btn.click()
    assert app.paused and app.window.pause_btn.text() == "Resume"
    assert app.window.status_pill.report.status is Status.PAUSED
    app.window.pause_btn.click()
    assert not app.paused and app.window.pause_btn.text() == "Pause"


def test_privacy_toggle_persists(qtbot, qapp, tmp_path):
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path)
    qtbot.addWidget(app.window)
    app.window.privacy_btn.click()
    assert app.window.privacy_btn.text() == "PRIVACY ON"
    assert sm.load(path).display.privacy_mode is True


def test_settings_panel_saves_prompt(qtbot, qapp, tmp_path):
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path)
    qtbot.addWidget(app.window)
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    panel.saved.connect(app._on_settings_saved)
    prompt = next(s for s in panel.sections if isinstance(s, PromptSection))
    prompt.editor.setPlainText("Answer like a senior engineer.")
    panel.resize(600, 700)
    panel._save()
    assert app.settings.llm.system_prompt == "Answer like a senior engineer."
    saved = sm.load(path)
    assert saved.llm.system_prompt == "Answer like a senior engineer."
    assert saved.window.settings_panel_size == [600, 700]


def test_audio_section_selects_device_and_restarts_capture(qtbot, qapp, tmp_path):
    from interview_assistant.audio.capture import AudioCapture, SourceState
    from interview_assistant.ui.settings_panel import AudioSection
    from tests.fakes import World

    world = World()
    capture = AudioCapture(sm.Settings().audio, pa_factory=world.factory)
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path, capture=capture)
    qtbot.addWidget(app.window)
    capture.start()
    try:
        qtbot.waitUntil(lambda: all(s.state is SourceState.RUNNING
                                    for s in capture.status().values()), timeout=3000)
        qtbot.waitUntil(lambda: app.window.mic_meter._active, timeout=1000)
        panel = SettingsPanel(app.settings, app.window, capture=capture)
        qtbot.addWidget(panel)
        panel.saved.connect(app._on_settings_saved)
        audio = next(s for s in panel.sections if isinstance(s, AudioSection))
        items = [audio.mic_combo.itemText(i) for i in range(audio.mic_combo.count())]
        assert items == ["Windows default (Jack Mic (Realtek))", "Jack Mic (Realtek)",
                         "Headset Mic (USB)"]
        audio.mic_combo.setCurrentIndex(audio.mic_combo.findData("Headset Mic (USB)"))
        panel._save()
        assert sm.load(path).audio.mic_device == "Headset Mic (USB)"
        qtbot.waitUntil(lambda: capture.status()["mic"].device == "Headset Mic (USB)",
                        timeout=3000)
    finally:
        capture.stop()


def test_saved_device_not_connected_is_kept_in_list(qtbot):
    from interview_assistant.ui.settings_panel import AudioSection

    s = sm.Settings()
    s.audio.mic_device = "Old USB Mic"
    sec = AudioSection(None)
    qtbot.addWidget(sec)
    sec.load(s)
    assert sec.mic_combo.currentText() == "Old USB Mic (not connected)"
    sec.apply(s)
    assert s.audio.mic_device == "Old USB Mic"


def test_settings_panel_cancel_does_not_change(qtbot, qapp, tmp_path):
    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    before = app.settings.llm.system_prompt
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    next(s for s in panel.sections if isinstance(s, PromptSection)).editor.setPlainText("x")
    panel.reject()
    assert app.settings.llm.system_prompt == before


def _service(model=None):
    from pathlib import Path

    from interview_assistant.asr.service import TranscriptionService
    from tests.fakes import ready_manager

    return TranscriptionService(sm.Settings().asr, Path("."), manager=ready_manager(model))


def test_transcript_lines_reach_window_and_store(qtbot, qapp, tmp_path):
    from interview_assistant.asr.transcriber import Transcript

    app = App(qapp, sm.Settings(), tmp_path / "s.json", transcription=_service())
    qtbot.addWidget(app.window)
    app.transcription.transcript.emit(
        Transcript("loopback", "Why this company?", datetime(2026, 1, 1, 9, 0, 5), 1.5, 0.5, 1.1))
    app.transcription.transcript.emit(
        Transcript("mic", "Because of the team.", datetime(2026, 1, 1, 9, 0, 9), 1.2, 0.4, 0.9))
    text = app.window.transcript.toPlainText().replace("\xa0", " ")
    assert "09:00:05  Interviewer: Why this company?" in text
    assert "09:00:09  You: Because of the team." in text
    assert [s.source for s in app.transcript.snapshot()] == ["loopback", "mic"]
    app.window.clear_transcript_requested.emit()
    assert len(app.transcript) == 0 and app.window.transcript.toPlainText() == ""


def test_status_is_listening_only_when_everything_is_ready(qtbot, qapp, tmp_path,
                                                           memory_keyring):
    from interview_assistant.audio.capture import AudioCapture
    from tests.fakes import World

    secrets.set_api_key("sk-fake0000test1111beef")
    capture = AudioCapture(sm.Settings().audio, pa_factory=World().factory)
    app = App(qapp, sm.Settings(), tmp_path / "s.json", capture=capture,
              transcription=_service())
    qtbot.addWidget(app.window)
    assert app.window.status_pill.report.status is Status.INITIALIZING
    app.start()
    try:
        qtbot.waitUntil(lambda: app.window.status_pill.report.status is Status.LISTENING,
                        timeout=5000)
        assert all(c.ok for c in app.window.status_pill.report.checks)
        names = [c.name for c in app.window.status_pill.report.checks]
        assert names == ["DeepSeek API key", "Microphone", "Call audio", "Speech model",
                         "Transcriber"]
        app.set_paused(True)
        assert app.window.status_pill.report.status is Status.PAUSED
        assert app.transcription.status().paused
        app.set_paused(False)
        assert app.window.status_pill.report.status is Status.LISTENING
    finally:
        app.shutdown()


def test_model_download_progress_shows_in_status(qtbot, qapp, tmp_path, memory_keyring):
    from interview_assistant.asr.model_manager import ModelState, ModelStatus

    app = App(qapp, sm.Settings(), tmp_path / "s.json", transcription=_service())
    qtbot.addWidget(app.window)
    app.transcription.models._set(ModelStatus(ModelState.DOWNLOADING, "small.en", 0.37))
    app.refresh_health()
    report = app.window.status_pill.report
    assert report.status is Status.INITIALIZING  # shown even before the key is entered
    assert report.message == "downloading speech model 37%…"
    app.transcription.models._set(ModelStatus(ModelState.FAILED, "small.en", error="offline"))
    app.refresh_health()
    assert app.window.status_pill.report.status is Status.ERROR


def test_transcription_section_switches_model(qtbot, qapp, tmp_path):
    from interview_assistant.asr.model_manager import ModelState
    from interview_assistant.ui.settings_panel import TranscriptionSection

    path = tmp_path / "s.json"
    service = _service()
    app = App(qapp, sm.Settings(), path, transcription=service)
    qtbot.addWidget(app.window)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        panel = SettingsPanel(app.settings, app.window, transcription=service)
        qtbot.addWidget(panel)
        panel.saved.connect(app._on_settings_saved)
        sec = next(s for s in panel.sections if isinstance(s, TranscriptionSection))
        assert sec.model_combo.currentData() == "small.en"
        assert "small.en — ready" in sec.state.text()
        sec.model_combo.setCurrentIndex(sec.model_combo.findData("base.en"))
        sec.pause_ms.setValue(800)
        panel._save()
        saved = sm.load(path)
        assert saved.asr.model == "base.en" and saved.asr.endpoint_silence_ms == 800
        qtbot.waitUntil(lambda: service.models.model_name == "base.en", timeout=3000)
    finally:
        service.stop()


def test_stalled_mic_turns_red_then_recovers_and_switch_is_announced(qtbot, qapp, tmp_path,
                                                                      memory_keyring,
                                                                      monkeypatch):
    from interview_assistant.audio import capture as cap_mod
    from interview_assistant.audio.capture import AudioCapture
    from interview_assistant.audio.endpoints import EndpointSnapshot
    from interview_assistant.core import health
    from tests.fakes import FakeProbe, World

    monkeypatch.setattr(health, "FRAME_MAX_AGE_S", 0.3)
    monkeypatch.setattr(cap_mod, "GAP_TIMEOUT_S", 0.8)
    monkeypatch.setattr(cap_mod, "CHECK_INTERVAL_S", 0.05)
    monkeypatch.setattr(cap_mod, "BACKOFF_S", (0.3,))
    monkeypatch.setattr(cap_mod, "ENDPOINT_POLL_S", 0.05)
    secrets.set_api_key("sk-fake0000test1111beef")
    world, probe = World(), FakeProbe()
    capture = AudioCapture(sm.Settings().audio, pa_factory=world.factory, probe_factory=probe)
    app = App(qapp, sm.Settings(), tmp_path / "s.json", capture=capture,
              transcription=_service())
    qtbot.addWidget(app.window)
    app.health._timer.setInterval(50)
    seen = []
    app.health.changed.connect(lambda r: seen.append((r.status, r.message)))
    app.start()
    pill = app.window.status_pill
    try:
        qtbot.waitUntil(lambda: pill.report.status is Status.LISTENING, timeout=5000)
        next(s for s in world.live_streams() if s.device_index == 0).stalled = True
        qtbot.waitUntil(lambda: pill.report.status is Status.ERROR, timeout=3000)
        assert (Status.ERROR, "microphone not delivering audio") in seen
        qtbot.waitUntil(lambda: pill.report.status is Status.LISTENING, timeout=5000)
        assert (Status.ERROR, "reconnecting microphone and call audio…") in seen

        world.default_input = 1  # Windows default mic changes to the USB headset
        probe.snap = EndpointSnapshot(("spk",), ("usb",), probe.snap.active | {"usb"})
        qtbot.waitUntil(lambda: pill.report.status is Status.LISTENING
                        and pill.report.message == "microphone switched to Headset Mic (USB)",
                        timeout=5000)
    finally:
        app.shutdown()


def test_dead_asr_worker_is_restarted(qtbot, qapp, tmp_path):
    service = _service()
    app = App(qapp, sm.Settings(), tmp_path / "s.json", transcription=service)
    qtbot.addWidget(app.window)
    service.start()
    try:
        service._worker.stop()  # simulate the thread dying
        assert not service._worker.thread_running
        app._health_tick()
        assert service._worker.thread_running
    finally:
        service.stop()
