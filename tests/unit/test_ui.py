from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtGui import QGuiApplication

from interview_assistant.app import App
from interview_assistant.config import secrets
from interview_assistant.config import settings as sm
from interview_assistant.core.health import Status
from interview_assistant.ui.main_window import MainWindow
from interview_assistant.ui.settings_panel import (
    DisplaySection,
    PromptSection,
    SettingsPanel,
)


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
    assert app.paused and app.window.pause_btn.isChecked()
    assert app.window.icon_name("pause") == "play"
    assert app.window.status_pill.report.status is Status.PAUSED
    app.window.pause_btn.click()
    assert not app.paused and not app.window.pause_btn.isChecked()
    assert app.window.icon_name("pause") == "pause"


def test_compact_toggle_switches_layout_and_persists(qtbot, qapp, tmp_path):
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path)
    w = app.window
    qtbot.addWidget(w)
    w.show()
    w.transcript.append_segment("loopback", datetime(2026, 1, 1, 10, 0, 0), "First question?")
    w.answer.begin()
    w.answer.append_delta("Kept answer.")
    w.answer.finish()
    w.resize(500, 760)
    normal_size = w.size()

    w.compact_btn.click()
    assert w.compact and w.compact_btn.isChecked()
    flags = w.windowFlags()
    assert flags & Qt.WindowType.FramelessWindowHint
    assert flags & Qt.WindowType.WindowStaysOnTopHint
    assert abs(w.windowOpacity() - 0.9) < 0.01
    assert w.isVisible() and w.grip.isVisible()
    assert w.regen_btn.text() == "" and w.suggest_btn.text() == ""  # icon buttons
    assert not w.answer._title.isVisible()  # no "Suggested answer" title in compact
    qtbot.waitUntil(lambda: 0 < w.splitter.sizes()[0] < 200)  # starts at a few lines
    assert "First question?" in w.transcript.toPlainText()
    assert w.answer.plain_text() == "Kept answer."
    saved = sm.load(path)
    assert saved.display.compact_mode is True
    assert saved.window.geometry  # the full window's geometry was remembered

    w.resize(360, 300)
    w.compact_btn.click()
    assert not w.compact
    assert not w.windowFlags() & Qt.WindowType.FramelessWindowHint
    assert not w.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
    assert w.windowOpacity() == 1.0 and not w.grip.isVisible()
    assert w.regen_btn.text() == "" and not w.regen_btn.icon().isNull()
    assert w.answer._title.isVisible()
    assert w.size() == normal_size  # each mode keeps its own size
    saved = sm.load(path)
    assert saved.display.compact_mode is False and saved.window.compact_geometry


def test_compact_mode_restored_on_start(qtbot, qapp, tmp_path):
    s = sm.Settings()
    s.display.compact_mode = True
    s.display.opacity = 0.6
    app = App(qapp, s, tmp_path / "s.json")
    qtbot.addWidget(app.window)
    assert app.window.compact
    assert abs(app.window.windowOpacity() - 0.6) < 0.01
    assert app.window.width() <= 400  # default compact size, not the full window


def test_compact_pause_label_and_copy_feedback(qtbot, qapp, tmp_path, monkeypatch):
    clip = FakeClipboard()
    monkeypatch.setattr(QGuiApplication, "clipboard", staticmethod(lambda: clip))
    w = MainWindow()
    qtbot.addWidget(w)
    w.set_window_mode(True, 0.8, False)
    w.set_paused(True)
    assert w.icon_name("pause") == "play" and w.pause_btn.text() == ""
    w.set_paused(False)
    assert w.icon_name("pause") == "pause"
    w.answer.begin()
    w.answer.append_delta("x")
    w.answer.finish()
    w.copy_btn.click()
    assert w.icon_name("copy") == "check"
    qtbot.waitUntil(lambda: w.icon_name("copy") == "copy", timeout=2000)
    w.set_window_mode(False, 0.8, True)
    assert w.windowFlags() & Qt.WindowType.WindowStaysOnTopHint  # on-top for the full window
    assert w.windowOpacity() == 1.0  # opacity applies to compact only
    assert w.icon_name("copy") == "copy"


def test_display_section_applies_live(qtbot, qapp, tmp_path):
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path)
    qtbot.addWidget(app.window)
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    panel.saved.connect(app._on_settings_saved)
    disp = next(s for s in panel.sections if isinstance(s, DisplaySection))
    assert disp.opacity_lbl.text() == "90%"
    disp.compact.setChecked(True)
    disp.opacity.setValue(55)
    disp.font_size.setValue(12)
    panel._save()
    assert app.window.compact
    assert abs(app.window.windowOpacity() - 0.55) < 0.01
    saved = sm.load(path)
    assert saved.display.compact_mode and saved.display.font_size == 12
    assert abs(saved.display.opacity - 0.55) < 1e-9


def test_settings_panel_saves_prompt(qtbot, qapp, tmp_path):
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path)
    qtbot.addWidget(app.window)
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    panel.saved.connect(app._on_settings_saved)
    prompt = next(s for s in panel.sections if isinstance(s, PromptSection))
    prompt.editor.setPlainText("Answer like a senior engineer.")
    panel.resize(800, 700)
    panel._save()
    assert app.settings.llm.system_prompt == "Answer like a senior engineer."
    saved = sm.load(path)
    assert saved.llm.system_prompt == "Answer like a senior engineer."
    assert saved.window.settings_panel_size == [800, 700]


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
        assert "In use now: small.en, ready" in sec.state.text()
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


# --- phase 5: suggested answers -----------------------------------------------------------------
def _llm_app(qapp, tmp_path, sdk, with_transcript=True):
    from interview_assistant.asr.transcriber import Transcript
    from interview_assistant.llm.worker import LlmWorker
    from tests.fakes import fake_client_factory

    app = App(qapp, sm.Settings(), tmp_path / "s.json", transcription=_service(),
              llm=LlmWorker(fake_client_factory(sdk)))
    if with_transcript:
        app.transcription.transcript.emit(Transcript(
            "loopback", "What is your biggest strength?", datetime.now(), 2.0, 0.5, 1.0))
    return app


def test_suggest_streams_answer_from_transcript(qtbot, qapp, tmp_path, memory_keyring):
    from tests.fakes import FakeSdk

    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk(["**Strength:** I simplify hard problems."], delay=0.01)
    app = _llm_app(qapp, tmp_path, sdk)
    qtbot.addWidget(app.window)
    app.window.suggest_btn.click()
    assert app.window.answer.streaming
    qtbot.waitUntil(lambda: not app.window.answer.streaming, timeout=3000)
    assert app.window.answer.plain_text() == "**Strength:** I simplify hard problems."
    req = sdk.requests[0]
    assert req["model"] == "deepseek-flash"
    assert req["messages"][0]["content"] == app.settings.llm.system_prompt
    assert "Interviewer: What is your biggest strength?" in req["messages"][1]["content"]
    assert req["extra_body"] == {"thinking": {"type": "disabled"}}  # fast path by default
    assert req["temperature"] == app.settings.llm.temperature

    app.window.regen_btn.click()
    qtbot.waitUntil(lambda: len(sdk.requests) == 2 and not app.window.answer.streaming,
                    timeout=3000)
    assert sdk.requests[1]["messages"][1]["content"].endswith(
        "**Strength:** I simplify hard problems.")


def test_suggest_without_transcript_or_key_explains(qtbot, qapp, tmp_path, memory_keyring):
    from tests.fakes import FakeSdk

    sdk = FakeSdk()
    app = _llm_app(qapp, tmp_path, sdk, with_transcript=False)
    qtbot.addWidget(app.window)
    app.suggest()
    assert "API key not set" in app.window.answer._error.text()
    secrets.set_api_key("sk-fake0000test1111beef")
    app.suggest()
    assert "Nothing has been transcribed yet" in app.window.answer._error.text()
    assert sdk.requests == []


def test_balance_error_shows_banner_keeps_status(qtbot, qapp, tmp_path, memory_keyring):
    from tests.fakes import FakeSdk, api_error

    secrets.set_api_key("sk-fake0000test1111beef")
    app = _llm_app(qapp, tmp_path, FakeSdk([api_error(402)]))
    qtbot.addWidget(app.window)
    app.suggest()
    qtbot.waitUntil(lambda: app.window.answer._error.isVisibleTo(app.window), timeout=3000)
    assert "balance is empty" in app.window.answer._error.text()
    assert not app.key_rejected


def test_rejected_key_turns_status_red_until_key_changes(qtbot, qapp, tmp_path,
                                                         memory_keyring):
    from tests.fakes import FakeSdk, api_error

    secrets.set_api_key("sk-fake0000test1111beef")
    app = _llm_app(qapp, tmp_path, FakeSdk([api_error(401), api_error(401)]))
    qtbot.addWidget(app.window)
    app.suggest()
    qtbot.waitUntil(lambda: app.key_rejected, timeout=3000)
    report = app.window.status_pill.report
    assert report.status is Status.ERROR and "DeepSeek rejected the API key" in report.message
    app._on_settings_saved(sm.Settings())  # saved without changing the key: still rejected
    assert app.key_rejected
    secrets.set_api_key("sk-fake0000test2222beef")
    app._on_settings_saved(sm.Settings())
    assert not app.key_rejected
    app.suggest()  # rejected again, then another provider becomes current
    qtbot.waitUntil(lambda: app.key_rejected, timeout=3000)
    claude = sm.Settings()
    claude.llm.provider = "claude"
    secrets.set_llm_key("claude", "sk-ant-fake0000test")
    app._on_settings_saved(claude)
    assert not app.key_rejected


def test_clear_cancels_streaming(qtbot, qapp, tmp_path, memory_keyring):
    from tests.fakes import FakeSdk

    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk(["word " * 60], delay=0.02)
    app = _llm_app(qapp, tmp_path, sdk)
    qtbot.addWidget(app.window)
    app.suggest()
    qtbot.waitUntil(lambda: app.window.answer.plain_text() != "", timeout=3000)
    app.window.clear_btn.click()
    qtbot.wait(150)
    assert app.window.answer.plain_text() == "" and not app.window.answer.streaming
    qtbot.waitUntil(lambda: sdk.streams[0].closed, timeout=2000)


def test_api_section_saves_key_and_tests_connection(qtbot, qapp, tmp_path, memory_keyring):
    from interview_assistant.llm.worker import LlmWorker
    from interview_assistant.ui.settings_panel import ApiSection
    from tests.fakes import FakeSdk, fake_client_factory

    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk(models=("deepseek-flash", "deepseek-v4-pro", "deepseek-new"),
                  balance={"is_available": False,
                           "balance_infos": [{"currency": "USD", "total_balance": "0.00"}]})
    sec = ApiSection(LlmWorker(fake_client_factory(sdk)))
    qtbot.addWidget(sec)
    s = sm.Settings()
    sec.load(s)
    from PySide6.QtWidgets import QLineEdit

    assert sec.key_edit.echoMode() is QLineEdit.EchoMode.Password
    sec.show_key.setChecked(True)
    assert sec.key_edit.echoMode() is QLineEdit.EchoMode.Normal
    sec.test_btn.click()
    qtbot.waitUntil(lambda: sec.test_btn.isEnabled(), timeout=3000)
    assert "Connected" in sec.result.text() and "USD 0.00" in sec.result.text()
    assert "balance is empty" in sec.result.text()
    models = [sec.model_combo.itemText(i) for i in range(sec.model_combo.count())]
    assert "deepseek-new" in models
    sec.model_combo.setCurrentText("deepseek-v4-pro")
    sec.key_edit.setText("  sk-fake0000test2222beef ")
    sec.context_min.setValue(5)
    sec.apply(s)
    assert s.llm.model == "deepseek-v4-pro" and s.llm.context_minutes == 5
    assert secrets.get_api_key() == "sk-fake0000test2222beef"
    assert "sk-" not in sm.Settings.to_dict(s).__repr__()
    sec.reset_defaults()
    assert sec.model_combo.currentText() == "deepseek-flash"
    assert sec.key_edit.text().strip() == "sk-fake0000test2222beef"  # key kept


def test_api_section_test_failure(qtbot, memory_keyring):
    from interview_assistant.llm.worker import LlmWorker
    from interview_assistant.ui.settings_panel import ApiSection
    from tests.fakes import FakeSdk, api_error, fake_client_factory

    sec = ApiSection(LlmWorker(fake_client_factory(FakeSdk(list_error=api_error(401)))))
    qtbot.addWidget(sec)
    sec.load(sm.Settings())
    sec.test_btn.click()
    assert sec.result.text() == "✗ Enter an API key first."
    sec.key_edit.setText("sk-fake0000test1111beef")
    sec.test_btn.click()
    qtbot.waitUntil(lambda: sec.test_btn.isEnabled(), timeout=3000)
    assert sec.result.text().startswith("✗ DeepSeek rejected the API key")


# --- phase 6: global hotkeys ---------------------------------------------------------------------
HK = {"suggest": "Ctrl+Alt+Shift+F13", "toggle_pause": "Ctrl+Alt+Shift+F14",
      "regenerate": "Ctrl+Alt+Shift+F15", "toggle_window": "Ctrl+Alt+Shift+F16",
      "clear_answer": "Ctrl+Alt+Shift+F17", "save_interview": "Ctrl+Alt+Shift+F21"}


def test_hotkeys_drive_the_app(qtbot, qapp, tmp_path, memory_keyring):
    from tests.unit.test_hotkeys import press

    s = sm.Settings()
    s.hotkeys = dict(HK)
    app = App(qapp, s, tmp_path / "s.json", transcription=_service())
    qtbot.addWidget(app.window)
    app.window.show()
    app._register_hotkeys()
    try:
        assert "Ctrl+Alt+Shift+F13" in app.window.suggest_btn.toolTip()
        press(app.hotkeys, "toggle_pause")
        qtbot.waitUntil(lambda: app.paused, timeout=2000)
        assert app.window.pause_btn.isChecked()
        press(app.hotkeys, "toggle_pause")
        qtbot.waitUntil(lambda: not app.paused, timeout=2000)

        press(app.hotkeys, "suggest")  # no key stored: explains instead of calling the API
        qtbot.waitUntil(lambda: "API key not set" in app.window.answer._error.text(),
                        timeout=2000)
        press(app.hotkeys, "clear_answer")
        qtbot.waitUntil(lambda: app.window.answer._error.isHidden(), timeout=2000)

        press(app.hotkeys, "toggle_window")
        qtbot.waitUntil(lambda: app.window.isMinimized(), timeout=2000)
        press(app.hotkeys, "toggle_window")
        qtbot.waitUntil(lambda: not app.window.isMinimized(), timeout=2000)
    finally:
        app.hotkeys.close()


def test_hotkey_taken_by_another_app_is_announced(qtbot, qapp, tmp_path, memory_keyring):
    from interview_assistant.core.hotkeys import HotkeyManager

    other = HotkeyManager()
    other.apply({"suggest": HK["suggest"]})
    s = sm.Settings()
    s.hotkeys = dict(HK)
    app = App(qapp, s, tmp_path / "s.json", transcription=_service())
    qtbot.addWidget(app.window)
    try:
        app._register_hotkeys()
        assert app.hotkeys.errors == {"suggest": "already used by another app"}
        notice = app._health_inputs().notice
        assert notice.startswith("hotkey Ctrl+Alt+Shift+F13 unavailable: already used")
        assert app.window.suggest_btn.toolTip() == "Suggest an answer"  # no stale hint
    finally:
        app.hotkeys.close()
        other.close()


def test_hotkeys_section_validates_and_saves(qtbot, qapp, tmp_path):
    from PySide6.QtGui import QKeySequence

    from interview_assistant.core.hotkeys import HotkeyManager
    from interview_assistant.ui.settings_panel import HotkeysSection

    other = HotkeyManager()
    other.apply({"suggest": "Ctrl+Alt+Shift+F18"})
    mine = HotkeyManager()
    try:
        sec = HotkeysSection(mine)
        qtbot.addWidget(sec)
        s = sm.Settings()
        s.hotkeys = dict(HK)  # not the defaults: a running copy of the app may hold those
        sec.load(s)
        assert sec.values() == s.hotkeys
        assert not sec.has_problems()

        def set_key(action, text):
            sec.edits[action].setKeySequence(QKeySequence.fromString(text))

        set_key("regenerate", HK["suggest"])  # same as Suggest
        assert sec.problems["regenerate"].text() == "same as “Suggest answer”"
        set_key("regenerate", "Shift+R")
        assert sec.problems["regenerate"].text().startswith("needs Ctrl, Alt or Win")
        set_key("regenerate", "Ctrl+Alt+Shift+F18")  # held by the other app
        assert sec.problems["regenerate"].text() == "already used by another app"
        set_key("regenerate", "Ctrl+Alt+Shift+F19")
        assert not sec.has_problems()
        sec.edits["clear_answer"].clear()  # turned off
        sec.apply(s)
        assert s.hotkeys["regenerate"] == "Ctrl+Alt+Shift+F19"
        assert s.hotkeys["clear_answer"] == ""
        sec.reset_defaults()
        assert sec.values()["regenerate"] == "Ctrl+Shift+R"
    finally:
        mine.close()
        other.close()


def test_changed_hotkeys_are_reregistered_on_save(qtbot, qapp, tmp_path, memory_keyring):
    s = sm.Settings()
    s.hotkeys = dict(HK)
    app = App(qapp, s, tmp_path / "s.json", transcription=_service())
    qtbot.addWidget(app.window)
    app._started = True  # as after start(), without opening audio
    app._register_hotkeys()
    try:
        new = sm.Settings()
        new.hotkeys = {**HK, "suggest": "Ctrl+Alt+Shift+F20"}
        app._on_settings_saved(new)
        assert app.hotkeys._combos["suggest"] == (0x7, 0x83)  # Ctrl+Alt+Shift, F20
        assert app.hotkeys.is_available("Ctrl+Alt+Shift+F13") == ""  # old one released
    finally:
        app.hotkeys.close()


def test_resume_after_sleep_reopens_audio_and_forgets_old_speech(qtbot, qapp, tmp_path,
                                                                 monkeypatch):
    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    calls = []
    monkeypatch.setattr(app.capture, "refresh", lambda: calls.append("refresh"))
    monkeypatch.setattr(app.transcription, "reset_audio", lambda: calls.append("reset"))
    monkeypatch.setattr(app.transcription, "ensure_running", lambda: False)
    app._health_tick()
    assert calls == []  # a normal 1 s tick
    app._last_tick_wall -= 120  # the timer was silent for 2 minutes: the PC slept
    app._health_tick()
    assert calls == ["reset", "refresh"]
    assert "sleep" in app._health_inputs().notice
