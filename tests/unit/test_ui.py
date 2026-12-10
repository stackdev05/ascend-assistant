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


def test_settings_panel_cancel_does_not_change(qtbot, qapp, tmp_path):
    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    before = app.settings.llm.system_prompt
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    next(s for s in panel.sections if isinstance(s, PromptSection)).editor.setPlainText("x")
    panel.reject()
    assert app.settings.llm.system_prompt == before
