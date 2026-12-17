"""Saved system prompts: settings model, migration and Settings → Prompts."""

import pytest
from PySide6.QtWidgets import QInputDialog, QMessageBox

from interview_assistant.config import settings as sm
from interview_assistant.config.defaults import DEFAULT_SYSTEM_PROMPT
from interview_assistant.ui.settings_panel import PromptSection, SettingsPanel


def two_prompts() -> sm.Settings:
    s = sm.Settings()
    s.llm.prompts = [*sm.default_prompts(), {"name": "Backend role", "text": "I am a backend dev."}]
    s.llm.current_prompt = "Backend role"
    sm.normalize_prompts(s.llm)
    return s


def page(qtbot, settings=None) -> PromptSection:
    sec = PromptSection()
    qtbot.addWidget(sec)
    sec.load(settings or sm.Settings())
    return sec


def get_text(value, ok=True):
    return staticmethod(lambda *a, **k: (value, ok))


def answer(choice, asked=None):
    def question(parent, title, text, *rest):
        if asked is not None:
            asked.append(text)
        return choice
    return staticmethod(question)


# --- settings model -----------------------------------------------------------------------------
def test_defaults_have_one_current_default_prompt():
    llm = sm.Settings().llm
    assert llm.prompts == [{"name": "Default", "text": DEFAULT_SYSTEM_PROMPT}]
    assert llm.current_prompt == "Default" and llm.system_prompt == DEFAULT_SYSTEM_PROMPT


def test_a_customized_prompt_from_an_older_version_is_kept_as_current():
    s = sm.Settings.from_dict({"llm": {"system_prompt": "I am a data engineer."}})
    assert [p["name"] for p in s.llm.prompts] == ["My prompt", "Default"]
    assert s.llm.current_prompt == "My prompt"
    assert s.llm.system_prompt == "I am a data engineer."
    old_default = sm.Settings.from_dict({"llm": {"system_prompt": DEFAULT_SYSTEM_PROMPT}})
    assert old_default.llm.prompts == sm.default_prompts()


def test_prompts_are_cleaned_when_loaded():
    s = sm.Settings.from_dict({"llm": {
        "prompts": [{"name": "  Backend\n role ", "text": "A"},
                    {"name": "backend ROLE", "text": "B"},
                    {"name": "", "text": "C"}, {"name": "No text"}, "junk",
                    {"name": "Empty", "text": "   "}],
        "current_prompt": "BACKEND role", "system_prompt": "stale"}})
    assert s.llm.prompts == [{"name": "Backend role", "text": "A"},
                             {"name": "Empty", "text": "   "}]
    assert s.llm.current_prompt == "Backend role" and s.llm.system_prompt == "A"
    unknown = sm.Settings.from_dict({"llm": {"prompts": [{"name": "X", "text": "x"}],
                                             "current_prompt": "Gone"}})
    assert unknown.llm.current_prompt == "X" and unknown.llm.system_prompt == "x"
    empty = sm.Settings.from_dict({"llm": {"prompts": [{"name": "E", "text": ""}],
                                           "current_prompt": "E"}})
    assert empty.llm.system_prompt == DEFAULT_SYSTEM_PROMPT  # never send an empty prompt
    none_left = sm.Settings.from_dict({"llm": {"prompts": []}})
    assert none_left.llm.prompts == sm.default_prompts()


def test_prompt_names():
    prompts = [{"name": "New prompt", "text": ""}, {"name": "New prompt 2", "text": ""}]
    assert sm.unique_prompt_name(prompts, "new PROMPT") == "new PROMPT 3"
    assert sm.unique_prompt_name(prompts, "Other") == "Other"
    assert sm.clean_prompt_name(" a\tb \n c ") == "a b c"
    long = sm.unique_prompt_name([{"name": "x" * 60, "text": ""}], "x" * 80)
    assert len(long) == sm.PROMPT_NAME_MAX and long.endswith(" 2")


def test_prompts_survive_a_save_and_load(tmp_path):
    s = two_prompts()
    sm.save(s, tmp_path / "s.json")
    back = sm.load(tmp_path / "s.json")
    assert back.llm.prompts == s.llm.prompts and back.llm.current_prompt == "Backend role"
    assert back.llm.system_prompt == "I am a backend dev."


# --- Settings → Prompts ---------------------------------------------------------------------
def test_list_marks_the_current_prompt_and_shows_the_selected_one(qtbot):
    sec = page(qtbot, two_prompts())
    assert sec.names() == ["Default", "Backend role"]
    assert sec.list.currentRow() == 1  # opens on the current prompt
    assert sec.editor.toPlainText() == "I am a backend dev."
    assert sec.list.item(1).font().bold() and not sec.list.item(0).font().bold()
    assert not sec.current_badge.isHidden() and sec.current_btn.isHidden()
    sec.list.setCurrentRow(0)  # view another prompt
    assert sec.editor.toPlainText() == DEFAULT_SYSTEM_PROMPT
    assert sec.current_badge.isHidden() and not sec.current_btn.isHidden()
    assert sec.current_name == "Backend role"  # viewing doesn't change the current one
    assert "tokens" in sec.info_lbl.text()


def test_edit_and_set_as_current(qtbot):
    s = two_prompts()
    sec = page(qtbot, s)
    sec.list.setCurrentRow(0)
    sec.editor.setPlainText("Edited default.")
    sec.list.setCurrentRow(1)
    sec.editor.setPlainText("Edited backend.")
    sec.list.setCurrentRow(0)
    assert sec.editor.toPlainText() == "Edited default."  # edits are kept per prompt
    sec.current_btn.click()
    assert sec.current_name == "Default" and sec.list.item(0).font().bold()
    sec.apply(s)
    assert s.llm.current_prompt == "Default" and s.llm.system_prompt == "Edited default."
    assert s.llm.prompts[1] == {"name": "Backend role", "text": "Edited backend."}


def test_double_click_sets_current(qtbot):
    sec = page(qtbot, two_prompts())
    sec.list.itemDoubleClicked.emit(sec.list.item(0))
    assert sec.current_name == "Default"


def test_new_prompt_is_named_and_empty(qtbot, monkeypatch):
    sec = page(qtbot)
    monkeypatch.setattr(QInputDialog, "getText", get_text("  Frontend   role "))
    sec.new_btn.click()
    assert sec.names() == ["Default", "Frontend role"] and sec.list.currentRow() == 1
    assert sec.editor.toPlainText() == "" and sec.current_name == "Default"
    sec.current_btn.click()
    assert "default instructions are sent" in sec.info_lbl.text()
    s = sm.Settings()
    sec.apply(s)
    assert s.llm.current_prompt == "Frontend role"
    assert s.llm.system_prompt == DEFAULT_SYSTEM_PROMPT  # empty -> built-in default is sent


def test_names_must_be_unique_and_not_empty(qtbot, monkeypatch):
    sec = page(qtbot, two_prompts())
    warnings = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a: warnings.append(a[2])))
    monkeypatch.setattr(QInputDialog, "getText", get_text("BACKEND ROLE"))
    sec.new_btn.click()
    assert "already exists" in warnings[-1] and len(sec.names()) == 2
    monkeypatch.setattr(QInputDialog, "getText", get_text("   "))
    sec.new_btn.click()
    assert "Enter a name" in warnings[-1] and len(sec.names()) == 2
    monkeypatch.setattr(QInputDialog, "getText", get_text("Anything", ok=False))
    sec.new_btn.click()
    assert len(sec.names()) == 2 and len(warnings) == 2  # cancelled quietly


def test_rename_follows_the_current_prompt(qtbot, monkeypatch):
    sec = page(qtbot, two_prompts())
    monkeypatch.setattr(QInputDialog, "getText", get_text("backend ROLE"))  # case-only rename
    sec.rename_btn.click()
    assert sec.names() == ["Default", "backend ROLE"] and sec.current_name == "backend ROLE"
    s = sm.Settings()
    sec.apply(s)
    assert s.llm.current_prompt == "backend ROLE" and s.llm.system_prompt == "I am a backend dev."


def test_duplicate_copies_the_text_under_a_new_name(qtbot):
    sec = page(qtbot, two_prompts())
    sec.duplicate_btn.click()
    sec.duplicate_btn.click()  # duplicates the copy, which is now selected
    assert sec.names() == ["Default", "Backend role", "Backend role copy",
                           "Backend role copy copy"]
    assert sec.editor.toPlainText() == "I am a backend dev."
    assert sec.current_name == "Backend role"


def test_delete_asks_and_hands_current_to_the_next_prompt(qtbot, monkeypatch):
    s = two_prompts()
    s.llm.prompts.append({"name": "Third", "text": "3"})
    sec = page(qtbot, s)
    assert sec.list.currentRow() == 1
    asked = []
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.No, asked))
    sec.delete_btn.click()
    assert len(sec.names()) == 3 and "“Third” becomes current" in asked[0]
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.Yes))
    sec.delete_btn.click()
    assert sec.names() == ["Default", "Third"] and sec.current_name == "Third"
    sec.list.setCurrentRow(1)
    sec.delete_btn.click()  # the last row: the previous one takes over
    assert sec.names() == ["Default"] and sec.current_name == "Default"
    assert not sec.delete_btn.isEnabled()  # at least one prompt always remains
    sec.delete_selected()
    assert sec.names() == ["Default"]


def test_reset_restores_the_default_prompt_and_keeps_the_others(qtbot, monkeypatch):
    s = two_prompts()
    s.llm.prompts[0]["text"] = "changed"
    sec = page(qtbot, s)
    sec.reset_defaults()
    assert sec.names() == ["Default", "Backend role"] and sec.current_name == "Default"
    assert sec.editor.toPlainText() == DEFAULT_SYSTEM_PROMPT
    monkeypatch.setattr(QMessageBox, "question", answer(QMessageBox.StandardButton.Yes))
    sec.list.setCurrentRow(0)
    sec.delete_btn.click()
    sec.reset_defaults()  # brings back a deleted Default
    assert sec.names() == ["Default", "Backend role"] and sec.current_name == "Default"


def test_reset_button_explains_what_it_does_on_each_page(qtbot):
    panel = SettingsPanel(sm.Settings())
    qtbot.addWidget(panel)
    panel.show_section("Prompts")
    assert "other prompts are kept" in panel.reset_btn.toolTip()
    panel.show_section("API")
    assert "API keys are kept" in panel.reset_btn.toolTip()
    panel.show_section("Usage")
    assert not panel.reset_btn.isEnabled()


def test_remembered_old_page_title_opens_prompts(qtbot):
    s = sm.Settings()
    s.window.settings_panel_section = "System Prompt"
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    assert isinstance(panel.current_section, PromptSection)


def test_long_names_do_not_widen_the_page(qtbot):
    s = sm.Settings()
    s.llm.prompts.append({"name": "W" * 60, "text": "x"})
    s.llm.current_prompt = "W" * 60
    sm.normalize_prompts(s.llm)
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    panel.show_section("Prompts")
    panel.show()
    panel.resize(760, 520)
    qtbot.wait(30)
    page_ = panel.pages.currentWidget()
    assert page_.widget().minimumSizeHint().width() <= page_.viewport().width()


# --- in the app -----------------------------------------------------------------------------
def test_current_prompt_is_sent_and_saved(qtbot, qapp, tmp_path, memory_keyring):
    from datetime import datetime

    from interview_assistant.app import App
    from interview_assistant.asr.transcriber import Transcript
    from interview_assistant.config import secrets
    from interview_assistant.llm.worker import LlmWorker
    from tests.fakes import FakeSdk, fake_client_factory
    from tests.unit.test_ui import _service

    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk(["Answer."])
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path, transcription=_service(),
              llm=LlmWorker(fake_client_factory(sdk)))
    qtbot.addWidget(app.window)
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    panel.saved.connect(app._on_settings_saved)
    sec = next(s for s in panel.sections if isinstance(s, PromptSection))
    sec.duplicate_btn.click()
    sec.editor.setPlainText("I am applying for a staff role.")
    sec.current_btn.click()
    panel._save()
    assert sm.load(path).llm.current_prompt == "Default copy"
    app.transcription.transcript.emit(Transcript(
        "loopback", "Why this company?", datetime.now(), 2.0, 0.5, 1.0))
    app.window.suggest_btn.click()
    qtbot.waitUntil(lambda: sdk.requests and not app.window.answer.streaming, timeout=3000)
    assert sdk.requests[0]["messages"][0]["content"] == "I am applying for a staff role."


def test_cancel_discards_prompt_changes(qtbot, qapp, tmp_path, monkeypatch):
    from interview_assistant.app import App

    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    sec = next(s for s in panel.sections if isinstance(s, PromptSection))
    monkeypatch.setattr(QInputDialog, "getText", get_text("Throwaway"))
    sec.new_btn.click()
    sec.current_btn.click()
    panel.reject()
    assert [p["name"] for p in app.settings.llm.prompts] == ["Default"]
    assert app.settings.llm.current_prompt == "Default"


@pytest.fixture(autouse=True)
def _no_real_dialogs(monkeypatch):
    """A test that forgets to answer a dialog fails instead of hanging."""
    def boom(*a, **k):
        raise AssertionError("unexpected dialog")
    monkeypatch.setattr(QInputDialog, "getText", staticmethod(boom))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(boom))
