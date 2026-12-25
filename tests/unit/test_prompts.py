"""Saved prompts (the user message): settings model, migration and Settings → Prompts."""

import hashlib

import pytest
from PySide6.QtWidgets import QInputDialog, QMessageBox

from ascend_assistant.config import settings as sm
from ascend_assistant.config.defaults import SYSTEM_PROMPT
from ascend_assistant.ui.settings_panel import PromptSection, SettingsPanel


def two_prompts() -> sm.Settings:
    s = sm.Settings()
    s.llm.prompts = [*sm.default_prompts(),
                     sm.new_prompt("Backend role", resume="I am a backend dev.", use_resume=True)]
    s.llm.current_prompt = "Backend role"
    sm.normalize_prompts(s.llm)
    return s


def page(qtbot, settings=None) -> PromptSection:
    sec = PromptSection()
    qtbot.addWidget(sec)
    sec.load(settings or sm.Settings())
    return sec


def shown(sec) -> list[str]:
    fields = [k for k, editor in sec.editors.items() if not editor.isHidden()]
    assert fields == [k for k, check in sec.checks.items() if check.isChecked()]
    return fields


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
    assert llm.prompts == [{"name": "Default", "job_description": "", "resume": "",
                            "proposal": "", "use_job_description": False, "use_resume": False,
                            "use_proposal": False}]
    assert llm.current_prompt == "Default" and sm.current_prompt(llm) is llm.prompts[0]


def test_the_system_prompt_is_the_supplied_text():
    # The hash catches accidental edits, such as a broken "\\" line join.
    digest = hashlib.sha256(SYSTEM_PROMPT.strip().encode()).hexdigest()
    assert digest == "9991ae61a31d6f0dc637e30eb766b3a91caacf7b976187c1a6bdd8fe2c08e966"


@pytest.fixture
def old_default(monkeypatch):
    text = "The default system prompt of 1.1.0."
    monkeypatch.setattr(sm, "OLD_SYSTEM_PROMPT_HASH", hashlib.sha256(text.encode()).hexdigest())
    return text


def test_untouched_system_prompts_from_older_versions_are_dropped(old_default):
    for text in (old_default + "\n", SYSTEM_PROMPT, "  "):
        s = sm.Settings.from_dict({"schema_version": 1, "llm": {
            "prompts": [{"name": "Default", "text": text}], "current_prompt": "Default",
            "system_prompt": text}})
        assert s.llm.prompts == sm.default_prompts()
        single = sm.Settings.from_dict({"llm": {"system_prompt": text}})
        assert single.llm.prompts == sm.default_prompts()


def test_edited_system_prompts_from_older_versions_are_kept_but_not_sent(old_default):
    kept = "I am a data engineer."
    s = sm.Settings.from_dict({"schema_version": 1, "llm": {
        "prompts": [{"name": "Default", "text": old_default},
                    {"name": "Data", "text": "I am a data engineer."}],
        "current_prompt": "Data", "system_prompt": "I am a data engineer."}})
    assert s.llm.prompts == [*sm.default_prompts(), sm.new_prompt("Data", resume=kept)]
    assert s.llm.current_prompt == "Data" and s.schema_version == sm.SCHEMA_VERSION
    assert sm.Settings.from_dict(s.to_dict()) == s  # converted once
    single = sm.Settings.from_dict({"llm": {"system_prompt": "I am a data engineer."}})
    assert single.llm.prompts == [sm.new_prompt("My prompt", resume=kept), *sm.default_prompts()]
    assert single.llm.current_prompt == "My prompt"


@pytest.mark.parametrize("prompts", [
    None, "junk", [], ["junk", {"resume": "x"}, {"name": 3, "resume": "x"}, {"name": " "}],
    [{"name": "Default", "text": None}], [{"name": "Default", "resume": 5, "use_proposal": "yes"}]])
def test_damaged_prompt_lists_still_load(prompts):
    s = sm.Settings.from_dict({"llm": {"prompts": prompts}})
    assert s.llm.prompts == sm.default_prompts()


def test_prompts_are_cleaned_when_loaded():
    s = sm.Settings.from_dict({"llm": {
        "prompts": [{"name": "  Backend\n role ", "resume": " A\n", "extra": 1},
                    {"name": "backend ROLE", "resume": "B"},
                    {"name": "Off", "resume": "C", "use_resume": False, "message": "old"}],
        "current_prompt": "BACKEND role"}})
    assert s.llm.prompts == [
        sm.new_prompt("Backend role", resume="A", use_resume=True),  # on: it has a text
        sm.new_prompt("Off", resume="C")]
    assert s.llm.current_prompt == "Backend role"
    unknown = sm.Settings.from_dict({"llm": {"prompts": [{"name": "X"}],
                                             "current_prompt": "Gone"}})
    assert unknown.llm.current_prompt == "X"


def test_a_damaged_setting_is_not_logged(caplog):
    sm.Settings.from_dict({"llm": {"prompts": {"resume": "Private resume text"}}})
    assert "ignoring prompts" in caplog.text and "Private" not in caplog.text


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


# --- Settings → Prompts ---------------------------------------------------------------------
def test_list_marks_the_current_prompt_and_shows_the_selected_one(qtbot):
    sec = page(qtbot, two_prompts())
    assert sec.names() == ["Default", "Backend role"]
    assert sec.list.currentRow() == 1  # opens on the current prompt
    assert sec.editors["resume"].toPlainText() == "I am a backend dev."
    assert sec.list.item(1).font().bold() and not sec.list.item(0).font().bold()
    assert not sec.current_badge.isHidden() and sec.current_btn.isHidden()
    sec.list.setCurrentRow(0)  # view another prompt
    assert sec.editors["resume"].toPlainText() == "" and shown(sec) == []
    assert sec.current_badge.isHidden() and not sec.current_btn.isHidden()
    assert sec.current_name == "Backend role"  # viewing doesn't change the current one
    assert "tokens" in sec.info_lbl.text()


def test_edit_and_set_as_current(qtbot):
    s = two_prompts()
    sec = page(qtbot, s)
    sec.list.setCurrentRow(0)
    sec.checks["resume"].click()
    sec.editors["resume"].setPlainText("Edited default.")
    sec.list.setCurrentRow(1)
    assert shown(sec) == ["resume"]
    sec.checks["proposal"].click()
    sec.editors["proposal"].setPlainText("Edited backend.")
    sec.list.setCurrentRow(0)
    assert sec.editors["resume"].toPlainText() == "Edited default."  # edits are kept per prompt
    sec.current_btn.click()
    assert sec.current_name == "Default" and sec.list.item(0).font().bold()
    sec.apply(s)
    assert s.llm.current_prompt == "Default"
    assert s.llm.prompts == [
        sm.new_prompt("Default", resume="Edited default.", use_resume=True),
        sm.new_prompt("Backend role", resume="I am a backend dev.", use_resume=True,
                      proposal="Edited backend.", use_proposal=True)]


def test_a_checkbox_shows_its_field_and_unchecking_keeps_the_text(qtbot):
    sec = page(qtbot)
    assert shown(sec) == [] and sec.upload_btn.isHidden()
    before = sec.info_lbl.text()
    sec.checks["resume"].click()
    assert shown(sec) == ["resume"] and not sec.upload_btn.isHidden()
    sec.editors["resume"].setPlainText("Python. " * 100)
    assert sec.info_lbl.text() != before
    sec.checks["resume"].click()
    assert shown(sec) == [] and sec.upload_btn.isHidden() and sec.info_lbl.text() == before
    s = sm.Settings()
    sec.apply(s)
    assert s.llm.prompts == [sm.new_prompt("Default", resume=("Python. " * 100).strip())]
    sec.checks["resume"].click()
    assert sec.editors["resume"].toPlainText().startswith("Python.")


def test_double_click_sets_current(qtbot):
    sec = page(qtbot, two_prompts())
    sec.list.itemDoubleClicked.emit(sec.list.item(0))
    assert sec.current_name == "Default"


def test_new_prompt_starts_with_everything_off(qtbot, monkeypatch):
    sec = page(qtbot)
    monkeypatch.setattr(QInputDialog, "getText", get_text("  Frontend   role "))
    sec.new_btn.click()
    assert sec.names() == ["Default", "Frontend role"] and sec.list.currentRow() == 1
    assert sec.editors["resume"].toPlainText() == "" and sec.current_name == "Default"
    assert shown(sec) == []
    sec.current_btn.click()
    s = sm.Settings()
    sec.apply(s)
    assert s.llm.current_prompt == "Frontend role"
    assert s.llm.prompts[1] == sm.new_prompt("Frontend role")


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
    assert sm.current_prompt(s.llm) == sm.new_prompt(
        "backend ROLE", resume="I am a backend dev.", use_resume=True)


def test_duplicate_copies_the_text_under_a_new_name(qtbot):
    sec = page(qtbot, two_prompts())
    sec.duplicate_btn.click()
    sec.duplicate_btn.click()  # duplicates the copy, which is now selected
    assert sec.names() == ["Default", "Backend role", "Backend role copy",
                           "Backend role copy copy"]
    assert sec.editors["resume"].toPlainText() == "I am a backend dev."
    assert sec.current_name == "Backend role"


def test_delete_asks_and_hands_current_to_the_next_prompt(qtbot, monkeypatch):
    s = two_prompts()
    s.llm.prompts.append(sm.new_prompt("Third"))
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


def test_reset_button_explains_what_it_does_on_each_page(qtbot):
    panel = SettingsPanel(sm.Settings())
    qtbot.addWidget(panel)
    panel.show_section("API")
    assert "API keys are kept" in panel.reset_btn.toolTip()
    for title in ("Usage", "Prompts"):  # nothing to reset
        panel.show_section(title)
        assert not panel.reset_btn.isEnabled()


def test_remembered_old_page_title_opens_prompts(qtbot):
    s = sm.Settings()
    s.window.settings_panel_section = "System Prompt"
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    assert isinstance(panel.current_section, PromptSection)


def test_long_names_do_not_widen_the_page(qtbot):
    s = sm.Settings()
    s.llm.prompts.append(sm.new_prompt("W" * 60, use_job_description=True, use_resume=True,
                                       use_proposal=True))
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

    from ascend_assistant.app import App
    from ascend_assistant.asr.transcriber import Transcript
    from ascend_assistant.config import secrets
    from ascend_assistant.llm.worker import LlmWorker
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
    sec.checks["job_description"].click()
    sec.checks["resume"].click()
    sec.editors["job_description"].setPlainText("A staff role.")
    sec.editors["resume"].setPlainText("Ten years of Python.")
    sec.current_btn.click()
    panel._save()
    assert sm.load(path).llm.current_prompt == "Default copy"
    app.transcription.transcript.emit(Transcript(
        "loopback", "Why this company?", datetime.now(), 2.0, 0.5, 1.0))
    app.window.suggest_btn.click()
    qtbot.waitUntil(lambda: sdk.requests and not app.window.answer.streaming, timeout=3000)
    system, user = (m["content"] for m in sdk.requests[0]["messages"])
    assert system == SYSTEM_PROMPT
    assert "<job_description>\nA staff role.\n</job_description>" in user
    assert "<resume>\nTen years of Python.\n</resume>" in user and "<my_proposal>" not in user
    assert "Interviewer: Why this company?\n</live_transcript>" in user


def test_cancel_discards_prompt_changes(qtbot, qapp, tmp_path, monkeypatch):
    from ascend_assistant.app import App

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
