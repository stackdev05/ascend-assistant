"""UI polish: transcript turns, never-clipped buttons, icons, meters, settings sidebar, balance."""

from datetime import datetime, timedelta

import pytest
from PySide6.QtWidgets import QPushButton, QWidget

from ascend_assistant.config import secrets
from ascend_assistant.config import settings as sm
from ascend_assistant.llm.worker import LlmWorker
from ascend_assistant.ui import icons
from ascend_assistant.ui.main_window import MainWindow
from ascend_assistant.ui.settings_panel import (
    DisplaySection,
    HotkeysSection,
    PromptSection,
    SettingsPanel,
)
from ascend_assistant.ui.widgets.level_meter import LevelMeter, level_fraction
from ascend_assistant.ui.widgets.transcript_view import TranscriptView
from tests.fakes import FakeSdk, api_error, fake_client_factory

T0 = datetime(2026, 12, 10, 7, 49, 15)


def at(seconds: float) -> datetime:
    return T0 + timedelta(seconds=seconds)


def paragraphs(view: TranscriptView) -> list[str]:
    return [p.replace("\xa0", " ") for p in view.toPlainText().split("\n")]


# --- transcript turns ----------------------------------------------------------------------
def test_same_speaker_lines_continue_one_turn(qtbot):
    v = TranscriptView()
    qtbot.addWidget(v)
    v.append_segment("mic", at(0), "and locate your middle.")
    v.append_segment("mic", at(4), "Yes, I can hear you well.")
    v.append_segment("loopback", at(21), "Can you tell me about a time?")
    v.append_segment("loopback", at(27), "What was your approach?")
    v.append_segment("mic", at(44), "Okay, so.")
    assert paragraphs(v) == [
        "07:49:15  You: and locate your middle. Yes, I can hear you well.",
        "07:49:36  Interviewer: Can you tell me about a time? What was your approach?",
        "07:49:59  You: Okay, so.",
    ]


def test_long_pause_starts_a_new_turn(qtbot):
    v = TranscriptView()
    qtbot.addWidget(v)
    v.append_segment("mic", at(0), "First thought.")
    v.append_segment("mic", at(90), "Much later.")
    assert len(paragraphs(v)) == 2 and paragraphs(v)[1].startswith("07:50:45  You:")


def test_late_line_is_placed_in_speech_order(qtbot):
    v = TranscriptView()
    qtbot.addWidget(v)
    v.append_segment("loopback", at(21), "Can you tell me about a time?")
    v.append_segment("loopback", at(27), "What was your approach?")
    v.append_segment("mic", at(25), "Yes, okay.")  # held back by the echo check
    v.append_segment("loopback", at(29), "And what did you learn?")
    assert paragraphs(v) == [
        "07:49:36  Interviewer: Can you tell me about a time?",
        "07:49:40  You: Yes, okay.",
        "07:49:42  Interviewer: What was your approach? And what did you learn?",
    ]
    v.clear()
    v.append_segment("mic", at(100), "Fresh start.")
    assert paragraphs(v) == ["07:50:55  You: Fresh start."]


# --- buttons ---------------------------------------------------------------------------------
@pytest.mark.parametrize("width", [300, 340, 460, 720])
def test_icon_buttons_never_clip(qtbot, width):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.resize(width, 640)
    qtbot.wait(30)
    assert w.minimumSizeHint().width() <= 360
    for key, btn in w._buttons.items():
        assert btn.text() == "" and not btn.icon().isNull(), key
        assert btn.width() >= btn.sizeHint().width() or btn.width() == btn.minimumWidth()
        assert btn.toolTip()
        assert btn.width() == btn.height() == 34, key  # even row of rounded squares
        assert btn.iconSize().width() < btn.width() - 8, key  # the icon has room around it
    assert w.suggest_btn.objectName() == "primary"  # the accent fill marks the main action
    assert w.grip.geometry().bottomRight() == w.rect().bottomRight()


def test_every_icon_renders():
    names = icons.names()
    assert {"sparkles", "mic", "volume-2", "settings", "key-round", "eye"} <= set(names)
    for name in names:
        ic = icons.icon(name)
        assert not ic.isNull() and not icons.pixmap(name, "accent", 32).toImage().isNull()
    with pytest.raises(KeyError):
        icons.icon("no-such-icon")


# --- level meter ----------------------------------------------------------------------------
def test_meter_scale_fills_with_speech():
    assert level_fraction(-120.0) == 0.0
    assert level_fraction(-20.0) > 0.6  # normal speech peaks
    assert level_fraction(-6.0) == 1.0  # loud speech reaches the top
    assert level_fraction(0.0) == 1.0


def test_meter_glows_instantly_fades_smoothly_and_turns_red_when_down(qtbot):
    m = LevelMeter("Microphone", "mic")
    qtbot.addWidget(m)
    m.set_active(True)
    m.set_level_db(-6.0, now=10.0)
    assert m.level == 1.0
    m.set_level_db(-120.0, now=10.1)
    assert 0.7 < m.level < 0.9  # falling, not dropping to zero at once
    m.set_level_db(-120.0, now=10.7)
    assert m.level == 0.0
    m.set_active(False)
    assert not m.active and m.level == 0.0
    m.grab()  # paints in both states without error


# --- settings sidebar ---------------------------------------------------------------------------
def test_settings_sidebar_switches_pages_and_resets_only_current(qtbot):
    s = sm.Settings()
    s.window.settings_panel_section = "Display"
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    assert panel.current_section.title == "Display"
    assert panel.nav.count() == len(panel.sections) == 9
    disp = panel.current_section
    assert isinstance(disp, DisplaySection)
    disp.font_size.setValue(15)
    panel.show_section("Prompts")
    prompt = panel.current_section
    assert isinstance(prompt, PromptSection)
    assert panel.pages.currentIndex() == panel.sections.index(prompt)
    prompt.checks["resume"].setChecked(True)
    panel.show_section("Audio")
    panel.reset_current_section()
    assert disp.font_size.value() == 15 and prompt.checks["resume"].isChecked()  # untouched
    panel.show_section("Prompts")
    state = sm.WindowState()
    panel.resize(900, 640)
    panel.remember_view(state)
    assert state.settings_panel_section == "Prompts"
    assert state.settings_panel_size == [900, 640]


def test_hotkey_conflict_marks_the_sidebar(qtbot):
    from PySide6.QtGui import QKeySequence

    panel = SettingsPanel(sm.Settings())
    qtbot.addWidget(panel)
    row = next(i for i, s in enumerate(panel.sections) if isinstance(s, HotkeysSection))
    hk = panel.sections[row]
    assert panel.nav.item(row).toolTip() == ""
    hk.edits["regenerate"].setKeySequence(QKeySequence.fromString("Shift+R"))
    assert panel.nav.item(row).toolTip() == "Needs attention"
    hk.edits["regenerate"].setKeySequence(QKeySequence.fromString("Ctrl+Alt+Shift+F19"))
    assert panel.nav.item(row).toolTip() == ""


# --- balance --------------------------------------------------------------------------------
def api_panel(qtbot, sdk):
    panel = SettingsPanel(sm.Settings(), llm=LlmWorker(fake_client_factory(sdk)))
    qtbot.addWidget(panel)
    return panel.sections[0]


def test_balance_is_shown_when_settings_open(qtbot, memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    api = api_panel(qtbot, FakeSdk())
    qtbot.waitUntil(lambda: api.balance_lbl.text() == "USD 5.00", timeout=3000)
    assert api.balance_btn.isEnabled()


def test_empty_balance_is_red_with_top_up_link(qtbot, memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk(balance={"is_available": False,
                           "balance_infos": [{"currency": "USD", "total_balance": "0.00"}]})
    api = api_panel(qtbot, sdk)
    qtbot.waitUntil(lambda: "USD 0.00" in api.balance_lbl.text(), timeout=3000)
    assert "top_up" in api.balance_lbl.text() and "ef5350" in api.balance_lbl.styleSheet()
    sdk._balance = {"is_available": True,
                    "balance_infos": [{"currency": "USD", "total_balance": "2.00"}]}
    api.balance_btn.click()  # refresh after topping up
    qtbot.waitUntil(lambda: api.balance_lbl.text() == "USD 2.00", timeout=3000)


def test_balance_errors_show_a_dash_with_the_reason(qtbot, memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    api = api_panel(qtbot, FakeSdk(list_error=api_error(401)))
    qtbot.waitUntil(lambda: api.balance_lbl.text() == "—" and api.balance_btn.isEnabled(),
                    timeout=3000)
    assert "key" in api.balance_lbl.toolTip().lower()


def test_no_key_means_no_balance_request(qtbot):
    sdk = FakeSdk()
    created = []
    panel = SettingsPanel(sm.Settings(), llm=LlmWorker(fake_client_factory(sdk, created)))
    qtbot.addWidget(panel)
    api = panel.sections[0]
    assert api.balance_lbl.text() == "—" and "API key" in api.balance_lbl.toolTip()
    qtbot.wait(100)
    assert created == []


def test_show_key_is_an_eye_toggle(qtbot):
    panel = SettingsPanel(sm.Settings())
    qtbot.addWidget(panel)
    api = panel.sections[0]
    assert isinstance(api.show_key, QPushButton) and api.show_key.toolTip() == "Show the key"
    api.show_key.setChecked(True)
    assert api.show_key.toolTip() == "Hide the key"


# --- round 2: timestamps, Apply, settings size, prompt editor --------------------------------
def test_timestamps_can_be_hidden(qtbot):
    v = TranscriptView()
    qtbot.addWidget(v)
    v.append_segment("mic", at(0), "Hello there.")
    v.append_segment("loopback", at(5), "Hi.")
    v.set_show_timestamps(False)
    assert paragraphs(v) == ["You: Hello there.", "Interviewer: Hi."]
    v.append_segment("loopback", at(7), "Tell me more.")
    assert paragraphs(v)[-1] == "Interviewer: Hi. Tell me more."
    v.set_show_timestamps(True)
    assert paragraphs(v)[0].startswith("07:49:15  You:")


def test_display_setting_hides_timestamps_in_the_app(qtbot, qapp, tmp_path):
    from ascend_assistant.app import App

    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    app.window.transcript.append_segment("mic", at(0), "Hello.")
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    panel.saved.connect(app._on_settings_saved)
    disp = next(s for s in panel.sections if isinstance(s, DisplaySection))
    assert disp.timestamps.isChecked()
    disp.timestamps.setChecked(False)
    panel.apply_btn.click()  # Apply: applied, panel stays open
    assert not app.settings.display.show_timestamps
    assert paragraphs(app.window.transcript) == ["You: Hello."]
    assert sm.load(tmp_path / "s.json").display.show_timestamps is False
    # later edits in the still-open panel don't leak into the app's settings
    disp.font_size.setValue(17)
    assert app.settings.display.font_size != 17


def test_settings_panel_has_a_minimum_size(qtbot):
    s = sm.Settings()
    s.window.settings_panel_size = [500, 300]  # remembered from an older, smaller panel
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    assert panel.width() >= 760 and panel.height() >= 500
    assert panel.minimumWidth() >= 760
    fresh = SettingsPanel(sm.Settings())
    qtbot.addWidget(fresh)
    assert fresh.width() >= 860


def test_prompt_editors_grow_with_the_panel(qtbot):
    panel = SettingsPanel(sm.Settings())
    qtbot.addWidget(panel)
    panel.show_section("Prompts")
    panel.current_section.checks["job_description"].setChecked(True)
    panel.show()
    panel.resize(880, 560)
    qtbot.wait(30)
    small = panel.current_section.editors["job_description"].height()
    panel.resize(880, 900)
    qtbot.wait(30)
    assert panel.current_section.editors["job_description"].height() > small + 200
    assert small >= 220


# --- header, action bar, fonts -------------------------------------------------------------
def header_widgets(w: MainWindow) -> list:
    lay = w.header.layout()
    items = (lay.itemAt(i).widget() for i in range(lay.count()))
    return [x for x in items if x is not None]


def test_settings_sits_between_the_audio_rings_and_the_compact_toggle(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    assert header_widgets(w) == [w.status_pill, w.mic_meter, w.sys_meter, w.settings_btn,
                                 w.compact_btn]
    assert w.settings_btn.parentWidget() is w.header
    assert w.settings_btn not in w.action_bar.findChildren(QPushButton)
    with qtbot.waitSignal(w.settings_requested, timeout=500):
        w.settings_btn.click()
    assert w.settings_btn.icon_name() == "settings"
    assert w.compact_btn.icon_name() == "minimize-2"
    w.set_window_mode(True, 0.9, False)
    assert w.compact_btn.icon_name() == "maximize-2"


def test_paused_button_turns_amber(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.set_paused(True)
    assert w.pause_btn.isChecked() and w.icon_name("pause") == "play"
    w.set_paused(False)
    assert not w.pause_btn.isChecked() and w.icon_name("pause") == "pause"


def test_action_bar_can_be_hidden(qtbot):
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    assert w.action_buttons_visible
    w.set_action_buttons_visible(False)
    qtbot.wait(20)
    assert not w.action_buttons_visible
    assert all(not b.isVisible() for b in w._buttons.values())
    assert w.settings_btn.isVisible() and w.compact_btn.isVisible()
    assert "Settings → Hotkeys" in w.answer._browser.placeholderText()
    w.set_hotkey_hints({"suggest": "Ctrl+Shift+A"})
    assert w.answer._browser.placeholderText() == "Suggest an answer: Ctrl+Shift+A"
    # compact without the bar: the grip still sits in the corner, over nothing important
    w.set_window_mode(True, 0.9, False)
    w.resize(380, 420)
    qtbot.wait(20)
    assert w.grip.isVisible()
    assert w.grip.geometry().bottomRight() == w.rect().bottomRight()
    assert w.answer.geometry().bottom() < w.grip.geometry().top() + 4
    w.set_action_buttons_visible(True)
    assert all(b.isVisible() for b in w._buttons.values())


def test_font_size_changes_only_the_transcript_and_the_answer(qtbot, qapp):
    from ascend_assistant.ui import theme

    theme.apply_theme(qapp)
    app_font = qapp.font()
    assert app_font.pointSize() == theme.UI_FONT_PT
    assert app_font.families()[0] in ("Segoe UI Variable Text", "Segoe UI")
    w = MainWindow()
    qtbot.addWidget(w)
    w.answer.begin()
    w.answer.append_delta("**Hello** there")
    w.answer.finish()
    w.set_content_font_size(16)
    assert w.transcript.font().pointSize() == 16
    assert w.answer.content_font_size() == 16
    assert w.status_pill.font().pointSize() == theme.UI_FONT_PT
    assert w.answer._title.font().pointSize() == theme.UI_FONT_PT
    assert qapp.font().pointSize() == theme.UI_FONT_PT
    assert "Hello" in w.answer.plain_text()  # re-rendered, not lost


def heading_size(answer) -> float:
    block = answer._browser.document().begin()  # "### Plan" renders 1.2x the body size
    return block.begin().fragment().charFormat().font().pointSizeF()


def test_content_font_survives_a_style_repolish(qtbot, qapp):
    """A Windows theme change or a re-polish reset setFont() to the UI font (the answer then
    looked smaller than the transcript); both views now put their size back."""
    from PySide6.QtCore import QCoreApplication, QEvent

    from ascend_assistant.ui import theme

    theme.apply_theme(qapp)
    w = MainWindow()
    qtbot.addWidget(w)
    w.show()
    w.answer.begin()
    w.answer.append_delta("### Plan\nFan out work.")
    w.answer.finish()
    w.set_content_font_size(14)
    assert heading_size(w.answer) == pytest.approx(16.8)
    browser = w.answer._browser
    browser.style().unpolish(browser)
    browser.style().polish(browser)  # the answer alone
    qtbot.waitUntil(lambda: w.answer.content_font_size() == 14, timeout=1000)
    assert heading_size(w.answer) == pytest.approx(16.8)  # Markdown re-rendered
    for widget in (w, *w.findChildren(QWidget)):
        QCoreApplication.sendEvent(widget, QEvent(QEvent.Type.ThemeChange))
    qapp.setStyleSheet(qapp.styleSheet())
    qtbot.waitUntil(lambda: w.answer.content_font_size() == 14
                    and w.transcript.font().pointSize() == 14, timeout=1000)
    assert w.status_pill.font().pointSize() == theme.UI_FONT_PT  # the rest stays UI size


def test_display_settings_apply_font_and_action_bar_in_the_app(qtbot, qapp, tmp_path):
    from ascend_assistant.app import App
    from ascend_assistant.ui import theme

    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    panel = SettingsPanel(app.settings, app.window)
    qtbot.addWidget(panel)
    panel.saved.connect(app._on_settings_saved)
    disp = next(s for s in panel.sections if isinstance(s, DisplaySection))
    assert disp.action_buttons.isChecked()
    disp.font_size.setValue(15)
    disp.action_buttons.setChecked(False)
    panel.apply_btn.click()
    assert app.window.transcript.font().pointSize() == 15
    assert app.window.answer.content_font_size() == 15
    assert qapp.font().pointSize() == theme.UI_FONT_PT  # the rest of the UI is unchanged
    assert panel.save_btn.font().pointSize() == theme.UI_FONT_PT
    assert not app.window.action_buttons_visible
    saved = sm.load(tmp_path / "s.json").display
    assert saved.font_size == 15 and saved.show_action_buttons is False
    disp.reset_defaults()
    assert disp.action_buttons.isChecked()


@pytest.mark.parametrize("point_size", [10, 16])
def test_compact_transcript_shows_three_whole_lines(qtbot, point_size):
    w = MainWindow()
    qtbot.addWidget(w)
    for i in range(6):
        w.transcript.append_segment("mic" if i % 2 else "loopback", at(i), f"line {i}")
    w.show()
    w.set_window_mode(True, 0.9, False)
    w.resize(380, 520)
    w.set_content_font_size(point_size)
    qtbot.wait(30)
    assert w.transcript.verticalScrollBar().pageStep() == 3
    assert "line 5" in w.transcript.toPlainText().split("\n")[-1]


# --- compact splitter ----------------------------------------------------------------------
def compact_window(qtbot) -> MainWindow:
    w = MainWindow()
    qtbot.addWidget(w)
    for i in range(30):
        w.transcript.append_segment("mic" if i % 2 else "loopback", at(i * 70), f"line {i}")
    w.show()
    w.resize(460, 700)
    qtbot.wait(20)
    w.set_window_mode(True, 0.9, False)
    w.resize(380, 520)
    qtbot.wait(30)
    return w


def test_compact_transcript_can_be_dragged_taller(qtbot):
    w = compact_window(qtbot)
    default = w.splitter.sizes()[0]
    assert w.splitter.handle(1).isEnabled()
    w.splitter.moveSplitter(default + 120, 1)  # what a mouse drag on the handle does
    qtbot.wait(20)
    assert w.splitter.sizes()[0] >= default + 100
    assert w.compact_transcript_height == w.splitter.sizes()[0]
    bar = w.transcript.verticalScrollBar()
    assert bar.value() == bar.maximum()  # still following the newest line


def test_compact_window_resize_keeps_the_transcript_height(qtbot):
    w = compact_window(qtbot)
    w.splitter.moveSplitter(180, 1)
    qtbot.wait(20)
    top = w.splitter.sizes()[0]
    w.resize(380, 680)
    qtbot.wait(30)
    assert w.splitter.sizes()[0] == top  # the answer takes the extra height
    w.resize(380, 260)
    qtbot.wait(30)
    assert w.splitter.sizes()[1] >= 60  # never squeezes the answer away


def test_each_mode_keeps_its_own_splitter_position(qtbot):
    w = compact_window(qtbot)
    w.splitter.moveSplitter(200, 1)
    qtbot.wait(20)
    dragged = w.splitter.sizes()[0]
    w.set_window_mode(False, 0.9, False)
    w.resize(460, 700)
    qtbot.wait(30)
    full_top = w.splitter.sizes()[0]
    assert full_top > dragged  # the full layout's own split, not the compact one
    w.set_window_mode(True, 0.9, False)
    w.resize(380, 520)
    qtbot.wait(30)
    assert w.splitter.sizes()[0] == dragged


def test_compact_transcript_height_is_saved(qtbot, qapp, tmp_path):
    from ascend_assistant.app import App

    s = sm.Settings()
    s.display.compact_mode = True
    s.window.compact_transcript_height = 150
    app = App(qapp, s, tmp_path / "s.json")
    w = app.window
    qtbot.addWidget(w)
    w.show()
    qtbot.waitUntil(lambda: w.splitter.sizes()[0] == 150)
    w.splitter.moveSplitter(190, 1)
    qtbot.wait(20)
    app._store_geometry()
    app.save_settings()
    assert sm.load(tmp_path / "s.json").window.compact_transcript_height == w.splitter.sizes()[0]


# --- API: thinking and temperature -----------------------------------------------------------
def test_api_page_thinking_and_temperature(qtbot, memory_keyring):
    from ascend_assistant.ui.settings_panel import ApiSection

    s = sm.Settings()
    s.llm.temperature = 0.4
    panel = SettingsPanel(s, llm=LlmWorker(fake_client_factory(FakeSdk())))
    qtbot.addWidget(panel)
    api = next(x for x in panel.sections if isinstance(x, ApiSection))
    assert not api.thinking.isChecked()
    assert api.temperature.value() == 0.4 and api.temperature.isEnabled()
    api.thinking.setChecked(True)
    assert not api.temperature.isEnabled()
    assert "ignores temperature" in api.temperature.toolTip()
    api.thinking.setChecked(False)
    api.temperature.setValue(1.3)
    saved = []
    panel.saved.connect(saved.append)
    panel.apply_btn.click()
    assert saved[-1].llm.temperature == 1.3 and saved[-1].llm.thinking is False
    api.thinking.setChecked(True)
    panel.apply_btn.click()
    assert saved[-1].llm.thinking is True
    api.reset_defaults()
    assert not api.thinking.isChecked() and api.temperature.value() == 0.7
    assert api.temperature.isEnabled()
    assert api.temperature.maximumWidth() <= 180


@pytest.mark.parametrize("section", ["API", "Prompts", "Audio", "Transcription", "Hotkeys",
                                     "Display", "Usage", "Interviews"])
def test_settings_pages_fit_the_minimum_panel_width(qtbot, section):
    panel = SettingsPanel(sm.Settings())
    qtbot.addWidget(panel)
    panel.show_section(section)
    panel.show()
    panel.resize(760, 520)
    qtbot.wait(30)
    page = panel.pages.currentWidget()
    assert page.widget().minimumSizeHint().width() <= page.viewport().width()
