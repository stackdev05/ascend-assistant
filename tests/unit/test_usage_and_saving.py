"""Usage log + 30-day chart, and saving the interview (Markdown + AI summary) on close/clear."""

import json
import threading
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pytest

from interview_assistant.config import secrets
from interview_assistant.config import settings as sm
from interview_assistant.core import export
from interview_assistant.core.transcript import Segment
from interview_assistant.core.usage import (
    CLAUDE,
    CLAUDE_PRICES,
    DEEPGRAM,
    DEEPSEEK,
    GEMINI,
    PRICES,
    DayUsage,
    ServiceUsage,
    UsageLog,
    claude_price_for,
    cost_usd,
    deepgram_cost_usd,
    deepgram_price_for,
    gemini_price_for,
    is_peak,
    openai_counts,
    price_for,
)
from interview_assistant.llm.deepseek import DeepSeekClient
from interview_assistant.llm.summary import SUMMARY_PROMPT, summary_messages, summary_request
from interview_assistant.llm.worker import LlmWorker
from interview_assistant.ui.settings_panel import SettingsPanel, UsageSection
from interview_assistant.ui.widgets.usage_chart import (
    UsageChart,
    day_tooltip,
    format_minutes,
    format_usd,
    nice_ticks,
)
from tests.fakes import FakeSdk, chunk, fake_client_factory, usage_chunk

T0 = datetime(2026, 12, 10, 9, 30, 0)
USAGE = {"prompt_tokens": 1000, "prompt_cache_hit_tokens": 800,
         "prompt_cache_miss_tokens": 200, "completion_tokens": 300,
         "completion_tokens_details": {"reasoning_tokens": 0}}


def seg(source, seconds, text):
    return Segment(source, T0 + timedelta(seconds=seconds), text)


INTERVIEW = [seg("loopback", 0, "Tell me about yourself."),
             seg("mic", 4, "I build backend systems."),
             seg("mic", 9, "Mostly payments."),
             seg("loopback", 2520, "Any questions for us?")]


# --- pricing ---------------------------------------------------------------------------------
@pytest.mark.parametrize("when, peak", [
    (datetime(2026, 12, 7, 0, 59, tzinfo=UTC), False),  # Monday, before the first window
    (datetime(2026, 12, 7, 1, 0, tzinfo=UTC), True),
    (datetime(2026, 12, 7, 4, 0, tzinfo=UTC), False),  # windows are [start, end)
    (datetime(2026, 12, 7, 9, 59, tzinfo=UTC), True),
    (datetime(2026, 12, 7, 10, 0, tzinfo=UTC), False),
    (datetime(2026, 12, 12, 7, 0, tzinfo=UTC), False),  # Saturday
])
def test_peak_hours(when, peak):
    assert is_peak(when) is peak


def test_cost_uses_cache_prices_and_off_peak_discount():
    peak = datetime(2026, 12, 7, 2, 0, tzinfo=UTC)
    off = datetime(2026, 12, 7, 12, 0, tzinfo=UTC)
    flash = cost_usd("deepseek-flash", 1_000_000, 1_000_000, 1_000_000, peak)
    assert flash == pytest.approx(0.006 + 0.30 + 1.20)
    assert cost_usd("deepseek-flash", 1_000_000, 1_000_000, 1_000_000, off) == \
        pytest.approx(flash / 2)
    assert cost_usd("deepseek-v4-pro", 0, 0, 1_000_000, peak) == pytest.approx(3.96)
    assert price_for("deepseek-v4-flash") == (PRICES["deepseek-flash"], False)
    assert price_for("some-new-model") == (PRICES["deepseek-flash"], True)
    assert price_for("deepseek-v5-pro")[0] == PRICES["deepseek-v4-pro"]


def test_usage_counts_tolerate_missing_fields():
    c = openai_counts({"prompt_tokens": 500, "prompt_cache_hit_tokens": 100,
                       "completion_tokens": "40"})
    assert (c.cached, c.input, c.output, c.reasoning, c.requests) == (100, 400, 40, 0, 1)
    assert openai_counts({}).tokens == 0
    assert openai_counts({"completion_tokens": None,
                          "completion_tokens_details": None}).output == 0


def test_gemini_style_usage_counts_cached_and_separate_thinking():
    inside = openai_counts({"prompt_tokens": 1000, "completion_tokens": 300,
                            "prompt_tokens_details": {"cached_tokens": 600},
                            "completion_tokens_details": {"reasoning_tokens": 100},
                            "total_tokens": 1300})  # thinking counted in completion_tokens
    assert (inside.cached, inside.input, inside.output, inside.reasoning) == (600, 400, 300, 100)
    apart = openai_counts({"prompt_tokens": 1000, "completion_tokens": 300,
                           "completion_tokens_details": {"reasoning_tokens": 100},
                           "total_tokens": 1400})  # thinking reported outside it
    assert apart.output == 400


def test_claude_prices_include_cache_writes_and_reads(tmp_path):
    assert claude_price_for("claude-opus-5-5") == (CLAUDE_PRICES["claude-opus-5-5"], False)
    assert claude_price_for("claude-sonnet-9")[0] == CLAUDE_PRICES["claude-sonnet-5-5"]
    assert claude_price_for("claude-haiku-9") == (CLAUDE_PRICES["claude-haiku-5-5"], True)
    assert claude_price_for("claude-next")[0] == CLAUDE_PRICES["claude-opus-5-5"]
    log = UsageLog(tmp_path / "usage.json")
    c = log.record(CLAUDE, "claude-opus-5-5", {
        "input_tokens": 1_000_000, "cache_creation_input_tokens": 1_000_000,
        "cache_read_input_tokens": 1_000_000, "output_tokens": 1_000_000})
    assert (c.input, c.cached, c.output) == (2_000_000, 1_000_000, 1_000_000)
    assert c.cost == pytest.approx(4.00 + 5.00 + 0.20 + 20.00)


def test_gemini_prices_change_on_their_date(tmp_path):
    assert gemini_price_for("gemini-3.8-flash", date(2026, 12, 31)) == \
        ((0.75, 0.075, 3.75), False)
    assert gemini_price_for("gemini-3.8-flash", date(2027, 1, 1))[0] == (1.50, 0.15, 7.50)
    assert gemini_price_for("gemini-4-neon", date(2027, 6, 1))[0] == (3.00, 0.15, 15.00)
    assert gemini_price_for("gemini-9", date(2026, 12, 1)) == ((0.75, 0.075, 3.75), True)
    log = UsageLog(tmp_path / "usage.json")
    usage = {"prompt_tokens": 1_000_000, "completion_tokens": 1_000_000}
    before = log.record(GEMINI, "gemini-3.8-flash", usage, datetime(2026, 12, 31, 12, 0))
    after = log.record(GEMINI, "gemini-3.8-flash", usage, datetime(2027, 1, 2, 12, 0))
    assert before.cost == pytest.approx(0.75 + 3.75)
    assert after.cost == pytest.approx(1.50 + 7.50)


# --- usage log -------------------------------------------------------------------------------
def test_usage_log_adds_up_per_local_day_and_persists(tmp_path):
    path = tmp_path / "usage.json"
    log = UsageLog(path)
    morning = datetime(2026, 12, 10, 9, 0).astimezone()
    log.record(DEEPSEEK, "deepseek-flash", USAGE, morning)
    log.record(DEEPSEEK, "deepseek-flash", USAGE, morning + timedelta(hours=3))
    log.record(DEEPSEEK, "deepseek-flash", USAGE, morning - timedelta(days=2))
    days = UsageLog(path).last_days(30, date(2026, 12, 10))  # reloaded from disk
    assert len(days) == 30 and days[-1][0] == date(2026, 12, 10)
    assert days[0][0] == date(2026, 11, 11)
    today = days[-1][1].get(DEEPSEEK)
    assert today.requests == 2 and today.tokens == 2 * 1300 and today.cost > 0
    assert days[-3][1].get(DEEPSEEK).requests == 1 and days[-2][1].get(DEEPSEEK).requests == 0
    total, today2 = UsageLog(path).totals(30, date(2026, 12, 10))
    assert total.get(DEEPSEEK).requests == 3 and today2.get(DEEPSEEK).requests == 2
    assert UsageLog(path).first_day() == date(2026, 12, 8)
    text = path.read_text(encoding="utf-8")
    assert "Tell me" not in text and "prompt" not in text  # counts only


def test_usage_log_drops_old_days(tmp_path):
    log = UsageLog(tmp_path / "usage.json")
    now = datetime(2026, 12, 10, 12, 0).astimezone()
    log.record(DEEPSEEK, "deepseek-flash", USAGE, now - timedelta(days=120))
    log.record(DEEPSEEK, "deepseek-flash", USAGE, now)
    assert UsageLog(tmp_path / "usage.json").first_day() == date(2026, 12, 10)


def test_corrupt_usage_log_is_set_aside(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text("{not json", encoding="utf-8")
    log = UsageLog(path)
    assert log.first_day() is None
    assert list(tmp_path.glob("usage.json.bad-*"))
    path.write_text(json.dumps({"days": {"2026-12-01": {"requests": "x", "cost": 0.5},
                                         "nonsense": {}}}), encoding="utf-8")
    days = dict(UsageLog(path).last_days(30, date(2026, 12, 10)))
    old = days[date(2026, 12, 1)].get(DEEPSEEK)
    assert old.cost == 0.5 and old.requests == 0


def test_deepgram_usage_is_priced_per_second_and_kept_apart(tmp_path):
    assert deepgram_price_for("nova-3") == (0.0043, False)
    assert deepgram_price_for("nova-2-meeting") == (0.0043, True)  # no published price
    assert deepgram_cost_usd("nova-3", 90) == pytest.approx(1.5 * 0.0043)
    path = tmp_path / "usage.json"
    log = UsageLog(path)
    now = datetime(2026, 12, 10, 9, 0).astimezone()
    log.record(DEEPSEEK, "deepseek-flash", USAGE, now)
    log.record_deepgram("nova-3", 4.5, now)
    log.record_deepgram("nova-3", 1.5, now)
    total, today = UsageLog(path).totals(30, date(2026, 12, 10))  # reloaded from disk
    dg = today.get(DEEPGRAM)
    assert (today.get(DEEPSEEK).requests, dg.requests, dg.seconds) == (1, 2, 6.0)
    assert dg.cost == pytest.approx(0.1 * 0.0043)
    assert today.total_cost == pytest.approx(today.get(DEEPSEEK).cost + dg.cost)
    assert total.any_requests and not DayUsage().any_requests
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 2
    assert raw["days"]["2026-12-10"]["deepgram"]["seconds"] == 6.0  # numbers only


def test_version_1_usage_files_migrate(tmp_path):
    path = tmp_path / "usage.json"
    path.write_text(json.dumps({"version": 1, "days": {"2026-12-01": {
        "requests": 2, "hit": 1, "miss": 2, "output": 3, "reasoning": 0, "cost": 0.25},
        "2026-12-02": {"dg_requests": 1, "dg_seconds": "x", "dg_cost": -1}}}), encoding="utf-8")
    log = UsageLog(path)
    days = dict(log.last_days(30, date(2026, 12, 10)))
    old = days[date(2026, 12, 1)]
    ds = old.get(DEEPSEEK)
    assert (ds.requests, ds.cached, ds.input, ds.output, ds.cost) == (2, 1, 2, 3, 0.25)
    assert DEEPGRAM not in old.services
    odd = days[date(2026, 12, 2)].get(DEEPGRAM)
    assert (odd.requests, odd.seconds, odd.cost) == (1, 0.0, 0.0)
    log.record_deepgram("nova-3", 1, datetime(2026, 12, 10, 9, 0))  # saved as version 2
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == 2 and raw["days"]["2026-12-01"]["deepseek"]["requests"] == 2


# --- client and worker report usage ------------------------------------------------------------
def test_stream_reports_usage_once_and_asks_for_it():
    sdk = FakeSdk([[chunk("Hi"), usage_chunk(prompt=50, hit=10, completion=5)]])
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    seen = []
    assert list(client.stream_chat([], "deepseek-flash", 100, 0.5, threading.Event(),
                                   on_usage=seen.append)) == ["Hi"]
    assert sdk.requests[0]["stream_options"] == {"include_usage": True}
    assert seen == [usage_chunk(prompt=50, hit=10, completion=5).usage]


def test_cancelled_stream_reports_no_usage():
    sdk = FakeSdk([[chunk("a"), chunk("b"), usage_chunk()]], delay=0.05)
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    cancel = threading.Event()
    seen = []
    for _ in client.stream_chat([], "m", 10, 0.5, cancel, on_usage=seen.append):
        cancel.set()
    assert seen == []


def test_worker_emits_usage_with_the_model(qtbot):
    from interview_assistant.llm.providers import Endpoint
    from interview_assistant.llm.worker import AnswerRequest

    sdk = FakeSdk(["Short answer."], usage={"prompt": 400, "hit": 0, "completion": 20})
    worker = LlmWorker(fake_client_factory(sdk))
    with qtbot.waitSignal(worker.usage, timeout=2000) as sig:
        worker.request(Endpoint("deepseek", "k", "u"),
                       AnswerRequest([], "deepseek-v4-pro", 100, 0.5))
    provider, model, usage = sig.args
    assert provider == "deepseek" and model == "deepseek-v4-pro"
    assert usage["prompt_tokens"] == 400


# --- chart -----------------------------------------------------------------------------------
def test_nice_ticks_and_money_format():
    assert nice_ticks(0.0123) == [0.0, 0.005, 0.01, 0.015]
    assert nice_ticks(3.2) == [0.0, 1.0, 2.0, 3.0, 4.0]
    assert nice_ticks(0) == [0.0]
    assert format_usd(0) == "$0"
    assert format_usd(0.005) == "$0.005"
    assert format_usd(0.0123) == "$0.0123"
    assert format_usd(0.25) == "$0.25"
    assert format_usd(0.5) == "$0.50"
    assert format_usd(1.5) == "$1.50"
    assert format_usd(12.0) == "$12"


def days_with(costs: dict[int, float], today=date(2026, 12, 10)):
    out = []
    for i in range(29, -1, -1):
        d = today - timedelta(days=i)
        c = costs.get(i, 0.0)
        out.append((d, day_of(DEEPSEEK, requests=3, cached=1000, input=500, output=200, cost=c)
                    if c else DayUsage()))
    return out


def day_of(service=None, **counts) -> DayUsage:
    """A DayUsage with one service's counts (more via day.services)."""
    return DayUsage({service: ServiceUsage(**counts)} if service else {})


def test_chart_draws_30_bars_scaled_to_the_top_tick(qtbot):
    chart = UsageChart()
    qtbot.addWidget(chart)
    chart.resize(560, 240)
    chart.set_days(days_with({0: 0.01, 5: 0.005}))
    rects = chart.bar_rects()
    assert len(rects) == 30 and chart.has_data
    plot = chart.plot_rect()
    top = chart.ticks()[-1]
    assert rects[-1].height() == pytest.approx(plot.height() * 0.01 / top)
    assert rects[-6].height() == pytest.approx(rects[-1].height() / 2)
    assert rects[0].height() == 0
    assert all(r.width() <= 24 for r in rects)
    assert all(r.bottom() == pytest.approx(plot.bottom()) for r in rects)  # one baseline
    assert chart.index_at(rects[-1].center().x()) == 29
    assert chart.index_at(5) == -1
    chart.grab()  # paints without error


def test_chart_shows_the_selected_service(qtbot):
    chart = UsageChart()
    qtbot.addWidget(chart)
    chart.resize(560, 240)
    days = days_with({0: 0.01})
    last = day_of(DEEPSEEK, requests=1, cost=0.01)
    last.services[DEEPGRAM] = ServiceUsage(requests=5, seconds=60, cost=0.004)
    days[-1] = (days[-1][0], last)
    days[-3] = (days[-3][0], day_of(DEEPGRAM, requests=1, seconds=30, cost=0.002))
    chart.set_days(days)
    plot = chart.plot_rect()
    assert chart.series == DEEPSEEK and chart.bar_rects()[-3].height() == 0
    assert chart.bar_rects()[-1].height() == pytest.approx(
        plot.height() * 0.01 / chart.ticks()[-1])
    chart.set_series(DEEPGRAM)
    rects = chart.bar_rects()
    assert chart.ticks()[-1] == pytest.approx(0.004)  # scaled to Deepgram alone
    assert rects[-1].height() == pytest.approx(plot.height())
    assert rects[-3].height() == pytest.approx(plot.height() / 2)
    assert rects[-2].height() == 0
    chart.grab()
    chart.set_days(days_with({0: 0.01}))  # DeepSeek data only
    assert not chart.has_data
    chart.set_series(DEEPSEEK)
    assert chart.has_data


def test_chart_tooltip_and_empty_state(qtbot):
    d = date(2026, 12, 9)
    day = day_of(DEEPSEEK, requests=14, cached=30_000, input=5_000, output=3_000, cost=0.0123)
    day.services[DEEPGRAM] = ServiceUsage(requests=12, seconds=150, cost=0.0108)
    day.services[CLAUDE] = ServiceUsage(requests=1, input=2_000, output=500, cost=0.02)
    assert day_tooltip(d, day) == "Wed 9 Dec: $0.0123 · 14 requests · 38k tokens"
    assert day_tooltip(d, day, CLAUDE) == "Wed 9 Dec: $0.02 · 1 request · 2k tokens"
    assert day_tooltip(d, day, GEMINI) == "Wed 9 Dec: no answers"
    assert day_tooltip(d, day, DEEPGRAM) == \
        "Wed 9 Dec: $0.0108 · 2.5 min of audio · 12 sentences"
    assert day_tooltip(d, DayUsage()) == "Wed 9 Dec: no answers"
    assert day_tooltip(d, DayUsage(), DEEPGRAM) == "Wed 9 Dec: no transcription"
    assert [format_minutes(x) for x in (45, 150, 2520, 8280)] == \
        ["45 s", "2.5 min", "42 min", "2.3 h"]
    chart = UsageChart()
    qtbot.addWidget(chart)
    chart.set_days(days_with({}))
    assert not chart.has_data
    chart.grab()


def test_usage_page_lists_the_services_and_shows_one(qtbot, tmp_path):
    log = UsageLog(tmp_path / "usage.json")
    log.record(DEEPSEEK, "deepseek-flash", USAGE)
    log.record(DEEPSEEK, "deepseek-flash", USAGE)
    log.record(CLAUDE, "claude-opus-5-5", {"input_tokens": 1000, "output_tokens": 100})
    log.record_deepgram("nova-3", 90)
    panel = SettingsPanel(sm.Settings(), usage=log)
    qtbot.addWidget(panel)
    panel.show_section("Usage")
    page = panel.current_section
    assert isinstance(page, UsageSection)
    names = [page.service_list.item(i).text() for i in range(page.service_list.count())]
    assert names == ["DeepSeek", "Claude", "Gemini", "Deepgram"]
    assert "all services" in page.overall_lbl.text()
    assert page.service == DEEPSEEK and page.chart.series == DEEPSEEK
    assert page.name_lbl.text() == "DeepSeek answers"
    assert "2 requests" in page.totals_lbl.text() and "last 30 days" in page.totals_lbl.text()
    assert page.today_lbl.text().startswith("Today $")
    assert "platform.deepseek.com" in page.note.text()
    assert "Counted on this PC since" in page.note.text()
    assert page.chart.has_data
    page.service_list.setCurrentRow(1)
    assert page.chart.series == CLAUDE and page.name_lbl.text() == "Claude answers"
    assert "1 request · 1k tokens" in page.totals_lbl.text()
    assert "platform.claude.com" in page.note.text() and page.chart.has_data
    page.service_list.setCurrentRow(2)
    assert page.chart.series == GEMINI and not page.chart.has_data
    assert "free tier" in page.note.text()
    page.service_list.setCurrentRow(3)
    assert page.chart.series == DEEPGRAM and page.name_lbl.text() == "Deepgram transcription"
    assert "1.5 min of audio · 1 sentence" in page.totals_lbl.text()
    assert "console.deepgram.com" in page.note.text() and "$0.0043/min" in page.note.text()
    assert page.chart.has_data
    assert not panel.reset_btn.isEnabled()  # nothing to reset on this page
    panel.show_section("Display")
    assert panel.reset_btn.isEnabled()
    log.record_deepgram("nova-3", 30)
    panel.show()
    panel.show_section("Usage")
    qtbot.wait(20)
    assert page.service == DEEPGRAM  # the choice survives a refresh
    assert "2 sentences" in page.totals_lbl.text()  # refreshed when shown


# --- export + summary prompt ---------------------------------------------------------------------
def test_markdown_has_title_summary_and_merged_turns():
    text = export.render_markdown(INTERVIEW, "## Overview\nWent well.")
    lines = text.splitlines()
    assert lines[0] == "# Interview — 10 Dec 2026, 09:30–10:12 (42 min)"
    assert "## Overview" in text and "## Transcript" in text
    assert "**09:30:00 Interviewer:** Tell me about yourself." in text
    assert "**09:30:04 You:** I build backend systems. Mostly payments." in text
    assert text.index("## Overview") < text.index("## Transcript")


def test_markdown_without_summary_says_why():
    text = export.render_markdown(INTERVIEW, None, "no DeepSeek API key is set")
    assert "_Summary unavailable: no DeepSeek API key is set_" in text


def test_filenames():
    assert export.default_filename(T0) == "Interview 2026-12-10 0930.md"
    assert export.safe_filename('a<b>:c?.md') == "abc.md"
    assert export.safe_filename("...") == "Interview.md"


def test_summary_prompt_sections_and_long_transcripts_keep_the_end():
    assert all(h in SUMMARY_PROMPT for h in ("## Overview", "## Feedback", "## Follow-ups"))
    msgs = summary_messages(INTERVIEW)
    assert msgs[0]["content"] == SUMMARY_PROMPT
    assert "Interviewer: Any questions for us?" in msgs[1]["content"]
    long = [seg("mic" if i % 2 else "loopback", i * 70, f"line {i} " + "x" * 400)
            for i in range(400)]
    content = summary_messages(long)[1]["content"]
    assert "line 399" in content and "line 0 " not in content and len(content) < 125_000
    req = summary_request(INTERVIEW, "deepseek-flash")
    assert not req.thinking and req.temperature == 0.3 and req.max_tokens == 1200


# --- saving on close / clear -------------------------------------------------------------------
def summary_app(qapp, tmp_path, sdk, monkeypatch, answer="save", path=None):
    from interview_assistant.app import App

    app = App(qapp, sm.Settings(), tmp_path / "s.json",
              llm=LlmWorker(fake_client_factory(sdk)), usage_log=UsageLog(tmp_path / "u.json"))
    asked = []
    monkeypatch.setattr(App, "_ask_save",
                        lambda self, reason, lines, span: asked.append((reason, lines)) or answer)
    target = path or tmp_path / "out" / "Interview.md"
    monkeypatch.setattr(App, "_choose_save_path", lambda self, started: target)
    for s in INTERVIEW:
        app.transcript.add(s)
        app.window.transcript.append_segment(s.source, s.started_at, s.text)
    app.asked = asked
    app.target = target
    return app


SUMMARY = "## Overview\nA short backend interview.\n\n## Feedback\n- clear\n\n## Follow-ups\n- none"


def test_close_saves_markdown_with_the_summary(qtbot, qapp, tmp_path, monkeypatch,
                                               memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk([SUMMARY], usage={"prompt": 900, "hit": 0, "completion": 120})
    app = summary_app(qapp, tmp_path, sdk, monkeypatch)
    qtbot.addWidget(app.window)
    app.window.show()
    assert app.window.close()
    assert app.asked == [("close", 4)]
    text = app.target.read_text(encoding="utf-8")
    assert "A short backend interview." in text and "**09:30:00 Interviewer:**" in text
    req = sdk.requests[0]
    assert req["extra_body"] == {"thinking": {"type": "disabled"}}
    assert "Any questions for us?" in req["messages"][1]["content"]
    assert app.settings.saving.last_folder == str(app.target.parent)
    qtbot.waitUntil(lambda: app.usage.totals()[1].get(DEEPSEEK).requests == 1, timeout=2000)


def test_dont_save_closes_and_cancel_keeps_the_window(qtbot, qapp, tmp_path, monkeypatch):
    app = summary_app(qapp, tmp_path, FakeSdk(), monkeypatch, answer="cancel")
    qtbot.addWidget(app.window)
    app.window.show()
    assert not app.window.close() and app.window.isVisible()
    assert not app.target.exists()
    app.clear_transcript()  # clear asks too; Cancel keeps the transcript
    assert len(app.transcript) == 4 and app.asked[-1] == ("clear", 4)
    monkeypatch.setattr(type(app), "_ask_save", lambda self, r, n, s: "discard")
    app.clear_transcript()
    assert len(app.transcript) == 0 and not app.target.exists()


def test_summary_failure_still_saves_the_transcript(qtbot, qapp, tmp_path, monkeypatch,
                                                   memory_keyring):
    from tests.fakes import api_error

    secrets.set_api_key("sk-fake0000test1111beef")
    app = summary_app(qapp, tmp_path, FakeSdk([api_error(402)]), monkeypatch)
    qtbot.addWidget(app.window)
    app.clear_transcript()
    text = app.target.read_text(encoding="utf-8")
    assert "_Summary unavailable: Your DeepSeek balance is empty." in text
    assert "**09:30:04 You:**" in text
    assert len(app.transcript) == 0  # cleared after saving


def test_no_key_saves_without_asking_deepseek(qtbot, qapp, tmp_path, monkeypatch):
    sdk = FakeSdk([SUMMARY])
    app = summary_app(qapp, tmp_path, sdk, monkeypatch)
    qtbot.addWidget(app.window)
    app.clear_transcript()
    assert "no DeepSeek API key is set" in app.target.read_text(encoding="utf-8")
    assert sdk.requests == []


def test_write_error_keeps_everything(qtbot, qapp, tmp_path, monkeypatch):
    from interview_assistant.app import App

    blocker = tmp_path / "file-not-folder"
    blocker.write_text("x", encoding="utf-8")
    app = summary_app(qapp, tmp_path, FakeSdk(), monkeypatch, path=blocker / "x.md")
    errors = []
    monkeypatch.setattr(App, "_show_save_error", lambda self, path, e: errors.append(path))
    qtbot.addWidget(app.window)
    app.clear_transcript()
    assert errors and len(app.transcript) == 4  # not cleared: nothing was saved


def test_no_prompt_when_off_or_empty(qtbot, qapp, tmp_path, monkeypatch):
    app = summary_app(qapp, tmp_path, FakeSdk(), monkeypatch)
    qtbot.addWidget(app.window)
    app.settings.saving.ask_on_close = False
    app.clear_transcript()
    assert app.asked == [] and len(app.transcript) == 0
    app.settings.saving.ask_on_close = True
    assert app.confirm_save("close") is True and app.asked == []  # nothing to save


def test_choose_save_path_defaults(qtbot, qapp, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QFileDialog

    from interview_assistant.app import App

    app = App(qapp, sm.Settings(), tmp_path / "s.json", usage_log=UsageLog(tmp_path / "u.json"))
    qtbot.addWidget(app.window)
    app.settings.saving.last_folder = str(tmp_path)
    seen = {}

    def fake_dialog(parent, title, start, filters):
        seen["start"] = start
        return str(tmp_path / "My: interview"), filters

    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(fake_dialog))
    path = app._choose_save_path(T0)
    assert Path(seen["start"]) == tmp_path / "Interview 2026-12-10 0930.md"
    assert path == tmp_path / "My interview.md"


def test_saving_setting_round_trips_and_has_a_checkbox(qtbot, tmp_path):
    from interview_assistant.ui.settings_panel import TranscriptionSection

    s = sm.Settings()
    assert s.saving.ask_on_close is True
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    sec = next(x for x in panel.sections if isinstance(x, TranscriptionSection))
    assert sec.ask_save.isChecked()
    sec.ask_save.setChecked(False)
    saved = []
    panel.saved.connect(saved.append)
    panel.apply_btn.click()
    assert saved[-1].saving.ask_on_close is False
    sm.save(saved[-1], tmp_path / "s.json")
    assert sm.load(tmp_path / "s.json").saving.ask_on_close is False


def test_suggest_usage_is_recorded(qtbot, qapp, tmp_path, monkeypatch, memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk(["An answer."], usage={"prompt": 1500, "hit": 1200, "completion": 80})
    app = summary_app(qapp, tmp_path, sdk, monkeypatch, answer="discard")
    qtbot.addWidget(app.window)
    app.window.suggest_btn.click()
    qtbot.waitUntil(lambda: app.usage.totals()[1].get(DEEPSEEK).requests == 1, timeout=3000)
    today = app.usage.totals()[1].get(DEEPSEEK)
    assert (today.cached, today.input, today.output) == (1200, 300, 80) and today.cost > 0


# --- Save button / hotkey ----------------------------------------------------------------------
def test_save_button_saves_now_and_keeps_the_transcript(qtbot, qapp, tmp_path, monkeypatch,
                                                       memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    sdk = FakeSdk([SUMMARY])
    app = summary_app(qapp, tmp_path, sdk, monkeypatch)
    qtbot.addWidget(app.window)
    app.window.show()
    assert app.window.icon_name("save") == "save"
    app.window.save_btn.click()
    assert "A short backend interview." in app.target.read_text(encoding="utf-8")
    assert app.asked == []  # no "save before closing?" question for an explicit save
    assert len(app.transcript) == 4 and "Mostly payments." in app.window.transcript.toPlainText()
    assert app._notice[0] == "interview saved as Interview.md"  # shown while Listening
    # unchanged since the save: closing doesn't ask again
    assert app.confirm_save("close") is True and app.asked == []
    # a new line arrives: now there is something unsaved
    app.transcript.add(seg("mic", 2600, "Thank you!"))
    assert app.confirm_save("close") is True and app.asked == [("close", 5)]


def test_save_with_nothing_transcribed_opens_no_dialog(qtbot, qapp, tmp_path, monkeypatch):
    from interview_assistant.app import App

    app = App(qapp, sm.Settings(), tmp_path / "s.json", usage_log=UsageLog(tmp_path / "u.json"))
    qtbot.addWidget(app.window)
    monkeypatch.setattr(App, "_choose_save_path",
                        lambda self, started: pytest.fail("no dialog for an empty transcript"))
    app.window.save_btn.click()
    assert app._notice[0] == "nothing to save yet"


def test_clearing_forgets_the_saved_state(qtbot, qapp, tmp_path, monkeypatch):
    app = summary_app(qapp, tmp_path, FakeSdk(), monkeypatch, answer="discard")
    qtbot.addWidget(app.window)
    app.save_interview()
    assert app._saved_signature is not None
    app.clear_transcript()
    assert app._saved_signature is None


def test_save_hotkey_action_and_default(qtbot, qapp, tmp_path, monkeypatch):
    from interview_assistant.config.defaults import DEFAULT_HOTKEYS, HOTKEY_LABELS

    assert DEFAULT_HOTKEYS["save_interview"] == "Ctrl+Shift+D"
    assert "save_interview" in HOTKEY_LABELS
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"hotkeys": {"suggest": "Ctrl+Alt+Q"}}), encoding="utf-8")
    assert sm.load(old).hotkeys["save_interview"] == "Ctrl+Shift+D"  # added for old files
    app = summary_app(qapp, tmp_path, FakeSdk(), monkeypatch)
    qtbot.addWidget(app.window)
    app._on_hotkey("save_interview")
    assert app.target.exists()
    app.window.set_hotkey_hints({"save_interview": "Ctrl+Shift+D"})
    assert app.window.save_btn.toolTip() == \
        "Save the interview (transcript + AI summary) (Ctrl+Shift+D)"


def test_hotkeys_page_has_the_save_row(qtbot):
    from interview_assistant.ui.settings_panel import HotkeysSection

    sec = HotkeysSection()
    qtbot.addWidget(sec)
    assert "save_interview" in sec.edits
