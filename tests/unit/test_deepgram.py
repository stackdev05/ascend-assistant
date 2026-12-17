"""Deepgram cloud transcription: client, engine, service wiring, health, settings and the
Settings → Transcription engine list. No real network: httpx2.MockTransport and fakes."""

import io
import json
import time
import wave
from dataclasses import replace
from pathlib import Path

import httpx2 as httpx
import numpy as np
import pytest

from interview_assistant.asr import deepgram as dg
from interview_assistant.asr.model_manager import ModelState, ModelStatus
from interview_assistant.asr.service import TranscriptionService, TranscriptionStatus
from interview_assistant.audio.vad import Utterance
from interview_assistant.config import secrets
from interview_assistant.config import settings as sm
from interview_assistant.core.health import Status, evaluate
from interview_assistant.core.logging_setup import redact
from interview_assistant.ui.settings_panel import SettingsPanel, TranscriptionSection
from tests.fakes import ready_manager
from tests.unit.test_health import healthy

KEY = "dgkey0000test1111aaaa2222bbbb3333cccc4444"  # fake, 40 characters like a real key
PCM = np.zeros(16000, dtype=np.float32)


def answer(text="Hello there.", confidence=0.97):
    return {"results": {"channels": [{"alternatives": [
        {"transcript": text, "confidence": confidence}]}]}}


def client(handler, model="nova-3") -> dg.DeepgramClient:
    return dg.DeepgramClient(KEY, model, transport=httpx.MockTransport(handler))


class FakeDeepgram:
    """DeepgramClient stand-in: queued replies (str or DeepgramError), then 'line N'."""

    def __init__(self, key="", model="nova-3", replies=None, check_error=None, balance=None):
        self.key, self.model = key, model
        self.replies = list(replies or [])
        self.check_error = check_error
        self.balance_reply = balance if balance is not None else dg.DeepgramBalance(
            187.42, "usd", "My project")
        self.balance_calls = 0
        self.calls = 0
        self.closed = False

    def transcribe(self, pcm):
        self.calls += 1
        reply = self.replies.pop(0) if self.replies else f"line {self.calls}"
        if isinstance(reply, Exception):
            raise reply
        return reply, 0.9

    def check(self):
        if self.check_error is not None:
            raise self.check_error

    def balance(self):
        self.balance_calls += 1
        if isinstance(self.balance_reply, Exception):
            raise self.balance_reply
        return self.balance_reply

    def close(self):
        self.closed = True


# --- client ----------------------------------------------------------------------------------
def test_utterance_goes_as_a_wav_with_the_key_and_model():
    seen = {}

    def handler(request: httpx.Request):
        seen["url"], seen["headers"], seen["body"] = request.url, request.headers, request.content
        return httpx.Response(200, json=answer("We dual-wrote for two weeks."))

    text, conf = client(handler).transcribe(PCM)
    assert (text, conf) == ("We dual-wrote for two weeks.", 0.97)
    assert seen["url"].path == "/v1/listen"
    assert dict(seen["url"].params) == {"model": "nova-3", "language": "en",
                                        "smart_format": "true"}
    assert seen["headers"]["authorization"] == f"Token {KEY}"
    assert seen["headers"]["content-type"] == "audio/wav"
    with wave.open(io.BytesIO(seen["body"])) as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (
            1, 2, 16000, 16000)


def test_wav_is_clipped_16_bit():
    loud = np.array([2.0, -2.0, 0.5], dtype=np.float32)
    with wave.open(io.BytesIO(dg.wav_bytes(loud))) as w:
        samples = np.frombuffer(w.readframes(3), dtype="<i2")
    assert samples.tolist() == [32767, -32767, 16383]


@pytest.mark.parametrize("status,body,message,config,retry", [
    (401, {"err_code": "INVALID_AUTH"}, "API key rejected by Deepgram", True, False),
    (402, {"err_code": "ASR_PAYMENT_REQUIRED"}, "Deepgram account is out of credit", True,
     False),
    (403, {"err_code": "INSUFFICIENT_PERMISSIONS"}, "can't use the nova-3 model", True, False),
    (429, {"err_code": "TOO_MANY_REQUESTS"}, "too many requests", False, True),
    (503, {}, "server error (503)", False, True),
    (400, {"err_code": "Bad Request"}, "couldn't read the audio", False, False),
])
def test_errors_are_clear_and_classified(status, body, message, config, retry):
    c = client(lambda r: httpx.Response(status, json=body))
    with pytest.raises(dg.DeepgramError) as e:
        c.transcribe(PCM)
    assert message in e.value.message and e.value.status == status
    assert (e.value.config, e.value.retry) == (config, retry)
    assert KEY not in e.value.message


def test_no_connection_and_timeouts_are_retryable():
    def offline(request):
        raise httpx.ConnectError("no route", request=request)

    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    for handler, text in ((offline, "can't reach Deepgram"), (slow, "didn't answer in time")):
        with pytest.raises(dg.DeepgramError) as e:
            client(handler).transcribe(PCM)
        assert text in e.value.message and e.value.retry


def test_unexpected_answer_is_an_error():
    with pytest.raises(dg.DeepgramError, match="unexpected answer"):
        client(lambda r: httpx.Response(200, json={"results": {}})).transcribe(PCM)


def test_key_check():
    def projects(status, body):
        def handler(request):
            assert request.url.path == "/v1/projects" and request.method == "GET"
            return httpx.Response(status, json=body)
        return handler

    client(projects(200, {"projects": [{"project_id": "p", "name": "x"}]})).check()
    # authenticated, but the key may not list projects: still a working key
    client(projects(403, {"err_code": "INSUFFICIENT_PERMISSIONS"})).check()
    with pytest.raises(dg.DeepgramError) as e:
        client(projects(401, {"err_code": "INVALID_AUTH"})).check()
    assert e.value.config


# --- balance -----------------------------------------------------------------------------------
def balance_client(projects, balances, seen=None):
    def handler(request: httpx.Request):
        if seen is not None:
            seen.append((request.url.path, request.headers["Authorization"]))
        if request.url.path == "/v1/projects":
            return projects if isinstance(projects, httpx.Response) else httpx.Response(
                200, json={"projects": projects})
        return balances if isinstance(balances, httpx.Response) else httpx.Response(
            200, json={"balances": balances})
    return client(handler)


def test_balance_sums_the_projects_balances():
    seen = []
    c = balance_client([{"project_id": "p 1", "name": "Mine"}, {"project_id": "p2"}],
                       [{"balance_id": "a", "amount": 150.5, "units": "usd"},
                        {"balance_id": "b", "amount": 36.92, "units": "usd"},
                        {"balance_id": "c", "amount": 9, "units": "hour"}], seen)
    bal = c.balance()
    assert (bal.amount, bal.units, bal.project, bal.count) == (187.42, "usd", "Mine", 3)
    assert bal.text == "$187.42" and bal.is_usd and not bal.empty
    assert seen == [("/v1/projects", f"Token {KEY}"), ("/v1/projects/p 1/balances",
                                                         f"Token {KEY}")]


def test_balance_edge_cases():
    assert balance_client([{"project_id": "p"}], []).balance().count == 0
    empty = balance_client([{"project_id": "p"}], [{"amount": 0, "units": "usd"}]).balance()
    assert empty.empty and empty.text == "$0.00"
    assert dg.DeepgramBalance(3, "hour", "").text == "3.00 hour"
    with pytest.raises(dg.DeepgramError, match="no Deepgram project"):
        balance_client([], []).balance()


@pytest.mark.parametrize("on_projects, response, message", [
    (False, httpx.Response(403, json={"err_code": "FORBIDDEN"}), dg.BALANCE_FORBIDDEN),
    (False, httpx.Response(401, json={"err_code": "INSUFFICIENT_PERMISSIONS"}),
     dg.BALANCE_FORBIDDEN),
    (True, httpx.Response(401, json={"err_code": "INSUFFICIENT_PERMISSIONS"}),
     dg.BALANCE_FORBIDDEN),
    (True, httpx.Response(401, json={"err_code": "INVALID_AUTH"}),
     "API key rejected by Deepgram"),
    (False, httpx.Response(503), "Deepgram server error (503)"),
])
def test_balance_errors(on_projects, response, message):
    ok_projects = [{"project_id": "p"}]
    c = (balance_client(response, []) if on_projects else balance_client(ok_projects, response))
    with pytest.raises(dg.DeepgramError) as e:
        c.balance()
    assert e.value.message == message


# --- engine ------------------------------------------------------------------------------------
def test_engine_has_the_whisper_call_shape():
    engine = dg.DeepgramEngine(FakeDeepgram(replies=["Hi.", ""]))
    segments, _info = engine.transcribe(PCM, language="en", beam_size=1, vad_filter=False)
    assert [s.text for s in segments] == ["Hi."]
    assert (segments[0].no_speech_prob, segments[0].avg_logprob) == (0.0, 0.0)
    assert engine.transcribe(PCM)[0] == []  # silence: no segment
    st = engine.status()
    assert st.state is ModelState.READY and st.remote and st.name == "Deepgram nova-3"


def test_engine_failure_shows_in_status_and_clears_with_the_next_sentence():
    changes = []
    fake = FakeDeepgram(replies=[dg.DeepgramError("API key rejected by Deepgram", status=401,
                                                  config=True), "Back again."])
    engine = dg.DeepgramEngine(fake, on_change=lambda: changes.append(1))
    assert engine.transcribe(PCM) == ([], None)  # the sentence is skipped, never raised
    st = engine.status()
    assert st.state is ModelState.FAILED and st.config_required
    assert st.error == "API key rejected by Deepgram"
    assert [s.text for s in engine.transcribe(PCM)[0]] == ["Back again."]
    assert engine.status().state is ModelState.READY and len(changes) == 2


def test_engine_retries_once_after_a_dropped_connection():
    sleeps = []
    fake = FakeDeepgram(replies=[dg.DeepgramError("can't reach Deepgram", retry=True), "Ok."])
    engine = dg.DeepgramEngine(fake, sleep=sleeps.append)
    assert [s.text for s in engine.transcribe(PCM)[0]] == ["Ok."]
    assert fake.calls == 2 and sleeps == [dg.RETRY_DELAY_S]
    rejected = FakeDeepgram(replies=[dg.DeepgramError("no", status=401, config=True)])
    dg.DeepgramEngine(rejected, sleep=sleeps.append).transcribe(PCM)
    assert rejected.calls == 1  # a rejected key isn't retried


def test_engine_reports_the_audio_seconds_it_sends():
    usage = []
    fake = FakeDeepgram(replies=[dg.DeepgramError("can't reach Deepgram", retry=True), "Ok.",
                                 "", dg.DeepgramError("no", status=402, config=True)])
    engine = dg.DeepgramEngine(fake, sleep=lambda _s: None,
                               on_usage=lambda m, sec: usage.append((m, sec)))
    engine.transcribe(np.zeros(24000, dtype=np.float32))  # retried: counted once
    engine.transcribe(PCM)  # silence is billed too
    engine.transcribe(PCM)  # refused: not billed
    assert usage == [("nova-3", 1.5), ("nova-3", 1.0)]


def test_engine_key_check_runs_in_the_background():
    good = dg.DeepgramEngine(FakeDeepgram())
    good.verify_async()
    deadline = time.monotonic() + 2
    while good.status().state is not ModelState.READY and time.monotonic() < deadline:
        time.sleep(0.01)
    assert good.status().state is ModelState.READY
    bad = dg.DeepgramEngine(FakeDeepgram(check_error=dg.DeepgramError(
        "API key rejected by Deepgram", status=401, config=True)))
    bad.verify_async()
    deadline = time.monotonic() + 2
    while bad.status().state is not ModelState.FAILED and time.monotonic() < deadline:
        time.sleep(0.01)
    assert bad.status().config_required


# --- service -----------------------------------------------------------------------------------
def deepgram_service(key=KEY, replies=None, created=None):
    def factory(k, model):
        fake = FakeDeepgram(k, model, replies)
        if created is not None:
            created.append(fake)
        return fake

    asr = replace(sm.AsrSettings(), engine="deepgram")
    manager = ready_manager()
    service = TranscriptionService(asr, Path("."), manager=manager, deepgram_factory=factory,
                                   get_deepgram_key=lambda: key)
    return service, manager


def test_service_transcribes_with_deepgram_and_skips_the_local_model(qtbot):
    created = []
    service, manager = deepgram_service(replies=["Tell me about yourself."], created=created)
    lines = []
    service.transcript.connect(lines.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=2000)
        st = service.status().model
        assert st.remote and st.name == "Deepgram nova-3"
        assert manager.loads == []  # Whisper isn't loaded (or downloaded) for Deepgram
        now = time.monotonic()
        service._worker.submit(Utterance("loopback", PCM, now - 1.0, now, now))
        qtbot.waitUntil(lambda: bool(lines), timeout=3000)
        assert lines[0].text == "Tell me about yourself." and lines[0].source == "loopback"
        assert created[0].key == KEY and created[0].model == "nova-3"
        with qtbot.waitSignal(service.cloud_usage, timeout=3000) as sig:
            service._worker.submit(Utterance("mic", PCM, now - 1.0, now, now))
        assert sig.args == ["nova-3", 1.0]
    finally:
        service.stop()
    assert created[0].closed


def test_service_without_a_key_asks_for_one(qtbot):
    service, _ = deepgram_service(key=None)
    service.start()
    try:
        st = service.status().model
        assert st.state is ModelState.FAILED and st.config_required and st.remote
        assert "Deepgram API key missing" in st.error
        assert service._current_model() is None  # nothing is sent anywhere
    finally:
        service.stop()


def test_switching_engines_and_keys(qtbot):
    created = []
    service, manager = deepgram_service(created=created)
    service.start()
    try:
        local = replace(sm.AsrSettings(), engine="local")
        service.apply_settings(local)
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        assert not service.status().model.remote and manager.loads
        service.apply_settings(replace(local, engine="deepgram",
                                       deepgram_model="nova-2-meeting"))
        assert created[-1].model == "nova-2-meeting" and service.cloud
        service._get_deepgram_key = lambda: "another-key-000000000000"
        service.apply_settings(replace(local, engine="deepgram",
                                       deepgram_model="nova-2-meeting"))
        assert created[-1].key == "another-key-000000000000" and created[-2].closed
    finally:
        service.stop()


# --- health ------------------------------------------------------------------------------------
def remote(state, **kw):
    return TranscriptionStatus(ModelStatus(state, "Deepgram nova-3", remote=True, **kw),
                               True, 0.3, 0, False)


def test_health_explains_deepgram_problems():
    missing = evaluate(healthy(asr=remote(ModelState.FAILED, error=dg.KEY_MISSING,
                                          config_required=True)))
    assert missing.status is Status.CONFIG_REQUIRED and "key missing" in missing.message
    offline = evaluate(healthy(asr=remote(ModelState.FAILED, error="can't reach Deepgram")))
    assert offline.status is Status.ERROR and offline.message == "Deepgram: can't reach Deepgram"
    checking = evaluate(healthy(asr=remote(ModelState.LOADING)))
    assert checking.status is Status.INITIALIZING
    assert checking.message == "connecting to Deepgram…"
    ok = evaluate(healthy(asr=remote(ModelState.READY), model_name="Deepgram nova-3"))
    assert ok.status is Status.LISTENING
    model = next(c for c in ok.checks if c.name == "Speech model")
    assert model.detail.startswith("Deepgram nova-3")


# --- settings, keys, logs ----------------------------------------------------------------------
def test_engine_settings_are_validated():
    s = sm.Settings()
    assert (s.asr.engine, s.asr.deepgram_model) == ("local", "nova-3")
    bad = sm.Settings.from_dict({"asr": {"engine": "cloud9", "deepgram_model": "nova-99"}})
    assert (bad.asr.engine, bad.asr.deepgram_model) == ("local", "nova-3")
    good = sm.Settings.from_dict({"asr": {"engine": "deepgram",
                                          "deepgram_model": "nova-2-phonecall"}})
    assert sm.engine_label(good.asr) == "Deepgram nova-2-phonecall"
    assert sm.engine_label(s.asr) == "small.en"


def test_deepgram_key_is_stored_apart_from_the_deepseek_key(memory_keyring):
    secrets.set_api_key("sk-fake0000test1111beef")
    secrets.set_deepgram_key(KEY)
    assert secrets.get_api_key() == "sk-fake0000test1111beef"
    assert secrets.get_deepgram_key() == KEY
    secrets.set_deepgram_key("")
    assert secrets.get_deepgram_key() is None and secrets.get_api_key() is not None


def test_logs_redact_the_deepgram_header_but_not_ordinary_words():
    assert redact(f"Authorization: Token {KEY}") == "Authorization: Token ***"
    assert redact("Token usage: 1200 prompt tokens") == "Token usage: 1200 prompt tokens"


def test_settings_file_never_holds_the_key(tmp_path, memory_keyring):
    s = sm.Settings()
    s.asr.engine = "deepgram"
    sm.save(s, tmp_path / "s.json")
    secrets.set_deepgram_key(KEY)
    assert KEY not in (tmp_path / "s.json").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "s.json").read_text(encoding="utf-8"))["asr"]["engine"] == \
        "deepgram"


# --- Settings → Transcription ----------------------------------------------------------------
def section(qtbot, settings=None, factory=None) -> TranscriptionSection:
    sec = TranscriptionSection(deepgram_factory=factory or FakeDeepgram)  # never the network
    qtbot.addWidget(sec)
    sec.load(settings or sm.Settings())
    return sec


def test_engine_list_is_fixed_with_local_current(qtbot, memory_keyring):
    sec = section(qtbot)
    names = [sec.engine_list.item(i).text() for i in range(sec.engine_list.count())]
    assert names == ["Local (this PC)", "Deepgram (cloud)"]
    assert sec.current_engine == "local" and sec.engine_list.item(0).font().bold()
    assert not sec.current_badge.isHidden() and sec.current_btn.isHidden()
    assert sec.engine_pages.currentIndex() == 0
    sec.engine_list.setCurrentRow(1)  # view Deepgram: its settings, not current yet
    assert sec.engine_pages.currentIndex() == 1 and sec.current_engine == "local"
    assert sec.current_badge.isHidden() and not sec.current_btn.isHidden()
    assert "sent to Deepgram" in sec.privacy_note.text()


def test_set_deepgram_current_needs_a_key_then_saves_it(qtbot, memory_keyring):
    sec = section(qtbot)
    problems = []
    sec.problems_changed.connect(problems.append)
    sec.engine_list.setCurrentRow(1)
    sec.current_btn.click()
    assert sec.current_engine == "deepgram" and problems[-1] is True
    assert "Add your Deepgram API key" in sec.key_problem.text()
    sec.key_edit.setText(f"  {KEY}  ")
    assert problems[-1] is False and not sec.has_problems()
    sec.dg_model.setCurrentIndex(sec.dg_model.findData("nova-2-meeting"))
    s = sm.Settings()
    sec.apply(s)
    assert (s.asr.engine, s.asr.deepgram_model) == ("deepgram", "nova-2-meeting")
    assert secrets.get_deepgram_key() == KEY


def test_double_click_sets_the_engine_and_reset_keeps_the_key(qtbot, memory_keyring):
    secrets.set_deepgram_key(KEY)
    sec = section(qtbot)
    assert sec.key_edit.text() == KEY
    sec.engine_list.itemDoubleClicked.emit(sec.engine_list.item(1))
    assert sec.current_engine == "deepgram"
    sec.reset_defaults()
    assert sec.current_engine == "local" and sec.key_edit.text() == KEY


def test_test_connection_reports_both_ways(qtbot, memory_keyring):
    outcomes = {"good": None, "bad": dg.DeepgramError("API key rejected by Deepgram",
                                                      status=401, config=True)}

    def factory(key, model):
        return FakeDeepgram(key, model, check_error=outcomes[key])

    sec = section(qtbot, factory=factory)
    sec.engine_list.setCurrentRow(1)
    sec.key_edit.setText("good")
    sec.test_btn.click()
    qtbot.waitUntil(lambda: sec.test_btn.isEnabled() and "✓" in sec.test_result.text(),
                    timeout=3000)
    sec.key_edit.setText("bad")
    sec.test_btn.click()
    qtbot.waitUntil(lambda: "✗ API key rejected by Deepgram" == sec.test_result.text(),
                    timeout=3000)
    sec.key_edit.setText("")
    sec.test_btn.click()
    assert "Enter a Deepgram API key" in sec.test_result.text()


def test_balance_is_checked_only_once_deepgram_is_viewed(qtbot, memory_keyring):
    secrets.set_deepgram_key(KEY)
    created = []

    def factory(key, model):
        created.append(FakeDeepgram(key, model))
        return created[-1]

    sec = section(qtbot, factory=factory)
    assert created == []  # Local is shown: no call to Deepgram
    sec.engine_list.setCurrentRow(1)
    qtbot.waitUntil(lambda: "$187.42" in sec.dg_balance_lbl.text(), timeout=3000)
    assert "about 726 h of audio" in sec.dg_balance_lbl.text()
    assert "My project" in sec.dg_balance_lbl.toolTip()
    assert created[0].key == KEY and created[0].closed
    sec.engine_list.setCurrentRow(0)
    sec.engine_list.setCurrentRow(1)
    assert len(created) == 1  # not again on every visit
    sec.dg_balance_btn.click()
    qtbot.waitUntil(lambda: len(created) == 2 and sec.dg_balance_btn.isEnabled(), timeout=3000)


@pytest.mark.parametrize("reply, shown", [
    (dg.DeepgramBalance(0.0, "usd", "P"), "Add credit"),
    (dg.DeepgramBalance(0.0, "usd", "P", count=0), "No prepaid balance"),
    (dg.DeepgramBalance(1.0, "usd", "P"), "about 3.9 h of audio"),
    (dg.DeepgramError(dg.BALANCE_FORBIDDEN, status=403), "Owner or Admin"),
])
def test_balance_states(qtbot, memory_keyring, reply, shown):
    secrets.set_deepgram_key(KEY)
    sec = section(qtbot, factory=lambda k, m: FakeDeepgram(k, m, balance=reply))
    sec.engine_list.setCurrentRow(1)
    qtbot.waitUntil(lambda: shown in sec.dg_balance_lbl.text(), timeout=3000)


def test_balance_without_a_key_and_after_a_test(qtbot, memory_keyring):
    sec = section(qtbot, factory=lambda k, m: FakeDeepgram(k, m, balance=dg.DeepgramBalance(
        25.0, "usd", "Typed")))
    sec.engine_list.setCurrentRow(1)
    assert "Add a Deepgram API key" in sec.dg_balance_lbl.text()
    sec.key_edit.setText(KEY)
    sec.test_btn.click()  # the typed key's balance, before it is saved
    qtbot.waitUntil(lambda: "$25.00" in sec.dg_balance_lbl.text(), timeout=3000)


def test_panel_marks_the_page_while_deepgram_has_no_key(qtbot, memory_keyring):
    s = sm.Settings()
    s.asr.engine = "deepgram"
    panel = SettingsPanel(s)
    qtbot.addWidget(panel)
    row = next(i for i, x in enumerate(panel.sections) if isinstance(x, TranscriptionSection))
    assert panel.nav.item(row).toolTip() == "Needs attention"
    panel.sections[row].key_edit.setText(KEY)
    assert panel.nav.item(row).toolTip() == ""


def test_saving_deepgram_in_settings_switches_the_running_app(qtbot, qapp, tmp_path,
                                                              memory_keyring):
    from interview_assistant.app import App

    created = []

    def factory(key, model):
        created.append(FakeDeepgram(key, model))
        return created[-1]

    service = TranscriptionService(sm.Settings().asr, Path("."), manager=ready_manager(),
                                   deepgram_factory=factory)
    app = App(qapp, sm.Settings(), tmp_path / "s.json", transcription=service)
    qtbot.addWidget(app.window)
    service.start()
    try:
        panel = SettingsPanel(app.settings, app.window, transcription=service)
        qtbot.addWidget(panel)
        panel.saved.connect(app._on_settings_saved)
        sec = next(x for x in panel.sections if isinstance(x, TranscriptionSection))
        sec.engine_list.setCurrentRow(1)
        sec.current_btn.click()
        sec.key_edit.setText(KEY)
        panel._save()
        assert sm.load(tmp_path / "s.json").asr.engine == "deepgram"
        assert created and created[-1].key == KEY  # read back from Credential Manager
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY,
                        timeout=2000)
        assert service.status().model.name == "Deepgram nova-3"
        assert "Deepgram nova-3" in sec.state.text()
        now = time.monotonic()
        service._worker.submit(Utterance("mic", np.zeros(32000, np.float32), now - 2, now, now))
        qtbot.waitUntil(lambda: app.usage.totals(1)[1].get("deepgram").requests == 1, timeout=3000)
        today = app.usage.totals(1)[1].get("deepgram")
        assert today.seconds == 2.0 and today.cost == pytest.approx(2 / 60 * 0.0043)
    finally:
        service.stop()
