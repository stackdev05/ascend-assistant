"""Claude and Gemini clients, the provider registry, keys per provider and the error table.

Claude runs through the real anthropic SDK over an httpx2.MockTransport that serves SSE, so
the request body and the stream parsing are both checked. Nothing reaches the network.
"""

import json
import threading

import anthropic
import httpx2
import openai
import pytest

from ascend_assistant.config import secrets
from ascend_assistant.config import settings as sm
from ascend_assistant.core.logging_setup import redact
from ascend_assistant.llm.claude import EXHAUSTED, FALLBACK_BETA, REFUSED, ClaudeClient
from ascend_assistant.llm.deepseek import DeepSeekClient
from ascend_assistant.llm.errors import ErrorKind, LlmError, message
from ascend_assistant.llm.gemini import GEMINI_BASE_URL, GeminiClient
from ascend_assistant.llm.providers import PROVIDERS, Endpoint, make_client, provider
from ascend_assistant.ui.widgets.answer_view import NO_SUGGESTION
from tests.fakes import FakeSdk

MESSAGES = [{"role": "system", "content": "You are my interview coach."},
            {"role": "user", "content": "Interviewer: Why this company?"}]


# --- Claude over a mock transport --------------------------------------------------------------
def sse(*events: dict) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


def claude_events(texts=("Because ", "of the team."), stop="end_turn", usage=None):
    usage = usage or {"input_tokens": 12, "output_tokens": 1,
                      "cache_creation_input_tokens": 300, "cache_read_input_tokens": 0}
    out = [{"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-opus-5-5",
        "content": [], "stop_reason": None, "stop_sequence": None, "usage": usage}},
        {"type": "content_block_start", "index": 0,
         "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "thinking_delta", "thinking": "hidden reasoning"}},
        {"type": "content_block_delta", "index": 0,
         "delta": {"type": "signature_delta", "signature": "sig"}},
        {"type": "content_block_stop", "index": 0}]
    if texts:
        out.append({"type": "content_block_start", "index": 1,
                    "content_block": {"type": "text", "text": ""}})
        out += [{"type": "content_block_delta", "index": 1,
                 "delta": {"type": "text_delta", "text": t}} for t in texts]
        out.append({"type": "content_block_stop", "index": 1})
    out += [{"type": "message_delta", "delta": {"stop_reason": stop, "stop_sequence": None},
             "usage": {"output_tokens": 40}},
            {"type": "message_stop"}]
    return sse(*out)


class Server:
    """Answers each request with the next queued response; records requests."""

    def __init__(self, *responses) -> None:
        self.responses = list(responses)
        self.requests: list[httpx2.Request] = []

    def __call__(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        reply = self.responses.pop(0)
        if isinstance(reply, bytes):
            return httpx2.Response(200, content=reply,
                                   headers={"content-type": "text/event-stream"})
        return reply

    def body(self, i: int = 0) -> dict:
        return json.loads(self.requests[i].content)


def claude(server: Server) -> ClaudeClient:
    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(server))
    return ClaudeClient("sk-ant-fake0000test", http_client=http)


def error_response(status: int, etype: str, msg: str = "nope") -> httpx2.Response:
    return httpx2.Response(status, headers={"retry-after-ms": "1"},
                           json={"type": "error", "error": {"type": etype, "message": msg}})


def test_claude_streams_text_and_reports_usage_once():
    server = Server(claude_events())
    seen = []
    out = list(claude(server).stream_chat(MESSAGES, "claude-opus-5-5", 600, 0.7,
                                          threading.Event(), on_usage=seen.append))
    assert "".join(out) == "Because of the team."  # the thinking text is never yielded
    assert len(seen) == 1
    assert seen[0]["cache_creation_input_tokens"] == 300 and seen[0]["output_tokens"] == 40


def test_claude_request_body():
    server = Server(claude_events(), claude_events(), claude_events())
    client = claude(server)
    list(client.stream_chat(MESSAGES, "claude-opus-5-5", 600, 0.7, threading.Event()))
    body = server.body()
    assert body["system"] == [{"type": "text", "text": "You are my interview coach.",
                               "cache_control": {"type": "ephemeral"}}]
    assert body["messages"] == [MESSAGES[1]]  # no system turn left in messages
    assert body["output_config"] == {"effort": "low"}
    assert body["max_tokens"] == 600 + 8192
    assert body["fallbacks"] == "default"
    assert FALLBACK_BETA in server.requests[0].headers["anthropic-beta"]
    assert "temperature" not in body and "thinking" not in body and body["stream"] is True
    list(client.stream_chat(MESSAGES, "claude-sonnet-5-5", 600, 0.7, threading.Event(),
                            thinking=True))
    body = server.body(1)
    assert body["output_config"] == {"effort": "medium"} and body["max_tokens"] == 600 + 16384
    list(client.stream_chat(MESSAGES, "claude-haiku-5-5", 600, 0.7, threading.Event()))
    body = server.body(2)
    assert "fallbacks" not in body  # Haiku has no server-side fallback
    assert "anthropic-beta" not in server.requests[2].headers


def test_claude_refusal_and_empty_answer_are_errors():
    with pytest.raises(LlmError) as e:
        list(claude(Server(claude_events(stop="refusal"))).stream_chat(
            MESSAGES, "claude-opus-5-5", 600, 0.7, threading.Event()))
    assert e.value.message == REFUSED
    with pytest.raises(LlmError) as e:
        list(claude(Server(claude_events(texts=(), stop="max_tokens"))).stream_chat(
            MESSAGES, "claude-opus-5-5", 600, 0.7, threading.Event()))
    assert e.value.message == EXHAUSTED


def test_claude_cancel_stops_without_usage():
    seen = []
    cancel = threading.Event()
    gen = claude(Server(claude_events(texts=("a", "b", "c")))).stream_chat(
        MESSAGES, "claude-opus-5-5", 600, 0.7, cancel, on_usage=seen.append)
    first = next(gen)
    cancel.set()
    assert first == "a" and list(gen) == [] and seen == []


@pytest.mark.parametrize("response, kind", [
    (error_response(401, "authentication_error"), ErrorKind.AUTH),
    (error_response(403, "permission_error"), ErrorKind.AUTH),
    (error_response(402, "billing_error"), ErrorKind.BALANCE),
    (error_response(400, "invalid_request_error",
                    "Your credit balance is too low to access the Anthropic API."),
     ErrorKind.BALANCE),
    (error_response(429, "rate_limit_error"), ErrorKind.RATE_LIMIT),
    (error_response(529, "overloaded_error"), ErrorKind.SERVER),
    (error_response(400, "invalid_request_error", "max_tokens: too large"),
     ErrorKind.BAD_REQUEST),
])
def test_claude_errors_map_to_kinds(response, kind):
    server = Server(response, response)  # 429/529 are retried once
    with pytest.raises(LlmError) as e:
        list(claude(server).stream_chat(MESSAGES, "claude-opus-5-5", 600, 0.7,
                                        threading.Event()))
    assert e.value.kind is kind
    assert "sk-ant" not in e.value.message
    if kind is ErrorKind.BAD_REQUEST:
        assert e.value.message == "Claude refused the request: max_tokens: too large"
    elif kind is ErrorKind.AUTH:
        assert e.value.message.startswith("Claude rejected the API key")


def test_claude_network_failure_and_models():
    def down(request):
        raise httpx2.ConnectError("no route")

    http = anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(down))
    client = ClaudeClient("sk-ant-fake0000test", http_client=http)
    with pytest.raises(LlmError) as e:
        client.list_models()
    assert e.value.kind is ErrorKind.NETWORK and "Claude" in e.value.message
    page = {"data": [{"type": "model", "id": i, "display_name": i,
                      "created_at": "2026-11-01T00:00:00Z"}
                     for i in ("claude-opus-5-5", "claude-haiku-5-5")],
            "has_more": False, "first_id": "claude-opus-5-5", "last_id": "claude-haiku-5-5"}
    server = Server(httpx2.Response(200, json=page))
    client = claude(server)
    assert client.list_models() == ["claude-haiku-5-5", "claude-opus-5-5"]
    headers = server.requests[0].headers  # the SDK sends the key as x-api-key or a Bearer token
    sent = headers.get("x-api-key", "") + headers.get("authorization", "")
    assert "sk-ant-fake0000test" in sent
    assert client.balance() is None


# --- Gemini over the OpenAI SDK ---------------------------------------------------------------
def test_gemini_params_ask_for_minimal_or_low_reasoning():
    sdk = FakeSdk(["Short.", "Short."], models=("models/gemini-3.8-flash",
                                               "models/text-embedding-004"))
    client = GeminiClient("AIzaFake0000test", sdk_client=sdk)
    assert list(client.stream_chat(MESSAGES, "gemini-3.8-flash", 600, 0.6,
                                   threading.Event())) == ["Short."]
    req = sdk.requests[0]
    assert req["reasoning_effort"] == "minimal" and req["max_tokens"] == 600 + 2048
    assert req["temperature"] == 0.6 and req["stream_options"] == {"include_usage": True}
    assert "extra_body" not in req  # DeepSeek's thinking switch is never sent
    list(client.stream_chat(MESSAGES, "gemini-3.8-flash", 600, 0.6, threading.Event(),
                            thinking=True))
    assert sdk.requests[1]["reasoning_effort"] == "low"
    assert sdk.requests[1]["max_tokens"] == 600 + 16384
    assert client.list_models() == ["gemini-3.8-flash"]
    assert client.balance() is None


def test_gemini_stream_without_usage_still_answers():
    sdk = FakeSdk(["Fine."])  # no usage chunk at the end
    seen = []
    client = GeminiClient("AIzaFake0000test", sdk_client=sdk)
    assert list(client.stream_chat(MESSAGES, "gemini-3.8-flash", 600, 0.6,
                                   threading.Event(), on_usage=seen.append)) == ["Fine."]
    assert seen == []


def gemini_error(status: int, msg: str) -> openai.APIStatusError:
    req = httpx2.Request("POST", GEMINI_BASE_URL + "chat/completions")
    body = [{"error": {"code": status, "message": msg, "status": "FAILED_PRECONDITION"}}]
    resp = httpx2.Response(status, request=req, json=body)
    return openai.BadRequestError(f"Error code: {status}", response=resp,
                                  body={"error": body[0]["error"]})


def test_gemini_region_block_and_bad_key_are_named():
    for msg, kind in (("User location is not supported for the API use.", ErrorKind.REGION),
                      ("API key not valid. Please pass a valid API key.", ErrorKind.AUTH)):
        sdk = FakeSdk([gemini_error(400, msg)])
        with pytest.raises(LlmError) as e:
            list(GeminiClient("AIzaFake0000test", sdk_client=sdk).stream_chat(
                MESSAGES, "gemini-3.8-flash", 600, 0.6, threading.Event()))
        assert e.value.kind is kind and "Gemini" in e.value.message
    assert "Settings → API" in message(ErrorKind.REGION, "Gemini")


# --- registry, settings, keys, redaction -------------------------------------------------------
def test_make_client_picks_the_provider():
    assert isinstance(make_client(Endpoint("claude", "sk-ant-x")), ClaudeClient)
    assert isinstance(make_client(Endpoint("gemini", "AIzax")), GeminiClient)
    ds = make_client(Endpoint("deepseek", "sk-x", "https://example.test"))
    assert isinstance(ds, DeepSeekClient)
    assert str(ds._sdk.base_url).startswith("https://example.test")
    assert provider("nonsense") is PROVIDERS["deepseek"]
    assert [p.label for p in PROVIDERS.values()] == ["DeepSeek", "Claude", "Gemini"]
    assert not PROVIDERS["claude"].takes_temperature and PROVIDERS["deepseek"].has_balance


def test_settings_validate_provider_and_models():
    s = sm.Settings.from_dict({"llm": {"provider": "claude", "claude_model": "claude-sonnet-5-5",
                                       "gemini_model": "  "}})
    assert s.llm.provider == "claude" and sm.llm_model(s.llm) == "claude-sonnet-5-5"
    assert s.llm.gemini_model == "gemini-3.8-flash"  # blank falls back to the default
    assert sm.llm_model(s.llm, "deepseek") == s.llm.model
    old = sm.Settings.from_dict({"llm": {"model": "deepseek-v4-pro"}})  # file from v0.1
    assert old.llm.provider == "deepseek" and sm.llm_model(old.llm) == "deepseek-v4-pro"
    assert old.llm.claude_model == "claude-opus-5-5"
    assert sm.Settings.from_dict({"llm": {"provider": "gpt"}}).llm.provider == "deepseek"


def test_keys_are_stored_per_provider(memory_keyring):
    secrets.set_llm_key("deepseek", "sk-fake0000deep")
    secrets.set_llm_key("claude", "sk-ant-fake0000claude")
    secrets.set_llm_key("gemini", "AIzaFake0000gemini")
    assert secrets.get_api_key() == "sk-fake0000deep"  # the old name still reads DeepSeek's
    assert secrets.get_llm_key("claude") == "sk-ant-fake0000claude"
    assert secrets.get_llm_key("gemini") == "AIzaFake0000gemini"
    secrets.set_llm_key("claude", "")
    assert secrets.get_llm_key("claude") is None and secrets.get_llm_key("gemini")


def test_logs_redact_every_provider_key():
    line = redact("keys sk-ant-api03-abcdefghijkl AIzaSyA1234567890abcdefghijklmn sk-abcdef1234")
    assert "abcdefghijkl" not in line and "1234567890abcdef" not in line
    assert "abcdef1234" not in line and line.count("***") == 3


# --- the app routes answers and summaries to the current provider ------------------------------
def recording_factory(sdk, endpoints):
    def factory(ep):
        endpoints.append(ep)
        return DeepSeekClient(ep.key, "https://fake.test", sdk_client=sdk)

    return factory


def provider_app(qapp, tmp_path, sdk, endpoints, monkeypatch, provider_id, model_field, model):
    from ascend_assistant.app import App
    from ascend_assistant.core.usage import UsageLog
    from ascend_assistant.llm.worker import LlmWorker
    from tests.unit.test_usage_and_saving import INTERVIEW

    s = sm.Settings()
    s.llm.provider = provider_id
    setattr(s.llm, model_field, model)
    app = App(qapp, s, tmp_path / "s.json", llm=LlmWorker(recording_factory(sdk, endpoints)),
              usage_log=UsageLog(tmp_path / "u.json"))
    monkeypatch.setattr(App, "_ask_save", lambda self, reason, lines, span: "save")
    monkeypatch.setattr(App, "_choose_save_path",
                        lambda self, started: tmp_path / "out" / "Interview.md")
    for seg in INTERVIEW:
        app.transcript.add(seg)
    return app


def test_an_empty_answer_is_a_quiet_note_not_an_error(qtbot, qapp, tmp_path, monkeypatch,
                                                      memory_keyring):
    secrets.set_api_key("sk-fake0000deepseek")
    sdk = FakeSdk([" ", "An answer."])
    app = provider_app(qapp, tmp_path, sdk, [], monkeypatch,
                       "deepseek", "model", "deepseek-flash")
    qtbot.addWidget(app.window)
    view = app.window.answer
    app.window.suggest_btn.click()
    qtbot.waitUntil(lambda: view._state.text() == NO_SUGGESTION, timeout=3000)
    assert not view.streaming and view._error.isHidden() and not app.key_rejected
    app.window.suggest_btn.click()  # the note goes away with the next answer
    qtbot.waitUntil(lambda: "An answer." in view.plain_text() and not view.streaming,
                    timeout=3000)
    assert view._state.isHidden()


def test_answers_and_summaries_use_the_current_provider(qtbot, qapp, tmp_path, monkeypatch,
                                                        memory_keyring):
    secrets.set_api_key("sk-fake0000deepseek")
    secrets.set_llm_key("claude", "sk-ant-fake0000claude")
    sdk = FakeSdk(["An answer.", "## Overview\nFine."],
                  usage={"prompt": 100, "hit": 0, "completion": 10})
    endpoints = []
    app = provider_app(qapp, tmp_path, sdk, endpoints, monkeypatch,
                       "claude", "claude_model", "claude-sonnet-5-5")
    qtbot.addWidget(app.window)
    assert app.window.status_pill.report.checks[0].name == "Claude API key"
    app.window.suggest_btn.click()
    qtbot.waitUntil(lambda: "An answer." in app.window.answer.plain_text(), timeout=3000)
    assert endpoints[-1] == Endpoint("claude", "sk-ant-fake0000claude", "")
    assert sdk.requests[0]["model"] == "claude-sonnet-5-5"
    qtbot.waitUntil(lambda: app.usage.totals()[1].get("claude").requests == 1, timeout=2000)
    app.window.show()
    assert app.window.close()  # saves, with a summary from the same provider
    assert sdk.requests[1]["model"] == "claude-sonnet-5-5"
    assert all(ep.provider == "claude" for ep in endpoints)
    assert "Fine." in (tmp_path / "out" / "Interview.md").read_text(encoding="utf-8")


def test_missing_key_names_the_current_provider(qtbot, qapp, tmp_path, monkeypatch,
                                                memory_keyring):
    secrets.set_api_key("sk-fake0000deepseek")  # DeepSeek's key doesn't count for Gemini
    sdk = FakeSdk()
    endpoints = []
    app = provider_app(qapp, tmp_path, sdk, endpoints, monkeypatch,
                       "gemini", "gemini_model", "gemini-4-neon")
    qtbot.addWidget(app.window)
    app.suggest()
    assert "Gemini API key not set" in app.window.answer._error.text()
    assert app.window.status_pill.report.message == "Gemini API key missing"
    assert endpoints == [] and sdk.requests == []


# --- Settings → API ----------------------------------------------------------------------------
class FakeClient:
    def __init__(self, ep, models=("model-a", "model-b")) -> None:
        self.ep = ep
        self.models = list(models)

    def list_models(self):
        return self.models

    def balance(self):
        return None


def api_section(qtbot, endpoints):
    from ascend_assistant.llm.worker import LlmWorker
    from ascend_assistant.ui.settings_panel import ApiSection

    def factory(ep):
        endpoints.append(ep)
        return FakeClient(ep, ("claude-opus-5-5", "claude-new"))

    sec = ApiSection(LlmWorker(factory))
    qtbot.addWidget(sec)
    return sec


def test_api_page_lists_providers_and_sets_one_current(qtbot, memory_keyring):
    secrets.set_api_key("sk-fake0000deepseek")
    endpoints = []
    sec = api_section(qtbot, endpoints)
    problems = []
    sec.problems_changed.connect(problems.append)
    s = sm.Settings()
    sec.load(s)
    names = [sec.provider_list.item(i).text() for i in range(sec.provider_list.count())]
    assert names == ["DeepSeek", "Claude", "Gemini"]
    assert sec.current_provider == "deepseek" and not sec.has_problems()
    assert sec.balance_lbl is not None and sec.pages["claude"].balance_lbl is None
    assert sec.temperature.isEnabled()

    sec.provider_list.setCurrentRow(1)
    assert sec.name_lbl.text() == "Claude" and sec.current_btn.isVisibleTo(sec)
    assert sec.key_edit.placeholderText() == "sk-ant-…"
    assert sec.model_combo.currentText() == "claude-opus-5-5"
    sec.current_btn.click()
    assert sec.current_provider == "claude" and sec.has_problems() and problems[-1] is True
    assert "Add your Claude API key" in sec.page.key_problem.text()
    assert not sec.temperature.isEnabled()  # Claude takes no temperature
    assert "Claude" in sec.temperature.toolTip()
    sec.key_edit.setText("sk-ant-fake0000claude")
    assert not sec.has_problems() and problems[-1] is False

    sec.test_btn.click()
    qtbot.waitUntil(lambda: sec.test_btn.isEnabled(), timeout=3000)
    assert endpoints[-1] == Endpoint("claude", "sk-ant-fake0000claude", "")
    assert sec.result.text() == "✓ Connected · 2 models"
    assert "claude-new" in [sec.model_combo.itemText(i) for i in range(sec.model_combo.count())]
    sec.model_combo.setCurrentText("claude-haiku-5-5")

    sec.apply(s)
    assert s.llm.provider == "claude" and s.llm.claude_model == "claude-haiku-5-5"
    assert s.llm.model == "deepseek-flash"  # DeepSeek's model untouched
    assert secrets.get_llm_key("claude") == "sk-ant-fake0000claude"
    assert secrets.get_api_key() == "sk-fake0000deepseek"
    assert "sk-ant" not in repr(sm.Settings.to_dict(s))

    sec.reset_defaults()
    assert sec.current_provider == "deepseek"
    assert sec.pages["claude"].key_edit.text() == "sk-ant-fake0000claude"  # keys kept
    assert sec.pages["claude"].model() == "claude-opus-5-5"


def test_api_page_marks_a_missing_key_and_disables_temperature_while_thinking(qtbot,
                                                                              memory_keyring):
    sec = api_section(qtbot, [])
    s = sm.Settings()
    s.llm.provider = "gemini"
    sec.load(s)
    assert sec.current_provider == "gemini" and sec.name_lbl.text() == "Gemini"
    assert sec.has_problems() and sec.current_badge.isVisibleTo(sec)
    assert sec.temperature.isEnabled()  # Gemini takes a temperature
    sec.provider_list.setCurrentRow(0)
    sec.current_btn.click()
    assert sec.has_problems()  # DeepSeek has no key either
    sec.pages["deepseek"].key_edit.setText("sk-fake0000deepseek")
    assert not sec.has_problems()
    sec.thinking.setChecked(True)
    assert not sec.temperature.isEnabled()
    assert "thinking" in sec.temperature.toolTip()
