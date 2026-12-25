import itertools
import threading
import time
from datetime import datetime, timedelta

import httpx2
import openai
import pytest

from ascend_assistant.config.defaults import SYSTEM_PROMPT
from ascend_assistant.config.settings import new_prompt
from ascend_assistant.core.transcript import Segment
from ascend_assistant.llm.context import (
    build_messages,
    format_transcript,
    merge_turns,
    user_message,
)
from ascend_assistant.llm.deepseek import (
    THINKING_TOKENS,
    DeepSeekClient,
    ErrorKind,
    LlmError,
    map_error,
)
from ascend_assistant.llm.providers import Endpoint
from ascend_assistant.llm.worker import AnswerRequest, LlmWorker
from tests.fakes import FakeSdk, api_error, chunk, fake_client_factory

NOW = datetime(2026, 12, 10, 10, 30, 0)
PROMPT = new_prompt("Default")


def seg(source, minutes_ago, text):
    return Segment(source, NOW - timedelta(minutes=minutes_ago), text)


# --- context -----------------------------------------------------------------------------------
def test_merge_turns_joins_consecutive_lines_of_one_speaker():
    turns = merge_turns([seg("loopback", 3, "Tell me"), seg("loopback", 2.9, "about you."),
                         seg("mic", 2, "Sure."), seg("loopback", 1, "Why us?")])
    assert [(t.source, t.text) for t in turns] == [
        ("loopback", "Tell me about you."), ("mic", "Sure."), ("loopback", "Why us?")]


def test_messages_have_system_prompt_first_and_recent_transcript():
    segs = [seg("loopback", 30, "Old small talk."), seg("loopback", 2, "What is your "
            "biggest strength?"), seg("mic", 1, "Let me think.")]
    msgs = build_messages(PROMPT, segs, minutes=10, max_chars=5000, now=NOW)
    assert [m["role"] for m in msgs] == ["system", "user"]
    assert msgs[0]["content"] == SYSTEM_PROMPT
    user = msgs[1]["content"]
    assert "Old small talk" not in user  # outside the 10-minute window
    assert "[10:28:00] Interviewer: What is your biggest strength?" in user
    assert "[10:29:00] You: Let me think." in user
    assert user.index("Interviewer") < user.index("You:")
    assert user.endswith("Return only the spoken answer.")


def test_the_user_message_in_full():
    p = new_prompt("Job", job_description="Backend role", resume="Python, 10 years",
                   proposal="I can help", use_job_description=True, use_resume=True,
                   use_proposal=True)
    assert user_message(p, "Interviewer: Hi") == """\
<job_description>
Backend role
</job_description>

<resume>
Python, 10 years
</resume>

<my_proposal>
I can help
</my_proposal>

<live_transcript>
Interviewer: Hi
</live_transcript>

The transcript is ordered from oldest to newest.

Suggest what I should say next. Focus on the interviewer's latest unanswered question and use \
relevant conversation history and candidate information to personalize the answer.

Return only the spoken answer."""


@pytest.mark.parametrize("on", list(itertools.product([True, False], repeat=3)))
def test_only_checked_texts_are_sent(on):
    fields = dict(zip(("job_description", "resume", "proposal"), on, strict=True))
    p = new_prompt("P", job_description="JOB {{X}}", resume="CV", proposal="PITCH",
                   **{f"use_{k}": v for k, v in fields.items()})
    text = user_message(p, "T")
    assert ("<job_description>\nJOB {{X}}\n" in text, "<resume>\nCV\n" in text,
            "<my_proposal>\nPITCH\n" in text) == on
    assert text.count("<") == 2 * (1 + sum(on))


def test_a_checked_but_empty_text_is_left_out():
    text = user_message(new_prompt("P", resume=" \n", use_resume=True), "T")
    assert text == user_message(PROMPT, "T")
    assert text.startswith("<live_transcript>\nT\n</live_transcript>\n\nThe transcript is")


def test_char_cap_keeps_the_newest_lines():
    segs = [seg("loopback" if i % 2 else "mic", 9 - i, f"line {i} " + "x" * 50)
            for i in range(9)]
    text = format_transcript(segs, max_chars=200)
    assert len(text) <= 200
    assert "line 8" in text and "line 0" not in text
    assert text.splitlines()[-1].startswith("[10:29:00]")


def test_single_huge_turn_is_truncated_from_the_start():
    text = format_transcript([seg("loopback", 1, "a" * 500 + " END")], max_chars=100)
    assert len(text) <= 100 and text.startswith("…") and text.endswith("END")


def test_regenerate_asks_for_a_different_answer():
    msgs = build_messages(PROMPT, [seg("loopback", 1, "Why us?")], minutes=10, max_chars=5000,
                          avoid="Because you are great.", now=NOW)
    assert "different answer" in msgs[1]["content"]
    assert msgs[1]["content"].endswith("Because you are great.")


def test_empty_transcript_is_stated():
    msgs = build_messages(PROMPT, [], minutes=10, max_chars=5000, now=NOW)
    assert "(nothing transcribed yet)" in msgs[1]["content"]


# --- client ------------------------------------------------------------------------------------
@pytest.mark.parametrize("error,kind", [
    (api_error(401), ErrorKind.AUTH),
    (api_error(402), ErrorKind.BALANCE),
    (api_error(429), ErrorKind.RATE_LIMIT),
    (api_error(500), ErrorKind.SERVER),
    (api_error(400, "Model Not Exist"), ErrorKind.BAD_REQUEST),
    (openai.APITimeoutError(request=httpx2.Request("POST", "https://x")), ErrorKind.TIMEOUT),
    (openai.APIConnectionError(request=httpx2.Request("POST", "https://x")),
     ErrorKind.NETWORK),
    (ValueError("boom"), ErrorKind.OTHER),
])
def test_error_mapping(error, kind):
    e = map_error(error)
    assert e.kind is kind and e.message


def test_bad_request_message_hides_request_id():
    e = map_error(api_error(400, "Model Not Exist"))
    assert e.message == "DeepSeek refused the request: Model Not Exist"


def test_stream_yields_answer_text_only():
    sdk = FakeSdk([[chunk(reasoning="thinking..."), chunk("Hello"), _empty(), chunk(" world")]])
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    parts = list(client.stream_chat([{"role": "user", "content": "q"}], "deepseek-flash",
                                    300, 0.5, threading.Event()))
    assert parts == ["Hello", " world"]
    req = sdk.requests[0]
    assert req["stream"] is True and req["model"] == "deepseek-flash"
    assert req["max_tokens"] == 300 and req["temperature"] == 0.5
    assert sdk.streams[0].closed
    assert req["extra_body"] == {"thinking": {"type": "disabled"}}  # never the API default
    assert "reasoning_effort" not in req


def test_thinking_uses_low_effort_and_room_for_the_reasoning():
    sdk = FakeSdk([[chunk(reasoning="step one"), chunk("Answer.")]])
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    parts = list(client.stream_chat([], "deepseek-flash", 600, 0.5, threading.Event(),
                                    thinking=True))
    assert parts == ["Answer."]  # the reasoning is never shown
    req = sdk.requests[0]
    assert req["extra_body"] == {"thinking": {"type": "enabled"}}
    assert req["reasoning_effort"] == "low"
    assert req["max_tokens"] == 600 + THINKING_TOKENS
    assert "temperature" not in req  # DeepSeek ignores it while thinking


def test_thinking_that_uses_the_whole_budget_explains_itself():
    sdk = FakeSdk([[chunk(reasoning="a"), chunk(reasoning="b", finish="length")]])
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    with pytest.raises(LlmError) as info:
        list(client.stream_chat([], "deepseek-flash", 600, 0.5, threading.Event(),
                                thinking=True))
    assert "whole token budget thinking" in info.value.message
    assert "Settings → API" in info.value.message


def test_answer_cut_at_the_limit_is_still_an_answer():
    sdk = FakeSdk([[chunk(reasoning="a"), chunk("Partial", finish="length")]])
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    assert list(client.stream_chat([], "m", 600, 0.5, threading.Event(),
                                   thinking=True)) == ["Partial"]


def _empty():
    from tests.fakes import _Obj

    return _Obj(choices=[])


def test_stream_cancel_closes_the_connection_quickly():
    sdk = FakeSdk(["one two three four five six seven eight nine ten"], delay=0.1)
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    cancel = threading.Event()
    got = []
    t0 = time.monotonic()
    for part in client.stream_chat([], "m", 10, 0.7, cancel):
        got.append(part)
        if len(got) == 2:
            cancel.set()
    assert len(got) == 2 and time.monotonic() - t0 < 0.6
    assert sdk.streams[0].closed


def test_balance_and_models():
    sdk = FakeSdk(balance={"is_available": False,
                           "balance_infos": [{"currency": "USD", "total_balance": "0.00"}]})
    client = DeepSeekClient("k", "u", sdk_client=sdk)
    assert client.list_models() == ["deepseek-flash", "deepseek-v4-pro"]
    bal = client.balance()
    assert bal is not None and not bal.available and bal.text == "USD 0.00"


def test_rejected_key_raises_auth_from_test_calls():
    client = DeepSeekClient("k", "u", sdk_client=FakeSdk(list_error=api_error(401)))
    with pytest.raises(Exception) as info:
        client.list_models()
    assert info.value.kind is ErrorKind.AUTH


# --- worker ------------------------------------------------------------------------------------
REQ = AnswerRequest([{"role": "user", "content": "q"}], "deepseek-flash", 600, 0.7)
EP = Endpoint("deepseek", "key", "url")


def collect(worker):
    events = []
    worker.delta.connect(lambda g, t: events.append(("delta", g, t)))
    worker.finished.connect(lambda g, t: events.append(("finished", g, t)))
    worker.failed.connect(lambda g, e: events.append(("failed", g, e)))
    return events


def test_worker_streams_and_finishes(qtbot):
    w = LlmWorker(fake_client_factory(FakeSdk(["Situation: we had a deadline."])))
    events = collect(w)
    gen = w.request(EP, REQ)
    qtbot.waitUntil(lambda: any(e[0] == "finished" for e in events), timeout=3000)
    deltas = "".join(e[2] for e in events if e[0] == "delta")
    assert deltas == "Situation: we had a deadline."
    assert events[-1] == ("finished", gen, "Situation: we had a deadline.")


def test_new_request_supersedes_the_old_one(qtbot):
    sdk = FakeSdk(["slow " * 30, "Second answer."], delay=0.03)
    w = LlmWorker(fake_client_factory(sdk))
    events = collect(w)
    first = w.request(EP, REQ)
    qtbot.waitUntil(lambda: any(e[0] == "delta" for e in events), timeout=3000)
    second = w.request(EP, REQ)
    qtbot.waitUntil(lambda: any(e[0] == "finished" for e in events), timeout=5000)
    qtbot.wait(100)
    finished = [e for e in events if e[0] == "finished"]
    assert finished == [("finished", second, "Second answer.")]
    assert not any(e[0] == "failed" for e in events)
    assert sdk.streams[0].closed and first != second


def test_cancel_emits_nothing_more(qtbot):
    sdk = FakeSdk(["word " * 40], delay=0.02)
    w = LlmWorker(fake_client_factory(sdk))
    events = collect(w)
    w.request(EP, REQ)
    qtbot.waitUntil(lambda: bool(events), timeout=3000)
    w.cancel()
    qtbot.wait(50)
    n = len(events)
    qtbot.waitUntil(lambda: not w.busy, timeout=3000)
    qtbot.wait(50)
    assert len(events) == n and not any(e[0] in ("finished", "failed") for e in events)


@pytest.mark.parametrize("reply,kind", [(api_error(402), ErrorKind.BALANCE),
                                        ([chunk("")], ErrorKind.EMPTY)])
def test_worker_reports_failures(qtbot, reply, kind):
    w = LlmWorker(fake_client_factory(FakeSdk([reply])))
    events = collect(w)
    gen = w.request(EP, REQ)
    qtbot.waitUntil(lambda: any(e[0] == "failed" for e in events), timeout=3000)
    (_, g, err), = [e for e in events if e[0] == "failed"]
    assert g == gen and err.kind is kind


def test_client_is_reused_per_provider_and_key(qtbot):
    created = []
    w = LlmWorker(fake_client_factory(FakeSdk(), created))
    a = w.client_for(Endpoint("deepseek", "key1", "url"))
    assert w.client_for(Endpoint("deepseek", "key1", "url")) is a
    assert w.client_for(Endpoint("deepseek", "key2", "url")) is not a
    assert w.client_for(Endpoint("claude", "key1")) is not a
    assert created == ["key1", "key2", "key1"]
