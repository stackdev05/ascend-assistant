"""The real OpenAI SDK + DeepSeekClient against a local OpenAI-compatible SSE server.

Covers what the fakes cannot: real HTTP streaming, SSE parsing, closing a live stream from
another thread, and HTTP error mapping. No internet or DeepSeek credit needed.
"""

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from interview_assistant.llm.deepseek import DeepSeekClient, ErrorKind, LlmError

WORDS = ["Situation: ", "our ", "release ", "was ", "blocked. ", "Action: ", "I ", "split ",
         "the ", "work."]


class Handler(BaseHTTPRequestHandler):
    delay = 0.0
    status = 200
    seen_auth: list[str] = []
    bodies: list[dict] = []

    def log_message(self, *args):  # keep test output quiet
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path.endswith("/models"):
            self._json(200, {"object": "list", "data": [
                {"id": "deepseek-flash", "object": "model", "owned_by": "x"}]})
        else:
            self._json(404, {"message": "not found"})

    def do_POST(self):  # noqa: N802
        length = int(self.headers.get("Content-Length", 0))
        Handler.bodies.append(json.loads(self.rfile.read(length) or b"{}"))
        Handler.seen_auth.append(self.headers.get("Authorization", ""))
        if Handler.status != 200:
            self._json(Handler.status, {"error": {"message": "Insufficient Balance",
                                                  "type": "insufficient_balance_error"}})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        try:
            self._event({"reasoning_content": "hidden thoughts", "content": None})
            for w in WORDS:
                time.sleep(Handler.delay)
                self._event({"content": w})
            self._usage_event()
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except (ConnectionError, OSError):
            pass  # client closed the stream (cancel)

    def _usage_event(self):
        chunk = {"id": "1", "object": "chat.completion.chunk", "created": 0,
                 "model": "deepseek-flash", "choices": [],
                 "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150,
                           "prompt_cache_hit_tokens": 100, "prompt_cache_miss_tokens": 20,
                           "completion_tokens_details": {"reasoning_tokens": 0}}}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.flush()

    def _event(self, delta):
        chunk = {"id": "1", "object": "chat.completion.chunk", "created": 0,
                 "model": "deepseek-flash",
                 "choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
        self.wfile.flush()


@pytest.fixture
def server():
    Handler.delay, Handler.status, Handler.seen_auth, Handler.bodies = 0.0, 200, [], []
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


MSGS = [{"role": "user", "content": "q"}]


def test_real_sdk_streams_answer_text(server):
    client = DeepSeekClient("sk-local-test", server)
    parts = list(client.stream_chat(MSGS, "deepseek-flash", 100, 0.7, threading.Event()))
    assert "".join(parts) == "".join(WORDS)
    assert Handler.seen_auth == ["Bearer sk-local-test"]
    assert client.list_models() == ["deepseek-flash"]


def test_real_sdk_sends_thinking_choice_in_the_json_body(server):
    client = DeepSeekClient("sk-local-test", server)
    list(client.stream_chat(MSGS, "deepseek-flash", 100, 0.4, threading.Event()))
    off = Handler.bodies[-1]
    assert off["thinking"] == {"type": "disabled"}  # top-level field, as DeepSeek expects
    assert off["temperature"] == 0.4 and off["max_tokens"] == 100
    assert "reasoning_effort" not in off
    list(client.stream_chat(MSGS, "deepseek-flash", 100, 0.4, threading.Event(),
                            thinking=True))
    on = Handler.bodies[-1]
    assert on["thinking"] == {"type": "enabled"} and on["reasoning_effort"] == "low"
    assert "temperature" not in on and on["max_tokens"] == 100 + 16_384


def test_real_sdk_reports_deepseek_usage_with_cache_fields(server):
    client = DeepSeekClient("sk-local-test", server)
    seen = []
    list(client.stream_chat(MSGS, "deepseek-flash", 100, 0.7, threading.Event(),
                            on_usage=seen.append))
    assert Handler.bodies[-1]["stream_options"] == {"include_usage": True}
    assert len(seen) == 1
    usage = seen[0]
    assert usage["prompt_cache_hit_tokens"] == 100 and usage["prompt_cache_miss_tokens"] == 20
    assert usage["completion_tokens"] == 30


def test_real_sdk_cancel_stops_a_live_stream(server):
    Handler.delay = 0.3  # ~3 s for the whole answer
    client = DeepSeekClient("sk-local-test", server)
    cancel = threading.Event()
    got = []
    t0 = time.monotonic()
    threading.Timer(0.5, cancel.set).start()
    for part in client.stream_chat(MSGS, "deepseek-flash", 100, 0.7, cancel):
        got.append(part)
    elapsed = time.monotonic() - t0
    assert elapsed < 1.2, elapsed  # returned soon after cancel, not after the full answer
    assert 0 < len(got) < len(WORDS)


def test_real_sdk_maps_http_402(server):
    Handler.status = 402
    client = DeepSeekClient("sk-local-test", server)
    with pytest.raises(LlmError) as info:
        list(client.stream_chat(MSGS, "deepseek-flash", 100, 0.7, threading.Event()))
    assert info.value.kind is ErrorKind.BALANCE
