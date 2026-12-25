"""DeepSeek client (OpenAI-compatible API): models, balance, streaming chat, error mapping.

The key is passed in per client and never logged. The OpenAI-SDK streaming loop here is
shared with the Gemini client (``OpenAiStyleClient``), which speaks the same protocol.

Thinking: DeepSeek's models reason before answering unless told not to, so every request
says explicitly whether to think. Thinking off (the default) is the fast path for a live
interview and the only mode where temperature applies. Thinking on uses low effort and a
larger token cap, because the reasoning counts against max_tokens. The reasoning itself
(``reasoning_content`` deltas) is never shown: only the answer text is streamed to the UI.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import openai

from .errors import ErrorKind, LlmError, error

__all__ = ["Balance", "DeepSeekClient", "ErrorKind", "LlmError", "OpenAiStyleClient",
           "map_error", "request_params"]

log = logging.getLogger(__name__)

TIMEOUT_S = 30.0  # connect + gap between streamed chunks
MAX_RETRIES = 1  # one quick retry on connection errors / 5xx / 429 (SDK backoff)
TOP_UP_URL = "https://platform.deepseek.com/top_up"
THINKING_TOKENS = 16_384  # headroom for reasoning on top of the answer's max_tokens
THINKING_EFFORT = "low"  # the API default ("high") is too slow for a live interview
THINKING_EXHAUSTED = ("DeepSeek used the whole token budget thinking and gave no answer. "
                      "Try again, or turn thinking off in Settings → API.")


def map_error(e: Exception, provider: str = "DeepSeek") -> LlmError:
    """An OpenAI-SDK exception (DeepSeek or Gemini) -> LlmError naming the provider."""
    if isinstance(e, LlmError):
        return e
    if isinstance(e, openai.APITimeoutError):  # subclass of APIConnectionError: check first
        return error(ErrorKind.TIMEOUT, provider)
    if isinstance(e, openai.APIConnectionError):
        return error(ErrorKind.NETWORK, provider)
    if isinstance(e, openai.APIStatusError):
        status = e.status_code
        detail = _body_message(e)
        if "location is not supported" in detail.lower():  # Gemini's region block (400)
            return error(ErrorKind.REGION, provider, status)
        kind = {401: ErrorKind.AUTH, 403: ErrorKind.AUTH, 402: ErrorKind.BALANCE,
                429: ErrorKind.RATE_LIMIT}.get(status)
        if kind is None and "api key not valid" in detail.lower():  # Gemini answers 400
            kind = ErrorKind.AUTH
        if kind is None:
            kind = ErrorKind.SERVER if status >= 500 else ErrorKind.BAD_REQUEST
        if kind is ErrorKind.BAD_REQUEST:
            return LlmError(kind, f"{provider} refused the request: "
                                  f"{detail or f'HTTP {status}'}", status)
        return error(kind, provider, status)
    return LlmError(ErrorKind.OTHER, f"Unexpected error: {type(e).__name__}")


def _body_message(e: openai.APIStatusError) -> str:
    body = e.body if isinstance(e.body, dict) else {}
    if isinstance(body.get("error"), dict):  # {"error": {"message": ...}}
        body = body["error"]
    msg = body.get("message") or ""
    return str(msg).split(" (request_id")[0][:200]


@dataclass(frozen=True)
class Balance:
    available: bool
    text: str  # e.g. "USD 0.00"


class OpenAiStyleClient:
    """Streaming chat over the OpenAI SDK. Subclasses set the label and the request params.

    Thread-safe for sequential use; one instance is reused so HTTP keep-alive works."""

    label = "DeepSeek"
    always_thinks = False  # True: the model reasons even with thinking "off" (Gemini 3+)

    def __init__(self, api_key: str, base_url: str, sdk_client=None) -> None:
        self._sdk = sdk_client or openai.OpenAI(api_key=api_key, base_url=base_url,
                                                timeout=TIMEOUT_S, max_retries=MAX_RETRIES)

    def _map(self, e: Exception) -> LlmError:
        return map_error(e, self.label)

    def list_models(self) -> list[str]:
        try:
            return sorted(m.id for m in self._sdk.models.list())
        except Exception as e:  # noqa: BLE001
            raise self._map(e) from e

    def balance(self):
        return None

    def params(self, model: str, messages: list[dict], max_tokens: int, temperature: float,
               thinking: bool) -> dict:
        raise NotImplementedError

    def thinking_exhausted(self) -> str:
        return (f"{self.label} used the whole token budget thinking and gave no answer. "
                "Try again, or turn thinking off in Settings → API.")

    def stream_chat(self, messages: list[dict], model: str, max_tokens: int,
                    temperature: float, cancel: threading.Event,
                    thinking: bool = False,
                    on_usage: Callable[[dict], None] | None = None) -> Iterator[str]:
        """Yield answer text deltas. Setting ``cancel`` (from any thread) stops the stream.

        on_usage receives the response's token usage (a dict) when the stream completes;
        a cancelled stream never gets that far, so it reports nothing."""
        params = self.params(model, messages, max_tokens, temperature, thinking)
        try:
            stream = self._sdk.chat.completions.create(**params)
        except Exception as e:  # noqa: BLE001
            raise self._map(e) from e
        closer = _Closer(stream)
        watcher = threading.Thread(target=_close_on_cancel, args=(cancel, closer),
                                   name="llm-cancel", daemon=True)
        watcher.start()
        answered = False
        finish = None
        try:
            for chunk in stream:
                if cancel.is_set():
                    return
                usage = getattr(chunk, "usage", None)
                if usage is not None and on_usage is not None:
                    on_usage(usage_dict(usage))
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                finish = getattr(choice, "finish_reason", None) or finish
                text = getattr(choice.delta, "content", None)
                if text:
                    answered = True
                    yield text
        except Exception as e:  # noqa: BLE001
            if cancel.is_set():
                return  # closing the stream mid-read raises; that is the cancel working
            raise self._map(e) from e
        finally:
            closer.close()
        if (thinking or self.always_thinks) and finish == "length" and not answered:
            raise LlmError(ErrorKind.OTHER, self.thinking_exhausted())


class DeepSeekClient(OpenAiStyleClient):
    label = "DeepSeek"

    def params(self, model: str, messages: list[dict], max_tokens: int, temperature: float,
               thinking: bool) -> dict:
        return request_params(model, messages, max_tokens, temperature, thinking)

    def thinking_exhausted(self) -> str:
        return THINKING_EXHAUSTED

    def balance(self) -> Balance | None:
        """DeepSeek-specific /user/balance; None if unavailable (other providers)."""
        try:
            data = self._sdk.get("/user/balance", cast_to=object)
        except Exception as e:  # noqa: BLE001
            err = map_error(e)
            if err.kind is ErrorKind.AUTH:
                raise err from e
            return None
        if not isinstance(data, dict):
            return None
        infos = data.get("balance_infos") or []
        text = ", ".join(f"{i.get('currency', '')} {i.get('total_balance', '?')}".strip()
                         for i in infos if isinstance(i, dict))
        return Balance(bool(data.get("is_available")), text or "unknown")


def usage_dict(usage) -> dict:
    """The SDK's usage object (DeepSeek adds cache fields as extras) -> plain dict."""
    if isinstance(usage, dict):
        return usage
    dump = getattr(usage, "model_dump", None)
    if callable(dump):
        return dump()
    return {k: (usage_dict(v) if hasattr(v, "__dict__") else v)
            for k, v in vars(usage).items()}


def request_params(model: str, messages: list[dict], max_tokens: int, temperature: float,
                   thinking: bool) -> dict:
    """Chat-completion arguments. Thinking is always stated: the API default is on."""
    params: dict = {"model": model, "messages": messages, "stream": True,
                    "stream_options": {"include_usage": True},
                    "extra_body": {"thinking": {"type": "enabled" if thinking
                                                else "disabled"}}}
    if thinking:
        # temperature has no effect while thinking; the reasoning counts against max_tokens
        params["reasoning_effort"] = THINKING_EFFORT
        params["max_tokens"] = max_tokens + THINKING_TOKENS
    else:
        params["temperature"] = temperature
        params["max_tokens"] = max_tokens
    return params


class _Closer:
    def __init__(self, stream) -> None:
        self._stream = stream
        self._lock = threading.Lock()
        self._closed = False

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        try:
            self._stream.close()
        except Exception:  # noqa: BLE001
            pass

    @property
    def closed(self) -> bool:
        return self._closed


def _close_on_cancel(cancel: threading.Event, closer: _Closer) -> None:
    while not closer.closed:
        if cancel.wait(0.1):
            closer.close()
            return
