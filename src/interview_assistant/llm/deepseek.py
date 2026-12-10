"""DeepSeek client (OpenAI-compatible API): models, balance, streaming chat, error mapping.

The key is passed in per client and never logged. Reasoning-model "thinking" deltas
(``reasoning_content``) are ignored: only the answer text is streamed to the UI.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from enum import Enum

import openai

log = logging.getLogger(__name__)

TIMEOUT_S = 30.0  # connect + gap between streamed chunks
MAX_RETRIES = 1  # one quick retry on connection errors / 5xx / 429 (SDK backoff)
TOP_UP_URL = "https://platform.deepseek.com/top_up"


class ErrorKind(Enum):
    AUTH = "auth"
    BALANCE = "balance"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    SERVER = "server"
    BAD_REQUEST = "bad_request"
    OTHER = "other"


MESSAGES = {
    ErrorKind.AUTH: "DeepSeek rejected the API key. Check it in Settings (⚙).",
    ErrorKind.BALANCE: "Your DeepSeek balance is empty. Add credit at "
                       "platform.deepseek.com, then try again.",
    ErrorKind.RATE_LIMIT: "DeepSeek is rate-limiting requests. Wait a few seconds and try again.",
    ErrorKind.TIMEOUT: "DeepSeek took too long to respond. Try again.",
    ErrorKind.NETWORK: "Couldn't reach DeepSeek. Check your internet connection.",
    ErrorKind.SERVER: "DeepSeek is having problems right now. Try again shortly.",
}


class LlmError(Exception):
    def __init__(self, kind: ErrorKind, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status


def map_error(e: Exception) -> LlmError:
    if isinstance(e, LlmError):
        return e
    if isinstance(e, openai.APITimeoutError):  # subclass of APIConnectionError: check first
        return LlmError(ErrorKind.TIMEOUT, MESSAGES[ErrorKind.TIMEOUT])
    if isinstance(e, openai.APIConnectionError):
        return LlmError(ErrorKind.NETWORK, MESSAGES[ErrorKind.NETWORK])
    if isinstance(e, openai.APIStatusError):
        status = e.status_code
        kind = {401: ErrorKind.AUTH, 403: ErrorKind.AUTH, 402: ErrorKind.BALANCE,
                429: ErrorKind.RATE_LIMIT}.get(status)
        if kind is None:
            kind = ErrorKind.SERVER if status >= 500 else ErrorKind.BAD_REQUEST
        if kind is ErrorKind.BAD_REQUEST:
            detail = _body_message(e) or f"HTTP {status}"
            return LlmError(kind, f"DeepSeek refused the request: {detail}", status)
        return LlmError(kind, MESSAGES[kind], status)
    return LlmError(ErrorKind.OTHER, f"Unexpected error: {type(e).__name__}")


def _body_message(e: openai.APIStatusError) -> str:
    body = e.body if isinstance(e.body, dict) else {}
    msg = body.get("message") or ""
    return str(msg).split(" (request_id")[0][:200]


@dataclass(frozen=True)
class Balance:
    available: bool
    text: str  # e.g. "USD 0.00"


class DeepSeekClient:
    """Thread-safe for sequential use; one instance is reused so HTTP keep-alive works."""

    def __init__(self, api_key: str, base_url: str, sdk_client=None) -> None:
        self._sdk = sdk_client or openai.OpenAI(api_key=api_key, base_url=base_url,
                                                timeout=TIMEOUT_S, max_retries=MAX_RETRIES)

    def list_models(self) -> list[str]:
        try:
            return sorted(m.id for m in self._sdk.models.list())
        except Exception as e:  # noqa: BLE001
            raise map_error(e) from e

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

    def stream_chat(self, messages: list[dict], model: str, max_tokens: int,
                    temperature: float, cancel: threading.Event) -> Iterator[str]:
        """Yield answer text deltas. Setting ``cancel`` (from any thread) stops the stream."""
        try:
            stream = self._sdk.chat.completions.create(
                model=model, messages=messages, max_tokens=max_tokens,
                temperature=temperature, stream=True)
        except Exception as e:  # noqa: BLE001
            raise map_error(e) from e
        closer = _Closer(stream)
        watcher = threading.Thread(target=_close_on_cancel, args=(cancel, closer),
                                   name="llm-cancel", daemon=True)
        watcher.start()
        try:
            for chunk in stream:
                if cancel.is_set():
                    return
                if not chunk.choices:
                    continue
                text = getattr(chunk.choices[0].delta, "content", None)
                if text:
                    yield text
        except Exception as e:  # noqa: BLE001
            if cancel.is_set():
                return  # closing the stream mid-read raises; that is the cancel working
            raise map_error(e) from e
        finally:
            closer.close()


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
