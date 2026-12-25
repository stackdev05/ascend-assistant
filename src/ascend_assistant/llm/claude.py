"""Claude client (official ``anthropic`` SDK): models, streaming answers, error mapping.

The app builds OpenAI-style messages ([system, user]); here the system message becomes
Claude's top-level ``system`` with a cache breakpoint, so the prompt is a stable cached prefix.

Thinking: the current Claude models always think (it can't be disabled on Opus 5.5), so the
app's "Think before answering" switch sets the effort instead: ``low`` when off (the fast path
for a live interview), ``medium`` when on. The reasoning is never shown, and it counts against
max_tokens, so the request gets headroom on top of the answer's cap. ``temperature`` isn't
sent: these models reject it.

Refusals: on Opus 5.5 and Sonnet 5.5 the request opts into Anthropic's server-side fallback,
which re-runs a declined request on another model inside the same call. A refusal that still
comes back is reported as an error. Keys and text never reach the logs.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable, Iterator

import anthropic

from .deepseek import _close_on_cancel, _Closer, usage_dict
from .errors import ErrorKind, LlmError, error

log = logging.getLogger(__name__)

LABEL = "Claude"
TIMEOUT = anthropic.Timeout(60.0, connect=10.0)  # read = gap between streamed events
MAX_RETRIES = 1
EFFORT_OFF = "low"
EFFORT_ON = "medium"
HEADROOM_OFF = 8_192  # thinking tokens count against max_tokens
HEADROOM_ON = 16_384
FALLBACK_BETA = "server-side-fallback-2026-07-01"
FALLBACK_MODELS = frozenset({"claude-opus-5-5", "claude-sonnet-5-5"})
REFUSED = "Claude declined to answer this one. Try Regenerate."
EXHAUSTED = ("Claude used the whole token budget thinking and gave no answer. Try again, or "
             "turn thinking off in Settings → API.")


def _body(e: anthropic.APIStatusError) -> tuple[str, str]:
    """(error type, short message) from the API's error body."""
    body = e.body if isinstance(e.body, dict) else {}
    err = body.get("error") if isinstance(body.get("error"), dict) else body
    etype = str(err.get("type") or getattr(e, "type", "") or "")
    return etype, str(err.get("message") or "")[:200]


def map_error(e: Exception) -> LlmError:
    if isinstance(e, LlmError):
        return e
    if isinstance(e, anthropic.APITimeoutError):  # subclass of APIConnectionError
        return error(ErrorKind.TIMEOUT, LABEL)
    if isinstance(e, anthropic.APIConnectionError):
        return error(ErrorKind.NETWORK, LABEL)
    if isinstance(e, anthropic.APIStatusError):
        status = e.status_code
        etype, msg = _body(e)
        if status in (401, 403) or etype in ("authentication_error", "permission_error"):
            return error(ErrorKind.AUTH, LABEL, status)
        if status == 402 or etype == "billing_error" or "credit balance" in msg.lower():
            return error(ErrorKind.BALANCE, LABEL, status)
        if status == 429 or etype == "rate_limit_error":
            return error(ErrorKind.RATE_LIMIT, LABEL, status)
        if status >= 500 or etype in ("overloaded_error", "api_error"):  # 529 overloaded too
            return error(ErrorKind.SERVER, LABEL, status)
        return LlmError(ErrorKind.BAD_REQUEST,
                        f"Claude refused the request: {msg or f'HTTP {status}'}", status)
    return LlmError(ErrorKind.OTHER, f"Unexpected error: {type(e).__name__}")


def request_params(model: str, messages: list[dict], max_tokens: int,
                   thinking: bool) -> dict:
    system = "\n\n".join(m["content"] for m in messages if m.get("role") == "system")
    turns = [m for m in messages if m.get("role") != "system"]
    params: dict = {
        "model": model,
        "max_tokens": max_tokens + (HEADROOM_ON if thinking else HEADROOM_OFF),
        "messages": turns,
        "output_config": {"effort": EFFORT_ON if thinking else EFFORT_OFF},
    }
    if system:
        params["system"] = [{"type": "text", "text": system,
                             "cache_control": {"type": "ephemeral"}}]
    if model in FALLBACK_MODELS:
        params["betas"] = [FALLBACK_BETA]
        params["fallbacks"] = "default"
    return params


class ClaudeClient:
    """Thread-safe for sequential use; one instance is reused so HTTP keep-alive works."""

    label = LABEL

    def __init__(self, api_key: str, base_url: str = "", http_client=None) -> None:
        kw: dict = {"api_key": api_key, "timeout": TIMEOUT, "max_retries": MAX_RETRIES}
        if base_url:
            kw["base_url"] = base_url
        if http_client is not None:
            kw["http_client"] = http_client
        self._sdk = anthropic.Anthropic(**kw)

    def list_models(self) -> list[str]:
        try:
            return sorted(m.id for m in self._sdk.models.list() if m.id.startswith("claude-"))
        except Exception as e:  # noqa: BLE001
            raise map_error(e) from e

    def balance(self):
        return None  # Anthropic has no balance endpoint for API keys

    def stream_chat(self, messages: list[dict], model: str, max_tokens: int,
                    temperature: float, cancel: threading.Event,
                    thinking: bool = False,
                    on_usage: Callable[[dict], None] | None = None) -> Iterator[str]:
        """Yield answer text deltas; ``temperature`` is ignored (Claude rejects it)."""
        params = request_params(model, messages, max_tokens, thinking)
        answered = False
        try:
            with self._sdk.beta.messages.stream(**params) as stream:
                closer = _Closer(stream)
                threading.Thread(target=_close_on_cancel, args=(cancel, closer),
                                 name="llm-cancel", daemon=True).start()
                try:
                    for text in stream.text_stream:
                        if cancel.is_set():
                            return
                        if text:
                            answered = True
                            yield text
                    if cancel.is_set():
                        return
                    final = stream.get_final_message()
                finally:
                    closer.close()
        except Exception as e:  # noqa: BLE001
            if cancel.is_set():
                return  # closing the stream mid-read raises; that is the cancel working
            raise map_error(e) from e
        if on_usage is not None and getattr(final, "usage", None) is not None:
            on_usage(usage_dict(final.usage))
        if final.stop_reason == "refusal":
            log.info("llm: Claude refusal (%s)",
                     getattr(getattr(final, "stop_details", None), "category", None))
            raise LlmError(ErrorKind.OTHER, REFUSED)
        if final.stop_reason == "max_tokens" and not answered:
            raise LlmError(ErrorKind.OTHER, EXHAUSTED)
