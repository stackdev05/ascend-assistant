"""Errors from the AI providers (DeepSeek, Claude, Gemini), in one shape for the UI.

Each client maps its SDK's exceptions to an LlmError with a kind (what the app does about
it: an AUTH error marks the key as rejected, NETWORK and TIMEOUT say nothing about the key)
and a message that names the provider.
"""

from __future__ import annotations

from enum import Enum


class ErrorKind(Enum):
    AUTH = "auth"
    BALANCE = "balance"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    NETWORK = "network"
    SERVER = "server"
    BAD_REQUEST = "bad_request"
    REGION = "region"
    EMPTY = "empty"  # no text; for a suggestion that can be the right answer
    OTHER = "other"


_MESSAGES = {
    ErrorKind.AUTH: "{p} rejected the API key. Check it in Settings (⚙).",
    ErrorKind.BALANCE: "Your {p} balance is empty. Add credit at {site}, then try again.",
    ErrorKind.RATE_LIMIT: "{p} is rate-limiting requests. Wait a few seconds and try again.",
    ErrorKind.TIMEOUT: "{p} took too long to respond. Try again.",
    ErrorKind.NETWORK: "Couldn't reach {p}. Check your internet connection.",
    ErrorKind.SERVER: "{p} is having problems right now. Try again shortly.",
    ErrorKind.REGION: "{p} isn't available from your location. Choose another AI provider "
                      "in Settings → API.",
    ErrorKind.EMPTY: "{p} returned an empty answer. Try again.",
}


# Where each provider's credit is added (by label, as the messages name the provider).
_BILLING_SITES = {"DeepSeek": "platform.deepseek.com", "Claude": "platform.claude.com",
                  "Gemini": "aistudio.google.com"}


def message(kind: ErrorKind, provider: str) -> str:
    site = _BILLING_SITES.get(provider, "the provider's website")
    return _MESSAGES[kind].format(p=provider, site=site)


class LlmError(Exception):
    def __init__(self, kind: ErrorKind, message: str, status: int | None = None) -> None:
        super().__init__(message)
        self.kind = kind
        self.message = message
        self.status = status


def error(kind: ErrorKind, provider: str, status: int | None = None) -> LlmError:
    return LlmError(kind, message(kind, provider), status)
