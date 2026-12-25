"""The AI providers that write answers and summaries: DeepSeek, Claude and Gemini.

One is current (``llm.provider`` in settings). Each has its own key in Credential Manager
and its own model setting; the transcript text is sent only to the current one.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..config.defaults import (
    CLAUDE_MODELS,
    DEEPSEEK_BASE_URL,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LLM_MODEL,
    GEMINI_MODELS,
    KEYRING_API_KEY_USER,
    KEYRING_CLAUDE_KEY_USER,
    KEYRING_GEMINI_KEY_USER,
    KNOWN_LLM_MODELS,
    LLM_CLAUDE,
    LLM_DEEPSEEK,
    LLM_GEMINI,
)


@dataclass(frozen=True)
class Provider:
    id: str
    label: str
    keyring_user: str
    default_model: str
    known_models: tuple[str, ...]
    key_hint: str  # placeholder in the key field
    console_url: str  # where the user manages keys and billing
    has_balance: bool
    takes_temperature: bool
    description: str


PROVIDERS: dict[str, Provider] = {
    LLM_DEEPSEEK: Provider(
        LLM_DEEPSEEK, "DeepSeek", KEYRING_API_KEY_USER, DEFAULT_LLM_MODEL, KNOWN_LLM_MODELS,
        "sk-…", "https://platform.deepseek.com", True, True,
        "Fast and low-cost. Off-peak hours are half price. The balance shows below."),
    LLM_CLAUDE: Provider(
        LLM_CLAUDE, "Claude", KEYRING_CLAUDE_KEY_USER, DEFAULT_CLAUDE_MODEL, CLAUDE_MODELS,
        "sk-ant-…", "https://platform.claude.com", False, False,
        "Anthropic's models. Opus is the most capable; Sonnet and Haiku answer faster and "
        "cost less."),
    LLM_GEMINI: Provider(
        LLM_GEMINI, "Gemini", KEYRING_GEMINI_KEY_USER, DEFAULT_GEMINI_MODEL, GEMINI_MODELS,
        "AIza…", "https://aistudio.google.com", False, True,
        "Google's models. Flash is fast and cheap. Not available in every country."),
}


def provider(provider_id: str) -> Provider:
    return PROVIDERS.get(provider_id, PROVIDERS[LLM_DEEPSEEK])


@dataclass(frozen=True)
class Endpoint:
    """Who to ask: the provider, its key, and (DeepSeek only) the base URL."""

    provider: str
    key: str
    base_url: str = ""


def make_client(ep: Endpoint):
    """The real client for an endpoint (tests pass their own factory to LlmWorker)."""
    if ep.provider == LLM_CLAUDE:
        from .claude import ClaudeClient

        return ClaudeClient(ep.key)
    if ep.provider == LLM_GEMINI:
        from .gemini import GeminiClient

        return GeminiClient(ep.key)
    from .deepseek import DeepSeekClient

    return DeepSeekClient(ep.key, ep.base_url or DEEPSEEK_BASE_URL)
