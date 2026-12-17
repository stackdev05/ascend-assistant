"""Gemini through Google's OpenAI-compatible endpoint, reusing the OpenAI SDK and the DeepSeek
client's streaming loop.

Thinking: Gemini 3 and 4 models always reason a little and can't switch it off, so "thinking
off" asks for the least (``reasoning_effort: "minimal"``) and "on" asks for ``"low"``. The
reasoning counts against the output budget, so max_tokens gets headroom either way. Usage is
requested with ``stream_options``; if Google leaves it out, the answer still streams and that
request just isn't counted on the Usage page.

Google refuses the API from some countries ("User location is not supported"): that maps to
ErrorKind.REGION, with a message that suggests another provider.
"""

from __future__ import annotations

from .deepseek import OpenAiStyleClient

GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EFFORT_OFF = "minimal"
EFFORT_ON = "low"
HEADROOM_OFF = 2_048  # minimal reasoning still uses some output tokens
HEADROOM_ON = 16_384


class GeminiClient(OpenAiStyleClient):
    label = "Gemini"
    always_thinks = True

    def __init__(self, api_key: str, base_url: str = GEMINI_BASE_URL, sdk_client=None) -> None:
        super().__init__(api_key, base_url or GEMINI_BASE_URL, sdk_client)

    def list_models(self) -> list[str]:
        names = (m.removeprefix("models/") for m in super().list_models())
        return sorted(n for n in names if n.startswith("gemini-"))

    def params(self, model: str, messages: list[dict], max_tokens: int, temperature: float,
               thinking: bool) -> dict:
        return {"model": model, "messages": messages, "stream": True,
                "stream_options": {"include_usage": True},
                "reasoning_effort": EFFORT_ON if thinking else EFFORT_OFF,
                "max_tokens": max_tokens + (HEADROOM_ON if thinking else HEADROOM_OFF),
                "temperature": temperature}
