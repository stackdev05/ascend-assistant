"""Application constants and default values."""

from __future__ import annotations

APP_NAME = "InterviewAssistant"
APP_DISPLAY_NAME = "Interview Assistant"

KEYRING_SERVICE = "InterviewAssistant"
KEYRING_API_KEY_USER = "deepseek_api_key"
KEYRING_DEEPGRAM_KEY_USER = "deepgram_api_key"
KEYRING_CLAUDE_KEY_USER = "anthropic_api_key"
KEYRING_GEMINI_KEY_USER = "gemini_api_key"

# AI providers for answers and summaries: a fixed set (Settings → API), one of them current.
LLM_DEEPSEEK = "deepseek"
LLM_CLAUDE = "claude"
LLM_GEMINI = "gemini"
LLM_PROVIDERS = (LLM_DEEPSEEK, LLM_CLAUDE, LLM_GEMINI)
DEFAULT_LLM_PROVIDER = LLM_DEEPSEEK
CLAUDE_MODELS = ("claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5")
DEFAULT_CLAUDE_MODEL = "claude-opus-5-5"
GEMINI_MODELS = ("gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon",
                 "gemini-3.5-flash-lite")
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"

DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_LLM_MODEL = "deepseek-flash"
KNOWN_LLM_MODELS = ("deepseek-flash", "deepseek-v4-pro")  # Test Connection lists the live set

ASR_MODELS = ("small.en", "base.en")  # small.en = accurate (default), base.en = ~3x faster
DEFAULT_ASR_MODEL = "small.en"

# Speech-to-text engines: a fixed set (Settings → Transcription), one of them current.
ASR_ENGINE_LOCAL = "local"  # Faster-Whisper on this PC; audio never leaves it
ASR_ENGINE_DEEPGRAM = "deepgram"  # each sentence's audio is sent to Deepgram over HTTPS
ASR_ENGINES = (ASR_ENGINE_LOCAL, ASR_ENGINE_DEEPGRAM)
DEFAULT_ASR_ENGINE = ASR_ENGINE_LOCAL
DEEPGRAM_BASE_URL = "https://api.deepgram.com"
DEEPGRAM_MODELS = ("nova-3", "nova-2-meeting", "nova-2-phonecall")  # nova-3 = recommended
DEFAULT_DEEPGRAM_MODEL = "nova-3"

# Action id -> default key sequence (Qt portable text format).
DEFAULT_HOTKEYS: dict[str, str] = {
    "suggest": "Ctrl+Shift+A",
    "toggle_pause": "Ctrl+Shift+S",
    "regenerate": "Ctrl+Shift+R",
    "toggle_window": "Ctrl+Shift+H",
    "clear_answer": "Ctrl+Shift+X",
    "save_interview": "Ctrl+Shift+D",
}

HOTKEY_LABELS: dict[str, str] = {
    "suggest": "Suggest answer",
    "toggle_pause": "Pause / resume listening",
    "regenerate": "Regenerate answer",
    "toggle_window": "Show / minimize window",
    "clear_answer": "Clear answer",
    "save_interview": "Save interview",
}

DEFAULT_SYSTEM_PROMPT = """\
You are an interview coach helping the user practice for job interviews.

You receive a transcript of the conversation so far. Lines labelled "Interviewer" are the \
other person; lines labelled "You" are the user.

Suggest a concise answer the user could give to the interviewer's most recent question:
- Speak in the first person, as the candidate, in a natural conversational tone.
- Keep it under 150 words unless the question clearly needs more.
- For behavioral questions, follow STAR (Situation, Task, Action, Result).
- For technical questions, lead with the key point, then a short explanation or example.
- Do not invent facts about the user's background. Where specifics are needed, use \
placeholders such as [your project] or [company name].
- If no clear question has been asked yet, say so in one sentence.
"""
