"""Persistent user settings: typed dataclasses <-> JSON, tolerant load, atomic save.

Loading never fails: a missing file gives defaults; a corrupt file is renamed to
settings.json.bad-<timestamp> and defaults are used; unknown keys are ignored; missing or
wrongly-typed values fall back to their defaults. The API key is NOT stored here (see
secrets.py).
"""

from __future__ import annotations

import dataclasses
import json
import logging
import os
import tempfile
import time
import typing
from dataclasses import dataclass, field
from pathlib import Path

from . import paths
from .defaults import (
    ASR_ENGINE_DEEPGRAM,
    ASR_ENGINES,
    ASR_MODELS,
    DEEPGRAM_MODELS,
    DEEPSEEK_BASE_URL,
    DEFAULT_ASR_ENGINE,
    DEFAULT_ASR_MODEL,
    DEFAULT_CLAUDE_MODEL,
    DEFAULT_DEEPGRAM_MODEL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_HOTKEYS,
    DEFAULT_LLM_MODEL,
    DEFAULT_LLM_PROVIDER,
    DEFAULT_SYSTEM_PROMPT,
    LLM_CLAUDE,
    LLM_GEMINI,
    LLM_PROVIDERS,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

DEFAULT_PROMPT_NAME = "Default"
MIGRATED_PROMPT_NAME = "My prompt"  # a customized prompt from before prompts could be saved
PROMPT_NAME_MAX = 60


def default_prompts() -> list[dict]:
    return [{"name": DEFAULT_PROMPT_NAME, "text": DEFAULT_SYSTEM_PROMPT}]


def clean_prompt_name(name: str) -> str:
    """One line, single spaces, at most PROMPT_NAME_MAX characters ("" if nothing is left)."""
    return " ".join(str(name).split())[:PROMPT_NAME_MAX].strip()


def find_prompt(prompts: list[dict], name: str) -> int:
    """Index of the prompt with this name (case-insensitive), or -1."""
    key = clean_prompt_name(name).casefold()
    return next((i for i, p in enumerate(prompts) if p["name"].casefold() == key), -1)


def unique_prompt_name(prompts: list[dict], base: str) -> str:
    """base, or "base 2", "base 3"... whichever is free."""
    base = clean_prompt_name(base) or "Prompt"
    name, n = base, 1
    while find_prompt(prompts, name) >= 0:
        n += 1
        suffix = f" {n}"
        name = base[:PROMPT_NAME_MAX - len(suffix)] + suffix
    return name


@dataclass
class LlmSettings:
    provider: str = DEFAULT_LLM_PROVIDER  # who writes answers and summaries
    model: str = DEFAULT_LLM_MODEL  # the DeepSeek model (the name predates the other providers)
    claude_model: str = DEFAULT_CLAUDE_MODEL
    gemini_model: str = DEFAULT_GEMINI_MODEL
    base_url: str = DEEPSEEK_BASE_URL
    system_prompt: str = DEFAULT_SYSTEM_PROMPT  # the current prompt's text: what is sent
    prompts: list[dict] = field(default_factory=default_prompts)  # saved: {"name", "text"}
    current_prompt: str = DEFAULT_PROMPT_NAME  # name of the prompt in use
    context_minutes: int = 10  # transcript window sent with each request
    max_context_chars: int = 12_000  # ~3000 tokens hard cap
    max_tokens: int = 600
    temperature: float = 0.7  # DeepSeek (thinking off) and Gemini; Claude doesn't take it
    thinking: bool = False  # let the model reason first: slower, costs more


def llm_model(llm: LlmSettings, provider_id: str | None = None) -> str:
    """The model set for a provider (default: the current one)."""
    pid = provider_id or llm.provider
    if pid == LLM_CLAUDE:
        return llm.claude_model
    if pid == LLM_GEMINI:
        return llm.gemini_model
    return llm.model


def _model_name(value, default: str) -> str:
    """A model id typed by the user: kept if it looks like one, else the default."""
    text = str(value or "").strip()
    return text if text and len(text) <= 100 and " " not in text else default


def engine_label(asr: AsrSettings) -> str:
    """What transcribes, for status text: "Deepgram nova-3" or the local model's name."""
    return f"Deepgram {asr.deepgram_model}" if asr.engine == ASR_ENGINE_DEEPGRAM else asr.model


@dataclass
class AudioSettings:
    mic_device: str = ""  # device name; "" = Windows default
    loopback_device: str = ""  # render device name; "" = Windows default speakers
    keepalive: bool = True  # silent output stream so loopback delivers frames continuously


@dataclass
class AsrSettings:
    engine: str = DEFAULT_ASR_ENGINE  # "local" (Faster-Whisper) or "deepgram" (cloud)
    deepgram_model: str = DEFAULT_DEEPGRAM_MODEL
    model: str = DEFAULT_ASR_MODEL  # local Whisper model
    cpu_threads: int = 4
    beam_size: int = 1
    endpoint_silence_ms: int = 600
    max_utterance_s: float = 12.0


@dataclass
class DisplaySettings:
    always_on_top: bool = False  # normal window (the compact window is always on top)
    opacity: float = 0.9  # compact window opacity, 0.3..1.0
    font_size: int = 10  # points; transcript and answer only (the rest of the UI is fixed)
    compact_mode: bool = False
    show_timestamps: bool = True  # time at the start of each transcript turn
    show_action_buttons: bool = True  # bottom bar (Suggest, Regenerate, Copy, Clear, Pause)
    hide_from_capture: bool = False  # out of screenshots, screen sharing and the taskbar


@dataclass
class SavingSettings:
    ask_on_close: bool = True  # offer to save the interview when closing or clearing
    last_folder: str = ""  # where the last interview was saved ("" = Documents)


@dataclass
class WindowState:
    geometry: str = ""  # base64 QByteArray from saveGeometry()
    compact_geometry: str = ""
    splitter: str = ""  # base64 QByteArray from QSplitter.saveState()
    compact_transcript_height: int = 0  # px the user dragged to in compact mode; 0 = default
    settings_panel_size: list[int] = field(default_factory=list)
    settings_panel_section: str = ""  # last section shown in Settings


@dataclass
class Settings:
    schema_version: int = SCHEMA_VERSION
    llm: LlmSettings = field(default_factory=LlmSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    asr: AsrSettings = field(default_factory=AsrSettings)
    display: DisplaySettings = field(default_factory=DisplaySettings)
    hotkeys: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_HOTKEYS))
    saving: SavingSettings = field(default_factory=SavingSettings)
    window: WindowState = field(default_factory=WindowState)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> Settings:
        s = _from_dict(cls, data)
        _migrate(s, data)
        # Every action always has a hotkey entry (new actions added in later versions).
        s.hotkeys = {**DEFAULT_HOTKEYS, **{k: v for k, v in s.hotkeys.items()
                                           if k in DEFAULT_HOTKEYS and isinstance(v, str)}}
        s.display.opacity = min(1.0, max(0.3, float(s.display.opacity)))
        s.llm.temperature = round(min(2.0, max(0.0, float(s.llm.temperature))), 2)
        if s.llm.provider not in LLM_PROVIDERS:
            s.llm.provider = DEFAULT_LLM_PROVIDER
        s.llm.model = _model_name(s.llm.model, DEFAULT_LLM_MODEL)
        s.llm.claude_model = _model_name(s.llm.claude_model, DEFAULT_CLAUDE_MODEL)
        s.llm.gemini_model = _model_name(s.llm.gemini_model, DEFAULT_GEMINI_MODEL)
        s.display.font_size = min(20, max(8, int(s.display.font_size)))
        if s.asr.model not in ASR_MODELS:
            s.asr.model = DEFAULT_ASR_MODEL
        if s.asr.engine not in ASR_ENGINES:
            s.asr.engine = DEFAULT_ASR_ENGINE
        if s.asr.deepgram_model not in DEEPGRAM_MODELS:
            s.asr.deepgram_model = DEFAULT_DEEPGRAM_MODEL
        s.asr.cpu_threads = min(16, max(1, s.asr.cpu_threads))
        s.asr.beam_size = min(5, max(1, s.asr.beam_size))
        s.asr.endpoint_silence_ms = min(2000, max(200, s.asr.endpoint_silence_ms))
        s.asr.max_utterance_s = min(25.0, max(4.0, s.asr.max_utterance_s))
        normalize_prompts(s.llm)
        return s


def normalize_prompts(llm: LlmSettings) -> None:
    """Valid, uniquely named prompts; current_prompt names one; system_prompt is its text."""
    prompts: list[dict] = []
    for p in llm.prompts if isinstance(llm.prompts, list) else []:
        if not isinstance(p, dict) or not isinstance(p.get("text"), str):
            continue
        name = clean_prompt_name(p.get("name", "")) if isinstance(p.get("name"), str) else ""
        if name and find_prompt(prompts, name) < 0:
            prompts.append({"name": name, "text": p["text"]})
    if not prompts:
        prompts = default_prompts()
    i = find_prompt(prompts, llm.current_prompt) if isinstance(llm.current_prompt, str) else -1
    current = prompts[max(0, i)]
    llm.prompts = prompts
    llm.current_prompt = current["name"]
    llm.system_prompt = current["text"].strip() or DEFAULT_SYSTEM_PROMPT


def _from_dict(cls: type, data: object):
    default = cls()
    if not isinstance(data, dict):
        return default
    hints = typing.get_type_hints(cls)
    values = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        hint = hints[f.name]
        raw = data[f.name]
        if dataclasses.is_dataclass(hint):
            values[f.name] = _from_dict(hint, raw)
        elif _type_ok(hint, raw):
            values[f.name] = float(raw) if hint is float else raw
        else:
            log.warning("settings: ignoring %s=%r (expected %s)", f.name, raw, hint)
    return dataclasses.replace(default, **values)


def _type_ok(hint, value) -> bool:
    origin = typing.get_origin(hint) or hint
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, origin)


def _migrate(s: Settings, raw: dict) -> None:
    """Upgrade older schema versions in place. Add steps as the schema evolves."""
    display = raw.get("display") if isinstance(raw, dict) else None
    if isinstance(display, dict) and display.get("privacy_mode") is True:
        s.display.compact_mode = True  # "privacy mode" was renamed to compact mode
    llm = raw.get("llm") if isinstance(raw, dict) else None
    if isinstance(llm, dict) and "prompts" not in llm:
        # Before saved prompts there was one prompt: keep a customized one as the current.
        text = s.llm.system_prompt.strip()
        if text and text != DEFAULT_SYSTEM_PROMPT.strip():
            s.llm.prompts = [{"name": MIGRATED_PROMPT_NAME, "text": s.llm.system_prompt},
                             *default_prompts()]
            s.llm.current_prompt = MIGRATED_PROMPT_NAME
    s.schema_version = SCHEMA_VERSION


def load(path: Path | None = None) -> Settings:
    path = path or paths.settings_file()
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return Settings()
    except OSError as e:
        log.error("settings: cannot read %s: %s; using defaults", path, e)
        return Settings()
    try:
        return Settings.from_dict(json.loads(text))
    except (json.JSONDecodeError, TypeError, ValueError) as e:
        backup = path.with_name(f"{path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
        log.error("settings: corrupt file (%s); moved to %s, using defaults", e, backup.name)
        try:
            path.replace(backup)
        except OSError:
            pass
        return Settings()


def save(settings: Settings, path: Path | None = None) -> None:
    """Atomic write: temp file in the same folder, then os.replace."""
    path = path or paths.settings_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(settings.to_dict(), indent=2, ensure_ascii=False)
    fd, tmp = tempfile.mkstemp(prefix=".settings-", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
