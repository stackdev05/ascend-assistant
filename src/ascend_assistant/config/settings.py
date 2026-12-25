"""Persistent user settings: typed dataclasses <-> JSON, tolerant load, atomic save.

Loading never fails: a missing file gives defaults; a corrupt file is renamed to
settings.json.bad-<timestamp> and defaults are used; unknown keys are ignored; missing or
wrongly-typed values fall back to their defaults. The API key is NOT stored here (see
secrets.py).
"""

from __future__ import annotations

import dataclasses
import hashlib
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
    LLM_CLAUDE,
    LLM_GEMINI,
    LLM_PROVIDERS,
    OLD_SYSTEM_PROMPT_HASH,
    SYSTEM_PROMPT,
)

log = logging.getLogger(__name__)

SCHEMA_VERSION = 2

DEFAULT_PROMPT_NAME = "Default"
MIGRATED_PROMPT_NAME = "My prompt"  # a customized prompt from before prompts could be saved
PROMPT_NAME_MAX = 60
# The texts of a saved prompt. Each has an on/off value, "use_<field>": off = kept, not sent.
PROMPT_FIELDS = ("job_description", "resume", "proposal")


def new_prompt(name: str, **values: str | bool) -> dict:
    return {"name": name, **dict.fromkeys(PROMPT_FIELDS, ""),
            **{f"use_{k}": False for k in PROMPT_FIELDS}, **values}


def default_prompts() -> list[dict]:
    return [new_prompt(DEFAULT_PROMPT_NAME)]


def current_prompt(llm: LlmSettings) -> dict:
    """The saved prompt that requests use."""
    return llm.prompts[max(0, find_prompt(llm.prompts, llm.current_prompt))]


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
    prompts: list[dict] = field(default_factory=default_prompts)  # see new_prompt()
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
    """Valid, uniquely named prompts with every field; current_prompt names one."""
    prompts: list[dict] = []
    for p in llm.prompts if isinstance(llm.prompts, list) else []:
        if not isinstance(p, dict) or not isinstance(p.get("name"), str):
            continue
        name = clean_prompt_name(p["name"])
        if not name or find_prompt(prompts, name) >= 0:
            continue
        clean = new_prompt(name, **{k: p[k].strip() for k in PROMPT_FIELDS
                                    if isinstance(p.get(k), str)})
        for k in PROMPT_FIELDS:
            use = p.get(f"use_{k}")
            clean[f"use_{k}"] = use if isinstance(use, bool) else bool(clean[k])
        prompts.append(clean)
    llm.prompts = prompts or default_prompts()
    i = find_prompt(llm.prompts, llm.current_prompt) if isinstance(llm.current_prompt, str) else 0
    llm.current_prompt = llm.prompts[max(0, i)]["name"]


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
            # The type only: the value can hold private text, such as a résumé.
            log.warning("settings: ignoring %s: %s (expected %s)", f.name,
                        type(raw).__name__, hint)
    return dataclasses.replace(default, **values)


def _type_ok(hint, value) -> bool:
    origin = typing.get_origin(hint) or hint
    if hint is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if hint is int:
        return isinstance(value, int) and not isinstance(value, bool)
    return isinstance(value, origin)


def _migrate_system_prompts(llm: LlmSettings, raw: dict) -> None:
    """Up to 1.1.0 a prompt was an editable system prompt ({"name", "text"}).

    An edited one often described the user, so it is kept in the résumé field, switched off:
    nothing they wrote is lost, and nothing is sent until they choose to.
    """
    def edited(text: str) -> str:
        text = text.strip()
        digest = hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()
        return "" if text == SYSTEM_PROMPT.strip() or digest == OLD_SYSTEM_PROMPT_HASH else text

    single = raw.get("system_prompt")
    if "prompts" not in raw and isinstance(single, str) and edited(single):
        # Older still: one prompt, without a name.
        llm.prompts = [new_prompt(MIGRATED_PROMPT_NAME, resume=edited(single)),
                       *default_prompts()]
        llm.current_prompt = MIGRATED_PROMPT_NAME
    for p in llm.prompts:  # not cleaned yet
        if isinstance(p, dict) and isinstance(p.get("text"), str) and "resume" not in p:
            p.update(resume=edited(p["text"]), use_resume=False)


def _migrate(s: Settings, raw: dict) -> None:
    """Upgrade older schema versions in place. Add steps as the schema evolves."""
    display = raw.get("display") if isinstance(raw, dict) else None
    if isinstance(display, dict) and display.get("privacy_mode") is True:
        s.display.compact_mode = True  # "privacy mode" was renamed to compact mode
    llm = raw.get("llm") if isinstance(raw, dict) else None
    if isinstance(llm, dict):
        _migrate_system_prompts(s.llm, llm)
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
