import json

import pytest

from interview_assistant.config import paths
from interview_assistant.config import settings as sm
from interview_assistant.config.defaults import DEFAULT_HOTKEYS, DEFAULT_LLM_MODEL


def test_paths_follow_env(tmp_path):
    assert paths.settings_file() == tmp_path / "roaming" / "InterviewAssistant" / "settings.json"
    assert paths.models_dir() == tmp_path / "local" / "InterviewAssistant" / "models"


def test_missing_file_gives_defaults(tmp_path):
    s = sm.load(tmp_path / "nope.json")
    assert s == sm.Settings()
    assert s.llm.model == DEFAULT_LLM_MODEL
    assert s.hotkeys == DEFAULT_HOTKEYS


def test_roundtrip(tmp_path):
    p = tmp_path / "s.json"
    s = sm.Settings()
    s.llm.prompts = [*sm.default_prompts(), {"name": "Brief", "text": "Be brief."}]
    s.llm.current_prompt = "Brief"
    s.llm.system_prompt = "Be brief."
    s.display.opacity = 0.75
    s.display.compact_mode = True
    s.display.always_on_top = True
    s.window.compact_geometry = "AdnQywADAAA="
    s.audio.mic_device = "Headset Mic"
    s.hotkeys["suggest"] = "Ctrl+Alt+Q"
    s.window.settings_panel_size = [600, 700]
    sm.save(s, p)
    assert sm.load(p) == s


def test_old_privacy_mode_becomes_compact_mode():
    s = sm.Settings.from_dict({"display": {"privacy_mode": True, "opacity": 0.1}})
    assert s.display.compact_mode is True
    assert s.display.opacity == 0.3  # clamped
    assert sm.Settings.from_dict({"display": {"privacy_mode": False}}).display.compact_mode \
        is False


def test_save_is_atomic_and_leaves_no_temp_files(tmp_path):
    p = tmp_path / "cfg" / "s.json"
    sm.save(sm.Settings(), p)
    sm.save(sm.Settings(), p)
    assert [f.name for f in p.parent.iterdir()] == ["s.json"]


def test_corrupt_file_is_backed_up(tmp_path):
    p = tmp_path / "s.json"
    p.write_text("{not json", encoding="utf-8")
    assert sm.load(p) == sm.Settings()
    assert not p.exists()
    assert len(list(tmp_path.glob("s.json.bad-*"))) == 1


def test_wrong_types_and_unknown_keys_fall_back(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({
        "unknown_top": 1,
        "llm": {"model": 123, "temperature": 1, "mystery": True},
        "display": {"font_size": "big", "always_on_top": True},
        "audio": "not a dict",
    }), encoding="utf-8")
    s = sm.load(p)
    assert s.llm.model == DEFAULT_LLM_MODEL  # wrong type ignored
    assert s.llm.temperature == 1.0 and isinstance(s.llm.temperature, float)  # int -> float ok
    assert s.display.font_size == sm.DisplaySettings().font_size
    assert s.display.always_on_top is True
    assert s.audio == sm.AudioSettings()


def test_values_are_clamped_and_hotkeys_completed(tmp_path):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({
        "display": {"opacity": 0.05, "font_size": 99},
        "hotkeys": {"suggest": "Ctrl+Alt+Q", "bogus_action": "Ctrl+B"},
    }), encoding="utf-8")
    s = sm.load(p)
    assert s.display.opacity == 0.3
    assert s.display.font_size == 20
    assert s.hotkeys == {**DEFAULT_HOTKEYS, "suggest": "Ctrl+Alt+Q"}


@pytest.mark.parametrize("raw, expected", [(-1, 0.0), (5, 2.0), (0.35, 0.35), ("hot", 0.7)])
def test_temperature_is_clamped(tmp_path, raw, expected):
    p = tmp_path / "s.json"
    p.write_text(json.dumps({"llm": {"temperature": raw}}), encoding="utf-8")
    assert sm.load(p).llm.temperature == expected


def test_thinking_is_off_by_default_and_round_trips(tmp_path):
    assert sm.Settings().llm.thinking is False
    p = tmp_path / "s.json"
    s = sm.Settings()
    s.llm.thinking = True
    sm.save(s, p)
    assert sm.load(p).llm.thinking is True
    p.write_text(json.dumps({"llm": {"model": "deepseek-flash"}}), encoding="utf-8")
    assert sm.load(p).llm.thinking is False  # older settings files: off


def test_api_key_is_never_written_to_settings(tmp_path, memory_keyring):
    from interview_assistant.config import secrets

    secrets.set_api_key("sk-fake0000test1111beef")
    p = tmp_path / "s.json"
    sm.save(sm.Settings(), p)
    text = p.read_text(encoding="utf-8")
    assert "sk-" not in text
    assert "api_key" not in text


def test_asr_values_are_validated():
    s = sm.Settings.from_dict({"asr": {"model": "large-v3", "cpu_threads": 0, "beam_size": 99,
                                       "endpoint_silence_ms": 5, "max_utterance_s": 100}})
    assert s.asr.model == "small.en"
    assert s.asr.cpu_threads == 1 and s.asr.beam_size == 5
    assert s.asr.endpoint_silence_ms == 200 and s.asr.max_utterance_s == 25.0
    assert sm.Settings.from_dict({"asr": {"model": "base.en"}}).asr.model == "base.en"
