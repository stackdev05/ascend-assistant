import logging
from dataclasses import replace

import pytest

from interview_assistant.asr.model_manager import ModelState, ModelStatus
from interview_assistant.asr.service import TranscriptionStatus
from interview_assistant.audio.capture import SourceState, SourceStatus
from interview_assistant.core.health import HealthInputs, HealthMonitor, Status, evaluate

RUNNING = SourceStatus(SourceState.RUNNING, "Jack Mic", last_frame_age=0.02)
LOOP = SourceStatus(SourceState.RUNNING, "Speakers", last_frame_age=0.02)


def healthy(**overrides) -> HealthInputs:
    base = HealthInputs(
        paused=False, has_key=True, key_rejected=False,
        audio={"mic": RUNNING, "loopback": LOOP}, keepalive=True,
        asr=TranscriptionStatus(ModelStatus(ModelState.READY, "small.en"), True, 0.3, 0, False),
        model_name="small.en")
    return replace(base, **overrides)


def with_model(state, **kw) -> TranscriptionStatus:
    return TranscriptionStatus(ModelStatus(state, "small.en", **kw), True, 0.3, 0, False)


def test_all_good_is_listening_with_every_check_ok():
    r = evaluate(healthy())
    assert r.status is Status.LISTENING and r.message == ""
    assert [c.name for c in r.checks] == ["DeepSeek API key", "Microphone", "Call audio",
                                          "Speech model", "Transcriber"]
    assert all(c.ok for c in r.checks)


@pytest.mark.parametrize("inputs,status,message", [
    (healthy(paused=True), Status.PAUSED, ""),
    (healthy(audio={"mic": SourceStatus(SourceState.NO_DEVICE, error="no device found"),
                    "loopback": LOOP}), Status.CONFIG_REQUIRED, "Microphone not found"),
    (healthy(audio={"mic": RUNNING, "loopback": SourceStatus(SourceState.RECONNECTING)}),
     Status.ERROR, "reconnecting call audio…"),
    (healthy(audio={"mic": replace(RUNNING, last_frame_age=2.5), "loopback": LOOP}),
     Status.ERROR, "microphone not delivering audio"),
    (healthy(asr=with_model(ModelState.FAILED, error="offline")),
     Status.ERROR, "speech model failed (offline); retrying"),
    (healthy(asr=with_model(ModelState.DOWNLOADING, progress=0.42), has_key=False),
     Status.INITIALIZING, "downloading speech model 42%…"),
    (healthy(has_key=False), Status.CONFIG_REQUIRED, "DeepSeek API key missing"),
    (healthy(key_rejected=True), Status.ERROR,
     "DeepSeek rejected the API key; check it in Settings"),
    (healthy(has_key=False, provider_label="Claude"), Status.CONFIG_REQUIRED,
     "Claude API key missing"),
    (healthy(asr=with_model(ModelState.IDLE)), Status.INITIALIZING, "loading speech model…"),
    (healthy(asr=with_model(ModelState.WARMING)), Status.INITIALIZING,
     "warming up speech model…"),
    (healthy(audio={"mic": SourceStatus(SourceState.STARTING), "loopback": LOOP}),
     Status.INITIALIZING, "starting audio…"),
    (healthy(asr=TranscriptionStatus(ModelStatus(ModelState.READY), True, 4.0, 0, False)),
     Status.ERROR, "transcriber stopped responding"),
    (healthy(asr=TranscriptionStatus(ModelStatus(ModelState.READY), False, 0.0, 0, False)),
     Status.ERROR, "transcriber stopped responding"),
    (healthy(notice="microphone switched to Headset Mic"), Status.LISTENING,
     "microphone switched to Headset Mic"),
])
def test_status_rules(inputs, status, message):
    r = evaluate(inputs)
    assert (r.status, r.message) == (status, message)
    if status is not Status.LISTENING and status is not Status.PAUSED:
        assert not all(c.ok for c in r.checks)


def test_silent_loopback_without_keepalive_is_fine():
    idle_loop = replace(LOOP, last_frame_age=30.0)  # nothing playing
    assert evaluate(healthy(audio={"mic": RUNNING, "loopback": idle_loop},
                            keepalive=False)).status is Status.LISTENING
    assert evaluate(healthy(audio={"mic": RUNNING, "loopback": idle_loop},
                            keepalive=True)).status is Status.ERROR


def test_check_details_explain_problems():
    r = evaluate(healthy(audio={"mic": replace(RUNNING, last_frame_age=3.24, fell_back=True),
                                "loopback": LOOP},
                         asr=with_model(ModelState.DOWNLOADING, progress=0.5)))
    mic = next(c for c in r.checks if c.name == "Microphone")
    assert mic.detail == "Jack Mic (default; saved device missing): no audio for 3.2 s"
    model = next(c for c in r.checks if c.name == "Speech model")
    assert model.detail == "small.en — downloading 50%"


def test_missing_device_beats_missing_key():
    r = evaluate(healthy(has_key=False, audio={"mic": SourceStatus(SourceState.NO_DEVICE),
                                               "loopback": LOOP}))
    assert r.message == "Microphone not found"


def test_monitor_emits_only_on_change_and_logs_transitions(qtbot, caplog):
    state = {"inputs": healthy(asr=with_model(ModelState.LOADING))}
    ticks = []
    mon = HealthMonitor(lambda: state["inputs"], interval_ms=20,
                        on_tick=lambda: ticks.append(1))
    seen = []
    mon.changed.connect(seen.append)
    with caplog.at_level(logging.INFO, logger="interview_assistant.core.health"):
        mon.refresh()
        mon.refresh()
        assert [r.status for r in seen] == [Status.INITIALIZING]
        state["inputs"] = healthy()
        mon.start()
        qtbot.waitUntil(lambda: len(seen) == 2, timeout=1000)
        mon.stop()
    assert seen[-1].status is Status.LISTENING and ticks
    assert "status: Initializing -> Listening" in caplog.text
