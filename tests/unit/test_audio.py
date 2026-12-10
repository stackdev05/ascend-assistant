import time

import numpy as np
import pytest

from interview_assistant.audio import capture as cap_mod
from interview_assistant.audio import devices
from interview_assistant.audio.capture import AudioCapture, SourceState
from interview_assistant.audio.dsp import Resampler, rms_dbfs, to_mono
from interview_assistant.config.settings import AudioSettings
from tests.fakes import World, device


def wait_until(pred, timeout=3.0, step=0.02):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(step)
    return pred()


# --- dsp ----------------------------------------------------------------------------------
def test_to_mono_averages_channels():
    x = np.array([1.0, 0.0, 0.5, 0.5, -1.0, 1.0], dtype=np.float32)
    assert np.allclose(to_mono(x, 2), [0.5, 0.5, 0.0])
    assert to_mono(x, 1) is x


def test_resampler_streaming_length_and_level():
    rate = 48000
    t = np.arange(rate) / rate
    sine = (0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    r = Resampler(rate)
    out = np.concatenate([r.process(sine[i:i + 960]) for i in range(0, rate, 960)])
    assert abs(out.size - 16000) < 400  # filter delay only
    assert abs(rms_dbfs(out[2000:]) - rms_dbfs(sine)) < 0.5
    assert Resampler(16000).process(sine) is sine


def test_rms_dbfs():
    t = np.arange(16000) / 16000
    assert abs(rms_dbfs(np.sin(2 * np.pi * 100 * t).astype(np.float32)) + 3.01) < 0.05
    assert rms_dbfs(np.zeros(100, np.float32)) == -120.0
    assert rms_dbfs(np.zeros(0, np.float32)) == -120.0


# --- devices ------------------------------------------------------------------------------
def test_resolve_defaults_and_names():
    w = World()
    r = devices.resolve(w.factory(), "", "")
    assert r.mic.name == "Jack Mic (Realtek)" and not r.mic_fell_back
    assert r.loopback.render_name == "Speakers (Realtek)"
    assert r.output.name == "Speakers (Realtek)"
    assert r.devices.mics == ("Jack Mic (Realtek)", "Headset Mic (USB)")
    assert r.devices.renders == ("Speakers (Realtek)", "Headphones (USB)")
    assert r.devices.default_render == "Speakers (Realtek)"

    r = devices.resolve(w.factory(), "Headset Mic (USB)", "Headphones (USB)")
    assert r.mic.name == "Headset Mic (USB)" and r.mic.rate == 16000 and r.mic.channels == 1
    assert r.loopback.name == "Headphones (USB) [Loopback]"
    assert r.output.name == "Headphones (USB)"


def test_resolve_missing_falls_back():
    w = World()
    w.unplug("Headset Mic")
    w.unplug("Headphones")
    r = devices.resolve(w.factory(), "Headset Mic (USB)", "Headphones (USB)")
    assert r.mic.name == "Jack Mic (Realtek)" and r.mic_fell_back
    assert r.loopback.render_name == "Speakers (Realtek)" and r.loopback_fell_back


# --- capture ------------------------------------------------------------------------------
@pytest.fixture
def fast_watchdog(monkeypatch):
    monkeypatch.setattr(cap_mod, "GAP_TIMEOUT_S", 0.3)
    monkeypatch.setattr(cap_mod, "CHECK_INTERVAL_S", 0.05)
    monkeypatch.setattr(cap_mod, "BACKOFF_S", (0.1, 0.2))
    monkeypatch.setattr(cap_mod, "MISSING_RETRY_S", 0.5)


def running(c, *names):
    st = c.status()
    return all(st[n].state is SourceState.RUNNING for n in names)


def test_capture_delivers_16k_audio_with_keepalive(qapp):
    w = World()
    c = AudioCapture(AudioSettings(), pa_factory=w.factory)
    got = {"mic": 0, "loopback": 0}
    c.add_consumer(lambda s, pcm, t: got.__setitem__(s, got[s] + pcm.size))
    c.start()
    try:
        assert wait_until(lambda: running(c, "mic", "loopback"))
        time.sleep(0.5)
        assert got["mic"] > 16000 * 0.3 and got["loopback"] > 16000 * 0.3
        assert c.keepalive_active
        outs = [s for s in w.live_streams(input_only=False) if not s.input]
        assert [s.device_index for s in outs] == [2]  # silence on "Speakers (Realtek)"
        assert c.devices().default_mic == "Jack Mic (Realtek)"
    finally:
        c.stop()
    assert not w.live_streams(input_only=False)
    assert all(pa.terminated for pa in w.instances)
    assert {st.state for st in c.status().values()} == {SourceState.STOPPED}


def test_capture_reconnects_after_stall(qapp, fast_watchdog):
    w = World()
    c = AudioCapture(AudioSettings(), pa_factory=w.factory)
    c.start()
    try:
        assert wait_until(lambda: running(c, "mic", "loopback"))
        mic_stream = next(s for s in w.live_streams() if s.device_index == 0)
        mic_stream.stalled = True
        assert wait_until(lambda: len(w.instances) >= 2, timeout=3)
        assert wait_until(lambda: running(c, "mic", "loopback"))
        assert mic_stream.closed
    finally:
        c.stop()


def test_capture_reconnects_after_stream_failure(qapp, fast_watchdog):
    w = World()
    c = AudioCapture(AudioSettings(), pa_factory=w.factory)
    c.start()
    try:
        assert wait_until(lambda: running(c, "mic", "loopback"))
        next(s for s in w.live_streams() if s.device_index == 3).failed = True
        assert wait_until(lambda: len(w.instances) >= 2, timeout=3)
        assert wait_until(lambda: running(c, "mic", "loopback"))
    finally:
        c.stop()


def test_unplugged_saved_device_falls_back(qapp):
    w = World()
    w.unplug("Headset Mic")
    c = AudioCapture(AudioSettings(mic_device="Headset Mic (USB)"), pa_factory=w.factory)
    c.start()
    try:
        assert wait_until(lambda: running(c, "mic"))
        st = c.status()["mic"]
        assert st.fell_back and st.device == "Jack Mic (Realtek)"
    finally:
        c.stop()


def test_missing_mic_keeps_loopback_and_retries(qapp, fast_watchdog):
    w = World()
    w.unplug("Jack Mic")
    w.unplug("Headset Mic")
    c = AudioCapture(AudioSettings(), pa_factory=w.factory)
    c.start()
    try:
        assert wait_until(lambda: c.status()["mic"].state is SourceState.NO_DEVICE)
        assert wait_until(lambda: running(c, "loopback"))
        w.devices.insert(0, device(0, "Jack Mic (Realtek)", inputs=2))  # plug a mic back in
        w.default_input = 0
        assert wait_until(lambda: running(c, "mic", "loopback"), timeout=4)
    finally:
        c.stop()


def test_apply_settings_restarts_only_on_change(qapp):
    w = World()
    c = AudioCapture(AudioSettings(), pa_factory=w.factory)
    c.start()
    try:
        assert wait_until(lambda: running(c, "mic", "loopback"))
        c.apply_settings(AudioSettings())
        time.sleep(0.3)
        assert len(w.instances) == 1
        c.apply_settings(AudioSettings(mic_device="Headset Mic (USB)",
                                       loopback_device="Headphones (USB)"))
        assert wait_until(lambda: c.status()["mic"].device == "Headset Mic (USB)"
                          and running(c, "mic", "loopback"))
        assert c.status()["loopback"].device == "Headphones (USB)"
        assert len(w.instances) == 2
    finally:
        c.stop()


def test_keepalive_disabled(qapp):
    w = World()
    c = AudioCapture(AudioSettings(keepalive=False), pa_factory=w.factory)
    c.start()
    try:
        assert wait_until(lambda: running(c, "mic", "loopback"))
        assert not c.keepalive_active
        assert not [s for s in w.live_streams(input_only=False) if not s.input]
    finally:
        c.stop()
