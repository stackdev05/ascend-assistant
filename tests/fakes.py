"""Fake PyAudioWPatch for capture tests: a mutable 'world' of devices whose streams emit a
sine wave from a background thread. Tests can unplug devices or stall streams."""

from __future__ import annotations

import threading
import time

import numpy as np
import pyaudiowpatch as pyaudio


def device(index, name, rate=48000, inputs=0, outputs=0, loopback=False):
    return {"index": index, "name": name, "hostApi": 0, "defaultSampleRate": float(rate),
            "maxInputChannels": inputs, "maxOutputChannels": outputs,
            "isLoopbackDevice": loopback}


class FakeStream:
    def __init__(self, world: World, kw: dict) -> None:
        self.world = world
        self.kw = kw
        self.input = bool(kw.get("input"))
        self.device_index = kw.get("input_device_index", kw.get("output_device_index"))
        self.active = False
        self.stalled = False  # True: stop calling the callback but stay "active"
        self.failed = False  # True: is_active() reports False
        self.closed = False
        self._thread: threading.Thread | None = None

    def start_stream(self) -> None:
        self.active = True
        if self.input and self.kw.get("stream_callback"):
            self._thread = threading.Thread(target=self._pump, daemon=True)
            self._thread.start()

    def _pump(self) -> None:
        rate, ch = self.kw["rate"], self.kw["channels"]
        frames = self.kw.get("frames_per_buffer", rate // 50)
        t = 0
        while self.active and not self.closed:
            if not self.stalled:
                n = np.arange(t, t + frames)
                sig = (0.1 * np.sin(2 * np.pi * 440 * n / rate)).astype(np.float32)
                self.kw["stream_callback"](np.repeat(sig, ch).tobytes(), frames, None, 0)
                t += frames
            time.sleep(frames / rate)

    def is_active(self) -> bool:
        return self.active and not self.failed

    def stop_stream(self) -> None:
        self.active = False

    def close(self) -> None:
        self.active = False
        self.closed = True


class World:
    def __init__(self) -> None:
        self.devices = [
            device(0, "Jack Mic (Realtek)", inputs=2),
            device(1, "Headset Mic (USB)", rate=16000, inputs=1),
            device(2, "Speakers (Realtek)", outputs=2),
            device(3, "Speakers (Realtek) [Loopback]", inputs=2, loopback=True),
            device(4, "Headphones (USB)", outputs=2),
            device(5, "Headphones (USB) [Loopback]", inputs=2, loopback=True),
        ]
        self.default_input = 0
        self.default_output = 2
        self.instances: list[FakePA] = []
        self.streams: list[FakeStream] = []
        self.lock = threading.Lock()

    def factory(self) -> FakePA:
        pa = FakePA(self)
        self.instances.append(pa)
        return pa

    def unplug(self, name: str) -> None:
        with self.lock:
            self._unplugged = getattr(self, "_unplugged", []) + [
                d for d in self.devices if d["name"].startswith(name)]
            self.devices = [d for d in self.devices if not d["name"].startswith(name)]

    def plug(self, name: str) -> None:
        with self.lock:
            back = [d for d in getattr(self, "_unplugged", []) if d["name"].startswith(name)]
            self._unplugged = [d for d in self._unplugged if d not in back]
            self.devices = sorted(self.devices + back, key=lambda d: d["index"])

    def live_streams(self, input_only=True) -> list[FakeStream]:
        return [s for s in self.streams if not s.closed and (s.input or not input_only)]


class FakeProbe:
    """Endpoint watcher stand-in: tests set ``snap`` to simulate Windows device changes."""

    def __init__(self) -> None:
        from interview_assistant.audio.endpoints import EndpointSnapshot

        self.snap = EndpointSnapshot(("spk",), ("mic",), frozenset({"spk", "mic"}))
        self.closed = False

    def __call__(self):  # used as probe_factory
        return self

    def snapshot(self):
        return self.snap

    def close(self) -> None:
        self.closed = True


class FakePA:
    def __init__(self, world: World) -> None:
        self.world = world
        with world.lock:  # snapshot like PortAudio does at Pa_Initialize
            self.devices = [dict(d, index=i) for i, d in enumerate(world.devices)]
        names = [d["name"] for d in self.devices]
        self.terminated = False

        def idx(name_index):
            for d in world.devices:
                if d["index"] == name_index:
                    return names.index(d["name"]) if d["name"] in names else -1
            return -1
        self.default_input = idx(world.default_input)
        self.default_output = idx(world.default_output)

    def get_host_api_info_by_type(self, t):
        return {"index": 0, "name": "Windows WASAPI", "defaultInputDevice": self.default_input,
                "defaultOutputDevice": self.default_output}

    def get_device_count(self):
        return len(self.devices)

    def get_device_info_by_index(self, i):
        return self.devices[i]

    def get_default_wasapi_loopback(self):
        if self.default_output < 0:
            raise LookupError("no default output")
        out = self.devices[self.default_output]["name"]
        for d in self.devices:
            if d["isLoopbackDevice"] and d["name"].startswith(out):
                return d
        raise LookupError("no loopback")

    def open(self, **kw):
        if kw.get("input_device_index", 0) >= len(self.devices):
            raise OSError("Invalid device")
        s = FakeStream(self.world, kw)
        self.world.streams.append(s)
        if kw.get("start", True):
            s.start_stream()
        return s

    def terminate(self):
        self.terminated = True


assert pyaudio.paWASAPI is not None  # the real constants are used by the code under test


# --- fake Whisper ------------------------------------------------------------------------------
class FakeSeg:
    def __init__(self, text: str, no_speech_prob: float = 0.01, avg_logprob: float = -0.2):
        self.text = text
        self.no_speech_prob = no_speech_prob
        self.avg_logprob = avg_logprob


class FakeModel:
    """WhisperModel stand-in: replies with queued texts (str or list of FakeSeg), then
    'line N'. The first call of a manager-loaded model is the warm-up."""

    def __init__(self, replies=None, delay: float = 0.0) -> None:
        self.replies = list(replies or [])
        self.delay = delay
        self.calls: list[tuple[int, dict]] = []

    def transcribe(self, pcm, **kw):
        self.calls.append((len(pcm), kw))
        if self.delay:
            time.sleep(self.delay)
        reply = self.replies.pop(0) if self.replies else f"line {len(self.calls)}"
        segs = reply if isinstance(reply, list) else [FakeSeg(reply)]
        return iter(segs), None


def ready_manager(model=None):
    """A ModelManager whose 'download' and load are instant and return ``model``."""
    from pathlib import Path

    from interview_assistant.asr.model_manager import ModelManager

    model = model or FakeModel()
    loads = []

    def loader(path, threads):
        loads.append(threads)
        return model

    m = ModelManager(Path("."), fetch=lambda *a: ".", loader=loader)
    m.loads = loads
    return m
