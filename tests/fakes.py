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


# --- fake OpenAI SDK (DeepSeek) ----------------------------------------------------------------
class _Obj:
    def __init__(self, **kw) -> None:
        self.__dict__.update(kw)


def chunk(content=None, reasoning=None, finish=None):
    return _Obj(choices=[_Obj(delta=_Obj(content=content, reasoning_content=reasoning),
                              finish_reason=finish)])


def usage_chunk(prompt=1000, hit=800, completion=200, reasoning=0):
    """The last chunk of a stream: empty choices, token usage (as DeepSeek sends it)."""
    usage = {"prompt_tokens": prompt, "completion_tokens": completion,
             "total_tokens": prompt + completion, "prompt_cache_hit_tokens": hit,
             "prompt_cache_miss_tokens": prompt - hit,
             "completion_tokens_details": {"reasoning_tokens": reasoning}}
    return _Obj(choices=[], usage=usage)


class FakeChatStream:
    def __init__(self, chunks, delay: float) -> None:
        self._chunks = list(chunks)
        self._delay = delay
        self.closed = False

    def __iter__(self):
        for c in self._chunks:
            if self._delay:
                time.sleep(self._delay)
            if self.closed:
                raise RuntimeError("stream closed while reading")  # like httpx
            yield c

    def close(self) -> None:
        self.closed = True


def api_error(status: int, message: str = "error"):
    """A real openai.APIStatusError subclass instance for an HTTP status."""
    import httpx2
    import openai

    req = httpx2.Request("POST", "https://api.deepseek.com/chat/completions")
    body = {"message": f"{message} (request_id: abc)", "type": "x", "code": "x"}
    resp = httpx2.Response(status, request=req, json=body)
    cls = {401: openai.AuthenticationError, 429: openai.RateLimitError,
           400: openai.BadRequestError}.get(status, openai.APIStatusError)
    return cls(f"Error code: {status}", response=resp, body=body)


class FakeSdk:
    """Stands in for openai.OpenAI. ``replies``: list of answers (str = split into word
    chunks, list = raw chunks, Exception = raised by create)."""

    def __init__(self, replies=None, delay: float = 0.0, models=("deepseek-flash",
                 "deepseek-v4-pro"), balance=None, list_error=None, usage=None) -> None:
        self.replies = list(replies or [])
        self.usage = usage  # dict for usage_chunk(): ends every text reply
        self.delay = delay
        self.requests: list[dict] = []
        self.streams: list[FakeChatStream] = []
        self._models = models
        self._balance = balance if balance is not None else {
            "is_available": True,
            "balance_infos": [{"currency": "USD", "total_balance": "5.00"}]}
        self._list_error = list_error
        self.models = _Obj(list=self._list_models)
        self.chat = _Obj(completions=_Obj(create=self._create))

    def _list_models(self):
        if self._list_error is not None:
            raise self._list_error
        return [_Obj(id=m) for m in self._models]

    def get(self, path, cast_to=object):
        if self._list_error is not None:
            raise self._list_error
        return self._balance

    def _create(self, **kw):
        self.requests.append(kw)
        reply = self.replies.pop(0) if self.replies else "Fine answer."
        if isinstance(reply, Exception):
            raise reply
        if isinstance(reply, str):
            words = reply.split(" ")
            reply = [chunk(w + (" " if i < len(words) - 1 else ""))
                     for i, w in enumerate(words)]
            if self.usage is not None:
                reply.append(usage_chunk(**self.usage))
        stream = FakeChatStream(reply, self.delay)
        self.streams.append(stream)
        return stream


def fake_client_factory(sdk: FakeSdk, created: list | None = None):
    """An LlmWorker client factory: every endpoint gets a DeepSeekClient on the fake SDK."""
    from interview_assistant.config.defaults import DEEPSEEK_BASE_URL
    from interview_assistant.llm.deepseek import DeepSeekClient

    def factory(ep):
        if created is not None:
            created.append(ep.key)
        return DeepSeekClient(ep.key, ep.base_url or DEEPSEEK_BASE_URL, sdk_client=sdk)

    return factory
