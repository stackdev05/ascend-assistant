"""Voice activity detection (Silero VAD v6, ONNX) and the per-source endpointer.

The endpointer turns a continuous 16 kHz stream into utterances:
  - speech starts after START_FRAMES consecutive frames above start_threshold, and the
    utterance includes ~300 ms of audio before that (pre-roll) so first syllables survive;
  - speech ends after end_silence_ms below end_threshold; ~200 ms of the trailing silence is
    kept, the rest dropped;
  - utterances shorter than min_speech_ms of speech (clicks, coughs) are discarded;
  - an utterance reaching max_utterance_s is cut at the least speech-like frame of its last
    second, and the remainder continues as the next utterance (long monologues still appear
    promptly).

Silence never reaches Whisper: that gating is the main CPU saving of the whole app.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .dsp import TARGET_RATE

FRAME = 512  # samples per VAD frame (32 ms at 16 kHz), fixed by the Silero model
FRAME_S = FRAME / TARGET_RATE
CONTEXT = 64  # Silero v6 expects the last 64 samples of the previous frame prepended

_sessions: dict[str, object] = {}
_sessions_lock = threading.Lock()


def default_model_path() -> str:
    from faster_whisper.utils import get_assets_path

    return os.path.join(get_assets_path(), "silero_vad_v6.onnx")


def _session(path: str):
    """One ONNX session per model file, shared by all sources (run() is thread-safe)."""
    with _sessions_lock:
        if path not in _sessions:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.inter_op_num_threads = 1
            opts.intra_op_num_threads = 1
            opts.enable_cpu_mem_arena = False
            opts.log_severity_level = 4
            _sessions[path] = ort.InferenceSession(
                path, providers=["CPUExecutionProvider"], sess_options=opts)
        return _sessions[path]


class SileroVad:
    """Streaming speech probability for consecutive 512-sample frames of one source."""

    def __init__(self, path: str | None = None) -> None:
        self._session = _session(path or default_model_path())
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._ctx = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, frame: np.ndarray) -> float:
        x = np.concatenate([self._ctx, frame]).astype(np.float32, copy=False)[None]
        p, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._ctx = frame[-CONTEXT:].copy()
        return float(np.ravel(p)[0])


@dataclass(frozen=True)
class EndpointConfig:
    start_threshold: float = 0.5
    end_threshold: float = 0.35
    start_frames: int = 2
    end_silence_ms: int = 600
    preroll_ms: int = 300
    tail_ms: int = 200
    min_speech_ms: int = 300
    max_utterance_s: float = 12.0
    cut_window_s: float = 1.0


@dataclass(frozen=True, eq=False)
class Utterance:
    source: str
    pcm: np.ndarray  # float32 mono 16 kHz
    t_start: float  # monotonic time of the first sample
    t_end: float  # monotonic time of the last kept sample
    t_detected: float  # monotonic time the end of speech was detected
    forced: bool = False  # cut at max length while speech continued

    @property
    def duration(self) -> float:
        return len(self.pcm) / TARGET_RATE


class Endpointer:
    """Not thread-safe: feed one source from one thread."""

    def __init__(self, source: str, vad: Callable[[np.ndarray], float],
                 config: EndpointConfig | None = None) -> None:
        self.source = source
        self.config = config or EndpointConfig()
        self._vad = vad
        c = self.config
        self._preroll = deque(maxlen=round(c.preroll_ms / 1000 / FRAME_S) + c.start_frames)
        self._end_frames = max(1, round(c.end_silence_ms / 1000 / FRAME_S))
        self._tail_frames = round(c.tail_ms / 1000 / FRAME_S)
        self._min_frames = round(c.min_speech_ms / 1000 / FRAME_S)
        self._max_frames = round(c.max_utterance_s / FRAME_S)
        self._cut_window = max(1, round(c.cut_window_s / FRAME_S))
        self._pending = np.zeros(0, dtype=np.float32)
        self._reset_state()

    # --- public ---------------------------------------------------------------------------
    @property
    def in_speech(self) -> bool:
        return self._in_speech

    @property
    def speech_start(self) -> float | None:
        """Start time of the speech being heard now (None when idle). Safe to read from
        another thread: a single attribute, replaced, never mutated."""
        return self._speech_start

    def feed(self, pcm: np.ndarray, t_arrival: float) -> list[Utterance]:
        """Process audio whose last sample arrived at monotonic time t_arrival."""
        buf = np.concatenate([self._pending, pcm]) if self._pending.size else pcm
        n_frames = len(buf) // FRAME
        out: list[Utterance] = []
        for i in range(n_frames):
            frame = buf[i * FRAME:(i + 1) * FRAME]
            t_end = t_arrival - (len(buf) - (i + 1) * FRAME) / TARGET_RATE
            utt = self._frame(frame, self._vad(frame), t_end)
            if utt is not None:
                out.append(utt)
        self._pending = buf[n_frames * FRAME:].copy()
        return out

    def flush(self, t_now: float) -> Utterance | None:
        """End the current utterance now (stream gap, pause); returns it if long enough."""
        utt = None
        if self._in_speech:
            utt = self._finish(t_now, trailing=self._silence)
        self.reset()
        return utt

    def reset(self) -> None:
        self._pending = np.zeros(0, dtype=np.float32)
        self._reset_state()
        reset = getattr(self._vad, "reset", None)
        if reset is not None:
            reset()

    # --- internals ------------------------------------------------------------------------
    def _reset_state(self) -> None:
        self._preroll.clear()
        self._in_speech = False
        self._speech_start: float | None = None
        self._hot = 0  # consecutive frames above start_threshold while idle
        self._silence = 0  # trailing silent frames while in speech
        self._lead = 0  # pre-roll frames at the start of the utterance
        self._frames: list[np.ndarray] = []
        self._probs: list[float] = []
        self._times: list[float] = []  # end time of each frame

    def _frame(self, frame: np.ndarray, p: float, t_end: float) -> Utterance | None:
        c = self.config
        if not self._in_speech:
            self._preroll.append((frame, p, t_end))
            self._hot = self._hot + 1 if p >= c.start_threshold else 0
            if self._hot >= c.start_frames:
                self._in_speech = True
                self._silence = 0
                self._lead = len(self._preroll) - c.start_frames
                for f, pp, tt in self._preroll:
                    self._append(f, pp, tt)
                self._preroll.clear()
                self._speech_start = self._times[0] - FRAME_S
            return None

        self._append(frame, p, t_end)
        if p >= c.start_threshold:
            self._silence = 0
        elif p < c.end_threshold or self._silence:
            self._silence += 1
        if self._silence >= self._end_frames:
            utt = self._finish(t_end, trailing=self._silence)
            self._reset_state()
            return utt
        if len(self._frames) >= self._max_frames:
            return self._forced_cut(t_end)
        return None

    def _append(self, frame: np.ndarray, p: float, t_end: float) -> None:
        self._frames.append(frame)
        self._probs.append(p)
        self._times.append(t_end)

    def _finish(self, t_detected: float, trailing: int) -> Utterance | None:
        speech = len(self._frames) - self._lead - trailing
        if speech < self._min_frames:
            return None
        keep = len(self._frames) - trailing + min(trailing, self._tail_frames)
        return self._make(keep, t_detected, forced=False)

    def _forced_cut(self, t_detected: float) -> Utterance:
        n = len(self._frames)
        window = self._probs[n - self._cut_window:]
        cut = n - self._cut_window + int(np.argmin(window)) + 1  # cut after the quietest frame
        utt = self._make(cut, t_detected, forced=True)
        self._frames = self._frames[cut:]
        self._probs = self._probs[cut:]
        self._times = self._times[cut:]
        self._lead = 0
        self._silence = 0
        self._speech_start = self._times[0] - FRAME_S if self._times else None
        for pp in reversed(self._probs):  # trailing silence inside the remainder
            if pp >= self.config.start_threshold:
                break
            self._silence += 1
        return utt

    def _make(self, n: int, t_detected: float, forced: bool) -> Utterance:
        pcm = np.concatenate(self._frames[:n])
        return Utterance(self.source, pcm, self._times[0] - FRAME_S, self._times[n - 1],
                         t_detected, forced)
