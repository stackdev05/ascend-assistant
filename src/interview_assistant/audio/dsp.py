"""Small DSP helpers: downmix, streaming resample to 16 kHz, RMS level."""

from __future__ import annotations

import math

import numpy as np
import soxr

TARGET_RATE = 16_000
SILENCE_DB = -120.0


def to_mono(interleaved: np.ndarray, channels: int) -> np.ndarray:
    """Interleaved float32 frames -> mono float32 (channel average)."""
    if channels <= 1:
        return interleaved.astype(np.float32, copy=False)
    usable = interleaved.size - interleaved.size % channels
    return interleaved[:usable].reshape(-1, channels).mean(axis=1, dtype=np.float32)


class Resampler:
    """Stateful streaming resampler (keeps filter state across chunks, no clicks)."""

    def __init__(self, in_rate: int, out_rate: int = TARGET_RATE) -> None:
        self.in_rate, self.out_rate = in_rate, out_rate
        self._stream = (None if in_rate == out_rate else
                        soxr.ResampleStream(in_rate, out_rate, 1, dtype="float32",
                                            quality="HQ"))

    def process(self, mono: np.ndarray) -> np.ndarray:
        if self._stream is None:
            return mono
        return self._stream.resample_chunk(mono)


def peak_dbfs(x: np.ndarray) -> float:
    """Peak sample level in dBFS (what level meters show: speech peaks -25..-3 dBFS)."""
    if x.size == 0:
        return SILENCE_DB
    peak = float(np.max(np.abs(x)))
    return SILENCE_DB if peak <= 1e-6 else max(SILENCE_DB, 20.0 * math.log10(peak))


def rms_dbfs(x: np.ndarray) -> float:
    if x.size == 0:
        return SILENCE_DB
    ms = float(np.dot(x, x)) / x.size
    return SILENCE_DB if ms <= 1e-12 else max(SILENCE_DB, 10.0 * math.log10(ms))
