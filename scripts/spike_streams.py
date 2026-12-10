"""Phase-0 spike: stream stability and loopback keep-alive behaviour.

    python scripts/spike_streams.py --seconds 5 [--keepalive]
    python scripts/spike_streams.py --seconds 600 --keepalive     # 10-minute stability run

--keepalive opens a zero-filled output stream on the loopback's render device so WASAPI
keeps delivering loopback packets during silence.

Reports per stream: callbacks, audio seconds received vs wall time, max gap between
callbacks, overflow count, and whether the stream was still active at the end.
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pyaudiowpatch as pyaudio


class Stat:
    def __init__(self, name: str) -> None:
        self.name = name
        self.callbacks = 0
        self.frames = 0
        self.overflow = 0
        self.last = None
        self.max_gap = 0.0
        self.peak = 0.0
        self.rate = 1

    def cb(self, in_data, frame_count, time_info, status):
        now = time.perf_counter()
        if self.last is not None:
            self.max_gap = max(self.max_gap, now - self.last)
        self.last = now
        self.callbacks += 1
        self.frames += frame_count
        if status & pyaudio.paInputOverflow:
            self.overflow += 1
        x = np.frombuffer(in_data, dtype=np.float32)
        if x.size:
            self.peak = max(self.peak, float(np.abs(x).max()))
        return None, pyaudio.paContinue

    def report(self, wall: float, active: bool) -> str:
        return (
            f"{self.name:9s} callbacks={self.callbacks:6d} audio={self.frames / self.rate:7.1f}s "
            f"of {wall:6.1f}s  max_gap={self.max_gap * 1000:7.1f}ms  overflows={self.overflow} "
            f"peak={self.peak:.4f} active_at_end={active}"
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=5)
    ap.add_argument("--keepalive", action="store_true")
    ap.add_argument("--report-every", type=float, default=60)
    args = ap.parse_args()

    p = pyaudio.PyAudio()
    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    mic = p.get_device_info_by_index(wasapi["defaultInputDevice"])
    loop = p.get_default_wasapi_loopback()
    out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    print(f"mic={mic['name']!r} loop={loop['name']!r} keepalive={args.keepalive}")

    stats = {"mic": Stat("mic"), "loopback": Stat("loopback")}
    streams = {}
    for key, dev in (("mic", mic), ("loopback", loop)):
        rate, ch = int(dev["defaultSampleRate"]), int(dev["maxInputChannels"])
        stats[key].rate = rate
        streams[key] = p.open(
            format=pyaudio.paFloat32,
            channels=ch,
            rate=rate,
            input=True,
            input_device_index=dev["index"],
            frames_per_buffer=int(rate * 0.02),
            stream_callback=stats[key].cb,
        )

    keep = None
    if args.keepalive:
        orate, och = int(out["defaultSampleRate"]), int(out["maxOutputChannels"])
        zeros = bytes(4 * och * int(orate * 0.02))

        def silence(in_data, frame_count, time_info, status):
            return zeros[: 4 * och * frame_count].ljust(
                4 * och * frame_count, b"\0"
            ), pyaudio.paContinue

        keep = p.open(
            format=pyaudio.paFloat32,
            channels=och,
            rate=orate,
            output=True,
            output_device_index=out["index"],
            frames_per_buffer=int(orate * 0.02),
            stream_callback=silence,
        )

    t0 = time.perf_counter()
    next_report = t0 + args.report_every
    try:
        while (now := time.perf_counter()) - t0 < args.seconds:
            time.sleep(0.25)
            if now >= next_report:
                next_report += args.report_every
                for k, s in stats.items():
                    print("  ", s.report(now - t0, streams[k].is_active()), flush=True)
    finally:
        wall = time.perf_counter() - t0
        print("FINAL")
        for k, s in stats.items():
            print("  ", s.report(wall, streams[k].is_active()), flush=True)
        for s in [*streams.values(), keep]:
            if s is not None:
                s.stop_stream()
                s.close()
        p.terminate()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
