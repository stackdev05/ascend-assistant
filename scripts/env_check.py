"""Environment / hardware / model sanity check for Interview Assistant.

Usage:
    .venv\\Scripts\\python scripts\\env_check.py [--seconds 3] [--tone] [--skip-model]

--tone   plays a quiet 440 Hz tone on the default speakers while recording, to verify
         loopback capture actually receives audio (you will hear it briefly).

Exit code 0 = all required checks passed.
"""

from __future__ import annotations

import argparse
import difflib
import importlib.metadata as md
import math
import os
import platform
import sys
import threading
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests" / "fixtures" / "question_en.wav"
FIXTURE_TEXT = (
    "Can you tell me about a time when you had to solve a difficult technical problem "
    "under a tight deadline? What was your approach, and what did you learn from it?"
)
MODELS_DIR = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "InterviewAssistant" / "models"
)
PACKAGES = [
    "PySide6-Essentials",
    "PyAudioWPatch",
    "faster-whisper",
    "ctranslate2",
    "onnxruntime",
    "soxr",
    "numpy",
    "openai",
    "keyring",
]


@dataclass
class Report:
    rows: list[tuple[str, str, str]] = field(default_factory=list)  # (status, name, detail)

    def add(self, ok: bool | None, name: str, detail: str = "") -> None:
        status = {True: "PASS", False: "FAIL", None: "INFO"}[ok]
        self.rows.append((status, name, detail))
        print(f"[{status}] {name}: {detail}", flush=True)

    @property
    def failed(self) -> bool:
        return any(r[0] == "FAIL" for r in self.rows)


def check_environment(rep: Report) -> None:
    rep.add(
        sys.version_info[:2] == (3, 12),
        "Python",
        f"{platform.python_version()} ({platform.architecture()[0]}) at {sys.executable}",
    )
    rep.add(None, "CPU", f"{platform.processor()} | logical cores: {os.cpu_count()}")
    missing = []
    for pkg in PACKAGES:
        try:
            rep.add(None, f"pkg {pkg}", md.version(pkg))
        except md.PackageNotFoundError:
            missing.append(pkg)
    rep.add(
        not missing, "Packages installed", "all present" if not missing else f"missing: {missing}"
    )


def check_audio(rep: Report, seconds: float, tone: bool) -> None:
    import pyaudiowpatch as pyaudio

    p = pyaudio.PyAudio()
    try:
        try:
            wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
        except OSError:
            rep.add(False, "WASAPI host API", "not available")
            return
        rep.add(True, "WASAPI host API", wasapi["name"])

        inputs, loopbacks = [], []
        for i in range(p.get_device_count()):
            d = p.get_device_info_by_index(i)
            if d["hostApi"] != wasapi["index"] or d["maxInputChannels"] <= 0:
                continue
            (loopbacks if d.get("isLoopbackDevice") else inputs).append(d)
        for d in inputs:
            rep.add(
                None,
                "  mic device",
                f"#{d['index']} {d['name']} "
                f"({int(d['defaultSampleRate'])} Hz, {d['maxInputChannels']} ch)",
            )
        for d in loopbacks:
            rep.add(
                None,
                "  loopback device",
                f"#{d['index']} {d['name']} "
                f"({int(d['defaultSampleRate'])} Hz, {d['maxInputChannels']} ch)",
            )
        rep.add(bool(inputs), "Microphone devices found", str(len(inputs)))
        rep.add(bool(loopbacks), "Loopback devices found", str(len(loopbacks)))
        if not inputs or not loopbacks:
            return

        mic = p.get_device_info_by_index(wasapi["defaultInputDevice"])
        try:
            loop = p.get_default_wasapi_loopback()
        except (OSError, LookupError) as e:
            rep.add(False, "Default loopback", repr(e))
            return
        rep.add(None, "Default mic", mic["name"])
        rep.add(None, "Default loopback", loop["name"])

        stats = {"mic": _Capture(), "loop": _Capture()}
        streams = []
        for key, dev in (("mic", mic), ("loop", loop)):
            ch = int(dev["maxInputChannels"])
            rate = int(dev["defaultSampleRate"])
            cap = stats[key]
            cap.rate, cap.channels = rate, ch
            streams.append(
                p.open(
                    format=pyaudio.paFloat32,
                    channels=ch,
                    rate=rate,
                    input=True,
                    input_device_index=dev["index"],
                    frames_per_buffer=int(rate * 0.02),
                    stream_callback=cap.callback,
                )
            )

        tone_thread = None
        if tone:
            tone_thread = threading.Thread(target=_play_tone, args=(p, seconds * 0.6), daemon=True)
        print(
            f"\nRecording {seconds:.0f}s from mic + loopback"
            f"{' (playing test tone)' if tone else ' (speak into the mic now)'}...",
            flush=True,
        )
        for s in streams:
            s.start_stream()
        if tone_thread:
            time.sleep(0.3)
            tone_thread.start()
        time.sleep(seconds)
        for s in streams:
            s.stop_stream()
            s.close()

        m, lb = stats["mic"], stats["loop"]
        rep.add(
            m.callbacks > 0,
            "Mic stream delivers frames",
            f"{m.callbacks} callbacks, {m.frames / max(m.rate, 1):.2f}s audio, "
            f"RMS {m.rms_dbfs():.1f} dBFS, peak {m.peak:.3f}",
        )
        # A live mic has a noise floor around -60..-90 dBFS; below -100 dBFS is effectively
        # digital silence (privacy block, nothing plugged into the jack, or hardware mute).
        mic_db = m.rms_dbfs()
        rep.add(
            mic_db > -100.0,
            "Mic delivers real signal (RMS > -100 dBFS)",
            f"{mic_db:.1f} dBFS"
            if mic_db > -100.0
            else f"{mic_db:.1f} dBFS = digital silence: check that a mic is plugged in / unmuted "
            "and Settings > Privacy & security > Microphone > 'Let desktop apps access'",
        )
        rep.add(
            None,
            "Loopback frames during capture",
            f"{lb.callbacks} callbacks, {lb.frames / max(lb.rate, 1):.2f}s audio of "
            f"{seconds:.1f}s, RMS {lb.rms_dbfs():.1f} dBFS "
            "(few/no frames while nothing plays = event-driven loopback, see plan section 9)",
        )
        if tone:
            rep.add(lb.peak > 0.001, "Loopback captures system audio", f"peak {lb.peak:.4f}")
        rep.add(
            not (m.overflow or lb.overflow),
            "No input overflows",
            f"mic {m.overflow}, loopback {lb.overflow}",
        )
    finally:
        p.terminate()


class _Capture:
    def __init__(self) -> None:
        self.callbacks = 0
        self.frames = 0
        self.sumsq = 0.0
        self.samples = 0
        self.peak = 0.0
        self.overflow = 0
        self.rate = 0
        self.channels = 1

    def callback(self, in_data, frame_count, time_info, status):
        import pyaudiowpatch as pyaudio

        self.callbacks += 1
        self.frames += frame_count
        if status & pyaudio.paInputOverflow:
            self.overflow += 1
        x = np.frombuffer(in_data, dtype=np.float32)
        if x.size:
            self.sumsq += float(np.dot(x, x))
            self.samples += x.size
            self.peak = max(self.peak, float(np.max(np.abs(x))))
        return None, pyaudio.paContinue

    def rms_dbfs(self) -> float:
        if not self.samples or self.sumsq <= 0:
            return -math.inf
        return 20 * math.log10(math.sqrt(self.sumsq / self.samples))


def _play_tone(p, seconds: float) -> None:
    import pyaudiowpatch as pyaudio

    wasapi = p.get_host_api_info_by_type(pyaudio.paWASAPI)
    out = p.get_device_info_by_index(wasapi["defaultOutputDevice"])
    rate, ch = int(out["defaultSampleRate"]), int(out["maxOutputChannels"])
    t = np.arange(int(rate * seconds)) / rate
    sig = (0.05 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    data = np.repeat(sig[:, None], ch, axis=1).tobytes()
    s = p.open(
        format=pyaudio.paFloat32,
        channels=ch,
        rate=rate,
        output=True,
        output_device_index=out["index"],
    )
    s.write(data)
    s.stop_stream()
    s.close()


def check_model(rep: Report) -> None:
    from faster_whisper import WhisperModel

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    threads = min(4, max(1, (os.cpu_count() or 2) // 2 - 1))
    print(
        f"\nLoading small.en int8 (downloads ~480 MB on first run) into {MODELS_DIR} ...",
        flush=True,
    )
    t0 = time.perf_counter()
    try:
        model = WhisperModel(
            "small.en",
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            download_root=str(MODELS_DIR),
        )
    except Exception as e:  # noqa: BLE001 - report any failure
        rep.add(False, "Whisper model load", repr(e))
        return
    rep.add(True, "Whisper model load", f"{time.perf_counter() - t0:.1f}s, cpu_threads={threads}")

    audio = _read_wav_16k_mono(FIXTURE)
    dur = len(audio) / 16000
    opts = dict(
        language="en",
        beam_size=1,
        vad_filter=False,
        condition_on_previous_text=False,
        without_timestamps=True,
    )

    t0 = time.perf_counter()
    list(model.transcribe(np.zeros(16000, dtype=np.float32), **opts)[0])  # warm-up
    rep.add(True, "Warm-up inference", f"{time.perf_counter() - t0:.2f}s")

    t0 = time.perf_counter()
    segments, _ = model.transcribe(audio, **opts)
    text = " ".join(s.text.strip() for s in segments)
    elapsed = time.perf_counter() - t0
    rtf = elapsed / dur
    rep.add(
        rtf < 0.25,
        "Real-time factor (gate < 0.25)",
        f"{rtf:.3f} ({elapsed:.2f}s for {dur:.1f}s audio)",
    )
    sim = difflib.SequenceMatcher(None, _norm(text), _norm(FIXTURE_TEXT)).ratio()
    rep.add(sim > 0.9, "Transcription accuracy (similarity > 0.9)", f"{sim:.3f}: {text!r}")


def _read_wav_16k_mono(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as w:
        assert w.getframerate() == 16000 and w.getnchannels() == 1 and w.getsampwidth() == 2
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def _norm(s: str) -> str:
    return " ".join("".join(c for c in s.lower() if c.isalnum() or c == " ").split())


def check_deepseek(rep: Report) -> None:
    key = os.environ.get("DEEPSEEK_API_KEY")
    if not key:
        rep.add(None, "DeepSeek API", "skipped (DEEPSEEK_API_KEY not set)")
        return
    from openai import OpenAI

    try:
        client = OpenAI(api_key=key, base_url="https://api.deepseek.com", timeout=15)
        models = [m.id for m in client.models.list()]
        rep.add(True, "DeepSeek API /models", ", ".join(models))
    except Exception as e:  # noqa: BLE001
        rep.add(False, "DeepSeek API /models", repr(e))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--seconds", type=float, default=3.0)
    ap.add_argument("--tone", action="store_true", help="play a quiet test tone to verify loopback")
    ap.add_argument("--skip-model", action="store_true")
    args = ap.parse_args()

    rep = Report()
    print("== Environment ==")
    check_environment(rep)
    print("\n== Audio ==")
    try:
        check_audio(rep, args.seconds, args.tone)
    except Exception as e:  # noqa: BLE001
        rep.add(False, "Audio check crashed", repr(e))
    if not args.skip_model:
        print("\n== Whisper ==")
        check_model(rep)
    print("\n== DeepSeek ==")
    check_deepseek(rep)

    fails = [r for r in rep.rows if r[0] == "FAIL"]
    print(f"\n{'ALL REQUIRED CHECKS PASSED' if not fails else f'{len(fails)} CHECK(S) FAILED'}")
    for _, name, detail in fails:
        print(f"  - {name}: {detail}")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
