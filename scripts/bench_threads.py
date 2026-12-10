"""Phase-0 spike: Whisper small.en int8 real-time factor vs cpu_threads.

python scripts/bench_threads.py [--threads 4 6 8] [--repeats 3]
"""

from __future__ import annotations

import argparse
import os
import statistics
import time
import wave
from pathlib import Path

import numpy as np
from faster_whisper import WhisperModel

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = (
    Path(os.environ.get("LOCALAPPDATA", str(Path.home()))) / "InterviewAssistant" / "models"
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, nargs="+", default=[4, 6, 8])
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--model", default="small.en")
    args = ap.parse_args()

    with wave.open(str(ROOT / "tests" / "fixtures" / "question_en.wav"), "rb") as w:
        audio = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
    clips = {"full ~10s": audio, "first ~5s": audio[: 16000 * 5]}
    opts = dict(
        language="en",
        beam_size=1,
        vad_filter=False,
        condition_on_previous_text=False,
        without_timestamps=True,
    )

    for n in args.threads:
        model = WhisperModel(
            args.model,
            device="cpu",
            compute_type="int8",
            cpu_threads=n,
            download_root=str(MODELS_DIR),
        )
        list(model.transcribe(np.zeros(16000, np.float32), **opts)[0])  # warm-up
        for label, clip in clips.items():
            times = []
            for _ in range(args.repeats):
                t0 = time.perf_counter()
                list(model.transcribe(clip, **opts)[0])
                times.append(time.perf_counter() - t0)
            med = statistics.median(times)
            text = " ".join(s.text.strip() for s in model.transcribe(clip, **opts)[0])
            rtf = med / (len(clip) / 16000)
            print(
                f"{args.model} threads={n}  {label:10s} median={med:.2f}s  RTF={rtf:.3f}  {text!r}",
                flush=True,
            )
        del model
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
