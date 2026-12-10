"""Real Silero VAD + real Whisper on the fixture WAV (no audio hardware needed).

Uses the models already downloaded to %LOCALAPPDATA%\\InterviewAssistant\\models; skipped
when they are not there (CI, fresh machine). Run scripts/env_check.py once to download.
"""

import difflib
import os
import time
import wave
from pathlib import Path

import numpy as np
import pytest

from interview_assistant.asr.filters import normalize
from interview_assistant.asr.model_manager import ModelState
from interview_assistant.asr.service import TranscriptionService
from interview_assistant.config.settings import AsrSettings

# Captured at import time: the autouse fixture later points LOCALAPPDATA at a temp folder.
REAL_MODELS = Path(os.environ.get("LOCALAPPDATA", "")) / "InterviewAssistant" / "models"
FIXTURE = Path(__file__).parents[1] / "fixtures" / "question_en.wav"
FIXTURE_TEXT = (
    "Can you tell me about a time when you had to solve a difficult technical problem "
    "under a tight deadline? What was your approach, and what did you learn from it?"
)


def _cached(name: str) -> bool:
    return (REAL_MODELS / f"models--Systran--faster-whisper-{name}" / "snapshots").exists()


def _fixture() -> np.ndarray:
    with wave.open(str(FIXTURE), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


@pytest.mark.parametrize("model", ["base.en", "small.en"])
def test_fixture_is_transcribed_accurately(qtbot, model):
    if not _cached(model):
        pytest.skip(f"{model} not downloaded")
    service = TranscriptionService(AsrSettings(model=model), REAL_MODELS)
    got = []
    service.transcript.connect(got.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=60000)
        silence = np.zeros(16000, dtype=np.float32)
        audio = np.concatenate([silence, _fixture(), silence])
        t0 = time.monotonic()
        for i in range(0, len(audio), 320):  # real-time pacing is not needed; timestamps are
            part = audio[i:i + 320]
            service.consume("loopback", part, t0 + (i + len(part)) / 16000)
        qtbot.waitUntil(lambda: len(got) == 2, timeout=30000)
    finally:
        service.stop()
    text = " ".join(t.text for t in got)
    similarity = difflib.SequenceMatcher(None, normalize(text), normalize(FIXTURE_TEXT)).ratio()
    assert similarity > 0.9, text
    assert all(t.source == "loopback" for t in got)
    assert max(t.asr_s for t in got) < 5.0
