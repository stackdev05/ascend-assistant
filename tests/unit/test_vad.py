import wave
from pathlib import Path

import numpy as np
import pytest

from interview_assistant.audio.vad import FRAME, FRAME_S, EndpointConfig, Endpointer, SileroVad

FIXTURE = Path(__file__).parents[1] / "fixtures" / "question_en.wav"


def prob_vad(frame: np.ndarray) -> float:
    """Fake VAD: each test frame is filled with its own speech probability."""
    return float(frame[0])


def frames(*spec: tuple[float, int]) -> np.ndarray:
    """frames((0.0, 10), (0.9, 20)) -> 10 silent frames then 20 speech frames."""
    return np.concatenate([np.full(FRAME * n, p, dtype=np.float32) for p, n in spec])


def run(ep: Endpointer, pcm: np.ndarray, chunk: int = 320, t0: float = 100.0):
    """Feed in 20 ms chunks like the capture thread does, with matching timestamps."""
    out = []
    for i in range(0, len(pcm), chunk):
        part = pcm[i:i + chunk]
        out += ep.feed(part, t0 + (i + len(part)) / 16000)
    return out


def test_speech_segment_with_preroll_and_trimmed_tail():
    ep = Endpointer("loopback", prob_vad)
    pcm = frames((0.0, 30), (0.9, 40), (0.0, 30))
    [u] = run(ep, pcm)
    assert u.source == "loopback" and not u.forced
    n = len(u.pcm) // FRAME
    # 9 pre-roll frames (300 ms) + 40 speech + 6 tail frames (200 ms)
    assert n == 9 + 40 + 6
    assert u.pcm[: 9 * FRAME].max() == 0.0 and u.pcm[9 * FRAME] == pytest.approx(0.9)
    # timestamps: speech audio starts at frame 21 (t0 + 21 frames)
    assert u.t_start == pytest.approx(100.0 + 21 * FRAME_S, abs=1e-6)
    assert u.t_end == pytest.approx(100.0 + 76 * FRAME_S, abs=1e-6)
    assert u.t_detected > u.t_end
    assert not ep.in_speech


def test_needs_two_consecutive_frames_to_start():
    ep = Endpointer("mic", prob_vad)
    pcm = frames((0.0, 5), *[(0.9, 1), (0.0, 1)] * 10, (0.0, 30))
    assert run(ep, pcm) == []


def test_short_click_is_dropped():
    ep = Endpointer("mic", prob_vad, EndpointConfig(min_speech_ms=300))
    assert run(ep, frames((0.0, 10), (0.9, 5), (0.0, 30))) == []  # 160 ms
    [u] = run(ep, frames((0.0, 10), (0.9, 12), (0.0, 30)))  # 384 ms
    assert u.duration > 0.38


def test_short_pause_keeps_one_utterance():
    ep = Endpointer("mic", prob_vad, EndpointConfig(end_silence_ms=600))
    # 400 ms pause (12 frames) inside speech: below the 600 ms endpoint
    out = run(ep, frames((0.0, 10), (0.9, 30), (0.1, 12), (0.9, 30), (0.0, 30)))
    assert len(out) == 1


def test_hysteresis_middle_probabilities_count_as_speech():
    ep = Endpointer("mic", prob_vad, EndpointConfig(end_silence_ms=320))
    # 0.4 is between end (0.35) and start (0.5) thresholds: speech continues
    out = run(ep, frames((0.0, 10), (0.9, 10), (0.4, 40), (0.9, 10), (0.0, 20)))
    assert len(out) == 1
    assert len(out[0].pcm) // FRAME >= 60


def test_forced_cut_at_quietest_frame_then_continues():
    cfg = EndpointConfig(max_utterance_s=4.0, cut_window_s=1.0)
    ep = Endpointer("loopback", prob_vad, cfg)
    max_frames = round(4.0 / FRAME_S)  # 125
    # a dip to 0.45 (still speech) 10 frames before the limit
    speech = frames((0.9, max_frames - 10 - 9), (0.45, 1), (0.9, 60))
    out = run(ep, np.concatenate([frames((0.0, 9)), speech, frames((0.0, 30))]))
    assert len(out) == 2
    first, second = out
    assert first.forced and not second.forced
    assert first.pcm[-FRAME] == pytest.approx(0.45)  # cut right after the dip
    total = len(first.pcm) + len(second.pcm)
    assert total >= len(speech)  # nothing lost across the cut
    assert first.t_end <= second.t_start + 1e-6


def test_flush_returns_partial_speech_and_resets():
    ep = Endpointer("mic", prob_vad)
    run(ep, frames((0.0, 10), (0.9, 20)))
    assert ep.in_speech
    u = ep.flush(200.0)
    assert u is not None and u.t_detected == 200.0
    assert not ep.in_speech
    assert ep.flush(201.0) is None


def test_odd_chunk_sizes_give_same_result():
    pcm = frames((0.0, 20), (0.9, 30), (0.0, 30))
    a = run(Endpointer("mic", prob_vad), pcm, chunk=320)
    b = run(Endpointer("mic", prob_vad), pcm, chunk=1001)
    assert len(a) == len(b) == 1
    assert np.array_equal(a[0].pcm, b[0].pcm)


def _fixture() -> np.ndarray:
    with wave.open(str(FIXTURE), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def test_silero_finds_the_two_sentences_of_the_fixture():
    speech = _fixture()
    pad = np.zeros(16000, dtype=np.float32)
    ep = Endpointer("loopback", SileroVad())
    out = run(ep, np.concatenate([pad, speech, pad]))
    assert len(out) == 2  # the question has two sentences with a ~0.9 s pause between
    assert 4.0 < out[0].duration < 7.5 and 2.0 < out[1].duration < 5.0


def test_silero_ignores_silence_and_noise():
    rng = np.random.default_rng(0)
    ep = Endpointer("mic", SileroVad())
    noise = rng.normal(0, 0.01, 16000 * 5).astype(np.float32)
    assert run(ep, np.concatenate([np.zeros(16000 * 3, dtype=np.float32), noise])) == []


def test_speech_start_is_exposed_while_speaking():
    ep = Endpointer("loopback", prob_vad)
    assert ep.speech_start is None
    run(ep, frames((0.0, 30), (0.9, 20)))
    assert ep.in_speech
    assert ep.speech_start == pytest.approx(100.0 + 21 * FRAME_S, abs=1e-6)  # incl. pre-roll
    run(ep, frames((0.0, 30)), t0=100.0 + 50 * FRAME_S)
    assert not ep.in_speech and ep.speech_start is None


def test_speech_start_moves_after_a_forced_cut():
    ep = Endpointer("loopback", prob_vad, EndpointConfig(max_utterance_s=4.0))
    [u] = run(ep, frames((0.0, 10), (0.9, 140)))
    assert u.forced and ep.in_speech
    assert ep.speech_start == pytest.approx(u.t_end, abs=1e-6)
