import threading
import time
import wave
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest

from interview_assistant.asr import filters, model_manager
from interview_assistant.asr.model_manager import ModelManager, ModelState
from interview_assistant.asr.service import TranscriptionService
from interview_assistant.asr.transcriber import Transcriber, Transcript
from interview_assistant.audio.vad import Utterance
from interview_assistant.config.settings import AsrSettings
from tests.fakes import FakeModel, FakeSeg, ready_manager

FIXTURE = Path(__file__).parents[1] / "fixtures" / "question_en.wav"


def utt(source="mic", seconds=1.0, t=100.0) -> Utterance:
    pcm = np.zeros(int(16000 * seconds), dtype=np.float32)
    return Utterance(source, pcm, t - seconds, t, t + 0.6)


def wait_for(cond, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    raise AssertionError("condition not met in time")


# --- filters -----------------------------------------------------------------------------------
@pytest.mark.parametrize("text,dur,expected", [
    ("Thank you.", 1.0, True),
    ("Thanks for watching!", 1.5, True),
    ("...", 3.0, True),
    ("Thank you.", 3.0, False),  # long clip: probably real
    ("Thank you for having me today.", 1.5, False),
    ("Tell me about yourself.", 1.0, False),
])
def test_hallucination_filter(text, dur, expected):
    assert filters.is_hallucination(text, dur) is expected


def test_clean_text_removes_annotations():
    assert filters.clean_text(" [Music]  Hello (laughs) there ♪♪ ") == "Hello there"
    assert filters.clean_text("[BLANK_AUDIO]") == ""


def test_repetition_loop():
    assert filters.is_repetition_loop("I'm sorry. " * 8)
    assert not filters.is_repetition_loop(
        "I led the migration of our billing service to Kubernetes and cut costs by a third.")


def test_low_confidence():
    assert filters.is_low_confidence(0.9, -1.5)
    assert not filters.is_low_confidence(0.9, -0.3)
    assert not filters.is_low_confidence(0.1, -1.5)


def test_duplicate_filter_window():
    d = filters.DuplicateFilter(window_s=5)
    assert not d.is_duplicate("mic", "Yes, exactly.", 10)
    assert d.is_duplicate("mic", "yes exactly", 12)
    assert not d.is_duplicate("loopback", "Yes, exactly.", 12)  # other source
    assert not d.is_duplicate("mic", "Yes, exactly.", 30)  # outside the window


# --- transcriber -------------------------------------------------------------------------------
def test_transcriber_waits_for_model_then_transcribes_in_order():
    results = []
    model = {"m": None}
    w = Transcriber(lambda: model["m"], results.append)
    w.start()
    try:
        w.submit(utt("loopback", t=100))
        w.submit(utt("mic", t=101))
        time.sleep(0.2)
        assert results == [] and w.backlog == 2 and w.alive()
        fake = FakeModel(["Tell me about yourself.", "Sure."])
        model["m"] = fake
        wait_for(lambda: len(results) == 2)
        assert [(r.source, r.text) for r in results] == [
            ("loopback", "Tell me about yourself."), ("mic", "Sure.")]
        kw = fake.calls[0][1]
        assert kw["language"] == "en" and kw["vad_filter"] is False
        assert kw["condition_on_previous_text"] is False and kw["beam_size"] == 1
        assert results[0].started_at < results[1].started_at
    finally:
        w.stop()
    assert not w.alive()


def test_transcriber_filters_noise_low_confidence_and_duplicates():
    results = []
    fake = FakeModel([
        "Thank you.",  # hallucination on a short clip
        [FakeSeg("Hello there", no_speech_prob=0.9, avg_logprob=-1.4)],  # low confidence
        [FakeSeg("We shipped it"), FakeSeg(" on time.")],
        "We shipped it on time.",  # duplicate within 5 s
    ])
    w = Transcriber(lambda: fake, results.append)
    w.start()
    try:
        for i in range(4):  # one at a time: a backlog of 4 would be merged
            w.submit(utt("mic", t=100 + i))
            wait_for(lambda n=i + 1: len(fake.calls) == n and w.backlog == 0)
        time.sleep(0.05)
        assert [r.text for r in results] == ["We shipped it on time."]
    finally:
        w.stop()


def test_transcriber_merges_backlog_per_source():
    results = []
    gate = threading.Event()
    fake = FakeModel()
    w = Transcriber(lambda: fake if gate.is_set() else None, results.append)
    w.start()
    try:
        for src, t in (("loopback", 1), ("loopback", 2), ("loopback", 3), ("mic", 4),
                       ("mic", 5), ("loopback", 6)):
            w.submit(utt(src, seconds=1.0, t=t))
        gate.set()
        wait_for(lambda: len(results) == 3)
        assert [r.source for r in results] == ["loopback", "mic", "loopback"]
        assert results[0].audio_s == pytest.approx(3.4, abs=0.01)  # 3 x 1 s + 2 gaps
    finally:
        w.stop()


def test_transcriber_backlog_cap_drops_oldest(monkeypatch):
    from interview_assistant.asr import transcriber as tr

    monkeypatch.setattr(tr, "MAX_BACKLOG", 3)
    w = Transcriber(lambda: None, lambda r: None)
    for i in range(5):
        w.submit(utt(t=i))
    assert w.backlog == 3 and w.dropped == 2


def test_transcriber_survives_model_exception():
    results = []

    class Boom(FakeModel):
        def transcribe(self, pcm, **kw):
            if not self.calls:
                self.calls.append(0)
                raise RuntimeError("bad input")
            return super().transcribe(pcm, **kw)

    fake = Boom(["after error"])
    w = Transcriber(lambda: fake, results.append)
    w.start()
    try:
        w.submit(utt(t=1))
        w.submit(utt(t=2))
        wait_for(lambda: results)
        assert results[0].text == "after error" and w.alive()
    finally:
        w.stop()


# --- model manager ------------------------------------------------------------------------------
class FakeHub:
    """Stands in for Hugging Face: a cache folder that is filled during 'download'."""

    def __init__(self, cached=(), size=400_000, fail_downloads=0) -> None:
        self.cached = set(cached)
        self.size = size
        self.fail_downloads = fail_downloads
        self.downloads = []

    def fetch(self, name, cache_dir, local_only):
        folder = Path(cache_dir) / f"models--Systran--faster-whisper-{name}"
        if name in self.cached:
            return str(folder)
        if local_only:
            raise FileNotFoundError(name)
        self.downloads.append(name)
        if self.fail_downloads:
            self.fail_downloads -= 1
            raise ConnectionError("Max retries exceeded (connection refused)")
        folder.mkdir(parents=True, exist_ok=True)
        with open(folder / "model.bin.incomplete", "wb") as f:
            for _ in range(10):
                f.write(bytes(self.size // 10))
                f.flush()
                time.sleep(0.05)
        (folder / "model.bin.incomplete").rename(folder / "model.bin")
        self.cached.add(name)
        return str(folder)


@pytest.fixture
def fast_manager(monkeypatch):
    monkeypatch.setattr(model_manager, "POLL_S", 0.02)
    monkeypatch.setattr(model_manager, "RETRY_S", 0.2)


def make_manager(tmp_path, hub, loads=None):
    loads = loads if loads is not None else []

    def loader(path, threads):
        loads.append((Path(path).name, threads))
        return FakeModel()

    return ModelManager(tmp_path / "models", fetch=hub.fetch, loader=loader,
                        size_probe=lambda name: hub.size)


def record(m: ModelManager) -> list:
    """Every status the manager publishes, captured on its own thread (no event loop needed)."""
    seen = []
    original = m._set

    def spy(status):
        seen.append(status)
        original(status)

    m._set = spy
    return seen


def test_manager_loads_cached_model_and_warms_up(tmp_path, fast_manager):
    loads = []
    hub = FakeHub(cached={"small.en"})
    m = make_manager(tmp_path, hub, loads)
    seen = record(m)
    m.load("small.en", 4)
    try:
        wait_for(lambda: m.status().state is ModelState.READY)
        assert m.model is not None and m.model_name == "small.en"
        assert len(m.model.calls) == 1  # warm-up inference
        assert loads == [("models--Systran--faster-whisper-small.en", 4)]
        assert hub.downloads == []
        assert [s.state for s in seen] == [ModelState.LOADING, ModelState.WARMING,
                                           ModelState.READY]
        m.load("small.en", 4)  # same request: no reload
        time.sleep(0.1)
        assert len(loads) == 1
    finally:
        m.stop()


def test_manager_downloads_with_progress(tmp_path, fast_manager):
    hub = FakeHub()
    m = make_manager(tmp_path, hub)
    seen = record(m)
    m.load("base.en", 2)
    try:
        wait_for(lambda: m.status().state is ModelState.READY)
        assert hub.downloads == ["base.en"]
        progress = [s.progress for s in seen if s.state is ModelState.DOWNLOADING]
        assert any(0.0 < p < 1.0 for p in progress), progress
        assert progress == sorted(progress)
    finally:
        m.stop()


def test_manager_failure_then_retry(tmp_path, fast_manager):
    hub = FakeHub(fail_downloads=1)
    m = make_manager(tmp_path, hub)
    states = record(m)
    m.load("small.en", 4)
    try:
        wait_for(lambda: m.status().state is ModelState.READY)
        failed = [s for s in states if s.state is ModelState.FAILED]
        assert failed and failed[0].error == "no internet connection for the model download"
        assert hub.downloads == ["small.en", "small.en"]
    finally:
        m.stop()


def test_manager_switch_keeps_old_model_until_new_ready(tmp_path, fast_manager):
    hub = FakeHub(cached={"small.en"})
    m = make_manager(tmp_path, hub)
    m.load("small.en", 4)
    try:
        wait_for(lambda: m.status().state is ModelState.READY)
        old = m.model
        m.load("base.en", 4)  # needs download (~0.5 s)
        wait_for(lambda: m.status().state is ModelState.DOWNLOADING)
        assert m.model is old  # still serving
        wait_for(lambda: m.status().state is ModelState.READY and m.model_name == "base.en")
        assert m.model is not old
    finally:
        m.stop()


# --- service end-to-end (real Silero VAD, fake Whisper) -------------------------------------------
def _fixture() -> np.ndarray:
    with wave.open(str(FIXTURE), "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def feed(service, source, pcm, t0=1000.0):
    for i in range(0, len(pcm), 320):
        part = pcm[i:i + 320]
        service.consume(source, part, t0 + (i + len(part)) / 16000)


def test_service_transcribes_speech_from_audio_frames(qtbot):
    fake = FakeModel(["warm-up", "Can you tell me about a time?", "What did you learn?"])
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager(fake))
    got = []
    service.transcript.connect(got.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        silence = np.zeros(16000, dtype=np.float32)
        feed(service, "loopback", np.concatenate([silence, _fixture(), silence]))
        qtbot.waitUntil(lambda: len(got) == 2, timeout=3000)
        assert [(t.source, t.text) for t in got] == [
            ("loopback", "Can you tell me about a time?"), ("loopback", "What did you learn?")]
        st = service.status()
        assert st.worker_alive and st.backlog == 0
    finally:
        service.stop()


def test_service_pause_drops_audio(qtbot):
    fake = FakeModel()
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager(fake))
    got = []
    service.transcript.connect(got.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        calls_after_warmup = len(fake.calls)
        service.set_paused(True)
        assert service.status().paused
        silence = np.zeros(16000, dtype=np.float32)
        feed(service, "mic", np.concatenate([silence, _fixture(), silence]))
        time.sleep(0.3)
        assert got == [] and len(fake.calls) == calls_after_warmup
        service.set_paused(False)
        feed(service, "mic", np.concatenate([silence, _fixture(), silence]), t0=2000.0)
        qtbot.waitUntil(lambda: len(got) == 2, timeout=3000)
    finally:
        service.stop()


def test_service_flushes_speech_when_stream_restarts(qtbot):
    fake = FakeModel()
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager(fake))
    got = []
    service.transcript.connect(got.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        speech = _fixture()[: 16000 * 3]  # cut mid-sentence
        feed(service, "mic", np.concatenate([np.zeros(8000, dtype=np.float32), speech]))
        # stream reconnects 2 s later with silence: the partial sentence is still delivered
        feed(service, "mic", np.zeros(16000, dtype=np.float32), t0=1000.0 + 5.5)
        qtbot.waitUntil(lambda: len(got) == 1, timeout=3000)
    finally:
        service.stop()


def test_settings_change_before_start_does_not_load_a_model():
    m = ready_manager()
    service = TranscriptionService(AsrSettings(), Path("."), manager=m)
    service.apply_settings(AsrSettings(model="base.en"))
    time.sleep(0.1)
    assert m.status().state is ModelState.IDLE and m.loads == []
    service.start()
    try:
        wait_for(lambda: m.status().state is ModelState.READY)
        assert m.model_name == "base.en"
    finally:
        service.stop()


# --- echo suppression ----------------------------------------------------------------------------
def test_echo_filter_matches_partial_and_misheard_copies():
    f = filters.EchoFilter(window_s=1.5)
    f.add_reference("Can you tell me about a time you disagreed with your manager?", 10.0, 14.0)
    assert f.is_echo("tell me about a time you disagreed with a manager", 10.5, 14.2)
    assert f.is_echo("disagreed with your manager", 12.0, 14.1)  # mic heard only the end
    assert f.is_echo("Can you", 10.0, 10.6)
    # your own answer, spoken right after the question: different words
    assert not f.is_echo("Sure, at my last job we had a release deadline", 14.5, 18.0)
    # same words but far away in time
    assert not f.is_echo("tell me about a time you disagreed", 40.0, 43.0)
    # one word in common is not enough for a short line
    assert not f.is_echo("yes about that", 13.0, 14.0)
    assert not f.is_echo("", 10.0, 11.0)


def test_echo_filter_joins_neighbouring_call_lines():
    f = filters.EchoFilter()
    f.add_reference("So walk me through", 10.0, 11.5)
    f.add_reference("your system design.", 11.7, 13.0)
    assert f.is_echo("so walk me through your system design", 10.1, 13.2)


def test_mic_line_waits_for_overlapping_call_audio_then_is_compared():
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager())
    got = []
    service.transcript.connect(got.append)
    # call audio 10-14 s is queued but not transcribed yet (worker not started)
    service._worker.submit(Utterance("loopback", np.zeros(16000 * 4, dtype=np.float32),
                                     10.0, 14.0, 14.6))
    echo = Transcript("mic", "tell me about your weakness", datetime.now(), 3.8, 0.5, 1.0,
                      10.2, 14.0)
    mine = Transcript("mic", "I would say patience", datetime.now(), 2.0, 0.5, 1.0, 13.5, 15.5)
    later = Transcript("mic", "Thanks for asking", datetime.now(), 1.0, 0.5, 1.0, 30.0, 31.0)
    service._on_result(echo)
    service._on_result(mine)
    service._on_result(later)  # no call audio near it: shown at once
    assert [t.text for t in got] == ["Thanks for asking"]
    service._worker.clear_backlog()
    service._on_result(Transcript("loopback", "Tell me about your weakness.", datetime.now(),
                                  4.0, 0.5, 1.0, 10.0, 14.0))
    assert [t.text for t in got] == ["Thanks for asking", "Tell me about your weakness.",
                                     "I would say patience"]
    assert service.echo_dropped == 1


def test_held_mic_line_is_released_after_timeout(monkeypatch):
    from interview_assistant.asr import service as service_mod

    monkeypatch.setattr(service_mod, "ECHO_HOLD_S", 0.2)
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager())
    got = []
    service.transcript.connect(got.append)
    service._worker.submit(Utterance("loopback", np.zeros(16000, dtype=np.float32),
                                     10.0, 11.0, 11.6))
    service._on_result(Transcript("mic", "hello", datetime.now(), 1.0, 0.1, 0.5, 10.0, 11.0))
    service._release_held()
    assert got == []
    time.sleep(0.25)
    service._release_held()  # the 250 ms release timer does this once started
    assert [t.text for t in got] == ["hello"]


def test_reset_audio_forgets_queued_and_held_lines():
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager())
    got = []
    service.transcript.connect(got.append)
    service._worker.submit(Utterance("loopback", np.zeros(16000, dtype=np.float32),
                                     10.0, 11.0, 11.6))
    service._on_result(Transcript("mic", "hello", datetime.now(), 1.0, 0.1, 0.5, 10.0, 11.0))
    service.reset_audio()
    assert service.status().backlog == 0
    service._release_held()
    assert got == []


class SourceAwareModel(FakeModel):
    """Replies per source (told apart by level: the echo is quieter) and sentence order."""

    def __init__(self, loud: list[str], quiet: list[str]) -> None:
        super().__init__()
        self.loud, self.quiet = list(loud), list(quiet)

    def transcribe(self, pcm, **kw):
        self.calls.append((len(pcm), kw))
        if not np.any(pcm):
            return iter([FakeSeg("")]), None  # warm-up
        queue = self.loud if np.max(np.abs(pcm)) > 0.2 else self.quiet
        return iter([FakeSeg(queue.pop(0) if queue else "extra")]), None


def feed_both(service, mic, loop, t0=1000.0):
    """Both sources in real-time order, 20 ms at a time, like two live streams."""
    for i in range(0, max(len(mic), len(loop)), 320):
        t = t0 + (i + 320) / 16000
        service.consume("loopback", loop[i:i + 320], t)
        service.consume("mic", mic[i:i + 320], t)


def test_service_drops_mic_echo_of_the_interviewer(qtbot):
    speech = _fixture()
    speech = speech / np.max(np.abs(speech)) * 0.8
    model = SourceAwareModel(
        loud=["Can you tell me about a time?", "What did you learn?"],
        quiet=["can you tell me about the time", "what did you learn"])
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager(model))
    got = []
    service.transcript.connect(got.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        silence = np.zeros(16000, dtype=np.float32)
        loop = np.concatenate([silence, speech, silence])
        feed_both(service, mic=loop * 0.15, loop=loop)
        qtbot.waitUntil(lambda: service.echo_dropped == 2 and len(got) == 2, timeout=3000)
        qtbot.wait(300)  # nothing else arrives
        assert [(t.source, t.text) for t in got] == [
            ("loopback", "Can you tell me about a time?"), ("loopback", "What did you learn?")]
    finally:
        service.stop()


def test_service_keeps_own_answer_without_delay(qtbot):
    speech = _fixture()
    speech = speech / np.max(np.abs(speech)) * 0.8
    model = SourceAwareModel(loud=["I led the migration.", "We shipped early."], quiet=[])
    service = TranscriptionService(AsrSettings(), Path("."), manager=ready_manager(model))
    got = []
    service.transcript.connect(got.append)
    service.start()
    try:
        qtbot.waitUntil(lambda: service.status().model.state is ModelState.READY, timeout=3000)
        silence = np.zeros(16000, dtype=np.float32)
        mic = np.concatenate([silence, speech, silence])
        feed_both(service, mic=mic, loop=np.zeros_like(mic))  # interviewer silent
        qtbot.waitUntil(lambda: len(got) == 2, timeout=1000)  # no echo hold involved
        assert [(t.source, t.text) for t in got] == [
            ("mic", "I led the migration."), ("mic", "We shipped early.")]
        assert service.echo_dropped == 0
    finally:
        service.stop()
