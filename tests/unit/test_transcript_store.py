from datetime import datetime

from interview_assistant.core.transcript import Segment, TranscriptStore


def test_late_line_is_stored_in_speech_order():
    store = TranscriptStore()
    t = lambda s: datetime(2026, 1, 1, 10, 0, s)  # noqa: E731
    store.add(Segment("loopback", t(1), "Question?"))
    store.add(Segment("loopback", t(9), "Follow-up?"))
    store.add(Segment("mic", t(5), "My answer"))  # held back by the echo check
    store.add(Segment("mic", t(12), "More"))
    assert [s.text for s in store.snapshot()] == ["Question?", "My answer", "Follow-up?", "More"]
