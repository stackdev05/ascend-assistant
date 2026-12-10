"""The Core Audio endpoint probe against this PC's real audio devices (read-only)."""

import threading

from interview_assistant.audio.endpoints import CoreAudioProbe


def test_probe_reads_default_and_active_endpoints():
    result = {}

    def run():  # its own thread, like the capture watcher (COM apartment)
        probe = CoreAudioProbe()
        try:
            result["a"] = probe.snapshot()
            result["b"] = probe.snapshot()
        finally:
            probe.close()

    t = threading.Thread(target=run)
    t.start()
    t.join(10)
    a, b = result["a"], result["b"]
    assert a == b  # stable when nothing changes
    assert len(a.default_render) == 2 and len(a.default_capture) == 2
    for ids in (a.default_render, a.default_capture):
        assert all(i == "" or i in a.active for i in ids)
    assert a.active  # this PC has at least speakers or a mic
