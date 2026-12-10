"""Audio capture: mic + WASAPI loopback (+ silent keep-alive), with watchdog reconnect.

Threads
  audio-supervisor   owns the PyAudio instance: opens/closes all streams, watches health,
                     reconnects with backoff. Only this thread touches PortAudio lifecycle.
  PortAudio callbacks  copy the raw bytes into a bounded queue. Nothing else.
  audio-<source>     per source: downmix -> resample to 16 kHz -> level -> consumers.

  audio-endpoints    polls Windows for default-device changes and newly connected devices
                     (audio/endpoints.py) and requests a restart when it matters.

A full PortAudio re-initialise is the only way to see added/removed devices, so every
(re)connect creates a fresh PyAudio instance and republishes the device list.

Consumers are called on the audio-<source> thread with (source, pcm16k_float32, t_monotonic)
and must not block.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
import pyaudiowpatch as pyaudio
from PySide6.QtCore import QObject, Signal

from ..config.settings import AudioSettings
from . import devices as dev
from .dsp import Resampler, peak_dbfs, to_mono
from .endpoints import CoreAudioProbe, EndpointSnapshot

log = logging.getLogger(__name__)

SOURCES = ("mic", "loopback")
CHUNK_S = 0.02  # PortAudio buffer: 20 ms
QUEUE_CHUNKS = 250  # 5 s of backlog per source before dropping
GAP_TIMEOUT_S = 2.0  # no callback for this long = stream stalled
CHECK_INTERVAL_S = 0.5
BACKOFF_S = (0.5, 1.0, 2.0, 5.0)
MISSING_RETRY_S = 10.0  # retry interval while a source has no device at all
LEVEL_INTERVAL_S = 0.05  # meter updates: 20 Hz
ENDPOINT_POLL_S = 2.0

Consumer = Callable[[str, np.ndarray, float], None]
ProbeFactory = Callable[[], object]  # -> object with snapshot() and close()


class SourceState(Enum):
    STOPPED = "stopped"
    STARTING = "starting"
    RUNNING = "running"
    RECONNECTING = "reconnecting"
    NO_DEVICE = "no device"


@dataclass(frozen=True)
class SourceStatus:
    state: SourceState = SourceState.STOPPED
    device: str = ""
    fell_back: bool = False  # saved device missing, using the Windows default instead
    last_frame_age: float | None = None
    drops: int = 0
    error: str = ""


def refresh_reason(old: EndpointSnapshot, new: EndpointSnapshot, settings: AudioSettings,
                   status: dict[str, SourceStatus]) -> str:
    """Why an endpoint change should reopen capture ('' = it doesn't affect us).

    A source "follows the default" when set to Windows default, or when its saved device is
    missing and the default stands in. Such a source must move when the default moves. A
    newly connected device matters when some source is on a stand-in or has no device.
    """
    mic, loop = status["mic"], status["loopback"]

    def follows(st: SourceStatus, saved: str) -> bool:
        return not saved or st.fell_back or st.state is SourceState.NO_DEVICE

    if old.default_capture != new.default_capture and follows(mic, settings.mic_device):
        return "default microphone changed"
    if old.default_render != new.default_render and follows(loop, settings.loopback_device):
        return "default speakers changed"
    waiting = any(st.fell_back or st.state is SourceState.NO_DEVICE for st in (mic, loop))
    if new.active - old.active and waiting:
        return "audio device connected"
    return ""


class _Source:
    """One capture stream plus its processing thread."""

    def __init__(self, name: str, device: dev.Device, sink: Callable[[str, np.ndarray], None]):
        self.name = name
        self.device = device
        self._sink = sink
        self._q: queue.Queue[bytes] = queue.Queue(maxsize=QUEUE_CHUNKS)
        self._stop = threading.Event()
        self._resampler = Resampler(device.rate)
        self.stream = None
        self.last_frame = 0.0  # monotonic time of the last callback
        self.drops = 0
        self._thread = threading.Thread(target=self._run, name=f"audio-{name}", daemon=True)

    def open(self, pa) -> None:
        self.stream = pa.open(
            format=pyaudio.paFloat32, channels=self.device.channels, rate=self.device.rate,
            input=True, input_device_index=self.device.index,
            frames_per_buffer=max(64, int(self.device.rate * CHUNK_S)),
            stream_callback=self._callback, start=False,
        )
        self.last_frame = time.monotonic()  # grace period starts now
        self._thread.start()
        self.stream.start_stream()

    def _callback(self, in_data, frame_count, time_info, status):
        self.last_frame = time.monotonic()
        try:
            self._q.put_nowait(in_data)
        except queue.Full:
            self.drops += 1
        return None, pyaudio.paContinue

    def _run(self) -> None:
        ch = self.device.channels
        while not self._stop.is_set():
            try:
                data = self._q.get(timeout=0.2)
            except queue.Empty:
                continue
            try:
                mono = to_mono(np.frombuffer(data, dtype=np.float32), ch)
                pcm = self._resampler.process(mono)
                if pcm.size:
                    self._sink(self.name, pcm)
            except Exception:  # noqa: BLE001 - keep the audio thread alive
                log.exception("audio processing failed (%s)", self.name)

    def is_active(self) -> bool:
        try:
            return self.stream is not None and self.stream.is_active()
        except OSError:
            return False

    def close(self) -> None:
        self._stop.set()
        if self.stream is not None:
            for op in (self.stream.stop_stream, self.stream.close):
                try:
                    op()
                except OSError:
                    pass
            self.stream = None
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)


class AudioCapture(QObject):
    level = Signal(str, float)  # source, dBFS (throttled to ~20 Hz)
    status_changed = Signal()
    devices_changed = Signal()

    def __init__(self, settings: AudioSettings, pa_factory: Callable[[], object] | None = None,
                 probe_factory: ProbeFactory | None = None,
                 parent: QObject | None = None) -> None:
        """probe_factory: endpoint watcher source. Defaults to Windows Core Audio with the
        real PortAudio; tests passing a fake pa_factory get no watcher unless they pass one."""
        super().__init__(parent)
        self._settings = settings
        self._pa_factory = pa_factory or pyaudio.PyAudio
        if probe_factory is None and pa_factory is None:
            probe_factory = CoreAudioProbe
        self._probe_factory = probe_factory
        self._watch_thread: threading.Thread | None = None
        self._watch_stop = threading.Event()
        self._consumers: list[Consumer] = []
        self._lock = threading.Lock()
        self._status = {s: SourceStatus() for s in SOURCES}
        self._devices = dev.DeviceList()
        self._sources: dict[str, _Source] = {}
        self._keepalive = None
        self._pa = None
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._thread: threading.Thread | None = None
        self._level_acc = {s: (0.0, -999.0) for s in SOURCES}  # (last emit time, max dB)

    # --- public API (any thread) ----------------------------------------------------------
    def add_consumer(self, consumer: Consumer) -> None:
        self._consumers.append(consumer)

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._supervise, name="audio-supervisor",
                                        daemon=True)
        self._thread.start()
        if self._probe_factory is not None:
            self._watch_stop.clear()
            self._watch_thread = threading.Thread(target=self._watch_endpoints,
                                                  name="audio-endpoints", daemon=True)
            self._watch_thread.start()

    def stop(self) -> None:
        self._watch_stop.set()
        self._stop.set()
        self._restart.set()
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._watch_thread:
            self._watch_thread.join(timeout=2.0)
            self._watch_thread = None
        self._set_all(SourceState.STOPPED)

    def apply_settings(self, settings: AudioSettings) -> None:
        """Reopen streams only if the audio settings actually changed."""
        if settings == self._settings:
            return
        self._settings = replace(settings)
        self.refresh()

    def refresh(self) -> None:
        """Re-initialise PortAudio: picks up new devices and new default devices."""
        self._restart.set()

    def status(self) -> dict[str, SourceStatus]:
        now = time.monotonic()
        with self._lock:
            out = {}
            for name, st in self._status.items():
                src = self._sources.get(name)
                if src is not None and st.state is SourceState.RUNNING:
                    st = replace(st, last_frame_age=now - src.last_frame, drops=src.drops)
                out[name] = st
            return out

    def devices(self) -> dev.DeviceList:
        with self._lock:
            return self._devices

    @property
    def keepalive_active(self) -> bool:
        return self._keepalive is not None

    # --- supervisor thread ----------------------------------------------------------------
    def _supervise(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            self._restart.clear()
            settings = self._settings
            missing = self._open_all(settings)
            healthy_since = time.monotonic()
            reason = ""
            while not self._stop.is_set() and not self._restart.is_set():
                self._restart.wait(CHECK_INTERVAL_S)
                reason = self._check()
                if reason:
                    break
                if missing and time.monotonic() - healthy_since > MISSING_RETRY_S:
                    reason = "retrying missing device"
                    break
                if time.monotonic() - healthy_since > 30:
                    attempt = 0  # stable again: reset backoff
            self._close_all()
            if self._stop.is_set():
                break
            if self._restart.is_set() and not reason:
                log.info("audio: restarting (settings/refresh)")
                attempt = 0
                continue
            delay = BACKOFF_S[min(attempt, len(BACKOFF_S) - 1)]
            attempt += 1
            log.warning("audio: %s; reconnecting in %.1fs", reason, delay)
            self._set_all(SourceState.RECONNECTING, error=reason, keep_missing=True)
            self._restart.wait(delay)
        self._close_all()

    def _open_all(self, settings: AudioSettings) -> bool:
        """Open everything possible. Returns True if some source has no device."""
        self._set_all(SourceState.STARTING)
        try:
            self._pa = self._pa_factory()
            res = dev.resolve(self._pa, settings.mic_device, settings.loopback_device)
        except Exception as e:  # noqa: BLE001
            log.exception("audio: PortAudio init failed")
            self._set_all(SourceState.RECONNECTING, error=f"audio system error: {e}")
            return True
        with self._lock:
            self._devices = res.devices
        self.devices_changed.emit()

        missing = False
        for name, device, fell_back in (("mic", res.mic, res.mic_fell_back),
                                        ("loopback", res.loopback, res.loopback_fell_back)):
            if device is None:
                missing = True
                self._set(name, SourceStatus(SourceState.NO_DEVICE, error="no device found"))
                continue
            src = _Source(name, device, self._on_pcm)
            try:
                src.open(self._pa)
            except Exception as e:  # noqa: BLE001
                log.warning("audio: cannot open %s %r: %s", name, device.name, e)
                src.close()
                missing = True
                self._set(name, SourceStatus(SourceState.NO_DEVICE, device.name, fell_back,
                                             error=f"cannot open: {e}"))
                continue
            self._sources[name] = src
            label = device.render_name if name == "loopback" else device.name
            if fell_back:
                log.warning("audio: saved %s device not found; using default %r", name, label)
            log.info("audio: %s open: %r %d Hz %d ch", name, device.name, device.rate,
                     device.channels)
            self._set(name, SourceStatus(SourceState.RUNNING, label, fell_back))

        if settings.keepalive and res.output is not None and "loopback" in self._sources:
            self._open_keepalive(res.output)
        return missing

    def _open_keepalive(self, out: dev.Device) -> None:
        ch = max(1, out.channels)
        frame_bytes = 4 * ch
        zeros = bytes(frame_bytes * int(out.rate * 0.1))

        def silence(in_data, frame_count, time_info, status):
            n = frame_bytes * frame_count
            return (zeros[:n] if n <= len(zeros) else bytes(n)), pyaudio.paContinue

        try:
            self._keepalive = self._pa.open(
                format=pyaudio.paFloat32, channels=ch, rate=out.rate, output=True,
                output_device_index=out.index,
                frames_per_buffer=max(64, int(out.rate * CHUNK_S)), stream_callback=silence)
        except Exception as e:  # noqa: BLE001
            self._keepalive = None
            log.warning("audio: keep-alive stream failed (%s); loopback may pause in silence", e)

    def _check(self) -> str:
        """Return a reason string if a reconnect is needed, else ''."""
        now = time.monotonic()
        for name, src in list(self._sources.items()):
            if not src.is_active():
                return f"{name} stream stopped"
            gap = now - src.last_frame
            # Without keep-alive, a loopback with no frames just means nothing is playing.
            if gap > GAP_TIMEOUT_S and (name == "mic" or self._keepalive is not None):
                return f"{name} delivered no audio for {gap:.1f}s"
        if self._keepalive is not None:
            try:
                if not self._keepalive.is_active():
                    return "keep-alive stream stopped"
            except OSError:
                return "keep-alive stream failed"
        return ""

    def _close_all(self) -> None:
        for src in self._sources.values():
            src.close()
        self._sources.clear()
        if self._keepalive is not None:
            for op in (self._keepalive.stop_stream, self._keepalive.close):
                try:
                    op()
                except OSError:
                    pass
            self._keepalive = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:  # noqa: BLE001
                pass
            self._pa = None

    # --- endpoint watcher thread ----------------------------------------------------------
    def _watch_endpoints(self) -> None:
        try:
            probe = self._probe_factory()
        except Exception:  # noqa: BLE001 - without it, the 2 s watchdog still reconnects
            log.exception("audio: device watcher unavailable")
            return
        failures = 0
        try:
            prev = probe.snapshot()
            while not self._watch_stop.wait(ENDPOINT_POLL_S):
                try:
                    snap = probe.snapshot()
                    failures = 0
                except Exception:  # noqa: BLE001
                    failures += 1
                    if failures == 1:
                        log.exception("audio: device watcher poll failed")
                    continue
                if snap == prev:
                    continue
                reason = refresh_reason(prev, snap, self._settings, self.status())
                prev = snap
                if reason:
                    log.info("audio: %s; reopening devices", reason)
                    self.refresh()
        finally:
            probe.close()

    # --- processing threads ---------------------------------------------------------------
    def _on_pcm(self, source: str, pcm: np.ndarray) -> None:
        now = time.monotonic()
        db = peak_dbfs(pcm)  # meters show peaks: speech fills them, unlike RMS
        last, peak = self._level_acc[source]
        peak = max(peak, db)
        if now - last >= LEVEL_INTERVAL_S:
            self.level.emit(source, peak)
            self._level_acc[source] = (now, -999.0)
        else:
            self._level_acc[source] = (last, peak)
        for consumer in self._consumers:
            try:
                consumer(source, pcm, now)
            except Exception:  # noqa: BLE001
                log.exception("audio consumer failed")

    # --- status helpers -------------------------------------------------------------------
    def _set(self, name: str, status: SourceStatus) -> None:
        with self._lock:
            changed = self._status.get(name) != status
            self._status[name] = status
        if changed:
            self.status_changed.emit()

    def _set_all(self, state: SourceState, error: str = "", keep_missing: bool = False) -> None:
        with self._lock:
            for name, st in self._status.items():
                if keep_missing and st.state is SourceState.NO_DEVICE:
                    continue
                self._status[name] = replace(st, state=state, error=error)
        self.status_changed.emit()
