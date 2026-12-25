"""Whisper model lifecycle: locate or download, load, warm up, publish.

States: IDLE -> (DOWNLOADING) -> LOADING -> WARMING -> READY, or FAILED (retried after
RETRY_S). The model is only published (``model``) after a successful warm-up inference, so
"ready" really means "can transcribe now".

Switching model or thread count loads the new model in the background; the previous model
keeps serving until the new one is ready. Download progress is measured by polling the size of
the model's cache folder, which works regardless of the Hugging Face transfer backend.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import numpy as np
from PySide6.QtCore import QObject, Signal

# No console progress bars (a windowed exe has no stderr), no telemetry, no symlink warning.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

log = logging.getLogger(__name__)

REPOS = {"small.en": "Systran/faster-whisper-small.en",
         "base.en": "Systran/faster-whisper-base.en"}
APPROX_BYTES = {"small.en": 484_000_000, "base.en": 145_000_000}
MODEL_FILES = ("config.json", "preprocessor_config.json", "model.bin", "tokenizer.json",
               "vocabulary.txt", "vocabulary.json")
RETRY_S = 30.0
POLL_S = 0.5


class ModelState(Enum):
    IDLE = "idle"
    DOWNLOADING = "downloading"
    LOADING = "loading"
    WARMING = "warming up"
    READY = "ready"
    FAILED = "failed"


@dataclass(frozen=True)
class ModelStatus:
    state: ModelState = ModelState.IDLE
    name: str = ""
    progress: float | None = None  # 0..1 while downloading
    error: str = ""
    remote: bool = False  # a cloud engine (Deepgram), not a local model
    config_required: bool = False  # the user must act (missing/rejected key, no credit)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    cpu_threads: int


Fetch = Callable[[str, Path, bool], str]  # (model name, cache dir, local_only) -> model path
Loader = Callable[[str, int], object]  # (model path, cpu threads) -> WhisperModel-like


def hf_fetch(name: str, cache_dir: Path, local_only: bool) -> str:
    from faster_whisper.utils import download_model

    return download_model(name, cache_dir=str(cache_dir), local_files_only=local_only)


def whisper_loader(path: str, cpu_threads: int):
    from faster_whisper import WhisperModel

    return WhisperModel(path, device="cpu", compute_type="int8", cpu_threads=cpu_threads)


def expected_bytes(name: str) -> int:
    """Total download size from the Hub's file metadata, falling back to a known estimate."""
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(REPOS[name], files_metadata=True, timeout=10)
        total = sum(s.size or 0 for s in info.siblings or () if s.rfilename in MODEL_FILES)
        if total > 0:
            return total
    except Exception as e:  # noqa: BLE001 - progress is cosmetic
        log.info("model: size lookup failed (%s); using estimate", e)
    return APPROX_BYTES.get(name, 300_000_000)


def folder_bytes(folder: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(folder):
        for f in files:
            try:
                total += os.stat(os.path.join(root, f)).st_size
            except OSError:
                pass
    return total


class ModelManager(QObject):
    status_changed = Signal()

    def __init__(self, models_dir: Path, fetch: Fetch | None = None,
                 loader: Loader | None = None, size_probe: Callable[[str], int] | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._dir = Path(models_dir)
        self._fetch = fetch or hf_fetch
        self._loader = loader or whisper_loader
        self._size_probe = size_probe or expected_bytes
        self._lock = threading.Lock()
        self._status = ModelStatus()
        self._model = None
        self._model_spec: ModelSpec | None = None
        self._wanted: ModelSpec | None = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # --- public ---------------------------------------------------------------------------
    @property
    def model(self):
        """The ready model, or None. Use only from the ASR worker thread."""
        return self._model

    @property
    def model_name(self) -> str:
        spec = self._model_spec
        return spec.name if spec else ""

    def status(self) -> ModelStatus:
        with self._lock:
            return self._status

    def load(self, name: str, cpu_threads: int) -> None:
        """Request a model (non-blocking). No-op if it is already loaded or loading."""
        spec = ModelSpec(name, cpu_threads)
        with self._lock:
            if spec == self._wanted:
                return
            self._wanted = spec
        self._wake.set()
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="asr-model", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)  # a load in progress finishes in the background

    # --- worker thread ----------------------------------------------------------------------
    def _run(self) -> None:
        while not self._stop.is_set():
            self._wake.clear()
            with self._lock:
                spec = self._wanted
            if spec is None or spec == self._model_spec:
                self._wake.wait()
                continue
            ok = self._load(spec)
            if not ok and not self._stop.is_set():
                self._wake.wait(RETRY_S)  # retry later, or sooner if a new model is requested

    def _load(self, spec: ModelSpec) -> bool:
        t0 = time.perf_counter()
        try:
            path = self._locate(spec.name)
            if path is None:
                path = self._download(spec.name)
            if self._superseded(spec):
                return True
            self._set(ModelStatus(ModelState.LOADING, spec.name))
            model = self._loader(path, spec.cpu_threads)
            self._set(ModelStatus(ModelState.WARMING, spec.name))
            segments, _ = model.transcribe(
                np.zeros(16000, dtype=np.float32), language="en", beam_size=1,
                vad_filter=False, condition_on_previous_text=False, without_timestamps=True)
            list(segments)
        except Exception as e:  # noqa: BLE001
            log.exception("model: %s failed to load", spec.name)
            self._set(ModelStatus(ModelState.FAILED, spec.name,
                                  error=_short_error(e)))
            return False
        if self._superseded(spec):
            return True
        old = self._model
        self._model = model
        self._model_spec = spec
        self._set(ModelStatus(ModelState.READY, spec.name))
        log.info("model: %s ready (%d threads) in %.1fs", spec.name, spec.cpu_threads,
                 time.perf_counter() - t0)
        del old
        return True

    def _superseded(self, spec: ModelSpec) -> bool:
        with self._lock:
            return self._stop.is_set() or spec != self._wanted

    def _locate(self, name: str) -> str | None:
        try:
            return self._fetch(name, self._dir, True)
        except Exception:  # noqa: BLE001 - not cached (or cache incomplete)
            return None

    def _download(self, name: str) -> str:
        self._dir.mkdir(parents=True, exist_ok=True)
        self._set(ModelStatus(ModelState.DOWNLOADING, name, progress=0.0))
        log.info("model: downloading %s", name)
        folder = self._dir / f"models--{REPOS.get(name, name).replace('/', '--')}"
        done = threading.Event()

        def poll() -> None:
            total = self._size_probe(name)
            start = folder_bytes(folder)
            while not done.wait(POLL_S):
                got = folder_bytes(folder) - start
                frac = min(0.99, max(0.0, got / total)) if total else None
                if not done.is_set():
                    self._set(ModelStatus(ModelState.DOWNLOADING, name, progress=frac))

        poller = threading.Thread(target=poll, name="asr-model-progress", daemon=True)
        poller.start()
        try:
            return self._fetch(name, self._dir, False)
        finally:
            done.set()
            poller.join(timeout=2.0)

    def _set(self, status: ModelStatus) -> None:
        with self._lock:
            if status == self._status:
                return
            self._status = status
        try:
            self.status_changed.emit()
        except RuntimeError:  # QObject already deleted (app shutting down mid-load)
            pass


def _short_error(e: Exception) -> str:
    text = str(e).strip().splitlines()[0] if str(e).strip() else type(e).__name__
    if any(k in text.lower() for k in ("connection", "resolve", "timed out", "offline",
                                        "network", "max retries")):
        return "no internet connection for the model download"
    return text[:160]
