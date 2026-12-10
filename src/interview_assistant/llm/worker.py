"""Runs one streaming suggestion at a time on a background thread.

Every request gets a generation number; starting a new one cancels the previous, and all
signals carry the generation so the UI ignores anything from a superseded request.
Signals are emitted from the worker thread and delivered queued on the GUI thread.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from PySide6.QtCore import QObject, Signal

from .deepseek import DeepSeekClient, ErrorKind, LlmError, map_error

log = logging.getLogger(__name__)

ClientFactory = Callable[[str, str], DeepSeekClient]  # (api key, base url) -> client


@dataclass(frozen=True)
class AnswerRequest:
    messages: list[dict]
    model: str
    max_tokens: int
    temperature: float
    thinking: bool = False


class LlmWorker(QObject):
    delta = Signal(int, str)  # generation, text
    finished = Signal(int, str)  # generation, full answer
    failed = Signal(int, object)  # generation, LlmError
    usage = Signal(str, object)  # model, usage dict (token counts only), once per response

    def __init__(self, client_factory: ClientFactory | None = None,
                 parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._factory = client_factory or DeepSeekClient
        self._clients: dict[tuple[str, str], DeepSeekClient] = {}
        self._lock = threading.Lock()
        self._gen = 0
        self._cancel: threading.Event | None = None
        self._thread: threading.Thread | None = None

    def client_for(self, api_key: str, base_url: str) -> DeepSeekClient:
        """Reused per key+URL so the HTTPS connection stays warm between requests."""
        with self._lock:
            k = (api_key, base_url)
            if k not in self._clients:
                self._clients.clear()  # a changed key: drop the old client
                self._clients[k] = self._factory(api_key, base_url)
            return self._clients[k]

    def request(self, api_key: str, base_url: str, req: AnswerRequest) -> int:
        """Start streaming (cancelling any request in flight). Returns its generation."""
        cancel = threading.Event()
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
            self._gen += 1
            gen = self._gen
            self._cancel = cancel
        self._thread = threading.Thread(target=self._run, args=(gen, api_key, base_url, req,
                                                                cancel),
                                        name=f"llm-{gen}", daemon=True)
        self._thread.start()
        return gen

    def cancel(self) -> None:
        with self._lock:
            if self._cancel is not None:
                self._cancel.set()
                self._cancel = None
            self._gen += 1  # anything still arriving is stale

    @property
    def busy(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _current(self, gen: int) -> bool:
        with self._lock:
            return gen == self._gen

    def _run(self, gen: int, api_key: str, base_url: str, req: AnswerRequest,
             cancel: threading.Event) -> None:
        t0 = time.monotonic()
        first = None
        parts: list[str] = []
        try:
            client = self.client_for(api_key, base_url)
            for text in client.stream_chat(req.messages, req.model, req.max_tokens,
                                           req.temperature, cancel, thinking=req.thinking,
                                           on_usage=lambda u: self.usage.emit(req.model, u)):
                if first is None:
                    first = time.monotonic() - t0
                parts.append(text)
                if self._current(gen):
                    self.delta.emit(gen, text)
        except Exception as e:  # noqa: BLE001
            err = map_error(e)
            log.warning("llm: request %d failed: %s (HTTP %s)", gen, err.kind.value, err.status)
            if self._current(gen) and not cancel.is_set():
                self.failed.emit(gen, err)
            return
        answer = "".join(parts)
        if cancel.is_set():
            log.info("llm: request %d cancelled after %.2fs", gen, time.monotonic() - t0)
            return
        # Timings and size only: the answer text never goes to the log.
        log.info("llm: request %d done: first token %s, total %.2fs, %d chars", gen,
                 f"{first:.2f}s" if first is not None else "—", time.monotonic() - t0,
                 len(answer))
        if not self._current(gen):
            return
        if not answer.strip():
            self.failed.emit(gen, LlmError(ErrorKind.OTHER, "DeepSeek returned an empty "
                                                            "answer. Try Regenerate."))
            return
        self.finished.emit(gen, answer)
