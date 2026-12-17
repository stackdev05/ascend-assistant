"""Deepgram cloud transcription: one HTTPS request per finished sentence.

Each utterance from the VAD endpointer (16 kHz mono) is wrapped as a small WAV in memory and
sent to Deepgram's pre-recorded API (POST /v1/listen). The text comes back in the response.
Audio is never written to disk. It leaves the PC only while Deepgram is the current engine.

DeepgramEngine has the same ``transcribe(pcm, **kw) -> (segments, info)`` call shape as
faster-whisper's WhisperModel, so the Transcriber, the echo gate and the text filters work
unchanged with either engine. It also reports a ModelStatus for the health model: a rejected
key or an empty account is "configuration required"; a dropped connection is an error that
clears itself with the next sentence that goes through.

It also reads the balance of the key's project (GET /v1/projects/{id}/balances), shown on the
Transcription page. Reading it needs a key with the Owner or Admin role.

Logs carry status codes and timings only: never the key, the audio, the text or the balance.
"""

from __future__ import annotations

import io
import logging
import threading
import time
import wave
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote

import httpx2 as httpx  # already installed for the OpenAI SDK; httpx's successor, same API
import numpy as np

from ..audio.dsp import TARGET_RATE
from ..config.defaults import DEEPGRAM_BASE_URL, DEFAULT_DEEPGRAM_MODEL
from .model_manager import ModelState, ModelStatus

log = logging.getLogger(__name__)

TIMEOUT_S = 15.0
RETRY_DELAY_S = 0.5
KEY_MISSING = "Deepgram API key missing: add it in Settings → Transcription"
CONSOLE_URL = "https://console.deepgram.com"
BALANCE_FORBIDDEN = "This key can't read the balance (that needs an Owner or Admin key)"


class DeepgramError(Exception):
    def __init__(self, message: str, *, status: int | None = None, config: bool = False,
                 retry: bool = False) -> None:
        super().__init__(message)
        self.message = message
        self.status = status
        self.config = config  # the user must act: key, credit or model access
        self.retry = retry  # worth one more try: timeouts, rate limits, server errors


def wav_bytes(pcm: np.ndarray, rate: int = TARGET_RATE) -> bytes:
    """float32 [-1, 1] mono -> 16-bit PCM WAV, in memory."""
    samples = (np.clip(pcm, -1.0, 1.0) * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(samples.tobytes())
    return buf.getvalue()


def _err_code(resp: httpx.Response) -> str:
    try:
        body = resp.json()
    except ValueError:
        return ""
    if not isinstance(body, dict):
        return ""
    return str(body.get("err_code") or body.get("category") or "")


def error_from_response(resp: httpx.Response, model: str) -> DeepgramError:
    status = resp.status_code
    if status == 401:
        return DeepgramError("API key rejected by Deepgram", status=status, config=True)
    if status == 402:
        return DeepgramError("Deepgram account is out of credit", status=status, config=True)
    if status == 403:
        return DeepgramError(f"this Deepgram key can't use the {model} model", status=status,
                             config=True)
    if status == 429:
        return DeepgramError("too many requests to Deepgram", status=status, retry=True)
    if status >= 500:
        return DeepgramError(f"Deepgram server error ({status})", status=status, retry=True)
    if status in (400, 413, 422):
        return DeepgramError(f"Deepgram couldn't read the audio ({status})", status=status)
    return DeepgramError(f"Deepgram error ({status})", status=status)


@dataclass(frozen=True)
class DeepgramBalance:
    """Credit left in the key's project. ``count`` = 0: the project has no balance at all."""

    amount: float
    units: str
    project: str
    count: int = 1

    @property
    def is_usd(self) -> bool:
        return self.units.lower() == "usd"

    @property
    def empty(self) -> bool:
        return self.amount <= 0

    @property
    def text(self) -> str:
        if self.is_usd:
            return f"${self.amount:,.2f}"
        return f"{self.amount:,.2f} {self.units}".strip()


def _balance_error(resp: httpx.Response, model: str) -> DeepgramError:
    status = resp.status_code
    if status == 403 or (status == 401 and _err_code(resp) == "INSUFFICIENT_PERMISSIONS"):
        return DeepgramError(BALANCE_FORBIDDEN, status=status)
    return error_from_response(resp, model)


def _json(resp: httpx.Response) -> dict:
    try:
        body = resp.json()
    except ValueError:
        raise DeepgramError("unexpected answer from Deepgram") from None
    if not isinstance(body, dict):
        raise DeepgramError("unexpected answer from Deepgram")
    return body


class DeepgramClient:
    """Thin client for the two calls the app needs: transcribe one utterance, check a key."""

    def __init__(self, key: str, model: str = DEFAULT_DEEPGRAM_MODEL,
                 base_url: str = DEEPGRAM_BASE_URL, timeout: float = TIMEOUT_S,
                 transport: httpx.BaseTransport | None = None) -> None:
        self.model = model
        self._http = httpx.Client(
            base_url=base_url, timeout=timeout, transport=transport,
            headers={"Authorization": f"Token {key}", "User-Agent": "interview-assistant"})

    def _call(self, method: str, url: str, **kw) -> httpx.Response:
        try:
            return self._http.request(method, url, **kw)
        except httpx.TimeoutException:
            raise DeepgramError("Deepgram didn't answer in time", retry=True) from None
        except httpx.HTTPError:
            raise DeepgramError("can't reach Deepgram (no internet connection?)",
                                retry=True) from None

    def transcribe(self, pcm: np.ndarray) -> tuple[str, float]:
        """(text, confidence) for one utterance."""
        params = {"model": self.model, "language": "en", "smart_format": "true"}
        resp = self._call("POST", "/v1/listen", params=params, content=wav_bytes(pcm),
                          headers={"Content-Type": "audio/wav"})
        if resp.status_code != 200:
            raise error_from_response(resp, self.model)
        try:
            alt = resp.json()["results"]["channels"][0]["alternatives"][0]
        except (ValueError, KeyError, IndexError, TypeError):
            raise DeepgramError("unexpected answer from Deepgram") from None
        return str(alt.get("transcript") or "").strip(), float(alt.get("confidence") or 0.0)

    def check(self) -> None:
        """Raise DeepgramError unless the key is accepted (lists the key's projects)."""
        resp = self._call("GET", "/v1/projects")
        if resp.status_code == 200:
            return
        if resp.status_code in (401, 403) and _err_code(resp) == "INSUFFICIENT_PERMISSIONS":
            return  # authenticated; the key just can't manage projects
        raise error_from_response(resp, self.model)

    def balance(self) -> DeepgramBalance:
        """The credit left in the key's project (a key belongs to one project)."""
        resp = self._call("GET", "/v1/projects")
        if resp.status_code != 200:
            raise _balance_error(resp, self.model)
        projects = _json(resp).get("projects")
        if not isinstance(projects, list) or not projects or not isinstance(projects[0], dict):
            raise DeepgramError("this key has no Deepgram project")
        project = projects[0]
        pid = str(project.get("project_id") or "")
        if not pid:
            raise DeepgramError("unexpected answer from Deepgram")
        resp = self._call("GET", f"/v1/projects/{quote(pid, safe='')}/balances")
        if resp.status_code != 200:
            raise _balance_error(resp, self.model)
        balances = [b for b in _json(resp).get("balances") or [] if isinstance(b, dict)]
        name = str(project.get("name") or "")
        if not balances:
            return DeepgramBalance(0.0, "usd", name, count=0)
        units = str(balances[0].get("units") or "usd")
        total = 0.0
        for b in balances:
            if str(b.get("units") or "usd").lower() != units.lower():
                continue  # mixed units can't be added up; show the first kind
            try:
                total += float(b.get("amount") or 0)
            except (TypeError, ValueError):
                continue
        return DeepgramBalance(round(total, 4), units, name, count=len(balances))

    def close(self) -> None:
        self._http.close()


@dataclass(frozen=True)
class _Segment:
    """What the Transcriber reads from a faster-whisper segment."""

    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = 0.0


class DeepgramEngine:
    """Deepgram behind the WhisperModel call shape, with a status for the health model."""

    def __init__(self, client: DeepgramClient, on_change: Callable[[], None] | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 on_usage: Callable[[str, float], None] | None = None) -> None:
        self._client = client
        self._on_change = on_change
        self._on_usage = on_usage  # (model, seconds of audio) per transcribed utterance
        self._sleep = sleep
        self._lock = threading.Lock()
        self._state = ModelState.READY  # unknown until the key check or a first sentence
        self._error = ""
        self._config = False

    @property
    def name(self) -> str:
        return f"Deepgram {self._client.model}"

    def status(self) -> ModelStatus:
        with self._lock:
            return ModelStatus(self._state, self.name, error=self._error, remote=True,
                               config_required=self._config)

    def verify_async(self) -> None:
        """Check the key in the background so a bad one shows up before anyone speaks."""
        self._set(ModelState.LOADING)
        threading.Thread(target=self._verify, name="deepgram-check", daemon=True).start()

    def _verify(self) -> None:
        try:
            self._client.check()
        except DeepgramError as e:
            log.warning("deepgram: key check failed (%s)", e.status or e.message)
            self._set(ModelState.FAILED, e.message, e.config)
            return
        log.info("deepgram: key accepted")
        self._set(ModelState.READY)

    def transcribe(self, pcm: np.ndarray, **_whisper_options):
        try:
            text, _confidence = self._request(pcm)
        except DeepgramError as e:
            log.warning("deepgram: %.1fs utterance not transcribed (%s)", len(pcm) / TARGET_RATE,
                        e.status or e.message)
            self._set(ModelState.FAILED, e.message, e.config)
            return [], None
        self._set(ModelState.READY)
        if self._on_usage is not None:  # billed per second of audio, text or not
            try:
                self._on_usage(self._client.model, len(pcm) / TARGET_RATE)
            except RuntimeError:  # the owning QObject is gone (app shutting down)
                pass
        return ([_Segment(text)] if text else []), None

    def _request(self, pcm: np.ndarray) -> tuple[str, float]:
        try:
            return self._client.transcribe(pcm)
        except DeepgramError as e:
            if not e.retry:
                raise
            self._sleep(RETRY_DELAY_S)
            return self._client.transcribe(pcm)

    def _set(self, state: ModelState, error: str = "", config: bool = False) -> None:
        with self._lock:
            changed = (state, error, config) != (self._state, self._error, self._config)
            self._state, self._error, self._config = state, error, config
        if changed and self._on_change is not None:
            try:
                self._on_change()
            except RuntimeError:  # the owning QObject is gone (app shutting down)
                pass

    def close(self) -> None:
        self._client.close()


def missing_key_status(model: str) -> ModelStatus:
    return ModelStatus(ModelState.FAILED, f"Deepgram {model}", error=KEY_MISSING, remote=True,
                       config_required=True)
