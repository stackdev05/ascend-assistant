"""Rotating file log with secret redaction.

Rule: never log transcript text or answer text at INFO or above; never log the API key.
The redaction filter is a safety net for keys that slip into exception messages.
"""

from __future__ import annotations

import logging
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

# DeepSeek and Claude keys (sk-…, sk-ant-…), Gemini keys (AIza…), "Bearer <token>" and
# Deepgram's "Token <key>" header.
# The Token rule wants a key-like run (16+ characters), so "Token usage" stays readable.
_SECRET_RE = re.compile(
    r"(sk-)[A-Za-z0-9_\-]{6,}|(Bearer\s+)\S+|(Token\s+)[A-Za-z0-9_\-]{16,}"
    r"|(AIza)[A-Za-z0-9_\-]{20,}", re.IGNORECASE)


def redact(text: str) -> str:
    return _SECRET_RE.sub(lambda m: next(g for g in m.groups() if g) + "***", text)


class RedactingFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        red = redact(msg)
        if red != msg:
            record.msg, record.args = red, None
        if record.exc_info and record.exc_info[1] is not None:
            # Pre-render the traceback so it can be redacted too.
            record.exc_text = redact(logging.Formatter().formatException(record.exc_info))
            record.exc_info = None
        return True


def setup_logging(log_dir: Path, debug: bool = False) -> Path:
    log_dir.mkdir(parents=True, exist_ok=True)
    log_file = log_dir / "app.log"
    fmt = logging.Formatter("%(asctime)s %(levelname)-7s %(threadName)-12s %(name)s: %(message)s")
    redactor = RedactingFilter()

    root = logging.getLogger()
    root.setLevel(logging.DEBUG if debug else logging.INFO)
    for h in list(root.handlers):
        root.removeHandler(h)

    fh = RotatingFileHandler(log_file, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    fh.addFilter(redactor)
    root.addHandler(fh)

    if sys.stderr is not None and (debug or not getattr(sys, "frozen", False)):
        sh = logging.StreamHandler(sys.stderr)
        sh.setFormatter(fmt)
        sh.addFilter(redactor)
        root.addHandler(sh)

    for noisy in ("httpx", "httpx2", "httpcore", "httpcore2", "openai", "huggingface_hub",
                  "urllib3", "faster_whisper"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_file
