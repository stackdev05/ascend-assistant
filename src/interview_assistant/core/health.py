"""App status model.

Phase 1 defines the status vocabulary and the per-component check list shown in the
status tooltip. Phase 4 adds the HealthMonitor that evaluates real component heartbeats.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class Status(Enum):
    INITIALIZING = "Initializing"
    LISTENING = "Listening"
    PAUSED = "Paused"
    CONFIG_REQUIRED = "Configuration Required"
    ERROR = "Error"


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str = ""


@dataclass(frozen=True)
class HealthReport:
    status: Status
    message: str = ""  # short text next to the status, e.g. "downloading model 37%"
    checks: tuple[Check, ...] = ()
