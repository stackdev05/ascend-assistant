"""Local usage log: estimated cost per day of DeepSeek and Deepgram, for the 30-day chart.

DeepSeek has no usage-history API (only the current balance), so the app records the
``usage`` block that ends every streamed response. For Deepgram it records the length of
each utterance transcribed in the cloud. Only counts, seconds and costs are stored, never
any text or audio. Days are local calendar days; peak/off-peak pricing is decided in UTC.

Costs are estimates from the published list prices. DeepSeek: off-peak hours are half
price, but Chinese public holidays (also off-peak) can't be detected, and requests stopped
before the end report no usage. Deepgram: pay-as-you-go price per minute of audio, billed
per second.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

KEEP_DAYS = 90

# USD per 1M tokens at peak rates: (input cache hit, input cache miss, output).
# Source: api-docs.deepseek.com/quick_start/pricing (checked 2026-12-10).
PRICES = {
    "deepseek-flash": (0.006, 0.30, 1.20),
    "deepseek-v4-flash": (0.006, 0.30, 1.20),  # legacy name, billed as flash
    "deepseek-v4-pro": (0.044, 1.32, 3.96),
}
DEFAULT_PRICE_MODEL = "deepseek-flash"
OFF_PEAK_FACTOR = 0.5

# Deepgram pre-recorded, pay as you go, USD per minute of audio (billed per second).
# Source: deepgram.com/pricing (checked 2026-12-17; listed as promo pricing). Nova-2 prices
# aren't published any more, so its models are priced as nova-3 and flagged as estimated.
DEEPGRAM_PRICES = {"nova-3": 0.0043}
DEEPGRAM_DEFAULT_PRICE_MODEL = "nova-3"
PEAK_HOURS_UTC = ((1, 4), (6, 10))  # [start, end) hours, Monday-Friday


def price_for(model: str) -> tuple[tuple[float, float, float], bool]:
    """(prices, estimated): an unknown model is priced as flash and flagged."""
    if model in PRICES:
        return PRICES[model], False
    return PRICES["deepseek-v4-pro" if "pro" in model else DEFAULT_PRICE_MODEL], True


def is_peak(when_utc: datetime) -> bool:
    if when_utc.weekday() >= 5:
        return False
    return any(start <= when_utc.hour < end for start, end in PEAK_HOURS_UTC)


def cost_usd(model: str, hit: int, miss: int, output: int, when_utc: datetime) -> float:
    (p_hit, p_miss, p_out), _ = price_for(model)
    factor = 1.0 if is_peak(when_utc) else OFF_PEAK_FACTOR
    return (hit * p_hit + miss * p_miss + output * p_out) * factor / 1_000_000


def deepgram_price_for(model: str) -> tuple[float, bool]:
    """(USD per minute, estimated): a model without a published price is priced as nova-3."""
    if model in DEEPGRAM_PRICES:
        return DEEPGRAM_PRICES[model], False
    return DEEPGRAM_PRICES[DEEPGRAM_DEFAULT_PRICE_MODEL], True


def deepgram_cost_usd(model: str, seconds: float) -> float:
    return max(0.0, seconds) / 60 * deepgram_price_for(model)[0]


@dataclass
class DayUsage:
    # DeepSeek (the field names predate Deepgram and stay for old usage.json files)
    requests: int = 0
    hit: int = 0  # input tokens served from DeepSeek's cache
    miss: int = 0  # input tokens not cached
    output: int = 0  # completion tokens (includes reasoning)
    reasoning: int = 0
    cost: float = 0.0  # USD, estimated
    # Deepgram
    dg_requests: int = 0  # utterances transcribed
    dg_seconds: float = 0.0  # audio sent
    dg_cost: float = 0.0  # USD, estimated

    @property
    def tokens(self) -> int:
        return self.hit + self.miss + self.output

    @property
    def total_cost(self) -> float:
        return self.cost + self.dg_cost

    @property
    def any_requests(self) -> bool:
        return bool(self.requests or self.dg_requests)

    def add(self, other: DayUsage) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))


_FLOAT_FIELDS = {"cost", "dg_seconds", "dg_cost"}


def _float(value) -> float:
    number = float(value or 0)
    return number if number > 0 and number != float("inf") else 0.0


def _int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def usage_counts(usage: dict) -> DayUsage:
    """One response's ``usage`` block -> counts (tolerates missing or odd fields)."""
    prompt = _int(usage.get("prompt_tokens"))
    hit = _int(usage.get("prompt_cache_hit_tokens"))
    miss = (_int(usage.get("prompt_cache_miss_tokens")) if "prompt_cache_miss_tokens" in usage
            else max(0, prompt - hit))
    details = usage.get("completion_tokens_details") or {}
    reasoning = _int(details.get("reasoning_tokens")) if isinstance(details, dict) else 0
    return DayUsage(requests=1, hit=hit, miss=miss,
                    output=_int(usage.get("completion_tokens")), reasoning=reasoning)


class UsageLog:
    """Per-day totals in a small JSON file. Thread-safe; every record is saved at once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._days: dict[str, DayUsage] = self._load()

    # --- recording ---------------------------------------------------------------------------
    def record(self, model: str, usage: dict, when: datetime | None = None) -> DayUsage:
        """Add one response. ``when`` is an aware or local-naive time (default: now)."""
        when = when or datetime.now().astimezone()
        if when.tzinfo is None:
            when = when.astimezone()  # naive = local time
        counts = usage_counts(usage)
        counts.cost = cost_usd(model, counts.hit, counts.miss, counts.output,
                               when.astimezone(UTC))
        self._add(counts, when)
        return counts

    def record_deepgram(self, model: str, seconds: float,
                        when: datetime | None = None) -> DayUsage:
        """Add one utterance transcribed by Deepgram (``seconds`` of audio sent)."""
        when = when or datetime.now().astimezone()
        if when.tzinfo is None:
            when = when.astimezone()
        seconds = max(0.0, float(seconds))
        counts = DayUsage(dg_requests=1, dg_seconds=seconds,
                          dg_cost=deepgram_cost_usd(model, seconds))
        self._add(counts, when)
        return counts

    def _add(self, counts: DayUsage, when: datetime) -> None:
        key = when.astimezone().date().isoformat()  # the local day
        with self._lock:
            self._days.setdefault(key, DayUsage()).add(counts)
            self._prune(when.astimezone().date())
            self._save()

    # --- queries -----------------------------------------------------------------------------
    def last_days(self, n: int = 30, today: date | None = None) -> list[tuple[date, DayUsage]]:
        """n consecutive days ending today (oldest first); days without use are zeros."""
        today = today or date.today()
        with self._lock:
            out = []
            for i in range(n - 1, -1, -1):
                d = today - timedelta(days=i)
                day = self._days.get(d.isoformat())
                out.append((d, DayUsage(**asdict(day)) if day else DayUsage()))
            return out

    def totals(self, n: int = 30, today: date | None = None) -> tuple[DayUsage, DayUsage]:
        """(last n days, today)."""
        days = self.last_days(n, today)
        total = DayUsage()
        for _, d in days:
            total.add(d)
        return total, days[-1][1]

    def first_day(self) -> date | None:
        with self._lock:
            return date.fromisoformat(min(self._days)) if self._days else None

    # --- storage -----------------------------------------------------------------------------
    def _prune(self, today: date) -> None:
        cutoff = (today - timedelta(days=KEEP_DAYS)).isoformat()
        for key in [k for k in self._days if k < cutoff]:
            del self._days[key]

    def _load(self) -> dict[str, DayUsage]:
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            self._set_aside(e)
            return {}
        days: dict[str, DayUsage] = {}
        names = {f.name for f in fields(DayUsage)}
        for key, value in (raw.get("days") or {}).items() if isinstance(raw, dict) else []:
            try:
                date.fromisoformat(key)
            except (TypeError, ValueError):
                continue
            if not isinstance(value, dict):
                continue
            day = DayUsage()
            for name in names & value.keys():
                try:
                    setattr(day, name, _float(value[name]) if name in _FLOAT_FIELDS
                            else _int(value[name]))
                except (TypeError, ValueError):
                    pass
            days[key] = day
        return days

    def _set_aside(self, error: Exception) -> None:
        bad = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
        log.warning("usage: unreadable log (%s), starting a new one", type(error).__name__)
        try:
            os.replace(self.path, bad)
        except OSError:
            pass

    def _save(self) -> None:
        data = {"version": 1, "days": {k: asdict(v) for k, v in sorted(self._days.items())}}
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".usage-", suffix=".tmp", dir=self.path.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as f:
                    json.dump(data, f, indent=1)
                os.replace(tmp, self.path)
            except BaseException:
                Path(tmp).unlink(missing_ok=True)
                raise
        except OSError as e:
            log.warning("usage: could not save the log (%s)", type(e).__name__)
