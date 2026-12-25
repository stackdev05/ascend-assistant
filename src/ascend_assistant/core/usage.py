"""Local usage log: estimated cost per day of each paid service, for the 30-day chart.

Services: the AI providers (DeepSeek, Claude, Gemini) and Deepgram transcription. None of
them offers a usage history to a plain API key, so the app records the ``usage`` block that
ends every streamed AI response, and the length of each utterance sent to Deepgram. Only
counts, seconds and costs are stored, never any text or audio. Days are local calendar days.

Costs are estimates from the published list prices:
- DeepSeek: off-peak hours (decided in UTC) are half price, but Chinese public holidays
  (also off-peak) can't be detected.
- Claude: per model, with prompt-cache writes (1.25x input) and reads.
- Gemini: paid-tier prices; requests on the free tier really cost nothing.
- Deepgram: pay-as-you-go price per minute of audio, billed per second.
Requests stopped before the end report no usage, so they aren't counted.

File format, version 2: ``{"version": 2, "days": {"2026-12-17": {"claude": {...}}}}``.
Version 1 files (DeepSeek fields at the top of each day, Deepgram as ``dg_*``) still load.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

log = logging.getLogger(__name__)

KEEP_DAYS = 90
DEEPSEEK, CLAUDE, GEMINI, DEEPGRAM = "deepseek", "claude", "gemini", "deepgram"
SERVICES = (DEEPSEEK, CLAUDE, GEMINI, DEEPGRAM)
AI_SERVICES = (DEEPSEEK, CLAUDE, GEMINI)

# --- prices ----------------------------------------------------------------------------------
# DeepSeek, USD per 1M tokens at peak rates: (input cache hit, input cache miss, output).
# Source: api-docs.deepseek.com/quick_start/pricing (checked 2026-12-10).
PRICES = {
    "deepseek-flash": (0.006, 0.30, 1.20),
    "deepseek-v4-flash": (0.006, 0.30, 1.20),  # legacy name, billed as flash
    "deepseek-v4-pro": (0.044, 1.32, 3.96),
}
DEFAULT_PRICE_MODEL = "deepseek-flash"
OFF_PEAK_FACTOR = 0.5
PEAK_HOURS_UTC = ((1, 4), (6, 10))  # [start, end) hours, Monday-Friday

# Claude, USD per 1M tokens: (input, cache write, cache read, output). Cache writes are 1.25x
# input (5-minute cache). Source: Anthropic's model price table (checked 2026-12-17).
CLAUDE_PRICES = {
    "claude-opus-5-5": (4.00, 5.00, 0.20, 20.00),
    "claude-sonnet-5-5": (2.00, 2.50, 0.10, 10.00),
    "claude-haiku-5-5": (0.10, 0.125, 0.01, 0.50),  # prompts up to 100k tokens
}

# Gemini paid tier, USD per 1M tokens: [(valid from, (input, cached input, output)), ...],
# newest last; output includes thinking. Source: aistudio.google.com/docs/pricing
# (checked 2026-12-17; gemini-3.8-flash rises on 2027-01-01).
GEMINI_PRICES = {
    "gemini-3.8-flash": ((None, (0.75, 0.075, 3.75)),
                         (date(2027, 1, 1), (1.50, 0.15, 7.50))),
    "gemini-4-hydrogen": ((None, (1.50, 0.075, 7.50)),),
    "gemini-4-neon": ((None, (3.00, 0.15, 15.00)),),
    "gemini-4-carbon": ((None, (4.00, 0.20, 20.00)),),
    "gemini-3.5-flash-lite": ((None, (0.30, 0.03, 2.50)),),
}
GEMINI_DEFAULT_PRICE_MODEL = "gemini-3.8-flash"

# Deepgram pre-recorded, pay as you go, USD per minute of audio (billed per second).
# Source: deepgram.com/pricing (checked 2026-12-17; listed as promo pricing). Nova-2 prices
# aren't published any more, so its models are priced as nova-3 and flagged as estimated.
DEEPGRAM_PRICES = {"nova-3": 0.0043}
DEEPGRAM_DEFAULT_PRICE_MODEL = "nova-3"


def price_for(model: str) -> tuple[tuple[float, float, float], bool]:
    """DeepSeek (prices, estimated): an unknown model is priced as flash and flagged."""
    if model in PRICES:
        return PRICES[model], False
    return PRICES["deepseek-v4-pro" if "pro" in model else DEFAULT_PRICE_MODEL], True


def is_peak(when_utc: datetime) -> bool:
    if when_utc.weekday() >= 5:
        return False
    return any(start <= when_utc.hour < end for start, end in PEAK_HOURS_UTC)


def cost_usd(model: str, hit: int, miss: int, output: int, when_utc: datetime) -> float:
    """DeepSeek cost of one response."""
    (p_hit, p_miss, p_out), _ = price_for(model)
    factor = 1.0 if is_peak(when_utc) else OFF_PEAK_FACTOR
    return (hit * p_hit + miss * p_miss + output * p_out) * factor / 1_000_000


def claude_price_for(model: str) -> tuple[tuple[float, float, float, float], bool]:
    """(prices, estimated): an unknown model is priced by its family name, else as Opus."""
    if model in CLAUDE_PRICES:
        return CLAUDE_PRICES[model], False
    family = "haiku" if "haiku" in model else "sonnet" if "sonnet" in model else "opus"
    return CLAUDE_PRICES[f"claude-{family}-5-5"], True


def gemini_price_for(model: str, day: date) -> tuple[tuple[float, float, float], bool]:
    """(prices on that day, estimated): an unknown model is priced as the default Flash."""
    entries = GEMINI_PRICES.get(model)
    estimated = entries is None
    entries = entries or GEMINI_PRICES[GEMINI_DEFAULT_PRICE_MODEL]
    prices = entries[0][1]
    for start, p in entries:
        if start is None or day >= start:
            prices = p
    return prices, estimated


def deepgram_price_for(model: str) -> tuple[float, bool]:
    """(USD per minute, estimated): a model without a published price is priced as nova-3."""
    if model in DEEPGRAM_PRICES:
        return DEEPGRAM_PRICES[model], False
    return DEEPGRAM_PRICES[DEEPGRAM_DEFAULT_PRICE_MODEL], True


def deepgram_cost_usd(model: str, seconds: float) -> float:
    return max(0.0, seconds) / 60 * deepgram_price_for(model)[0]


# --- counts ----------------------------------------------------------------------------------
@dataclass
class ServiceUsage:
    """One service's totals for a day (or a range of days)."""

    requests: int = 0  # AI responses, or utterances sent to Deepgram
    input: int = 0  # input tokens not read from a cache (Claude: cache writes included)
    cached: int = 0  # input tokens read from the provider's cache
    output: int = 0  # output tokens, reasoning included
    reasoning: int = 0
    seconds: float = 0.0  # audio sent (Deepgram)
    cost: float = 0.0  # USD, estimated

    @property
    def tokens(self) -> int:
        return self.input + self.cached + self.output

    def add(self, other: ServiceUsage) -> None:
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))


_FLOAT_FIELDS = {"seconds", "cost"}


@dataclass
class DayUsage:
    services: dict[str, ServiceUsage] = field(default_factory=dict)

    def get(self, service: str) -> ServiceUsage:
        """That service's totals (zeros if it wasn't used)."""
        return self.services.get(service) or ServiceUsage()

    def add_service(self, service: str, counts: ServiceUsage) -> None:
        self.services.setdefault(service, ServiceUsage()).add(counts)

    def add(self, other: DayUsage) -> None:
        for service, counts in other.services.items():
            self.add_service(service, counts)

    def copy(self) -> DayUsage:
        return DayUsage({k: ServiceUsage(**asdict(v)) for k, v in self.services.items()})

    @property
    def total_cost(self) -> float:
        return sum(s.cost for s in self.services.values())

    @property
    def any_requests(self) -> bool:
        return any(s.requests for s in self.services.values())


def _int(value) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _float(value) -> float:
    try:
        number = float(value or 0)
    except (TypeError, ValueError):
        return 0.0
    return number if 0 < number < float("inf") else 0.0


def _details(usage: dict, key: str) -> dict:
    value = usage.get(key)
    return value if isinstance(value, dict) else {}


def openai_counts(usage: dict) -> ServiceUsage:
    """An OpenAI-style ``usage`` block (DeepSeek, Gemini) -> counts; odd fields tolerated.

    DeepSeek reports cache hits and misses itself; Gemini reports cached tokens in
    ``prompt_tokens_details`` and may count its thinking apart from ``completion_tokens``
    (then ``total_tokens`` includes it), so the reasoning is added to the output."""
    prompt = _int(usage.get("prompt_tokens"))
    cached = _int(usage.get("prompt_cache_hit_tokens")) or _int(
        _details(usage, "prompt_tokens_details").get("cached_tokens"))
    miss = (_int(usage.get("prompt_cache_miss_tokens")) if "prompt_cache_miss_tokens" in usage
            else max(0, prompt - cached))
    reasoning = _int(_details(usage, "completion_tokens_details").get("reasoning_tokens"))
    output = _int(usage.get("completion_tokens"))
    if reasoning and _int(usage.get("total_tokens")) >= prompt + output + reasoning:
        output += reasoning  # thinking was reported outside completion_tokens
    return ServiceUsage(requests=1, input=miss, cached=cached, output=output,
                        reasoning=reasoning)


def usage_counts(usage: dict) -> ServiceUsage:
    """Kept for the DeepSeek wording used across the code: same as openai_counts."""
    return openai_counts(usage)


def claude_counts(usage: dict) -> tuple[ServiceUsage, int]:
    """Claude's ``usage`` -> (counts, cache-write tokens). Output includes thinking."""
    written = _int(usage.get("cache_creation_input_tokens"))
    counts = ServiceUsage(requests=1, input=_int(usage.get("input_tokens")) + written,
                          cached=_int(usage.get("cache_read_input_tokens")),
                          output=_int(usage.get("output_tokens")))
    return counts, written


def priced(service: str, model: str, usage: dict, when: datetime) -> ServiceUsage:
    """One AI response's counts with its estimated cost. ``when`` is aware."""
    if service == CLAUDE:
        counts, written = claude_counts(usage)
        (p_in, p_write, p_read, p_out), _ = claude_price_for(model)
        counts.cost = ((counts.input - written) * p_in + written * p_write
                       + counts.cached * p_read + counts.output * p_out) / 1_000_000
        return counts
    counts = openai_counts(usage)
    if service == GEMINI:
        (p_in, p_cached, p_out), _ = gemini_price_for(model, when.astimezone().date())
        counts.cost = (counts.input * p_in + counts.cached * p_cached
                       + counts.output * p_out) / 1_000_000
    else:
        counts.cost = cost_usd(model, counts.cached, counts.input, counts.output,
                               when.astimezone(UTC))
    return counts


# --- the log ---------------------------------------------------------------------------------
class UsageLog:
    """Per-day totals in a small JSON file. Thread-safe; every record is saved at once."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._days: dict[str, DayUsage] = self._load()

    # --- recording ---------------------------------------------------------------------------
    def record(self, service: str, model: str, usage: dict,
               when: datetime | None = None) -> ServiceUsage:
        """Add one AI response. ``when`` is an aware or local-naive time (default: now)."""
        when = _aware(when)
        service = service if service in AI_SERVICES else DEEPSEEK
        counts = priced(service, model, usage, when)
        self._add(service, counts, when)
        return counts

    def record_deepgram(self, model: str, seconds: float,
                        when: datetime | None = None) -> ServiceUsage:
        """Add one utterance transcribed by Deepgram (``seconds`` of audio sent)."""
        when = _aware(when)
        seconds = max(0.0, float(seconds))
        counts = ServiceUsage(requests=1, seconds=seconds,
                              cost=deepgram_cost_usd(model, seconds))
        self._add(DEEPGRAM, counts, when)
        return counts

    def _add(self, service: str, counts: ServiceUsage, when: datetime) -> None:
        key = when.astimezone().date().isoformat()  # the local day
        with self._lock:
            self._days.setdefault(key, DayUsage()).add_service(service, counts)
            self._prune(when.astimezone().date())
            self._save()

    # --- queries -----------------------------------------------------------------------------
    def last_days(self, n: int = 30, today: date | None = None) -> list[tuple[date, DayUsage]]:
        """n consecutive days ending today (oldest first); days without use are empty."""
        today = today or date.today()
        with self._lock:
            out = []
            for i in range(n - 1, -1, -1):
                d = today - timedelta(days=i)
                day = self._days.get(d.isoformat())
                out.append((d, day.copy() if day else DayUsage()))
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
        for key, value in (raw.get("days") or {}).items() if isinstance(raw, dict) else []:
            try:
                date.fromisoformat(key)
            except (TypeError, ValueError):
                continue
            if isinstance(value, dict):
                days[key] = _parse_day(value)
        return days

    def _set_aside(self, error: Exception) -> None:
        bad = self.path.with_name(f"{self.path.name}.bad-{time.strftime('%Y%m%d-%H%M%S')}")
        log.warning("usage: unreadable log (%s), starting a new one", type(error).__name__)
        try:
            os.replace(self.path, bad)
        except OSError:
            pass

    def _save(self) -> None:
        data = {"version": 2, "days": {
            k: {s: asdict(c) for s, c in sorted(v.services.items())}
            for k, v in sorted(self._days.items())}}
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


def _aware(when: datetime | None) -> datetime:
    when = when or datetime.now().astimezone()
    return when.astimezone() if when.tzinfo is None else when  # naive = local time


def _parse_service(value: dict) -> ServiceUsage:
    counts = ServiceUsage()
    for name in {f.name for f in fields(ServiceUsage)} & value.keys():
        setattr(counts, name, _float(value[name]) if name in _FLOAT_FIELDS
                else _int(value[name]))
    return counts


def _parse_day(value: dict) -> DayUsage:
    day = DayUsage()
    if any(isinstance(value.get(s), dict) for s in SERVICES):  # version 2
        for service in SERVICES:
            if isinstance(value.get(service), dict):
                day.services[service] = _parse_service(value[service])
        return day
    # version 1: DeepSeek at the top level, Deepgram as dg_*
    deepseek = _parse_service({"requests": value.get("requests"), "input": value.get("miss"),
                               "cached": value.get("hit"), "output": value.get("output"),
                               "reasoning": value.get("reasoning"),
                               "cost": value.get("cost")})
    deepgram = _parse_service({"requests": value.get("dg_requests"),
                               "seconds": value.get("dg_seconds"),
                               "cost": value.get("dg_cost")})
    for service, counts in ((DEEPSEEK, deepseek), (DEEPGRAM, deepgram)):
        if counts.requests or counts.cost or counts.tokens or counts.seconds:
            day.services[service] = counts
    return day
