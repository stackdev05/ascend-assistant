"""Daily cost of one paid service for the last 30 days, drawn with QPainter.

The Usage page picks the service from a list; the chart shows that one series. Each service
keeps its own fixed color (blue DeepSeek, yellow Claude, aqua Gemini, orange Deepgram; in that
list order the neighbours pass the dataviz palette checks on the dark surface), so a series
looks the same wherever it appears. Bars are
at most 24 px wide with 4 px rounded tops and a square base; hairline solid gridlines at
clean dollar values; axis text in text colors; hovering a bar shows that day's numbers.
"""

from __future__ import annotations

import math
from datetime import date

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QSizePolicy, QToolTip, QWidget

from ...core.usage import AI_SERVICES, CLAUDE, DEEPGRAM, DEEPSEEK, GEMINI, DayUsage
from ..theme import COLORS

BAR_MAX_W = 24
BAR_GAP = 2  # surface gap between neighbouring bars
RADIUS = 4
LEFT_AXIS_W = 58
BOTTOM_AXIS_H = 22
TOP_PAD = 8
GRID_COLOR = QColor(COLORS["border"])
# (service id, name, color, hover color, what it measures), in the Usage page's list order
SERIES = ((DEEPSEEK, "DeepSeek", "#4f8cff", "#7aa8ff", "answers"),
          (CLAUDE, "Claude", "#d28e05", "#e8a93a", "answers"),
          (GEMINI, "Gemini", "#00a888", "#33c2a5", "answers"),
          (DEEPGRAM, "Deepgram", "#e76624", "#f08a55", "transcription"))
SERVICE_IDS = tuple(s[0] for s in SERIES)


def series_info(service: str) -> tuple[str, str, str, str, str]:
    return next((s for s in SERIES if s[0] == service), SERIES[0])


def nice_ticks(max_value: float, count: int = 4) -> list[float]:
    """0 and evenly spaced clean values (1, 2, 2.5 or 5 x 10^n) covering max_value."""
    if max_value <= 0:
        return [0.0]
    raw = max_value / count
    power = 10 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 2.5, 5, 10) if m * power >= raw)
    top = math.ceil(max_value / step - 1e-9) * step
    n = round(top / step)
    return [round(i * step, 10) for i in range(n + 1)]


def format_usd(value: float) -> str:
    """$0, $0.005, $0.0123, $0.25, $1.50, $12: two significant digits below a dollar."""
    if value <= 0:
        return "$0"
    if value >= 1:
        text = f"{value:.2f}"
        return "$" + (text[:-3] if text.endswith(".00") else text)
    decimals = min(5, max(2, -math.floor(math.log10(value)) + 2))
    whole, frac = f"{value:.{decimals}f}".split(".")
    frac = frac.rstrip("0").ljust(2, "0")
    return f"${whole}.{frac}"


def format_tokens(n: int) -> str:
    if n >= 1_000_000:
        return f"{n / 1_000_000:.1f}M tokens"
    if n >= 1_000:
        return f"{n / 1_000:.0f}k tokens"
    return f"{n} tokens"


def format_minutes(seconds: float) -> str:
    """Audio length: 45 s, 3.5 min, 42 min, 2.3 h."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    if seconds < 600:
        return f"{seconds / 60:.1f} min"
    if seconds < 6000:
        return f"{seconds / 60:.0f} min"
    return f"{seconds / 3600:.1f} h"


def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def series_cost(usage: DayUsage, service: str) -> float:
    return usage.get(service).cost


def series_count(usage: DayUsage, service: str) -> int:
    return usage.get(service).requests


def series_details(usage: DayUsage, service: str) -> str:
    """What the cost paid for: requests and tokens, or audio and sentences."""
    s = usage.get(service)
    if service in AI_SERVICES:
        return f"{_plural(s.requests, 'request')} · {format_tokens(s.tokens)}"
    return f"{format_minutes(s.seconds)} of audio · {_plural(s.requests, 'sentence')}"


def day_tooltip(day: date, usage: DayUsage, service: str = DEEPSEEK) -> str:
    when = f"{day:%a} {day.day} {day:%b}"
    if not series_count(usage, service):
        return f"{when}: no {series_info(service)[4]}"
    return f"{when}: {format_usd(series_cost(usage, service))} · {series_details(usage, service)}"


class UsageChart(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._days: list[tuple[date, DayUsage]] = []
        self._series = DEEPSEEK
        self._hover = -1
        self.setMouseTracking(True)
        self.setMinimumHeight(180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(520, 220)

    def set_days(self, days: list[tuple[date, DayUsage]]) -> None:
        self._days = list(days)
        self._hover = -1
        self.update()

    @property
    def series(self) -> str:
        return self._series

    def set_series(self, service: str) -> None:
        self._series = service if service in SERVICE_IDS else DEEPSEEK
        self._hover = -1
        self.update()

    def _value(self, usage: DayUsage) -> float:
        return series_cost(usage, self._series)

    # --- geometry (also used by tests) -------------------------------------------------------
    def plot_rect(self) -> QRectF:
        return QRectF(LEFT_AXIS_W, TOP_PAD, max(1, self.width() - LEFT_AXIS_W - 4),
                      max(1, self.height() - TOP_PAD - BOTTOM_AXIS_H))

    def ticks(self) -> list[float]:
        return nice_ticks(max((self._value(u) for _, u in self._days), default=0.0))

    def bar_rects(self) -> list[QRectF]:
        """One rect per day (zero height for days without cost)."""
        if not self._days:
            return []
        plot = self.plot_rect()
        top = self.ticks()[-1] or 1.0
        slot = plot.width() / len(self._days)
        width = max(2.0, min(BAR_MAX_W, slot - BAR_GAP))
        rects = []
        for i, (_, u) in enumerate(self._days):
            value = self._value(u)
            h = plot.height() * (value / top) if value > 0 else 0.0
            x = plot.left() + i * slot + (slot - width) / 2
            rects.append(QRectF(x, plot.bottom() - h, width, h))
        return rects

    def index_at(self, x: float) -> int:
        plot = self.plot_rect()
        if not self._days or not plot.left() <= x <= plot.right():
            return -1
        return min(len(self._days) - 1, int((x - plot.left()) / (plot.width() / len(self._days))))

    @property
    def has_data(self) -> bool:
        return any(series_count(u, self._series) for _, u in self._days)

    # --- painting ----------------------------------------------------------------------------
    def paintEvent(self, event) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        plot = self.plot_rect()
        small = QFont(self.font())
        small.setPointSizeF(max(7.5, self.font().pointSizeF() - 1))
        p.setFont(small)
        fm = p.fontMetrics()
        muted = QColor(COLORS["muted"])

        ticks = self.ticks() if self.has_data else [0.0]
        top = ticks[-1] or 1.0
        for value in ticks:
            y = round(plot.bottom() - plot.height() * value / top) + 0.5
            p.setPen(QPen(GRID_COLOR, 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(muted)
            label = format_usd(value)
            p.drawText(QRectF(0, y - fm.height() / 2, LEFT_AXIS_W - 8, fm.height()),
                       Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, label)

        if not self.has_data:
            p.setPen(muted)
            _id, name, _color, _hover, what = series_info(self._series)
            p.drawText(plot, Qt.AlignmentFlag.AlignCenter, f"No {name} {what} recorded yet")
            return

        p.setPen(Qt.PenStyle.NoPen)
        _id, _name, color, hover, _what = series_info(self._series)
        for i, rect in enumerate(self.bar_rects()):
            if rect.height() <= 0:
                continue
            p.setBrush(QColor(hover if i == self._hover else color))
            p.drawPath(_bar_path(rect))

        # Date labels: today on the right, then every 7 days back (they never collide).
        p.setPen(muted)
        slot = plot.width() / len(self._days)
        last = len(self._days) - 1
        for i in range(last, -1, -7):
            day = self._days[i][0]
            text = "Today" if i == last else f"{day.day} {day:%b}"
            cx = plot.left() + (i + 0.5) * slot
            w = fm.horizontalAdvance(text) + 4
            x = min(max(cx - w / 2, plot.left()), self.width() - w)
            p.drawText(QRectF(x, plot.bottom() + 4, w, BOTTOM_AXIS_H - 4),
                       Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop, text)

    # --- hover -------------------------------------------------------------------------------
    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        i = self.index_at(event.position().x())
        if i != self._hover:
            self._hover = i
            self.update()
        if i >= 0:
            day, usage = self._days[i]
            QToolTip.showText(event.globalPosition().toPoint(),
                              day_tooltip(day, usage, self._series), self)
        else:
            QToolTip.hideText()

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._hover = -1
        self.update()
        super().leaveEvent(event)


def _bar_path(rect: QRectF) -> QPainterPath:
    """Rounded top corners, square at the baseline."""
    r = min(RADIUS, rect.width() / 2, rect.height())
    path = QPainterPath()
    path.moveTo(rect.left(), rect.bottom())
    path.lineTo(rect.left(), rect.top() + r)
    path.quadTo(rect.left(), rect.top(), rect.left() + r, rect.top())
    path.lineTo(rect.right() - r, rect.top())
    path.quadTo(rect.right(), rect.top(), rect.right(), rect.top() + r)
    path.lineTo(rect.right(), rect.bottom())
    path.closeSubpath()
    return path
