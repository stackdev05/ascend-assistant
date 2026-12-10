"""Audio activity indicator: a Lucide icon inside a ring that glows green with the level.

Input is the PEAK level in dBFS (~20 updates/s), mapped over a speech range (FLOOR_DB..
TOP_DB) so normal speech glows clearly and loud speech fully. The glow rises instantly and
fades smoothly (FALL_PER_S). States:
  silent   gray ring, muted icon
  sound    ring and soft halo turn green, brighter with the level
  down     red ring and the crossed-out icon (e.g. mic-off): the stream is not delivering
"""

from __future__ import annotations

import time

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import QSizePolicy, QWidget

from .. import icons
from ..theme import COLORS

FLOOR_DB = -50.0
TOP_DB = -6.0
FALL_PER_S = 2.0  # full glow fades in 0.5 s
SIZE = 26
ICON = 14
RING = 2.0


def level_fraction(dbfs: float) -> float:
    """dBFS peak -> 0..1 glow."""
    if dbfs <= FLOOR_DB:
        return 0.0
    return min(1.0, (dbfs - FLOOR_DB) / (TOP_DB - FLOOR_DB))


def _mix(a: str, b: str, t: float) -> QColor:
    ca, cb = QColor(a), QColor(b)
    t = max(0.0, min(1.0, t))
    return QColor(round(ca.red() + (cb.red() - ca.red()) * t),
                  round(ca.green() + (cb.green() - ca.green()) * t),
                  round(ca.blue() + (cb.blue() - ca.blue()) * t))


class LevelMeter(QWidget):
    def __init__(self, label: str, icon: str = "mic", off_icon: str | None = None,
                 parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._icon = icon
        self._off_icon = off_icon or {"mic": "mic-off", "volume-2": "volume-x"}.get(icon, icon)
        self._level = 0.0  # 0..1 displayed glow
        self._last = time.monotonic()
        self._active = False
        self.setToolTip(label)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    @property
    def level(self) -> float:
        return self._level

    @property
    def active(self) -> bool:
        return self._active

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(SIZE, SIZE)

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return self.sizeHint()

    def set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            if not active:
                self._level = 0.0
            self.update()

    def set_level_db(self, dbfs: float, now: float | None = None) -> None:
        now = time.monotonic() if now is None else now
        dt = max(0.0, min(0.5, now - self._last))
        self._last = now
        target = level_fraction(dbfs)
        new = target if target >= self._level else max(target, self._level - FALL_PER_S * dt)
        if abs(new - self._level) > 1e-3:
            self._level = new
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        c = QPointF(self.width() / 2, self.height() / 2)
        r = min(self.width(), self.height()) / 2 - 3
        lvl = self._level if self._active else 0.0

        if self._active and lvl > 0.05:  # soft halo outside the ring
            halo = QColor(COLORS["meter_low"])
            halo.setAlphaF(0.12 + 0.33 * lvl)
            p.setPen(QPen(halo, 3.0 + 2.0 * lvl))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawEllipse(c, r + 1.0, r + 1.0)

        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(COLORS["panel"]))
        p.drawEllipse(c, r, r)

        if not self._active:
            ring, icon, icon_color = QColor(COLORS["meter_high"]), self._off_icon, "meter_high"
        else:
            ring = _mix(COLORS["meter_off"], COLORS["meter_low"], lvl * 1.4)
            icon = self._icon
            icon_color = "text" if lvl > 0.15 else "muted"
        p.setPen(QPen(ring, RING))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawEllipse(c, r, r)

        pix = icons.pixmap(icon, icon_color, ICON * 2)
        p.drawPixmap(QRectF(c.x() - ICON / 2, c.y() - ICON / 2, ICON, ICON), pix,
                     QRectF(pix.rect()))
