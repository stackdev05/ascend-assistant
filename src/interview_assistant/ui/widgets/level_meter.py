"""Compact segmented audio level meter (RMS dBFS in, ~20 Hz repaint, peak-style decay)."""

from __future__ import annotations

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from ..theme import COLORS

FLOOR_DB = -60.0
SEGMENTS = 8
DECAY_PER_UPDATE = 0.08  # fraction of full scale per update


class LevelMeter(QWidget):
    def __init__(self, label: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._level = 0.0  # 0..1 displayed
        self._active = False
        self.setToolTip(label)
        self.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt override
        return QSize(SEGMENTS * 7, 12)

    def set_active(self, active: bool) -> None:
        if active != self._active:
            self._active = active
            if not active:
                self._level = 0.0
            self.update()

    def set_level_db(self, dbfs: float) -> None:
        target = 0.0 if dbfs <= FLOOR_DB else min(1.0, (dbfs - FLOOR_DB) / -FLOOR_DB)
        new = target if target > self._level else max(target, self._level - DECAY_PER_UPDATE)
        if abs(new - self._level) > 1e-3:
            self._level = new
            self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        w = self.width() / SEGMENTS
        lit = round(self._level * SEGMENTS)
        for i in range(SEGMENTS):
            if not self._active or i >= lit:
                color = COLORS["meter_off"]
            elif i < SEGMENTS * 0.6:
                color = COLORS["meter_low"]
            elif i < SEGMENTS * 0.85:
                color = COLORS["meter_mid"]
            else:
                color = COLORS["meter_high"]
            p.setBrush(QColor(color))
            p.drawRoundedRect(QRectF(i * w + 1, 1, w - 2, self.height() - 2), 2, 2)
