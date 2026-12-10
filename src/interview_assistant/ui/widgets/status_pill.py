"""Colored status dot + label; tooltip lists each component check."""

from __future__ import annotations

from html import escape

from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QWidget

from ...core.health import HealthReport, Status
from ..theme import STATUS_COLORS


class ElidedLabel(QLabel):
    """Single-line label that shrinks with '…' instead of clipping mid-word."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setMinimumWidth(0)

    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt override
        p = QPainter(self)
        p.setPen(self.palette().color(self.foregroundRole()))
        text = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideRight,
                                             self.width())
        p.drawText(self.rect(), int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
                   text)


class StatusPill(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self._dot = QLabel()
        self._dot.setFixedSize(10, 10)
        self._text = QLabel()
        self._text.setObjectName("statusText")
        self._detail = ElidedLabel()
        self._detail.setObjectName("muted")
        lay.addWidget(self._dot)
        lay.addWidget(self._text)
        lay.addWidget(self._detail, 1)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.report: HealthReport | None = None
        self.set_report(HealthReport(Status.INITIALIZING))

    def set_report(self, report: HealthReport) -> None:
        if report == self.report:
            return
        self.report = report
        color = STATUS_COLORS[report.status]
        self._dot.setStyleSheet(f"background-color: {color}; border-radius: 5px;")
        self._text.setText(report.status.value)
        self._text.setStyleSheet(f"color: {color};")
        self._detail.setText(report.message)
        rows = "".join(
            f"<tr><td>{'✓' if c.ok else '✗'}</td><td>{escape(c.name)}</td>"
            f"<td style='color:#8b8e96'>{escape(c.detail)}</td></tr>"
            for c in report.checks
        )
        msg = f" — {escape(report.message)}" if report.message else ""
        self.setToolTip(f"<b>{report.status.value}</b>{msg}<table>{rows}</table>")
