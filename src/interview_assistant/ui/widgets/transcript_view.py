"""Live transcript: timestamped, colored by speaker, capped length, smart auto-scroll."""

from __future__ import annotations

from datetime import datetime
from html import escape

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QPlainTextEdit, QWidget

from ..theme import COLORS

MAX_LINES = 2000
SPEAKERS = {"mic": ("You", COLORS["you"]), "loopback": ("Interviewer", COLORS["interviewer"])}


class TranscriptView(QPlainTextEdit):
    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(MAX_LINES)
        self.setPlaceholderText("Live transcript appears here…")
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)

    def append_segment(self, source: str, started_at: datetime, text: str) -> None:
        label, color = SPEAKERS.get(source, (source, COLORS["text"]))
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self.appendHtml(
            f"<span style='color:{COLORS['muted']}'>{started_at:%H:%M:%S}</span>&nbsp;&nbsp;"
            f"<span style='color:{color};font-weight:600'>{label}:</span> "
            f"<span>{escape(text)}</span>"
        )
        if at_bottom:  # don't yank the view while the user reads older lines
            bar.setValue(bar.maximum())

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt override
        menu = self.createStandardContextMenu()
        menu.addSeparator()
        act = menu.addAction("Clear transcript")
        act.setEnabled(not self.document().isEmpty())
        act.triggered.connect(self.clear_requested.emit)
        menu.exec(event.globalPos())
        menu.deleteLater()
