"""Live transcript as speaker turns: colored by speaker, capped length, smart auto-scroll.

Consecutive lines from the same speaker form one turn: the time and the speaker name are
shown once, and later lines continue the same paragraph. A new turn starts when the speaker
changes or the same speaker resumes after more than TURN_GAP_S. Lines are kept in speech
order: a line that arrives late (a mic line held back by the echo check) is inserted where
it belongs, which re-renders the view (rare and cheap).
"""

from __future__ import annotations

import bisect
import math
from datetime import datetime
from html import escape

from PySide6.QtCore import Signal
from PySide6.QtGui import QResizeEvent, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import QPlainTextEdit, QWidget

from ..theme import COLORS, content_font

MAX_SEGMENTS = 2000
TURN_GAP_S = 60.0
SPEAKERS = {"mic": ("You", COLORS["you"]), "loopback": ("Them", COLORS["interviewer"])}

Line = tuple[datetime, str, str]  # (started_at, source, text)


def group_turns(lines: list[Line]) -> list[tuple[datetime, str, list[str]]]:
    """Time-ordered lines -> [(turn start, source, [texts])]."""
    turns: list[tuple[datetime, str, list[str]]] = []
    prev: Line | None = None
    for line in lines:
        if prev is not None and continues(prev, line):
            turns[-1][2].append(line[2])
        else:
            turns.append((line[0], line[1], [line[2]]))
        prev = line
    return turns


def continues(prev: Line, line: Line) -> bool:
    return prev[1] == line[1] and (line[0] - prev[0]).total_seconds() <= TURN_GAP_S


class TranscriptView(QPlainTextEdit):
    clear_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setMaximumBlockCount(MAX_SEGMENTS)
        self.setPlaceholderText("Live transcript appears here…")
        self.setLineWrapMode(QPlainTextEdit.LineWrapMode.WidgetWidth)
        self._lines: list[Line] = []
        self._timestamps = True

    def set_content_font_size(self, point_size: int) -> None:
        """The transcript text follows the Font size setting (the rest of the UI does not)."""
        if self.font().pointSize() == point_size:
            return
        self.setFont(content_font(point_size))
        self._render_all()
        self.scroll_to_end()

    def height_for_lines(self, lines: int) -> int:
        """Widget height that shows exactly `lines` text lines (frame, padding, margins)."""
        self.ensurePolished()
        chrome = 2 * self.frameWidth() + 2 * math.ceil(self.document().documentMargin())
        line = self.fontMetrics().lineSpacing() + 1  # a text block is one pixel taller
        return lines * line + chrome + 2

    def set_show_timestamps(self, on: bool) -> None:
        if on != self._timestamps:
            self._timestamps = on
            self._render_all()
            self.scroll_to_end()

    def append_segment(self, source: str, started_at: datetime, text: str) -> None:
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        line: Line = (started_at, source, text)
        if self._lines and started_at < self._lines[-1][0]:
            bisect.insort(self._lines, line, key=lambda x: x[0])
            self._trim()
            self._render_all()
        else:
            joins = bool(self._lines) and continues(self._lines[-1], line)
            self._lines.append(line)
            if self._trim():
                self._render_all()
            elif joins:
                self._continue_turn(text)
            else:
                self.appendHtml(self._turn_html(started_at, source, [text]))
        if at_bottom:  # don't yank the view while the user reads older lines
            bar.setValue(bar.maximum())

    def clear(self) -> None:
        self._lines.clear()
        super().clear()

    def scroll_to_end(self) -> None:
        bar = self.verticalScrollBar()
        bar.setValue(bar.maximum())

    # --- rendering --------------------------------------------------------------------------
    def _trim(self) -> bool:
        if len(self._lines) <= MAX_SEGMENTS:
            return False
        del self._lines[: len(self._lines) - MAX_SEGMENTS]
        return True

    def _turn_html(self, started_at: datetime, source: str, texts: list[str]) -> str:
        label, color = SPEAKERS.get(source, (source, COLORS["text"]))
        stamp = (f"<span style='color:{COLORS['muted']}'>{started_at:%H:%M:%S}</span>&nbsp;&nbsp;"
                 if self._timestamps else "")
        return (f"{stamp}<span style='color:{color};font-weight:600'>{label}:</span> "
                f"<span>{escape(' '.join(texts))}</span>")

    def _continue_turn(self, text: str) -> None:
        cursor = QTextCursor(self.document())
        cursor.movePosition(QTextCursor.MoveOperation.End)
        cursor.insertText(" " + text, QTextCharFormat())  # plain text color

    def _render_all(self) -> None:
        self.setUpdatesEnabled(False)
        try:
            super().clear()
            for started_at, source, texts in group_turns(self._lines):
                self.appendHtml(self._turn_html(started_at, source, texts))
        finally:
            self.setUpdatesEnabled(True)

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt override
        # Following the live end? Stay there when the view is resized (splitter drag,
        # window resize); someone reading older lines keeps their place.
        bar = self.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 1
        super().resizeEvent(event)
        if at_bottom:
            bar.setValue(bar.maximum())

    def contextMenuEvent(self, event) -> None:  # noqa: N802 - Qt override
        menu = self.createStandardContextMenu()
        menu.addSeparator()
        act = menu.addAction("Clear transcript")
        act.setEnabled(not self.document().isEmpty())
        act.triggered.connect(self.clear_requested.emit)
        menu.exec(event.globalPos())
        menu.deleteLater()
