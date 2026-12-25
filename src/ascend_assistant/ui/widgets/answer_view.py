"""Suggested-answer panel with throttled Markdown rendering for streamed text."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTextBrowser, QVBoxLayout, QWidget

from ..theme import ContentFont

RENDER_INTERVAL_MS = 50
CURSOR = " ▍"
NO_SUGGESTION = "no suggestion (no new question?)"


class AnswerView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        head = QHBoxLayout()
        self._title = title = QLabel("Suggested answer")
        title.setObjectName("panelTitle")
        self._state = QLabel("")
        self._state.setObjectName("muted")
        self._state.hide()  # shown only while it says something ("generating…")
        head.addWidget(title)
        head.addStretch(1)
        head.addWidget(self._state)
        lay.addLayout(head)

        self._error = QLabel()
        self._error.setObjectName("errorBanner")
        self._error.setWordWrap(True)
        self._error.hide()
        lay.addWidget(self._error)

        self._browser = QTextBrowser()
        self._browser.setOpenExternalLinks(False)
        self._browser.setOpenLinks(False)
        self._browser.setPlaceholderText(
            "Press Suggest for an answer")  # short: placeholders don't wrap
        lay.addWidget(self._browser, 1)
        self._font = ContentFont(self._browser, on_restored=self._rerender)

        self._text = ""
        self._streaming = False
        self._dirty = False
        self._timer = QTimer(self)
        self._timer.setInterval(RENDER_INTERVAL_MS)
        self._timer.timeout.connect(self._render)

    # --- streaming API -------------------------------------------------------------------
    def begin(self) -> None:
        self._text = ""
        self._streaming = True
        self._dirty = True
        self._error.hide()
        self._set_state("generating…")
        self._timer.start()

    def append_delta(self, delta: str) -> None:
        if delta:
            self._text += delta
            self._dirty = True

    def finish(self) -> None:
        self._streaming = False
        self._timer.stop()
        self._set_state("")
        self._dirty = True
        self._render()

    def show_no_suggestion(self) -> None:
        """The AI answered with nothing: a quiet note, not an error."""
        self.finish()
        self._set_state(NO_SUGGESTION)

    def show_error(self, message: str) -> None:
        self._streaming = False
        self._timer.stop()
        self._set_state("")
        self._error.setText(message)
        self._error.show()
        self._dirty = True
        self._render()

    def clear(self) -> None:
        self._timer.stop()
        self._streaming = False
        self._text = ""
        self._set_state("")
        self._error.hide()
        self._browser.clear()
        self._dirty = False

    def set_content_font_size(self, point_size: int) -> None:
        """The answer text follows the Font size setting; Markdown headings scale from it."""
        if self._font.set(point_size):
            self._rerender()

    def content_font_size(self) -> int:
        return self._browser.font().pointSize()

    def _rerender(self) -> None:
        if self._text:
            self._dirty = True
            self._render()

    def set_title_visible(self, visible: bool) -> None:
        """Compact mode hides the "Suggested answer" title to save a line."""
        self._title.setVisible(visible)

    def _set_state(self, text: str) -> None:
        self._state.setText(text)
        self._state.setVisible(bool(text))

    def set_placeholder(self, text: str) -> None:
        self._browser.setPlaceholderText(text)

    def plain_text(self) -> str:
        return self._text

    @property
    def streaming(self) -> bool:
        return self._streaming

    # --- internals ------------------------------------------------------------------------
    def _render(self) -> None:
        if not self._dirty:
            return
        self._dirty = False
        bar = self._browser.verticalScrollBar()
        at_bottom = bar.value() >= bar.maximum() - 4
        self._browser.setMarkdown(self._text + (CURSOR if self._streaming else ""))
        if at_bottom:
            bar.setValue(bar.maximum())
