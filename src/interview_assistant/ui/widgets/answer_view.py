"""Suggested-answer panel with throttled Markdown rendering for streamed text."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTextBrowser, QVBoxLayout, QWidget

RENDER_INTERVAL_MS = 50
CURSOR = " ▍"


class AnswerView(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(4)

        head = QHBoxLayout()
        title = QLabel("Suggested answer")
        title.setObjectName("panelTitle")
        self._state = QLabel("")
        self._state.setObjectName("muted")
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
            "Press Suggest Answer (Ctrl+Shift+A) to generate a suggested answer.")
        lay.addWidget(self._browser, 1)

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
        self._state.setText("generating…")
        self._timer.start()

    def append_delta(self, delta: str) -> None:
        if delta:
            self._text += delta
            self._dirty = True

    def finish(self) -> None:
        self._streaming = False
        self._timer.stop()
        self._state.setText("")
        self._dirty = True
        self._render()

    def show_error(self, message: str) -> None:
        self._streaming = False
        self._timer.stop()
        self._state.setText("")
        self._error.setText(message)
        self._error.show()
        self._dirty = True
        self._render()

    def clear(self) -> None:
        self._timer.stop()
        self._streaming = False
        self._text = ""
        self._state.setText("")
        self._error.hide()
        self._browser.clear()
        self._dirty = False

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
