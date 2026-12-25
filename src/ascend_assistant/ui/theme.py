"""Dark theme loader and shared colors."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QTimer
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication, QWidget

from ..core.health import Status

COLORS = {
    "bg": "#1e1f22",
    "panel": "#2b2d31",
    "border": "#3a3c42",
    "text": "#dcdde1",
    "muted": "#8b8e96",
    "accent": "#4f8cff",
    "you": "#4fc3f7",  # cyan
    "interviewer": "#ffb74d",  # amber
    "meter_low": "#3ecf6e",
    "meter_mid": "#f0b429",
    "meter_high": "#ef5350",
    "meter_off": "#44474e",
}

STATUS_COLORS = {
    Status.LISTENING: "#3ecf6e",  # green
    Status.INITIALIZING: "#5b9cff",  # blue
    Status.PAUSED: "#f0b429",  # amber
    Status.CONFIG_REQUIRED: "#ff8a3d",  # orange
    Status.ERROR: "#ef5350",  # red
}

_QSS_FILE = Path(__file__).with_name("theme.qss")

# Windows 11's UI font; its "Text" optical size is cut for 9-12 pt. Segoe UI on Windows 10.
FONT_FAMILIES = ["Segoe UI Variable Text", "Segoe UI"]
UI_FONT_PT = 10  # everything except the transcript and the answer (those follow the setting)


def ui_font(point_size: int = UI_FONT_PT) -> QFont:
    font = QFont()
    font.setFamilies(FONT_FAMILIES)
    font.setPointSize(point_size)
    font.setHintingPreference(QFont.HintingPreference.PreferNoHinting)
    return font


def content_font(point_size: int) -> QFont:
    """Font for the transcript and the suggested answer, at the user's chosen size."""
    return ui_font(point_size)


class ContentFont(QObject):
    """Keeps a text view at the content font size.

    A style re-polish resets a font set with setFont() back to the UI font (10 pt). Windows
    triggers one on a theme change (dark mode, accent color, display scaling), and so does
    applying the style sheet again. When that happens the size is put back, then
    ``on_restored`` runs (the answer re-renders its Markdown, whose headings scale from it).
    """

    def __init__(self, widget: QWidget, on_restored: Callable[[], None] | None = None) -> None:
        super().__init__(widget)
        self._widget = widget
        self._point_size: int | None = None
        self._on_restored = on_restored
        self._pending = False
        widget.installEventFilter(self)

    @property
    def point_size(self) -> int:
        return self._point_size or self._widget.font().pointSize()

    def set(self, point_size: int) -> bool:
        """Use this size from now on; False if it is already the one shown."""
        same = point_size == self._point_size and self._widget.font().pointSize() == point_size
        self._point_size = point_size
        if same:
            return False
        self._widget.setFont(content_font(point_size))
        return True

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override
        if (obj is self._widget and event.type() == QEvent.Type.FontChange
                and self._point_size is not None and not self._pending
                and self._widget.font().pointSize() != self._point_size):
            self._pending = True
            # once Qt has finished its own font update; skipped if the view is gone by then
            QTimer.singleShot(0, self, self._restore)
        return False

    def _restore(self) -> None:
        self._pending = False
        if self._point_size is None or self._widget.font().pointSize() == self._point_size:
            return
        self._widget.setFont(content_font(self._point_size))
        if self._on_restored is not None:
            self._on_restored()


def apply_theme(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    for role, color in (
        (QPalette.ColorRole.Window, COLORS["bg"]),
        (QPalette.ColorRole.WindowText, COLORS["text"]),
        (QPalette.ColorRole.Base, COLORS["panel"]),
        (QPalette.ColorRole.AlternateBase, COLORS["bg"]),
        (QPalette.ColorRole.Text, COLORS["text"]),
        (QPalette.ColorRole.Button, "#2f3136"),
        (QPalette.ColorRole.ButtonText, COLORS["text"]),
        (QPalette.ColorRole.Highlight, "#3d5a99"),
        (QPalette.ColorRole.HighlightedText, "#ffffff"),
        (QPalette.ColorRole.ToolTipBase, COLORS["panel"]),
        (QPalette.ColorRole.ToolTipText, COLORS["text"]),
        (QPalette.ColorRole.PlaceholderText, COLORS["muted"]),
        (QPalette.ColorRole.Link, COLORS["accent"]),
    ):
        pal.setColor(role, QColor(color))
    app.setPalette(pal)

    app.setFont(ui_font())

    try:
        app.setStyleSheet(_QSS_FILE.read_text(encoding="utf-8"))
    except OSError:
        pass  # Fusion + palette alone is still a usable dark theme
