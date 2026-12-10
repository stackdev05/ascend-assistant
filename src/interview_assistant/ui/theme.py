"""Dark theme loader and shared colors."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import QApplication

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


def apply_theme(app: QApplication, font_size: int) -> None:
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

    font = QFont("Segoe UI")
    font.setPointSize(font_size)
    app.setFont(font)

    try:
        app.setStyleSheet(_QSS_FILE.read_text(encoding="utf-8"))
    except OSError:
        pass  # Fusion + palette alone is still a usable dark theme
