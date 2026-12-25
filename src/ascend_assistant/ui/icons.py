"""Lucide icons (ISC license, assets/icons/), tinted to the theme and rendered crisp.

    icon("copy")                      # theme text color, 16 px
    icon("sparkles", "#ffffff")       # any hex color
    icon("mic", "muted", size=14)     # or a COLORS key

The SVGs use stroke="currentColor"; it is replaced with the requested color and rendered
with QtSvg at 1x and 2x, so icons stay sharp on high-DPI screens. Disabled buttons get a
dimmed copy automatically. Results are cached.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

from PySide6.QtCore import QByteArray, QRectF, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from .theme import COLORS

ICON_DIR = Path(__file__).resolve().parents[1] / "assets" / "icons"
DISABLED_COLOR = COLORS["meter_off"]


def names() -> list[str]:
    return sorted(p.stem for p in ICON_DIR.glob("*.svg"))


@cache
def _svg(name: str) -> str:
    path = ICON_DIR / f"{name}.svg"
    if not path.is_file():
        raise KeyError(f"no icon {name!r} in {ICON_DIR}")
    return path.read_text(encoding="utf-8")


def _color(color: str) -> str:
    return COLORS.get(color, color)


@cache
def pixmap(name: str, color: str = "text", size: int = 16) -> QPixmap:
    svg = _svg(name).replace("currentColor", _color(color))
    renderer = QSvgRenderer(QByteArray(svg.encode("utf-8")))
    img = QImage(size, size, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    renderer.render(p, QRectF(0, 0, size, size))
    p.end()
    return QPixmap.fromImage(img)


@cache
def icon(name: str, color: str = "text", size: int = 16) -> QIcon:
    ic = QIcon()
    for scale in (1, 2):
        n = size * scale
        ic.addPixmap(pixmap(name, color, n), QIcon.Mode.Normal)
        ic.addPixmap(pixmap(name, color, n), QIcon.Mode.Active)
        ic.addPixmap(pixmap(name, DISABLED_COLOR, n), QIcon.Mode.Disabled)
    return ic
