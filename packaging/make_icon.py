"""Render the app icon and write src/ascend_assistant/assets/app.ico.

The design is in logo.svg, and in logo-small.svg for the sizes too small to show its detail.
Run once after changing either: python packaging/make_icon.py
The .ico holds PNG images at the usual Windows sizes (Vista+ ICO format).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, Qt
from PySide6.QtGui import QGuiApplication, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
SMALL_MAX = 32  # up to this size, logo-small.svg is used
HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "src" / "ascend_assistant" / "assets" / "app.ico"


def draw(size: int) -> QImage:
    source = HERE / ("logo-small.svg" if size <= SMALL_MAX else "logo.svg")
    svg = QSvgRenderer(str(source))
    if not svg.isValid():
        raise SystemExit(f"cannot read {source}")
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    svg.render(p)
    p.end()
    return img


def png_bytes(img: QImage) -> bytes:
    data = QByteArray()
    buf = QBuffer(data)
    buf.open(QIODevice.OpenModeFlag.WriteOnly)
    img.save(buf, "PNG")
    return bytes(data.data())


def main() -> None:
    QGuiApplication(sys.argv)
    pngs = [png_bytes(draw(n)) for n in SIZES]
    header = struct.pack("<HHH", 0, 1, len(SIZES))
    offset = 6 + 16 * len(SIZES)
    entries, blobs = b"", b""
    for n, png in zip(SIZES, pngs, strict=True):
        dim = 0 if n >= 256 else n  # 0 means 256 in the ICO directory
        entries += struct.pack("<BBBBHHII", dim, dim, 0, 0, 1, 32, len(png), offset)
        offset += len(png)
        blobs += png
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(header + entries + blobs)
    print(f"wrote {OUT} ({OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
