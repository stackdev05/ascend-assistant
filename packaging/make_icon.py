"""Draw the app icon (a speech bubble) and write src/interview_assistant/assets/app.ico.

Run once after changing the design: python packaging/make_icon.py
The .ico holds PNG images at the usual Windows sizes (Vista+ ICO format).
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path

from PySide6.QtCore import QBuffer, QByteArray, QIODevice, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QGuiApplication, QImage, QPainter, QPainterPath

SIZES = (16, 20, 24, 32, 40, 48, 64, 128, 256)
OUT = Path(__file__).resolve().parents[1] / "src" / "interview_assistant" / "assets" / "app.ico"


def draw(size: int) -> QImage:
    img = QImage(size, size, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    s = size / 256
    # bubble
    body = QRectF(16 * s, 28 * s, 224 * s, 164 * s)
    path = QPainterPath()
    path.addRoundedRect(body, 48 * s, 48 * s)
    tail = QPainterPath()
    tail.moveTo(QPointF(64 * s, 180 * s))
    tail.lineTo(QPointF(52 * s, 236 * s))
    tail.lineTo(QPointF(118 * s, 186 * s))
    tail.closeSubpath()
    path = path.united(tail)
    p.fillPath(path, QColor("#4f8cff"))
    # three "typing" dots
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#ffffff"))
    r = max(1.2, 17 * s)
    for x in (78, 128, 178):
        p.drawEllipse(QPointF(x * s, 110 * s), r, r)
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
