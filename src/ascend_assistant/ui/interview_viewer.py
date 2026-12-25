"""Read-only view of a saved interview (its Markdown, rendered), from Settings → Interviews."""

from __future__ import annotations

import subprocess
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices, QTextCursor, QTextDocument
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from . import icons
from .theme import content_font

MAX_VIEW_BYTES = 5 * 1024 * 1024  # bigger files open in the default app instead
VIEWER_SIZE = (720, 640)


def open_in_default_app(path: Path) -> bool:
    return QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))


def show_in_folder(path: Path) -> None:
    """Explorer with the file selected (just the folder if the file is gone)."""
    if path.is_file():
        subprocess.Popen(["explorer", f"/select,{path}"])  # noqa: S603, S607 - fixed program
    elif path.parent.is_dir():
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path.parent)))


def space_headings(doc: QTextDocument) -> None:
    """Qt's Markdown renders headings with no gap above them; give sections room."""
    doc.setDocumentMargin(14)
    cursor = QTextCursor(doc)
    block = doc.begin()
    first = True
    while block.isValid():
        fmt = block.blockFormat()
        level = fmt.headingLevel()
        if level:
            fmt.setTopMargin(0 if first else (18 if level <= 2 else 10))
            fmt.setBottomMargin(6)
            cursor.setPosition(block.position())
            cursor.setBlockFormat(fmt)
        first = False
        block = block.next()


def read_for_view(path: Path) -> tuple[str | None, str | None]:
    """(markdown, None) or (None, why it can't be shown here)."""
    try:
        if path.stat().st_size > MAX_VIEW_BYTES:
            return None, "This file is too large to show here. Open it in the default app."
        return path.read_text(encoding="utf-8", errors="replace"), None
    except FileNotFoundError:
        return None, "The file is missing: it was moved or deleted outside the app."
    except OSError as e:
        return None, f"Couldn't read the file: {e.strerror or e}"


class InterviewViewer(QDialog):
    def __init__(self, path: Path, font_size: int = 10, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.path = path
        self.setWindowTitle(path.stem)
        self.resize(*VIEWER_SIZE)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 12, 14, 12)
        lay.setSpacing(10)

        self.browser = QTextBrowser()
        self.browser.setOpenExternalLinks(True)
        self.browser.setFont(content_font(font_size))
        self.message = QLabel()
        self.message.setObjectName("muted")
        self.message.setWordWrap(True)
        text, error = read_for_view(path)
        if text is not None:
            self.browser.setMarkdown(text)
            space_headings(self.browser.document())
            self.message.hide()
        else:
            self.message.setText(error or "")
            self.browser.hide()
        lay.addWidget(self.browser, 1)
        lay.addWidget(self.message)
        if text is None:
            lay.addStretch(1)

        buttons = QHBoxLayout()
        self.open_btn = QPushButton(icons.icon("external-link"), "Open in default app")
        self.open_btn.clicked.connect(lambda: open_in_default_app(self.path))
        self.folder_btn = QPushButton(icons.icon("folder-open"), "Show in folder")
        self.folder_btn.clicked.connect(lambda: show_in_folder(self.path))
        self.close_btn = QPushButton("Close")
        self.close_btn.setDefault(True)
        self.close_btn.clicked.connect(self.accept)
        exists = path.is_file()
        self.open_btn.setEnabled(exists)
        for b in (self.open_btn, self.folder_btn, self.close_btn):
            b.setMinimumHeight(34)
        buttons.addWidget(self.open_btn)
        buttons.addWidget(self.folder_btn)
        buttons.addStretch(1)
        buttons.addWidget(self.close_btn)
        lay.addLayout(buttons)
