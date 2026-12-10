"""The single Settings panel: one scrollable dialog, sections stacked top to bottom.

Each section implements load(settings) / apply(settings) / reset_defaults(). The panel edits
a copy of the settings; Save emits saved(Settings) with the edited copy, Cancel discards it.
Later phases replace the placeholder sections with real ones.
"""

from __future__ import annotations

import copy

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..config import paths
from ..config.defaults import APP_DISPLAY_NAME, DEFAULT_SYSTEM_PROMPT
from ..config.settings import Settings


class Section(QWidget):
    title = ""

    def load(self, settings: Settings) -> None: ...

    def apply(self, settings: Settings) -> None: ...

    def reset_defaults(self) -> None: ...


class PlaceholderSection(Section):
    def __init__(self, title: str, note: str) -> None:
        super().__init__()
        self.title = title
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lbl = QLabel(note)
        lbl.setObjectName("muted")
        lbl.setWordWrap(True)
        lay.addWidget(lbl)


class PromptSection(Section):
    title = "System Prompt"

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Instructions sent to DeepSeek with every request, before the transcript. "
                      "Add your background (role, projects, résumé highlights) here for more "
                      "personal suggestions.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        self.editor = QPlainTextEdit()
        self.editor.setMinimumHeight(180)
        reset = QPushButton("Reset to default")
        reset.clicked.connect(self.reset_defaults)
        row = QHBoxLayout()
        row.addStretch(1)
        row.addWidget(reset)
        lay.addWidget(hint)
        lay.addWidget(self.editor)
        lay.addLayout(row)

    def load(self, settings: Settings) -> None:
        self.editor.setPlainText(settings.llm.system_prompt)

    def apply(self, settings: Settings) -> None:
        text = self.editor.toPlainText().strip()
        settings.llm.system_prompt = text or DEFAULT_SYSTEM_PROMPT

    def reset_defaults(self) -> None:
        self.editor.setPlainText(DEFAULT_SYSTEM_PROMPT)


class AboutSection(Section):
    title = "About"

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(QLabel(f"{APP_DISPLAY_NAME} {__version__}"))
        note = QLabel("Audio is transcribed locally and never saved. Only the transcript text "
                      "is sent to DeepSeek, and only when you ask for a suggestion.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        lay.addWidget(note)
        row = QHBoxLayout()
        for label, folder in (("Open log folder", paths.logs_dir()),
                              ("Open model folder", paths.models_dir())):
            b = QPushButton(label)
            b.clicked.connect(lambda _=False, f=folder: self._open(f))
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)

    @staticmethod
    def _open(folder) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


class SettingsPanel(QDialog):
    saved = Signal(object)  # Settings

    def __init__(self, settings: Settings, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self._settings = copy.deepcopy(settings)

        self.sections: list[Section] = [
            PlaceholderSection("API", "DeepSeek API key, model and Test Connection are added "
                                      "in a later build."),
            PromptSection(),
            PlaceholderSection("Audio", "Microphone and call-audio device selection is added "
                                        "in a later build."),
            PlaceholderSection("Hotkeys", "Global shortcut customization is added in a later "
                                          "build."),
            PlaceholderSection("Display & Privacy", "Privacy mode, always-on-top, opacity, "
                                                    "font size and compact mode are added in a "
                                                    "later build."),
            AboutSection(),
        ]

        body = QWidget()
        body_lay = QVBoxLayout(body)
        body_lay.setContentsMargins(14, 4, 14, 14)
        body_lay.setSpacing(8)
        for sec in self.sections:
            header = QLabel(sec.title)
            header.setObjectName("sectionHeader")
            body_lay.addWidget(header)
            body_lay.addWidget(sec)
            sec.load(self._settings)
        body_lay.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(body)

        footer = QHBoxLayout()
        footer.setContentsMargins(14, 8, 14, 12)
        restore = QPushButton("Restore Defaults")
        cancel = QPushButton("Cancel")
        save = QPushButton("Save")
        save.setObjectName("primary")
        save.setDefault(True)
        restore.clicked.connect(self._restore_defaults)
        cancel.clicked.connect(self.reject)
        save.clicked.connect(self._save)
        footer.addWidget(restore)
        footer.addStretch(1)
        footer.addWidget(cancel)
        footer.addWidget(save)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(scroll, 1)
        lay.addLayout(footer)

        size = settings.window.settings_panel_size
        self.resize(QSize(*size) if len(size) == 2 else QSize(520, 640))

    def _restore_defaults(self) -> None:
        for sec in self.sections:
            sec.reset_defaults()

    def _save(self) -> None:
        for sec in self.sections:
            sec.apply(self._settings)
        self._settings.window.settings_panel_size = [self.width(), self.height()]
        self.saved.emit(self._settings)
        self.accept()
