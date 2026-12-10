"""The single Settings panel: one scrollable dialog, sections stacked top to bottom.

Each section implements load(settings) / apply(settings) / reset_defaults(). The panel edits
a copy of the settings; Save emits saved(Settings) with the edited copy, Cancel discards it.
Later phases replace the placeholder sections with real ones.
"""

from __future__ import annotations

import copy
import os

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..audio.capture import SourceState
from ..config import paths
from ..config.defaults import (
    APP_DISPLAY_NAME,
    ASR_MODELS,
    DEFAULT_ASR_MODEL,
    DEFAULT_SYSTEM_PROMPT,
)
from ..config.settings import Settings
from .widgets.level_meter import LevelMeter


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


class AudioSection(Section):
    title = "Audio"

    def __init__(self, capture=None) -> None:
        super().__init__()
        self._capture = capture
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)

        hint = QLabel("Call audio is the speakers or headset your meeting app plays through. "
                      "Use headphones so the microphone doesn't pick up the interviewer.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)

        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.mic_combo = QComboBox()
        self.loop_combo = QComboBox()
        self.mic_meter = LevelMeter("Microphone level")
        self.loop_meter = LevelMeter("Call audio level")
        self.mic_state = QLabel()
        self.loop_state = QLabel()
        for lbl in (self.mic_state, self.loop_state):
            lbl.setObjectName("muted")
            lbl.setWordWrap(True)
        for row, (label, combo, meter, state) in enumerate((
            ("Microphone (You)", self.mic_combo, self.mic_meter, self.mic_state),
            ("Call audio (Interviewer)", self.loop_combo, self.loop_meter, self.loop_state),
        )):
            combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
            combo.setMinimumContentsLength(20)
            grid.addWidget(QLabel(label), row * 2, 0)
            grid.addWidget(combo, row * 2, 1)
            grid.addWidget(meter, row * 2, 2)
            grid.addWidget(state, row * 2 + 1, 1, 1, 2)
        lay.addLayout(grid)

        self.keepalive = QCheckBox("Keep call-audio capture active during silence (recommended)")
        self.keepalive.setToolTip("Plays inaudible silence on the call-audio device so Windows "
                                  "keeps delivering audio; lets the app detect disconnects.")
        lay.addWidget(self.keepalive)

        row = QHBoxLayout()
        note = QLabel("Meters show the devices currently in use. Changes apply on Save.")
        note.setObjectName("muted")
        note.setWordWrap(True)
        refresh = QPushButton("Refresh devices")
        refresh.setEnabled(capture is not None)
        refresh.clicked.connect(self._refresh)
        row.addWidget(note, 1)
        row.addWidget(refresh)
        lay.addLayout(row)

        self._mic_value = ""
        self._loop_value = ""
        if capture is not None:
            capture.devices_changed.connect(self._on_devices_changed)
            capture.status_changed.connect(self._show_status)
            capture.level.connect(self._on_level)
            self._show_status()

    # Section API
    def load(self, settings: Settings) -> None:
        self._mic_value = settings.audio.mic_device
        self._loop_value = settings.audio.loopback_device
        self.keepalive.setChecked(settings.audio.keepalive)
        self._repopulate()

    def apply(self, settings: Settings) -> None:
        settings.audio.mic_device = self.mic_combo.currentData() or ""
        settings.audio.loopback_device = self.loop_combo.currentData() or ""
        settings.audio.keepalive = self.keepalive.isChecked()

    def reset_defaults(self) -> None:
        self._mic_value = self._loop_value = ""
        self.keepalive.setChecked(True)
        self._repopulate()

    # internals
    def _refresh(self) -> None:
        self._capture.refresh()

    def _on_devices_changed(self) -> None:
        self._remember_selection()  # keep an unsaved choice across reconnects
        self._repopulate()

    def _remember_selection(self) -> None:
        if self.mic_combo.count():
            self._mic_value = self.mic_combo.currentData() or ""
        if self.loop_combo.count():
            self._loop_value = self.loop_combo.currentData() or ""

    def _repopulate(self) -> None:
        devs = self._capture.devices() if self._capture is not None else None
        _fill(self.mic_combo, devs.mics if devs else (), devs.default_mic if devs else None,
              self._mic_value)
        _fill(self.loop_combo, devs.renders if devs else (),
              devs.default_render if devs else None, self._loop_value)

    def _show_status(self) -> None:
        st = self._capture.status()
        for src, label, meter in (("mic", self.mic_state, self.mic_meter),
                                  ("loopback", self.loop_state, self.loop_meter)):
            s = st[src]
            text = f"In use: {s.device} — {s.state.value}" if s.device else s.state.value
            if s.fell_back:
                text += " (saved device not found; using Windows default)"
            if s.error and s.state is not SourceState.RUNNING:
                text += f" — {s.error}"
            label.setText(text)
            meter.set_active(s.state is SourceState.RUNNING)

    def _on_level(self, source: str, db: float) -> None:
        (self.mic_meter if source == "mic" else self.loop_meter).set_level_db(db)


def _fill(combo: QComboBox, names, default: str | None, selected: str) -> None:
    combo.blockSignals(True)
    combo.clear()
    combo.addItem(f"Windows default ({default})" if default else "Windows default", "")
    for name in names:
        combo.addItem(name, name)
    if selected and selected not in names:
        combo.addItem(f"{selected} (not connected)", selected)
    combo.setCurrentIndex(max(0, combo.findData(selected)))
    combo.blockSignals(False)


MODEL_LABELS = {
    "small.en": "small.en — most accurate (≈2 s per sentence)",
    "base.en": "base.en — fastest (≈0.6 s per sentence)",
}


class TranscriptionSection(Section):
    title = "Transcription"

    def __init__(self, transcription=None) -> None:
        super().__init__()
        self._service = transcription
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        self.model_combo = QComboBox()
        for name in ASR_MODELS:
            self.model_combo.addItem(MODEL_LABELS.get(name, name), name)
        self.pause_ms = QSpinBox()
        self.pause_ms.setRange(300, 1500)
        self.pause_ms.setSingleStep(50)
        self.pause_ms.setSuffix(" ms")
        self.pause_ms.setToolTip("How long a speaker must pause before the line is "
                                 "transcribed. Shorter = faster lines, but sentences may split.")
        self.threads = QSpinBox()
        self.threads.setRange(1, max(1, min(16, os.cpu_count() or 4)))
        self.threads.setToolTip("CPU threads for speech recognition. 4 is plenty; more barely "
                                "helps.")
        for row, (label, widget) in enumerate((("Speech model", self.model_combo),
                                               ("End-of-sentence pause", self.pause_ms),
                                               ("CPU threads", self.threads))):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(widget, row, 1)
        lay.addLayout(grid)

        self.state = QLabel()
        self.state.setObjectName("muted")
        self.state.setWordWrap(True)
        lay.addWidget(self.state)
        if transcription is not None:
            transcription.status_changed.connect(self._show_status)
            self._show_status()

    def load(self, settings: Settings) -> None:
        a = settings.asr
        self.model_combo.setCurrentIndex(max(0, self.model_combo.findData(a.model)))
        self.pause_ms.setValue(a.endpoint_silence_ms)
        self.threads.setValue(a.cpu_threads)

    def apply(self, settings: Settings) -> None:
        settings.asr.model = self.model_combo.currentData() or DEFAULT_ASR_MODEL
        settings.asr.endpoint_silence_ms = self.pause_ms.value()
        settings.asr.cpu_threads = self.threads.value()

    def reset_defaults(self) -> None:
        self.load(Settings())

    def _show_status(self) -> None:
        m = self._service.status().model
        text = f"Current: {m.name or '—'} — {m.state.value}"
        if m.progress is not None:
            text += f" {m.progress:.0%}"
        if m.error:
            text += f" ({m.error})"
        self.state.setText(text + ". Models download once and stay on this PC.")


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

    def __init__(self, settings: Settings, parent: QWidget | None = None,
                 capture=None, transcription=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self._settings = copy.deepcopy(settings)

        self.sections: list[Section] = [
            PlaceholderSection("API", "DeepSeek API key, model and Test Connection are added "
                                      "in a later build."),
            PromptSection(),
            AudioSection(capture),
            TranscriptionSection(transcription),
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
