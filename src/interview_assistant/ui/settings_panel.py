"""The single Settings panel: one scrollable dialog, sections stacked top to bottom.

Each section implements load(settings) / apply(settings) / reset_defaults(). The panel edits
a copy of the settings; Save emits saved(Settings) with the edited copy, Cancel discards it.
"""

from __future__ import annotations

import copy
import os
import threading

from PySide6.QtCore import QSize, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QKeySequence
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QKeySequenceEdit,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .. import __version__
from ..audio.capture import SourceState
from ..config import paths, secrets
from ..config.defaults import (
    APP_DISPLAY_NAME,
    ASR_MODELS,
    DEEPSEEK_BASE_URL,
    DEFAULT_ASR_MODEL,
    DEFAULT_LLM_MODEL,
    DEFAULT_SYSTEM_PROMPT,
    HOTKEY_LABELS,
    KNOWN_LLM_MODELS,
)
from ..config.settings import LlmSettings, Settings
from ..core import hotkeys as hk
from ..core.health import Status
from ..llm.deepseek import DeepSeekClient, LlmError
from .theme import COLORS, STATUS_COLORS
from .widgets.level_meter import LevelMeter


class Section(QWidget):
    title = ""

    def load(self, settings: Settings) -> None: ...

    def apply(self, settings: Settings) -> None: ...

    def reset_defaults(self) -> None: ...


class ApiSection(Section):
    title = "API"
    _tested = Signal(object)  # (ok, message, models) from the test thread

    def __init__(self, llm=None) -> None:
        super().__init__()
        self._llm = llm
        self._original_key = ""
        self._base_url = DEEPSEEK_BASE_URL
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("sk-…")
        self.show_key = QCheckBox("Show")
        self.show_key.toggled.connect(lambda on: self.key_edit.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        key_row = QHBoxLayout()
        key_row.addWidget(self.key_edit, 1)
        key_row.addWidget(self.show_key)

        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        self.context_min = QSpinBox()
        self.context_min.setRange(1, 60)
        self.context_min.setSuffix(" min")
        self.context_min.setToolTip("How much of the recent transcript is sent with each "
                                    "request. More context costs more tokens.")
        grid.addWidget(QLabel("API key"), 0, 0)
        grid.addLayout(key_row, 0, 1)
        grid.addWidget(QLabel("Model"), 1, 0)
        grid.addWidget(self.model_combo, 1, 1)
        grid.addWidget(QLabel("Transcript sent"), 2, 0)
        grid.addWidget(self.context_min, 2, 1)
        lay.addLayout(grid)

        row = QHBoxLayout()
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._test)
        self.result = QLabel()
        self.result.setWordWrap(True)
        row.addWidget(self.test_btn)
        row.addWidget(self.result, 1)
        lay.addLayout(row)
        hint = QLabel("The key is stored in Windows Credential Manager, never in settings "
                      "files or logs. Answers need credit on your DeepSeek account.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        self._tested.connect(self._show_result)

    def load(self, settings: Settings) -> None:
        self._original_key = secrets.get_api_key() or ""
        self.key_edit.setText(self._original_key)
        self._base_url = settings.llm.base_url
        self._set_models([settings.llm.model], settings.llm.model)
        self.context_min.setValue(settings.llm.context_minutes)

    def apply(self, settings: Settings) -> None:
        settings.llm.model = self.model_combo.currentText().strip() or DEFAULT_LLM_MODEL
        settings.llm.context_minutes = self.context_min.value()
        key = self.key_edit.text().strip()
        if key != self._original_key:
            secrets.set_api_key(key)  # empty = remove
            self._original_key = key

    def reset_defaults(self) -> None:  # the key is deliberately kept
        self._set_models([], DEFAULT_LLM_MODEL)
        self.context_min.setValue(LlmSettings().context_minutes)

    def _set_models(self, models: list[str], selected: str) -> None:
        names = list(dict.fromkeys([*models, *KNOWN_LLM_MODELS, selected]))
        self.model_combo.clear()
        self.model_combo.addItems(names)
        self.model_combo.setCurrentText(selected)

    def _test(self) -> None:
        key = self.key_edit.text().strip()
        if not key:
            self._show_result((False, "Enter an API key first.", []))
            return
        self.test_btn.setEnabled(False)
        self.result.setStyleSheet(f"color: {COLORS['muted']}")
        self.result.setText("Testing…")
        factory = self._llm._factory if self._llm is not None else DeepSeekClient
        base_url = self._base_url

        def run() -> None:
            try:
                client = factory(key, base_url)
                models = client.list_models()
                bal = client.balance()
            except LlmError as e:
                outcome = (False, e.message, [])
            except Exception as e:  # noqa: BLE001
                outcome = (False, f"Test failed: {type(e).__name__}", [])
            else:
                msg = f"✓ Connected · {len(models)} models"
                if bal is not None:
                    msg += f" · balance {bal.text}"
                    if not bal.available:
                        msg += ". The balance is empty: answers will fail until you add credit."
                outcome = (True, msg, models) if bal is None or bal.available else (
                    None, msg, models)
            try:
                self._tested.emit(outcome)
            except RuntimeError:  # panel closed meanwhile
                pass

        threading.Thread(target=run, name="llm-test", daemon=True).start()

    def _show_result(self, outcome) -> None:
        ok, msg, models = outcome
        self.test_btn.setEnabled(True)
        color = {True: STATUS_COLORS[Status.LISTENING], None: STATUS_COLORS[Status.PAUSED],
                 False: STATUS_COLORS[Status.ERROR]}[ok]
        self.result.setStyleSheet(f"color: {color}")
        self.result.setText(msg if ok is not False else f"✗ {msg}")
        if models:
            self._set_models(models, self.model_combo.currentText().strip()
                             or DEFAULT_LLM_MODEL)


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


class HotkeysSection(Section):
    title = "Hotkeys"

    def __init__(self, hotkeys=None) -> None:
        super().__init__()
        self._manager = hotkeys
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        hint = QLabel("Work from any app, even while this window is hidden. Click a box and "
                      "press the new combination; use ✕ to turn a hotkey off.")
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        lay.addWidget(hint)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)
        self.edits: dict[str, QKeySequenceEdit] = {}
        self.problems: dict[str, QLabel] = {}
        for row, (action, label) in enumerate(HOTKEY_LABELS.items()):
            edit = QKeySequenceEdit()
            edit.setMaximumSequenceLength(1)
            edit.setClearButtonEnabled(True)
            edit.keySequenceChanged.connect(self._validate)
            problem = QLabel()
            problem.setStyleSheet(f"color: {STATUS_COLORS[Status.ERROR]}")
            problem.setWordWrap(True)
            problem.hide()
            grid.addWidget(QLabel(label), row * 2, 0)
            grid.addWidget(edit, row * 2, 1)
            grid.addWidget(problem, row * 2 + 1, 1)
            self.edits[action] = edit
            self.problems[action] = problem
        lay.addLayout(grid)

    def load(self, settings: Settings) -> None:
        for action, edit in self.edits.items():
            edit.blockSignals(True)
            edit.setKeySequence(QKeySequence.fromString(
                settings.hotkeys.get(action, ""), QKeySequence.SequenceFormat.PortableText))
            edit.blockSignals(False)
        self._validate()

    def apply(self, settings: Settings) -> None:
        for action, text in self.values().items():
            settings.hotkeys[action] = text

    def reset_defaults(self) -> None:
        self.load(Settings())

    def values(self) -> dict[str, str]:
        return {a: e.keySequence().toString(QKeySequence.SequenceFormat.PortableText)
                for a, e in self.edits.items()}

    def _validate(self) -> None:
        values = self.values()
        owners: dict[str, str] = {}
        for action, text in values.items():
            problem = ""
            if text:
                try:
                    hk.parse(text)
                except hk.HotkeyError as e:
                    problem = str(e)
                if not problem and text in owners:
                    problem = f"same as “{HOTKEY_LABELS[owners[text]]}”"
                if not problem and self._manager is not None:
                    problem = self._manager.is_available(text, own_action=action)
                owners.setdefault(text, action)
            label = self.problems[action]
            label.setText(problem)
            label.setVisible(bool(problem))

    def has_problems(self) -> bool:
        return any(lbl.text() for lbl in self.problems.values())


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


class DisplaySection(Section):
    title = "Display"

    def __init__(self) -> None:
        super().__init__()
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        grid = QGridLayout()
        grid.setColumnStretch(1, 1)

        self.font_size = QSpinBox()
        self.font_size.setRange(8, 20)
        self.font_size.setSuffix(" pt")
        self.on_top = QCheckBox("Keep the full window on top of other apps")
        self.compact = QCheckBox("Compact window")
        self.compact.setToolTip("Small window, always on top: the answer plus the last few "
                                "transcript lines. Also switched by the ⤡ button.")
        self.opacity = QSlider(Qt.Orientation.Horizontal)
        self.opacity.setRange(30, 100)
        self.opacity.setSingleStep(5)
        self.opacity.setPageStep(10)
        self.opacity_lbl = QLabel()
        self.opacity_lbl.setMinimumWidth(self.opacity_lbl.fontMetrics().horizontalAdvance("100%")
                                         + 4)
        self.opacity.valueChanged.connect(lambda v: self.opacity_lbl.setText(f"{v}%"))
        opacity_row = QHBoxLayout()
        opacity_row.addWidget(self.opacity, 1)
        opacity_row.addWidget(self.opacity_lbl)

        grid.addWidget(QLabel("Font size"), 0, 0)
        grid.addWidget(self.font_size, 0, 1)
        grid.addWidget(self.on_top, 1, 0, 1, 2)
        grid.addWidget(self.compact, 2, 0, 1, 2)
        grid.addWidget(QLabel("Compact opacity"), 3, 0)
        grid.addLayout(opacity_row, 3, 1)
        lay.addLayout(grid)

    def load(self, settings: Settings) -> None:
        d = settings.display
        self.font_size.setValue(d.font_size)
        self.on_top.setChecked(d.always_on_top)
        self.compact.setChecked(d.compact_mode)
        self.opacity.setValue(round(d.opacity * 100))
        self.opacity_lbl.setText(f"{self.opacity.value()}%")

    def apply(self, settings: Settings) -> None:
        d = settings.display
        d.font_size = self.font_size.value()
        d.always_on_top = self.on_top.isChecked()
        d.compact_mode = self.compact.isChecked()
        d.opacity = self.opacity.value() / 100

    def reset_defaults(self) -> None:
        self.load(Settings())


class SettingsPanel(QDialog):
    saved = Signal(object)  # Settings

    def __init__(self, settings: Settings, parent: QWidget | None = None,
                 capture=None, transcription=None, llm=None, hotkeys=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setModal(True)
        self._settings = copy.deepcopy(settings)

        self.sections: list[Section] = [
            ApiSection(llm),
            PromptSection(),
            AudioSection(capture),
            TranscriptionSection(transcription),
            HotkeysSection(hotkeys),
            DisplaySection(),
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
