"""Main window: status header, transcript / answer splitter, action buttons.

The window only renders state and emits intent signals; app.py owns the behaviour.
"""

from __future__ import annotations

from PySide6.QtCore import QByteArray, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..config.defaults import APP_DISPLAY_NAME
from ..config.settings import WindowState
from ..core.health import HealthReport
from .widgets.answer_view import AnswerView
from .widgets.level_meter import LevelMeter
from .widgets.status_pill import StatusPill
from .widgets.transcript_view import TranscriptView


class MainWindow(QMainWindow):
    suggest_requested = Signal()
    regenerate_requested = Signal()
    clear_answer_requested = Signal()
    clear_transcript_requested = Signal()
    pause_toggled = Signal(bool)  # True = paused
    privacy_toggled = Signal(bool)
    settings_requested = Signal()
    closing = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_DISPLAY_NAME)
        self.setMinimumSize(340, 360)
        self.resize(460, 720)

        root = QWidget()
        lay = QVBoxLayout(root)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)
        self.setCentralWidget(root)

        # --- header: status, meters, privacy badge ---
        head = QHBoxLayout()
        head.setSpacing(8)
        self.status_pill = StatusPill()
        head.addWidget(self.status_pill, 1)
        self.mic_meter = LevelMeter("Microphone (You)")
        self.sys_meter = LevelMeter("Call audio (Interviewer)")
        for icon, meter in (("🎤", self.mic_meter), ("🔊", self.sys_meter)):
            lbl = QLabel(icon)
            lbl.setToolTip(meter.toolTip())
            head.addWidget(lbl)
            head.addWidget(meter)
        self.privacy_btn = QPushButton()
        self.privacy_btn.setObjectName("privacyBadge")
        self.privacy_btn.setCheckable(True)
        self.privacy_btn.setToolTip("Presentation privacy mode: compact, on top, translucent")
        self.privacy_btn.toggled.connect(self._on_privacy_toggled)
        head.addWidget(self.privacy_btn)
        lay.addLayout(head)

        # --- splitter: transcript (top) / answer (bottom) ---
        self.transcript = TranscriptView()
        self.transcript.clear_requested.connect(self.clear_transcript_requested)
        self.answer = AnswerView()
        self.splitter = QSplitter(Qt.Orientation.Vertical)
        self.splitter.setChildrenCollapsible(False)
        self.splitter.addWidget(self.transcript)
        self.splitter.addWidget(self.answer)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 1)
        lay.addWidget(self.splitter, 1)

        # --- action buttons ---
        btns = QHBoxLayout()
        btns.setSpacing(6)
        self.suggest_btn = QPushButton("Suggest Answer")
        self.suggest_btn.setObjectName("primary")
        self.regen_btn = QPushButton("Regenerate")
        self.copy_btn = QPushButton("Copy")
        self.clear_btn = QPushButton("Clear")
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.setCheckable(True)
        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setToolTip("Settings")
        self.settings_btn.setFixedWidth(36)
        self.pause_btn.setText("Resume")  # size for the longer label, then show the real one
        for b in (self.suggest_btn, self.regen_btn, self.copy_btn, self.clear_btn,
                  self.pause_btn):
            b.setMinimumWidth(b.sizeHint().width())  # labels never clip
            btns.addWidget(b)
        self.pause_btn.setText("Pause")
        btns.addStretch(1)
        btns.addWidget(self.settings_btn)
        lay.addLayout(btns)

        self.suggest_btn.clicked.connect(self.suggest_requested)
        self.regen_btn.clicked.connect(self.regenerate_requested)
        self.clear_btn.clicked.connect(self.clear_answer_requested)
        self.copy_btn.clicked.connect(self._copy_answer)
        self.pause_btn.toggled.connect(self._on_pause_toggled)
        self.settings_btn.clicked.connect(self.settings_requested)

        self._set_privacy_badge(False)

    # --- state setters (called by app) -------------------------------------------------------
    def set_health(self, report: HealthReport) -> None:
        self.status_pill.set_report(report)

    def set_level(self, source: str, dbfs: float) -> None:
        (self.mic_meter if source == "mic" else self.sys_meter).set_level_db(dbfs)

    def set_meter_state(self, source: str, active: bool, tooltip: str) -> None:
        meter = self.mic_meter if source == "mic" else self.sys_meter
        meter.set_active(active)
        meter.setToolTip(tooltip)

    def set_paused(self, paused: bool) -> None:
        self.pause_btn.blockSignals(True)
        self.pause_btn.setChecked(paused)
        self.pause_btn.setText("Resume" if paused else "Pause")
        self.pause_btn.blockSignals(False)

    def set_hotkey_hints(self, labels: dict[str, str]) -> None:
        """Show each action's current global hotkey in its tooltip ({action: 'Ctrl+Shift+A'})."""
        for action, btn, name in (("suggest", self.suggest_btn, "Suggest an answer"),
                                  ("regenerate", self.regen_btn, "Suggest a different answer"),
                                  ("clear_answer", self.clear_btn, "Clear the answer"),
                                  ("toggle_pause", self.pause_btn, "Pause / resume listening")):
            key = labels.get(action, "")
            btn.setToolTip(f"{name} ({key})" if key else name)
        key = labels.get("suggest", "")
        self.answer.set_placeholder(
            f"Press Suggest Answer ({key}) to generate a suggested answer." if key
            else "Press Suggest Answer to generate a suggested answer.")

    def set_privacy(self, enabled: bool) -> None:
        self.privacy_btn.blockSignals(True)
        self.privacy_btn.setChecked(enabled)
        self.privacy_btn.blockSignals(False)
        self._set_privacy_badge(enabled)

    # --- persistence --------------------------------------------------------------------------
    def restore_state(self, state: WindowState) -> None:
        if state.geometry:
            self.restoreGeometry(QByteArray.fromBase64(state.geometry.encode()))
        if state.splitter:
            self.splitter.restoreState(QByteArray.fromBase64(state.splitter.encode()))

    def save_state(self, state: WindowState) -> None:
        state.geometry = bytes(self.saveGeometry().toBase64().data()).decode()
        state.splitter = bytes(self.splitter.saveState().toBase64().data()).decode()

    # --- internals ----------------------------------------------------------------------------
    def _on_pause_toggled(self, paused: bool) -> None:
        self.pause_btn.setText("Resume" if paused else "Pause")
        self.pause_toggled.emit(paused)

    def _on_privacy_toggled(self, enabled: bool) -> None:
        self._set_privacy_badge(enabled)
        self.privacy_toggled.emit(enabled)

    def _set_privacy_badge(self, enabled: bool) -> None:
        self.privacy_btn.setText("PRIVACY ON" if enabled else "PRIVACY OFF")

    def _copy_answer(self) -> None:
        text = self.answer.plain_text().strip()
        if not text:
            return
        QGuiApplication.clipboard().setText(text)
        self.copy_btn.setText("✓")
        btn = self.copy_btn  # context object: the timer is cancelled if the button is deleted
        QTimer.singleShot(1200, btn, lambda: btn.setText("Copy"))

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        self.closing.emit()
        super().closeEvent(event)
