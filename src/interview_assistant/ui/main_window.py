"""Main window: status header, transcript / answer splitter, action buttons.

Two layouts of the same widgets (switching never loses the transcript or the answer):
  normal   regular framed window, resizable splitter, full button labels
  compact  small frameless window, always on top, adjustable opacity; transcript shows its
           last few lines, icon buttons, drag by the header, resize from the corner grip

The window only renders state and emits intent signals; app.py owns the behaviour.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QByteArray, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QGuiApplication, QMouseEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizeGrip,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..config.defaults import APP_DISPLAY_NAME
from ..core.health import HealthReport
from .widgets.answer_view import AnswerView
from .widgets.level_meter import LevelMeter
from .widgets.status_pill import StatusPill
from .widgets.transcript_view import TranscriptView

# (normal label, compact label) per button; pause has (running, paused) variants of each.
LABELS = {
    "suggest": ("Suggest Answer", "Suggest"),
    "regenerate": ("Regenerate", "↻"),
    "copy": ("Copy", "⧉"),
    "clear": ("Clear", "✕"),
    "pause": (("Pause", "Resume"), ("⏸", "▶")),
}
COMPACT_TRANSCRIPT_LINES = 3
NORMAL_MIN = (340, 360)
COMPACT_MIN = (280, 220)
COMPACT_DEFAULT = (380, 420)
QWIDGETSIZE_MAX = (1 << 24) - 1


class _Header(QWidget):
    """The header row; in compact (frameless) mode it is also the window's drag handle."""

    double_clicked = Signal()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 - Qt override
        win = self.window()
        if (event.button() == Qt.MouseButton.LeftButton
                and win.windowFlags() & Qt.WindowType.FramelessWindowHint
                and win.windowHandle() is not None):
            win.windowHandle().startSystemMove()
            event.accept()
            return
        super().mousePressEvent(event)


class MainWindow(QMainWindow):
    suggest_requested = Signal()
    regenerate_requested = Signal()
    clear_answer_requested = Signal()
    clear_transcript_requested = Signal()
    pause_toggled = Signal(bool)  # True = paused
    compact_toggled = Signal(bool)  # True = switch to compact
    settings_requested = Signal()
    closing = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_DISPLAY_NAME)
        self.setMinimumSize(*NORMAL_MIN)
        self.resize(460, 720)
        self._compact = False
        self._paused = False
        self._copied = False

        root = QWidget()
        self._root_lay = lay = QVBoxLayout(root)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)
        self.setCentralWidget(root)

        # --- header: status, meters, compact toggle ---
        self.header = _Header()
        head = QHBoxLayout(self.header)
        head.setContentsMargins(0, 0, 0, 0)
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
        self.compact_btn = QPushButton()
        self.compact_btn.setObjectName("compactToggle")
        self.compact_btn.setCheckable(True)
        self.compact_btn.toggled.connect(self.compact_toggled)
        head.addWidget(self.compact_btn)
        lay.addWidget(self.header)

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
        self.suggest_btn = QPushButton()
        self.suggest_btn.setObjectName("primary")
        self.regen_btn = QPushButton()
        self.copy_btn = QPushButton()
        self.clear_btn = QPushButton()
        self.pause_btn = QPushButton()
        self.pause_btn.setCheckable(True)
        self.settings_btn = QPushButton("⚙")
        self.settings_btn.setToolTip("Settings")
        self.settings_btn.setFixedWidth(36)
        self.copy_btn.setToolTip("Copy the answer")
        for b in (self.suggest_btn, self.regen_btn, self.copy_btn, self.clear_btn,
                  self.pause_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(self.settings_btn)
        self.grip = QSizeGrip(self)
        self.grip.setToolTip("Drag to resize")
        btns.addWidget(self.grip, 0, Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight)
        lay.addLayout(btns)

        self.suggest_btn.clicked.connect(self.suggest_requested)
        self.regen_btn.clicked.connect(self.regenerate_requested)
        self.clear_btn.clicked.connect(self.clear_answer_requested)
        self.copy_btn.clicked.connect(self._copy_answer)
        self.pause_btn.toggled.connect(self._on_pause_toggled)
        self.settings_btn.clicked.connect(self.settings_requested)

        self._apply_layout()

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
        self._paused = paused
        self.pause_btn.blockSignals(True)
        self.pause_btn.setChecked(paused)
        self.pause_btn.blockSignals(False)
        self._set_labels()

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

    @property
    def compact(self) -> bool:
        return self._compact

    def set_window_mode(self, compact: bool, opacity: float, always_on_top: bool,
                        geometry: Callable[[], None] | None = None) -> None:
        """Apply compact/normal layout, on-top and opacity. Keeps all content.

        geometry, if given, positions the window. It runs before the re-show and once more
        after it: until the native window is shown with its new frame, Qt places it with the
        old frame margins (switching frameless -> framed would lose the frame size).
        """
        changed_flags = (
            bool(self.windowFlags() & Qt.WindowType.FramelessWindowHint) != compact
            or bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
            != (compact or always_on_top))
        self._compact = compact
        visible = self.isVisible()
        if changed_flags:
            # Changing flags hides and re-creates the native window (hotkeys are per thread,
            # not per window, so they are unaffected).
            self.setWindowFlag(Qt.WindowType.FramelessWindowHint, compact)
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, compact or always_on_top)
        self.setWindowOpacity(opacity if compact else 1.0)
        self._apply_layout()
        if geometry is not None:
            geometry()
        if visible and changed_flags:
            self.show()
            if geometry is not None:
                geometry()  # again: the first pass ran before the new frame existed

    # --- persistence --------------------------------------------------------------------------
    def geometry_b64(self) -> str:
        return bytes(self.saveGeometry().toBase64().data()).decode()

    def restore_geometry_b64(self, text: str) -> bool:
        return bool(text) and self.restoreGeometry(QByteArray.fromBase64(text.encode()))

    def splitter_b64(self) -> str:
        return bytes(self.splitter.saveState().toBase64().data()).decode()

    def restore_splitter_b64(self, text: str) -> None:
        if text:
            self.splitter.restoreState(QByteArray.fromBase64(text.encode()))

    def place_compact_default(self) -> None:
        """Default compact placement: top-right corner of the current screen."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        w, h = COMPACT_DEFAULT
        self.setGeometry(area.right() - w - 24, area.top() + 24, w, h)

    # --- internals ----------------------------------------------------------------------------
    def _apply_layout(self) -> None:
        c = self._compact
        self._root_lay.setContentsMargins(*((6, 4, 6, 4) if c else (10, 8, 10, 10)))
        self.setMinimumSize(*(COMPACT_MIN if c else NORMAL_MIN))
        if c:
            line = self.transcript.fontMetrics().lineSpacing()
            self.transcript.setMaximumHeight(line * COMPACT_TRANSCRIPT_LINES + 14)
        else:
            self.transcript.setMaximumHeight(QWIDGETSIZE_MAX)
        self.splitter.handle(1).setEnabled(not c)
        self.grip.setVisible(c)
        self.compact_btn.blockSignals(True)
        self.compact_btn.setChecked(c)
        self.compact_btn.blockSignals(False)
        self.compact_btn.setText("⤢" if c else "⤡ Compact")
        self.compact_btn.setToolTip("Back to the full window" if c else
                                    "Compact window: small, always on top, see-through")
        self._set_labels()
        bar = self.transcript.verticalScrollBar()
        bar.setValue(bar.maximum())

    def _label(self, key: str) -> str:
        normal, compact = LABELS[key]
        label = compact if self._compact else normal
        if key == "pause":
            return label[1] if self._paused else label[0]
        return label

    def _set_labels(self) -> None:
        idx = 1 if self._compact else 0
        for key, btn in (("suggest", self.suggest_btn), ("regenerate", self.regen_btn),
                         ("copy", self.copy_btn), ("clear", self.clear_btn),
                         ("pause", self.pause_btn)):
            variants = LABELS[key][idx]
            longest = max(variants, key=len) if key == "pause" else variants
            btn.setMinimumWidth(0)
            btn.setText(longest)  # size for the longest label so nothing ever clips
            btn.setMinimumWidth(btn.sizeHint().width())
            btn.setText("✓" if key == "copy" and self._copied else self._label(key))

    def _on_pause_toggled(self, paused: bool) -> None:
        self._paused = paused
        self._set_labels()
        self.pause_toggled.emit(paused)

    def _copy_answer(self) -> None:
        text = self.answer.plain_text().strip()
        if not text:
            return
        QGuiApplication.clipboard().setText(text)
        self._copied = True
        self.copy_btn.setText("✓")
        btn = self.copy_btn  # context object: the timer is cancelled if the button is deleted
        QTimer.singleShot(1200, btn, self._copy_done)

    def _copy_done(self) -> None:
        self._copied = False
        self.copy_btn.setText(self._label("copy"))

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        self.closing.emit()
        super().closeEvent(event)
