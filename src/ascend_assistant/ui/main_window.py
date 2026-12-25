"""Main window: status header, transcript / answer splitter, action buttons.

Two layouts of the same widgets (switching never loses the transcript or the answer):
  normal   regular framed window, resizable splitter
  compact  small frameless window, always on top, adjustable opacity; the transcript starts
           at its last few lines and the splitter can be dragged; drag the window by the
           header, resize from the corner grip

Each layout keeps its own splitter position (compact: the transcript height in pixels; it
stays put when the compact window is resized, the answer takes the change).

Header: status, the two audio rings, Settings and the compact toggle. Action buttons are
rounded-square icons with tooltips (name + hotkey); Suggest is the blue one. The action bar
can be hidden (hotkeys still work). The window's minimum size comes from its layout, so
nothing is ever clipped. The window only renders state and emits intent signals; app.py owns
the behaviour.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QByteArray, QEvent, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QEnterEvent, QGuiApplication, QMouseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QMainWindow,
    QPushButton,
    QSizeGrip,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from ..config.defaults import APP_DISPLAY_NAME
from ..core.health import HealthReport
from ..core.taskbar import keep_button_removed
from . import icons
from .widgets.answer_view import AnswerView
from .widgets.level_meter import LevelMeter
from .widgets.status_pill import StatusPill
from .widgets.transcript_view import TranscriptView

ICON_SIZE = QSize(18, 18)
BUTTON_SIZE = (34, 34)
HEADER_ICON_SIZE = QSize(16, 16)
HEADER_BUTTON_SIZE = (30, 30)
# key -> icon; pause shows (running, paused)
BUTTON_ICONS = {
    "suggest": "sparkles",
    "regenerate": "refresh-cw",
    "copy": "copy",
    "clear": "eraser",
    "pause": ("pause", "play"),
    "save": "save",
}
BUTTON_SPACING = 6
COMPACT_TRANSCRIPT_LINES = 3  # default compact transcript height
MIN_ANSWER_H = 60  # compact: dragging the splitter always leaves this much answer
COMPACT_DEFAULT = (380, 420)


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


class _HeaderButton(QPushButton):
    """Quiet icon button for the header: muted icon, brightens while hovered."""

    def __init__(self, icon_name: str = "settings") -> None:
        super().__init__()
        self.setObjectName("headerButton")
        self.setIconSize(HEADER_ICON_SIZE)
        self.setFixedSize(*HEADER_BUTTON_SIZE)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self._icon_name = icon_name
        self._hover = False
        self._paint_icon()

    def set_icon_name(self, name: str) -> None:
        self._icon_name = name
        self._paint_icon()

    def icon_name(self) -> str:
        return self._icon_name

    def _paint_icon(self) -> None:
        self.setIcon(icons.icon(self._icon_name, "text" if self._hover else "muted"))

    def enterEvent(self, event: QEnterEvent) -> None:  # noqa: N802 - Qt override
        self._hover = True
        self._paint_icon()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._hover = False
        self._paint_icon()
        super().leaveEvent(event)


class MainWindow(QMainWindow):
    suggest_requested = Signal()
    regenerate_requested = Signal()
    clear_answer_requested = Signal()
    clear_transcript_requested = Signal()
    pause_toggled = Signal(bool)  # True = paused
    compact_toggled = Signal(bool)  # True = switch to compact
    settings_requested = Signal()
    save_requested = Signal()
    closing = Signal()
    _taskbar_button = True  # native messages arrive before __init__ is done

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(APP_DISPLAY_NAME)
        self.resize(460, 720)
        self._compact = False
        self._paused = False
        self._copied = False
        self._suggest_key = ""
        self.close_guard: Callable[[], bool] | None = None  # False = don't close
        self._normal_splitter: QByteArray | None = None  # full layout, kept while compact
        self._compact_transcript_h = 0  # 0 = default (COMPACT_TRANSCRIPT_LINES lines)

        root = QWidget()
        self._root_lay = lay = QVBoxLayout(root)
        lay.setContentsMargins(10, 8, 10, 10)
        lay.setSpacing(8)
        self.setCentralWidget(root)

        # --- header: status, audio rings, settings, compact toggle ---
        self.header = _Header()
        head = QHBoxLayout(self.header)
        head.setContentsMargins(0, 0, 0, 0)
        head.setSpacing(8)
        self.status_pill = StatusPill()
        head.addWidget(self.status_pill, 1)
        self.mic_meter = LevelMeter("Microphone (You)", "mic")
        self.sys_meter = LevelMeter("Call audio (Interviewer)", "volume-2")
        head.addWidget(self.mic_meter)
        head.addWidget(self.sys_meter)
        head.addSpacing(2)
        self.settings_btn = _HeaderButton("settings")
        self.settings_btn.setToolTip("Settings")
        self.compact_btn = _HeaderButton("minimize-2")
        self.compact_btn.setCheckable(True)
        self.compact_btn.toggled.connect(self.compact_toggled)
        head.addWidget(self.settings_btn)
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
        self.splitter.splitterMoved.connect(self._on_splitter_moved)
        lay.addWidget(self.splitter, 1)

        # --- action buttons (the bar can be hidden in Settings -> Display) ---
        self.action_bar = QWidget()
        btns = QHBoxLayout(self.action_bar)
        btns.setContentsMargins(0, 0, 0, 0)
        btns.setSpacing(BUTTON_SPACING)
        self.suggest_btn = QPushButton()
        self.suggest_btn.setObjectName("primary")
        self.suggest_btn.setProperty("iconOnly", True)
        self.regen_btn = QPushButton()
        self.copy_btn = QPushButton()
        self.clear_btn = QPushButton()
        self.pause_btn = QPushButton()
        self.pause_btn.setCheckable(True)
        self.save_btn = QPushButton()
        self.copy_btn.setToolTip("Copy the answer")
        self._buttons = {"suggest": self.suggest_btn, "regenerate": self.regen_btn,
                         "copy": self.copy_btn, "clear": self.clear_btn,
                         "pause": self.pause_btn, "save": self.save_btn}
        for b in self._buttons.values():
            if b is not self.suggest_btn:
                b.setObjectName("iconButton")
            b.setIconSize(ICON_SIZE)
            b.setFixedSize(*BUTTON_SIZE)
            b.setCursor(Qt.CursorShape.PointingHandCursor)
            btns.addWidget(b)
        btns.addStretch(1)
        lay.addWidget(self.action_bar)

        # Corner resize grip for the frameless compact window. It floats over the bottom-right
        # corner (placed in resizeEvent), so it works with or without the action bar.
        self.grip = QSizeGrip(self)
        self.grip.setToolTip("Drag to resize")

        self.suggest_btn.clicked.connect(self.suggest_requested)
        self.regen_btn.clicked.connect(self.regenerate_requested)
        self.clear_btn.clicked.connect(self.clear_answer_requested)
        self.copy_btn.clicked.connect(self._copy_answer)
        self.pause_btn.toggled.connect(self._on_pause_toggled)
        self.save_btn.clicked.connect(self.save_requested)
        self.settings_btn.clicked.connect(self.settings_requested)

        self.set_hotkey_hints({})  # icon buttons need tooltips even before hotkeys register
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
        self._update_buttons()

    def icon_name(self, key: str) -> str:
        """The Lucide icon a button shows now (e.g. pause/play, copy/check)."""
        return self._icon_name(key)

    def set_hotkey_hints(self, labels: dict[str, str]) -> None:
        """Show each action's current global hotkey in its tooltip ({action: 'Ctrl+Shift+A'})."""
        for action, btn, name in (("suggest", self.suggest_btn, "Suggest an answer"),
                                  ("regenerate", self.regen_btn, "Suggest a different answer"),
                                  ("clear_answer", self.clear_btn, "Clear the answer"),
                                  ("toggle_pause", self.pause_btn, "Pause / resume listening"),
                                  ("save_interview", self.save_btn,
                                   "Save the interview (transcript + AI summary)")):
            key = labels.get(action, "")
            btn.setToolTip(f"{name} ({key})" if key else name)
        self._suggest_key = labels.get("suggest", "")
        self._update_placeholder()

    def set_action_buttons_visible(self, visible: bool) -> None:
        """Show or hide the bottom action bar. Hotkeys and the header buttons keep working."""
        self.action_bar.setVisible(visible)
        self._update_placeholder()
        self._apply_layout()

    @property
    def action_buttons_visible(self) -> bool:
        return not self.action_bar.isHidden()

    def set_content_font_size(self, point_size: int) -> None:
        """Font size of the transcript and the suggested answer (the rest of the UI is fixed)."""
        self.transcript.set_content_font_size(point_size)
        self.answer.set_content_font_size(point_size)
        if self._compact and not self._compact_transcript_h:
            self._restore_panes()  # the default compact height is measured in lines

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
        if compact != self._compact and not self._compact:
            self._normal_splitter = self.splitter.saveState()  # back to it after compact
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
        self._restore_panes()
        # and once more after the new window size has been laid out
        QTimer.singleShot(0, self, self._restore_panes)

    @property
    def taskbar_button(self) -> bool:
        return self._taskbar_button

    def set_taskbar_button(self, visible: bool) -> None:
        """Show or remove the taskbar button. Without one, minimizing hides the window."""
        if visible == self._taskbar_button:
            return
        self._taskbar_button = visible
        if self.isVisible():
            self.hide()  # the taskbar only looks when a window is shown
            self.show()

    # --- persistence --------------------------------------------------------------------------
    def geometry_b64(self) -> str:
        return bytes(self.saveGeometry().toBase64().data()).decode()

    def restore_geometry_b64(self, text: str) -> bool:
        return bool(text) and self.restoreGeometry(QByteArray.fromBase64(text.encode()))

    def splitter_b64(self) -> str:
        """The full layout's splitter state (also while compact)."""
        state = (self._normal_splitter if self._compact and self._normal_splitter is not None
                 else self.splitter.saveState())
        return bytes(state.toBase64().data()).decode()

    def restore_splitter_b64(self, text: str) -> None:
        if text:
            state = QByteArray.fromBase64(text.encode())
            self._normal_splitter = state
            if not self._compact:
                self.splitter.restoreState(state)

    @property
    def compact_transcript_height(self) -> int:
        """Transcript height the user dragged to in compact mode (0 = default)."""
        return self._compact_transcript_h

    def set_compact_transcript_height(self, height: int) -> None:
        self._compact_transcript_h = max(0, int(height))
        if self._compact:
            self._restore_panes()

    def place_compact_default(self) -> None:
        """Default compact placement: top-right corner of the current screen."""
        screen = self.screen() or QGuiApplication.primaryScreen()
        area = screen.availableGeometry()
        w, h = COMPACT_DEFAULT
        self.setGeometry(area.right() - w - 24, area.top() + 24, w, h)

    # --- internals ----------------------------------------------------------------------------
    def _update_placeholder(self) -> None:
        key = self._suggest_key
        if key:
            text = f"Suggest an answer: {key}"
        elif self.action_buttons_visible:
            text = "Press Suggest for an answer"
        else:
            text = "Set a Suggest hotkey in Settings → Hotkeys"
        self.answer.set_placeholder(text)

    def _apply_layout(self) -> None:
        c = self._compact
        # Compact without the action bar: leave room under the answer for the corner grip.
        bottom = (4 if self.action_buttons_visible else 12) if c else 10
        self._root_lay.setContentsMargins(*((6, 4, 6, bottom) if c else (10, 8, 10, bottom)))
        # compact: resizing the window changes the answer, the transcript keeps its height
        self.splitter.setStretchFactor(0, 0 if c else 1)
        self.answer.set_title_visible(not c)
        self.grip.setVisible(c)
        self._place_grip()
        self.compact_btn.blockSignals(True)
        self.compact_btn.setChecked(c)
        self.compact_btn.blockSignals(False)
        self.compact_btn.set_icon_name("maximize-2" if c else "minimize-2")
        self.compact_btn.setToolTip("Back to the full window" if c else
                                    "Compact window: small, always on top, see-through")
        self._update_buttons()
        # After the new heights are laid out, show the newest lines (compact shows only ~3).
        QTimer.singleShot(0, self.transcript, self.transcript.scroll_to_end)

    def _compact_default_height(self) -> int:
        return self.transcript.height_for_lines(COMPACT_TRANSCRIPT_LINES)

    def _restore_panes(self) -> None:
        """Put the splitter where the current layout had it."""
        if self._compact:
            total = sum(self.splitter.sizes())
            if total <= 0:
                return  # not laid out yet; the deferred pass does it
            want = self._compact_transcript_h or self._compact_default_height()
            low = self.transcript.height_for_lines(1)
            top = max(low, min(want, total - MIN_ANSWER_H))
            self.splitter.setSizes([top, total - top])
        elif self._normal_splitter is not None:
            self.splitter.restoreState(self._normal_splitter)
        QTimer.singleShot(0, self.transcript, self.transcript.scroll_to_end)

    def _on_splitter_moved(self, _pos: int, _index: int) -> None:
        if self._compact:  # a user drag (setSizes does not emit splitterMoved)
            self._compact_transcript_h = self.splitter.sizes()[0]

    # --- buttons ------------------------------------------------------------------------------
    def _icon_name(self, key: str) -> str:
        name = BUTTON_ICONS[key]
        if key == "pause":
            return name[1] if self._paused else name[0]
        if key == "copy" and self._copied:
            return "check"
        return name

    def _place_grip(self) -> None:
        size = self.grip.sizeHint()
        self.grip.setGeometry(self.width() - size.width(), self.height() - size.height(),
                              size.width(), size.height())
        self.grip.raise_()

    def _update_buttons(self) -> None:
        for key, btn in self._buttons.items():
            if key == "suggest":
                color = "#ffffff"
            elif key == "copy" and self._copied:
                color = "meter_low"
            elif key == "pause" and self._paused:
                color = "meter_mid"  # amber while paused, on the amber-tinted square
            else:
                color = "text"
            btn.setIcon(icons.icon(self._icon_name(key), color))

    def _on_pause_toggled(self, paused: bool) -> None:
        self._paused = paused
        self._update_buttons()
        self.pause_toggled.emit(paused)

    def _copy_answer(self) -> None:
        text = self.answer.plain_text().strip()
        if not text:
            return
        QGuiApplication.clipboard().setText(text)
        self._copied = True
        self._update_buttons()
        btn = self.copy_btn  # context object: the timer is cancelled if the button is deleted
        QTimer.singleShot(1200, btn, self._copy_done)

    def _copy_done(self) -> None:
        self._copied = False
        self._update_buttons()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._place_grip()

    def nativeEvent(self, event_type, message):  # noqa: N802 - Qt override
        if not self._taskbar_button:
            keep_button_removed(int(message))
        return super().nativeEvent(event_type, message)

    def changeEvent(self, event: QEvent) -> None:  # noqa: N802 - Qt override
        super().changeEvent(event)
        if (event.type() == QEvent.Type.WindowStateChange and self.isMinimized()
                and not self._taskbar_button):
            # Nothing to restore it from (Windows would leave a small title bar on the desktop)
            QTimer.singleShot(0, self, self.hide)

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802 - Qt override
        # The app may stop the close (e.g. "Save this interview?" -> Cancel).
        if self.close_guard is not None and not self.close_guard():
            event.ignore()
            return
        self.closing.emit()
        super().closeEvent(event)
