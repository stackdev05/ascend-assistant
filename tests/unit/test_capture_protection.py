"""Hiding the windows from screen capture. Windows here are created but mostly never shown."""

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QDialog, QMenu, QMessageBox

from ascend_assistant import selftest
from ascend_assistant.app import App
from ascend_assistant.config import settings as sm
from ascend_assistant.core import capture_protection as cp
from ascend_assistant.core.taskbar import has_taskbar_button
from ascend_assistant.ui.settings_panel import DisplaySection

pytestmark = pytest.mark.skipif(not cp.is_supported(), reason="needs Windows 10 2004+")


@pytest.fixture
def protection(qapp):
    p = cp.CaptureProtection()
    yield p
    p.set_enabled(False)


@pytest.fixture
def calls(monkeypatch):
    """Record (hwnd, affinity) and let Windows accept everything."""
    seen = []

    def fake(hwnd, value):
        seen.append((hwnd, value))
        return 1

    monkeypatch.setattr(cp._user32, "SetWindowDisplayAffinity", fake)
    return seen


@pytest.fixture
def warnings(monkeypatch):
    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: shown.append(text))
    return shown


def dialog(qtbot) -> QDialog:
    d = QDialog()
    qtbot.addWidget(d)
    return d


def test_flag_values(calls):
    assert cp.set_window_excluded(5, True) == 0
    assert cp.set_window_excluded(5, False) == 0
    assert calls == [(5, 0x11), (5, 0x0)]


def test_open_and_new_windows_follow_the_switch(qtbot, protection):
    before = dialog(qtbot)
    hwnd = int(before.winId())
    assert not cp.is_window_excluded(hwnd)
    protection.set_enabled(True)
    assert cp.is_window_excluded(hwnd)
    later, menu = dialog(qtbot), QMenu(before)
    assert cp.is_window_excluded(int(later.winId()))
    assert cp.is_window_excluded(int(menu.winId()))
    protection.set_enabled(False)
    assert not any(cp.is_window_excluded(int(w.winId())) for w in (before, later, menu))
    assert not cp.is_window_excluded(int(dialog(qtbot).winId()))


def test_no_native_window_is_created_early(qtbot, protection):
    d = dialog(qtbot)
    protection.set_enabled(True)
    assert not d.internalWinId()


def test_off_does_nothing(qtbot, protection, calls):
    protection.set_enabled(False)
    int(dialog(qtbot).winId())
    assert calls == [] and protection._unhook is None


def test_a_failure_is_reported_once_per_switch_on(qtbot, protection, monkeypatch):
    monkeypatch.setattr(cp, "set_window_excluded", lambda hwnd, on: 5)
    reasons = []
    protection.failed.connect(reasons.append)
    int(dialog(qtbot).winId())
    protection.set_enabled(True)
    int(dialog(qtbot).winId())
    assert reasons == ["Windows refused it (error 5)"]


def test_unsupported_windows_is_reported(protection, monkeypatch, calls):
    monkeypatch.setattr(cp, "is_supported", lambda: False)
    reasons = []
    protection.failed.connect(reasons.append)
    protection.set_enabled(True)
    assert len(reasons) == 1 and not protection.enabled and calls == []


def test_app_restores_it_and_keeps_it_through_mode_switches(qtbot, qapp, tmp_path, warnings):
    s = sm.Settings()
    s.display.hide_from_capture = True
    s.display.opacity = 0.7
    app = App(qapp, s, tmp_path / "s.json")
    qtbot.addWidget(app.window)
    w = app.window
    w.show()
    try:
        for compact in (True, False, True):
            app.set_compact(compact)
            assert cp.is_window_excluded(int(w.winId()))
            assert not has_taskbar_button(int(w.winId()))
        assert w.windowOpacity() == pytest.approx(0.7, abs=0.01)
        assert w.windowFlags() & Qt.WindowType.WindowStaysOnTopHint
        QApplication.processEvents()
        assert warnings == []
    finally:
        app.capture_protection.set_enabled(False)


def test_saving_settings_switches_it_live_and_stores_it(qtbot, qapp, tmp_path):
    path = tmp_path / "s.json"
    app = App(qapp, sm.Settings(), path)
    qtbot.addWidget(app.window)
    app.window.show()
    for on in (True, False):
        new = sm.Settings()
        new.display.hide_from_capture = on
        app._on_settings_saved(new)
        hwnd = int(app.window.winId())
        assert cp.is_window_excluded(hwnd) is on
        assert has_taskbar_button(hwnd) is not on
        assert sm.load(path).display.hide_from_capture is on


def test_app_warns_when_windows_refuses(qtbot, qapp, tmp_path, monkeypatch, warnings):
    monkeypatch.setattr(cp, "set_window_excluded", lambda hwnd, on: 5)
    s = sm.Settings()
    s.display.hide_from_capture = True
    app = App(qapp, s, tmp_path / "s.json")
    qtbot.addWidget(app.window)
    try:
        int(app.window.winId())
        qtbot.waitUntil(lambda: bool(warnings), timeout=1000)
        assert len(warnings) == 1 and "error 5" in warnings[0]
        assert app.settings.display.hide_from_capture  # the choice is kept
    finally:
        app.capture_protection.set_enabled(False)


def test_display_page_checkbox(qtbot):
    assert sm.Settings().display.hide_from_capture is False
    sec = DisplaySection()
    qtbot.addWidget(sec)
    s = sm.Settings()
    s.display.hide_from_capture = True
    sec.load(s)
    assert sec.hide_capture.isChecked()
    sec.reset_defaults()
    assert not sec.hide_capture.isChecked()
    sec.apply(s)
    assert s.display.hide_from_capture is False


def test_selftest_check(qapp):
    status, detail = selftest._check_capture()
    assert status == selftest.OK, detail


def test_put_away_and_brought_back_without_a_taskbar_button(qtbot, qapp, tmp_path):
    s = sm.Settings()
    s.display.hide_from_capture = True
    app = App(qapp, s, tmp_path / "s.json")
    qtbot.addWidget(app.window)
    w = app.window
    try:
        w.show()
        w.showMinimized()  # the title bar's minimize button
        qtbot.waitUntil(lambda: not w.isVisible(), timeout=2000)
        app.activate()  # a second launch
        assert w.isVisible() and not w.isMinimized()
        assert not has_taskbar_button(int(w.winId()))
        app.toggle_window()  # the hotkey
        assert not w.isVisible()
        app.toggle_window()
        assert w.isVisible() and not w.isMinimized()
    finally:
        app.capture_protection.set_enabled(False)


def test_switching_the_button_keeps_the_window(qtbot, qapp, tmp_path):
    app = App(qapp, sm.Settings(), tmp_path / "s.json")
    qtbot.addWidget(app.window)
    w = app.window
    w.show()
    before, flags = w.geometry(), w.windowFlags()
    for visible in (False, True):
        w.set_taskbar_button(visible)
        assert w.isVisible() and w.geometry() == before and w.windowFlags() == flags
        assert has_taskbar_button(int(w.winId())) is visible
