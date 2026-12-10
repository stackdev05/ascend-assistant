"""A real (synthetic) key press through Windows reaches the registered hotkey.

Uses Ctrl+Alt+Shift+F20, which nothing uses; the keys are only sent if registration
succeeded, so Windows consumes them and no other app ever sees them.
"""

import ctypes
from ctypes import wintypes

import pytest

from interview_assistant.core.hotkeys import HotkeyManager

KEYEVENTF_KEYUP = 0x2
VK = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "f20": 0x83}


def tap(*names):
    user32 = ctypes.windll.user32
    user32.keybd_event.argtypes = (wintypes.BYTE, wintypes.BYTE, wintypes.DWORD,
                                   ctypes.c_size_t)
    for n in names:
        user32.keybd_event(VK[n], 0, 0, 0)
    for n in reversed(names):
        user32.keybd_event(VK[n], 0, KEYEVENTF_KEYUP, 0)


def test_physical_style_key_press_triggers_hotkey(qtbot):
    m = HotkeyManager()
    try:
        if m.apply({"suggest": "Ctrl+Alt+Shift+F20"}):
            pytest.skip("combination unavailable on this PC")
        with qtbot.waitSignal(m.triggered, timeout=3000) as sig:
            tap("ctrl", "alt", "shift", "f20")
        assert sig.args == ["suggest"]
    finally:
        m.close()
