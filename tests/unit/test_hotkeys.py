import ctypes

import pytest

from interview_assistant.core import hotkeys as hk
from interview_assistant.core.hotkeys import HotkeyError, HotkeyManager, describe, parse

# Rarely used combinations so tests never collide with real shortcuts on this PC.
FREE = ["Ctrl+Alt+Shift+F13", "Ctrl+Alt+Shift+F14", "Ctrl+Alt+Shift+F15",
        "Ctrl+Alt+Shift+F16", "Ctrl+Alt+Shift+F17"]


def press(manager: HotkeyManager, action: str) -> None:
    """Deliver WM_HOTKEY for `action` exactly as Windows does (a thread message)."""
    hid = next(i for i, a in manager._ids.items() if a == action)
    tid = ctypes.windll.kernel32.GetCurrentThreadId()
    assert ctypes.windll.user32.PostThreadMessageW(tid, hk.WM_HOTKEY, hid, 0)


@pytest.mark.parametrize("text,expected", [
    ("Ctrl+Shift+A", (hk.MOD_CONTROL | hk.MOD_SHIFT, 0x41)),
    ("Ctrl+Alt+F13", (hk.MOD_CONTROL | hk.MOD_ALT, 0x7C)),
    ("Meta+1", (hk.MOD_WIN, 0x31)),
    ("Ctrl+Shift+Space", (hk.MOD_CONTROL | hk.MOD_SHIFT, 0x20)),
    ("Alt+Left", (hk.MOD_ALT, 0x25)),
    ("Ctrl+,", (hk.MOD_CONTROL, 0xBC)),
    ("", None),
])
def test_parse(qapp, text, expected):
    assert parse(text) == expected


@pytest.mark.parametrize("text,why", [
    ("Shift+A", "needs Ctrl, Alt or Win"),
    ("A", "needs Ctrl, Alt or Win"),
    ("Ctrl+A, Ctrl+B", "single key combination"),
])
def test_parse_rejects(qapp, text, why):
    with pytest.raises(HotkeyError, match=why):
        parse(text)


def test_describe(qapp):
    assert describe("Ctrl+Shift+A") == "Ctrl+Shift+A"
    assert describe("Meta+Shift+1") == "Win+Shift+1"


def test_registered_hotkey_triggers_action(qtbot):
    m = HotkeyManager()
    try:
        assert m.apply({"suggest": FREE[0], "toggle_pause": FREE[1]}) == {}
        with qtbot.waitSignal(m.triggered, timeout=2000) as sig:
            press(m, "toggle_pause")
        assert sig.args == ["toggle_pause"]
    finally:
        m.close()


def test_conflicts_duplicates_and_invalid_are_reported(qtbot):
    other = HotkeyManager()  # stands in for another app holding a combination
    m = HotkeyManager()
    try:
        assert other.apply({"suggest": FREE[0]}) == {}
        errors = m.apply({"suggest": FREE[0], "regenerate": FREE[1], "clear_answer": FREE[1],
                          "toggle_pause": "Shift+Q", "toggle_window": ""})
        assert errors == {"suggest": "already used by another app",
                          "clear_answer": "same shortcut as 'regenerate'",
                          "toggle_pause": "needs Ctrl, Alt or Win (a plain key would block "
                                          "typing)"}
        assert set(m._ids.values()) == {"regenerate"}  # the rest still work
        assert m.errors == errors
    finally:
        m.close()
        other.close()


def test_is_available(qtbot):
    other, m = HotkeyManager(), HotkeyManager()
    try:
        other.apply({"suggest": FREE[2]})
        m.apply({"suggest": FREE[3]})
        assert m.is_available(FREE[4]) == ""
        assert m.is_available(FREE[2]) == "already used by another app"
        assert m.is_available(FREE[3], own_action="suggest") == ""
        assert m.is_available("Shift+Z").startswith("needs Ctrl")
        assert m.is_available("") == ""
        assert other._ids  # probing never disturbed the other registration
    finally:
        m.close()
        other.close()


def test_close_releases_combinations(qtbot):
    a = HotkeyManager()
    a.apply({"suggest": FREE[4]})
    a.close()
    b = HotkeyManager()
    try:
        assert b.apply({"suggest": FREE[4]}) == {}
    finally:
        b.close()


def test_reapply_replaces_old_bindings(qtbot):
    m = HotkeyManager()
    try:
        m.apply({"suggest": FREE[0]})
        m.apply({"suggest": FREE[1]})
        assert m.is_available(FREE[0]) == ""  # old one released
        with qtbot.waitSignal(m.triggered, timeout=2000):
            press(m, "suggest")
    finally:
        m.close()
