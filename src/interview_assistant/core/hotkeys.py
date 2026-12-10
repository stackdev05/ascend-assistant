"""Global hotkeys via Win32 RegisterHotKey (no keyboard hook, nothing for antivirus to flag).

Hotkeys are registered for the GUI thread (hwnd = NULL), so they survive the main window
being hidden, minimized or re-created; WM_HOTKEY arrives as a thread message that Qt hands
to our native event filter. A combination already taken by another app makes
RegisterHotKey fail (ERROR_HOTKEY_ALREADY_REGISTERED): that hotkey is reported, the others
keep working.
"""

from __future__ import annotations

import ctypes
import logging
import weakref
from ctypes import wintypes

from PySide6.QtCore import QAbstractNativeEventFilter, QCoreApplication, QObject, Qt, Signal
from PySide6.QtGui import QKeySequence

log = logging.getLogger(__name__)

WM_HOTKEY = 0x0312
MOD_ALT, MOD_CONTROL, MOD_SHIFT, MOD_WIN, MOD_NOREPEAT = 0x1, 0x2, 0x4, 0x8, 0x4000
ERROR_HOTKEY_ALREADY_REGISTERED = 1409
FIRST_ID = 0xA100  # our hotkey ids (app range is 0x0000-0xBFFF)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.RegisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int, wintypes.UINT, wintypes.UINT)
_user32.RegisterHotKey.restype = wintypes.BOOL
_user32.UnregisterHotKey.argtypes = (wintypes.HWND, ctypes.c_int)
_user32.UnregisterHotKey.restype = wintypes.BOOL

_K = Qt.Key
_SPECIAL_VK = {
    _K.Key_Space: 0x20, _K.Key_PageUp: 0x21, _K.Key_PageDown: 0x22, _K.Key_End: 0x23,
    _K.Key_Home: 0x24, _K.Key_Left: 0x25, _K.Key_Up: 0x26, _K.Key_Right: 0x27,
    _K.Key_Down: 0x28, _K.Key_Insert: 0x2D, _K.Key_Delete: 0x2E, _K.Key_Backspace: 0x08,
    _K.Key_Tab: 0x09, _K.Key_Return: 0x0D, _K.Key_Enter: 0x0D, _K.Key_Escape: 0x1B,
    _K.Key_Pause: 0x13, _K.Key_Print: 0x2C, _K.Key_Semicolon: 0xBA, _K.Key_Equal: 0xBB,
    _K.Key_Comma: 0xBC, _K.Key_Minus: 0xBD, _K.Key_Period: 0xBE, _K.Key_Slash: 0xBF,
    _K.Key_QuoteLeft: 0xC0, _K.Key_BracketLeft: 0xDB, _K.Key_Backslash: 0xDC,
    _K.Key_BracketRight: 0xDD, _K.Key_Apostrophe: 0xDE,
}


class HotkeyError(ValueError):
    pass


def parse(text: str) -> tuple[int, int] | None:
    """'Ctrl+Shift+A' -> (MOD_CONTROL|MOD_SHIFT, VK_A). '' -> None (hotkey disabled)."""
    text = text.strip()
    if not text:
        return None
    seq = QKeySequence.fromString(text, QKeySequence.SequenceFormat.PortableText)
    if seq.count() != 1:
        raise HotkeyError("use a single key combination")
    combo = seq[0]
    key, qmods = combo.key(), combo.keyboardModifiers()
    mods = 0
    for qmod, win in ((Qt.KeyboardModifier.ControlModifier, MOD_CONTROL),
                      (Qt.KeyboardModifier.AltModifier, MOD_ALT),
                      (Qt.KeyboardModifier.ShiftModifier, MOD_SHIFT),
                      (Qt.KeyboardModifier.MetaModifier, MOD_WIN)):
        if qmods & qmod:
            mods |= win
    if not mods & (MOD_CONTROL | MOD_ALT | MOD_WIN):
        raise HotkeyError("needs Ctrl, Alt or Win (a plain key would block typing)")
    return mods, _vk(key)


def _vk(key: Qt.Key) -> int:
    k = key.value if hasattr(key, "value") else int(key)
    if ord("A") <= k <= ord("Z") or ord("0") <= k <= ord("9"):
        return k
    if _K.Key_F1.value <= k <= _K.Key_F24.value:
        return 0x70 + (k - _K.Key_F1.value)
    try:
        return _SPECIAL_VK[Qt.Key(k)]
    except (KeyError, ValueError):
        raise HotkeyError("this key can't be used as a global hotkey") from None


def describe(text: str) -> str:
    """Native, localized label (Ctrl+Shift+A) for display."""
    seq = QKeySequence.fromString(text, QKeySequence.SequenceFormat.PortableText)
    return seq.toString(QKeySequence.SequenceFormat.NativeText).replace("Meta", "Win")


class _Filter(QAbstractNativeEventFilter):
    """One process-wide filter, installed once and never freed (Qt keeps a raw pointer to
    it, so it must outlive every manager). Managers are reached through weak references."""

    def __init__(self) -> None:
        super().__init__()
        self.managers: weakref.WeakSet[HotkeyManager] = weakref.WeakSet()
        self.installed_on = None

    def nativeEventFilter(self, event_type, message):  # noqa: N802 - Qt override
        if event_type == b"windows_generic_MSG":
            msg = wintypes.MSG.from_address(int(message))
            if msg.message == WM_HOTKEY:
                for manager in list(self.managers):
                    if manager._on_hotkey(int(msg.wParam)):
                        return True, 0
        return False, 0


_FILTER = _Filter()


def _ensure_filter() -> None:
    app = QCoreApplication.instance()
    if app is not None and _FILTER.installed_on is not app:
        app.installNativeEventFilter(_FILTER)
        _FILTER.installed_on = app


class HotkeyManager(QObject):
    """Create and use on the GUI thread."""

    triggered = Signal(str)  # action id

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._ids: dict[int, str] = {}  # registered id -> action
        self._combos: dict[str, tuple[int, int]] = {}  # action -> (mods, vk) registered
        self.errors: dict[str, str] = {}  # action -> why it is not active
        _FILTER.managers.add(self)

    def apply(self, mapping: dict[str, str]) -> dict[str, str]:
        """(Re)register every action. Returns {action: error} for the ones that failed."""
        _ensure_filter()
        self.unregister_all()
        errors: dict[str, str] = {}
        seen: dict[tuple[int, int], str] = {}
        for i, (action, text) in enumerate(mapping.items()):
            try:
                combo = parse(text)
            except HotkeyError as e:
                errors[action] = str(e)
                continue
            if combo is None:
                continue  # disabled
            if combo in seen:
                errors[action] = f"same shortcut as {seen[combo]!r}"
                continue
            hid = FIRST_ID + i
            if _user32.RegisterHotKey(None, hid, combo[0] | MOD_NOREPEAT, combo[1]):
                self._ids[hid] = action
                self._combos[action] = combo
                seen[combo] = action
            else:
                err = ctypes.get_last_error()
                errors[action] = ("already used by another app"
                                  if err == ERROR_HOTKEY_ALREADY_REGISTERED
                                  else f"Windows refused it (error {err})")
        for action, why in errors.items():
            log.warning("hotkey %s (%s) not active: %s", action, mapping.get(action), why)
        log.info("hotkeys: %d active", len(self._ids))
        self.errors = errors
        return errors

    def is_available(self, text: str, own_action: str | None = None) -> str:
        """'' if `text` could be registered now, else the reason (for the Settings panel)."""
        try:
            combo = parse(text)
        except HotkeyError as e:
            return str(e)
        if combo is None or self._combos.get(own_action) == combo:
            return ""
        if combo in self._combos.values():
            return ""  # ours (another action); the panel reports duplicates itself
        probe = FIRST_ID + 0x0F00
        if _user32.RegisterHotKey(None, probe, combo[0] | MOD_NOREPEAT, combo[1]):
            _user32.UnregisterHotKey(None, probe)
            return ""
        err = ctypes.get_last_error()
        return ("already used by another app" if err == ERROR_HOTKEY_ALREADY_REGISTERED
                else f"Windows refused it (error {err})")

    def unregister_all(self) -> None:
        for hid in list(self._ids):
            _user32.UnregisterHotKey(None, hid)
        self._ids.clear()
        self._combos.clear()

    def close(self) -> None:
        self.unregister_all()
        _FILTER.managers.discard(self)

    def _on_hotkey(self, hid: int) -> bool:
        action = self._ids.get(hid)
        if action is None:
            return False
        log.debug("hotkey: %s", action)
        self.triggered.emit(action)
        return True
