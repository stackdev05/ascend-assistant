"""Leave the app's windows out of screenshots, recordings and screen sharing.

Windows does this per top-level window (SetWindowDisplayAffinity); the window stays fully
visible and usable on the local screen. The flag belongs to the native window, so every new
window needs it, and so does a window whose native handle was re-created:

- Qt windows (dialogs, menus, drop-down lists, tooltips, the main window after a mode switch)
  announce a new handle with QEvent.WinIdChange, before they are shown.
- Windows that Qt doesn't create (the native file dialog) are caught by a WinEvent hook,
  limited to this process, as they appear.

Both are installed only while the protection is on. Capture tools that ignore the flag, and
cameras, still see the windows.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys
import weakref
from ctypes import wintypes

from PySide6.QtCore import QEvent, QObject, Signal
from PySide6.QtWidgets import QApplication, QWidget

log = logging.getLogger(__name__)

WDA_NONE = 0x00000000
WDA_EXCLUDEFROMCAPTURE = 0x00000011
MIN_BUILD = 19041  # Windows 10 version 2004, the first with WDA_EXCLUDEFROMCAPTURE

ERROR_INVALID_WINDOW_HANDLE = 1400
EVENT_OBJECT_SHOW = 0x8002
OBJID_WINDOW = 0
WINEVENT_OUTOFCONTEXT = 0x0
GA_ROOT = 2

_WinEventProc = ctypes.WINFUNCTYPE(None, wintypes.HANDLE, wintypes.DWORD, wintypes.HWND,
                                   wintypes.LONG, wintypes.LONG, wintypes.DWORD, wintypes.DWORD)

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.SetWindowDisplayAffinity.argtypes = (wintypes.HWND, wintypes.DWORD)
_user32.SetWindowDisplayAffinity.restype = wintypes.BOOL
_user32.GetWindowDisplayAffinity.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.DWORD))
_user32.GetWindowDisplayAffinity.restype = wintypes.BOOL
_user32.GetAncestor.argtypes = (wintypes.HWND, wintypes.UINT)
_user32.GetAncestor.restype = wintypes.HWND
_user32.SetWinEventHook.argtypes = (wintypes.DWORD, wintypes.DWORD, wintypes.HMODULE,
                                    _WinEventProc, wintypes.DWORD, wintypes.DWORD,
                                    wintypes.DWORD)
_user32.SetWinEventHook.restype = wintypes.HANDLE
_user32.UnhookWinEvent.argtypes = (wintypes.HANDLE,)
_user32.UnhookWinEvent.restype = wintypes.BOOL


def is_supported() -> bool:
    return sys.getwindowsversion().build >= MIN_BUILD


def set_window_excluded(hwnd: int, on: bool) -> int:
    """Exclude a top-level window of this process from capture, or include it again.

    Returns 0, or the Windows error code."""
    if _user32.SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE if on else WDA_NONE):
        return 0
    return ctypes.get_last_error() or -1


def is_window_excluded(hwnd: int) -> bool:
    value = wintypes.DWORD()
    return (bool(_user32.GetWindowDisplayAffinity(hwnd, ctypes.byref(value)))
            and value.value == WDA_EXCLUDEFROMCAPTURE)


def _native_handle(widget: QWidget) -> int:
    """The window's handle, or 0 while it has none (winId() alone would create one)."""
    return int(widget.winId()) if widget.internalWinId() else 0


class CaptureProtection(QObject):
    """Applies one on/off choice to every window the app has now or opens later."""

    failed = Signal(str)  # why; at most once each time the protection is turned on

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self._enabled = False
        self._reported = False
        self._native: set[int] = set()  # windows the hook protected
        self._unhook: weakref.finalize | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def set_enabled(self, on: bool) -> None:
        """Takes effect at once on all open windows."""
        if on == self._enabled:
            return
        self._reported = False
        if on and not is_supported():
            self._report("it needs Windows 10 version 2004 or later")
            return
        self._enabled = on
        if on:
            self._install()
        else:
            self._remove()
        for widget in QApplication.topLevelWidgets():
            hwnd = _native_handle(widget)
            if hwnd:
                self._apply(hwnd, type(widget).__name__)
        if not on:
            for hwnd in self._native:
                set_window_excluded(hwnd, False)  # fails harmlessly if it has closed
            self._native.clear()
        log.info("capture protection %s", "on" if on else "off")

    def close(self) -> None:
        """Stop watching for new windows. Windows still open keep their current state."""
        self._remove()
        self._enabled = False

    # --- new windows -------------------------------------------------------------------------
    def eventFilter(self, obj: QObject, event: QEvent) -> bool:  # noqa: N802 - Qt override
        if (event.type() == QEvent.Type.WinIdChange and isinstance(obj, QWidget)
                and obj.isWindow()):
            hwnd = _native_handle(obj)
            if hwnd:
                self._apply(hwnd, type(obj).__name__)
        return False

    def _on_native_show(self, hwnd: int | None) -> None:
        if not self._enabled or not hwnd or _user32.GetAncestor(hwnd, GA_ROOT) != hwnd:
            return  # only top-level windows take the flag
        if is_window_excluded(hwnd):
            return  # a Qt window, done before it was shown
        self._native.add(hwnd)
        self._apply(hwnd, "native window")

    def _install(self) -> None:
        QApplication.instance().installEventFilter(self)
        ref = weakref.ref(self)

        def on_event(_hook, _event, hwnd, id_object, _child, _thread, _time) -> None:
            me = ref()
            if me is not None and id_object == OBJID_WINDOW:
                me._on_native_show(hwnd)

        proc = _WinEventProc(on_event)
        hook = _user32.SetWinEventHook(EVENT_OBJECT_SHOW, EVENT_OBJECT_SHOW, None, proc,
                                       os.getpid(), 0, WINEVENT_OUTOFCONTEXT)
        if not hook:
            self._report("Windows can't watch for new file dialogs")
            return

        def unhook(hook=hook, _proc=proc) -> None:  # keeps the callback alive until unhooked
            _user32.UnhookWinEvent(hook)

        self._unhook = weakref.finalize(self, unhook)

    def _remove(self) -> None:
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        if self._unhook is not None:
            self._unhook()
            self._unhook = None

    # --- one window --------------------------------------------------------------------------
    def _apply(self, hwnd: int, kind: str) -> None:
        err = set_window_excluded(hwnd, self._enabled)
        if not err or err == ERROR_INVALID_WINDOW_HANDLE:  # done, or it has closed already
            return
        log.warning("capture protection %s failed for %s (error %d)",
                    "on" if self._enabled else "off", kind, err)
        self._report(f"Windows refused it (error {err})")

    def _report(self, why: str) -> None:
        if not self._reported:
            self._reported = True
            log.warning("capture protection: %s", why)
            self.failed.emit(why)
