"""Remove a window's taskbar button.

Windows gives a button to every visible top-level window that has no owner. Giving the window
a hidden owner removes the button and changes nothing else: same frame, opacity and on-top
state. Qt's own ways to do it have side effects: a Tool window gets another title bar, and Qt
doesn't quit when a window with a transient parent closes.

Qt clears an owner it doesn't know about each time it shows the window. So the owner is set on
the messages Windows sends after that and before the taskbar looks. Showing the window without
it brings the button back.
"""

from __future__ import annotations

import ctypes
import logging
from ctypes import wintypes

log = logging.getLogger(__name__)

GWLP_HWNDPARENT = -8  # for a top-level window this is its owner
GW_OWNER = 4
WM_SHOWWINDOW = 0x0018
WM_WINDOWPOSCHANGING = 0x0046  # all that a minimized window gets when it is restored

_user32 = ctypes.WinDLL("user32", use_last_error=True)
_user32.CreateWindowExW.argtypes = (
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD, ctypes.c_int,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND, wintypes.HMENU,
    wintypes.HINSTANCE, wintypes.LPVOID)
_user32.CreateWindowExW.restype = wintypes.HWND
_user32.SetWindowLongPtrW.argtypes = (wintypes.HWND, ctypes.c_int, ctypes.c_ssize_t)
_user32.SetWindowLongPtrW.restype = ctypes.c_ssize_t
_user32.GetWindow.argtypes = (wintypes.HWND, wintypes.UINT)
_user32.GetWindow.restype = wintypes.HWND

_owner = 0  # never shown; lives until the process ends, because closing it closes its windows


def _hidden_owner() -> int:
    global _owner
    if not _owner:
        _owner = _user32.CreateWindowExW(0, "STATIC", None, 0, 0, 0, 0, 0, None, None, None,
                                         None) or 0
    return _owner


def keep_button_removed(message: int) -> None:
    """Call it from nativeEvent() with the address of the MSG, for every message."""
    msg = wintypes.MSG.from_address(message)
    if msg.message in (WM_SHOWWINDOW, WM_WINDOWPOSCHANGING) and has_taskbar_button(msg.hWnd):
        remove_taskbar_button(msg.hWnd)


def remove_taskbar_button(hwnd: int) -> bool:
    """Only works while the window is about to be shown."""
    owner = _hidden_owner()
    ctypes.set_last_error(0)
    if not owner or (not _user32.SetWindowLongPtrW(hwnd, GWLP_HWNDPARENT, owner)
                     and ctypes.get_last_error()):
        log.warning("could not remove the taskbar button (error %d)", ctypes.get_last_error())
        return False
    return True


def has_taskbar_button(hwnd: int) -> bool:
    return not _user32.GetWindow(hwnd, GW_OWNER)
