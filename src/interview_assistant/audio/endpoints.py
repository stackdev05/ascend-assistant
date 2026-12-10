"""Watch Windows audio endpoints: default devices and the set of connected devices.

PortAudio only sees device changes after a full re-initialise, which briefly interrupts
capture, so it can't be polled. Instead this asks Windows Core Audio (IMMDeviceEnumerator,
plain ctypes COM, no extra dependency) for endpoint IDs every couple of seconds: a few
microseconds of work. AudioCapture decides whether a change matters (see refresh_reason).
"""

from __future__ import annotations

import ctypes
import logging
from ctypes import POINTER, WINFUNCTYPE, byref, c_uint, c_void_p, c_wchar_p
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

E_RENDER, E_CAPTURE, E_ALL = 0, 1, 2
ROLES = (0, 1)  # eConsole, eMultimedia (normally the same device; either may change)
DEVICE_STATE_ACTIVE = 0x1
CLSCTX_ALL = 0x17
COINIT_MULTITHREADED = 0x0
RPC_E_CHANGED_MODE = -2147417850

CLSID_MMDEVICE_ENUMERATOR = "{BCDE0395-E52F-467C-8E3D-C4579291692E}"
IID_IMMDEVICE_ENUMERATOR = "{A95664D2-9614-4F35-A746-DE8DB63617E6}"

HRESULT = ctypes.HRESULT


@dataclass(frozen=True)
class EndpointSnapshot:
    default_render: tuple[str, ...] = ()  # endpoint id per role
    default_capture: tuple[str, ...] = ()
    active: frozenset[str] = field(default_factory=frozenset)


class _GUID(ctypes.Structure):
    _fields_ = [("Data1", ctypes.c_ulong), ("Data2", ctypes.c_ushort),
                ("Data3", ctypes.c_ushort), ("Data4", ctypes.c_ubyte * 8)]


def _guid(text: str) -> _GUID:
    g = _GUID()
    ctypes.oledll.ole32.CLSIDFromString(c_wchar_p(text), byref(g))
    return g


def _method(ptr: c_void_p, index: int, *argtypes):
    """Bound COM vtable method `index` of interface pointer `ptr` (returns HRESULT)."""
    vtable = ctypes.cast(ptr, POINTER(c_void_p))[0]
    fn_addr = ctypes.cast(vtable, POINTER(c_void_p))[index]
    proto = WINFUNCTYPE(HRESULT, c_void_p, *argtypes)(fn_addr)
    return lambda *args: proto(ptr, *args)


def _release(ptr: c_void_p) -> None:
    if ptr:
        vtable = ctypes.cast(ptr, POINTER(c_void_p))[0]
        fn_addr = ctypes.cast(vtable, POINTER(c_void_p))[2]
        WINFUNCTYPE(ctypes.c_ulong, c_void_p)(fn_addr)(ptr)


class CoreAudioProbe:
    """Create and use on one thread (COM apartment rules)."""

    def __init__(self) -> None:
        ole32 = ctypes.oledll.ole32
        try:
            ole32.CoInitializeEx(None, COINIT_MULTITHREADED)
            self._co_init = True
        except OSError as e:
            if e.winerror != RPC_E_CHANGED_MODE:  # already initialised differently: fine
                raise
            self._co_init = False
        self._enum = c_void_p()
        ole32.CoCreateInstance(byref(_guid(CLSID_MMDEVICE_ENUMERATOR)), None, CLSCTX_ALL,
                               byref(_guid(IID_IMMDEVICE_ENUMERATOR)), byref(self._enum))

    def snapshot(self) -> EndpointSnapshot:
        return EndpointSnapshot(
            tuple(self._default_id(E_RENDER, r) for r in ROLES),
            tuple(self._default_id(E_CAPTURE, r) for r in ROLES),
            frozenset(self._active_ids()))

    def close(self) -> None:
        _release(self._enum)
        self._enum = c_void_p()
        if self._co_init:
            ctypes.oledll.ole32.CoUninitialize()
            self._co_init = False

    # IMMDeviceEnumerator: 3 EnumAudioEndpoints, 4 GetDefaultAudioEndpoint
    # IMMDeviceCollection: 3 GetCount, 4 Item.  IMMDevice: 5 GetId
    def _default_id(self, flow: int, role: int) -> str:
        dev = c_void_p()
        try:
            _method(self._enum, 4, c_uint, c_uint, POINTER(c_void_p))(flow, role, byref(dev))
        except OSError:  # E_NOTFOUND: no device of this kind
            return ""
        try:
            return _device_id(dev)
        finally:
            _release(dev)

    def _active_ids(self) -> list[str]:
        coll = c_void_p()
        _method(self._enum, 3, c_uint, c_uint, POINTER(c_void_p))(
            E_ALL, DEVICE_STATE_ACTIVE, byref(coll))
        try:
            count = c_uint()
            _method(coll, 3, POINTER(c_uint))(byref(count))
            ids = []
            for i in range(count.value):
                dev = c_void_p()
                _method(coll, 4, c_uint, POINTER(c_void_p))(i, byref(dev))
                try:
                    ids.append(_device_id(dev))
                finally:
                    _release(dev)
            return ids
        finally:
            _release(coll)


def _device_id(dev: c_void_p) -> str:
    text = c_wchar_p()
    _method(dev, 5, POINTER(c_wchar_p))(byref(text))
    try:
        return text.value or ""
    finally:
        ctypes.windll.ole32.CoTaskMemFree(text)
