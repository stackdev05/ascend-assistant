"""WASAPI device enumeration and resolution by name.

Devices are stored in settings by *name* (indexes change when devices are plugged/unplugged).
"Call audio" is identified by its render (output) device name, e.g. "Headphones (USB Audio)";
the matching loopback capture device is "<render name> [Loopback]".

All functions take a PyAudio(-like) instance so they work with a fresh instance after a
re-initialise (PortAudio only refreshes its device list on Pa_Initialize) and with fakes in
tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import pyaudiowpatch as pyaudio

LOOPBACK_SUFFIX = " [Loopback]"


@dataclass(frozen=True)
class Device:
    index: int
    name: str
    rate: int
    channels: int
    loopback: bool = False

    @property
    def render_name(self) -> str:
        """For a loopback device: the output device it mirrors."""
        if self.loopback and self.name.endswith(LOOPBACK_SUFFIX):
            return self.name[: -len(LOOPBACK_SUFFIX)]
        return self.name


@dataclass(frozen=True)
class DeviceList:
    mics: tuple[str, ...] = ()
    renders: tuple[str, ...] = ()  # output devices that have a loopback twin
    default_mic: str | None = None
    default_render: str | None = None


@dataclass(frozen=True)
class Resolved:
    mic: Device | None
    loopback: Device | None
    output: Device | None  # render device used for the keep-alive stream
    mic_fell_back: bool = False
    loopback_fell_back: bool = False
    devices: DeviceList = field(default_factory=DeviceList)


def _to_device(info: dict, loopback: bool) -> Device:
    channels = int(info["maxOutputChannels"] if not loopback and info["maxInputChannels"] <= 0
                   else info["maxInputChannels"])
    return Device(index=int(info["index"]), name=str(info["name"]),
                  rate=int(info["defaultSampleRate"]), channels=max(1, channels),
                  loopback=loopback)


def wasapi_devices(pa) -> tuple[list[Device], list[Device], list[Device]]:
    """(mics, loopbacks, outputs) on the WASAPI host API."""
    try:
        api = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    except OSError:
        return [], [], []
    mics, loops, outs = [], [], []
    for i in range(pa.get_device_count()):
        info = pa.get_device_info_by_index(i)
        if info["hostApi"] != api["index"]:
            continue
        is_loop = bool(info.get("isLoopbackDevice"))
        if is_loop:
            loops.append(_to_device(info, True))
        elif info["maxInputChannels"] > 0:
            mics.append(_to_device(info, False))
        elif info["maxOutputChannels"] > 0:
            outs.append(_to_device(info, False))
    return mics, loops, outs


def _default_mic(pa, mics: list[Device]) -> Device | None:
    try:
        api = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
    except OSError:
        return None
    idx = api.get("defaultInputDevice", -1)
    return next((d for d in mics if d.index == idx), mics[0] if mics else None)


def _default_loopback(pa, loops: list[Device]) -> Device | None:
    try:
        info = pa.get_default_wasapi_loopback()
    except (OSError, LookupError):
        info = None
    if info:
        idx = int(info["index"])
        found = next((d for d in loops if d.index == idx), None)
        if found:
            return found
    return loops[0] if loops else None


def resolve(pa, mic_name: str, render_name: str) -> Resolved:
    """Pick devices for the saved names; "" or a missing device falls back to the default."""
    mics, loops, outs = wasapi_devices(pa)
    dmic = _default_mic(pa, mics)
    dloop = _default_loopback(pa, loops)

    mic = next((d for d in mics if d.name == mic_name), None) if mic_name else None
    mic_fell_back = bool(mic_name) and mic is None
    mic = mic or dmic

    loop = (next((d for d in loops if d.render_name == render_name), None)
            if render_name else None)
    loop_fell_back = bool(render_name) and loop is None
    loop = loop or dloop

    output = next((d for d in outs if loop and d.name == loop.render_name), None)

    devices = DeviceList(
        mics=tuple(d.name for d in mics),
        renders=tuple(d.render_name for d in loops),
        default_mic=dmic.name if dmic else None,
        default_render=dloop.render_name if dloop else None,
    )
    return Resolved(mic, loop, output, mic_fell_back, loop_fell_back, devices)
