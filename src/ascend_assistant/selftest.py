"""`--self-test`: check that this build can run here, without opening the window.

Used by packaging/build.ps1 on the freshly built exe, and useful on a new PC. Each check
reports ok / warn / FAIL; the exit code is 1 if any check failed. warn means "works, but not
fully usable yet" (no audio device on a VM, model not downloaded yet). The report goes to
the log, to --report FILE if given, and to stdout when there is a console. It never contains
the API key, transcript text or audio.
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable
from pathlib import Path

import numpy as np

log = logging.getLogger("selftest")

OK, WARN, FAIL = "ok", "warn", "FAIL"


def _check_qt() -> tuple[str, str]:
    from PySide6.QtGui import QIcon
    from PySide6.QtNetwork import QLocalServer
    from PySide6.QtWidgets import QApplication

    from .config.settings import Settings
    from .ui import theme
    from .ui.main_window import MainWindow
    from .ui.settings_panel import SettingsPanel

    app = QApplication.instance() or QApplication([])
    theme.apply_theme(app)
    qss = Path(theme._QSS_FILE)
    if not qss.is_file() or not app.styleSheet():
        return FAIL, f"theme not found at {qss}"
    icon = QIcon(str(Path(__file__).with_name("assets") / "app.ico"))
    if icon.isNull() or not icon.availableSizes():
        return FAIL, "app icon missing or the ICO image plugin is not bundled"
    from .ui import icons as ui_icons

    names = ui_icons.names()
    broken = [n for n in names if ui_icons.pixmap(n, "text", 16).toImage().isNull()]
    if not names or broken:
        return FAIL, f"UI icons missing or broken: {broken or 'none found'}"
    window = MainWindow()  # built, never shown
    window.set_window_mode(True, 0.9, False)
    panel = SettingsPanel(Settings(), window)
    sections = len(panel.sections)
    panel.deleteLater()
    window.deleteLater()
    QLocalServer  # noqa: B018 - QtNetwork (single-instance guard) imports
    return OK, (f"Qt {app.platformName()}: theme, {len(names)} icons, main window, settings "
                f"panel ({sections} sections)")


def _check_capture() -> tuple[str, str]:
    from PySide6.QtWidgets import QApplication, QWidget

    from .core import capture_protection as cp

    if not cp.is_supported():
        return WARN, "hiding from screen capture needs Windows 10 version 2004 or later"
    app = QApplication.instance() or QApplication([])  # noqa: F841 - must outlive the window
    window = QWidget()  # gets a native window, never shown
    hwnd = int(window.winId())
    err = cp.set_window_excluded(hwnd, True)
    excluded = cp.is_window_excluded(hwnd)
    window.deleteLater()
    if err or not excluded:
        return WARN, f"Windows refused to hide a window from screen capture (error {err})"
    return OK, "windows can be hidden from screen capture"


def _check_settings() -> tuple[str, str]:
    from .config import paths
    from .config import settings as sm

    s = sm.load()
    return OK, f"settings readable ({paths.settings_file()}); ASR model {s.asr.model}"


def _check_documents() -> tuple[str, str]:
    import tempfile
    import zipfile

    from PySide6.QtGui import QPainter, QPdfWriter
    from PySide6.QtWidgets import QApplication

    from .core.documents import extract_text

    app = QApplication.instance() or QApplication([])  # noqa: F841 - fonts need it
    with tempfile.TemporaryDirectory() as folder:
        pdf, docx = Path(folder) / "t.pdf", Path(folder) / "t.docx"
        writer = QPdfWriter(str(pdf))  # must outlive the painter
        painter = QPainter(writer)
        painter.drawText(500, 500, "Resume")
        painter.end()
        with zipfile.ZipFile(docx, "w") as z:
            z.writestr("_rels/.rels", "<Relationships/>")
            z.writestr("word/document.xml", "<w:document xmlns:w='w'><w:p><w:r><w:t>Resume"
                                            "</w:t></w:r></w:p></w:document>")
        for path in (pdf, docx):
            if extract_text(path) != "Resume":
                return FAIL, f"a test {path.suffix} file was not read correctly"
    return OK, "PDF and Word files can be read"


def _check_keyring() -> tuple[str, str]:
    import keyring

    from .config import secrets

    backend = keyring.get_keyring()
    name = f"{type(backend).__module__}.{type(backend).__name__}"
    if "Windows" not in name:
        return FAIL, f"no Windows Credential Manager backend (got {name})"
    from .llm.providers import PROVIDERS

    stored = [p.label for pid, p in PROVIDERS.items() if secrets.get_llm_key(pid) is not None]
    keys = f"keys stored: {', '.join(stored)}" if stored else "no AI key stored yet"
    return OK, f"Credential Manager available; {keys}"


def _check_vad() -> tuple[str, str]:
    from .audio.vad import FRAME, SileroVad, default_model_path

    vad = SileroVad()
    p = vad(np.zeros(FRAME, dtype=np.float32))
    if not 0.0 <= p <= 1.0:
        return FAIL, f"Silero VAD returned {p}"
    return OK, f"Silero VAD runs ({Path(default_model_path()).name})"


def _check_whisper() -> tuple[str, str]:
    import ctranslate2

    from .asr.model_manager import hf_fetch, whisper_loader
    from .config import paths
    from .config import settings as sm

    name = sm.load().asr.model
    try:
        path = hf_fetch(name, paths.models_dir(), True)
    except Exception:  # noqa: BLE001 - not cached
        return WARN, (f"ctranslate2 {ctranslate2.__version__} loads; model {name} not "
                      "downloaded yet (downloads on first start)")
    t0 = time.monotonic()
    model = whisper_loader(path, 2)
    segments, _ = model.transcribe(np.zeros(16000, dtype=np.float32), language="en",
                                   beam_size=1, vad_filter=False, without_timestamps=True)
    list(segments)
    where = "bundled with the app" if paths.bundled_models_dir() else "downloaded"
    return OK, f"Whisper {name} ({where}) loads and transcribes ({time.monotonic() - t0:.1f}s)"


def _check_audio() -> tuple[str, str]:
    from .audio.capture import AudioCapture, SourceState
    from .config.settings import AudioSettings

    cap = AudioCapture(AudioSettings())
    frames = {"mic": 0, "loopback": 0}

    def count(source: str, pcm: np.ndarray, t: float) -> None:
        frames[source] += len(pcm)

    cap.add_consumer(count)
    cap.start()
    try:
        end = time.monotonic() + 4.0
        while time.monotonic() < end and not all(frames.values()):
            time.sleep(0.1)
        st = cap.status()
    finally:
        cap.stop()
    parts = [f"{src} '{s.device or '-'}' {frames[src] / 16000:.1f}s audio"
             for src, s in st.items()]
    if all(frames.values()):
        return OK, "; ".join(parts)
    missing = [src for src, s in st.items() if s.state is SourceState.NO_DEVICE]
    if missing:
        return WARN, f"no device for {', '.join(missing)}: " + "; ".join(parts)
    return FAIL, "streams opened but delivered no audio: " + "; ".join(parts)


def _check_llm_client() -> tuple[str, str]:
    from .llm.providers import PROVIDERS, Endpoint, make_client

    for pid in PROVIDERS:  # builds each HTTP client only
        make_client(Endpoint(pid, "self-test-not-a-key"))
    names = ", ".join(p.label for p in PROVIDERS.values())
    return OK, f"AI clients build: {names} (no network call)"


def _check_hotkeys() -> tuple[str, str]:
    from .config.defaults import DEFAULT_HOTKEYS
    from .core import hotkeys as hk

    bad = [t for t in DEFAULT_HOTKEYS.values() if hk.parse(t) is None]
    return (FAIL, f"cannot parse {bad}") if bad else (OK, "default hotkeys parse")


CHECKS: list[tuple[str, Callable[[], tuple[str, str]]]] = [
    ("qt", _check_qt),
    ("capture", _check_capture),
    ("settings", _check_settings),
    ("documents", _check_documents),
    ("keyring", _check_keyring),
    ("vad", _check_vad),
    ("whisper", _check_whisper),
    ("audio", _check_audio),
    ("llm", _check_llm_client),
    ("hotkeys", _check_hotkeys),
]


def run(report: Path | None = None) -> int:
    from . import __version__

    lines = [f"Ascend Assistant {__version__} self-test"]
    failed = False
    for name, check in CHECKS:
        try:
            status, detail = check()
        except Exception as e:  # noqa: BLE001
            status, detail = FAIL, f"{type(e).__name__}: {e}"
            log.error("self-test %s:\n%s", name, traceback.format_exc())
        failed |= status == FAIL
        lines.append(f"[{status:>4}] {name:9s} {detail}")
    lines.append("RESULT: " + ("FAIL" if failed else "PASS"))
    text = "\n".join(lines)
    for line in lines:
        log.info("%s", line)
    if report is not None:
        report.write_text(text + "\n", encoding="utf-8")
    try:
        print(text, flush=True)
    except (AttributeError, OSError, ValueError):  # windowed exe: no console
        pass
    return 1 if failed else 0
