# PyInstaller spec: one-folder, windowed build -> dist/InterviewAssistant/InterviewAssistant.exe
# Build with packaging/build.ps1 (it also self-tests and zips the result).
# One-folder, not one-file: one-file would unpack ~300 MB to %TEMP% on every start.
from pathlib import Path

from PyInstaller.utils.hooks import collect_data_files, collect_dynamic_libs

ROOT = Path(SPECPATH).parent
SRC = ROOT / "src"
PKG = SRC / "interview_assistant"

datas = [
    (str(PKG / "ui" / "theme.qss"), "interview_assistant/ui"),
    (str(PKG / "assets" / "app.ico"), "interview_assistant/assets"),
    (str(PKG / "assets" / "icons"), "interview_assistant/assets/icons"),  # Lucide (ISC)
]
datas += collect_data_files("faster_whisper")  # assets/silero_vad_v6.onnx (the VAD model)
binaries = collect_dynamic_libs("ctranslate2")  # ctranslate2.dll, libiomp5md.dll, ...

excludes = [
    # never imported by the app; keep the build small
    "tkinter", "matplotlib", "scipy", "pandas", "torch", "IPython", "jupyter",
    "pytest", "_pytest", "pytestqt", "ruff", "PyInstaller",
]

a = Analysis(
    [str(ROOT / "packaging" / "launcher.py")],
    pathex=[str(SRC)],
    binaries=binaries,
    datas=datas,
    hiddenimports=["keyring.backends.Windows"],
    excludes=excludes,
    noarchive=False,
)
# Qt's software OpenGL fallback (20 MB) is unused by a widgets-only app, and the UI is
# English-only, so Qt's translations of its own dialogs are not needed either.
a.binaries = [b for b in a.binaries if Path(b[0]).name.lower() != "opengl32sw.dll"]
a.datas = [d for d in a.datas if not d[0].replace("\\", "/").startswith("PySide6/translations/")]

pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="InterviewAssistant",
    icon=str(PKG / "assets" / "app.ico"),
    console=False,
    upx=False,  # UPX-packed DLLs trip antivirus scanners and slow down start-up
)
coll = COLLECT(exe, a.binaries, a.datas, name="InterviewAssistant", upx=False)
