# Interview Assistant

A lightweight Windows 11 desktop app for interview practice. It transcribes your microphone ("You") and the call audio ("Interviewer") locally with Faster-Whisper. When you press a hotkey or click Suggest Answer, it streams a suggested answer from DeepSeek.

Audio is processed on your machine and never saved. The transcript lives in memory only. If you transcribe a call, tell the other participants where local law requires it.

## Development setup

Requirements: Windows 11, Python 3.12 x64, the Visual C++ 2015+ x64 runtime.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -U pip wheel
.\.venv\Scripts\python -m pip install -e .[dev]
.\.venv\Scripts\python scripts\env_check.py
```

`env_check.py` lists your audio devices and records a few seconds from the mic and the call audio. It also downloads the Whisper `small.en` model (about 480 MB, cached under `%LOCALAPPDATA%\InterviewAssistant\models`) and measures how fast it runs. To also test the DeepSeek API, set `DEEPSEEK_API_KEY` in your environment first.

If the mic only records silence, check that **Settings → Privacy & security → Microphone → Let desktop apps access your microphone** is on.

Use headphones during calls. Without them the mic picks up the interviewer's voice from your speakers.
