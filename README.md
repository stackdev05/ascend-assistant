# Ascend Assistant

A lightweight Windows 11 desktop app for interview practice. It transcribes your microphone ("You") and the call audio ("Interviewer"), either locally with Faster-Whisper or in the cloud with Deepgram. When you press a hotkey or click Suggest Answer, it streams a suggested answer from the AI provider you choose: DeepSeek, Claude or Gemini.

Audio is never saved, and the transcript lives in memory only. With the **Local** engine (the default), audio never leaves your machine. With **Deepgram**, the audio of each sentence is sent to Deepgram over HTTPS to be transcribed. If you transcribe a call, tell the other participants where local law requires it.

## Install

1. Unzip `AscendAssistant-<version>-win64.zip` to a folder you can write to, such as `%LOCALAPPDATA%\Programs\AscendAssistant`.
2. Run `AscendAssistant.exe`. The build is not code-signed, so Windows SmartScreen may warn on first start: click **More info → Run anyway**.
3. On first start the speech model downloads once (about 480 MB for `small.en`, 145 MB for `base.en`). The status shows the progress.
4. Open **⚙ Settings → API**, select your AI provider (DeepSeek, Claude or Gemini), paste its API key, click **Test Connection**, then **Set as current**. Keys are stored in Windows Credential Manager, never in a file.

The status turns green **Listening** only when the model is ready, both audio streams are delivering sound, and an API key is set.

Nothing else needs installing: the Visual C++ runtime and all libraries are inside the folder.

## Use

| Hotkey (works from any app) | Action |
|---|---|
| Ctrl+Shift+A | Suggest an answer to the latest question |
| Ctrl+Shift+R | Suggest a different answer |
| Ctrl+Shift+X | Clear the answer |
| Ctrl+Shift+S | Pause / resume listening |
| Ctrl+Shift+H | Hide / show the window (listening continues) |

Change them in **Settings → Hotkeys**; a combination another app already uses is marked red.

- **⤡ Compact** (top right) switches to a small window that stays on top of other apps. It shows the answer and the last few transcript lines. Drag it by its header, resize it from the bottom-right corner, and set its opacity in **Settings → Display**. Each mode remembers its own size and position.
- **Settings → Display → Hide from screen capture and the taskbar** (off by default) leaves the app out of screenshots, recordings and screen sharing, while you still see it on your own screen. It also removes the taskbar button. It needs Windows 10 version 2004 or later.
  - It works with tools that respect this Windows setting. It can't stop a camera, capture hardware or special capture drivers, so test it with the tool you use.
  - Without a taskbar button, bring back a minimized window with Ctrl+Shift+H, or by starting the app again.
  - The app can still appear in Alt+Tab, and it always shows in Task Manager.
  - Some interviews and exams don't allow assistance tools. Following their rules is up to you.
- Pick the microphone and the call audio device in **Settings → Audio**. "Call audio" is the speakers or headset the call plays through.
- Use headphones during calls. Without them the mic also hears the interviewer from your speakers; the app drops those echo lines, but headphones are more reliable.
- **Settings → Transcription** lists the two engines. Select one to see its settings, then click **Set as current** (or double-click it):
  - **Local (this PC):** Faster-Whisper on your CPU. It works offline, and audio never leaves the PC. If lines appear too slowly, choose `base.en` (about 3× faster, a little less accurate), or shorten the end-of-sentence pause.
  - **Deepgram (cloud):** usually faster and more accurate, and light on the CPU. It needs an internet connection and a [Deepgram](https://deepgram.com) API key: paste the key and click **Test Connection**. The key is stored in Windows Credential Manager. Deepgram bills per second of audio sent. The page shows the key's balance; reading it needs a key with the Owner or Admin role (a Member key can transcribe but not see the balance).
- **Settings → Prompts** holds what the AI should know about each job. Keep one prompt per job and choose which one is current. Check **Job Description**, **Resume** or **Proposal** to show its field; only what is checked is sent. **Upload PDF or Word** reads the text of a PDF or `.docx` resume into the field, where you can correct it. The file is read on this PC and isn't kept. Scanned PDFs have no text to read, so paste the text instead. These texts are saved on this PC in the settings file and sent to the current AI provider with every suggestion.
- **Settings → API** lists the AI providers. The current one writes both the suggested answers and the interview summaries, and only it receives transcript text:
  - **DeepSeek:** fast and low-cost; the page shows the account balance.
  - **Claude:** Anthropic's models (Opus 5.5 by default, or Sonnet / Haiku 5.5). Claude always reasons a little; "Think before answering" raises how much. Temperature isn't used. On Opus and Sonnet a declined request is retried on another Claude model automatically.
  - **Gemini:** Google's models (Gemini 3.8 Flash by default). Google doesn't offer the API in every country; from an unsupported location the app says so.
- **Settings → Usage** lists the paid services: DeepSeek, Claude, Gemini (answers and summaries) and Deepgram (transcription). Select one to see its estimated cost per day for the last 30 days; the line above the list adds them all up. It counts on this PC from list prices; your exact bills are on each provider's dashboard.

## Troubleshooting

- **Self-test:** run `AscendAssistant.exe --self-test --report result.txt`. It checks Qt, Credential Manager, the speech models, both audio streams and the AI clients, then writes `result.txt` (exit code 0 = pass). It never includes your key, transcript or audio.
- **Logs:** `%LOCALAPPDATA%\AscendAssistant\logs\app.log` (also linked in Settings → About). Logs contain timings and status changes, never transcript or answer text.
- **The mic only records silence:** check that **Settings → Privacy & security → Microphone → Let desktop apps access your microphone** is on.
- **Settings file:** `%APPDATA%\AscendAssistant\settings.json`. Delete it to return to defaults (your API keys stay in Credential Manager).

## Development setup

Requirements: Windows 11, Python 3.12 x64, the Visual C++ 2015+ x64 runtime.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python -m pip install -U pip wheel
.\.venv\Scripts\python -m pip install -e .[dev]
.\.venv\Scripts\python scripts\env_check.py
.\.venv\Scripts\python -m ascend_assistant          # run from source
.\.venv\Scripts\python -m pytest                       # tests
```

`env_check.py` lists your audio devices and records a few seconds from the mic and the call audio. It also downloads the Whisper `small.en` model (cached under `%LOCALAPPDATA%\AscendAssistant\models`) and measures how fast it runs. To also test the DeepSeek API, set `DEEPSEEK_API_KEY` in your environment first.

## Build the exe

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

This runs PyInstaller with `packaging\ascend_assistant.spec`, then runs the new exe with `--self-test`, and zips the folder. It produces:

- `dist\AscendAssistant\AscendAssistant.exe` (one-folder build, about 310 MB)
- `dist\AscendAssistant-<version>-win64.zip` (about 125 MB)

Options:

- `-BundleModel` copies the models already downloaded on this PC into `dist\AscendAssistant\models`, for an offline build that needs no download on first start. The exe uses that folder whenever it exists.
- `-NoZip` skips the zip.
- `-SkipSelfTest` skips the self-test, for example on a build machine without audio devices.

The app icon is generated by `packaging\make_icon.py` from `packaging\logo.svg` and `packaging\logo-small.svg` (16–32 px).
