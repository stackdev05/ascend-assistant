# Ascend Assistant: notes for coding agents

A Windows desktop app (Python 3.12, PySide6). It captures the microphone and the call audio
(WASAPI loopback) and transcribes both, either locally with Faster-Whisper (the default) or
with Deepgram in the cloud. It streams a suggested answer from the current AI provider
(DeepSeek, Claude or Gemini) when the user presses a hotkey. It ships as a one-folder
PyInstaller exe. Windows only.

## Commands

Run these in PowerShell from the repo root. `git` may not be on PATH; it lives at
`C:\Program Files\Git\cmd\git.exe`.

| What | Command |
|---|---|
| Setup | README → *Development setup* (`.venv`, `pip install -e .[dev]`) |
| Run from source | `.venv\Scripts\python -m ascend_assistant` (add `--debug` for verbose logs) |
| Lint (must be clean) | `.venv\Scripts\ruff check src tests packaging` (line length 100) |
| Tests | `.venv\Scripts\python -m pytest -q` (about 300 tests, under a minute) |
| Build the exe | `powershell -ExecutionPolicy Bypass -File packaging\build.ps1` (must end with `RESULT: PASS`) |

- **Run from source:** use the **run-app** skill instead. It runs on a throwaway data folder
  and can screenshot the UI without audio.
- **Publish a version:** use the **release** skill.
- **Integration tests:** `tests/integration` use real devices and downloaded models. They skip
  when those are missing.

## Layout (`src/ascend_assistant`)

- `app.py`: the composition root. It owns the settings and wires the UI to the services.
  `selftest.py` backs `--self-test`.
- `audio/`
  - `capture.py`: mic + loopback via PyAudioWPatch, with a silent keep-alive stream and a
    watchdog that reconnects.
  - `devices.py`, `endpoints.py`: device follow-up through Core Audio polling with ctypes
    COM.
  - `vad.py`: the Silero VAD v6 ONNX model, which ships with faster-whisper.
  - `dsp.py`: small DSP helpers.
- `asr/`
  - `service.py`: audio frames in, transcript lines out. It picks the current engine
    (`asr.engine`: `local` or `deepgram`).
  - `transcriber.py`: one worker thread and one engine.
  - `deepgram.py`: one HTTPS request per finished utterance (a WAV in memory, sent to
    `POST /v1/listen`). `DeepgramEngine` has the same `transcribe()` call shape as
    faster-whisper's model, so the transcriber, echo gate and filters work unchanged.
    It reports the seconds sent per utterance (`cloud_usage` signal → `usage.json`), and
    `DeepgramClient.balance()` reads the project's balance, which needs an Owner/Admin key
    (a Member key gets 403).
  - `filters.py`: drops Whisper hallucinations, repeated lines and echo.
  - `model_manager.py`: download, load and warm-up.
- `llm/`
  - `providers.py`: the provider registry (`PROVIDERS`, `Endpoint`, `make_client`). One
    provider is current (`llm.provider`); it writes both answers and summaries.
  - `errors.py`: `ErrorKind`, `LlmError` and the messages, named by provider.
  - `deepseek.py`: `OpenAiStyleClient` (the shared streaming loop over the OpenAI SDK) and
    `DeepSeekClient`: usage, thinking, balance and error mapping.
  - `claude.py`: the official `anthropic` SDK. System prompt as a cached top-level `system`,
    effort instead of thinking on/off, no temperature, server-side refusal fallbacks on
    Opus/Sonnet.
  - `gemini.py`: Gemini's OpenAI-compatible endpoint (`reasoning_effort` minimal/low). A
    "location is not supported" answer maps to `ErrorKind.REGION`.
  - `worker.py`: runs one streaming request at a time; clients are cached per `Endpoint`.
  - `context.py`: builds the messages from the current saved prompt and the transcript.
  - `summary.py`: the summary at the top of a saved interview.
- `core/`
  - `transcript.py`: the in-memory transcript, the single source of truth.
  - `hotkeys.py`: Win32 `RegisterHotKey` with no keyboard hook.
  - `health.py`: the status model.
  - `taskbar.py`: removes the main window's taskbar button (a hidden owner window).
  - `capture_protection.py`: hides every app window from screen capture while
    `display.hide_from_capture` is on (Win32 `SetWindowDisplayAffinity`).
  - `usage.py`: daily cost log per service (`usage.json` version 2: DeepSeek, Claude, Gemini
    in tokens, Deepgram in seconds of audio), plus every price table.
  - `library.py`: the saved-interview index.
  - `documents.py`: the text of an uploaded résumé (PDF through `pypdf`, .docx through the
    standard library).
  - `export.py`: Markdown output.
  - `logging_setup.py`: redacts secrets.
  - `single_instance.py`: a second launch only activates the first window.
- `config/`
  - `settings.py`: dataclasses ↔ JSON, with tolerant load, `_migrate` and atomic save.
  - `defaults.py`, `paths.py`.
  - `secrets.py`: keyring access.
- `ui/`
  - `main_window.py`.
  - `settings_panel.py`: one dialog with one `Section` class per page.
  - `theme.py` + `theme.qss`.
  - `icons.py`: Lucide SVGs in `assets/icons`.
  - `interview_viewer.py`, `widgets/`.

Data lives in two places:
- `%APPDATA%\AscendAssistant\settings.json`
- `%LOCALAPPDATA%\AscendAssistant\`: `models\`, `logs\`, `usage.json`, `interviews.json`

## Rules

### Privacy (a product promise, so don't weaken it)

- Audio is never written to disk.
- Audio leaves the PC only while Deepgram is the current transcription engine. Then each
  utterance is sent to Deepgram over HTTPS. Local stays the default, and the UI states this
  wherever Deepgram is chosen.
- API keys live only in Windows Credential Manager (keyring service `AscendAssistant`,
  through `config/secrets.py`): users `deepseek_api_key`, `anthropic_api_key` (Claude),
  `gemini_api_key` and `deepgram_api_key`. They never go in settings, logs, tests, fixtures,
  docs or commits. The log redaction covers `sk-…` (DeepSeek and Claude), `AIza…` (Gemini),
  `Bearer …` and Deepgram's `Token …` header.
- Logs record events, status codes and counts only. They never contain transcript, answer,
  prompt, résumé, job description, summary or balance text, or saved file names or paths.
- `usage.json` and `interviews.json` hold counts, seconds, costs, dates and paths. They hold
  no text.

### Settings

- **Adding a field:**
  1. Give it a dataclass default.
  2. Clamp and validate it in `Settings.from_dict`.
  3. Add a `_migrate` step if old files need converting.
- **Panel behaviour:** the Settings panel edits a copy. Save and Apply emit it; Cancel
  discards it.
- **Writing a page:** a page implements `load`, `apply` and `reset_defaults`. Set
  `resettable = False` or `reset_hint` as needed.
- **Page width:** pages must fit the minimum panel width.
  `test_settings_pages_fit_the_minimum_panel_width` checks this.
- **Prompts:** the system prompt is fixed (`SYSTEM_PROMPT` in `defaults.py`). What varies is the
  user message: `llm.prompts` plus `llm.current_prompt`. A saved prompt has a name, a job
  description, a résumé and a proposal, each with a `use_…` value (off = kept, not sent).
  `llm/context.py` builds the message; the UI doesn't show it.

### Threads

Audio, ASR and LLM work runs off the UI thread and reports through Qt signals. Never touch a
widget from a worker thread.

### UI

- **Theme and fonts:**
  - The dark theme comes from `theme.qss`.
  - The UI font is fixed at Segoe UI Variable Text 10 pt (`theme.ui_font`).
  - The font-size setting changes only the transcript and the answer (`content_font`).
- **Icons:** Lucide SVGs (ISC license), copied into `assets/icons` in the same format.
  `--self-test` counts them.
- **Action bar:** 34×34 icon-only buttons, each with a tooltip.
- **Hide from screen capture:** off by default. `CaptureProtection` covers new windows by
  itself, so don't call `SetWindowDisplayAffinity` anywhere else. Never tell the user it hides
  the app from everything. The same setting removes the taskbar button; minimizing then hides
  the window, and the hotkey or a second launch brings it back.
- **Speaker labels:** "You" and "Interviewer" everywhere: the transcript view, the LLM context
  and saved files.

### DeepSeek

- Thinking is off by default, and it is always sent explicitly (`extra_body` `thinking`).
- With thinking on:
  - send `reasoning_effort: "low"`;
  - add 16384 to `max_tokens`;
  - don't send `temperature`, because it has no effect while thinking.
- Prices are in `core/usage.py`: `PRICES` (DeepSeek), `CLAUDE_PRICES`, `GEMINI_PRICES`
  (dated entries) and `DEEPGRAM_PRICES` (per minute of audio). Update them when a service
  changes its prices.

### Claude and Gemini

- Claude: never send `temperature` or `thinking`; the Thinking switch maps to
  `output_config.effort` (`low` off, `medium` on), with headroom added to `max_tokens`.
- Gemini: `reasoning_effort` is `minimal` with thinking off, `low` with it on.
- The Temperature field is disabled for providers that don't take it
  (`Provider.takes_temperature`).

### Tests

- `tests/conftest.py` points APPDATA and LOCALAPPDATA at temporary folders and swaps in an
  in-memory keyring. Never use the real Credential Manager or the real data folders.
- Global hotkeys in tests: use only **Ctrl+Alt+Shift+F13–F21**. The developer often has their
  own copy of the app running, which holds the default hotkeys.
- LLM tests use `tests/fakes.py` (`FakeSdk`, `fake_client_factory(sdk)(Endpoint)`) or the
  local server in `tests/integration`. Claude tests run the real SDK over
  `anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(...))` serving SSE
  (`tests/unit/test_providers.py`).
  Deepgram tests use `httpx2.MockTransport` or a fake client (`tests/unit/test_deepgram.py`).
  Tests never call a real API.
- Monkeypatch `QMessageBox` and `QInputDialog` in tests. The `no_save_prompt` fixture answers
  the app's "save this interview?" prompt.
- Known noise: `Windows fatal exception: code 0x8001010d` during audio tests is a handled COM
  exception that faulthandler prints. The tests still pass.

### Processes

Don't stop processes you didn't start. The developer's own copy of the app may be running.

### Decisions already made (don't propose these again)

- A startup agreement dialog: not wanted.
- A second settings window: no. All configuration stays in the one Settings panel.

## Git and versions

- **Branch and remote:** `main`, pushed to GitHub (`origin`). Commit and push only when
  asked.
- **Version:** the number lives in two places that must match: `pyproject.toml` and
  `src/ascend_assistant/__init__.py`.
