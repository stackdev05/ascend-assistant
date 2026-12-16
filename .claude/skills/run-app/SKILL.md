---
name: run-app
description: Run Interview Assistant from source, or screenshot its windows and Settings pages, without touching the developer's real settings, usage log or saved interviews. Use to see a UI change, check a layout at a given size, or try the real app (audio, transcription, DeepSeek) after a change.
---

# Run the app or screenshot it

There are two ways to look at the app. Pick the lighter one that answers the question.

## 1. Screenshots with sample data (no audio, models, key or network)

Use this for layout, styling and text changes. It is fast and safe to run at any time.

```powershell
.venv\Scripts\python .claude\skills\run-app\screenshot.py OUT_DIR [targets...] [--size WxH]
```

- **Targets:**
  - `main`: the full window, with a sample transcript and answer.
  - `compact`: the compact window.
  - `settings`: every Settings page.
  - `settings:<Page title>`: one page, e.g. `settings:Prompts`.
- **Default targets:** `main compact settings`.
- **`--size WxH`:** sets the window or panel size, e.g. `--size 760x500`, the panel's minimum.
- **Where the files go:** `OUT_DIR\main.png`, `compact.png` and `settings_<page>.png`. Put
  OUT_DIR in the session scratchpad, never in the repo.
- **Isolation:** the script uses a throwaway data folder and an empty keyring. No key is read,
  so the balance check makes no network call.

Open the PNGs with the Read tool and look at them. Check for:
- clipped or overlapping text;
- buttons that are cut off;
- a page wider than the panel, which shows as a horizontal cut-off or a scroll bar.

To show a page with specific settings, such as a filled prompt list or a long name, copy the
script into the scratchpad and change the `Settings` it builds. Don't add one-off cases to this
file.

## 2. The real app, on a throwaway data folder

Use this for flows that need real audio, transcription, hotkeys or DeepSeek.

```powershell
powershell -ExecutionPolicy Bypass -File .claude\skills\run-app\run_temp.ps1 [-KeepData] [-DebugLog]
```

- **Data folder:** settings, logs, `usage.json` and `interviews.json` go to
  `%TEMP%\ia-run-<time>`. The Whisper models already downloaded are reused through a junction,
  so nothing is downloaded again.
- **API key:** read from Credential Manager as usual. Real DeepSeek calls cost real money, so
  only trigger them when the task needs it.
- **Blocking:** the window stays open until it is closed. Start the script with
  `run_in_background`, and tell the developer what to try in the window.
- **Cleanup:** the data folder is deleted on exit, unless `-KeepData` is given. Then the logs
  are in `<data folder>\local\InterviewAssistant\logs`.
- **Another copy running:** the script refuses to start (exit code 2) when another copy of the
  app is running, whether the exe or one started from source. A second launch would only bring
  that window to the front. The developer often keeps their own copy open, and it holds the
  default hotkeys. Ask them to close it, and **never stop it yourself**.

## Don't

- Run `python -m interview_assistant` directly for testing. It uses the developer's real
  settings, usage log and interview list.
- Put screenshots or data folders inside the repo.
