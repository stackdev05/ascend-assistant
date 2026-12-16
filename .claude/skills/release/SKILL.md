---
name: release
description: Publish a new version of Interview Assistant: bump the version, run lint and tests, build and self-test the exe, commit and push, then create the GitHub release with the zip. Use when the developer asks to release, publish or ship a version, or to upload the exe to GitHub.
---

# Release a version

A release is public: anyone can download it. Do the steps in order, and stop at the first
failure. Don't skip a step to get past it. Before step 6, confirm the version number and the
notes with the developer, unless they already gave them.

## 1. Pick the version

- Find the last release: `git tag --sort=-v:refname` (tags are `vX.Y.Z`). Read what changed
  since then with `git log --oneline <last tag>..HEAD`.
- Pick the next number:
  - patch: fixes only;
  - minor: new features;
  - major: breaking changes to settings or data.
- Set the number in **both** places, which must match:
  - `pyproject.toml` → `version = "X.Y.Z"`
  - `src/interview_assistant/__init__.py` → `__version__ = "X.Y.Z"`

## 2. Check

```powershell
.venv\Scripts\ruff check src tests packaging
.venv\Scripts\python -m pytest -q
```

Both must be clean. The `Windows fatal exception: code 0x8001010d` lines are known noise; what
counts is the final `N passed` with nothing failed.

## 3. Build and self-test

First check that no copy of the exe is running from `dist\`:
`Get-Process InterviewAssistant -ErrorAction SilentlyContinue`. If one is, ask the developer
to close it. Never stop it yourself. Then:

```powershell
powershell -ExecutionPolicy Bypass -File packaging\build.ps1
```

- **Pass condition:** the build must print `RESULT: PASS` and write
  `dist\InterviewAssistant-X.Y.Z-win64.zip`.
- **Harmless warnings:** "being used by another process … Retrying" warnings from PyInstaller
  are antivirus scanning the new exe. They don't matter if the build then finishes.
- **Contents check:** list the zip. It should contain only `InterviewAssistant/` (the exe and
  `_internal/`). It must not contain `settings.json`, logs, `usage.json`, `interviews.json`
  or models, unless this is an offline build with `-BundleModel`.

## 4. Commit and push

Commit the version bump, with a message like `Release X.Y.Z`. Use the repo's git identity, and
end the message with the attribution line your instructions give. Then push.

Publishing needs HEAD on GitHub, because the tag is created on that commit. If `git push`
can't show the sign-in window from the agent shell, set `GCM_INTERACTIVE=always` for that
command.

## 5. Write the notes

- Copy `notes_template.md` (next to this file) into the session scratchpad and fill it in.
- Write for people who use the app, not for developers: what they can do now, and what was
  fixed.
- Leave `{HASH}` as it is; the script fills in the zip's checksum.

## 6. Publish

Run this from **Git Bash**, not PowerShell:

```bash
bash .claude/skills/release/publish.sh X.Y.Z <path to notes.md>
```

The script:
- refuses to run with uncommitted changes, with an unpushed HEAD, or when the release already
  exists;
- creates the release with tag `vX.Y.Z` on HEAD;
- uploads the zip, retrying up to 3 times if the connection drops;
- checks that the uploaded size matches the local file.

It reads the GitHub login that Git Credential Manager saved, and never prints it. If it says
there is no saved login, ask the developer to run `git push` once in their own terminal, then
retry.

## 7. Verify and report

- Open the release page from the script's output, and check that the download link answers
  HTTP 200 (`curl -sSI -L -o /dev/null -w '%{http_code}' <download url>`).
- Run `git fetch --tags`, so that the new tag is also local.
- Tell the developer:
  - the release URL;
  - the download URL;
  - the zip size and its SHA-256;
  - anything that was retried or skipped.
