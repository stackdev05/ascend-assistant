"""Per-user data locations.

Roaming  (%APPDATA%\\InterviewAssistant):       settings.json (small, user preferences)
Local    (%LOCALAPPDATA%\\InterviewAssistant):  models/ (Whisper cache), logs/, usage.json

An offline build (packaging/build.ps1 -BundleModel) ships a models/ folder next to the exe;
when present it is used instead of the per-user cache.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from .defaults import APP_NAME


def _base(env_var: str) -> Path:
    root = os.environ.get(env_var) or str(Path.home())
    return Path(root) / APP_NAME


def config_dir() -> Path:
    return _base("APPDATA")


def local_dir() -> Path:
    return _base("LOCALAPPDATA")


def settings_file() -> Path:
    return config_dir() / "settings.json"


def bundled_models_dir() -> Path | None:
    if not getattr(sys, "frozen", False):
        return None
    folder = Path(sys.executable).parent / "models"
    return folder if folder.is_dir() else None


def models_dir() -> Path:
    return bundled_models_dir() or local_dir() / "models"


def logs_dir() -> Path:
    return local_dir() / "logs"


def usage_file() -> Path:
    """DeepSeek token counts and estimated cost per day (no text)."""
    return local_dir() / "usage.json"


def library_file() -> Path:
    """Index of the interviews the app saved: paths, dates and counts (no text)."""
    return local_dir() / "interviews.json"
